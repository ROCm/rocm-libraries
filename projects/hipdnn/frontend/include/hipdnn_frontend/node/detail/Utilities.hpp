// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT
//
// Portions derived from NVIDIA cuDNN frontend, used under the MIT license:
//   include/cudnn_frontend/node/scaled_dot_product_flash_attention.h
//     Copyright (c) 2020, NVIDIA CORPORATION. All rights reserved.
// License text and pinned upstream version: THIRD_PARTY_LICENSES.md
// (installed to share/doc/hipdnn_frontend).
#pragma once

#include <algorithm>
#include <hipdnn_data_sdk/utilities/ShapeUtilities.hpp>
#include <hipdnn_frontend/Error.hpp>
#include <hipdnn_frontend/Utilities.hpp>
#include <hipdnn_frontend/attributes/TensorAttributes.hpp>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace hipdnn_frontend::detail
{

// Find the NumPy broadcast shape of the inputs.
// Shapes are aligned on their trailing dimension, and a shape with fewer dimensions is treated as
// having leading 1s. Two extents are compatible if they are equal or one of them is 1; the result
// takes the non-1 extent. Empty shapes are ignored.
// For example:
// input_shapes = {{3, 1, 4}, {1, 2, 4}, {2, 4}} -> common_shape = {3, 2, 4}
// input_shapes = {{4, 1}, {4}} -> common_shape = {4, 4}
// input_shapes = {{1, 2, 3}, {1, 2, 4}, {1, 2}} -> error
inline Error findCommonShape(const std::vector<std::vector<int64_t>>& inputShapes,
                             std::vector<int64_t>& commonShape)
{
    if(inputShapes.empty())
    {
        return {ErrorCode::INVALID_VALUE, "Input shapes cannot be empty"};
    }

    size_t rank = 0;
    for(const auto& shape : inputShapes)
    {
        rank = std::max(rank, shape.size());
    }

    if(rank == 0)
    {
        return {ErrorCode::INVALID_VALUE, "All input shapes are empty"};
    }

    commonShape.assign(rank, 1);

    for(const auto& shape : inputShapes)
    {
        const size_t offset = rank - shape.size();
        for(size_t i = 0; i < shape.size(); ++i)
        {
            auto& common = commonShape[offset + i];
            if(common == 1)
            {
                common = shape[i];
            }
            else if(shape[i] != 1 && shape[i] != common)
            {
                return {ErrorCode::INVALID_VALUE,
                        "Incompatible shapes: extents " + std::to_string(common) + " and "
                            + std::to_string(shape[i]) + " at dimension "
                            + std::to_string(offset + i) + " cannot be broadcast"};
            }
        }
    }

    return {};
}

// Helper to check if tensor dimensions are set (not null, has dimensions)
// Returns true if dimensions are set by user, false if they will be inferred in infer_properties_node()
inline bool areTensorDimensionsSet(const std::shared_ptr<graph::TensorAttributes>& tensor)
{
    return tensor && !tensor->get_dim().empty();
}

// Helper to get tensor name for error messages (uses tensor's name if set, otherwise fallback)
inline std::string getTensorNameForError(const std::shared_ptr<graph::TensorAttributes>& tensor,
                                         const std::string& fallbackName)
{
    if(tensor && !tensor->get_name().empty())
    {
        return tensor->get_name();
    }
    return fallbackName;
}

// Determines if batch normalization is in spatial mode based on scale tensor shape
// Following MIOpen's DeriveBNTensorDescriptor convention:
// Spatial mode: scale has shape [1, C, 1, 1, ...] - batch and spatial dims are 1
// Per-activation mode: scale has shape [1, C, H, W, ...] - spatial dims match input
// Note: Scale/bias tensors always use channel-first convention (C at index 1)
inline bool isBatchNormSpatialMode(const std::shared_ptr<graph::TensorAttributes>& scale)
{
    if(!scale || scale->get_dim().empty() || scale->get_dim().size() < 2)
    {
        return true; // Default to spatial if not fully initialized
    }

    const auto& scaleDims = scale->get_dim();

    // Check if all spatial dimensions (indices 2+) are 1
    for(size_t i = 2; i < scaleDims.size(); ++i)
    {
        if(scaleDims[i] != 1)
        {
            return false; // per-activation mode
        }
    }

    return true; // spatial mode
}

// Validates batch normalization training spatial dimension constraints
// Uses tensor names if set, otherwise uses fallback names for error messages
// Returns an Error indicating if the input tensor dimensions are valid for batch norm training
inline Error validateBatchNormTrainingSpatialDimensions(
    const std::shared_ptr<graph::TensorAttributes>& x,
    const std::shared_ptr<graph::TensorAttributes>& scale,
    const std::string& operation = "Batch normalization training",
    const std::string& xFallback = "Input tensor",
    const std::string& scaleFallback = "Scale tensor")
{
    if(!x)
    {
        return {ErrorCode::ATTRIBUTE_NOT_SET, getTensorNameForError(x, xFallback) + " is not set"};
    }

    if(!scale)
    {
        return {ErrorCode::ATTRIBUTE_NOT_SET,
                getTensorNameForError(scale, scaleFallback) + " is not set"};
    }

    const auto& dims = x->get_dim();

    if(dims.size() < 2)
    {
        return {ErrorCode::INVALID_VALUE,
                getTensorNameForError(x, xFallback) + " must have at least 2 dimensions, but has "
                    + std::to_string(dims.size())};
    }

    if(isBatchNormSpatialMode(scale))
    {
        // Spatial mode: normalizes over N*spatial_dims per channel
        // Requires N*H*W > 1 (or N*D*H*W > 1 for 3D)

        // Batchnorm dims follow NCHW & NCDHW order
        int64_t spatialElements = dims[0]; // Start with N
        for(size_t i = 2; i < dims.size(); ++i)
        {
            spatialElements *= dims[i]; // Multiply by spatial dimensions
        }

        if(spatialElements <= 1)
        {
            return {ErrorCode::INVALID_VALUE,
                    operation
                        + " (spatial mode) requires more than 1 value per channel. "
                          "N * spatial_dimensions must be > 1. Got N="
                        + std::to_string(dims[0])};
        }
    }
    else
    {
        // TODO: Add per-activation mode support (validate N > 1)
        return {ErrorCode::INVALID_VALUE,
                "Batch normalization per-activation mode is not currently supported. "
                "Use spatial mode by ensuring scale/bias tensors have shape [1, C, 1, 1, ...]"};
    }

    return {ErrorCode::OK, ""};
}

// Validates tensor has minimum required dimensions
// Uses tensor's name if set, otherwise uses fallbackName for error messages
inline Error validateMinimumTensorDimensions(const std::shared_ptr<graph::TensorAttributes>& tensor,
                                             size_t minDims,
                                             const std::string& fallbackName = "Tensor")
{
    if(!tensor)
    {
        return {ErrorCode::ATTRIBUTE_NOT_SET,
                getTensorNameForError(tensor, fallbackName) + " is not set"};
    }

    const auto& dims = tensor->get_dim();

    HIPDNN_RETURN_IF_LT(dims.size(),
                        minDims,
                        ErrorCode::INVALID_VALUE,
                        getTensorNameForError(tensor, fallbackName) + " must have at least "
                            + std::to_string(minDims) + " dimensions, but has "
                            + std::to_string(dims.size()));

    return {ErrorCode::OK, ""};
}

// Validates two tensors have matching shapes
// Uses tensor names if set, otherwise uses fallback names for error messages
// NOTE: This function expects both tensors to have dimensions set - it will fail if not set
inline Error validateTensorShapesMatch(const std::shared_ptr<graph::TensorAttributes>& tensor1,
                                       const std::shared_ptr<graph::TensorAttributes>& tensor2,
                                       const std::string& fallbackName1 = "Tensor1",
                                       const std::string& fallbackName2 = "Tensor2")
{
    if(!tensor1)
    {
        return {ErrorCode::ATTRIBUTE_NOT_SET,
                getTensorNameForError(tensor1, fallbackName1) + " is not set"};
    }

    if(!tensor2)
    {
        return {ErrorCode::ATTRIBUTE_NOT_SET,
                getTensorNameForError(tensor2, fallbackName2) + " is not set"};
    }

    const auto& dims1 = tensor1->get_dim();
    const auto& dims2 = tensor2->get_dim();

    if(dims1.size() != dims2.size())
    {
        return {ErrorCode::INVALID_VALUE,
                getTensorNameForError(tensor1, fallbackName1) + " and "
                    + getTensorNameForError(tensor2, fallbackName2)
                    + " must have the same number of dimensions: " + std::to_string(dims1.size())
                    + " vs " + std::to_string(dims2.size())};
    }

    // Find first mismatch location (or end if all match)
    auto [it1, it2] = std::mismatch(dims1.begin(), dims1.end(), dims2.begin());

    if(it1 != dims1.end())
    {
        const auto index = static_cast<size_t>(std::distance(dims1.begin(), it1));
        return {ErrorCode::INVALID_VALUE,
                getTensorNameForError(tensor1, fallbackName1) + " and "
                    + getTensorNameForError(tensor2, fallbackName2)
                    + " dimension mismatch at index " + std::to_string(index) + ": "
                    + std::to_string(*it1) + " vs " + std::to_string(*it2)};
    }

    return {ErrorCode::OK, ""};
}

// Validates two tensors have matching shapes (only validates if second tensor has dimensions set)
// Uses tensor names if set, otherwise uses fallback names for error messages
// Returns OK if tensor2 dimensions not yet set (will be inferred in infer_properties_node)
// Use this for validating input vs output tensor consistency when output may not be set yet
inline Error validateTensorShapesMatchIfSet(const std::shared_ptr<graph::TensorAttributes>& tensor1,
                                            const std::shared_ptr<graph::TensorAttributes>& tensor2,
                                            const std::string& fallbackName1 = "Tensor1",
                                            const std::string& fallbackName2 = "Tensor2")
{
    if(!areTensorDimensionsSet(tensor2))
    {
        return {ErrorCode::OK, ""}; // tensor2 dimensions not set yet, will be inferred
    }

    return validateTensorShapesMatch(tensor1, tensor2, fallbackName1, fallbackName2);
}

// Validates tensor has channel-only shape [1, C, 1, 1, ...] for batch normalization parameters
// Uses tensor's name if set, otherwise uses fallbackName for error messages
// NOTE: This function expects tensor dimensions to be set - it will fail if not set
inline Error validateChannelOnlyTensorShape(const std::shared_ptr<graph::TensorAttributes>& tensor,
                                            int64_t expectedChannels,
                                            const std::string& fallbackName = "Tensor")
{
    if(!tensor)
    {
        return {ErrorCode::ATTRIBUTE_NOT_SET,
                getTensorNameForError(tensor, fallbackName) + " is not set"};
    }

    const auto& dims = tensor->get_dim();

    HIPDNN_RETURN_IF_LT(dims.size(),
                        2,
                        ErrorCode::INVALID_VALUE,
                        getTensorNameForError(tensor, fallbackName)
                            + " must have at least 2 dimensions for batch normalization");

    // Check batch dimension is 1
    HIPDNN_RETURN_IF_NE(dims[0],
                        1,
                        ErrorCode::INVALID_VALUE,
                        getTensorNameForError(tensor, fallbackName)
                            + " batch dimension (index 0) must be 1, got "
                            + std::to_string(dims[0]));

    // Check channel dimension matches expected
    HIPDNN_RETURN_IF_NE(
        dims[1],
        expectedChannels,
        ErrorCode::INVALID_VALUE,
        getTensorNameForError(tensor, fallbackName) + " channel dimension (index 1) must be "
            + std::to_string(expectedChannels) + ", got " + std::to_string(dims[1]));

    // Check all spatial dimensions are 1
    for(size_t i = 2; i < dims.size(); ++i)
    {
        HIPDNN_RETURN_IF_NE(dims[i],
                            1,
                            ErrorCode::INVALID_VALUE,
                            getTensorNameForError(tensor, fallbackName)
                                + " spatial dimension at index " + std::to_string(i)
                                + " must be 1 for spatial batch normalization, got "
                                + std::to_string(dims[i]));
    }

    return {ErrorCode::OK, ""};
}

// Validate the normalized shape that scale encodes. The normalized dims are the
// maximal trailing suffix where scale[i] == input[i] — analogous to PyTorch's
// `normalized_shape` parameter. Everything before is the "leading" region,
// which must have scale[i] == 1 (with batch always leading). Specifically:
//   - scale rank matches input rank
//   - scale[0] == 1 (batch is broadcast)
//   - at least one trailing dim of scale matches input (non-empty normalized shape)
//   - in the leading region (dims before the normalized shape), scale[i] == 1
//
// Examples for input [N, C, H, W] (where C, H, W > 1):
//   scale [1, C, H, W]  → accept (normalize over C, H, W)
//   scale [1, 1, H, W]  → accept (normalize over H, W)
//   scale [1, 1, 1, W]  → accept (normalize over W)
//   scale [1, C, 1, 1]  → reject (no trailing match — scale[3]=1 vs W)
//   scale [1, C, 1, W]  → reject (leading region has non-1: scale[1]=C)
//   scale [1, 1, 1, 1]  → reject (no trailing match — input has non-1 last dim)
//
// Degenerate case — input [N, 1, 1, 1] (all-1 non-batch dims):
//   scale [1, 1, 1, 1]  → accept (normalize over 1×1×1, invRms = 1/|x|)
//
// Uses tensor's name if set, otherwise uses fallbackName for error messages.
// NOTE: This function expects tensor dimensions to be set - it will fail if not set
inline Error validateScaleNormalizedShape(const std::shared_ptr<graph::TensorAttributes>& scale,
                                          const std::shared_ptr<graph::TensorAttributes>& input,
                                          const std::string& fallbackName = "Tensor")
{
    if(!scale)
    {
        return {ErrorCode::ATTRIBUTE_NOT_SET,
                getTensorNameForError(scale, fallbackName) + " is not set"};
    }

    if(!input)
    {
        return {ErrorCode::ATTRIBUTE_NOT_SET,
                getTensorNameForError(input, fallbackName) + " is not set"};
    }

    const auto& scaleDims = scale->get_dim();
    const auto& inputDims = input->get_dim();

    HIPDNN_RETURN_IF_NE(scaleDims.size(),
                        inputDims.size(),
                        ErrorCode::INVALID_VALUE,
                        getTensorNameForError(scale, fallbackName) + " must match input rank");

    // Check batch dimension is 1
    HIPDNN_RETURN_IF_NE(scaleDims[0],
                        1,
                        ErrorCode::INVALID_VALUE,
                        getTensorNameForError(scale, fallbackName)
                            + " batch dimension (index 0) must be 1, got "
                            + std::to_string(scaleDims[0]));

    // Normalized shape = maximal trailing suffix of dims where scale[i] == input[i].
    // The variable holds the index where the suffix starts; everything from that
    // index on is normalized over, and everything before is leading (batch always leading).
    // matchCount = number of trailing dims where scaleDims[i] == inputDims[i]
    const auto [scaleMismatch, _]
        = std::mismatch(scaleDims.rbegin(), scaleDims.rend(), inputDims.rbegin(), inputDims.rend());
    const auto matchCount = static_cast<size_t>(std::distance(scaleDims.rbegin(), scaleMismatch));
    const size_t reductionStart
        = (matchCount >= scaleDims.size()) ? 1 : scaleDims.size() - matchCount;

    // Normalized shape must be non-empty: RMSNorm needs at least one normalized dim.
    HIPDNN_RETURN_IF_EQ(reductionStart,
                        scaleDims.size(),
                        ErrorCode::INVALID_VALUE,
                        getTensorNameForError(scale, fallbackName)
                            + " has no trailing dims matching input — RMSNorm requires "
                              "at least one normalized dim");

    // Leading region [1, reductionStart) must have scale[i] == 1. Catches sandwich
    // cases (e.g. [1,2,3,3] / [1,2,1,3]) and leading-non-match cases
    // (e.g. [1,2,3,3] / [1,5,3,3]).
    for(size_t i = 1; i < reductionStart; ++i)
    {
        HIPDNN_RETURN_IF_NE(scaleDims[i],
                            1,
                            ErrorCode::INVALID_VALUE,
                            getTensorNameForError(scale, fallbackName) + " dimension at index "
                                + std::to_string(i)
                                + " must be 1 (leading region before normalized shape), got "
                                + std::to_string(scaleDims[i]));
    }

    return {ErrorCode::OK, ""};
}

// Validates channel-only shape for optional tensors (only validates if dimensions are set)
// Uses tensor's name if set, otherwise uses fallbackName for error messages
// Returns OK if tensor dimensions not yet set (will be inferred in infer_properties_node)
// Use this for optional output tensors that may not have dimensions set during pre_validate_node
inline Error validateChannelOnlyShapeIfSet(const std::shared_ptr<graph::TensorAttributes>& tensor,
                                           int64_t expectedChannels,
                                           const std::string& fallbackName = "Tensor")
{
    if(!areTensorDimensionsSet(tensor))
    {
        return {ErrorCode::OK, ""}; // Dimensions not set yet, will be inferred
    }

    // Dimensions are set, validate strictly
    return validateChannelOnlyTensorShape(tensor, expectedChannels, fallbackName);
}

// Validates normalization statistics tensor shape (e.g., inv_rms) against input and scale tensors.
// Where scale has a non-1 dim (normalized axis), stats must be 1;
// where scale has dim 1 (non-normalized axis), stats must match input.
// For typical channel-norm with scale [1,C,1,1], this yields stats shape [N,1,H,W].
// Only validates if tensor dimensions are already set (same pattern as validateChannelOnlyShapeIfSet)
inline Error validateNormStatsShapeIfSet(const std::shared_ptr<graph::TensorAttributes>& tensor,
                                         const std::shared_ptr<graph::TensorAttributes>& input,
                                         const std::shared_ptr<graph::TensorAttributes>& scale,
                                         const std::string& fallbackName = "Tensor")
{
    if(!areTensorDimensionsSet(tensor))
    {
        return {ErrorCode::OK, ""}; // Dimensions not set yet, will be inferred
    }

    if(!input)
    {
        return {ErrorCode::ATTRIBUTE_NOT_SET, "Input tensor is not set"};
    }

    if(!scale || scale->get_dim().empty())
    {
        return {ErrorCode::ATTRIBUTE_NOT_SET, "Scale tensor dimensions are not set"};
    }

    const auto& dims = tensor->get_dim();
    const auto& inputDims = input->get_dim();
    const auto& scaleDims = scale->get_dim();

    HIPDNN_RETURN_IF_NE(
        dims.size(),
        inputDims.size(),
        ErrorCode::INVALID_VALUE,
        getTensorNameForError(tensor, fallbackName) + " must have the same rank as input, expected "
            + std::to_string(inputDims.size()) + " but got " + std::to_string(dims.size()));

    for(size_t i = 0; i < dims.size(); ++i)
    {
        if(scaleDims[i] != 1)
        {
            // Normalized axis: stats dim must be 1
            HIPDNN_RETURN_IF_NE(dims[i],
                                1,
                                ErrorCode::INVALID_VALUE,
                                getTensorNameForError(tensor, fallbackName) + " dimension at index "
                                    + std::to_string(i)
                                    + " must be 1 (normalized axis, scale is non-1), got "
                                    + std::to_string(dims[i]));
        }
        else
        {
            // Non-normalized axis: stats dim must match input
            HIPDNN_RETURN_IF_NE(dims[i],
                                inputDims[i],
                                ErrorCode::INVALID_VALUE,
                                getTensorNameForError(tensor, fallbackName) + " dimension at index "
                                    + std::to_string(i) + " must match input ("
                                    + std::to_string(inputDims[i]) + "), got "
                                    + std::to_string(dims[i]));
        }
    }

    return {ErrorCode::OK, ""};
}

// Derives the LayerNorm normalized dim count k from x and scale dims. A positive
// explicitCount is used as given (0 means unset). Otherwise:
//   1. A scale of the same rank as x normalizes every dim from its first non-1 dim
//      onward, at least the last one (cuDNN's rule):
//        x [N, C, H, W], scale [1, C, H, W]  → k = 3
//        x [N, C, 1, 1], scale [1, C, 1, 1]  → k = 3
//        x [N, 1, H, W], scale [1, 1, H, W]  → k = 2
//        x [N, C, 1, 1], scale [1, 1, 1, 1]  → k = 1 (no non-1 dim: default stands)
//   2. A lower-rank scale equal to x's own trailing dims takes that rank directly:
//        x [N, C, H, W], scale [C, H, W]      → k = 3
//        x [2, 1, 14, 14], scale [1, 14, 14]  → k = 3 (stats rank 1: [2])
//        x [1, 1, 1, 1], scale [1, 1, 1]      → k = 3
//   3. Any other lower-rank scale is right-aligned to rank(x) by prepending 1s, then
//      rule 1 applies to the padded scale:
//        x [2, 3, 4, 5], scale [1, 5]  → pad [1, 1, 1, 5] → k = 1
//        x [2, 3, 4, 1], scale [1, 1]  → pad [1, 1, 1, 1] → k = 1
// Rules 2 and 3 are hipDNN extensions: cuDNN requires a full-rank scale and applies only
// rule 1. Rule 2 keeps develop's count for a scale that matches x's trailing dims.
inline Error deriveLayernormNormalizedDimCount(const std::vector<int64_t>& xDims,
                                               const std::vector<int64_t>& scaleDims,
                                               int64_t explicitCount,
                                               const std::string& nodeName,
                                               int64_t& normalizedDimCount)
{
    const auto rank = static_cast<int64_t>(xDims.size());
    const auto scaleRank = static_cast<int64_t>(scaleDims.size());

    HIPDNN_RETURN_IF_LT(explicitCount,
                        0,
                        ErrorCode::INVALID_VALUE,
                        nodeName + " normalized_dim_count must not be negative, got "
                            + std::to_string(explicitCount));
    HIPDNN_RETURN_IF_TRUE(explicitCount > rank,
                          ErrorCode::INVALID_VALUE,
                          nodeName + " normalized_dim_count (" + std::to_string(explicitCount)
                              + ") must not exceed the rank of x (" + std::to_string(rank) + ")");
    HIPDNN_RETURN_IF_TRUE(scaleRank > rank,
                          ErrorCode::INVALID_VALUE,
                          nodeName + " scale rank (" + std::to_string(scaleRank)
                              + ") must not exceed the rank of x (" + std::to_string(rank) + ")");

    if(explicitCount > 0)
    {
        normalizedDimCount = explicitCount;
        return {};
    }

    // Rule 2: a lower-rank scale equal to x's trailing scaleRank dims normalizes all of
    // them.
    if(scaleRank < rank && std::equal(scaleDims.begin(), scaleDims.end(), xDims.end() - scaleRank))
    {
        normalizedDimCount = scaleRank;
        return {};
    }

    // Rules 1/3: right-align the scale to rank(x) by prepending 1s (a no-op when already
    // full rank), then normalize from its first non-1 dim onward (cuDNN's rule; at least
    // the last dim, so an all-1 padded scale leaves k at its default of 1).
    const int64_t padding = rank - scaleRank;
    normalizedDimCount = 1;
    for(int64_t i = 0; i < rank - 1; ++i)
    {
        const int64_t paddedDim = i < padding ? 1 : scaleDims[static_cast<size_t>(i - padding)];
        if(paddedDim != 1)
        {
            normalizedDimCount = rank - i;
            break;
        }
    }

    return {};
}

// Validates a LayerNorm scale-shaped tensor (scale, bias and their gradients): its last
// normalizedDimCount dims equal the last normalizedDimCount dims of x, and any dims before
// them are 1. A normalizedDimCount that leaves a non-1 dim before the normalized dims conflicts
// with the tensor's shape and is rejected. normalizedDimCount must be in [1, rank of x].
// Only validates if tensor dimensions are already set.
inline Error validateLayernormAffineIfSet(const std::shared_ptr<graph::TensorAttributes>& tensor,
                                          const std::vector<int64_t>& xDims,
                                          int64_t normalizedDimCount,
                                          const std::string& fallbackName = "Tensor")
{
    if(!areTensorDimensionsSet(tensor))
    {
        return {ErrorCode::OK, ""}; // Dimensions not set yet, will be inferred
    }

    const auto& dims = tensor->get_dim();
    const auto count = static_cast<size_t>(normalizedDimCount);

    HIPDNN_RETURN_IF_TRUE(dims.size() < count || dims.size() > xDims.size(),
                          ErrorCode::INVALID_VALUE,
                          getTensorNameForError(tensor, fallbackName) + " rank must be between "
                              + std::to_string(count) + " (normalized dim count) and "
                              + std::to_string(xDims.size()) + " (rank of x), got "
                              + std::to_string(dims.size()));

    const size_t leadingCount = dims.size() - count;
    const size_t xBatchCount = xDims.size() - count;
    for(size_t i = 0; i < count; ++i)
    {
        HIPDNN_RETURN_IF_NE(dims[leadingCount + i],
                            xDims[xBatchCount + i],
                            ErrorCode::INVALID_VALUE,
                            getTensorNameForError(tensor, fallbackName) + " dimension at index "
                                + std::to_string(leadingCount + i)
                                + " must match the normalized dim of x ("
                                + std::to_string(xDims[xBatchCount + i]) + "), got "
                                + std::to_string(dims[leadingCount + i]));
    }

    const auto leadingEnd = dims.begin() + static_cast<std::ptrdiff_t>(leadingCount);
    if(std::any_of(dims.begin(), leadingEnd, [](int64_t dim) { return dim != 1; }))
    {
        std::string dimsText;
        for(const auto dim : dims)
        {
            dimsText += dimsText.empty() ? "[" : ",";
            dimsText += std::to_string(dim);
        }
        dimsText += ']';
        return {ErrorCode::INVALID_VALUE,
                "normalized_dim_count " + std::to_string(count) + " does not match "
                    + getTensorNameForError(tensor, fallbackName) + " dims " + dimsText
                    + ": the dims before the last " + std::to_string(count) + " must be 1"};
    }

    return {ErrorCode::OK, ""};
}

// Validates a LayerNorm statistics tensor (mean, inv_variance): its rank is
// rank(x) - normalizedDimCount or rank(x), its first rank(x) - normalizedDimCount dims equal the
// batch dims of x, and any dims after them are 1. normalizedDimCount must be in [1, rank of x].
// Only validates if tensor dimensions are already set.
inline Error validateLayernormStatsIfSet(const std::shared_ptr<graph::TensorAttributes>& tensor,
                                         const std::vector<int64_t>& xDims,
                                         int64_t normalizedDimCount,
                                         const std::string& fallbackName = "Tensor")
{
    if(!areTensorDimensionsSet(tensor))
    {
        return {ErrorCode::OK, ""}; // Dimensions not set yet, will be inferred
    }

    const auto& dims = tensor->get_dim();
    const size_t batchCount = xDims.size() - static_cast<size_t>(normalizedDimCount);

    HIPDNN_RETURN_IF_TRUE(dims.size() != batchCount && dims.size() != xDims.size(),
                          ErrorCode::INVALID_VALUE,
                          getTensorNameForError(tensor, fallbackName) + " rank must be "
                              + std::to_string(batchCount) + " (batch dims of x) or "
                              + std::to_string(xDims.size()) + " (rank of x), got "
                              + std::to_string(dims.size()));

    for(size_t i = 0; i < dims.size(); ++i)
    {
        const int64_t expected = i < batchCount ? xDims[i] : 1;
        HIPDNN_RETURN_IF_NE(dims[i],
                            expected,
                            ErrorCode::INVALID_VALUE,
                            getTensorNameForError(tensor, fallbackName) + " dimension at index "
                                + std::to_string(i) + " must be " + std::to_string(expected)
                                + (i < batchCount ? " (batch dim of x)" : " (normalized dim)")
                                + ", got " + std::to_string(dims[i]));
    }

    return {ErrorCode::OK, ""};
}

// Full-rank LayerNorm statistics dims: the batch dims of x followed by 1s.
// For x [B, S, D] with normalizedDimCount 1 this gives [B, S, 1].
inline std::vector<int64_t> inferLayernormStatsDims(const std::vector<int64_t>& xDims,
                                                    int64_t normalizedDimCount)
{
    auto statsDims = xDims;
    std::fill(
        statsDims.end() - static_cast<std::ptrdiff_t>(normalizedDimCount), statsDims.end(), 1);
    return statsDims;
}

// Validates an SDPA diagonal band (forward and backward share the domain). hipDNN follows
// cuDNN: left_bound = L keeps the L keys ending at the diagonal, diagonal included, and
// right_bound = R keeps R keys past it; -1 is unbounded for either. hipDNN rejects
// left_bound = 0 in both directions (cuDNN's backward does too) and either bound below -1
// (SdpaSemanticsRegister SEM-005).
inline Error validateSdpaDiagonalBand(const std::optional<int64_t>& leftBound,
                                      const std::optional<int64_t>& rightBound,
                                      const std::string& nodeName)
{
    HIPDNN_RETURN_IF_TRUE(leftBound.has_value()
                              && (leftBound.value() == 0 || leftBound.value() < -1),
                          ErrorCode::INVALID_VALUE,
                          nodeName + ": left_bound must be -1 (unbounded) or >= 1, got "
                              + std::to_string(leftBound.value_or(0))
                              + ". left_bound = L keeps the L keys ending at the diagonal, "
                                "diagonal included");
    HIPDNN_RETURN_IF_TRUE(rightBound.has_value() && rightBound.value() < -1,
                          ErrorCode::INVALID_VALUE,
                          nodeName + ": right_bound must be >= -1, got "
                              + std::to_string(rightBound.value_or(0)));
    return {};
}

// The data type a tensor will have once fill_from_context runs: its own, or the graph's
// io_data_type when unset.
inline DataType effectiveTensorDataType(const std::shared_ptr<graph::TensorAttributes>& tensor,
                                        DataType ioDataType)
{
    const auto dataType = tensor->get_data_type();
    return dataType == DataType::NOT_SET ? ioDataType : dataType;
}

// Validates an SDPA attention-sink tensor (forward sink_token, backward sink_token and
// dsink_token) when present: dims exactly [1, H_q, 1, 1], and a data type of FLOAT (cuDNN) or,
// as a hipDNN extension, BFLOAT16 or HALF equal to Q's effective data type (Q's own type, or the
// graph I/O type when Q's is unset) and set on the tensor itself. Any other type, including an
// FP8 Q's own type, is rejected. A type the tensor does not set itself (unset, or supplied by
// fill_from_context) counts only when it is FLOAT, so a FLOAT buffer left untyped is never read
// in the graph's 16-bit I/O type.
inline Error validateSdpaSinkTensor(const std::shared_ptr<graph::TensorAttributes>& tensor,
                                    const std::string& nodeName,
                                    const std::string& role,
                                    int64_t numHeadsQ,
                                    DataType qEffectiveDataType,
                                    DataType ioDataType)
{
    if(!tensor)
    {
        return {};
    }
    const auto& dims = tensor->get_dim();
    if(dims.size() != 4 || dims[0] != 1 || dims[1] != numHeadsQ || dims[2] != 1 || dims[3] != 1)
    {
        std::string message = nodeName;
        message += ": ";
        message += role;
        message += " must have dims [1, H_q, 1, 1] with H_q=";
        message += std::to_string(numHeadsQ);
        return {ErrorCode::INVALID_VALUE, std::move(message)};
    }
    const auto effective = effectiveTensorDataType(tensor, ioDataType);
    const bool typedOnTensor = tensor->get_data_type() != DataType::NOT_SET
                               && !TensorAttributesAccess::isDataTypeFromContext(*tensor);
    // A type set on the tensor is never NOT_SET, so an unset Q type never matches it.
    const bool sixteenBitMatchesQ
        = typedOnTensor && effective == qEffectiveDataType
          && (effective == DataType::BFLOAT16 || effective == DataType::HALF);
    if(effective != DataType::FLOAT && !sixteenBitMatchesQ)
    {
        std::string message = nodeName;
        message += ": ";
        message += role;
        message += " must have FLOAT data type, or BFLOAT16/HALF equal to Q's data type set on the "
                   "tensor";
        return {ErrorCode::INVALID_VALUE, std::move(message)};
    }
    return {};
}

// Validates a Philox seed or offset tensor when present: INT32 or INT64 (an unset type
// resolves to the graph I/O type and fails), exactly one element (every dim 1, rank 1..4).
// Host (pass-by-value) and device tensors are both accepted.
inline Error validateSdpaPhiloxOperand(const std::shared_ptr<graph::TensorAttributes>& tensor,
                                       const std::string& nodeName,
                                       const std::string& role,
                                       DataType ioDataType)
{
    if(!tensor)
    {
        return {};
    }
    const auto effective = effectiveTensorDataType(tensor, ioDataType);
    if(effective != DataType::INT32 && effective != DataType::INT64)
    {
        std::string message = nodeName;
        message += ": ";
        message += role;
        message += " must have INT32 or INT64 data type";
        return {ErrorCode::INVALID_VALUE, std::move(message)};
    }
    const auto& dims = tensor->get_dim();
    const bool singleElement
        = !dims.empty() && dims.size() <= 4
          && std::all_of(dims.begin(), dims.end(), [](int64_t dim) { return dim == 1; });
    if(!singleElement)
    {
        std::string message = nodeName;
        message += ": ";
        message += role;
        message += " must be a single element (all dims 1, rank 1 to 4)";
        return {ErrorCode::INVALID_VALUE, std::move(message)};
    }
    return {};
}

// Rejects an SDPA node whose deprecated causal_mask and causal_mask_bottom_right members are both
// set (forward and backward share the rule). Each names a different diagonal alignment, so the
// pair has no single meaning (SdpaSemanticsRegister SEM-002). The error code is the one
// cudnn-frontend returned for the pair while it still had both members.
inline Error validateSdpaDeprecatedCausalFlags(bool causalMask,
                                               bool causalMaskBottomRight,
                                               const std::string& nodeName)
{
    HIPDNN_RETURN_IF_TRUE(causalMask && causalMaskBottomRight,
                          ErrorCode::GRAPH_NOT_SUPPORTED,
                          nodeName
                              + ": causal_mask and causal_mask_bottom_right cannot both be set. "
                                "Use diagonal_alignment = TOP_LEFT or BOTTOM_RIGHT with "
                                "left_bound = -1 and right_bound = 0 instead");
    return {};
}

// Validates scalar parameter tensor is properly configured
// Uses param's name if set, otherwise uses fallbackName for error messages
// Used for required scalar parameters (e.g., epsilon) that must have dimensions set
inline Error validateScalarParameter(const std::shared_ptr<graph::TensorAttributes>& param,
                                     const std::string& fallbackName = "Parameter")
{
    if(!param)
    {
        return {ErrorCode::ATTRIBUTE_NOT_SET,
                getTensorNameForError(param, fallbackName) + " parameter is not set"};
    }

    const auto& dims = param->get_dim();
    if(dims.empty())
    {
        return {ErrorCode::ATTRIBUTE_NOT_SET,
                getTensorNameForError(param, fallbackName) + " dimensions are not set"};
    }

    // Scalar parameters should be single-element tensors
    // Typically [1] or [1, 1, 1, 1] depending on how they're created
    int64_t totalElements = 1;
    for(const auto dim : dims)
    {
        totalElements *= dim;
    }

    HIPDNN_RETURN_IF_NE(totalElements,
                        1,
                        ErrorCode::INVALID_VALUE,
                        getTensorNameForError(param, fallbackName)
                            + " must be a scalar (single element), but has "
                            + std::to_string(totalElements) + " elements");

    HIPDNN_RETURN_IF_FALSE(param->get_is_pass_by_value(),
                           ErrorCode::INVALID_VALUE,
                           getTensorNameForError(param, fallbackName)
                               + " must be a pass-by-value tensor");

    // Note: We can't validate the actual value (e.g., epsilon > 0) at pre-validation time
    // since the data isn't available yet. This validation is structural only.

    return {ErrorCode::OK, ""};
}

// Promotes a 1-D (n) index tensor to (n,1,1,1) in place, as cuDNN's
// promote_1d_index_tensor_to_4d does (keeps the leading stride if set). In place so the caller's
// handle and uid stay valid.
inline void promoteIndexTensorTo4d(const std::shared_ptr<graph::TensorAttributes>& tensor)
{
    if(!tensor || tensor->get_dim().size() != 1)
    {
        return;
    }
    const int64_t n = tensor->get_dim()[0];
    const auto& stride = tensor->get_stride();
    const int64_t leadingStride = stride.size() == 1 ? stride[0] : 1;
    tensor->set_dim({n, 1, 1, 1}).set_stride({leadingStride, 1, 1, 1});
}

// Validates a per-batch INT32 length tensor of dims (firstDim, 1, 1, 1). Errors read
// "<nodeName>: <tensorName> ...". firstDimLabel names what firstDim is (e.g. "batch").
inline Error validateIndexTensor(const std::shared_ptr<graph::TensorAttributes>& tensor,
                                 const std::string& nodeName,
                                 const std::string& tensorName,
                                 int64_t firstDim,
                                 const std::string& firstDimLabel)
{
    constexpr size_t RANK = 4;
    const auto& dims = tensor->get_dim();
    const std::string prefix = nodeName + ": " + tensorName;
    HIPDNN_RETURN_IF_NE(dims.size(),
                        RANK,
                        ErrorCode::INVALID_VALUE,
                        prefix + " must be rank-4, got rank=" + std::to_string(dims.size()));
    if(dims[0] != firstDim)
    {
        std::string message = prefix;
        message.append(" dim[0] must equal ").append(firstDimLabel).append(" (");
        message.append(std::to_string(firstDim)).append("), got ").append(std::to_string(dims[0]));
        return {ErrorCode::INVALID_VALUE, message};
    }
    for(size_t i = 1; i < RANK; ++i)
    {
        HIPDNN_RETURN_IF_NE(dims[i],
                            static_cast<int64_t>(1),
                            ErrorCode::INVALID_VALUE,
                            prefix + " dim[" + std::to_string(i) + "] must be 1, got "
                                + std::to_string(dims[i]));
    }
    HIPDNN_RETURN_IF_TRUE(tensor->get_data_type() != DataType::INT32,
                          ErrorCode::INVALID_VALUE,
                          prefix + " must have INT32 data type");
    return {};
}

} // namespace hipdnn_frontend::detail
