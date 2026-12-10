// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <set>
#include <stdexcept>

#include <hipdnn_data_sdk/types.hpp>
#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/GraphWrapper.hpp>
#include <hipdnn_test_sdk/utilities/DynamicTolerancesResample.hpp>

#include "harness/tolerance/DynamicToleranceCommon.hpp"

namespace hipdnn_integration_tests::tolerance
{

/// Error scale of a standalone forward or backward resample (pooling) output.
struct ResampleErrorScale
{
    bool isForward = true;
    hipdnn_test_sdk::utilities::resample::ResampleToleranceMode mode
        = hipdnn_test_sdk::utilities::resample::ResampleToleranceMode::MAXPOOL;
    uint64_t windowSize = 0;
    uint64_t overlap = 1;
    uint64_t wMin = 1;
    double rmsIn = 0.0;
    bool sameInputOutputType = false;
    bool computeInDouble = false;
};

/// Computes the error scale of `outputUid` for a standalone ResampleFwdAttributes or
/// ResampleBwdAttributes graph.
inline std::optional<ResampleErrorScale>
    resampleErrorScale(const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper& wrapper,
                       const InputMomentsLookup& momentsFor,
                       int64_t outputUid)
{
    namespace data = hipdnn_flatbuffers_sdk::data_objects;
    using hipdnn_test_sdk::utilities::resample::ResampleToleranceMode;

    if(wrapper.nodeCount() != 1)
    {
        return std::nullopt;
    }

    const auto& node = wrapper.getNode(0);
    const auto attrType = node.attributes_type();
    if(attrType != data::NodeAttributes::ResampleFwdAttributes
       && attrType != data::NodeAttributes::ResampleBwdAttributes)
    {
        return std::nullopt;
    }
    const bool isFwd = (attrType == data::NodeAttributes::ResampleFwdAttributes);

    const auto compute = node.compute_data_type();
    if(compute != data::DataType::FLOAT && compute != data::DataType::DOUBLE)
    {
        return std::nullopt;
    }
    const bool computeInDouble = (compute == data::DataType::DOUBLE);

    int64_t inUid = 0;
    int64_t outUid = 0;
    flatbuffers::Optional<int64_t> indexUid = flatbuffers::nullopt;
    data::ResampleMode fbResampleMode = data::ResampleMode::NOT_SET;
    data::PaddingMode paddingMode = data::PaddingMode::PADDING_NOT_SET;
    const flatbuffers::Vector<int64_t>* window = nullptr;
    const flatbuffers::Vector<int64_t>* stride = nullptr;
    const flatbuffers::Vector<int64_t>* prePadding = nullptr;
    const flatbuffers::Vector<int64_t>* postPadding = nullptr;

    if(isFwd)
    {
        const auto* attrs = node.attributes_as_ResampleFwdAttributes();
        if(attrs == nullptr)
        {
            return std::nullopt;
        }
        inUid = attrs->x_tensor_uid();
        outUid = attrs->y_tensor_uid();
        indexUid = attrs->index_tensor_uid();
        fbResampleMode = attrs->resample_mode();
        paddingMode = attrs->padding_mode();
        window = attrs->window();
        stride = attrs->stride();
        prePadding = attrs->pre_padding();
        postPadding = attrs->post_padding();
    }
    else
    {
        const auto* attrs = node.attributes_as_ResampleBwdAttributes();
        if(attrs == nullptr)
        {
            return std::nullopt;
        }
        inUid = attrs->dy_tensor_uid();
        outUid = attrs->dx_tensor_uid();
        indexUid = attrs->index_tensor_uid();
        fbResampleMode = attrs->resample_mode();
        paddingMode = attrs->padding_mode();
        window = attrs->window();
        stride = attrs->stride();
        prePadding = attrs->pre_padding();
        postPadding = attrs->post_padding();
    }

    if(outUid != outputUid)
    {
        return std::nullopt;
    }

    const auto& tensorMap = wrapper.getTensorMap();
    const auto inIt = tensorMap.find(inUid);
    const auto outIt = tensorMap.find(outUid);
    if(inIt == tensorMap.end() || outIt == tensorMap.end())
    {
        return std::nullopt;
    }
    const auto* inTensor = inIt->second;
    const auto* outTensor = outIt->second;
    if(!hasDynamicToleranceFor(outTensor->data_type()))
    {
        return std::nullopt;
    }

    ResampleToleranceMode mode = ResampleToleranceMode::MAXPOOL;
    switch(fbResampleMode)
    {
    case data::ResampleMode::MAXPOOL:
        mode = ResampleToleranceMode::MAXPOOL;
        break;
    case data::ResampleMode::AVGPOOL_EXCLUDE_PADDING:
        mode = ResampleToleranceMode::AVGPOOL_EXCLUDE_PADDING;
        break;
    case data::ResampleMode::AVGPOOL_INCLUDE_PADDING:
        mode = ResampleToleranceMode::AVGPOOL_INCLUDE_PADDING;
        break;
    default:
        return std::nullopt;
    }

    if(window == nullptr || stride == nullptr || prePadding == nullptr || postPadding == nullptr)
    {
        return std::nullopt;
    }
    const flatbuffers::uoffset_t spatialRank = window->size();
    if(spatialRank == 0 || stride->size() != spatialRank || prePadding->size() != spatialRank
       || postPadding->size() != spatialRank)
    {
        return std::nullopt;
    }

    const auto* inDims = inTensor->dims();
    const auto* outDims = outTensor->dims();
    if(inDims == nullptr || outDims == nullptr || inDims->size() != spatialRank + 2
       || outDims->size() != spatialRank + 2)
    {
        return std::nullopt;
    }
    const auto hasPositiveExtents = [](const flatbuffers::Vector<int64_t>& dims) {
        return std::all_of(dims.begin(), dims.end(), [](int64_t extent) { return extent > 0; });
    };
    if(!hasPositiveExtents(*inDims) || !hasPositiveExtents(*outDims))
    {
        return std::nullopt;
    }

    uint64_t windowSize = 1;
    uint64_t overlap = 1;
    uint64_t wMin = 1;

    for(flatbuffers::uoffset_t d = 0; d < spatialRank; ++d)
    {
        const int64_t w = window->Get(d);
        const int64_t s = stride->Get(d);
        const int64_t pre = prePadding->Get(d);
        const int64_t post = postPadding->Get(d);
        if(w < 1 || s < 1 || pre < 0 || post < 0)
        {
            return std::nullopt;
        }

        const auto wU64 = static_cast<uint64_t>(w);
        if(windowSize > std::numeric_limits<uint64_t>::max() / wU64)
        {
            return std::nullopt;
        }
        windowSize *= wU64;

        if(w > std::numeric_limits<int64_t>::max() - (s - 1))
        {
            return std::nullopt;
        }
        const auto dimOverlap = static_cast<uint64_t>((w + s - 1) / s);
        if(overlap > std::numeric_limits<uint64_t>::max() / dimOverlap)
        {
            return std::nullopt;
        }
        overlap *= dimOverlap;

        const int64_t inLen = isFwd ? inDims->Get(d + 2) : outDims->Get(d + 2);
        const int64_t outLen = isFwd ? outDims->Get(d + 2) : inDims->Get(d + 2);

        if((outLen - 1) > (std::numeric_limits<int64_t>::max() - w) / s)
        {
            return std::nullopt;
        }

        const auto validAt = [&](int64_t o) -> int64_t {
            const int64_t start = o * s - pre;
            const int64_t end = start + w;
            const int64_t clampedStart = std::max<int64_t>(start, 0);
            const int64_t clampedEnd = std::min<int64_t>(end, inLen);
            if(clampedEnd <= clampedStart)
            {
                return 0;
            }
            return clampedEnd - clampedStart;
        };

        int64_t dimMin = std::min(validAt(0), validAt(outLen - 1));
        if(dimMin == 0)
        {
            if((mode == ResampleToleranceMode::MAXPOOL
                && paddingMode == data::PaddingMode::NEG_INF_PAD)
               || (mode == ResampleToleranceMode::AVGPOOL_EXCLUDE_PADDING))
            {
                return std::nullopt;
            }
            dimMin = 1;
        }

        const auto dimMinU64 = static_cast<uint64_t>(dimMin);
        if(wMin > std::numeric_limits<uint64_t>::max() / dimMinU64)
        {
            return std::nullopt;
        }
        wMin *= dimMinU64;
    }

    std::set<int64_t> produced = {outUid};
    if(isFwd && indexUid.has_value())
    {
        produced.insert(*indexUid);
    }

    const auto inMoments = graphInputMoments(wrapper, produced, momentsFor, inUid);
    if(!inMoments || inMoments->meanSquare < 0.0)
    {
        return std::nullopt;
    }

    const double rmsIn = std::sqrt(inMoments->meanSquare);
    if(!std::isfinite(rmsIn))
    {
        return std::nullopt;
    }

    const bool sameInputOutputType = (inTensor->data_type() == outTensor->data_type());
    return ResampleErrorScale{
        isFwd, mode, windowSize, overlap, wMin, rmsIn, sameInputOutputType, computeInDouble};
}

namespace detail
{

template <typename OutputType>
hipdnn_test_sdk::utilities::AbsRelTolerance resampleOutputToleranceAs(
    const ResampleErrorScale& scale,
    const hipdnn_test_sdk::utilities::resample::ResampleToleranceCoefficients& coeffs)
{
    namespace sdk = hipdnn_test_sdk::utilities::resample;
    if(scale.isForward)
    {
        return sdk::calculateResampleFwdOutputTolerance<OutputType>(scale.mode,
                                                                    scale.windowSize,
                                                                    scale.wMin,
                                                                    scale.rmsIn,
                                                                    scale.sameInputOutputType,
                                                                    scale.computeInDouble,
                                                                    coeffs);
    }
    return sdk::calculateResampleBwdOutputTolerance<OutputType>(scale.mode,
                                                                scale.windowSize,
                                                                scale.overlap,
                                                                scale.wMin,
                                                                scale.rmsIn,
                                                                scale.sameInputOutputType,
                                                                scale.computeInDouble,
                                                                coeffs);
}

} // namespace detail

/// Computes the dynamic tolerance for a resample output tensor of `outputType`, or nullopt when
/// `outputType` is not modeled or the SDK calculation throws a range/argument error.
inline std::optional<hipdnn_test_sdk::utilities::AbsRelTolerance> resampleOutputTolerance(
    const ResampleErrorScale& scale,
    hipdnn_flatbuffers_sdk::data_objects::DataType outputType,
    const hipdnn_test_sdk::utilities::resample::ResampleToleranceCoefficients& coeffs = {})
{
    using hipdnn_flatbuffers_sdk::data_objects::DataType;
    try
    {
        switch(outputType)
        {
        case DataType::HALF:
            return detail::resampleOutputToleranceAs<hipdnn_data_sdk::types::half>(scale, coeffs);
        case DataType::BFLOAT16:
            return detail::resampleOutputToleranceAs<hipdnn_data_sdk::types::bfloat16>(scale,
                                                                                       coeffs);
        case DataType::FLOAT:
            return detail::resampleOutputToleranceAs<float>(scale, coeffs);
        default:
            return std::nullopt;
        }
    }
    catch(const std::overflow_error&)
    {
        return std::nullopt;
    }
    catch(const std::invalid_argument&)
    {
        return std::nullopt;
    }
}

} // namespace hipdnn_integration_tests::tolerance
