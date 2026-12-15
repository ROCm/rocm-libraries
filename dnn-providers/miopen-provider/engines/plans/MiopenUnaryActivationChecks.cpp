// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <algorithm>
#include <array>
#include <cstddef>
#include <limits>
#include <set>

#include <hipdnn_plugin_sdk/PluginException.hpp>
#include <hipdnn_plugin_sdk/PluginLogging.hpp>

#include "MiopenUtils.hpp"
#include "Workarounds.hpp"
#include "engines/plans/MiopenPointwiseTensorChecks.hpp"
#include "engines/plans/MiopenUnaryActivationChecks.hpp"

namespace miopen_plugin::unary_activation_applicability
{

using hipdnn_flatbuffers_sdk::data_objects::DataType;
using hipdnn_flatbuffers_sdk::data_objects::NodeAttributes;
using hipdnn_flatbuffers_sdk::data_objects::PointwiseAttributes;
using hipdnn_flatbuffers_sdk::data_objects::PointwiseMode;
using hipdnn_flatbuffers_sdk::data_objects::TensorAttributes;
using hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph;

namespace
{

// Prefix for messages emitted before the pointwise mode is known, i.e. before the graph has
// been confirmed to hold a single PointwiseAttributes node.
constexpr auto GENERIC_OP_NAME = "Unary activation";

// Validates the ReLU-family parameters (lower clip, upper clip, lower clip slope) of a node
// whose mode is already known to be RELU_FWD. Throws when the combination cannot be mapped
// onto a MIOpen activation.
//
// NOTE: Keep the branch order below identical to the RELU_FWD/RELU_BWD arm of
// MiopenUtils::mapPointwiseModeToMiopenActivation. If this check accepts a parameter
// combination that the mapping cannot represent, MIOpen may silently execute the op as a
// standard ReLU, leading to incorrect results.
void checkReluParamsSupported(const PointwiseAttributes& attrs)
{
    const auto lowerClip = attrs.relu_lower_clip();
    const auto upperClip = attrs.relu_upper_clip();
    const bool leaky = miopen_utils::hasLeakyReluSlope(attrs);

    if(lowerClip && upperClip)
    {
        // Clamp. MIOpen's CLAMP floors at lower_clip and has no slope parameter, and this
        // branch wins over the leaky one below, so a non-zero slope would be silently dropped
        // and the op would compute a flat floor instead of a ramp.
        if(leaky)
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                "Relu plan builder: clamp with a non-zero relu_lower_clip_slope is not "
                "supported");
        }
        return; // Clamp
    }
    if(upperClip)
    {
        // Clipped ReLU is likewise flat below the knee, so the same reasoning applies.
        if(leaky)
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                "Relu plan builder: clipped relu with a non-zero relu_lower_clip_slope is not "
                "supported");
        }
        return; // Clipped ReLU
    }
    if(leaky)
    {
        // Leaky ReLU. MIOpen's LEAKYRELU is parameterized by slope alone, with the knee fixed
        // at 0; it cannot represent a non-zero lower_clip (a shifted knee). Accepting such a
        // combination here would silently drop the lower_clip and produce incorrect results, so
        // decline it instead.
        if(lowerClip && *lowerClip != 0.f)
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                "Relu plan builder: leaky relu (relu_lower_clip_slope) with a non-zero "
                "lower_clip is not supported");
        }
        return; // Leaky ReLU
    }
    // A non-zero lower_clip alone maps to CLAMP with no upper bound. Otherwise this is a
    // standard ReLU (including lower_clip == 0.0, which is a no-op lower clip).
}

constexpr flatbuffers::uoffset_t MAX_RANK = 5;

enum class LayoutKind
{
    INVALID,
    NON_DENSE,
    DENSE
};

// Verifies that positive dims/strides map every logical index to a distinct offset without
// int64_t overflow, and classifies whether the tensor densely fills [0, elementCount).
LayoutKind classifyLayout(const flatbuffers::Vector<int64_t>& dims,
                          const flatbuffers::Vector<int64_t>& strides,
                          int32_t elementCount)
{
    const auto rank = dims.size();
    std::array<flatbuffers::uoffset_t, MAX_RANK> axes{};
    std::ptrdiff_t axisCount = 0;
    for(flatbuffers::uoffset_t i = 0; i < rank; ++i)
    {
        if(dims[i] > 1)
        {
            axes.at(static_cast<size_t>(axisCount++)) = i;
        }
    }
    std::sort(axes.begin(),
              axes.begin() + axisCount,
              [&strides](flatbuffers::uoffset_t a, flatbuffers::uoffset_t b) {
                  return strides[a] < strides[b];
              });

    int64_t maxOffset = 0;
    for(std::ptrdiff_t k = 0; k < axisCount; ++k)
    {
        const auto axis = axes.at(static_cast<size_t>(k));
        const int64_t stride = strides[axis];
        const int64_t extentMinusOne = dims[axis] - 1;
        if(stride <= maxOffset
           || stride > (std::numeric_limits<int64_t>::max() - maxOffset) / extentMinusOne)
        {
            return LayoutKind::INVALID;
        }
        maxOffset += extentMinusOne * stride;
    }

    return maxOffset + 1 == static_cast<int64_t>(elementCount) ? LayoutKind::DENSE
                                                               : LayoutKind::NON_DENSE;
}

// Permanent IO-tensor validation for all supported standalone unary activation modes:
// distinct non-virtual FLOAT/HALF tensors with matching dtypes, rank in [1, 5], identical positive
// dims with checked element count <= INT32_MAX, positive disjoint strides, identical non-unit
// strides when both are dense, packed rank-1 tensors, and no column-strided pair that MIOpen's
// two-dimensional activation shortcut would read as unit-column.
// Non-packed pairs that pass these permanent guards are then declined by
// REJECT_IF_WORKAROUND_ISSUE_16024 in isSupported.
void checkTensorsSupported(const PointwiseAttributes& attrs,
                           const std::unordered_map<int64_t, const TensorAttributes*>& tensorMap,
                           const std::string& opName)
{
    const auto& inputTensor
        = miopen_utils::findTensorAttributes(tensorMap, attrs.in_0_tensor_uid());
    const auto& outputTensor
        = miopen_utils::findTensorAttributes(tensorMap, attrs.out_0_tensor_uid());
    const auto prefix = opName + " plan builder: ";

    pointwise_applicability::validatePointwiseIoTensors({&inputTensor, &outputTensor},
                                                        opName + " plan builder");

    if(inputTensor.uid() == outputTensor.uid())
    {
        throw hipdnn_plugin_sdk::HipdnnPluginException(
            HIPDNN_PLUGIN_STATUS_BAD_PARAM, prefix + "input and output must be distinct tensors");
    }

    const auto& inDims = *inputTensor.dims();
    const auto& outDims = *outputTensor.dims();
    const auto& inStrides = *inputTensor.strides();
    const auto& outStrides = *outputTensor.strides();
    const auto rank = inDims.size();

    if(rank < 1 || rank > MAX_RANK)
    {
        throw hipdnn_plugin_sdk::HipdnnPluginException(
            HIPDNN_PLUGIN_STATUS_BAD_PARAM,
            prefix + "tensor rank must be between 1 and 5, got " + std::to_string(rank));
    }

    bool sameDims = outDims.size() == rank;
    for(flatbuffers::uoffset_t i = 0; sameDims && i < rank; ++i)
    {
        sameDims = inDims[i] == outDims[i];
    }
    if(!sameDims)
    {
        throw hipdnn_plugin_sdk::HipdnnPluginException(
            HIPDNN_PLUGIN_STATUS_BAD_PARAM, prefix + "input and output dims must be equal");
    }

    for(flatbuffers::uoffset_t i = 0; i < rank; ++i)
    {
        if(inStrides[i] <= 0 || outStrides[i] <= 0)
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                                                           prefix + "strides must be positive");
        }
    }

    const int32_t elementCount = checkedFlatElementCount(inputTensor);
    const LayoutKind inLayout = classifyLayout(inDims, inStrides, elementCount);
    const LayoutKind outLayout = classifyLayout(outDims, outStrides, elementCount);
    if(inLayout == LayoutKind::INVALID || outLayout == LayoutKind::INVALID)
    {
        throw hipdnn_plugin_sdk::HipdnnPluginException(
            HIPDNN_PLUGIN_STATUS_BAD_PARAM,
            prefix + "tensor strides must be disjoint and within int64 span");
    }

    const bool bothDense = inLayout == LayoutKind::DENSE && outLayout == LayoutKind::DENSE;
    if(bothDense)
    {
        for(flatbuffers::uoffset_t i = 0; i < rank; ++i)
        {
            if(inDims[i] > 1 && inStrides[i] != outStrides[i])
            {
                throw hipdnn_plugin_sdk::HipdnnPluginException(
                    HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                    prefix + "input and output must share one dense layout");
            }
        }
    }

    // ActivFwdSolver0 accepts a pair that is not both packed when the pair is effectively
    // two-dimensional (rank 2, or every leading extent is 1) and either tensor's row stride
    // differs from its width. It then reads both tensors as rows of unit-stride columns, so a
    // non-unit innermost stride on either side would pair the wrong elements. Width 1 has a
    // single column and is unaffected. The condition mirrors ActivFwdSolver0::IsApplicable.
    if(!bothDense && rank >= 2)
    {
        const auto rowStrideIdx = rank - 2;
        const auto lastIdx = rank - 1;
        bool leadingExtentsAreOne = true;
        for(flatbuffers::uoffset_t i = 0; i < rowStrideIdx; ++i)
        {
            leadingExtentsAreOne = leadingExtentsAreOne && inDims[i] == 1 && outDims[i] == 1;
        }
        const bool takesTwoDimensionalShortcut
            = leadingExtentsAreOne
              && (inDims[lastIdx] != inStrides[rowStrideIdx]
                  || outDims[lastIdx] != outStrides[rowStrideIdx]);
        if(takesTwoDimensionalShortcut && inDims[lastIdx] > 1
           && (inStrides[lastIdx] != 1 || outStrides[lastIdx] != 1))
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                prefix
                    + "non-packed tensors with a non-unit innermost stride are not supported when "
                      "MIOpen treats them as two-dimensional");
        }
    }

    // MIOpen indexes strides[rank - 2] of tensors it cannot treat as packed, which does not
    // exist at rank 1.
    if(!bothDense && rank == 1)
    {
        throw hipdnn_plugin_sdk::HipdnnPluginException(HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                                                       prefix + "rank-1 tensors must be packed");
    }
}

} // namespace

int32_t checkedFlatElementCount(const TensorAttributes& tensor)
{
    const auto* dims = tensor.dims();
    if(dims == nullptr)
    {
        throw hipdnn_plugin_sdk::HipdnnPluginException(HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                                                       std::string(GENERIC_OP_NAME)
                                                           + " plan builder: tensor dims are null");
    }

    int64_t count = 1;
    for(const int64_t dim : *dims)
    {
        if(dim <= 0)
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                std::string(GENERIC_OP_NAME) + " plan builder: tensor dims must be positive");
        }
        if(count > std::numeric_limits<int32_t>::max() / dim)
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                std::string(GENERIC_OP_NAME) + " plan builder: element count exceeds INT32_MAX");
        }
        count = count * dim;
    }
    return static_cast<int32_t>(count);
}

bool isSupported(const IGraph& opGraph)
{
    if(opGraph.nodeCount() != 1)
    {
        HIPDNN_PLUGIN_LOG_INFO(
            GENERIC_OP_NAME << " plan builder is applicable only for single-node graphs. Graph has "
                            << opGraph.nodeCount() << " nodes");
        return false;
    }

    if(!opGraph.hasOnlySupportedAttributes(
           std::set<NodeAttributes>{NodeAttributes::PointwiseAttributes}))
    {
        HIPDNN_PLUGIN_LOG_INFO(GENERIC_OP_NAME << " plan builder is not applicable for this graph");
        return false;
    }

    if(opGraph.getNode(0).compute_data_type() != DataType::FLOAT)
    {
        HIPDNN_PLUGIN_LOG_INFO(
            GENERIC_OP_NAME << " plan builder only supports nodes with an fp32 compute_data_type");
        return false;
    }

    const auto& attrs = opGraph.getNodeWrapper(0).attributesAs<PointwiseAttributes>();

    if(attrs.in_1_tensor_uid().has_value() || attrs.in_2_tensor_uid().has_value())
    {
        HIPDNN_PLUGIN_LOG_INFO(
            GENERIC_OP_NAME
            << " plan builder only supports unary nodes; in_1_tensor_uid/in_2_tensor_uid must "
               "not be present");
        return false;
    }

    try
    {
        // NOTE: Only add a mode here once MiopenUtils::mapPointwiseModeToMiopenActivation can
        // faithfully represent it AND MIOpen's forward activation is the right kernel for it.
        // Two traps to avoid:
        //  - The mapping covers more modes than are safe to accept. SOFTPLUS_* throws unless
        //    beta == 1, and GELU/SWISH have no mapping at all, so accepting them here would make
        //    isApplicable() return true and buildPlan() throw afterwards.
        //  - The mapping also covers the *_BWD modes, but MiopenUnaryActivationPlan always calls
        //    miopenActivationForward, so accepting a *_BWD mode would silently compute the
        //    forward activation instead of its gradient.
        // The display name is bound here so that the tensor checks below can name the activation.
        const char* opName = nullptr;
        const auto mode = attrs.operation();

        switch(mode)
        {
        case PointwiseMode::RELU_FWD:
            opName = "Relu";
            checkReluParamsSupported(attrs);
            break;
        case PointwiseMode::SIGMOID_FWD:
            opName = "Sigmoid";
            break;
        case PointwiseMode::TANH_FWD:
            opName = "Tanh";
            break;
        case PointwiseMode::ABS:
            opName = "Abs";
            break;
        case PointwiseMode::IDENTITY:
            opName = "Identity";
            break;
        case PointwiseMode::ELU_FWD:
            REJECT_IF_WORKAROUND_ALMIOPEN_3572();
        case PointwiseMode::SOFTPLUS_FWD:
            REJECT_IF_WORKAROUND_ALMIOPEN_3647();
        default:
            HIPDNN_PLUGIN_LOG_INFO(
                GENERIC_OP_NAME
                << " plan builder: unsupported pointwise mode. Supported modes: RELU_FWD, "
                   "SIGMOID_FWD, TANH_FWD, ABS, IDENTITY");
            return false;
        }

        checkTensorsSupported(attrs, opGraph.getTensorMap(), opName);

        const auto& inputTensor
            = miopen_utils::findTensorAttributes(opGraph.getTensorMap(), attrs.in_0_tensor_uid());
        const auto& outputTensor
            = miopen_utils::findTensorAttributes(opGraph.getTensorMap(), attrs.out_0_tensor_uid());
        REJECT_IF_WORKAROUND_ISSUE_16024(inputTensor, outputTensor);
    }
    catch(const std::exception& e)
    {
        HIPDNN_PLUGIN_LOG_INFO(e.what());
        return false;
    }

    return true;
}

} // namespace miopen_plugin::unary_activation_applicability
