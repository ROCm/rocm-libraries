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

// WORKAROUND_ISSUE_16023: IO-tensor validation for all supported standalone unary activation modes.
// Both tensors must hold equal dims of rank 1 to 5 in one dense
// layout: ordered by the input's strides over the axes with extent > 1, every input and
// output stride equals the product of the extents before it. That makes the logical index of
// an element the same offset in [0, N) on both sides, so the {1, 1, 1, N} view pairs the same
// elements. A singleton axis never enters an offset, so any positive stride is accepted there.
void checkFlatTensorsSupported(
    const PointwiseAttributes& attrs,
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

    constexpr flatbuffers::uoffset_t MAX_RANK = 5;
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

    // Bounds every extent product below, so the stride walk cannot overflow.
    checkedFlatElementCount(inputTensor);

    std::array<flatbuffers::uoffset_t, MAX_RANK> axes{};
    std::ptrdiff_t axisCount = 0;
    for(flatbuffers::uoffset_t i = 0; i < rank; ++i)
    {
        if(inDims[i] > 1)
        {
            axes.at(static_cast<size_t>(axisCount++)) = i;
        }
    }
    std::sort(axes.begin(),
              axes.begin() + axisCount,
              [&inStrides](flatbuffers::uoffset_t a, flatbuffers::uoffset_t b) {
                  return inStrides[a] < inStrides[b];
              });

    int64_t expectedStride = 1;
    for(std::ptrdiff_t k = 0; k < axisCount; ++k)
    {
        const auto axis = axes.at(static_cast<size_t>(k));
        if(inStrides[axis] != expectedStride || outStrides[axis] != expectedStride)
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                prefix + "input and output must share one dense layout");
        }
        expectedStride *= inDims[axis];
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

        // WORKAROUND_ISSUE_16023: all supported unary modes run on a {1, 1, 1, N} view, so
        // validate dense positive-stride layout and INT32_MAX element count for every mode.
        checkFlatTensorsSupported(attrs, opGraph.getTensorMap(), opName);
    }
    catch(const std::exception& e)
    {
        HIPDNN_PLUGIN_LOG_INFO(e.what());
        return false;
    }

    return true;
}

} // namespace miopen_plugin::unary_activation_applicability
