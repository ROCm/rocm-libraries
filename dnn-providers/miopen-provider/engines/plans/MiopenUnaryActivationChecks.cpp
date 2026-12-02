// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <algorithm>
#include <set>
#include <vector>

#include <hipdnn_data_sdk/utilities/ShapeUtilities.hpp>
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

// Generic IO-tensor validation shared by every unary pointwise activation:
// non-virtual, FLOAT/HALF only, matching dtypes, rank in [1, 4], matching element counts,
// identical dims on input and output, identical memory layout when both are packed, packed
// rank-1 tensors, and no column-strided pair that MIOpen's two-dimensional activation shortcut
// would read as unit-column.
// `opName` is used only to make exception/log messages activation-specific
// (e.g. "Relu plan builder: ...").
void checkTensorsSupported(
    const PointwiseAttributes& attrs,
    const std::unordered_map<int64_t,
                             const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes*>&
        tensorMap,
    const std::string& opName)
{
    const auto& inputTensor
        = miopen_utils::findTensorAttributes(tensorMap, attrs.in_0_tensor_uid());
    const auto& outputTensor
        = miopen_utils::findTensorAttributes(tensorMap, attrs.out_0_tensor_uid());

    pointwise_applicability::validatePointwiseIoTensors({&inputTensor, &outputTensor},
                                                        opName + " plan builder");

    const auto* inputDims = inputTensor.dims();
    const auto* outputDims = outputTensor.dims();

    const auto rank = inputDims->size();

    if(rank < 1 || rank > 4)
    {
        throw hipdnn_plugin_sdk::HipdnnPluginException(
            HIPDNN_PLUGIN_STATUS_BAD_PARAM,
            opName + " plan builder: tensor rank must be between 1 and 4, got "
                + std::to_string(rank));
    }

    int64_t inputElementCount = 1;
    for(const auto dim : *inputDims)
    {
        inputElementCount *= static_cast<int64_t>(dim);
    }

    int64_t outputElementCount = 1;
    for(const auto dim : *outputDims)
    {
        outputElementCount *= static_cast<int64_t>(dim);
    }

    if(inputElementCount != outputElementCount)
    {
        throw hipdnn_plugin_sdk::HipdnnPluginException(
            HIPDNN_PLUGIN_STATUS_BAD_PARAM,
            opName + " plan builder: input and output tensors must have the same element count");
    }

    // MIOpen walks two packed tensors flat, so the logical index of an element must sit at the
    // same memory offset in the input and the output, i.e. both tensors must share one layout.
    // Strides of unit dims never contribute to an offset. A pair that is not both packed is
    // declined by workaround 16024: MIOpen reads it strided only when its N stride exceeds
    // C*H*W and reuses cached kernels across problems.
    const std::vector<int64_t> inDims(inputDims->begin(), inputDims->end());
    const std::vector<int64_t> outDims(outputDims->begin(), outputDims->end());
    const std::vector<int64_t> inStrides(inputTensor.strides()->begin(),
                                         inputTensor.strides()->end());
    const std::vector<int64_t> outStrides(outputTensor.strides()->begin(),
                                          outputTensor.strides()->end());
    bool sameLayout = inDims == outDims && inStrides.size() == outStrides.size()
                      && inDims.size() == inStrides.size();
    const bool bothPacked = sameLayout
                            && hipdnn_data_sdk::utilities::isTensorPacked(inDims, inStrides)
                            && hipdnn_data_sdk::utilities::isTensorPacked(outDims, outStrides);
    for(size_t i = 0; bothPacked && sameLayout && i < inDims.size(); ++i)
    {
        sameLayout = inDims[i] == 1 || inStrides[i] == outStrides[i];
    }
    if(!sameLayout)
    {
        throw hipdnn_plugin_sdk::HipdnnPluginException(
            HIPDNN_PLUGIN_STATUS_BAD_PARAM,
            opName + " plan builder: input and output tensors must have the same dims and strides");
    }

    // ActivFwdSolver0 accepts a pair that is not both packed when the pair is effectively
    // two-dimensional (rank 2, or every leading extent is 1) and either tensor's row stride
    // differs from its width. It then reads both tensors as rows of unit-stride columns, so a
    // non-unit innermost stride on either side would pair the wrong elements. Width 1 has a
    // single column and is unaffected. The condition mirrors ActivFwdSolver0::IsApplicable.
    if(!bothPacked && rank >= 2)
    {
        const auto rowStrideIdx = rank - 2;
        const auto lastIdx = rank - 1;
        bool leadingExtentsAreOne = true;
        for(size_t i = 0; i < rowStrideIdx; ++i)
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
                opName
                    + " plan builder: non-packed tensors with a non-unit innermost stride are "
                      "not supported when MIOpen treats them as two-dimensional");
        }
    }

    // MIOpen indexes strides[rank - 2] of tensors it cannot treat as packed, which does not
    // exist at rank 1.
    if(rank == 1
       && (!hipdnn_data_sdk::utilities::isTensorPacked(inDims, inStrides)
           || !hipdnn_data_sdk::utilities::isTensorPacked(outDims, outStrides)))
    {
        throw hipdnn_plugin_sdk::HipdnnPluginException(
            HIPDNN_PLUGIN_STATUS_BAD_PARAM,
            opName + " plan builder: rank-1 tensors must be packed");
    }
}

} // namespace

bool isSupported(const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph& opGraph)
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

        switch(attrs.operation())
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
        case PointwiseMode::ELU_FWD:
            REJECT_IF_WORKAROUND_ALMIOPEN_3572();
        case PointwiseMode::SOFTPLUS_FWD:
            REJECT_IF_WORKAROUND_ALMIOPEN_3647();
        default:
            HIPDNN_PLUGIN_LOG_INFO(
                GENERIC_OP_NAME
                << " plan builder: unsupported pointwise mode. Supported modes: RELU_FWD, "
                   "SIGMOID_FWD, TANH_FWD");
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
