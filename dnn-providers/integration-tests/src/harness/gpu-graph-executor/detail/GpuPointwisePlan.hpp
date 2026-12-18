// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <hipdnn-gpu-ref/GpuReferencePointwise.hpp>
#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/pointwise_attributes_generated.h>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/FlatbufferTypeHelpers.hpp>
#include <hipdnn_flatbuffers_sdk/utilities/FlatbufferUtils.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/detail/PlanUtils.hpp>
#include <hipdnn_test_sdk/utilities/detail/FlatbufferTensorAttributesUtils.hpp>
#include <hipdnn_test_sdk/utilities/reference_rules/PointwiseRules.hpp>
#include <limits>
#include <optional>

#include "IGpuGraphNodePlanBuilder.hpp"
#include "IGpuGraphNodePlanExecutor.hpp"

namespace hipdnn_integration_tests::gpu_graph_executor::detail
{

// The modes the GPU kernels implement (GpuRefPointwiseUnary/Binary/Ternary/GenIndex.cpp): every
// mode the CPU reference runs. A mode a reference lacked would be a capability limit of that
// executor, not a data-type rule: the data types are the shared pointwise rule's.
inline bool isGpuPointwiseMode(hipdnn_flatbuffers_sdk::data_objects::PointwiseMode mode)
{
    using hipdnn_flatbuffers_sdk::data_objects::PointwiseMode;
    switch(mode)
    {
    // Unary
    case PointwiseMode::IDENTITY:
    case PointwiseMode::ABS:
    case PointwiseMode::NEG:
    case PointwiseMode::RELU_FWD:
    case PointwiseMode::SIGMOID_FWD:
    case PointwiseMode::TANH_FWD:
    case PointwiseMode::GELU_FWD:
    case PointwiseMode::GELU_APPROX_TANH_FWD:
    case PointwiseMode::SWISH_FWD:
    case PointwiseMode::EXP:
    case PointwiseMode::LOG:
    case PointwiseMode::SQRT:
    case PointwiseMode::RSQRT:
    case PointwiseMode::RECIPROCAL:
    case PointwiseMode::SIN:
    case PointwiseMode::TAN:
    case PointwiseMode::ERF:
    case PointwiseMode::CEIL:
    case PointwiseMode::FLOOR:
    case PointwiseMode::ELU_FWD:
    case PointwiseMode::SOFTPLUS_FWD:
    case PointwiseMode::LOGICAL_NOT:
    // Binary
    case PointwiseMode::ADD:
    case PointwiseMode::SUB:
    case PointwiseMode::MUL:
    case PointwiseMode::MAX_OP:
    case PointwiseMode::MIN_OP:
    case PointwiseMode::SIGMOID_BWD:
    case PointwiseMode::TANH_BWD:
    case PointwiseMode::RELU_BWD:
    case PointwiseMode::DIV:
    case PointwiseMode::ADD_SQUARE:
    case PointwiseMode::GELU_BWD:
    case PointwiseMode::GELU_APPROX_TANH_BWD:
    case PointwiseMode::SWISH_BWD:
    case PointwiseMode::ELU_BWD:
    case PointwiseMode::SOFTPLUS_BWD:
    case PointwiseMode::CMP_GT:
    case PointwiseMode::CMP_GE:
    case PointwiseMode::CMP_LT:
    case PointwiseMode::CMP_LE:
    case PointwiseMode::CMP_EQ:
    case PointwiseMode::CMP_NEQ:
    case PointwiseMode::LOGICAL_AND:
    case PointwiseMode::LOGICAL_OR:
    // Ternary
    case PointwiseMode::BINARY_SELECT:
    // Gen index
    case PointwiseMode::GEN_INDEX:
        return true;
    default:
        return false;
    }
}

// A node deeper than the kernels address is declined in isApplicable(), so the harness falls
// through to the CPU reference instead of the launch throwing.
inline bool exceedsMaxRank(const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& output)
{
    return output.dims() != nullptr
           && output.dims()->size() > hipdnn_gpu_ref::GpuReferencePointwise::MAX_DIMS;
}

struct GpuPointwiseParams
{
    GpuPointwiseParams() = default;
    GpuPointwiseParams(
        const hipdnn_flatbuffers_sdk::data_objects::PointwiseMode pointwiseMode,
        const hipdnn_flatbuffers_sdk::data_objects::DataType computeDataType,
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& input0Attributes,
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes* optionalInput1Attributes,
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes* optionalInput2Attributes,
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& outputAttributes,
        const std::optional<float> reluLowerClip,
        const std::optional<float> reluUpperClip,
        const std::optional<float> reluLowerSlope,
        const std::optional<float> swishBeta,
        const std::optional<float> eluAlpha,
        const std::optional<float> softplusBeta,
        const std::optional<int64_t> axis)
        : pointwiseMode(pointwiseMode)
        , computeType(computeDataType)
        , input0Tensor(hipdnn_test_sdk::detail::unpackTensorAttributes(input0Attributes))
        , outputTensor(hipdnn_test_sdk::detail::unpackTensorAttributes(outputAttributes))
        , reluLowerClip(reluLowerClip)
        , reluUpperClip(reluUpperClip)
        , reluLowerSlope(reluLowerSlope)
        , swishBeta(swishBeta)
        , eluAlpha(eluAlpha)
        , softplusBeta(softplusBeta)
        , axis(axis)
    {
        if(optionalInput1Attributes != nullptr)
        {
            input1Tensor
                = hipdnn_test_sdk::detail::unpackTensorAttributes(*optionalInput1Attributes);
        }
        if(optionalInput2Attributes != nullptr)
        {
            input2Tensor
                = hipdnn_test_sdk::detail::unpackTensorAttributes(*optionalInput2Attributes);
        }
    }

    hipdnn_flatbuffers_sdk::data_objects::PointwiseMode pointwiseMode;
    hipdnn_flatbuffers_sdk::data_objects::DataType computeType;
    hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT input0Tensor;
    // The second input of a binary or ternary mode, the BINARY_SELECT mask (in2) of a ternary one.
    std::optional<hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT> input1Tensor;
    std::optional<hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT> input2Tensor;
    hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT outputTensor;
    std::optional<float> reluLowerClip;
    std::optional<float> reluUpperClip;
    std::optional<float> reluLowerSlope;
    std::optional<float> swishBeta;
    std::optional<float> eluAlpha;
    std::optional<float> softplusBeta;
    std::optional<int64_t> axis;
};

// The tensor data types are read at run time and passed to HipRTC as kernel defines; the kernel
// for a type combination is compiled the first time it is launched. A unary mode takes input 0,
// a binary one inputs 0 and 1, BINARY_SELECT inputs 0 and 1 and the mask, and GEN_INDEX does not
// read input 0: it writes each element's index along the axis.
class GpuPointwisePlan : public IGpuGraphNodePlanExecutor
{
public:
    explicit GpuPointwisePlan(GpuPointwiseParams&& params)
        : _params(std::move(params))
    {
    }

    void execute(const std::unordered_map<int64_t, void*>& variantPack) override
    {
        const auto& input0 = _params.input0Tensor;
        const auto& output = _params.outputTensor;

        if(_params.pointwiseMode == hipdnn_flatbuffers_sdk::data_objects::PointwiseMode::GEN_INDEX)
        {
            hipdnn_gpu_ref::GpuReferencePointwise::computeGenIndex(_params.pointwiseMode,
                                                                   output.data_type,
                                                                   variantPack.at(output.uid),
                                                                   output.dims,
                                                                   output.strides,
                                                                   _params.axis.value_or(-1));
            return;
        }

        switch(hipdnn_test_sdk::utilities::reference_rules::pointwiseArity(_params.pointwiseMode))
        {
        case 1:
            hipdnn_gpu_ref::GpuReferencePointwise::computeUnary(
                _params.pointwiseMode,
                input0.data_type,
                output.data_type,
                _params.computeType,
                variantPack.at(input0.uid),
                input0.dims,
                input0.strides,
                variantPack.at(output.uid),
                output.dims,
                output.strides,
                _params.reluLowerClip.value_or(0.0f),
                _params.reluUpperClip.value_or(std::numeric_limits<float>::max()),
                _params.reluLowerSlope.value_or(0.0f),
                _params.swishBeta.value_or(1.0f),
                _params.eluAlpha.value_or(1.0f),
                _params.softplusBeta.value_or(1.0f));
            return;
        case 2:
        {
            const auto& input1 = requireInput1();
            hipdnn_gpu_ref::GpuReferencePointwise::computeBinary(
                _params.pointwiseMode,
                input0.data_type,
                input1.data_type,
                output.data_type,
                _params.computeType,
                variantPack.at(input0.uid),
                input0.dims,
                input0.strides,
                variantPack.at(input1.uid),
                input1.dims,
                input1.strides,
                variantPack.at(output.uid),
                output.dims,
                output.strides,
                _params.reluLowerClip.value_or(0.0f),
                _params.reluUpperClip.value_or(std::numeric_limits<float>::max()),
                _params.reluLowerSlope.value_or(0.0f),
                _params.swishBeta.value_or(1.0f),
                _params.eluAlpha.value_or(1.0f),
                _params.softplusBeta.value_or(1.0f));
            return;
        }
        case 3:
        {
            const auto& input1 = requireInput1();
            if(!_params.input2Tensor.has_value())
            {
                throw std::runtime_error("Ternary pointwise operation requires an in2 tensor");
            }
            const auto& mask = _params.input2Tensor.value();
            hipdnn_gpu_ref::GpuReferencePointwise::computeTernary(_params.pointwiseMode,
                                                                  input0.data_type,
                                                                  input1.data_type,
                                                                  mask.data_type,
                                                                  output.data_type,
                                                                  variantPack.at(input0.uid),
                                                                  input0.dims,
                                                                  input0.strides,
                                                                  variantPack.at(input1.uid),
                                                                  input1.dims,
                                                                  input1.strides,
                                                                  variantPack.at(mask.uid),
                                                                  mask.dims,
                                                                  mask.strides,
                                                                  variantPack.at(output.uid),
                                                                  output.dims,
                                                                  output.strides);
            return;
        }
        default:
            break;
        }
        throw std::runtime_error("Unsupported pointwise operation mode");
    }

private:
    const hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT& requireInput1() const
    {
        if(!_params.input1Tensor.has_value())
        {
            throw std::runtime_error("Binary pointwise operation requires an in1 tensor");
        }
        return _params.input1Tensor.value();
    }

    GpuPointwiseParams _params;
};

class GpuPointwisePlanBuilder : public IGpuGraphNodePlanBuilder
{
public:
    bool isApplicable(
        const hipdnn_flatbuffers_sdk::data_objects::Node& node,
        const std::unordered_map<int64_t,
                                 const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes*>&
            tensorMap) const override
    {
        namespace rules = hipdnn_test_sdk::utilities::reference_rules;

        const auto* nodeAttributes = node.attributes_as_PointwiseAttributes();
        if(nodeAttributes == nullptr)
        {
            return false;
        }

        // Only a mode the kernels implement
        const auto mode = nodeAttributes->operation();
        if(!isGpuPointwiseMode(mode))
        {
            return false;
        }
        const int arity = rules::pointwiseArity(mode);

        CHECK_TENSOR_EXISTS(tensorMap, nodeAttributes->in_0_tensor_uid());
        CHECK_TENSOR_EXISTS(tensorMap, nodeAttributes->out_0_tensor_uid());
        std::vector<int64_t> operandUids
            = {nodeAttributes->in_0_tensor_uid(), nodeAttributes->out_0_tensor_uid()};

        // A binary mode needs in1 and a ternary one in1 and in2; a tensor the node names must exist
        // whatever the mode.
        if(arity >= 2)
        {
            CHECK_OPTIONAL_TENSOR_EXISTS(tensorMap, nodeAttributes->in_1_tensor_uid());
        }
        if(arity >= 3)
        {
            CHECK_OPTIONAL_TENSOR_EXISTS(tensorMap, nodeAttributes->in_2_tensor_uid());
        }
        for(const auto& optionalUid :
            {nodeAttributes->in_1_tensor_uid(), nodeAttributes->in_2_tensor_uid()})
        {
            if(optionalUid.has_value())
            {
                CHECK_TENSOR_EXISTS(tensorMap, *optionalUid);
                operandUids.push_back(*optionalUid);
            }
        }

        // The data types follow the shared rule
        if(!rules::acceptsPointwise(mode, rules::pointwiseDataTypes(node, tensorMap)))
        {
            return false;
        }

        CHECK_NO_RAGGED_TENSORS(tensorMap);

        if(exceedsMaxRank(*tensorMap.at(nodeAttributes->out_0_tensor_uid())))
        {
            return false;
        }

        // GEN_INDEX needs its axis, and one inside the output's rank, as in the CPU reference.
        // axis_tensor_uid is misnamed and not a tensor UID, it is the axis itself.
        if(mode == hipdnn_flatbuffers_sdk::data_objects::PointwiseMode::GEN_INDEX)
        {
            const auto axis = nodeAttributes->axis_tensor_uid();

            const auto* outDims = tensorMap.at(nodeAttributes->out_0_tensor_uid())->dims();
            if(!axis.has_value() || outDims == nullptr || *axis < 0
               || static_cast<size_t>(*axis) >= outDims->size())
            {
                return false;
            }
        }

        // Reject if any operand is pass-by-value (baked or runtime). Declining baked pass-by-value
        // scalars alongside runtime ones is temporary pending PR #17692's scalar-staging support,
        // after which this check narrows back to anyOperandIsRuntimePassByValue.
        return !anyOperandIsPassByValue(tensorMap, operandUids);
    }

    std::unique_ptr<IGpuGraphNodePlanExecutor>
        buildNodePlan(const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph& graph,
                      const hipdnn_flatbuffers_sdk::data_objects::Node& node) const override
    {
        const auto* nodeAttributes = node.attributes_as_PointwiseAttributes();
        if(nodeAttributes == nullptr)
        {
            throw std::runtime_error("Node attributes are not of type PointwiseAttributes");
        }

        const auto& tensorMap = graph.getTensorMap();
        const auto* in1Tensor = nodeAttributes->in_1_tensor_uid().has_value()
                                    ? tensorMap.at(nodeAttributes->in_1_tensor_uid().value())
                                    : nullptr;
        const auto* in2Tensor = nodeAttributes->in_2_tensor_uid().has_value()
                                    ? tensorMap.at(nodeAttributes->in_2_tensor_uid().value())
                                    : nullptr;
        GpuPointwiseParams params(
            nodeAttributes->operation(),
            node.compute_data_type(),
            *tensorMap.at(nodeAttributes->in_0_tensor_uid()),
            in1Tensor,
            in2Tensor,
            *tensorMap.at(nodeAttributes->out_0_tensor_uid()),
            nodeAttributes->relu_lower_clip(),
            nodeAttributes->relu_upper_clip(),
            nodeAttributes->relu_lower_clip_slope(),
            nodeAttributes->swish_beta(),
            nodeAttributes->elu_alpha(),
            nodeAttributes->softplus_beta(),
            nodeAttributes
                ->axis_tensor_uid()); // axis_tensor_uid is misnamed and not a tensor UID, it is the axis itself
        return std::make_unique<GpuPointwisePlan>(std::move(params));
    }
};

} // namespace hipdnn_integration_tests::gpu_graph_executor::detail
