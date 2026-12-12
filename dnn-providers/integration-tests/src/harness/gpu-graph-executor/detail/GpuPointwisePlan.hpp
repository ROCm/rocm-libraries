// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <cstring>
#include <hip/hip_runtime_api.h>
#include <hipdnn-gpu-ref/GpuReferencePointwise.hpp>
#include <hipdnn-gpu-ref/detail/GpuRefHipError.hpp>
#include <hipdnn_data_sdk/types.hpp>
#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/pointwise_attributes_generated.h>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/FlatbufferTypeHelpers.hpp>
#include <hipdnn_flatbuffers_sdk/utilities/FlatbufferUtils.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/detail/PlanUtils.hpp>
#include <hipdnn_test_sdk/utilities/detail/FlatbufferTensorAttributesUtils.hpp>
#include <hipdnn_test_sdk/utilities/reference_rules/PointwiseRules.hpp>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "IGpuGraphNodePlanBuilder.hpp"
#include "IGpuGraphNodePlanExecutor.hpp"

namespace hipdnn_integration_tests::gpu_graph_executor::detail
{

// The modes the GPU kernels implement (GpuRefPointwiseUnary/Binary/Ternary.cpp). Sixteen modes
// the CPU reference runs have no GPU kernel yet (ALMIOPEN-3085): LOGICAL_NOT, LOGICAL_AND,
// LOGICAL_OR, GEN_INDEX, DIV, ADD_SQUARE, CMP_EQ, CMP_NEQ, CMP_GE, CMP_LT, CMP_LE, GELU_BWD,
// GELU_APPROX_TANH_BWD, SWISH_BWD, ELU_BWD and SOFTPLUS_BWD. This is a capability limit of the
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
    // Binary
    case PointwiseMode::ADD:
    case PointwiseMode::SUB:
    case PointwiseMode::MUL:
    case PointwiseMode::MAX_OP:
    case PointwiseMode::MIN_OP:
    case PointwiseMode::SIGMOID_BWD:
    case PointwiseMode::TANH_BWD:
    case PointwiseMode::RELU_BWD:
    case PointwiseMode::CMP_GT:
    // Ternary
    case PointwiseMode::BINARY_SELECT:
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

// The bytes a baked pass-by-value scalar operand holds in its own storage type, as a one-element
// tensor of that type would; nullopt for a tensor operand. A baked operand's value is in the graph,
// not behind its variant-pack slot, which may be absent or hold anything: the bundle harness fills
// every input, a baked scalar's slot included. The plan builder declines runtime pass-by-value
// operands (with or without a default) and pass-by-value operands of more than one element.
inline std::optional<std::vector<uint8_t>>
    passByValueStorageBytes(const hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT& operand)
{
    using hipdnn_flatbuffers_sdk::data_objects::DataType;
    if(!hipdnn_flatbuffers_sdk::utilities::isPassByValueTensor(operand))
    {
        return std::nullopt;
    }
    if(operand.value.value == nullptr)
    {
        throw std::invalid_argument("pointwise pass-by-value operand " + std::to_string(operand.uid)
                                    + " has no value in the graph");
    }
    const auto bytesOf = [&](auto typeTag) {
        using StorageType = decltype(typeTag);
        const auto value
            = hipdnn_flatbuffers_sdk::utilities::extractValueFromTensorValue<StorageType>(
                operand, "pointwise pass-by-value operand");
        std::vector<uint8_t> bytes(sizeof(StorageType));
        std::memcpy(bytes.data(), &value, sizeof(StorageType));
        return bytes;
    };
    switch(operand.data_type)
    {
    case DataType::DOUBLE:
        return bytesOf(double{});
    case DataType::FLOAT:
        return bytesOf(float{});
    case DataType::HALF:
        return bytesOf(hipdnn_data_sdk::types::half{});
    case DataType::BFLOAT16:
        return bytesOf(hipdnn_data_sdk::types::bfloat16{});
    case DataType::INT32:
        return bytesOf(int32_t{});
    case DataType::INT64:
        return bytesOf(int64_t{});
    case DataType::BOOLEAN:
        return bytesOf(bool{});
    case DataType::FP8_E4M3:
        return bytesOf(hipdnn_data_sdk::types::fp8_e4m3{});
    case DataType::FP8_E5M2:
        return bytesOf(hipdnn_data_sdk::types::fp8_e5m2{});
    case DataType::FP8_E4M3_FNUZ:
        return bytesOf(hipdnn_data_sdk::types::fp8_e4m3_fnuz{});
    case DataType::FP8_E5M2_FNUZ:
        return bytesOf(hipdnn_data_sdk::types::fp8_e5m2_fnuz{});
    default:
        throw std::invalid_argument(
            "pointwise pass-by-value operand " + std::to_string(operand.uid) + " has data type "
            + hipdnn_flatbuffers_sdk::data_objects::EnumNameDataType(operand.data_type)
            + ", which the GPU reference does not stage");
    }
}

// Device copies of the pass-by-value operands of one execute, freed when it returns.
class PassByValueOperandStaging
{
public:
    PassByValueOperandStaging() = default;
    PassByValueOperandStaging(const PassByValueOperandStaging&) = delete;
    PassByValueOperandStaging& operator=(const PassByValueOperandStaging&) = delete;
    PassByValueOperandStaging(PassByValueOperandStaging&&) = delete;
    PassByValueOperandStaging& operator=(PassByValueOperandStaging&&) = delete;

    ~PassByValueOperandStaging()
    {
        for(void* buffer : _buffers)
        {
            (void)hipFree(buffer);
        }
    }

    /// What the kernel reads an input through.
    struct Bound
    {
        const void* data = nullptr;
        std::vector<int64_t> dims;
        std::vector<int64_t> strides;
    };

    /// A tensor: its variant-pack slot with its own dims and strides. A baked pass-by-value scalar:
    /// a one-element device copy of the graph's value, addressed as dims {1}, strides {1} (it
    /// broadcasts over the output), whatever dims the graph gives the scalar.
    Bound bind(const hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT& operand,
               const std::unordered_map<int64_t, void*>& variantPack)
    {
        const auto bytes = passByValueStorageBytes(operand);
        if(!bytes.has_value())
        {
            return {variantPack.at(operand.uid), operand.dims, operand.strides};
        }
        void* buffer = nullptr;
        hipdnn_gpu_ref::detail::throwOnHipError(hipMalloc(&buffer, bytes->size()),
                                                "pointwise pass-by-value operand: hipMalloc");
        _buffers.push_back(buffer);
        hipdnn_gpu_ref::detail::throwOnHipError(
            hipMemcpy(buffer, bytes->data(), bytes->size(), hipMemcpyHostToDevice),
            "pointwise pass-by-value operand: hipMemcpy");
        return {buffer, {1}, {1}};
    }

private:
    std::vector<void*> _buffers;
};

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
        const std::optional<float> softplusBeta)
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
};

// The tensor data types are read at run time and passed to HipRTC as kernel defines; the kernel
// for a type combination is compiled the first time it is launched. A unary mode takes input 0,
// a binary one inputs 0 and 1, and BINARY_SELECT inputs 0 and 1 and the mask.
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
        // A baked pass-by-value input is read from the graph, never from its variant-pack slot.
        PassByValueOperandStaging staging;

        switch(hipdnn_test_sdk::utilities::reference_rules::pointwiseArity(_params.pointwiseMode))
        {
        case 1:
        {
            const auto boundInput0 = staging.bind(input0, variantPack);
            hipdnn_gpu_ref::GpuReferencePointwise::computeUnary(
                _params.pointwiseMode,
                input0.data_type,
                output.data_type,
                _params.computeType,
                boundInput0.data,
                boundInput0.dims,
                boundInput0.strides,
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
        case 2:
        {
            const auto& input1 = requireInput1();
            const auto boundInput0 = staging.bind(input0, variantPack);
            const auto boundInput1 = staging.bind(input1, variantPack);
            hipdnn_gpu_ref::GpuReferencePointwise::computeBinary(
                _params.pointwiseMode,
                input0.data_type,
                input1.data_type,
                output.data_type,
                _params.computeType,
                boundInput0.data,
                boundInput0.dims,
                boundInput0.strides,
                boundInput1.data,
                boundInput1.dims,
                boundInput1.strides,
                variantPack.at(output.uid),
                output.dims,
                output.strides,
                _params.reluLowerClip.value_or(0.0f),
                _params.reluUpperClip.value_or(std::numeric_limits<float>::max()),
                _params.reluLowerSlope.value_or(0.0f));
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
            const auto boundInput0 = staging.bind(input0, variantPack);
            const auto boundInput1 = staging.bind(input1, variantPack);
            const auto boundMask = staging.bind(mask, variantPack);
            hipdnn_gpu_ref::GpuReferencePointwise::computeTernary(_params.pointwiseMode,
                                                                  input0.data_type,
                                                                  input1.data_type,
                                                                  mask.data_type,
                                                                  output.data_type,
                                                                  boundInput0.data,
                                                                  boundInput0.dims,
                                                                  boundInput0.strides,
                                                                  boundInput1.data,
                                                                  boundInput1.dims,
                                                                  boundInput1.strides,
                                                                  boundMask.data,
                                                                  boundMask.dims,
                                                                  boundMask.strides,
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

        // The kernels implement a subset of the modes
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

        // A pass-by-value operand is staged as one element: decline one the graph gives more.
        for(const auto uid : operandUids)
        {
            const auto* tensor = tensorMap.at(uid);
            if(hipdnn_flatbuffers_sdk::utilities::isPassByValueTensor(tensor)
               && hipdnn_test_sdk::detail::elementCount(
                      hipdnn_test_sdk::detail::unpackTensorAttributes(*tensor))
                      != 1)
            {
                return false;
            }
        }

        // Reject if any operand is runtime pass-by-value (with or without a default): the plan
        // resolves baked values only.
        return !anyOperandIsRuntimePassByValue(tensorMap, operandUids);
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
        GpuPointwiseParams params(nodeAttributes->operation(),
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
                                  nodeAttributes->softplus_beta());
        return std::make_unique<GpuPointwisePlan>(std::move(params));
    }
};

} // namespace hipdnn_integration_tests::gpu_graph_executor::detail
