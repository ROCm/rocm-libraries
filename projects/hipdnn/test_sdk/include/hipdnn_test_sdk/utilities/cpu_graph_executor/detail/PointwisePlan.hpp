// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <limits>
#include <memory>
#include <optional>
#include <vector>

#include <hipdnn_data_sdk/utilities/Tensor.hpp>
#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/GraphWrapper.hpp>
#include <hipdnn_flatbuffers_sdk/utilities/PointwiseValidation.hpp>
#include <hipdnn_test_sdk/utilities/FlatbufferDatatypeMapping.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/CpuReferenceNotApplicableError.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/detail/ComputeTypeTensor.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/detail/IGraphNodePlanBuilder.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/detail/IGraphNodePlanExecutor.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/detail/PlanUtils.hpp>
#include <hipdnn_test_sdk/utilities/detail/FlatbufferTensorAttributesUtils.hpp>
#include <hipdnn_test_sdk/utilities/pointwise/CpuDeviceExecutor.hpp>
#include <hipdnn_test_sdk/utilities/pointwise/CpuReferencePointwise.hpp>
#include <hipdnn_test_sdk/utilities/pointwise/UnaryOperationFunctors.hpp>
#include <hipdnn_test_sdk/utilities/reference_rules/PointwiseRules.hpp>

namespace hipdnn_test_sdk::detail
{

struct PointwiseParams
{
    PointwiseParams() = default;
    PointwiseParams(
        const hipdnn_flatbuffers_sdk::data_objects::PointwiseMode pointwiseMode,
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes* optionalIn0Attributes,
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes* optionalIn1Attributes,
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes* optionalIn2Attributes,
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& out0Attributes,
        std::optional<float> reluLowerClipLocal,
        std::optional<float> reluUpperClipLocal,
        std::optional<float> reluLowerClipSlopeLocal,
        std::optional<float> swishBetaLocal,
        std::optional<float> eluAlphaLocal,
        std::optional<float> softplusBetaLocal,
        std::optional<int64_t> axisLocal = std::nullopt,
        const hipdnn_flatbuffers_sdk::data_objects::DataType computeLocal
        = hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT)
        : out0Tensor(unpackTensorAttributes(out0Attributes))
        , mode(pointwiseMode)
        , reluLowerClip(reluLowerClipLocal)
        , reluUpperClip(reluUpperClipLocal)
        , reluLowerClipSlope(reluLowerClipSlopeLocal)
        , swishBeta(swishBetaLocal)
        , eluAlpha(eluAlphaLocal)
        , softplusBeta(softplusBetaLocal)
        , axis(axisLocal)
        , computeType(computeLocal)
    {
        if(optionalIn0Attributes != nullptr)
        {
            in0Tensor = unpackTensorAttributes(*optionalIn0Attributes);
        }
        if(optionalIn1Attributes != nullptr)
        {
            in1Tensor = unpackTensorAttributes(*optionalIn1Attributes);
        }
        if(optionalIn2Attributes != nullptr)
        {
            in2Tensor = unpackTensorAttributes(*optionalIn2Attributes);
        }
    }

    std::optional<hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT> in0Tensor;
    std::optional<hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT> in1Tensor;
    std::optional<hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT> in2Tensor;
    hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT out0Tensor;
    hipdnn_flatbuffers_sdk::data_objects::PointwiseMode mode;

    std::optional<float> reluLowerClip;
    std::optional<float> reluUpperClip;
    std::optional<float> reluLowerClipSlope;
    std::optional<float> swishBeta;
    std::optional<float> eluAlpha;
    std::optional<float> softplusBeta;
    std::optional<int64_t> axis;

    // The node's compute type: the arithmetic modes compute in it.
    hipdnn_flatbuffers_sdk::data_objects::DataType computeType
        = hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT;

    bool hasModeParameters() const
    {
        return reluLowerClip.has_value() || reluUpperClip.has_value()
               || reluLowerClipSlope.has_value() || swishBeta.has_value() || eluAlpha.has_value()
               || softplusBeta.has_value();
    }
};

/// An input operand as a compute-type tensor. A tensor operand is loaded like any other compute
/// operand (ComputeTypeTensor: used in place when it already has the compute type). A
/// pass-by-value scalar (baked, runtime with a default, or pure runtime) becomes a one-element
/// tensor that broadcasts like any other operand; it is rounded to the operand's own storage type
/// first, as a tensor of that type would hold it.
template <typename ComputeType>
class PointwiseOperand
{
public:
    PointwiseOperand(const hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT& attributes,
                     const std::unordered_map<int64_t, void*>& variantPack)
    {
        if(hipdnn_flatbuffers_sdk::utilities::isPassByValueTensor(attributes))
        {
            const auto scalar
                = hipdnn_flatbuffers_sdk::utilities::resolveScalarFromVariantPack<double>(
                    attributes, variantPack, "Pointwise scalar operand");
            _staged = std::make_unique<hipdnn_data_sdk::utilities::Tensor<ComputeType>>(
                std::vector<int64_t>{1});
            visitStorageType(attributes.data_type, [&](auto tag) {
                using StorageType = decltype(tag);
                _staged->fillWithValue(loadAs<ComputeType>(storeAs<StorageType>(scalar)));
            });
            return;
        }
        _loaded.emplace(
            ComputeTypeTensor<ComputeType>::load(attributes, variantPack.at(attributes.uid)));
    }

    PointwiseOperand(const PointwiseOperand&) = delete;
    PointwiseOperand& operator=(const PointwiseOperand&) = delete;

    const hipdnn_data_sdk::utilities::TensorBase<ComputeType>& tensor()
    {
        if(_staged != nullptr)
        {
            return *_staged;
        }
        return _loaded->tensor();
    }

private:
    std::unique_ptr<hipdnn_data_sdk::utilities::Tensor<ComputeType>> _staged;
    std::optional<ComputeTypeTensor<ComputeType>> _loaded;
};

// The tensor data types are read at run time. By mode class (reference_rules/PointwiseRules.hpp):
//
//  - ARITHMETIC: the operands are loaded into the node's compute type (FLOAT, DOUBLE, HALF or
//    BFLOAT16), the mode runs on those, and the result is stored in the output's own type.
//  - COMPARISON: the same, with the BOOLEAN output stored from the compute-typed 0 / 1 result,
//    except two INT32 inputs, which are compared as integers: converting them to the compute type
//    would make large values compare equal.
//  - LOGICAL, GEN_INDEX and SELECT have no compute step (a logical op reads bool, GEN_INDEX writes
//    INT32 indices that a FLOAT or HALF compute type could not hold exactly, and a select copies
//    an element unchanged, which an INT32 or BOOLEAN element would not survive through FLOAT).
//    They run on tensors of their own storage types.
class PointwisePlan : public IGraphNodePlanExecutor
{
public:
    explicit PointwisePlan(PointwiseParams&& params)
        : _params(std::move(params))
    {
    }

    std::vector<int64_t> getOutputTensorIds() const override
    {
        return {_params.out0Tensor.uid};
    }

    void execute(const std::unordered_map<int64_t, void*>& variantPack) override
    {
        using utilities::reference_rules::PointwiseModeClass;

        switch(utilities::reference_rules::pointwiseModeClass(_params.mode))
        {
        case PointwiseModeClass::ARITHMETIC:
            executeArithmetic(variantPack);
            return;
        case PointwiseModeClass::COMPARISON:
            executeComparison(variantPack);
            return;
        case PointwiseModeClass::LOGICAL:
            executeLogical(variantPack);
            return;
        case PointwiseModeClass::GEN_INDEX:
            executeGenIndex(variantPack);
            return;
        case PointwiseModeClass::SELECT:
            executeSelect(variantPack);
            return;
        case PointwiseModeClass::UNSUPPORTED:
        default:
            break;
        }
        throw std::runtime_error("Unsupported pointwise operation mode");
    }

private:
    const hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT& requireIn1() const
    {
        if(!_params.in1Tensor.has_value())
        {
            throw std::runtime_error("Binary pointwise operation requires in1 tensor");
        }
        return _params.in1Tensor.value();
    }

    // Parameters a mode does not consume are ignored; the frontend does not send them, as
    // cudnn-frontend does not. Only the arithmetic modes read them, and only when the node sets
    // one.
    void executeArithmetic(const std::unordered_map<int64_t, void*>& variantPack)
    {
        const bool binary = hipdnn_flatbuffers_sdk::utilities::isBinaryPointwiseMode(_params.mode);
        void* const outData = variantPack.at(_params.out0Tensor.uid);

        visitComputeType(_params.computeType, [&](auto computeTag) {
            using ComputeType = decltype(computeTag);

            PointwiseOperand<ComputeType> in0(_params.in0Tensor.value(), variantPack);
            auto out = ComputeTypeTensor<ComputeType>::output(_params.out0Tensor, outData);

            if(!binary)
            {
                using Reference
                    = utilities::CpuReferencePointwiseImpl<ComputeType, ComputeType, ComputeType>;
                if(_params.hasModeParameters())
                {
                    Reference::pointwiseCompute(
                        _params.mode,
                        out.tensor(),
                        in0.tensor(),
                        _params.reluLowerClip.value_or(0.0f),
                        _params.reluUpperClip.value_or(std::numeric_limits<float>::max()),
                        _params.reluLowerClipSlope.value_or(0.0f),
                        _params.swishBeta.value_or(1.0f),
                        _params.eluAlpha.value_or(1.0f),
                        _params.softplusBeta.value_or(1.0f));
                }
                else
                {
                    Reference::pointwiseCompute(_params.mode, out.tensor(), in0.tensor());
                }
            }
            else
            {
                using Reference = utilities::
                    CpuReferencePointwiseImpl<ComputeType, ComputeType, ComputeType, ComputeType>;
                PointwiseOperand<ComputeType> in1(requireIn1(), variantPack);
                if(_params.hasModeParameters())
                {
                    Reference::pointwiseCompute(
                        _params.mode,
                        out.tensor(),
                        in0.tensor(),
                        in1.tensor(),
                        _params.reluLowerClip.value_or(0.0f),
                        _params.reluUpperClip.value_or(std::numeric_limits<float>::max()),
                        _params.reluLowerClipSlope.value_or(0.0f),
                        _params.swishBeta.value_or(1.0f),
                        _params.eluAlpha.value_or(1.0f),
                        _params.softplusBeta.value_or(1.0f));
                }
                else
                {
                    Reference::pointwiseCompute(
                        _params.mode, out.tensor(), in0.tensor(), in1.tensor());
                }
            }

            out.store(_params.out0Tensor, outData);
        });
    }

    void executeComparison(const std::unordered_map<int64_t, void*>& variantPack)
    {
        using hipdnn_flatbuffers_sdk::data_objects::DataType;
        const auto& in1Attributes = requireIn1();
        void* const outData = variantPack.at(_params.out0Tensor.uid);

        if(_params.in0Tensor->data_type == DataType::INT32
           && in1Attributes.data_type == DataType::INT32)
        {
            // The compute type is not used: two integral inputs compare exactly as int64.
            const auto in0 = bindOperandOrScalar<int32_t>(_params.in0Tensor.value(), variantPack);
            const auto in1 = bindOperandOrScalar<int32_t>(in1Attributes, variantPack);
            const auto out = createShallowTensor<bool>(_params.out0Tensor, outData);
            utilities::CpuReferencePointwiseImpl<bool, float, int32_t, int32_t>::pointwiseCompute(
                _params.mode, *out, *in0, *in1);
            return;
        }

        visitComputeType(_params.computeType, [&](auto computeTag) {
            using ComputeType = decltype(computeTag);

            PointwiseOperand<ComputeType> in0(_params.in0Tensor.value(), variantPack);
            PointwiseOperand<ComputeType> in1(in1Attributes, variantPack);
            auto out = ComputeTypeTensor<ComputeType>::output(_params.out0Tensor, outData);

            utilities::CpuReferencePointwiseImpl<ComputeType,
                                                 ComputeType,
                                                 ComputeType,
                                                 ComputeType>::pointwiseCompute(_params.mode,
                                                                                out.tensor(),
                                                                                in0.tensor(),
                                                                                in1.tensor());

            out.store(_params.out0Tensor, outData);
        });
    }

    void executeLogical(const std::unordered_map<int64_t, void*>& variantPack)
    {
        void* const outData = variantPack.at(_params.out0Tensor.uid);
        const auto in0 = bindOperandOrScalar<bool>(_params.in0Tensor.value(), variantPack);
        const auto out = createShallowTensor<bool>(_params.out0Tensor, outData);

        // A logical op does not compute; FLOAT only names the type the functors are written for.
        if(hipdnn_flatbuffers_sdk::utilities::isUnaryPointwiseMode(_params.mode))
        {
            utilities::CpuReferencePointwiseImpl<bool, float, bool>::pointwiseCompute(
                _params.mode, *out, *in0);
            return;
        }

        const auto in1 = bindOperandOrScalar<bool>(requireIn1(), variantPack);
        utilities::CpuReferencePointwiseImpl<bool, float, bool, bool>::pointwiseCompute(
            _params.mode, *out, *in0, *in1);
    }

    void executeGenIndex(const std::unordered_map<int64_t, void*>& variantPack)
    {
        if(_params.out0Tensor.data_type != hipdnn_flatbuffers_sdk::data_objects::DataType::INT32)
        {
            throw utilities::CpuReferenceNotApplicableError(
                "GEN_INDEX writes an INT32 index tensor");
        }

        const auto out = createShallowTensor<int32_t>(_params.out0Tensor,
                                                      variantPack.at(_params.out0Tensor.uid));
        utilities::CpuReferencePointwiseImpl<int32_t, float>::pointwiseCompute(
            _params.mode, *out, _params.axis.value());
    }

    void executeSelect(const std::unordered_map<int64_t, void*>& variantPack)
    {
        if(!_params.in1Tensor.has_value() || !_params.in2Tensor.has_value())
        {
            throw std::runtime_error("Ternary pointwise operation requires in1 and in2 tensors");
        }
        const auto& in1Attributes = _params.in1Tensor.value();
        const auto& maskAttributes = _params.in2Tensor.value();
        if(maskAttributes.data_type != hipdnn_flatbuffers_sdk::data_objects::DataType::BOOLEAN)
        {
            throw std::runtime_error("Ternary pointwise masks must have BOOLEAN data type");
        }
        if(_params.in0Tensor->data_type != _params.out0Tensor.data_type
           || in1Attributes.data_type != _params.out0Tensor.data_type)
        {
            throw utilities::CpuReferenceNotApplicableError(
                "BINARY_SELECT needs both data operands in the output's data type");
        }

        void* const outData = variantPack.at(_params.out0Tensor.uid);
        // The elements are copied unchanged: the compute type is not used.
        visitStorageType(_params.out0Tensor.data_type, [&](auto tag) {
            using StorageType = decltype(tag);

            const auto in0
                = bindOperandOrScalar<StorageType>(_params.in0Tensor.value(), variantPack);
            const auto in1 = bindOperandOrScalar<StorageType>(in1Attributes, variantPack);
            const auto mask = bindOperandOrScalar<bool>(maskAttributes, variantPack);
            const auto out = createShallowTensor<StorageType>(_params.out0Tensor, outData);
            utilities::
                CpuReferencePointwiseImpl<StorageType, float, StorageType, StorageType, bool>::
                    pointwiseCompute(_params.mode, *out, *in0, *in1, *mask);
        });
    }

    PointwiseParams _params;
};

class PointwisePlanBuilder : public IGraphNodePlanBuilder
{
public:
    bool isApplicable(
        const hipdnn_flatbuffers_sdk::data_objects::Node& node,
        const std::unordered_map<int64_t,
                                 const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes*>&
            tensorMap) const override
    {
        const auto* nodeAttributes = node.attributes_as_PointwiseAttributes();
        if(nodeAttributes == nullptr)
        {
            return false;
        }

        // Check that the operation is implemented
        const auto mode = nodeAttributes->operation();
        const int arity = utilities::reference_rules::pointwiseArity(mode);
        if(arity < 0)
        {
            return false;
        }

        // Check required tensors exist
        CHECK_TENSOR_EXISTS(tensorMap, nodeAttributes->out_0_tensor_uid());

        // A unary mode needs in0, a binary mode needs in1 and a ternary one in1 and in2; a tensor the node names must exist
        // whatever the mode.
        if(arity >= 1)
        {
            CHECK_TENSOR_EXISTS(tensorMap, nodeAttributes->in_0_tensor_uid());
        }
        if(arity >= 2)
        {
            CHECK_OPTIONAL_TENSOR_EXISTS(tensorMap, nodeAttributes->in_1_tensor_uid());
        }
        if(arity == 3)
        {
            CHECK_OPTIONAL_TENSOR_EXISTS(tensorMap, nodeAttributes->in_2_tensor_uid());
        }
        for(const auto& optionalUid :
            {nodeAttributes->in_1_tensor_uid(), nodeAttributes->in_2_tensor_uid()})
        {
            if(optionalUid.has_value())
            {
                CHECK_TENSOR_EXISTS(tensorMap, *optionalUid);
            }
        }

        // The data types follow the shared rule
        if(!utilities::reference_rules::acceptsPointwise(
               mode, utilities::reference_rules::pointwiseDataTypes(node, tensorMap)))
        {
            return false;
        }

        if(hipdnn_flatbuffers_sdk::utilities::isGenIndexPointwiseMode(mode))
        {
            if(!nodeAttributes->axis_tensor_uid().has_value())
            {
                return false;
            }

            // axis_tensor_uid was misnamed and cannot be renamed again due to breaking changes. It is the value of axis itself, not a tensor UID.
            const int64_t axis = nodeAttributes->axis_tensor_uid().value();
            const auto* dims = tensorMap.at(nodeAttributes->out_0_tensor_uid())->dims();
            if(axis < 0 || dims == nullptr || static_cast<size_t>(axis) >= dims->size())
            {
                return false;
            }
        }

        CHECK_NO_RAGGED_TENSORS(tensorMap);

        // Every input must broadcast to the output shape
        std::vector<int64_t> inputUids = {nodeAttributes->in_0_tensor_uid()};
        for(const auto& optionalUid :
            {nodeAttributes->in_1_tensor_uid(), nodeAttributes->in_2_tensor_uid()})
        {
            if(optionalUid.has_value())
            {
                inputUids.push_back(optionalUid.value());
            }
        }
        const auto* outDims = tensorMap.at(nodeAttributes->out_0_tensor_uid())->dims();
        for(const auto uid : inputUids)
        {
            const auto* inDims = tensorMap.at(uid)->dims();
            if(inDims == nullptr || outDims == nullptr
               || !hipdnn_data_sdk::utilities::areDimensionsBroadcastCompatible(
                   std::vector<int64_t>(inDims->begin(), inDims->end()),
                   std::vector<int64_t>(outDims->begin(), outDims->end())))
            {
                return false;
            }
        }

        return true;
    }

    std::unique_ptr<IGraphNodePlanExecutor>
        buildNodePlan(const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph& graph,
                      const hipdnn_flatbuffers_sdk::data_objects::Node& node) const override
    {
        const auto* nodeAttributes = node.attributes_as_PointwiseAttributes();
        if(nodeAttributes == nullptr)
        {
            throw std::runtime_error("Node attributes are not of type PointwiseAttributes");
        }

        const auto& tensorMap = graph.getTensorMap();

        // Get required tensors
        const auto* out0Tensor = tensorMap.at(nodeAttributes->out_0_tensor_uid());

        // Get optional tensors
        const auto* in0Tensor = tensorMap.at(nodeAttributes->in_0_tensor_uid());
        const auto* in1Tensor = (nodeAttributes->in_1_tensor_uid().has_value()
                                     ? tensorMap.at(*nodeAttributes->in_1_tensor_uid())
                                     : nullptr);
        const auto* in2Tensor = (nodeAttributes->in_2_tensor_uid().has_value()
                                     ? tensorMap.at(*nodeAttributes->in_2_tensor_uid())
                                     : nullptr);

        return std::make_unique<PointwisePlan>(
            PointwiseParams(nodeAttributes->operation(),
                            in0Tensor,
                            in1Tensor,
                            in2Tensor,
                            *out0Tensor,
                            nodeAttributes->relu_lower_clip(),
                            nodeAttributes->relu_upper_clip(),
                            nodeAttributes->relu_lower_clip_slope(),
                            nodeAttributes->swish_beta(),
                            nodeAttributes->elu_alpha(),
                            nodeAttributes->softplus_beta(),
                            nodeAttributes->axis_tensor_uid(),
                            node.compute_data_type()));
    }
};

} // namespace hipdnn_test_sdk::detail
