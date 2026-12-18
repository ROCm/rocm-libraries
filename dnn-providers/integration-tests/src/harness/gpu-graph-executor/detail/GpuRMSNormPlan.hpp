// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <hipdnn-gpu-ref/GpuFpReferenceRMSNorm.hpp>
#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/rmsnorm_attributes_generated.h>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/FlatbufferTypeHelpers.hpp>
#include <hipdnn_flatbuffers_sdk/utilities/FlatbufferUtils.hpp>
#include <hipdnn_plugin_sdk/RuntimePassByValue.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/detail/PlanUtils.hpp>
#include <hipdnn_test_sdk/utilities/detail/FlatbufferTensorAttributesUtils.hpp>
#include <hipdnn_test_sdk/utilities/reference_rules/RMSNormRules.hpp>
#include <optional>

#include "GpuScalarOperand.hpp"
#include "IGpuGraphNodePlanBuilder.hpp"
#include "IGpuGraphNodePlanExecutor.hpp"

namespace hipdnn_integration_tests::gpu_graph_executor::detail
{

// ===========================================================================
// GPU RMSNorm forward and backward plans
// ===========================================================================

struct GpuRMSNormFwdParams
{
    GpuRMSNormFwdParams() = default;
    GpuRMSNormFwdParams(
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& inputAttributes,
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& scaleAttributes,
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& outputAttributes,
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& epsilonAttributes,
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes* invRmsAttributes = nullptr,
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes* biasAttributes = nullptr,
        const hipdnn_flatbuffers_sdk::data_objects::DataType computeType
        = hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT)
        : inputTensor(hipdnn_test_sdk::detail::unpackTensorAttributes(inputAttributes))
        , scaleTensor(hipdnn_test_sdk::detail::unpackTensorAttributes(scaleAttributes))
        , outputTensor(hipdnn_test_sdk::detail::unpackTensorAttributes(outputAttributes))
        , epsilonTensor(hipdnn_test_sdk::detail::unpackTensorAttributes(epsilonAttributes))
        , invRmsTensor(invRmsAttributes != nullptr
                           ? std::make_optional(
                                 hipdnn_test_sdk::detail::unpackTensorAttributes(*invRmsAttributes))
                           : std::nullopt)
        , biasTensor(biasAttributes != nullptr
                         ? std::make_optional(
                               hipdnn_test_sdk::detail::unpackTensorAttributes(*biasAttributes))
                         : std::nullopt)
        , computeType(computeType)
    {
    }

    hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT inputTensor;
    hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT scaleTensor;
    hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT outputTensor;
    hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT epsilonTensor;
    std::optional<hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT> invRmsTensor;
    std::optional<hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT> biasTensor;
    hipdnn_flatbuffers_sdk::data_objects::DataType computeType
        = hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT;
};

struct GpuRMSNormBwdParams
{
    GpuRMSNormBwdParams() = default;
    GpuRMSNormBwdParams(
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& gradOutputAttributes,
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& inputAttributes,
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& scaleAttributes,
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& invRmsAttributes,
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& gradInputAttributes,
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& gradScaleAttributes,
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes* gradBiasAttributes = nullptr,
        const hipdnn_flatbuffers_sdk::data_objects::DataType computeType
        = hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT)
        : gradOutputTensor(hipdnn_test_sdk::detail::unpackTensorAttributes(gradOutputAttributes))
        , inputTensor(hipdnn_test_sdk::detail::unpackTensorAttributes(inputAttributes))
        , scaleTensor(hipdnn_test_sdk::detail::unpackTensorAttributes(scaleAttributes))
        , invRmsTensor(hipdnn_test_sdk::detail::unpackTensorAttributes(invRmsAttributes))
        , gradInputTensor(hipdnn_test_sdk::detail::unpackTensorAttributes(gradInputAttributes))
        , gradScaleTensor(hipdnn_test_sdk::detail::unpackTensorAttributes(gradScaleAttributes))
        , gradBiasTensor(gradBiasAttributes != nullptr
                             ? std::make_optional(hipdnn_test_sdk::detail::unpackTensorAttributes(
                                   *gradBiasAttributes))
                             : std::nullopt)
        , computeType(computeType)
    {
    }

    hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT gradOutputTensor;
    hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT inputTensor;
    hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT scaleTensor;
    hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT invRmsTensor;
    hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT gradInputTensor;
    hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT gradScaleTensor;
    std::optional<hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT> gradBiasTensor;
    hipdnn_flatbuffers_sdk::data_objects::DataType computeType
        = hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT;
};

// The tensor data types are read at run time and passed to HipRTC as kernel defines; the
// kernel for a type combination is compiled the first time it is launched.
class GpuRMSNormFwdPlan : public IGpuGraphNodePlanExecutor
{
public:
    explicit GpuRMSNormFwdPlan(GpuRMSNormFwdParams&& params)
        : _params(std::move(params))
    {
    }

    void execute(const std::unordered_map<int64_t, void*>& variantPack) override
    {
        using Operand = hipdnn_gpu_ref::GpuFpReferenceRMSNorm::Operand;

        const auto operandOf
            = [&](const hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT& tensor) {
                  return Operand{
                      tensor.data_type, variantPack.at(tensor.uid), &tensor.dims, &tensor.strides};
              };

        const auto input = operandOf(_params.inputTensor);
        const auto scale = operandOf(_params.scaleTensor);
        const auto output = operandOf(_params.outputTensor);
        const auto epsilonValue
            = resolveDoubleScalarOperand(_params.epsilonTensor, variantPack, "Epsilon");

        std::optional<Operand> invRms;
        if(_params.invRmsTensor.has_value())
        {
            invRms = operandOf(_params.invRmsTensor.value());
        }
        std::optional<Operand> bias;
        if(_params.biasTensor.has_value())
        {
            bias = operandOf(_params.biasTensor.value());
        }

        hipdnn_gpu_ref::GpuFpReferenceRMSNorm::fprop(input,
                                                     scale,
                                                     output,
                                                     invRms.has_value() ? &invRms.value() : nullptr,
                                                     bias.has_value() ? &bias.value() : nullptr,
                                                     _params.computeType,
                                                     epsilonValue);
    }

private:
    GpuRMSNormFwdParams _params;
};

class GpuRMSNormBwdPlan : public IGpuGraphNodePlanExecutor
{
public:
    explicit GpuRMSNormBwdPlan(GpuRMSNormBwdParams&& params)
        : _params(std::move(params))
    {
    }

    void execute(const std::unordered_map<int64_t, void*>& variantPack) override
    {
        using Operand = hipdnn_gpu_ref::GpuFpReferenceRMSNorm::Operand;

        const auto operandOf
            = [&](const hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT& tensor) {
                  return Operand{
                      tensor.data_type, variantPack.at(tensor.uid), &tensor.dims, &tensor.strides};
              };

        const auto gradOutput = operandOf(_params.gradOutputTensor);
        const auto input = operandOf(_params.inputTensor);
        const auto scale = operandOf(_params.scaleTensor);
        const auto invRms = operandOf(_params.invRmsTensor);
        const auto gradInput = operandOf(_params.gradInputTensor);
        const auto gradScale = operandOf(_params.gradScaleTensor);

        std::optional<Operand> gradBias;
        if(_params.gradBiasTensor.has_value())
        {
            gradBias = operandOf(_params.gradBiasTensor.value());
        }

        hipdnn_gpu_ref::GpuFpReferenceRMSNorm::bprop(gradOutput,
                                                     input,
                                                     scale,
                                                     invRms,
                                                     gradInput,
                                                     gradScale,
                                                     gradBias.has_value() ? &gradBias.value()
                                                                          : nullptr,
                                                     _params.computeType);
    }

private:
    GpuRMSNormBwdParams _params;
};

// ==========================================================================
// GPU RMSNorm forward and backward plan builders
// ==========================================================================

class GpuRMSNormFwdPlanBuilder : public IGpuGraphNodePlanBuilder
{
public:
    bool isApplicable(
        const hipdnn_flatbuffers_sdk::data_objects::Node& node,
        const std::unordered_map<int64_t,
                                 const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes*>&
            tensorMap) const override
    {
        const auto* nodeAttributes = node.attributes_as_RMSNormAttributes();
        if(nodeAttributes == nullptr)
        {
            return false;
        }

        CHECK_TENSOR_EXISTS(tensorMap, nodeAttributes->x_tensor_uid());
        CHECK_TENSOR_EXISTS(tensorMap, nodeAttributes->scale_tensor_uid());
        CHECK_TENSOR_EXISTS(tensorMap, nodeAttributes->y_tensor_uid());
        CHECK_TENSOR_EXISTS(tensorMap, nodeAttributes->epsilon_tensor_uid());

        std::vector<int64_t> nonScalarOperandUids = {nodeAttributes->x_tensor_uid(),
                                                     nodeAttributes->scale_tensor_uid(),
                                                     nodeAttributes->y_tensor_uid()};

        if(nodeAttributes->inv_rms_tensor_uid().has_value())
        {
            CHECK_TENSOR_EXISTS(tensorMap, nodeAttributes->inv_rms_tensor_uid().value());
            nonScalarOperandUids.push_back(nodeAttributes->inv_rms_tensor_uid().value());
        }

        if(nodeAttributes->bias_tensor_uid().has_value())
        {
            CHECK_TENSOR_EXISTS(tensorMap, nodeAttributes->bias_tensor_uid().value());
            nonScalarOperandUids.push_back(nodeAttributes->bias_tensor_uid().value());
        }

        if(!hipdnn_test_sdk::utilities::reference_rules::acceptsRMSNormFwd(
               hipdnn_test_sdk::utilities::reference_rules::resolveRMSNormFwdDataTypes(
                   hipdnn_test_sdk::utilities::reference_rules::rmsNormFwdDataTypes(node,
                                                                                    tensorMap))))
        {
            return false;
        }

        CHECK_NO_RAGGED_TENSORS(tensorMap);

        if(!isApplicableScalarOperand(tensorMap.at(nodeAttributes->epsilon_tensor_uid())))
        {
            return false;
        }

        if(anyNonScalarOperandIsPassByValue(tensorMap, nonScalarOperandUids))
        {
            return false;
        }

        const auto* xAttr = tensorMap.at(nodeAttributes->x_tensor_uid());
        const auto* scaleAttr = tensorMap.at(nodeAttributes->scale_tensor_uid());
        const auto* yAttr = tensorMap.at(nodeAttributes->y_tensor_uid());

        const auto toVec = [](const flatbuffers::Vector<int64_t>* vec) {
            return std::vector<int64_t>(vec->begin(), vec->end());
        };
        const auto validTensor
            = [&](const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes* t) {
                  if(t == nullptr || t->dims() == nullptr || t->strides() == nullptr)
                  {
                      return false;
                  }
                  const auto dims = toVec(t->dims());
                  const auto strides = toVec(t->strides());
                  return hipdnn_gpu_ref::detail::hasValidRMSNormDimsAndStrides(&dims, &strides);
              };

        if(!validTensor(xAttr) || !validTensor(scaleAttr) || !validTensor(yAttr))
        {
            return false;
        }

        const auto xDims = toVec(xAttr->dims());
        const auto scaleDims = toVec(scaleAttr->dims());
        const auto yDims = toVec(yAttr->dims());
        if(xDims.size() < 2 || yDims != xDims)
        {
            return false;
        }

        std::vector<int64_t> invRmsDims;
        const std::vector<int64_t>* invRmsDimsPtr = nullptr;
        if(nodeAttributes->inv_rms_tensor_uid().has_value())
        {
            const auto* invRmsAttr = tensorMap.at(nodeAttributes->inv_rms_tensor_uid().value());
            if(!validTensor(invRmsAttr))
            {
                return false;
            }
            invRmsDims = toVec(invRmsAttr->dims());
            invRmsDimsPtr = &invRmsDims;
        }

        if(!hipdnn_gpu_ref::detail::isValidRMSNormAffineAndInvRmsDims(
               xDims, scaleDims, invRmsDimsPtr))
        {
            return false;
        }

        if(nodeAttributes->bias_tensor_uid().has_value())
        {
            const auto* biasAttr = tensorMap.at(nodeAttributes->bias_tensor_uid().value());
            if(!validTensor(biasAttr) || toVec(biasAttr->dims()) != scaleDims)
            {
                return false;
            }
        }

        return true;
    }

    std::unique_ptr<IGpuGraphNodePlanExecutor>
        buildNodePlan(const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph& graph,
                      const hipdnn_flatbuffers_sdk::data_objects::Node& node) const override
    {
        const auto* nodeAttributes = node.attributes_as_RMSNormAttributes();
        if(nodeAttributes == nullptr)
        {
            throw std::runtime_error("Node attributes are not of type RMSNormAttributes");
        }

        const auto& tensorMap = graph.getTensorMap();
        GpuRMSNormFwdParams params(*tensorMap.at(nodeAttributes->x_tensor_uid()),
                                   *tensorMap.at(nodeAttributes->scale_tensor_uid()),
                                   *tensorMap.at(nodeAttributes->y_tensor_uid()),
                                   *tensorMap.at(nodeAttributes->epsilon_tensor_uid()),
                                   nodeAttributes->inv_rms_tensor_uid().has_value()
                                       ? tensorMap.at(nodeAttributes->inv_rms_tensor_uid().value())
                                       : nullptr,
                                   nodeAttributes->bias_tensor_uid().has_value()
                                       ? tensorMap.at(nodeAttributes->bias_tensor_uid().value())
                                       : nullptr,
                                   node.compute_data_type());

        return std::make_unique<GpuRMSNormFwdPlan>(std::move(params));
    }
};

class GpuRMSNormBwdPlanBuilder : public IGpuGraphNodePlanBuilder
{
public:
    bool isApplicable(
        const hipdnn_flatbuffers_sdk::data_objects::Node& node,
        const std::unordered_map<int64_t,
                                 const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes*>&
            tensorMap) const override
    {
        const auto* nodeAttributes = node.attributes_as_RMSNormBackwardAttributes();
        if(nodeAttributes == nullptr)
        {
            return false;
        }

        CHECK_TENSOR_EXISTS(tensorMap, nodeAttributes->dy_tensor_uid());
        CHECK_TENSOR_EXISTS(tensorMap, nodeAttributes->x_tensor_uid());
        CHECK_TENSOR_EXISTS(tensorMap, nodeAttributes->scale_tensor_uid());
        CHECK_TENSOR_EXISTS(tensorMap, nodeAttributes->inv_rms_tensor_uid());
        CHECK_TENSOR_EXISTS(tensorMap, nodeAttributes->dx_tensor_uid());
        CHECK_TENSOR_EXISTS(tensorMap, nodeAttributes->dscale_tensor_uid());

        std::vector<int64_t> operandUids = {nodeAttributes->dy_tensor_uid(),
                                            nodeAttributes->x_tensor_uid(),
                                            nodeAttributes->scale_tensor_uid(),
                                            nodeAttributes->inv_rms_tensor_uid(),
                                            nodeAttributes->dx_tensor_uid(),
                                            nodeAttributes->dscale_tensor_uid()};

        if(nodeAttributes->dbias_tensor_uid().has_value())
        {
            CHECK_TENSOR_EXISTS(tensorMap, nodeAttributes->dbias_tensor_uid().value());
            operandUids.push_back(nodeAttributes->dbias_tensor_uid().value());
        }

        if(!hipdnn_test_sdk::utilities::reference_rules::acceptsRMSNormBwd(
               hipdnn_test_sdk::utilities::reference_rules::resolveRMSNormBwdDataTypes(
                   hipdnn_test_sdk::utilities::reference_rules::rmsNormBwdDataTypes(node,
                                                                                    tensorMap))))
        {
            return false;
        }

        CHECK_NO_RAGGED_TENSORS(tensorMap);

        if(anyNonScalarOperandIsPassByValue(tensorMap, operandUids))
        {
            return false;
        }

        const auto* dyAttr = tensorMap.at(nodeAttributes->dy_tensor_uid());
        const auto* xAttr = tensorMap.at(nodeAttributes->x_tensor_uid());
        const auto* scaleAttr = tensorMap.at(nodeAttributes->scale_tensor_uid());
        const auto* invRmsAttr = tensorMap.at(nodeAttributes->inv_rms_tensor_uid());
        const auto* dxAttr = tensorMap.at(nodeAttributes->dx_tensor_uid());
        const auto* dscaleAttr = tensorMap.at(nodeAttributes->dscale_tensor_uid());

        const auto toVec = [](const flatbuffers::Vector<int64_t>* vec) {
            return std::vector<int64_t>(vec->begin(), vec->end());
        };
        const auto validTensor
            = [&](const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes* t) {
                  if(t == nullptr || t->dims() == nullptr || t->strides() == nullptr)
                  {
                      return false;
                  }
                  const auto dims = toVec(t->dims());
                  const auto strides = toVec(t->strides());
                  return hipdnn_gpu_ref::detail::hasValidRMSNormDimsAndStrides(&dims, &strides);
              };

        if(!validTensor(dyAttr) || !validTensor(xAttr) || !validTensor(scaleAttr)
           || !validTensor(invRmsAttr) || !validTensor(dxAttr) || !validTensor(dscaleAttr))
        {
            return false;
        }

        const auto xDims = toVec(xAttr->dims());
        const auto dyDims = toVec(dyAttr->dims());
        const auto dxDims = toVec(dxAttr->dims());
        const auto scaleDims = toVec(scaleAttr->dims());
        const auto dscaleDims = toVec(dscaleAttr->dims());
        const auto invRmsDims = toVec(invRmsAttr->dims());

        if(xDims.size() < 2 || dyDims != xDims || dxDims != xDims || dscaleDims != scaleDims)
        {
            return false;
        }

        if(!hipdnn_gpu_ref::detail::isValidRMSNormAffineAndInvRmsDims(
               xDims, scaleDims, &invRmsDims))
        {
            return false;
        }

        if(nodeAttributes->dbias_tensor_uid().has_value())
        {
            const auto* dbiasAttr = tensorMap.at(nodeAttributes->dbias_tensor_uid().value());
            if(!validTensor(dbiasAttr) || toVec(dbiasAttr->dims()) != scaleDims)
            {
                return false;
            }
        }

        return true;
    }

    std::unique_ptr<IGpuGraphNodePlanExecutor>
        buildNodePlan(const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph& graph,
                      const hipdnn_flatbuffers_sdk::data_objects::Node& node) const override
    {
        const auto* nodeAttributes = node.attributes_as_RMSNormBackwardAttributes();
        if(nodeAttributes == nullptr)
        {
            throw std::runtime_error("Node attributes are not of type RMSNormBackwardAttributes");
        }

        const auto& tensorMap = graph.getTensorMap();
        GpuRMSNormBwdParams params(*tensorMap.at(nodeAttributes->dy_tensor_uid()),
                                   *tensorMap.at(nodeAttributes->x_tensor_uid()),
                                   *tensorMap.at(nodeAttributes->scale_tensor_uid()),
                                   *tensorMap.at(nodeAttributes->inv_rms_tensor_uid()),
                                   *tensorMap.at(nodeAttributes->dx_tensor_uid()),
                                   *tensorMap.at(nodeAttributes->dscale_tensor_uid()),
                                   nodeAttributes->dbias_tensor_uid().has_value()
                                       ? tensorMap.at(nodeAttributes->dbias_tensor_uid().value())
                                       : nullptr,
                                   node.compute_data_type());

        return std::make_unique<GpuRMSNormBwdPlan>(std::move(params));
    }
};

} // namespace hipdnn_integration_tests::gpu_graph_executor::detail
