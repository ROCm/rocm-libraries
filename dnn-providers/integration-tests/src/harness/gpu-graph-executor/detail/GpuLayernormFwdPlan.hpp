// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <hipdnn-gpu-ref/GpuFpReferenceLayernorm.hpp>
#include <hipdnn_flatbuffers_sdk/data_objects/data_types_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/tensor_attributes_generated.h>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/FlatbufferTypeHelpers.hpp>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/GraphWrapper.hpp>
#include <hipdnn_flatbuffers_sdk/utilities/FlatbufferUtils.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/detail/PlanUtils.hpp>
#include <hipdnn_test_sdk/utilities/detail/FlatbufferTensorAttributesUtils.hpp>
#include <hipdnn_test_sdk/utilities/reference_rules/LayernormRules.hpp>
#include <optional>
#include <stdexcept>
#include <unordered_map>

#include "GpuScalarOperand.hpp"
#include "IGpuGraphNodePlanBuilder.hpp"
#include "IGpuGraphNodePlanExecutor.hpp"

namespace hipdnn_integration_tests::gpu_graph_executor::detail
{

struct GpuLayernormFwdParams
{
    GpuLayernormFwdParams() = default;
    GpuLayernormFwdParams(
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& xAttributes,
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& yAttributes,
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& scaleAttributes,
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& biasAttributes,
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& epsilonAttributes,
        const int64_t normalizedDimCount,
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes* meanAttributes = nullptr,
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes* invVarianceAttributes
        = nullptr,
        const hipdnn_flatbuffers_sdk::data_objects::DataType computeType
        = hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT)
        : xTensor(hipdnn_test_sdk::detail::unpackTensorAttributes(xAttributes))
        , yTensor(hipdnn_test_sdk::detail::unpackTensorAttributes(yAttributes))
        , scaleTensor(hipdnn_test_sdk::detail::unpackTensorAttributes(scaleAttributes))
        , biasTensor(hipdnn_test_sdk::detail::unpackTensorAttributes(biasAttributes))
        , epsilonTensor(hipdnn_test_sdk::detail::unpackTensorAttributes(epsilonAttributes))
        , normalizedDimCount(normalizedDimCount)
        , meanTensor(meanAttributes != nullptr
                         ? std::make_optional(
                               hipdnn_test_sdk::detail::unpackTensorAttributes(*meanAttributes))
                         : std::nullopt)
        , invVarianceTensor(
              invVarianceAttributes != nullptr
                  ? std::make_optional(
                        hipdnn_test_sdk::detail::unpackTensorAttributes(*invVarianceAttributes))
                  : std::nullopt)
        , computeType(computeType)
    {
    }

    hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT xTensor;
    hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT yTensor;
    hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT scaleTensor;
    hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT biasTensor;
    hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT epsilonTensor;
    int64_t normalizedDimCount;
    std::optional<hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT> meanTensor;
    std::optional<hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT> invVarianceTensor;
    hipdnn_flatbuffers_sdk::data_objects::DataType computeType
        = hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT;
};

// The tensor data types are read at run time and passed to HipRTC as kernel defines; the
// kernel for a type combination is compiled the first time it is launched.
class GpuLayernormFwdPlan : public IGpuGraphNodePlanExecutor
{
public:
    explicit GpuLayernormFwdPlan(GpuLayernormFwdParams&& params)
        : _params(std::move(params))
    {
    }

    void execute(const std::unordered_map<int64_t, void*>& variantPack) override
    {
        using Operand = hipdnn_gpu_ref::GpuFpReferenceLayernorm::Operand;

        const auto operandOf
            = [&](const hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT& tensor) {
                  return Operand{
                      tensor.data_type, variantPack.at(tensor.uid), &tensor.dims, &tensor.strides};
              };

        const auto x = operandOf(_params.xTensor);
        const auto y = operandOf(_params.yTensor);
        const auto scale = operandOf(_params.scaleTensor);
        const auto bias = operandOf(_params.biasTensor);
        const auto epsilon
            = resolveDoubleScalarOperand(_params.epsilonTensor, variantPack, "Epsilon");

        std::optional<Operand> mean;
        if(_params.meanTensor.has_value())
        {
            mean = operandOf(_params.meanTensor.value());
        }
        std::optional<Operand> invVariance;
        if(_params.invVarianceTensor.has_value())
        {
            invVariance = operandOf(_params.invVarianceTensor.value());
        }

        // The kernel needs the statistics' type even when the node carries neither
        const auto types
            = hipdnn_test_sdk::utilities::reference_rules::resolveLayernormFwdDataTypes(
                {_params.xTensor.data_type,
                 _params.scaleTensor.data_type,
                 _params.biasTensor.data_type,
                 _params.yTensor.data_type,
                 _params.meanTensor.has_value()
                     ? _params.meanTensor->data_type
                     : hipdnn_flatbuffers_sdk::data_objects::DataType::UNSET,
                 _params.invVarianceTensor.has_value()
                     ? _params.invVarianceTensor->data_type
                     : hipdnn_flatbuffers_sdk::data_objects::DataType::UNSET,
                 _params.computeType});

        hipdnn_gpu_ref::GpuFpReferenceLayernorm::fprop(
            x,
            scale,
            bias,
            y,
            mean.has_value() ? &mean.value() : nullptr,
            invVariance.has_value() ? &invVariance.value() : nullptr,
            types.mean,
            types.compute,
            epsilon,
            _params.normalizedDimCount);
    }

private:
    GpuLayernormFwdParams _params;
};

class GpuLayernormFwdPlanBuilder : public IGpuGraphNodePlanBuilder
{
public:
    bool isApplicable(
        const hipdnn_flatbuffers_sdk::data_objects::Node& node,
        const std::unordered_map<int64_t,
                                 const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes*>&
            tensorMap) const override
    {
        const auto* nodeAttributes = node.attributes_as_LayernormAttributes();
        if(nodeAttributes == nullptr)
        {
            return false;
        }

        std::vector<int64_t> nonScalarOperandUids = {nodeAttributes->x_tensor_uid(),
                                                     nodeAttributes->scale_tensor_uid(),
                                                     nodeAttributes->bias_tensor_uid(),
                                                     nodeAttributes->y_tensor_uid()};

        CHECK_TENSOR_EXISTS(tensorMap, nodeAttributes->x_tensor_uid());
        CHECK_TENSOR_EXISTS(tensorMap, nodeAttributes->scale_tensor_uid());
        CHECK_TENSOR_EXISTS(tensorMap, nodeAttributes->bias_tensor_uid());
        CHECK_TENSOR_EXISTS(tensorMap, nodeAttributes->y_tensor_uid());
        CHECK_TENSOR_EXISTS(tensorMap, nodeAttributes->epsilon_tensor_uid());
        if(nodeAttributes->mean_tensor_uid().has_value())
        {
            CHECK_TENSOR_EXISTS(tensorMap, nodeAttributes->mean_tensor_uid().value());
            nonScalarOperandUids.push_back(nodeAttributes->mean_tensor_uid().value());
        }
        if(nodeAttributes->inv_variance_tensor_uid().has_value())
        {
            CHECK_TENSOR_EXISTS(tensorMap, nodeAttributes->inv_variance_tensor_uid().value());
            nonScalarOperandUids.push_back(nodeAttributes->inv_variance_tensor_uid().value());
        }

        if(!hipdnn_test_sdk::utilities::reference_rules::acceptsLayernormFwd(
               hipdnn_test_sdk::utilities::reference_rules::resolveLayernormFwdDataTypes(
                   hipdnn_test_sdk::utilities::reference_rules::layernormFwdDataTypes(node,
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
        const auto* yAttr = tensorMap.at(nodeAttributes->y_tensor_uid());
        const auto* scaleAttr = tensorMap.at(nodeAttributes->scale_tensor_uid());
        const auto* biasAttr = tensorMap.at(nodeAttributes->bias_tensor_uid());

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
                  return hipdnn_gpu_ref::detail::hasValidLayernormDimsAndStrides(&dims, &strides);
              };

        if(!validTensor(xAttr) || !validTensor(yAttr) || !validTensor(scaleAttr)
           || !validTensor(biasAttr))
        {
            return false;
        }

        const auto xDims = toVec(xAttr->dims());
        const auto yDims = toVec(yAttr->dims());
        const auto scaleDims = toVec(scaleAttr->dims());
        const auto biasDims = toVec(biasAttr->dims());

        const int64_t normDimCount = nodeAttributes->normalized_dim_count();
        if(normDimCount < 1 || normDimCount > static_cast<int64_t>(xDims.size()))
        {
            return false;
        }
        if(yDims != xDims || scaleDims != biasDims
           || !hipdnn_gpu_ref::detail::isValidLayernormAffineDims(xDims, scaleDims, normDimCount))
        {
            return false;
        }

        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes* meanAttr = nullptr;
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes* invVarAttr = nullptr;
        if(nodeAttributes->mean_tensor_uid().has_value())
        {
            meanAttr = tensorMap.at(nodeAttributes->mean_tensor_uid().value());
            if(!validTensor(meanAttr)
               || !hipdnn_gpu_ref::detail::isValidLayernormStatDims(
                   xDims, toVec(meanAttr->dims()), normDimCount))
            {
                return false;
            }
        }
        if(nodeAttributes->inv_variance_tensor_uid().has_value())
        {
            invVarAttr = tensorMap.at(nodeAttributes->inv_variance_tensor_uid().value());
            if(!validTensor(invVarAttr)
               || !hipdnn_gpu_ref::detail::isValidLayernormStatDims(
                   xDims, toVec(invVarAttr->dims()), normDimCount))
            {
                return false;
            }
        }
        if(meanAttr != nullptr && invVarAttr != nullptr
           && toVec(meanAttr->dims()) != toVec(invVarAttr->dims()))
        {
            return false;
        }

        return true;
    }

    std::unique_ptr<IGpuGraphNodePlanExecutor>
        buildNodePlan(const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph& graph,
                      const hipdnn_flatbuffers_sdk::data_objects::Node& node) const override
    {
        const auto* nodeAttributes = node.attributes_as_LayernormAttributes();
        if(nodeAttributes == nullptr)
        {
            throw std::runtime_error("Node attributes are not of type LayernormAttributes");
        }

        const auto& tensorMap = graph.getTensorMap();
        GpuLayernormFwdParams params(
            *tensorMap.at(nodeAttributes->x_tensor_uid()),
            *tensorMap.at(nodeAttributes->y_tensor_uid()),
            *tensorMap.at(nodeAttributes->scale_tensor_uid()),
            *tensorMap.at(nodeAttributes->bias_tensor_uid()),
            *tensorMap.at(nodeAttributes->epsilon_tensor_uid()),
            nodeAttributes->normalized_dim_count(),
            nodeAttributes->mean_tensor_uid().has_value()
                ? tensorMap.at(nodeAttributes->mean_tensor_uid().value())
                : nullptr,
            nodeAttributes->inv_variance_tensor_uid().has_value()
                ? tensorMap.at(nodeAttributes->inv_variance_tensor_uid().value())
                : nullptr,
            node.compute_data_type());

        return std::make_unique<GpuLayernormFwdPlan>(std::move(params));
    }
};

} // namespace hipdnn_integration_tests::gpu_graph_executor::detail
