// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <hipdnn-gpu-ref/GpuFpReferenceLayernorm.hpp>
#include <hipdnn_data_sdk/utilities/Constants.hpp>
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

struct GpuLayernormBwdParams
{
    GpuLayernormBwdParams() = default;
    GpuLayernormBwdParams(
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& dyAttributes,
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& xAttributes,
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& scaleAttributes,
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& dxAttributes,
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& dscaleAttributes,
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& dbiasAttributes,
        const int64_t normalizedDimCount,
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes* meanAttributes = nullptr,
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes* invVarianceAttributes
        = nullptr,
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes* epsilonAttributes = nullptr,
        const hipdnn_flatbuffers_sdk::data_objects::DataType computeType
        = hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT)
        : dyTensor(hipdnn_test_sdk::detail::unpackTensorAttributes(dyAttributes))
        , xTensor(hipdnn_test_sdk::detail::unpackTensorAttributes(xAttributes))
        , scaleTensor(hipdnn_test_sdk::detail::unpackTensorAttributes(scaleAttributes))
        , dxTensor(hipdnn_test_sdk::detail::unpackTensorAttributes(dxAttributes))
        , dscaleTensor(hipdnn_test_sdk::detail::unpackTensorAttributes(dscaleAttributes))
        , dbiasTensor(hipdnn_test_sdk::detail::unpackTensorAttributes(dbiasAttributes))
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
        , epsilonTensor(epsilonAttributes != nullptr
                            ? std::make_optional(hipdnn_test_sdk::detail::unpackTensorAttributes(
                                  *epsilonAttributes))
                            : std::nullopt)
        , computeType(computeType)
    {
    }

    hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT dyTensor;
    hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT xTensor;
    hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT scaleTensor;
    hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT dxTensor;
    hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT dscaleTensor;
    hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT dbiasTensor;
    int64_t normalizedDimCount;
    std::optional<hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT> meanTensor;
    std::optional<hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT> invVarianceTensor;
    std::optional<hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT> epsilonTensor;
    hipdnn_flatbuffers_sdk::data_objects::DataType computeType
        = hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT;
};

// The tensor data types are read at run time and passed to HipRTC as kernel defines; the
// kernel for a type combination is compiled the first time it is launched.
class GpuLayernormBwdPlan : public IGpuGraphNodePlanExecutor
{
public:
    explicit GpuLayernormBwdPlan(GpuLayernormBwdParams&& params)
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

        const auto dy = operandOf(_params.dyTensor);
        const auto x = operandOf(_params.xTensor);
        const auto scale = operandOf(_params.scaleTensor);
        const auto dx = operandOf(_params.dxTensor);
        const auto dscale = operandOf(_params.dscaleTensor);
        const auto dbias = operandOf(_params.dbiasTensor);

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
        double epsilon = hipdnn_data_sdk::utilities::LAYERNORM_DEFAULT_EPSILON;
        if(_params.epsilonTensor.has_value())
        {
            epsilon
                = resolveDoubleScalarOperand(_params.epsilonTensor.value(), variantPack, "Epsilon");
        }

        // The kernel needs the statistics' type even when the node carries neither
        const auto types
            = hipdnn_test_sdk::utilities::reference_rules::resolveLayernormBwdDataTypes(
                {_params.dyTensor.data_type,
                 _params.xTensor.data_type,
                 _params.scaleTensor.data_type,
                 _params.dxTensor.data_type,
                 _params.dscaleTensor.data_type,
                 _params.dbiasTensor.data_type,
                 _params.meanTensor.has_value()
                     ? _params.meanTensor->data_type
                     : hipdnn_flatbuffers_sdk::data_objects::DataType::UNSET,
                 _params.invVarianceTensor.has_value()
                     ? _params.invVarianceTensor->data_type
                     : hipdnn_flatbuffers_sdk::data_objects::DataType::UNSET,
                 _params.computeType});

        hipdnn_gpu_ref::GpuFpReferenceLayernorm::bprop(
            dy,
            x,
            scale,
            dx,
            dscale,
            dbias,
            mean.has_value() ? &mean.value() : nullptr,
            invVariance.has_value() ? &invVariance.value() : nullptr,
            types.mean,
            types.compute,
            epsilon,
            _params.normalizedDimCount);
    }

private:
    GpuLayernormBwdParams _params;
};

class GpuLayernormBwdPlanBuilder : public IGpuGraphNodePlanBuilder
{
public:
    bool isApplicable(
        const hipdnn_flatbuffers_sdk::data_objects::Node& node,
        const std::unordered_map<int64_t,
                                 const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes*>&
            tensorMap) const override
    {
        const auto* nodeAttributes = node.attributes_as_LayernormBackwardAttributes();
        if(nodeAttributes == nullptr)
        {
            return false;
        }

        std::vector<int64_t> nonScalarOperandUids = {nodeAttributes->dy_tensor_uid(),
                                                     nodeAttributes->x_tensor_uid(),
                                                     nodeAttributes->scale_tensor_uid(),
                                                     nodeAttributes->dx_tensor_uid(),
                                                     nodeAttributes->dscale_tensor_uid(),
                                                     nodeAttributes->dbias_tensor_uid()};

        CHECK_TENSOR_EXISTS(tensorMap, nodeAttributes->dy_tensor_uid());
        CHECK_TENSOR_EXISTS(tensorMap, nodeAttributes->x_tensor_uid());
        CHECK_TENSOR_EXISTS(tensorMap, nodeAttributes->scale_tensor_uid());
        CHECK_TENSOR_EXISTS(tensorMap, nodeAttributes->dx_tensor_uid());
        CHECK_TENSOR_EXISTS(tensorMap, nodeAttributes->dscale_tensor_uid());
        CHECK_TENSOR_EXISTS(tensorMap, nodeAttributes->dbias_tensor_uid());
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
        if(nodeAttributes->epsilon_tensor_uid().has_value())
        {
            CHECK_TENSOR_EXISTS(tensorMap, nodeAttributes->epsilon_tensor_uid().value());
        }

        if(!hipdnn_test_sdk::utilities::reference_rules::acceptsLayernormBwd(
               hipdnn_test_sdk::utilities::reference_rules::resolveLayernormBwdDataTypes(
                   hipdnn_test_sdk::utilities::reference_rules::layernormBwdDataTypes(node,
                                                                                      tensorMap))))
        {
            return false;
        }

        CHECK_NO_RAGGED_TENSORS(tensorMap);

        if(nodeAttributes->epsilon_tensor_uid().has_value()
           && !isApplicableScalarOperand(
               tensorMap.at(nodeAttributes->epsilon_tensor_uid().value())))
        {
            return false;
        }

        if(anyNonScalarOperandIsPassByValue(tensorMap, nonScalarOperandUids))
        {
            return false;
        }

        const auto* dyAttr = tensorMap.at(nodeAttributes->dy_tensor_uid());
        const auto* xAttr = tensorMap.at(nodeAttributes->x_tensor_uid());
        const auto* scaleAttr = tensorMap.at(nodeAttributes->scale_tensor_uid());
        const auto* dxAttr = tensorMap.at(nodeAttributes->dx_tensor_uid());
        const auto* dscaleAttr = tensorMap.at(nodeAttributes->dscale_tensor_uid());
        const auto* dbiasAttr = tensorMap.at(nodeAttributes->dbias_tensor_uid());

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

        if(!validTensor(dyAttr) || !validTensor(xAttr) || !validTensor(scaleAttr)
           || !validTensor(dxAttr) || !validTensor(dscaleAttr) || !validTensor(dbiasAttr))
        {
            return false;
        }

        const auto dyDims = toVec(dyAttr->dims());
        const auto xDims = toVec(xAttr->dims());
        const auto scaleDims = toVec(scaleAttr->dims());
        const auto dxDims = toVec(dxAttr->dims());
        const auto dscaleDims = toVec(dscaleAttr->dims());
        const auto dbiasDims = toVec(dbiasAttr->dims());

        const int64_t normDimCount = nodeAttributes->normalized_dim_count();
        if(normDimCount < 1 || normDimCount > static_cast<int64_t>(dyDims.size()))
        {
            return false;
        }
        if(xDims != dyDims || dxDims != dyDims || dscaleDims != scaleDims || dbiasDims != scaleDims
           || !hipdnn_gpu_ref::detail::isValidLayernormAffineDims(dyDims, scaleDims, normDimCount))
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
                   dyDims, toVec(meanAttr->dims()), normDimCount))
            {
                return false;
            }
        }
        if(nodeAttributes->inv_variance_tensor_uid().has_value())
        {
            invVarAttr = tensorMap.at(nodeAttributes->inv_variance_tensor_uid().value());
            if(!validTensor(invVarAttr)
               || !hipdnn_gpu_ref::detail::isValidLayernormStatDims(
                   dyDims, toVec(invVarAttr->dims()), normDimCount))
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
        const auto* nodeAttributes = node.attributes_as_LayernormBackwardAttributes();
        if(nodeAttributes == nullptr)
        {
            throw std::runtime_error("Node attributes are not of type LayernormBackwardAttributes");
        }

        const auto& tensorMap = graph.getTensorMap();
        GpuLayernormBwdParams params(
            *tensorMap.at(nodeAttributes->dy_tensor_uid()),
            *tensorMap.at(nodeAttributes->x_tensor_uid()),
            *tensorMap.at(nodeAttributes->scale_tensor_uid()),
            *tensorMap.at(nodeAttributes->dx_tensor_uid()),
            *tensorMap.at(nodeAttributes->dscale_tensor_uid()),
            *tensorMap.at(nodeAttributes->dbias_tensor_uid()),
            nodeAttributes->normalized_dim_count(),
            nodeAttributes->mean_tensor_uid().has_value()
                ? tensorMap.at(nodeAttributes->mean_tensor_uid().value())
                : nullptr,
            nodeAttributes->inv_variance_tensor_uid().has_value()
                ? tensorMap.at(nodeAttributes->inv_variance_tensor_uid().value())
                : nullptr,
            nodeAttributes->epsilon_tensor_uid().has_value()
                ? tensorMap.at(nodeAttributes->epsilon_tensor_uid().value())
                : nullptr,
            node.compute_data_type());

        return std::make_unique<GpuLayernormBwdPlan>(std::move(params));
    }
};

} // namespace hipdnn_integration_tests::gpu_graph_executor::detail
