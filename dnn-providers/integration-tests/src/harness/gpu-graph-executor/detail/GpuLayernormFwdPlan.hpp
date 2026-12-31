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
        const auto epsilon = hipdnn_flatbuffers_sdk::utilities::resolveDoubleScalarFromVariantPack(
            _params.epsilonTensor, variantPack, "Epsilon");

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

        std::vector<int64_t> operandUids = {nodeAttributes->x_tensor_uid(),
                                            nodeAttributes->scale_tensor_uid(),
                                            nodeAttributes->bias_tensor_uid(),
                                            nodeAttributes->y_tensor_uid(),
                                            nodeAttributes->epsilon_tensor_uid()};

        CHECK_TENSOR_EXISTS(tensorMap, nodeAttributes->x_tensor_uid());
        CHECK_TENSOR_EXISTS(tensorMap, nodeAttributes->scale_tensor_uid());
        CHECK_TENSOR_EXISTS(tensorMap, nodeAttributes->bias_tensor_uid());
        CHECK_TENSOR_EXISTS(tensorMap, nodeAttributes->y_tensor_uid());
        CHECK_TENSOR_EXISTS(tensorMap, nodeAttributes->epsilon_tensor_uid());
        if(nodeAttributes->mean_tensor_uid().has_value())
        {
            CHECK_TENSOR_EXISTS(tensorMap, nodeAttributes->mean_tensor_uid().value());
            operandUids.push_back(nodeAttributes->mean_tensor_uid().value());
        }
        if(nodeAttributes->inv_variance_tensor_uid().has_value())
        {
            CHECK_TENSOR_EXISTS(tensorMap, nodeAttributes->inv_variance_tensor_uid().value());
            operandUids.push_back(nodeAttributes->inv_variance_tensor_uid().value());
        }

        if(!hipdnn_test_sdk::utilities::reference_rules::acceptsLayernormFwd(
               hipdnn_test_sdk::utilities::reference_rules::resolveLayernormFwdDataTypes(
                   hipdnn_test_sdk::utilities::reference_rules::layernormFwdDataTypes(node,
                                                                                      tensorMap))))
        {
            return false;
        }

        CHECK_NO_RAGGED_TENSORS(tensorMap);

        return !anyOperandIsRuntimePassByValue(tensorMap, operandUids);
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
