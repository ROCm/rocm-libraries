// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <array>
#include <hipdnn-gpu-ref/GpuFpReferenceBatchnorm.hpp>
#include <hipdnn_flatbuffers_sdk/data_objects/batchnorm_attributes_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/FlatbufferTypeHelpers.hpp>
#include <hipdnn_flatbuffers_sdk/utilities/FlatbufferUtils.hpp>
#include <hipdnn_plugin_sdk/RuntimePassByValue.hpp>
#include <hipdnn_test_sdk/utilities/FlatbufferDatatypeMapping.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/detail/PlanUtils.hpp>
#include <hipdnn_test_sdk/utilities/detail/FlatbufferTensorAttributesUtils.hpp>
#include <hipdnn_test_sdk/utilities/reference_rules/BatchnormRules.hpp>
#include <optional>
#include <vector>

#include "GpuBatchnormDeviceTensor.hpp"
#include "GpuScalarOperand.hpp"
#include "IGpuGraphNodePlanBuilder.hpp"
#include "IGpuGraphNodePlanExecutor.hpp"

namespace hipdnn_integration_tests::gpu_graph_executor::detail
{

struct GpuBatchnormFwdTrainParams
{
    GpuBatchnormFwdTrainParams() = default;
    GpuBatchnormFwdTrainParams(
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& inputAttributes,
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& scaleAttributes,
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& biasAttributes,
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& outputAttributes,
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& epsilonAttributes,
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& momentumAttributes,
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes* meanAttributes = nullptr,
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes* invVarianceAttributes
        = nullptr,
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes* prevRunningMeanAttributes
        = nullptr,
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes* prevRunningVarianceAttributes
        = nullptr,
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes* nextRunningMeanAttributes
        = nullptr,
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes* nextRunningVarianceAttributes
        = nullptr,
        const hipdnn_flatbuffers_sdk::data_objects::DataType computeDataType
        = hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT)
        : inputTensor(hipdnn_test_sdk::detail::unpackTensorAttributes(inputAttributes))
        , scaleTensor(hipdnn_test_sdk::detail::unpackTensorAttributes(scaleAttributes))
        , biasTensor(hipdnn_test_sdk::detail::unpackTensorAttributes(biasAttributes))
        , outputTensor(hipdnn_test_sdk::detail::unpackTensorAttributes(outputAttributes))
        , epsilonTensor(hipdnn_test_sdk::detail::unpackTensorAttributes(epsilonAttributes))
        , momentumTensor(hipdnn_test_sdk::detail::unpackTensorAttributes(momentumAttributes))
        , meanTensor(meanAttributes != nullptr
                         ? std::make_optional(
                               hipdnn_test_sdk::detail::unpackTensorAttributes(*meanAttributes))
                         : std::nullopt)
        , invVarianceTensor(
              invVarianceAttributes != nullptr
                  ? std::make_optional(
                        hipdnn_test_sdk::detail::unpackTensorAttributes(*invVarianceAttributes))
                  : std::nullopt)
        , prevRunningMeanTensor(
              prevRunningMeanAttributes != nullptr
                  ? std::make_optional(
                        hipdnn_test_sdk::detail::unpackTensorAttributes(*prevRunningMeanAttributes))
                  : std::nullopt)
        , prevRunningVarianceTensor(
              prevRunningVarianceAttributes != nullptr
                  ? std::make_optional(hipdnn_test_sdk::detail::unpackTensorAttributes(
                        *prevRunningVarianceAttributes))
                  : std::nullopt)
        , nextRunningMeanTensor(
              nextRunningMeanAttributes != nullptr
                  ? std::make_optional(
                        hipdnn_test_sdk::detail::unpackTensorAttributes(*nextRunningMeanAttributes))
                  : std::nullopt)
        , nextRunningVarianceTensor(
              nextRunningVarianceAttributes != nullptr
                  ? std::make_optional(hipdnn_test_sdk::detail::unpackTensorAttributes(
                        *nextRunningVarianceAttributes))
                  : std::nullopt)
        , computeType(computeDataType)
    {
    }

    /// The data types the plan's tensors carry; a role the node does not carry is UNSET.
    hipdnn_test_sdk::utilities::reference_rules::BatchnormTrainDataTypes dataTypes() const
    {
        using hipdnn_flatbuffers_sdk::data_objects::DataType;
        const auto typeOf
            = [](const std::optional<hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT>&
                     tensor) { return tensor.has_value() ? tensor->data_type : DataType::UNSET; };
        return {inputTensor.data_type,
                scaleTensor.data_type,
                biasTensor.data_type,
                epsilonTensor.data_type,
                outputTensor.data_type,
                typeOf(meanTensor),
                typeOf(invVarianceTensor),
                momentumTensor.data_type,
                typeOf(prevRunningMeanTensor),
                typeOf(prevRunningVarianceTensor),
                typeOf(nextRunningMeanTensor),
                typeOf(nextRunningVarianceTensor),
                computeType};
    }

    hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT inputTensor;
    hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT scaleTensor;
    hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT biasTensor;
    hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT outputTensor;
    hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT epsilonTensor;
    hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT momentumTensor;
    std::optional<hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT> meanTensor;
    std::optional<hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT> invVarianceTensor;
    std::optional<hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT> prevRunningMeanTensor;
    std::optional<hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT>
        prevRunningVarianceTensor;
    std::optional<hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT> nextRunningMeanTensor;
    std::optional<hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT>
        nextRunningVarianceTensor;
    hipdnn_flatbuffers_sdk::data_objects::DataType computeType
        = hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT;
};

// The tensor data types are read at run time and passed to HipRTC as kernel defines; the
// kernel for a type combination is compiled the first time it is launched. The statistics
// tensors share one type, resolved by the shared rule (reference_rules/BatchnormRules.hpp).
class GpuBatchnormFwdTrainPlan : public IGpuGraphNodePlanExecutor
{
public:
    explicit GpuBatchnormFwdTrainPlan(GpuBatchnormFwdTrainParams&& params)
        : _params(std::move(params))
    {
    }

    void execute(const std::unordered_map<int64_t, void*>& variantPack) override
    {
        const auto types
            = hipdnn_test_sdk::utilities::reference_rules::resolveBatchnormTrainDataTypes(
                _params.dataTypes());

        const auto epsilonValue
            = resolveDoubleScalarOperand(_params.epsilonTensor, variantPack, "Epsilon");
        const auto momentumValue
            = resolveDoubleScalarOperand(_params.momentumTensor, variantPack, "Momentum");

        const auto meanTensor = optionalBatchnormDeviceTensor(variantPack, _params.meanTensor);
        const auto invVarianceTensor
            = optionalBatchnormDeviceTensor(variantPack, _params.invVarianceTensor);
        const auto prevRunningMeanTensor
            = optionalBatchnormDeviceTensor(variantPack, _params.prevRunningMeanTensor);
        const auto prevRunningVarianceTensor
            = optionalBatchnormDeviceTensor(variantPack, _params.prevRunningVarianceTensor);
        const auto nextRunningMeanTensor
            = optionalBatchnormDeviceTensor(variantPack, _params.nextRunningMeanTensor);
        const auto nextRunningVarianceTensor
            = optionalBatchnormDeviceTensor(variantPack, _params.nextRunningVarianceTensor);

        hipdnn_gpu_ref::GpuFpReferenceBatchnorm::fwdTraining(
            types.x,
            types.scale,
            types.mean,
            types.y,
            types.compute,
            batchnormDeviceTensor(variantPack, _params.inputTensor),
            batchnormDeviceTensor(variantPack, _params.scaleTensor),
            batchnormDeviceTensor(variantPack, _params.biasTensor),
            batchnormDeviceTensor(variantPack, _params.outputTensor),
            epsilonValue,
            momentumValue,
            batchnormOperandPointer(meanTensor),
            batchnormOperandPointer(invVarianceTensor),
            batchnormOperandPointer(prevRunningMeanTensor),
            batchnormOperandPointer(prevRunningVarianceTensor),
            batchnormOperandPointer(nextRunningMeanTensor),
            batchnormOperandPointer(nextRunningVarianceTensor));
    }

private:
    GpuBatchnormFwdTrainParams _params;
};

class GpuBatchnormFwdTrainPlanBuilder : public IGpuGraphNodePlanBuilder
{
public:
    bool isApplicable(
        const hipdnn_flatbuffers_sdk::data_objects::Node& node,
        const std::unordered_map<int64_t,
                                 const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes*>&
            tensorMap) const override
    {
        const auto* nodeAttributes = node.attributes_as_BatchnormAttributes();
        if(nodeAttributes == nullptr)
        {
            return false;
        }

        if(nodeAttributes->peer_stats_tensor_uid() != nullptr
           && !nodeAttributes->peer_stats_tensor_uid()->empty())
        {
            return false;
        }

        // momentum tensor is required for batchnorm forward training
        if(!nodeAttributes->momentum_tensor_uid().has_value())
        {
            return false;
        }

        // mean and inv_variance tensors must either both be present or both be absent
        if(nodeAttributes->mean_tensor_uid().has_value()
           != nodeAttributes->inv_variance_tensor_uid().has_value())
        {
            return false;
        }

        // running stat tensors must either all be present or all be absent
        if(nodeAttributes->prev_running_mean_tensor_uid().has_value()
               != nodeAttributes->prev_running_variance_tensor_uid().has_value()
           || nodeAttributes->prev_running_mean_tensor_uid().has_value()
                  != nodeAttributes->next_running_mean_tensor_uid().has_value()
           || nodeAttributes->prev_running_mean_tensor_uid().has_value()
                  != nodeAttributes->next_running_variance_tensor_uid().has_value())
        {
            return false;
        }

        CHECK_TENSOR_EXISTS(tensorMap, nodeAttributes->x_tensor_uid());
        CHECK_TENSOR_EXISTS(tensorMap, nodeAttributes->scale_tensor_uid());
        CHECK_TENSOR_EXISTS(tensorMap, nodeAttributes->bias_tensor_uid());
        CHECK_TENSOR_EXISTS(tensorMap, nodeAttributes->y_tensor_uid());
        CHECK_TENSOR_EXISTS(tensorMap, nodeAttributes->epsilon_tensor_uid());
        CHECK_TENSOR_EXISTS(tensorMap, nodeAttributes->momentum_tensor_uid().value());

        std::vector<int64_t> nonScalarOperandUids = {nodeAttributes->x_tensor_uid(),
                                                     nodeAttributes->scale_tensor_uid(),
                                                     nodeAttributes->bias_tensor_uid(),
                                                     nodeAttributes->y_tensor_uid()};

        // Every optional tensor the node names must be in the graph; the shared rule checks
        // their data types below.
        const std::array<std::optional<int64_t>, 6> optionalUids
            = {nodeAttributes->mean_tensor_uid(),
               nodeAttributes->inv_variance_tensor_uid(),
               nodeAttributes->prev_running_mean_tensor_uid(),
               nodeAttributes->prev_running_variance_tensor_uid(),
               nodeAttributes->next_running_mean_tensor_uid(),
               nodeAttributes->next_running_variance_tensor_uid()};
        for(const auto& optionalUid : optionalUids)
        {
            if(optionalUid.has_value())
            {
                CHECK_TENSOR_EXISTS(tensorMap, optionalUid.value());
                nonScalarOperandUids.push_back(optionalUid.value());
            }
        }

        if(!hipdnn_test_sdk::utilities::reference_rules::acceptsBatchnormTrain(
               hipdnn_test_sdk::utilities::reference_rules::batchnormTrainDataTypes(node,
                                                                                    tensorMap)))
        {
            return false;
        }

        CHECK_NO_RAGGED_TENSORS(tensorMap);

        if(!isApplicableScalarOperand(tensorMap.at(nodeAttributes->epsilon_tensor_uid()))
           || !isApplicableScalarOperand(
               tensorMap.at(nodeAttributes->momentum_tensor_uid().value())))
        {
            return false;
        }

        return !anyNonScalarOperandIsPassByValue(tensorMap, nonScalarOperandUids);
    }

    std::unique_ptr<IGpuGraphNodePlanExecutor>
        buildNodePlan(const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph& graph,
                      const hipdnn_flatbuffers_sdk::data_objects::Node& node) const override
    {
        const auto* nodeAttributes = node.attributes_as_BatchnormAttributes();
        if(nodeAttributes == nullptr)
        {
            throw std::runtime_error("Node attributes are not of type BatchnormAttributes");
        }

        if(!nodeAttributes->momentum_tensor_uid().has_value())
        {
            throw std::runtime_error(
                "Batchnorm forward training node is missing required momentum tensor");
        }

        const auto& tensorMap = graph.getTensorMap();
        GpuBatchnormFwdTrainParams params(
            *tensorMap.at(nodeAttributes->x_tensor_uid()),
            *tensorMap.at(nodeAttributes->scale_tensor_uid()),
            *tensorMap.at(nodeAttributes->bias_tensor_uid()),
            *tensorMap.at(nodeAttributes->y_tensor_uid()),
            *tensorMap.at(nodeAttributes->epsilon_tensor_uid()),
            *tensorMap.at(nodeAttributes->momentum_tensor_uid().value()),
            nodeAttributes->mean_tensor_uid().has_value()
                ? tensorMap.at(nodeAttributes->mean_tensor_uid().value())
                : nullptr,
            nodeAttributes->inv_variance_tensor_uid().has_value()
                ? tensorMap.at(nodeAttributes->inv_variance_tensor_uid().value())
                : nullptr,
            nodeAttributes->prev_running_mean_tensor_uid().has_value()
                ? tensorMap.at(nodeAttributes->prev_running_mean_tensor_uid().value())
                : nullptr,
            nodeAttributes->prev_running_variance_tensor_uid().has_value()
                ? tensorMap.at(nodeAttributes->prev_running_variance_tensor_uid().value())
                : nullptr,
            nodeAttributes->next_running_mean_tensor_uid().has_value()
                ? tensorMap.at(nodeAttributes->next_running_mean_tensor_uid().value())
                : nullptr,
            nodeAttributes->next_running_variance_tensor_uid().has_value()
                ? tensorMap.at(nodeAttributes->next_running_variance_tensor_uid().value())
                : nullptr,
            node.compute_data_type());

        return std::make_unique<GpuBatchnormFwdTrainPlan>(std::move(params));
    }
};

} // namespace hipdnn_integration_tests::gpu_graph_executor::detail
