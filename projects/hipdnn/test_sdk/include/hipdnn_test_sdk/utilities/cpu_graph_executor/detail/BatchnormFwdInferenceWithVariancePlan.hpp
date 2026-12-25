// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <functional>
#include <variant>

#include <hipdnn_data_sdk/utilities/Constants.hpp>
#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/GraphWrapper.hpp>
#include <hipdnn_flatbuffers_sdk/utilities/FlatbufferUtils.hpp>
#include <hipdnn_test_sdk/utilities/CpuFpReferenceBatchnorm.hpp>
#include <hipdnn_test_sdk/utilities/FlatbufferDatatypeMapping.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/detail/ComputeTypeTensor.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/detail/IGraphNodePlanBuilder.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/detail/IGraphNodePlanExecutor.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/detail/PlanUtils.hpp>
#include <hipdnn_test_sdk/utilities/detail/FlatbufferTensorAttributesUtils.hpp>
#include <hipdnn_test_sdk/utilities/reference_rules/BatchnormRules.hpp>

namespace hipdnn_test_sdk::detail
{

struct BatchnormFwdInferenceWithVarianceParams
{
    BatchnormFwdInferenceWithVarianceParams() = default;
    BatchnormFwdInferenceWithVarianceParams(
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& xAttributes,
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& yAttributes,
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& scaleAttributes,
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& biasAttributes,
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& meanAttributes,
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& varianceAttributes,
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& epsilonAttributes,
        const hipdnn_flatbuffers_sdk::data_objects::DataType computeDataType
        = hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT)
        : xTensor(unpackTensorAttributes(xAttributes))
        , yTensor(unpackTensorAttributes(yAttributes))
        , scaleTensor(unpackTensorAttributes(scaleAttributes))
        , biasTensor(unpackTensorAttributes(biasAttributes))
        , meanTensor(unpackTensorAttributes(meanAttributes))
        , varianceTensor(unpackTensorAttributes(varianceAttributes))
        , epsilonTensor(unpackTensorAttributes(epsilonAttributes))
        , computeType(computeDataType)
    {
    }

    hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT xTensor;
    hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT yTensor;
    hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT scaleTensor;
    hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT biasTensor;
    hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT meanTensor;
    hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT varianceTensor;
    hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT epsilonTensor;
    hipdnn_flatbuffers_sdk::data_objects::DataType computeType
        = hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT;
};

// The tensor data types are read at run time: every operand is loaded into a compute-type copy,
// the inference runs on those, and y is stored back in its own type.
class BatchnormFwdInferenceWithVariancePlan : public IGraphNodePlanExecutor
{
public:
    explicit BatchnormFwdInferenceWithVariancePlan(BatchnormFwdInferenceWithVarianceParams&& params)
        : _params(std::move(params))
    {
    }

    std::vector<int64_t> getOutputTensorIds() const override
    {
        return {_params.yTensor.uid};
    }

    void execute(const std::unordered_map<int64_t, void*>& variantPack) override
    {
        const double epsilonVal
            = hipdnn_flatbuffers_sdk::utilities::resolveDoubleScalarFromVariantPack(
                _params.epsilonTensor, variantPack, "Epsilon");

        visitComputeType(_params.computeType, [&](auto computeTag) {
            using ComputeType = decltype(computeTag);
            using Tensor = ComputeTypeTensor<ComputeType>;

            auto x = Tensor::load(_params.xTensor, variantPack.at(_params.xTensor.uid));
            auto scale = Tensor::load(_params.scaleTensor, variantPack.at(_params.scaleTensor.uid));
            auto bias = Tensor::load(_params.biasTensor, variantPack.at(_params.biasTensor.uid));
            auto mean = Tensor::load(_params.meanTensor, variantPack.at(_params.meanTensor.uid));
            auto variance
                = Tensor::load(_params.varianceTensor, variantPack.at(_params.varianceTensor.uid));
            auto y = Tensor::output(_params.yTensor, variantPack.at(_params.yTensor.uid));

            utilities::CpuFpReferenceBatchnorm::fwdInferenceWithVariance<ComputeType,
                                                                         ComputeType,
                                                                         ComputeType,
                                                                         ComputeType,
                                                                         ComputeType>(
                x.tensor(),
                scale.tensor(),
                bias.tensor(),
                mean.tensor(),
                variance.tensor(),
                y.tensor(),
                epsilonVal);

            y.store(_params.yTensor, variantPack.at(_params.yTensor.uid));
        });
    }

private:
    BatchnormFwdInferenceWithVarianceParams _params;
};

class BatchnormFwdInferenceWithVariancePlanBuilder : public IGraphNodePlanBuilder
{
public:
    bool isApplicable(
        const hipdnn_flatbuffers_sdk::data_objects::Node& node,
        const std::unordered_map<int64_t,
                                 const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes*>&
            tensorMap) const override
    {
        const auto* nodeAttributes = node.attributes_as_BatchnormInferenceAttributesVarianceExt();
        if(nodeAttributes == nullptr)
        {
            return false;
        }

        CHECK_TENSOR_EXISTS(tensorMap, nodeAttributes->x_tensor_uid());
        CHECK_TENSOR_EXISTS(tensorMap, nodeAttributes->y_tensor_uid());
        CHECK_TENSOR_EXISTS(tensorMap, nodeAttributes->scale_tensor_uid());
        CHECK_TENSOR_EXISTS(tensorMap, nodeAttributes->bias_tensor_uid());
        CHECK_TENSOR_EXISTS(tensorMap, nodeAttributes->mean_tensor_uid());
        CHECK_TENSOR_EXISTS(tensorMap, nodeAttributes->variance_tensor_uid());
        CHECK_TENSOR_EXISTS(tensorMap, nodeAttributes->epsilon_tensor_uid());

        if(!utilities::reference_rules::acceptsBatchnormInferenceVariance(
               utilities::reference_rules::batchnormInferenceVarianceDataTypes(node, tensorMap)))
        {
            return false;
        }

        CHECK_NO_RAGGED_TENSORS(tensorMap);

        return true;
    }

    std::unique_ptr<IGraphNodePlanExecutor>
        buildNodePlan(const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph& graph,
                      const hipdnn_flatbuffers_sdk::data_objects::Node& node) const override
    {
        const auto* nodeAttributes = node.attributes_as_BatchnormInferenceAttributesVarianceExt();
        if(nodeAttributes == nullptr)
        {
            throw std::runtime_error(
                "Node attributes are not of type BatchnormInferenceAttributesVarianceExt");
        }

        const auto& tensorMap = graph.getTensorMap();
        BatchnormFwdInferenceWithVarianceParams params(
            *tensorMap.at(nodeAttributes->x_tensor_uid()),
            *tensorMap.at(nodeAttributes->y_tensor_uid()),
            *tensorMap.at(nodeAttributes->scale_tensor_uid()),
            *tensorMap.at(nodeAttributes->bias_tensor_uid()),
            *tensorMap.at(nodeAttributes->mean_tensor_uid()),
            *tensorMap.at(nodeAttributes->variance_tensor_uid()),
            *tensorMap.at(nodeAttributes->epsilon_tensor_uid()),
            node.compute_data_type());

        return std::make_unique<BatchnormFwdInferenceWithVariancePlan>(std::move(params));
    }
};
} // namespace hipdnn_test_sdk::detail
