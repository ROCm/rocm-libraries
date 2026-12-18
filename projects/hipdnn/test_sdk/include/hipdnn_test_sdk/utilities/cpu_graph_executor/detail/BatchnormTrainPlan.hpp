// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <functional>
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
#include <optional>
#include <variant>

namespace hipdnn_test_sdk::detail
{

struct BatchnormTrainParams
{
    BatchnormTrainParams() = default;
    BatchnormTrainParams(
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& xAttributes,
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& scaleAttributes,
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& biasAttributes,
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& yAttributes,
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& epsilonAttributes,
        // Optional mean/variance tensors
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes* meanAttributes = nullptr,
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes* invVarianceAttributes
        = nullptr,
        // Optional running mean/variance tensors
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes* momentumAttributes = nullptr,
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
        : xTensor(unpackTensorAttributes(xAttributes))
        , scaleTensor(unpackTensorAttributes(scaleAttributes))
        , biasTensor(unpackTensorAttributes(biasAttributes))
        , epsilonTensor(unpackTensorAttributes(epsilonAttributes))
        , yTensor(unpackTensorAttributes(yAttributes))
        , meanTensor(meanAttributes != nullptr
                         ? std::make_optional(unpackTensorAttributes(*meanAttributes))
                         : std::nullopt)
        , invVarianceTensor(invVarianceAttributes != nullptr
                                ? std::make_optional(unpackTensorAttributes(*invVarianceAttributes))
                                : std::nullopt)
        , momentumTensor(momentumAttributes != nullptr
                             ? std::make_optional(unpackTensorAttributes(*momentumAttributes))
                             : std::nullopt)
        , prevRunningMeanTensor(
              prevRunningMeanAttributes != nullptr
                  ? std::make_optional(unpackTensorAttributes(*prevRunningMeanAttributes))
                  : std::nullopt)
        , prevRunningVarianceTensor(
              prevRunningVarianceAttributes != nullptr
                  ? std::make_optional(unpackTensorAttributes(*prevRunningVarianceAttributes))
                  : std::nullopt)
        , nextRunningMeanTensor(
              nextRunningMeanAttributes != nullptr
                  ? std::make_optional(unpackTensorAttributes(*nextRunningMeanAttributes))
                  : std::nullopt)
        , nextRunningVarianceTensor(
              nextRunningVarianceAttributes != nullptr
                  ? std::make_optional(unpackTensorAttributes(*nextRunningVarianceAttributes))
                  : std::nullopt)
        , computeType(computeDataType)
    {
    }

    hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT xTensor;
    hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT scaleTensor;
    hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT biasTensor;
    hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT epsilonTensor;
    hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT yTensor;
    std::optional<hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT> meanTensor;
    std::optional<hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT> invVarianceTensor;
    std::optional<hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT> momentumTensor;
    std::optional<hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT> prevRunningMeanTensor;
    std::optional<hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT>
        prevRunningVarianceTensor;
    std::optional<hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT> nextRunningMeanTensor;
    std::optional<hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT>
        nextRunningVarianceTensor;
    hipdnn_flatbuffers_sdk::data_objects::DataType computeType
        = hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT;
};

// The tensor data types are read at run time: every operand is loaded into a compute-type copy,
// the training runs on those in the node's compute type, and each output is stored back in its
// own type.
class BatchnormTrainPlan : public IGraphNodePlanExecutor
{
public:
    explicit BatchnormTrainPlan(BatchnormTrainParams&& params)
        : _params(std::move(params))
    {
    }

    std::vector<int64_t> getOutputTensorIds() const override
    {
        std::vector<int64_t> ids = {_params.yTensor.uid};
        if(_params.meanTensor.has_value())
        {
            ids.push_back(_params.meanTensor.value().uid);
        }
        if(_params.invVarianceTensor.has_value())
        {
            ids.push_back(_params.invVarianceTensor.value().uid);
        }
        if(_params.nextRunningMeanTensor.has_value())
        {
            ids.push_back(_params.nextRunningMeanTensor.value().uid);
        }
        if(_params.nextRunningVarianceTensor.has_value())
        {
            ids.push_back(_params.nextRunningVarianceTensor.value().uid);
        }
        return ids;
    }

    void execute(const std::unordered_map<int64_t, void*>& variantPack) override
    {
        // Extract epsilon from pass-by-value tensor (cast to double)
        const double epsilon
            = hipdnn_flatbuffers_sdk::utilities::resolveDoubleScalarFromVariantPack(
                _params.epsilonTensor, variantPack, "Epsilon");

        // Extract momentum from pass-by-value tensor if present (cast to double)
        double momentumValue = 0.1;
        if(_params.momentumTensor.has_value())
        {
            momentumValue = hipdnn_flatbuffers_sdk::utilities::resolveDoubleScalarFromVariantPack(
                _params.momentumTensor.value(), variantPack, "Momentum");
        }

        visitComputeType(_params.computeType, [&](auto computeTag) {
            using ComputeType = decltype(computeTag);
            using Tensor = ComputeTypeTensor<ComputeType>;
            using TensorView = hipdnn_data_sdk::utilities::TensorBase<ComputeType>;

            auto x = Tensor::load(_params.xTensor, variantPack.at(_params.xTensor.uid));
            auto scale = Tensor::load(_params.scaleTensor, variantPack.at(_params.scaleTensor.uid));
            auto bias = Tensor::load(_params.biasTensor, variantPack.at(_params.biasTensor.uid));
            auto y = Tensor::output(_params.yTensor, variantPack.at(_params.yTensor.uid));

            // Optional batch statistics tensors
            std::optional<Tensor> mean;
            std::optional<Tensor> invVariance;
            TensorView* meanPtr = nullptr;
            TensorView* invVariancePtr = nullptr;
            if(_params.meanTensor.has_value())
            {
                const auto& attributes = _params.meanTensor.value();
                mean.emplace(Tensor::output(attributes, variantPack.at(attributes.uid)));
                meanPtr = &mean->tensor();
            }
            if(_params.invVarianceTensor.has_value())
            {
                const auto& attributes = _params.invVarianceTensor.value();
                invVariance.emplace(Tensor::output(attributes, variantPack.at(attributes.uid)));
                invVariancePtr = &invVariance->tensor();
            }

            // Optional running statistics tensors
            std::optional<Tensor> prevRunningMean;
            std::optional<Tensor> prevRunningVariance;
            std::optional<Tensor> nextRunningMean;
            std::optional<Tensor> nextRunningVariance;
            const TensorView* prevRunningMeanPtr = nullptr;
            const TensorView* prevRunningVariancePtr = nullptr;
            TensorView* nextRunningMeanPtr = nullptr;
            TensorView* nextRunningVariancePtr = nullptr;
            if(_params.prevRunningMeanTensor.has_value())
            {
                const auto& attributes = _params.prevRunningMeanTensor.value();
                prevRunningMean.emplace(Tensor::load(attributes, variantPack.at(attributes.uid)));
                prevRunningMeanPtr = &prevRunningMean->tensor();
            }
            if(_params.prevRunningVarianceTensor.has_value())
            {
                const auto& attributes = _params.prevRunningVarianceTensor.value();
                prevRunningVariance.emplace(
                    Tensor::load(attributes, variantPack.at(attributes.uid)));
                prevRunningVariancePtr = &prevRunningVariance->tensor();
            }
            if(_params.nextRunningMeanTensor.has_value())
            {
                const auto& attributes = _params.nextRunningMeanTensor.value();
                nextRunningMean.emplace(Tensor::output(attributes, variantPack.at(attributes.uid)));
                nextRunningMeanPtr = &nextRunningMean->tensor();
            }
            if(_params.nextRunningVarianceTensor.has_value())
            {
                const auto& attributes = _params.nextRunningVarianceTensor.value();
                nextRunningVariance.emplace(
                    Tensor::output(attributes, variantPack.at(attributes.uid)));
                nextRunningVariancePtr = &nextRunningVariance->tensor();
            }

            utilities::CpuFpReferenceBatchnorm::
                fwdTraining<ComputeType, ComputeType, ComputeType, ComputeType, ComputeType>(
                    x.tensor(),
                    scale.tensor(),
                    bias.tensor(),
                    y.tensor(),
                    epsilon,
                    momentumValue,
                    meanPtr,
                    invVariancePtr,
                    prevRunningMeanPtr,
                    prevRunningVariancePtr,
                    nextRunningMeanPtr,
                    nextRunningVariancePtr);

            y.store(_params.yTensor, variantPack.at(_params.yTensor.uid));
            if(mean.has_value())
            {
                const auto& attributes = _params.meanTensor.value();
                mean->store(attributes, variantPack.at(attributes.uid));
            }
            if(invVariance.has_value())
            {
                const auto& attributes = _params.invVarianceTensor.value();
                invVariance->store(attributes, variantPack.at(attributes.uid));
            }
            if(nextRunningMean.has_value())
            {
                const auto& attributes = _params.nextRunningMeanTensor.value();
                nextRunningMean->store(attributes, variantPack.at(attributes.uid));
            }
            if(nextRunningVariance.has_value())
            {
                const auto& attributes = _params.nextRunningVarianceTensor.value();
                nextRunningVariance->store(attributes, variantPack.at(attributes.uid));
            }
        });
    }

private:
    BatchnormTrainParams _params;
};

class BatchnormTrainPlanBuilder : public IGraphNodePlanBuilder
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

        // Saved statistics must either both be present or both be absent.
        if(nodeAttributes->mean_tensor_uid().has_value()
           != nodeAttributes->inv_variance_tensor_uid().has_value())
        {
            return false;
        }

        // Running statistics must either all four be present or all four be absent.
        const bool hasPrevRunningMean = nodeAttributes->prev_running_mean_tensor_uid().has_value();
        if(hasPrevRunningMean != nodeAttributes->prev_running_variance_tensor_uid().has_value()
           || hasPrevRunningMean != nodeAttributes->next_running_mean_tensor_uid().has_value()
           || hasPrevRunningMean != nodeAttributes->next_running_variance_tensor_uid().has_value())
        {
            return false;
        }

        // Check required tensors
        CHECK_TENSOR_EXISTS(tensorMap, nodeAttributes->x_tensor_uid());
        CHECK_TENSOR_EXISTS(tensorMap, nodeAttributes->scale_tensor_uid());
        CHECK_TENSOR_EXISTS(tensorMap, nodeAttributes->bias_tensor_uid());
        CHECK_TENSOR_EXISTS(tensorMap, nodeAttributes->y_tensor_uid());
        CHECK_TENSOR_EXISTS(tensorMap, nodeAttributes->epsilon_tensor_uid());

        // Non-scalar required operands must not be pass-by-value (epsilon and momentum ARE scalars
        // and continue accepting pass-by-value).
        for(const auto uid : {nodeAttributes->x_tensor_uid(),
                              nodeAttributes->scale_tensor_uid(),
                              nodeAttributes->bias_tensor_uid(),
                              nodeAttributes->y_tensor_uid()})
        {
            if(hipdnn_flatbuffers_sdk::utilities::isPassByValueTensor(tensorMap.at(uid)))
            {
                return false;
            }
        }

        // Every optional tensor the node names must be in the graph. Non-scalar optional operands
        // must not be pass-by-value; momentum can be any type (it is cast to double during
        // extraction).
        if(const auto momentumUid = nodeAttributes->momentum_tensor_uid(); momentumUid.has_value())
        {
            CHECK_TENSOR_EXISTS(tensorMap, *momentumUid);
        }
        for(const auto& optUid : {nodeAttributes->mean_tensor_uid(),
                                  nodeAttributes->inv_variance_tensor_uid(),
                                  nodeAttributes->prev_running_mean_tensor_uid(),
                                  nodeAttributes->prev_running_variance_tensor_uid(),
                                  nodeAttributes->next_running_mean_tensor_uid(),
                                  nodeAttributes->next_running_variance_tensor_uid()})
        {
            if(optUid.has_value())
            {
                CHECK_TENSOR_EXISTS(tensorMap, *optUid);
                if(hipdnn_flatbuffers_sdk::utilities::isPassByValueTensor(tensorMap.at(*optUid)))
                {
                    return false;
                }
            }
        }

        const auto* xTensor = tensorMap.at(nodeAttributes->x_tensor_uid());
        if(xTensor->dims() == nullptr || xTensor->dims()->size() < 2)
        {
            return false;
        }
        for(const auto dim : *xTensor->dims())
        {
            if(dim <= 0)
            {
                return false;
            }
        }

        if(!utilities::reference_rules::acceptsBatchnormTrain(
               utilities::reference_rules::batchnormTrainDataTypes(node, tensorMap)))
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
        const auto* nodeAttributes = node.attributes_as_BatchnormAttributes();
        if(nodeAttributes == nullptr)
        {
            throw std::runtime_error("Node attributes are not of type BatchnormTrainingAttributes");
        }

        const auto& tensorMap = graph.getTensorMap();

        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes* mean = nullptr;
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes* invVariance = nullptr;
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes* momentum = nullptr;
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes* prevRunningMean = nullptr;
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes* prevRunningVariance = nullptr;
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes* nextRunningMean = nullptr;
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes* nextRunningVariance = nullptr;

        if(nodeAttributes->mean_tensor_uid().has_value())
        {
            mean = tensorMap.at(nodeAttributes->mean_tensor_uid().value());
        }

        if(nodeAttributes->inv_variance_tensor_uid().has_value())
        {
            invVariance = tensorMap.at(nodeAttributes->inv_variance_tensor_uid().value());
        }

        if(nodeAttributes->momentum_tensor_uid())
        {
            momentum = tensorMap.at(nodeAttributes->momentum_tensor_uid().value());
        }

        if(nodeAttributes->prev_running_mean_tensor_uid()
           && nodeAttributes->prev_running_variance_tensor_uid()
           && nodeAttributes->next_running_mean_tensor_uid()
           && nodeAttributes->next_running_variance_tensor_uid())
        {
            // NOLINTBEGIN(bugprone-unchecked-optional-access)
            prevRunningMean = tensorMap.at(nodeAttributes->prev_running_mean_tensor_uid().value());
            prevRunningVariance
                = tensorMap.at(nodeAttributes->prev_running_variance_tensor_uid().value());
            nextRunningMean = tensorMap.at(nodeAttributes->next_running_mean_tensor_uid().value());
            nextRunningVariance
                = tensorMap.at(nodeAttributes->next_running_variance_tensor_uid().value());
            // NOLINTEND(bugprone-unchecked-optional-access)
        }

        BatchnormTrainParams params(*tensorMap.at(nodeAttributes->x_tensor_uid()),
                                    *tensorMap.at(nodeAttributes->scale_tensor_uid()),
                                    *tensorMap.at(nodeAttributes->bias_tensor_uid()),
                                    *tensorMap.at(nodeAttributes->y_tensor_uid()),
                                    *tensorMap.at(nodeAttributes->epsilon_tensor_uid()),
                                    mean,
                                    invVariance,
                                    momentum,
                                    prevRunningMean,
                                    prevRunningVariance,
                                    nextRunningMean,
                                    nextRunningVariance,
                                    node.compute_data_type());

        return std::make_unique<BatchnormTrainPlan>(std::move(params));
    }
};

} // namespace hipdnn_test_sdk::detail
