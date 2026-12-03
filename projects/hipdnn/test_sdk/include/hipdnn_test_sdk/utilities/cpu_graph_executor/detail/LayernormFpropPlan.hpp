// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <optional>

#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/GraphWrapper.hpp>
#include <hipdnn_flatbuffers_sdk/utilities/FlatbufferUtils.hpp>
#include <hipdnn_test_sdk/utilities/CpuFpReferenceLayernorm.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/detail/ComputeTypeTensor.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/detail/IGraphNodePlanBuilder.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/detail/IGraphNodePlanExecutor.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/detail/PlanUtils.hpp>
#include <hipdnn_test_sdk/utilities/detail/FlatbufferTensorAttributesUtils.hpp>
#include <hipdnn_test_sdk/utilities/reference_rules/LayernormRules.hpp>

namespace hipdnn_test_sdk::detail
{

struct LayernormFpropParams
{
    LayernormFpropParams() = default;
    LayernormFpropParams(
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& xAttributes,
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& yAttributes,
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& epsilonAttributes,
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& scaleAttributes,
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& biasAttributes,
        const int64_t normalizedDimCount,
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes* meanAttributes = nullptr,
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes* invVarianceAttributes
        = nullptr,
        const hipdnn_flatbuffers_sdk::data_objects::DataType computeType
        = hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT)
        : xTensor(unpackTensorAttributes(xAttributes))
        , yTensor(unpackTensorAttributes(yAttributes))
        , epsilonTensor(unpackTensorAttributes(epsilonAttributes))
        , scaleTensor(unpackTensorAttributes(scaleAttributes))
        , biasTensor(unpackTensorAttributes(biasAttributes))
        , normalizedDimCount(normalizedDimCount)
        , meanTensor(meanAttributes != nullptr
                         ? std::make_optional(unpackTensorAttributes(*meanAttributes))
                         : std::nullopt)
        , invVarianceTensor(invVarianceAttributes != nullptr
                                ? std::make_optional(unpackTensorAttributes(*invVarianceAttributes))
                                : std::nullopt)
        , computeType(computeType)
    {
    }

    hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT xTensor;
    hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT yTensor;
    hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT epsilonTensor;
    hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT scaleTensor;
    hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT biasTensor;
    int64_t normalizedDimCount;
    std::optional<hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT> meanTensor;
    std::optional<hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT> invVarianceTensor;
    hipdnn_flatbuffers_sdk::data_objects::DataType computeType
        = hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT;
};

// The tensor data types are read at run time: every operand is loaded into a compute-type copy
// (or used in place when it already is one), the normalization runs in the node's compute type,
// and y and the statistics are stored back in their own types.
class LayernormFpropPlan : public IGraphNodePlanExecutor
{
public:
    explicit LayernormFpropPlan(LayernormFpropParams&& params)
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
        return ids;
    }

    void execute(const std::unordered_map<int64_t, void*>& variantPack) override
    {
        // Extract epsilon from pass-by-value tensor (cast to double)
        const double epsilon
            = hipdnn_flatbuffers_sdk::utilities::resolveDoubleScalarFromVariantPack(
                _params.epsilonTensor, variantPack, "Epsilon");

        visitComputeType(_params.computeType, [&](auto computeTag) {
            using ComputeType = decltype(computeTag);
            using Operand = ComputeTypeTensor<ComputeType>;

            auto x = Operand::load(_params.xTensor, variantPack.at(_params.xTensor.uid));
            auto scale
                = Operand::load(_params.scaleTensor, variantPack.at(_params.scaleTensor.uid));
            auto bias = Operand::load(_params.biasTensor, variantPack.at(_params.biasTensor.uid));
            auto y = Operand::output(_params.yTensor, variantPack.at(_params.yTensor.uid));

            // Optional mean and inv_variance outputs
            std::optional<Operand> mean;
            if(_params.meanTensor.has_value())
            {
                mean.emplace(Operand::output(_params.meanTensor.value(),
                                             variantPack.at(_params.meanTensor.value().uid)));
            }
            std::optional<Operand> invVariance;
            if(_params.invVarianceTensor.has_value())
            {
                invVariance.emplace(
                    Operand::output(_params.invVarianceTensor.value(),
                                    variantPack.at(_params.invVarianceTensor.value().uid)));
            }

            utilities::CpuFpReferenceLayernorm::
                fprop<ComputeType, ComputeType, ComputeType, ComputeType, ComputeType>(
                    x.tensor(),
                    &scale.tensor(),
                    &bias.tensor(),
                    y.tensor(),
                    epsilon,
                    _params.normalizedDimCount,
                    mean.has_value() ? &mean->tensor() : nullptr,
                    invVariance.has_value() ? &invVariance->tensor() : nullptr);

            y.store(_params.yTensor, variantPack.at(_params.yTensor.uid));
            if(mean.has_value())
            {
                mean->store(_params.meanTensor.value(),
                            variantPack.at(_params.meanTensor.value().uid));
            }
            if(invVariance.has_value())
            {
                invVariance->store(_params.invVarianceTensor.value(),
                                   variantPack.at(_params.invVarianceTensor.value().uid));
            }
        });
    }

private:
    LayernormFpropParams _params;
};

class LayernormFpropPlanBuilder : public IGraphNodePlanBuilder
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

        // Check required tensors
        CHECK_TENSOR_EXISTS(tensorMap, nodeAttributes->x_tensor_uid());
        CHECK_TENSOR_EXISTS(tensorMap, nodeAttributes->y_tensor_uid());
        CHECK_TENSOR_EXISTS(tensorMap, nodeAttributes->epsilon_tensor_uid());
        CHECK_TENSOR_EXISTS(tensorMap, nodeAttributes->scale_tensor_uid());
        CHECK_TENSOR_EXISTS(tensorMap, nodeAttributes->bias_tensor_uid());

        // Optional mean and inv_variance tensors
        if(nodeAttributes->mean_tensor_uid().has_value())
        {
            CHECK_OPTIONAL_TENSOR_EXISTS(tensorMap, nodeAttributes->mean_tensor_uid());
        }
        if(nodeAttributes->inv_variance_tensor_uid().has_value())
        {
            CHECK_OPTIONAL_TENSOR_EXISTS(tensorMap, nodeAttributes->inv_variance_tensor_uid());
        }

        if(!utilities::reference_rules::acceptsLayernormFwd(
               utilities::reference_rules::resolveLayernormFwdDataTypes(
                   utilities::reference_rules::layernormFwdDataTypes(node, tensorMap))))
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
        const auto* nodeAttributes = node.attributes_as_LayernormAttributes();
        if(nodeAttributes == nullptr)
        {
            throw std::runtime_error("Node attributes are not of type LayernormAttributes");
        }

        const auto& tensorMap = graph.getTensorMap();

        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes* mean = nullptr;
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes* invVariance = nullptr;

        if(nodeAttributes->mean_tensor_uid().has_value())
        {
            mean = tensorMap.at(nodeAttributes->mean_tensor_uid().value());
        }
        if(nodeAttributes->inv_variance_tensor_uid().has_value())
        {
            invVariance = tensorMap.at(nodeAttributes->inv_variance_tensor_uid().value());
        }

        return std::make_unique<LayernormFpropPlan>(
            LayernormFpropParams(*tensorMap.at(nodeAttributes->x_tensor_uid()),
                                 *tensorMap.at(nodeAttributes->y_tensor_uid()),
                                 *tensorMap.at(nodeAttributes->epsilon_tensor_uid()),
                                 *tensorMap.at(nodeAttributes->scale_tensor_uid()),
                                 *tensorMap.at(nodeAttributes->bias_tensor_uid()),
                                 nodeAttributes->normalized_dim_count(),
                                 mean,
                                 invVariance,
                                 node.compute_data_type()));
    }
};
} // namespace hipdnn_test_sdk::detail
