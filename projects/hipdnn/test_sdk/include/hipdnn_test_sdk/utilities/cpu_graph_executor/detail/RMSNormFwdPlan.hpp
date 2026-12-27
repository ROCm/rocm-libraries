// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <functional>
#include <optional>
#include <variant>

#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/GraphWrapper.hpp>
#include <hipdnn_flatbuffers_sdk/utilities/FlatbufferUtils.hpp>
#include <hipdnn_test_sdk/utilities/CpuFpReferenceRMSNorm.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/detail/ComputeTypeTensor.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/detail/IGraphNodePlanBuilder.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/detail/IGraphNodePlanExecutor.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/detail/PlanUtils.hpp>
#include <hipdnn_test_sdk/utilities/detail/FlatbufferTensorAttributesUtils.hpp>
#include <hipdnn_test_sdk/utilities/reference_rules/RMSNormRules.hpp>

namespace hipdnn_test_sdk::detail
{

struct RMSNormFwdParams
{
    RMSNormFwdParams(
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& xAttributes,
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& scaleAttributes,
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& epsilonAttributes,
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& yAttributes,
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes* invRmsAttributes = nullptr,
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes* biasAttributes = nullptr,
        const hipdnn_flatbuffers_sdk::data_objects::DataType computeType
        = hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT)
        : xTensor(unpackTensorAttributes(xAttributes))
        , scaleTensor(unpackTensorAttributes(scaleAttributes))
        , epsilonTensor(unpackTensorAttributes(epsilonAttributes))
        , yTensor(unpackTensorAttributes(yAttributes))
        , invRmsTensor(invRmsAttributes != nullptr
                           ? std::make_optional(unpackTensorAttributes(*invRmsAttributes))
                           : std::nullopt)
        , biasTensor(biasAttributes != nullptr
                         ? std::make_optional(unpackTensorAttributes(*biasAttributes))
                         : std::nullopt)
        , computeType(computeType)
    {
    }

    hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT xTensor;
    hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT scaleTensor;
    hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT epsilonTensor;
    hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT yTensor;
    std::optional<hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT> invRmsTensor;
    std::optional<hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT> biasTensor;
    hipdnn_flatbuffers_sdk::data_objects::DataType computeType
        = hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT;
};

// The tensor data types are read at run time: every operand is loaded into a compute-type copy
// (or used in place when it already is one), the normalization runs in the node's compute type,
// and y (and the inverse RMS, which is a compute-type tensor) are stored back.
class RMSNormFwdPlan : public IGraphNodePlanExecutor
{
public:
    explicit RMSNormFwdPlan(RMSNormFwdParams&& params)
        : _params(std::move(params))
    {
    }

    std::vector<int64_t> getOutputTensorIds() const override
    {
        std::vector<int64_t> ids = {_params.yTensor.uid};
        if(_params.invRmsTensor.has_value())
        {
            ids.push_back(_params.invRmsTensor.value().uid);
        }
        return ids;
    }

    void execute(const std::unordered_map<int64_t, void*>& variantPack) override
    {
        const double epsilon
            = hipdnn_flatbuffers_sdk::utilities::resolveDoubleScalarFromVariantPack(
                _params.epsilonTensor, variantPack, "Epsilon");

        visitComputeType(_params.computeType, [&](auto computeTag) {
            using ComputeType = decltype(computeTag);
            using Operand = ComputeTypeTensor<ComputeType>;

            auto x = Operand::load(_params.xTensor, variantPack.at(_params.xTensor.uid));
            auto scale
                = Operand::load(_params.scaleTensor, variantPack.at(_params.scaleTensor.uid));
            auto y = Operand::output(_params.yTensor, variantPack.at(_params.yTensor.uid));

            std::optional<Operand> bias;
            if(_params.biasTensor.has_value())
            {
                bias.emplace(
                    Operand::load(*_params.biasTensor, variantPack.at(_params.biasTensor->uid)));
            }

            std::optional<Operand> invRms;
            if(_params.invRmsTensor.has_value())
            {
                invRms.emplace(Operand::output(*_params.invRmsTensor,
                                               variantPack.at(_params.invRmsTensor->uid)));
            }

            utilities::CpuFpReferenceRMSNorm::
                forward<ComputeType, ComputeType, ComputeType, ComputeType>(
                    x.tensor(),
                    scale.tensor(),
                    y.tensor(),
                    epsilon,
                    invRms.has_value() ? &invRms->tensor() : nullptr,
                    bias.has_value() ? &bias->tensor() : nullptr);

            y.store(_params.yTensor, variantPack.at(_params.yTensor.uid));
            if(invRms.has_value())
            {
                invRms->store(*_params.invRmsTensor, variantPack.at(_params.invRmsTensor->uid));
            }
        });
    }

private:
    RMSNormFwdParams _params;
};

class RMSNormFwdPlanBuilder : public IGraphNodePlanBuilder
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
        CHECK_TENSOR_EXISTS(tensorMap, nodeAttributes->y_tensor_uid());
        CHECK_TENSOR_EXISTS(tensorMap, nodeAttributes->scale_tensor_uid());
        CHECK_TENSOR_EXISTS(tensorMap, nodeAttributes->epsilon_tensor_uid());

        // bias is optional
        if(nodeAttributes->bias_tensor_uid().has_value())
        {
            CHECK_TENSOR_EXISTS(tensorMap, nodeAttributes->bias_tensor_uid().value());
        }

        // inv_rms is optional
        if(nodeAttributes->inv_rms_tensor_uid().has_value())
        {
            CHECK_TENSOR_EXISTS(tensorMap, nodeAttributes->inv_rms_tensor_uid().value());
        }

        if(!utilities::reference_rules::acceptsRMSNormFwd(
               utilities::reference_rules::resolveRMSNormFwdDataTypes(
                   utilities::reference_rules::rmsNormFwdDataTypes(node, tensorMap))))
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
        const auto* nodeAttributes = node.attributes_as_RMSNormAttributes();
        if(nodeAttributes == nullptr)
        {
            throw std::runtime_error("Node attributes are not of type RMSNormAttributes");
        }

        const auto& tensorMap = graph.getTensorMap();

        const auto* invRmsPtr = nodeAttributes->inv_rms_tensor_uid().has_value()
                                    ? tensorMap.at(nodeAttributes->inv_rms_tensor_uid().value())
                                    : nullptr;
        const auto* biasPtr = nodeAttributes->bias_tensor_uid().has_value()
                                  ? tensorMap.at(nodeAttributes->bias_tensor_uid().value())
                                  : nullptr;

        return std::make_unique<RMSNormFwdPlan>(
            RMSNormFwdParams(*tensorMap.at(nodeAttributes->x_tensor_uid()),
                             *tensorMap.at(nodeAttributes->scale_tensor_uid()),
                             *tensorMap.at(nodeAttributes->epsilon_tensor_uid()),
                             *tensorMap.at(nodeAttributes->y_tensor_uid()),
                             invRmsPtr,
                             biasPtr,
                             node.compute_data_type()));
    }
};
} // namespace hipdnn_test_sdk::detail
