// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <optional>

#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/tensor_attributes_generated.h>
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

struct LayernormBpropParams
{
    LayernormBpropParams() = default;
    LayernormBpropParams(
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
        : dyTensor(unpackTensorAttributes(dyAttributes))
        , xTensor(unpackTensorAttributes(xAttributes))
        , scaleTensor(unpackTensorAttributes(scaleAttributes))
        , dxTensor(unpackTensorAttributes(dxAttributes))
        , dscaleTensor(unpackTensorAttributes(dscaleAttributes))
        , dbiasTensor(unpackTensorAttributes(dbiasAttributes))
        , normalizedDimCount(normalizedDimCount)
        , meanTensor(meanAttributes != nullptr
                         ? std::make_optional(unpackTensorAttributes(*meanAttributes))
                         : std::nullopt)
        , invVarianceTensor(invVarianceAttributes != nullptr
                                ? std::make_optional(unpackTensorAttributes(*invVarianceAttributes))
                                : std::nullopt)
        , epsilonTensor(epsilonAttributes != nullptr
                            ? std::make_optional(unpackTensorAttributes(*epsilonAttributes))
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

// The tensor data types are read at run time: every operand is loaded into a compute-type copy
// (or used in place when it already is one), the gradients are computed in the node's compute
// type, and dx, dscale and dbias are stored back in their own types.
class LayernormBpropPlan : public IGraphNodePlanExecutor
{
public:
    explicit LayernormBpropPlan(LayernormBpropParams&& params)
        : _params(std::move(params))
    {
    }

    std::vector<int64_t> getOutputTensorIds() const override
    {
        return {_params.dxTensor.uid, _params.dscaleTensor.uid, _params.dbiasTensor.uid};
    }

    void execute(const std::unordered_map<int64_t, void*>& variantPack) override
    {
        // Extract epsilon from pass-by-value tensor (cast to double)
        double epsilon = 1e-5;
        if(_params.epsilonTensor.has_value())
        {
            epsilon = hipdnn_flatbuffers_sdk::utilities::resolveDoubleScalarFromVariantPack(
                _params.epsilonTensor.value(), variantPack, "Epsilon");
        }

        visitComputeType(_params.computeType, [&](auto computeTag) {
            using ComputeType = decltype(computeTag);
            using Operand = ComputeTypeTensor<ComputeType>;

            auto dy = Operand::load(_params.dyTensor, variantPack.at(_params.dyTensor.uid));
            auto x = Operand::load(_params.xTensor, variantPack.at(_params.xTensor.uid));
            auto scale
                = Operand::load(_params.scaleTensor, variantPack.at(_params.scaleTensor.uid));

            // The statistics are inputs: both or neither (the plan builder declines one alone)
            std::optional<Operand> mean;
            std::optional<Operand> invVariance;
            if(_params.meanTensor.has_value() && _params.invVarianceTensor.has_value())
            {
                mean.emplace(Operand::load(_params.meanTensor.value(),
                                           variantPack.at(_params.meanTensor.value().uid)));
                invVariance.emplace(
                    Operand::load(_params.invVarianceTensor.value(),
                                  variantPack.at(_params.invVarianceTensor.value().uid)));
            }

            auto dx = Operand::output(_params.dxTensor, variantPack.at(_params.dxTensor.uid));
            auto dscale
                = Operand::output(_params.dscaleTensor, variantPack.at(_params.dscaleTensor.uid));
            auto dbias
                = Operand::output(_params.dbiasTensor, variantPack.at(_params.dbiasTensor.uid));

            utilities::CpuFpReferenceLayernorm::
                bprop<ComputeType, ComputeType, ComputeType, ComputeType, ComputeType>(
                    dy.tensor(),
                    x.tensor(),
                    scale.tensor(),
                    dx.tensor(),
                    dscale.tensor(),
                    dbias.tensor(),
                    epsilon,
                    mean.has_value() ? &mean->tensor() : nullptr,
                    invVariance.has_value() ? &invVariance->tensor() : nullptr,
                    _params.normalizedDimCount);

            dx.store(_params.dxTensor, variantPack.at(_params.dxTensor.uid));
            dscale.store(_params.dscaleTensor, variantPack.at(_params.dscaleTensor.uid));
            dbias.store(_params.dbiasTensor, variantPack.at(_params.dbiasTensor.uid));
        });
    }

private:
    LayernormBpropParams _params;
};

class LayernormBpropPlanBuilder : public IGraphNodePlanBuilder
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

        // Check required tensors
        CHECK_TENSOR_EXISTS(tensorMap, nodeAttributes->dy_tensor_uid());
        CHECK_TENSOR_EXISTS(tensorMap, nodeAttributes->x_tensor_uid());
        CHECK_TENSOR_EXISTS(tensorMap, nodeAttributes->scale_tensor_uid());
        CHECK_TENSOR_EXISTS(tensorMap, nodeAttributes->dx_tensor_uid());
        CHECK_TENSOR_EXISTS(tensorMap, nodeAttributes->dscale_tensor_uid());
        CHECK_TENSOR_EXISTS(tensorMap, nodeAttributes->dbias_tensor_uid());

        // The reference reads the statistics as a pair: both, or neither and it recomputes them.
        const bool hasMean = nodeAttributes->mean_tensor_uid().has_value();
        const bool hasInvVariance = nodeAttributes->inv_variance_tensor_uid().has_value();
        if(hasMean != hasInvVariance)
        {
            return false;
        }

        if(hasMean)
        {
            CHECK_OPTIONAL_TENSOR_EXISTS(tensorMap, nodeAttributes->mean_tensor_uid());
            CHECK_OPTIONAL_TENSOR_EXISTS(tensorMap, nodeAttributes->inv_variance_tensor_uid());
        }

        // Optional epsilon tensor
        if(nodeAttributes->epsilon_tensor_uid().has_value())
        {
            CHECK_OPTIONAL_TENSOR_EXISTS(tensorMap, nodeAttributes->epsilon_tensor_uid());
        }

        return utilities::reference_rules::acceptsLayernormBwd(
            utilities::reference_rules::resolveLayernormBwdDataTypes(
                utilities::reference_rules::layernormBwdDataTypes(node, tensorMap)));
    }

    std::unique_ptr<IGraphNodePlanExecutor>
        buildNodePlan(const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph& graph,
                      const hipdnn_flatbuffers_sdk::data_objects::Node& node) const override
    {
        const auto* nodeAttributes = node.attributes_as_LayernormBackwardAttributes();
        if(nodeAttributes == nullptr)
        {
            throw std::runtime_error("Node attributes are not of type LayernormBackwardAttributes");
        }

        const auto& tensorMap = graph.getTensorMap();

        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes* meanAttr = nullptr;
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes* invVarAttr = nullptr;

        const bool hasMean = nodeAttributes->mean_tensor_uid().has_value();
        const bool hasInvVariance = nodeAttributes->inv_variance_tensor_uid().has_value();
        if(hasMean && hasInvVariance)
        {
            meanAttr = tensorMap.at(nodeAttributes->mean_tensor_uid().value());
            invVarAttr = tensorMap.at(nodeAttributes->inv_variance_tensor_uid().value());
        }

        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes* epsilon = nullptr;

        if(nodeAttributes->epsilon_tensor_uid().has_value())
        {
            epsilon = tensorMap.at(nodeAttributes->epsilon_tensor_uid().value());
        }

        return std::make_unique<LayernormBpropPlan>(
            LayernormBpropParams(*tensorMap.at(nodeAttributes->dy_tensor_uid()),
                                 *tensorMap.at(nodeAttributes->x_tensor_uid()),
                                 *tensorMap.at(nodeAttributes->scale_tensor_uid()),
                                 *tensorMap.at(nodeAttributes->dx_tensor_uid()),
                                 *tensorMap.at(nodeAttributes->dscale_tensor_uid()),
                                 *tensorMap.at(nodeAttributes->dbias_tensor_uid()),
                                 nodeAttributes->normalized_dim_count(),
                                 meanAttr,
                                 invVarAttr,
                                 epsilon,
                                 node.compute_data_type()));
    }
};
} // namespace hipdnn_test_sdk::detail
