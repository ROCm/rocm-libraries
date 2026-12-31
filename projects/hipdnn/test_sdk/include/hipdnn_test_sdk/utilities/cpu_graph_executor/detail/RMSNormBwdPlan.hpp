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

struct RMSNormBwdParams
{
    RMSNormBwdParams(const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& dyAttributes,
                     const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& xAttributes,
                     const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& scaleAttributes,
                     const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& invRmsAttributes,
                     const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& dxAttributes,
                     const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& dscaleAttributes,
                     const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes* dbiasAttributes
                     = nullptr,
                     const hipdnn_flatbuffers_sdk::data_objects::DataType computeType
                     = hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT)
        : dyTensor(unpackTensorAttributes(dyAttributes))
        , xTensor(unpackTensorAttributes(xAttributes))
        , scaleTensor(unpackTensorAttributes(scaleAttributes))
        , invRmsTensor(unpackTensorAttributes(invRmsAttributes))
        , dxTensor(unpackTensorAttributes(dxAttributes))
        , dscaleTensor(unpackTensorAttributes(dscaleAttributes))
        , dbiasTensor(dbiasAttributes != nullptr
                          ? std::make_optional(unpackTensorAttributes(*dbiasAttributes))
                          : std::nullopt)
        , computeType(computeType)
    {
    }

    hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT dyTensor;
    hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT xTensor;
    hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT scaleTensor;
    hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT invRmsTensor;
    hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT dxTensor;
    hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT dscaleTensor;
    std::optional<hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT> dbiasTensor;
    hipdnn_flatbuffers_sdk::data_objects::DataType computeType
        = hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT;
};

// The tensor data types are read at run time: every operand is loaded into a compute-type copy
// (or used in place when it already is one), the gradients are computed in the node's compute
// type, and dx, dscale and dbias are stored back in their own types.
class RMSNormBwdPlan : public IGraphNodePlanExecutor
{
public:
    explicit RMSNormBwdPlan(RMSNormBwdParams&& params)
        : _params(std::move(params))
    {
    }

    std::vector<int64_t> getOutputTensorIds() const override
    {
        std::vector<int64_t> ids = {_params.dxTensor.uid, _params.dscaleTensor.uid};
        if(_params.dbiasTensor.has_value())
        {
            ids.push_back(_params.dbiasTensor->uid);
        }
        return ids;
    }

    void execute(const std::unordered_map<int64_t, void*>& variantPack) override
    {
        visitComputeType(_params.computeType, [&](auto computeTag) {
            using ComputeType = decltype(computeTag);
            using Operand = ComputeTypeTensor<ComputeType>;

            auto dy = Operand::load(_params.dyTensor, variantPack.at(_params.dyTensor.uid));
            auto x = Operand::load(_params.xTensor, variantPack.at(_params.xTensor.uid));
            auto scale
                = Operand::load(_params.scaleTensor, variantPack.at(_params.scaleTensor.uid));
            auto invRms
                = Operand::load(_params.invRmsTensor, variantPack.at(_params.invRmsTensor.uid));
            auto dx = Operand::output(_params.dxTensor, variantPack.at(_params.dxTensor.uid));
            auto dscale
                = Operand::output(_params.dscaleTensor, variantPack.at(_params.dscaleTensor.uid));

            std::optional<Operand> dbias;
            if(_params.dbiasTensor.has_value())
            {
                dbias.emplace(Operand::output(*_params.dbiasTensor,
                                              variantPack.at(_params.dbiasTensor->uid)));
            }

            utilities::CpuFpReferenceRMSNorm::
                backward<ComputeType, ComputeType, ComputeType, ComputeType, ComputeType>(
                    dy.tensor(),
                    x.tensor(),
                    scale.tensor(),
                    invRms.tensor(),
                    dx.tensor(),
                    dscale.tensor(),
                    dbias.has_value() ? &dbias->tensor() : nullptr);

            dx.store(_params.dxTensor, variantPack.at(_params.dxTensor.uid));
            dscale.store(_params.dscaleTensor, variantPack.at(_params.dscaleTensor.uid));
            if(dbias.has_value())
            {
                dbias->store(*_params.dbiasTensor, variantPack.at(_params.dbiasTensor->uid));
            }
        });
    }

private:
    RMSNormBwdParams _params;
};

class RMSNormBwdPlanBuilder : public IGraphNodePlanBuilder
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

        if(nodeAttributes->dbias_tensor_uid().has_value())
        {
            CHECK_TENSOR_EXISTS(tensorMap, nodeAttributes->dbias_tensor_uid().value());
        }

        if(!utilities::reference_rules::acceptsRMSNormBwd(
               utilities::reference_rules::resolveRMSNormBwdDataTypes(
                   utilities::reference_rules::rmsNormBwdDataTypes(node, tensorMap))))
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
        const auto* nodeAttributes = node.attributes_as_RMSNormBackwardAttributes();
        if(nodeAttributes == nullptr)
        {
            throw std::runtime_error("Node attributes are not of type RMSNormBackwardAttributes");
        }

        const auto& tensorMap = graph.getTensorMap();

        const auto* dbiasPtr = nodeAttributes->dbias_tensor_uid().has_value()
                                   ? tensorMap.at(nodeAttributes->dbias_tensor_uid().value())
                                   : nullptr;

        return std::make_unique<RMSNormBwdPlan>(
            RMSNormBwdParams(*tensorMap.at(nodeAttributes->dy_tensor_uid()),
                             *tensorMap.at(nodeAttributes->x_tensor_uid()),
                             *tensorMap.at(nodeAttributes->scale_tensor_uid()),
                             *tensorMap.at(nodeAttributes->inv_rms_tensor_uid()),
                             *tensorMap.at(nodeAttributes->dx_tensor_uid()),
                             *tensorMap.at(nodeAttributes->dscale_tensor_uid()),
                             dbiasPtr,
                             node.compute_data_type()));
    }
};

} // namespace hipdnn_test_sdk::detail
