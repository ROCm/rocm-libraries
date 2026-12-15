// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <functional>
#include <optional>
#include <variant>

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

struct BatchnormBwdParams
{
    BatchnormBwdParams() = default;
    BatchnormBwdParams(
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& dyAttributes,
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& xAttributes,
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& scaleAttributes,
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& dxAttributes,
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& dscaleAttributes,
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& dbiasAttributes,
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes* meanAttributes = nullptr,
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes* invVarianceAttributes
        = nullptr,
        const hipdnn_flatbuffers_sdk::data_objects::DataType computeDataType
        = hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT)
        : dyTensor(unpackTensorAttributes(dyAttributes))
        , xTensor(unpackTensorAttributes(xAttributes))
        , scaleTensor(unpackTensorAttributes(scaleAttributes))
        , dxTensor(unpackTensorAttributes(dxAttributes))
        , dscaleTensor(unpackTensorAttributes(dscaleAttributes))
        , dbiasTensor(unpackTensorAttributes(dbiasAttributes))
        , computeType(computeDataType)
    {
        if(meanAttributes != nullptr && invVarianceAttributes != nullptr)
        {
            meanTensor = unpackTensorAttributes(*meanAttributes);
            invVarianceTensor = unpackTensorAttributes(*invVarianceAttributes);
        }
    }

    BatchnormBwdParams(
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& dyAttributes,
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& xAttributes,
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& meanAttributes,
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& invVarianceAttributes,
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& scaleAttributes,
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& dxAttributes,
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& dscaleAttributes,
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& dbiasAttributes,
        const hipdnn_flatbuffers_sdk::data_objects::DataType computeDataType
        = hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT)
        : dyTensor(unpackTensorAttributes(dyAttributes))
        , xTensor(unpackTensorAttributes(xAttributes))
        , scaleTensor(unpackTensorAttributes(scaleAttributes))
        , dxTensor(unpackTensorAttributes(dxAttributes))
        , dscaleTensor(unpackTensorAttributes(dscaleAttributes))
        , dbiasTensor(unpackTensorAttributes(dbiasAttributes))
        , meanTensor(unpackTensorAttributes(meanAttributes))
        , invVarianceTensor(unpackTensorAttributes(invVarianceAttributes))
        , computeType(computeDataType)
    {
    }

    hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT dyTensor;
    hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT xTensor;
    hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT scaleTensor;
    hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT dxTensor;
    hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT dscaleTensor;
    hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT dbiasTensor;
    std::optional<hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT> meanTensor;
    std::optional<hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT> invVarianceTensor;
    hipdnn_flatbuffers_sdk::data_objects::DataType computeType
        = hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT;
};

// The tensor data types are read at run time: every operand is loaded into a compute-type copy,
// the backward pass runs on those in the node's compute type, and dx, dscale and dbias are
// stored back in their own types.
class BatchnormBwdPlan : public IGraphNodePlanExecutor
{
public:
    explicit BatchnormBwdPlan(BatchnormBwdParams&& params)
        : _params(std::move(params))
    {
    }

    std::vector<int64_t> getOutputTensorIds() const override
    {
        return {_params.dxTensor.uid, _params.dscaleTensor.uid, _params.dbiasTensor.uid};
    }

    void execute(const std::unordered_map<int64_t, void*>& variantPack) override
    {
        visitComputeType(_params.computeType, [&](auto computeTag) {
            using ComputeType = decltype(computeTag);
            using Tensor = ComputeTypeTensor<ComputeType>;
            using TensorView = hipdnn_data_sdk::utilities::TensorBase<ComputeType>;

            auto dy = Tensor::load(_params.dyTensor, variantPack.at(_params.dyTensor.uid));
            auto x = Tensor::load(_params.xTensor, variantPack.at(_params.xTensor.uid));
            auto scale = Tensor::load(_params.scaleTensor, variantPack.at(_params.scaleTensor.uid));
            auto dx = Tensor::output(_params.dxTensor, variantPack.at(_params.dxTensor.uid));
            auto dscale
                = Tensor::output(_params.dscaleTensor, variantPack.at(_params.dscaleTensor.uid));
            auto dbias
                = Tensor::output(_params.dbiasTensor, variantPack.at(_params.dbiasTensor.uid));

            std::optional<Tensor> mean;
            std::optional<Tensor> invVariance;
            const TensorView* meanPtr = nullptr;
            const TensorView* invVariancePtr = nullptr;
            if(_params.meanTensor.has_value() && _params.invVarianceTensor.has_value())
            {
                const auto& meanAttributes = _params.meanTensor.value();
                const auto& invVarianceAttributes = _params.invVarianceTensor.value();
                mean.emplace(Tensor::load(meanAttributes, variantPack.at(meanAttributes.uid)));
                invVariance.emplace(
                    Tensor::load(invVarianceAttributes, variantPack.at(invVarianceAttributes.uid)));
                meanPtr = &mean->tensor();
                invVariancePtr = &invVariance->tensor();
            }

            utilities::CpuFpReferenceBatchnorm::backward<ComputeType,
                                                         ComputeType,
                                                         ComputeType,
                                                         ComputeType,
                                                         ComputeType,
                                                         ComputeType>(dy.tensor(),
                                                                      x.tensor(),
                                                                      scale.tensor(),
                                                                      dx.tensor(),
                                                                      dscale.tensor(),
                                                                      dbias.tensor(),
                                                                      meanPtr,
                                                                      invVariancePtr);

            dx.store(_params.dxTensor, variantPack.at(_params.dxTensor.uid));
            dscale.store(_params.dscaleTensor, variantPack.at(_params.dscaleTensor.uid));
            dbias.store(_params.dbiasTensor, variantPack.at(_params.dbiasTensor.uid));
        });
    }

private:
    BatchnormBwdParams _params;
};

class BatchnormBwdPlanBuilder : public IGraphNodePlanBuilder
{
public:
    bool isApplicable(
        const hipdnn_flatbuffers_sdk::data_objects::Node& node,
        const std::unordered_map<int64_t,
                                 const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes*>&
            tensorMap) const override
    {
        const auto* nodeAttributes = node.attributes_as_BatchnormBackwardAttributes();
        if(nodeAttributes == nullptr)
        {
            return false;
        }

        if(nodeAttributes->peer_stats_tensor_uid() != nullptr
           && !nodeAttributes->peer_stats_tensor_uid()->empty())
        {
            return false;
        }

        CHECK_TENSOR_EXISTS(tensorMap, nodeAttributes->dy_tensor_uid());
        CHECK_TENSOR_EXISTS(tensorMap, nodeAttributes->x_tensor_uid());
        CHECK_TENSOR_EXISTS(tensorMap, nodeAttributes->scale_tensor_uid());
        CHECK_TENSOR_EXISTS(tensorMap, nodeAttributes->dx_tensor_uid());
        CHECK_TENSOR_EXISTS(tensorMap, nodeAttributes->dscale_tensor_uid());
        CHECK_TENSOR_EXISTS(tensorMap, nodeAttributes->dbias_tensor_uid());

        // The saved statistics come as a pair.
        const bool hasMean = nodeAttributes->mean_tensor_uid().has_value();
        const bool hasInvVariance = nodeAttributes->inv_variance_tensor_uid().has_value();
        if(hasMean != hasInvVariance)
        {
            return false;
        }

        for(const auto uid : {nodeAttributes->dy_tensor_uid(),
                              nodeAttributes->x_tensor_uid(),
                              nodeAttributes->scale_tensor_uid(),
                              nodeAttributes->dx_tensor_uid(),
                              nodeAttributes->dscale_tensor_uid(),
                              nodeAttributes->dbias_tensor_uid()})
        {
            if(hipdnn_flatbuffers_sdk::utilities::isPassByValueTensor(tensorMap.at(uid)))
            {
                return false;
            }
        }

        for(const auto& optUid :
            {nodeAttributes->mean_tensor_uid(), nodeAttributes->inv_variance_tensor_uid()})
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

        if(!utilities::reference_rules::acceptsBatchnormBackward(
               utilities::reference_rules::batchnormBackwardDataTypes(node, tensorMap)))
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
        const auto* nodeAttributes = node.attributes_as_BatchnormBackwardAttributes();
        if(nodeAttributes == nullptr)
        {
            throw std::runtime_error("Node attributes are not of type BatchnormBackwardAttributes");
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

        BatchnormBwdParams params(*tensorMap.at(nodeAttributes->dy_tensor_uid()),
                                  *tensorMap.at(nodeAttributes->x_tensor_uid()),
                                  *tensorMap.at(nodeAttributes->scale_tensor_uid()),
                                  *tensorMap.at(nodeAttributes->dx_tensor_uid()),
                                  *tensorMap.at(nodeAttributes->dscale_tensor_uid()),
                                  *tensorMap.at(nodeAttributes->dbias_tensor_uid()),
                                  meanAttr,
                                  invVarAttr,
                                  node.compute_data_type());

        return std::make_unique<BatchnormBwdPlan>(std::move(params));
    }
};

} // namespace hipdnn_test_sdk::detail
