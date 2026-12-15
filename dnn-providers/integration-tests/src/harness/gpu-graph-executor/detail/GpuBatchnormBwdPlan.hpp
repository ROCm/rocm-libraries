// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <hipdnn-gpu-ref/GpuFpReferenceBatchnorm.hpp>
#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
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

struct GpuBatchnormBwdParams
{
    GpuBatchnormBwdParams() = default;
    GpuBatchnormBwdParams(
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
        : dyTensor(hipdnn_test_sdk::detail::unpackTensorAttributes(dyAttributes))
        , xTensor(hipdnn_test_sdk::detail::unpackTensorAttributes(xAttributes))
        , scaleTensor(hipdnn_test_sdk::detail::unpackTensorAttributes(scaleAttributes))
        , dxTensor(hipdnn_test_sdk::detail::unpackTensorAttributes(dxAttributes))
        , dscaleTensor(hipdnn_test_sdk::detail::unpackTensorAttributes(dscaleAttributes))
        , dbiasTensor(hipdnn_test_sdk::detail::unpackTensorAttributes(dbiasAttributes))
        , computeType(computeDataType)
    {
        if(meanAttributes != nullptr && invVarianceAttributes != nullptr)
        {
            meanTensor = hipdnn_test_sdk::detail::unpackTensorAttributes(*meanAttributes);
            invVarianceTensor
                = hipdnn_test_sdk::detail::unpackTensorAttributes(*invVarianceAttributes);
        }
    }

    /// The data types the plan's tensors carry; a role the node does not carry is UNSET.
    hipdnn_test_sdk::utilities::reference_rules::BatchnormBackwardDataTypes dataTypes() const
    {
        using hipdnn_flatbuffers_sdk::data_objects::DataType;
        return {dyTensor.data_type,
                xTensor.data_type,
                scaleTensor.data_type,
                meanTensor.has_value() ? meanTensor->data_type : DataType::UNSET,
                invVarianceTensor.has_value() ? invVarianceTensor->data_type : DataType::UNSET,
                dxTensor.data_type,
                dscaleTensor.data_type,
                dbiasTensor.data_type,
                computeType};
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

// The tensor data types are read at run time and passed to HipRTC as kernel defines; the
// kernel for a type combination is compiled the first time it is launched. The saved statistics
// share one type, resolved by the shared rule (reference_rules/BatchnormRules.hpp).
class GpuBatchnormBwdPlan : public IGpuGraphNodePlanExecutor
{
public:
    explicit GpuBatchnormBwdPlan(GpuBatchnormBwdParams&& params)
        : _params(std::move(params))
    {
    }

    void execute(const std::unordered_map<int64_t, void*>& variantPack) override
    {
        const auto types
            = hipdnn_test_sdk::utilities::reference_rules::resolveBatchnormBackwardDataTypes(
                _params.dataTypes());

        const auto meanTensor = optionalBatchnormDeviceTensor(variantPack, _params.meanTensor);
        const auto invVarianceTensor
            = optionalBatchnormDeviceTensor(variantPack, _params.invVarianceTensor);

        hipdnn_gpu_ref::GpuFpReferenceBatchnorm::backward(
            types.dy,
            types.x,
            types.scale,
            types.mean,
            types.dx,
            types.compute,
            batchnormDeviceTensor(variantPack, _params.dyTensor),
            batchnormDeviceTensor(variantPack, _params.xTensor),
            batchnormDeviceTensor(variantPack, _params.scaleTensor),
            batchnormDeviceTensor(variantPack, _params.dxTensor),
            batchnormDeviceTensor(variantPack, _params.dscaleTensor),
            batchnormDeviceTensor(variantPack, _params.dbiasTensor),
            batchnormOperandPointer(meanTensor),
            batchnormOperandPointer(invVarianceTensor));
    }

private:
    GpuBatchnormBwdParams _params;
};

class GpuBatchnormBwdPlanBuilder : public IGpuGraphNodePlanBuilder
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

        const bool hasMean = nodeAttributes->mean_tensor_uid().has_value();
        const bool hasInvVariance = nodeAttributes->inv_variance_tensor_uid().has_value();
        if(hasMean != hasInvVariance)
        {
            return false;
        }

        std::vector<int64_t> tensorUids{nodeAttributes->dy_tensor_uid(),
                                        nodeAttributes->x_tensor_uid(),
                                        nodeAttributes->scale_tensor_uid(),
                                        nodeAttributes->dx_tensor_uid(),
                                        nodeAttributes->dscale_tensor_uid(),
                                        nodeAttributes->dbias_tensor_uid()};
        if(hasMean)
        {
            CHECK_OPTIONAL_TENSOR_EXISTS(tensorMap, nodeAttributes->mean_tensor_uid());
            CHECK_OPTIONAL_TENSOR_EXISTS(tensorMap, nodeAttributes->inv_variance_tensor_uid());
            tensorUids.push_back(nodeAttributes->mean_tensor_uid().value());
            tensorUids.push_back(nodeAttributes->inv_variance_tensor_uid().value());
        }

        if(!hipdnn_test_sdk::utilities::reference_rules::acceptsBatchnormBackward(
               hipdnn_test_sdk::utilities::reference_rules::batchnormBackwardDataTypes(node,
                                                                                       tensorMap)))
        {
            return false;
        }

        CHECK_NO_RAGGED_TENSORS(tensorMap);

        return !anyNonScalarOperandIsPassByValue(tensorMap, tensorUids);
    }

    std::unique_ptr<IGpuGraphNodePlanExecutor>
        buildNodePlan(const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph& graph,
                      const hipdnn_flatbuffers_sdk::data_objects::Node& node) const override
    {
        const auto* nodeAttributes = node.attributes_as_BatchnormBackwardAttributes();
        if(nodeAttributes == nullptr)
        {
            throw std::runtime_error("Node attributes are not of type BatchnormBackwardAttributes");
        }

        const auto& tensorMap = graph.getTensorMap();
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes* meanAttributes = nullptr;
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes* invVarianceAttributes
            = nullptr;
        if(nodeAttributes->mean_tensor_uid().has_value()
           && nodeAttributes->inv_variance_tensor_uid().has_value())
        {
            meanAttributes = tensorMap.at(nodeAttributes->mean_tensor_uid().value());
            invVarianceAttributes = tensorMap.at(nodeAttributes->inv_variance_tensor_uid().value());
        }

        GpuBatchnormBwdParams params(*tensorMap.at(nodeAttributes->dy_tensor_uid()),
                                     *tensorMap.at(nodeAttributes->x_tensor_uid()),
                                     *tensorMap.at(nodeAttributes->scale_tensor_uid()),
                                     *tensorMap.at(nodeAttributes->dx_tensor_uid()),
                                     *tensorMap.at(nodeAttributes->dscale_tensor_uid()),
                                     *tensorMap.at(nodeAttributes->dbias_tensor_uid()),
                                     meanAttributes,
                                     invVarianceAttributes,
                                     node.compute_data_type());

        return std::make_unique<GpuBatchnormBwdPlan>(std::move(params));
    }
};

} // namespace hipdnn_integration_tests::gpu_graph_executor::detail
