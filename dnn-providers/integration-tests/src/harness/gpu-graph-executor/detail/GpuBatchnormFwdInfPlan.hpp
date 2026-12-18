// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <hipdnn-gpu-ref/GpuFpReferenceBatchnorm.hpp>
#include <hipdnn_flatbuffers_sdk/data_objects/batchnorm_inference_attributes_variance_ext_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/FlatbufferTypeHelpers.hpp>
#include <hipdnn_flatbuffers_sdk/utilities/FlatbufferUtils.hpp>
#include <hipdnn_plugin_sdk/RuntimePassByValue.hpp>
#include <hipdnn_test_sdk/utilities/FlatbufferDatatypeMapping.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/detail/PlanUtils.hpp>
#include <hipdnn_test_sdk/utilities/detail/FlatbufferTensorAttributesUtils.hpp>
#include <hipdnn_test_sdk/utilities/reference_rules/BatchnormRules.hpp>
#include <vector>

#include "GpuBatchnormDeviceTensor.hpp"
#include "GpuScalarOperand.hpp"
#include "IGpuGraphNodePlanBuilder.hpp"
#include "IGpuGraphNodePlanExecutor.hpp"

namespace hipdnn_integration_tests::gpu_graph_executor::detail
{

struct GpuBatchnormFwdInfParams
{
    GpuBatchnormFwdInfParams() = default;
    GpuBatchnormFwdInfParams(
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& xAttributes,
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& scaleAttributes,
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& biasAttributes,
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& meanAttributes,
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& invVarianceAttributes,
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& yAttributes,
        const hipdnn_flatbuffers_sdk::data_objects::DataType computeDataType
        = hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT)
        : xTensor(hipdnn_test_sdk::detail::unpackTensorAttributes(xAttributes))
        , scaleTensor(hipdnn_test_sdk::detail::unpackTensorAttributes(scaleAttributes))
        , biasTensor(hipdnn_test_sdk::detail::unpackTensorAttributes(biasAttributes))
        , meanTensor(hipdnn_test_sdk::detail::unpackTensorAttributes(meanAttributes))
        , invVarianceTensor(hipdnn_test_sdk::detail::unpackTensorAttributes(invVarianceAttributes))
        , yTensor(hipdnn_test_sdk::detail::unpackTensorAttributes(yAttributes))
        , computeType(computeDataType)
    {
    }

    hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT xTensor;
    hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT scaleTensor;
    hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT biasTensor;
    hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT meanTensor;
    hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT invVarianceTensor;
    hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT yTensor;
    hipdnn_flatbuffers_sdk::data_objects::DataType computeType
        = hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT;
};

// The tensor data types are read at run time and passed to HipRTC as kernel defines; the
// kernel for a type combination is compiled the first time it is launched.
class GpuBatchnormFwdInfPlan : public IGpuGraphNodePlanExecutor
{
public:
    explicit GpuBatchnormFwdInfPlan(GpuBatchnormFwdInfParams&& params)
        : _params(std::move(params))
    {
    }

    void execute(const std::unordered_map<int64_t, void*>& variantPack) override
    {
        hipdnn_gpu_ref::GpuFpReferenceBatchnorm::fwdInference(
            _params.xTensor.data_type,
            _params.scaleTensor.data_type,
            _params.meanTensor.data_type,
            _params.yTensor.data_type,
            _params.computeType,
            batchnormDeviceTensor(variantPack, _params.xTensor),
            batchnormDeviceTensor(variantPack, _params.scaleTensor),
            batchnormDeviceTensor(variantPack, _params.biasTensor),
            batchnormDeviceTensor(variantPack, _params.meanTensor),
            batchnormDeviceTensor(variantPack, _params.invVarianceTensor),
            batchnormDeviceTensor(variantPack, _params.yTensor));
    }

private:
    GpuBatchnormFwdInfParams _params;
};

class GpuBatchnormFwdInfPlanBuilder : public IGpuGraphNodePlanBuilder
{
public:
    bool isApplicable(
        const hipdnn_flatbuffers_sdk::data_objects::Node& node,
        const std::unordered_map<int64_t,
                                 const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes*>&
            tensorMap) const override
    {
        const auto* nodeAttributes = node.attributes_as_BatchnormInferenceAttributes();
        if(nodeAttributes == nullptr)
        {
            return false;
        }

        CHECK_TENSOR_EXISTS(tensorMap, nodeAttributes->x_tensor_uid());
        CHECK_TENSOR_EXISTS(tensorMap, nodeAttributes->scale_tensor_uid());
        CHECK_TENSOR_EXISTS(tensorMap, nodeAttributes->bias_tensor_uid());
        CHECK_TENSOR_EXISTS(tensorMap, nodeAttributes->mean_tensor_uid());
        CHECK_TENSOR_EXISTS(tensorMap, nodeAttributes->inv_variance_tensor_uid());
        CHECK_TENSOR_EXISTS(tensorMap, nodeAttributes->y_tensor_uid());

        if(!hipdnn_test_sdk::utilities::reference_rules::acceptsBatchnormInference(
               hipdnn_test_sdk::utilities::reference_rules::batchnormInferenceDataTypes(node,
                                                                                        tensorMap)))
        {
            return false;
        }

        CHECK_NO_RAGGED_TENSORS(tensorMap);

        if(!gpuBatchnormFwdInfAcceptsShapes(tensorMap,
                                            nodeAttributes->x_tensor_uid(),
                                            nodeAttributes->scale_tensor_uid(),
                                            nodeAttributes->bias_tensor_uid(),
                                            nodeAttributes->mean_tensor_uid(),
                                            nodeAttributes->inv_variance_tensor_uid(),
                                            nodeAttributes->y_tensor_uid()))
        {
            return false;
        }

        return !anyNonScalarOperandIsPassByValue(tensorMap,
                                                 {nodeAttributes->x_tensor_uid(),
                                                  nodeAttributes->scale_tensor_uid(),
                                                  nodeAttributes->bias_tensor_uid(),
                                                  nodeAttributes->mean_tensor_uid(),
                                                  nodeAttributes->inv_variance_tensor_uid(),
                                                  nodeAttributes->y_tensor_uid()});
    }

    std::unique_ptr<IGpuGraphNodePlanExecutor>
        buildNodePlan(const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph& graph,
                      const hipdnn_flatbuffers_sdk::data_objects::Node& node) const override
    {
        const auto* nodeAttributes = node.attributes_as_BatchnormInferenceAttributes();
        if(nodeAttributes == nullptr)
        {
            throw std::runtime_error(
                "Node attributes are not of type BatchnormInferenceAttributes");
        }

        const auto& tensorMap = graph.getTensorMap();
        GpuBatchnormFwdInfParams params(*tensorMap.at(nodeAttributes->x_tensor_uid()),
                                        *tensorMap.at(nodeAttributes->scale_tensor_uid()),
                                        *tensorMap.at(nodeAttributes->bias_tensor_uid()),
                                        *tensorMap.at(nodeAttributes->mean_tensor_uid()),
                                        *tensorMap.at(nodeAttributes->inv_variance_tensor_uid()),
                                        *tensorMap.at(nodeAttributes->y_tensor_uid()),
                                        node.compute_data_type());

        return std::make_unique<GpuBatchnormFwdInfPlan>(std::move(params));
    }
};

} // namespace hipdnn_integration_tests::gpu_graph_executor::detail
