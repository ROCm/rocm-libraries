// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <hipdnn-gpu-ref/GpuFpReferenceConvolution.hpp>
#include <hipdnn_flatbuffers_sdk/data_objects/convolution_wrw_attributes_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/FlatbufferTypeHelpers.hpp>
#include <hipdnn_flatbuffers_sdk/utilities/FlatbufferUtils.hpp>
#include <hipdnn_plugin_sdk/RuntimePassByValue.hpp>
#include <hipdnn_test_sdk/utilities/ConvolutionValidation.hpp>
#include <hipdnn_test_sdk/utilities/ReferenceDataTypeRules.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/detail/PlanUtils.hpp>
#include <hipdnn_test_sdk/utilities/detail/FlatbufferTensorAttributesUtils.hpp>

#include "GpuScalarOperand.hpp"
#include "IGpuGraphNodePlanBuilder.hpp"
#include "IGpuGraphNodePlanExecutor.hpp"

namespace hipdnn_integration_tests::gpu_graph_executor::detail
{

struct GpuConvolutionWrwPlanParams
{
    GpuConvolutionWrwPlanParams() = default;
    GpuConvolutionWrwPlanParams(
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& xAttributes,
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& dyAttributes,
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& dwAttributes,
        const std::vector<int64_t>& prePadding,
        const std::vector<int64_t>& postPadding,
        const std::vector<int64_t>& stride,
        const std::vector<int64_t>& dilation,
        const hipdnn_flatbuffers_sdk::data_objects::ConvMode convolutionMode,
        const hipdnn_flatbuffers_sdk::data_objects::DataType computeType
        = hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT)
        : xTensor(hipdnn_test_sdk::detail::unpackTensorAttributes(xAttributes))
        , dyTensor(hipdnn_test_sdk::detail::unpackTensorAttributes(dyAttributes))
        , dwTensor(hipdnn_test_sdk::detail::unpackTensorAttributes(dwAttributes))
        , prePadding(prePadding)
        , postPadding(postPadding)
        , stride(stride)
        , dilation(dilation)
        , convMode(convolutionMode)
        , computeType(computeType)
    {
    }

    hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT xTensor;
    hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT dyTensor;
    hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT dwTensor;
    std::vector<int64_t> prePadding;
    std::vector<int64_t> postPadding;
    std::vector<int64_t> stride;
    std::vector<int64_t> dilation;
    hipdnn_flatbuffers_sdk::data_objects::ConvMode convMode
        = hipdnn_flatbuffers_sdk::data_objects::ConvMode::CROSS_CORRELATION;
    hipdnn_flatbuffers_sdk::data_objects::DataType computeType
        = hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT;
};

// The tensor data types are read at run time and passed to HipRTC as kernel defines; the
// kernel for a type combination is compiled the first time it is launched.
class GpuConvolutionWrwPlan : public IGpuGraphNodePlanExecutor
{
public:
    explicit GpuConvolutionWrwPlan(GpuConvolutionWrwPlanParams&& params)
        : _params(std::move(params))
    {
    }

    void execute(const std::unordered_map<int64_t, void*>& variantPack) override
    {
        hipdnn_gpu_ref::GpuFpReferenceConvolution::wgrad(_params.xTensor.data_type,
                                                         _params.dwTensor.data_type,
                                                         _params.dyTensor.data_type,
                                                         _params.computeType,
                                                         variantPack.at(_params.xTensor.uid),
                                                         variantPack.at(_params.dwTensor.uid),
                                                         variantPack.at(_params.dyTensor.uid),
                                                         _params.xTensor.dims,
                                                         _params.dwTensor.dims,
                                                         _params.dyTensor.dims,
                                                         _params.xTensor.strides,
                                                         _params.dwTensor.strides,
                                                         _params.dyTensor.strides,
                                                         _params.stride,
                                                         _params.dilation,
                                                         _params.prePadding,
                                                         _params.postPadding,
                                                         1.0,
                                                         0.0,
                                                         _params.convMode);
    }

private:
    GpuConvolutionWrwPlanParams _params;
};

class GpuConvolutionWrwPlanBuilder : public IGpuGraphNodePlanBuilder
{
public:
    bool isApplicable(
        const hipdnn_flatbuffers_sdk::data_objects::Node& node,
        const std::unordered_map<int64_t,
                                 const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes*>&
            tensorMap) const override
    {
        const auto* nodeAttributes = node.attributes_as_ConvolutionWrwAttributes();
        if(nodeAttributes == nullptr)
        {
            return false;
        }

        CHECK_TENSOR_EXISTS(tensorMap, nodeAttributes->x_tensor_uid());
        CHECK_TENSOR_EXISTS(tensorMap, nodeAttributes->dy_tensor_uid());
        CHECK_TENSOR_EXISTS(tensorMap, nodeAttributes->dw_tensor_uid());

        if(!hipdnn_test_sdk::utilities::reference_rules::acceptsConvolutionWrw(
               hipdnn_test_sdk::utilities::reference_rules::convolutionWrwDataTypes(node,
                                                                                    tensorMap)))
        {
            return false;
        }

        CHECK_NO_RAGGED_TENSORS(tensorMap);

        if(anyNonScalarOperandIsPassByValue(tensorMap,
                                            {nodeAttributes->x_tensor_uid(),
                                             nodeAttributes->dy_tensor_uid(),
                                             nodeAttributes->dw_tensor_uid()}))
        {
            return false;
        }

        return hipdnn_test_sdk::utilities::checkConvolutionNodeParams(
            tensorMap.at(nodeAttributes->x_tensor_uid()),
            tensorMap.at(nodeAttributes->dw_tensor_uid()),
            tensorMap.at(nodeAttributes->dy_tensor_uid()),
            *nodeAttributes);
    }

    std::unique_ptr<IGpuGraphNodePlanExecutor>
        buildNodePlan(const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph& graph,
                      const hipdnn_flatbuffers_sdk::data_objects::Node& node) const override
    {
        const auto* nodeAttributes = node.attributes_as_ConvolutionWrwAttributes();
        if(nodeAttributes == nullptr)
        {
            throw std::runtime_error("Node attributes are not of type ConvolutionWrwAttributes");
        }

        const auto& tensorMap = graph.getTensorMap();
        GpuConvolutionWrwPlanParams params(
            *tensorMap.at(nodeAttributes->x_tensor_uid()),
            *tensorMap.at(nodeAttributes->dy_tensor_uid()),
            *tensorMap.at(nodeAttributes->dw_tensor_uid()),
            hipdnn_flatbuffers_sdk::utilities::convertFlatBufferVectorToStdVector(
                nodeAttributes->pre_padding()),
            hipdnn_flatbuffers_sdk::utilities::convertFlatBufferVectorToStdVector(
                nodeAttributes->post_padding()),
            hipdnn_flatbuffers_sdk::utilities::convertFlatBufferVectorToStdVector(
                nodeAttributes->stride()),
            hipdnn_flatbuffers_sdk::utilities::convertFlatBufferVectorToStdVector(
                nodeAttributes->dilation()),
            nodeAttributes->conv_mode(),
            node.compute_data_type());

        return std::make_unique<GpuConvolutionWrwPlan>(std::move(params));
    }
};

} // namespace hipdnn_integration_tests::gpu_graph_executor::detail
