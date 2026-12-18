// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <functional>
#include <variant>

#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/GraphWrapper.hpp>
#include <hipdnn_flatbuffers_sdk/utilities/FlatbufferUtils.hpp>
#include <hipdnn_test_sdk/utilities/ConvolutionValidation.hpp>
#include <hipdnn_test_sdk/utilities/CpuFpReferenceConvolution.hpp>
#include <hipdnn_test_sdk/utilities/ReferenceDataTypeRules.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/detail/ComputeTypeTensor.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/detail/IGraphNodePlanBuilder.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/detail/IGraphNodePlanExecutor.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/detail/PlanUtils.hpp>
#include <hipdnn_test_sdk/utilities/detail/FlatbufferTensorAttributesUtils.hpp>

namespace hipdnn_test_sdk::detail
{

struct ConvolutionBwdParams
{
    ConvolutionBwdParams() = default;
    ConvolutionBwdParams(const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& dxAttributes,
                         const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& wAttributes,
                         const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& dyAttributes,
                         const std::vector<int64_t>& prePadding,
                         const std::vector<int64_t>& postPadding,
                         const std::vector<int64_t>& stride,
                         const std::vector<int64_t>& dilation,
                         const hipdnn_flatbuffers_sdk::data_objects::ConvMode convolutionMode,
                         const hipdnn_flatbuffers_sdk::data_objects::DataType computeType
                         = hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT)
        : dxTensor(unpackTensorAttributes(dxAttributes))
        , wTensor(unpackTensorAttributes(wAttributes))
        , dyTensor(unpackTensorAttributes(dyAttributes))
        , prePadding(prePadding)
        , postPadding(postPadding)
        , stride(stride)
        , dilation(dilation)
        , convMode(convolutionMode)
        , computeType(computeType)
    {
    }

    hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT dxTensor;
    hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT wTensor;
    hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT dyTensor;
    std::vector<int64_t> prePadding;
    std::vector<int64_t> postPadding;
    std::vector<int64_t> stride;
    std::vector<int64_t> dilation;
    hipdnn_flatbuffers_sdk::data_objects::ConvMode convMode
        = hipdnn_flatbuffers_sdk::data_objects::ConvMode::CROSS_CORRELATION;
    hipdnn_flatbuffers_sdk::data_objects::DataType computeType
        = hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT;
};

// The tensor data types are read at run time: dy and w are loaded into compute-type copies, the
// data gradient runs on those, and dx is stored back in its own type. dgrad writes every dx
// element and never reads its previous value, so dx is not loaded.
class ConvolutionBwdPlan : public IGraphNodePlanExecutor
{
public:
    explicit ConvolutionBwdPlan(ConvolutionBwdParams&& params)
        : _params(std::move(params))
    {
    }

    std::vector<int64_t> getOutputTensorIds() const override
    {
        return {_params.dxTensor.uid};
    }

    void execute(const std::unordered_map<int64_t, void*>& variantPack) override
    {
        visitConvComputeType(_params.computeType, [&](auto computeTag) {
            using ComputeType = decltype(computeTag);

            auto dy = ComputeTypeTensor<ComputeType>::load(_params.dyTensor,
                                                           variantPack.at(_params.dyTensor.uid));
            auto w = ComputeTypeTensor<ComputeType>::load(_params.wTensor,
                                                          variantPack.at(_params.wTensor.uid));
            auto dx = ComputeTypeTensor<ComputeType>::output(_params.dxTensor,
                                                             variantPack.at(_params.dxTensor.uid));

            utilities::CpuFpReferenceConvolution::
                dgrad<ComputeType, ComputeType, ComputeType, ComputeType>(dx.tensor(),
                                                                          w.tensor(),
                                                                          dy.tensor(),
                                                                          _params.stride,
                                                                          _params.dilation,
                                                                          _params.prePadding,
                                                                          _params.postPadding,
                                                                          _params.convMode);

            dx.store(_params.dxTensor, variantPack.at(_params.dxTensor.uid));
        });
    }

private:
    ConvolutionBwdParams _params;
};

class ConvolutionBwdPlanBuilder : public IGraphNodePlanBuilder
{
public:
    bool isApplicable(
        const hipdnn_flatbuffers_sdk::data_objects::Node& node,
        const std::unordered_map<int64_t,
                                 const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes*>&
            tensorMap) const override
    {
        const auto* nodeAttributes = node.attributes_as_ConvolutionBwdAttributes();
        if(nodeAttributes == nullptr)
        {
            return false;
        }

        CHECK_TENSOR_EXISTS(tensorMap, nodeAttributes->dx_tensor_uid());
        CHECK_TENSOR_EXISTS(tensorMap, nodeAttributes->w_tensor_uid());
        CHECK_TENSOR_EXISTS(tensorMap, nodeAttributes->dy_tensor_uid());

        if(!utilities::reference_rules::acceptsConvolutionBwd(
               utilities::reference_rules::convolutionBwdDataTypes(node, tensorMap)))
        {
            return false;
        }

        CHECK_NO_RAGGED_TENSORS(tensorMap);

        const auto* dxTensor = tensorMap.at(nodeAttributes->dx_tensor_uid());
        const auto* wTensor = tensorMap.at(nodeAttributes->w_tensor_uid());
        const auto* dyTensor = tensorMap.at(nodeAttributes->dy_tensor_uid());
        for(const auto* tensor : {dxTensor, wTensor, dyTensor})
        {
            if(hipdnn_flatbuffers_sdk::utilities::isPassByValueTensor(tensor))
            {
                return false;
            }
        }

        return utilities::checkConvolutionNodeParams(dxTensor, wTensor, dyTensor, *nodeAttributes);
    }

    std::unique_ptr<IGraphNodePlanExecutor>
        buildNodePlan(const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph& graph,
                      const hipdnn_flatbuffers_sdk::data_objects::Node& node) const override
    {
        const auto* nodeAttributes = node.attributes_as_ConvolutionBwdAttributes();
        if(nodeAttributes == nullptr)
        {
            throw std::runtime_error("Node attributes are not of type ConvolutionBwdAttributes");
        }

        const auto& tensorMap = graph.getTensorMap();
        ConvolutionBwdParams params(
            *tensorMap.at(nodeAttributes->dx_tensor_uid()),
            *tensorMap.at(nodeAttributes->w_tensor_uid()),
            *tensorMap.at(nodeAttributes->dy_tensor_uid()),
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

        return std::make_unique<ConvolutionBwdPlan>(std::move(params));
    }
};

} // namespace hipdnn_test_sdk::detail
