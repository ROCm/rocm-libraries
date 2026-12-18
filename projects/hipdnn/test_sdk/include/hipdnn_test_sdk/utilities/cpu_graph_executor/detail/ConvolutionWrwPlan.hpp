// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <functional>
#include <variant>

#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/GraphWrapper.hpp>
#include <hipdnn_test_sdk/utilities/CpuFpReferenceConvolution.hpp>
#include <hipdnn_test_sdk/utilities/ReferenceDataTypeRules.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/detail/ComputeTypeTensor.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/detail/ConvolutionModeUtils.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/detail/IGraphNodePlanBuilder.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/detail/IGraphNodePlanExecutor.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/detail/PlanUtils.hpp>
#include <hipdnn_test_sdk/utilities/detail/FlatbufferTensorAttributesUtils.hpp>

namespace hipdnn_test_sdk::detail
{

struct ConvolutionWrwParams
{
    ConvolutionWrwParams() = default;
    ConvolutionWrwParams(const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& xAttributes,
                         const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& dwAttributes,
                         const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& dyAttributes,
                         const std::vector<int64_t>& prePadding,
                         const std::vector<int64_t>& postPadding,
                         const std::vector<int64_t>& stride,
                         const std::vector<int64_t>& dilation,
                         const hipdnn_flatbuffers_sdk::data_objects::ConvMode convolutionMode,
                         const hipdnn_flatbuffers_sdk::data_objects::DataType computeType
                         = hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT)
        : xTensor(unpackTensorAttributes(xAttributes))
        , dwTensor(unpackTensorAttributes(dwAttributes))
        , dyTensor(unpackTensorAttributes(dyAttributes))
        , prePadding(prePadding)
        , postPadding(postPadding)
        , stride(stride)
        , dilation(dilation)
        , convMode(convolutionMode)
        , computeType(computeType)
    {
    }

    hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT xTensor;
    hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT dwTensor;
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

// The tensor data types are read at run time: x and dy are loaded into compute-type copies, the
// weight gradient runs on those, and dw is stored back in its own type. wgrad writes every dw
// element and never reads its previous value, so dw is not loaded.
class ConvolutionWrwPlan : public IGraphNodePlanExecutor
{
public:
    explicit ConvolutionWrwPlan(ConvolutionWrwParams&& params)
        : _params(std::move(params))
    {
    }

    std::vector<int64_t> getOutputTensorIds() const override
    {
        return {_params.dwTensor.uid};
    }

    void execute(const std::unordered_map<int64_t, void*>& variantPack) override
    {
        visitComputeType(_params.computeType, [&](auto computeTag) {
            using ComputeType = decltype(computeTag);

            auto x = ComputeTypeTensor<ComputeType>::load(_params.xTensor,
                                                          variantPack.at(_params.xTensor.uid));
            auto dy = ComputeTypeTensor<ComputeType>::load(_params.dyTensor,
                                                           variantPack.at(_params.dyTensor.uid));
            auto dw = ComputeTypeTensor<ComputeType>::output(_params.dwTensor,
                                                             variantPack.at(_params.dwTensor.uid));

            const auto run = [&](hipdnn_data_sdk::utilities::TensorBase<ComputeType>& gradW) {
                utilities::CpuFpReferenceConvolution::
                    wgrad<ComputeType, ComputeType, ComputeType, ComputeType>(x.tensor(),
                                                                              gradW,
                                                                              dy.tensor(),
                                                                              _params.stride,
                                                                              _params.dilation,
                                                                              _params.prePadding,
                                                                              _params.postPadding);
            };
            // The reference computes cross-correlation: in convolution mode, the gradient of the
            // reflected filter, reflected back into dw.
            if(_params.convMode == hipdnn_flatbuffers_sdk::data_objects::ConvMode::CONVOLUTION)
            {
                hipdnn_data_sdk::utilities::Tensor<ComputeType> reflected(dw.tensor().dims(),
                                                                          dw.tensor().strides());
                run(reflected);
                reflectSpatialInto(reflected, dw.tensor());
            }
            else
            {
                run(dw.tensor());
            }

            dw.store(_params.dwTensor, variantPack.at(_params.dwTensor.uid));
        });
    }

private:
    ConvolutionWrwParams _params;
};

class ConvolutionWrwPlanBuilder : public IGraphNodePlanBuilder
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
        CHECK_TENSOR_EXISTS(tensorMap, nodeAttributes->dw_tensor_uid());
        CHECK_TENSOR_EXISTS(tensorMap, nodeAttributes->dy_tensor_uid());

        if(!utilities::reference_rules::acceptsConvolutionWrw(
               utilities::reference_rules::convolutionWrwDataTypes(node, tensorMap)))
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
        const auto* nodeAttributes = node.attributes_as_ConvolutionWrwAttributes();
        if(nodeAttributes == nullptr)
        {
            throw std::runtime_error("Node attributes are not of type ConvolutionWrwAttributes");
        }

        const auto& tensorMap = graph.getTensorMap();
        ConvolutionWrwParams params(
            *tensorMap.at(nodeAttributes->x_tensor_uid()),
            *tensorMap.at(nodeAttributes->dw_tensor_uid()),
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

        return std::make_unique<ConvolutionWrwPlan>(std::move(params));
    }
};

} // namespace hipdnn_test_sdk::detail
