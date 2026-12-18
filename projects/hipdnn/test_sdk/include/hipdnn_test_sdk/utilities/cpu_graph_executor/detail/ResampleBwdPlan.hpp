// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include <memory>
#include <optional>
#include <stdexcept>
#include <unordered_map>
#include <variant>
#include <vector>

#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/GraphWrapper.hpp>
#include <hipdnn_flatbuffers_sdk/utilities/FlatbufferUtils.hpp>
#include <hipdnn_test_sdk/utilities/CpuFpReferenceResampleBwd.hpp>
#include <hipdnn_test_sdk/utilities/ResampleValidation.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/detail/ComputeTypeTensor.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/detail/IGraphNodePlanBuilder.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/detail/IGraphNodePlanExecutor.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/detail/PlanUtils.hpp>
#include <hipdnn_test_sdk/utilities/detail/FlatbufferTensorAttributesUtils.hpp>
#include <hipdnn_test_sdk/utilities/reference_rules/ResampleRules.hpp>

namespace hipdnn_test_sdk::detail
{

struct ResampleBwdParams
{
    ResampleBwdParams(
        const hipdnn_flatbuffers_sdk::data_objects::ResampleBwdAttributes& resampleAttributes,
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& dyAttributes,
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& dxAttributes,
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes* indexAttributes = nullptr,
        hipdnn_flatbuffers_sdk::data_objects::DataType computeDataType
        = hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT)
        : dyTensor(unpackTensorAttributes(dyAttributes))
        , dxTensor(unpackTensorAttributes(dxAttributes))
        , indexTensor(indexAttributes != nullptr
                          ? std::make_optional(unpackTensorAttributes(*indexAttributes))
                          : std::nullopt)
        , prePadding(hipdnn_flatbuffers_sdk::utilities::convertFlatBufferVectorToStdVector(
              resampleAttributes.pre_padding()))
        , postPadding(hipdnn_flatbuffers_sdk::utilities::convertFlatBufferVectorToStdVector(
              resampleAttributes.post_padding()))
        , stride(hipdnn_flatbuffers_sdk::utilities::convertFlatBufferVectorToStdVector(
              resampleAttributes.stride()))
        , window(hipdnn_flatbuffers_sdk::utilities::convertFlatBufferVectorToStdVector(
              resampleAttributes.window()))
        , mode(resampleAttributes.resample_mode())
        , paddingMode(resampleAttributes.padding_mode())
        , computeType(computeDataType)
    {
    }

    hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT dyTensor;
    hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT dxTensor;
    std::optional<hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT> indexTensor;
    std::vector<int64_t> prePadding;
    std::vector<int64_t> postPadding;
    std::vector<int64_t> stride;
    std::vector<int64_t> window;
    hipdnn_flatbuffers_sdk::data_objects::ResampleMode mode
        = hipdnn_flatbuffers_sdk::data_objects::ResampleMode::NOT_SET;
    hipdnn_flatbuffers_sdk::data_objects::PaddingMode paddingMode
        = hipdnn_flatbuffers_sdk::data_objects::PaddingMode::PADDING_NOT_SET;
    hipdnn_flatbuffers_sdk::data_objects::DataType computeType
        = hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT;
};

// The tensor data types are read at run time: dy is loaded into a compute-type copy, the gradient
// runs on it, and dx is stored back in its own type. The index tensor, when present, is INT32
// and is read directly.
class ResampleBwdPlan : public IGraphNodePlanExecutor
{
public:
    explicit ResampleBwdPlan(ResampleBwdParams&& params)
        : _params(std::move(params))
    {
    }

    std::vector<int64_t> getOutputTensorIds() const override
    {
        return {_params.dxTensor.uid};
    }

    void execute(const std::unordered_map<int64_t, void*>& variantPack) override
    {
        visitComputeType(_params.computeType, [&](auto computeTag) {
            using ComputeType = decltype(computeTag);

            auto dy = ComputeTypeTensor<ComputeType>::load(_params.dyTensor,
                                                           variantPack.at(_params.dyTensor.uid));
            auto dx = ComputeTypeTensor<ComputeType>::output(_params.dxTensor,
                                                             variantPack.at(_params.dxTensor.uid));

            std::unique_ptr<hipdnn_data_sdk::utilities::TensorBase<int32_t>> shallowIndexTensor;
            if(_params.indexTensor.has_value())
            {
                shallowIndexTensor = createShallowTensor<int32_t>(
                    *_params.indexTensor, variantPack.at(_params.indexTensor->uid));
            }

            utilities::CpuFpReferenceResampleBwd::
                backward<ComputeType, ComputeType, ComputeType, int32_t>(dy.tensor(),
                                                                         dx.tensor(),
                                                                         _params.prePadding,
                                                                         _params.postPadding,
                                                                         _params.stride,
                                                                         _params.window,
                                                                         _params.mode,
                                                                         _params.paddingMode,
                                                                         shallowIndexTensor.get());

            dx.store(_params.dxTensor, variantPack.at(_params.dxTensor.uid));
        });
    }

private:
    ResampleBwdParams _params;
};

class ResampleBwdPlanBuilder : public IGraphNodePlanBuilder
{
public:
    bool isApplicable(
        const hipdnn_flatbuffers_sdk::data_objects::Node& node,
        const std::unordered_map<int64_t,
                                 const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes*>&
            tensorMap) const override
    {
        const auto* nodeAttributes = node.attributes_as_ResampleBwdAttributes();
        if(nodeAttributes == nullptr)
        {
            return false;
        }

        CHECK_TENSOR_EXISTS(tensorMap, nodeAttributes->dy_tensor_uid());
        CHECK_TENSOR_EXISTS(tensorMap, nodeAttributes->dx_tensor_uid());
        if(nodeAttributes->index_tensor_uid().has_value())
        {
            CHECK_TENSOR_EXISTS(tensorMap, nodeAttributes->index_tensor_uid().value());
        }

        if(!utilities::reference_rules::acceptsResampleBwd(
               utilities::reference_rules::resampleBwdDataTypes(node, tensorMap)))
        {
            return false;
        }

        CHECK_NO_RAGGED_TENSORS(tensorMap);

        const auto* dyTensor = tensorMap.at(nodeAttributes->dy_tensor_uid());
        const auto* dxTensor = tensorMap.at(nodeAttributes->dx_tensor_uid());
        const auto* indexTensor = nodeAttributes->index_tensor_uid().has_value()
                                      ? tensorMap.at(nodeAttributes->index_tensor_uid().value())
                                      : nullptr;

        for(const auto* tensor : {dyTensor, dxTensor, indexTensor})
        {
            if(tensor != nullptr && hipdnn_flatbuffers_sdk::utilities::isPassByValueTensor(tensor))
            {
                return false;
            }
        }

        return utilities::checkResampleBwdNodeParams(
            dyTensor, dxTensor, indexTensor, *nodeAttributes);
    }

    std::unique_ptr<IGraphNodePlanExecutor>
        buildNodePlan(const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph& graph,
                      const hipdnn_flatbuffers_sdk::data_objects::Node& node) const override
    {
        const auto* nodeAttributes = node.attributes_as_ResampleBwdAttributes();
        if(nodeAttributes == nullptr)
        {
            throw std::runtime_error("Node attributes are not of type ResampleBwdAttributes");
        }

        const auto& tensorMap = graph.getTensorMap();
        const auto* indexPtr = nodeAttributes->index_tensor_uid().has_value()
                                   ? tensorMap.at(nodeAttributes->index_tensor_uid().value())
                                   : nullptr;

        return std::make_unique<ResampleBwdPlan>(
            ResampleBwdParams(*nodeAttributes,
                              *tensorMap.at(nodeAttributes->dy_tensor_uid()),
                              *tensorMap.at(nodeAttributes->dx_tensor_uid()),
                              indexPtr,
                              node.compute_data_type()));
    }
};

} // namespace hipdnn_test_sdk::detail
