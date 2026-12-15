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
#include <hipdnn_test_sdk/utilities/CpuFpReferenceResampleFwd.hpp>
#include <hipdnn_test_sdk/utilities/ResampleValidation.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/detail/ComputeTypeTensor.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/detail/IGraphNodePlanBuilder.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/detail/IGraphNodePlanExecutor.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/detail/PlanUtils.hpp>
#include <hipdnn_test_sdk/utilities/detail/FlatbufferTensorAttributesUtils.hpp>
#include <hipdnn_test_sdk/utilities/reference_rules/ResampleRules.hpp>

namespace hipdnn_test_sdk::detail
{

struct ResampleFwdParams
{
    ResampleFwdParams(
        const hipdnn_flatbuffers_sdk::data_objects::ResampleFwdAttributes& resampleAttributes,
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& xAttributes,
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& yAttributes,
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes* indexAttributes = nullptr,
        hipdnn_flatbuffers_sdk::data_objects::DataType computeDataType
        = hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT)
        : xTensor(unpackTensorAttributes(xAttributes))
        , yTensor(unpackTensorAttributes(yAttributes))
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
        , generateIndex(indexAttributes != nullptr)
        , computeType(computeDataType)
    {
    }

    hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT xTensor;
    hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT yTensor;
    std::optional<hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT> indexTensor;
    std::vector<int64_t> prePadding;
    std::vector<int64_t> postPadding;
    std::vector<int64_t> stride;
    std::vector<int64_t> window;
    hipdnn_flatbuffers_sdk::data_objects::ResampleMode mode
        = hipdnn_flatbuffers_sdk::data_objects::ResampleMode::NOT_SET;
    hipdnn_flatbuffers_sdk::data_objects::PaddingMode paddingMode
        = hipdnn_flatbuffers_sdk::data_objects::PaddingMode::PADDING_NOT_SET;
    bool generateIndex = false;
    hipdnn_flatbuffers_sdk::data_objects::DataType computeType
        = hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT;
};

// The tensor data types are read at run time: x is loaded into a compute-type copy, the pooling
// runs on it, and y is stored back in its own type. The index tensor, when present, is INT32 and
// is written directly.
class ResampleFwdPlan : public IGraphNodePlanExecutor
{
public:
    explicit ResampleFwdPlan(ResampleFwdParams&& params)
        : _params(std::move(params))
    {
    }

    std::vector<int64_t> getOutputTensorIds() const override
    {
        std::vector<int64_t> ids = {_params.yTensor.uid};
        if(_params.indexTensor.has_value())
        {
            ids.push_back(_params.indexTensor->uid);
        }
        return ids;
    }

    void execute(const std::unordered_map<int64_t, void*>& variantPack) override
    {
        visitComputeType(_params.computeType, [&](auto computeTag) {
            using ComputeType = decltype(computeTag);

            auto x = ComputeTypeTensor<ComputeType>::load(_params.xTensor,
                                                          variantPack.at(_params.xTensor.uid));
            auto y = ComputeTypeTensor<ComputeType>::output(_params.yTensor,
                                                            variantPack.at(_params.yTensor.uid));

            std::unique_ptr<hipdnn_data_sdk::utilities::TensorBase<int32_t>> shallowIndexTensor;
            if(_params.generateIndex)
            {
                shallowIndexTensor = createShallowTensor<int32_t>(
                    *_params.indexTensor, variantPack.at(_params.indexTensor->uid));
            }

            utilities::CpuFpReferenceResampleFwd::
                forward<ComputeType, ComputeType, ComputeType, int32_t>(x.tensor(),
                                                                        y.tensor(),
                                                                        _params.prePadding,
                                                                        _params.postPadding,
                                                                        _params.stride,
                                                                        _params.window,
                                                                        _params.mode,
                                                                        _params.paddingMode,
                                                                        shallowIndexTensor.get());

            y.store(_params.yTensor, variantPack.at(_params.yTensor.uid));
        });
    }

private:
    ResampleFwdParams _params;
};

class ResampleFwdPlanBuilder : public IGraphNodePlanBuilder
{
public:
    bool isApplicable(
        const hipdnn_flatbuffers_sdk::data_objects::Node& node,
        const std::unordered_map<int64_t,
                                 const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes*>&
            tensorMap) const override
    {
        const auto* nodeAttributes = node.attributes_as_ResampleFwdAttributes();
        if(nodeAttributes == nullptr)
        {
            return false;
        }

        CHECK_TENSOR_EXISTS(tensorMap, nodeAttributes->x_tensor_uid());
        CHECK_TENSOR_EXISTS(tensorMap, nodeAttributes->y_tensor_uid());
        if(nodeAttributes->index_tensor_uid().has_value())
        {
            CHECK_TENSOR_EXISTS(tensorMap, nodeAttributes->index_tensor_uid().value());
        }

        if(!utilities::reference_rules::acceptsResampleFwd(
               utilities::reference_rules::resampleFwdDataTypes(node, tensorMap)))
        {
            return false;
        }

        CHECK_NO_RAGGED_TENSORS(tensorMap);

        const auto* xTensor = tensorMap.at(nodeAttributes->x_tensor_uid());
        const auto* yTensor = tensorMap.at(nodeAttributes->y_tensor_uid());
        const auto* indexTensor = nodeAttributes->index_tensor_uid().has_value()
                                      ? tensorMap.at(nodeAttributes->index_tensor_uid().value())
                                      : nullptr;

        for(const auto* tensor : {xTensor, yTensor, indexTensor})
        {
            if(tensor != nullptr && hipdnn_flatbuffers_sdk::utilities::isPassByValueTensor(tensor))
            {
                return false;
            }
        }

        return utilities::checkResampleFwdNodeParams(
            xTensor, yTensor, indexTensor, *nodeAttributes);
    }

    std::unique_ptr<IGraphNodePlanExecutor>
        buildNodePlan(const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph& graph,
                      const hipdnn_flatbuffers_sdk::data_objects::Node& node) const override
    {
        const auto* nodeAttributes = node.attributes_as_ResampleFwdAttributes();
        if(nodeAttributes == nullptr)
        {
            throw std::runtime_error("Node attributes are not of type ResampleFwdAttributes");
        }

        const auto& tensorMap = graph.getTensorMap();
        const auto* indexPtr = nodeAttributes->index_tensor_uid().has_value()
                                   ? tensorMap.at(nodeAttributes->index_tensor_uid().value())
                                   : nullptr;

        return std::make_unique<ResampleFwdPlan>(
            ResampleFwdParams(*nodeAttributes,
                              *tensorMap.at(nodeAttributes->x_tensor_uid()),
                              *tensorMap.at(nodeAttributes->y_tensor_uid()),
                              indexPtr,
                              node.compute_data_type()));
    }
};

} // namespace hipdnn_test_sdk::detail
