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
#include <hipdnn_test_sdk/utilities/CpuFpReferenceResampleBwd.hpp>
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
        , prePadding(resampleAttributes.pre_padding()->begin(),
                     resampleAttributes.pre_padding()->end())
        , stride(resampleAttributes.stride()->begin(), resampleAttributes.stride()->end())
        , window(resampleAttributes.window()->begin(), resampleAttributes.window()->end())
        , mode(resampleAttributes.resample_mode())
        , paddingMode(resampleAttributes.padding_mode())
        , computeType(computeDataType)
    {
    }

    hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT dyTensor;
    hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT dxTensor;
    std::optional<hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT> indexTensor;
    std::vector<int64_t> prePadding;
    std::vector<int64_t> stride;
    std::vector<int64_t> window;
    hipdnn_flatbuffers_sdk::data_objects::ResampleMode mode;
    hipdnn_flatbuffers_sdk::data_objects::PaddingMode paddingMode;
    hipdnn_flatbuffers_sdk::data_objects::DataType computeType
        = hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT;
};

// The tensor data types are read at run time: dy is loaded into a compute-type copy, the gradient
// runs on it, and dx is stored back in its own type. The index tensor, when present, is INT32 or
// MIOpen's unsigned byte (carried as INT8, see visitResampleIndexType) and is read directly.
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

            visitResampleIndexType(
                _params.indexTensor.has_value()
                    ? _params.indexTensor->data_type
                    : hipdnn_flatbuffers_sdk::data_objects::DataType::INT32,
                [&](auto indexTag) {
                    using IndexType = decltype(indexTag);

                    std::unique_ptr<hipdnn_data_sdk::utilities::TensorBase<IndexType>>
                        shallowIndexTensor;
                    if(_params.indexTensor.has_value())
                    {
                        shallowIndexTensor = createShallowTensor<IndexType>(
                            *_params.indexTensor, variantPack.at(_params.indexTensor->uid));
                    }

                    utilities::CpuFpReferenceResampleBwd::
                        backward<ComputeType, ComputeType, ComputeType, IndexType>(
                            dy.tensor(),
                            dx.tensor(),
                            _params.prePadding,
                            _params.stride,
                            _params.window,
                            _params.mode,
                            _params.paddingMode,
                            shallowIndexTensor.get());
                });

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

        const auto mode = nodeAttributes->resample_mode();
        if(mode != hipdnn_flatbuffers_sdk::data_objects::ResampleMode::MAXPOOL
           && mode != hipdnn_flatbuffers_sdk::data_objects::ResampleMode::AVGPOOL_EXCLUDE_PADDING
           && mode != hipdnn_flatbuffers_sdk::data_objects::ResampleMode::AVGPOOL_INCLUDE_PADDING)
        {
            return false;
        }

        const auto paddingMode = nodeAttributes->padding_mode();
        if(paddingMode != hipdnn_flatbuffers_sdk::data_objects::PaddingMode::NEG_INF_PAD
           && paddingMode != hipdnn_flatbuffers_sdk::data_objects::PaddingMode::ZERO_PAD)
        {
            return false;
        }

        CHECK_TENSOR_EXISTS(tensorMap, nodeAttributes->dy_tensor_uid());
        CHECK_TENSOR_EXISTS(tensorMap, nodeAttributes->dx_tensor_uid());
        if(nodeAttributes->index_tensor_uid().has_value())
        {
            CHECK_TENSOR_EXISTS(tensorMap, nodeAttributes->index_tensor_uid().value());
        }

        // The shared rule is INT32-only because the GPU reference reads the index as INT32. This
        // plan also reads MIOpen's unsigned byte (INT8), so it asks the rule as the INT32 role.
        auto types = utilities::reference_rules::resampleBwdDataTypes(node, tensorMap);
        if(types.index == hipdnn_flatbuffers_sdk::data_objects::DataType::INT8)
        {
            types.index = hipdnn_flatbuffers_sdk::data_objects::DataType::INT32;
        }
        if(!utilities::reference_rules::acceptsResampleBwd(types))
        {
            return false;
        }

        // Max pooling routes each gradient through the index the forward pass recorded.
        return mode != hipdnn_flatbuffers_sdk::data_objects::ResampleMode::MAXPOOL
               || nodeAttributes->index_tensor_uid().has_value();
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
