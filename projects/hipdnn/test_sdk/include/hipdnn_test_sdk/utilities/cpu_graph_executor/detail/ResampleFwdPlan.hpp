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
#include <hipdnn_test_sdk/utilities/CpuFpReferenceResampleFwd.hpp>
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
        , prePadding(resampleAttributes.pre_padding()->begin(),
                     resampleAttributes.pre_padding()->end())
        , stride(resampleAttributes.stride()->begin(), resampleAttributes.stride()->end())
        , window(resampleAttributes.window()->begin(), resampleAttributes.window()->end())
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
    std::vector<int64_t> stride;
    std::vector<int64_t> window;
    hipdnn_flatbuffers_sdk::data_objects::ResampleMode mode;
    hipdnn_flatbuffers_sdk::data_objects::PaddingMode paddingMode;
    bool generateIndex;
    hipdnn_flatbuffers_sdk::data_objects::DataType computeType
        = hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT;
};

// The tensor data types are read at run time: x is loaded into a compute-type copy, the pooling
// runs on it, and y is stored back in its own type. The index tensor, when present, is INT32 or
// MIOpen's unsigned byte (carried as INT8, see visitResampleIndexType) and is written directly.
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

            visitResampleIndexType(
                _params.indexTensor.has_value()
                    ? _params.indexTensor->data_type
                    : hipdnn_flatbuffers_sdk::data_objects::DataType::INT32,
                [&](auto indexTag) {
                    using IndexType = decltype(indexTag);

                    std::unique_ptr<hipdnn_data_sdk::utilities::TensorBase<IndexType>>
                        shallowIndexTensor;
                    if(_params.generateIndex)
                    {
                        shallowIndexTensor = createShallowTensor<IndexType>(
                            *_params.indexTensor, variantPack.at(_params.indexTensor->uid));
                    }

                    utilities::CpuFpReferenceResampleFwd::
                        forward<ComputeType, ComputeType, ComputeType, IndexType>(
                            x.tensor(),
                            y.tensor(),
                            _params.prePadding,
                            _params.stride,
                            _params.window,
                            _params.mode,
                            _params.paddingMode,
                            shallowIndexTensor.get());
                });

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

        CHECK_TENSOR_EXISTS(tensorMap, nodeAttributes->x_tensor_uid());
        CHECK_TENSOR_EXISTS(tensorMap, nodeAttributes->y_tensor_uid());
        if(nodeAttributes->index_tensor_uid().has_value())
        {
            CHECK_TENSOR_EXISTS(tensorMap, nodeAttributes->index_tensor_uid().value());
        }

        // The shared rule is INT32-only because the GPU reference reads the index as INT32. This
        // plan also reads MIOpen's unsigned byte (INT8), so it asks the rule as the INT32 role.
        auto types = utilities::reference_rules::resampleFwdDataTypes(node, tensorMap);
        if(types.index == hipdnn_flatbuffers_sdk::data_objects::DataType::INT8)
        {
            types.index = hipdnn_flatbuffers_sdk::data_objects::DataType::INT32;
        }
        return utilities::reference_rules::acceptsResampleFwd(types);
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
