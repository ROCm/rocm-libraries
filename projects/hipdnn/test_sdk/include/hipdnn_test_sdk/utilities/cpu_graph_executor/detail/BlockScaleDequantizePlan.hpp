// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <functional>
#include <optional>
#include <variant>

#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/GraphWrapper.hpp>
#include <hipdnn_flatbuffers_sdk/utilities/FlatbufferUtils.hpp>
#include <hipdnn_test_sdk/utilities/BlockScaleValidation.hpp>
#include <hipdnn_test_sdk/utilities/CpuFpReferenceBlockScaleDequantize.hpp>
#include <hipdnn_test_sdk/utilities/FlatbufferDatatypeMapping.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/detail/BlockScaleTypeVisitors.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/detail/ComputeTypeTensor.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/detail/IGraphNodePlanBuilder.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/detail/IGraphNodePlanExecutor.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/detail/PlanUtils.hpp>
#include <hipdnn_test_sdk/utilities/detail/FlatbufferTensorAttributesUtils.hpp>
#include <hipdnn_test_sdk/utilities/reference_rules/BlockScaleRules.hpp>

namespace hipdnn_test_sdk::detail
{

struct BlockScaleDequantizeParams
{
    BlockScaleDequantizeParams(
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& xAttributes,
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& scaleAttributes,
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& yAttributes,
        std::vector<int32_t> blockSize,
        bool isNegativeScale,
        hipdnn_flatbuffers_sdk::data_objects::DataType computeType
        = hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT)
        : xTensor(unpackTensorAttributes(xAttributes))
        , scaleTensor(unpackTensorAttributes(scaleAttributes))
        , yTensor(unpackTensorAttributes(yAttributes))
        , blockSize(std::move(blockSize))
        , isNegativeScale(isNegativeScale)
        , computeType(computeType)
    {
    }

    hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT xTensor;
    hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT scaleTensor;
    hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT yTensor;
    std::vector<int32_t> blockSize;
    bool isNegativeScale;
    hipdnn_flatbuffers_sdk::data_objects::DataType computeType
        = hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT;
};

// The tensor data types are read at run time: x and the scale are loaded into compute-type
// copies, the dequantization runs on those, and y is stored back in its own type.
class BlockScaleDequantizePlan : public IGraphNodePlanExecutor
{
public:
    explicit BlockScaleDequantizePlan(BlockScaleDequantizeParams&& params)
        : _params(std::move(params))
    {
    }

    std::vector<int64_t> getOutputTensorIds() const override
    {
        return {_params.yTensor.uid};
    }

    void execute(const std::unordered_map<int64_t, void*>& variantPack) override
    {
        visitBlockScaleComputeType(_params.computeType, [&](auto computeTag) {
            using ComputeType = decltype(computeTag);

            auto x = ComputeTypeTensor<ComputeType>::load(_params.xTensor,
                                                          variantPack.at(_params.xTensor.uid));
            auto scale = ComputeTypeTensor<ComputeType>::load(
                _params.scaleTensor, variantPack.at(_params.scaleTensor.uid));
            auto y = ComputeTypeTensor<ComputeType>::output(_params.yTensor,
                                                            variantPack.at(_params.yTensor.uid));

            utilities::CpuFpReferenceBlockScaleDequantize::
                dequantize<ComputeType, ComputeType, ComputeType, ComputeType>(
                    x.tensor(),
                    scale.tensor(),
                    y.tensor(),
                    _params.blockSize,
                    _params.isNegativeScale);

            y.store(_params.yTensor, variantPack.at(_params.yTensor.uid));
        });
    }

private:
    BlockScaleDequantizeParams _params;
};

class BlockScaleDequantizePlanBuilder : public IGraphNodePlanBuilder
{
public:
    bool isApplicable(
        const hipdnn_flatbuffers_sdk::data_objects::Node& node,
        const std::unordered_map<int64_t,
                                 const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes*>&
            tensorMap) const override
    {
        const auto* nodeAttributes = node.attributes_as_BlockScaleDequantizeAttributes();
        if(nodeAttributes == nullptr)
        {
            return false;
        }

        CHECK_TENSOR_EXISTS(tensorMap, nodeAttributes->x_tensor_uid());
        CHECK_TENSOR_EXISTS(tensorMap, nodeAttributes->y_tensor_uid());
        CHECK_TENSOR_EXISTS(tensorMap, nodeAttributes->scale_tensor_uid());

        if(!utilities::reference_rules::acceptsBlockScaleDequantize(
               utilities::reference_rules::blockScaleDequantizeDataTypes(node, tensorMap)))
        {
            return false;
        }

        CHECK_NO_RAGGED_TENSORS(tensorMap);

        const auto* xTensor = tensorMap.at(nodeAttributes->x_tensor_uid());
        const auto* scaleTensor = tensorMap.at(nodeAttributes->scale_tensor_uid());
        const auto* yTensor = tensorMap.at(nodeAttributes->y_tensor_uid());
        for(const auto* tensor : {xTensor, scaleTensor, yTensor})
        {
            if(hipdnn_flatbuffers_sdk::utilities::isPassByValueTensor(tensor))
            {
                return false;
            }
        }

        return utilities::checkBlockScaleDequantizeNodeParams(
            xTensor, scaleTensor, yTensor, *nodeAttributes);
    }

    std::unique_ptr<IGraphNodePlanExecutor>
        buildNodePlan(const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph& graph,
                      const hipdnn_flatbuffers_sdk::data_objects::Node& node) const override
    {
        const auto* nodeAttributes = node.attributes_as_BlockScaleDequantizeAttributes();
        if(nodeAttributes == nullptr)
        {
            throw std::runtime_error(
                "Node attributes are not of type BlockScaleDequantizeAttributes");
        }

        const auto& tensorMap = graph.getTensorMap();

        std::vector<int32_t> blockSize;
        if(nodeAttributes->block_size() != nullptr)
        {
            const auto* bs = nodeAttributes->block_size();
            blockSize.assign(bs->begin(), bs->end());
        }

        BlockScaleDequantizeParams params(*tensorMap.at(nodeAttributes->x_tensor_uid()),
                                          *tensorMap.at(nodeAttributes->scale_tensor_uid()),
                                          *tensorMap.at(nodeAttributes->y_tensor_uid()),
                                          std::move(blockSize),
                                          nodeAttributes->is_negative_scale(),
                                          node.compute_data_type());

        return std::make_unique<BlockScaleDequantizePlan>(std::move(params));
    }
};
} // namespace hipdnn_test_sdk::detail
