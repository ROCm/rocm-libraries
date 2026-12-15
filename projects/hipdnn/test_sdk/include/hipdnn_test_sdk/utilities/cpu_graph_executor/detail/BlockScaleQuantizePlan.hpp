// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <optional>

#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/GraphWrapper.hpp>
#include <hipdnn_flatbuffers_sdk/utilities/FlatbufferUtils.hpp>
#include <hipdnn_test_sdk/utilities/BlockScaleValidation.hpp>
#include <hipdnn_test_sdk/utilities/CpuFpReferenceBlockScaleQuantize.hpp>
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

struct BlockScaleQuantizeParams
{
    BlockScaleQuantizeParams(
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& xAttributes,
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& yAttributes,
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& scaleAttributes,
        int32_t blockSize,
        std::optional<int64_t> axis = std::nullopt,
        hipdnn_flatbuffers_sdk::data_objects::DataType computeType
        = hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT)
        : xTensor(unpackTensorAttributes(xAttributes))
        , yTensor(unpackTensorAttributes(yAttributes))
        , scaleTensor(unpackTensorAttributes(scaleAttributes))
        , blockSize(blockSize)
        , axis(axis)
        , computeType(computeType)
    {
    }

    hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT xTensor;
    hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT yTensor;
    hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT scaleTensor;
    int32_t blockSize;
    std::optional<int64_t> axis;
    hipdnn_flatbuffers_sdk::data_objects::DataType computeType
        = hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT;
};

// The tensor data types are read at run time. x is loaded into a compute-type copy (used in
// place when it already has the compute type); the quantization itself is type specific (the
// scale is rounded up in the scale type, y is clamped to its own range, integers saturate), so y
// and the scale are written through the typed reference in their own storage types, picked by a
// run-time switch over the types the reference implements.
//
// Contract on BlockScaleQuantizeAttributes::transpose (cudnn-frontend@v1.24.0):
// `attributes.transpose` is strictly a frontend infer_properties_node() stride-inference hint
// (calling generateStridesWithPackedAxis on `y` and `scale`) and is never sent to or consumed by
// backend engines. Both CPU and GPU references operate purely on the materialized `y` and `scale`
// tensor strides.
class BlockScaleQuantizePlan : public IGraphNodePlanExecutor
{
public:
    explicit BlockScaleQuantizePlan(BlockScaleQuantizeParams&& params)
        : _params(std::move(params))
    {
    }

    std::vector<int64_t> getOutputTensorIds() const override
    {
        return {_params.yTensor.uid, _params.scaleTensor.uid};
    }

    void execute(const std::unordered_map<int64_t, void*>& variantPack) override
    {
        visitBlockScaleComputeType(_params.computeType, [&](auto computeTag) {
            using ComputeType = decltype(computeTag);

            auto x = ComputeTypeTensor<ComputeType>::load(_params.xTensor,
                                                          variantPack.at(_params.xTensor.uid));

            visitBlockScaleOutputType(_params.yTensor.data_type, [&](auto outputTag) {
                using OutputType = decltype(outputTag);

                visitBlockScaleScaleType(_params.scaleTensor.data_type, [&](auto scaleTag) {
                    using ScaleType = decltype(scaleTag);

                    const auto y = createShallowTensor<OutputType>(
                        _params.yTensor, variantPack.at(_params.yTensor.uid));
                    const auto scale = createShallowTensor<ScaleType>(
                        _params.scaleTensor, variantPack.at(_params.scaleTensor.uid));

                    utilities::CpuFpReferenceBlockScaleQuantize::
                        quantize<ComputeType, OutputType, ScaleType, ComputeType>(
                            x.tensor(), *y, *scale, _params.blockSize, _params.axis);
                });
            });
        });
    }

private:
    BlockScaleQuantizeParams _params;
};

class BlockScaleQuantizePlanBuilder : public IGraphNodePlanBuilder
{
public:
    bool isApplicable(
        const hipdnn_flatbuffers_sdk::data_objects::Node& node,
        const std::unordered_map<int64_t,
                                 const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes*>&
            tensorMap) const override
    {
        const auto* nodeAttributes = node.attributes_as_BlockScaleQuantizeAttributes();
        if(nodeAttributes == nullptr)
        {
            return false;
        }

        CHECK_TENSOR_EXISTS(tensorMap, nodeAttributes->x_tensor_uid());
        CHECK_TENSOR_EXISTS(tensorMap, nodeAttributes->y_tensor_uid());
        CHECK_TENSOR_EXISTS(tensorMap, nodeAttributes->scale_tensor_uid());

        if(!utilities::reference_rules::acceptsBlockScaleQuantize(
               utilities::reference_rules::blockScaleQuantizeDataTypes(node, tensorMap)))
        {
            return false;
        }

        CHECK_NO_RAGGED_TENSORS(tensorMap);

        const auto* xTensor = tensorMap.at(nodeAttributes->x_tensor_uid());
        const auto* yTensor = tensorMap.at(nodeAttributes->y_tensor_uid());
        const auto* scaleTensor = tensorMap.at(nodeAttributes->scale_tensor_uid());
        for(const auto* tensor : {xTensor, yTensor, scaleTensor})
        {
            if(hipdnn_flatbuffers_sdk::utilities::isPassByValueTensor(tensor))
            {
                return false;
            }
        }

        return utilities::checkBlockScaleQuantizeNodeParams(
            xTensor, yTensor, scaleTensor, *nodeAttributes);
    }

    std::unique_ptr<IGraphNodePlanExecutor>
        buildNodePlan(const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph& graph,
                      const hipdnn_flatbuffers_sdk::data_objects::Node& node) const override
    {
        const auto* nodeAttributes = node.attributes_as_BlockScaleQuantizeAttributes();
        if(nodeAttributes == nullptr)
        {
            throw std::runtime_error(
                "Node attributes are not of type BlockScaleQuantizeAttributes");
        }

        const auto& tensorMap = graph.getTensorMap();

        const auto blockSize = nodeAttributes->block_size();
        const auto axis = nodeAttributes->axis();

        BlockScaleQuantizeParams params(*tensorMap.at(nodeAttributes->x_tensor_uid()),
                                        *tensorMap.at(nodeAttributes->y_tensor_uid()),
                                        *tensorMap.at(nodeAttributes->scale_tensor_uid()),
                                        blockSize,
                                        axis,
                                        node.compute_data_type());

        return std::make_unique<BlockScaleQuantizePlan>(std::move(params));
    }
};

} // namespace hipdnn_test_sdk::detail
