// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <hipdnn-gpu-ref/GpuFpReferenceBlockScale.hpp>
#include <hipdnn_test_sdk/utilities/FlatbufferDatatypeMapping.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/detail/PlanUtils.hpp>
#include <hipdnn_test_sdk/utilities/detail/FlatbufferTensorAttributesUtils.hpp>
#include <hipdnn_test_sdk/utilities/reference_rules/BlockScaleRules.hpp>

#include "IGpuGraphNodePlanBuilder.hpp"
#include "IGpuGraphNodePlanExecutor.hpp"

namespace hipdnn_integration_tests::gpu_graph_executor::detail
{

struct GpuBlockScaleQuantizeParams
{
    hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT x;
    hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT y;
    hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT scale;
    int32_t blockSize;
    std::optional<int64_t> axis;
    hipdnn_flatbuffers_sdk::data_objects::DataType computeType;
};

struct GpuBlockScaleDequantizeParams
{
    hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT x;
    hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT scale;
    hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT y;
    std::vector<int32_t> blockSize;
    bool isNegativeScale;
    hipdnn_flatbuffers_sdk::data_objects::DataType computeType;
};

// The tensor data types are read at run time and passed to HipRTC as kernel defines; the kernel
// for a type combination is compiled the first time it is launched.
class GpuBlockScaleQuantizePlan : public IGpuGraphNodePlanExecutor
{
public:
    explicit GpuBlockScaleQuantizePlan(GpuBlockScaleQuantizeParams params)
        : _params(std::move(params))
    {
    }

    void execute(const std::unordered_map<int64_t, void*>& variantPack) override
    {
        hipdnn_gpu_ref::GpuFpReferenceBlockScale::quantize(_params.x.data_type,
                                                           _params.y.data_type,
                                                           _params.scale.data_type,
                                                           _params.computeType,
                                                           variantPack.at(_params.x.uid),
                                                           variantPack.at(_params.y.uid),
                                                           variantPack.at(_params.scale.uid),
                                                           _params.x.dims,
                                                           _params.y.dims,
                                                           _params.scale.dims,
                                                           _params.x.strides,
                                                           _params.y.strides,
                                                           _params.scale.strides,
                                                           _params.blockSize,
                                                           _params.axis);
    }

private:
    GpuBlockScaleQuantizeParams _params;
};

class GpuBlockScaleDequantizePlan : public IGpuGraphNodePlanExecutor
{
public:
    explicit GpuBlockScaleDequantizePlan(GpuBlockScaleDequantizeParams params)
        : _params(std::move(params))
    {
    }

    void execute(const std::unordered_map<int64_t, void*>& variantPack) override
    {
        hipdnn_gpu_ref::GpuFpReferenceBlockScale::dequantize(_params.x.data_type,
                                                             _params.scale.data_type,
                                                             _params.y.data_type,
                                                             _params.computeType,
                                                             variantPack.at(_params.x.uid),
                                                             variantPack.at(_params.scale.uid),
                                                             variantPack.at(_params.y.uid),
                                                             _params.x.dims,
                                                             _params.scale.dims,
                                                             _params.y.dims,
                                                             _params.x.strides,
                                                             _params.scale.strides,
                                                             _params.y.strides,
                                                             _params.blockSize,
                                                             _params.isNegativeScale);
    }

private:
    GpuBlockScaleDequantizeParams _params;
};

inline bool
    validTensorMetadata(const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& tensor)
{
    return tensor.dims() != nullptr && tensor.strides() != nullptr && !tensor.dims()->empty()
           && tensor.dims()->size() == tensor.strides()->size()
           && tensor.dims()->size() <= hipdnn_gpu_ref::GpuFpReferenceBlockScale::MAX_TENSOR_RANK;
}

class GpuBlockScaleQuantizePlanBuilder : public IGpuGraphNodePlanBuilder
{
public:
    bool isApplicable(
        const hipdnn_flatbuffers_sdk::data_objects::Node& node,
        const std::unordered_map<int64_t,
                                 const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes*>&
            tensorMap) const override
    {
        const auto* attributes = node.attributes_as_BlockScaleQuantizeAttributes();
        if(attributes == nullptr)
        {
            return false;
        }
        CHECK_TENSOR_EXISTS(tensorMap, attributes->x_tensor_uid());
        CHECK_TENSOR_EXISTS(tensorMap, attributes->y_tensor_uid());
        CHECK_TENSOR_EXISTS(tensorMap, attributes->scale_tensor_uid());
        if(!hipdnn_test_sdk::utilities::reference_rules::acceptsBlockScaleQuantize(
               hipdnn_test_sdk::utilities::reference_rules::blockScaleQuantizeDataTypes(node,
                                                                                        tensorMap)))
        {
            return false;
        }
        CHECK_NO_RAGGED_TENSORS(tensorMap);

        const auto& x = *tensorMap.at(attributes->x_tensor_uid());
        const auto& y = *tensorMap.at(attributes->y_tensor_uid());
        const auto& scale = *tensorMap.at(attributes->scale_tensor_uid());
        if(!validTensorMetadata(x) || !validTensorMetadata(y) || !validTensorMetadata(scale))
        {
            return false;
        }
        const std::vector<int64_t> xDims(x.dims()->begin(), x.dims()->end());
        const std::vector<int64_t> yDims(y.dims()->begin(), y.dims()->end());
        const std::vector<int64_t> scaleDims(scale.dims()->begin(), scale.dims()->end());
        const auto axis = attributes->axis();
        return !hipdnn_gpu_ref::GpuFpReferenceBlockScale::checkQuantize(
                   xDims, yDims, scaleDims, attributes->block_size(), axis)
               && !anyOperandIsRuntimePassByValue(tensorMap,
                                                  {attributes->x_tensor_uid(),
                                                   attributes->y_tensor_uid(),
                                                   attributes->scale_tensor_uid()});
    }

    std::unique_ptr<IGpuGraphNodePlanExecutor>
        buildNodePlan(const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph& graph,
                      const hipdnn_flatbuffers_sdk::data_objects::Node& node) const override
    {
        const auto* attributes = node.attributes_as_BlockScaleQuantizeAttributes();
        if(attributes == nullptr)
        {
            throw std::runtime_error("Node attributes are not BlockScaleQuantizeAttributes");
        }
        const auto& tensors = graph.getTensorMap();
        GpuBlockScaleQuantizeParams params{hipdnn_test_sdk::detail::unpackTensorAttributes(
                                               *tensors.at(attributes->x_tensor_uid())),
                                           hipdnn_test_sdk::detail::unpackTensorAttributes(
                                               *tensors.at(attributes->y_tensor_uid())),
                                           hipdnn_test_sdk::detail::unpackTensorAttributes(
                                               *tensors.at(attributes->scale_tensor_uid())),
                                           attributes->block_size(),
                                           attributes->axis(),
                                           node.compute_data_type()};
        return std::make_unique<GpuBlockScaleQuantizePlan>(std::move(params));
    }
};

class GpuBlockScaleDequantizePlanBuilder : public IGpuGraphNodePlanBuilder
{
public:
    bool isApplicable(
        const hipdnn_flatbuffers_sdk::data_objects::Node& node,
        const std::unordered_map<int64_t,
                                 const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes*>&
            tensorMap) const override
    {
        const auto* attributes = node.attributes_as_BlockScaleDequantizeAttributes();
        if(attributes == nullptr || attributes->block_size() == nullptr)
        {
            return false;
        }
        CHECK_TENSOR_EXISTS(tensorMap, attributes->x_tensor_uid());
        CHECK_TENSOR_EXISTS(tensorMap, attributes->y_tensor_uid());
        CHECK_TENSOR_EXISTS(tensorMap, attributes->scale_tensor_uid());
        if(!hipdnn_test_sdk::utilities::reference_rules::acceptsBlockScaleDequantize(
               hipdnn_test_sdk::utilities::reference_rules::blockScaleDequantizeDataTypes(
                   node, tensorMap)))
        {
            return false;
        }
        CHECK_NO_RAGGED_TENSORS(tensorMap);

        const auto& x = *tensorMap.at(attributes->x_tensor_uid());
        const auto& y = *tensorMap.at(attributes->y_tensor_uid());
        const auto& scale = *tensorMap.at(attributes->scale_tensor_uid());
        if(!validTensorMetadata(x) || !validTensorMetadata(y) || !validTensorMetadata(scale))
        {
            return false;
        }
        const std::vector<int64_t> xDims(x.dims()->begin(), x.dims()->end());
        const std::vector<int64_t> yDims(y.dims()->begin(), y.dims()->end());
        const std::vector<int64_t> scaleDims(scale.dims()->begin(), scale.dims()->end());
        const std::vector<int32_t> blockSize(attributes->block_size()->begin(),
                                             attributes->block_size()->end());
        return !hipdnn_gpu_ref::GpuFpReferenceBlockScale::checkDequantize(
                   xDims, yDims, scaleDims, blockSize)
               && !anyOperandIsRuntimePassByValue(tensorMap,
                                                  {attributes->x_tensor_uid(),
                                                   attributes->y_tensor_uid(),
                                                   attributes->scale_tensor_uid()});
    }

    std::unique_ptr<IGpuGraphNodePlanExecutor>
        buildNodePlan(const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph& graph,
                      const hipdnn_flatbuffers_sdk::data_objects::Node& node) const override
    {
        const auto* attributes = node.attributes_as_BlockScaleDequantizeAttributes();
        if(attributes == nullptr)
        {
            throw std::runtime_error("Node attributes are not BlockScaleDequantizeAttributes");
        }
        const auto& tensors = graph.getTensorMap();
        std::vector<int32_t> blockSize(attributes->block_size()->begin(),
                                       attributes->block_size()->end());
        GpuBlockScaleDequantizeParams params{hipdnn_test_sdk::detail::unpackTensorAttributes(
                                                 *tensors.at(attributes->x_tensor_uid())),
                                             hipdnn_test_sdk::detail::unpackTensorAttributes(
                                                 *tensors.at(attributes->scale_tensor_uid())),
                                             hipdnn_test_sdk::detail::unpackTensorAttributes(
                                                 *tensors.at(attributes->y_tensor_uid())),
                                             std::move(blockSize),
                                             attributes->is_negative_scale(),
                                             node.compute_data_type()};
        return std::make_unique<GpuBlockScaleDequantizePlan>(std::move(params));
    }
};

} // namespace hipdnn_integration_tests::gpu_graph_executor::detail
