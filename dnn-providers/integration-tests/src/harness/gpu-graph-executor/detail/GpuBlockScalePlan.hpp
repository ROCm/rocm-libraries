// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <limits>
#include <vector>

#include <hipdnn-gpu-ref/GpuFpReferenceBlockScale.hpp>
#include <hipdnn_data_sdk/utilities/ShapeUtilities.hpp>
#include <hipdnn_test_sdk/utilities/BlockScaleValidation.hpp>
#include <hipdnn_test_sdk/utilities/FlatbufferDatatypeMapping.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/detail/PlanUtils.hpp>
#include <hipdnn_test_sdk/utilities/detail/FlatbufferTensorAttributesUtils.hpp>
#include <hipdnn_test_sdk/utilities/reference_rules/BlockScaleRules.hpp>

#include "IGpuGraphNodePlanBuilder.hpp"
#include "IGpuGraphNodePlanExecutor.hpp"

namespace hipdnn_integration_tests::gpu_graph_executor::detail
{

inline bool
    isValidSubByteTensorLayout(const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes* tensor)
{
    if(tensor == nullptr
       || !hipdnn_test_sdk::utilities::reference_rules::isMxNarrowStorageType(tensor->data_type()))
    {
        return true;
    }

    if(tensor->dims() == nullptr || tensor->strides() == nullptr || tensor->dims()->empty()
       || tensor->dims()->size() != tensor->strides()->size())
    {
        return false;
    }

    size_t elementCount = 1;
    size_t span = 1;
    std::vector<int64_t> dims;
    std::vector<int64_t> strides;
    dims.reserve(tensor->dims()->size());
    strides.reserve(tensor->strides()->size());
    for(flatbuffers::uoffset_t i = 0; i < tensor->dims()->size(); ++i)
    {
        const int64_t dim = tensor->dims()->Get(i);
        const int64_t stride = tensor->strides()->Get(i);
        if(dim <= 0 || stride <= 0)
        {
            return false;
        }
        const auto dimU = static_cast<size_t>(dim);
        if(elementCount > std::numeric_limits<size_t>::max() / dimU)
        {
            return false;
        }
        elementCount *= dimU;
        const auto extent = dimU - 1;
        const auto strideU = static_cast<size_t>(stride);
        if(extent > 0 && strideU > (std::numeric_limits<size_t>::max() - span) / extent)
        {
            return false;
        }
        span += extent * strideU;
        dims.push_back(dim);
        strides.push_back(stride);
    }

    return span == elementCount && hipdnn_data_sdk::utilities::isTensorPacked(dims, strides);
}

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
//
// Contract on BlockScaleQuantizeAttributes::transpose (cudnn-frontend@v1.24.0):
// `attributes.transpose` is strictly a frontend infer_properties_node() stride-inference hint
// (calling generateStridesWithPackedAxis on `y` and `scale`) and is never sent to or consumed by
// backend engines. Both CPU and GPU references operate purely on the materialized `y` and `scale`
// tensor strides.
class GpuBlockScaleQuantizePlan : public IGpuGraphNodePlanExecutor
{
public:
    explicit GpuBlockScaleQuantizePlan(GpuBlockScaleQuantizeParams params)
        : _params(std::move(params))
    {
    }

    void execute(const std::unordered_map<int64_t, void*>& variantPack) override
    {
        const bool packedSubByte
            = hipdnn_test_sdk::utilities::reference_rules::isMxNarrowStorageType(
                _params.y.data_type);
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
                                                           _params.axis,
                                                           packedSubByte);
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
        const bool packedSubByte
            = hipdnn_test_sdk::utilities::reference_rules::isMxNarrowStorageType(
                _params.x.data_type);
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
                                                             _params.isNegativeScale,
                                                             packedSubByte);
    }

private:
    GpuBlockScaleDequantizeParams _params;
};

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

        const auto* xTensor = tensorMap.at(attributes->x_tensor_uid());
        const auto* yTensor = tensorMap.at(attributes->y_tensor_uid());
        const auto* scaleTensor = tensorMap.at(attributes->scale_tensor_uid());
        for(const auto* tensor : {xTensor, yTensor, scaleTensor})
        {
            if(hipdnn_flatbuffers_sdk::utilities::isPassByValueTensor(tensor))
            {
                return false;
            }
        }

        if(!isValidSubByteTensorLayout(yTensor))
        {
            return false;
        }

        return hipdnn_test_sdk::utilities::checkBlockScaleQuantizeNodeParams(
            xTensor, yTensor, scaleTensor, *attributes);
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
        if(attributes == nullptr)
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

        const auto* xTensor = tensorMap.at(attributes->x_tensor_uid());
        const auto* scaleTensor = tensorMap.at(attributes->scale_tensor_uid());
        const auto* yTensor = tensorMap.at(attributes->y_tensor_uid());
        for(const auto* tensor : {xTensor, scaleTensor, yTensor})
        {
            if(hipdnn_flatbuffers_sdk::utilities::isPassByValueTensor(tensor))
            {
                return false;
            }
        }

        if(!isValidSubByteTensorLayout(xTensor))
        {
            return false;
        }

        return hipdnn_test_sdk::utilities::checkBlockScaleDequantizeNodeParams(
            xTensor, scaleTensor, yTensor, *attributes);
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
