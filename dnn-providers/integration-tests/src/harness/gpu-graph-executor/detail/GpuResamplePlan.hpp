// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <hipdnn-gpu-ref/GpuFpReferenceResample.hpp>
#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/resample_bwd_attributes_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/resample_fwd_attributes_generated.h>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/FlatbufferTypeHelpers.hpp>
#include <hipdnn_flatbuffers_sdk/utilities/FlatbufferUtils.hpp>
#include <hipdnn_plugin_sdk/RuntimePassByValue.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/detail/PlanUtils.hpp>
#include <hipdnn_test_sdk/utilities/detail/FlatbufferTensorAttributesUtils.hpp>
#include <hipdnn_test_sdk/utilities/reference_rules/ResampleRules.hpp>
#include <optional>

#include "IGpuGraphNodePlanBuilder.hpp"
#include "IGpuGraphNodePlanExecutor.hpp"

namespace hipdnn_integration_tests::gpu_graph_executor::detail
{

// ===========================================================================
// GPU resample forward and backward plans
// ===========================================================================

// Shared by forward (x -> y) and backward (dy -> dx): both reference calls take the
// input tensor, the output tensor and the same geometry in the same order.
struct GpuResampleParams
{
    GpuResampleParams() = default;
    GpuResampleParams(
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& inputAttributes,
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& outputAttributes,
        const std::vector<int64_t>& prePadding,
        const std::vector<int64_t>& postPadding,
        const std::vector<int64_t>& stride,
        const std::vector<int64_t>& window,
        const hipdnn_flatbuffers_sdk::data_objects::ResampleMode resampleMode,
        const hipdnn_flatbuffers_sdk::data_objects::PaddingMode paddingMode,
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes* indexAttributes = nullptr,
        const hipdnn_flatbuffers_sdk::data_objects::DataType computeDataType
        = hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT)
        : inputTensor(hipdnn_test_sdk::detail::unpackTensorAttributes(inputAttributes))
        , outputTensor(hipdnn_test_sdk::detail::unpackTensorAttributes(outputAttributes))
        , prePadding(prePadding)
        , postPadding(postPadding)
        , stride(stride)
        , window(window)
        , resampleMode(resampleMode)
        , paddingMode(paddingMode)
        , indexTensor(indexAttributes != nullptr
                          ? std::make_optional(
                                hipdnn_test_sdk::detail::unpackTensorAttributes(*indexAttributes))
                          : std::nullopt)
        , computeType(computeDataType)
    {
    }

    hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT inputTensor;
    hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT outputTensor;
    std::vector<int64_t> prePadding;
    std::vector<int64_t> postPadding;
    std::vector<int64_t> stride;
    std::vector<int64_t> window;
    hipdnn_flatbuffers_sdk::data_objects::ResampleMode resampleMode
        = hipdnn_flatbuffers_sdk::data_objects::ResampleMode::NOT_SET;
    hipdnn_flatbuffers_sdk::data_objects::PaddingMode paddingMode
        = hipdnn_flatbuffers_sdk::data_objects::PaddingMode::PADDING_NOT_SET;
    std::optional<hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT> indexTensor;
    hipdnn_flatbuffers_sdk::data_objects::DataType computeType
        = hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT;
};

using GpuResampleFwdParams = GpuResampleParams;
using GpuResampleBwdParams = GpuResampleParams;

// The tensor data types are read at run time and passed to HipRTC as kernel defines; the
// kernel for a type combination is compiled the first time it is launched. The index tensor,
// when present, is INT32.
class GpuResampleFwdPlan : public IGpuGraphNodePlanExecutor
{
public:
    explicit GpuResampleFwdPlan(GpuResampleFwdParams&& params)
        : _params(std::move(params))
    {
    }

    void execute(const std::unordered_map<int64_t, void*>& variantPack) override
    {
        std::optional<hipdnn_gpu_ref::GpuFpReferenceResample::IndexOperand> index;
        if(_params.indexTensor.has_value())
        {
            index.emplace(hipdnn_gpu_ref::GpuFpReferenceResample::IndexOperand{
                variantPack.at(_params.indexTensor->uid),
                _params.indexTensor->dims,
                _params.indexTensor->strides});
        }

        hipdnn_gpu_ref::GpuFpReferenceResample::forward(_params.inputTensor.data_type,
                                                        _params.outputTensor.data_type,
                                                        _params.computeType,
                                                        variantPack.at(_params.inputTensor.uid),
                                                        _params.inputTensor.dims,
                                                        _params.inputTensor.strides,
                                                        variantPack.at(_params.outputTensor.uid),
                                                        _params.outputTensor.dims,
                                                        _params.outputTensor.strides,
                                                        _params.prePadding,
                                                        _params.postPadding,
                                                        _params.stride,
                                                        _params.window,
                                                        _params.resampleMode,
                                                        _params.paddingMode,
                                                        index.has_value() ? &index.value()
                                                                          : nullptr);
    }

    const GpuResampleParams& params() const
    {
        return _params;
    }

private:
    GpuResampleFwdParams _params;
};

class GpuResampleBwdPlan : public IGpuGraphNodePlanExecutor
{
public:
    explicit GpuResampleBwdPlan(GpuResampleBwdParams&& params)
        : _params(std::move(params))
    {
    }

    void execute(const std::unordered_map<int64_t, void*>& variantPack) override
    {
        std::optional<hipdnn_gpu_ref::GpuFpReferenceResample::IndexOperand> index;
        if(_params.indexTensor.has_value())
        {
            index.emplace(hipdnn_gpu_ref::GpuFpReferenceResample::IndexOperand{
                variantPack.at(_params.indexTensor->uid),
                _params.indexTensor->dims,
                _params.indexTensor->strides});
        }

        hipdnn_gpu_ref::GpuFpReferenceResample::backward(_params.inputTensor.data_type,
                                                         _params.outputTensor.data_type,
                                                         _params.computeType,
                                                         variantPack.at(_params.inputTensor.uid),
                                                         _params.inputTensor.dims,
                                                         _params.inputTensor.strides,
                                                         variantPack.at(_params.outputTensor.uid),
                                                         _params.outputTensor.dims,
                                                         _params.outputTensor.strides,
                                                         _params.prePadding,
                                                         _params.postPadding,
                                                         _params.stride,
                                                         _params.window,
                                                         _params.resampleMode,
                                                         _params.paddingMode,
                                                         index.has_value() ? &index.value()
                                                                           : nullptr);
    }

    const GpuResampleParams& params() const
    {
        return _params;
    }

private:
    GpuResampleBwdParams _params;
};

// ==========================================================================
// GPU resample forward and backward plan builders
// ==========================================================================

class GpuResampleFwdPlanBuilder : public IGpuGraphNodePlanBuilder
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

        const auto resampleMode = nodeAttributes->resample_mode();
        if(resampleMode != hipdnn_flatbuffers_sdk::data_objects::ResampleMode::MAXPOOL
           && resampleMode
                  != hipdnn_flatbuffers_sdk::data_objects::ResampleMode::AVGPOOL_EXCLUDE_PADDING
           && resampleMode
                  != hipdnn_flatbuffers_sdk::data_objects::ResampleMode::AVGPOOL_INCLUDE_PADDING)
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

        if(!hipdnn_test_sdk::utilities::reference_rules::acceptsResampleFwd(
               hipdnn_test_sdk::utilities::reference_rules::resampleFwdDataTypes(node, tensorMap)))
        {
            return false;
        }

        // Only max pooling produces an index.
        if(nodeAttributes->index_tensor_uid().has_value()
           && resampleMode != hipdnn_flatbuffers_sdk::data_objects::ResampleMode::MAXPOOL)
        {
            return false;
        }

        CHECK_NO_RAGGED_TENSORS(tensorMap);

        std::vector<int64_t> operandUids
            = {nodeAttributes->x_tensor_uid(), nodeAttributes->y_tensor_uid()};
        if(nodeAttributes->index_tensor_uid().has_value())
        {
            operandUids.push_back(nodeAttributes->index_tensor_uid().value());
        }

        // Reject if any operand is runtime pass-by-value. This plan has no scalar
        // operands, but check anyway so the guard holds if the schema ever adds one.
        return !anyOperandIsRuntimePassByValue(tensorMap, operandUids);
    }

    std::unique_ptr<IGpuGraphNodePlanExecutor>
        buildNodePlan(const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph& graph,
                      const hipdnn_flatbuffers_sdk::data_objects::Node& node) const override
    {
        const auto* nodeAttributes = node.attributes_as_ResampleFwdAttributes();
        if(nodeAttributes == nullptr)
        {
            throw std::runtime_error("Node attributes are not of type ResampleFwdAttributes");
        }

        const auto& tensorMap = graph.getTensorMap();
        GpuResampleFwdParams params(
            *tensorMap.at(nodeAttributes->x_tensor_uid()),
            *tensorMap.at(nodeAttributes->y_tensor_uid()),
            hipdnn_flatbuffers_sdk::utilities::convertFlatBufferVectorToStdVector(
                nodeAttributes->pre_padding()),
            hipdnn_flatbuffers_sdk::utilities::convertFlatBufferVectorToStdVector(
                nodeAttributes->post_padding()),
            hipdnn_flatbuffers_sdk::utilities::convertFlatBufferVectorToStdVector(
                nodeAttributes->stride()),
            hipdnn_flatbuffers_sdk::utilities::convertFlatBufferVectorToStdVector(
                nodeAttributes->window()),
            nodeAttributes->resample_mode(),
            nodeAttributes->padding_mode(),
            nodeAttributes->index_tensor_uid().has_value()
                ? tensorMap.at(nodeAttributes->index_tensor_uid().value())
                : nullptr,
            node.compute_data_type());

        return std::make_unique<GpuResampleFwdPlan>(std::move(params));
    }
};

class GpuResampleBwdPlanBuilder : public IGpuGraphNodePlanBuilder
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

        const auto resampleMode = nodeAttributes->resample_mode();
        if(resampleMode != hipdnn_flatbuffers_sdk::data_objects::ResampleMode::MAXPOOL
           && resampleMode
                  != hipdnn_flatbuffers_sdk::data_objects::ResampleMode::AVGPOOL_EXCLUDE_PADDING
           && resampleMode
                  != hipdnn_flatbuffers_sdk::data_objects::ResampleMode::AVGPOOL_INCLUDE_PADDING)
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

        if(!hipdnn_test_sdk::utilities::reference_rules::acceptsResampleBwd(
               hipdnn_test_sdk::utilities::reference_rules::resampleBwdDataTypes(node, tensorMap)))
        {
            return false;
        }

        // Max pooling needs the index the forward pass wrote; average pooling takes none.
        const bool isMaxPool
            = resampleMode == hipdnn_flatbuffers_sdk::data_objects::ResampleMode::MAXPOOL;
        if(isMaxPool != nodeAttributes->index_tensor_uid().has_value())
        {
            return false;
        }

        CHECK_NO_RAGGED_TENSORS(tensorMap);

        std::vector<int64_t> operandUids
            = {nodeAttributes->dy_tensor_uid(), nodeAttributes->dx_tensor_uid()};
        if(nodeAttributes->index_tensor_uid().has_value())
        {
            operandUids.push_back(nodeAttributes->index_tensor_uid().value());
        }

        // Reject if any operand is runtime pass-by-value. This plan has no scalar
        // operands, but check anyway so the guard holds if the schema ever adds one.
        return !anyOperandIsRuntimePassByValue(tensorMap, operandUids);
    }

    std::unique_ptr<IGpuGraphNodePlanExecutor>
        buildNodePlan(const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph& graph,
                      const hipdnn_flatbuffers_sdk::data_objects::Node& node) const override
    {
        const auto* nodeAttributes = node.attributes_as_ResampleBwdAttributes();
        if(nodeAttributes == nullptr)
        {
            throw std::runtime_error("Node attributes are not of type ResampleBwdAttributes");
        }

        const auto& tensorMap = graph.getTensorMap();
        GpuResampleBwdParams params(
            *tensorMap.at(nodeAttributes->dy_tensor_uid()),
            *tensorMap.at(nodeAttributes->dx_tensor_uid()),
            hipdnn_flatbuffers_sdk::utilities::convertFlatBufferVectorToStdVector(
                nodeAttributes->pre_padding()),
            hipdnn_flatbuffers_sdk::utilities::convertFlatBufferVectorToStdVector(
                nodeAttributes->post_padding()),
            hipdnn_flatbuffers_sdk::utilities::convertFlatBufferVectorToStdVector(
                nodeAttributes->stride()),
            hipdnn_flatbuffers_sdk::utilities::convertFlatBufferVectorToStdVector(
                nodeAttributes->window()),
            nodeAttributes->resample_mode(),
            nodeAttributes->padding_mode(),
            nodeAttributes->index_tensor_uid().has_value()
                ? tensorMap.at(nodeAttributes->index_tensor_uid().value())
                : nullptr,
            node.compute_data_type());

        return std::make_unique<GpuResampleBwdPlan>(std::move(params));
    }
};

} // namespace hipdnn_integration_tests::gpu_graph_executor::detail
