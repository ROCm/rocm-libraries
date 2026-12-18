// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <hipdnn-gpu-ref/GpuFpReferenceMoeGroupedMatmul.hpp>
#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_flatbuffers_sdk/utilities/MoeGroupedMatmulValidation.hpp>
#include <hipdnn_test_sdk/utilities/MoeGroupedMatmulPlanValidation.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/detail/PlanUtils.hpp>
#include <hipdnn_test_sdk/utilities/detail/FlatbufferTensorAttributesUtils.hpp>
#include <hipdnn_test_sdk/utilities/reference_rules/MatmulRules.hpp>

#include "GpuScalarOperand.hpp"
#include "IGpuGraphNodePlanBuilder.hpp"
#include "IGpuGraphNodePlanExecutor.hpp"

#include <limits>
#include <optional>
#include <stdexcept>
#include <vector>

namespace hipdnn_integration_tests::gpu_graph_executor::detail
{

struct GpuMoeGroupedMatmulParams
{
    GpuMoeGroupedMatmulParams() = default;
    GpuMoeGroupedMatmulParams(
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& tokenAttributes,
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& weightAttributes,
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& firstTokenOffsetAttributes,
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& outputAttributes,
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes* tokenIndexAttributes,
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes* tokenKsAttributes,
        hipdnn_flatbuffers_sdk::data_objects::MoeGroupedMatmulMode moeMode,
        int32_t moeTopK,
        hipdnn_flatbuffers_sdk::data_objects::DataType compute
        = hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT)
        : tokenTensor(hipdnn_test_sdk::detail::unpackTensorAttributes(tokenAttributes))
        , weightTensor(hipdnn_test_sdk::detail::unpackTensorAttributes(weightAttributes))
        , firstTokenOffsetTensor(
              hipdnn_test_sdk::detail::unpackTensorAttributes(firstTokenOffsetAttributes))
        , outputTensor(hipdnn_test_sdk::detail::unpackTensorAttributes(outputAttributes))
        , tokenIndexTensor(tokenIndexAttributes != nullptr
                               ? std::make_optional(hipdnn_test_sdk::detail::unpackTensorAttributes(
                                     *tokenIndexAttributes))
                               : std::nullopt)
        , tokenKsTensor(tokenKsAttributes != nullptr
                            ? std::make_optional(hipdnn_test_sdk::detail::unpackTensorAttributes(
                                  *tokenKsAttributes))
                            : std::nullopt)
        , mode(moeMode)
        , topK(moeTopK)
        , computeType(compute)
    {
    }

    hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT tokenTensor;
    hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT weightTensor;
    hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT firstTokenOffsetTensor;
    hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT outputTensor;
    std::optional<hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT> tokenIndexTensor;
    std::optional<hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT> tokenKsTensor;
    hipdnn_flatbuffers_sdk::data_objects::MoeGroupedMatmulMode mode
        = hipdnn_flatbuffers_sdk::data_objects::MoeGroupedMatmulMode::NONE;
    int32_t topK = 0;
    hipdnn_flatbuffers_sdk::data_objects::DataType computeType
        = hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT;
};

class GpuMoeGroupedMatmulPlan : public IGpuGraphNodePlanExecutor
{
public:
    explicit GpuMoeGroupedMatmulPlan(GpuMoeGroupedMatmulParams&& params)
        : _params(std::move(params))
    {
    }

    void execute(const std::unordered_map<int64_t, void*>& variantPack) override
    {
        const void* tokenIndexPtr = _params.tokenIndexTensor.has_value()
                                        ? variantPack.at(_params.tokenIndexTensor->uid)
                                        : nullptr;
        const std::vector<int64_t> emptyVec;
        const auto& tokenIndexDims
            = _params.tokenIndexTensor.has_value() ? _params.tokenIndexTensor->dims : emptyVec;
        const auto& tokenIndexStrides
            = _params.tokenIndexTensor.has_value() ? _params.tokenIndexTensor->strides : emptyVec;

        const void* tokenKsPtr = _params.tokenKsTensor.has_value()
                                     ? variantPack.at(_params.tokenKsTensor->uid)
                                     : nullptr;
        const auto& tokenKsDims
            = _params.tokenKsTensor.has_value() ? _params.tokenKsTensor->dims : emptyVec;
        const auto& tokenKsStrides
            = _params.tokenKsTensor.has_value() ? _params.tokenKsTensor->strides : emptyVec;

        hipdnn_gpu_ref::GpuFpReferenceMoeGroupedMatmul::forward(
            _params.tokenTensor.data_type,
            _params.weightTensor.data_type,
            _params.outputTensor.data_type,
            _params.computeType,
            variantPack.at(_params.tokenTensor.uid),
            _params.tokenTensor.dims,
            _params.tokenTensor.strides,
            variantPack.at(_params.weightTensor.uid),
            _params.weightTensor.dims,
            _params.weightTensor.strides,
            variantPack.at(_params.firstTokenOffsetTensor.uid),
            _params.firstTokenOffsetTensor.dims,
            _params.firstTokenOffsetTensor.strides,
            variantPack.at(_params.outputTensor.uid),
            _params.outputTensor.dims,
            _params.outputTensor.strides,
            _params.mode,
            _params.topK,
            tokenIndexPtr,
            tokenIndexDims,
            tokenIndexStrides,
            tokenKsPtr,
            tokenKsDims,
            tokenKsStrides);
    }

private:
    GpuMoeGroupedMatmulParams _params;
};

class GpuMoeGroupedMatmulPlanBuilder : public IGpuGraphNodePlanBuilder
{
public:
    bool isApplicable(
        const hipdnn_flatbuffers_sdk::data_objects::Node& node,
        const std::unordered_map<int64_t,
                                 const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes*>&
            tensorMap) const override
    {
        const auto* nodeAttributes = node.attributes_as_MoeGroupedMatmulAttributes();
        if(nodeAttributes == nullptr)
        {
            return false;
        }

        CHECK_TENSOR_EXISTS(tensorMap, nodeAttributes->token_tensor_uid());
        CHECK_TENSOR_EXISTS(tensorMap, nodeAttributes->weight_tensor_uid());
        CHECK_TENSOR_EXISTS(tensorMap, nodeAttributes->first_token_offset_tensor_uid());
        CHECK_TENSOR_EXISTS(tensorMap, nodeAttributes->output_tensor_uid());

        const bool hasTokenIndex = nodeAttributes->token_index_tensor_uid().has_value();
        const bool hasTokenKs = nodeAttributes->token_ks_tensor_uid().has_value();

        if(hasTokenIndex)
        {
            CHECK_TENSOR_EXISTS(tensorMap, nodeAttributes->token_index_tensor_uid().value());
        }
        if(hasTokenKs)
        {
            CHECK_TENSOR_EXISTS(tensorMap, nodeAttributes->token_ks_tensor_uid().value());
        }

        const auto types = hipdnn_test_sdk::utilities::reference_rules::moeGroupedMatmulDataTypes(
            node, tensorMap);
        if(!hipdnn_test_sdk::utilities::reference_rules::acceptsMoeGroupedMatmul(types))
        {
            return false;
        }

        CHECK_NO_RAGGED_TENSORS(tensorMap);

        std::vector<int64_t> operandUids = {nodeAttributes->token_tensor_uid(),
                                            nodeAttributes->weight_tensor_uid(),
                                            nodeAttributes->first_token_offset_tensor_uid(),
                                            nodeAttributes->output_tensor_uid()};
        if(hasTokenIndex)
        {
            operandUids.push_back(nodeAttributes->token_index_tensor_uid().value());
        }
        if(hasTokenKs)
        {
            operandUids.push_back(nodeAttributes->token_ks_tensor_uid().value());
        }
        if(anyNonScalarOperandIsPassByValue(tensorMap, operandUids))
        {
            return false;
        }

        const auto* weightTensor = tensorMap.at(nodeAttributes->weight_tensor_uid());
        const hipdnn_flatbuffers_sdk::utilities::MoeGroupedMatmulRouting routing{
            nodeAttributes->mode(),
            hasTokenIndex,
            hasTokenKs,
            types.firstTokenOffset,
            types.tokenIndex,
            types.tokenKs,
            nodeAttributes->top_k(),
            (weightTensor->dims() == nullptr || weightTensor->dims()->empty())
                ? 0
                : weightTensor->dims()->Get(0)};
        if(hipdnn_flatbuffers_sdk::utilities::checkMoeGroupedMatmulRouting(routing) != nullptr)
        {
            return false;
        }

        const auto* tokenTensor = tensorMap.at(nodeAttributes->token_tensor_uid());
        const auto* outputTensor = tensorMap.at(nodeAttributes->output_tensor_uid());
        const auto* tokenIndexTensor
            = hasTokenIndex ? tensorMap.at(nodeAttributes->token_index_tensor_uid().value())
                            : nullptr;
        const auto* tokenKsTensor
            = hasTokenKs ? tensorMap.at(nodeAttributes->token_ks_tensor_uid().value()) : nullptr;

        if(!hipdnn_test_sdk::utilities::isValidMoeGroupedMatmulForwardLayout(
               tokenTensor,
               weightTensor,
               tensorMap.at(nodeAttributes->first_token_offset_tensor_uid()),
               outputTensor,
               tokenIndexTensor,
               tokenKsTensor,
               nodeAttributes->mode()))
        {
            return false;
        }

        const int64_t tokenRows = tokenTensor->dims()->Get(1);
        const int64_t expertCount = weightTensor->dims()->Get(0);
        const int64_t outputRows = outputTensor->dims()->Get(1);
        const int64_t outputN = outputTensor->dims()->Get(2);
        if(tokenRows > std::numeric_limits<int32_t>::max()
           || expertCount > std::numeric_limits<int32_t>::max()
           || outputRows > std::numeric_limits<int32_t>::max())
        {
            return false;
        }
        return outputRows <= std::numeric_limits<int64_t>::max() / outputN;
    }

    std::unique_ptr<IGpuGraphNodePlanExecutor>
        buildNodePlan(const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph& graph,
                      const hipdnn_flatbuffers_sdk::data_objects::Node& node) const override
    {
        const auto* nodeAttributes = node.attributes_as_MoeGroupedMatmulAttributes();
        if(nodeAttributes == nullptr)
        {
            throw std::runtime_error("Node attributes are not of type MoeGroupedMatmulAttributes");
        }

        const auto& tensorMap = graph.getTensorMap();

        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes* tokenIndexAttributes
            = nodeAttributes->token_index_tensor_uid().has_value()
                  ? tensorMap.at(nodeAttributes->token_index_tensor_uid().value())
                  : nullptr;
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes* tokenKsAttributes
            = nodeAttributes->token_ks_tensor_uid().has_value()
                  ? tensorMap.at(nodeAttributes->token_ks_tensor_uid().value())
                  : nullptr;

        return std::make_unique<GpuMoeGroupedMatmulPlan>(GpuMoeGroupedMatmulParams(
            *tensorMap.at(nodeAttributes->token_tensor_uid()),
            *tensorMap.at(nodeAttributes->weight_tensor_uid()),
            *tensorMap.at(nodeAttributes->first_token_offset_tensor_uid()),
            *tensorMap.at(nodeAttributes->output_tensor_uid()),
            tokenIndexAttributes,
            tokenKsAttributes,
            nodeAttributes->mode(),
            nodeAttributes->top_k(),
            node.compute_data_type()));
    }
};

struct GpuMoeGroupedMatmulBwdParams
{
    GpuMoeGroupedMatmulBwdParams() = default;
    GpuMoeGroupedMatmulBwdParams(
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& doutputAttributes,
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& tokenAttributes,
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& firstTokenOffsetAttributes,
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& dweightAttributes,
        hipdnn_flatbuffers_sdk::data_objects::DataType compute
        = hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT)
        : doutputTensor(hipdnn_test_sdk::detail::unpackTensorAttributes(doutputAttributes))
        , tokenTensor(hipdnn_test_sdk::detail::unpackTensorAttributes(tokenAttributes))
        , firstTokenOffsetTensor(
              hipdnn_test_sdk::detail::unpackTensorAttributes(firstTokenOffsetAttributes))
        , dweightTensor(hipdnn_test_sdk::detail::unpackTensorAttributes(dweightAttributes))
        , computeType(compute)
    {
    }

    hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT doutputTensor;
    hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT tokenTensor;
    hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT firstTokenOffsetTensor;
    hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT dweightTensor;
    hipdnn_flatbuffers_sdk::data_objects::DataType computeType
        = hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT;
};

class GpuMoeGroupedMatmulBwdPlan : public IGpuGraphNodePlanExecutor
{
public:
    explicit GpuMoeGroupedMatmulBwdPlan(GpuMoeGroupedMatmulBwdParams&& params)
        : _params(std::move(params))
    {
    }

    void execute(const std::unordered_map<int64_t, void*>& variantPack) override
    {
        hipdnn_gpu_ref::GpuFpReferenceMoeGroupedMatmul::backward(
            _params.doutputTensor.data_type,
            _params.tokenTensor.data_type,
            _params.dweightTensor.data_type,
            _params.computeType,
            variantPack.at(_params.doutputTensor.uid),
            _params.doutputTensor.dims,
            _params.doutputTensor.strides,
            variantPack.at(_params.tokenTensor.uid),
            _params.tokenTensor.dims,
            _params.tokenTensor.strides,
            variantPack.at(_params.firstTokenOffsetTensor.uid),
            _params.firstTokenOffsetTensor.dims,
            _params.firstTokenOffsetTensor.strides,
            variantPack.at(_params.dweightTensor.uid),
            _params.dweightTensor.dims,
            _params.dweightTensor.strides);
    }

private:
    GpuMoeGroupedMatmulBwdParams _params;
};

class GpuMoeGroupedMatmulBwdPlanBuilder : public IGpuGraphNodePlanBuilder
{
public:
    bool isApplicable(
        const hipdnn_flatbuffers_sdk::data_objects::Node& node,
        const std::unordered_map<int64_t,
                                 const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes*>&
            tensorMap) const override
    {
        const auto* nodeAttributes = node.attributes_as_MoeGroupedMatmulBwdAttributes();
        if(nodeAttributes == nullptr)
        {
            return false;
        }

        CHECK_TENSOR_EXISTS(tensorMap, nodeAttributes->doutput_tensor_uid());
        CHECK_TENSOR_EXISTS(tensorMap, nodeAttributes->token_tensor_uid());
        CHECK_TENSOR_EXISTS(tensorMap, nodeAttributes->first_token_offset_tensor_uid());
        CHECK_TENSOR_EXISTS(tensorMap, nodeAttributes->dweight_tensor_uid());

        if(!hipdnn_test_sdk::utilities::reference_rules::acceptsMoeGroupedMatmulBwd(
               hipdnn_test_sdk::utilities::reference_rules::moeGroupedMatmulBwdDataTypes(
                   node, tensorMap)))
        {
            return false;
        }

        CHECK_NO_RAGGED_TENSORS(tensorMap);

        const std::vector<int64_t> operandUids = {nodeAttributes->doutput_tensor_uid(),
                                                  nodeAttributes->token_tensor_uid(),
                                                  nodeAttributes->first_token_offset_tensor_uid(),
                                                  nodeAttributes->dweight_tensor_uid()};
        if(anyNonScalarOperandIsPassByValue(tensorMap, operandUids))
        {
            return false;
        }

        const auto* tokenTensor = tensorMap.at(nodeAttributes->token_tensor_uid());
        const auto* dweightTensor = tensorMap.at(nodeAttributes->dweight_tensor_uid());
        if(!hipdnn_test_sdk::utilities::isValidMoeGroupedMatmulBackwardLayout(
               tensorMap.at(nodeAttributes->doutput_tensor_uid()),
               tokenTensor,
               tensorMap.at(nodeAttributes->first_token_offset_tensor_uid()),
               dweightTensor))
        {
            return false;
        }

        const int64_t tokenRows = tokenTensor->dims()->Get(1);
        const int64_t expertCount = dweightTensor->dims()->Get(0);
        const int64_t hiddenK = dweightTensor->dims()->Get(1);
        const int64_t outputN = dweightTensor->dims()->Get(2);
        if(tokenRows > std::numeric_limits<int32_t>::max()
           || expertCount > std::numeric_limits<int32_t>::max())
        {
            return false;
        }
        if(hiddenK > std::numeric_limits<int64_t>::max() / outputN)
        {
            return false;
        }
        return expertCount <= std::numeric_limits<int64_t>::max() / (hiddenK * outputN);
    }

    std::unique_ptr<IGpuGraphNodePlanExecutor>
        buildNodePlan(const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph& graph,
                      const hipdnn_flatbuffers_sdk::data_objects::Node& node) const override
    {
        const auto* nodeAttributes = node.attributes_as_MoeGroupedMatmulBwdAttributes();
        if(nodeAttributes == nullptr)
        {
            throw std::runtime_error(
                "Node attributes are not of type MoeGroupedMatmulBwdAttributes");
        }

        const auto& tensorMap = graph.getTensorMap();

        return std::make_unique<GpuMoeGroupedMatmulBwdPlan>(GpuMoeGroupedMatmulBwdParams(
            *tensorMap.at(nodeAttributes->doutput_tensor_uid()),
            *tensorMap.at(nodeAttributes->token_tensor_uid()),
            *tensorMap.at(nodeAttributes->first_token_offset_tensor_uid()),
            *tensorMap.at(nodeAttributes->dweight_tensor_uid()),
            node.compute_data_type()));
    }
};

} // namespace hipdnn_integration_tests::gpu_graph_executor::detail
