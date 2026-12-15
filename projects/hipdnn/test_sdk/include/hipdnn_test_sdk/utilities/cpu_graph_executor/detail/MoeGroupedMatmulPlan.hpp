// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_flatbuffers_sdk/utilities/MoeGroupedMatmulValidation.hpp>
#include <hipdnn_test_sdk/utilities/CpuFpReferenceMoeGroupedMatmul.hpp>
#include <hipdnn_test_sdk/utilities/MoeGroupedMatmulPlanValidation.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/detail/ComputeTypeTensor.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/detail/IGraphNodePlanBuilder.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/detail/IGraphNodePlanExecutor.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/detail/PlanUtils.hpp>
#include <hipdnn_test_sdk/utilities/detail/FlatbufferTensorAttributesUtils.hpp>
#include <hipdnn_test_sdk/utilities/reference_rules/MatmulRules.hpp>

#include <optional>
#include <stdexcept>

namespace hipdnn_test_sdk::detail
{

struct MoeGroupedMatmulParams
{
    MoeGroupedMatmulParams() = default;
    MoeGroupedMatmulParams(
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
        : tokenTensor(unpackTensorAttributes(tokenAttributes))
        , weightTensor(unpackTensorAttributes(weightAttributes))
        , firstTokenOffsetTensor(unpackTensorAttributes(firstTokenOffsetAttributes))
        , outputTensor(unpackTensorAttributes(outputAttributes))
        , tokenIndexTensor(tokenIndexAttributes != nullptr
                               ? std::make_optional(unpackTensorAttributes(*tokenIndexAttributes))
                               : std::nullopt)
        , tokenKsTensor(tokenKsAttributes != nullptr
                            ? std::make_optional(unpackTensorAttributes(*tokenKsAttributes))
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

// The token, weight and output data types are read at run time: token and weight are loaded into
// compute-type copies, the grouped matmul runs on those, and output is stored back in its own
// type. The routing tensors (first_token_offset, token_index, token_ks) are INT32 and used in
// place.
class MoeGroupedMatmulPlan : public IGraphNodePlanExecutor
{
public:
    explicit MoeGroupedMatmulPlan(MoeGroupedMatmulParams&& params)
        : _params(std::move(params))
    {
    }

    std::vector<int64_t> getOutputTensorIds() const override
    {
        return {_params.outputTensor.uid};
    }

    void execute(const std::unordered_map<int64_t, void*>& variantPack) override
    {
        visitComputeType(_params.computeType, [&](auto computeTag) {
            using ComputeType = decltype(computeTag);

            auto token = ComputeTypeTensor<ComputeType>::load(
                _params.tokenTensor, variantPack.at(_params.tokenTensor.uid));
            auto weight = ComputeTypeTensor<ComputeType>::load(
                _params.weightTensor, variantPack.at(_params.weightTensor.uid));
            auto output = ComputeTypeTensor<ComputeType>::output(
                _params.outputTensor, variantPack.at(_params.outputTensor.uid));
            const auto firstTokenOffset
                = bindShallowTensor<int32_t>(_params.firstTokenOffsetTensor, variantPack);
            const auto tokenIndex
                = bindOptionalShallowTensor<int32_t>(_params.tokenIndexTensor, variantPack);
            const auto tokenKs
                = bindOptionalShallowTensor<int32_t>(_params.tokenKsTensor, variantPack);

            utilities::CpuFpReferenceMoeGroupedMatmul::
                forward<ComputeType, ComputeType, ComputeType, ComputeType>(token.tensor(),
                                                                            weight.tensor(),
                                                                            *firstTokenOffset,
                                                                            output.tensor(),
                                                                            _params.mode,
                                                                            _params.topK,
                                                                            tokenIndex.get(),
                                                                            tokenKs.get());

            output.store(_params.outputTensor, variantPack.at(_params.outputTensor.uid));
        });
    }

private:
    MoeGroupedMatmulParams _params;
};

class MoeGroupedMatmulPlanBuilder : public IGraphNodePlanBuilder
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

        const auto types = utilities::reference_rules::moeGroupedMatmulDataTypes(node, tensorMap);
        if(!utilities::reference_rules::acceptsMoeGroupedMatmul(types))
        {
            return false;
        }

        // Which routing tensors a mode needs, and top_k, are the shared routing contract.
        const auto* weightTensor = tensorMap.at(nodeAttributes->weight_tensor_uid());
        const hipdnn_flatbuffers_sdk::utilities::MoeGroupedMatmulRouting routing{
            nodeAttributes->mode(),
            hasTokenIndex,
            hasTokenKs,
            types.firstTokenOffset,
            types.tokenIndex,
            types.tokenKs,
            nodeAttributes->top_k(),
            weightTensor->dims() == nullptr || weightTensor->dims()->empty()
                ? 0
                : weightTensor->dims()->Get(0)};
        if(hipdnn_flatbuffers_sdk::utilities::checkMoeGroupedMatmulRouting(routing) != nullptr)
        {
            return false;
        }

        CHECK_NO_RAGGED_TENSORS(tensorMap);

        const auto* tokenIndexTensor
            = hasTokenIndex ? tensorMap.at(nodeAttributes->token_index_tensor_uid().value())
                            : nullptr;
        const auto* tokenKsTensor
            = hasTokenKs ? tensorMap.at(nodeAttributes->token_ks_tensor_uid().value()) : nullptr;

        return utilities::isValidMoeGroupedMatmulForwardLayout(
            tensorMap.at(nodeAttributes->token_tensor_uid()),
            weightTensor,
            tensorMap.at(nodeAttributes->first_token_offset_tensor_uid()),
            tensorMap.at(nodeAttributes->output_tensor_uid()),
            tokenIndexTensor,
            tokenKsTensor,
            nodeAttributes->mode());
    }

    std::unique_ptr<IGraphNodePlanExecutor>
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

        return std::make_unique<MoeGroupedMatmulPlan>(
            MoeGroupedMatmulParams(*tensorMap.at(nodeAttributes->token_tensor_uid()),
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

} // namespace hipdnn_test_sdk::detail
