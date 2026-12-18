// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_test_sdk/utilities/CpuFpReferenceMoeGroupedMatmulBwd.hpp>
#include <hipdnn_test_sdk/utilities/MoeGroupedMatmulPlanValidation.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/detail/ComputeTypeTensor.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/detail/IGraphNodePlanBuilder.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/detail/IGraphNodePlanExecutor.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/detail/PlanUtils.hpp>
#include <hipdnn_test_sdk/utilities/detail/FlatbufferTensorAttributesUtils.hpp>
#include <hipdnn_test_sdk/utilities/reference_rules/MatmulRules.hpp>

#include <stdexcept>

namespace hipdnn_test_sdk::detail
{

struct MoeGroupedMatmulBwdParams
{
    MoeGroupedMatmulBwdParams() = default;
    MoeGroupedMatmulBwdParams(
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& doutputAttributes,
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& tokenAttributes,
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& firstTokenOffsetAttributes,
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& dweightAttributes,
        hipdnn_flatbuffers_sdk::data_objects::DataType compute
        = hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT)
        : doutputTensor(unpackTensorAttributes(doutputAttributes))
        , tokenTensor(unpackTensorAttributes(tokenAttributes))
        , firstTokenOffsetTensor(unpackTensorAttributes(firstTokenOffsetAttributes))
        , dweightTensor(unpackTensorAttributes(dweightAttributes))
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

// The doutput, token and dweight data types are read at run time: doutput and token are loaded
// into compute-type copies, the reduction runs on those, and dweight is stored back in its own
// type. first_token_offset is INT32 and used in place.
class MoeGroupedMatmulBwdPlan : public IGraphNodePlanExecutor
{
public:
    explicit MoeGroupedMatmulBwdPlan(MoeGroupedMatmulBwdParams&& params)
        : _params(std::move(params))
    {
    }

    std::vector<int64_t> getOutputTensorIds() const override
    {
        return {_params.dweightTensor.uid};
    }

    void execute(const std::unordered_map<int64_t, void*>& variantPack) override
    {
        visitComputeType(_params.computeType, [&](auto computeTag) {
            using ComputeType = decltype(computeTag);

            auto doutput = ComputeTypeTensor<ComputeType>::load(
                _params.doutputTensor, variantPack.at(_params.doutputTensor.uid));
            auto token = ComputeTypeTensor<ComputeType>::load(
                _params.tokenTensor, variantPack.at(_params.tokenTensor.uid));
            auto dweight = ComputeTypeTensor<ComputeType>::output(
                _params.dweightTensor, variantPack.at(_params.dweightTensor.uid));
            const auto firstTokenOffset
                = bindShallowTensor<int32_t>(_params.firstTokenOffsetTensor, variantPack);

            utilities::CpuFpReferenceMoeGroupedMatmulBwd::
                backward<ComputeType, ComputeType, ComputeType, ComputeType>(
                    doutput.tensor(), token.tensor(), *firstTokenOffset, dweight.tensor());

            dweight.store(_params.dweightTensor, variantPack.at(_params.dweightTensor.uid));
        });
    }

private:
    MoeGroupedMatmulBwdParams _params;
};

class MoeGroupedMatmulBwdPlanBuilder : public IGraphNodePlanBuilder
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

        if(!utilities::reference_rules::acceptsMoeGroupedMatmulBwd(
               utilities::reference_rules::moeGroupedMatmulBwdDataTypes(node, tensorMap)))
        {
            return false;
        }

        CHECK_NO_RAGGED_TENSORS(tensorMap);

        return utilities::isValidMoeGroupedMatmulBackwardLayout(
            tensorMap.at(nodeAttributes->doutput_tensor_uid()),
            tensorMap.at(nodeAttributes->token_tensor_uid()),
            tensorMap.at(nodeAttributes->first_token_offset_tensor_uid()),
            tensorMap.at(nodeAttributes->dweight_tensor_uid()));
    }

    std::unique_ptr<IGraphNodePlanExecutor>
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

        return std::make_unique<MoeGroupedMatmulBwdPlan>(MoeGroupedMatmulBwdParams(
            *tensorMap.at(nodeAttributes->doutput_tensor_uid()),
            *tensorMap.at(nodeAttributes->token_tensor_uid()),
            *tensorMap.at(nodeAttributes->first_token_offset_tensor_uid()),
            *tensorMap.at(nodeAttributes->dweight_tensor_uid()),
            node.compute_data_type()));
    }
};

} // namespace hipdnn_test_sdk::detail
