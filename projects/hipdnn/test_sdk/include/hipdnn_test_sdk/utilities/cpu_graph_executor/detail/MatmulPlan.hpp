// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_test_sdk/utilities/CpuFpReferenceMatmul.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/detail/ComputeTypeTensor.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/detail/IGraphNodePlanBuilder.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/detail/IGraphNodePlanExecutor.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/detail/PlanUtils.hpp>
#include <hipdnn_test_sdk/utilities/detail/FlatbufferTensorAttributesUtils.hpp>
#include <hipdnn_test_sdk/utilities/reference_rules/MatmulRules.hpp>

namespace hipdnn_test_sdk::detail
{

struct MatmulParams
{
    MatmulParams() = default;
    MatmulParams(const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& aAttributes,
                 const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& bAttributes,
                 const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& cAttributes,
                 const hipdnn_flatbuffers_sdk::data_objects::DataType computeType
                 = hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT)
        : aTensor(unpackTensorAttributes(aAttributes))
        , bTensor(unpackTensorAttributes(bAttributes))
        , cTensor(unpackTensorAttributes(cAttributes))
        , computeType(computeType)
    {
    }

    hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT aTensor;
    hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT bTensor;
    hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT cTensor;
    hipdnn_flatbuffers_sdk::data_objects::DataType computeType
        = hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT;
};

// The tensor data types are read at run time: a and b are loaded into compute-type copies, the
// matmul runs on those, and c is stored back in its own type.
class MatmulPlan : public IGraphNodePlanExecutor
{
public:
    explicit MatmulPlan(MatmulParams&& params)
        : _params(std::move(params))
    {
    }

    std::vector<int64_t> getOutputTensorIds() const override
    {
        return {_params.cTensor.uid};
    }

    void execute(const std::unordered_map<int64_t, void*>& variantPack) override
    {
        visitComputeType(_params.computeType, [&](auto computeTag) {
            using ComputeType = decltype(computeTag);

            auto a = ComputeTypeTensor<ComputeType>::load(_params.aTensor,
                                                          variantPack.at(_params.aTensor.uid));
            auto b = ComputeTypeTensor<ComputeType>::load(_params.bTensor,
                                                          variantPack.at(_params.bTensor.uid));
            auto c = ComputeTypeTensor<ComputeType>::output(_params.cTensor,
                                                            variantPack.at(_params.cTensor.uid));

            utilities::CpuFpReferenceMatmul::
                matmul<ComputeType, ComputeType, ComputeType, ComputeType>(
                    a.tensor(), b.tensor(), c.tensor());

            c.store(_params.cTensor, variantPack.at(_params.cTensor.uid));
        });
    }

private:
    MatmulParams _params;
};

class MatmulPlanBuilder : public IGraphNodePlanBuilder
{
public:
    bool isApplicable(
        const hipdnn_flatbuffers_sdk::data_objects::Node& node,
        const std::unordered_map<int64_t,
                                 const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes*>&
            tensorMap) const override
    {
        const auto* nodeAttributes = node.attributes_as_MatmulAttributes();
        if(nodeAttributes == nullptr)
        {
            return false;
        }

        CHECK_TENSOR_EXISTS(tensorMap, nodeAttributes->a_tensor_uid());
        CHECK_TENSOR_EXISTS(tensorMap, nodeAttributes->b_tensor_uid());
        CHECK_TENSOR_EXISTS(tensorMap, nodeAttributes->c_tensor_uid());

        if(!utilities::reference_rules::acceptsMatmul(
               utilities::reference_rules::matmulDataTypes(node, tensorMap)))
        {
            return false;
        }

        CHECK_NO_RAGGED_TENSORS(tensorMap);

        return true;
    }

    std::unique_ptr<IGraphNodePlanExecutor>
        buildNodePlan(const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph& graph,
                      const hipdnn_flatbuffers_sdk::data_objects::Node& node) const override
    {
        const auto* nodeAttributes = node.attributes_as_MatmulAttributes();
        if(nodeAttributes == nullptr)
        {
            throw std::runtime_error("Node attributes are not of type MatmulAttributes");
        }

        const auto& tensorMap = graph.getTensorMap();

        return std::make_unique<MatmulPlan>(
            MatmulParams(*tensorMap.at(nodeAttributes->a_tensor_uid()),
                         *tensorMap.at(nodeAttributes->b_tensor_uid()),
                         *tensorMap.at(nodeAttributes->c_tensor_uid()),
                         node.compute_data_type()));
    }
};

} // namespace hipdnn_test_sdk::detail
