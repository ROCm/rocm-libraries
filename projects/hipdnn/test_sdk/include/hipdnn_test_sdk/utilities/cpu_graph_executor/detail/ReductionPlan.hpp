// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/reduction_attributes_generated.h>
#include <hipdnn_test_sdk/utilities/CpuFpReferenceReduction.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/detail/ComputeTypeTensor.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/detail/IGraphNodePlanBuilder.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/detail/IGraphNodePlanExecutor.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/detail/PlanUtils.hpp>
#include <hipdnn_test_sdk/utilities/detail/FlatbufferTensorAttributesUtils.hpp>
#include <hipdnn_test_sdk/utilities/reference_rules/ReductionRules.hpp>

namespace hipdnn_test_sdk::detail
{

struct ReductionParams
{
    ReductionParams() = default;
    ReductionParams(const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& xAttributes,
                    const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& yAttributes,
                    hipdnn_flatbuffers_sdk::data_objects::ReductionMode reductionMode,
                    hipdnn_flatbuffers_sdk::data_objects::DataType computeDataType
                    = hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT)
        : xTensor(unpackTensorAttributes(xAttributes))
        , yTensor(unpackTensorAttributes(yAttributes))
        , mode(reductionMode)
        , computeType(computeDataType)
    {
    }

    hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT xTensor;
    hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT yTensor;
    hipdnn_flatbuffers_sdk::data_objects::ReductionMode mode
        = hipdnn_flatbuffers_sdk::data_objects::ReductionMode::NOT_SET;
    hipdnn_flatbuffers_sdk::data_objects::DataType computeType
        = hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT;
};

// The tensor data types are read at run time: x is loaded into a compute-type copy, the reduction
// runs on it, and y is stored back in its own type.
class ReductionPlan : public IGraphNodePlanExecutor
{
public:
    explicit ReductionPlan(ReductionParams&& params)
        : _params(std::move(params))
    {
    }

    std::vector<int64_t> getOutputTensorIds() const override
    {
        return {_params.yTensor.uid};
    }

    void execute(const std::unordered_map<int64_t, void*>& variantPack) override
    {
        visitComputeType(_params.computeType, [&](auto computeTag) {
            using ComputeType = decltype(computeTag);

            auto x = ComputeTypeTensor<ComputeType>::load(_params.xTensor,
                                                          variantPack.at(_params.xTensor.uid));
            auto y = ComputeTypeTensor<ComputeType>::output(_params.yTensor,
                                                            variantPack.at(_params.yTensor.uid));

            utilities::CpuFpReferenceReduction::reduce<ComputeType, ComputeType, ComputeType>(
                x.tensor(), y.tensor(), _params.mode);

            y.store(_params.yTensor, variantPack.at(_params.yTensor.uid));
        });
    }

private:
    ReductionParams _params;
};

class ReductionPlanBuilder : public IGraphNodePlanBuilder
{
public:
    bool isApplicable(
        const hipdnn_flatbuffers_sdk::data_objects::Node& node,
        const std::unordered_map<int64_t,
                                 const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes*>&
            tensorMap) const override
    {
        const auto* nodeAttributes = node.attributes_as_ReductionAttributes();
        if(nodeAttributes == nullptr)
        {
            return false;
        }

        CHECK_TENSOR_EXISTS(tensorMap, nodeAttributes->in_tensor_uid());
        CHECK_TENSOR_EXISTS(tensorMap, nodeAttributes->out_tensor_uid());

        if(!utilities::reference_rules::acceptsReduction(
               utilities::reference_rules::reductionDataTypes(node, tensorMap)))
        {
            return false;
        }

        using hipdnn_flatbuffers_sdk::data_objects::ReductionMode;
        switch(nodeAttributes->mode())
        {
        case ReductionMode::ADD:
        case ReductionMode::AVG:
        case ReductionMode::AMAX:
        case ReductionMode::NORM1:
        case ReductionMode::NORM2:
        case ReductionMode::MUL:
        case ReductionMode::MUL_NO_ZEROS:
        case ReductionMode::MIN_OP:
        case ReductionMode::MAX_OP:
            break;
        default:
            return false;
        }

        CHECK_NO_RAGGED_TENSORS(tensorMap);

        const auto* xAttr = tensorMap.at(nodeAttributes->in_tensor_uid());
        const auto* yAttr = tensorMap.at(nodeAttributes->out_tensor_uid());
        if(hipdnn_flatbuffers_sdk::utilities::isPassByValueTensor(xAttr)
           || hipdnn_flatbuffers_sdk::utilities::isPassByValueTensor(yAttr))
        {
            return false;
        }

        if(xAttr->dims() == nullptr || xAttr->strides() == nullptr || yAttr->dims() == nullptr
           || yAttr->strides() == nullptr)
        {
            return false;
        }

        if(xAttr->dims()->size() != xAttr->strides()->size()
           || yAttr->dims()->size() != yAttr->strides()->size())
        {
            return false;
        }

        if(xAttr->dims()->empty() || xAttr->dims()->size() != yAttr->dims()->size())
        {
            return false;
        }

        bool hasReducedDim = false;
        for(flatbuffers::uoffset_t i = 0; i < xAttr->dims()->size(); ++i)
        {
            const int64_t xDim = xAttr->dims()->Get(i);
            const int64_t yDim = yAttr->dims()->Get(i);
            if(xDim <= 0 || yDim <= 0)
            {
                return false;
            }
            if(yDim != xDim && yDim != 1)
            {
                return false;
            }
            if(yDim == 1 && xDim > 1)
            {
                hasReducedDim = true;
            }
        }

        return hasReducedDim;
    }

    std::unique_ptr<IGraphNodePlanExecutor>
        buildNodePlan(const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph& graph,
                      const hipdnn_flatbuffers_sdk::data_objects::Node& node) const override
    {
        const auto* nodeAttributes = node.attributes_as_ReductionAttributes();
        if(nodeAttributes == nullptr)
        {
            throw std::runtime_error("Node attributes are not of type ReductionAttributes");
        }

        const auto& tensorMap = graph.getTensorMap();

        return std::make_unique<ReductionPlan>(
            ReductionParams(*tensorMap.at(nodeAttributes->in_tensor_uid()),
                            *tensorMap.at(nodeAttributes->out_tensor_uid()),
                            nodeAttributes->mode(),
                            node.compute_data_type()));
    }
};

} // namespace hipdnn_test_sdk::detail
