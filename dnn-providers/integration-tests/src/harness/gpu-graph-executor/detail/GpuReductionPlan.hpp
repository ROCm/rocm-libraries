// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <hipdnn-gpu-ref/GpuFpReferenceReduction.hpp>
#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/reduction_attributes_generated.h>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/FlatbufferTypeHelpers.hpp>
#include <hipdnn_flatbuffers_sdk/utilities/FlatbufferUtils.hpp>
#include <hipdnn_plugin_sdk/RuntimePassByValue.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/detail/PlanUtils.hpp>
#include <hipdnn_test_sdk/utilities/detail/FlatbufferTensorAttributesUtils.hpp>
#include <hipdnn_test_sdk/utilities/reference_rules/ReductionRules.hpp>

#include "GpuScalarOperand.hpp"
#include "IGpuGraphNodePlanBuilder.hpp"
#include "IGpuGraphNodePlanExecutor.hpp"

namespace hipdnn_integration_tests::gpu_graph_executor::detail
{

struct GpuReductionParams
{
    GpuReductionParams() = default;
    GpuReductionParams(
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& inputAttributes,
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& outputAttributes,
        const hipdnn_flatbuffers_sdk::data_objects::ReductionMode reductionMode,
        const hipdnn_flatbuffers_sdk::data_objects::DataType computeDataType
        = hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT)
        : inputTensor(hipdnn_test_sdk::detail::unpackTensorAttributes(inputAttributes))
        , outputTensor(hipdnn_test_sdk::detail::unpackTensorAttributes(outputAttributes))
        , reductionMode(reductionMode)
        , computeType(computeDataType)
    {
    }

    hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT inputTensor;
    hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT outputTensor;
    hipdnn_flatbuffers_sdk::data_objects::ReductionMode reductionMode
        = hipdnn_flatbuffers_sdk::data_objects::ReductionMode::NOT_SET;
    hipdnn_flatbuffers_sdk::data_objects::DataType computeType
        = hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT;
};

// The tensor data types are read at run time and passed to HipRTC as kernel defines; the
// kernel for a type combination is compiled the first time it is launched.
class GpuReductionPlan : public IGpuGraphNodePlanExecutor
{
public:
    explicit GpuReductionPlan(GpuReductionParams&& params)
        : _params(std::move(params))
    {
    }

    void execute(const std::unordered_map<int64_t, void*>& variantPack) override
    {
        hipdnn_gpu_ref::GpuFpReferenceReduction::reduce(_params.inputTensor.data_type,
                                                        _params.outputTensor.data_type,
                                                        _params.computeType,
                                                        _params.reductionMode,
                                                        variantPack.at(_params.inputTensor.uid),
                                                        _params.inputTensor.dims,
                                                        _params.inputTensor.strides,
                                                        variantPack.at(_params.outputTensor.uid),
                                                        _params.outputTensor.dims,
                                                        _params.outputTensor.strides);
    }

private:
    GpuReductionParams _params;
};

class GpuReductionPlanBuilder : public IGpuGraphNodePlanBuilder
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

        if(!hipdnn_test_sdk::utilities::reference_rules::acceptsReduction(
               hipdnn_test_sdk::utilities::reference_rules::reductionDataTypes(node, tensorMap)))
        {
            return false;
        }

        using hipdnn_flatbuffers_sdk::data_objects::ReductionMode;
        const auto mode = nodeAttributes->mode();
        switch(mode)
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

        if(anyNonScalarOperandIsPassByValue(
               tensorMap, {nodeAttributes->in_tensor_uid(), nodeAttributes->out_tensor_uid()}))
        {
            return false;
        }

        const auto* xAttr = tensorMap.at(nodeAttributes->in_tensor_uid());
        const auto* yAttr = tensorMap.at(nodeAttributes->out_tensor_uid());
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

    std::unique_ptr<IGpuGraphNodePlanExecutor>
        buildNodePlan(const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph& graph,
                      const hipdnn_flatbuffers_sdk::data_objects::Node& node) const override
    {
        const auto* nodeAttributes = node.attributes_as_ReductionAttributes();
        if(nodeAttributes == nullptr)
        {
            throw std::invalid_argument("Node attributes are not of type ReductionAttributes");
        }

        const auto& tensorMap = graph.getTensorMap();
        GpuReductionParams params(*tensorMap.at(nodeAttributes->in_tensor_uid()),
                                  *tensorMap.at(nodeAttributes->out_tensor_uid()),
                                  nodeAttributes->mode(),
                                  node.compute_data_type());
        return std::make_unique<GpuReductionPlan>(std::move(params));
    }
};

} // namespace hipdnn_integration_tests::gpu_graph_executor::detail
