// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include "hipdnn-gpu-ref/GpuFpReferenceMatmul.hpp"
#include <hipdnn_test_sdk/utilities/CpuFpReferenceMatmul.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/detail/PlanUtils.hpp>
#include <hipdnn_test_sdk/utilities/detail/FlatbufferTensorAttributesUtils.hpp>
#include <hipdnn_test_sdk/utilities/reference_rules/MatmulRules.hpp>

#include <limits>

#include "GpuScalarOperand.hpp"
#include "IGpuGraphNodePlanBuilder.hpp"
#include "IGpuGraphNodePlanExecutor.hpp"

namespace hipdnn_integration_tests::gpu_graph_executor::detail
{

struct GpuMatmulParams
{
    GpuMatmulParams() = default;
    GpuMatmulParams(const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& aAttributes,
                    const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& bAttributes,
                    const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& cAttributes,
                    const hipdnn_flatbuffers_sdk::data_objects::DataType computeType
                    = hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT)
        : aTensor(hipdnn_test_sdk::detail::unpackTensorAttributes(aAttributes))
        , bTensor(hipdnn_test_sdk::detail::unpackTensorAttributes(bAttributes))
        , cTensor(hipdnn_test_sdk::detail::unpackTensorAttributes(cAttributes))
        , computeType(computeType)
    {
    }

    hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT aTensor;
    hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT bTensor;
    hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT cTensor;
    hipdnn_flatbuffers_sdk::data_objects::DataType computeType
        = hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT;
};

// The tensor data types are read at run time and passed to HipRTC as kernel defines; the
// kernel for a type combination is compiled the first time it is launched.
class GpuMatmulPlan : public IGpuGraphNodePlanExecutor
{
public:
    explicit GpuMatmulPlan(GpuMatmulParams&& params)
        : _params(std::move(params))
    {
    }

    void execute(const std::unordered_map<int64_t, void*>& variantPack) override
    {
        hipdnn_gpu_ref::GpuFpReferenceMatmul::matmul(_params.aTensor.data_type,
                                                     _params.bTensor.data_type,
                                                     _params.cTensor.data_type,
                                                     _params.computeType,
                                                     variantPack.at(_params.aTensor.uid),
                                                     _params.aTensor.dims,
                                                     _params.aTensor.strides,
                                                     variantPack.at(_params.bTensor.uid),
                                                     _params.bTensor.dims,
                                                     _params.bTensor.strides,
                                                     variantPack.at(_params.cTensor.uid),
                                                     _params.cTensor.dims,
                                                     _params.cTensor.strides);
    }

private:
    GpuMatmulParams _params;
};

class GpuMatmulPlanBuilder : public IGpuGraphNodePlanBuilder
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

        if(!hipdnn_test_sdk::utilities::reference_rules::acceptsMatmul(
               hipdnn_test_sdk::utilities::reference_rules::matmulDataTypes(node, tensorMap)))
        {
            return false;
        }

        CHECK_NO_RAGGED_TENSORS(tensorMap);

        const std::vector<int64_t> operandUids = {nodeAttributes->a_tensor_uid(),
                                                  nodeAttributes->b_tensor_uid(),
                                                  nodeAttributes->c_tensor_uid()};
        if(anyNonScalarOperandIsPassByValue(tensorMap, operandUids))
        {
            return false;
        }

        auto& aAttr = *tensorMap.at(nodeAttributes->a_tensor_uid());
        auto& bAttr = *tensorMap.at(nodeAttributes->b_tensor_uid());
        auto& cAttr = *tensorMap.at(nodeAttributes->c_tensor_uid());
        if(aAttr.dims() == nullptr || aAttr.strides() == nullptr || bAttr.dims() == nullptr
           || bAttr.strides() == nullptr || cAttr.dims() == nullptr || cAttr.strides() == nullptr)
        {
            return false;
        }
        if(aAttr.dims()->size() != aAttr.strides()->size()
           || bAttr.dims()->size() != bAttr.strides()->size()
           || cAttr.dims()->size() != cAttr.strides()->size())
        {
            return false;
        }
        const std::vector<int64_t> aDims(aAttr.dims()->begin(), aAttr.dims()->end());
        const std::vector<int64_t> bDims(bAttr.dims()->begin(), bAttr.dims()->end());
        const std::vector<int64_t> cDims(cAttr.dims()->begin(), cAttr.dims()->end());
        if(aDims.size() != bDims.size() || aDims.size() != cDims.size() || aDims.size() < 2)
        {
            return false;
        }
        for(size_t i = 0; i < aDims.size(); ++i)
        {
            if(aDims[i] <= 0 || bDims[i] <= 0 || cDims[i] <= 0)
            {
                return false;
            }
        }

        if(!hipdnn_test_sdk::utilities::CpuFpReferenceMatmul::isBroadcastCompatible(
               aDims, bDims, cDims))
        {
            return false;
        }

        if(aDims[aDims.size() - 1] != bDims[bDims.size() - 2])
        {
            return false;
        }

        if(!hipdnn_test_sdk::utilities::CpuFpReferenceMatmul::isMatrixDimensionsValid(
               aDims, bDims, cDims))
        {
            return false;
        }

        int64_t totalBatches = 1;
        for(size_t i = 0; i < cDims.size() - 2; ++i)
        {
            if(totalBatches > std::numeric_limits<int64_t>::max() / cDims[i])
            {
                return false;
            }
            totalBatches *= cDims[i];
        }

        const int64_t m = cDims[cDims.size() - 2];
        const int64_t n = cDims[cDims.size() - 1];
        return m <= std::numeric_limits<int64_t>::max() - 31
               && n <= std::numeric_limits<int64_t>::max() - 31;
    }

    std::unique_ptr<IGpuGraphNodePlanExecutor>
        buildNodePlan(const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph& graph,
                      const hipdnn_flatbuffers_sdk::data_objects::Node& node) const override
    {
        const auto* nodeAttributes = node.attributes_as_MatmulAttributes();
        if(nodeAttributes == nullptr)
        {
            throw std::runtime_error("Node attributes are not of type MatmulAttributes");
        }

        const auto& tensorMap = graph.getTensorMap();
        GpuMatmulParams params(*tensorMap.at(nodeAttributes->a_tensor_uid()),
                               *tensorMap.at(nodeAttributes->b_tensor_uid()),
                               *tensorMap.at(nodeAttributes->c_tensor_uid()),
                               node.compute_data_type());

        return std::make_unique<GpuMatmulPlan>(std::move(params));
    }
};

} // namespace hipdnn_integration_tests::gpu_graph_executor::detail
