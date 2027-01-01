// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <optional>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

#include <hipdnn-gpu-ref/GpuFpReferenceSdpaRagged.hpp>
#include <hipdnn-gpu-ref/ShallowGpuTensor.hpp>
#include <hipdnn_data_sdk/utilities/Tensor.hpp>
#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/sdpa_attributes_generated.h>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/GraphWrapper.hpp>
#include <hipdnn_flatbuffers_sdk/utilities/FlatbufferUtils.hpp>
#include <hipdnn_test_sdk/utilities/FlatbufferDatatypeMapping.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/detail/PlanUtils.hpp>
#include <hipdnn_test_sdk/utilities/detail/RaggedSdpaFwdSupport.hpp>
#include <hipdnn_test_sdk/utilities/reference_rules/SdpaRules.hpp>

#include "GpuScalarOperand.hpp"
#include "GpuSdpaFwdPlan.hpp" // reuse REFERENCE_SDPA_PROBABILITY_MODE
#include "IGpuGraphNodePlanBuilder.hpp"
#include "IGpuGraphNodePlanExecutor.hpp"

namespace hipdnn_integration_tests::gpu_graph_executor::detail
{

// Runs the ragged SDPA GPU reference on the variant-pack device buffers. The Q/K/V/O data types
// are read at run time and passed to HipRTC as kernel defines.
class GpuSdpaRaggedFwdPlan : public IGpuGraphNodePlanExecutor
{
public:
    explicit GpuSdpaRaggedFwdPlan(hipdnn_test_sdk::detail::RaggedSdpaFwdParams&& params)
        : _params(std::move(params))
    {
    }

    void execute(const std::unordered_map<int64_t, void*>& variantPack) override
    {
        const auto operand
            = [&variantPack](const hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT& t) {
                  return hipdnn_gpu_ref::SdpaOperand{
                      t.data_type, variantPack.at(t.uid), t.dims, t.strides};
              };
        const auto qOperand = operand(_params.qTensor);
        const auto kOperand = operand(_params.kTensor);
        const auto vOperand = operand(_params.vTensor);
        const auto oOperand = operand(_params.oTensor);

        const auto bindOffsets
            = [&variantPack](const hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT& t) {
                  return hipdnn_gpu_ref::ShallowGpuTensor<int32_t>(
                      variantPack.at(t.uid), t.dims, t.strides);
              };
        auto raggedOffsetQTensor = bindOffsets(_params.raggedOffsetQTensor);
        auto raggedOffsetKTensor = bindOffsets(_params.raggedOffsetKTensor);
        auto raggedOffsetVTensor = bindOffsets(_params.raggedOffsetVTensor);
        auto raggedOffsetOTensor = bindOffsets(_params.raggedOffsetOTensor);

        std::optional<hipdnn_gpu_ref::ShallowGpuTensor<float>> lseTensor;
        std::optional<hipdnn_gpu_ref::ShallowGpuTensor<int32_t>> raggedOffsetLseTensor;
        if(_params.lseTensor.has_value())
        {
            lseTensor.emplace(variantPack.at(_params.lseTensor->uid),
                              _params.lseTensor->dims,
                              _params.lseTensor->strides);
        }
        if(_params.raggedOffsetLseTensor.has_value())
        {
            raggedOffsetLseTensor.emplace(variantPack.at(_params.raggedOffsetLseTensor->uid),
                                          _params.raggedOffsetLseTensor->dims,
                                          _params.raggedOffsetLseTensor->strides);
        }

        // seq_len_q or cu_seq_len_q bounds Q, O and the LSE; seq_len_kv or cu_seq_len_kv bounds
        // K and V.
        std::optional<hipdnn_gpu_ref::ShallowGpuTensor<int32_t>> seqLenQTensor;
        std::optional<hipdnn_gpu_ref::ShallowGpuTensor<int32_t>> seqLenKvTensor;
        const auto& qLenAttr
            = _params.cuSeqLenQTensor.has_value() ? _params.cuSeqLenQTensor : _params.seqLenQTensor;
        const auto& kvLenAttr = _params.cuSeqLenKvTensor.has_value() ? _params.cuSeqLenKvTensor
                                                                     : _params.seqLenKvTensor;
        if(qLenAttr.has_value())
        {
            seqLenQTensor.emplace(variantPack.at(qLenAttr->uid), qLenAttr->dims, qLenAttr->strides);
        }
        if(kvLenAttr.has_value())
        {
            seqLenKvTensor.emplace(
                variantPack.at(kvLenAttr->uid), kvLenAttr->dims, kvLenAttr->strides);
        }

        // A pass-by-value descale (baked or runtime) is staged in a one-element tensor.
        // A device descale is viewed in place. fpropRagged checks the shape.
        const auto bindDescale
            = [&variantPack](
                  const std::optional<hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT>& d,
                  std::optional<hipdnn_data_sdk::utilities::Tensor<float>>& staged,
                  std::optional<hipdnn_gpu_ref::ShallowGpuTensor<float>>& view)
            -> hipdnn_data_sdk::utilities::TensorBase<float>* {
            if(!d.has_value())
            {
                return nullptr;
            }
            if(hipdnn_flatbuffers_sdk::utilities::isPassByValueTensor(*d))
            {
                staged.emplace(std::vector<int64_t>{1});
                staged->fillWithValue(resolveScalarOperand(*d, variantPack, "SDPA descale"));
                return &staged.value();
            }
            view.emplace(variantPack.at(d->uid), d->dims, d->strides);
            return &view.value();
        };
        std::optional<hipdnn_data_sdk::utilities::Tensor<float>> stagedDescaleQ;
        std::optional<hipdnn_data_sdk::utilities::Tensor<float>> stagedDescaleK;
        std::optional<hipdnn_data_sdk::utilities::Tensor<float>> stagedDescaleV;
        std::optional<hipdnn_gpu_ref::ShallowGpuTensor<float>> descaleQView;
        std::optional<hipdnn_gpu_ref::ShallowGpuTensor<float>> descaleKView;
        std::optional<hipdnn_gpu_ref::ShallowGpuTensor<float>> descaleVView;
        auto* descaleQ = bindDescale(_params.descaleQTensor, stagedDescaleQ, descaleQView);
        auto* descaleK = bindDescale(_params.descaleKTensor, stagedDescaleK, descaleKView);
        auto* descaleV = bindDescale(_params.descaleVTensor, stagedDescaleV, descaleVView);

        std::optional<float> attnScale;
        if(_params.scaleTensor.has_value())
        {
            attnScale = resolveScalarOperand(*_params.scaleTensor, variantPack, "SDPA scale");
        }

        // Each tensor's ragged_offset_multiplier scales its stored offsets to elements.
        hipdnn_gpu_ref::RaggedOffsetMultipliers multipliers;
        multipliers.q = _params.qTensor.ragged_offset_multiplier;
        multipliers.k = _params.kTensor.ragged_offset_multiplier;
        multipliers.v = _params.vTensor.ragged_offset_multiplier;
        multipliers.o = _params.oTensor.ragged_offset_multiplier;
        if(_params.lseTensor.has_value())
        {
            multipliers.lse = _params.lseTensor->ragged_offset_multiplier;
        }

        // The kernel computes in FLOAT whatever the node's compute type says.
        hipdnn_gpu_ref::GpuFpReferenceSdpaRagged::fpropRagged(
            hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT,
            qOperand,
            kOperand,
            vOperand,
            oOperand,
            raggedOffsetQTensor,
            raggedOffsetKTensor,
            raggedOffsetVTensor,
            raggedOffsetOTensor,
            attnScale,
            _params.leftBound,
            _params.rightBound,
            _params.topLeftAlignment,
            lseTensor.has_value() ? &lseTensor.value() : nullptr,
            raggedOffsetLseTensor.has_value() ? &raggedOffsetLseTensor.value() : nullptr,
            REFERENCE_SDPA_PROBABILITY_MODE,
            descaleQ,
            descaleK,
            descaleV,
            multipliers,
            seqLenQTensor.has_value() ? &seqLenQTensor.value() : nullptr,
            seqLenKvTensor.has_value() ? &seqLenKvTensor.value() : nullptr,
            _params.cuSeqLenQTensor.has_value(),
            _params.cuSeqLenKvTensor.has_value());
    }

private:
    hipdnn_test_sdk::detail::RaggedSdpaFwdParams _params;
};

// Applicability is the shared data-type rule (reference_rules::acceptsSdpaRaggedFwd) plus
// hipdnn_test_sdk::detail::isSupportedRaggedSdpaFwdNode, which the CPU SdpaRaggedFwdPlanBuilder
// shares. The executor picks dense vs ragged (GpuOperationSignatureKey::variant) from
// hasRaggedSdpaPrimary.
class GpuSdpaRaggedFwdPlanBuilder : public IGpuGraphNodePlanBuilder
{
public:
    bool isApplicable(
        const hipdnn_flatbuffers_sdk::data_objects::Node& node,
        const std::unordered_map<int64_t,
                                 const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes*>&
            tensorMap) const override
    {
        const auto* nodeAttributes = node.attributes_as_SdpaAttributes();
        if(nodeAttributes == nullptr
           || !hipdnn_test_sdk::utilities::reference_rules::sdpaFwdTensorsPresent(*nodeAttributes,
                                                                                  tensorMap)
           || !hipdnn_test_sdk::utilities::reference_rules::acceptsSdpaRaggedFwd(
               hipdnn_test_sdk::utilities::reference_rules::sdpaFwdDataTypes(node, tensorMap)))
        {
            return false;
        }

        return hipdnn_test_sdk::detail::isSupportedRaggedSdpaFwdNode(*nodeAttributes, tensorMap);
    }

    // fpropRagged checks that O (and a ragged LSE) has Q's per-batch lengths and V has K's.
    std::unique_ptr<IGpuGraphNodePlanExecutor>
        buildNodePlan(const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph& graph,
                      const hipdnn_flatbuffers_sdk::data_objects::Node& node) const override
    {
        const auto* nodeAttributes = node.attributes_as_SdpaAttributes();
        if(nodeAttributes == nullptr)
        {
            throw std::runtime_error("Node attributes are not of type SdpaAttributes");
        }

        auto [leftBound, rightBound, isTopLeft]
            = extractDiagonalBandParams(*nodeAttributes, "GpuSdpaRaggedFwdPlan");

        return std::make_unique<GpuSdpaRaggedFwdPlan>(hipdnn_test_sdk::detail::RaggedSdpaFwdParams(
            *nodeAttributes, graph.getTensorMap(), leftBound, rightBound, isTopLeft));
    }
};

} // namespace hipdnn_integration_tests::gpu_graph_executor::detail
