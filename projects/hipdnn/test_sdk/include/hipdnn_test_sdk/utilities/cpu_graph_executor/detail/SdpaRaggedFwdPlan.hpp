// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <algorithm>
#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

#include <hipdnn_data_sdk/utilities/RaggedTensor.hpp>
#include <hipdnn_data_sdk/utilities/ShallowRaggedTensor.hpp>
#include <hipdnn_data_sdk/utilities/ShallowTensor.hpp>
#include <hipdnn_data_sdk/utilities/Tensor.hpp>
#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/sdpa_attributes_generated.h>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/GraphWrapper.hpp>
#include <hipdnn_test_sdk/utilities/CpuFpReferenceSdpaRagged.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/detail/IGraphNodePlanBuilder.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/detail/IGraphNodePlanExecutor.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/detail/PlanUtils.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/detail/RaggedFloatTensor.hpp>
#include <hipdnn_test_sdk/utilities/detail/FlatbufferTensorAttributesUtils.hpp>
#include <hipdnn_test_sdk/utilities/detail/RaggedSdpaFwdSupport.hpp>
#include <hipdnn_test_sdk/utilities/reference_rules/SdpaRules.hpp>

namespace hipdnn_test_sdk::detail
{

// Runs CpuFpReferenceSdpaRagged on the variant-pack host buffers, in float. The Q/K/V/O data types
// are read at run time: each ragged operand is a RaggedFloatTensor, a float view with the
// operand's own origins, lengths and strides (an operand already stored as FLOAT is used in
// place), so the reference addresses the data through its offset table and, when the node has
// seq_len_q/kv, through those per-batch lengths. O is stored back in its own type.
class SdpaRaggedFwdPlan : public IGraphNodePlanExecutor
{
public:
    explicit SdpaRaggedFwdPlan(RaggedSdpaFwdParams&& params)
        : _params(std::move(params))
    {
    }

    std::vector<int64_t> getOutputTensorIds() const override
    {
        std::vector<int64_t> ids = {_params.oTensor.uid};
        if(_params.lseTensor.has_value())
        {
            ids.push_back(_params.lseTensor->uid);
        }
        return ids;
    }

    void execute(const std::unordered_map<int64_t, void*>& variantPack) override
    {
        const auto seqLenQ = bindLengths(_params.seqLenQTensor,
                                         _params.cuSeqLenQTensor,
                                         _params.qTensor.dims.at(0),
                                         _params.qTensor.dims.at(2),
                                         variantPack);
        const auto seqLenKv = bindLengths(_params.seqLenKvTensor,
                                          _params.cuSeqLenKvTensor,
                                          _params.kTensor.dims.at(0),
                                          _params.kTensor.dims.at(2),
                                          variantPack);

        auto qTensor
            = RaggedFloatTensor::load(_params.qTensor,
                                      variantPack.at(_params.qTensor.uid),
                                      bindOffsets(_params.raggedOffsetQTensor, variantPack),
                                      seqLenQ);
        auto kTensor
            = RaggedFloatTensor::load(_params.kTensor,
                                      variantPack.at(_params.kTensor.uid),
                                      bindOffsets(_params.raggedOffsetKTensor, variantPack),
                                      seqLenKv);
        auto vTensor
            = RaggedFloatTensor::load(_params.vTensor,
                                      variantPack.at(_params.vTensor.uid),
                                      bindOffsets(_params.raggedOffsetVTensor, variantPack),
                                      seqLenKv);
        auto oTensor
            = RaggedFloatTensor::output(_params.oTensor,
                                        variantPack.at(_params.oTensor.uid),
                                        bindOffsets(_params.raggedOffsetOTensor, variantPack),
                                        seqLenQ);

        // A ragged LSE is ragged on its own offset table, with Q's lengths. A dense LSE is a
        // plain view.
        std::optional<hipdnn_data_sdk::utilities::ShallowRaggedTensor<float>> raggedLseTensor;
        std::unique_ptr<hipdnn_data_sdk::utilities::TensorBase<float>> denseLseTensor;
        hipdnn_data_sdk::utilities::TensorBase<float>* lseTensor = nullptr;
        if(_params.lseTensor.has_value())
        {
            const auto& lse = *_params.lseTensor;
            if(_params.raggedOffsetLseTensor.has_value())
            {
                lseTensor = &raggedLseTensor.emplace(
                    variantPack.at(lse.uid),
                    lse.dims,
                    lse.strides,
                    hipdnn_data_sdk::utilities::SDPA_SEQ_AXIS,
                    bindOffsets(*_params.raggedOffsetLseTensor, variantPack),
                    std::nullopt,
                    lse.ragged_offset_multiplier,
                    seqLenQ);
            }
            else
            {
                denseLseTensor = createShallowTensor<float>(lse, variantPack.at(lse.uid));
                lseTensor = denseLseTensor.get();
            }
        }

        // CpuFpReferenceSdpaRagged checks the descale shapes.
        const auto descaleQ
            = bindOptionalHostFloatOperand(_params.descaleQTensor, variantPack, "SDPA descale");
        const auto descaleK
            = bindOptionalHostFloatOperand(_params.descaleKTensor, variantPack, "SDPA descale");
        const auto descaleV
            = bindOptionalHostFloatOperand(_params.descaleVTensor, variantPack, "SDPA descale");

        std::optional<float> attnScale;
        if(_params.scaleTensor.has_value())
        {
            attnScale = readHostFloatOperand(*_params.scaleTensor, variantPack, "SDPA scale");
        }

        utilities::CpuFpReferenceSdpaRagged::forward<float, float, float, float, float>(
            qTensor.tensor(),
            kTensor.tensor(),
            vTensor.tensor(),
            oTensor.tensor(),
            attnScale,
            _params.leftBound,
            _params.rightBound,
            _params.topLeftAlignment,
            lseTensor,
            descaleQ.get(),
            descaleK.get(),
            descaleV.get());

        oTensor.store(_params.oTensor, variantPack.at(_params.oTensor.uid));
    }

private:
    // The int32 ragged_offset aux viewed in place. Views are non-owning, so Q/O and K/V may share
    // one table.
    static std::shared_ptr<hipdnn_data_sdk::utilities::ITensor>
        bindOffsets(const hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT& raggedOffset,
                    const std::unordered_map<int64_t, void*>& variantPack)
    {
        return std::make_shared<hipdnn_data_sdk::utilities::ShallowTensor<int32_t>>(
            variantPack.at(raggedOffset.uid), raggedOffset.dims, raggedOffset.strides);
    }

    // The INT32 seq_len aux viewed in place, or derived from cu_seq_len ([B+1, 1, 1, 1] stride 1)
    // as clamp(cu[b + 1] - cu[b], 0, maxSeq); null when the node has neither.
    static std::shared_ptr<hipdnn_data_sdk::utilities::ITensor> bindLengths(
        const std::optional<hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT>& seqLen,
        const std::optional<hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT>& cuSeqLen,
        int64_t batch,
        int64_t maxSeq,
        const std::unordered_map<int64_t, void*>& variantPack)
    {
        if(cuSeqLen.has_value())
        {
            const auto cuTensor
                = createShallowTensor<int32_t>(*cuSeqLen, variantPack.at(cuSeqLen->uid));
            auto lengths = std::make_shared<hipdnn_data_sdk::utilities::Tensor<int32_t>>(
                std::vector<int64_t>{batch, 1, 1, 1});
            for(int64_t b = 0; b < batch; ++b)
            {
                const auto cuCurr = static_cast<int64_t>(cuTensor->getHostValue({b, 0, 0, 0}));
                const auto cuNext = static_cast<int64_t>(cuTensor->getHostValue({b + 1, 0, 0, 0}));
                lengths->setHostValue(
                    static_cast<int32_t>(std::clamp(cuNext - cuCurr, int64_t{0}, maxSeq)),
                    {b, 0, 0, 0});
            }
            return lengths;
        }
        if(!seqLen.has_value())
        {
            return nullptr;
        }
        return std::make_shared<hipdnn_data_sdk::utilities::ShallowTensor<int32_t>>(
            variantPack.at(seqLen->uid), seqLen->dims, seqLen->strides);
    }

    RaggedSdpaFwdParams _params;
};

// Applicability is the shared data-type rule (reference_rules::acceptsSdpaRaggedFwd) plus
// isSupportedRaggedSdpaFwdNode, which GpuSdpaRaggedFwdPlanBuilder shares. Unlike the dense
// SdpaFwdPlanBuilder, an additive attn_mask is rejected and Q/K/V descales are optional. The
// executor picks dense vs ragged (OperationSignatureKey::variant) from hasRaggedSdpaPrimary.
class SdpaRaggedFwdPlanBuilder : public IGraphNodePlanBuilder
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
           || !utilities::reference_rules::sdpaFwdTensorsPresent(*nodeAttributes, tensorMap)
           || !utilities::reference_rules::acceptsSdpaRaggedFwd(
               utilities::reference_rules::sdpaFwdDataTypes(node, tensorMap)))
        {
            return false;
        }

        return isSupportedRaggedSdpaFwdNode(*nodeAttributes, tensorMap);
    }

    // The reference checks that O (and a ragged LSE) has Q's per-batch lengths and V has K's.
    std::unique_ptr<IGraphNodePlanExecutor>
        buildNodePlan(const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph& graph,
                      const hipdnn_flatbuffers_sdk::data_objects::Node& node) const override
    {
        const auto* nodeAttributes = node.attributes_as_SdpaAttributes();
        if(nodeAttributes == nullptr)
        {
            throw std::runtime_error("Node attributes are not of type SdpaAttributes");
        }

        auto [leftBound, rightBound, isTopLeft]
            = extractDiagonalBandParams(*nodeAttributes, "SdpaRaggedFwdPlan");

        return std::make_unique<SdpaRaggedFwdPlan>(RaggedSdpaFwdParams(
            *nodeAttributes, graph.getTensorMap(), leftBound, rightBound, isTopLeft));
    }
};

} // namespace hipdnn_test_sdk::detail
