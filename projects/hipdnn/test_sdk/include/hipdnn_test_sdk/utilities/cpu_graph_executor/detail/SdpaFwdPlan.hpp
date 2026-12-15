// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <optional>
#include <stdexcept>
#include <vector>

#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/sdpa_attributes_generated.h>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/GraphWrapper.hpp>
#include <hipdnn_test_sdk/utilities/CpuFpReferenceSdpa.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/detail/ComputeTypeTensor.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/detail/IGraphNodePlanBuilder.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/detail/IGraphNodePlanExecutor.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/detail/PlanUtils.hpp>
#include <hipdnn_test_sdk/utilities/detail/FlatbufferTensorAttributesUtils.hpp>
#include <hipdnn_test_sdk/utilities/reference_rules/SdpaRules.hpp>

namespace hipdnn_test_sdk::detail
{

struct SdpaFwdParams
{
    SdpaFwdParams(
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& qAttributes,
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& kAttributes,
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& vAttributes,
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes& oAttributes,
        std::optional<hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT> scale,
        int64_t leftBound,
        int64_t rightBound,
        bool topLeftAlignment,
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes* attnMaskAttributes = nullptr,
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes* lseAttributes = nullptr,
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes* descaleQAttributes = nullptr,
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes* descaleKAttributes = nullptr,
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes* descaleVAttributes = nullptr,
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes* seqLenQAttributes = nullptr,
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes* seqLenKvAttributes = nullptr,
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes* pageTableKAttributes
        = nullptr,
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes* pageTableVAttributes
        = nullptr,
        int64_t pagedMaxSeqKv = 0,
        const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes* sinkAttributes = nullptr)
        : qTensor(unpackTensorAttributes(qAttributes))
        , kTensor(unpackTensorAttributes(kAttributes))
        , vTensor(unpackTensorAttributes(vAttributes))
        , oTensor(unpackTensorAttributes(oAttributes))
        , scaleTensor(std::move(scale))
        , leftBound(leftBound)
        , rightBound(rightBound)
        , topLeftAlignment(topLeftAlignment)
        , attnMaskTensor(attnMaskAttributes != nullptr
                             ? std::make_optional(unpackTensorAttributes(*attnMaskAttributes))
                             : std::nullopt)
        , lseTensor(lseAttributes != nullptr
                        ? std::make_optional(unpackTensorAttributes(*lseAttributes))
                        : std::nullopt)
        , descaleQTensor(descaleQAttributes != nullptr
                             ? std::make_optional(unpackTensorAttributes(*descaleQAttributes))
                             : std::nullopt)
        , descaleKTensor(descaleKAttributes != nullptr
                             ? std::make_optional(unpackTensorAttributes(*descaleKAttributes))
                             : std::nullopt)
        , descaleVTensor(descaleVAttributes != nullptr
                             ? std::make_optional(unpackTensorAttributes(*descaleVAttributes))
                             : std::nullopt)
        , seqLenQTensor(seqLenQAttributes != nullptr
                            ? std::make_optional(unpackTensorAttributes(*seqLenQAttributes))
                            : std::nullopt)
        , seqLenKvTensor(seqLenKvAttributes != nullptr
                             ? std::make_optional(unpackTensorAttributes(*seqLenKvAttributes))
                             : std::nullopt)
        , pageTableKTensor(pageTableKAttributes != nullptr
                               ? std::make_optional(unpackTensorAttributes(*pageTableKAttributes))
                               : std::nullopt)
        , pageTableVTensor(pageTableVAttributes != nullptr
                               ? std::make_optional(unpackTensorAttributes(*pageTableVAttributes))
                               : std::nullopt)
        , pagedMaxSeqKv(pagedMaxSeqKv)
        , sinkTensor(sinkAttributes != nullptr
                         ? std::make_optional(unpackTensorAttributes(*sinkAttributes))
                         : std::nullopt)
    {
    }

    hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT qTensor;
    hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT kTensor;
    hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT vTensor;
    hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT oTensor;
    std::optional<hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT> scaleTensor;
    int64_t leftBound;
    int64_t rightBound;
    bool topLeftAlignment;
    std::optional<hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT> attnMaskTensor;
    std::optional<hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT> lseTensor;
    std::optional<hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT> descaleQTensor;
    std::optional<hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT> descaleKTensor;
    std::optional<hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT> descaleVTensor;
    std::optional<hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT> seqLenQTensor;
    std::optional<hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT> seqLenKvTensor;
    std::optional<hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT> cuSeqLenQTensor;
    std::optional<hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT> cuSeqLenKvTensor;
    // Paged KV cache: page tables for K and/or V and the logical key extent (0 = not paged).
    std::optional<hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT> pageTableKTensor;
    std::optional<hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT> pageTableVTensor;
    int64_t pagedMaxSeqKv;
    std::optional<hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT> sinkTensor;
    // Explicit-mask dropout (cuDNN custom dropout): mask and single-element scale.
    std::optional<hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT> dropoutMaskTensor;
    std::optional<hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT> dropoutScaleTensor;
    // Philox dropout checked through RNG_DUMP: dropoutMaskTensor is the rng_dump tensor and this is
    // 1 / (1 - p).
    std::optional<float> philoxDropoutScale;
    // Philox dropout without RNG_DUMP: the plan draws the mask; philoxDropoutScale is 1 / (1 - p).
    std::optional<PhiloxDrawParams> philoxDraw;
    // cuDNN Max / Sum_exp row statistics outputs, FLOAT [B, H, Sq, 1].
    std::optional<hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT> maxTensor;
    std::optional<hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT> sumExpTensor;
    bool alibi = false;
    // cuDNN sdpa_fp8 softmax / output scaling: one-element FLOAT scales and amax outputs.
    std::optional<hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT> scaleSTensor;
    std::optional<hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT> descaleSTensor;
    std::optional<hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT> scaleOTensor;
    std::optional<hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT> amaxSTensor;
    std::optional<hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT> amaxOTensor;
    // cuDNN block-sparse mask, UINT8 (SEM-025).
    std::optional<hipdnn_flatbuffers_sdk::data_objects::TensorAttributesT> blockMaskTensor;
};

/// The fp8 format the softmax probabilities are stored in for a Q of this type; NONE for a type
/// that is not fp8.
inline utilities::SdpaFp8Format sdpaFp8Format(hipdnn_flatbuffers_sdk::data_objects::DataType qType)
{
    using hipdnn_flatbuffers_sdk::data_objects::DataType;
    switch(qType)
    {
    case DataType::FP8_E4M3:
        return utilities::SdpaFp8Format::E4M3;
    case DataType::FP8_E4M3_FNUZ:
        return utilities::SdpaFp8Format::E4M3_FNUZ;
    case DataType::FP8_E5M2:
        return utilities::SdpaFp8Format::E5M2;
    case DataType::FP8_E5M2_FNUZ:
        return utilities::SdpaFp8Format::E5M2_FNUZ;
    default:
        return utilities::SdpaFp8Format::NONE;
    }
}

// The Q/K/V/O data types are read at run time. SDPA computes in FLOAT: Q, K, V and the additive
// mask are loaded into float copies (an operand already stored as FLOAT is used in place), the
// reference runs on those, and O is stored back in its own type.
class SdpaFwdPlan : public IGraphNodePlanExecutor
{
public:
    explicit SdpaFwdPlan(SdpaFwdParams&& params)
        : _params(std::move(params))
    {
    }

    std::vector<int64_t> getOutputTensorIds() const override
    {
        std::vector<int64_t> ids = {_params.oTensor.uid};
        for(const auto* stats : {&_params.lseTensor,
                                 &_params.maxTensor,
                                 &_params.sumExpTensor,
                                 &_params.amaxSTensor,
                                 &_params.amaxOTensor})
        {
            if(stats->has_value())
            {
                ids.push_back((*stats)->uid);
            }
        }
        return ids;
    }

    void execute(const std::unordered_map<int64_t, void*>& variantPack) override
    {
        using FloatTensor = ComputeTypeTensor<float>;
        auto q = FloatTensor::load(_params.qTensor, variantPack.at(_params.qTensor.uid));
        auto k = FloatTensor::load(_params.kTensor, variantPack.at(_params.kTensor.uid));
        auto v = FloatTensor::load(_params.vTensor, variantPack.at(_params.vTensor.uid));
        auto o = FloatTensor::output(_params.oTensor, variantPack.at(_params.oTensor.uid));

        std::optional<FloatTensor> attnMask;
        if(_params.attnMaskTensor.has_value())
        {
            attnMask.emplace(FloatTensor::load(*_params.attnMaskTensor,
                                               variantPack.at(_params.attnMaskTensor->uid)));
        }

        const auto bindStats = [&variantPack](const auto& stats) {
            return stats.has_value()
                       ? createShallowTensor<float>(*stats, variantPack.at(stats->uid))
                       : std::unique_ptr<hipdnn_data_sdk::utilities::TensorBase<float>>{};
        };
        const auto shallowLseTensor = bindStats(_params.lseTensor);
        const auto shallowMaxTensor = bindStats(_params.maxTensor);
        const auto shallowSumExpTensor = bindStats(_params.sumExpTensor);

        // FP8 descale tensors (float32). Absent for non-fp8 graphs. A pass-by-value (baked or
        // runtime) descale is staged in a one-element tensor.
        const auto shallowDescaleQ
            = bindOptionalHostFloatOperand(_params.descaleQTensor, variantPack, "SDPA descale");
        const auto shallowDescaleK
            = bindOptionalHostFloatOperand(_params.descaleKTensor, variantPack, "SDPA descale");
        const auto shallowDescaleV
            = bindOptionalHostFloatOperand(_params.descaleVTensor, variantPack, "SDPA descale");

        // Padding lengths (INT32, per-batch or cumulative). Applicability guarantees both sides
        // when either is set.
        std::unique_ptr<hipdnn_data_sdk::utilities::TensorBase<int32_t>> shallowSeqLenQ;
        std::unique_ptr<hipdnn_data_sdk::utilities::TensorBase<int32_t>> shallowSeqLenKv;
        const auto& qLenAttr
            = _params.cuSeqLenQTensor.has_value() ? _params.cuSeqLenQTensor : _params.seqLenQTensor;
        const auto& kvLenAttr = _params.cuSeqLenKvTensor.has_value() ? _params.cuSeqLenKvTensor
                                                                     : _params.seqLenKvTensor;
        if(qLenAttr.has_value() && kvLenAttr.has_value())
        {
            shallowSeqLenQ = createShallowTensor<int32_t>(*qLenAttr, variantPack.at(qLenAttr->uid));
            shallowSeqLenKv
                = createShallowTensor<int32_t>(*kvLenAttr, variantPack.at(kvLenAttr->uid));
        }

        // Paged KV cache: gather each paged container into a dense [B, H, maxSeqKv, D] tensor
        // through its page table, then run the dense padded reference on it.
        std::optional<hipdnn_data_sdk::utilities::Tensor<float>> denseK;
        std::optional<hipdnn_data_sdk::utilities::Tensor<float>> denseV;
        if(_params.pageTableKTensor.has_value())
        {
            const auto table = createShallowTensor<int32_t>(
                *_params.pageTableKTensor, variantPack.at(_params.pageTableKTensor->uid));
            denseK.emplace(utilities::CpuFpReferenceSdpa::gatherPagedKv<float>(
                k.tensor(), *table, *shallowSeqLenKv, _params.pagedMaxSeqKv));
        }
        if(_params.pageTableVTensor.has_value())
        {
            const auto table = createShallowTensor<int32_t>(
                *_params.pageTableVTensor, variantPack.at(_params.pageTableVTensor->uid));
            denseV.emplace(utilities::CpuFpReferenceSdpa::gatherPagedKv<float>(
                v.tensor(), *table, *shallowSeqLenKv, _params.pagedMaxSeqKv));
        }
        const hipdnn_data_sdk::utilities::TensorBase<float>& kForRef
            = denseK.has_value()
                  ? static_cast<const hipdnn_data_sdk::utilities::TensorBase<float>&>(*denseK)
                  : static_cast<const hipdnn_data_sdk::utilities::TensorBase<float>&>(k.tensor());
        const hipdnn_data_sdk::utilities::TensorBase<float>& vForRef
            = denseV.has_value()
                  ? static_cast<const hipdnn_data_sdk::utilities::TensorBase<float>&>(*denseV)
                  : static_cast<const hipdnn_data_sdk::utilities::TensorBase<float>&>(v.tensor());

        // FLOAT or the Q dtype; the reference reads it as float.
        std::optional<FloatTensor> sink;
        if(_params.sinkTensor.has_value())
        {
            sink.emplace(
                FloatTensor::load(*_params.sinkTensor, variantPack.at(_params.sinkTensor->uid)));
        }

        std::unique_ptr<hipdnn_data_sdk::utilities::TensorBase<float>> shallowDropoutMask;
        std::optional<float> dropoutScale;
        if(_params.philoxDraw.has_value())
        {
            shallowDropoutMask = drawPhiloxKeepMask(
                _params.qTensor, _params.kTensor, *_params.philoxDraw, variantPack);
            dropoutScale = _params.philoxDropoutScale;
        }
        else if(_params.dropoutMaskTensor.has_value() && _params.philoxDropoutScale.has_value())
        {
            shallowDropoutMask = createShallowTensor<float>(
                *_params.dropoutMaskTensor, variantPack.at(_params.dropoutMaskTensor->uid));
            dropoutScale = _params.philoxDropoutScale;
        }
        else if(_params.dropoutMaskTensor.has_value() && _params.dropoutScaleTensor.has_value())
        {
            shallowDropoutMask = createShallowTensor<float>(
                *_params.dropoutMaskTensor, variantPack.at(_params.dropoutMaskTensor->uid));
            dropoutScale = resolveHostScalarOperand(
                *_params.dropoutScaleTensor, variantPack, "SDPA dropout scale");
        }

        const auto scalar = [&variantPack](const auto& attrs, const char* name) {
            return attrs.has_value()
                       ? std::optional<float>(resolveHostScalarOperand(*attrs, variantPack, name))
                       : std::nullopt;
        };
        std::unique_ptr<hipdnn_data_sdk::utilities::TensorBase<uint8_t>> shallowBlockMask;
        if(_params.blockMaskTensor.has_value())
        {
            shallowBlockMask = createShallowTensor<uint8_t>(
                *_params.blockMaskTensor, variantPack.at(_params.blockMaskTensor->uid));
        }
        const auto shallowAmaxS = bindStats(_params.amaxSTensor);
        const auto shallowAmaxO = bindStats(_params.amaxOTensor);

        // Runtime attention scale: resolve the folded scale operand (runtime tensor
        // or baked attn_scale_value) to a scalar; nullopt => 1.0, no scaling (cuDNN's default).
        std::optional<float> effectiveScale;
        if(_params.scaleTensor.has_value())
        {
            effectiveScale
                = readHostFloatOperand(_params.scaleTensor.value(), variantPack, "SDPA scale");
        }

        auto options
            = utilities::SdpaFwdOptions<float>{}
                  .setScale(effectiveScale)
                  .setMask(attnMask.has_value() ? &attnMask->tensor() : nullptr)
                  .setBand(_params.leftBound, _params.rightBound, _params.topLeftAlignment)
                  .setSeqLens(rawPointer(shallowSeqLenQ),
                              rawPointer(shallowSeqLenKv),
                              _params.cuSeqLenQTensor.has_value(),
                              _params.cuSeqLenKvTensor.has_value())
                  .setSink(sink.has_value() ? &sink->tensor() : nullptr)
                  .setDropout(rawPointer(shallowDropoutMask), dropoutScale)
                  .setAlibi(_params.alibi)
                  .setBlockMask(rawPointer(shallowBlockMask))
                  .setLse(rawPointer(shallowLseTensor))
                  .setRowStats(rawPointer(shallowMaxTensor), rawPointer(shallowSumExpTensor))
                  .setDescales(rawPointer(shallowDescaleQ),
                               rawPointer(shallowDescaleK),
                               rawPointer(shallowDescaleV))
                  .setSoftmaxScales(scalar(_params.scaleSTensor, "SDPA scale_s"),
                                    scalar(_params.descaleSTensor, "SDPA descale_s"))
                  .setOutputScale(scalar(_params.scaleOTensor, "SDPA scale_o"))
                  .setAmax(rawPointer(shallowAmaxS), rawPointer(shallowAmaxO));
        // cuDNN sdpa_fp8 stores P in Q's fp8 format. The reference reads Q as float, so the
        // format comes from the graph's Q type.
        if(_params.scaleSTensor.has_value() || _params.descaleSTensor.has_value())
        {
            options.pFormat = sdpaFp8Format(_params.qTensor.data_type);
        }

        utilities::CpuFpReferenceSdpa::forward<float, float, float, float, float, float>(
            q.tensor(), kForRef, vForRef, o.tensor(), options);

        o.store(_params.oTensor, variantPack.at(_params.oTensor.uid));
    }

private:
    SdpaFwdParams _params;
};

// Applicability is the shared data-type rule (reference_rules::acceptsSdpaFwd) plus the shared
// structural gate (isSupportedSdpaFwdNode), which GpuSdpaFwdPlanBuilder also uses.
class SdpaFwdPlanBuilder : public IGraphNodePlanBuilder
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
           || !utilities::reference_rules::sdpaFwdTensorsPresent(*nodeAttributes, tensorMap))
        {
            return false;
        }

        const auto types = utilities::reference_rules::sdpaFwdDataTypes(node, tensorMap);
        if(!utilities::reference_rules::acceptsSdpaFwd(types))
        {
            return false;
        }

        // fp8 inputs need the Q/K/V descales and allow the sdpa_fp8 scaling; other inputs allow
        // neither. The CPU gathers paged K/V before dequantizing, so a paged side may take a
        // per-batch descale.
        return isSupportedSdpaFwdNode(*nodeAttributes,
                                      tensorMap,
                                      types.mask,
                                      utilities::reference_rules::isFp8StorageType(types.q),
                                      /*requireScalarPagedDescale=*/false,
                                      /*philoxDrawn=*/true);
    }

    std::unique_ptr<IGraphNodePlanExecutor>
        buildNodePlan(const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph& graph,
                      const hipdnn_flatbuffers_sdk::data_objects::Node& node) const override
    {
        const auto* nodeAttributes = node.attributes_as_SdpaAttributes();
        if(nodeAttributes == nullptr)
        {
            throw std::runtime_error("Node attributes are not of type SdpaAttributes");
        }

        const auto& tensorMap = graph.getTensorMap();

        std::optional<float> attnScaleValue;
        if(nodeAttributes->attn_scale_value().has_value())
        {
            attnScaleValue = nodeAttributes->attn_scale_value();
        }

        const auto* attnMaskPtr = nodeAttributes->attn_mask_tensor_uid().has_value()
                                      ? tensorMap.at(nodeAttributes->attn_mask_tensor_uid().value())
                                      : nullptr;

        const auto* scalePtr = nodeAttributes->scale_tensor_uid().has_value()
                                   ? tensorMap.at(nodeAttributes->scale_tensor_uid().value())
                                   : nullptr;
        auto scale = foldSdpaScale(scalePtr, attnScaleValue);

        const auto* lsePtr = nodeAttributes->stats_tensor_uid().has_value()
                                 ? tensorMap.at(nodeAttributes->stats_tensor_uid().value())
                                 : nullptr;

        const auto* descaleQPtr = nodeAttributes->descale_q_tensor_uid().has_value()
                                      ? tensorMap.at(nodeAttributes->descale_q_tensor_uid().value())
                                      : nullptr;
        const auto* descaleKPtr = nodeAttributes->descale_k_tensor_uid().has_value()
                                      ? tensorMap.at(nodeAttributes->descale_k_tensor_uid().value())
                                      : nullptr;
        const auto* descaleVPtr = nodeAttributes->descale_v_tensor_uid().has_value()
                                      ? tensorMap.at(nodeAttributes->descale_v_tensor_uid().value())
                                      : nullptr;

        auto [leftBound, rightBound, isTopLeft]
            = extractDiagonalBandParams(*nodeAttributes, "SdpaFwdPlan");

        SdpaFwdParams params(*tensorMap.at(nodeAttributes->q_tensor_uid()),
                             *tensorMap.at(nodeAttributes->k_tensor_uid()),
                             *tensorMap.at(nodeAttributes->v_tensor_uid()),
                             *tensorMap.at(nodeAttributes->o_tensor_uid()),
                             std::move(scale),
                             leftBound,
                             rightBound,
                             isTopLeft,
                             attnMaskPtr,
                             lsePtr,
                             descaleQPtr,
                             descaleKPtr,
                             descaleVPtr,
                             nodeAttributes->seq_len_q_tensor_uid().has_value()
                                 ? tensorMap.at(nodeAttributes->seq_len_q_tensor_uid().value())
                                 : nullptr,
                             nodeAttributes->seq_len_kv_tensor_uid().has_value()
                                 ? tensorMap.at(nodeAttributes->seq_len_kv_tensor_uid().value())
                                 : nullptr,
                             nodeAttributes->page_table_k_tensor_uid().has_value()
                                 ? tensorMap.at(nodeAttributes->page_table_k_tensor_uid().value())
                                 : nullptr,
                             nodeAttributes->page_table_v_tensor_uid().has_value()
                                 ? tensorMap.at(nodeAttributes->page_table_v_tensor_uid().value())
                                 : nullptr,
                             sdpaPagedMaxSeqKv(*nodeAttributes, tensorMap),
                             nodeAttributes->sink_token_tensor_uid().has_value()
                                 ? tensorMap.at(nodeAttributes->sink_token_tensor_uid().value())
                                 : nullptr);
        params.alibi = nodeAttributes->alibi_mask();
        if(nodeAttributes->cu_seq_len_q_tensor_uid().has_value())
        {
            params.cuSeqLenQTensor = unpackTensorAttributes(
                *tensorMap.at(nodeAttributes->cu_seq_len_q_tensor_uid().value()));
        }
        if(nodeAttributes->cu_seq_len_kv_tensor_uid().has_value())
        {
            params.cuSeqLenKvTensor = unpackTensorAttributes(
                *tensorMap.at(nodeAttributes->cu_seq_len_kv_tensor_uid().value()));
        }
        for(auto [uid, bound] :
            {std::pair{nodeAttributes->scale_s_tensor_uid(), &params.scaleSTensor},
             std::pair{nodeAttributes->descale_s_tensor_uid(), &params.descaleSTensor},
             std::pair{nodeAttributes->scale_o_tensor_uid(), &params.scaleOTensor},
             std::pair{nodeAttributes->amax_s_tensor_uid(), &params.amaxSTensor},
             std::pair{nodeAttributes->amax_o_tensor_uid(), &params.amaxOTensor},
             std::pair{nodeAttributes->block_mask_tensor_uid(), &params.blockMaskTensor}})
        {
            if(uid.has_value())
            {
                *bound = unpackTensorAttributes(*tensorMap.at(uid.value()));
            }
        }
        if(nodeAttributes->max_tensor_uid().has_value())
        {
            params.maxTensor
                = unpackTensorAttributes(*tensorMap.at(nodeAttributes->max_tensor_uid().value()));
        }
        if(nodeAttributes->sum_exp_tensor_uid().has_value())
        {
            params.sumExpTensor = unpackTensorAttributes(
                *tensorMap.at(nodeAttributes->sum_exp_tensor_uid().value()));
        }
        if(nodeAttributes->dropout_mask_tensor_uid().has_value())
        {
            params.dropoutMaskTensor = unpackTensorAttributes(
                *tensorMap.at(nodeAttributes->dropout_mask_tensor_uid().value()));
            params.dropoutScaleTensor = unpackTensorAttributes(
                *tensorMap.at(nodeAttributes->dropout_scale_tensor_uid().value()));
        }
        else if(isSdpaPhiloxDropoutWithDump(*nodeAttributes, tensorMap))
        {
            // The engine's dumped keep mask is the reference's explicit mask.
            params.dropoutMaskTensor = unpackTensorAttributes(
                *tensorMap.at(nodeAttributes->rng_dump_tensor_uid().value()));
            params.philoxDropoutScale
                = 1.0F / (1.0F - nodeAttributes->dropout_probability().value());
        }
        else if(isSdpaPhiloxDropoutDrawn(*nodeAttributes, tensorMap))
        {
            const auto p = nodeAttributes->dropout_probability().value();
            params.philoxDraw = PhiloxDrawParams{
                unpackTensorAttributes(*tensorMap.at(nodeAttributes->seed_tensor_uid().value())),
                unpackTensorAttributes(*tensorMap.at(nodeAttributes->offset_tensor_uid().value())),
                p};
            params.philoxDropoutScale = 1.0F / (1.0F - p);
        }
        return std::make_unique<SdpaFwdPlan>(std::move(params));
    }
};

} // namespace hipdnn_test_sdk::detail
