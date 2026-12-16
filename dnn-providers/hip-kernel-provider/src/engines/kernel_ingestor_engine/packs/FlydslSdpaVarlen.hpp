// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

// Redundant with the CMake gate on purpose; see FlydslSdpaRdnaNative.cpp.
#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_PACK_FLYDSL_SDPA_CDNA)

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

#include <hipdnn_flatbuffers_sdk/data_objects/sdpa_attributes_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/tensor_attributes_generated.h>
#include <hipdnn_flatbuffers_sdk/utilities/FlatbufferUtils.hpp>
#include <hipdnn_plugin_sdk/ingestor/MatchContext.hpp>

#include "engines/kernel_ingestor_engine/packs/FlydslSdpaShared.hpp"

/**
 * @file FlydslSdpaVarlen.hpp
 * @brief Variable sequence lengths as every FlyDSL SDPA engine reads them from a graph: per-batch
 *        lengths under `padding_mask` (padding), and ragged Q/K/V/O (packed THD).
 *
 * One function, servableVarlen(), decides what of this a graph asks for and whether it is
 * served, and both families' graph matchers call it, so the varlen rules live in one place and
 * a varlen change does not touch the matchers' other checks.
 *
 * Served: padding, cuDNN's spelling of it -- `padding_mask` with both `seq_len_q` and `seq_len_kv`
 * -- over dense Q/K/V/O whose sequence extent is each batch's longest sequence. Which engines run
 * it is each kernel matcher's to say (FlydslSdpaVarlen's binding is in the bound tokens).
 * Declined: ragged (THD) operands, and either length or the switch alone.
 *
 * Packed (THD) sequences are servablePackedVarlen()'s, which a family whose kernels read them
 * calls instead for a graph with a ragged operand (hasRaggedOperand()).
 */
namespace hip_kernel_provider::kernel_ingestor_engine::flydsl_sdpa
{

/// The uid a varlen token holds when the graph has no such tensor.
inline constexpr int64_t NO_SEQ_LEN = -1;

/// What a graph's variable-length fields bind: the per-batch length tensors under padding, or
/// NO_SEQ_LEN for a dense graph.
struct SdpaVarlen
{
    int64_t seqLenQ = NO_SEQ_LEN;
    int64_t seqLenKv = NO_SEQ_LEN;
    bool queryCumulative = false;
    bool keyCumulative = false;
    /// Packed (THD) sequences: the 5 independent ragged-offset tables and their
    /// multipliers (>= 1), or NO_SEQ_LEN when dense (servablePackedVarlen).
    int64_t raggedOffsetQ = NO_SEQ_LEN;
    int64_t raggedOffsetK = NO_SEQ_LEN;
    int64_t raggedOffsetV = NO_SEQ_LEN;
    int64_t raggedOffsetO = NO_SEQ_LEN;
    int64_t raggedOffsetStats = NO_SEQ_LEN;
    int64_t mulQ = 1;
    int64_t mulK = 1;
    int64_t mulV = 1;
    int64_t mulO = 1;
    int64_t mulStats = 1;

    bool padded() const
    {
        return seqLenQ != NO_SEQ_LEN;
    }

    bool packed() const
    {
        return raggedOffsetQ != NO_SEQ_LEN;
    }
};

/// Bound-token names for SdpaVarlen under a family prefix (e.g. `"flydsl_sdpa_cdna."`).
struct SdpaVarlenTokens
{
    std::string seqLenQ;
    std::string seqLenKv;
    std::string raggedOffsetQ;
    std::string raggedOffsetKv;
    std::string raggedOffsetV;
    std::string raggedOffsetO;
    std::string raggedOffsetStats;
    std::string mulQ;
    std::string mulK;
    std::string mulV;
    std::string mulO;
    std::string mulStats;
    std::string queryCumulative;
    std::string keyCumulative;

    explicit SdpaVarlenTokens(std::string_view prefix)
        : seqLenQ(std::string(prefix) + "seq_len_q.uid")
        , seqLenKv(std::string(prefix) + "seq_len_kv.uid")
        , raggedOffsetQ(std::string(prefix) + "ragged_offset_q.uid")
        , raggedOffsetKv(std::string(prefix) + "ragged_offset_kv.uid")
        , raggedOffsetV(std::string(prefix) + "ragged_offset_v.uid")
        , raggedOffsetO(std::string(prefix) + "ragged_offset_o.uid")
        , raggedOffsetStats(std::string(prefix) + "ragged_offset_stats.uid")
        , mulQ(std::string(prefix) + "ragged_mul_q")
        , mulK(std::string(prefix) + "ragged_mul_k")
        , mulV(std::string(prefix) + "ragged_mul_v")
        , mulO(std::string(prefix) + "ragged_mul_o")
        , mulStats(std::string(prefix) + "ragged_mul_stats")
        , queryCumulative(std::string(prefix) + "query_cumulative")
        , keyCumulative(std::string(prefix) + "key_cumulative")
    {
    }
};

inline void
    bindVarlenTokens(BoundTokens& bound, const SdpaVarlenTokens& tokens, const SdpaVarlen& varlen)
{
    bound[tokens.seqLenQ] = varlen.seqLenQ;
    bound[tokens.seqLenKv] = varlen.seqLenKv;
    bound[tokens.raggedOffsetQ] = varlen.raggedOffsetQ;
    bound[tokens.raggedOffsetKv] = varlen.raggedOffsetK;
    bound[tokens.raggedOffsetV] = varlen.raggedOffsetV;
    bound[tokens.raggedOffsetO] = varlen.raggedOffsetO;
    bound[tokens.raggedOffsetStats] = varlen.raggedOffsetStats;
    bound[tokens.mulQ] = varlen.mulQ;
    bound[tokens.mulK] = varlen.mulK;
    bound[tokens.mulV] = varlen.mulV;
    bound[tokens.mulO] = varlen.mulO;
    bound[tokens.mulStats] = varlen.mulStats;
    bound[tokens.queryCumulative] = varlen.queryCumulative ? 1 : 0;
    bound[tokens.keyCumulative] = varlen.keyCumulative ? 1 : 0;
}

template <typename ReadInt>
inline SdpaVarlen readVarlenBinding(const SdpaVarlenTokens& tokens, ReadInt&& read)
{
    SdpaVarlen varlen;
    varlen.seqLenQ = read(tokens.seqLenQ);
    varlen.seqLenKv = read(tokens.seqLenKv);
    varlen.raggedOffsetQ = read(tokens.raggedOffsetQ);
    varlen.raggedOffsetK = read(tokens.raggedOffsetKv);
    varlen.raggedOffsetV = read(tokens.raggedOffsetV);
    varlen.raggedOffsetO = read(tokens.raggedOffsetO);
    varlen.raggedOffsetStats = read(tokens.raggedOffsetStats);
    varlen.mulQ = read(tokens.mulQ);
    varlen.mulK = read(tokens.mulK);
    varlen.mulV = read(tokens.mulV);
    varlen.mulO = read(tokens.mulO);
    varlen.mulStats = read(tokens.mulStats);
    varlen.queryCumulative = read(tokens.queryCumulative) != 0;
    varlen.keyCumulative = read(tokens.keyCumulative) != 0;
    return varlen;
}

/**
 * @brief Whether a packed graph's query lengths are its packed sequences' own: `seq_len_kv`
 *        without `seq_len_q` or `cu_seq_len_q` (PyTorch's `seqused_k`, SEM-028). The binding
 *        then names Q's ragged-offset table as the query lengths (@p seqLenQ == @p raggedOffsetQ).
 */
inline bool
    queryLengthsFromOffsets(int64_t seqLenQ, int64_t raggedOffsetQ, bool queryCumulative = false)
{
    return !queryCumulative && seqLenQ != NO_SEQ_LEN && seqLenQ == raggedOffsetQ;
}

/**
 * @brief The per-batch query lengths a padded launch reads, from the buffer bound to
 *        `seqLenQ`: the `seq_len_q` tensor itself, or, when the lengths are the packed
 *        sequences' own (queryLengthsFromOffsets()), Q's offset table one entry on.
 *
 * The RDNA prefill and CDNA generic kernels take the query counts from Q's table itself
 * under their query-from-table flag (RDNA modification 37, CDNA modification 47; the launch
 * sets it from queryLengthsFromOffsets()), `offset[b + 1] - offset[b]`, as the references
 * derive the query lengths from the offsets (RaggedSdpaDensify.hpp); this pointer is then
 * only a readable address. The aiw kernel reads Q's side as compact (its seqused_k bits).
 */
inline void* queryLengthsArgument(void* buffer,
                                  int64_t seqLenQ,
                                  int64_t raggedOffsetQ,
                                  bool queryCumulative = false)
{
    if(buffer == nullptr || !queryLengthsFromOffsets(seqLenQ, raggedOffsetQ, queryCumulative))
    {
        return buffer;
    }
    return static_cast<int32_t*>(buffer) + 1;
}

/**
 * @brief Whether @p uid names a per-batch length tensor the kernels can read: INT32 `[B, 1, 1, 1]`
 *        (cuDNN's form), one length per batch at consecutive int32s, a plain device tensor at a
 *        4-byte-aligned base.
 *
 * The kernels load batch b's length from `base[b]` as one int32, so INT64 lengths, a batch
 * stride other than 1, and a host (pass-by-value) array all decline. The values are the
 * caller's to keep in [0, S] (S the graph's sequence extent), as cuDNN leaves them; the kernels
 * do not check them.
 */
inline bool isServableSeqLenTensor(const MatchContext& context, int64_t uid, int64_t batch)
{
    const auto* tensor = findTensor(context, uid);
    if(tensor == nullptr || tensor->dims() == nullptr || tensor->strides() == nullptr
       || tensor->dims()->size() != SDPA_RANK || tensor->strides()->size() != SDPA_RANK
       || tensor->data_type() != data_objects::DataType::INT32 || tensor->virtual_()
       || hipdnn_flatbuffers_sdk::utilities::isPassByValueTensor(tensor)
       || tensor->ragged_offset_tensor_uid().has_value()
       || !declaresAlignment(*tensor, sizeof(int32_t)))
    {
        return false;
    }
    const auto* dims = tensor->dims();
    if(dims->Get(BATCH_AXIS) != batch || dims->Get(HEAD_AXIS) != 1 || dims->Get(SEQ_AXIS) != 1
       || dims->Get(HEAD_DIM_AXIS) != 1)
    {
        return false;
    }
    return batch == 1 || tensor->strides()->Get(BATCH_AXIS) == 1;
}

/// Whether @p tensor is ragged: its sequences packed end to end (THD) through an offset tensor.
inline bool isRaggedTensor(const data_objects::TensorAttributes& tensor)
{
    return tensor.ragged_offset_tensor_uid().has_value();
}

inline bool isServableRaggedOffsetTensor(const MatchContext& context, int64_t uid, int64_t batch);

/**
 * @brief The graph's variable-length fields, or nullopt for a graph that asks for a form the
 *        kernels do not serve.
 *
 * Padding is `padding_mask` with both length tensors, each isServableSeqLenTensor for the
 * graph's @p batch. Declined, each a wrong answer rather than an error if it were ignored:
 * - a ragged (THD) Q, K, V or O, whose packed sequences a dense kernel would read as one batch;
 * - a length tensor without `padding_mask`, or `padding_mask` without both: cuDNN applies the
 *   lengths only under the switch, and the switch needs both;
 * - a length tensor the kernels cannot read.
 *
 * A Q, K, V or O the graph does not name is left to the caller, which declines it.
 */
inline std::optional<SdpaVarlen> servableVarlen(const MatchContext& context,
                                                const data_objects::SdpaAttributes& attributes,
                                                int64_t batch)
{
    for(const int64_t uid : {attributes.q_tensor_uid(),
                             attributes.k_tensor_uid(),
                             attributes.v_tensor_uid(),
                             attributes.o_tensor_uid()})
    {
        const auto* tensor = findTensor(context, uid);
        if(tensor != nullptr && isRaggedTensor(*tensor))
        {
            return std::nullopt;
        }
    }
    const bool hasSeqLenQ = attributes.seq_len_q_tensor_uid().has_value();
    const bool hasSeqLenKv = attributes.seq_len_kv_tensor_uid().has_value();
    const bool hasCuSeqLenQ = attributes.cu_seq_len_q_tensor_uid().has_value();
    const bool hasCuSeqLenKv = attributes.cu_seq_len_kv_tensor_uid().has_value();
    if(!attributes.padding_mask())
    {
        if(hasSeqLenQ || hasSeqLenKv || hasCuSeqLenQ || hasCuSeqLenKv)
        {
            return std::nullopt;
        }
        return SdpaVarlen{};
    }
    if((hasSeqLenQ && hasCuSeqLenQ) || (hasSeqLenKv && hasCuSeqLenKv))
    {
        return std::nullopt;
    }
    const bool hasQ = hasSeqLenQ || hasCuSeqLenQ;
    const bool hasKv = hasSeqLenKv || hasCuSeqLenKv;
    if(!hasQ || !hasKv)
    {
        return std::nullopt;
    }
    const int64_t qUid
        = hasCuSeqLenQ ? *attributes.cu_seq_len_q_tensor_uid() : *attributes.seq_len_q_tensor_uid();
    const int64_t kvUid = hasCuSeqLenKv ? *attributes.cu_seq_len_kv_tensor_uid()
                                        : *attributes.seq_len_kv_tensor_uid();
    const bool qOk = hasCuSeqLenQ ? isServableRaggedOffsetTensor(context, qUid, batch)
                                  : isServableSeqLenTensor(context, qUid, batch);
    const bool kvOk = hasCuSeqLenKv ? isServableRaggedOffsetTensor(context, kvUid, batch)
                                    : isServableSeqLenTensor(context, kvUid, batch);
    if(!qOk || !kvOk)
    {
        return std::nullopt;
    }
    SdpaVarlen varlen;
    varlen.seqLenQ = qUid;
    varlen.seqLenKv = kvUid;
    varlen.queryCumulative = hasCuSeqLenQ;
    varlen.keyCumulative = hasCuSeqLenKv;
    return varlen;
}

/**
 * @brief servableVarlen(), read as hipDNN's references read a graph: both length tensors
 *        without `padding_mask` are padding too (the references' SEM-008, which keeps
 *        hipDNN's golden bundles valid; cuDNN would refuse such a graph).
 *
 * Each length must still be one the kernels read, no operand may be ragged, and one length
 * alone declines. The RDNA and CDNA engines both read dense operands' lengths this way.
 */
inline std::optional<SdpaVarlen> servableVarlenAsReferenceReads(
    const MatchContext& context, const data_objects::SdpaAttributes& attributes, int64_t batch)
{
    // Under padding_mask, servableVarlen's answer stands.
    if(attributes.cu_seq_len_q_tensor_uid().has_value()
       || attributes.cu_seq_len_kv_tensor_uid().has_value())
    {
        return servableVarlen(context, attributes, batch);
    }
    auto varlen = servableVarlen(context, attributes, batch);
    if(varlen.has_value() || attributes.padding_mask()
       || !attributes.seq_len_q_tensor_uid().has_value()
       || !attributes.seq_len_kv_tensor_uid().has_value())
    {
        return varlen;
    }
    for(const int64_t uid : {attributes.q_tensor_uid(),
                             attributes.k_tensor_uid(),
                             attributes.v_tensor_uid(),
                             attributes.o_tensor_uid()})
    {
        const auto* tensor = findTensor(context, uid);
        if(tensor != nullptr && isRaggedTensor(*tensor))
        {
            return std::nullopt;
        }
    }
    const int64_t seqLenQ = *attributes.seq_len_q_tensor_uid();
    const int64_t seqLenKv = *attributes.seq_len_kv_tensor_uid();
    if(!isServableSeqLenTensor(context, seqLenQ, batch)
       || !isServableSeqLenTensor(context, seqLenKv, batch))
    {
        return std::nullopt;
    }
    return SdpaVarlen{seqLenQ, seqLenKv};
}

/// Whether any of the graph's Q, K, V and O is ragged (packed through an offset table).
inline bool hasRaggedOperand(const MatchContext& context,
                             const data_objects::SdpaAttributes& attributes)
{
    for(const int64_t uid : {attributes.q_tensor_uid(),
                             attributes.k_tensor_uid(),
                             attributes.v_tensor_uid(),
                             attributes.o_tensor_uid()})
    {
        const auto* tensor = findTensor(context, uid);
        if(tensor != nullptr && isRaggedTensor(*tensor))
        {
            return true;
        }
    }
    return false;
}

/**
 * @brief Whether @p uid names a ragged-offset table the kernels can read: INT32
 *        `[B + 1, 1, 1, 1]` (RFC 0014's form), consecutive int32s, a plain device tensor at a
 *        4-byte-aligned base.
 *
 * The kernels load sequence b's first token from `base[b]` and, where its count comes from the
 * table, the count as `base[b + 1] - base[b]`, each one int32. The values are the caller's to
 * keep as hipDNN's ragged references require (RFC 0014): whole-token origins from 0; without
 * per-batch lengths a non-decreasing table with no sequence longer than the operand's
 * sequence extent; with them, origins in any order, gaps allowed, and `base[B]` unused for
 * the side whose lengths are given. The kernels do not check them.
 */
inline bool isServableRaggedOffsetTensor(const MatchContext& context, int64_t uid, int64_t batch)
{
    const auto* tensor = findTensor(context, uid);
    if(tensor == nullptr || tensor->dims() == nullptr || tensor->strides() == nullptr
       || tensor->dims()->size() != SDPA_RANK || tensor->strides()->size() != SDPA_RANK
       || tensor->data_type() != data_objects::DataType::INT32 || tensor->virtual_()
       || hipdnn_flatbuffers_sdk::utilities::isPassByValueTensor(tensor) || isRaggedTensor(*tensor)
       || !declaresAlignment(*tensor, sizeof(int32_t)))
    {
        return false;
    }
    const auto* dims = tensor->dims();
    return dims->Get(BATCH_AXIS) == batch + 1 && dims->Get(HEAD_AXIS) == 1
           && dims->Get(SEQ_AXIS) == 1 && dims->Get(HEAD_DIM_AXIS) == 1
           && tensor->strides()->Get(BATCH_AXIS) == 1;
}

/**
 * @brief Whether @p tensor, the LSE / stats, is packed through the table @p offsetUid in either
 *        token-major or head-major `(H, T)` layout.
 *
 * Its ragged offset is @p offsetUid, its sequence stride is positive, and its
 * `ragged_offset_multiplier` is `>= 1`. Unlike isPackedThrough, the sequence stride need not
 * cover one token's span: a head-major `(H, T)` packing has a sequence stride of 1 and a head
 * stride of at least the token count. Checks elementsDoNotOverlap() with batch ignored and
 * `packedSequenceStepsBatches = true`, so for `batch > 1` and `seq == 1`, `SEQ_AXIS` is still
 * checked as stepped across batches.
 */
inline bool isPackedStatsThrough(const data_objects::TensorAttributes& tensor, int64_t offsetUid)
{
    const auto* dims = tensor.dims();
    const auto* strides = tensor.strides();
    if(!tensor.ragged_offset_tensor_uid().has_value()
       || *tensor.ragged_offset_tensor_uid() != offsetUid || dims == nullptr || strides == nullptr
       || dims->size() != SDPA_RANK || strides->size() != SDPA_RANK)
    {
        return false;
    }
    const int64_t sequenceStride = strides->Get(SEQ_AXIS);
    return sequenceStride > 0 && tensor.ragged_offset_multiplier() >= 1
           && elementsDoNotOverlap(tensor,
                                   /*ignoreBatch=*/true,
                                   /*packedSequenceStepsBatches=*/tensor.ragged_offset_multiplier()
                                       == sequenceStride);
}

/**
 * @brief Whether @p tensor is packed through the table @p offsetUid.
 *
 * Its ragged offset is @p offsetUid; its `ragged_offset_multiplier` is `>= 1`, scaling table
 * entries into element offsets (when equal to sequence stride, offsets count tokens as in
 * AITER's and AOTriton's `cu_seqlens`). Both token-major `[T, H, D]` and head-major `[H, T, D]`
 * packings are accepted as long as consecutive tokens do not overlap (`sequenceStride >= headDim`)
 * and no two elements share an address (checked by isPackedStatsThrough() via
 * elementsDoNotOverlap() with batch ignored and `packedSequenceStepsBatches = true` when
 * `multiplier == sequenceStride`, so for `batch > 1` and `seq == 1`, `SEQ_AXIS` is still checked
 * as stepped across batches). Its batch stride is not read: a packed sequence starts at its offset.
 */
inline bool isPackedThrough(const data_objects::TensorAttributes& tensor, int64_t offsetUid)
{
    if(!isPackedStatsThrough(tensor, offsetUid))
    {
        return false;
    }
    const auto* dims = tensor.dims();
    const auto* strides = tensor.strides();
    const int64_t headDim = dims->Get(HEAD_DIM_AXIS);
    const int64_t sequenceStride = strides->Get(SEQ_AXIS);
    return headDim > 0 && dims->Get(HEAD_AXIS) > 0 && dims->Get(SEQ_AXIS) > 0
           && sequenceStride >= headDim;
}

/// Validates packed Q, K, V, O, and optional Stats operands and populates their ragged offset
/// tables and multipliers in SdpaVarlen; returns nullopt if any operand is not packed or valid.
inline std::optional<SdpaVarlen> servablePackedOperands(
    const MatchContext& context, const data_objects::SdpaAttributes& attributes, int64_t batch)
{
    const auto* q = findTensor(context, attributes.q_tensor_uid());
    const auto* k = findTensor(context, attributes.k_tensor_uid());
    const auto* v = findTensor(context, attributes.v_tensor_uid());
    const auto* o = findTensor(context, attributes.o_tensor_uid());
    if(q == nullptr || k == nullptr || v == nullptr || o == nullptr)
    {
        return std::nullopt;
    }
    const int64_t offsetQ = q->ragged_offset_tensor_uid().value_or(NO_SEQ_LEN);
    const int64_t offsetK = k->ragged_offset_tensor_uid().value_or(NO_SEQ_LEN);
    const int64_t offsetV = v->ragged_offset_tensor_uid().value_or(NO_SEQ_LEN);
    const int64_t offsetO = o->ragged_offset_tensor_uid().value_or(NO_SEQ_LEN);
    if(!isPackedThrough(*q, offsetQ) || !isPackedThrough(*k, offsetK)
       || !isPackedThrough(*v, offsetV) || !isPackedThrough(*o, offsetO)
       || !isServableRaggedOffsetTensor(context, offsetQ, batch)
       || !isServableRaggedOffsetTensor(context, offsetK, batch)
       || !isServableRaggedOffsetTensor(context, offsetV, batch)
       || !isServableRaggedOffsetTensor(context, offsetO, batch))
    {
        return std::nullopt;
    }
    int64_t offsetStats = NO_SEQ_LEN;
    int64_t mulStats = 1;
    if(attributes.stats_tensor_uid().has_value())
    {
        const auto* stats = findTensor(context, *attributes.stats_tensor_uid());
        if(stats == nullptr)
        {
            return std::nullopt;
        }
        offsetStats = stats->ragged_offset_tensor_uid().value_or(NO_SEQ_LEN);
        if(!isPackedStatsThrough(*stats, offsetStats)
           || !isServableRaggedOffsetTensor(context, offsetStats, batch))
        {
            return std::nullopt;
        }
        mulStats = stats->ragged_offset_multiplier();
    }
    SdpaVarlen varlen;
    varlen.raggedOffsetQ = offsetQ;
    varlen.raggedOffsetK = offsetK;
    varlen.raggedOffsetV = offsetV;
    varlen.raggedOffsetO = offsetO;
    varlen.raggedOffsetStats = offsetStats;
    varlen.mulQ = q->ragged_offset_multiplier();
    varlen.mulK = k->ragged_offset_multiplier();
    varlen.mulV = v->ragged_offset_multiplier();
    varlen.mulO = o->ragged_offset_multiplier();
    varlen.mulStats = mulStats;
    return varlen;
}

/**
 * @brief Packed (THD) sequences without per-batch or cumulative lengths, or nullopt for a
 *        packing the kernels do not read (packed operands with lengths use
 *        servablePackedVarlenWithLengths).
 */
inline std::optional<SdpaVarlen> servablePackedVarlen(
    const MatchContext& context, const data_objects::SdpaAttributes& attributes, int64_t batch)
{
    if(attributes.padding_mask() || attributes.seq_len_q_tensor_uid().has_value()
       || attributes.seq_len_kv_tensor_uid().has_value()
       || attributes.cu_seq_len_q_tensor_uid().has_value()
       || attributes.cu_seq_len_kv_tensor_uid().has_value())
    {
        return std::nullopt;
    }
    return servablePackedOperands(context, attributes, batch);
}

/**
 * @brief servablePackedVarlen(), plus packed operands with per-batch (`seq_len_*`) or
 *        cumulative (`cu_seq_len_*`) lengths, or `seq_len_kv` alone (`seqused_k`).
 */
inline std::optional<SdpaVarlen> servablePackedVarlenWithLengths(
    const MatchContext& context, const data_objects::SdpaAttributes& attributes, int64_t batch)
{
    const bool hasSeqLenQ = attributes.seq_len_q_tensor_uid().has_value();
    const bool hasSeqLenKv = attributes.seq_len_kv_tensor_uid().has_value();
    const bool hasCuSeqLenQ = attributes.cu_seq_len_q_tensor_uid().has_value();
    const bool hasCuSeqLenKv = attributes.cu_seq_len_kv_tensor_uid().has_value();
    if(!hasSeqLenQ && !hasSeqLenKv && !hasCuSeqLenQ && !hasCuSeqLenKv)
    {
        return servablePackedVarlen(context, attributes, batch);
    }
    if((hasSeqLenQ && hasCuSeqLenQ) || (hasSeqLenKv && hasCuSeqLenKv))
    {
        return std::nullopt;
    }
    if((hasCuSeqLenQ || hasCuSeqLenKv) && !attributes.padding_mask())
    {
        return std::nullopt;
    }
    const bool hasQ = hasSeqLenQ || hasCuSeqLenQ;
    const bool hasKv = hasSeqLenKv || hasCuSeqLenKv;
    if(!hasKv || ((hasCuSeqLenQ || hasCuSeqLenKv) && !hasQ))
    {
        return std::nullopt;
    }
    const int64_t kvUid = hasCuSeqLenKv ? *attributes.cu_seq_len_kv_tensor_uid()
                                        : *attributes.seq_len_kv_tensor_uid();
    const bool kvOk = hasCuSeqLenKv ? isServableRaggedOffsetTensor(context, kvUid, batch)
                                    : isServableSeqLenTensor(context, kvUid, batch);
    if(!kvOk)
    {
        return std::nullopt;
    }
    int64_t qUid = NO_SEQ_LEN;
    if(hasQ)
    {
        qUid = hasCuSeqLenQ ? *attributes.cu_seq_len_q_tensor_uid()
                            : *attributes.seq_len_q_tensor_uid();
        const bool qOk = hasCuSeqLenQ ? isServableRaggedOffsetTensor(context, qUid, batch)
                                      : isServableSeqLenTensor(context, qUid, batch);
        if(!qOk)
        {
            return std::nullopt;
        }
    }
    auto varlen = servablePackedOperands(context, attributes, batch);
    if(!varlen.has_value())
    {
        return std::nullopt;
    }
    varlen->seqLenQ = hasQ ? qUid : varlen->raggedOffsetQ;
    varlen->seqLenKv = kvUid;
    varlen->queryCumulative = hasCuSeqLenQ;
    varlen->keyCumulative = hasCuSeqLenKv;
    return varlen;
}

} // namespace hip_kernel_provider::kernel_ingestor_engine::flydsl_sdpa

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_PACK_FLYDSL_SDPA_CDNA
