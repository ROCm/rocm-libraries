// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

// Redundant with the CMake gate on purpose; see FlydslSdpaCdnaNative.cpp.
#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_FLYDSL)

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include <hip/hip_runtime_api.h>
#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/sdpa_attributes_generated.h>
#include <hipdnn_flatbuffers_sdk/data_objects/tensor_attributes_generated.h>
#include <hipdnn_flatbuffers_sdk/utilities/FlatbufferUtils.hpp>
#include <hipdnn_plugin_sdk/PluginDeviceBuffers.hpp>
#include <hipdnn_plugin_sdk/PluginException.hpp>
#include <hipdnn_plugin_sdk/PluginLogging.hpp>
#include <hipdnn_plugin_sdk/RuntimePassByValue.hpp>
#include <hipdnn_plugin_sdk/ingestor/IKernelDispatchHandler.hpp>
#include <hipdnn_plugin_sdk/ingestor/KernelDefinition.hpp>
#include <hipdnn_plugin_sdk/ingestor/MatchContext.hpp>
#include <hipdnn_plugin_sdk/ingestor/NativeRegistry.hpp>
#include <hipdnn_plugin_sdk/ingestor/SymbolScope.hpp>

#include "compilation/HiprtcKernelCompiler.hpp"
#include "compilation/IKernelCompiler.hpp"
#include "compilation/KernelCompileOptions.hpp"
#include "compilation/KpackKernelLoader.hpp"
#include "compilation/KpackModuleCache.hpp"
#include "core/Handle.hpp"
#include "engines/kernel_ingestor_engine/IngestorKernelCode.hpp"
#include "engines/kernel_ingestor_engine/packs/FlydslSdpaDropout.hpp"
#include "engines/kernel_ingestor_engine/packs/FlydslSdpaRngDump.hpp"
#include "engines/kernel_ingestor_engine/packs/FlydslSdpaShared.hpp"
#include "engines/kernel_ingestor_engine/packs/FlydslSdpaVarlen.hpp"
#include "engines/kernel_ingestor_engine/packs/SdpaGraphMatch.hpp"

/**
 * @file FlydslSdpaCdnaCommon.hpp
 * @brief What the three CDNA SDPA engines share: the graph matcher and its bindings, the
 *        kernel-scoped checks, the argument lists, and the dispatch, each for one family.
 *
 * FlyDSL's CDNA attention forwards, vendored under
 * `flydsl/kernels_src/kernels/attention_cdna/`, are three kernel families and so three
 * engines: the generic MFMA kernel's prefill objects (`hipkernel:flydsl_sdpa_cdna`,
 * FlydslSdpaCdnaNative.cpp), gfx950's dual-wave software-pipelined kernel
 * (`hipkernel:flydsl_sdpa_cdna_dualwave`, FlydslSdpaCdnaDualwaveNative.cpp), and the
 * generic kernel's split-KV decode objects, which pack a GQA group into each row tile and
 * merge the splits in a second kernel (`hipkernel:flydsl_sdpa_cdna_decode`,
 * FlydslSdpaCdnaDecodeNative.cpp). Which serves a graph several can is the heuristic's to
 * decide, not a rule here. All three serve the same graphs, so one graph matcher is
 * registered under each engine's symbol; each object's metadata carries only its family's
 * knobs, and `familyKnob` supplies the rest.
 *
 * Each object bakes its dtype, head_dim and whether a causal mask applies. Batch, both
 * sequence lengths, both head counts, every operand's (batch, sequence, head) strides, the
 * softmax scale, the mask's diagonal offset and whether to write the LSE are runtime
 * arguments (flydsl/COVERAGE.md section 7).
 *
 * Kernel arguments. FlyDSL lowers each tensor parameter to two kernel arguments: its
 * 8-byte global pointer, then a 40-byte by-value layout -- the four i32 extents of the
 * rank-4 tensor followed by the i64 strides of its three non-unit-stride dimensions, in
 * ascending order (FlyDSL's dynamic-layout contract, `_LayoutPlan` in
 * flydsl/compiler/jit_argument.py). The semantic names are in each object's manifest.json.
 */
namespace hip_kernel_provider::kernel_ingestor_engine::flydsl_sdpa_cdna
{

using namespace hipdnn_plugin_sdk::ingestor;
using namespace flydsl_sdpa;
namespace data_objects = hipdnn_flatbuffers_sdk::data_objects;

// Kernel metadata fields, declared by the KMD this pack's KDP points at.
inline constexpr std::string_view DTYPE_FIELD = "dtype";
inline constexpr std::string_view HEAD_DIM_FIELD = "head_dim";
/// V's and O's head dim: head_dim's, or narrower on the MLA objects (vendored-kernel
/// modification 13).
inline constexpr std::string_view HEAD_DIM_V_FIELD = "head_dim_v";
/// 1 for an object whose head_dim is a bucket: it serves any Q/K head dim up to it that is
/// a multiple of QK_MASK_ALIGN, read at runtime (modification 13).
inline constexpr std::string_view QK_MASK_FIELD = "qk_mask";
/// A masked K or V load bounds 8-element halves (vendored-kernel modification 17).
inline constexpr int64_t QK_MASK_ALIGN = 8;
/// 1 for a pair bucket (vendored-kernel modification 40): a qk_mask object whose V and O are
/// as wide as a runtime width of their own, any multiple of QK_MASK_ALIGN up to the bucket,
/// rather than Q/K's. It serves only graphs whose two widths differ.
inline constexpr std::string_view V_MASK_FIELD = "v_mask";
/// On a pair bucket the runtime head-dim argument carries Q/K's width in its low bits and V's
/// above them.
inline constexpr int V_MASK_WIDTH_SHIFT = 16;
inline constexpr std::string_view CAUSAL_FIELD = "causal";
inline constexpr std::string_view BLOCK_M_FIELD = "block_m";
inline constexpr std::string_view BLOCK_N_FIELD = "block_n";
/// 0 for an object that serves any key length; otherwise the multiple the key length must
/// be, because the object skips the KV tail mask.
inline constexpr std::string_view KV_ALIGN_FIELD = "kv_align";
/// 1 for an object that serves any diagonal offset; 0 for one built without the handling
/// an offset other than 0 needs, which only an offset-0 graph may run.
inline constexpr std::string_view ANY_DIAGONAL_FIELD = "any_diagonal";
/// 1 for an object built to add a bias to the scores, 0 for one built without.
inline constexpr std::string_view HAS_BIAS_FIELD = "has_bias";
/// When an object is preferred over its class's default: while the graph's
/// `prefer_feature` -- "rows" (batch x query heads x query length) or "seq_q" (the query
/// length) -- lies in [`prefer_min`, `prefer_max`), a `prefer_max` of 0 being unbounded.
/// "none" for an object with no preference, which ranks by its priority alone.
inline constexpr std::string_view PREFER_FEATURE_FIELD = "prefer_feature";
inline constexpr std::string_view PREFER_MIN_FIELD = "prefer_min";
inline constexpr std::string_view PREFER_MAX_FIELD = "prefer_max";
inline constexpr std::string_view PREFER_ROWS = "rows";
inline constexpr std::string_view PREFER_SEQ_Q = "seq_q";
/// Added to a preferred object's priority within its head-dim tier; bucket objects
/// (qk_mask != 0) carry a width-band penalty strictly larger than PREFERRED_BONUS so
/// preferred tiles never cross into a narrower or exact tier.
inline constexpr double PREFERRED_BONUS = 1000.0;

inline constexpr std::string_view Q_TOKEN = "flydsl_sdpa_cdna.q.uid";
inline constexpr std::string_view K_TOKEN = "flydsl_sdpa_cdna.k.uid";
inline constexpr std::string_view V_TOKEN = "flydsl_sdpa_cdna.v.uid";
inline constexpr std::string_view O_TOKEN = "flydsl_sdpa_cdna.o.uid";
/// 1 when the graph asks for causal masking, 0 for none.
inline constexpr std::string_view CAUSAL_TOKEN = "flydsl_sdpa_cdna.causal";
/// The causal diagonal: query row i sees keys j <= i + offset. Unused without a mask.
inline constexpr std::string_view DIAG_OFFSET_TOKEN = "flydsl_sdpa_cdna.diag_offset";
/// The sliding window's lower edge: query row i sees no key j < i + window_lo; NO_WINDOW
/// when the graph has none (or one no row of it reaches).
inline constexpr std::string_view WINDOW_TOKEN = "flydsl_sdpa_cdna.window_lo";
/// The uid of the softmax-statistics (LSE) output, or NO_STATS when the graph wants none.
inline constexpr std::string_view STATS_TOKEN = "flydsl_sdpa_cdna.stats.uid";
/// 1 when the LSE output is packed [B, H, Sq] (or there is none); 0 when it has strides of
/// its own, served by both the generic and dual-wave kernels.
inline constexpr std::string_view STATS_PACKED_TOKEN = "flydsl_sdpa_cdna.stats.packed";
/// 1 when V's strides differ from K's at an equal head dim. The generic kernel's
/// direct-to-LDS path reads V through K's descriptor, so only the objects built on its
/// masked path -- a Q/K mask or a narrower V -- read V through its own.
inline constexpr std::string_view V_OWN_STRIDES_TOKEN = "flydsl_sdpa_cdna.v.own_strides";
/// V's head count (SdpaProblem::numVHeads): K's, or one of its own. Hv != Hk forces V's own
/// strides (V_OWN_STRIDES_TOKEN 1, even where K's and V's strides compare equal, as at one
/// batch in BHSD), and only the generic objects whose builds read V that way take it.
inline constexpr std::string_view V_HEADS_TOKEN = "flydsl_sdpa_cdna.v.heads";
/// The uid of the additive bias (attn_mask), or NO_BIAS when the graph has none.
inline constexpr std::string_view BIAS_TOKEN = "flydsl_sdpa_cdna.bias.uid";
/// 1 when the vectorized bias objects read the graph's bias, 0 when only the strided ones
/// do (`bias_kstrided`, vendored-kernel modification 31) or there is none.
inline constexpr std::string_view BIAS_VECTORIZED_TOKEN = "flydsl_sdpa_cdna.bias.vectorized";
/// 1 when a graph without a bias needs scaled scores (runsOnAZeroBias: a zero, negative or
/// subnormal scale), which the objects without a bias do not keep: it runs on the bias
/// objects with a zero bias. BIAS_VECTORIZED_TOKEN then says whether the vectorized ones read
/// it (servableVectorZeroBias). Else 0.
inline constexpr std::string_view ZERO_BIAS_TOKEN = "flydsl_sdpa_cdna.bias.zero";
/// The attention sink's uid (FLOAT, or 16-bit in the query's dtype), or NO_SINK, its element
/// stride across query heads (vendored-kernel modification 19), and 1 when it is FLOAT, 0 when
/// it is 16-bit.
inline constexpr std::string_view SINK_TOKEN = "flydsl_sdpa_cdna.sink.uid";
inline constexpr std::string_view SINK_STRIDE_TOKEN = "flydsl_sdpa_cdna.sink.stride";
inline constexpr std::string_view SINK_FLOAT_TOKEN = "flydsl_sdpa_cdna.sink.float";
/// The generic kernel's sink_on argument (vendored-kernel modifications 36 and 41): no sink, a
/// sink in the query's dtype, or a FLOAT one. The kernel's fourth value, a 16-bit sink in the
/// dtype the query is not, is not used: that sink declines.
inline constexpr int32_t SINK_OFF = 0;
inline constexpr int32_t SINK_QUERY_DTYPE = 1;
inline constexpr int32_t SINK_FLOAT = 2;
/// 1 for an object built to add an attention sink's logit to its softmax (modification 19).
inline constexpr std::string_view HAS_SINK_FIELD = "has_sink";
/// 1 when the mask's diagonal is bottom-right aligned, which under padding moves with each
/// batch's own lengths (modification 32); 0 for top-left or no mask.
inline constexpr std::string_view DIAG_BOTTOM_RIGHT_TOKEN = "flydsl_sdpa_cdna.diag_bottom_right";
/// Bound-token names for SdpaVarlen (padding lengths, ragged offset tables, multipliers, and
/// cumulative flags; FlydslSdpaVarlen.hpp).
inline const SdpaVarlenTokens& cdnaVarlenTokens()
{
    static const SdpaVarlenTokens s_tokens{"flydsl_sdpa_cdna."};
    return s_tokens;
}

/// The generic kernel's `varlen_flags` bits (modification 32): per-batch lengths are passed,
/// and a padded query row is stored as O = 0, LSE = -inf (hipDNN's reference contract);
/// and the diagonal is bottom-right, so it moves with each batch's lengths. Modification 34:
/// the operands are packed (THD) through the row-offset tables, each sequence starting at its
/// own first token and as long as its token count. Modification 47: packed with per-batch
/// lengths, each sequence is its length's tokens from its first, wherever the table's next
/// entry lies; VARLEN_QUERY_FROM_TABLE takes the query counts from Q's table instead
/// (`seq_len_kv` alone, queryLengthsFromOffsets()).
inline constexpr int32_t VARLEN_PADDED = 1;
inline constexpr int32_t VARLEN_BOTTOM_RIGHT = 2;
inline constexpr int32_t VARLEN_PACKED = 4;
inline constexpr int32_t VARLEN_QUERY_FROM_TABLE = 8;
inline constexpr int32_t VARLEN_CU_SEQ_Q = 16;
inline constexpr int32_t VARLEN_CU_SEQ_KV = 32;
/// Dropout (vendored-kernel modification 33): the probability's f32 bits (0 for none), and
/// the uids of the Philox seed and offset tensors, or NO_DROPOUT_TENSOR.
inline constexpr std::string_view DROPOUT_P_TOKEN = "flydsl_sdpa_cdna.dropout_p";
inline constexpr std::string_view DROPOUT_SEED_TOKEN = "flydsl_sdpa_cdna.dropout_seed.uid";
inline constexpr std::string_view DROPOUT_OFFSET_TOKEN = "flydsl_sdpa_cdna.dropout_offset.uid";
/// The uid of the RNG dump the dropout mask writer fills, or NO_RNG_DUMP (FlydslSdpaRngDump.hpp).
inline constexpr std::string_view RNG_DUMP_TOKEN = "flydsl_sdpa_cdna.rng_dump.uid";
/// 1 for an object built to drop attention probabilities (modification 33), 0 for one built
/// without; the dual-wave and split decode families build none.
inline constexpr std::string_view HAS_DROPOUT_FIELD = "has_dropout";

/// Both kernels run two threads per query row of their tile: the dual-wave kernel a wave of
/// 64 per 32 rows (8 waves on its 256-row tile, 4 on head_dim 256's 128-row one, vendored-kernel
/// modification 43), the generic kernel two per row.
inline constexpr int64_t DUALWAVE_THREADS_PER_ROW = 2;
inline constexpr int64_t GENERIC_THREADS_PER_ROW = 2;
/// The dual-wave kernel's row tile: 128 or 256 rows for headDim <= 128, and 128 rows for
/// headDim == 192 or 256.
constexpr bool dualwaveBlockMValid(int64_t headDim, int64_t blockM)
{
    if(headDim == 192 || headDim == 256)
    {
        return blockM == 128;
    }
    return blockM == 256 || (headDim <= 128 && blockM == 128);
}

/// 1 for a generic object built to split the keys across workgroups (vendored-kernel
/// modification 14); it carries the merge kernel that combines the splits, by name.
inline constexpr std::string_view SPLIT_KV_FIELD = "split_kv";
inline constexpr std::string_view MERGE_SYMBOL_FIELD = "merge_symbol";
/// 1 for a generic object whose rows are a GQA group's query heads by position
/// (modification 15): one workgroup per (batch, row tile, KV head).
inline constexpr std::string_view PACK_GQA_FIELD = "pack_gqa";
/// How many workgroups split O's columns (modification 16): the grid's z.
inline constexpr std::string_view DV_SPLIT_FIELD = "dv_split";
/// The split count: enough workgroups to fill the device -- SPLIT_WORKGROUPS_PER_UNIT per
/// reported compute unit -- but no split shorter than SPLIT_MIN_TILES key tiles of
/// SPLIT_TILE keys, capped by candidateSplits(). Deterministic in the problem and the
/// device, so workspaceBytes and prepare agree.
inline constexpr int64_t SPLIT_WORKGROUPS_PER_UNIT = 2;
inline constexpr int64_t SPLIT_TILE = 64;
inline constexpr int64_t SPLIT_MIN_TILES = 4;
inline constexpr int64_t SPLIT_FALLBACK_COMPUTE_UNITS = 256;
/// Threads per merge workgroup, one (batch, head, query) row each.
inline constexpr int64_t MERGE_THREADS = 64;

/// The generic kernel's `window_lo` for "no window": below any row's reach (the kernels'
/// _NO_WINDOW, vendored-kernel modification 11).
inline constexpr int64_t NO_WINDOW = -(int64_t{1} << 30);

/// Where the softmax scale comes from; see ScaleSource.
inline constexpr std::string_view SCALE_SOURCE_TOKEN = "flydsl_sdpa_cdna.scale_source";
/// The scale's f32 bit pattern when it is a value (BoundTokens carry int64_t), else the uid
/// of the pass-by-value scale tensor.
inline constexpr std::string_view SCALE_TOKEN = "flydsl_sdpa_cdna.scale";

/// Where the kernel's `sm_scale` argument comes from.
enum class ScaleSource : int64_t
{
    /// attn_scale_value, or 1.0 when the graph gives none -- cuDNN's default, and the one
    /// hipDNN's references apply.
    VALUE = 0,
    /// A pass-by-value scalar tensor, resolved at execute.
    TENSOR = 1,
};

/// One kernel family per engine (`_instances.SDPA_CDNA_FAMILY_CONSTANTS`): the generic
/// kernel's prefill objects, gfx950's dual-wave kernel, and the generic kernel's split-KV
/// decode objects. An object's metadata carries only its own family's knobs; the ones that
/// told the families apart are this family's constants.
enum class CdnaFamily
{
    GENERIC,
    DUALWAVE,
    DECODE,
};

/// A knob of @p kernel, or its family's constant for a knob the family does not carry.
inline std::optional<int64_t>
    familyKnob(const KernelDefinition& kernel, std::string_view field, CdnaFamily family);

// ---------------------------------------------------------------------------
// Matching
// ---------------------------------------------------------------------------

/// The graph's shape, read from Q and K. Callers must have validated both operands.
struct SdpaProblem
{
    int64_t batch = 0;
    int64_t numHeads = 0;
    int64_t numKvHeads = 0;
    /// V's head count: K's, or one of its own (Hq % Hv == 0), which only the generic objects
    /// that read V through its own strides serve.
    int64_t numVHeads = 0;
    int64_t seqLenQ = 0;
    int64_t seqLenKv = 0;
    int64_t headDim = 0;
    /// V's and O's head dim; Q/K's, or narrower (multi-head latent attention).
    int64_t headDimV = 0;
    data_objects::DataType dataType = data_objects::DataType::UNSET;
};

inline SdpaProblem problemFor(const data_objects::TensorAttributes& q,
                              const data_objects::TensorAttributes& k,
                              const data_objects::TensorAttributes* v)
{
    SdpaProblem problem;
    problem.batch = q.dims()->Get(BATCH_AXIS);
    problem.numHeads = q.dims()->Get(HEAD_AXIS);
    problem.seqLenQ = q.dims()->Get(SEQ_AXIS);
    problem.seqLenKv = k.dims()->Get(SEQ_AXIS);
    problem.headDim = q.dims()->Get(HEAD_DIM_AXIS);
    problem.numKvHeads = k.dims()->Get(HEAD_AXIS);
    problem.numVHeads = problem.numKvHeads;
    problem.headDimV = problem.headDim;
    if(v != nullptr && v->dims() != nullptr && v->dims()->size() == SDPA_RANK)
    {
        problem.numVHeads = v->dims()->Get(HEAD_AXIS);
        problem.headDimV = v->dims()->Get(HEAD_DIM_AXIS);
    }
    problem.dataType = q.data_type();
    return problem;
}

/// One operand's (batch, sequence, head) strides, in elements; head_dim's is 1.
struct OperandStrides
{
    int64_t batch = 0;
    int64_t sequence = 0;
    int64_t head = 0;

    bool operator==(const OperandStrides& other) const
    {
        return batch == other.batch && sequence == other.sequence && head == other.head;
    }
};

/// The kernels move 16-byte vectors: eight bf16 / f16 elements.
inline constexpr int64_t VECTOR_ELEMENTS = 8;

/// The element types the CDNA objects are built for, by their metadata name: the 16-bit
/// ones every FlyDSL SDPA family takes, and exact f32 (vendored-kernel modification 35),
/// which only the generic CDNA kernel computes. The RDNA engines keep the shared
/// kernelDataTypeName, so they still decline f32 graphs.
inline std::optional<std::string> cdnaKernelDataTypeName(data_objects::DataType dataType)
{
    if(dataType == data_objects::DataType::FLOAT)
    {
        return std::string("f32");
    }
    return kernelDataTypeName(dataType);
}

/// Bytes per Q/K/V/O element: 4 for f32, BYTES_PER_ELEMENT for the 16-bit types.
inline int64_t cdnaElementBytes(data_objects::DataType dataType)
{
    return dataType == data_objects::DataType::FLOAT ? int64_t{4} : BYTES_PER_ELEMENT;
}

/**
 * @brief The strides of @p tensor as the kernels take them, or nullopt for a tensor they
 *        cannot read.
 *
 * Logical shape [B, H, S, D] with head_dim contiguous; the batch, sequence and head strides
 * are kernel arguments, so BSHD, BHSD and packed-QKV views are all served. Each stride on an
 * axis longer than 1 must be positive and keep every row 16-byte aligned. Each (batch, head)
 * slice is one buffer view of (S - 1) * stride_s + D elements, which must stay within 32-bit
 * addressing; rows past the sequence -- a query tile's padding rows -- read as zero and
 * store nowhere only because they fall outside it, which needs a sequence stride of at
 * least D. So a single-row sequence is given stride D rather than its stated one, which
 * is never stepped, and overlapping rows decline. A batch or head axis of extent 1 is never
 * stepped and gets stride 0.
 *
 * A ragged operand is packed (THD; modification 34): the generic kernel starts each sequence
 * at its first token, which it reads from the operand's row-offset table, so its batch stride
 * is not read and is given as 0, and its sequence stride steps tokens even where no sequence
 * is longer than one. Which packings the kernels read is servablePackedVarlen's to say (the
 * graph matcher asks it of every graph with a ragged operand).
 */
inline std::optional<OperandStrides> servableStrides(const data_objects::TensorAttributes& tensor,
                                                     int64_t batch,
                                                     int64_t heads,
                                                     int64_t sequence,
                                                     int64_t headDim)
{
    const bool packed = tensor.ragged_offset_tensor_uid().has_value();
    const auto* dims = tensor.dims();
    const auto* strides = tensor.strides();
    if(dims == nullptr || strides == nullptr || dims->size() != SDPA_RANK
       || strides->size() != SDPA_RANK)
    {
        return std::nullopt;
    }
    if(dims->Get(BATCH_AXIS) != batch || dims->Get(HEAD_AXIS) != heads
       || dims->Get(SEQ_AXIS) != sequence || dims->Get(HEAD_DIM_AXIS) != headDim
       || strides->Get(HEAD_DIM_AXIS) != 1)
    {
        return std::nullopt;
    }
    const auto stepped = [&](uint32_t axis, int64_t extent) -> std::optional<int64_t> {
        if(extent == 1 && (!packed || axis != SEQ_AXIS))
        {
            return axis == SEQ_AXIS ? headDim : 0;
        }
        const int64_t stride = strides->Get(axis);
        if(stride <= 0 || stride % VECTOR_ELEMENTS != 0 || stride > INT32_LIMIT)
        {
            return std::nullopt;
        }
        return stride;
    };
    const auto batchStride = packed ? std::optional<int64_t>(0) : stepped(BATCH_AXIS, batch);
    const auto sequenceStride = stepped(SEQ_AXIS, sequence);
    const auto headStride = stepped(HEAD_AXIS, heads);
    if(!batchStride.has_value() || !sequenceStride.has_value() || !headStride.has_value()
       || *sequenceStride < headDim)
    {
        return std::nullopt;
    }
    const auto spanRows = checkedProduct({sequence - 1, *sequenceStride});
    if(!spanRows.has_value()
       || (*spanRows + headDim) * cdnaElementBytes(tensor.data_type()) > INT32_LIMIT)
    {
        return std::nullopt;
    }
    if(tensor.virtual_() || hipdnn_flatbuffers_sdk::utilities::isPassByValueTensor(&tensor))
    {
        return std::nullopt;
    }
    return OperandStrides{*batchStride, *sequenceStride, *headStride};
}

/// The strides the kernels take: Q's, O's, K's and V's.
struct ViewStrides
{
    OperandStrides q;
    OperandStrides o;
    OperandStrides kv;
    OperandStrides v;
    /// The LSE output's (batch, head, query) strides; packed when there is none.
    OperandStrides lse;
};

/// The operands' strides, or nullopt when any is unservable. V's may differ from K's; which
/// objects read V through its own strides is kernel_match's question (V_OWN_STRIDES_TOKEN).
inline std::optional<ViewStrides> viewStridesFor(const data_objects::TensorAttributes& q,
                                                 const data_objects::TensorAttributes& k,
                                                 const data_objects::TensorAttributes& v,
                                                 const data_objects::TensorAttributes& o,
                                                 const SdpaProblem& problem)
{
    const auto qStrides
        = servableStrides(q, problem.batch, problem.numHeads, problem.seqLenQ, problem.headDim);
    const auto oStrides
        = servableStrides(o, problem.batch, problem.numHeads, problem.seqLenQ, problem.headDimV);
    const auto kStrides
        = servableStrides(k, problem.batch, problem.numKvHeads, problem.seqLenKv, problem.headDim);
    const auto vStrides
        = servableStrides(v, problem.batch, problem.numVHeads, problem.seqLenKv, problem.headDimV);
    if(!qStrides.has_value() || !oStrides.has_value() || !kStrides.has_value()
       || !vStrides.has_value())
    {
        return std::nullopt;
    }
    return ViewStrides{*qStrides,
                       *oStrides,
                       *kStrides,
                       *vStrides,
                       OperandStrides{problem.numHeads * problem.seqLenQ, 1, problem.seqLenQ}};
}

/// The bias's (batch, head, query, key) strides as the kernels take them, 0 broadcasting an
/// axis; whether it is f32; and whether the vectorized bias objects read it (`vectorized`),
/// or only the strided ones (`bias_kstrided`, vendored-kernel modification 31).
struct BiasStrides
{
    int64_t batch = 0;
    int64_t head = 0;
    int64_t query = 0;
    int64_t key = 1;
    bool f32 = false;
    bool vectorized = true;
};

/// 1 for a generic object that reads its bias one key at a time, at a runtime key stride
/// and element type (vendored-kernel modification 31); 0 for one that reads it as runs of 4
/// keys in the query's dtype.
inline constexpr std::string_view BIAS_KSTRIDED_FIELD = "bias_kstrided";

/**
 * @brief A bias the strided objects read but for the size test: its strides as they take
 *        them, and the bytes of one (batch, head) view (nullopt when they overflow int64).
 */
struct StridedBiasView
{
    BiasStrides strides;
    std::optional<int64_t> viewBytes;
};

/**
 * @brief The bias's strides as the strided bias objects read it, or nullopt for one no
 *        object can add, whatever its size.
 *
 * The strided objects (vendored-kernel modification 31) read each key on its own: in the
 * query's dtype or f32, right-aligned to [B, H, Sq, Skv] with any axis broadcast (extent 1,
 * absent or stride 0; the keys too), the tensor declaring 16-byte alignment. Its
 * (batch, head) slice is one buffer view of (Sq - 1) * stride_q + (Skv - 1) * stride_k + 1
 * elements.
 */
inline std::optional<StridedBiasView> stridedBiasView(const data_objects::TensorAttributes& bias,
                                                      const SdpaProblem& problem)
{
    const auto* dims = bias.dims();
    const auto* strides = bias.strides();
    const bool f32 = bias.data_type() == data_objects::DataType::FLOAT;
    if(dims == nullptr || strides == nullptr || dims->empty() || dims->size() > SDPA_RANK
       || strides->size() != dims->size() || (bias.data_type() != problem.dataType && !f32)
       || bias.virtual_() || hipdnn_flatbuffers_sdk::utilities::isPassByValueTensor(&bias)
       || bias.ragged_offset_tensor_uid().has_value())
    {
        return std::nullopt;
    }
    // 16-byte aligned, as every bias the RDNA kernels read; only rows, keys and pitches
    // past that alignment are read one key at a time.
    const int64_t elementBytes = f32 ? int64_t{4} : BYTES_PER_ELEMENT;
    if(!declaresAlignment(bias, VECTOR_ELEMENTS * BYTES_PER_ELEMENT))
    {
        return std::nullopt;
    }
    const auto rank = static_cast<int64_t>(dims->size());
    const std::array<int64_t, 4> full{
        problem.batch, problem.numHeads, problem.seqLenQ, problem.seqLenKv};
    std::array<int64_t, 4> stride{0, 0, 0, 0};
    for(int64_t axis = 0; axis < SDPA_RANK; ++axis)
    {
        const int64_t declared = axis - (SDPA_RANK - rank);
        const int64_t extent
            = declared < 0 ? 1 : dims->Get(static_cast<flatbuffers::uoffset_t>(declared));
        if(extent == 1)
        {
            continue; // broadcast, or an axis of one
        }
        const int64_t value = strides->Get(static_cast<flatbuffers::uoffset_t>(declared));
        if(extent != full[static_cast<size_t>(axis)] || value < 0 || value > INT32_LIMIT)
        {
            return std::nullopt;
        }
        stride[static_cast<size_t>(axis)] = value;
    }
    StridedBiasView view{BiasStrides{stride[0], stride[1], stride[2], stride[3], f32, false},
                         std::nullopt};
    const int64_t tileRows = std::min<int64_t>(problem.seqLenQ, 256);
    const auto lastRow = checkedProduct({tileRows - 1, stride[2]});
    const auto lastKey = checkedProduct({problem.seqLenKv - 1, stride[3]});
    if(lastRow.has_value() && lastKey.has_value())
    {
        view.viewBytes = (*lastRow + *lastKey + 1) * elementBytes;
    }
    return view;
}

/**
 * @brief The bias's strides as the strided bias objects read it, or nullopt for one no
 *        object can add: stridedBiasView()'s, its (batch, head) view's byte offsets within
 *        32 bits, as each stride is.
 */
inline std::optional<BiasStrides> servableStridedBias(const data_objects::TensorAttributes& bias,
                                                      const SdpaProblem& problem)
{
    const auto view = stridedBiasView(bias, problem);
    if(!view.has_value() || !view->viewBytes.has_value() || *view->viewBytes > INT32_LIMIT)
    {
        return std::nullopt;
    }
    return view->strides;
}

/**
 * @brief Whether the vectorized bias objects read @p bias.
 *
 * They -- the dual-wave kernel's and the generic kernel's bias objects but the strided
 * ones -- read it in the query's dtype, as PyTorch requires of a float attn_mask,
 * right-aligned to [B, H, Sq, Skv] with any of B, H and Sq broadcast; the key axis is read
 * contiguously and cannot be. Rows move as 16-byte vectors, so the tensor declares 16-byte
 * alignment, every stride is a multiple of 8 elements, and one (batch, head) slice is one
 * buffer view of (Sq - 1) * stride_q + Skv elements within 32-bit addressing. A row stride
 * below Skv would overlap rows; the kernels read keys in runs of 4, and a run straddling
 * the view's end could read as zero, so the key length is a multiple of 4. Under padding
 * the generic objects keep the last real row's view at this key length, not the batch's
 * (vendored-kernel modification 37): the bias is dense over it, so a batch's own key
 * length may be any.
 */
inline bool servableVectorBias(const data_objects::TensorAttributes& bias,
                               const SdpaProblem& problem)
{
    const int64_t elementBytes = cdnaElementBytes(problem.dataType);
    const auto* dims = bias.dims();
    const auto* strides = bias.strides();
    if(dims == nullptr || strides == nullptr || dims->empty() || dims->size() > SDPA_RANK
       || strides->size() != dims->size() || bias.data_type() != problem.dataType || bias.virtual_()
       || hipdnn_flatbuffers_sdk::utilities::isPassByValueTensor(&bias)
       || bias.ragged_offset_tensor_uid().has_value()
       || !declaresAlignment(bias, VECTOR_ELEMENTS * BYTES_PER_ELEMENT))
    {
        return false;
    }
    // Right-aligned: the last axis is the keys, then the queries, heads and batch.
    const auto rank = static_cast<int64_t>(dims->size());
    const std::array<int64_t, 4> full{
        problem.batch, problem.numHeads, problem.seqLenQ, problem.seqLenKv};
    std::array<int64_t, 4> stride{0, 0, 0, 0};
    for(int64_t axis = 0; axis < SDPA_RANK; ++axis)
    {
        const int64_t declared = axis - (SDPA_RANK - rank);
        const int64_t extent
            = declared < 0 ? 1 : dims->Get(static_cast<flatbuffers::uoffset_t>(declared));
        if(extent == 1 && full[static_cast<size_t>(axis)] != 1 && axis != 3)
        {
            continue; // broadcast
        }
        if(extent != full[static_cast<size_t>(axis)])
        {
            return false;
        }
        const int64_t value
            = extent == 1 ? 0 : strides->Get(static_cast<flatbuffers::uoffset_t>(declared));
        stride[static_cast<size_t>(axis)] = value;
    }
    if(problem.seqLenKv > 1 && stride[3] != 1)
    {
        return false;
    }
    const int64_t strideElements = (elementBytes == 4) ? int64_t{4} : VECTOR_ELEMENTS;
    for(size_t axis = 0; axis < 3; ++axis)
    {
        if(stride[axis] < 0 || stride[axis] % strideElements != 0 || stride[axis] > INT32_LIMIT)
        {
            return false;
        }
    }
    if(stride[2] != 0 && stride[2] < problem.seqLenKv)
    {
        return false;
    }
    if(problem.seqLenKv % 4 != 0)
    {
        return false;
    }
    const int64_t tileRows = std::min<int64_t>(problem.seqLenQ, 256);
    const auto span = checkedProduct({tileRows - 1, stride[2]});
    return span.has_value() && (*span + problem.seqLenKv) * elementBytes <= INT32_LIMIT;
}

/**
 * @brief The bias's strides, or nullopt for one no object can add; `vectorized` says
 *        whether the vectorized bias objects read it too (servableVectorBias()).
 *
 * Every bias graph runs on the strided objects (servableStridedBias()); one the vectorized
 * objects read runs on those as well, ranked above.
 */
inline std::optional<BiasStrides> servableBias(const data_objects::TensorAttributes& bias,
                                               const SdpaProblem& problem)
{
    auto strided = servableStridedBias(bias, problem);
    if(strided.has_value() && servableVectorBias(bias, problem))
    {
        // A key axis of one is stride 0 to the strided objects and unread past key 0 by
        // the vectorized ones; both read the same element.
        strided->vectorized = true;
    }
    return strided;
}

/**
 * @brief Why the bias graph is declined, for the decline log: the (batch, head) view's bytes
 *        against the 32-bit limit when that size test (servableStridedBias()) is what failed,
 *        else the bias as the graph declares it. @p bias is null when the graph names no
 *        such tensor.
 */
inline std::string describeBiasDecline(const data_objects::TensorAttributes* bias,
                                       int64_t biasUid,
                                       const SdpaProblem& problem)
{
    if(bias == nullptr)
    {
        return "bias tensor (uid " + std::to_string(biasUid) + ") is not in the graph";
    }
    const auto operand = sdpa_graph::describeOperand("bias", *bias);
    const auto view = stridedBiasView(*bias, problem);
    if(view.has_value() && (!view->viewBytes.has_value() || *view->viewBytes > INT32_LIMIT))
    {
        return operand + ": one query-tile view spans "
               + (view->viewBytes.has_value() ? std::to_string(*view->viewBytes) + " bytes"
                                              : std::string("more than 2^63 bytes"))
               + ", past the 32-bit limit of " + std::to_string(INT32_LIMIT) + " bytes";
    }
    if(bias->dims() != nullptr && bias->strides() != nullptr
       && bias->dims()->size() == bias->strides()->size() && !bias->dims()->empty()
       && bias->dims()->size() <= SDPA_RANK)
    {
        const auto rank = static_cast<int64_t>(bias->dims()->size());
        for(int64_t axis = 0; axis < 2; ++axis)
        {
            const int64_t declared = axis - (SDPA_RANK - rank);
            if(declared >= 0
               && bias->dims()->Get(static_cast<flatbuffers::uoffset_t>(declared)) > 1)
            {
                const int64_t stride
                    = bias->strides()->Get(static_cast<flatbuffers::uoffset_t>(declared));
                if(stride > INT32_LIMIT)
                {
                    return operand + ": batch or head stride " + std::to_string(stride)
                           + " exceeds the 32-bit limit of " + std::to_string(INT32_LIMIT);
                }
            }
        }
    }
    return operand + " is not one the kernels read (dtype, alignment, strides, or extents)";
}

/**
 * @brief Whether the vectorized bias objects read the zero bias (runsOnAZeroBias), as they
 *        would a [1, 1, 1, Skv] bias in the query's dtype (servableVectorBias): its keys in runs
 *        of 4, so a key length that is a multiple of 4, its one row within 32-bit offsets.
 *
 * Every bias object reads it at stride 0 on the batch, head and query axes; the strided ones
 * at key stride 0 too (zeroBiasStrides), the vectorized ones along its row of Skv zeros.
 */
inline bool servableVectorZeroBias(const SdpaProblem& problem)
{
    return problem.seqLenKv % 4 == 0
           && problem.seqLenKv * cdnaElementBytes(problem.dataType) <= INT32_LIMIT;
}

/// The zero bias's strides as the kernels take them: 0 on every axis, in the query's dtype,
/// read as f32 by an f32 graph's strided objects (@p f32).
constexpr BiasStrides zeroBiasStrides(bool vectorized, bool f32 = false)
{
    return BiasStrides{0, 0, 0, 0, f32, vectorized};
}

/// The (batch, head, query) strides of @p stats, an LSE output the kernels write: f32
/// [B, H, Sq, 1], each axis of more than one element at a positive stride, every element
/// within 32-bit offsets. nullopt for one they cannot. An axis of one element gets stride 0.
/// A ragged LSE is packed as Q is (modification 34; the graph matcher checks it goes through
/// Q's table): batch stride 0, and a sequence stride that steps tokens at any extent.
inline std::optional<OperandStrides> servableStatsStrides(
    const data_objects::TensorAttributes& stats, int64_t batch, int64_t heads, int64_t sequence)
{
    const bool packed = stats.ragged_offset_tensor_uid().has_value();
    const auto* dims = stats.dims();
    const auto* strides = stats.strides();
    if(dims == nullptr || strides == nullptr || dims->size() != SDPA_RANK
       || strides->size() != SDPA_RANK)
    {
        return std::nullopt;
    }
    if(dims->Get(BATCH_AXIS) != batch || dims->Get(HEAD_AXIS) != heads
       || dims->Get(SEQ_AXIS) != sequence || dims->Get(HEAD_DIM_AXIS) != 1)
    {
        return std::nullopt;
    }
    if(stats.data_type() != data_objects::DataType::FLOAT || stats.virtual_()
       || hipdnn_flatbuffers_sdk::utilities::isPassByValueTensor(&stats))
    {
        return std::nullopt;
    }
    // A stride on an axis of extent 1 is never used to address anything.
    const auto axisStride
        = [strides, packed](uint32_t axis, int64_t extent) -> std::optional<int64_t> {
        if(extent == 1 && (!packed || axis != SEQ_AXIS))
        {
            return 0;
        }
        const int64_t stride = strides->Get(axis);
        if(stride <= 0 || stride > INT32_LIMIT)
        {
            return std::nullopt;
        }
        return stride;
    };
    const auto batchStride = packed ? std::optional<int64_t>(0) : axisStride(BATCH_AXIS, batch);
    const auto headStride = axisStride(HEAD_AXIS, heads);
    const auto seqStride = axisStride(SEQ_AXIS, sequence);
    if(!batchStride.has_value() || !headStride.has_value() || !seqStride.has_value())
    {
        return std::nullopt;
    }
    // The merge kernel addresses the whole tensor with one 32-bit byte offset (element
    // offset times 4).
    int64_t last = 0;
    for(const auto& [extent, stride] : {std::pair{batch, *batchStride},
                                        std::pair{heads, *headStride},
                                        std::pair{sequence, *seqStride}})
    {
        const auto reach = checkedProduct({extent - 1, stride});
        if(!reach.has_value() || *reach >= INT32_LIMIT)
        {
            return std::nullopt;
        }
        last += *reach;
    }
    if(last >= INT32_LIMIT / static_cast<int64_t>(sizeof(float)))
    {
        return std::nullopt;
    }
    return OperandStrides{*batchStride, *seqStride, *headStride};
}

/// Whether @p lse is the packed [B, H, Sq] the dual-wave kernel writes.
inline bool isPackedStats(const OperandStrides& lse, int64_t batch, int64_t heads, int64_t sequence)
{
    return (sequence == 1 || lse.sequence == 1) && (heads == 1 || lse.head == sequence)
           && (batch == 1 || lse.batch == heads * sequence);
}

/// The mask the kernels apply: none, or j <= i + offset for query row i and key j, and
/// with a sliding window also j >= i + windowLo.
struct CdnaMask
{
    bool causal = false;
    int64_t offset = 0;
    int64_t windowLo = NO_WINDOW;
    /// Whether the diagonal is bottom-right aligned: under padding the kernels move it, and
    /// the window's edge with it, by each batch's (Skv_b - Skv) - (Sq_b - Sq)
    /// (vendored-kernel modification 32).
    bool bottomRight = false;
};

/**
 * @brief The graph's mask in the kernels' terms, or nullopt for one they cannot apply.
 *
 * In the kernels' terms (resolveMaskBounds; left is the graph's left_bound - 1) the
 * reference hides key j from query row i when
 * j > i + align + right, with align 0 top-left and Skv - Sq bottom-right; so causal and a
 * band to the right of the diagonal are both one offset, align + right. It hides j <
 * i + align - left too, a sliding window: the window's lower edge, align - left, is the
 * generic kernel's `window_lo` (vendored-kernel modification 11), and a window no row
 * reaches is none. A left bound with no right one is that window with a diagonal past every
 * key: the right side is stored as Skv - 1 below, so it runs on the causal objects (only they
 * mask at all), whose clamp shows each row every key to its right. An offset past Skv - Sq -- top-left with more queries than keys, or a band wider
 * than that -- lets the last rows' diagonals pass the keys: the generic kernel's prefill
 * objects clamp each row's diagonal to the last key (vendored-kernel modification 30), so
 * those rows see every key and the last KV tile's padding stays masked; the dual-wave objects
 * serve unpadded diagonals past the keys for `seqLenKv >= 256` (masking KV tail padding on
 * causal builds too), while the split decode objects decline any such offset
 * (`diagonalPassesTheKeys`). An offset past
 * Skv - 1 shows every row every key, as Skv - 1 does, so it is stored as Skv - 1 and
 * stays within int32.
 */
inline std::optional<CdnaMask>
    maskFor(const data_objects::SdpaAttributes& attributes, int64_t seqLenQ, int64_t seqLenKv)
{
    // The deprecated booleans resolved as the reference does (resolveMaskBounds); `left` is
    // the graph's left_bound minus one, the keys before the diagonal a row sees.
    const auto bounds = resolveMaskBounds(attributes);
    if(!bounds.has_value())
    {
        return std::nullopt;
    }
    const int64_t left = bounds->left;
    const int64_t right = bounds->right;
    const bool alignBottomRight = bounds->alignBottomRight;
    if(right == UNBOUNDED && left == UNBOUNDED)
    {
        return CdnaMask{};
    }
    const int64_t align = alignBottomRight ? seqLenKv - seqLenQ : 0;
    // Compared before adding, so a bound near INT64_MAX cannot overflow. No right bound (a left
    // bound alone) passes every key.
    const int64_t offset
        = right == UNBOUNDED || right > seqLenKv - 1 - align ? seqLenKv - 1 : align + right;
    CdnaMask mask{true, offset};
    mask.bottomRight = alignBottomRight;
    // The last query row, the one reaching furthest right, hides keys j < (Sq - 1) +
    // window_lo; at or below -(Sq - 1) the window hides nothing (left compared, not
    // subtracted, for the same reason).
    if(left != UNBOUNDED && left < align + seqLenQ - 1)
    {
        mask.windowLo = align - left;
    }
    // Every row sees every key: a diagonal at Skv - 1 or past it, with no window, hides
    // nothing, so it is bound as no mask and runs on every engine's non-causal objects.
    // The dual-wave and split decode objects would otherwise decline it, because its diagonal
    // passes the keys. Under padding or packing, each batch's diagonal stays at or past its
    // own last key, since Sq_b <= Sq and Skv_b <= Skv. Only diagonals that pass the keys are
    // rebound: at one query row a bottom-right diagonal sits at Skv - 1 exactly, inside the
    // keys, and keeps its causal objects.
    if(offset == seqLenKv - 1 && mask.windowLo == NO_WINDOW && seqLenQ > 1)
    {
        return CdnaMask{};
    }
    return mask;
}

/// Whether a causal diagonal at @p offset passes the last key for some query row: row
/// Sq - 1 sees keys up to Sq - 1 + offset.
inline bool diagonalPassesTheKeys(const SdpaProblem& problem, int64_t offset)
{
    return offset > problem.seqLenKv - problem.seqLenQ;
}

/**
 * @brief Graph-scoped applicability: is this a single SDPA-forward node one of this pack's
 *        pre-built CDNA kernels computes exactly?
 *
 * Refuses rather than approximates: every feature the kernels do not implement is
 * declined, so a graph asking for one falls through to an engine that can honour it.
 */
inline std::optional<BoundTokens> flydslSdpaCdnaGraphMatches(const MatchContext& context)
{
    const auto* attributesPtr = sdpaNode(context);
    if(attributesPtr == nullptr)
    {
        return std::nullopt;
    }
    const auto& attributes = *attributesPtr;
    if(!computesInFloat(context) || usesUnreadSchemaFields(context))
    {
        return std::nullopt;
    }

    const auto* q = findTensor(context, attributes.q_tensor_uid());
    const auto* k = findTensor(context, attributes.k_tensor_uid());
    const auto* v = findTensor(context, attributes.v_tensor_uid());
    const auto* o = findTensor(context, attributes.o_tensor_uid());
    if(q == nullptr || k == nullptr || v == nullptr || o == nullptr || q->dims() == nullptr
       || k->dims() == nullptr || q->dims()->size() != SDPA_RANK || k->dims()->size() != SDPA_RANK)
    {
        return std::nullopt;
    }
    // An output sharing a UID with an input, a ragged table or another output would be bound to
    // one buffer the kernels write and read at once.
    if(hasAliasedOutputUid(context, attributes))
    {
        return std::nullopt;
    }
    // Rows move as 16-byte vectors from each operand's base.
    const int64_t vectorBytes = VECTOR_ELEMENTS * BYTES_PER_ELEMENT;
    // O is written by many workgroups at once, so no two of its elements may share an
    // address; a ragged O's batches are placed by its offsets, so its batch stride is not read.
    if(!declaresAlignment(*q, vectorBytes) || !declaresAlignment(*k, vectorBytes)
       || !declaresAlignment(*v, vectorBytes) || !declaresAlignment(*o, vectorBytes)
       || !elementsDoNotOverlap(*o, isRaggedTensor(*o)))
    {
        return std::nullopt;
    }

    // V's head dim may differ from Q/K's either way: which pairs run is the objects' to say
    // (a baked V width, V following Q/K, or a pair bucket's own; modification 40).
    const auto problem = problemFor(*q, *k, v);
    if(problem.batch <= 0 || problem.numHeads <= 0 || problem.numKvHeads <= 0
       || problem.numVHeads <= 0 || problem.seqLenQ <= 0 || problem.seqLenKv <= 0
       || problem.headDim <= 0 || problem.headDimV <= 0)
    {
        return std::nullopt;
    }
    // One dtype throughout, and one the kernels are built for.
    if(!cdnaKernelDataTypeName(problem.dataType).has_value() || k->data_type() != problem.dataType
       || v->data_type() != problem.dataType || o->data_type() != problem.dataType)
    {
        return std::nullopt;
    }
    // V shaped as K but for its head dim and head count, O as Q with V's head dim; K's and V's
    // heads each a whole fraction of Q's (GQA by integer division, each its own group).
    if(problem.numHeads % problem.numKvHeads != 0 || problem.numHeads % problem.numVHeads != 0)
    {
        return std::nullopt;
    }
    const auto views = viewStridesFor(*q, *k, *v, *o, problem);
    if(!views.has_value())
    {
        return std::nullopt;
    }
    // V read through its own strides: they differ from K's, or V has heads of its own. With one
    // batch in BHSD (or any layout whose batch axis is never stepped), K's and V's strides can
    // compare equal although Hv != Hk; V must still take its own head index.
    const bool vOwnStrides
        = problem.headDimV == problem.headDim
          && (!(views->kv == views->v) || problem.numVHeads != problem.numKvHeads);
    if(problem.seqLenQ > INT32_LIMIT || problem.seqLenKv > INT32_LIMIT
       || problem.batch > INT32_LIMIT)
    {
        return std::nullopt;
    }

    const auto mask = maskFor(attributes, problem.seqLenQ, problem.seqLenKv);
    if(!mask.has_value())
    {
        return std::nullopt;
    }

    // Variable sequence lengths (padding, ragged Q/K/V/O) and dropout (the probability, seed,
    // offset, mask, scale and RNG dump): each feature's rules live in its own header, shared
    // with the RDNA engines. A probability of 0 is the undropped result every object computes.
    // A graph with a ragged operand is packed (THD), compact or with per-batch lengths, or
    // declines: servablePackedVarlenWithLengths(), the rules the RDNA engines read too. With
    // lengths, sequence b is its length's tokens from its table entry, wherever the table's next
    // entry lies (vendored-kernel modification 47): the kernel clamps the length to the launch's,
    // writes no token outside the sequence, and reads no key past its length.
    const auto varlen = hasRaggedOperand(context, attributes)
                            ? servablePackedVarlenWithLengths(context, attributes, problem.batch)
                            : servableVarlenAsReferenceReads(context, attributes, problem.batch);
    const auto dropout = servableDropout(context, attributes);
    if(!varlen.has_value() || !dropout.has_value())
    {
        return std::nullopt;
    }
    if(varlen->packed()
       && (varlen->mulQ > INT32_LIMIT || varlen->mulK > INT32_LIMIT || varlen->mulV > INT32_LIMIT
           || varlen->mulO > INT32_LIMIT || varlen->mulStats > INT32_LIMIT))
    {
        return std::nullopt;
    }
    // Packed sequences with a bias decline, as on the RDNA engines: the bias is laid out by
    // batch, which a packed launch does not index.
    if(varlen->packed() && attributes.attn_mask_tensor_uid().has_value())
    {
        const sdpa_graph::DeclinedBy declined{"flydsl_sdpa", "bias"};
        HIPDNN_PLUGIN_LOG_INFO(declined << "packed sequences do not support an additive bias ("
                                        << "attn_mask uid "
                                        << attributes.attn_mask_tensor_uid().value() << ")");
        return std::nullopt;
    }
    // A probability above 0 runs on the dropout objects, which add no sink, so that
    // combination declines until objects serve it. Their bias builds add a bias the vectorized
    // objects read; any other bias finds no dropout object at kernel match. Padded or packed,
    // they draw each sequence's mask at the graph's declared extents and at positions within
    // the sequence, as AOTriton's varlen does, so a padded or packed sequence's mask is the
    // dense one's (vendored-kernel modifications 32, 33, 34).
    if(dropout->active() && attributes.sink_token_tensor_uid().has_value())
    {
        return std::nullopt;
    }
    // The RNG dump: the keep mask a dropping launch applied, written by the mask writer at
    // every element, padded rows and keys past a batch's length included.
    const auto rngDump = servableRngDump(context,
                                         attributes,
                                         *dropout,
                                         problem.batch,
                                         problem.numHeads,
                                         problem.seqLenQ,
                                         problem.seqLenKv);
    if(!rngDump.has_value())
    {
        return std::nullopt;
    }
    // Every optional feature the kernels as built do not implement, declined explicitly.
    if(attributes.page_table_k_tensor_uid().has_value()
       || attributes.page_table_v_tensor_uid().has_value()
       || attributes.max_seq_len_kv().has_value() || attributes.block_mask_tensor_uid().has_value())
    {
        return std::nullopt;
    }
    if(attributes.descale_q_tensor_uid().has_value()
       || attributes.descale_k_tensor_uid().has_value()
       || attributes.descale_v_tensor_uid().has_value()
       || attributes.descale_s_tensor_uid().has_value()
       || attributes.scale_s_tensor_uid().has_value() || attributes.scale_o_tensor_uid().has_value()
       || attributes.amax_s_tensor_uid().has_value() || attributes.amax_o_tensor_uid().has_value())
    {
        return std::nullopt;
    }
    // Softmax statistics: the LSE output is served; the split max / sum-exp outputs are not
    // (the RNG dump is servableRngDump's). Asking for stats without naming a tensor to write
    // them to is a graph the kernels cannot satisfy.
    if(attributes.max_tensor_uid().has_value() || attributes.sum_exp_tensor_uid().has_value())
    {
        return std::nullopt;
    }
    int64_t biasUid = NO_BIAS;
    bool biasVectorized = false;
    if(attributes.attn_mask_tensor_uid().has_value())
    {
        const auto* bias = findTensor(context, attributes.attn_mask_tensor_uid().value());
        const auto biasStrides = bias == nullptr ? std::nullopt : servableBias(*bias, problem);
        if(!biasStrides.has_value())
        {
            const sdpa_graph::DeclinedBy declined{"flydsl_sdpa", "bias"};
            HIPDNN_PLUGIN_LOG_INFO(declined << describeBiasDecline(
                                       bias, attributes.attn_mask_tensor_uid().value(), problem));
            return std::nullopt;
        }
        biasUid = attributes.attn_mask_tensor_uid().value();
        // Under padding too: the vectorized objects' last real row reads the bias up to the
        // launch's key length (vendored-kernel modification 37), so a batch's key length
        // need not be a multiple of their 4-key runs.
        biasVectorized = biasStrides->vectorized;
    }
    int64_t statsUid = NO_STATS;
    bool statsPacked = true;
    if(attributes.stats_tensor_uid().has_value())
    {
        // An LSE tensor with generate_stats explicitly false would be written anyway: the
        // two disagree, so the graph declines rather than one being ignored.
        const auto* stats = findTensor(context, attributes.stats_tensor_uid().value());
        const auto lseStrides
            = stats == nullptr
                  ? std::nullopt
                  : servableStatsStrides(*stats, problem.batch, problem.numHeads, problem.seqLenQ);
        // Under packed operands the LSE uses its own RowOffLse table and multiplier (lse_off_mul),
        // one row per query token in token-major [T, H] or head-major (H, T) order; otherwise it
        // is dense.
        const bool lseLayoutServed
            = stats != nullptr
              && (varlen->packed() ? isPackedStatsThrough(*stats, varlen->raggedOffsetStats)
                                   : !stats->ragged_offset_tensor_uid().has_value());
        if(!lseStrides.has_value() || !lseLayoutServed || !declaresAlignment(*stats, sizeof(float))
           || !elementsDoNotOverlap(*stats, isRaggedTensor(*stats))
           || (attributes.generate_stats().has_value() && !attributes.generate_stats().value()))
        {
            return std::nullopt;
        }
        statsUid = attributes.stats_tensor_uid().value();
        statsPacked = isPackedStats(*lseStrides, problem.batch, problem.numHeads, problem.seqLenQ);
    }
    else if(attributes.generate_stats().has_value() && attributes.generate_stats().value())
    {
        return std::nullopt;
    }
    // ALiBi slopes (the padding mask is servableVarlen's).
    if(attributes.alibi_mask())
    {
        return std::nullopt;
    }
    // The MMA input type: unset, or the operands' own class. An f32 graph takes only FLOAT
    // (exact f32 products); HALF or BFLOAT16 on one would ask for a reduced-precision MMA
    // the f32 objects do not run (vendored-kernel modification 35).
    const auto mmaCoreMode = attributes.mma_core_mode();
    const bool f32 = problem.dataType == data_objects::DataType::FLOAT;
    if(f32 ? mmaCoreMode != data_objects::DataType::UNSET
                 && mmaCoreMode != data_objects::DataType::FLOAT
           : mmaCoreMode != data_objects::DataType::UNSET
                 && mmaCoreMode != data_objects::DataType::HALF
                 && mmaCoreMode != data_objects::DataType::BFLOAT16)
    {
        return std::nullopt;
    }
    // The f32 objects take a bias (the strided builds, which read an f32 one) and dropout,
    // each on the f32 buckets; no sink yet: it declines until objects serve it (COVERAGE.md
    // section 7.11).
    if(f32 && attributes.sink_token_tensor_uid().has_value())
    {
        return std::nullopt;
    }
    if(attributes.implementation() != data_objects::AttentionImplementation::AUTO)
    {
        return std::nullopt;
    }

    // The softmax scale: a value, a pass-by-value tensor, or the default.
    ScaleSource scaleSource = ScaleSource::VALUE;
    int64_t scaleToken = 0;
    if(attributes.scale_tensor_uid().has_value())
    {
        // Only a host scalar can become a kernel argument; a device-resident scale would
        // need a device read the kernels do not do. A value set as well would be ignored,
        // so the two together decline.
        if(attributes.attn_scale_value().has_value()
           || !isServableScaleTensor(context, attributes.scale_tensor_uid().value()))
        {
            return std::nullopt;
        }
        scaleSource = ScaleSource::TENSOR;
        scaleToken = attributes.scale_tensor_uid().value();
    }
    else
    {
        // An absent attn_scale_value is 1.0, cuDNN's default: its SDPA node multiplies by
        // attn_scale only when one is set. hipDNN's references read it the same way.
        const float scale = attributes.attn_scale_value().value_or(1.0F);
        if(!isServableScale(static_cast<double>(scale)))
        {
            return std::nullopt;
        }
        int32_t scaleBits = 0;
        static_assert(sizeof(scaleBits) == sizeof(scale), "float must be 32-bit to round-trip");
        std::memcpy(&scaleBits, &scale, sizeof(scale));
        scaleToken = static_cast<int64_t>(scaleBits);
    }
    // A scale that needs scaled scores, on a graph without a bias, runs on the bias objects
    // with a zero bias (runsOnAZeroBias). It declines where a graph's own bias does: packed
    // sequences. f32 runs it on the strided f32 bias builds (servableVectorZeroBias).
    const bool zeroBias = runsOnAZeroBias(context, attributes);
    if(zeroBias)
    {
        if(varlen->packed())
        {
            return std::nullopt;
        }
        biasVectorized = servableVectorZeroBias(problem);
    }

    // An attention sink: one logit per query head (SEM-022), FLOAT or 16-bit in the query's
    // dtype, as a rank-1 [Hq] or rank-4 [1, Hq, 1, 1] device tensor (vendored-kernel
    // modifications 19, 36 and 41).
    int64_t sinkUid = NO_SINK;
    int64_t sinkStride = 0;
    bool sinkFloat = false;
    if(attributes.sink_token_tensor_uid().has_value())
    {
        const auto sink = servableSink(
            context, *attributes.sink_token_tensor_uid(), problem.numHeads, problem.dataType);
        if(!sink.has_value())
        {
            return std::nullopt;
        }
        sinkUid = *attributes.sink_token_tensor_uid();
        sinkStride = sink->stride;
        sinkFloat = sink->floatSink;
    }

    BoundTokens bound;
    bound[std::string(Q_TOKEN)] = attributes.q_tensor_uid();
    bound[std::string(K_TOKEN)] = attributes.k_tensor_uid();
    bound[std::string(V_TOKEN)] = attributes.v_tensor_uid();
    bound[std::string(O_TOKEN)] = attributes.o_tensor_uid();
    bound[std::string(CAUSAL_TOKEN)] = mask->causal ? 1 : 0;
    bound[std::string(DIAG_OFFSET_TOKEN)] = mask->offset;
    bound[std::string(WINDOW_TOKEN)] = mask->windowLo;
    bound[std::string(STATS_TOKEN)] = statsUid;
    bound[std::string(STATS_PACKED_TOKEN)] = statsPacked ? 1 : 0;
    bound[std::string(V_OWN_STRIDES_TOKEN)] = vOwnStrides ? 1 : 0;
    bound[std::string(V_HEADS_TOKEN)] = problem.numVHeads;
    bound[std::string(BIAS_TOKEN)] = biasUid;
    bound[std::string(BIAS_VECTORIZED_TOKEN)] = biasVectorized ? 1 : 0;
    bound[std::string(ZERO_BIAS_TOKEN)] = zeroBias ? 1 : 0;
    bound[std::string(SINK_TOKEN)] = sinkUid;
    bound[std::string(SINK_STRIDE_TOKEN)] = sinkStride;
    bound[std::string(SINK_FLOAT_TOKEN)] = sinkFloat ? 1 : 0;
    bound[std::string(SCALE_SOURCE_TOKEN)] = static_cast<int64_t>(scaleSource);
    bound[std::string(SCALE_TOKEN)] = scaleToken;
    bound[std::string(DIAG_BOTTOM_RIGHT_TOKEN)] = mask->bottomRight ? 1 : 0;
    bindVarlenTokens(bound, cdnaVarlenTokens(), *varlen);
    int32_t probabilityBits = 0;
    static_assert(sizeof(probabilityBits) == sizeof(dropout->probability),
                  "float must be 32-bit to round-trip");
    std::memcpy(&probabilityBits, &dropout->probability, sizeof(probabilityBits));
    bound[std::string(DROPOUT_P_TOKEN)] = static_cast<int64_t>(probabilityBits);
    bound[std::string(DROPOUT_SEED_TOKEN)] = dropout->seed;
    bound[std::string(DROPOUT_OFFSET_TOKEN)] = dropout->offset;
    bound[std::string(RNG_DUMP_TOKEN)] = *rngDump;
    return bound;
}

/// The bindings a match established, re-read for dispatch.
struct FlydslSdpaCdnaBinding : SdpaVarlen
{
    int64_t q = 0;
    int64_t k = 0;
    int64_t v = 0;
    int64_t o = 0;
    int64_t causal = 0;
    int64_t diagOffset = 0;
    int64_t windowLo = NO_WINDOW;
    int64_t stats = NO_STATS;
    int64_t bias = NO_BIAS;
    /// Whether the graph runs on the zero bias (ZERO_BIAS_TOKEN).
    bool zeroBias = false;
    int64_t sink = NO_SINK;
    int64_t sinkStride = 0;
    /// Whether the sink is FLOAT; else it is 16-bit, in the query's dtype.
    bool sinkFloat = false;
    ScaleSource scaleSource = ScaleSource::VALUE;
    int64_t scale = 0;
    int64_t bottomRight = 0;
    float dropoutProbability = 0.0F;
    int64_t dropoutSeed = NO_DROPOUT_TENSOR;
    int64_t dropoutOffset = NO_DROPOUT_TENSOR;
    int64_t rngDump = NO_RNG_DUMP;

    /// The kernel's sink_on argument: the sink's dtype, or SINK_OFF for a graph without one.
    int32_t sinkOn() const
    {
        if(sink == NO_SINK)
        {
            return SINK_OFF;
        }
        return sinkFloat ? SINK_FLOAT : SINK_QUERY_DTYPE;
    }

    /// Whether any probability is dropped: a probability of 0 runs the plain objects.
    bool dropsOut() const
    {
        return dropoutProbability > 0.0F;
    }
};

inline FlydslSdpaCdnaBinding flydslSdpaCdnaBinding(const BoundTokens& bound)
{
    const auto read = [&bound](std::string_view token) {
        const auto value = tryGetBoundInt(bound, token);
        if(!value.has_value())
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
                "flydsl_sdpa_cdna dispatch is missing bound token '" + std::string(token)
                    + "', or it does not hold an integer");
        }
        return *value;
    };

    FlydslSdpaCdnaBinding binding;
    binding.q = read(Q_TOKEN);
    binding.k = read(K_TOKEN);
    binding.v = read(V_TOKEN);
    binding.o = read(O_TOKEN);
    binding.causal = read(CAUSAL_TOKEN);
    binding.diagOffset = read(DIAG_OFFSET_TOKEN);
    binding.windowLo = read(WINDOW_TOKEN);
    binding.stats = read(STATS_TOKEN);
    binding.bias = read(BIAS_TOKEN);
    binding.zeroBias = read(ZERO_BIAS_TOKEN) != 0;
    binding.sink = read(SINK_TOKEN);
    binding.sinkStride = read(SINK_STRIDE_TOKEN);
    binding.sinkFloat = read(SINK_FLOAT_TOKEN) != 0;
    binding.scaleSource = static_cast<ScaleSource>(read(SCALE_SOURCE_TOKEN));
    binding.scale = read(SCALE_TOKEN);
    binding.bottomRight = read(DIAG_BOTTOM_RIGHT_TOKEN);
    static_cast<SdpaVarlen&>(binding) = readVarlenBinding(cdnaVarlenTokens(), read);
    const auto probabilityBits = static_cast<int32_t>(read(DROPOUT_P_TOKEN));
    std::memcpy(&binding.dropoutProbability, &probabilityBits, sizeof(probabilityBits));
    binding.dropoutSeed = read(DROPOUT_SEED_TOKEN);
    binding.dropoutOffset = read(DROPOUT_OFFSET_TOKEN);
    binding.rngDump = read(RNG_DUMP_TOKEN);
    return binding;
}

inline std::optional<int64_t>
    familyKnob(const KernelDefinition& kernel, std::string_view field, CdnaFamily family)
{
    // Each family's constants, in the KMD's own field names.
    struct Constant
    {
        std::string_view field;
        int64_t value;
    };
    static constexpr std::array<Constant, 3> GENERIC_CONSTANTS{
        {{"any_diagonal", 1}, {"split_kv", 0}, {"pack_gqa", 0}}};
    static constexpr std::array<Constant, 7> DUALWAVE_CONSTANTS{{{"kv_align", 0},
                                                                 {"dv_split", 1},
                                                                 {"split_kv", 0},
                                                                 {"pack_gqa", 0},
                                                                 {"bias_kstrided", 0},
                                                                 {"has_dropout", 0},
                                                                 {"v_mask", 0}}};
    static constexpr std::array<Constant, 7> DECODE_CONSTANTS{{{"any_diagonal", 1},
                                                               {"kv_align", 0},
                                                               {"split_kv", 1},
                                                               {"pack_gqa", 1},
                                                               {"bias_kstrided", 0},
                                                               {"has_dropout", 0},
                                                               {"v_mask", 0}}};
    const auto lookup = [field](const auto& constants) -> std::optional<int64_t> {
        for(const auto& constant : constants)
        {
            if(constant.field == field)
            {
                return constant.value;
            }
        }
        return std::nullopt;
    };
    std::optional<int64_t> constant;
    switch(family)
    {
    case CdnaFamily::GENERIC:
        constant = lookup(GENERIC_CONSTANTS);
        break;
    case CdnaFamily::DUALWAVE:
        constant = lookup(DUALWAVE_CONSTANTS);
        break;
    case CdnaFamily::DECODE:
        constant = lookup(DECODE_CONSTANTS);
        break;
    default:
        break;
    }
    return constant.has_value() ? constant : integerMetadata(kernel, field);
}

/// A candidate's launch shape, or nullopt when its metadata describes none this pack
/// knows how to launch.
struct CdnaTile
{
    bool dualwave = false;
    int64_t blockM = 0;
    bool splitKv = false;
    bool packGqa = false;
    int64_t dvSplit = 1;
    /// O's columns per slice when dvSplit > 1: the object's V head dim over dvSplit.
    int64_t dvTile = 0;
    /// Explicit workgroup thread count when it differs from blockM * THREADS_PER_ROW (0 = default).
    int64_t blockThreads = 0;
    int64_t blockN = SPLIT_TILE;
    bool qkMask = false;
};

inline std::optional<CdnaTile> candidateTile(const KernelDefinition& kernel, CdnaFamily family)
{
    const auto blockM = integerMetadata(kernel, BLOCK_M_FIELD);
    if(!blockM.has_value() || *blockM <= 0)
    {
        return std::nullopt;
    }
    if(family == CdnaFamily::DUALWAVE)
    {
        // Its wave count follows the row tile, and the tile the head dim: an object whose
        // two disagree would launch the wrong workgroup.
        const auto headDim = integerMetadata(kernel, HEAD_DIM_FIELD);
        if(!headDim.has_value() || !dualwaveBlockMValid(*headDim, *blockM))
        {
            return std::nullopt;
        }
        return CdnaTile{true, *blockM};
    }
    const auto splitKv = familyKnob(kernel, SPLIT_KV_FIELD, family);
    const auto packGqa = familyKnob(kernel, PACK_GQA_FIELD, family);
    const auto dvSplit = familyKnob(kernel, DV_SPLIT_FIELD, family);
    if(!splitKv.has_value() || !packGqa.has_value() || !dvSplit.has_value() || *dvSplit < 1)
    {
        return std::nullopt;
    }
    int64_t dvTile = 0;
    if(*dvSplit > 1)
    {
        const auto headDimV = integerMetadata(kernel, HEAD_DIM_V_FIELD);
        if(!headDimV.has_value() || *headDimV <= 0 || *headDimV % *dvSplit != 0)
        {
            return std::nullopt;
        }
        dvTile = *headDimV / *dvSplit;
    }
    const auto blockN = integerMetadata(kernel, BLOCK_N_FIELD);
    if(blockN.has_value() && *blockN <= 0)
    {
        return std::nullopt;
    }
    const int64_t resolvedBlockN = blockN.value_or(SPLIT_TILE);
    const bool qkMask = integerMetadata(kernel, QK_MASK_FIELD).value_or(0) != 0;
    int64_t blockThreads = 0;
    if(*splitKv == 0 && *dvSplit == 1 && (*blockM == 32 || *blockM == 64) && *packGqa == 0
       && integerMetadata(kernel, HEAD_DIM_FIELD).value_or(0) == 512
       && integerMetadata(kernel, HEAD_DIM_V_FIELD).value_or(0) == 512 && resolvedBlockN == 32
       && !qkMask && integerMetadata(kernel, HAS_BIAS_FIELD).value_or(0) == 0
       && integerMetadata(kernel, HAS_SINK_FIELD).value_or(0) == 0
       && integerMetadata(kernel, HAS_DROPOUT_FIELD).value_or(0) == 0
       && stringMetadata(kernel, DTYPE_FIELD).value_or("") != "f32")
    {
        blockThreads = (*blockM / 16) * 64;
    }
    return CdnaTile{false,
                    *blockM,
                    *splitKv == 1,
                    *packGqa == 1,
                    *dvSplit,
                    dvTile,
                    blockThreads,
                    resolvedBlockN,
                    qkMask};
}

/// Work-items per workgroup: blockM rows, each served by a fixed thread count per kernel family
/// (or explicit tile.blockThreads for 16-row/wave D=512 dv_split=1).
inline int64_t candidateThreads(const CdnaTile& tile)
{
    if(tile.blockThreads > 0)
    {
        return tile.blockThreads;
    }
    return tile.blockM * (tile.dualwave ? DUALWAVE_THREADS_PER_ROW : GENERIC_THREADS_PER_ROW);
}

/// The launch grid, or nullopt past the launch limits (workgroups past int32 on any axis, or
/// x-axis work-items past 32 bits): the dual-wave kernel one workgroup per (query
/// head, query block, batch); the generic one per (batch, query tile, query head),
/// flattened onto x.
inline std::optional<std::array<int64_t, 3>> candidateGrid(const SdpaProblem& problem,
                                                           const CdnaTile& tile)
{
    const auto queryBlocks = (problem.seqLenQ + tile.blockM - 1) / tile.blockM;
    if(tile.dualwave)
    {
        if(queryBlocks > INT32_LIMIT || problem.numHeads > INT32_LIMIT
           || !launchAxisFits(problem.numHeads, candidateThreads(tile)))
        {
            return std::nullopt;
        }
        return std::array<int64_t, 3>{problem.numHeads, queryBlocks, problem.batch};
    }
    // A packed object: (batch, row tile, KV head), the group's rows packed.
    const auto rows = tile.packGqa
                          ? checkedProduct({problem.numHeads / problem.numKvHeads, problem.seqLenQ})
                          : std::optional<int64_t>(problem.seqLenQ);
    if(!rows.has_value())
    {
        return std::nullopt;
    }
    const auto gridX
        = tile.packGqa
              ? checkedProduct(
                    {problem.batch, (*rows + tile.blockM - 1) / tile.blockM, problem.numKvHeads})
              : checkedProduct({problem.batch, queryBlocks, problem.numHeads});
    if(!gridX.has_value() || *gridX > INT32_LIMIT
       || !launchAxisFits(*gridX, candidateThreads(tile)))
    {
        return std::nullopt;
    }
    // O's column slices (vendored-kernel modification 16): only those that hold some of the
    // graph's V columns. A bucket whose V follows a narrower runtime width leaves the last
    // ones empty (modification 39); an object with a baked V width launches all of them.
    const auto slices
        = tile.dvSplit > 1 && tile.dvTile > 0
              ? std::min(tile.dvSplit, (problem.headDimV + tile.dvTile - 1) / tile.dvTile)
              : tile.dvSplit;
    return std::array<int64_t, 3>{*gridX, 1, slices};
}

/// The split workspace: a normalized f32 partial O per (batch, query head, query
/// position, split), then each partial's LSE; nothing when one split writes O directly.
inline std::optional<size_t> splitWorkspaceBytes(const SdpaProblem& problem, int64_t splits)
{
    if(splits <= 1)
    {
        return size_t{0};
    }
    const auto elements = checkedProduct(
        {problem.batch, problem.numHeads, problem.seqLenQ, splits, problem.headDimV + 1});
    if(!elements.has_value() || *elements * 4 > INT32_LIMIT)
    {
        return std::nullopt;
    }
    return static_cast<size_t>(*elements) * sizeof(float);
}

/// How many ways a split object divides the keys; 1 for any other object.
inline int64_t candidateSplits(const SdpaProblem& problem,
                               const CdnaTile& tile,
                               int computeUnits,
                               int64_t causal = 0,
                               int64_t diagOffset = 0,
                               int64_t windowLo = NO_WINDOW)
{
    const auto grid = candidateGrid(problem, tile);
    if(!tile.splitKv || !grid.has_value())
    {
        return 1;
    }
    int64_t effectiveKvLen = problem.seqLenKv;
    if(causal != 0 && windowLo != NO_WINDOW)
    {
        const int64_t maxKey = (problem.seqLenQ - 1 + diagOffset) - windowLo + 1;
        effectiveKvLen
            = std::clamp(std::min(problem.seqLenKv, maxKey), int64_t{1}, problem.seqLenKv);
    }
    const int64_t effectiveSplitTile
        = (causal != 0 && problem.headDim == 128 && problem.headDimV == 128 && !tile.qkMask
           && tile.dvSplit == 1)
              ? 128
              : tile.blockN;
    const int64_t minKvForSplit
        = (problem.seqLenQ == 1 && windowLo == NO_WINDOW) ? effectiveSplitTile : 128;
    if(effectiveKvLen <= minKvForSplit)
    {
        return 1;
    }
    const int64_t cu = computeUnits > 0 ? computeUnits : SPLIT_FALLBACK_COMPUTE_UNITS;
    const int64_t totalGrid = std::max<int64_t>(1, (*grid)[0]) * std::max<int64_t>(1, (*grid)[2]);
    const int64_t noSplitGridLimit
        = (problem.seqLenQ == 1 && effectiveKvLen >= 512) ? (4 * cu) : (2 * cu);
    if(totalGrid >= noSplitGridLimit)
    {
        return 1;
    }
    int64_t wgPerCu = 4;
    if(problem.seqLenQ == 1 && totalGrid <= cu)
    {
        wgPerCu = 6;
    }
    else if(effectiveKvLen < 512)
    {
        wgPerCu = SPLIT_WORKGROUPS_PER_UNIT;
    }
    const int64_t units = cu * wgPerCu;
    const int64_t byDevice = std::max<int64_t>(1, units / totalGrid);
    const int64_t tiles = (effectiveKvLen + effectiveSplitTile - 1) / effectiveSplitTile;
    int64_t minTiles = SPLIT_MIN_TILES;
    if(problem.seqLenQ == 1 && totalGrid <= cu)
    {
        minTiles = 1;
    }
    else if(problem.seqLenQ == 1 && effectiveKvLen < 512)
    {
        minTiles = 2;
    }
    const int64_t byWork = std::max<int64_t>(1, tiles / minTiles);
    const int64_t splitCap = (problem.seqLenQ == 1) ? 64 : 16;
    int64_t splits = std::min({byDevice, byWork, splitCap});
    if(problem.seqLenQ == 1 && effectiveKvLen >= 2048 && totalGrid < 4 * cu)
    {
        splits = std::min({std::max<int64_t>(splits, 2), byWork, splitCap});
    }
    if(problem.seqLenQ > 1)
    {
        constexpr size_t MAX_CHUNKED_WORKSPACE_BYTES = size_t{32} * 1024 * 1024;
        while(splits > 1)
        {
            const auto ws = splitWorkspaceBytes(problem, splits);
            if(ws.has_value() && *ws <= MAX_CHUNKED_WORKSPACE_BYTES)
            {
                break;
            }
            --splits;
        }
    }
    return splits;
}

/// The bytes from @p tensor's first element to one past its last, through @p strides, or
/// nullopt past int64: what one 32-bit buffer view or offset over the whole tensor must
/// reach.
inline std::optional<int64_t> wholeTensorBytes(const OperandStrides& strides,
                                               int64_t batch,
                                               int64_t heads,
                                               int64_t sequence,
                                               int64_t width,
                                               int64_t elementBytes)
{
    int64_t last = width;
    for(const auto& [extent, stride] : {std::pair{batch, strides.batch},
                                        std::pair{heads, strides.head},
                                        std::pair{sequence, strides.sequence}})
    {
        const auto reach = checkedProduct({extent - 1, stride});
        if(!reach.has_value() || *reach > INT32_LIMIT)
        {
            return std::nullopt;
        }
        last += *reach;
    }
    return checkedProduct({last, elementBytes});
}

/// Whether a candidate's addressing reaches every element of Q and O within 32 bits: a
/// row-tiled object's padding rows up to its last tile's end, the merge kernel's store of O
/// at one offset over the whole tensor, and a packed object's view of a KV head's group of
/// Q (and O) heads as one buffer.
inline bool reachesWithin32Bits(const MatchContext& context,
                                const data_objects::SdpaAttributes& attributes,
                                const SdpaProblem& problem,
                                const CdnaTile& tile)
{
    const auto* q = findTensor(context, attributes.q_tensor_uid());
    const auto* o = findTensor(context, attributes.o_tensor_uid());
    if(q == nullptr || o == nullptr)
    {
        return false;
    }
    const auto qStrides
        = servableStrides(*q, problem.batch, problem.numHeads, problem.seqLenQ, problem.headDim);
    const auto oStrides
        = servableStrides(*o, problem.batch, problem.numHeads, problem.seqLenQ, problem.headDimV);
    if(!qStrides.has_value() || !oStrides.has_value())
    {
        return false;
    }
    const auto fits
        = [](std::optional<int64_t> bytes) { return bytes.has_value() && *bytes <= INT32_LIMIT; };
    if(!tile.packGqa)
    {
        // A query tile's padding rows, up to the last tile's end, are addressed at row *
        // sequence stride like the real ones, with 32-bit byte offsets: past 32 bits a padding
        // row's offset wraps back into the slice and its store lands on a real row. So the
        // reach of every row the tiles cover must fit, not only the sequence's.
        const auto paddedRows
            = checkedProduct({(problem.seqLenQ + tile.blockM - 1) / tile.blockM, tile.blockM});
        if(!paddedRows.has_value())
        {
            return false;
        }
        const auto rowsReach = [&](const OperandStrides& strides, int64_t width) {
            const auto span = checkedProduct({*paddedRows - 1, strides.sequence});
            return span.has_value() && *span <= INT32_LIMIT - width
                   && fits(checkedProduct({*span + width, cdnaElementBytes(problem.dataType)}));
        };
        if(!rowsReach(*qStrides, problem.headDim) || !rowsReach(*oStrides, problem.headDimV))
        {
            return false;
        }
    }
    if(tile.splitKv
       && !fits(wholeTensorBytes(*oStrides,
                                 problem.batch,
                                 problem.numHeads,
                                 problem.seqLenQ,
                                 problem.headDimV,
                                 cdnaElementBytes(problem.dataType))))
    {
        return false;
    }
    if(tile.packGqa)
    {
        // One KV head's group: its query heads and every query row.
        const int64_t group = problem.numHeads / problem.numKvHeads;
        const auto elementBytes = cdnaElementBytes(problem.dataType);
        if(!fits(wholeTensorBytes(
               *qStrides, 1, group, problem.seqLenQ, problem.headDim, elementBytes))
           || !fits(wholeTensorBytes(
               *oStrides, 1, group, problem.seqLenQ, problem.headDimV, elementBytes)))
        {
            return false;
        }
    }
    return true;
}

/**
 * @brief Kernel-scoped applicability: do THIS candidate's baked fields fit the graph?
 *
 * dtype, head_dim and the causal flag are baked, so each must equal the graph's; the key length must be a multiple of the candidate's `kv_align`, since an
 * object built without the KV tail mask reads past the end of a ragged last tile; and the
 * candidate must declare a launch shape this pack knows.
 */
inline bool familyKernelMatches(const MatchContext& context,
                                const BoundTokens& bound,
                                const KernelDefinition& kernel,
                                CdnaFamily family)
{
    const auto* attributes = sdpaNode(context);
    if(attributes == nullptr)
    {
        return false;
    }
    const auto* q = findTensor(context, attributes->q_tensor_uid());
    const auto* k = findTensor(context, attributes->k_tensor_uid());
    if(q == nullptr || k == nullptr)
    {
        return false;
    }
    const auto problem = problemFor(*q, *k, findTensor(context, attributes->v_tensor_uid()));
    const auto tile = candidateTile(kernel, family);
    if(!tile.has_value() || !candidateGrid(problem, *tile).has_value())
    {
        return false;
    }
    // A split object carries its merge kernel by name, and its partials must fit the
    // workspace's 32-bit addressing.
    const auto diagOffset = tryGetBoundInt(bound, DIAG_OFFSET_TOKEN);
    const auto windowLo = tryGetBoundInt(bound, WINDOW_TOKEN);
    const auto boundCausal = tryGetBoundInt(bound, CAUSAL_TOKEN);
    if(!diagOffset.has_value() || !windowLo.has_value() || !boundCausal.has_value())
    {
        return false;
    }
    if(tile->splitKv
       && (stringMetadata(kernel, MERGE_SYMBOL_FIELD).value_or("").empty()
           || !splitWorkspaceBytes(problem,
                                   candidateSplits(problem,
                                                   *tile,
                                                   context.deviceProperties.multiProcessorCount,
                                                   *boundCausal,
                                                   *diagOffset,
                                                   *windowLo))
                   .has_value()))
    {
        return false;
    }
    if(!reachesWithin32Bits(context, *attributes, problem, *tile))
    {
        return false;
    }

    // A bias object for a graph with a bias, or one that runs on the zero bias (a scale that
    // needs scaled scores, ZERO_BIAS_TOKEN); a plain one for any other.
    const auto hasBias = integerMetadata(kernel, HAS_BIAS_FIELD);
    const auto boundBias = tryGetBoundInt(bound, BIAS_TOKEN);
    const auto zeroBias = tryGetBoundInt(bound, ZERO_BIAS_TOKEN);
    if(!hasBias.has_value() || !boundBias.has_value() || !zeroBias.has_value())
    {
        return false;
    }
    const bool biased = *boundBias != NO_BIAS || *zeroBias != 0;
    if(*hasBias != (biased ? 1 : 0))
    {
        return false;
    }
    // A bias the vectorized objects cannot read -- broadcast along the keys, f32, a key
    // length or row pitch off their vectors -- runs on the strided ones only
    // (vendored-kernel modification 31), which read any bias.
    const auto kstrided = familyKnob(kernel, BIAS_KSTRIDED_FIELD, family);
    const auto biasVectorized = tryGetBoundInt(bound, BIAS_VECTORIZED_TOKEN);
    if(!kstrided.has_value() || !biasVectorized.has_value()
       || (biased && *kstrided == 0 && *biasVectorized == 0))
    {
        return false;
    }
    const auto& varlenTokens = cdnaVarlenTokens();
    const auto seqLenQ = tryGetBoundInt(bound, varlenTokens.seqLenQ);
    const auto bottomRight = tryGetBoundInt(bound, DIAG_BOTTOM_RIGHT_TOKEN);
    if(!seqLenQ.has_value() || !bottomRight.has_value())
    {
        return false;
    }
    const bool padded = *seqLenQ != NO_SEQ_LEN;
    const auto anyDiagonal = familyKnob(kernel, ANY_DIAGONAL_FIELD, family);
    if(!anyDiagonal.has_value()
       || (*anyDiagonal == 0
           && (*diagOffset != 0 || *windowLo != NO_WINDOW || (padded && *boundCausal != 0))))
    {
        return false;
    }
    // Split decode objects mask the last KV tile's padding with their causal compare alone,
    // so they serve only a diagonal that stays inside the keys. Dual-wave masks trailing KV
    // padding explicitly and admits diagonals passing the keys when seqLenKv >= 256;
    // shorter key lengths stay on the generic 64-row kernel to avoid 4-tile padding overhead.
    if(*boundCausal != 0 && diagonalPassesTheKeys(problem, *diagOffset)
       && (tile->splitKv || (tile->dualwave && problem.seqLenKv < 256)))
    {
        return false;
    }
    // Both generic and dual-wave kernels read per-batch lengths under padding; dual-wave and
    // split decode objects keep the plain causal compare, so under padding they serve a
    // bottom-right diagonal only (top-left passes the keys when a batch has Sq_b > Skv_b).
    if(padded && (tile->dualwave || tile->splitKv) && *boundCausal != 0 && *bottomRight == 0)
    {
        return false;
    }
    // Packed (THD) sequences run on the generic prefill objects, which read the row-offset
    // tables (vendored-kernel modification 34); the dual-wave, split and packed-GQA (decode)
    // objects index every operand by batch.
    const auto raggedOffsetQ = tryGetBoundInt(bound, varlenTokens.raggedOffsetQ);
    if(!raggedOffsetQ.has_value()
       || (*raggedOffsetQ != NO_SEQ_LEN && (tile->dualwave || tile->splitKv || tile->packGqa)))
    {
        return false;
    }
    const auto queryCumulative = tryGetBoundInt(bound, varlenTokens.queryCumulative);
    const auto keyCumulative = tryGetBoundInt(bound, varlenTokens.keyCumulative);
    if(!queryCumulative.has_value() || !keyCumulative.has_value()
       || ((*queryCumulative != 0 || *keyCumulative != 0)
           && (tile->dualwave || tile->splitKv || tile->packGqa)))
    {
        return false;
    }
    // f32 runs on the generic prefill objects (vendored-kernel modification 35): the
    // dual-wave kernel is gfx950's 16-bit pipeline, and the split decode objects have no f32
    // build yet.
    if(problem.dataType == data_objects::DataType::FLOAT && (tile->dualwave || tile->splitKv))
    {
        return false;
    }
    // Per-sequence lengths of either kind: each sequence's keys end at its own length.
    const bool perSequence = padded || *raggedOffsetQ != NO_SEQ_LEN;
    // A sink object for a graph with an attention sink, a plain one for a graph without
    // (vendored-kernel modification 19; the dual-wave kernel builds none).
    const auto sinkUid = tryGetBoundInt(bound, SINK_TOKEN);
    const auto hasSink = familyKnob(kernel, HAS_SINK_FIELD, family);
    if(!sinkUid.has_value() || !hasSink.has_value() || *hasSink != (*sinkUid != NO_SINK ? 1 : 0))
    {
        return false;
    }
    // A dropout object for a graph that drops probabilities, a plain one for a graph that
    // does not (vendored-kernel modification 33; the generic prefill objects only).
    const auto dropoutBits = tryGetBoundInt(bound, DROPOUT_P_TOKEN);
    const auto hasDropout = familyKnob(kernel, HAS_DROPOUT_FIELD, family);
    if(!dropoutBits.has_value() || !hasDropout.has_value())
    {
        return false;
    }
    float probability = 0.0F;
    const auto probabilityBits = static_cast<int32_t>(*dropoutBits);
    std::memcpy(&probability, &probabilityBits, sizeof(probability));
    if(*hasDropout != (probability > 0.0F ? 1 : 0))
    {
        return false;
    }
    // An RNG dump is written by the dropout mask writer, which must ship in this object's shard.
    const auto rngDump = tryGetBoundInt(bound, RNG_DUMP_TOKEN);
    if(!rngDump.has_value() || (*rngDump != NO_RNG_DUMP && !hasDropoutMaskWriter(kernel)))
    {
        return false;
    }
    // Dual-wave supports causal SWA on any_diagonal=1 objects, but not non-causal SWA.
    if(tile->dualwave && *windowLo != NO_WINDOW && (*boundCausal == 0 || *anyDiagonal == 0))
    {
        return false;
    }
    const auto statsPacked = tryGetBoundInt(bound, STATS_PACKED_TOKEN);
    if(!statsPacked.has_value())
    {
        return false;
    }
    // An object built without the KV tail mask serves no padding or packing either: a
    // sequence's keys past its own length would reach the softmax.
    const auto kvAlign = familyKnob(kernel, KV_ALIGN_FIELD, family);
    if(!kvAlign.has_value() || *kvAlign < 0
       || (*kvAlign > 0 && (perSequence || problem.seqLenKv % *kvAlign != 0)))
    {
        return false;
    }

    // An object built for one head dim serves it exactly; a qk_mask one serves any Q/K head
    // dim up to its bucket that its masks cover. V's must be the object's own -- or, on a
    // qk_mask object whose V is the bucket's width, Q/K's, which it then follows
    // (vendored-kernel modification 17), or on a pair bucket any width of its own up to the
    // bucket (modification 40).
    const auto headDim = integerMetadata(kernel, HEAD_DIM_FIELD);
    const auto headDimV = integerMetadata(kernel, HEAD_DIM_V_FIELD);
    const auto qkMask = familyKnob(kernel, QK_MASK_FIELD, family);
    const auto vMask = familyKnob(kernel, V_MASK_FIELD, family);
    if(!headDim.has_value() || !headDimV.has_value() || !qkMask.has_value() || !vMask.has_value()
       || (*vMask != 0 && *vMask != 1))
    {
        return false;
    }
    // V with strides of its own at Q/K's head dim: only an object on the masked path reads
    // V through them.
    const auto vOwnStrides = tryGetBoundInt(bound, V_OWN_STRIDES_TOKEN);
    if(!vOwnStrides.has_value()
       || (*vOwnStrides == 1 && !tile->dualwave && *qkMask == 0 && *headDimV == *headDim))
    {
        return false;
    }
    // V with heads of its own (Hv != Hk): the generic prefill objects that read V through its
    // own strides index it by its own head (vendored-kernel modification 42; the rule above
    // keeps the others off it). The dual-wave kernel reads V through K's descriptor, and a
    // packed-GQA (decode) tile's rows span the group's query heads, which may span V heads,
    // so both decline it; such a decode step runs on the prefill objects.
    const auto vHeads = tryGetBoundInt(bound, V_HEADS_TOKEN);
    if(!vHeads.has_value()
       || (*vHeads != problem.numKvHeads && (tile->dualwave || tile->splitKv || tile->packGqa)))
    {
        return false;
    }
    const bool vFollowsQk = *qkMask == 1 && *headDimV == *headDim;
    if(*vMask == 1)
    {
        // A pair bucket: V's width is its own, up to the bucket and in whole 8-column halves,
        // and differs from Q/K's (equal widths keep the buckets V follows Q/K on). Built as a
        // bucket whose V is the bucket's width, never split across keys.
        if(!vFollowsQk || tile->splitKv || problem.headDimV == problem.headDim
           || problem.headDimV > *headDimV || problem.headDimV % QK_MASK_ALIGN != 0)
        {
            return false;
        }
    }
    else if(vFollowsQk ? problem.headDimV != problem.headDim : *headDimV != problem.headDimV)
    {
        return false;
    }
    const bool servesHead
        = *qkMask == 1 ? problem.headDim <= *headDim && problem.headDim % QK_MASK_ALIGN == 0
                       : *qkMask == 0 && *headDim == problem.headDim;

    const auto dataTypeName = cdnaKernelDataTypeName(problem.dataType);
    const auto causal = tryGetBoundInt(bound, CAUSAL_TOKEN);
    return servesHead && dataTypeName.has_value()
           && stringMetadata(kernel, DTYPE_FIELD) == *dataTypeName && causal.has_value()
           && integerMetadata(kernel, CAUSAL_FIELD) == *causal;
}

/// Whether the graph lies in the range @p kernel declares it is preferred for.
inline bool isPreferredFor(const SdpaProblem& problem, const KernelDefinition& kernel)
{
    const auto feature = stringMetadata(kernel, PREFER_FEATURE_FIELD);
    const auto low = integerMetadata(kernel, PREFER_MIN_FIELD);
    const auto high = integerMetadata(kernel, PREFER_MAX_FIELD);
    if(!feature.has_value() || !low.has_value() || !high.has_value())
    {
        return false;
    }
    std::optional<int64_t> value;
    if(*feature == PREFER_ROWS)
    {
        value = checkedProduct({problem.batch, problem.numHeads, problem.seqLenQ});
    }
    else if(*feature == PREFER_SEQ_Q)
    {
        value = problem.seqLenQ;
    }
    if(!value.has_value())
    {
        // "none", or rows past int64: no preference.
        return false;
    }
    return *value >= *low && (*high == 0 || *value < *high);
}

/// Scores a decode candidate: prefers the narrow 1-wave tile (`block_m == 32`) when the
/// packed GQA query rows (`seq_len_q * (num_heads / num_kv_heads)`) fit in 32 rows.
inline double decodeScore(const MatchContext& context, const KernelDefinition& kernel)
{
    auto score = static_cast<double>(kernel.priority);
    const auto* attributes = sdpaNode(context);
    if(attributes == nullptr)
    {
        return score;
    }
    const auto* q = findTensor(context, attributes->q_tensor_uid());
    const auto* k = findTensor(context, attributes->k_tensor_uid());
    if(q == nullptr || k == nullptr)
    {
        return score;
    }
    const auto problem = problemFor(*q, *k, findTensor(context, attributes->v_tensor_uid()));
    const auto tile = candidateTile(kernel, CdnaFamily::DECODE);
    if(!tile.has_value())
    {
        return score;
    }
    if(tile->qkMask)
    {
        const int64_t width
            = std::max<int64_t>(integerMetadata(kernel, HEAD_DIM_FIELD).value_or(0), 1);
        score -= static_cast<double>(width) * (PREFERRED_BONUS * 2.0);
    }
    if(problem.headDim == 512)
    {
        return score;
    }
    const int64_t gqa = problem.numHeads / std::max<int64_t>(1, problem.numKvHeads);
    const auto packedQ = checkedProduct({problem.seqLenQ, gqa});
    const bool preferNarrow = packedQ.has_value() && *packedQ <= 32;
    if((preferNarrow && tile->blockM == 32 && tile->blockN == 32 && !tile->qkMask)
       || (!preferNarrow && tile->blockM >= 64))
    {
        score += PREFERRED_BONUS;
    }
    return score;
}

// ---------------------------------------------------------------------------
// Dispatch
// ---------------------------------------------------------------------------

/// FlyDSL's dynamic layout for a rank-4 tensor: the four extents, then the strides of the
/// three dimensions whose stride is not 1, in ascending order. Passed by value after each
/// tensor's pointer.
struct FlydslLayout4
{
    std::array<int32_t, 4> extents;
    std::array<int64_t, 3> strides;
};
static_assert(sizeof(FlydslLayout4) == 40, "FlyDSL's rank-4 dynamic layout is 40 bytes");

/// The layout of a contiguous BSHD tensor viewed as [B, S, H, D], as upstream's launchers
/// pass it: strides (S*H*D, H*D, D) for the batch, sequence and head dimensions. The
/// kernels read only each tensor's pointer -- the strides are their own arguments -- so this
/// fills the layout slots in a well-formed way whatever the operands' strides.
inline FlydslLayout4 bshdLayout(int64_t batch, int64_t sequence, int64_t heads, int64_t headDim)
{
    FlydslLayout4 layout{};
    layout.extents[0] = static_cast<int32_t>(batch);
    layout.extents[1] = static_cast<int32_t>(sequence);
    layout.extents[2] = static_cast<int32_t>(heads);
    layout.extents[3] = static_cast<int32_t>(headDim);
    layout.strides[0] = sequence * heads * headDim;
    layout.strides[1] = heads * headDim;
    layout.strides[2] = headDim;
    return layout;
}

/**
 * @brief The argument lists this pack launches with, mirroring launch() one for one.
 *
 * Dual-wave (flash_attn_gfx950.py): Q, K, V, O, LSE, DebugCounts, CuSeqQ, CuSeqKv,
 * BlockTable, Bias, AlibiSlopes, Sink (each a pointer and its layout); then seq_len,
 * seq_len_kv, stride_q_n, stride_kv_n, head_dim_runtime, block_table_stride,
 * bias_stride0, alibi_stride_b (i32); sm_scale (f32); num_heads_q, num_heads_kv, lse_on,
 * diag_offset, then the strides stride_q_b, stride_q_h, stride_o_b, stride_o_n,
 * stride_o_h, stride_kv_b, stride_kv_h, stride_bias_b, stride_bias_h, window_lo,
 * stride_v_n, stride_v_b, stride_v_h, sink_stride, sink_on, stride_lse_b, stride_lse_h,
 * stride_lse_n, varlen_flags (i32); its bias row stride is bias_stride0. Generic
 * (flash_attn_generic.py): Q, K, V, O,
 * LSE; seq_len, seq_len_kv (i32); SeqLenQ, SeqLenKv (upstream's cu_seqlens slots, a padded
 * launch's per-batch lengths), BlockTable; varlen_flags (the page-table stride's slot; i32);
 * sm_scale (f32); num_heads_q, num_heads_kv, stride_q_n, stride_kv_n, lse_on, diag_offset
 * and the same seven strides (i32), then the window, the bias and its strides, V's strides,
 * the Q/K head dim, the split workspace and count, the sink and its stride and switch,
 * the LSE's batch, head and token strides, and the bias's key stride and f32 switch
 * (vendored-kernel modification 31) (i32); then RowOffQ, RowOffK, DropoutSeed and
 * DropoutOffset, the dropout offset's two by-value words and idropout_p (i32) and
 * dropout_scale (f32), appended once for the varlen and dropout changes
 * (modification 32); then v_group (i32, Hq / Hv: V's own head count, modification 42);
 * then RowOffV, RowOffO, RowOffLse, and mul_q, mul_k, mul_v, mul_o, mul_lse (i32). A
 * 4-byte scalar slot is the same to the
 * signature check whichever type it holds, so each list is written as runs of tensors
 * and scalars.
 */
struct ArgumentRun
{
    int count;
    bool tensors;
};

inline std::vector<KernelArgument> signatureOf(std::initializer_list<ArgumentRun> runs)
{
    const KernelArgument pointer{"global_buffer", static_cast<uint32_t>(sizeof(void*)), 0, ""};
    const KernelArgument layout{"by_value", static_cast<uint32_t>(sizeof(FlydslLayout4)), 0, ""};
    const KernelArgument i32{"by_value", static_cast<uint32_t>(sizeof(int32_t)), 0, ""};
    std::vector<KernelArgument> signature;
    for(const auto& run : runs)
    {
        for(int i = 0; i < run.count; ++i)
        {
            if(run.tensors)
            {
                signature.push_back(pointer);
                signature.push_back(layout);
            }
            else
            {
                signature.push_back(i32);
            }
        }
    }
    return signature;
}

inline const std::vector<KernelArgument>& dualwaveSignature()
{
    static const std::vector<KernelArgument> s_signature = signatureOf({{12, true}, {32, false}});
    return s_signature;
}

inline const std::vector<KernelArgument>& genericSignature()
{
    static const std::vector<KernelArgument> s_signature = signatureOf({{5, true},
                                                                        {2, false},
                                                                        {3, true},
                                                                        {16, false},
                                                                        {1, true},
                                                                        {7, false},
                                                                        {2, true},
                                                                        {1, false},
                                                                        {1, true},
                                                                        {2, false},
                                                                        {5, false},
                                                                        {4, true},
                                                                        {5, false},
                                                                        {3, true},
                                                                        {5, false}});
    return s_signature;
}

/// The split objects' merge kernel: O, LSE, WsO, WsLse; then seq_len, num_heads_q, lse_on,
/// num_splits and O's batch, token and head strides (i32); the Sink, its head stride and
/// sink_on; the LSE's batch, head and token strides (i32); and the per-batch query lengths,
/// packed sequences' row offsets and the varlen flags (vendored-kernel modification 32).
inline const std::vector<KernelArgument>& mergeSignature()
{
    static const std::vector<KernelArgument> s_signature = signatureOf(
        {{4, true}, {7, false}, {1, true}, {2, false}, {3, false}, {2, true}, {1, false}});
    return s_signature;
}

inline const data_objects::TensorAttributes& requireTensor(const MatchContext& context, int64_t uid)
{
    return requireSdpaTensor(context, uid, "flydsl_sdpa_cdna");
}

/// A dropout launch's workspace when its seed or offset is given by value: the kernels read
/// the seed and offset1 through pointers (vendored-kernel modification 33), so a host seed is
/// written to the first 8 bytes, and a host offset rides offset2 beside 8 zero bytes read as
/// offset1.
inline constexpr size_t DROPOUT_WORKSPACE_BYTES = 2 * sizeof(uint64_t);

/// Where a dropout launch's Philox seed and offset come from: the graph's device tensor, or a
/// host value resolved at execute.
struct CdnaPhiloxSources
{
    std::optional<hipdnn_plugin_sdk::ScalarOperand> seedValue;
    std::optional<hipdnn_plugin_sdk::ScalarOperand> offsetValue;

    bool needWorkspace() const
    {
        return seedValue.has_value() || offsetValue.has_value();
    }
};

inline CdnaPhiloxSources cdnaPhiloxSources(const MatchContext& context,
                                           const FlydslSdpaCdnaBinding& binding)
{
    CdnaPhiloxSources sources;
    if(!binding.dropsOut())
    {
        return sources;
    }
    const auto byValue
        = [&context](int64_t uid) -> std::optional<hipdnn_plugin_sdk::ScalarOperand> {
        if(!hipdnn_flatbuffers_sdk::utilities::isPassByValueTensor(&requireTensor(context, uid)))
        {
            return std::nullopt;
        }
        return hipdnn_plugin_sdk::makeScalarOperand(
            context.graph.getTensorMap(), uid, "dropout seed or offset");
    };
    sources.seedValue = byValue(binding.dropoutSeed);
    sources.offsetValue = byValue(binding.dropoutOffset);
    return sources;
}

/// A Philox seed or offset given by value, widened to 64 bits: INT64 as is, INT32
/// sign-extended (as C++ widens it), read as the bits the kernels take.
inline uint64_t cdnaPhiloxScalar(const hipdnn_plugin_sdk::ScalarOperand& operand,
                                 const hipdnnPluginDeviceBuffer_t* deviceBuffers,
                                 uint32_t numDeviceBuffers)
{
    const auto value
        = hipdnn_plugin_sdk::resolveScalarOperand(operand, deviceBuffers, numDeviceBuffers);
    if(const auto* wide = std::get_if<int64_t>(&value))
    {
        return static_cast<uint64_t>(*wide);
    }
    if(const auto* narrow = std::get_if<int32_t>(&value))
    {
        return static_cast<uint64_t>(static_cast<int64_t>(*narrow));
    }
    throw hipdnn_plugin_sdk::HipdnnPluginException(
        HIPDNN_PLUGIN_STATUS_BAD_PARAM,
        "flydsl_sdpa_cdna: a dropout seed or offset given by value must be INT64 or INT32");
}

/// The generic kernel's dropout arguments (modification 33). A plain object reads none; it
/// gets O for both pointers, no offset, a threshold of 0 and a scale of 1.
struct CdnaDropoutArgs
{
    void* seed = nullptr;
    void* offset1 = nullptr;
    uint64_t offset2 = 0;
    int32_t threshold = 0;
    float scale = 1.0F;
};

inline CdnaDropoutArgs cdnaDropoutArgs(const FlydslSdpaCdnaBinding& binding,
                                       const CdnaPhiloxSources& sources,
                                       const hipdnnPluginDeviceBuffer_t* deviceBuffers,
                                       uint32_t numDeviceBuffers,
                                       void* workspace,
                                       void* placeholder,
                                       hipStream_t stream)
{
    CdnaDropoutArgs args{placeholder, placeholder};
    if(!binding.dropsOut())
    {
        return args;
    }
    if(sources.needWorkspace() && workspace == nullptr)
    {
        throw hipdnn_plugin_sdk::HipdnnPluginException(
            HIPDNN_PLUGIN_STATUS_BAD_PARAM,
            "flydsl_sdpa_cdna: a dropout seed or offset given by value needs the engine's "
            "workspace");
    }
    // 32-bit memsets on the launch stream, not a host copy: the values travel in the
    // commands themselves, so the launch stays capturable into a graph.
    auto* words = static_cast<uint32_t*>(workspace);
    const auto write = [stream](uint32_t* word, uint32_t value) {
        if(hipMemsetD32Async(word, static_cast<int>(value), 1, stream) != hipSuccess)
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
                "flydsl_sdpa_cdna: could not write the dropout seed or offset to the "
                "workspace");
        }
    };
    if(sources.seedValue.has_value())
    {
        const auto seed = cdnaPhiloxScalar(*sources.seedValue, deviceBuffers, numDeviceBuffers);
        write(words, static_cast<uint32_t>(seed));
        write(words + 1, static_cast<uint32_t>(seed >> 32));
        args.seed = workspace;
    }
    else
    {
        args.seed = hipdnn_plugin_sdk::findDeviceBuffer(
                        binding.dropoutSeed, deviceBuffers, numDeviceBuffers)
                        .ptr;
    }
    if(sources.offsetValue.has_value())
    {
        args.offset2 = cdnaPhiloxScalar(*sources.offsetValue, deviceBuffers, numDeviceBuffers);
        write(words + 2, 0);
        write(words + 3, 0);
        args.offset1 = words + 2;
    }
    else
    {
        args.offset1 = hipdnn_plugin_sdk::findDeviceBuffer(
                           binding.dropoutOffset, deviceBuffers, numDeviceBuffers)
                           .ptr;
    }
    args.threshold = dropoutThreshold(binding.dropoutProbability);
    args.scale = dropoutScale(binding.dropoutProbability);
    return args;
}

/// Host-constructible arguments of a `sdpa_cdna_dualwave` launch, in `dualwaveSignature()` order.
struct DualwaveLaunchArgs
{
    void* q = nullptr;
    FlydslLayout4 qLayout{};
    void* k = nullptr;
    FlydslLayout4 kvLayout{};
    void* v = nullptr;
    void* o = nullptr;
    void* lse = nullptr;
    void* seqLensQ = nullptr;
    void* seqLensKv = nullptr;
    void* bias = nullptr;
    void* sink = nullptr;
    int32_t seqLenQ = 0;
    int32_t seqLenKv = 0;
    int32_t strideQSeq = 0;
    int32_t strideKvSeq = 0;
    int32_t headDim = 0;
    int32_t strideBiasQ = 0;
    float scale = 0.0F;
    int32_t numHeads = 0;
    int32_t numKvHeads = 0;
    int32_t lseFlag = 0;
    int32_t diagOffset = 0;
    int32_t strideQBatch = 0;
    int32_t strideQHead = 0;
    int32_t strideOBatch = 0;
    int32_t strideOSeq = 0;
    int32_t strideOHead = 0;
    int32_t strideKvBatch = 0;
    int32_t strideKvHead = 0;
    int32_t strideBiasBatch = 0;
    int32_t strideBiasHead = 0;
    int32_t windowLo = 0;
    int32_t strideVSeq = 0;
    int32_t strideVBatch = 0;
    int32_t strideVHead = 0;
    int32_t sinkStride = 0;
    int32_t sinkOn = 0;
    int32_t strideLseBatch = 0;
    int32_t strideLseHead = 0;
    int32_t strideLseSeq = 0;
    int32_t varlenFlags = 0;
};

inline DualwaveLaunchArgs buildDualwaveLaunchArgs(const FlydslSdpaCdnaBinding& binding,
                                                  const SdpaProblem& problem,
                                                  const ViewStrides& strides,
                                                  const BiasStrides& biasStrides,
                                                  float scale,
                                                  const hipdnnPluginDeviceBuffer_t* deviceBuffers,
                                                  uint32_t numDeviceBuffers,
                                                  void* biasOverride = nullptr)
{
    const auto i32 = [](int64_t value) { return static_cast<int32_t>(value); };
    DualwaveLaunchArgs args;
    args.q = hipdnn_plugin_sdk::findDeviceBuffer(binding.q, deviceBuffers, numDeviceBuffers).ptr;
    args.k = hipdnn_plugin_sdk::findDeviceBuffer(binding.k, deviceBuffers, numDeviceBuffers).ptr;
    args.v = hipdnn_plugin_sdk::findDeviceBuffer(binding.v, deviceBuffers, numDeviceBuffers).ptr;
    args.o = hipdnn_plugin_sdk::findDeviceBuffer(binding.o, deviceBuffers, numDeviceBuffers).ptr;
    const bool lseOn = binding.stats != NO_STATS;
    args.lse
        = lseOn
              ? hipdnn_plugin_sdk::findDeviceBuffer(binding.stats, deviceBuffers, numDeviceBuffers)
                    .ptr
              : args.o;
    args.lseFlag = lseOn ? 1 : 0;
    if(biasOverride != nullptr)
    {
        args.bias = biasOverride;
    }
    else if(binding.bias != NO_BIAS)
    {
        args.bias
            = hipdnn_plugin_sdk::findDeviceBuffer(binding.bias, deviceBuffers, numDeviceBuffers)
                  .ptr;
    }
    else
    {
        args.bias = args.o;
    }
    const bool hasSink = binding.sink != NO_SINK;
    args.sink
        = hasSink
              ? hipdnn_plugin_sdk::findDeviceBuffer(binding.sink, deviceBuffers, numDeviceBuffers)
                    .ptr
              : args.o;
    args.seqLensQ = binding.padded()
                        ? queryLengthsArgument(hipdnn_plugin_sdk::findDeviceBuffer(
                                                   binding.seqLenQ, deviceBuffers, numDeviceBuffers)
                                                   .ptr,
                                               binding.seqLenQ,
                                               binding.raggedOffsetQ,
                                               binding.queryCumulative)
                        : args.o;
    args.seqLensKv = binding.padded() ? hipdnn_plugin_sdk::findDeviceBuffer(
                                            binding.seqLenKv, deviceBuffers, numDeviceBuffers)
                                            .ptr
                                      : args.o;
    const bool perSequence = binding.padded() || binding.packed();
    args.varlenFlags
        = (binding.padded() ? VARLEN_PADDED : 0) | (binding.packed() ? VARLEN_PACKED : 0)
          | (perSequence && binding.bottomRight != 0 ? VARLEN_BOTTOM_RIGHT : 0)
          | (binding.packed()
                     && queryLengthsFromOffsets(
                         binding.seqLenQ, binding.raggedOffsetQ, binding.queryCumulative)
                 ? VARLEN_QUERY_FROM_TABLE
                 : 0)
          | (binding.queryCumulative ? VARLEN_CU_SEQ_Q : 0)
          | (binding.keyCumulative ? VARLEN_CU_SEQ_KV : 0);
    args.qLayout = bshdLayout(problem.batch, problem.seqLenQ, problem.numHeads, problem.headDim);
    args.kvLayout
        = bshdLayout(problem.batch, problem.seqLenKv, problem.numKvHeads, problem.headDim);
    args.seqLenQ = i32(problem.seqLenQ);
    args.seqLenKv = i32(problem.seqLenKv);
    args.strideQSeq = i32(strides.q.sequence);
    args.strideKvSeq = i32(strides.kv.sequence);
    args.headDim = i32(problem.headDim);
    args.strideBiasQ = i32(biasStrides.query);
    args.scale = scale;
    args.numHeads = i32(problem.numHeads);
    args.numKvHeads = i32(problem.numKvHeads);
    args.diagOffset = i32(binding.diagOffset);
    args.strideQBatch = i32(strides.q.batch);
    args.strideQHead = i32(strides.q.head);
    args.strideOBatch = i32(strides.o.batch);
    args.strideOSeq = i32(strides.o.sequence);
    args.strideOHead = i32(strides.o.head);
    args.strideKvBatch = i32(strides.kv.batch);
    args.strideKvHead = i32(strides.kv.head);
    args.strideBiasBatch = i32(biasStrides.batch);
    args.strideBiasHead = i32(biasStrides.head);
    args.windowLo = i32(binding.windowLo);
    args.strideVSeq = i32(strides.v.sequence);
    args.strideVBatch = i32(strides.v.batch);
    args.strideVHead = i32(strides.v.head);
    args.sinkStride = i32(binding.sinkStride);
    args.sinkOn = binding.sinkOn();
    args.strideLseBatch = i32(strides.lse.batch);
    args.strideLseHead = i32(strides.lse.head);
    args.strideLseSeq = i32(strides.lse.sequence);
    return args;
}

/// The compiled kernel plus everything launch() needs.
class PreparedFlydslSdpaCdna : public PreparedDispatch
{
public:
    PreparedFlydslSdpaCdna(IngestorKernelCode code,
                           FlydslSdpaCdnaBinding binding,
                           SdpaProblem problem,
                           bool dualwave,
                           std::optional<hipdnn_plugin_sdk::ScalarOperand> scaleOperand,
                           ViewStrides strides,
                           BiasStrides biasStrides,
                           int64_t splits = 1,
                           std::optional<IngestorKernelCode> mergeCode = std::nullopt,
                           CdnaPhiloxSources philoxSources = {},
                           std::optional<DropoutMaskLaunch> dropoutMask = std::nullopt,
                           bool rawScores = true,
                           std::optional<size_t> zeroBiasAt = std::nullopt,
                           bool vMask = false,
                           bool splitVFollowsQk = false)
        : _code(std::move(code))
        , _binding(binding)
        , _problem(problem)
        , _dualwave(dualwave)
        , _scaleOperand(scaleOperand)
        , _strides(strides)
        , _biasStrides(biasStrides)
        , _splits(splits)
        , _mergeCode(std::move(mergeCode))
        , _philoxSources(philoxSources)
        , _dropoutMask(std::move(dropoutMask))
        , _rawScores(rawScores)
        , _zeroBiasAt(zeroBiasAt)
        , _vMask(vMask)
        , _splitVFollowsQk(splitVFollowsQk)
    {
    }

    /// The generic kernel's runtime head-dim argument: Q/K's width, and on a pair bucket
    /// (vendored-kernel modification 40) V's width above it.
    int32_t headDimArgument() const
    {
        const auto qk = static_cast<uint32_t>(_problem.headDim);
        return static_cast<int32_t>(
            _vMask ? qk | (static_cast<uint32_t>(_problem.headDimV) << V_MASK_WIDTH_SHIFT) : qk);
    }

    /// Whether the object keeps its running max over unscaled scores (no bias): it takes a
    /// runtime scale only when rawScoresServe accepts it.
    bool rawScores() const
    {
        return _rawScores;
    }

    /// Where in the workspace the zero bias the object reads starts (runsOnAZeroBias); empty
    /// when it reads the graph's bias or none.
    const std::optional<size_t>& zeroBiasAt() const
    {
        return _zeroBiasAt;
    }

    /// Where a dropout launch's seed and offset come from (vendored-kernel modification 33).
    const CdnaPhiloxSources& philoxSources() const
    {
        return _philoxSources;
    }

    /// The RNG dump's writer, launched after the attention launch; empty without a dump.
    const std::optional<DropoutMaskLaunch>& dropoutMask() const
    {
        return _dropoutMask;
    }

    /// How many ways the keys are split; the merge kernel runs when more than one.
    int64_t splits() const
    {
        return _splits;
    }

    compilation::IRunnableKernel& mergeForStream(hipStream_t stream) const
    {
        return _mergeCode->kernelForStream(stream);
    }

    const BiasStrides& biasStrides() const
    {
        return _biasStrides;
    }

    const ViewStrides& strides() const
    {
        return _strides;
    }

    compilation::IRunnableKernel& kernelForStream(hipStream_t stream) const
    {
        return _code.kernelForStream(stream);
    }

    const FlydslSdpaCdnaBinding& binding() const
    {
        return _binding;
    }

    const SdpaProblem& problem() const
    {
        return _problem;
    }

    bool dualwave() const
    {
        return _dualwave;
    }
    bool splitVFollowsQk() const
    {
        return _splitVFollowsQk;
    }

    /// Set when the scale is a pass-by-value tensor, read at each launch.
    const std::optional<hipdnn_plugin_sdk::ScalarOperand>& scaleOperand() const
    {
        return _scaleOperand;
    }

private:
    IngestorKernelCode _code;
    FlydslSdpaCdnaBinding _binding;
    SdpaProblem _problem;
    bool _dualwave = false;
    std::optional<hipdnn_plugin_sdk::ScalarOperand> _scaleOperand;
    ViewStrides _strides;
    BiasStrides _biasStrides;
    int64_t _splits = 1;
    std::optional<IngestorKernelCode> _mergeCode;
    CdnaPhiloxSources _philoxSources;
    std::optional<DropoutMaskLaunch> _dropoutMask;
    bool _rawScores = true;
    std::optional<size_t> _zeroBiasAt;
    bool _vMask = false;
    bool _splitVFollowsQk = false;
};

/**
 * @brief The native dispatch behind this pack's UDD. Everything graph/kernel-derived
 *        resolves once at prepare(); launch() only resolves buffers and the scale.
 */
class FlydslSdpaCdnaDispatchHandler : public IKernelDispatchHandler<Handle>
{
public:
    FlydslSdpaCdnaDispatchHandler(const compilation::IKernelCompiler& kernelCompiler,
                                  const compilation::KpackKernelLoader& kpackLoader,
                                  CdnaFamily family)
        : _kernelCompiler(kernelCompiler)
        , _kpackLoader(kpackLoader)
        , _family(family)
    {
    }

    /// A split object launched with more than one split needs scratch for its partials; a
    /// dropout launch whose seed or offset is given by value needs 16 bytes to read them from
    /// (a dropout object is never a split one); and a bias object run for a graph without a
    /// bias reads the zero bias after either (runsOnAZeroBias).
    size_t workspaceBytes(const MatchContext& context,
                          const BoundTokens& bound,
                          const KernelDefinition& kernel) const override
    {
        const auto tile = candidateTile(kernel, _family);
        if(!tile.has_value())
        {
            return 0;
        }
        const auto binding = flydslSdpaCdnaBinding(bound);
        const auto problem = problemFor(requireTensor(context, binding.q),
                                        requireTensor(context, binding.k),
                                        &requireTensor(context, binding.v));
        const auto used = workspaceBeforeZeroBias(context, binding, problem, *tile);
        if(!readsZeroBias(binding, kernel))
        {
            return used;
        }
        return zeroBiasOffset(used)
               + zeroBiasBytes(problem.seqLenKv, cdnaElementBytes(problem.dataType));
    }

    std::unique_ptr<PreparedDispatch> prepare(const MatchContext& context,
                                              const BoundTokens& bound,
                                              const KernelDefinition& kernel) const override
    {
        const auto binding = flydslSdpaCdnaBinding(bound);
        const auto tile = candidateTile(kernel, _family);
        if(!tile.has_value())
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                "flydsl_sdpa_cdna: kernel '" + toString(kernel.kernelId)
                    + "' declares no kernel family or block_m this pack can launch");
        }
        const auto problem = problemFor(requireTensor(context, binding.q),
                                        requireTensor(context, binding.k),
                                        &requireTensor(context, binding.v));
        const auto grid = candidateGrid(problem, *tile);
        if(!grid.has_value())
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                "flydsl_sdpa_cdna: launch grid exceeds the launch limits for kernel '"
                    + toString(kernel.kernelId) + "'");
        }

        const compilation::KernelCompileOptions options(context.deviceProperties.gcnArchName);
        auto code
            = buildIngestorKernelCode(_kernelCompiler,
                                      _kpackLoader,
                                      context,
                                      kernel,
                                      options,
                                      tile->dualwave ? dualwaveSignature() : genericSignature());
        const int64_t threads = candidateThreads(*tile);
        // A split object runs one grid row per split (vendored-kernel modification 14).
        const auto splits = candidateSplits(problem,
                                            *tile,
                                            context.deviceProperties.multiProcessorCount,
                                            binding.causal,
                                            binding.diagOffset,
                                            binding.windowLo);
        code.setBlockSize(static_cast<unsigned int>(threads), 1, 1);
        code.setGridSize(static_cast<unsigned int>((*grid)[0]),
                         static_cast<unsigned int>((*grid)[1] * splits),
                         static_cast<unsigned int>((*grid)[2]));
        // The merge kernel is the same code object under another symbol.
        std::optional<IngestorKernelCode> mergeCode;
        if(splits > 1)
        {
            const auto mergeSymbol = stringMetadata(kernel, MERGE_SYMBOL_FIELD);
            const auto mergeGrid
                = checkedProduct({problem.batch, problem.numHeads, problem.seqLenQ});
            if(!mergeSymbol.has_value() || mergeSymbol->empty() || !mergeGrid.has_value()
               || *mergeGrid > INT32_LIMIT || !launchAxisFits(*mergeGrid, MERGE_THREADS))
            {
                throw hipdnn_plugin_sdk::HipdnnPluginException(
                    HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                    "flydsl_sdpa_cdna: split kernel '" + toString(kernel.kernelId)
                        + "' names no merge kernel, or its launch overflows");
            }
            KernelDefinition mergeKernel = kernel;
            mergeKernel.source.symbol = *mergeSymbol;
            mergeKernel.source.signature = mergeSignature();
            mergeCode.emplace(buildIngestorKernelCode(
                _kernelCompiler, _kpackLoader, context, mergeKernel, options, mergeSignature()));
            mergeCode->setBlockSize(static_cast<unsigned int>(MERGE_THREADS), 1, 1);
            mergeCode->setGridSize(static_cast<unsigned int>(*mergeGrid), 1, 1);
        }
        std::optional<hipdnn_plugin_sdk::ScalarOperand> scaleOperand;
        if(binding.scaleSource == ScaleSource::TENSOR)
        {
            scaleOperand = hipdnn_plugin_sdk::makeScalarOperand(
                context.graph.getTensorMap(), binding.scale, "scale");
        }
        auto strides = viewStridesFor(requireTensor(context, binding.q),
                                      requireTensor(context, binding.k),
                                      requireTensor(context, binding.v),
                                      requireTensor(context, binding.o),
                                      problem);
        if(!strides.has_value())
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                "flydsl_sdpa_cdna: the bound operands' strides are not ones the kernels read");
        }
        if(binding.stats != NO_STATS)
        {
            const auto lse = servableStatsStrides(requireTensor(context, binding.stats),
                                                  problem.batch,
                                                  problem.numHeads,
                                                  problem.seqLenQ);
            if(!lse.has_value())
            {
                throw hipdnn_plugin_sdk::HipdnnPluginException(
                    HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                    "flydsl_sdpa_cdna: the bound LSE output is not one the kernels write");
            }
            strides->lse = *lse;
        }
        BiasStrides biasStrides;
        if(binding.bias != NO_BIAS)
        {
            const auto servable = servableBias(requireTensor(context, binding.bias), problem);
            if(!servable.has_value()
               || (!servable->vectorized
                   && familyKnob(kernel, BIAS_KSTRIDED_FIELD, _family).value_or(0) == 0))
            {
                throw hipdnn_plugin_sdk::HipdnnPluginException(
                    HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                    "flydsl_sdpa_cdna: the bound bias is not one the kernels can add");
            }
            biasStrides = *servable;
        }
        // An object without a bias keeps raw scores (rawScoresServe), a bias object scaled ones.
        const bool rawScores = integerMetadata(kernel, HAS_BIAS_FIELD) != 1;
        std::optional<size_t> zeroBiasAt;
        if(readsZeroBias(binding, kernel))
        {
            const auto vectorized = tryGetBoundInt(bound, BIAS_VECTORIZED_TOKEN).value_or(0) != 0;
            if(!vectorized && familyKnob(kernel, BIAS_KSTRIDED_FIELD, _family).value_or(0) == 0)
            {
                throw hipdnn_plugin_sdk::HipdnnPluginException(
                    HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                    "flydsl_sdpa_cdna: the zero bias is not one this kernel can add");
            }
            biasStrides
                = zeroBiasStrides(vectorized, problem.dataType == data_objects::DataType::FLOAT);
            zeroBiasAt = zeroBiasOffset(workspaceBeforeZeroBias(context, binding, problem, *tile));
        }
        // The RNG dump's writer (FlydslSdpaRngDump.hpp), when the graph names a dump.
        auto dropoutMask = prepareDropoutMask(_kpackLoader,
                                              context,
                                              kernel,
                                              binding.rngDump,
                                              problem.batch,
                                              problem.numHeads,
                                              problem.seqLenQ,
                                              problem.seqLenKv);
        const auto qkMask = familyKnob(kernel, QK_MASK_FIELD, _family);
        const auto headDim = integerMetadata(kernel, HEAD_DIM_FIELD);
        const auto headDimV = integerMetadata(kernel, HEAD_DIM_V_FIELD);
        const bool splitVFollowsQk = tile->splitKv && qkMask == 1 && headDim.has_value()
                                     && headDimV.has_value() && *headDimV == *headDim;
        return std::make_unique<PreparedFlydslSdpaCdna>(std::move(code),
                                                        binding,
                                                        problem,
                                                        tile->dualwave,
                                                        scaleOperand,
                                                        *strides,
                                                        biasStrides,
                                                        splits,
                                                        std::move(mergeCode),
                                                        cdnaPhiloxSources(context, binding),
                                                        std::move(dropoutMask),
                                                        rawScores,
                                                        zeroBiasAt,
                                                        familyKnob(kernel, V_MASK_FIELD, _family)
                                                            == 1,
                                                        splitVFollowsQk);
    }

    void launch(const Handle& handle,
                const PreparedDispatch& prepared,
                const hipdnnPluginDeviceBuffer_t* deviceBuffers,
                uint32_t numDeviceBuffers,
                void* workspace) const override
    {
        const auto& preparedSdpa = dynamic_cast<const PreparedFlydslSdpaCdna&>(prepared);
        const auto& binding = preparedSdpa.binding();
        const auto& problem = preparedSdpa.problem();

        float scale = 0.0F;
        if(preparedSdpa.scaleOperand().has_value())
        {
            scale = static_cast<float>(
                hipdnn_plugin_sdk::toDouble(hipdnn_plugin_sdk::resolveScalarOperand(
                    *preparedSdpa.scaleOperand(), deviceBuffers, numDeviceBuffers)));
            // A pass-by-value scalar, read from host memory. A constant scale was checked at
            // match time; this one arrives now, after the object was chosen.
            if(!isServableScale(static_cast<double>(scale)))
            {
                throw hipdnn_plugin_sdk::HipdnnPluginException(
                    HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                    "flydsl_sdpa_cdna: the runtime softmax scale must be finite and at most 2^20 "
                    "in magnitude");
            }
            if(preparedSdpa.rawScores() && !rawScoresServe(static_cast<double>(scale)))
            {
                throw hipdnn_plugin_sdk::HipdnnPluginException(
                    HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                    "flydsl_sdpa_cdna: an object without a bias takes a runtime softmax scale "
                    "only when it is positive and normal; give a zero, negative or subnormal "
                    "scale as a value, which runs on the bias objects");
            }
        }
        else
        {
            const auto scaleBits = static_cast<int32_t>(binding.scale);
            std::memcpy(&scale, &scaleBits, sizeof(scale));
        }

        void* q
            = hipdnn_plugin_sdk::findDeviceBuffer(binding.q, deviceBuffers, numDeviceBuffers).ptr;
        void* k
            = hipdnn_plugin_sdk::findDeviceBuffer(binding.k, deviceBuffers, numDeviceBuffers).ptr;
        void* v
            = hipdnn_plugin_sdk::findDeviceBuffer(binding.v, deviceBuffers, numDeviceBuffers).ptr;
        void* o
            = hipdnn_plugin_sdk::findDeviceBuffer(binding.o, deviceBuffers, numDeviceBuffers).ptr;
        // The objects carry the LSE store; with no stats tensor bound it gets an empty
        // buffer (lse_on 0) and every LSE store is dropped, so O stands in for the pointer.
        const bool lseOn = binding.stats != NO_STATS;
        void* lse = lseOn ? hipdnn_plugin_sdk::findDeviceBuffer(
                                binding.stats, deviceBuffers, numDeviceBuffers)
                                .ptr
                          : o;
        const int32_t lseFlag = lseOn ? 1 : 0;
        // The bias, when one is bound; otherwise O stands in, and the objects built
        // without a bias never read it.
        void* bias = binding.bias != NO_BIAS ? hipdnn_plugin_sdk::findDeviceBuffer(
                                                   binding.bias, deviceBuffers, numDeviceBuffers)
                                                   .ptr
                                             : o;
        if(preparedSdpa.zeroBiasAt().has_value())
        {
            bias = stageZeroBias(workspace,
                                 *preparedSdpa.zeroBiasAt(),
                                 problem.seqLenKv,
                                 handle.getStream(),
                                 "flydsl_sdpa_cdna",
                                 cdnaElementBytes(problem.dataType));
        }
        const auto& biasStrides = preparedSdpa.biasStrides();
        // Read by the strided bias objects only (vendored-kernel modification 31).
        const int32_t biasF32 = biasStrides.f32 ? 1 : 0;

        const auto qLayout
            = bshdLayout(problem.batch, problem.seqLenQ, problem.numHeads, problem.headDim);
        const auto kvLayout
            = bshdLayout(problem.batch, problem.seqLenKv, problem.numKvHeads, problem.headDim);
        const auto seqLenQ = static_cast<int32_t>(problem.seqLenQ);
        const auto seqLenKv = static_cast<int32_t>(problem.seqLenKv);
        const auto diagOffset = static_cast<int32_t>(binding.diagOffset);
        const auto numHeads = static_cast<int32_t>(problem.numHeads);
        const auto numKvHeads = static_cast<int32_t>(problem.numKvHeads);
        // V's own group (vendored-kernel modification 42): V's head is q_head / vGroup.
        const auto vGroup = static_cast<int32_t>(problem.numHeads / problem.numVHeads);
        const auto& strides = preparedSdpa.strides();
        const auto i32 = [](int64_t value) { return static_cast<int32_t>(value); };
        const int32_t zero = 0;
        const auto& kernel = preparedSdpa.kernelForStream(handle.getStream());
        // The attention sink, when one is bound; otherwise O stands in and sink_on is
        // SINK_OFF. sink_on names the sink's dtype: FLOAT, or the query's (vendored-kernel
        // modifications 36, 41).
        const bool hasSink = binding.sink != NO_SINK;
        void* sink = hasSink ? hipdnn_plugin_sdk::findDeviceBuffer(
                                   binding.sink, deviceBuffers, numDeviceBuffers)
                                   .ptr
                             : o;
        const auto sinkStride = static_cast<int32_t>(binding.sinkStride);
        const int32_t sinkOn = binding.sinkOn();
        // The split workspace: the partial O, then the partial LSEs. Unread with one split,
        // when O stands in.
        const auto splits = static_cast<int32_t>(preparedSdpa.splits());
        void* wsO = splits > 1 ? workspace : o;
        void* wsLse = splits > 1
                          ? static_cast<void*>(
                                static_cast<char*>(workspace)
                                + static_cast<size_t>(problem.batch * problem.numHeads
                                                      * problem.seqLenQ * splits * problem.headDimV)
                                      * sizeof(float))
                          : o;
        // Padding (vendored-kernel modification 32): each batch's query and key lengths, in
        // the generic kernel's cu_seqlens slots, and its varlen flags in the page-table
        // stride's; a dense launch passes O for both and no flag, and loads nothing.
        // seq_len_kv alone over packed sequences: the query lengths are Q's table one entry on
        // (queryLengthsArgument).
        void* seqLensQ
            = binding.padded()
                  ? queryLengthsArgument(hipdnn_plugin_sdk::findDeviceBuffer(
                                             binding.seqLenQ, deviceBuffers, numDeviceBuffers)
                                             .ptr,
                                         binding.seqLenQ,
                                         binding.raggedOffsetQ,
                                         binding.queryCumulative)
                  : o;
        void* seqLensKv = binding.padded() ? hipdnn_plugin_sdk::findDeviceBuffer(
                                                 binding.seqLenKv, deviceBuffers, numDeviceBuffers)
                                                 .ptr
                                           : o;
        // Packed (THD) sequences (modification 34): the row-offset tables in their own slots;
        // the flag says to read them. A packed sequence's diagonal moves with its own lengths,
        // as a padded batch's does.
        void* rowOffsetsQ = binding.packed()
                                ? hipdnn_plugin_sdk::findDeviceBuffer(
                                      binding.raggedOffsetQ, deviceBuffers, numDeviceBuffers)
                                      .ptr
                                : o;
        void* rowOffsetsK = binding.packed()
                                ? hipdnn_plugin_sdk::findDeviceBuffer(
                                      binding.raggedOffsetK, deviceBuffers, numDeviceBuffers)
                                      .ptr
                                : o;
        void* rowOffsetsV = binding.packed()
                                ? hipdnn_plugin_sdk::findDeviceBuffer(
                                      binding.raggedOffsetV, deviceBuffers, numDeviceBuffers)
                                      .ptr
                                : o;
        void* rowOffsetsO = binding.packed()
                                ? hipdnn_plugin_sdk::findDeviceBuffer(
                                      binding.raggedOffsetO, deviceBuffers, numDeviceBuffers)
                                      .ptr
                                : o;
        void* rowOffsetsLse = (binding.packed() && lseOn)
                                  ? hipdnn_plugin_sdk::findDeviceBuffer(
                                        binding.raggedOffsetStats, deviceBuffers, numDeviceBuffers)
                                        .ptr
                                  : rowOffsetsQ;
        const bool perSequence = binding.padded() || binding.packed();
        const int32_t varlenFlags
            = (binding.padded() ? VARLEN_PADDED : 0) | (binding.packed() ? VARLEN_PACKED : 0)
              | (perSequence && binding.bottomRight != 0 ? VARLEN_BOTTOM_RIGHT : 0)
              | (binding.packed()
                         && queryLengthsFromOffsets(
                             binding.seqLenQ, binding.raggedOffsetQ, binding.queryCumulative)
                     ? VARLEN_QUERY_FROM_TABLE
                     : 0)
              | (binding.queryCumulative ? VARLEN_CU_SEQ_Q : 0)
              | (binding.keyCumulative ? VARLEN_CU_SEQ_KV : 0);
        // Dropout (vendored-kernel modification 33): the seed and offset1 pointers, offset2's
        // two words, the keep threshold and the scale; read only by a dropout object.
        const auto dropout = cdnaDropoutArgs(binding,
                                             preparedSdpa.philoxSources(),
                                             deviceBuffers,
                                             numDeviceBuffers,
                                             workspace,
                                             o,
                                             handle.getStream());
        const auto offset2Low = static_cast<int32_t>(static_cast<uint32_t>(dropout.offset2));
        const auto offset2High = static_cast<int32_t>(static_cast<uint32_t>(dropout.offset2 >> 32));

        // A tensor the launch does not use is passed as O, as upstream's launchers do; the
        // kernels as built never read it. Changing these argument lists means changing
        // dualwaveSignature() / genericSignature() with them.
        if(preparedSdpa.dualwave())
        {
            const auto dw = buildDualwaveLaunchArgs(binding,
                                                    problem,
                                                    strides,
                                                    biasStrides,
                                                    scale,
                                                    deviceBuffers,
                                                    numDeviceBuffers,
                                                    bias);
            kernel.launch(handle.getStream(),
                          dw.q,
                          dw.qLayout,
                          dw.k,
                          dw.kvLayout,
                          dw.v,
                          dw.kvLayout,
                          dw.o,
                          dw.qLayout,
                          dw.lse,
                          dw.qLayout, // read for its pointer only
                          dw.o, // DebugCounts
                          dw.qLayout,
                          dw.seqLensQ,
                          dw.qLayout, // read for its pointer only
                          dw.seqLensKv,
                          dw.qLayout, // read for its pointer only
                          dw.o, // BlockTable
                          dw.qLayout,
                          dw.bias,
                          dw.qLayout, // read for its pointer only
                          dw.o, // AlibiSlopes
                          dw.qLayout,
                          dw.sink,
                          dw.qLayout,
                          dw.seqLenQ,
                          dw.seqLenKv,
                          dw.strideQSeq,
                          dw.strideKvSeq,
                          dw.headDim,
                          zero,
                          dw.strideBiasQ,
                          zero,
                          dw.scale,
                          dw.numHeads,
                          dw.numKvHeads,
                          dw.lseFlag,
                          dw.diagOffset,
                          dw.strideQBatch,
                          dw.strideQHead,
                          dw.strideOBatch,
                          dw.strideOSeq,
                          dw.strideOHead,
                          dw.strideKvBatch,
                          dw.strideKvHead,
                          dw.strideBiasBatch,
                          dw.strideBiasHead,
                          dw.windowLo,
                          dw.strideVSeq,
                          dw.strideVBatch,
                          dw.strideVHead,
                          dw.sinkStride,
                          dw.sinkOn,
                          dw.strideLseBatch,
                          dw.strideLseHead,
                          dw.strideLseSeq,
                          dw.varlenFlags);
            return;
        }
        kernel.launch(handle.getStream(),
                      q,
                      qLayout,
                      k,
                      kvLayout,
                      v,
                      kvLayout,
                      o,
                      qLayout,
                      lse,
                      qLayout, // read for its pointer only
                      seqLenQ,
                      seqLenKv,
                      seqLensQ,
                      qLayout, // read for its pointer only
                      seqLensKv,
                      qLayout, // read for its pointer only
                      o, // BlockTable
                      qLayout,
                      varlenFlags,
                      scale,
                      numHeads,
                      numKvHeads,
                      i32(strides.q.sequence),
                      i32(strides.kv.sequence),
                      lseFlag,
                      diagOffset,
                      i32(strides.q.batch),
                      i32(strides.q.head),
                      i32(strides.o.batch),
                      i32(strides.o.sequence),
                      i32(strides.o.head),
                      i32(strides.kv.batch),
                      i32(strides.kv.head),
                      static_cast<int32_t>(binding.windowLo),
                      bias,
                      qLayout, // read for its pointer only
                      i32(biasStrides.query),
                      i32(biasStrides.batch),
                      i32(biasStrides.head),
                      i32(strides.v.sequence),
                      i32(strides.v.batch),
                      i32(strides.v.head),
                      preparedSdpa.headDimArgument(),
                      wsO,
                      qLayout, // read for its pointer only
                      wsLse,
                      qLayout,
                      splits,
                      sink,
                      qLayout, // read for its pointer only
                      sinkStride,
                      sinkOn,
                      i32(strides.lse.batch),
                      i32(strides.lse.head),
                      i32(strides.lse.sequence),
                      i32(biasStrides.key),
                      biasF32,
                      rowOffsetsQ,
                      qLayout, // read for its pointer only
                      rowOffsetsK,
                      qLayout, // read for its pointer only
                      dropout.seed,
                      qLayout, // read for its pointer only
                      dropout.offset1,
                      qLayout, // read for its pointer only
                      offset2Low,
                      offset2High,
                      dropout.threshold,
                      dropout.scale,
                      vGroup,
                      rowOffsetsV,
                      qLayout, // read for its pointer only
                      rowOffsetsO,
                      qLayout, // read for its pointer only
                      rowOffsetsLse,
                      qLayout, // read for its pointer only
                      i32(binding.mulQ),
                      i32(binding.mulK),
                      i32(binding.mulV),
                      i32(binding.mulO),
                      i32(binding.mulStats));
        // The keep mask the launch above applied, on its stream after it (a dropout object is
        // never a split one).
        if(preparedSdpa.dropoutMask().has_value())
        {
            preparedSdpa.dropoutMask()->launch(handle.getStream(),
                                               deviceBuffers,
                                               numDeviceBuffers,
                                               dropout.seed,
                                               dropout.offset1,
                                               static_cast<int64_t>(dropout.offset2),
                                               dropout.threshold);
        }
        if(splits > 1)
        {
            const auto mergeVarlenFlags
                = preparedSdpa.splitVFollowsQk()
                      ? static_cast<int32_t>((static_cast<uint32_t>(problem.headDimV) << 16)
                                             | (static_cast<uint32_t>(varlenFlags) & 0xFFFFU))
                      : varlenFlags;
            // Changing this argument list means changing mergeSignature() with it.
            preparedSdpa.mergeForStream(handle.getStream())
                .launch(handle.getStream(),
                        o,
                        qLayout,
                        lse,
                        qLayout,
                        wsO,
                        qLayout,
                        wsLse,
                        qLayout,
                        seqLenQ,
                        numHeads,
                        lseFlag,
                        splits,
                        i32(strides.o.batch),
                        i32(strides.o.sequence),
                        i32(strides.o.head),
                        sink,
                        qLayout,
                        sinkStride,
                        sinkOn,
                        i32(strides.lse.batch),
                        i32(strides.lse.head),
                        i32(strides.lse.sequence),
                        seqLensQ,
                        qLayout, // read for its pointer only
                        o, // RowOffQ
                        qLayout,
                        mergeVarlenFlags);
        }
    }

private:
    /// Whether @p kernel, launched for @p binding, reads the zero bias: a bias object for a
    /// graph without a bias of its own.
    static bool readsZeroBias(const FlydslSdpaCdnaBinding& binding, const KernelDefinition& kernel)
    {
        return binding.bias == NO_BIAS && integerMetadata(kernel, HAS_BIAS_FIELD) == 1;
    }

    /// The workspace bytes a launch takes before the zero bias: a split launch's partials, or
    /// a dropout seed and offset given by value.
    static size_t workspaceBeforeZeroBias(const MatchContext& context,
                                          const FlydslSdpaCdnaBinding& binding,
                                          const SdpaProblem& problem,
                                          const CdnaTile& tile)
    {
        if(!tile.splitKv)
        {
            return cdnaPhiloxSources(context, binding).needWorkspace() ? DROPOUT_WORKSPACE_BYTES
                                                                       : 0;
        }
        const auto bytes
            = splitWorkspaceBytes(problem,
                                  candidateSplits(problem,
                                                  tile,
                                                  context.deviceProperties.multiProcessorCount,
                                                  binding.causal,
                                                  binding.diagOffset,
                                                  binding.windowLo));
        if(!bytes.has_value())
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                "flydsl_sdpa_cdna: the split workspace exceeds 32-bit addressing");
        }
        return *bytes;
    }

    const compilation::IKernelCompiler& _kernelCompiler;
    const compilation::KpackKernelLoader& _kpackLoader;
    CdnaFamily _family;
};

} // namespace hip_kernel_provider::kernel_ingestor_engine::flydsl_sdpa_cdna

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_FLYDSL
