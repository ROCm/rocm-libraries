// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>

#include <hipdnn_plugin_sdk/PluginException.hpp>

#include "engines/kernel_ingestor_engine/packs/UnifiedAttentionGeometry.hpp"

/**
 * @file Gfx942AttentionUnified3dGeometry.hpp
 * @brief The split rule, tile rule, launch geometry and workspace layout gfx942 unified
 *        3D (split-KV) strided decode restates from rocKE's Python launch path.
 *
 * rocKE launches the segment kernel and then the reduce kernel from Python; the ingestor
 * engine relaunches the same binaries from C++. Nothing compares the two halves, and a
 * mismatch does not fault -- the kernels compute something else. Every function below
 * cites the Python it restates (paths relative to `rocke/library`, or to
 * `rocke/platform/python` for `rocke/helpers`).
 *
 * Scope: the problem `dispatch/attention/common.py::_problem` builds for a strided
 * single-token decode request: `total_q = num_seqs = batch`, `max_seqlen_q = 1`,
 * fp16/bf16 (no fp8 K/V), no sliding window, `target_ctas = 0`. The strided entry of
 * `run_unified_attention_torch` (`kernels/common/attention_unified.py`) ALSO accepts
 * sliding window, softcap and `target_ctas` (`dispatch/attention/strided_decode.py`
 * lists `sliding_window`), but this header restates `_num_segments` only for
 * `sliding_window == 0` and `target_ctas == 0`. With a sliding window rocKE returns the
 * raw `select_3d` count instead (e.g. B4/Hq32/Hkv8/D128/block16/Skv8192 at 304 CUs:
 * 32 there vs 38 here). The engine MUST refuse sliding-window graphs (v1 decision) and
 * must not pass `target_ctas`.
 *
 * Header-only and dependency-light on purpose: pure functions, testable with no HIP
 * context and nothing to mock.
 */
namespace hip_kernel_provider::kernel_ingestor_engine
{

/// Lanes of one CDNA wave64 CTA: both kernels launch one wave
/// (`_get_3d_pipeline`: `wave_size = 64`, `seg_waves = 1` off gfx1250).
inline constexpr int64_t GFX942_UNIFIED_3D_WAVE_LANES = 64;

/// The fixed CU count the D128 decode pre-bump clamp targets, whatever the live count
/// (`kernels/common/attention_unified.py::_PRE_BUMP_CUS`).
inline constexpr int64_t GFX942_PRE_BUMP_CUS = 120;

/**
 * @brief The KV tile override the gfx942 3D segment kernel is built with, or none.
 *
 * Restates `kernels/common/attention_unified.py::_gfx942_3d_tile_size_override`:
 *
 *     if not (arch == "gfx942" and problem.head_size >= 128 and problem.block_size >= 32):
 *         return None
 *     return problem.block_size // 2
 *
 * A compiled variant records the resolved tile (`tile_size_override` or `block_size`,
 * `kernels/gfx942/attention_tiled_3d.py::resolved_tile_size_override`), so the engine
 * needs this to name the variant rocKE would run.
 */
inline std::optional<int64_t> gfx942TileSizeOverride(int64_t headSize, int64_t blockSize)
{
    if(headSize < 128 || blockSize < 32)
    {
        return std::nullopt;
    }
    return blockSize / 2;
}

/// The KV tile in tokens: the override, else one block per tile
/// (`kernels/gfx942/attention_tiled_3d.py::tile_size`).
inline int64_t gfx942ResolvedTileSize(int64_t headSize, int64_t blockSize)
{
    return gfx942TileSizeOverride(headSize, blockSize).value_or(blockSize);
}

namespace detail
{

/// `rocke/helpers/attention.py::next_power_of_2` (and `_next_power_of_2`).
inline int64_t gfx942NextPowerOf2(int64_t x)
{
    int64_t p = 1;
    while(p < x)
    {
        p <<= 1;
    }
    return p;
}

/// The AITER split formula of `rocke/helpers/attention.py::select_3d_config` for a 2D
/// grid of @p num2d programs at target @p targetCtas:
///
///     segments = min(next_power_of_2(ceil(target / num_2d)), 128)
///     segments = max(segments, 16 if block_size <= 16 else 8)
inline int64_t gfx942SplitFormula(int64_t num2d, int64_t blockSize, int64_t targetCtas)
{
    int64_t segments = gfx942NextPowerOf2((targetCtas + num2d - 1) / num2d);
    segments = segments < 128 ? segments : 128;
    const int64_t minSegments = blockSize <= 16 ? 16 : 8;
    return segments > minSegments ? segments : minSegments;
}

/// `select_3d`'s count: the split formula with the prefill upper bound
/// `num_2d = UnifiedAttentionProblem.total_num_q_blocks_upper_bound * num_kv_heads` (rocKE):
///
///     block_m = 16 if qpk <= 16 else next_power_of_2(qpk)
///     num_2d = (total_q // (block_m // qpk) + num_seqs) * num_kv_heads
inline int64_t gfx942AiterSegments(
    int64_t batch, int64_t hq, int64_t hkv, int64_t blockSize, int64_t targetCtas)
{
    const int64_t qpk = hq / hkv;
    const int64_t blockM = qpk <= 16 ? 16 : gfx942NextPowerOf2(qpk);
    const int64_t blockQ = blockM / qpk;
    // total_q == num_seqs == batch for single-token decode.
    return gfx942SplitFormula((batch / blockQ + batch) * hkv, blockSize, targetCtas);
}

/// gfx942SplitRuleSegments() before its workspace cap: rules 1-3 of its comment
/// (`_num_segments_unbounded`). The inputs are already validated.
inline int64_t gfx942PreferredSegments(int64_t batch,
                                       int64_t hq,
                                       int64_t hkv,
                                       int64_t headSize,
                                       int64_t blockSize,
                                       int64_t seqlenK,
                                       int64_t numCus)
{
    // _gfx942_3d_decode_ctas_per_segment
    const int64_t ctas = batch * hkv;
    if((headSize == 64 || headSize == 128) && blockSize == 16
       && (ctas * 16 >= numCus || seqlenK < 8192))
    {
        const int64_t perCu = headSize == 64 ? 6 : 4;
        const int64_t cap = seqlenK < 8192 ? 64 : 128;
        const int64_t split = perCu * numCus / ctas;
        const int64_t capped = split < cap ? split : cap;
        return capped > 2 ? capped : 2;
    }

    // Head-size-256 decode (block_size 16): about 2 CTAs per CU.
    if(headSize == 256 && blockSize == 16)
    {
        const int64_t split = 2 * numCus / ctas;
        int64_t capped = split < 128 ? split : 128;
        const int64_t kvCap = seqlenK / 32;
        capped = capped < kvCap ? capped : kvCap;
        return capped > 2 ? capped : 2;
    }

    const int64_t segments = detail::gfx942AiterSegments(batch, hq, hkv, blockSize, numCus * 4);
    if(seqlenK <= 2048)
    {
        if(headSize == 64)
        {
            return segments < 32 ? segments : 32;
        }
        if(headSize == 128)
        {
            return segments < 16 ? segments : 16;
        }
        if(headSize != 256)
        {
            return segments < 64 ? segments : 64;
        }
        return segments;
    }
    if(headSize == 128 && seqlenK < 32768)
    {
        // _pre_bump_segments(decode_grid=True): num_2d = num_seqs * num_kv_heads at
        // target _PRE_BUMP_CUS * 4 = 480.
        const int64_t preBump
            = detail::gfx942SplitFormula(batch * hkv, blockSize, GFX942_PRE_BUMP_CUS * 4);
        return segments < preBump ? segments : preBump;
    }
    return segments;
}

} // namespace detail

/**
 * @brief The split-KV segment count rocKE runs for one strided decode problem.
 *
 * Restates `kernels/common/attention_unified.py::_num_segments(problem, "gfx942")` for
 * the problem in this file's scope (sliding_window 0, target_ctas 0, no fp8 K/V,
 * max_seqlen_q 1). Its inputs, and nothing else, are what that function reads there:
 *
 *  1. Decode split rule, when `_gfx942_3d_decode_ctas_per_segment` admits the problem
 *     (head_size 64 or 128, block_size 16, and `ctas * 16 >= num_cus or
 *     max_seqlen_k < 8192`, with `ctas = num_seqs * num_kv_heads`):
 *
 *         per_cu = 6 if head_size == 64 else 4
 *         cap = 64 if max_seqlen_k < 8192 else 128
 *         return max(2, min(per_cu * num_cus // ctas, cap))
 *
 *  2. Head-size-256 decode with block_size 16, about 2 CTAs per CU:
 *
 *         return max(2, min(2 * num_cus // ctas, 128, max_seqlen_k // 32))
 *
 *     `max_seqlen_k // 32` caps over-splitting; it does not give every segment 32 keys
 *     (the kernel splits whole tiles, so trailing segments can be short or empty), and
 *     the floor of 2 wins below 64 keys.
 *
 *  3. Otherwise `segments` = `select_3d()` at target `num_cus * 4`
 *     (`_effective_target_ctas`), `pre_bump` = the split formula on the decode grid
 *     (`num_2d = num_seqs * num_kv_heads`) at `_PRE_BUMP_CUS * 4 = 480`
 *     (`_pre_bump_segments(problem, decode_grid=True)`), and the measured decode clamps:
 *
 *         if max_seqlen_k <= 2048:
 *             D64 -> min(segments, 32); D128 -> min(segments, 16);
 *             D256 -> segments; other D -> min(segments, 64)
 *         elif head_size == 128 and max_seqlen_k < 32768:
 *             min(segments, pre_bump)
 *         else: segments
 *
 *  4. `_num_segments` then caps the count from 1-3 so the segment workspace stays
 *     addressable: a count whose `segm_output` [batch, hq, segments, head_size] fits the
 *     kernels' signed 32-bit element offsets is kept; otherwise the largest power of two
 *     below it that fits (at least 1; unifiedAttentionMaxSegmentsFittingI32()), by the
 *     same rule as gfx942Unified3dIndicesFitInt32().
 *
 * The dtype reaches `select_3d_config` only as `element_size`, which it ignores.
 *
 * @param numCus The CU count `_resolve_num_cus` yields (live count on a gfx942 box, not
 *        floored; 120 off-box).
 */
inline int64_t gfx942SplitRuleSegments(int64_t batch,
                                       int64_t hq,
                                       int64_t hkv,
                                       int64_t headSize,
                                       int64_t blockSize,
                                       int64_t seqlenK,
                                       int64_t numCus)
{
    if(batch <= 0 || hq <= 0 || hkv <= 0 || headSize <= 0 || blockSize <= 0 || seqlenK < 0
       || numCus <= 0 || hq % hkv != 0)
    {
        throw hipdnn_plugin_sdk::HipdnnPluginException(
            HIPDNN_PLUGIN_STATUS_BAD_PARAM,
            "gfx942 unified 3d: split rule needs positive batch, heads, head size, block "
            "size and CU count, non-negative seqlen_k, and num_query_heads divisible by "
            "num_kv_heads");
    }

    const int64_t preferred
        = detail::gfx942PreferredSegments(batch, hq, hkv, headSize, blockSize, seqlenK, numCus);
    if(unifiedAttentionSegmentScratchFitsI32(batch, hq, preferred, headSize))
    {
        return preferred;
    }
    return unifiedAttentionMaxSegmentsFittingI32(batch, hq, headSize, preferred);
}

/// The segment launch and the reduce launch, in launch order.
struct Gfx942AttentionUnified3dGeometry
{
    UnifiedAttentionLaunchGeometry segment;
    UnifiedAttentionLaunchGeometry reduce;
};

/**
 * @brief The two launches of one strided decode problem.
 *
 * Restates `kernels/common/attention_unified.py::_get_3d_pipeline`:
 *
 *     seg grid = (_num_q_blocks(problem, block_q, decode_grid), num_kv_heads, num_segments)
 *     red grid = (total_q, num_query_heads, 1)
 *     block    = (64, 1, 1) for both on gfx942
 *
 * Strided decode always runs the decode grid (`_strided_3d_specs_from_problem` sets
 * `use_decode_grid = _use_decode_grid(problem)`, true for all-decode on gfx942), so the
 * q-block axis is `num_seqs` (`_num_q_blocks`). `total_q == batch`.
 */
inline Gfx942AttentionUnified3dGeometry
    gfx942AttentionUnified3dGeometry(int64_t batch, int64_t hq, int64_t hkv, int64_t numSegments)
{
    if(batch <= 0 || hq <= 0 || hkv <= 0 || numSegments <= 0)
    {
        throw hipdnn_plugin_sdk::HipdnnPluginException(
            HIPDNN_PLUGIN_STATUS_BAD_PARAM,
            "gfx942 unified 3d: geometry needs positive batch, heads and segment count");
    }
    Gfx942AttentionUnified3dGeometry g;
    g.segment = {static_cast<unsigned>(batch),
                 static_cast<unsigned>(hkv),
                 static_cast<unsigned>(numSegments),
                 static_cast<unsigned>(GFX942_UNIFIED_3D_WAVE_LANES)};
    g.reduce = {static_cast<unsigned>(batch),
                static_cast<unsigned>(hq),
                1u,
                static_cast<unsigned>(GFX942_UNIFIED_3D_WAVE_LANES)};
    return g;
}

/// Byte offsets of each workspace region, and the total size.
struct Gfx942AttentionUnified3dWorkspace
{
    int64_t segmOutput = 0;
    int64_t segmMax = 0;
    int64_t segmExpsum = 0;
    int64_t sequsedK = 0;
    int64_t cuSeqlensQ = 0;
    int64_t totalBytes = 0;
};

/**
 * @brief One workspace buffer holding everything the two kernels read or write that the
 *        graph does not provide.
 *
 * The f32 split-KV scratch comes first, laid out by unifiedAttentionSegmentScratchLayout()
 * (the layout gfx950 3D uses after its identity metadata). The strided entry of
 * `run_unified_attention_torch` also takes caller-owned device metadata the engine must
 * materialize, placed after the scratch: `seqused_k`, a contiguous int32 `[B]` of KV
 * lengths, and `cu_seqlens_q`, a contiguous int32 `[B+1]` of query offsets
 * `[0, 1, ..., B]`. Each region starts on a 256-byte boundary; the total is rounded up to
 * one too.
 */
inline Gfx942AttentionUnified3dWorkspace gfx942AttentionUnified3dWorkspace(int64_t batch,
                                                                           int64_t hq,
                                                                           int64_t numSegments,
                                                                           int64_t headSize)
{
    // total_q == batch: decode serves one query token per sequence.
    const auto scratch = unifiedAttentionSegmentScratchLayout(0, batch, hq, numSegments, headSize);
    if(!scratch.has_value())
    {
        throw hipdnn_plugin_sdk::HipdnnPluginException(
            HIPDNN_PLUGIN_STATUS_BAD_PARAM,
            "gfx942 unified 3d: workspace needs positive batch, heads, segments, head size, and "
            "a segm_output the kernels' signed 32-bit element offsets can address");
    }
    constexpr std::size_t I32_BYTES = sizeof(int32_t);
    const std::size_t cuSeqlensQ
        = scratch->endOffset
          + detail::alignWorkspaceSection(static_cast<std::size_t>(batch) * I32_BYTES);
    const std::size_t totalBytes
        = cuSeqlensQ
          + detail::alignWorkspaceSection(static_cast<std::size_t>(batch + 1) * I32_BYTES);
    Gfx942AttentionUnified3dWorkspace w;
    w.segmOutput = static_cast<int64_t>(scratch->segmOutputOffset);
    w.segmMax = static_cast<int64_t>(scratch->segmMaxOffset);
    w.segmExpsum = static_cast<int64_t>(scratch->segmExpsumOffset);
    w.sequsedK = static_cast<int64_t>(scratch->endOffset);
    w.cuSeqlensQ = static_cast<int64_t>(cuSeqlensQ);
    w.totalBytes = static_cast<int64_t>(totalBytes);
    return w;
}

/**
 * @brief Can the segment and reduce kernels address every tensor of this shape?
 *
 * The kernels compute flat element offsets in signed 32-bit integers
 * (`kernels/gfx942/attention_tiled_3d.py`, `TensorDescriptor.naive(...).offset` in
 * `rocke/helpers/transforms.py`, lowered to an i32 `getelementptr`, which sign-extends), so an
 * offset past INT32_MAX wraps negative and the stores land before the buffer. The tensors are
 * `segm_output` `[token, head, seg, dim]`, `segm_max` / `segm_expsum` `[token, head, seg]`,
 * and Q and O `[token, head, dim]`; `segm_output` is the largest, so it is the one that binds.
 *
 * The rule lives in unifiedAttentionSegmentScratchLayout(), which the workspace function above
 * also calls (total_q == batch here), so the matcher and the launch path cannot disagree.
 * This matches `_check_3d_workspace_addr_width` on the Python launch path.
 *
 * K and V are addressed through i64 bases and buffer resources instead (stridedKvRefusal
 * bounds them). False for non-positive inputs. Total: never throws.
 */
inline bool
    gfx942Unified3dIndicesFitInt32(int64_t batch, int64_t hq, int64_t numSegments, int64_t headSize)
{
    return unifiedAttentionSegmentScratchFitsI32(batch, hq, numSegments, headSize);
}

/// The head sizes hipkernel:Gfx942AttentionUnified3d ships. rocKE's strided decode also
/// admits 192; the catalog builds no kernel for it.
inline bool gfx942Unified3dServesHeadSize(int64_t headSize)
{
    return headSize == 64 || headSize == 128 || headSize == 256;
}

/// The (head size, GQA ratio) cells hipkernel:Gfx942AttentionUnified3d ships. rocKE's strided
/// decode admits every ratio from 1 to 16 (it masks the unused rows of the 16-row query
/// tile); the catalog builds ratios 1 to 8 and 16 at head sizes 64 and 128, and 1, 2, 4, 8
/// and 16 at 256, which keeps it within its AOT budget.
inline bool gfx942Unified3dServesHeadSizeRatio(int64_t headSize, int64_t ratio)
{
    if(headSize == 64 || headSize == 128)
    {
        return (ratio >= 1 && ratio <= 8) || ratio == 16;
    }
    if(headSize == 256)
    {
        return ratio == 1 || ratio == 2 || ratio == 4 || ratio == 8 || ratio == 16;
    }
    return false;
}

/// gfx942Unified3dServesHeadSizeRatio for a head pair. Mirrors rocKE's check_head_counts, which
/// the split-KV reduce's pack-time predicate (supports_split_kv_reduce) applies: both counts
/// positive and the query heads grouping evenly over the KV heads; a pair that fails has no
/// ratio. hipkernel:Gfx942AttentionUnified2D declines decode at exactly these shapes, so both
/// engines read this one rule.
inline bool gfx942Unified3dServesShape(int64_t headSize, int64_t numQueryHeads, int64_t numKvHeads)
{
    return numQueryHeads > 0 && numKvHeads > 0 && numQueryHeads % numKvHeads == 0
           && gfx942Unified3dServesHeadSizeRatio(headSize, numQueryHeads / numKvHeads);
}

} // namespace hip_kernel_provider::kernel_ingestor_engine
