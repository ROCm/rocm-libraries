// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <numeric>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "engines/kernel_ingestor_engine/packs/ConvAotGeometryCommon.hpp"

/// @file ConvWgradAotGeometry.hpp
/// The launch contract of the shape-generic backward-weight (wgrad) AOT-instance engines,
/// hipkernel:Gfx950ConvWgradAot and hipkernel:Gfx1250ConvWgradAot (one per Target): the
/// instances a catalog describes, the problem the engine matches, and the launch plan of one
/// instance on one problem. Ports conv_wgrad_aot_plan of the rocKE adapter
/// rocke/library/builders/common/convolution_backward_filter.py, which is rocKE's own offer
/// (identity_supports_problem, direct_spec_for_problem) plus the launch bounds; a golden-
/// vector oracle compares the two plan for plan by digest (serializePlan / planDigest) over
/// the shipped catalog.
///
/// PORTING STATUS: TestGfx950ConvWgradGeometry compares every plan of this file with the
/// adapter's, by digest, for every shipped instance on every golden problem of
/// Gfx950ConvWgradAotTestVectors.hpp (regenerated with the catalog, and checked against it
/// by IngestorGenerator's test_make_conv_wgrad_aot_test_vectors.py): implicit GEMM single-
/// and two-stage, group_merge > 1 included, and every shipped direct family. All
/// seven direct families' grid/block geometry (DirectWgradTiledSpec, WgradGatherSpec,
/// DwWgradMfmaSpec, GroupedWgradMfmaSpec, DwWgradLdsSpec, DwWgradColsSpec, DwWgradFoldSpec)
/// are ported from their own rocke/library/kernels/common/conv_direct_*.py modules, including
/// the five folded families' fold-helper wiring (taps/channels/workspace sizing), and every
/// direct step's kernarg VALUES are filled in (directWgradKernargs, ported from
/// conv_abi.conv_direct_args_signature(direction="wgrad") read fresh from source: p_N, p_Hi,
/// p_Wi, p_Ho, p_Wo, p_groups, p_total_c, p_total_k, dY's NHWK strides, X's NHWC strides --
/// filter/stride/pad/cpg/kpg are baked capabilities, not kernargs, so they are absent here).
/// direct_wgrad (plain, non-tiled) has zero instances in the shipped catalog and is an
/// explicit, named refusal rather than a guessed port. The implicit-GEMM kernarg block
/// (implicitGemmKernargs, including its magic-division field grouping) is checked on a
/// gfx950 device by IntegrationGpuGfx950ConvWgrad's dense, grouped, two-stage and
/// atomic-epilogue cases against the CPU reference.
///
/// gfx1250 (wave32): TestGfx1250ConvWgradGeometry compares the same way against
/// Gfx1250ConvWgradAotTestVectors.hpp. Its implicit-GEMM split-K degree comes from the fitted
/// policy (resolveWgradSplitKPolicy), not the gfx950 cost model, and its direct families are
/// the WMMA dense/grouped/depthwise pipelines, the depthwise FMA one, small-C/small-K, the
/// image-per-block direct_wgrad and the depthwise-stem direct_wgrad_dw_cols, each with the problem-dependent half of its rocKE validator
/// (the knob-only half ran when the catalog was built) and its launch geometry ported
/// (gfx1250 sections below).
namespace hip_kernel_provider::kernel_ingestor_engine::conv_wgrad_aot
{

// The helpers the conv AOT engines share (ConvAotGeometryCommon.hpp).
using conv_aot::boundedProduct;
using conv_aot::bufferRangesDoNotOverlap;
using conv_aot::ceilDiv;
using conv_aot::ceilDivSigned;
using conv_aot::fitsI32;
using conv_aot::GFX1250;
using conv_aot::GFX950;
using conv_aot::gridFits;
using conv_aot::I32_MAX;
using conv_aot::I32_MIN;
using conv_aot::LaunchGeometry;
using conv_aot::MagicDivision;
using conv_aot::magicDivision;
using conv_aot::MAX_BLOCK_THREADS;
using conv_aot::MAX_GRID_DIM;
using conv_aot::Target;
using conv_aot::wideProduct;

/// gfx950's wave size (the historical single-engine constant); a gfx1250 instance runs at
/// GFX1250.waveSize.
constexpr int64_t WAVE_SIZE = 64;
/// kernels.common.conv_implicit_gemm_wgrad._DEFAULT_WS_REPLICAS.
constexpr int64_t DEFAULT_WS_REPLICAS = 8;

/// The replica count a two-stage instance recording @p wsReplicas runs at: the value, or
/// DEFAULT_WS_REPLICAS when unset (0). kernels.common.conv_implicit_gemm_wgrad's
/// wgrad_ws_replicas.
constexpr int64_t effectiveWsReplicas(int64_t wsReplicas)
{
    return wsReplicas != 0 ? wsReplicas : DEFAULT_WS_REPLICAS;
}
/// Largest split-K degree a ws-store two-stage instance launches at, itself capped at the replica
/// slabs its binary was built with (slab bytes S x dW x 4). kernels.common.conv_implicit_gemm_wgrad's
/// WS_STORE_MAX_SPLIT.
constexpr int64_t WS_STORE_MAX_SPLIT = 16;
/// The split-K degree a ws-store instance of @p wsReplicas launches at when the resolver picks
/// @p resolved: one slab per K-slice, so at most WS_STORE_MAX_SPLIT and at most its R slabs
/// (kernels.common.conv_implicit_gemm_wgrad's wgrad_ws_store_split_k).
constexpr int64_t wsStoreSplitK(int64_t resolved, int64_t wsReplicas)
{
    return std::min({resolved, WS_STORE_MAX_SPLIT, effectiveWsReplicas(wsReplicas)});
}
/// The reduce helper's replica count an fp32-dW direct_wgrad_tiled instance casts its
/// workspace with (the adapter's TILED_CAST_WS_REPLICAS): one slab, a pure cast.
constexpr int64_t TILED_CAST_WS_REPLICAS = 1;
/// WgradReduceSpec's _DEFAULT_TILE_M / _DEFAULT_TILE_N (block_size 256).
constexpr int64_t REDUCE_TILE_M = 4;
constexpr int64_t REDUCE_TILE_N = 64;

// ---------------------------------------------------------------------------------------
// The problem (Gfx950ConvWgradProblem)
// ---------------------------------------------------------------------------------------

/// One backward-weight problem as the engine matches it. dY is [N, Ho, Wo, K] NHWK, X is
/// [N, Hi, Wi, C] NHWC and dW is [K, Y, X, C / groups] KYXC (A = dY, B = X, D = dW). Unlike
/// dgrad/fwd, wgrad runs the problem as the graph states it, except that an implicit-GEMM
/// instance the graph's problem refuses may run a non-overlapping patch problem's patch view
/// (patchView: the same bytes, run as the view's plan).
struct Problem
{
    int64_t n;
    int64_t hi;
    int64_t wi;
    int64_t c;
    int64_t k;
    int64_t y;
    int64_t x;
    int64_t strideH = 1;
    int64_t strideW = 1;
    int64_t padH = 0;
    int64_t padW = 0;
    int64_t dilationH = 1;
    int64_t dilationW = 1;
    int64_t groups = 1;
};

/// What the problem implies: the dY extents and the per-group channel counts.
struct Geometry
{
    int64_t ho;
    int64_t wo;
    int64_t cpg;
    int64_t kpg;
};

/// _problem_error: every extent/stride/dilation positive and in i32, padding nonnegative
/// and in i32, groups in [1, 65535] dividing C and K, NHWC layout, fp16/bf16 dtype, padded
/// extents and effective filters within i32, a positive dY, and -- unlike dgrad, whose
/// batch-slice escape valve shrinks what must fit -- dY/X/dW each within the i32 kernel ABI
/// as a WHOLE tensor (wgrad's reduction spans the entire batch N, so there is no per-image
/// slice).
inline std::optional<Geometry> deriveGeometry(const Problem& p)
{
    if(p.n <= 0 || p.n > I32_MAX || p.hi <= 0 || p.hi > I32_MAX || p.wi <= 0 || p.wi > I32_MAX
       || p.c <= 0 || p.c > I32_MAX || p.k <= 0 || p.k > I32_MAX || p.strideH <= 0
       || p.strideH > I32_MAX || p.strideW <= 0 || p.strideW > I32_MAX || p.dilationH <= 0
       || p.dilationH > I32_MAX || p.dilationW <= 0 || p.dilationW > I32_MAX || p.padH < 0
       || p.padH > I32_MAX || p.padW < 0 || p.padW > I32_MAX || p.groups < 1
       || p.groups > MAX_GRID_DIM || p.c % p.groups != 0 || p.k % p.groups != 0)
    {
        return std::nullopt;
    }
    // conv_aot::outputExtent: nullopt for any operand outside signed 32-bit descriptor
    // arithmetic or a nonpositive output (_problem_error's rules).
    const auto ho = conv_aot::outputExtent(p.hi, p.y, p.strideH, p.padH, p.dilationH);
    const auto wo = conv_aot::outputExtent(p.wi, p.x, p.strideW, p.padW, p.dilationW);
    if(!ho || !wo || *ho <= 0 || *wo <= 0)
    {
        return std::nullopt;
    }
    const auto cpg = p.c / p.groups;
    const auto kpg = p.k / p.groups;
    // dY, X and dW must each fit the i32 ABI as a whole (conservatively at fp32 dW width,
    // the widest a packaged family can bake): _problem_error's tensor_bytes(dw_bytes=4).
    const auto dyBytes = wideProduct({p.n, *ho, *wo, p.k, 2});
    const auto xBytes = wideProduct({p.n, p.hi, p.wi, p.c, 2});
    const auto dwBytes = wideProduct({p.k, p.y, p.x, cpg, 4});
    if(!dyBytes || !xBytes || !dwBytes || *dyBytes > I32_MAX || *xBytes > I32_MAX
       || *dwBytes > I32_MAX)
    {
        return std::nullopt;
    }
    return Geometry{*ho, *wo, cpg, kpg};
}

/// Gfx950ConvWgradProblem.tensor_bytes: (dY, X, dW) sizes, dW in dwBytes-byte elements (2
/// for an implicit-GEMM instance's native dtype, 4 for a direct instance's fp32
/// accumulator). std::nullopt only if deriveGeometry already refused -- callers derive
/// geometry first.
inline std::array<int64_t, 3> tensorBytes(const Problem& p, const Geometry& g, int64_t dwBytes = 2)
{
    return {p.n * g.ho * g.wo * p.k * 2,
            p.n * p.hi * p.wi * p.c * 2,
            p.k * p.y * p.x * g.cpg * dwBytes};
}

// ---------------------------------------------------------------------------------------
// The instance (Gfx950ConvWgradAotSpec)
// ---------------------------------------------------------------------------------------

/// kernel_family values.
enum class KernelFamily : int64_t
{
    IMPLICIT_GEMM = 0,
    DIRECT = 1,
    WGRAD_HELPER = 2,
};

/// direct_variant values (AOT_WGRAD_DIRECT_ALGORITHMS); an implicit-GEMM instance carries
/// NONE.
enum class DirectVariant : int64_t
{
    NONE,
    DIRECT_WGRAD,
    DIRECT_WGRAD_TILED,
    DIRECT_WGRAD_DW,
    DIRECT_WGRAD_DW_COLS,
    DIRECT_WGRAD_DW_MFMA,
    DIRECT_WGRAD_GATHER,
    DIRECT_WGRAD_GROUPED_MFMA,
    HELPER_FOLD, ///< direct_wgrad_fold
    HELPER_REDUCE, ///< direct_wgrad_reduce (kernels.conv.direct_variants.DIRECT_WGRAD_REDUCE)
    // gfx1250's (wave32) direct pipelines.
    DIRECT_WGRAD_WMMA, ///< DirectWgradWmmaSpec: dense, stride 1, adds fp32 into dW.
    DIRECT_WGRAD_GROUPED_WMMA, ///< GroupedWgradWmmaSpec: cpg == kpg in (4, 8), folded.
    DIRECT_WGRAD_SMALL_C, ///< DirectConvWgradSpec(small_c): fp32 replicas.
    DIRECT_WGRAD_SMALL_K, ///< DirectConvWgradSpec(small_c, small_k): fp32 replicas.
    DIRECT_DEPTHWISE_WGRAD, ///< DirectDepthwiseWgradSpec: fp32 replicas.
    DIRECT_DEPTHWISE_WGRAD_WMMA, ///< DwWgradWmmaSpec: fp32 replicas, per-axis padding.
    /// direct_wgrad_slab_fold: packaged as a fold helper whose instance_id is its rocKE label
    /// (applyLabel); sums a slab tiled instance's fp32 slabs into dW.
    HELPER_SLAB_FOLD,
};

/// Whether @p variant stores one partial slot per partition into a scratch instead of
/// atomic-adding into dW directly (DIRECT_WGRAD_FOLDED), and needs HELPER_FOLD after it.
inline bool isFoldedVariant(DirectVariant variant)
{
    switch(variant)
    {
    case DirectVariant::DIRECT_WGRAD_DW:
    case DirectVariant::DIRECT_WGRAD_DW_COLS:
    case DirectVariant::DIRECT_WGRAD_DW_MFMA:
    case DirectVariant::DIRECT_WGRAD_GATHER:
    case DirectVariant::DIRECT_WGRAD_GROUPED_MFMA:
    case DirectVariant::DIRECT_WGRAD_GROUPED_WMMA:
        return true;
    default:
        return false;
    }
}

/// Whether the fold of @p variant is per output channel (KH*KW*cpg taps) rather than per
/// depthwise group (KH*KW) -- _PER_CHANNEL_FOLD_VARIANTS.
inline bool isPerChannelFold(DirectVariant variant)
{
    return variant == DirectVariant::DIRECT_WGRAD_GATHER
           || variant == DirectVariant::DIRECT_WGRAD_GROUPED_MFMA
           || variant == DirectVariant::DIRECT_WGRAD_GROUPED_WMMA;
}

/// Whether @p variant adds into ws_replicas fp32 copies of dW that the reduce helper folds
/// (kernels.conv.direct_variants.DIRECT_WGRAD_TWO_STAGE; gfx1250's packaged members).
inline bool isTwoStageDirectVariant(DirectVariant variant)
{
    switch(variant)
    {
    case DirectVariant::DIRECT_WGRAD:
    case DirectVariant::DIRECT_WGRAD_SMALL_C:
    case DirectVariant::DIRECT_WGRAD_SMALL_K:
    case DirectVariant::DIRECT_DEPTHWISE_WGRAD:
    case DirectVariant::DIRECT_DEPTHWISE_WGRAD_WMMA:
        return true;
    default:
        return false;
    }
}

/// Whether @p variant's KRSC-shaped fp32 scratch is the depthwise one, C rows of KH*KW taps in
/// one group, rather than groups slabs of kpg x KH*KW*cpg (direct_wgrad_reduce_dims).
inline bool isDepthwiseScratchVariant(DirectVariant variant)
{
    return variant == DirectVariant::DIRECT_DEPTHWISE_WGRAD
           || variant == DirectVariant::DIRECT_DEPTHWISE_WGRAD_WMMA;
}

/// The implicit-GEMM tuning an instance of WgradConvSpec bakes (Gfx950ConvWgradAotSpec's
/// leading fields). A direct/helper instance holds every one of these at its placeholder
/// (ImplicitInstance{} default-constructed), since a wgrad implicit-GEMM binary bakes no
/// capability axis at all -- unlike dgrad, there is no filter/stride/dilation/vector-width
/// capability to gate admission on here; identity_supports_problem for wgrad implicit GEMM
/// is a pure shape/dtype/flavor check.
struct ImplicitInstance
{
    int64_t tileM = 0;
    int64_t tileN = 0;
    int64_t tileK = 0;
    int64_t warpM = 0;
    int64_t warpN = 0;
    int64_t waveSize = WAVE_SIZE;
    int64_t groupMerge = 1;
    int64_t wsReplicas = 0;
    /// split_k == 1: no atomic epilogue compiled in at all, the degree is held to 1
    /// regardless of problem shape (WgradConvSpec._needs_atomic / aot_jobs.py's "split_k=1
    /// is a structurally different kernel"). split_k > 1 (recorded canonically as 2 in the
    /// catalog, never the real swept degree -- the catalog's source sweep's ``@split_k=N``
    /// launch annotation is stripped before the identity is built): the binary carries a
    /// split-capable epilogue (atomic, or if twoStage, workspace), and the real launch degree
    /// is resolved per request from the problem's shape through the cost model
    /// (resolveWgradSplitK, below) -- the exact one
    /// kernels.common.conv_split_k.resolve_wgrad_identity_split_k calls on the Python side, so
    /// this engine and the dispatcher never disagree on the degree a cached instance launches
    /// at. (An earlier pass of this file took this field literally with no re-resolution;
    /// that was a bug, not a settled design -- see resolveWgradSplitK's docstring.)
    int64_t splitK = -1;
    bool twoStage = false;
    /// The cshuffle epilogue (else "default"). On a wave32 target its packed 16-bit atomic
    /// pairs from LDS at the problem's widest store vector, so the split-K resolver offers
    /// the atomic only where that width is even (wgrad_atomic_epilogue_available).
    bool cshuffle = false;
    /// two_stage == 2: the two-stage binary whose K-slice s stores its partials with plain
    /// stores into slab s (no atomics, no workspace zero fill when the tail folds exactly the
    /// launched slabs). Launched at a degree <= WS_STORE_MAX_SPLIT.
    bool wsStore = false;
    /// identity_supports_problem's vector-alignment gate: dY/X/dW's contiguous per-group
    /// extent (kpg/cpg/cpg for wgrad) must stay divisible by these. 0 means unconstrained.
    int64_t vectorSizeA = 0;
    int64_t vectorSizeB = 0;
    int64_t vectorSizeC = 0;
    /// Whether the binary takes groups at run time; an ungrouped binary refuses a grouped
    /// problem (identity_supports_problem's "kernel is ungrouped, problem is grouped").
    bool grouped = false;
    /// gfx1250's async global -> LDS K loop (async_dma): its A (dY) and B (X) loaders copy
    /// asyncChunkA / asyncChunkB elements per chunk, which must divide the problem's
    /// contiguous runs (kpg and cpg) -- identity_supports_problem's async check. Its A/B
    /// vector widths are unset (0).
    bool asyncDma = false;
    int64_t asyncChunkA = 0;
    int64_t asyncChunkB = 0;
};

/// A direct or helper instance's capability + knobs (Gfx950ConvWgradAotSpec's trailing
/// fields, AOT_WGRAD_DIRECT_KNOBS). Every wgrad direct knob is a plain non-negative integer
/// (booleans included, as 0/1). Only one family's knobs are ever populated on a given
/// instance; the rest sit at their catalog default (mirrors the Python spec's flat field
/// layout -- one dataclass shared by every variant -- rather than a per-variant struct).
struct DirectInstance
{
    DirectVariant variant = DirectVariant::NONE;
    int64_t filterH = 0;
    int64_t filterW = 0;
    int64_t strideH = 0;
    int64_t strideW = 0;
    int64_t padH = 0;
    int64_t padW = 0;
    int64_t dilationH = 1;
    int64_t dilationW = 1;
    int64_t cpg = 0; ///< 0: runtime (DirectCaps' "takes it as a kernarg").
    int64_t kpg = 0;

    // direct_wgrad_tiled (DirectWgradTiledSpec)
    int64_t prefetch = 2;
    int64_t rowUnroll = 0;
    int64_t rowsPerSeg = 30; // 0: whole strip, one round (rows_per_seg omitted)
    int64_t targetBlocks = 256;
    int64_t unfoldN = 1;
    int64_t waveC16 = 2;
    int64_t waveK16 = 2;
    int64_t wavesC = 2;
    int64_t wavesK = 4;
    bool pingpong = false;
    bool ppTight = false;
    int64_t qGroups = 1;
    bool rowTail = false;
    bool gpack = false;
    bool oneSplit = false;
    /// Whole-store native-dtype dW (DirectWgradTiledSpec.dw16), always paired with
    /// oneSplit (is_valid_wgrad_tiled_spec). A dw16=false binary writes a scalar fp32 per
    /// element (atomically unless oneSplit), 4 bytes, through FLAT global stores/atomics;
    /// FLAT accesses carry no buffer resource and so no range clamp (CDNA4 ISA §10.2: no V#;
    /// §10.4: global addressing -- unlike MUBUF's NumRecords range check, §9.1.5.1, which
    /// clamps the implicit-GEMM edge tiles), and this engine
    /// allocates dW at its native 2-byte width, so such a binary is never bound to dW:
    /// directPlan points it at a zeroed fp32 workspace and casts that into dW with
    /// HELPER_REDUCE at TILED_CAST_WS_REPLICAS (castsFp32Dw; the adapter's _direct_plan).
    bool dw16 = false;
    /// Label-carried (convolution_wgrad_label.py, applyLabel): slab stores one fp32 slab per
    /// split into the workspace, summed into dW by HELPER_SLAB_FOLD. (pk16 labels are
    /// refused by applyLabel, so no instance carries pk16.)
    bool slab = false;
    /// Label-carried kpad: the tile admits kpg below wave_k (ungrouped, waves_k 1); the MFMA
    /// M side runs padded and the epilogue stores the kpg real rows only.
    bool kpad = false;
    /// Label-carried cw (with slab): the split count comes from cellWalkSplits on the
    /// runtime shape (DirectWgradTiledSpec.cw), not from targetBlocks / tiles.
    bool cw = false;
    /// Label-carried nhw_cap / nhw_floor: the instance serves only problems with
    /// N * Ho * Wo at most nhwCap and above nhwFloor (DirectWgradTiledSpec); 0: no bound.
    int64_t nhwCap = 0;
    int64_t nhwFloor = 0;
    /// Label-carried ndy: the kernel reads dY in its NCHW layout (only an NCHW graph's dY,
    /// unstaged; Wo a multiple of 8, unfold_n at most 4).
    bool ndy = false;
    /// Label-carried ndyw (with ndy): the segment's dY planes held whole, at most ndyw rows
    /// (H and Ho); auto launch (rows_per_seg 0) only. 0: off.
    int64_t ndyw = 0;

    // direct_wgrad_dw (DwWgradLdsSpec)
    int64_t lanesC = 8;
    int64_t lanesW = 32;
    int64_t laneCh = 8;
    bool xcdPair = false;

    // direct_wgrad_dw_cols (DwWgradColsSpec)
    int64_t colsChannels = 0; ///< the "channels" knob (== groups, baked); 0: unset.
    int64_t strip = 8;
    int64_t threadsKnob = 64;

    // direct_wgrad_dw_mfma (DwWgradMfmaSpec): prefetch, targetBlocks, unfoldN, xcdPair above.
    int64_t qTiles = 8;
    int64_t rowsPerChunk = 16;
    bool swz = false;

    // direct_wgrad_gather (WgradGatherSpec): prefetch, rowsPerSeg, targetBlocks above.
    bool gatherGrouped = false;

    // direct_wgrad_grouped_mfma (GroupedWgradMfmaSpec): prefetch, targetBlocks above
    // (rowsPerChunk shared with dw_mfma).
    int64_t waveQ4 = 1;
    int64_t wavesQ = 4;

    // direct_wgrad (DirectConvWgradSpec) -- zero instances in the catalog; not ported.
    int64_t hoPerBlock = 0;
    int64_t mfmaK = 0;

    /// HELPER_FOLD's taps knob: KH*KW (depthwise) or KH*KW*cpg (per-channel) taps.
    int64_t taps = 0;
    /// HELPER_FOLD's block shape (gfx1250 only; DwWgradFoldSpec cols/slices/unroll): 0 is the
    /// default shape (FOLD_COLS x FOLD_SLICES), stated by direct_wgrad_grouped_wmma's fold.
    int64_t foldCols = 0;
    int64_t foldSlices = 0;
    int64_t foldUnroll = 0;
    /// HELPER_REDUCE's only knob: the Stage 1 binary's replica count.
    int64_t reduceWsReplicas = 0;

    // ---- gfx1250 ----
    /// A two-stage direct family's ws_replicas knob (direct_ws_replicas): the fp32 copies of
    /// dW its kernel adds into.
    int64_t directWsReplicas = 0;
    // direct_wgrad (image-per-block DirectConvWgradSpec) and small_c / small_k: waves_c,
    // waves_k and mfma_k above.
    bool imagePerBlock = false;
    bool ldsEpilogue = false;
    int64_t rowBlocks = 0;
    int64_t rowsPerSync = 0;
    int64_t tdmStages = 0;
    int64_t waveTilesC = 0;
    int64_t waveTilesK = 0;
    int64_t subSteps = 0;
    bool uniformWave = false;
    int64_t vecX = 0;
    // direct_wgrad_wmma (DirectWgradWmmaSpec): waves_c, waves_k, prefetch, target_blocks
    // above; q_steps is not a catalog knob there (its spec default, 1).
    int64_t ldsRowPad = 0;
    int64_t rows = 0;
    bool sched = false;
    int64_t stages = 0;
    bool tdm = false;
    int64_t tilesC = 0;
    int64_t tilesK = 0;
    int64_t xcd = 0;
    // direct_wgrad_grouped_wmma (GroupedWgradWmmaSpec): waves_c, rows_per_chunk, stages,
    // target_blocks above.
    int64_t qSteps = 0;
    // direct_depthwise_wgrad (DirectDepthwiseWgradSpec): prefetch above.
    bool carry = false;
    int64_t chanPerLane = 0;
    int64_t rSplit = 0;
    int64_t rowsPerWave = 0;
    int64_t waves = 0;
    int64_t woChunk = 0;
    // direct_depthwise_wgrad_wmma (DwWgradWmmaSpec): prefetch, rows, target_blocks, waves above.
    int64_t tileQ = 0;
    /// HELPER_SLAB_FOLD's only knob: its slices (WgradSlabFoldSpec.slices).
    int64_t slabSlices = 0;
};

/// One catalog instance: exactly one of implicit or direct is set (kernel_family).
struct AotInstance
{
    KernelFamily family = KernelFamily::IMPLICIT_GEMM;
    std::string dtype; ///< "fp16" or "bf16".
    /// The engine the instance belongs to (its descriptor's architecture).
    Target target = GFX950;
    int64_t waveSize = WAVE_SIZE;
    std::optional<ImplicitInstance> implicit;
    std::optional<DirectInstance> direct;

    bool isHelper() const
    {
        return family == KernelFamily::WGRAD_HELPER;
    }
    bool isFolded() const
    {
        return direct && isFoldedVariant(direct->variant);
    }
};

/// The fp32 copies of dW a direct instance adds into, which directPlan runs into a zeroed
/// workspace that HELPER_REDUCE at that replica count folds and casts into dW; 0 for an
/// instance writing no fp32 dW (a folded family, a dw16 tiled one). The adapter's
/// fp32_dw_replicas: on gfx950 a direct_wgrad_tiled kernel in any mode but dw16 (one copy);
/// on gfx1250 direct_wgrad_wmma (one copy) and the two-stage families (their ws_replicas).
inline int64_t fp32DwReplicas(const DirectInstance& instance, const Target& target)
{
    if(target.arch == GFX950.arch)
    {
        return instance.variant == DirectVariant::DIRECT_WGRAD_TILED && !instance.dw16
                       && !instance.slab
                   ? TILED_CAST_WS_REPLICAS
                   : 0;
    }
    if(instance.variant == DirectVariant::DIRECT_WGRAD_WMMA)
    {
        return TILED_CAST_WS_REPLICAS;
    }
    if(isTwoStageDirectVariant(instance.variant))
    {
        return std::max<int64_t>(1, instance.directWsReplicas);
    }
    return 0;
}

/// Whether @p instance writes fp32 dW (fp32DwReplicas > 0): _casts_fp32_dw.
inline bool castsFp32Dw(const DirectInstance& instance, const Target& target)
{
    return fp32DwReplicas(instance, target) > 0;
}

/// DwWgradFoldSpec's default block shape (_FOLD_COLS, _FOLD_SLICES, _FOLD_UNROLL).
constexpr int64_t FOLD_COLS = 64;
constexpr int64_t FOLD_SLICES = 16;
constexpr int64_t FOLD_UNROLL = 4;

/// The fold block shape direct_wgrad_fold_knobs gives @p variant's fold: narrower, deeper
/// blocks for direct_wgrad_grouped_wmma (few outputs over hundreds of partitions), the
/// default shape (all 0: not stated) for every other folded family.
struct FoldShape
{
    int64_t cols = 0;
    int64_t slices = 0;
    int64_t unroll = 0;

    bool operator==(const FoldShape& other) const
    {
        return cols == other.cols && slices == other.slices && unroll == other.unroll;
    }
};

inline FoldShape foldShape(DirectVariant variant)
{
    if(variant == DirectVariant::DIRECT_WGRAD_GROUPED_WMMA)
    {
        return FoldShape{32, 32, 8};
    }
    return FoldShape{};
}

/// The slab fold's slices for @p parts slabs (benchmarks/common/direct_kernel_sweep.py's
/// _wgrad_slab_plan, the launch rocKE's AOT cache plans for a slab instance).
inline int64_t slabFoldSlices(int64_t parts)
{
    return parts > 8 ? 8 : 2;
}

/// direct_wgrad_fold_knobs' taps: KH*KW per output, times cpg for the per-channel families
/// (gather, grouped MFMA). The one formula helperExtras (which keys the fold helper) and
/// directPlan (which sizes the workspace and launches the fold) both read, so the two
/// cannot disagree on a fold's tap count.
inline int64_t foldTaps(const Geometry& g, const DirectInstance& instance)
{
    const auto taps = instance.filterH * instance.filterW;
    return isPerChannelFold(instance.variant) ? taps * g.cpg : taps;
}

/// wgrad_workspace_nbytes: @p groups fp32 slabs of @p replicas x @p m x @p n, the
/// workspace of a two-stage implicit-GEMM plan and (one replica) of a wide-dW tiled cast;
/// std::nullopt when it overflows or leaves the i32 ws_bytes kernarg.
inline std::optional<int64_t>
    wgradWorkspaceBytes(int64_t groups, int64_t replicas, int64_t m, int64_t n)
{
    const auto bytes = wideProduct({groups, replicas, m, n, 4});
    if(!bytes || *bytes > I32_MAX)
    {
        return std::nullopt;
    }
    return bytes;
}

// ---------------------------------------------------------------------------------------
// The launch plan (ConvWgradAotPlan / ConvWgradAotStep)
// ---------------------------------------------------------------------------------------

/// The kernel a step launches (PLAN_KERNEL_CODES): the instance itself, or a helper.
enum class PlanKernel : int64_t
{
    SELF = 0,
    HELPER_FOLD = 1,
    HELPER_REDUCE = 2,
    HELPER_SLAB_FOLD = 3,
};

/// The ABI a step launches with (PLAN_ABI_CODES).
enum class Abi : int64_t
{
    /// (dY*, X*, dW*, dY_bytes, X_bytes, dW_bytes), problem values, ks, ks_count.
    IMPLICIT = 0,
    /// The direct wgrad block (dY*, X*, dW*|ws* -- fp32 output).
    DIRECT_WGRAD = 1,
    /// The fold helper's (ws*, dw*, A_bytes, D_bytes, parts, channels).
    FOLD = 2,
    /// Stage 1 of a two-stage instance: IMPLICIT plus the ws_ptr/ws_bytes pair (dW is still
    /// bound positionally -- the ABI always declares it -- but unwritten).
    IMPLICIT_TWO_STAGE = 3,
    /// Stage 2: the reduce helper's own 7-argument signature (ws_ptr, dw_ptr, wg_M, wg_N,
    /// ws_bytes, dw_bytes, groups), unrelated to conv_args' A/B/D convention.
    WGRAD_REDUCE = 4,
    /// The slab fold's (A=ws*, D=dw*, A_bytes, D_bytes, parts, n_elems): FOLD's binding.
    SLAB_FOLD = 5,
};

/// The buffers a step binds (PLAN_BUFFER_CODES). ConvWgradAotStep.buffers is (A, B, D,
/// ws): the fold's B is None, the reduce helper's B and 4th slot are both None (it binds ws
/// through the A position, dw through D), and only IMPLICIT_TWO_STAGE sets the 4th slot.
enum class Buffer : int64_t
{
    NONE = -1,
    DY = 0,
    X = 1,
    DW = 2,
    WS = 3,
};

struct Step
{
    PlanKernel kernel = PlanKernel::SELF;
    Abi abi = Abi::IMPLICIT;
    std::array<int64_t, 3> grid{1, 1, 1};
    int64_t block = 1;
    std::array<Buffer, 4> buffers{Buffer::NONE, Buffer::NONE, Buffer::NONE, Buffer::NONE};
    /// The by-value i32 arguments after the operands and their byte sizes, in ABI order.
    std::vector<int32_t> values;
    /// A batch-slice launch's windows of dY and X (byte offset and bytes of each:
    /// dY offset, dY bytes, X offset, X bytes); std::nullopt binds them whole.
    std::optional<std::array<int64_t, 4>> window = std::nullopt;
};

struct Workspace
{
    Buffer name;
    int64_t offset;
    int64_t bytes;
};

/// Everything the engine does to run one instance on one problem, in order: zero dW when
/// zeroDw and/or the workspace when zeroWs, then launch steps in order (ConvWgradAotPlan).
struct Plan
{
    /// The problem the plan's steps were planned on: the graph's own, or its patch view
    /// (patchView). A batch-sliced plan (batchSplitPlan) records the whole graph problem;
    /// its compute steps carry one slice's kernargs. Informational: no launch reads it.
    Problem launched;
    Geometry geometry;
    std::vector<Step> steps;
    std::vector<Workspace> workspaces;
    bool zeroDw = false;
    /// A two-stage instance's Stage 1 accumulates into the workspace, so it must be zeroed
    /// before every launch -- the caller zeroes the whole ws region, not dW, which Stage 2
    /// writes whole.
    bool zeroWs = false;
    /// A ws-store two-stage plan: the number of workspace slabs per group its Stage 1 writes
    /// whole (= splitK); 0 otherwise. The fused tail folds exactly these, so the zero fill can go.
    int64_t wsStoreSlabs = 0;
    /// The resolved split-K degree (rides on the plan, never baked into the instance's
    /// binary identity). 1 everywhere a launch does not split.
    int64_t splitK = 1;

    int64_t workspaceBytes() const
    {
        int64_t end = 0;
        for(const auto& region : workspaces)
        {
            end = std::max(end, region.offset + region.bytes);
        }
        return end;
    }
};

/// ConvWgradAotPlan.serialize: the plan as one integer sequence, matching the Python
/// adapter's field order exactly (zero_dw, zero_ws, split_k, workspace_bytes, then the
/// workspaces and steps).
inline std::vector<int64_t> serializePlan(const Plan& plan)
{
    std::vector<int64_t> out{plan.zeroDw ? 1 : 0,
                             plan.zeroWs ? 1 : 0,
                             plan.splitK,
                             plan.workspaceBytes(),
                             static_cast<int64_t>(plan.workspaces.size())};
    for(const auto& region : plan.workspaces)
    {
        out.insert(out.end(), {static_cast<int64_t>(region.name), region.offset, region.bytes});
    }
    out.push_back(static_cast<int64_t>(plan.steps.size()));
    for(const auto& step : plan.steps)
    {
        out.insert(out.end(),
                   {static_cast<int64_t>(step.kernel),
                    static_cast<int64_t>(step.abi),
                    step.grid[0],
                    step.grid[1],
                    step.grid[2],
                    step.block});
        for(const auto buffer : step.buffers)
        {
            out.push_back(static_cast<int64_t>(buffer));
        }
        out.push_back(static_cast<int64_t>(step.values.size()));
        out.insert(out.end(), step.values.begin(), step.values.end());
    }
    return out;
}

/// ConvWgradAotPlan.digest: FNV-1a 64 over serializePlan, each value as 8 little-endian
/// bytes -- bit-for-bit the Python adapter's scheme.
inline uint64_t planDigest(const Plan& plan)
{
    return conv_aot::fnv1a64(serializePlan(plan));
}

// ---- implicit-GEMM kernargs (conv_args: ConvArgs.to_launch_values(direction="wgrad")) ---

/// The wgrad implicit-GEMM GEMM mapping (module docstring of
/// kernels/common/conv_split_k.py): M = kpg, N = Y*X*cpg, K = N*Ho*Wo.
struct WgradGemm
{
    int64_t m;
    int64_t n;
    int64_t k;
};

inline std::optional<WgradGemm> wgradGemm(const Problem& p, const Geometry& g)
{
    const auto n = boundedProduct({p.y, p.x, g.cpg});
    const auto k = boundedProduct({p.n, g.ho, g.wo});
    if(!n || !k)
    {
        return std::nullopt;
    }
    return WgradGemm{g.kpg, *n, *k};
}

/// The by-value i32 block of the wgrad implicit-GEMM ABI after (dY*, X*, dW*, dY_bytes,
/// X_bytes, dW_bytes) and before (ks, ks_count): the problem's dims, wg_M/wg_N/wg_K, dY's
/// NHWK strides, X's NHWC strides, dW's KYXC strides, then the magic-number pairs that
/// decode k_wg -> (n, ho, wo) over divisors (Ho, Wo) and n_wg -> (y, x, c) over divisors
/// (X, cpg), and finally num_pid_m / num_pid_n -- verified bit-for-bit against a golden
/// vector (make_conv_wgrad_aot_test_vectors.py) during this session for N=2, Hi=Wi=14,
/// C=K=64, Y=X=3, pad=1, groups=1, tile_m=128/tile_n=128/tile_k=64: the (X, cpg) magic
/// pair sits right after the (Ho, Wo) one, and num_pid_m/num_pid_n come last.
inline std::optional<std::vector<int32_t>>
    implicitGemmKernargs(const Problem& p, const Geometry& g, int64_t tileM, int64_t tileN)
{
    const auto gemm = wgradGemm(p, g);
    const auto ho = magicDivision(g.ho);
    const auto wo = magicDivision(g.wo);
    const auto x = magicDivision(p.x);
    const auto cpg = magicDivision(g.cpg);
    if(!gemm || tileM <= 0 || tileN <= 0 || !ho || !wo || !x || !cpg)
    {
        return std::nullopt;
    }
    const std::array<int64_t, 40> values{p.n,
                                         p.hi,
                                         p.wi,
                                         p.c,
                                         p.k,
                                         p.y,
                                         p.x,
                                         p.strideH,
                                         p.strideW,
                                         p.padH,
                                         p.padW,
                                         p.dilationH,
                                         p.dilationW,
                                         p.groups,
                                         g.ho,
                                         g.wo,
                                         g.cpg,
                                         g.kpg,
                                         gemm->m,
                                         gemm->n,
                                         gemm->k,
                                         g.ho * g.wo * p.k,
                                         g.wo * p.k,
                                         p.k,
                                         p.hi * p.wi * p.c,
                                         p.wi * p.c,
                                         p.c,
                                         p.y * p.x * g.cpg, // p_dW_stride_k
                                         p.x * g.cpg,
                                         g.cpg,
                                         ho->multiplier,
                                         ho->shift,
                                         wo->multiplier,
                                         wo->shift,
                                         x->multiplier,
                                         x->shift,
                                         cpg->multiplier,
                                         cpg->shift,
                                         ceilDiv(gemm->m, tileM),
                                         ceilDiv(gemm->n, tileN)};
    std::vector<int32_t> out;
    out.reserve(values.size());
    for(const auto value : values)
    {
        if(!fitsI32(value))
        {
            return std::nullopt;
        }
        out.push_back(static_cast<int32_t>(value));
    }
    return out;
}

// ---- split-K cost model (kernels.conv.split_k_planner, gfx950's fitted constants only) --
//
// The catalog's own ImplicitInstance::splitK is only a 1-or-2 split-capable flag (see its
// docstring): the real launch degree for a split-capable instance is resolved here, per
// request, from the problem's shape -- the exact cost model
// kernels.common.conv_split_k.resolve_wgrad_identity_split_k resolves through on the Python
// side (kernels.conv.split_k_planner.select_split_k_plan), so this engine and the dispatcher
// never disagree on the degree a cached instance launches at.
//
// Narrowed from the general Python planner to what every call site here actually needs:
// * only gfx950's fitted constants (this engine never ships on another arch);
// * no epilogue-availability / workspace-size gating -- parseAotInstance refuses a
//   single-stage split-K instance whose epilogue is not cshuffle (the only one that emits the
//   packed atomic), and implicitAdmits rejects any (instance, problem) pair the packed atomic
//   cannot serve (its vector-parity check),
//   and no catalog instance combines a merged tile with the packed atomic (group_merge > 1
//   wgrad instances are all two_stage), so the atomic reduction is always offered once
//   admission has passed; the workspace reduction's size cap is not gated here: implicitPlan
//   resolves the degree first, then checks the grid, and implicitTwoStagePlan's own i32
//   ws_bytes check refuses an oversized workspace last (Python's resolver raises earlier, so
//   the final refusal is the same);
// * no "auto" choice between the packed atomic and the workspace -- a single-stage instance
//   only ever offers the atomic reduction, a two-stage one only ever the workspace, exactly
//   as resolve_wgrad_identity_split_k calls resolve_conv_split_k with reduction fixed, never
//   "auto", for either.
namespace split_k_cost_model
{
// kernels.conv.split_k_planner._COST_MODELS["gfx950"], copied by hand and held equal to it by
// test_the_native_wgrad_cost_model_mirrors_the_python_constants
// (tools/IngestorGenerator/tests/test_make_conv_wgrad_aot_config.py). The Python
// table is the source: refit it with library/benchmarks/common/split_k_cost_fit.py
// (`python -m benchmarks.common.split_k_cost_fit fit --logs <sweep logs> --arch gfx950`,
// after its `sweep` step) and copy the result here. The constants predate this engine's
// 16-bit atomic cap of 64 and were not refitted for it: the cap narrows the degrees the
// resolver may choose (WGRAD_ATOMIC_16BIT_MAX_SPLIT_K below), not the fitted throughputs,
// and the fit tool now caps the curves it reads the same way so a refit stays consistent.
constexpr int64_t NUM_CUS = 256;
constexpr int64_t MAX_WAVES_PER_CU = 32;
constexpr double FLOPS_PER_LATENCY = 843448.3;
constexpr double LOAD_BYTES_PER_LATENCY = 19716.8;
constexpr double CTA_COST = 0.012296;
/// bf16 and fp16 share one fitted constant on gfx950 (the packed fp16 atomic was fitted while
/// its lowering fenced every add the same as bf16's relaxed packed atomic -- see the Python
/// table's comment), so the dW dtype never needs threading into this model.
constexpr double ATOMIC_BYTES_PER_LATENCY_16BIT = 328579.7;
constexpr double ATOMIC_BYTES_PER_LATENCY_FP32 = 1344520.3;
constexpr double FILL_BYTES_PER_LATENCY = 43105.9;
constexpr int64_t MAX_SPLIT_K = 1024;
constexpr double LADDER_MARGIN = 0.05;
constexpr int64_t NUM_XCDS = 8;
} // namespace split_k_cost_model

/// kernels.common.conv_split_k.WGRAD_ATOMIC_16BIT_MAX_SPLIT_K: gfx950 wgrad's own packed 16-bit
/// atomic accuracy cap (every partial rounds into the output, so the error grows with the
/// degree), which Python's wgrad_atomic_16bit_max_split_k applies on gfx950 only; so does this
/// pack (the gfx950 engine's cost-model path; gfx1250 resolves through resolveWgradSplitKPolicy
/// and its own caps). Evidence (the Python constant's comment): a
/// forced-degree verify sweep against a float64 reference passes fp16 and bf16 at 32, 64 and
/// 128 on the cited and nearby shapes, bf16 using most of the bound at 128 and failing from
/// 256 on, so 64 is a precautionary margin, not a measured boundary (an earlier failure at 128
/// was not reproduced). The performance cost of the cap (workspace or a lower degree instead of
/// the atomic at 65..128) is not measured: no workspace-vs-atomic A/B has been run. Remaining
/// risk: tiles, shapes and
/// data the sweep did not sample can sit closer to the bound. The shared ATOMIC_16BIT_MAX_SPLIT_K (128) still
/// governs dgrad and every other arch. Keep in sync with the Python constant (the golden
/// vectors' digests cover the resolved degree).
constexpr int64_t WGRAD_ATOMIC_16BIT_MAX_SPLIT_K = 64;

/// kernels.conv.split_k_planner.SplitKReduction, narrowed to the one reduction a call site
/// here ever offers (see the section comment above: never "auto").
struct SplitKReduction
{
    bool workspace = false;
    int64_t workspaceCopies = 1;
    double atomicBytesPerLatency = split_k_cost_model::ATOMIC_BYTES_PER_LATENCY_16BIT;
    int64_t maxSplitK = 0; ///< 0: no cap (Python's SplitKReduction.max_split_k=None).
};

/// kernels.conv.split_k_planner.predict_split_k_cost, restricted to gfx950's constants.
/// @p reduction is null only when @p splitK == 1 (matches the Python call,
/// predict_split_k_cost(..., 1, None, cost)).
inline double predictSplitKCost(int64_t m,
                                int64_t n,
                                int64_t k,
                                int64_t batch,
                                int64_t operandBytes,
                                int64_t outputBytes,
                                int64_t tileM,
                                int64_t tileN,
                                int64_t tileK,
                                int64_t wavesPerBlock,
                                int64_t splitK,
                                const SplitKReduction* reduction)
{
    using namespace split_k_cost_model;
    const auto tiles = ceilDiv(m, tileM) * ceilDiv(n, tileN) * batch;
    const auto kIters = ceilDiv(k, tileK);
    const auto ctas = tiles * splitK;
    const auto iters = ceilDiv(kIters, splitK);
    const auto blocksPerCu = std::max<int64_t>(1, MAX_WAVES_PER_CU / wavesPerBlock);
    const auto slots = NUM_CUS * blocksPerCu;
    const double flopIter = 2.0 * static_cast<double>(tileM) * static_cast<double>(tileN)
                            * static_cast<double>(tileK);
    const auto mEff = std::min(tileM, m);
    const auto nEff = std::min(tileN, n);
    const double byteIter = static_cast<double>(mEff + nEff) * static_cast<double>(tileK)
                            * static_cast<double>(operandBytes);
    const auto tau = [&](double blocksPerCuArg) {
        return 1.0
               + std::max(blocksPerCuArg * flopIter / FLOPS_PER_LATENCY,
                          blocksPerCuArg * byteIter / LOAD_BYTES_PER_LATENCY);
    };
    const auto fullRounds = ctas / slots;
    const auto rest = ctas % slots;
    double t = static_cast<double>(fullRounds) * static_cast<double>(iters)
               * tau(static_cast<double>(slots) / NUM_CUS);
    if(rest != 0)
    {
        t += static_cast<double>(iters) * tau(static_cast<double>(ceilDiv(rest, NUM_CUS)));
    }
    t += static_cast<double>(ctas) * CTA_COST;
    if(splitK > 1)
    {
        const double bw = reduction->atomicBytesPerLatency;
        t += static_cast<double>(ctas) * static_cast<double>(mEff) * static_cast<double>(nEff) * 4.0
             / bw;
        const double outBytes = static_cast<double>(batch) * static_cast<double>(m)
                                * static_cast<double>(n) * static_cast<double>(outputBytes);
        if(reduction->workspace)
        {
            const double wsBytes = static_cast<double>(batch) * static_cast<double>(m)
                                   * static_cast<double>(n) * 4.0
                                   * static_cast<double>(reduction->workspaceCopies);
            t += (2.0 * wsBytes + outBytes) / FILL_BYTES_PER_LATENCY;
        }
        else
        {
            t += outBytes / FILL_BYTES_PER_LATENCY;
        }
    }
    return t;
}

/// kernels.conv.split_k_planner._degrees: the split degrees in [2, cap] worth scoring (see
/// its Python docstring for why each rule below is there). This engine's launch always rides
/// the conv group on z alongside the slice (z_batch == batch), so the "grouped" branch -- off-
/// ladder degrees aligned to a multiple of the XCD count -- always applies once batch > 1.
inline void appendSplitKDegreeCandidates(int64_t m,
                                         int64_t n,
                                         int64_t k,
                                         int64_t batch,
                                         int64_t tileM,
                                         int64_t tileN,
                                         int64_t tileK,
                                         int64_t wavesPerBlock,
                                         int64_t cap,
                                         std::vector<int64_t>& out)
{
    using namespace split_k_cost_model;
    if(cap < 2)
    {
        return;
    }
    const auto kIters = ceilDiv(k, tileK);
    const auto groupTiles = ceilDiv(m, tileM) * ceilDiv(n, tileN);
    const auto tiles = groupTiles * batch;
    const auto blocksPerCu = std::max<int64_t>(1, MAX_WAVES_PER_CU / wavesPerBlock);
    const std::array<int64_t, 2> rounds{NUM_CUS, NUM_CUS * blocksPerCu};
    int64_t step = 1;
    if(batch > 1)
    {
        step = NUM_XCDS / std::gcd(groupTiles, NUM_XCDS);
    }
    for(int64_t s = 2; s <= cap; ++s)
    {
        if((s & (s - 1)) == 0)
        {
            out.push_back(s);
            continue;
        }
        if(step > 1)
        {
            if(s % step == 0)
            {
                out.push_back(s);
            }
            continue;
        }
        bool take = (NUM_CUS % s == 0) || (s % NUM_CUS == 0)
                    || (ceilDiv(kIters, s) < ceilDiv(kIters, s - 1));
        if(!take)
        {
            for(const auto u : rounds)
            {
                if(ceilDiv(tiles * (s + 1), u) > ceilDiv(tiles * s, u))
                {
                    take = true;
                    break;
                }
            }
        }
        if(take)
        {
            out.push_back(s);
        }
    }
}

/// kernels.conv.split_k_planner.select_split_k_plan, restricted to the one reduction @p
/// reduction (never "auto" -- see the section comment above). Returns std::nullopt exactly
/// where the Python planner raises: @p allowUnsplit is false (a two_stage instance) and no
/// degree >= 2 is admissible for this shape -- the caller must then refuse the plan, not
/// launch an unsplit two-stage pipeline its workspace sizing does not support.
inline std::optional<int64_t> selectSplitKDegree(int64_t m,
                                                 int64_t n,
                                                 int64_t k,
                                                 int64_t batch,
                                                 int64_t operandBytes,
                                                 int64_t outputBytes,
                                                 int64_t tileM,
                                                 int64_t tileN,
                                                 int64_t tileK,
                                                 int64_t wavesPerBlock,
                                                 const SplitKReduction& reduction,
                                                 bool allowUnsplit)
{
    using namespace split_k_cost_model;
    const auto kIters = ceilDiv(k, tileK);
    const auto zCap = MAX_GRID_DIM / batch;
    if(zCap < 1)
    {
        return std::nullopt; // gridDim.z exceeds the limit even unsplit
    }
    const auto cap = std::min({kIters, zCap, MAX_SPLIT_K});

    bool have = false;
    double bestCost = 0.0;
    int64_t bestDegree = 1;
    bool haveLadder = false;
    double bestLadderCost = 0.0;
    int64_t bestLadderDegree = 1;
    if(allowUnsplit)
    {
        bestCost = predictSplitKCost(m,
                                     n,
                                     k,
                                     batch,
                                     operandBytes,
                                     outputBytes,
                                     tileM,
                                     tileN,
                                     tileK,
                                     wavesPerBlock,
                                     1,
                                     nullptr);
        bestDegree = 1;
        have = true;
        // 1 & (1 - 1) == 0: degree 1 is itself a ladder point.
        bestLadderCost = bestCost;
        bestLadderDegree = 1;
        haveLadder = true;
    }

    const auto redCap = reduction.maxSplitK > 0 ? std::min(cap, reduction.maxSplitK) : cap;
    std::vector<int64_t> degrees;
    appendSplitKDegreeCandidates(
        m, n, k, batch, tileM, tileN, tileK, wavesPerBlock, redCap, degrees);
    for(const auto s : degrees)
    {
        const auto cost = predictSplitKCost(m,
                                            n,
                                            k,
                                            batch,
                                            operandBytes,
                                            outputBytes,
                                            tileM,
                                            tileN,
                                            tileK,
                                            wavesPerBlock,
                                            s,
                                            &reduction);
        if(!have || cost < bestCost)
        {
            bestCost = cost;
            bestDegree = s;
            have = true;
        }
        if((s & (s - 1)) == 0 && (!haveLadder || cost < bestLadderCost))
        {
            bestLadderCost = cost;
            bestLadderDegree = s;
            haveLadder = true;
        }
    }
    if(!have)
    {
        return std::nullopt; // allow_unsplit is false and no reduction admits a degree >= 2
    }
    if(haveLadder && (bestDegree & (bestDegree - 1)) != 0
       && bestLadderCost <= bestCost * (1.0 + LADDER_MARGIN))
    {
        bestDegree = bestLadderDegree;
    }
    return bestDegree;
}

// ---- gfx1250 split-K policy (kernels.common.conv_split_k, no cost model) ---------------
//
// gfx1250 has no fitted split-K cost model (split_k_planner._COST_MODELS), so
// resolve_wgrad_identity_split_k resolves its degree through _resolve_wgrad's legacy path:
// select_split_k_wgrad's fitted WgradSplitPolicy, then _rule. Held equal to the Python
// constants by test_the_native_gfx1250_split_k_policy_mirrors_the_python_constants.
namespace gfx1250_split_k_policy
{
/// One WgradSplitPolicy (_WGRAD_SPLIT_POLICY / _WGRAD_SPLIT_POLICY_BY_DTYPE).
struct Policy
{
    int64_t targetCtas;
    int64_t groupedTargetCtas;
    int64_t minSliceK;
    int64_t groupedMinSliceK;
    /// degree_cap(dtype_d): the packed 16-bit atomic's rounding cap of its own dtype
    /// (atomic_rounding_degree_cap), max_degree otherwise.
    int64_t maxDegree;
};
/// _WGRAD_SPLIT_POLICY["gfx1250"], at a dW dtype that is not its bf16 override (fp32: the
/// two-stage workspace).
constexpr Policy GENERIC{2048, 4096, 256, 2048, 128};
/// The same policy at bf16 (max_degree_by_dtype bf16 = atomic_rounding_degree_cap(7)).
constexpr Policy BF16{2048, 4096, 256, 2048, 12};
/// _WGRAD_SPLIT_POLICY_BY_DTYPE[("gfx1250", "fp16")] (cap WGRAD_GFX1250_FP16_ATOMIC_MAX_SPLIT_K:
/// above 16 the packed fp16 atomic fails hipdnn_bench's per-element cross-check on large reductions).
constexpr Policy FP16{1024, 2048, 64, 512, 16};
/// ATOMIC_16BIT_MAX_SPLIT_K: gfx1250 is not one of WGRAD_ATOMIC_16BIT_CAPPED_ARCHS.
/// Shared with gfx942 via conv_aot::ATOMIC_16BIT_MAX_SPLIT_K in ConvAotGeometryCommon.hpp.
using conv_aot::ATOMIC_16BIT_MAX_SPLIT_K;
/// MAX_WGRAD_WS_BYTES: ws_bytes is an i32 kernarg.
constexpr int64_t MAX_WGRAD_WS_BYTES = (int64_t{1} << 31) - 4;
} // namespace gfx1250_split_k_policy

/// select_split_k_wgrad's policy branch: min(target / CTAs-unsplit, wg_K / min_slice, cap,
/// 65535 / groups), at least 1.
inline int64_t gfx1250PolicyDegree(int64_t m,
                                   int64_t n,
                                   int64_t k,
                                   int64_t groups,
                                   int64_t tileM,
                                   int64_t tileN,
                                   const gfx1250_split_k_policy::Policy& policy)
{
    const auto baseGrid = ceilDiv(m, tileM) * ceilDiv(n, tileN);
    if(baseGrid <= 0)
    {
        return 1; // "empty grid"
    }
    const auto target = groups > 1 ? policy.groupedTargetCtas : policy.targetCtas;
    const auto gridNoSplit = baseGrid * groups;
    const auto minSlice = groups > 1 ? policy.groupedMinSliceK : policy.minSliceK;
    const auto cap = std::min({k / minSlice, policy.maxDegree, MAX_GRID_DIM / groups});
    return std::max<int64_t>(1, std::min(target / gridNoSplit, cap));
}

/// The widest store vector the cshuffle epilogue picks on @p p
/// (wgrad_atomic_store_vec -> WgradConvSpec.default_vector_sizes at split_k=1): the widest
/// of 8, 4, 2, 1 dividing the per-group channels (all channels when ungrouped).
inline int64_t gfx1250CshuffleStoreVec(const Problem& p, const Geometry& g)
{
    const auto channels = p.groups > 1 ? g.cpg : p.c;
    for(const int64_t v : {8, 4, 2})
    {
        if(channels % v == 0)
        {
            return v;
        }
    }
    return 1;
}

/// resolve_wgrad_identity_split_k on gfx1250 (_resolve_wgrad's legacy policy path and its
/// _rule): a two-stage instance resolves through the fp32 workspace (at the generic policy),
/// a single-stage split-capable one through the packed 16-bit atomic (at its dtype's policy);
/// nullopt where Python raises (a two-stage instance left unsplit, or its workspace past the
/// i32 ws_bytes kernarg).
inline std::optional<int64_t> resolveWgradSplitKPolicy(const Problem& p,
                                                       const Geometry& g,
                                                       const ImplicitInstance& instance,
                                                       std::string_view dtype)
{
    namespace policy = gfx1250_split_k_policy;
    if(!instance.twoStage && instance.splitK == 1)
    {
        return 1;
    }
    if(!instance.twoStage && instance.splitK < 1)
    {
        return std::nullopt;
    }
    const auto gemm = wgradGemm(p, g);
    if(!gemm)
    {
        return std::nullopt;
    }
    const auto gm = std::max<int64_t>(1, instance.groupMerge);
    const auto gridGroups = std::max<int64_t>(1, p.groups / gm);
    const auto zCap = MAX_GRID_DIM / gridGroups;
    const auto m = gemm->m * gm;
    const auto n = gemm->n * gm;
    if(instance.twoStage)
    {
        if(!wgradWorkspaceBytes(
               p.groups, effectiveWsReplicas(instance.wsReplicas), gemm->m, gemm->n))
        {
            return std::nullopt; // "the workspace exceeds the i32 ws_bytes limit"
        }
        const auto requested = gfx1250PolicyDegree(
            m, n, gemm->k, gridGroups, instance.tileM, instance.tileN, policy::GENERIC);
        const auto degree = std::max<int64_t>(1, std::min(requested, zCap));
        if(degree < 2)
        {
            return std::nullopt; // "two-stage wgrad instance resolved to no workspace split"
        }
        return degree;
    }
    // The packed atomic: a merged tile has none, and the cshuffle epilogue pairs at the
    // problem's store width (the default one forms each pair itself).
    const bool atomicOk = gm == 1 && gemm->n % 2 == 0
                          && (!instance.cshuffle || gfx1250CshuffleStoreVec(p, g) % 2 == 0);
    if(!atomicOk)
    {
        return 1; // "no split: ..." (allow_unsplit)
    }
    const auto& dtypePolicy = dtype == "fp16" ? policy::FP16 : policy::BF16;
    const auto requested = gfx1250PolicyDegree(
        m, n, gemm->k, gridGroups, instance.tileM, instance.tileN, dtypePolicy);
    const auto degree = std::max<int64_t>(1, std::min(requested, zCap));
    return std::min(degree, policy::ATOMIC_16BIT_MAX_SPLIT_K);
}

// ---- implicit GEMM plan (gfx950_conv_wgrad_aot_split_k, _implicit_plan, Stage 1/2) ------

/// gfx950_conv_wgrad_aot_split_k / kernels.common.conv_split_k.resolve_wgrad_identity_split_k:
/// the launch degree an implicit-GEMM wgrad instance runs @p p at. split_k == 1 (no split-
/// capable epilogue compiled in at all) is held to 1 with no cost-model call, matching the
/// Python resolver exactly. Returns std::nullopt for a single-stage instance with split_k < 1
/// (the Python resolver raises) and for a two_stage instance the cost model cannot split at
/// all (see selectSplitKDegree) -- a real "this instance cannot run this problem" refusal,
/// not a degree.
inline std::optional<int64_t>
    resolveWgradSplitK(const Problem& p, const Geometry& g, const ImplicitInstance& instance)
{
    if(!instance.twoStage && instance.splitK == 1)
    {
        return 1;
    }
    if(!instance.twoStage && instance.splitK < 1)
    {
        // resolve_wgrad_identity_split_k raises: a single-stage binary bakes either a plain
        // store (1) or the packed-atomic epilogue (> 1); the auto sentinel names neither.
        return std::nullopt;
    }
    const auto gemm = wgradGemm(p, g);
    if(!gemm)
    {
        return std::nullopt;
    }
    const auto gm = std::max<int64_t>(1, instance.groupMerge);
    const auto m = gemm->m * gm;
    const auto n = gemm->n * gm;
    const auto k = gemm->k;
    const auto batch = std::max<int64_t>(1, p.groups / gm);
    const auto wavesPerBlock = std::max<int64_t>(1, instance.warpM * instance.warpN);
    constexpr int64_t OPERAND_BYTES = 2; // every catalog dtype is fp16 or bf16
    constexpr int64_t OUTPUT_BYTES = 2;
    if(instance.twoStage)
    {
        SplitKReduction reduction{};
        reduction.workspace = true;
        reduction.workspaceCopies = effectiveWsReplicas(instance.wsReplicas);
        reduction.atomicBytesPerLatency = split_k_cost_model::ATOMIC_BYTES_PER_LATENCY_FP32;
        reduction.maxSplitK = 0;
        return selectSplitKDegree(m,
                                  n,
                                  k,
                                  batch,
                                  OPERAND_BYTES,
                                  OUTPUT_BYTES,
                                  instance.tileM,
                                  instance.tileN,
                                  instance.tileK,
                                  wavesPerBlock,
                                  reduction,
                                  /*allowUnsplit=*/false);
    }
    SplitKReduction reduction{};
    reduction.workspace = false;
    reduction.workspaceCopies = 1;
    reduction.atomicBytesPerLatency = split_k_cost_model::ATOMIC_BYTES_PER_LATENCY_16BIT;
    reduction.maxSplitK = WGRAD_ATOMIC_16BIT_MAX_SPLIT_K;
    return selectSplitKDegree(m,
                              n,
                              k,
                              batch,
                              OPERAND_BYTES,
                              OUTPUT_BYTES,
                              instance.tileM,
                              instance.tileN,
                              instance.tileK,
                              wavesPerBlock,
                              reduction,
                              /*allowUnsplit=*/true);
}

/// Whether an implicit-GEMM instance reduces through the packed 16-bit atomic into dW: a
/// single-stage instance with a split-K epilogue (every catalog dtype is fp16 or bf16).
/// rocKE's wgrad_uses_packed_16bit_atomic; the KMD field atomic_16bit_split_k states it per
/// kernel (parseAotInstance refuses a kernel whose field disagrees), so the engine's opt-out
/// is a knob pin, atomic_16bit_split_k=0, that drops exactly these instances before any plan
/// is made -- the two-stage instances still split. The rocKE dispatcher states the same
/// setting as ConvGroupedRequest.allow_16bit_atomic_split_k.
/// No dtype term, unlike rocKE's predicate: parseAotInstance admits fp16 and bf16 only, so
/// every parsed instance's dW is 16-bit; an fp32-dW catalog row must add the term here.
inline bool usesPacked16BitAtomic(const ImplicitInstance& instance)
{
    return instance.splitK > 1 && !instance.twoStage;
}

/// identity_supports_problem for a wgrad implicit-GEMM binary: no filter/stride/dilation
/// capability (that part really is a pure dtype/flavor/shape check, already covered by
/// deriveGeometry + the spec's own dtype match, checked by the caller) but it DOES bake a
/// vector-alignment contract (vector_size_a/b/c against kpg/cpg/cpg, cpg*Gm/kpg*Gm under
/// group_merge), a grouped/ungrouped split (a kernel compiled ungrouped cannot serve a
/// grouped problem), a group_merge fit (depthwise only, divides groups, the merged GEMM-M/N
/// fits tile_m/tile_n -- _group_merge_fits), and, for a single-stage split_k>1 instance, the
/// packed-atomic epilogue's even-row/even-store-vector parity
/// (wgrad_atomic_epilogue_available). NOT ported: the vector_size_c==0 fallback that re-
/// derives the epilogue's store width from WgradConvSpec.default_vector_sizes when the
/// catalog leaves vector_size_c unstated. Two implicit-GEMM instances per dtype do (the
/// third vector_size_c==0 row of each KDP is the reduce helper), and both are two-stage, so
/// the packed-atomic gate never meets one today; a single-stage split-K instance with
/// vector_size_c==0 is refused on gfx950 (fails closed; NOT YET IMPLEMENTED, and
/// supports_gfx950_conv_wgrad_aot refuses such an instance too) until the fallback is ported.
/// On a wave32 target the WMMA default epilogue forms each pair itself, so only the even row
/// is checked; an async_dma instance's chunk widths must divide kpg and cpg.
inline bool implicitAdmits(const Problem& p,
                           const Geometry& g,
                           const ImplicitInstance& instance,
                           const Target& target = GFX950)
{
    const auto gm = std::max<int64_t>(1, instance.groupMerge);
    int64_t extentA = g.kpg;
    int64_t extentB = g.cpg;
    int64_t extentC = g.cpg;
    if(gm > 1)
    {
        if(g.cpg != 1 || g.kpg != 1)
        {
            return false; // "group-merged kernel needs depthwise (cpg=kpg=1)"
        }
        if(p.groups % gm != 0)
        {
            return false; // "group_merge does not divide groups"
        }
        if(gm > instance.tileM)
        {
            return false; // "merged GEMM-M exceeds tile_m"
        }
        if(p.y * p.x * gm > instance.tileN)
        {
            return false; // "merged GEMM-N exceeds tile_n"
        }
        extentA = g.kpg * gm;
        extentB = g.cpg * gm;
        extentC = g.cpg;
    }
    if(((instance.vectorSizeA != 0) && extentA % instance.vectorSizeA != 0)
       || ((instance.vectorSizeB != 0) && extentB % instance.vectorSizeB != 0)
       || ((instance.vectorSizeC != 0) && extentC % instance.vectorSizeC != 0))
    {
        return false;
    }
    if(!instance.grouped && p.groups > 1)
    {
        return false; // "kernel is ungrouped, problem is grouped"
    }
    if(instance.asyncDma
       && (instance.asyncChunkA <= 0 || instance.asyncChunkB <= 0
           || g.kpg % instance.asyncChunkA != 0 || g.cpg % instance.asyncChunkB != 0))
    {
        return false; // "async A/B chunk does not divide the problem's contiguous run"
    }
    // kernel_identity._grid_fits (wgrad): gy = ceil(kpg*Gm / tile_m), gx = ceil(Y*X*cpg*Gm /
    // tile_n), gz = groups/Gm (before the split-K degree), each within the 65535 hardware cap.
    if(ceilDiv(g.kpg * gm, instance.tileM) > MAX_GRID_DIM
       || ceilDiv(p.y * p.x * g.cpg * gm, instance.tileN) > MAX_GRID_DIM
       || p.groups / gm > MAX_GRID_DIM)
    {
        return false; // "grid <axis> <extent> > 65535 (hardware cap)"
    }
    if(instance.splitK > 1 && !instance.twoStage)
    {
        // The packed <2 x dtype> atomic (CDNA4 ISA §12.15, GLOBAL_ATOMIC_PK_ADD_F16/BF16: one
        // pair in a 32-bit dword) needs an even dW row whatever the store width.
        // vectorSizeC == 0 fails closed: Python re-derives the store width from
        // WgradConvSpec.default_vector_sizes, which is not ported (see above). On a wave32
        // target identity_supports_problem asks as for the WMMA default epilogue, which forms
        // each pair itself (store width 2): only the even row is checked there.
        const auto wgN = p.y * p.x * g.cpg;
        if(target.waveSize == 32)
        {
            return wgN % 2 == 0;
        }
        if(wgN % 2 != 0 || instance.vectorSizeC == 0 || instance.vectorSizeC % 2 != 0)
        {
            return false; // packed <2 x dtype> atomic needs an even row and store width
        }
    }
    return true;
}

/// _implicit_plan's single-stage leg: the instance's own kernel, atomic-adding into dW
/// directly when splitK > 1 (zeroDw), or storing once when splitK == 1.
inline std::optional<Plan> implicitSingleStagePlan(const Problem& p,
                                                   const Geometry& g,
                                                   const ImplicitInstance& instance,
                                                   const std::array<int64_t, 3>& grid,
                                                   int64_t threads,
                                                   int64_t splitK)
{
    auto kernargs = implicitGemmKernargs(p, g, instance.tileM, instance.tileN);
    const auto gemmForKs = wgradGemm(p, g);
    if(!kernargs || !gemmForKs || instance.tileK <= 0)
    {
        return std::nullopt;
    }
    // Each of the splitK launches covers a ceil(wg_K / splitK)-wide K slice, itself rounded
    // up to tile_k (splitK == 1 degenerates to wg_K rounded up to tile_k).
    const auto ks = ceilDiv(ceilDiv(gemmForKs->k, splitK), instance.tileK) * instance.tileK;
    if(!fitsI32(ks))
    {
        return std::nullopt;
    }
    kernargs->push_back(static_cast<int32_t>(ks));
    if(!fitsI32(splitK))
    {
        return std::nullopt;
    }
    kernargs->push_back(static_cast<int32_t>(splitK)); // ks_count
    Step step{};
    step.kernel = PlanKernel::SELF;
    step.abi = Abi::IMPLICIT;
    step.grid = grid;
    step.block = threads;
    step.buffers = {Buffer::DY, Buffer::X, Buffer::DW, Buffer::NONE};
    step.values = std::move(*kernargs);
    Plan plan{};
    plan.launched = p;
    plan.geometry = g;
    plan.steps = {step};
    // A binary built with the atomic epilogue (catalog splitK > 1) accumulates into dW even
    // when the resolver launches it at 1, so dW is zeroed for it too.
    plan.zeroDw = splitK > 1 || instance.splitK > 1;
    plan.splitK = splitK;
    return plan;
}

/// The HELPER_REDUCE step folding a workspace of @p wsBytes (@p groups slabs of wgM x wgN per
/// replica) into dW (WgradReduceSpec): grid (ceil(wg_N / tile_n), ceil(wg_M / tile_m),
/// groups), block tile_m * tile_n.
inline std::optional<Step> reduceStep(
    const Problem& p, const Geometry& g, int64_t wgM, int64_t wgN, int64_t groups, int64_t wsBytes)
{
    const std::array<int64_t, 3> reduceGrid{
        ceilDiv(wgN, REDUCE_TILE_N), ceilDiv(wgM, REDUCE_TILE_M), groups};
    const auto reduceBlock = REDUCE_TILE_M * REDUCE_TILE_N;
    if(!gridFits(reduceGrid, reduceBlock, I32_MAX))
    {
        return std::nullopt;
    }
    const auto dwBytesOpt = wideProduct({p.k, p.y, p.x, g.cpg, 2});
    if(!dwBytesOpt || !fitsI32(wgM) || !fitsI32(wgN) || !fitsI32(*dwBytesOpt) || !fitsI32(wsBytes)
       || !fitsI32(groups))
    {
        return std::nullopt;
    }
    Step step{};
    step.kernel = PlanKernel::HELPER_REDUCE;
    step.abi = Abi::WGRAD_REDUCE;
    step.grid = reduceGrid;
    step.block = reduceBlock;
    step.buffers = {Buffer::WS, Buffer::NONE, Buffer::DW, Buffer::NONE};
    step.values = {static_cast<int32_t>(wgM),
                   static_cast<int32_t>(wgN),
                   static_cast<int32_t>(wsBytes),
                   static_cast<int32_t>(*dwBytesOpt),
                   static_cast<int32_t>(groups)};
    return step;
}

/// _implicit_two_stage_plan: Stage 1 (this instance, f32-atomic-adding partials into a
/// scratch workspace) + Stage 2 (the reduce helper, folding the workspace's replicas and
/// casting into dW), at effectiveWsReplicas(instance.wsReplicas) replicas. The workspace is
/// groups * ws_replicas * wg_M * wg_N * 4 bytes (wgrad_workspace_nbytes) -- NOT split_k-
/// scaled: a group's K-slices atomic-add on top of each other across its R scratch slabs.
inline std::optional<Plan> implicitTwoStagePlan(const Problem& p,
                                                const Geometry& g,
                                                const ImplicitInstance& instance,
                                                const std::array<int64_t, 3>& grid,
                                                int64_t threads,
                                                int64_t splitK)
{
    if(splitK <= 1)
    {
        return std::nullopt;
    }
    const auto gemm = wgradGemm(p, g);
    if(!gemm)
    {
        return std::nullopt;
    }
    const auto wsReplicas = effectiveWsReplicas(instance.wsReplicas);
    const auto wsBytesOpt = wgradWorkspaceBytes(p.groups, wsReplicas, gemm->m, gemm->n);
    if(!wsBytesOpt)
    {
        return std::nullopt; // "the two-stage workspace exceeds the i32 ws_bytes kernarg"
    }
    const auto wsBytes = *wsBytesOpt;

    auto kernargs = implicitGemmKernargs(p, g, instance.tileM, instance.tileN);
    if(!kernargs || !fitsI32(wsBytes) || !fitsI32(splitK) || instance.tileK <= 0)
    {
        return std::nullopt;
    }
    // Each of the splitK launches covers a ceil(wg_K / splitK)-wide K slice, itself rounded
    // up to tile_k.
    const auto ks = ceilDiv(ceilDiv(gemm->k, splitK), instance.tileK) * instance.tileK;
    if(!fitsI32(ks))
    {
        return std::nullopt;
    }
    kernargs->push_back(static_cast<int32_t>(wsBytes)); // ws_bytes (ws_ptr is bound as a
        // buffer, not a scalar value)
    kernargs->push_back(static_cast<int32_t>(ks)); // ks
    kernargs->push_back(static_cast<int32_t>(splitK)); // ks_count
    Step s1{};
    s1.kernel = PlanKernel::SELF;
    s1.abi = Abi::IMPLICIT_TWO_STAGE;
    s1.grid = grid;
    s1.block = threads;
    s1.buffers = {Buffer::DY, Buffer::X, Buffer::DW, Buffer::WS};
    s1.values = std::move(*kernargs);

    const auto s2 = reduceStep(p, g, gemm->m, gemm->n, p.groups, wsBytes);
    if(!s2)
    {
        return std::nullopt;
    }

    Plan plan{};
    plan.launched = p;
    plan.geometry = g;
    plan.steps = {s1, *s2};
    plan.workspaces = {Workspace{Buffer::WS, 0, wsBytes}};
    plan.zeroDw = false;
    // A ws-store plan launched at exactly its R slabs writes every slab whole and the reduce
    // folds exactly those, so the workspace needs no zero fill; fewer slices leave slabs the
    // reduce would read stale (the fused NCHW tail folds only the launched ones, prepare()).
    plan.zeroWs = !instance.wsStore || splitK != wsReplicas;
    plan.splitK = splitK;
    plan.wsStoreSlabs = instance.wsStore ? splitK : 0;
    return plan;
}

/// _implicit_plan: identity_supports_problem, the launch grid (gx, gy from ConvArgs.grid()
/// over the unmerged problem, gz = groups/group_merge * splitK; group_merge is depthwise-
/// only, and its plans are among the golden-vector digests), then dispatch to the single- or two-
/// stage leg.
inline std::optional<Plan> implicitPlan(const Problem& p,
                                        const ImplicitInstance& instance,
                                        const Target& target = GFX950,
                                        std::string_view dtype = "fp16")
{
    const auto g = deriveGeometry(p);
    if(!g || !implicitAdmits(p, *g, instance, target))
    {
        return std::nullopt;
    }
    const auto gemm = wgradGemm(p, *g);
    if(!gemm || instance.tileM <= 0 || instance.tileN <= 0)
    {
        return std::nullopt;
    }
    const auto threads = instance.warpM * instance.warpN * instance.waveSize;
    const auto splitKOpt = target.arch == GFX950.arch
                               ? resolveWgradSplitK(p, *g, instance)
                               : resolveWgradSplitKPolicy(p, *g, instance, dtype);
    if(!splitKOpt)
    {
        return std::nullopt;
    }
    // A ws-store binary writes one slab per K-slice: at most WS_STORE_MAX_SPLIT of them, and
    // no more than the R slabs it was built with.
    const auto splitK
        = instance.wsStore ? wsStoreSplitK(*splitKOpt, instance.wsReplicas) : *splitKOpt;
    if(instance.wsStore && splitK < 2)
    {
        return std::nullopt;
    }
    const auto groupMerge = std::max<int64_t>(1, instance.groupMerge);
    if(p.groups % groupMerge != 0)
    {
        return std::nullopt;
    }
    // ConvArgs.grid(): (gx, gy, gz) = (N tiles, M tiles, groups * split) -- gx is the GEMM-N
    // (tile_n) tile count, gy the GEMM-M (tile_m) one, not the (M, N) order a reader would
    // guess.
    const std::array<int64_t, 3> grid{ceilDiv(gemm->n, instance.tileN),
                                      ceilDiv(gemm->m, instance.tileM),
                                      (p.groups / groupMerge) * splitK};
    if(!gridFits(grid, threads, I32_MAX))
    {
        return std::nullopt;
    }
    return instance.twoStage ? implicitTwoStagePlan(p, *g, instance, grid, threads, splitK)
                             : implicitSingleStagePlan(p, *g, instance, grid, threads, splitK);
}

// ---- direct-family plan (gfx950_conv_wgrad_aot_plan's direct leg) -----------------------

/// A direct family's (grid, block) plus, for a folded family, the fold's own "parts"
/// (n_partitions()) and "channels" (fold_channels(), default groups) -- the two values the
/// fold helper's kernargs need (DW_WGRAD_FOLD_ARGS) besides taps.
struct DirectGeometry
{
    std::array<int64_t, 3> grid;
    int64_t block;
    int64_t nPartitions = 0;
    int64_t foldChannels = 0;
};

/// cell_walk_splits (conv_direct_wgrad_tiled.py): the split count of a cw launch, the
/// fewest rounds of @p slots x segment iterations per cell (ties: fewer splits), at most
/// @p segIters and 16, with all slabs inside 2^25 fp32 elements. The kernel computes the same.
inline int64_t cellWalkSplits(int64_t tiles, int64_t segIters, int64_t dwElems, int64_t slots)
{
    constexpr int64_t MAX_SPLITS = 16;
    constexpr int64_t SLAB_ELEMS = int64_t{1} << 25;
    const auto most = std::min(
        {segIters, MAX_SPLITS, std::max<int64_t>(1, SLAB_ELEMS / std::max<int64_t>(dwElems, 1))});
    int64_t best = 1;
    auto bestCost = ceilDiv(tiles, slots) * segIters;
    for(int64_t s = 2; s <= MAX_SPLITS; ++s)
    {
        const auto cost = ceilDiv(tiles * s, slots) * ceilDiv(segIters, s);
        if(s <= most && cost < bestCost)
        {
            best = s;
            bestCost = cost;
        }
    }
    return best;
}

/// DirectWgradTiledSpec.launch_geometry (conv_direct_wgrad_tiled.py): not folded (atomic-adds
/// into dW directly).
inline std::optional<DirectGeometry>
    tiledGeometry(const Problem& p, const Geometry& g, const DirectInstance& i)
{
    const auto waveK = 16 * i.waveK16;
    const auto waveC = 16 * i.waveC16;
    const auto nWaves = i.wavesK * i.wavesC;
    if(nWaves <= 0 || i.qGroups <= 0)
    {
        return std::nullopt;
    }
    if((i.nhwCap > 0 && p.n * g.ho * g.wo > i.nhwCap)
       || (i.nhwFloor > 0 && p.n * g.ho * g.wo <= i.nhwFloor))
    {
        return std::nullopt; // nhw_cap / nhw_floor: outside the instance's reductions
    }
    if(i.ndy && (g.wo % 8 != 0 || i.unfoldN > 4))
    {
        return std::nullopt; // ndy: whole 8-column dY chunks
    }
    if(i.ndyw > 0 && (p.hi > i.ndyw || g.ho > i.ndyw || i.rowsPerSeg != 0))
    {
        return std::nullopt; // ndyw: the planes hold at most ndyw rows
    }
    const auto blockK = waveK * (i.gpack ? nWaves : i.wavesK);
    const auto blockC = waveC * (i.gpack ? nWaves : i.wavesC);
    if(blockK <= 0 || blockC <= 0 || i.unfoldN <= 0)
    {
        return std::nullopt;
    }
    const auto stripW = 32 / i.unfoldN;
    if(stripW <= 0)
    {
        return std::nullopt;
    }
    const auto nChannelTiles = i.gpack ? ceilDiv(p.groups, nWaves)
                                       : p.groups * ceilDiv(g.kpg, blockK) * ceilDiv(g.cpg, blockC);
    const auto nSegments = ceilDiv(p.n, i.unfoldN) * ceilDiv(g.wo, stripW)
                           * (i.rowsPerSeg > 0 ? ceilDiv(p.hi, i.rowsPerSeg) : 1);
    int64_t nSplits;
    if(i.oneSplit)
    {
        nSplits = 1;
    }
    else if(nChannelTiles <= 0 || i.targetBlocks <= 0)
    {
        return std::nullopt;
    }
    else if(i.cw)
    {
        nSplits = cellWalkSplits(nChannelTiles,
                                 ceilDiv(nSegments, i.qGroups),
                                 p.groups * g.kpg * p.y * p.x * g.cpg,
                                 i.targetBlocks);
    }
    else
    {
        const auto perTile = i.rowsPerSeg > 0
                                 ? ceilDiv(i.targetBlocks, nChannelTiles)
                                 : std::max<int64_t>(1, i.targetBlocks / nChannelTiles);
        nSplits = std::min(ceilDiv(nSegments, i.qGroups), perTile);
    }
    const auto threadsPerBlock = nWaves * i.qGroups * WAVE_SIZE;
    // nPartitions: the splits (n_splits()), the slab count of a slab instance.
    return DirectGeometry{{nChannelTiles * nSplits, 1, 1}, threadsPerBlock, nSplits, 0};
}

/// DwWgradLdsSpec.launch_geometry (conv_direct_dw_wgrad.py): folded, per-group taps.
inline std::optional<DirectGeometry>
    dwGeometry(const Problem& p, const Geometry& g, const DirectInstance& i)
{
    const auto blockC = i.laneCh * i.lanesC;
    const auto blockWo = i.lanesW; // cols_per_lane fixed at 1 (not a catalog knob)
    if(blockC <= 0 || blockWo <= 0 || i.strideH <= 0)
    {
        return std::nullopt;
    }
    const auto threads = i.lanesC * i.lanesW;
    const auto unroll = i.prefetch + ceilDiv(i.filterH, p.strideH);
    if(unroll <= 0)
    {
        return std::nullopt;
    }
    const auto rps = ceilDiv(i.rowsPerSeg, unroll) * unroll;
    const auto nChannelTiles = ceilDiv(p.groups, blockC);
    if(nChannelTiles <= 0)
    {
        return std::nullopt;
    }
    const auto nUnits = p.n * ceilDiv(g.wo, blockWo) * ceilDiv(g.ho, rps);
    const auto nPartitions = std::min(nUnits, ceilDiv(i.targetBlocks, nChannelTiles));
    return DirectGeometry{{nChannelTiles, nPartitions, 1}, threads, nPartitions, p.groups};
}

/// DwWgradColsSpec.launch_geometry (conv_direct_dw_wgrad.py): folded, per-group taps.
inline std::optional<DirectGeometry>
    dwColsGeometry(const Problem& p, const Geometry& g, const DirectInstance& i)
{
    if(i.strip <= 0 || i.threadsKnob <= 0 || i.filterH <= 0)
    {
        return std::nullopt;
    }
    const auto nUnits = ceilDiv(p.n * g.ho * (g.wo / i.strip), i.threadsKnob);
    const auto nPartitions = std::min(nUnits, ceilDiv(i.targetBlocks, i.filterH));
    return DirectGeometry{{i.filterH, nPartitions, 1}, i.threadsKnob, nPartitions, p.groups};
}

/// DwWgradMfmaSpec.launch_geometry (conv_direct_dw_wgrad_mfma.py): folded, per-group taps.
/// nPartitions() (n_q * n_z, no phased factor) is what the fold reads; the compute grid's own
/// z additionally multiplies by 4 on a phased (stride-2) problem.
inline std::optional<DirectGeometry>
    dwMfmaGeometry(const Problem& p, const Geometry& g, const DirectInstance& i)
{
    constexpr int64_t BC = 64;
    constexpr int64_t NW = 4;
    if(i.unfoldN <= 0 || i.rowsPerChunk <= 0)
    {
        return std::nullopt;
    }
    const auto phased = p.strideH == 2;
    const auto hh = phased ? (p.hi + 1) / 2 : p.hi;
    const auto blockQ = 4 * i.qTiles;
    if(blockQ <= 0)
    {
        return std::nullopt;
    }
    const auto nChannelTiles = ceilDiv(p.groups, BC);
    const auto nQ = ceilDiv(g.wo, blockQ);
    if(nChannelTiles <= 0 || nQ <= 0)
    {
        return std::nullopt;
    }
    const auto nUnits = ceilDiv(p.n, i.unfoldN) * ceilDiv(hh, i.rowsPerChunk);
    const auto nZ
        = std::min(nUnits, std::max<int64_t>(1, ceilDiv(i.targetBlocks, nChannelTiles * nQ)));
    const auto z = nZ * (phased ? 4 : 1);
    return DirectGeometry{{nChannelTiles, nQ, z}, NW * WAVE_SIZE, nQ * nZ, p.groups};
}

/// WgradGatherSpec.launch_geometry (conv_direct_wgrad_gather.py): folded, per-channel taps
/// (KH*KW*cpg); fold_channels() = groups * kpg.
inline std::optional<DirectGeometry>
    gatherGeometry(const Problem& p, const Geometry& g, const DirectInstance& i)
{
    const auto blockK = 16 * i.waveK16 * i.wavesK;
    if(blockK <= 0 || i.wavesK <= 0 || i.strideH <= 0)
    {
        return std::nullopt;
    }
    const auto threads = i.wavesK * WAVE_SIZE;
    const auto unroll = i.prefetch + ceilDiv(i.filterH, p.strideH);
    if(unroll <= 0)
    {
        return std::nullopt;
    }
    const auto rps = ceilDiv(i.rowsPerSeg, unroll) * unroll;
    const auto nKTiles = ceilDiv(p.groups * g.kpg, blockK);
    if(nKTiles <= 0)
    {
        return std::nullopt;
    }
    const auto nUnits = p.n * ceilDiv(g.wo, int64_t{32}) * ceilDiv(g.ho, rps);
    const auto nPartitions = std::min(nUnits, ceilDiv(i.targetBlocks, nKTiles));
    return DirectGeometry{{nKTiles, nPartitions, 1}, threads, nPartitions, p.groups * g.kpg};
}

/// GroupedWgradMfmaSpec.launch_geometry (conv_direct_grouped_wgrad_mfma.py): folded,
/// per-channel taps (KH*KW*cpg); fold_channels() = total_k = K.
inline std::optional<DirectGeometry>
    groupedMfmaGeometry(const Problem& p, const Geometry& g, const DirectInstance& i)
{
    constexpr int64_t BC = 64;
    if(i.wavesQ <= 0 || i.rowsPerChunk <= 0)
    {
        return std::nullopt;
    }
    const auto threads = i.wavesQ * WAVE_SIZE;
    const auto blockQ = 4 * i.waveQ4 * i.wavesQ;
    if(blockQ <= 0)
    {
        return std::nullopt;
    }
    const auto nChannelTiles = ceilDiv(p.c, BC); // total_c == C
    const auto nQ = ceilDiv(g.wo, blockQ);
    if(nChannelTiles <= 0 || nQ <= 0)
    {
        return std::nullopt;
    }
    const auto nUnits = p.n * ceilDiv(p.hi, i.rowsPerChunk);
    const auto nZ
        = std::min(nUnits, std::max<int64_t>(1, ceilDiv(i.targetBlocks, nChannelTiles * nQ)));
    return DirectGeometry{{nChannelTiles, nQ, nZ}, threads, nQ * nZ, p.k}; // total_k == K
}

// ---- gfx1250 direct families (wave32) -----------------------------------------------

/// gfx1250's wave size (the WMMA and FMA wgrad kernels are wave32).
constexpr int64_t GFX1250_WAVE_SIZE = 32;
/// The WMMA tile edge and K step of the wgrad WMMA kernels (_TILE, _KSTEP).
constexpr int64_t WMMA_TILE = 16;
constexpr int64_t WMMA_KSTEP = 32;

/// DirectConvWgradSpec(image_per_block, runtime_channels) on gfx1250 (direct_launch_geometry):
/// bx = (group * n_k_tiles + k_tile) * n_c_tiles + c_tile, by = the row block, bz = the image.
inline std::optional<DirectGeometry>
    gfx1250DirectWgradGeometry(const Problem& p, const Geometry& g, const DirectInstance& i)
{
    const auto blockK = i.wavesK * WMMA_TILE * i.waveTilesK;
    const auto blockC = i.wavesC * WMMA_TILE * i.waveTilesC;
    if(blockK <= 0 || blockC <= 0 || i.rowBlocks <= 0)
    {
        return std::nullopt;
    }
    const auto x = boundedProduct({p.groups, ceilDiv(g.kpg, blockK), ceilDiv(g.cpg, blockC)});
    if(!x)
    {
        return std::nullopt;
    }
    return DirectGeometry{{*x, i.rowBlocks, p.n}, i.wavesK * i.wavesC * GFX1250_WAVE_SIZE};
}

/// DirectConvWgradSpec(small_c[, small_k]) (direct_launch_geometry): bx = k_tile * n_n_tiles +
/// n_tile over the GEMM of M = sc_kpg and N = KH runs of KW * sc_cpg channels (each padded to
/// vec_x), by = the pixel block. small_k swaps the channel roles (sc_kpg = cpg, sc_cpg = kpg).
inline std::optional<DirectGeometry>
    gfx1250SmallCGeometry(const Problem& p, const Geometry& g, const DirectInstance& i)
{
    const bool smallK = i.variant == DirectVariant::DIRECT_WGRAD_SMALL_K;
    const auto scKpg = smallK ? g.cpg : g.kpg;
    const auto scCpg = smallK ? g.kpg : g.cpg;
    const auto blockK = i.wavesK * WMMA_TILE * i.waveTilesK;
    const auto blockC = i.wavesC * WMMA_TILE * i.waveTilesC;
    if(blockK <= 0 || blockC <= 0 || i.rowBlocks <= 0)
    {
        return std::nullopt;
    }
    auto run = p.x * scCpg;
    if(i.vecX != 0)
    {
        run = ceilDiv(run, i.vecX) * i.vecX;
    }
    const auto nTiles = ceilDiv(p.y * run, blockC);
    return DirectGeometry{{ceilDiv(scKpg, blockK) * nTiles, i.rowBlocks, 1},
                          i.wavesK * i.wavesC * GFX1250_WAVE_SIZE};
}

/// DirectDepthwiseWgradSpec.grid: (ceil(C / (wave * chan_per_lane)), ceil(N * Ho / (row_waves
/// * rows_per_wave)), 1), row_waves = waves / r_split.
inline std::optional<DirectGeometry>
    gfx1250DepthwiseGeometry(const Problem& p, const Geometry& g, const DirectInstance& i)
{
    if(i.chanPerLane <= 0 || i.rSplit <= 0 || i.waves <= 0 || i.rowsPerWave <= 0)
    {
        return std::nullopt;
    }
    const auto rowWaves = i.waves / i.rSplit;
    const auto rowsPerBlock = rowWaves * i.rowsPerWave;
    const auto rowsTotal = wideProduct({p.n, g.ho});
    if(rowsPerBlock <= 0 || !rowsTotal)
    {
        return std::nullopt;
    }
    return DirectGeometry{{ceilDiv(p.groups, GFX1250_WAVE_SIZE * i.chanPerLane),
                           ceilDiv(*rowsTotal, rowsPerBlock),
                           1},
                          i.waves * GFX1250_WAVE_SIZE};
}

/// DwWgradWmmaSpec.grid: x = channel blocks of 8 * waves times Wo tiles of tile_q, y =
/// n_split = max(1, min(ceil(target_blocks / x), N * ceil(Ho / rows))).
inline std::optional<DirectGeometry>
    gfx1250DepthwiseWmmaGeometry(const Problem& p, const Geometry& g, const DirectInstance& i)
{
    constexpr int64_t CHANNELS_PER_WAVE = 8; // DW_WGRAD_WMMA_CH
    if(i.waves <= 0 || i.tileQ <= 0 || i.rows <= 0)
    {
        return std::nullopt;
    }
    const auto gridX = ceilDiv(p.groups, CHANNELS_PER_WAVE * i.waves) * ceilDiv(g.wo, i.tileQ);
    const auto items = wideProduct({p.n, ceilDiv(g.ho, i.rows)});
    if(gridX <= 0 || !items)
    {
        return std::nullopt;
    }
    const auto nSplit = std::max<int64_t>(1, std::min(ceilDiv(i.targetBlocks, gridX), *items));
    return DirectGeometry{{gridX, nSplit, 1}, i.waves * GFX1250_WAVE_SIZE};
}

/// DirectWgradWmmaSpec.launch_geometry (q_steps 1, its spec default): planes of block_k x
/// block_c dW tiles, cut into n_split runs of the N * Wo-tile * (H + KH - 1) row steps, the
/// runs nearest target_blocks; xcd lays them out on x, else on z.
inline std::optional<DirectGeometry>
    gfx1250WmmaGeometry(const Problem& p, const Geometry& g, const DirectInstance& i)
{
    constexpr int64_t Q_STEPS = 1;
    const auto blockK = WMMA_TILE * i.tilesK * i.wavesK;
    const auto blockC = WMMA_TILE * i.tilesC * i.wavesC;
    if(blockK <= 0 || blockC <= 0)
    {
        return std::nullopt;
    }
    const auto planes = ceilDiv(p.k, blockK) * ceilDiv(p.c, blockC);
    const auto totalSteps = wideProduct({ceilDiv(g.wo, WMMA_KSTEP * Q_STEPS), p.n, p.hi + p.y - 1});
    if(planes <= 0 || !totalSteps)
    {
        return std::nullopt;
    }
    const auto runs = (i.targetBlocks + planes / 2) / planes;
    const auto nSplit = std::max<int64_t>(1, std::min(*totalSteps, runs));
    const auto threads = i.wavesK * i.wavesC * GFX1250_WAVE_SIZE;
    if(i.xcd != 0)
    {
        const auto x = wideProduct({planes, nSplit});
        if(!x)
        {
            return std::nullopt;
        }
        return DirectGeometry{{*x, 1, 1}, threads};
    }
    return DirectGeometry{{planes, 1, nSplit}, threads};
}

/// GroupedWgradWmmaSpec.launch_geometry: (C tiles of 16 * waves_c, Wo tiles of 32 * q_steps,
/// n_z); folded, per-channel taps (KH*KW*cpg); fold_channels() = total_k = K.
inline std::optional<DirectGeometry>
    gfx1250GroupedWmmaGeometry(const Problem& p, const Geometry& g, const DirectInstance& i)
{
    const auto blockC = WMMA_TILE * i.wavesC;
    const auto blockQ = WMMA_KSTEP * i.qSteps;
    if(blockC <= 0 || blockQ <= 0 || i.rowsPerChunk <= 0)
    {
        return std::nullopt;
    }
    const auto nChannelTiles = ceilDiv(p.c, blockC);
    const auto nQ = ceilDiv(g.wo, blockQ);
    const auto nUnits = wideProduct({p.n, ceilDiv(p.hi, i.rowsPerChunk)});
    if(nChannelTiles <= 0 || nQ <= 0 || !nUnits)
    {
        return std::nullopt;
    }
    const auto nZ
        = std::min(*nUnits, std::max<int64_t>(1, ceilDiv(i.targetBlocks, nChannelTiles * nQ)));
    return DirectGeometry{{nChannelTiles, nQ, nZ}, i.wavesC * GFX1250_WAVE_SIZE, nQ * nZ, p.k};
}

/// _direct_geometry's per-family dispatch. gfx950's plain direct_wgrad is NOT YET
/// IMPLEMENTED here (parseAotInstance refuses it on gfx950; the shipped catalog has no
/// instance of it); on gfx1250 direct_wgrad is the image-per-block wave32 kernel.
inline std::optional<DirectGeometry>
    directGeometry(const Problem& p, const Geometry& g, const DirectInstance& i)
{
    switch(i.variant)
    {
    case DirectVariant::DIRECT_WGRAD:
        // Only a gfx1250 instance reaches here (gfx950's is refused at parse time), and only
        // an image-per-block one (parseAotInstance).
        return gfx1250DirectWgradGeometry(p, g, i);
    case DirectVariant::DIRECT_WGRAD_SMALL_C:
    case DirectVariant::DIRECT_WGRAD_SMALL_K:
        return gfx1250SmallCGeometry(p, g, i);
    case DirectVariant::DIRECT_DEPTHWISE_WGRAD:
        return gfx1250DepthwiseGeometry(p, g, i);
    case DirectVariant::DIRECT_DEPTHWISE_WGRAD_WMMA:
        return gfx1250DepthwiseWmmaGeometry(p, g, i);
    case DirectVariant::DIRECT_WGRAD_WMMA:
        return gfx1250WmmaGeometry(p, g, i);
    case DirectVariant::DIRECT_WGRAD_GROUPED_WMMA:
        return gfx1250GroupedWmmaGeometry(p, g, i);
    case DirectVariant::DIRECT_WGRAD_TILED:
        return tiledGeometry(p, g, i);
    case DirectVariant::DIRECT_WGRAD_DW:
        return dwGeometry(p, g, i);
    case DirectVariant::DIRECT_WGRAD_DW_COLS:
        return dwColsGeometry(p, g, i);
    case DirectVariant::DIRECT_WGRAD_DW_MFMA:
        return dwMfmaGeometry(p, g, i);
    case DirectVariant::DIRECT_WGRAD_GATHER:
        return gatherGeometry(p, g, i);
    case DirectVariant::DIRECT_WGRAD_GROUPED_MFMA:
        return groupedMfmaGeometry(p, g, i);
    default:
        return std::nullopt;
    }
}

/// conv_abi.conv_direct_args_signature(direction="wgrad")'s trailing i32 kernargs after
/// (A=dY*, B=X*, D=dW*|ws*, A_bytes, B_bytes, D_bytes) -- read fresh from conv_abi.py this
/// pass: p_N, p_Hi, p_Wi, p_Ho, p_Wo, p_groups, p_total_c, p_total_k, then dY's NHWK strides
/// (Ho*Wo*total_k, Wo*total_k, total_k) and X's NHWC strides (Hi*Wi*total_c, Wi*total_c,
/// total_c). Filter/stride/pad/cpg/kpg are baked capabilities, not kernargs, so they do not
/// appear here -- unlike the implicit-GEMM ABI, the direct ABI carries no magic-number pairs
/// either (direct conv decodes its own ids from blockIdx directly, no k_wg/n_wg unfold).
/// p_total_c/p_total_k are the problem's REAL total channel counts (p.c/p.k) regardless of
/// whether this instance bakes cpg/kpg (a baked value only gates which problems admit; the
/// kernarg is always the live problem's own total).
inline std::optional<std::vector<int32_t>> directWgradKernargs(const Problem& p, const Geometry& g)
{
    const std::array<int64_t, 14> values{p.n,
                                         p.hi,
                                         p.wi,
                                         g.ho,
                                         g.wo,
                                         p.groups,
                                         p.c,
                                         p.k,
                                         g.ho * g.wo * p.k,
                                         g.wo * p.k,
                                         p.k,
                                         p.hi * p.wi * p.c,
                                         p.wi * p.c,
                                         p.c};
    std::vector<int32_t> out;
    out.reserve(values.size());
    for(const auto value : values)
    {
        if(!fitsI32(value))
        {
            return std::nullopt;
        }
        out.push_back(static_cast<int32_t>(value));
    }
    return out;
}

/// DwWgradFoldSpec.launch_geometry(channels) (conv_direct_dw_wgrad.py): ceil(channels * taps
/// / cols) blocks of slices * cols threads, at @p shape's cols/slices (0: the defaults,
/// _FOLD_COLS = 64 and _FOLD_SLICES = 16).
inline DirectGeometry foldGeometry(int64_t channels, int64_t taps, const FoldShape& shape = {})
{
    const auto cols = shape.cols != 0 ? shape.cols : FOLD_COLS;
    const auto slices = shape.slices != 0 ? shape.slices : FOLD_SLICES;
    return DirectGeometry{{ceilDiv(channels * taps, cols), 1, 1}, slices * cols};
}

/// identity_supports_problem's "baked filter geometry (direct conv)" block: a direct
/// instance bakes filter_h/filter_w/stride_h/stride_w/dilation_h/dilation_w/pad_h/pad_w
/// into the binary -- unlike implicit GEMM, 0 is a real baked value here (PAD=0 for a 1x1
/// filter), never "runtime", so every one of these fields must match the problem exactly.
/// cpg/kpg stay "0 means runtime" (DIRECT_WGRAD/DIRECT_WGRAD_TILED take both as kernargs;
/// DIRECT_WGRAD_GATHER bakes cpg only), so those two are checked only when baked nonzero.
inline bool directAdmits(const Problem& p, const Geometry& g, const DirectInstance& i)
{
    if(i.filterH != p.y || i.filterW != p.x || i.strideH != p.strideH || i.strideW != p.strideW
       || i.dilationH != p.dilationH || i.dilationW != p.dilationW || i.padH != p.padH
       || i.padW != p.padW)
    {
        return false;
    }
    if(i.cpg != 0 && i.cpg != g.cpg)
    {
        return false;
    }
    if(i.kpg != 0 && i.kpg != g.kpg)
    {
        return false;
    }
    // direct_wgrad_tiled takes cpg/kpg as kernargs (baked 0 above), so the generic baked-
    // match check above never constrains them; DirectWgradTiledSpec.validate() does, on the
    // real runtime cpg/kpg: an 8/4-element alignment (dY's 16-byte chunk vs. a pixel's
    // channels) and each wave tile (wave_k/wave_c) must fit inside its group (gpack further
    // demands an EXACT fit, not merely fitting inside).
    if(i.variant == DirectVariant::DIRECT_WGRAD_TILED)
    {
        if(i.dw16 && !i.oneSplit)
        {
            return false; // "dw16 stores dW whole: needs one_split"
        }
        const auto waveK = 16 * i.waveK16;
        const auto waveC = 16 * i.waveC16;
        if(g.cpg % 8 != 0 || g.kpg % 4 != 0 || g.cpg < waveC)
        {
            return false;
        }
        if(i.kpad ? (p.groups != 1 || i.gpack || i.wavesK != 1 || g.kpg >= waveK) : g.kpg < waveK)
        {
            return false; // kpad serves only the K a plain tile refuses
        }
        if(i.gpack && (p.groups < 2 || g.kpg != waveK || g.cpg != waveC))
        {
            return false;
        }
    }
    // Every other family's own is_valid_*_spec re-validates cpg/kpg/groups on the REAL
    // problem too, even where cpg/kpg are baked (gather bakes cpg but reads kpg at run
    // time; the depthwise families bake neither): the baked-field match above cannot see
    // these, since a depthwise/per-channel family's binary serves a whole range of
    // groups/channel counts, not one exact shape.
    switch(i.variant)
    {
    case DirectVariant::DIRECT_WGRAD_DW:
        if(g.cpg != 1 || g.kpg != 1 || p.groups % 8 != 0)
        {
            return false; // "depthwise only" / "C must be a multiple of 8"
        }
        break;
    case DirectVariant::DIRECT_WGRAD_DW_MFMA:
    {
        if(g.cpg != 1 || g.kpg != 1 || p.groups % 8 != 0)
        {
            return false; // "depthwise only" / "C must be a multiple of 8"
        }
        // image_pitch(): columns between packed images -- an output's KW taps stay inside
        // its own image and padding, and the dY rows do not overlap. Problem-dependent
        // (Wo, Wi), unlike every other dw_mfma knob rule (static, already true at catalog
        // build time for this instance's baked filter/pad/stride).
        if(i.unfoldN > 1)
        {
            const auto imagePitch = std::max({g.wo, g.wo + p.x - 1 - p.padW, p.padW + p.wi});
            if(i.unfoldN * imagePitch > 4 * i.qTiles)
            {
                return false; // "{unfold_n} images at pitch ... exceed the block_q-col tile"
            }
        }
        break;
    }
    case DirectVariant::DIRECT_WGRAD_DW_COLS:
    {
        // direct_spec_for_problem's own pre-check, ahead of identity_supports_problem: the
        // binary bakes the exact channel/group count (colsChannels), not just depthwise
        // capability (cpg/kpg == 1, which every group count shares).
        if(i.colsChannels != p.groups)
        {
            return false; // "binary bakes C={colsChannels}, problem has C={groups}"
        }
        if(g.cpg != 1 || g.kpg != 1 || p.groups > 8 || p.x * p.groups > 96)
        {
            return false; // "depthwise only" / "small-C kernel: C <= 8" / "too many accs"
        }
        // A whole 16-byte vector at a build-time phase keeps every vector start on an
        // 8-element boundary -- problem-dependent (Wi, Wo), unlike every other dw_cols
        // knob rule.
        const auto c = p.groups;
        if(i.strip < 1 || (i.strip * c) % 8 != 0 || (i.strip * p.strideW * c) % 8 != 0
           || (p.wi * c) % 8 != 0 || (g.wo * c) % 8 != 0 || g.wo % i.strip != 0)
        {
            return false;
        }
        break;
    }
    case DirectVariant::DIRECT_WGRAD_GATHER:
        if(i.gatherGrouped)
        {
            if(p.groups < 2 || g.cpg != g.kpg || (g.kpg != 4 && g.kpg != 8 && g.kpg != 16))
            {
                return false; // "grouped needs groups > 1 and cpg == kpg in (4, 8, 16)"
            }
        }
        else if(p.groups != 1)
        {
            return false; // "dense layers only (grouped=False)"
        }
        if(g.kpg % 8 != 0 || p.x * g.cpg > 96)
        {
            return false; // "K must be a multiple of 8" / "KW * C must be at most 96"
        }
        // Whole 16-byte chunks from an aligned start at a build-time phase: ungrouped only
        // (grouped bakes a fixed per-group layout with no such alignment need).
        if(!i.gatherGrouped && ((p.wi * g.cpg) % 8 != 0 || (32 * p.strideW * g.cpg) % 8 != 0))
        {
            return false; // "W * C and 32 * stride * C must be multiples of 8"
        }
        break;
    case DirectVariant::DIRECT_WGRAD_GROUPED_MFMA:
        if(g.cpg != g.kpg || (g.cpg != 4 && g.cpg != 8) || p.c % 8 != 0)
        {
            return false; // "cpg = kpg in (4, 8)" / "C must be a multiple of 8"
        }
        break;
    // gfx1250: the problem-dependent half of each family's validator (its knob-only rules
    // ran when the catalog was built, on the instance's own capability probe).
    case DirectVariant::DIRECT_WGRAD:
        // is_valid_wgrad_spec (image-per-block, runtime channels): a 16-channel wave tile
        // per operand; direct_spec_for_problem: no more C waves than channel tiles.
        if(g.kpg < WMMA_TILE || g.cpg < WMMA_TILE || i.wavesC > ceilDiv(g.cpg, WMMA_TILE))
        {
            return false;
        }
        break;
    case DirectVariant::DIRECT_WGRAD_SMALL_C:
    case DirectVariant::DIRECT_WGRAD_SMALL_K:
        if(p.groups != 1)
        {
            return false; // "small_c needs groups=1"
        }
        break;
    case DirectVariant::DIRECT_DEPTHWISE_WGRAD:
        if(g.cpg != 1 || g.kpg != 1 || i.chanPerLane <= 0 || p.groups % i.chanPerLane != 0)
        {
            return false; // "channels must be a multiple of chan_per_lane"
        }
        break;
    case DirectVariant::DIRECT_DEPTHWISE_WGRAD_WMMA:
    {
        if(g.cpg != 1 || g.kpg != 1 || p.groups % 8 != 0)
        {
            return false; // "channels must be a multiple of 8 (16-byte NHWC reads)"
        }
        // The fp32 replicated scratch behind a 32-bit buffer descriptor.
        const auto scratch
            = wideProduct({4, std::max<int64_t>(1, i.directWsReplicas), p.groups, p.y, p.x});
        if(!scratch || *scratch > I32_MAX)
        {
            return false;
        }
        break;
    }
    case DirectVariant::DIRECT_WGRAD_WMMA:
        if(p.groups != 1 || p.c % 8 != 0 || p.k % 8 != 0)
        {
            return false; // "groups == 1 only" / "C and K must be multiples of 8"
        }
        break;
    case DirectVariant::DIRECT_WGRAD_GROUPED_WMMA:
        if(g.cpg != g.kpg || (g.cpg != 4 && g.cpg != 8) || p.c % WMMA_TILE != 0)
        {
            return false; // "cpg = kpg in (4, 8)" / "C must be a multiple of 16"
        }
        break;
    default:
        break;
    }
    return true;
}

/// _fp32_dw_plan: a direct instance writing fp32 dW adds (or, with oneSplit, stores) fp32
/// into a zeroed workspace of @p replicas copies of dW, laid out as rocKE's two-stage scratch
/// (direct_wgrad_reduce_dims: groups slabs of kpg x Y*X*cpg per replica, or C x Y*X in one
/// group for the depthwise kernels), and HELPER_REDUCE at that replica count folds them into
/// dW whole. One replica is gfx950's fp32-dW tiled cast and gfx1250's dense WMMA cast.
inline std::optional<Plan> fp32DwPlan(const Problem& p,
                                      const Geometry& g,
                                      const DirectGeometry& geometry,
                                      DirectVariant variant,
                                      int64_t replicas)
{
    const bool depthwise = isDepthwiseScratchVariant(variant);
    const auto wgM = depthwise ? p.groups : g.kpg;
    const auto wgNOpt = depthwise ? boundedProduct({p.y, p.x}) : boundedProduct({p.y, p.x, g.cpg});
    const auto groups = depthwise ? int64_t{1} : p.groups;
    if(!wgNOpt)
    {
        return std::nullopt;
    }
    const auto wgN = *wgNOpt;
    const auto wsBytesOpt = wgradWorkspaceBytes(groups, replicas, wgM, wgN);
    if(!wsBytesOpt)
    {
        return std::nullopt; // "the fp32 dW workspace exceeds the 2^31-byte operand addressing"
    }
    auto kernargs = directWgradKernargs(p, g);
    if(!kernargs)
    {
        return std::nullopt;
    }
    Step conv{};
    conv.kernel = PlanKernel::SELF;
    conv.abi = Abi::DIRECT_WGRAD;
    conv.grid = geometry.grid;
    conv.block = geometry.block;
    // D_bytes is the WS buffer's size at launch, as for the folded families.
    conv.buffers = {Buffer::DY, Buffer::X, Buffer::WS, Buffer::NONE};
    conv.values = std::move(*kernargs);
    const auto cast = reduceStep(p, g, wgM, wgN, groups, *wsBytesOpt);
    if(!cast)
    {
        return std::nullopt;
    }
    Plan plan{};
    plan.launched = p;
    plan.geometry = g;
    plan.steps = {conv, *cast};
    plan.workspaces = {Workspace{Buffer::WS, 0, *wsBytesOpt}};
    plan.zeroDw = false;
    plan.zeroWs = true;
    return plan;
}

/// benchmarks/common/direct_kernel_sweep.py's _wgrad_slab_plan (with
/// check_wgrad_slab_fold_launch): a slab direct_wgrad_tiled instance stores one fp32 slab per split
/// (every element, so no zeroing) into a [n_splits][dW] workspace, and HELPER_SLAB_FOLD sums
/// the slabs into dW (WgradSlabFoldSpec: 256 threads, 4 * 256 / slices elements per block).
inline std::optional<Plan>
    tiledSlabPlan(const Problem& p, const Geometry& g, const DirectGeometry& geometry)
{
    const auto parts = geometry.nPartitions;
    if(parts < 2)
    {
        return std::nullopt; // "one split: no slabs to fold"
    }
    const auto nElems = wideProduct({p.groups, g.kpg, p.y, p.x, g.cpg});
    if(nElems && *nElems % 4 != 0)
    {
        return std::nullopt; // check_wgrad_slab_fold_launch: the fold stores dW in quads
    }
    const auto wsBytes = nElems ? wideProduct({4, parts, *nElems}) : std::nullopt;
    if(!wsBytes || *wsBytes > I32_MAX)
    {
        return std::nullopt; // "slab scratch past 2 GiB"
    }
    auto kernargs = directWgradKernargs(p, g);
    if(!kernargs)
    {
        return std::nullopt;
    }
    constexpr int64_t SLAB_FOLD_THREADS = 256;
    const auto slices = slabFoldSlices(parts);
    const auto elemsPerBlock = 4 * (SLAB_FOLD_THREADS / slices);
    Step conv{};
    conv.kernel = PlanKernel::SELF;
    conv.abi = Abi::DIRECT_WGRAD;
    conv.grid = geometry.grid;
    conv.block = geometry.block;
    conv.buffers = {Buffer::DY, Buffer::X, Buffer::WS, Buffer::NONE};
    conv.values = std::move(*kernargs);
    Step fold{};
    fold.kernel = PlanKernel::HELPER_SLAB_FOLD;
    fold.abi = Abi::SLAB_FOLD;
    fold.grid = {ceilDiv(*nElems, elemsPerBlock), 1, 1};
    fold.block = SLAB_FOLD_THREADS;
    fold.buffers = {Buffer::WS, Buffer::NONE, Buffer::DW, Buffer::NONE};
    fold.values = {static_cast<int32_t>(parts), static_cast<int32_t>(*nElems)};
    Plan plan{};
    plan.launched = p;
    plan.geometry = g;
    plan.steps = {conv, fold};
    plan.workspaces = {Workspace{Buffer::WS, 0, *wsBytes}};
    plan.zeroDw = false;
    plan.zeroWs = false;
    return plan;
}

/// Whether @p variant takes a column padding of its own (rocKE's PER_AXIS_PAD_VARIANTS among
/// the target's families: direct_wgrad_tiled on gfx950, direct_depthwise_wgrad_wmma on
/// gfx1250).
inline bool isPerAxisPadVariant(DirectVariant variant)
{
    return variant == DirectVariant::DIRECT_WGRAD_TILED
           || variant == DirectVariant::DIRECT_DEPTHWISE_WGRAD_WMMA;
}

/// _direct_plan: the direct kernels compile one stride (every family) and, except the
/// PER_AXIS_PAD_VARIANTS members, one padding. Dispatches on isFoldedVariant for the fold
/// helper's two-step construction (direct_wgrad_fold_knobs: taps = KH*KW, or KH*KW*cpg for
/// the per-channel families) and on fp32DwReplicas for the workspace + reduce one.
inline std::optional<Plan>
    directPlan(const Problem& p, const DirectInstance& instance, const Target& target = GFX950)
{
    if(p.strideH != p.strideW)
    {
        return std::nullopt; // "the direct kernels compile one stride only"
    }
    if(p.padH != p.padW && !isPerAxisPadVariant(instance.variant))
    {
        return std::nullopt; // "the direct kernels compile one padding only"
    }
    const auto g = deriveGeometry(p);
    if(!g)
    {
        return std::nullopt;
    }
    if(!directAdmits(p, *g, instance))
    {
        return std::nullopt;
    }
    const auto geometry = directGeometry(p, *g, instance);
    if(!geometry)
    {
        return std::nullopt;
    }
    if(!gridFits(geometry->grid, geometry->block, I32_MAX))
    {
        return std::nullopt;
    }
    if(instance.slab)
    {
        return tiledSlabPlan(p, *g, *geometry);
    }
    if(const auto replicas = fp32DwReplicas(instance, target); replicas > 0)
    {
        return fp32DwPlan(p, *g, *geometry, instance.variant, replicas);
    }
    if(!isFoldedVariant(instance.variant))
    {
        auto kernargs = directWgradKernargs(p, *g);
        if(!kernargs)
        {
            return std::nullopt;
        }
        Step step{};
        step.kernel = PlanKernel::SELF;
        step.abi = Abi::DIRECT_WGRAD;
        step.grid = geometry->grid;
        step.block = geometry->block;
        step.buffers = {Buffer::DY, Buffer::X, Buffer::DW, Buffer::NONE};
        step.values = std::move(*kernargs);
        Plan plan{};
        plan.launched = p;
        plan.geometry = *g;
        plan.steps = {step};
        // The one unfolded variant served here is gfx950's dw16 direct_wgrad_tiled, which
        // stores dW whole (a plain store, not an atomic add -- DirectWgradTiledSpec.dw16/
        // one_split), so it needs no pre-zeroing, exactly like the folded families' own fold
        // step below.
        plan.zeroDw = false;
        return plan;
    }
    // Folded: the compute pass stores one partial slot per partition into the scratch ws
    // (no zeroing -- the fold writes dW whole).
    const auto taps = foldTaps(*g, instance);
    if(taps <= 0 || geometry->foldChannels <= 0)
    {
        return std::nullopt;
    }
    const auto workspaceBytesOpt
        = wideProduct({geometry->nPartitions, taps, geometry->foldChannels, 4});
    if(!workspaceBytesOpt || *workspaceBytesOpt > I32_MAX)
    {
        return std::nullopt;
    }
    const auto workspaceBytes = *workspaceBytesOpt;
    const auto foldGeom = foldGeometry(geometry->foldChannels, taps, foldShape(instance.variant));
    if(!gridFits(foldGeom.grid, foldGeom.block, I32_MAX) || !fitsI32(geometry->nPartitions)
       || !fitsI32(geometry->foldChannels))
    {
        return std::nullopt;
    }

    auto kernargs = directWgradKernargs(p, *g);
    if(!kernargs)
    {
        return std::nullopt;
    }
    Step conv{};
    conv.kernel = PlanKernel::SELF;
    conv.abi = Abi::DIRECT_WGRAD;
    conv.grid = geometry->grid;
    conv.block = geometry->block;
    conv.buffers = {Buffer::DY, Buffer::X, Buffer::WS, Buffer::NONE};
    // D_bytes (the scratch ws's own byte count, workspaceBytes below) is resolved via the
    // WS buffer's size at launch time, same as every other ABI's *_bytes slot in this
    // header -- not a value in this trailing scalar list.
    conv.values = *kernargs;

    Step fold{};
    fold.kernel = PlanKernel::HELPER_FOLD;
    fold.abi = Abi::FOLD;
    fold.grid = foldGeom.grid;
    fold.block = foldGeom.block;
    fold.buffers = {Buffer::WS, Buffer::NONE, Buffer::DW, Buffer::NONE};
    // ConvWgradAotStep.values: tuple(zip(DW_WGRAD_FOLD_ARGS, (n_partitions, channels))) --
    // DW_WGRAD_FOLD_ARGS = ("parts", "channels"), the only two trailing i32 kernargs this
    // step's wire format carries (no implicit A_bytes/D_bytes; that convention belongs to the
    // dispatcher's ConvLaunchPlan.values(), not this adapter's serialize()/digest()).
    fold.values = {static_cast<int32_t>(geometry->nPartitions),
                   static_cast<int32_t>(geometry->foldChannels)};

    Plan plan{};
    plan.launched = p;
    plan.geometry = *g;
    plan.steps = {conv, fold};
    plan.workspaces = {Workspace{Buffer::WS, 0, workspaceBytes}};
    plan.zeroDw = false;
    return plan;
}

/// What the plan's helper steps are looked up by on @p problem: the fold's taps and block
/// shape, and the reduce helper's replica count (0 when the instance is not folded / not
/// two-stage / writes no fp32 dW -- those steps never occur then). The per-channel families'
/// (gather, grouped MFMA/WMMA) fold sums KH*KW*cpg taps, so their tap count needs the live
/// problem's cpg -- the same filterH/filterW/cpg directPlan sizes the workspace from. The
/// matcher and prepare must both read it: a fold helper of the wrong tap count (the pack
/// also carries the depthwise KH*KW one) launches and sums the partitions misaligned.
struct HelperExtras
{
    int64_t taps = 0;
    FoldShape fold;
    int64_t reduceWsReplicas = 0;
    /// The slab fold's slices (HELPER_SLAB_FOLD); 0 when the instance is not a slab one.
    int64_t slabSlices = 0;
};

inline HelperExtras helperExtras(const Problem& problem, const AotInstance& instance)
{
    HelperExtras extras{};
    if(instance.direct && instance.isFolded())
    {
        const auto geometry = deriveGeometry(problem);
        extras.taps = geometry ? foldTaps(*geometry, *instance.direct) : 0;
        extras.fold = foldShape(instance.direct->variant);
    }
    if(instance.direct && instance.direct->slab)
    {
        const auto geometry = deriveGeometry(problem);
        const auto tiled
            = geometry ? tiledGeometry(problem, *geometry, *instance.direct) : std::nullopt;
        extras.slabSlices = tiled ? slabFoldSlices(tiled->nPartitions) : 0;
    }
    if(instance.implicit)
    {
        extras.reduceWsReplicas = effectiveWsReplicas(instance.implicit->wsReplicas);
    }
    else if(instance.direct)
    {
        extras.reduceWsReplicas = fp32DwReplicas(*instance.direct, instance.target);
    }
    return extras;
}

/// The patch view of a non-overlapping patch problem (filter == stride, no padding, no
/// dilation, ungrouped, Hi == Ho * Y and Wi == Wo * X): the same bytes read as a stride-1
/// problem with one dY row per image -- N' = N * Ho images of Y rows and Wo columns, X * C
/// channels per pixel, a Y x 1 filter. dY [N, Ho, Wo, K] is [N * Ho, 1, Wo, K], X
/// [N, Ho * Y, Wo * X, C] is [N * Ho, Y, Wo, X * C], and dW [K, Y, X, C] is [K, Y, 1, X * C],
/// so the plan's kernargs address the graph's own tensors. Its channel run is X * C wide, so an
/// implicit-GEMM instance whose B vector does not divide C (C = 3 patch embeddings) can serve it.
inline std::optional<Problem> patchView(const Problem& p)
{
    if(p.groups != 1 || p.x < 2 || p.strideH != p.y || p.strideW != p.x || p.padH != 0
       || p.padW != 0 || p.dilationH != 1 || p.dilationW != 1 || p.hi % p.y != 0 || p.wi % p.x != 0)
    {
        return std::nullopt;
    }
    const auto ho = p.hi / p.y;
    const auto wo = p.wi / p.x;
    const auto images = boundedProduct({p.n, ho});
    const auto channels = boundedProduct({p.x, p.c});
    if(!images || !channels)
    {
        return std::nullopt;
    }
    Problem view{};
    view.n = *images;
    view.hi = p.y;
    view.wi = wo;
    view.c = *channels;
    view.k = p.k;
    view.y = p.y;
    view.x = 1;
    return view;
}

/// The launch plan of @p instance on @p p, or nullopt when it does not serve @p p. The
/// 16-bit atomic opt-out is not an argument: it is the atomic_16bit_split_k knob pin, which
/// the SDK applies before this runs (usesPacked16BitAtomic).
inline std::optional<Plan> instancePlan(const Problem& p, const AotInstance& instance)
{
    if(instance.implicit)
    {
        // The bf16 ws-store twins are the stride-2 dense wgrad cells: on a unit-stride problem
        // they only add candidates the tuner can mis-pick (the shipped cells serve those rows).
        // Documented with their pack's generator (make_conv_wgrad_supplementary_kdp.py).
        if(instance.implicit->wsStore && instance.dtype == "bf16" && p.strideH == 1
           && p.strideW == 1)
        {
            return std::nullopt;
        }
        auto plan = implicitPlan(p, *instance.implicit, instance.target, instance.dtype);
        // Only an instance the graph's own problem refuses runs the patch view, and only a
        // two-stage one (not the ws-store twins): every plan the graph's problem admits
        // stays as it was. The single-stage cells are left out: on the N16 patch rows one
        // samples warm first while it runs cold slower than the two-stage cells. gfx950 only:
        // gfx1250's catalog and ranker are measured without the view.
        if(!plan && instance.target.arch == GFX950.arch && instance.implicit->twoStage
           && !instance.implicit->wsStore)
        {
            if(const auto view = patchView(p))
            {
                plan = implicitPlan(*view, *instance.implicit, instance.target, instance.dtype);
            }
        }
        return plan;
    }
    if(instance.direct)
    {
        return directPlan(p, *instance.direct, instance.target);
    }
    return std::nullopt;
}

// ---- launch-time buffer checks ------------------------------------------------------

/// Why launch() must refuse its bound buffers, or nullopt when they are usable: dY, X and dW
/// (@p tensors, in that order, sized by @p bytes) non-null, 16-byte aligned and pairwise
/// nonoverlapping, and, when the plan lays out a workspace (@p needsWorkspace), a non-null
/// 16-byte aligned @p workspace that shares no byte with dY, X or dW (the plan's workspace
/// regions span @p workspaceBytes from @p workspace: Stage 1 zeroes and atomically
/// accumulates into them, so an overlapping tensor would be corrupted). Host-only
/// (addresses, no HIP call), so each refusal is testable without a device. The workspace's
/// capacity is not checked here: the caller sized it from workspaceBytes, which the SDK
/// passes in, and launch() receives no size to compare.
inline std::optional<std::string_view> launchBuffersError(const std::array<uintptr_t, 3>& tensors,
                                                          const std::array<int64_t, 3>& bytes,
                                                          bool needsWorkspace,
                                                          uintptr_t workspace,
                                                          int64_t workspaceBytes)
{
    constexpr uintptr_t ALIGNMENT = 16;
    for(const auto address : tensors)
    {
        if(address == 0 || address % ALIGNMENT != 0)
        {
            return "requires non-null device pointers aligned to 16 bytes";
        }
    }
    if(!bufferRangesDoNotOverlap(tensors, bytes))
    {
        return "requires nonoverlapping gradient, input, and weight-gradient storage";
    }
    if(needsWorkspace && (workspace == 0 || workspace % ALIGNMENT != 0))
    {
        return "requires a workspace aligned to 16 bytes";
    }
    if(needsWorkspace
       && !conv_aot::workspaceOverlapsNoTensor(tensors, bytes, workspace, workspaceBytes))
    {
        return "requires a workspace that overlaps no gradient, input, or weight-gradient tensor";
    }
    return std::nullopt;
}

// ---- batch slices ----------------------------------------------------------------------

/// The images per batch slice of a problem whose dY or X passes the i32 kernel ABI as a
/// whole (deriveGeometry refuses it) while one image fits: the slices are balanced, each
/// within the ABI. std::nullopt when the whole problem fits or one image does not.
inline std::optional<int64_t> batchSliceImages(const Problem& p)
{
    if(p.n < 2 || deriveGeometry(p))
    {
        return std::nullopt;
    }
    auto one = p;
    one.n = 1;
    const auto g = deriveGeometry(one);
    if(!g)
    {
        return std::nullopt;
    }
    // One image's dY and X bytes, as deriveGeometry measures them (tensorBytes).
    const auto bytes = tensorBytes(one, *g);
    const auto perImage = std::max(bytes[0], bytes[1]);
    const auto slices = ceilDiv(p.n, I32_MAX / perImage);
    const auto images = ceilDiv(p.n, slices);
    // The slice size must pass deriveGeometry's own limits. TestGfx950ConvWgradGeometry's
    // EverySliceSizeDerives checks that every problem whose one image fits is sliced.
    auto slice = p;
    slice.n = images;
    if(!deriveGeometry(slice))
    {
        return std::nullopt;
    }
    return images;
}

/// An instance's plan on a batch that passes the i32 kernel ABI (batchSliceImages): its
/// plan on each slice of images, as a problem of its own, with the compute steps run once
/// per slice over windows of dY and X and the helper steps once at the end. Served only
/// where the slices add into one accumulator: a plan whose compute steps add into a zeroed
/// workspace that its helper then casts or folds into dW. Every slice must lay out the same
/// workspace and helper steps, and no helper step may bind dY or X (helpers launch once,
/// unwindowed, and a whole dY or X past the i32 ABI cannot be bound).
inline std::optional<Plan> batchSplitPlan(const Problem& p, const AotInstance& instance)
{
    const auto images = batchSliceImages(p);
    // A one_split tiled instance stores (not adds) its fp32 dW: a later slice would
    // overwrite the earlier ones. A single-stage split-K instance rounds its 16-bit dW once
    // per split and per slice (usesPacked16BitAtomic): sliced batches are the long
    // reductions where that drifts, so it is not sliced. (A second guard: such a plan
    // zeroes dW and adds into no workspace, so accumulatingWs below refuses it as well.)
    // A ws-store two-stage instance plain-stores (not adds) each K-slice into its own slab:
    // a later batch slice would overwrite the earlier ones' slabs, so it is not sliced either.
    if(!images || (instance.direct && instance.direct->oneSplit)
       || (instance.implicit
           && (usesPacked16BitAtomic(*instance.implicit) || instance.implicit->wsStore)))
    {
        return std::nullopt;
    }
    // nhw_cap / nhw_floor bound the instance's whole reduction (N * Ho * Wo), not one
    // slice's: a small-NHW instance must not serve a huge batch slice by slice.
    if(instance.direct && (instance.direct->nhwCap > 0 || instance.direct->nhwFloor > 0))
    {
        auto one = p;
        one.n = 1;
        const auto g1 = deriveGeometry(one);
        const auto nhw = g1 ? wideProduct({p.n, g1->ho, g1->wo}) : std::nullopt;
        if(!nhw || (instance.direct->nhwCap > 0 && *nhw > instance.direct->nhwCap)
           || (instance.direct->nhwFloor > 0 && *nhw <= instance.direct->nhwFloor))
        {
            return std::nullopt;
        }
    }
    std::optional<Plan> out;
    size_t helpers = 0;
    for(int64_t n0 = 0; n0 < p.n; n0 += *images)
    {
        auto sub = p;
        sub.n = std::min(*images, p.n - n0);
        auto plan = instancePlan(sub, instance);
        if(!plan || plan->steps.empty())
        {
            return std::nullopt;
        }
        size_t compute = 0;
        while(compute < plan->steps.size() && plan->steps[compute].kernel == PlanKernel::SELF)
        {
            ++compute;
        }
        const bool accumulatingWs
            = plan->zeroWs && !plan->zeroDw && compute >= 1 && compute < plan->steps.size();
        if(!accumulatingWs)
        {
            return std::nullopt;
        }
        for(size_t i = compute; i < plan->steps.size(); ++i)
        {
            const auto& buffers = plan->steps[i].buffers;
            if(std::find(buffers.begin(), buffers.end(), Buffer::DY) != buffers.end()
               || std::find(buffers.begin(), buffers.end(), Buffer::X) != buffers.end())
            {
                return std::nullopt;
            }
        }
        const auto g = deriveGeometry(sub);
        if(!g)
        {
            return std::nullopt;
        }
        const auto dyImage = g->ho * g->wo * p.k * 2;
        const auto xImage = p.hi * p.wi * p.c * 2;
        for(size_t i = 0; i < compute; ++i)
        {
            auto& step = plan->steps[i];
            if(step.buffers[0] != Buffer::DY || step.buffers[1] != Buffer::X)
            {
                return std::nullopt;
            }
            step.window = std::array<int64_t, 4>{
                n0 * dyImage, sub.n * dyImage, n0 * xImage, sub.n * xImage};
        }
        if(!out)
        {
            // The first slice's plan, member for member (zero fills, split-K degree, ws-store
            // slabs), relaunched over the whole problem.
            helpers = plan->steps.size() - compute;
            out = std::move(*plan);
            out->launched = p;
            out->geometry = *g;
            continue;
        }
        // The same workspace and helper steps as the first slice's: the slices share one
        // accumulator and the helpers run once over it. The last slice can hold fewer images,
        // so an instance whose workspace or helper arguments depend on N is refused here
        // whole rather than sliced (today's implicit and tiled-cast plans depend on N in
        // their compute steps only).
        if(plan->steps.size() - compute != helpers
           || plan->workspaces.size() != out->workspaces.size())
        {
            return std::nullopt;
        }
        for(size_t i = 0; i < plan->workspaces.size(); ++i)
        {
            const auto& a = plan->workspaces[i];
            const auto& b = out->workspaces[i];
            if(a.name != b.name || a.offset != b.offset || a.bytes != b.bytes)
            {
                return std::nullopt;
            }
        }
        const auto tail = out->steps.end() - static_cast<std::ptrdiff_t>(helpers);
        for(size_t i = 0; i < helpers; ++i)
        {
            const auto& a = plan->steps[compute + i];
            const auto& b = *(tail + static_cast<std::ptrdiff_t>(i));
            if(a.kernel != b.kernel || a.abi != b.abi || a.grid != b.grid || a.block != b.block
               || a.buffers != b.buffers || a.values != b.values)
            {
                return std::nullopt;
            }
        }
        const auto computeEnd = plan->steps.begin() + static_cast<std::ptrdiff_t>(compute);
        out->steps.insert(tail, plan->steps.begin(), computeEnd);
    }
    return out;
}

// ---- the deterministic fallback order -----------------------------------------------

/// The engine's fallback order among the instances serving one problem (the score symbol),
/// used only when the ranker its UED binds does not load; higher is better. Mirrors
/// ConvDgradAotGeometry.hpp's planScore shape: every direct family outranks implicit GEMM
/// (whose N tile -- Y*X*cpg -- is mostly idle for small filters/channel counts), the
/// folded families scored as their compute pass (the fold is bookkeeping, not a separate
/// candidate), and implicit GEMM by how well its grid fills a 256-CU device. A stated
/// policy, not a measured one: no sweep backs "direct before implicit", and the rocKE
/// dispatcher has no fallback order of its own to cross-check (it treats wgrad as a sorted
/// set). FallbackScoreRanksDirectAboveImplicit pins it on the golden problems.
inline double planScore(const AotInstance& instance, const Plan& plan)
{
    constexpr double CU_COUNT = 256.0;
    if(plan.steps.empty())
    {
        return 0.0;
    }
    const auto& compute = plan.steps.front();
    const auto blocks = static_cast<double>(compute.grid[0]) * static_cast<double>(compute.grid[1])
                        * static_cast<double>(compute.grid[2]);
    const auto fill = blocks >= CU_COUNT ? 1.0 : blocks / CU_COUNT;
    if(instance.direct)
    {
        return 3.0 + 0.49 * fill;
    }
    return fill;
}

/// directWgradKernargs' 14 names, in the same order (conv_direct_args_signature's trailing
/// i32 block, direction="wgrad").
constexpr std::array<std::string_view, 14> DIRECT_WGRAD_KERNARG_NAMES{"p_N",
                                                                      "p_Hi",
                                                                      "p_Wi",
                                                                      "p_Ho",
                                                                      "p_Wo",
                                                                      "p_groups",
                                                                      "p_total_c",
                                                                      "p_total_k",
                                                                      "p_dY_stride_n",
                                                                      "p_dY_stride_ho",
                                                                      "p_dY_stride_wo",
                                                                      "p_X_stride_n",
                                                                      "p_X_stride_hi",
                                                                      "p_X_stride_wi"};

/// DW_WGRAD_FOLD_ARGS: the fold helper's own two trailing i32 kernargs.
constexpr std::array<std::string_view, 2> FOLD_KERNARG_NAMES{"parts", "channels"};

/// WgradReduceSpec's own 5 trailing i32 kernargs after (ws_ptr*, dw_ptr*) --
/// wgrad_reduce_signature.
constexpr std::array<std::string_view, 5> REDUCE_KERNARG_NAMES{
    "wg_M", "wg_N", "ws_bytes", "dw_bytes", "groups"};

/// implicitGemmKernargs' 40 names, in the same order, plus ks/ks_count (and, for a
/// two-stage step, ws_bytes before them -- IMPLICIT_TWO_STAGE's ABI).
constexpr std::array<std::string_view, 34> IMPLICIT_GEMM_KERNARG_NAMES{"p_N",
                                                                       "p_Hi",
                                                                       "p_Wi",
                                                                       "p_C",
                                                                       "p_K",
                                                                       "p_Y",
                                                                       "p_X",
                                                                       "p_sH",
                                                                       "p_sW",
                                                                       "p_pH",
                                                                       "p_pW",
                                                                       "p_dH",
                                                                       "p_dW",
                                                                       "p_groups",
                                                                       "p_Ho",
                                                                       "p_Wo",
                                                                       "p_cpg",
                                                                       "p_kpg",
                                                                       "p_wg_M",
                                                                       "p_wg_N",
                                                                       "p_wg_K",
                                                                       "p_dY_stride_n",
                                                                       "p_dY_stride_ho",
                                                                       "p_dY_stride_wo",
                                                                       "p_X_stride_n",
                                                                       "p_X_stride_hi",
                                                                       "p_X_stride_wi",
                                                                       "p_dW_stride_k",
                                                                       "p_dW_stride_y",
                                                                       "p_dW_stride_x",
                                                                       "p_magic_k_Ho_mult",
                                                                       "p_magic_k_Ho_shift",
                                                                       "p_magic_k_Wo_mult",
                                                                       "p_magic_k_Wo_shift"};
// conv_abi.py's _wgrad_arg_names(): _magic("k_", [Ho, Wo]) precedes _magic("n_", [X, cpg]),
// which precedes _grid() (p_num_pid_m/n) -- this tail is that magic_n pair plus the grid
// pair, in that real order (an earlier draft had p_num_pid_m/n before magic_n instead,
// a kernarg-order bug a real kpack load caught: see IntegrationGpuGfx950ConvWgrad.cpp).
constexpr std::array<std::string_view, 6> IMPLICIT_GEMM_KERNARG_NAMES_TAIL{"p_magic_n_X_mult",
                                                                           "p_magic_n_X_shift",
                                                                           "p_magic_n_cpg_mult",
                                                                           "p_magic_n_cpg_shift",
                                                                           "p_num_pid_m",
                                                                           "p_num_pid_n"};

/// One kernel argument of a step's ABI: its recorded name, and whether it is a device
/// pointer (else a by-value i32).
struct StepArgument
{
    std::string_view name;
    bool pointer;
};

/// The kernel arguments a step of @p abi launches with, in kernarg order: the native pack's
/// stepSignature, and gfx950_conv_wgrad_aot_step_signature (convolution_backward_filter.py)
/// on the Python side; the golden vectors' STEP_SIGNATURES pin the two equal.
inline std::vector<StepArgument> stepArguments(Abi abi)
{
    std::vector<StepArgument> arguments;
    const auto leading = [&](std::array<std::string_view, 6> names) {
        for(size_t i = 0; i < names.size(); ++i)
        {
            arguments.push_back({names[i], i < 3});
        }
    };
    const auto values = [&](const auto& names) {
        for(const auto name : names)
        {
            arguments.push_back({name, false});
        }
    };
    switch(abi)
    {
    case Abi::IMPLICIT:
    case Abi::IMPLICIT_TWO_STAGE:
        leading({"dY", "X", "dW", "dY_bytes", "X_bytes", "dW_bytes"});
        values(IMPLICIT_GEMM_KERNARG_NAMES);
        values(IMPLICIT_GEMM_KERNARG_NAMES_TAIL);
        if(abi == Abi::IMPLICIT_TWO_STAGE)
        {
            arguments.push_back({"ws_ptr", true});
            arguments.push_back({"ws_bytes", false});
        }
        arguments.push_back({"ks", false});
        arguments.push_back({"ks_count", false});
        break;
    case Abi::DIRECT_WGRAD:
        leading({"A", "B", "D", "A_bytes", "B_bytes", "D_bytes"});
        values(DIRECT_WGRAD_KERNARG_NAMES);
        break;
    case Abi::FOLD:
        // build_dw_wgrad_fold (conv_direct_dw_wgrad.py): A, D, A_bytes, D_bytes, then
        // FOLD_KERNARG_NAMES -- no B slot at all, unlike the main direct kernels.
        arguments = {{"A", true}, {"D", true}, {"A_bytes", false}, {"D_bytes", false}};
        values(FOLD_KERNARG_NAMES);
        break;
    case Abi::SLAB_FOLD:
        // build_wgrad_slab_fold (conv_direct_wgrad_tiled.py): FOLD's slots, n_elems last.
        arguments = {{"A", true},
                     {"D", true},
                     {"A_bytes", false},
                     {"D_bytes", false},
                     {"parts", false},
                     {"n_elems", false}};
        break;
    case Abi::WGRAD_REDUCE:
    default:
        arguments = {{"ws_ptr", true}, {"dw_ptr", true}};
        values(REDUCE_KERNARG_NAMES);
        break;
    }
    return arguments;
}

// ---- KMD parsing (parseAotInstance) -----------------------------------------------------

/// "implicit_gemm" / "direct" (direct_variant names its own family further) / "helper".
inline std::optional<KernelFamily> parseKernelFamily(int64_t value)
{
    switch(value)
    {
    case 0:
        return KernelFamily::IMPLICIT_GEMM;
    case 1:
        return KernelFamily::DIRECT;
    case 2:
        return KernelFamily::WGRAD_HELPER;
    default:
        return std::nullopt;
    }
}

/// AOT_WGRAD_DIRECT_ALGORITHMS' keys, plus "none" (an implicit-GEMM instance's placeholder).
inline std::optional<DirectVariant> parseDirectVariant(std::string_view name)
{
    if(name == "none")
    {
        return DirectVariant::NONE;
    }
    if(name == "direct_wgrad")
    {
        return DirectVariant::DIRECT_WGRAD;
    }
    if(name == "direct_wgrad_tiled")
    {
        return DirectVariant::DIRECT_WGRAD_TILED;
    }
    if(name == "direct_wgrad_dw")
    {
        return DirectVariant::DIRECT_WGRAD_DW;
    }
    if(name == "direct_wgrad_dw_cols")
    {
        return DirectVariant::DIRECT_WGRAD_DW_COLS;
    }
    if(name == "direct_wgrad_dw_mfma")
    {
        return DirectVariant::DIRECT_WGRAD_DW_MFMA;
    }
    if(name == "direct_wgrad_gather")
    {
        return DirectVariant::DIRECT_WGRAD_GATHER;
    }
    if(name == "direct_wgrad_grouped_mfma")
    {
        return DirectVariant::DIRECT_WGRAD_GROUPED_MFMA;
    }
    if(name == "direct_wgrad_fold")
    {
        return DirectVariant::HELPER_FOLD;
    }
    if(name == "direct_wgrad_reduce")
    {
        return DirectVariant::HELPER_REDUCE;
    }
    if(name == "direct_wgrad_wmma")
    {
        return DirectVariant::DIRECT_WGRAD_WMMA;
    }
    if(name == "direct_wgrad_grouped_wmma")
    {
        return DirectVariant::DIRECT_WGRAD_GROUPED_WMMA;
    }
    if(name == "direct_wgrad_small_c")
    {
        return DirectVariant::DIRECT_WGRAD_SMALL_C;
    }
    if(name == "direct_wgrad_small_k")
    {
        return DirectVariant::DIRECT_WGRAD_SMALL_K;
    }
    if(name == "direct_depthwise_wgrad")
    {
        return DirectVariant::DIRECT_DEPTHWISE_WGRAD;
    }
    if(name == "direct_depthwise_wgrad_wmma")
    {
        return DirectVariant::DIRECT_DEPTHWISE_WGRAD_WMMA;
    }
    return std::nullopt;
}

/// Whether @p target's engine packages the direct family @p variant (the adapter's
/// TARGETS[arch].direct_variants; gfx950's plain direct_wgrad is listed there but refused).
inline bool targetHasDirectVariant(const Target& target, DirectVariant variant)
{
    if(target.arch == GFX950.arch)
    {
        switch(variant)
        {
        case DirectVariant::DIRECT_WGRAD:
        case DirectVariant::DIRECT_WGRAD_TILED:
        case DirectVariant::DIRECT_WGRAD_DW:
        case DirectVariant::DIRECT_WGRAD_DW_COLS:
        case DirectVariant::DIRECT_WGRAD_DW_MFMA:
        case DirectVariant::DIRECT_WGRAD_GATHER:
        case DirectVariant::DIRECT_WGRAD_GROUPED_MFMA:
            return true;
        default:
            return false;
        }
    }
    switch(variant)
    {
    case DirectVariant::DIRECT_WGRAD:
    case DirectVariant::DIRECT_WGRAD_DW_COLS:
    case DirectVariant::DIRECT_WGRAD_WMMA:
    case DirectVariant::DIRECT_WGRAD_GROUPED_WMMA:
    case DirectVariant::DIRECT_WGRAD_SMALL_C:
    case DirectVariant::DIRECT_WGRAD_SMALL_K:
    case DirectVariant::DIRECT_DEPTHWISE_WGRAD:
    case DirectVariant::DIRECT_DEPTHWISE_WGRAD_WMMA:
        return true;
    default:
        return false;
    }
}

inline bool isHelperVariant(DirectVariant variant)
{
    return variant == DirectVariant::HELPER_FOLD || variant == DirectVariant::HELPER_REDUCE;
}

/// The implicit-GEMM fields a direct or helper instance leaves at their placeholders
/// (builders.common.convolution_backward_filter._DIRECT_PLACEHOLDERS, its integer half).
inline constexpr std::array<std::pair<std::string_view, int64_t>, 22> DIRECT_INT_PLACEHOLDERS{{
    {"tile_m", 0},        {"tile_n", 0},        {"tile_k", 0},        {"warp_m", 0},
    {"warp_n", 0},        {"warp_tile_m", 0},   {"warp_tile_n", 0},   {"warp_tile_k", 0},
    {"vector_size_a", 0}, {"vector_size_b", 0}, {"vector_size_c", 0}, {"lds_k_outer", 0},
    {"group_merge", 1},   {"ws_replicas", 0},   {"prefetch_addr", 0}, {"prefetch_global_regs", 0},
    {"async_dma", 0},     {"unroll_k", 0},      {"lds_k_pad", 0},     {"split_k", 1},
    {"two_stage", 0},     {"grouped", 0},
}};

/// _DIRECT_PLACEHOLDERS' string half.
inline constexpr std::array<std::pair<std::string_view, std::string_view>, 3>
    DIRECT_STRING_PLACEHOLDERS{{
        {"pipeline", "direct"},
        {"epilogue", "direct"},
        {"lds_layout", "default"},
    }};

/// _DIRECT_CAPABILITY_FIELDS: a helper instance records every one as 0.
inline constexpr std::array<std::string_view, 10> DIRECT_CAPABILITY_FIELDS{"filter_h",
                                                                           "filter_w",
                                                                           "stride_h",
                                                                           "stride_w",
                                                                           "pad_h",
                                                                           "pad_w",
                                                                           "dilation_h",
                                                                           "dilation_w",
                                                                           "cpg",
                                                                           "kpg"};

/// _KNOB_DEFAULTS: every direct and helper knob field, each defaulting to 0. An implicit-GEMM
/// instance leaves all of them at 0 (_family_defaults), a direct or helper one every knob its
/// variant does not read (directVariantReadsKnob).
inline constexpr std::array<std::string_view, 33> DIRECT_KNOB_FIELDS{
    "ho_per_block", "mfma_k",     "waves_c",           "waves_k",       "waves_q",
    "prefetch",     "row_unroll", "rows_per_seg",      "target_blocks", "unfold_n",
    "wave_c16",     "wave_k16",   "pingpong",          "pp_tight",      "q_groups",
    "row_tail",     "gpack",      "one_split",         "dw16",          "lanes_c",
    "lanes_w",      "lane_ch",    "xcd_pair",          "channels",      "strip",
    "threads",      "q_tiles",    "rows_per_chunk",    "swz",           "gather_grouped",
    "wave_q4",      "taps",       "reduce_ws_replicas"};

/// The knob fields gfx1250's KMD holds after DIRECT_KNOB_FIELDS (the adapter's
/// _GFX1250_KNOB_DEFAULTS past gfx950's), each defaulting to 0.
inline constexpr std::array<std::string_view, 30> GFX1250_DIRECT_KNOB_FIELDS{"image_per_block",
                                                                             "lds_epilogue",
                                                                             "row_blocks",
                                                                             "rows_per_sync",
                                                                             "tdm_stages",
                                                                             "wave_tiles_c",
                                                                             "wave_tiles_k",
                                                                             "direct_ws_replicas",
                                                                             "lds_row_pad",
                                                                             "rows",
                                                                             "sched",
                                                                             "stages",
                                                                             "tdm",
                                                                             "tiles_c",
                                                                             "tiles_k",
                                                                             "xcd",
                                                                             "q_steps",
                                                                             "sub_steps",
                                                                             "uniform_wave",
                                                                             "vec_x",
                                                                             "carry",
                                                                             "chan_per_lane",
                                                                             "r_split",
                                                                             "rows_per_wave",
                                                                             "waves",
                                                                             "wo_chunk",
                                                                             "tile_q",
                                                                             "fold_cols",
                                                                             "fold_slices",
                                                                             "fold_unroll"};

/// Whether @p variant of @p target's engine reads the knob @p field (the spec class's
/// DIRECT_KNOBS[variant]: AOT_WGRAD_DIRECT_KNOBS on gfx950, GFX1250_WGRAD_DIRECT_KNOBS on
/// gfx1250).
inline bool directVariantReadsKnob(DirectVariant variant,
                                   std::string_view field,
                                   const Target& target = GFX950)
{
    const auto in = [field](std::initializer_list<std::string_view> names) {
        return std::find(names.begin(), names.end(), field) != names.end();
    };
    if(target.arch == GFX1250.arch)
    {
        switch(variant)
        {
        case DirectVariant::DIRECT_WGRAD:
            return in({"image_per_block",
                       "lds_epilogue",
                       "mfma_k",
                       "row_blocks",
                       "rows_per_sync",
                       "tdm_stages",
                       "wave_tiles_c",
                       "wave_tiles_k",
                       "waves_c",
                       "waves_k",
                       "direct_ws_replicas"});
        case DirectVariant::DIRECT_WGRAD_DW_COLS:
            return in({"channels", "strip", "target_blocks", "threads"});
        case DirectVariant::DIRECT_WGRAD_WMMA:
            return in({"lds_row_pad",
                       "prefetch",
                       "rows",
                       "sched",
                       "stages",
                       "target_blocks",
                       "tdm",
                       "tiles_c",
                       "tiles_k",
                       "waves_c",
                       "waves_k",
                       "xcd"});
        case DirectVariant::DIRECT_WGRAD_GROUPED_WMMA:
            return in({"q_steps", "rows_per_chunk", "stages", "target_blocks", "waves_c"});
        case DirectVariant::DIRECT_WGRAD_SMALL_C:
        case DirectVariant::DIRECT_WGRAD_SMALL_K:
            return in({"row_blocks",
                       "sub_steps",
                       "uniform_wave",
                       "vec_x",
                       "wave_tiles_c",
                       "wave_tiles_k",
                       "waves_c",
                       "waves_k",
                       "direct_ws_replicas"});
        case DirectVariant::DIRECT_DEPTHWISE_WGRAD:
            return in({"carry",
                       "chan_per_lane",
                       "prefetch",
                       "r_split",
                       "rows_per_wave",
                       "waves",
                       "wo_chunk",
                       "direct_ws_replicas"});
        case DirectVariant::DIRECT_DEPTHWISE_WGRAD_WMMA:
            return in(
                {"prefetch", "rows", "target_blocks", "tile_q", "waves", "direct_ws_replicas"});
        case DirectVariant::HELPER_FOLD:
            return in({"taps", "fold_cols", "fold_slices", "fold_unroll"});
        case DirectVariant::HELPER_REDUCE:
            return in({"reduce_ws_replicas"});
        default:
            return false;
        }
    }
    switch(variant)
    {
    case DirectVariant::DIRECT_WGRAD:
        return in({"ho_per_block", "mfma_k", "waves_c", "waves_k", "waves_q"});
    case DirectVariant::DIRECT_WGRAD_TILED:
        return in({"prefetch",
                   "row_unroll",
                   "rows_per_seg",
                   "target_blocks",
                   "unfold_n",
                   "wave_c16",
                   "wave_k16",
                   "waves_c",
                   "waves_k",
                   "pingpong",
                   "pp_tight",
                   "q_groups",
                   "row_tail",
                   "gpack",
                   "one_split",
                   "dw16"});
    case DirectVariant::DIRECT_WGRAD_DW:
        return in({"lanes_c",
                   "lanes_w",
                   "prefetch",
                   "rows_per_seg",
                   "target_blocks",
                   "lane_ch",
                   "xcd_pair"});
    case DirectVariant::DIRECT_WGRAD_DW_COLS:
        return in({"channels", "strip", "target_blocks", "threads"});
    case DirectVariant::DIRECT_WGRAD_DW_MFMA:
        return in({"prefetch",
                   "q_tiles",
                   "rows_per_chunk",
                   "target_blocks",
                   "unfold_n",
                   "swz",
                   "xcd_pair"});
    case DirectVariant::DIRECT_WGRAD_GATHER:
        return in(
            {"prefetch", "rows_per_seg", "target_blocks", "wave_k16", "waves_k", "gather_grouped"});
    case DirectVariant::DIRECT_WGRAD_GROUPED_MFMA:
        return in({"prefetch", "rows_per_chunk", "target_blocks", "wave_q4", "waves_q"});
    case DirectVariant::HELPER_FOLD:
        return in({"taps"});
    case DirectVariant::HELPER_REDUCE:
        return in({"reduce_ws_replicas"});
    default:
        return false;
    }
}

/// Whether @p field holds a label-carried pack's catalog ordinal on @p variant
/// (convolution_wgrad_label.py: "threads", which no tiled / gather / grouped-MFMA variant and
/// no helper reads; the adapter checks such an entry with threads=0). The ordinal keeps the
/// entry's metadata tuple apart from its base's; it changes no launch.
inline bool holdsLabelOrdinal(DirectVariant variant, std::string_view field)
{
    return field == "threads"
           && (variant == DirectVariant::DIRECT_WGRAD_TILED
               || variant == DirectVariant::DIRECT_WGRAD_GATHER
               || variant == DirectVariant::DIRECT_WGRAD_GROUPED_MFMA
               || variant == DirectVariant::HELPER_FOLD || variant == DirectVariant::HELPER_REDUCE);
}

/// Whether every knob field of @p target's KMD that @p variant does not read is at its
/// default, 0 (_direct_error / _family_defaults): a KDP that states a stray knob describes a
/// kernel the adapter refuses. gfx950's KMD has no gfx1250 knob field (an absent field reads
/// as nullopt, not 0, so it is checked only on gfx1250).
/// A label-carried pack's ordinal (holdsLabelOrdinal) is not a stray knob.
template <typename Metadata>
bool unusedKnobsAtDefault(const Metadata& metadata,
                          DirectVariant variant,
                          const Target& target = GFX950)
{
    const auto atDefault = [&](auto field) {
        return directVariantReadsKnob(variant, field, target) || holdsLabelOrdinal(variant, field)
               || metadata.intField(field) == std::optional<int64_t>(0);
    };
    if(!std::all_of(DIRECT_KNOB_FIELDS.begin(), DIRECT_KNOB_FIELDS.end(), atDefault))
    {
        return false;
    }
    return target.arch != GFX1250.arch
           || std::all_of(
               GFX1250_DIRECT_KNOB_FIELDS.begin(), GFX1250_DIRECT_KNOB_FIELDS.end(), atDefault);
}

/// The instance a kernel's metadata describes, when it is a complete instance of one
/// family with a reviewed launch contract (mirrors
/// builders.common.convolution_backward_filter.supports_conv_wgrad_aot's field-level
/// checks, not its rocKE-side spec validators -- those ran once, at catalog-build time).
/// @p metadata answers intField(name) -> std::optional<int64_t> and stringField(name) ->
/// const std::string*. A missing or malformed field refuses the kernel: every integer the
/// parser reads must fit signed 32 bits, every flag must be 0 or 1, a direct or helper
/// instance must leave each implicit-GEMM field at its placeholder, and a helper must record
/// every capability field as 0, as the adapter requires; every knob field a variant does not
/// read (all of them on an implicit-GEMM instance, with its capability fields) must sit at its
/// default, 0 (_family_defaults, _direct_error). On gfx950 a single-stage split-K instance
/// must name the cshuffle epilogue and async_dma must be 0: NOT YET IMPLEMENTED -- the gfx950
/// plan does not model the asynchronous global -> LDS path, so it fails closed rather than
/// serve one, and the adapter refuses it as well. On gfx1250 async_dma may be 1, with the
/// chunk widths its identity records. @p target is the engine whose pack the kernel came from: its wave
/// size, its direct families and its knob fields (supports_conv_wgrad_aot of its spec class).
template <typename Metadata>
std::optional<AotInstance> parseAotInstance(const Metadata& metadata, const Target& target = GFX950)
{
    const auto* dtype = metadata.stringField("dtype");
    if(dtype == nullptr || (*dtype != "fp16" && *dtype != "bf16"))
    {
        return std::nullopt;
    }
    if(!metadata.stringField("layout") || *metadata.stringField("layout") != "NHWC"
       || metadata.intField("wave_size") != std::optional<int64_t>(target.waveSize))
    {
        return std::nullopt;
    }
    const auto familyValue = metadata.intField("kernel_family");
    const auto family = familyValue ? parseKernelFamily(*familyValue) : std::nullopt;
    const auto* variantName = metadata.stringField("direct_variant");
    const auto variant = variantName == nullptr ? std::nullopt : parseDirectVariant(*variantName);
    if(!family || !variant)
    {
        return std::nullopt;
    }

    AotInstance out{};
    out.family = *family;
    out.dtype = *dtype;
    out.target = target;
    out.waveSize = target.waveSize;
    const bool gfx950 = target.arch == GFX950.arch;

    if(*family == KernelFamily::IMPLICIT_GEMM)
    {
        if(*variant != DirectVariant::NONE)
        {
            return std::nullopt;
        }
        ImplicitInstance instance{};
        const auto tileM = metadata.intField("tile_m");
        const auto tileN = metadata.intField("tile_n");
        const auto tileK = metadata.intField("tile_k");
        const auto warpM = metadata.intField("warp_m");
        const auto warpN = metadata.intField("warp_n");
        const auto groupMerge = metadata.intField("group_merge");
        const auto wsReplicas = metadata.intField("ws_replicas");
        const auto splitK = metadata.intField("split_k");
        const auto twoStage = metadata.intField("two_stage");
        const auto vectorSizeA = metadata.intField("vector_size_a");
        const auto vectorSizeB = metadata.intField("vector_size_b");
        const auto vectorSizeC = metadata.intField("vector_size_c");
        const auto grouped = metadata.intField("grouped");
        // Every integer the adapter bounds at INT32_MAX, and the 0/1 flags it checks.
        for(const auto* field : {"tile_m",
                                 "tile_n",
                                 "tile_k",
                                 "warp_m",
                                 "warp_n",
                                 "warp_tile_m",
                                 "warp_tile_n",
                                 "warp_tile_k",
                                 "group_merge",
                                 "ws_replicas",
                                 "split_k",
                                 "lds_k_pad",
                                 "vector_size_a",
                                 "vector_size_b",
                                 "vector_size_c"})
        {
            const auto value = metadata.intField(field);
            if(!value || *value > I32_MAX)
            {
                return std::nullopt;
            }
        }
        // supports_gfx950_conv_wgrad_aot: lds_k_pad is in [0, INT32_MAX] (read for that
        // domain only: the plan never uses it).
        if(*metadata.intField("lds_k_pad") < 0)
        {
            return std::nullopt;
        }
        for(const auto* field : {"warp_tile_m", "warp_tile_n", "warp_tile_k"})
        {
            if(*metadata.intField(field) <= 0)
            {
                return std::nullopt;
            }
        }
        for(const auto* field :
            {"lds_k_outer", "prefetch_addr", "prefetch_global_regs", "unroll_k"})
        {
            const auto value = metadata.intField(field);
            if(!value || (*value != 0 && *value != 1))
            {
                return std::nullopt;
            }
        }
        // async_dma: gfx1250 only (target.arch), with the chunk widths its identity records;
        // NOT YET IMPLEMENTED on gfx950, whose plan does not model the async loader.
        const auto asyncDma = metadata.intField("async_dma");
        if(!asyncDma || (*asyncDma != 0 && *asyncDma != 1) || (gfx950 && *asyncDma != 0))
        {
            return std::nullopt;
        }
        if(!gfx950)
        {
            const auto chunkA = metadata.intField("async_chunk_a");
            const auto chunkB = metadata.intField("async_chunk_b");
            if(!chunkA || !chunkB || *chunkA < 0 || *chunkA > I32_MAX || *chunkB < 0
               || *chunkB > I32_MAX || (*chunkA > 0) != (*asyncDma == 1)
               || (*chunkB > 0) != (*asyncDma == 1))
            {
                return std::nullopt; // a chunk width exactly when async_dma is set
            }
            instance.asyncDma = *asyncDma == 1;
            instance.asyncChunkA = *chunkA;
            instance.asyncChunkB = *chunkB;
        }
        // _family_defaults: an implicit-GEMM instance records no direct capability and no
        // direct or helper knob (NONE reads none, so every knob must be 0).
        for(const auto field : DIRECT_CAPABILITY_FIELDS)
        {
            if(metadata.intField(field) != std::optional<int64_t>(0))
            {
                return std::nullopt;
            }
        }
        if(!unusedKnobsAtDefault(metadata, DirectVariant::NONE, target))
        {
            return std::nullopt;
        }
        const auto* epilogue = metadata.stringField("epilogue");
        if(epilogue == nullptr)
        {
            return std::nullopt;
        }
        if(!tileM || *tileM <= 0 || !tileN || *tileN <= 0 || !tileK || *tileK <= 0 || !warpM
           || *warpM <= 0 || !warpN || *warpN <= 0 || !groupMerge || *groupMerge < 1 || !wsReplicas
           || *wsReplicas < 0 || !splitK || *splitK == 0 || *splitK < -1 || !twoStage
           || (*twoStage != 0 && *twoStage != 1 && *twoStage != 2) || !vectorSizeA
           || *vectorSizeA < 0 || !vectorSizeB || *vectorSizeB < 0 || !vectorSizeC
           || *vectorSizeC < 0 || !grouped || (*grouped != 0 && *grouped != 1))
        {
            return std::nullopt;
        }
        instance.tileM = *tileM;
        instance.tileN = *tileN;
        instance.tileK = *tileK;
        instance.warpM = *warpM;
        instance.warpN = *warpN;
        instance.waveSize = target.waveSize;
        instance.cshuffle = *epilogue == "cshuffle";
        instance.groupMerge = *groupMerge;
        instance.wsReplicas = *wsReplicas;
        instance.splitK = *splitK;
        instance.twoStage = *twoStage != 0;
        instance.wsStore = *twoStage == 2;
        instance.vectorSizeA = *vectorSizeA;
        instance.vectorSizeB = *vectorSizeB;
        instance.vectorSizeC = *vectorSizeC;
        instance.grouped = *grouped == 1;
        // A block holds at most MAX_BLOCK_THREADS threads (is_valid_wgrad_spec): refused here
        // so the plan's int64 products below never see two knobs near INT32_MAX.
        if(const auto threads = wideProduct({instance.warpM, instance.warpN, target.waveSize});
           !threads || *threads > MAX_BLOCK_THREADS)
        {
            return std::nullopt;
        }
        // supports_gfx950_conv_wgrad_aot: split_k is -1 (auto), 1 or > 1; 0 and anything
        // below -1 are refused above.
        if(instance.twoStage && instance.splitK == 1)
        {
            return std::nullopt; // "two_stage=1 requires split_k != 1"
        }
        if(gfx950 && !instance.twoStage && instance.splitK > 1 && instance.vectorSizeC == 0)
        {
            // supports_gfx950_conv_wgrad_aot: a single-stage split-K instance must state
            // vector_size_c (rocKE would re-derive it; implicitAdmits has no such fallback,
            // so the instance would be a dead candidate for every problem). The wave32 WMMA
            // epilogues never read it here (implicitAdmits checks the even row only).
            return std::nullopt;
        }
        if(!instance.twoStage && instance.splitK == -1)
        {
            // supports_gfx950_conv_wgrad_aot: a single-stage binary bakes a plain store or the
            // packed-atomic epilogue; auto would launch the atomic at degree 1 unzeroed.
            return std::nullopt;
        }
        // wgrad_group_merge_available: group_merge is 1 or one of _GROUP_MERGE_DEGREES
        // (2, 4, ..., 64), and a merged tile cannot use the packed-atomic split-K epilogue
        // (it cannot drop an off-diagonal group pair, so it would add into a live dW
        // element): a merged single-stage instance must not split.
        const bool mergeDegree = instance.groupMerge == 1
                                 || (instance.groupMerge >= 2 && instance.groupMerge <= 64
                                     && (instance.groupMerge & (instance.groupMerge - 1)) == 0);
        if(!mergeDegree || (instance.groupMerge > 1 && !instance.twoStage && instance.splitK > 1))
        {
            return std::nullopt;
        }
        if(gfx950 && usesPacked16BitAtomic(instance) && *epilogue != "cshuffle")
        {
            // supports_gfx950_conv_wgrad_aot: the packed 16-bit atomic is emitted by the
            // MFMA cshuffle epilogue only (rocKE resolves such an instance to degree 1); the
            // WMMA default epilogue forms its pairs itself.
            return std::nullopt;
        }
        // atomic_16bit_split_k is matcher-only (the opt-out's knob): a KDP that misstates it
        // would let a packed-atomic instance past a pin of 0, so it must agree with the
        // fields that decide it.
        const auto atomic16Bit = metadata.intField("atomic_16bit_split_k");
        if(!atomic16Bit || *atomic16Bit != (usesPacked16BitAtomic(instance) ? 1 : 0))
        {
            return std::nullopt;
        }
        out.implicit = instance;
        return out;
    }

    // Direct or helper: every implicit-GEMM-only field sits at its placeholder (_direct_error).
    for(const auto& [field, placeholder] : DIRECT_INT_PLACEHOLDERS)
    {
        if(metadata.intField(field) != std::optional<int64_t>(placeholder))
        {
            return std::nullopt;
        }
    }
    for(const auto& [field, placeholder] : DIRECT_STRING_PLACEHOLDERS)
    {
        const auto* value = metadata.stringField(field);
        if(value == nullptr || *value != placeholder)
        {
            return std::nullopt;
        }
    }
    // gfx1250's implicit-only async chunk widths sit at 0 on a direct or helper kernel.
    if(!gfx950
       && (metadata.intField("async_chunk_a") != std::optional<int64_t>(0)
           || metadata.intField("async_chunk_b") != std::optional<int64_t>(0)))
    {
        return std::nullopt;
    }
    DirectInstance instance{};
    instance.variant = *variant;
    const auto readInt = [&](std::string_view field, int64_t& slot) {
        const auto value = metadata.intField(field);
        if(!value || *value < 0 || *value > I32_MAX)
        {
            return false;
        }
        slot = *value;
        return true;
    };
    const auto readBool = [&](std::string_view field, bool& slot) {
        const auto value = metadata.intField(field);
        if(!value || (*value != 0 && *value != 1))
        {
            return false;
        }
        slot = *value == 1;
        return true;
    };
    // q_groups/lane_ch are in the adapter's own _OPTIONAL_DIRECT_KNOBS (direct_knobs():
    // a 0 is "not stated", so the field is left out of the KMD and the catalog's real
    // rocKE spec falls back to its own dataclass default -- 1 for DirectWgradTiledSpec.
    // q_groups, 8 for DwWgradLdsSpec.lane_ch -- unlike every other optional knob here,
    // which is boolean with 0 == its real off value, so no translation is needed there.
    const auto readIntOrDefault = [&](std::string_view field, int64_t& slot, int64_t fallback) {
        if(!readInt(field, slot))
        {
            return false;
        }
        if(slot == 0)
        {
            slot = fallback;
        }
        return true;
    };
    if(out.isHelper())
    {
        // kernel_family 2 names a helper only: any other variant (none, a direct family) is
        // refused, not read as the reduce helper (_direct_error's _HELPER_VARIANTS).
        if(!isHelperVariant(*variant))
        {
            return std::nullopt;
        }
        for(const auto field : DIRECT_CAPABILITY_FIELDS)
        {
            if(metadata.intField(field) != std::optional<int64_t>(0))
            {
                return std::nullopt;
            }
        }
        if(!unusedKnobsAtDefault(metadata, *variant, target))
        {
            return std::nullopt;
        }
        if(*variant == DirectVariant::HELPER_FOLD)
        {
            if(!readInt("taps", instance.taps) || instance.taps <= 0)
            {
                return std::nullopt;
            }
            // gfx1250's fold states its block shape where it leaves the default (0).
            if(!gfx950
               && (!readInt("fold_cols", instance.foldCols)
                   || !readInt("fold_slices", instance.foldSlices)
                   || !readInt("fold_unroll", instance.foldUnroll)))
            {
                return std::nullopt;
            }
        }
        else // HELPER_REDUCE
        {
            if(!readInt("reduce_ws_replicas", instance.reduceWsReplicas)
               || instance.reduceWsReplicas <= 0)
            {
                return std::nullopt;
            }
        }
        out.direct = instance;
        return out;
    }
    if(!targetHasDirectVariant(target, *variant)
       || !unusedKnobsAtDefault(metadata, *variant, target))
    {
        return std::nullopt;
    }
    if(!readInt("filter_h", instance.filterH) || !readInt("filter_w", instance.filterW)
       || !readInt("stride_h", instance.strideH) || !readInt("stride_w", instance.strideW)
       || !readInt("pad_h", instance.padH) || !readInt("pad_w", instance.padW)
       || !readInt("cpg", instance.cpg) || !readInt("kpg", instance.kpg) || instance.filterH <= 0
       || instance.filterW <= 0 || instance.strideH <= 0 || instance.strideW <= 0)
    {
        return std::nullopt;
    }
    // _direct_error refuses dilation != 1 (no direct wgrad family dilates its taps); a KDP
    // that states another dilation, or none, is refused rather than served as undilated.
    if(!readInt("dilation_h", instance.dilationH) || !readInt("dilation_w", instance.dilationW)
       || instance.dilationH != 1 || instance.dilationW != 1)
    {
        return std::nullopt;
    }
    // _direct_error's capability rules. gfx950's plain direct_wgrad is NOT YET IMPLEMENTED
    // (no cast-through-workspace plan there) and is refused here as in Python. Only rocKE's
    // PER_AXIS_PAD_VARIANTS members (direct_wgrad_tiled on gfx950,
    // direct_depthwise_wgrad_wmma on gfx1250) take a non-square filter or per-axis padding;
    // every family compiles one stride.
    const bool perAxis = isPerAxisPadVariant(*variant);
    if((gfx950 && *variant == DirectVariant::DIRECT_WGRAD)
       || (instance.filterH != instance.filterW && !perAxis) || instance.strideH != instance.strideW
       || (instance.padH != instance.padW && !perAxis))
    {
        return std::nullopt;
    }
    // cpg/kpg 0 is rocKE's "runtime channel count": the runtime-channel families (tiled on
    // gfx950; direct_wgrad and direct_wgrad_wmma on gfx1250) take both as kernargs, gather
    // bakes cpg and takes kpg at runtime, every other family bakes both.
    bool channelsOk = instance.cpg != 0 && instance.kpg != 0;
    if(*variant == DirectVariant::DIRECT_WGRAD_TILED || *variant == DirectVariant::DIRECT_WGRAD
       || *variant == DirectVariant::DIRECT_WGRAD_WMMA)
    {
        channelsOk = instance.cpg == 0 && instance.kpg == 0;
    }
    else if(*variant == DirectVariant::DIRECT_WGRAD_GATHER)
    {
        channelsOk = instance.cpg != 0 && instance.kpg == 0;
    }
    if(!channelsOk)
    {
        return std::nullopt;
    }
    bool ok = true;
    switch(*variant)
    {
    case DirectVariant::DIRECT_WGRAD_TILED:
        ok = readInt("prefetch", instance.prefetch) && readInt("row_unroll", instance.rowUnroll)
             && readInt("rows_per_seg", instance.rowsPerSeg)
             && readInt("target_blocks", instance.targetBlocks)
             && readInt("unfold_n", instance.unfoldN) && readInt("wave_c16", instance.waveC16)
             && readInt("wave_k16", instance.waveK16) && readInt("waves_c", instance.wavesC)
             && readInt("waves_k", instance.wavesK) && readBool("pingpong", instance.pingpong)
             && readBool("pp_tight", instance.ppTight)
             && readIntOrDefault("q_groups", instance.qGroups, 1)
             && readBool("row_tail", instance.rowTail) && readBool("gpack", instance.gpack)
             && readBool("one_split", instance.oneSplit)
             && readBool("dw16", instance.dw16)
             // is_valid_wgrad_tiled_spec: "dw16 stores dW whole: needs one_split".
             && (!instance.dw16 || instance.oneSplit);
        break;
    case DirectVariant::DIRECT_WGRAD_DW:
        ok = readInt("lanes_c", instance.lanesC) && readInt("lanes_w", instance.lanesW)
             && readIntOrDefault("lane_ch", instance.laneCh, 8)
             && readBool("xcd_pair", instance.xcdPair) && readInt("prefetch", instance.prefetch)
             && readInt("rows_per_seg", instance.rowsPerSeg)
             && readInt("target_blocks", instance.targetBlocks)
             // dwGeometry divides by rows_per_seg (rocKE requires >= 1; 0 is tiled-only).
             && instance.rowsPerSeg >= 1;
        break;
    case DirectVariant::DIRECT_WGRAD_DW_COLS:
        ok = readInt("channels", instance.colsChannels) && readInt("strip", instance.strip)
             && readInt("threads", instance.threadsKnob)
             && readInt("target_blocks", instance.targetBlocks);
        break;
    case DirectVariant::DIRECT_WGRAD_DW_MFMA:
        ok = readInt("prefetch", instance.prefetch) && readInt("q_tiles", instance.qTiles)
             && readInt("rows_per_chunk", instance.rowsPerChunk)
             && readInt("target_blocks", instance.targetBlocks)
             && readInt("unfold_n", instance.unfoldN) && readBool("swz", instance.swz)
             && readBool("xcd_pair", instance.xcdPair);
        break;
    case DirectVariant::DIRECT_WGRAD_GATHER:
        ok = readInt("prefetch", instance.prefetch) && readInt("rows_per_seg", instance.rowsPerSeg)
             && readInt("target_blocks", instance.targetBlocks)
             && readInt("wave_k16", instance.waveK16) && readInt("waves_k", instance.wavesK)
             && readBool("gather_grouped", instance.gatherGrouped)
             // gatherGeometry divides by rows_per_seg (rocKE requires >= 1).
             && instance.rowsPerSeg >= 1;
        break;
    case DirectVariant::DIRECT_WGRAD_GROUPED_MFMA:
        ok = readInt("prefetch", instance.prefetch)
             && readInt("rows_per_chunk", instance.rowsPerChunk)
             && readInt("target_blocks", instance.targetBlocks)
             && readInt("wave_q4", instance.waveQ4) && readInt("waves_q", instance.wavesQ);
        break;
    case DirectVariant::DIRECT_WGRAD:
        // gfx1250's image-per-block kernel (gfx950's plain one is refused above). Only the
        // image-per-block form is ported (its grid is the row blocks x images; the
        // row-streaming form's depends on the problem height), and every catalog row is one.
        ok = readBool("image_per_block", instance.imagePerBlock) && instance.imagePerBlock
             && readBool("lds_epilogue", instance.ldsEpilogue) && readInt("mfma_k", instance.mfmaK)
             && readInt("row_blocks", instance.rowBlocks)
             && readInt("rows_per_sync", instance.rowsPerSync)
             && readInt("tdm_stages", instance.tdmStages)
             && readInt("wave_tiles_c", instance.waveTilesC)
             && readInt("wave_tiles_k", instance.waveTilesK) && readInt("waves_c", instance.wavesC)
             && readInt("waves_k", instance.wavesK)
             && readInt("direct_ws_replicas", instance.directWsReplicas)
             && instance.directWsReplicas >= 1;
        break;
    case DirectVariant::DIRECT_WGRAD_SMALL_C:
    case DirectVariant::DIRECT_WGRAD_SMALL_K:
        ok = readInt("row_blocks", instance.rowBlocks) && readInt("sub_steps", instance.subSteps)
             && readBool("uniform_wave", instance.uniformWave) && readInt("vec_x", instance.vecX)
             && readInt("wave_tiles_c", instance.waveTilesC)
             && readInt("wave_tiles_k", instance.waveTilesK) && readInt("waves_c", instance.wavesC)
             && readInt("waves_k", instance.wavesK)
             && readInt("direct_ws_replicas", instance.directWsReplicas)
             && instance.directWsReplicas >= 1;
        break;
    case DirectVariant::DIRECT_DEPTHWISE_WGRAD:
        ok = readBool("carry", instance.carry) && readInt("chan_per_lane", instance.chanPerLane)
             && readInt("prefetch", instance.prefetch) && readInt("r_split", instance.rSplit)
             && readInt("rows_per_wave", instance.rowsPerWave) && readInt("waves", instance.waves)
             && readInt("wo_chunk", instance.woChunk)
             && readInt("direct_ws_replicas", instance.directWsReplicas)
             && instance.directWsReplicas >= 1;
        break;
    case DirectVariant::DIRECT_DEPTHWISE_WGRAD_WMMA:
        ok = readInt("prefetch", instance.prefetch) && readInt("rows", instance.rows)
             && readInt("target_blocks", instance.targetBlocks) && readInt("tile_q", instance.tileQ)
             && readInt("waves", instance.waves)
             && readInt("direct_ws_replicas", instance.directWsReplicas)
             && instance.directWsReplicas >= 1;
        break;
    case DirectVariant::DIRECT_WGRAD_WMMA:
        ok = readInt("lds_row_pad", instance.ldsRowPad) && readInt("prefetch", instance.prefetch)
             && readInt("rows", instance.rows) && readBool("sched", instance.sched)
             && readInt("stages", instance.stages)
             && readInt("target_blocks", instance.targetBlocks) && readBool("tdm", instance.tdm)
             && readInt("tiles_c", instance.tilesC) && readInt("tiles_k", instance.tilesK)
             && readInt("waves_c", instance.wavesC) && readInt("waves_k", instance.wavesK)
             && readInt("xcd", instance.xcd);
        break;
    case DirectVariant::DIRECT_WGRAD_GROUPED_WMMA:
        ok = readInt("q_steps", instance.qSteps) && readInt("rows_per_chunk", instance.rowsPerChunk)
             && readInt("stages", instance.stages)
             && readInt("target_blocks", instance.targetBlocks)
             && readInt("waves_c", instance.wavesC);
        break;
    default:
        ok = false;
    }
    if(!ok)
    {
        return std::nullopt;
    }
    // The block sizes the plan multiplies out (tiledGeometry: waves_k * waves_c * q_groups
    // waves, dwGeometry: lanes_c * lanes_w threads): a block holds at most MAX_BLOCK_THREADS
    // threads, so a knob pair near INT32_MAX is refused here instead of overflowing the
    // plan's int64 arithmetic.
    const auto threadsOf = [](std::initializer_list<int64_t> factors) {
        const auto threads = wideProduct(factors);
        return threads && *threads <= MAX_BLOCK_THREADS;
    };
    const auto wave = target.waveSize;
    if((*variant == DirectVariant::DIRECT_WGRAD_TILED
        && !threadsOf({instance.wavesK, instance.wavesC, instance.qGroups, wave}))
       || (*variant == DirectVariant::DIRECT_WGRAD_DW
           && !threadsOf({instance.lanesC, instance.lanesW})))
    {
        return std::nullopt;
    }
    // gfx1250's blocks: the same refusal of knob products past a block's thread cap.
    switch(*variant)
    {
    case DirectVariant::DIRECT_WGRAD:
    case DirectVariant::DIRECT_WGRAD_SMALL_C:
    case DirectVariant::DIRECT_WGRAD_SMALL_K:
    case DirectVariant::DIRECT_WGRAD_WMMA:
        if(!threadsOf({instance.wavesK, instance.wavesC, wave}))
        {
            return std::nullopt;
        }
        break;
    case DirectVariant::DIRECT_WGRAD_GROUPED_WMMA:
        if(!threadsOf({instance.wavesC, wave}))
        {
            return std::nullopt;
        }
        break;
    case DirectVariant::DIRECT_DEPTHWISE_WGRAD:
    case DirectVariant::DIRECT_DEPTHWISE_WGRAD_WMMA:
        if(!threadsOf({instance.waves, wave}))
        {
            return std::nullopt;
        }
        break;
    default:
        break;
    }
    out.direct = instance;
    return out;
}

/// The instance_id prefixes of label-carried entries (convolution_wgrad_label.py).
constexpr std::string_view LABEL_PREFIX = "wgrad-direct_wgrad_";
constexpr std::string_view SLAB_FOLD_PREFIX = "wgrad_helper-direct_wgrad_slab_fold-";
/// The int field a label-carried main instance holds its catalog ordinal (>= 1) in.
constexpr std::string_view LABEL_ORDINAL_FIELD = "threads";

/// Whether @p label states the flag knob @p knob as true ("-<knob>=true-").
inline bool labelFlag(std::string_view label, std::string_view knob)
{
    const auto token = "-" + std::string(knob) + "=true-";
    return label.find(token) != std::string_view::npos;
}

/// The value of the integer knob @p knob in @p label ("-<knob>=<digits>-"); 0 if absent,
/// -1 if malformed.
inline int64_t labelInt(std::string_view label, std::string_view knob)
{
    const auto token = "-" + std::string(knob) + "=";
    const auto at = label.find(token);
    if(at == std::string_view::npos)
    {
        return 0;
    }
    int64_t v = 0;
    auto i = at + token.size();
    if(i >= label.size() || label[i] < '0' || label[i] > '9')
    {
        return -1;
    }
    for(; i < label.size() && label[i] >= '0' && label[i] <= '9'; ++i)
    {
        if(v > (int64_t{1} << 40))
        {
            return -1;
        }
        v = v * 10 + (label[i] - '0');
    }
    return (i < label.size() && label[i] == '-') ? v : -1;
}

/// Whether @p value is a label knob's flag value: "true" or "false".
inline bool isLabelFlagValue(std::string_view value)
{
    return value == "true" || value == "false";
}

/// Whether @p value is a label knob's integer value: one or more decimal digits.
inline bool isLabelIntValue(std::string_view value)
{
    return !value.empty() && std::all_of(value.begin(), value.end(), [](char ch) {
        return ch >= '0' && ch <= '9';
    });
}

/// Whether every "<knob>=<value>" token of the label @p label is a knob this engine knows for
/// @p variant, with a well-formed value: the base identity's own knobs (the variant's
/// AOT_WGRAD_DIRECT_KNOBS: a flag or an integer) or a label-carried one
/// (convolution_wgrad_label.LABEL_CARRIED: "true"/"false" for its flags, digits for
/// nhw_cap, nhw_floor, ndyw, sf_rot and sf_per). Everything else -- l64, sk, sk_rev,
/// out_nchw, nchw_dw, a knob added to rocKE later, or a value such as "slab=1" that
/// labelFlag would read as off while rocKE built the binary with it -- may change the
/// launch, so the label is refused (an allowlist fails closed).
inline bool labelKnobsKnown(std::string_view label, DirectVariant variant)
{
    static constexpr std::array<std::string_view, 11> CARRIED_FLAGS{"pp_sched",
                                                                    "pk16",
                                                                    "slab",
                                                                    "kpad",
                                                                    "cw",
                                                                    "acc2",
                                                                    "lds_acc",
                                                                    "sflush",
                                                                    "seg_tail",
                                                                    "ndy",
                                                                    "q2t"};
    static constexpr std::array<std::string_view, 5> CARRIED_INTS{
        "nhw_cap", "nhw_floor", "ndyw", "sf_rot", "sf_per"};
    static constexpr std::array<std::string_view, 16> TILED{"prefetch",
                                                            "row_unroll",
                                                            "rows_per_seg",
                                                            "target_blocks",
                                                            "unfold_n",
                                                            "wave_c16",
                                                            "wave_k16",
                                                            "waves_c",
                                                            "waves_k",
                                                            "pingpong",
                                                            "pp_tight",
                                                            "q_groups",
                                                            "row_tail",
                                                            "gpack",
                                                            "one_split",
                                                            "dw16"};
    static constexpr std::array<std::string_view, 6> GATHER{
        "prefetch", "rows_per_seg", "target_blocks", "wave_k16", "waves_k", "gather_grouped"};
    static constexpr std::array<std::string_view, 5> GROUPED_MFMA{
        "prefetch", "rows_per_chunk", "target_blocks", "wave_q4", "waves_q"};
    const auto in = [](const auto& list, std::string_view key) {
        return std::find(list.begin(), list.end(), key) != list.end();
    };
    size_t start = 0;
    while(start <= label.size())
    {
        auto end = label.find('-', start);
        if(end == std::string_view::npos)
        {
            end = label.size();
        }
        const auto token = label.substr(start, end - start);
        const auto eq = token.find('=');
        if(eq != std::string_view::npos)
        {
            const auto key = token.substr(0, eq);
            const auto value = token.substr(eq + 1);
            const bool tiled = variant == DirectVariant::DIRECT_WGRAD_TILED;
            const bool base
                = (tiled && in(TILED, key))
                  || (variant == DirectVariant::DIRECT_WGRAD_GATHER && in(GATHER, key))
                  || (variant == DirectVariant::DIRECT_WGRAD_GROUPED_MFMA && in(GROUPED_MFMA, key));
            const bool known = (base && (isLabelFlagValue(value) || isLabelIntValue(value)))
                               || (tiled && in(CARRIED_FLAGS, key) && isLabelFlagValue(value))
                               || (tiled && in(CARRIED_INTS, key) && isLabelIntValue(value));
            if(!known)
            {
                return false;
            }
        }
        start = end + 1;
    }
    return true;
}

/// The value of the knob @p knob in @p label ("-<knob>=<value>-"): "true"/"false" as 1/0,
/// digits as their value; nullopt when absent or anything else.
inline std::optional<int64_t> labelKnobValue(std::string_view label, std::string_view knob)
{
    const auto token = "-" + std::string(knob) + "=";
    const auto at = label.find(token);
    if(at == std::string_view::npos)
    {
        return std::nullopt;
    }
    const auto begin = at + token.size();
    const auto end = std::min(label.find('-', begin), label.size());
    const auto value = label.substr(begin, end - begin);
    if(value == "true" || value == "false")
    {
        return value == "true" ? 1 : 0;
    }
    const auto parsed = labelInt(label, knob);
    return parsed < 0 ? std::nullopt : std::optional<int64_t>(parsed);
}

/// Whether every base knob @p label states (the variant's AOT_WGRAD_DIRECT_KNOBS) equals the
/// field @p d was parsed from. The binary is built from the label, the launch plan from the
/// fields, so a generator that let the two drift apart would launch the binary at another
/// shape: such an entry is refused. A knob the label omits is not checked (rocKE omits a
/// knob at its default, which the field parser applies too).
inline bool labelBaseKnobsMatch(std::string_view label, const DirectInstance& d)
{
    std::vector<std::pair<std::string_view, int64_t>> fields;
    switch(d.variant)
    {
    case DirectVariant::DIRECT_WGRAD_TILED:
        fields = {{"prefetch", d.prefetch},
                  {"row_unroll", d.rowUnroll},
                  {"rows_per_seg", d.rowsPerSeg},
                  {"target_blocks", d.targetBlocks},
                  {"unfold_n", d.unfoldN},
                  {"wave_c16", d.waveC16},
                  {"wave_k16", d.waveK16},
                  {"waves_c", d.wavesC},
                  {"waves_k", d.wavesK},
                  {"pingpong", d.pingpong ? 1 : 0},
                  {"pp_tight", d.ppTight ? 1 : 0},
                  {"q_groups", d.qGroups},
                  {"row_tail", d.rowTail ? 1 : 0},
                  {"gpack", d.gpack ? 1 : 0},
                  {"one_split", d.oneSplit ? 1 : 0},
                  {"dw16", d.dw16 ? 1 : 0}};
        break;
    case DirectVariant::DIRECT_WGRAD_GATHER:
        fields = {{"prefetch", d.prefetch},
                  {"rows_per_seg", d.rowsPerSeg},
                  {"target_blocks", d.targetBlocks},
                  {"wave_k16", d.waveK16},
                  {"waves_k", d.wavesK},
                  {"gather_grouped", d.gatherGrouped ? 1 : 0}};
        break;
    case DirectVariant::DIRECT_WGRAD_GROUPED_MFMA:
        fields = {{"prefetch", d.prefetch},
                  {"rows_per_chunk", d.rowsPerChunk},
                  {"target_blocks", d.targetBlocks},
                  {"wave_q4", d.waveQ4},
                  {"waves_q", d.wavesQ}};
        break;
    default:
        return false;
    }
    return std::all_of(fields.begin(), fields.end(), [&](const auto& field) {
        const auto stated = labelKnobValue(label, field.first);
        return !stated || *stated == field.second;
    });
}

/// A label-carried entry (convolution_wgrad_label.py): @p instance (parsed from the entry's
/// fields, which hold the base identity) gains the label's launch-changing knobs; a slab fold
/// becomes HELPER_SLAB_FOLD keyed by its slices (its taps field). An entry whose instance_id
/// is no label is returned unchanged; a label-carried main entry without an ordinal >= 1, or
/// with a knob this engine cannot launch, is refused.
inline std::optional<AotInstance>
    applyLabel(AotInstance instance, std::string_view instanceId, std::optional<int64_t> ordinal)
{
    if(instanceId.rfind(SLAB_FOLD_PREFIX, 0) == 0)
    {
        if(!instance.isHelper() || !instance.direct
           || instance.direct->variant != DirectVariant::HELPER_FOLD)
        {
            return std::nullopt;
        }
        const auto slices = instance.direct->taps;
        if(slices != 2 && slices != 8)
        {
            return std::nullopt;
        }
        instance.direct->variant = DirectVariant::HELPER_SLAB_FOLD;
        instance.direct->slabSlices = slices;
        instance.direct->taps = 0;
        return instance;
    }
    if(instanceId.rfind(LABEL_PREFIX, 0) != 0)
    {
        return instance;
    }
    if(!instance.direct || instance.isHelper() || !ordinal || *ordinal < 1)
    {
        return std::nullopt;
    }
    if(!labelKnobsKnown(instanceId, instance.direct->variant))
    {
        return std::nullopt; // a knob this engine does not know: fail closed
    }
    if(!labelBaseKnobsMatch(instanceId, *instance.direct))
    {
        return std::nullopt; // the binary (label) and the plan (fields) disagree
    }
    // pk16 sums its splits in fp16 straight into dW: the 16-bit atomic opt-out
    // (atomic_16bit_split_k), rocKE's _PK16_MAX_SPLITS cap and the NCHW "round once" rule
    // do not cover it yet, so no pk16 label is launched (none ships).
    if(labelFlag(instanceId, "pk16"))
    {
        return std::nullopt;
    }
    auto& d = *instance.direct;
    d.slab = labelFlag(instanceId, "slab");
    d.kpad = labelFlag(instanceId, "kpad");
    d.cw = labelFlag(instanceId, "cw");
    d.ndy = labelFlag(instanceId, "ndy");
    d.ndyw = labelInt(instanceId, "ndyw");
    if(d.ndyw < 0 || (d.ndyw > 0 && !d.ndy))
    {
        return std::nullopt; // is_valid_wgrad_tiled_spec: ndyw needs ndy
    }
    if(d.ndy && (d.variant != DirectVariant::DIRECT_WGRAD_TILED || d.gpack || d.kpad))
    {
        return std::nullopt; // is_valid_wgrad_tiled_spec: ndy
    }
    if(d.cw && !d.slab)
    {
        return std::nullopt; // is_valid_wgrad_tiled_spec: cw needs slab
    }
    const auto sfRot = labelInt(instanceId, "sf_rot");
    const auto sfPer = labelInt(instanceId, "sf_per");
    if(sfRot < 0 || sfPer < 0 || (sfRot > 0 && !d.slab) || (sfPer > 1 && sfRot == 0))
    {
        // is_valid_wgrad_tiled_spec: sf_rot adds into the block's own slab (needs slab);
        // sf_per is a period of the sf_rot flush (needs sf_rot).
        return std::nullopt;
    }
    if(labelFlag(instanceId, "seg_tail")
       && (d.variant != DirectVariant::DIRECT_WGRAD_TILED || d.rowsPerSeg == 0 || d.rowTail))
    {
        return std::nullopt; // is_valid_wgrad_tiled_spec: seg_tail needs a fixed rows_per_seg
    }
    d.nhwCap = labelInt(instanceId, "nhw_cap");
    d.nhwFloor = labelInt(instanceId, "nhw_floor");
    if(d.nhwCap < 0 || d.nhwFloor < 0 || (d.nhwCap > 0 && d.nhwFloor >= d.nhwCap)
       || ((d.nhwCap > 0 || d.nhwFloor > 0) && d.variant != DirectVariant::DIRECT_WGRAD_TILED))
    {
        return std::nullopt;
    }
    if((d.slab || d.kpad) && d.variant != DirectVariant::DIRECT_WGRAD_TILED)
    {
        return std::nullopt;
    }
    if(d.slab && (d.oneSplit || d.dw16))
    {
        return std::nullopt; // is_valid_wgrad_tiled_spec
    }
    return instance;
}

} // namespace hip_kernel_provider::kernel_ingestor_engine::conv_wgrad_aot
