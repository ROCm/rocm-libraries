// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// One decoder layer of the target model as ONE persistent ck_tile::Megakernel launch per rank,
// built from the phases of examples 58-66. See the stage table in megakernel_decoder_layer.cpp.
// Included by the generated instance translation units with LAYER67_SMALL, LAYER67_WORLD,
// LAYER67_FP8, LAYER67_MAXM defined.

#pragma once

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include <hip/hip_ext.h>
#include <hip/hip_runtime.h>

#include "ck_tile/core.hpp"
#include "ck_tile/host/kernel_launch.hpp"
#include "ck_tile/host/xgpu_exchange.hpp"
#include "ck_tile/ops/megakernel.hpp"

#include "decoder_layer_common.hpp"

namespace layer67 {

using index_t      = ck_tile::index_t;
using long_index_t = ck_tile::long_index_t;
using bf16_t       = ck_tile::bf16_t;
using fp8_t        = ck_tile::fp8_t;

#define L67_HIP_CHECK(cmd)                                                                     \
    do                                                                                         \
    {                                                                                          \
        const hipError_t e_ = (cmd);                                                           \
        if(e_ != hipSuccess)                                                                   \
            throw std::runtime_error(std::string(#cmd) + ": " + hipGetErrorString(e_) + " (" + \
                                     __FILE__ + ":" + std::to_string(__LINE__) + ")");         \
    } while(0)

using DevBuf = ck_tile::xgpu_host_buffer;

template <typename T>
DevBuf make_buf(int dev, const std::vector<T>& v)
{
    DevBuf b(dev, v.size() * sizeof(T));
    b.upload(v);
    return b;
}

/// Split count of a SmallMGemmPhase (cost model of example 66's auto_splits) for a stage whose
/// items are dealt to @p grid workgroups. More than one split is only considered while every
/// workgroup still gets at most one item of the stage.
inline index_t
gemm_splits(index_t n_blocks, index_t windows, index_t waves, index_t stages, index_t grid)
{
    index_t best       = 1;
    double best_c      = 1e30;
    const index_t smax = std::max<index_t>(1, std::min<index_t>(64, windows / waves));
    for(index_t s = 1; s <= smax; ++s)
    {
        if(s > 1 && n_blocks * s > grid)
            break;
        const double rounds = std::ceil(double(n_blocks) * s / grid);
        const double c      = rounds * (double(windows) / s / waves + stages);
        if(c < best_c * (1 - 1e-9))
        {
            best_c = c;
            best   = s;
        }
    }
    return best;
}

/// Device buffers of one rank.
struct Rank
{
    // weights
    DevBuf w_in, w_qkvg, w_o, a_attn, b_attn, w_preff, w_router, router_bias, w_pool, w_preexp,
        gate_q, gate_s, up_q, up_s, down_q, down_s, w_postexp, w_unpool, w_postff, a_ffn, b_ffn;
    // inputs
    DevBuf x, kcache, vcache, block_table, kv_lens, slot_mapping, positions, rope;
    // activations
    DevBuf h, qkvg, q, o, opart, x1, h2, logits, topk_ids, topk_w, count, routes, active,
        num_active, p, pn, pq, ps, z, zs, y, acc, upart, out;
    // fp32 sums of the tiled all-reduces (L67_TILED_REDUCE) and the chip sums of the two-level ones
    DevBuf osum, usum, opair, upair;
    // the post-expert norm's scale of every route, formed where y is gathered (kYScale)
    DevBuf ysc;
    // L67_EP_LAYOUT: this rank's partial of acc (fp32) and its view of the routes' experts
    DevBuf accp, ids_local;
    // scratch
    DevBuf gp[4], gt[4], attn_o, attn_lse, attn_cnt, rpart, rtick, counters;
    std::vector<uint8_t> kcache0, vcache0;
};

// Names of the stages: dependencies refer to them, and the stage numbers (arguments, trace, the
// table in megakernel_decoder_layer.cpp) follow from their order in DecoderLayer::MK.
namespace stage {
struct in_norm;
struct qkvg;
struct qkv_rowops;
struct attention;
struct o_proj;
struct ar_attn;
struct ar_attn_chips;
struct norm_attn;
struct router_gemm;
struct router_topk;
struct router_scan;
struct pooler;
struct ag_p;
struct pre_exp_quant;
struct moe_gate_up;
struct ag_z;
struct ag_zs;
struct ag_z_take;
struct ag_zs_take;
struct moe_down;
struct ag_y;
struct moe_combine;
struct unpooler;
struct ar_ffn;
struct ar_ffn_chips;
struct norm_ffn;
struct ar_acc; // L67_EP_LAYOUT: the all-reduce of the ranks' partial sums
} // namespace stage

// The megakernel's own tuning (ck_tile::megakernel_default_policy), as switches for A/B builds.
// A producer whose consumers all wait for the whole stage signals once per workgroup (1) or once
// per item (0).
#ifndef L67_DEFER_SIGNAL
#define L67_DEFER_SIGNAL 1
#endif
// 4 KB pages of code a workgroup prefetches when it enters a stage (0: off).
#ifndef L67_STAGE_IPF
#define L67_STAGE_IPF 16
#endif

// Item marks in the stage trace (megakernel_default_policy::kTraceItems): 1 for a profiling build
// whose -trace_dump also tells the wait, the first item and the signalling of each stage apart.
#ifndef L67_TRACE_ITEMS
#define L67_TRACE_ITEMS 0
#endif

struct LayerPolicy : ck_tile::megakernel_default_policy
{
    static constexpr bool kDeferSignal               = L67_DEFER_SIGNAL != 0;
    static constexpr index_t kStageInstPrefetchPages = L67_STAGE_IPF;
    static constexpr bool kTraceItems                = L67_TRACE_ITEMS != 0;
};

// World > 1: tiled all-reduces + a row-norm stage (1, default) or the norms fused into whole-row
// all-reduce items (0). See the stage list.
#ifndef L67_TILED_REDUCE
#define L67_TILED_REDUCE 1
#endif
// Tiled reduces: two-level all-reduce. The two logical devices of a chip reduce first (on the
// chip, no fabric), then one rank per chip and parity exchanges the chip sums. Half the bytes on
// the fabric; the fp32 summation order becomes ((r0 + r1) + (r2 + r3)) ...
// 0 (default): never; 1: from world 8; 2: from world 4. The flat reduce is faster at every world:
// one stage instead of two (world 4, 2026-12-11: 22 us against 14 + 16 us; world 8, 2026-12-15:
// a layer of 372 us against 382 us). The stage-local check of the reduce (check_stages) sums in
// rank order, so it holds for the flat reduce only.
#ifndef L67_HIER_REDUCE
#define L67_HIER_REDUCE 0
#endif
// The all-gathers of z and of its scales as push z, push scales, take z, take scales, so the two
// exchanges are in flight together, instead of one fused all-gather after the other.
// 0 (default): never; 1: from world 8; 2: at every world above 1. The fused form is as fast or
// faster with two stages fewer (world 4, 2026-12-11: 28 us against 32 us for the four; world 8,
// 2026-12-15: a layer of 377 us against 382 us, and 362 us with the flat reduce as well).
#ifndef L67_SPLIT_ZGATHER
#define L67_SPLIT_ZGATHER 0
#endif

// The router (GEMM + top-8) and the pooler both read only the post-attention norm. 1 (default):
// they run side by side, the router on the first workgroups of the grid and the pooler, the
// all-gather of p and the pre-expert norm on the rest (Megakernel::SetWorkgroups); the MoE then
// waits for both. 0: one after the other, each on the whole grid.
#ifndef L67_ROUTER_BESIDE_POOLER
#define L67_ROUTER_BESIDE_POOLER 1
#endif

// Work item of the MoE expert GEMVs: L67_MOE_TILE_N output features, on L67_MOE_TILE_N / 16 row
// strips x L67_MOE_KSPLIT K ranges = 4 waves. 64 x 1 (default): four strips, every wave streams
// the whole K. 32 x 2: two strips, each K half on its own wave, added through LDS. Half as many
// items and no K reduction: TP4 414 -> 395 us per layer (2026-12-11).
#ifndef L67_MOE_TILE_N
#define L67_MOE_TILE_N 64
#endif
#ifndef L67_MOE_KSPLIT
#define L67_MOE_KSPLIT 1
#endif

// The gathers of the tensor-parallel MoE (z with its scales, y). 1: the expert GEMVs' epilogues
// send each result to every rank as they compute it (ck_tile::xgpu_fanout, the "register fan-out"
// of facebookresearch/sgl-muse-mega), so the transfer overlaps the GEMVs and one take stage each
// is left: z's scales ride with z, and the stages ag_zs, ag_z_take and ag_zs_take are empty.
// 0 (default): all-gather stages read the finished buffers back and send them.
// NOT YET RUN ON A GPU (written 2026-12-14, compiled, packet protocol checked on the host by
// tile_example_megakernel_xgpu_cpu_check): keep it off until it has passed the example's checks.
#ifndef L67_MOE_FANOUT
#define L67_MOE_FANOUT 0
#endif

// Where the MoE and the two projections around it run.
// 0 (default): tensor parallel, as facebookresearch/sgl-muse-mega. Every rank computes its slice
// of every expert (gate/up and down are N-sharded), of the pooler (N-sharded) and of the unpooler
// (K-sharded): all-gathers of p, of z with its scales and of y, and an all-reduce behind the
// unpooler.
// 1: expert parallel, as SGLang serves the model on AMD (attention TP, MoE EP). Rank r holds the
// experts [r E / W, (r + 1) E / W) whole and runs only the routes that picked one of them; the
// pooler and the unpooler run whole on every rank. Behind the attention's all-reduce one exchange
// is left: the all-reduce of the ranks' partial weighted sums (stage ar_acc, between the combine
// and the unpooler). Every rank does the pooler's and the unpooler's whole GEMM, and its MoE time
// follows the routing: the experts a step picks are not spread evenly over the ranks.
// NOT YET RUN ON A GPU (written 2026-12-15; compiled, and the host reference follows the layout):
// keep it off until it has passed the example's checks.
#ifndef L67_EP_LAYOUT
#define L67_EP_LAYOUT 0
#endif

// GEMM 2 before GEMM 1 ends. 0 (default): the down projection waits for all of gate/up.
// 1: where the MoE needs no gather (world 1, L67_EP_LAYOUT) a down item waits for its own
// expert's z only (after_rows: the expert phases' counter slots are the active experts), as
// example 62 does, so a workgroup that is done with gate/up starts down while others still run
// gate/up. Gate/up then publishes every item instead of once per workgroup
// (megakernel_default_policy::kDeferSignal). Tensor parallel above world 1 cannot: the gather of
// z sits between the two, and its rows are routes, not experts.
// NOT YET RUN ON A GPU in this example.
#ifndef L67_MOE_DOWN_EARLY
#define L67_MOE_DOWN_EARLY 0
#endif

// Speculative expert prefetch (ck_tile::MoeSpecPrefetchPhase in stage 2). N > 0: while the
// attention runs, the workgroups that have no attention item ask L2 for this rank's weights
// (gate, up, down) of the first N experts of the previous launch's active list. The timed loop
// replays one step, so there the guess is always right; a server's steps only route alike.
// 0 (default): off. NOT YET RUN ON A GPU. (An L2 prefetch issued by the expert items themselves
// was slower on 2026-12-11; how much L2 the weights can take is not known.)
#ifndef L67_MOE_SPEC_PREFETCH
#define L67_MOE_SPEC_PREFETCH 0
#endif

// The dense GEMMs issue the weights of an item's first stages before the item waits for its
// input (SmallMGemmPhase kPrefetch_). 1 (default): on. 0: after the wait, to measure what the
// overlap is worth and what the acquire that follows the wait costs with loads in flight (it
// waits for every outstanding load of the wave).
#ifndef L67_GEMM_PREFETCH
#define L67_GEMM_PREFETCH 1
#endif

// Dry run (megakernel.hpp, kHasDryRun) of the short phases that sit on the critical path behind
// an exchange. 1: the post-attention and the post-feedforward norm and the MoE combine run every
// row once before they wait for it, with the same loads and math and nothing stored, so their
// code and constants are in the workgroup's caches when the row lands. 0 (default): off.
// The megakernel already prefetches a stage's code when a workgroup enters it
// (L67_STAGE_IPF), so what a dry run adds on gfx1250 is not known. NOT YET RUN ON A GPU.
#ifndef L67_DRY_RUN
#define L67_DRY_RUN 0
#endif

template <bool kSmall, int kWorld, bool kFp8, int kMaxM>
struct DecoderLayer
{
    static constexpr ModelShape S = model_shape(kSmall);
    static constexpr index_t H = S.H, P = S.P, I = S.I, E = S.E;
    static constexpr index_t QHr = S.QH / kWorld, KVHr = S.KVH / kWorld;
    static constexpr index_t NQkvgR = (2 * QHr + 2 * KVHr) * kHeadDim;
    // The collectives' compile-time world bound: exactly the instance's world.
    static constexpr index_t kXW = kWorld;
    static_assert(kWorld <= kMaxWorld, "world above the example's host tables");
    // See L67_MOE_FANOUT.
    static constexpr bool kFan = kWorld > 1 && (L67_MOE_FANOUT != 0);
    // See L67_EP_LAYOUT. World 1 has one layout.
    static constexpr bool kEp = kWorld > 1 && (L67_EP_LAYOUT != 0);
    static_assert(!(kEp && kFan), "L67_EP_LAYOUT has no MoE gathers for L67_MOE_FANOUT to replace");
    // See L67_DRY_RUN.
    static constexpr bool kDryRun = L67_DRY_RUN != 0;
    // See L67_MOE_SPEC_PREFETCH and L67_MOE_DOWN_EARLY (the latter where the MoE is local).
    static constexpr bool kSpec      = L67_MOE_SPEC_PREFETCH > 0;
    static constexpr bool kDownEarly = (kWorld == 1 || kEp) && (L67_MOE_DOWN_EARLY != 0);
    // The pooler's N and the unpooler's K on a rank, and the rank's share of the experts.
    static constexpr index_t kPr = kEp ? P : P / kWorld;
    static constexpr index_t kEr = E / kWorld;
    static_assert(E % kWorld == 0, "experts per rank");

    // One workgroup size for every stage: the attention phase is fixed at 4 waves (128 Q rows,
    // one combine thread each), so all phases are instantiated with 4 waves = 128 threads on
    // gfx1250. kWaves is a wave count (both compile passes agree); every phase derives its
    // kBlockSize = kWaves * get_warp_size() itself, and the launch uses MK::BlockSize().
    static constexpr index_t kWaves   = 4;
    static constexpr index_t kThreads = kWaves * 32; // device threads (wave32); phase template arg
    static constexpr index_t kStagesG = kMaxM <= 16 ? 4 : 3;

    using KV  = std::conditional_t<kFp8, fp8_t, bf16_t>;
    using Epi = ck_tile::small_m::EpiPassThrough;

    using InNorm = ck_tile::MkNormQuantPhase<H, kWaves, ck_tile::MkActQuant::kNone>;
    static constexpr bool kGemmPf = L67_GEMM_PREFETCH != 0;
    using GemmBf16 = ck_tile::SmallMGemmPhase<kMaxM, 2, kStagesG, bf16_t, Epi, kGemmPf, kWaves>;
    using GemmF32  = ck_tile::SmallMGemmPhase<kMaxM, 2, kStagesG, float, Epi, kGemmPf, kWaves>;
    using QkvOps   = ck_tile::MkQkvRowOpsPhase<kWaves, KV, kPage, QHr, KVHr>;
    // qkv row ops fused into the qkvg GEMM's epilogue: kNTiles = 4 makes one GEMM item one 64-wide
    // head (8 lanes per (row, head)); kStages = 2 keeps the same weight bytes in flight per wave
    // (stages x tiles = 8) and a smaller LDS ring than the other GEMMs.
    static constexpr index_t kStagesQ = 2;
    using QkvEpi                      = ck_tile::MkQkvRowOpsEpilogue<kWaves, KV, kPage, QHr, KVHr>;
    using GemmQkvg = ck_tile::SmallMGemmPhase<kMaxM, 4, kStagesQ, bf16_t, QkvEpi, kGemmPf, kWaves>;
    using Attn = ck_tile::DecodeAttentionPhase<KV, ck_tile::AttentionOutputNormGate, kPage, false>;
    using PostAttn =
        ck_tile::MkResidualNormPhase<H, kWaves, ck_tile::MkFirstNorm::kRms, float, kXW, kDryRun>;
    using ArAttn =
        ck_tile::XgpuAllReducePhase<float, kWaves, ck_tile::xgpu_row_phase_epilogue<PostAttn>, kXW>;
    using RouterG = ck_tile::RouterGemmPhase<kThreads, kMaxM, 2, 6>;
    using RouterF = ck_tile::RouterFinalizePhase<kThreads, kMaxM, E, kTopK, kEp>;
    // The router's rows as a stage of their own (ceil(M / kWaves) items, a row per wave, so the
    // rows of a batch run at once), then one item for the rest of the route table.
    using RouterRows = ck_tile::RouterTopKRowsPhase<kThreads, kMaxM, E, kTopK, kEp>;
    using RouterScan = ck_tile::RouterScanPhase<kThreads, kMaxM, E, kTopK, kEp>;
    using AgBf16  = ck_tile::XgpuAllGatherPhase<ck_tile::xgpu_sentinel_codec<bf16_t>, kWaves, kXW>;
    using AgBytes = ck_tile::XgpuAllGatherPhase<ck_tile::xgpu_ll_codec, kWaves, kXW>;
    // z with its scales: every packet of z carries the e8m0 scale of its 32-byte block as its tag
    using AgZTag = ck_tile::XgpuAllGatherPhase<ck_tile::xgpu_ll_tag_codec, kWaves, kXW>;
    using PreExp = ck_tile::MkNormQuantPhase<P, kWaves, ck_tile::MkActQuant::kMxFp8>;
    using ZSink = std::conditional_t<kFan, ck_tile::moe_z_fanout<kXW>, ck_tile::moe_mx::local_sink>;
    using YSink = std::conditional_t<kFan, ck_tile::moe_y_fanout<kXW>, ck_tile::moe_mx::local_sink>;
    using GateUp =
        ck_tile::MoeGateUpPhase<fp8_t, P, L67_MOE_TILE_N, L67_MOE_KSPLIT, kThreads, ZSink>;
    using Down  = ck_tile::MoeDownPhase<fp8_t, I, L67_MOE_TILE_N, L67_MOE_KSPLIT, kThreads, YSink>;
    using ZTake = ck_tile::XgpuFanoutTakePhase<ck_tile::xgpu_ll_tag_codec, kWaves, kXW>;
    using YTake = ck_tile::XgpuFanoutTakePhase<ck_tile::xgpu_sentinel_codec<bf16_t>, kWaves, kXW>;
    // L67_EP_LAYOUT: this rank's routes only, into its fp32 partial, then the all-reduce to acc.
    using Combine = ck_tile::
        MoeCombinePhase<std::conditional_t<kEp, float, bf16_t>, P, kTopK, kThreads, kEp, kDryRun>;
    using ArAcc =
        ck_tile::XgpuAllReducePhase<float, kWaves, ck_tile::xgpu_store_epilogue<bf16_t>, kXW>;
    using SpecPf = ck_tile::MoeSpecPrefetchPhase<kThreads>;
    using PostFf = ck_tile::
        MkResidualNormPhase<H, kWaves, ck_tile::MkFirstNorm::kInputScaled, float, kXW, kDryRun>;
    using ArFfn =
        ck_tile::XgpuAllReducePhase<float, kWaves, ck_tile::xgpu_row_phase_epilogue<PostFf>, kXW>;

    template <typename Name, typename Ph, typename... Deps>
    using St = ck_tile::megakernel_named_stage<Name, Ph, Deps...>;
    template <typename Name>
    using All = ck_tile::after_all_of<Name>;
    template <typename Name>
    using Rows = ck_tile::after_rows_of<Name>;

    // Stage list (name, phase, dependency; the comment gives the stage number). Every stage names
    // one dependency: inputs produced further back are covered transitively (each producer item
    // itself waited on its own producer before it signalled; release / acquire at agent scope is
    // transitive), which saves the extra polls of naming them all.
    // World 1: the all-gathers are no-ops (each N-sharded GEMM already writes the full buffer), so
    // they become empty stages and their consumers wait on the producing GEMM; the all-reduces
    // become their row epilogue alone, reading the GEMM's partial directly (no exchange round
    // trip).
    //
    // World > 1, L67_TILED_REDUCE (default): an all-reduce is a tiled reduce (item = (row, 512
    // columns): one packet per lane, 256 items for 16 rows, so nearly every workgroup takes part)
    // into an fp32 sum, followed by the row norm as its own stage on that sum. With
    // L67_TILED_REDUCE=0 the row norm is the all-reduce's epilogue (item = row: one workgroup
    // pushes, polls and normalises a whole 8192-wide row, and only M workgroups are busy).
    static constexpr bool kSolo  = kWorld == 1;
    static constexpr bool kTiled = !kSolo && (L67_TILED_REDUCE != 0);
    static constexpr bool kHier  = kTiled && kWorld % 2 == 0 &&
                                  kWorld >= (L67_HIER_REDUCE == 2 ? 4 : 8) &&
                                  (L67_HIER_REDUCE != 0);
    // The MoE's tensors need no gather: one rank, or expert parallel.
    static constexpr bool kLocalMoe = kSolo || kEp;
    static constexpr bool kZSplit   = !kLocalMoe && !kFan &&
                                    kWorld >= (L67_SPLIT_ZGATHER == 2 ? 2 : 8) &&
                                    (L67_SPLIT_ZGATHER != 0);
    static constexpr bool kSide = L67_ROUTER_BESIDE_POOLER != 0;
    // The fused all-gather of z carries z's scales as the tags of z's packets (xgpu_ll_tag_codec,
    // as the fan-out does), so the scales need no exchange of their own: stage ag_zs is empty and
    // the down projection waits on one gather.
    static constexpr bool kZTag = !kLocalMoe && !kFan && !kZSplit;
    // Where a rank's shard of a y row is one tile of y's all-gather (P = 8 * kThreads * world:
    // the full model at world 4), the workgroup that gathers a route's row holds the elements in
    // the combine's thread order. The gather then also forms the route's post-expert norm scale,
    // with the combine's order of the sum, and the combine runs in column tiles (a row on kWorld
    // workgroups, y read once) instead of one item per row. Elsewhere: the plain gather and the
    // row item.
    static constexpr bool kYScale = !kLocalMoe && !kFan && !kDryRun && P == 8 * kThreads * kWorld;
    using AgYScale                = ck_tile::MoeGatherYScalePhase<P, kWaves, kXW>;
    using CombineTiles = ck_tile::MoeCombineTilesPhase<bf16_t, P, kTopK, kThreads, kWorld>;
    // A stage that a configuration turns off (a collective that is a no-op at world 1, ...): the
    // stage numbers, arguments and trace keep one shape for every world.
    using Null = ck_tile::MegakernelNullPhase<kWaves>;
    template <typename Multi, typename Solo>
    using Pick = std::conditional_t<kSolo, Solo, Multi>;
    template <typename Gathered, typename Local>
    using PickM = std::conditional_t<kLocalMoe, Local, Gathered>;
    template <typename Ep, typename Tp>
    using PickE = std::conditional_t<kEp, Ep, Tp>;
    template <typename Tiled, typename Fused>
    using PickT = std::conditional_t<kTiled, Tiled, Fused>;
    template <typename Hier, typename Flat>
    using PickH = std::conditional_t<kHier, Hier, Flat>;
    template <typename Split, typename Fused>
    using PickZ = std::conditional_t<kZSplit, Split, Fused>;
    template <typename Side, typename Serial>
    using PickS = std::conditional_t<kSide, Side, Serial>;
    template <typename Fan, typename Gather>
    using PickF = std::conditional_t<kFan, Fan, Gather>;
    using ArTile =
        ck_tile::XgpuAllReducePhase<float, kWaves, ck_tile::xgpu_store_epilogue<float>, kXW>;
    using AgPush = ck_tile::
        XgpuAllGatherPhase<ck_tile::xgpu_ll_codec, kWaves, kXW, 2, ck_tile::xgpu_part::kPush>;
    using AgTake = ck_tile::
        XgpuAllGatherPhase<ck_tile::xgpu_ll_codec, kWaves, kXW, 2, ck_tile::xgpu_part::kConsume>;
    using S5  = Pick<PickT<ArTile, ArAttn>, PostAttn>; // all-reduce (flat, or the chip pair)
    using S6  = PickH<ArTile, Null>;                   // all-reduce across the chips
    using S7  = PickT<PostAttn, Null>;                 // row norms on the reduced sum
    using S11 = PickM<AgBf16, Null>;
    // z: the fan-out's take (with the scales), the split gather's push, or the fused all-gather
    // (with the scales)
    using S14 = PickM<PickF<ZTake, PickZ<AgPush, AgZTag>>, Null>;
    // z scales: the split gather's push; nothing otherwise (they ride with z)
    using S15 = PickZ<AgPush, Null>;
    using S16 = PickZ<AgTake, Null>; // take z
    using S17 = PickZ<AgTake, Null>; // take z scales
    // y: the fan-out's take, or the all-gather (kYScale: with the routes' norm scales)
    using S19 = PickM<PickF<YTake, std::conditional_t<kYScale, AgYScale, AgBf16>>, Null>;
    using S20 = std::conditional_t<kYScale, CombineTiles, Combine>;
    using S22 = Pick<PickT<ArTile, ArFfn>, PostFf>;
    using S23 = PickH<ArTile, Null>;
    using S24 = PickT<PostFf, Null>;

    // L67_EP_LAYOUT keeps the router's single item (RouterF); stage router_scan is then empty.
    static constexpr bool kRouterRows = !kEp;
    using S9  = std::conditional_t<kRouterRows, RouterRows, RouterF>; // top-8 of the rows, or all
    using S9b = std::conditional_t<kRouterRows, RouterScan, Null>;    // the rest of the table
    // The stage after which the route table is complete.
    using RouterDone =
        std::conditional_t<kRouterRows, All<stage::router_scan>, All<stage::router_topk>>;

    // clang-format off
    using MK = ck_tile::MegakernelWithPolicy<
        LayerPolicy,
        St<stage::in_norm, InNorm>,                                //  0 input CenteredRMSNorm
        St<stage::qkvg, GemmQkvg, All<stage::in_norm>>,            //  1 qkvg GEMM + QK-norm, RoPE, KV write
        std::conditional_t<kSpec,                                  //  2 (row ops: fused into stage 1), or
                           St<stage::qkv_rowops, SpecPf>,          //    L67_MOE_SPEC_PREFETCH
                           St<stage::qkv_rowops, Null, All<stage::qkvg>>>,
        St<stage::attention, Attn, All<stage::qkvg>>,              //  3 split-KV attention + o_norm + gate
        St<stage::o_proj, GemmF32, All<stage::attention>>,         //  4 o_proj, K-sharded, fp32 partial
        St<stage::ar_attn, S5, All<stage::o_proj>>,                //  5 all-reduce (fused: + the norms)
        St<stage::ar_attn_chips, S6, Rows<stage::ar_attn>>,        //  6 two-level: chip sums across the chips
        St<stage::norm_attn, S7,                                   //  7 post_attn norm + gate + pre_ff norm
           PickH<Rows<stage::ar_attn_chips>, Rows<stage::ar_attn>>>,
        St<stage::router_gemm, RouterG,                            //  8 router logits (replicated)
           PickT<All<stage::norm_attn>, All<stage::ar_attn>>>,
        St<stage::router_topk, S9, All<stage::router_gemm>>,       //  9 sigmoid + bias top-8 of the rows
        St<stage::router_scan, S9b, All<stage::router_topk>>,      //  9b the route table of those rows
        St<stage::pooler, GemmBf16,                                // 10 pooler, N-sharded
           PickS<PickT<All<stage::norm_attn>, All<stage::ar_attn>>, RouterDone>>,
        St<stage::ag_p, S11, All<stage::pooler>>,                  // 11 all-gather p
        St<stage::pre_exp_quant, PreExp,                           // 12 pre_expert_norm + MXFP8
           PickM<Rows<stage::ag_p>, All<stage::pooler>>>,
        St<stage::moe_gate_up, GateUp, All<stage::pre_exp_quant>,  // 13 gate/up + SwiGLU + requant, N-sharded
           PickS<RouterDone, ck_tile::no_dependency>>,
        St<stage::ag_z, S14, All<stage::moe_gate_up>>,             // 14 all-gather z (fp8) + scales, or its push
        St<stage::ag_zs, S15,                                      // 15 split: push z scales (e8m0)
           PickF<Rows<stage::ag_z>, All<stage::ag_z>>>,
        St<stage::ag_z_take, S16, All<stage::ag_zs>>,              // 16 split: take z
        St<stage::ag_zs_take, S17, Rows<stage::ag_z_take>>,        // 17 split: take z scales
        St<stage::moe_down, Down,                                  // 18 down, N-sharded, full K
           PickM<PickZ<All<stage::ag_zs_take>, All<stage::ag_z>>,
                 std::conditional_t<kDownEarly,                    //    L67_MOE_DOWN_EARLY: its expert's z
                                    Rows<stage::moe_gate_up>,
                                    All<stage::moe_gate_up>>>>,
        St<stage::ag_y, S19, All<stage::moe_down>>,                // 19 all-gather y
        St<stage::moe_combine, S20,                                // 20 post_expert_norm + sum
           PickM<All<stage::ag_y>, All<stage::moe_down>>>,
        // The tail. Tensor parallel: unpooler (K-sharded, fp32 partial), its all-reduce (fused: +
        // the norm), the chip sums of the two-level form, the post_ff norm + gate.
        // L67_EP_LAYOUT: the all-reduce of the partial sums, the whole unpooler, nothing, the
        // post_ff norm + gate on the unpooler's output.
        PickE<St<stage::ar_acc, ArAcc, Rows<stage::moe_combine>>,  // 21
              St<stage::unpooler, GemmF32, All<stage::moe_combine>>>,
        PickE<St<stage::unpooler, GemmF32, All<stage::ar_acc>>,    // 22
              St<stage::ar_ffn, S22, All<stage::unpooler>>>,
        PickE<St<stage::ar_ffn_chips, Null, All<stage::unpooler>>, // 23
              St<stage::ar_ffn_chips, S23, Rows<stage::ar_ffn>>>,
        PickE<St<stage::norm_ffn, PostFf, All<stage::unpooler>>,   // 24
              St<stage::norm_ffn, S24, PickH<Rows<stage::ar_ffn_chips>, Rows<stage::ar_ffn>>>>>;
    // clang-format on

    static constexpr const char* kStageNamesTp[] = {
        "in_norm",       "qkvg",          "qkv_rowops", "attention",     "o_proj",
        "ar_attn+norms", "ar_attn_chips", "norm_attn",  "router_gemm",   "router_topk",
        "router_scan",   "pooler",        "ag_p",       "pre_exp_quant", "moe_gate_up",
        "ag_z",          "ag_zs",         "ag_z_take",  "ag_zs_take",    "moe_down",
        "ag_y",          "moe_combine",   "unpooler",   "ar_ffn+norms",  "ar_ffn_chips",
        "norm_ffn"};
    static constexpr const char* kStageNamesEp[] = {
        "in_norm",       "qkvg",          "qkv_rowops", "attention",     "o_proj",
        "ar_attn+norms", "ar_attn_chips", "norm_attn",  "router_gemm",   "router_topk",
        "router_scan",   "pooler",        "ag_p",       "pre_exp_quant", "moe_gate_up",
        "ag_z",          "ag_zs",         "ag_z_take",  "ag_zs_take",    "moe_down",
        "ag_y",          "moe_combine",   "ar_acc",     "unpooler",      "ar_ffn_chips",
        "norm_ffn"};
    static constexpr std::array<const char*, 26> kStageNames = []() {
        std::array<const char*, 26> n{};
        for(size_t s = 0; s < n.size(); ++s)
            n[s] = kEp ? kStageNamesEp[s] : kStageNamesTp[s];
        if(kSpec)
            n[2] = "expert_prefetch";
        return n;
    }();

    static int run(const LayerDims& d, const HostModel& m, const RunOptions& opt, DeviceRun& out)
    {
        static_assert(model_shape(kSmall).QH % kWorld == 0, "heads per rank");
        if(d.world != kWorld || d.small != kSmall || d.fp8 != kFp8 || d.M > kMaxM)
            throw std::runtime_error("instance does not match the options");
        const index_t M       = d.M;
        const index_t R       = M * kTopK; // routes
        const int W           = kWorld;
        const size_t kv_elems = size_t(d.num_pages()) * KVHr * kPage * kHeadDim;
        const size_t kv_bytes = kv_elems * sizeof(KV);

        std::vector<Rank> rk(W);
        const auto rope = ck_tile::mk_make_rope_table(d.kv_len());
        for(int r = 0; r < W; ++r)
        {
            Rank& b = rk[r];
            // qkvg shard: this rank's q / k / v / gate heads, in that order.
            std::vector<uint16_t> qkvg_w(size_t(NQkvgR) * H);
            {
                const index_t gk = S.QH * kHeadDim, gv = gk + S.KVH * kHeadDim,
                              gg = gv + S.KVH * kHeadDim;
                index_t dst      = 0;
                auto take        = [&](index_t row0, index_t rows) {
                    std::copy(m.w_qkvg.begin() + size_t(row0) * H,
                              m.w_qkvg.begin() + size_t(row0 + rows) * H,
                              qkvg_w.begin() + size_t(dst) * H);
                    dst += rows;
                };
                take(r * QHr * kHeadDim, QHr * kHeadDim);
                take(gk + r * KVHr * kHeadDim, KVHr * kHeadDim);
                take(gv + r * KVHr * kHeadDim, KVHr * kHeadDim);
                take(gg + r * QHr * kHeadDim, QHr * kHeadDim);
            }
            b.w_in        = make_buf(r, m.w_in);
            b.w_qkvg      = make_buf(r, qkvg_w);
            b.w_o         = make_buf(r, m.w_o);
            b.a_attn      = make_buf(r, m.a_attn);
            b.b_attn      = make_buf(r, m.b_attn);
            b.w_preff     = make_buf(r, m.w_preff);
            b.w_router    = make_buf(r, m.w_router);
            b.router_bias = make_buf(r, m.router_bias);
            b.w_pool      = make_buf(r, m.w_pool);
            b.w_preexp    = make_buf(r, m.w_preexp);
            b.gate_q      = make_buf(r, m.gate_q);
            b.gate_s      = make_buf(r, m.gate_s);
            b.up_q        = make_buf(r, m.up_q);
            b.up_s        = make_buf(r, m.up_s);
            b.down_q      = make_buf(r, m.down_q);
            b.down_s      = make_buf(r, m.down_s);
            b.w_postexp   = make_buf(r, m.w_postexp);
            b.w_unpool    = make_buf(r, m.w_unpool);
            b.w_postff    = make_buf(r, m.w_postff);
            b.a_ffn       = make_buf(r, m.a_ffn);
            b.b_ffn       = make_buf(r, m.b_ffn);

            b.x = make_buf(r, m.x);
            // Paged cache of this rank's kv heads: context positions from the host, the rest NaN
            // (0xFF bytes: bf16 and e4m3fn NaN) so an unmasked or stray read shows.
            b.kcache0.assign(kv_bytes, 0xFF);
            b.vcache0.assign(kv_bytes, 0xFF);
            for(index_t pos = 0; pos < d.ctx; ++pos)
                for(index_t g = 0; g < KVHr; ++g)
                {
                    const index_t page = m.block_table[pos / kPage];
                    const size_t dst =
                        ((size_t(page) * KVHr + g) * kPage + pos % kPage) * kHeadDim * sizeof(KV);
                    const size_t src = (size_t(pos) * S.KVH + r * KVHr + g) * kHeadDim * sizeof(KV);
                    std::memcpy(&b.kcache0[dst], &m.k_ctx_raw[src], kHeadDim * sizeof(KV));
                    std::memcpy(&b.vcache0[dst], &m.v_ctx_raw[src], kHeadDim * sizeof(KV));
                }
            b.kcache       = make_buf(r, b.kcache0);
            b.vcache       = make_buf(r, b.vcache0);
            b.block_table  = make_buf(r, m.block_table);
            b.kv_lens      = make_buf(r, std::vector<int32_t>{d.kv_len()});
            b.slot_mapping = make_buf(r, m.slot_mapping);
            b.positions    = make_buf(r, m.positions);
            b.rope         = make_buf(r, rope);

            b.h.alloc(r, size_t(M) * H * 2);
            b.qkvg.alloc(r, size_t(M) * NQkvgR * 2);
            b.q.alloc(r, size_t(M) * QHr * kHeadDim * 2);
            b.o.alloc(r, size_t(M) * QHr * kHeadDim * 2);
            b.opart.alloc(r, size_t(M) * H * 4);
            b.x1.alloc(r, size_t(M) * H * 2);
            b.h2.alloc(r, size_t(M) * H * 2);
            b.logits.alloc(r, size_t(M) * E * 4);
            b.topk_ids.alloc(r, size_t(R) * 4);
            b.topk_w.alloc(r, size_t(R) * 4);
            b.count.alloc(r, size_t(E) * 4);
            b.routes.alloc(r, size_t(E) * M * 4);
            b.active.alloc(r, size_t(E) * 4);
            b.num_active.alloc(r, 4);
            b.p.alloc(r, size_t(M) * P * 2);
            b.pn.alloc(r, size_t(M) * P * 2);
            b.pq.alloc(r, size_t(M) * P);
            b.ps.alloc(r, size_t(M) * (P / 32));
            b.z.alloc(r, size_t(R) * I);
            b.zs.alloc(r, size_t(R) * (I / 32));
            b.y.alloc(r, size_t(R) * P * 2);
            b.acc.alloc(r, size_t(M) * P * 2);
            if constexpr(kYScale)
                b.ysc.alloc(r, size_t(R) * 4);
            b.upart.alloc(r, size_t(M) * H * 4);
            b.out.alloc(r, size_t(M) * H * 2);
            if constexpr(kTiled)
            {
                b.osum.alloc(r, size_t(M) * H * 4);
                b.usum.alloc(r, size_t(M) * H * 4);
            }
            if constexpr(kHier)
            {
                b.opair.alloc(r, size_t(M) * H * 4);
                b.upair.alloc(r, size_t(M) * H * 4);
            }
            if constexpr(kEp)
            {
                b.accp.alloc(r, size_t(M) * P * 4);
                b.ids_local.alloc(r, size_t(R) * 4);
            }
        }

        // Exchanges: one per collective (each used once per launch).
        const uint32_t slot_ar = ArAttn::SlotBytes(M, H);
        using Exchange         = ck_tile::xgpu_host_exchange;
        const Exchange ex_ar1  = Exchange::make<ArAttn>(W, slot_ar);
        const Exchange ex_ar2  = Exchange::make<ArFfn>(W, slot_ar);
        // Two-level all-reduce: the pair of a chip (ranks 2c, 2c + 1), then the ranks of the same
        // parity, one per chip.
        Exchange ex_ar1p, ex_ar1x, ex_ar2p, ex_ar2x;
        if constexpr(kHier)
        {
            const auto pair  = [](int r) { return std::vector<int>{r / 2 * 2, r / 2 * 2 + 1}; };
            const auto chips = [&](int r) {
                std::vector<int> g;
                for(int c = 0; c < W / 2; ++c)
                    g.push_back(2 * c + r % 2);
                return g;
            };
            ex_ar1p = Exchange::make<ArTile>(W, slot_ar, pair);
            ex_ar1x = Exchange::make<ArTile>(W, slot_ar, chips);
            ex_ar2p = Exchange::make<ArTile>(W, slot_ar, pair);
            ex_ar2x = Exchange::make<ArTile>(W, slot_ar, chips);
        }
        const uint32_t slot_p  = AgBf16::SlotBytes(M, P / W * 2);
        const Exchange ex_p    = Exchange::make<AgBf16>(W, slot_p);
        const uint32_t slot_z  = AgBytes::SlotBytes(R, I / W);
        const Exchange ex_z    = Exchange::make<AgBytes>(W, slot_z);
        const uint32_t slot_zs = AgBytes::SlotBytes(R, I / W / 32);
        const Exchange ex_zs   = Exchange::make<AgBytes>(W, slot_zs);
        const uint32_t slot_y  = AgBf16::SlotBytes(R, P / W * 2);
        const Exchange ex_y    = Exchange::make<AgBf16>(W, slot_y);
        // L67_EP_LAYOUT: the all-reduce of the ranks' partials of acc.
        Exchange ex_acc;
        if constexpr(kEp)
            ex_acc = Exchange::make<ArAcc>(W, ArAcc::SlotBytes(M, P));
        // L67_MOE_FANOUT: the take phases use ex_z and ex_y as the all-gathers lay them out.
        static_assert(ZTake::kBuffers == AgBytes::kBuffers &&
                      ZTake::kFillWord == AgBytes::kFillWord && ZTake::kExpand == AgBytes::kExpand);
        static_assert(YTake::kBuffers == AgBf16::kBuffers &&
                      YTake::kFillWord == AgBf16::kFillWord && YTake::kExpand == AgBf16::kExpand);

        L67_HIP_CHECK(hipSetDevice(0));
        const index_t resident = MK::MaxResidentGridSize(ck_tile::stream_config{nullptr});
        const index_t grid     = opt.grid > 0 ? std::min<index_t>(opt.grid, resident) : resident;

        // Workgroups of the router's range (kSide); the pooler branch gets the rest.
        const index_t r_tiles = E / RouterG::kExpertsPerItem;
        const index_t rwg =
            !kSide ? 0
                   : std::clamp<index_t>(opt.router_wgs > 0 ? opt.router_wgs : grid / 3,
                                         std::min<index_t>(r_tiles, grid / 2),
                                         grid / 2);
        const index_t router_grid = rwg > 0 ? rwg : grid;
        const index_t pool_grid   = grid - rwg;

        // Split counts (functions of the grid, same on every rank), unless the run names one
        // (RunOptions). The automatic choice never gives a stage more items than workgroups once it
        // splits, and a launch with more can wait for ever (2026-12-16: the QKV GEMM with 8 splits
        // at world 4 never finished its first launch), so such a request is refused here, before
        // anything is launched.
        const auto pick =
            [](int asked, index_t chosen, index_t blocks, index_t wgs, const char* what) {
                if(asked <= 0)
                    return chosen;
                if(asked > 1 && blocks * asked > wgs)
                    throw std::runtime_error(
                        std::string("-") + what + "_splits=" + std::to_string(asked) + ": " +
                        std::to_string(blocks * asked) + " items on " + std::to_string(wgs) +
                        " workgroups; a split stage may not have more "
                        "items than workgroups");
                return static_cast<index_t>(asked);
            };
        const index_t qkvg_blocks = NQkvgR / GemmQkvg::kNRows;
        const index_t qkvg_splits = pick(opt.qkvg_splits,
                                         gemm_splits(qkvg_blocks, H / 64, kWaves, kStagesQ, grid),
                                         qkvg_blocks,
                                         grid,
                                         "qkvg");
        const index_t o_blocks    = H / GemmF32::kNRows;
        const index_t o_splits =
            pick(opt.o_splits,
                 gemm_splits(o_blocks, QHr * kHeadDim / 64, kWaves, kStagesG, grid),
                 o_blocks,
                 grid,
                 "o");
        const index_t pool_blocks = kPr / GemmBf16::kNRows;
        const index_t pool_splits =
            pick(opt.pool_splits,
                 gemm_splits(pool_blocks, H / 64, kWaves, kStagesG, pool_grid),
                 pool_blocks,
                 pool_grid,
                 "pool");
        const index_t unp_splits = pick(opt.unpool_splits,
                                        gemm_splits(o_blocks, kPr / 64, kWaves, kStagesG, grid),
                                        o_blocks,
                                        grid,
                                        "unpool");
        const index_t r_splits   = pick(
            opt.router_splits,
            std::min<index_t>(std::max<index_t>(1, router_grid / r_tiles), H / RouterG::kKUnit),
            r_tiles,
            router_grid,
            "router");
        const index_t attn_tiles  = ck_tile::integer_divide_ceil(M, Attn::kRowsPerHead) * KVHr;
        const index_t attn_splits = pick(
            opt.attn_splits,
            Attn::ChooseNumSplits(attn_tiles, Attn::MaxSpanKeys(d.kv_len(), M, d.window()), grid),
            attn_tiles,
            grid,
            "attn");

        auto gemm_args = [&](auto tag,
                             const void* x,
                             index_t sx,
                             const void* w,
                             index_t sw,
                             void* y,
                             index_t ldy,
                             index_t N,
                             index_t K,
                             index_t splits,
                             Rank& b,
                             int gi) {
            using G = typename decltype(tag)::type;
            typename G::Args a{};
            a.x                   = static_cast<const bf16_t*>(x);
            a.w                   = static_cast<const bf16_t*>(w);
            a.y                   = static_cast<typename G::OutType*>(y);
            a.M                   = M;
            a.N                   = N;
            a.K                   = K;
            a.stride_x            = sx;
            a.stride_w            = sw;
            a.ld_y                = ldy;
            a.k_splits            = splits;
            a.l2_prefetch_windows = 0;
            if(splits > 1)
            {
                if(b.gp[gi].p == nullptr)
                {
                    b.gp[gi].alloc(b.x.dev, size_t(G::PartialSize(a)) * 4);
                    b.gt[gi].alloc(b.x.dev, size_t(G::NumTickets(a)) * 4);
                    b.gt[gi].fill(0);
                }
                a.partial = b.gp[gi].template as<float>();
                a.tickets = b.gt[gi].template as<uint32_t>();
            }
            return a;
        };
        struct tag_bf16
        {
            using type = GemmBf16;
        };
        struct tag_qkvg
        {
            using type = GemmQkvg;
        };
        struct tag_f32
        {
            using type = GemmF32;
        };

        auto make_args = [&](int r) {
            Rank& b = rk[r];
            // 0 input norm
            typename InNorm::Args a0{};
            a0.in        = b.x.as<bf16_t>();
            a0.in_stride = H;
            a0.w         = b.w_in.as<bf16_t>();
            a0.eps       = 1e-5f;
            a0.p_out     = b.h.as<bf16_t>();
            a0.p_stride  = H;
            a0.M         = M;
            // 1 qkvg
            auto a1 = gemm_args(tag_qkvg{},
                                b.h.p,
                                H,
                                b.w_qkvg.p,
                                H,
                                b.qkvg.p,
                                NQkvgR,
                                NQkvgR,
                                H,
                                qkvg_splits,
                                b,
                                0);
            // 2 qkv row ops
            typename QkvOps::Args a2{};
            a2.qkvg         = b.qkvg.as<bf16_t>();
            a2.qkvg_stride  = NQkvgR;
            a2.q_out        = b.q.as<bf16_t>();
            a2.q_stride     = QHr * kHeadDim;
            a2.k_cache      = b.kcache.as<KV>();
            a2.v_cache      = b.vcache.as<KV>();
            a2.slot_mapping = b.slot_mapping.as<int32_t>();
            a2.positions    = b.positions.as<int32_t>();
            a2.rope_table   = b.rope.as<float>();
            a2.k_scale      = m.k_scale;
            a2.v_scale      = m.v_scale;
            a2.M            = M;
            a2.use_rope     = d.sliding ? 1 : 0;
            // Stage 1's epilogue runs the row ops; debug_qkvg stores the raw q / k / v columns for
            // the host reference in validated launches only (cleared before timing, see below).
            a1.epi = {a2, 1};
            // 3 attention (+ o_norm + sigmoid gate)
            typename Attn::Args a3{};
            a3.q                  = b.q.as<bf16_t>();
            a3.stride_q           = QHr * kHeadDim;
            a3.k_cache            = b.kcache.as<KV>();
            a3.v_cache            = b.vcache.as<KV>();
            a3.head_stride        = kPage * kHeadDim;
            a3.page_stride        = long_index_t(KVHr) * kPage * kHeadDim;
            a3.token_stride       = kHeadDim;
            a3.block_table        = b.block_table.as<int32_t>();
            a3.block_table_stride = d.pages_needed();
            a3.kv_lens            = b.kv_lens.as<int32_t>();
            a3.num_requests       = 1;
            a3.q_len              = M;
            a3.num_kv_heads       = KVHr;
            a3.window             = d.window();
            a3.scale              = 0.125f;
            a3.k_scale            = m.k_scale;
            a3.v_scale            = m.v_scale;
            a3.num_splits         = attn_splits;
            // Every split of a tile runs at once (items <= workgroups), so the merge is spread.
            a3.spread_merge = attn_tiles * attn_splits <= grid;
            a3.out          = {b.o.as<bf16_t>(),
                               QHr * kHeadDim,
                               b.qkvg.as<bf16_t>() + QkvOps::kGateCol,
                               NQkvgR,
                               1e-5f};
            if(b.attn_o.p == nullptr)
            {
                b.attn_o.alloc(r, size_t(Attn::PartialOFloats(a3)) * 4);
                b.attn_lse.alloc(r, size_t(Attn::PartialLseFloats(a3)) * 4);
                b.attn_cnt.alloc(r, size_t(Attn::NumTiles(a3)) * 4);
                b.attn_cnt.fill(0);
            }
            a3.o_partial      = b.attn_o.as<float>();
            a3.lse_partial    = b.attn_lse.as<float>();
            a3.split_counters = b.attn_cnt.as<uint32_t>();
            // 4 o_proj: this rank's K slice of every row of W_o
            auto a4 = gemm_args(tag_f32{},
                                b.o.p,
                                QHr * kHeadDim,
                                b.w_o.as<bf16_t>() + size_t(r) * QHr * kHeadDim,
                                S.QH * kHeadDim,
                                b.opart.p,
                                H,
                                H,
                                QHr * kHeadDim,
                                o_splits,
                                b,
                                1);
            // 5 all-reduce; post_attention_layernorm + residual gate + pre_feedforward norm (its
            // epilogue, or stage 6 on the reduced sum)
            typename PostAttn::Args n5{};
            n5.first_w         = nullptr;
            n5.first_eps       = 1e-8f;
            n5.gate_alpha      = b.a_attn.as<float>();
            n5.gate_beta       = b.b_attn.as<float>();
            n5.residual        = b.x.as<bf16_t>();
            n5.residual_stride = H;
            n5.x_out           = b.x1.as<bf16_t>();
            n5.x_stride        = H;
            n5.next_w          = b.w_preff.as<bf16_t>();
            n5.next_eps        = 1e-5f;
            n5.h_out           = b.h2.as<bf16_t>();
            n5.h_stride        = H;
            n5.M               = M;
            const auto a5      = [&]() {
                if constexpr(kSolo)
                {
                    auto n       = n5;
                    n.in[0]      = b.opart.as<float>();
                    n.num_inputs = 1;
                    n.in_stride  = H;
                    return n;
                }
                else if constexpr(kHier)
                    return typename ArTile::Args{ex_ar1p.template view<kXW>(r, opt.spin),
                                                 b.opart.as<float>(),
                                                 H,
                                                 M,
                                                 H,
                                                      {b.opair.as<float>(), H}};
                else if constexpr(kTiled)
                    return typename ArTile::Args{ex_ar1.template view<kXW>(r, opt.spin),
                                                 b.opart.as<float>(),
                                                 H,
                                                 M,
                                                 H,
                                                      {b.osum.as<float>(), H}};
                else
                    return typename ArAttn::Args{
                        ex_ar1.template view<kXW>(r, opt.spin), b.opart.as<float>(), H, M, H, n5};
            }();
            // 6 (two-level reduce) the chip sums across the chips
            const auto a5x = [&]() {
                if constexpr(kHier)
                    return typename ArTile::Args{ex_ar1x.template view<kXW>(r, opt.spin),
                                                 b.opair.as<float>(),
                                                 H,
                                                 M,
                                                 H,
                                                 {b.osum.as<float>(), H}};
                else
                    return typename Null::Args{};
            }();
            // 7 (tiled reduce) the row norms on the reduced sum
            const auto a5n = [&]() {
                if constexpr(kTiled)
                {
                    auto n       = n5;
                    n.in[0]      = b.osum.as<float>();
                    n.num_inputs = 1;
                    n.in_stride  = H;
                    return n;
                }
                else
                    return typename Null::Args{};
            }();
            // 7 router GEMM, replicated (every expert on every rank)
            typename RouterG::Args a6{};
            a6.h           = b.h2.as<bf16_t>();
            a6.w           = b.w_router.as<float>();
            a6.logits      = b.logits.as<float>();
            a6.M           = M;
            a6.K           = H;
            a6.stride_h    = H;
            a6.ld_logits   = E;
            a6.num_experts = E;
            a6.k_splits    = r_splits;
            a6.rank        = 0;
            a6.world       = 1;
            a6.scale       = 0.17677669529663687f;
            if(r_splits > 1)
            {
                if(b.rpart.p == nullptr)
                {
                    b.rpart.alloc(r, size_t(RouterG::PartialSize(a6)) * 4);
                    b.rtick.alloc(r, size_t(RouterG::NumTickets(a6)) * 4);
                    b.rtick.fill(0);
                }
                a6.partial = b.rpart.as<float>();
                a6.tickets = b.rtick.as<uint32_t>();
            }
            // 8 router finalize
            const ck_tile::moe_route_table table{b.topk_ids.as<int32_t>(),
                                                 b.topk_w.as<float>(),
                                                 b.count.as<int32_t>(),
                                                 b.routes.as<int32_t>(),
                                                 b.active.as<int32_t>(),
                                                 b.num_active.as<int32_t>(),
                                                 M,
                                                 M,
                                                 kTopK,
                                                 E};
            typename RouterF::Args a7{
                b.logits.as<float>(), E, b.router_bias.as<float>(), 1.0f, 1e-15f, table};
            // 2 nothing, or (L67_MOE_SPEC_PREFETCH) this rank's gate, up and down weights of the
            // first experts of the active list the previous launch left in `table`
            const auto a2n = [&]() {
                if constexpr(kSpec)
                {
                    const index_t gr = kEp ? I : I / W, dr = kEp ? P : P / W; // rows of an expert
                    const index_t g0 = kEp ? 0 : r * (I / W), d0 = kEp ? 0 : r * (P / W);
                    typename SpecPf::Args p{};
                    p.route        = table;
                    p.w[0]         = {b.gate_q.as<uint8_t>(),
                                      long_index_t(I) * (P / 2),
                                      long_index_t(g0) * (P / 2),
                                      gr * (P / 2)};
                    p.w[1]         = {b.up_q.as<uint8_t>(),
                                      long_index_t(I) * (P / 2),
                                      long_index_t(g0) * (P / 2),
                                      gr * (P / 2)};
                    p.w[2]         = {b.down_q.as<uint8_t>(),
                                      long_index_t(P) * (I / 2),
                                      long_index_t(d0) * (I / 2),
                                      dr * (I / 2)};
                    p.num_arrays   = 3;
                    p.max_experts  = std::min<index_t>(L67_MOE_SPEC_PREFETCH, E);
                    p.expert_begin = 0;
                    p.expert_end   = E;
                    return p;
                }
                else
                    return typename Null::Args{};
            }();
            // L67_EP_LAYOUT: this rank's experts; `table` becomes its view (the active list) and
            // ids_local the routes' experts with -1 for another rank's.
            if constexpr(kEp)
                a7.local = {r * kEr, (r + 1) * kEr, b.ids_local.as<int32_t>()};
            // First pooled column of this rank's slice of the pooler and of the unpooler (the
            // whole of both with L67_EP_LAYOUT).
            const index_t p0 = kEp ? 0 : r * (P / W);
            // 9 pooler, N-sharded: columns [r P / W, +P / W) of p, written in place
            auto a8 = gemm_args(tag_bf16{},
                                b.h2.p,
                                H,
                                b.w_pool.as<bf16_t>() + size_t(p0) * H,
                                H,
                                b.p.as<bf16_t>() + p0,
                                P,
                                kPr,
                                H,
                                pool_splits,
                                b,
                                2);
            // 10 all-gather p (in place)
            const auto a9 = [&]() {
                if constexpr(kLocalMoe)
                    return typename Null::Args{};
                else
                    return typename S11::Args{ex_p.template view<kXW>(r, opt.spin),
                                              b.p.as<bf16_t>() + r * (P / W),
                                              P * 2,
                                              M,
                                              P / W * 2,
                                              b.p.p,
                                              long_index_t(P) * 2,
                                              long_index_t(P / W) * 2};
            }();
            // 11 pre_expert_norm + MXFP8
            typename PreExp::Args a10{};
            a10.in           = b.p.as<bf16_t>();
            a10.in_stride    = P;
            a10.w            = b.w_preexp.as<bf16_t>();
            a10.eps          = 1e-5f;
            a10.p_out        = b.pn.as<bf16_t>();
            a10.p_stride     = P;
            a10.q_out        = b.pq.p;
            a10.q_stride     = P;
            a10.scale_out    = b.ps.p;
            a10.scale_stride = P / 32;
            a10.M            = M;
            // 12 gate/up: this rank's I / W columns of z. L67_EP_LAYOUT: every column, for the
            // experts of this rank's active list (world 1 arguments).
            typename GateUp::Args a11{table,
                                      b.pq.as<fp8_t>(),
                                      b.ps.as<uint8_t>(),
                                      b.gate_q.as<ck_tile::pk_fp4_t>(),
                                      b.gate_s.as<uint8_t>(),
                                      b.up_q.as<ck_tile::pk_fp4_t>(),
                                      b.up_s.as<uint8_t>(),
                                      b.z.as<fp8_t>(),
                                      b.zs.as<uint8_t>(),
                                      I,
                                      I,
                                      kEp ? 0 : r * (I / W),
                                      kEp ? 0 : r,
                                      kEp ? 1 : W,
                                      {}};
            if constexpr(kFan) // z and its scales go to every rank's exchange
                a11.sink = typename ZSink::Args{ex_z.template view<kXW>(r, opt.spin), I / W};
            // 14 / 15 all-gather z (raw bytes, in place; fused: with its scales as the tags)
            const auto a12 = [&]() {
                if constexpr(kLocalMoe)
                    return typename Null::Args{};
                else if constexpr(kFan) // the take: z and, from the packets' tags, its scales
                    return typename ZTake::Args{ex_z.template view<kXW>(r, opt.spin),
                                                b.z.p,
                                                b.zs.as<uint8_t>(),
                                                R,
                                                I / W,
                                                table.topk_ids,
                                                table.num_experts};
                else if constexpr(kZTag) // zs is [R, I / 32] as z is [R, I]: byte o's tag at o / 32
                    return typename S14::Args{{ex_z.template view<kXW>(r, opt.spin),
                                               b.z.as<uint8_t>() + r * (I / W),
                                               I,
                                               R,
                                               I / W,
                                               b.z.p,
                                               long_index_t(I),
                                               long_index_t(I / W)},
                                              b.zs.as<uint8_t>() + r * (I / W / 32),
                                              I / 32,
                                              b.zs.as<uint8_t>()};
                else
                    return typename S14::Args{ex_z.template view<kXW>(r, opt.spin),
                                              b.z.as<uint8_t>() + r * (I / W),
                                              I,
                                              R,
                                              I / W,
                                              b.z.p,
                                              long_index_t(I),
                                              long_index_t(I / W)};
            }();
            const auto a13 = [&]() {
                if constexpr(!kZSplit)
                    return typename Null::Args{};
                else
                    return typename S15::Args{ex_zs.template view<kXW>(r, opt.spin),
                                              b.zs.as<uint8_t>() + r * (I / W / 32),
                                              I / 32,
                                              R,
                                              I / W / 32,
                                              b.zs.p,
                                              long_index_t(I / 32),
                                              long_index_t(I / W / 32)};
            }();
            // 16 / 17 (split z gather) the take halves: the same arguments as the pushes
            const auto a12t = [&]() {
                if constexpr(kZSplit)
                    return typename AgTake::Args{a12.x,
                                                 a12.in,
                                                 a12.in_stride,
                                                 a12.rows,
                                                 a12.shard_bytes,
                                                 a12.out,
                                                 a12.out_row_stride,
                                                 a12.out_rank_stride};
                else
                    return typename Null::Args{};
            }();
            const auto a13t = [&]() {
                if constexpr(kZSplit)
                    return typename AgTake::Args{a13.x,
                                                 a13.in,
                                                 a13.in_stride,
                                                 a13.rows,
                                                 a13.shard_bytes,
                                                 a13.out,
                                                 a13.out_row_stride,
                                                 a13.out_rank_stride};
                else
                    return typename Null::Args{};
            }();
            // 18 down: this rank's P / W columns of y, full K. L67_EP_LAYOUT: every column, for
            // this rank's experts.
            typename Down::Args a14{table,
                                    b.z.as<fp8_t>(),
                                    b.zs.as<uint8_t>(),
                                    b.down_q.as<ck_tile::pk_fp4_t>(),
                                    b.down_s.as<uint8_t>(),
                                    b.y.as<bf16_t>(),
                                    P,
                                    P,
                                    kEp ? 0 : r * (P / W),
                                    kEp ? 0 : r,
                                    kEp ? 1 : W,
                                    {}};
            if constexpr(kFan) // y goes to every rank's exchange
                a14.sink = typename YSink::Args{ex_y.template view<kXW>(r, opt.spin), P / W * 2};
            // 16 all-gather y (in place)
            const auto a15 = [&]() {
                if constexpr(kLocalMoe)
                    return typename Null::Args{};
                else if constexpr(kFan)
                    return typename YTake::Args{ex_y.template view<kXW>(r, opt.spin),
                                                b.y.p,
                                                nullptr,
                                                R,
                                                P / W * 2,
                                                table.topk_ids,
                                                table.num_experts};
                else if constexpr(kYScale) // with every route's post-expert norm scale
                    return typename AgYScale::Args{{ex_y.template view<kXW>(r, opt.spin),
                                                    b.y.as<bf16_t>() + r * (P / W),
                                                    P * 2,
                                                    R,
                                                    P / W * 2,
                                                    b.y.p,
                                                    long_index_t(P) * 2,
                                                    long_index_t(P / W) * 2},
                                                   b.w_postexp.as<bf16_t>(),
                                                   b.ysc.as<float>(),
                                                   1e-8f};
                else
                    return typename AgBf16::Args{ex_y.template view<kXW>(r, opt.spin),
                                                 b.y.as<bf16_t>() + r * (P / W),
                                                 P * 2,
                                                 R,
                                                 P / W * 2,
                                                 b.y.p,
                                                 long_index_t(P) * 2,
                                                 long_index_t(P / W) * 2};
            }();
            // 17 combine (replicated). L67_EP_LAYOUT: this rank's routes only (ids_local is -1
            // for the others), into its fp32 partial.
            const auto a16 = [&]() {
                if constexpr(kYScale) // column tiles; the routes' scales come from y's gather
                    return typename CombineTiles::Args{table,
                                                       b.y.as<bf16_t>(),
                                                       b.w_postexp.as<bf16_t>(),
                                                       b.ysc.as<float>(),
                                                       b.acc.as<bf16_t>()};
                else
                {
                    typename Combine::Args a{
                        table, b.y.as<bf16_t>(), b.w_postexp.as<bf16_t>(), nullptr, 1e-8f};
                    if constexpr(kEp)
                    {
                        a.route.topk_ids = b.ids_local.as<int32_t>();
                        a.out            = b.accp.as<float>();
                    }
                    else
                    {
                        a.out = b.acc.as<bf16_t>();
                    }
                    return a;
                }
            }();
            // (L67_EP_LAYOUT) all-reduce of the ranks' partials -> acc, complete on every rank
            [[maybe_unused]] const auto a16r = [&]() {
                if constexpr(kEp)
                    return typename ArAcc::Args{ex_acc.template view<kXW>(r, opt.spin),
                                                b.accp.as<float>(),
                                                P,
                                                M,
                                                P,
                                                {b.acc.as<bf16_t>(), P}};
                else
                    return typename Null::Args{};
            }();
            // 18 unpooler: this rank's K slice (L67_EP_LAYOUT: the whole K, the complete output)
            auto a17 = gemm_args(tag_f32{},
                                 b.acc.as<bf16_t>() + p0,
                                 P,
                                 b.w_unpool.as<bf16_t>() + p0,
                                 P,
                                 b.upart.p,
                                 H,
                                 H,
                                 kPr,
                                 unp_splits,
                                 b,
                                 3);
            // 19 all-reduce; post_feedforward InputScaledRMSNorm + residual gate (its epilogue, or
            // stage 20 on the reduced sum)
            typename PostFf::Args n18{};
            n18.first_w                     = b.w_postff.as<bf16_t>();
            n18.first_eps                   = 1e-8f;
            n18.gate_alpha                  = b.a_ffn.as<float>();
            n18.gate_beta                   = b.b_ffn.as<float>();
            n18.residual                    = b.x1.as<bf16_t>();
            n18.residual_stride             = H;
            n18.x_out                       = b.out.as<bf16_t>();
            n18.x_stride                    = H;
            n18.next_w                      = nullptr;
            n18.next_eps                    = 1e-5f;
            n18.h_out                       = nullptr;
            n18.h_stride                    = H;
            n18.M                           = M;
            [[maybe_unused]] const auto a18 = [&]() {
                if constexpr(kSolo)
                {
                    auto n       = n18;
                    n.in[0]      = b.upart.as<float>();
                    n.num_inputs = 1;
                    n.in_stride  = H;
                    return n;
                }
                else if constexpr(kHier)
                    return typename ArTile::Args{ex_ar2p.template view<kXW>(r, opt.spin),
                                                 b.upart.as<float>(),
                                                 H,
                                                 M,
                                                 H,
                                                 {b.upair.as<float>(), H}};
                else if constexpr(kTiled)
                    return typename ArTile::Args{ex_ar2.template view<kXW>(r, opt.spin),
                                                 b.upart.as<float>(),
                                                 H,
                                                 M,
                                                 H,
                                                 {b.usum.as<float>(), H}};
                else
                    return typename ArFfn::Args{
                        ex_ar2.template view<kXW>(r, opt.spin), b.upart.as<float>(), H, M, H, n18};
            }();
            const auto a18x = [&]() {
                if constexpr(kHier && !kEp)
                    return typename ArTile::Args{ex_ar2x.template view<kXW>(r, opt.spin),
                                                 b.upair.as<float>(),
                                                 H,
                                                 M,
                                                 H,
                                                 {b.usum.as<float>(), H}};
                else
                    return typename Null::Args{};
            }();
            const auto a18n = [&]() {
                if constexpr(kEp)
                {
                    auto n       = n18; // on the whole unpooler's output
                    n.in[0]      = b.upart.as<float>();
                    n.num_inputs = 1;
                    n.in_stride  = H;
                    return n;
                }
                else if constexpr(kTiled)
                {
                    auto n       = n18;
                    n.in[0]      = b.usum.as<float>();
                    n.num_inputs = 1;
                    n.in_stride  = H;
                    return n;
                }
                else
                    return typename Null::Args{};
            }();

            // 9b the route table of the router's rows: the router's arguments again
            const auto a7s = [&]() {
                if constexpr(kRouterRows)
                    return a7;
                else
                    return typename Null::Args{};
            }();

            if constexpr(kEp)
                return typename MK::ArgsTuple{a0,   a1,  a2n, a3,  a4,   a5,  a5x,  a5n, a6,
                                              a7,   a7s, a8,  a9,  a10,  a11, a12,  a13, a12t,
                                              a13t, a14, a15, a16, a16r, a17, a18x, a18n};
            else
                return typename MK::ArgsTuple{a0,   a1,  a2n, a3,  a4,  a5,  a5x,  a5n, a6,
                                              a7,   a7s, a8,  a9,  a10, a11, a12,  a13, a12t,
                                              a13t, a14, a15, a16, a17, a18, a18x, a18n};
        };

        std::vector<hipStream_t> streams(W);
        std::vector<typename MK::Kargs> kargs;
        index_t max_work = 1;
        for(int r = 0; r < W; ++r)
        {
            L67_HIP_CHECK(hipSetDevice(r));
            L67_HIP_CHECK(hipStreamCreateWithFlags(&streams[r], hipStreamNonBlocking));
            const auto args = make_args(r);
            rk[r].counters.alloc(r, size_t(MK::NumCounters(args)) * 4);
            rk[r].counters.fill(0);
            kargs.push_back(MK::MakeKargs(args, rk[r].counters.as<uint32_t>()));
            if(rwg > 0)
            {
                auto& k = kargs.back();
                MK::SetWorkgroups(k, MK::template kStageIndex<stage::router_gemm>, 0, rwg);
                MK::SetWorkgroups(k, MK::template kStageIndex<stage::router_topk>, 0, rwg);
                if constexpr(kRouterRows)
                    MK::SetWorkgroups(k, MK::template kStageIndex<stage::router_scan>, 0, rwg);
                MK::SetWorkgroups(k, MK::template kStageIndex<stage::pooler>, rwg, pool_grid);
                MK::SetWorkgroups(k, MK::template kStageIndex<stage::ag_p>, rwg, pool_grid);
                MK::SetWorkgroups(
                    k, MK::template kStageIndex<stage::pre_exp_quant>, rwg, pool_grid);
            }
            if constexpr(kSpec)
            {
                // The prefetch runs on the workgroups that have no attention item (items are
                // dealt from workgroup 0 up).
                const index_t busy = std::min<index_t>(attn_tiles * attn_splits, grid / 2);
                MK::SetWorkgroups(
                    kargs.back(), MK::template kStageIndex<stage::qkv_rowops>, busy, grid - busy);
            }
            bool ok = true;
            ck_tile::static_for<0, MK::kNumStages, 1>{}([&](auto i) {
                using Ph      = typename MK::template phase_t<i.value>;
                const auto& a = args.at(ck_tile::number<i.value>{});
                if(!Ph::IsSupportedArgument(a))
                {
                    std::printf("stage %d (%s): arguments not supported\n",
                                int(i.value),
                                kStageNames[i.value]);
                    ok = false;
                }
                max_work = std::max<index_t>(max_work, Ph::NumWork(a));
            });
            if(!ok || !MK::IsSupportedArgument(kargs.back()))
                return 2;
        }

        RunInfo& info      = out.info;
        info.grid          = grid;
        info.ep            = kEp;
        info.resident      = resident;
        info.lds           = MK::kSmemSize;
        info.stages        = MK::kNumStages;
        info.max_work      = max_work;
        info.qkvg_splits   = qkvg_splits;
        info.o_splits      = o_splits;
        info.pool_splits   = pool_splits;
        info.unpool_splits = unp_splits;
        info.router_splits = r_splits;
        info.router_wgs    = rwg;
        info.attn_splits   = attn_splits;

        auto launch_all = [&]() {
            for(int r = 0; r < W; ++r)
            {
                L67_HIP_CHECK(hipSetDevice(r));
                MK::Launch(streams[r], grid, kargs[r]);
                L67_HIP_CHECK(hipGetLastError());
            }
        };
        auto sync_all = [&]() {
            for(int r = 0; r < W; ++r)
            {
                L67_HIP_CHECK(hipSetDevice(r));
                L67_HIP_CHECK(hipStreamSynchronize(streams[r]));
            }
        };
        auto poison = [&]() {
            for(int r = 0; r < W; ++r)
            {
                Rank& b = rk[r];
                for(DevBuf* p :
                    {&b.h,      &b.qkvg,       &b.q,        &b.o,      &b.opart, &b.x1,
                     &b.h2,     &b.logits,     &b.topk_ids, &b.topk_w, &b.count, &b.routes,
                     &b.active, &b.num_active, &b.p,        &b.pn,     &b.pq,    &b.ps,
                     &b.z,      &b.zs,         &b.y,        &b.acc,    &b.upart, &b.out})
                    p->fill(0xFF);
                if constexpr(kYScale)
                    b.ysc.fill(0xFF);
                if constexpr(kTiled)
                {
                    b.osum.fill(0xFF);
                    b.usum.fill(0xFF);
                }
                if constexpr(kHier)
                {
                    b.opair.fill(0xFF);
                    b.upair.fill(0xFF);
                }
                if constexpr(kEp)
                {
                    b.accp.fill(0xFF);
                    b.ids_local.fill(0xFF);
                }
            }
            for(int r = 0; r < W; ++r)
            {
                L67_HIP_CHECK(hipSetDevice(r));
                L67_HIP_CHECK(hipDeviceSynchronize());
            }
        };
        auto dump = [&](int r, RankDump& o) {
            Rank& b  = rk[r];
            o.h      = b.h.download<typename decltype(o.h)::value_type>(size_t(M) * H);
            o.qkvg   = b.qkvg.download<typename decltype(o.qkvg)::value_type>(size_t(M) * NQkvgR);
            o.q      = b.q.download<typename decltype(o.q)::value_type>(size_t(M) * QHr * kHeadDim);
            o.kcache = b.kcache.download<typename decltype(o.kcache)::value_type>(kv_bytes);
            o.vcache = b.vcache.download<typename decltype(o.vcache)::value_type>(kv_bytes);
            o.o      = b.o.download<typename decltype(o.o)::value_type>(size_t(M) * QHr * kHeadDim);
            o.opart  = b.opart.download<typename decltype(o.opart)::value_type>(size_t(M) * H);
            o.x1     = b.x1.download<typename decltype(o.x1)::value_type>(size_t(M) * H);
            o.h2     = b.h2.download<typename decltype(o.h2)::value_type>(size_t(M) * H);
            o.logits = b.logits.download<typename decltype(o.logits)::value_type>(size_t(M) * E);
            o.topk_ids = b.topk_ids.download<typename decltype(o.topk_ids)::value_type>(size_t(R));
            o.topk_w   = b.topk_w.download<typename decltype(o.topk_w)::value_type>(size_t(R));
            o.count    = b.count.download<typename decltype(o.count)::value_type>(size_t(E));
            o.routes   = b.routes.download<typename decltype(o.routes)::value_type>(size_t(E) * M);
            o.active   = b.active.download<typename decltype(o.active)::value_type>(size_t(E));
            o.num_active = b.num_active.download<typename decltype(o.num_active)::value_type>(1);
            o.p          = b.p.download<typename decltype(o.p)::value_type>(size_t(M) * P);
            o.pn         = b.pn.download<typename decltype(o.pn)::value_type>(size_t(M) * P);
            o.pq         = b.pq.download<typename decltype(o.pq)::value_type>(size_t(M) * P);
            o.ps         = b.ps.download<typename decltype(o.ps)::value_type>(size_t(M) * (P / 32));
            o.z          = b.z.download<typename decltype(o.z)::value_type>(size_t(R) * I);
            o.zs         = b.zs.download<typename decltype(o.zs)::value_type>(size_t(R) * (I / 32));
            o.y          = b.y.download<typename decltype(o.y)::value_type>(size_t(R) * P);
            o.acc        = b.acc.download<typename decltype(o.acc)::value_type>(size_t(M) * P);
            o.upart      = b.upart.download<typename decltype(o.upart)::value_type>(size_t(M) * H);
            o.out        = b.out.download<typename decltype(o.out)::value_type>(size_t(M) * H);
            if constexpr(kEp)
            {
                o.accp = b.accp.download<typename decltype(o.accp)::value_type>(size_t(M) * P);
                o.ids_local =
                    b.ids_local.download<typename decltype(o.ids_local)::value_type>(size_t(R));
            }
        };
        // Bytes a replay must reproduce: every activation, and the KV cache (new slots rewritten
        // with the same values; context untouched).
        auto same = [](const RankDump& a, const RankDump& b) -> bool {
            return a.h == b.h && a.qkvg == b.qkvg && a.q == b.q && a.kcache == b.kcache &&
                   a.vcache == b.vcache && a.o == b.o && a.opart == b.opart && a.x1 == b.x1 &&
                   a.h2 == b.h2 && a.logits == b.logits && a.topk_ids == b.topk_ids &&
                   a.topk_w == b.topk_w && a.count == b.count && a.active == b.active &&
                   a.num_active == b.num_active && a.p == b.p && a.pn == b.pn && a.pq == b.pq &&
                   a.ps == b.ps && a.z == b.z && a.zs == b.zs && a.y == b.y && a.acc == b.acc &&
                   a.upart == b.upart && a.out == b.out && a.accp == b.accp &&
                   a.ids_local == b.ids_local;
        };

        out.ranks.assign(W, RankDump{});
        for(int l = 0; l < opt.launches; ++l)
        {
            if(opt.poison)
                poison();
            const auto t0 = std::chrono::steady_clock::now();
            launch_all();
            sync_all();
            const double us =
                std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0)
                    .count();
            for(int r = 0; r < W; ++r)
            {
                RankDump cur;
                dump(r, cur);
                if(l == 0)
                {
                    out.ranks[r]             = std::move(cur);
                    out.ranks[r].kcache_init = rk[r].kcache0;
                    out.ranks[r].vcache_init = rk[r].vcache0;
                }
                else if(!same(cur, out.ranks[r]))
                {
                    ++info.replay_mismatches;
                    std::printf("  launch %d rank %d: outputs differ from launch 0:", l, r);
#define L67_DIFF(f)             \
    if(cur.f != out.ranks[r].f) \
        std::printf(" %s", #f);
                    L67_DIFF(h)
                    L67_DIFF(qkvg)
                    L67_DIFF(q)
                    L67_DIFF(kcache)
                    L67_DIFF(vcache)
                    L67_DIFF(o)
                    L67_DIFF(opart)
                    L67_DIFF(x1)
                    L67_DIFF(h2)
                    L67_DIFF(logits)
                    L67_DIFF(topk_ids)
                    L67_DIFF(topk_w)
                    L67_DIFF(count)
                    L67_DIFF(active)
                    L67_DIFF(num_active)
                    L67_DIFF(p)
                    L67_DIFF(pn)
                    L67_DIFF(pq)
                    L67_DIFF(ps)
                    L67_DIFF(z)
                    L67_DIFF(zs)
                    L67_DIFF(y)
                    L67_DIFF(acc)
                    L67_DIFF(upart)
                    L67_DIFF(out)
#undef L67_DIFF
                    std::printf("\n");
                }
            }
            std::printf("  launch %d done (%.0f us host wall incl. sync)\n", l, us);
        }

        // From here on (timed and traced launches) the qkvg epilogue no longer stores the raw q / k
        // / v columns; the buffer keeps the identical values of the last validated launch.
        for(int r = 0; r < W; ++r)
            kargs[r]
                .args.at(ck_tile::number<MK::template kStageIndex<stage::qkvg>>{})
                .epi.debug_qkvg = 0;

        // Timing: back-to-back launches, no host sync and no poisoning in between.
        if(opt.repeat > 0)
        {
            std::vector<hipEvent_t> e0(W), e1(W);
            for(int r = 0; r < W; ++r)
            {
                L67_HIP_CHECK(hipSetDevice(r));
                L67_HIP_CHECK(hipEventCreate(&e0[r]));
                L67_HIP_CHECK(hipEventCreate(&e1[r]));
            }
            for(int r = 0; r < W; ++r)
            {
                L67_HIP_CHECK(hipSetDevice(r));
                L67_HIP_CHECK(hipEventRecord(e0[r], streams[r]));
            }
            for(int i = 0; i < opt.repeat; ++i)
                launch_all();
            for(int r = 0; r < W; ++r)
            {
                L67_HIP_CHECK(hipSetDevice(r));
                L67_HIP_CHECK(hipEventRecord(e1[r], streams[r]));
            }
            float worst = 0;
            for(int r = 0; r < W; ++r)
            {
                L67_HIP_CHECK(hipSetDevice(r));
                L67_HIP_CHECK(hipEventSynchronize(e1[r]));
                float ms = 0;
                L67_HIP_CHECK(hipEventElapsedTime(&ms, e0[r], e1[r]));
                worst = std::max(worst, ms);
                L67_HIP_CHECK(hipEventDestroy(e0[r]));
                L67_HIP_CHECK(hipEventDestroy(e1[r]));
            }
            info.us_per_launch = 1e3 * worst / opt.repeat;
            // The replayed launches must still give launch 0's bytes.
            for(int r = 0; r < W; ++r)
            {
                RankDump cur;
                dump(r, cur);
                if(!same(cur, out.ranks[r]))
                {
                    ++info.replay_mismatches;
                    std::printf(
                        "  after %d timed launches rank %d: outputs differ\n", opt.repeat, r);
                }
            }
        }

        // Stage trace: opt.trace more launches with Kargs::trace set; report the last one.
        if(opt.trace > 0)
        {
            const index_t words = MK::TraceWords();
            std::vector<DevBuf> tb;
            for(int r = 0; r < W; ++r)
            {
                tb.emplace_back(r, size_t(grid) * words * 8);
                tb.back().fill(0);
                kargs[r].trace = tb.back().as<uint64_t>();
                // hipMemset runs on the null stream; the launches use non-blocking streams.
                L67_HIP_CHECK(hipDeviceSynchronize());
            }
            for(int i = 0; i < opt.trace; ++i)
                launch_all();
            sync_all();
            int khz = 0;
            L67_HIP_CHECK(hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, 0));
            const double tick_us = 1e3 / khz;
            // -trace_dump: the raw words of every rank and workgroup (megakernel.hpp, stage trace),
            // for script/megakernel_stage_latency.py.
            std::FILE* trace_file = nullptr;
            if(!opt.trace_dump.empty())
            {
                trace_file = std::fopen(opt.trace_dump.c_str(), "w");
                if(trace_file == nullptr)
                    throw std::runtime_error("cannot write " + opt.trace_dump);
                std::fprintf(trace_file,
                             "{\"format\": 1, \"world\": %d, \"grid\": %d, \"words\": %d, "
                             "\"item_marks\": %d, \"tick_us\": %.9g,\n \"stages\": [",
                             W,
                             int(grid),
                             int(words),
                             LayerPolicy::kTraceItems ? 1 : 0,
                             tick_us);
                for(index_t s = 0; s < MK::kNumStages; ++s)
                    std::fprintf(trace_file, "%s\"%s\"", s ? ", " : "", kStageNames[s]);
                std::fprintf(trace_file, "],\n \"wg_first\": [");
                for(index_t s = 0; s < MK::kNumStages; ++s)
                    std::fprintf(trace_file, "%s%d", s ? ", " : "", int(kargs[0].wg_first[s]));
                std::fprintf(trace_file, "],\n \"wg_count\": [");
                for(index_t s = 0; s < MK::kNumStages; ++s)
                    std::fprintf(trace_file, "%s%d", s ? ", " : "", int(kargs[0].wg_count[s]));
                std::fprintf(trace_file, "],\n \"ranks\": [");
            }
            for(int r = 0; r < W; ++r)
            {
                kargs[r].trace = nullptr;
                const auto t   = tb[r].download<uint64_t>(size_t(grid) * words);
                if(trace_file != nullptr)
                {
                    std::fprintf(trace_file, "%s\n  [", r ? "," : "");
                    for(size_t i = 0; i < t.size(); ++i)
                        std::fprintf(trace_file,
                                     "%s%llu",
                                     i ? "," : "",
                                     static_cast<unsigned long long>(t[i]));
                    std::fprintf(trace_file, "]");
                }
                uint64_t t0 = ~0ull;
                for(index_t b = 0; b < grid; ++b)
                    t0 = std::min(t0, t[size_t(b) * words]);
                std::printf("stage trace rank %d (last of %d launches, us from the first "
                            "workgroup's entry; max/mean over %d workgroups)\n",
                            r,
                            opt.trace,
                            grid);
                std::printf("  %-2s %-14s %8s %9s %8s %9s %9s %9s\n",
                            "#",
                            "stage",
                            "items",
                            "end max",
                            "delta",
                            "end mean",
                            "wait mean",
                            "busy mean");
                double prev_max = 0;
                for(index_t s = 0; s < MK::kNumStages; ++s)
                {
                    double emax = 0, esum = 0, wsum = 0, bsum = 0;
                    uint64_t items = 0;
                    for(index_t b = 0; b < grid; ++b)
                    {
                        const uint64_t* tw = &t[size_t(b) * words];
                        const double e     = double(tw[1 + 3 * s] - t0) * tick_us;
                        const double p =
                            double((s == 0 ? tw[0] : tw[1 + 3 * (s - 1)]) - t0) * tick_us;
                        const double wt = double(tw[2 + 3 * s]) * tick_us;
                        emax            = std::max(emax, e);
                        esum += e;
                        wsum += wt;
                        bsum += (e - p) - wt;
                        items += tw[3 + 3 * s];
                    }
                    std::printf("  %-2d %-14s %8llu %9.1f %8.1f %9.1f %9.1f %9.1f\n",
                                int(s),
                                kStageNames[s],
                                static_cast<unsigned long long>(items),
                                emax,
                                emax - prev_max,
                                esum / grid,
                                wsum / grid,
                                bsum / grid);
                    prev_max = emax;
                }
            }
            if(trace_file != nullptr)
            {
                std::fprintf(trace_file, "\n ]}\n");
                std::fclose(trace_file);
                std::printf("stage trace written to %s\n", opt.trace_dump.c_str());
            }
        }

        const uint32_t expect =
            static_cast<uint32_t>(opt.launches + std::max(0, opt.repeat) + std::max(0, opt.trace));
        for(int r = 0; r < W; ++r)
        {
            uint32_t e = 0;
            L67_HIP_CHECK(hipSetDevice(r));
            L67_HIP_CHECK(hipMemcpy(&e, rk[r].counters.p, 4, hipMemcpyDeviceToHost));
            if(e != expect)
            {
                std::printf("  rank %d: device epoch %u, expected %u\n", r, e, expect);
                ++info.epoch_errors;
            }
            L67_HIP_CHECK(hipStreamDestroy(streams[r]));
        }
        return 0;
    }
};

} // namespace layer67

#define LAYER67_CAT2(a, b) a##b
#define LAYER67_CAT(a, b) LAYER67_CAT2(a, b)
