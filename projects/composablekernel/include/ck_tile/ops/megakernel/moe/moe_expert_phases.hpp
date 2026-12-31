// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <type_traits>

#include "ck_tile/core.hpp"
#include "ck_tile/ops/megakernel/megakernel_sync.hpp"
#include "ck_tile/ops/megakernel/moe/mx_expert_gemv.hpp"
#include "ck_tile/ops/megakernel/moe/route_table.hpp"

#ifndef CK_TILE_MOE_TS
#define CK_TILE_MOE_TS(i)
#endif
#ifndef CK_TILE_MOE_PF
#define CK_TILE_MOE_PF 0
#endif

namespace ck_tile {

/// @file
/// MoE expert phases at decode M (8-64 rows, top-k 8), MXFP4 experts, A8W4 (MX fp8 activations):
///   MoeGateUpPhase   z[route]  = mxfp8(silu(p[row] @ gate[e]^T) * (p[row] @ up[e]^T))
///   MoeDownPhase     y[route]  = bf16(z[route] @ down[e]^T)
///   MoeCombinePhase  acc[row]  = sum_slot w * InputScaledRMSNorm(y[route])
/// with route = row * top_k + slot and e = topk_ids[route] (see moe_route_table).
///
/// Tensor parallelism (rank of world): both GEMMs are split on N. A rank computes columns
/// [rank * N / world, +N / world) of z (gate/up) and of y (down) and writes them at those columns
/// of full-width z / y buffers; the all-gathers that fill in the other ranks' columns are not part
/// of these phases (TODO(item 2)). With world = 1 the phases chain on one GPU.
///
/// Work items: (a, tile), a-major, where a indexes route.active[] and tile is an N tile of the
/// rank's slice. The number of active experts is only known on the device, so NumWork() is the
/// bound max_active * tiles; ActiveWork() (the megakernel's runtime work count) gives the real
/// items, num_active * tiles, and the megakernel skips the rest without running or signalling
/// them one by one (it credits their counter slots, which keeps every slot's per-launch count
/// constant). Run() still returns at once for an item with a >= num_active.
///
/// Counter slots are active-expert indices (kSlotRows = 1 "row" = one active expert), so the
/// down phase waits for exactly its expert's z with after_rows<gate/up stage>: its RowRange() of
/// item (a, tile) is [a, a + 1). The combine phase waits after_all on the down phase (one slot).
///
/// Within a work item: kTileN output features, kBlockSize_ / 32 waves = (kTileN / 16) row strips x
/// kKSplit K ranges. Each wave streams 16 weight rows x K / kKSplit, partial sums are reduced in
/// LDS, and the epilogue threads (one per token and 8 features) finish the tile. Tokens go in
/// groups of expert_gemv_tile::kTokGroup: 16 (the WMMA N), or the CK_TILE_MOE_TOK_LDS tokens
/// whose rows the workgroup keeps in LDS. An expert with more routes streams its weights once
/// per group (with 4 a group: 1 active expert in 4,000 at M 16 and 1 in 17 at M 64 under uniform
/// routing).

namespace moe_mx {

/// Shared tile logic of the two expert GEMM phases.
template <typename ActType_,
          index_t kNumMats_,
          index_t kK_,
          index_t kTileN_,
          index_t kKSplit_,
          index_t kBlockSize_>
struct expert_gemv_tile
{
    static constexpr index_t kK       = kK_;
    using ActType                     = ActType_;
    static constexpr index_t kNumMats = kNumMats_;
    static constexpr index_t kTileN   = kTileN_;
    static constexpr index_t kKSplit  = kKSplit_;
    static constexpr index_t kThreads = kBlockSize_; // threads on the device (wave32)
    static constexpr index_t kWaves   = kThreads / 32;
    /// Megakernel contract: waves * get_warp_size() of the compile pass (the host pass sees
    /// 64-lane waves and launches kBlockSize / get_warp_size() waves). Device code uses kThreads.
    static constexpr index_t kBlockSize = kWaves * get_warp_size();
    static constexpr index_t kStrips    = kTileN / kWaveRows;

    static_assert(kTileN % kScaleBlock == 0, "an N tile must hold whole requant blocks");
    static_assert(kStrips * kKSplit == kWaves, "waves = row strips x K splits");
    static_assert(2 * kTileN <= kThreads, "one epilogue thread per token and 8 features");
    static_assert(kK % (kKSplit * kWindowK) == 0, "whole windows per wave");
    static constexpr index_t kKPerWave = kK / kKSplit;

    // Partial sums [kKSplit][kNumMats][kTileN][kTokStride], padded against bank conflicts.
    static constexpr index_t kTokStride = kWaveTokens + 1;
    static constexpr index_t kRedFloats = kKSplit * kNumMats * kTileN * kTokStride;

    using Wave = mx_gemv_wave<ActType, kNumMats>;

    // Tokens of one pass over the weights: the WMMA's 16 columns, or the tokens whose rows the
    // workgroup keeps in LDS (CK_TILE_MOE_TOK_LDS).
    static constexpr bool kTokLds      = CK_TILE_MOE_TDM != 0 && CK_TILE_MOE_TOK_LDS > 0;
    static constexpr index_t kTokGroup = kTokLds ? CK_TILE_MOE_TOK_LDS : kWaveTokens;
    static_assert(CK_TILE_MOE_TOK_LDS == 0 || CK_TILE_MOE_TDM != 0,
                  "CK_TILE_MOE_TOK_LDS needs CK_TILE_MOE_TDM");
    static_assert(kTokGroup >= 1 && kTokGroup <= kWaveTokens);

    // LDS: the partial sums, then (CK_TILE_MOE_TDM) one weight ring per wave, then
    // (CK_TILE_MOE_TOK_LDS) the token block: kTokGroup token rows and their scale rows.
    static constexpr index_t kRingOffset    = (kRedFloats * sizeof(float) + 15) / 16 * 16;
    static constexpr index_t kRingBytes     = Wave::template kTdmRingBytes<kKPerWave>;
    static constexpr index_t kTokOffset     = kRingOffset + kWaves * kRingBytes;
    static constexpr index_t kTokRowPitch   = Wave::template kTokRowPitch<kK>;
    static constexpr index_t kTokScaleOff   = kTokGroup * kTokRowPitch;
    static constexpr index_t kTokScalePitch = Wave::template kTokScalePitch<kK>;
    static constexpr index_t kTokBytes      = Wave::template kTokBlockBytes<kK, kTokGroup>;
    static_assert(kTokOffset % 16 == 0 && kTokRowPitch % 16 == 0 && kTokScalePitch % 16 == 0);

    CK_TILE_HOST_DEVICE static constexpr index_t GetSmemSize()
    {
        return !CK_TILE_MOE_TDM ? kRedFloats * sizeof(float)
                                : kTokOffset + (kTokLds ? kTokBytes : 0);
    }

    /// Copies the rows of tokens [g0, g0 + n) of @p x ([., K] bytes) and of @p xs ([., K / 32])
    /// into the workgroup's token block @p tok, row t = token g0 + t (CK_TILE_MOE_TOK_LDS).
    /// Every wave copies its 1 / kWaves of each row, 16 bytes a lane and load; wave t % kWaves
    /// also copies the scales of row t. All loads are issued before the first store, so the
    /// copy costs one round trip to the tokens however many there are. Ends with a workgroup
    /// barrier: every wave then reads what the others wrote.
    template <typename XRowOf>
    CK_TILE_DEVICE static void StageTokens(const uint8_t* x,
                                           const uint8_t* xs,
                                           index_t g0,
                                           index_t n,
                                           const XRowOf& x_row_of,
                                           CK_TILE_LDS_ADDR char* tok)
    {
        constexpr index_t kChunk      = 16; // bytes a lane moves per load
        constexpr index_t kWaveChunks = kK / kWaves / kChunk;
        constexpr index_t kLoads      = (kWaveChunks + 31) / 32;
        constexpr index_t kSChunks    = kK / kScaleBlock / kChunk;
        static_assert(kK % (kWaves * kChunk) == 0, "whole 16-byte chunks per wave");
        static_assert(kK % (kScaleBlock * kChunk) == 0 && kSChunks <= 32,
                      "a row's scales are whole 16-byte chunks of one wave");
        const index_t wave = amd_wave_read_first_lane(static_cast<index_t>(threadIdx.x) / 32);
        const index_t lane = static_cast<index_t>(__lane_id());

        int32x4_t v[kTokGroup][kLoads];
        int32x4_t s[kTokGroup];
        static_for<0, kTokGroup, 1>{}([&](auto t) {
            if(t.value < n)
            {
                const long_index_t r = amd_wave_read_first_lane(x_row_of(g0 + t.value));
                static_for<0, kLoads, 1>{}([&](auto i) {
                    const index_t c = i.value * 32 + lane; // chunk of this wave's share
                    if(kWaveChunks % 32 == 0 || c < kWaveChunks)
                        v[t.value][i.value] = *reinterpret_cast<const int32x4_t*>(
                            x + r * kK + (wave * kWaveChunks + c) * kChunk);
                });
                if(wave == t.value % kWaves && lane < kSChunks)
                    s[t.value] = *reinterpret_cast<const int32x4_t*>(xs + r * (kK / kScaleBlock) +
                                                                     lane * kChunk);
            }
        });
        static_for<0, kTokGroup, 1>{}([&](auto t) {
            if(t.value < n)
            {
                static_for<0, kLoads, 1>{}([&](auto i) {
                    const index_t c = i.value * 32 + lane;
                    if(kWaveChunks % 32 == 0 || c < kWaveChunks)
                        *reinterpret_cast<CK_TILE_LDS_ADDR int32x4_t*>(
                            tok + t.value * kTokRowPitch + (wave * kWaveChunks + c) * kChunk) =
                            v[t.value][i.value];
                });
                if(wave == t.value % kWaves && lane < kSChunks)
                    *reinterpret_cast<CK_TILE_LDS_ADDR int32x4_t*>(
                        tok + kTokScaleOff + t.value * kTokScalePitch + lane * kChunk) = s[t.value];
            }
        });
        __syncthreads();
    }

    /// What a workgroup streams after the current tile (CK_TILE_MOE_TDM): the weights of its next
    /// work item, whose first loads then overlap this tile's epilogue.
    struct NextTile
    {
        bool started = false; // the previous Accumulate already started this tile's stream
        bool valid   = false; // start the stream of w / ws from row w_row0 before returning
        const uint8_t* w[kNumMats];
        const uint8_t* ws[kNumMats];
        index_t w_row0 = 0;
    };

    /// Streams the tile's weights against token group [g0, g0 + kTokGroup) and leaves the
    /// partial sums in LDS. @p x_row_of maps a token index (< cnt) to its activation row.
    template <typename XRowOf>
    CK_TILE_DEVICE static void Accumulate(const uint8_t* const (&w)[kNumMats],
                                          const uint8_t* const (&ws)[kNumMats],
                                          index_t w_row0,
                                          const uint8_t* x,
                                          const uint8_t* xs,
                                          index_t g0,
                                          index_t cnt,
                                          const XRowOf& x_row_of,
                                          float* red,
                                          [[maybe_unused]] const NextTile& next = NextTile{})
    {
        const index_t wave  = amd_wave_read_first_lane(static_cast<index_t>(threadIdx.x) / 32);
        const index_t lane  = static_cast<index_t>(__lane_id());
        const index_t strip = wave % kStrips;
        const index_t q     = wave / kStrips;
        constexpr index_t K = kK;

        const index_t row = w_row0 + strip * kWaveRows + lane % kWaveRows;
        const uint8_t* w_row[kNumMats];
        const uint8_t* ws_row[kNumMats];
        static_for<0, kNumMats, 1>{}([&](auto m) {
            w_row[m]  = w[m] + static_cast<long_index_t>(row) * (K / 2);
            ws_row[m] = ws[m] + static_cast<long_index_t>(row) * (K / kScaleBlock);
        });

        // The wave's whole weight range (and scales) into L2 first: the register pipeline keeps
        // only one window of loads in flight, so without this every window pays the full HBM
        // latency. Lane half h takes the 128-byte lines h, h + 2, ... of its row.
        if(CK_TILE_MOE_PF && g0 == 0)
        {
            constexpr index_t kLineBytes = 128;
            constexpr index_t kRowBytes  = kKPerWave / 2;
            static_for<0, kNumMats, 1>{}([&](auto m) {
                const uint8_t* src = w_row[m] + q * kRowBytes;
                static_for<0, kRowBytes / kLineBytes / 2, 1>{}([&](auto i) {
                    amd_global_prefetch(src + (2 * i + lane / kWaveRows) * kLineBytes);
                });
                if(lane < kWaveRows)
                    amd_global_prefetch(ws_row[m] + q * (kKPerWave / kScaleBlock));
            });
        }

        const index_t col  = lane % kWaveTokens; // WMMA column of this lane
        const index_t tok  = g0 + col;
        const bool x_valid = col < kTokGroup && tok < cnt;

        fp32x8_t acc[kNumMats];
        static_for<0, kNumMats, 1>{}([&](auto m) { acc[m] = fp32x8_t{0}; });
#if CK_TILE_MOE_TDM
        {
            const index_t tile_row0 = w_row0 + strip * kWaveRows;
            const index_t next_row0 = next.w_row0 + strip * kWaveRows;
            const uint8_t* w_tile[kNumMats];
            const uint8_t* ws_tile[kNumMats];
            const uint8_t* nw_tile[kNumMats];
            const uint8_t* nws_tile[kNumMats];
            static_for<0, kNumMats, 1>{}([&](auto m) {
                w_tile[m]  = w[m] + static_cast<long_index_t>(tile_row0) * (K / 2);
                ws_tile[m] = ws[m] + static_cast<long_index_t>(tile_row0) * (K / kScaleBlock);
                nw_tile[m] = next.valid ? next.w[m] + static_cast<long_index_t>(next_row0) * (K / 2)
                                        : w_tile[m];
                nws_tile[m] = next.valid ? next.ws[m] + static_cast<long_index_t>(next_row0) *
                                                            (K / kScaleBlock)
                                         : ws_tile[m];
            });
            CK_TILE_LDS_ADDR char* const ring =
                reinterpret_cast<CK_TILE_LDS_ADDR char*>(red) + kRingOffset + wave * kRingBytes;
            if constexpr(kTokLds)
            {
                CK_TILE_LDS_ADDR char* const block =
                    reinterpret_cast<CK_TILE_LDS_ADDR char*>(red) + kTokOffset;
                StageTokens(x, xs, g0, min(cnt - g0, kTokGroup), x_row_of, block);
                const CK_TILE_LDS_ADDR char* const x_lds = block + col * kTokRowPitch;
                const CK_TILE_LDS_ADDR char* const xs_lds =
                    block + kTokScaleOff + col * kTokScalePitch;
                Wave::template RunTdm<kKPerWave>(w_tile,
                                                 ws_tile,
                                                 K / 2,
                                                 K / kScaleBlock,
                                                 x_lds,
                                                 xs_lds,
                                                 x_valid,
                                                 q * kKPerWave,
                                                 ring,
                                                 acc,
                                                 next.started,
                                                 next.valid,
                                                 nw_tile,
                                                 nws_tile);
            }
            else
            {
                const index_t x_row = x_row_of(x_valid ? tok : g0);
                Wave::template RunTdm<kKPerWave>(w_tile,
                                                 ws_tile,
                                                 K / 2,
                                                 K / kScaleBlock,
                                                 x + static_cast<long_index_t>(x_row) * K,
                                                 xs + static_cast<long_index_t>(x_row) *
                                                          (K / kScaleBlock),
                                                 x_valid,
                                                 q * kKPerWave,
                                                 ring,
                                                 acc,
                                                 next.started,
                                                 next.valid,
                                                 nw_tile,
                                                 nws_tile);
            }
        }
#else
        const index_t x_row = x_row_of(x_valid ? tok : g0);
        Wave::template Run<kKPerWave>(w_row,
                                      ws_row,
                                      x + static_cast<long_index_t>(x_row) * K,
                                      xs + static_cast<long_index_t>(x_row) * (K / kScaleBlock),
                                      x_valid,
                                      q * kKPerWave,
                                      acc);
#endif

        // C lane (token t, half h) element v is feature strip * 16 + 8 h + v.
        const index_t t = lane % kWaveTokens;
        const index_t h = lane / kWaveTokens;
        static_for<0, kNumMats, 1>{}([&](auto m) {
            static_for<0, 8, 1>{}([&](auto v) {
                const index_t f = strip * kWaveRows + 8 * h + v;
                red[((q * kNumMats + m) * kTileN + f) * kTokStride + t] = acc[m][v.value];
            });
        });
        __syncthreads();
    }

    /// Epilogue thread mapping: token = tid / (kTileN / 8) of the group's kTokGroup, 8 features
    /// from 8 * (tid % (kTileN / 8)). Threads of one 32-feature block are 4 consecutive lanes.
    CK_TILE_DEVICE static bool EpilogueThread(index_t& tok, index_t& f)
    {
        const index_t tid = static_cast<index_t>(threadIdx.x);
        tok               = tid / (kTileN / 8);
        f                 = 8 * (tid % (kTileN / 8));
        return tid < kTokGroup * (kTileN / 8);
    }

    /// Sum over K splits of matrix @p m, 8 features from @p f of token @p tok.
    CK_TILE_DEVICE static void
    Reduce(const float* red, index_t m, index_t f, index_t tok, float (&v)[8])
    {
        static_for<0, 8, 1>{}([&](auto i) {
            float s = 0;
            static_for<0, kKSplit, 1>{}([&](auto q) {
                s += red[((q * kNumMats + m) * kTileN + f + i) * kTokStride + tok];
            });
            v[i] = s;
        });
    }
};

/// Where an expert phase's epilogue puts its result. local_sink (the default): into the phase's
/// own Args buffers. A fan-out sink (moe_fanout.hpp) sends it to every rank instead; it provides
/// kLocal = false, an Args struct (the phase's Args::sink) and Store(), see moe_z_fanout.
struct local_sink
{
    static constexpr bool kLocal = true;
    struct Args
    {
    };
};

/// Upper bound on route.num_active: an expert needs a route and there are M * top_k routes.
CK_TILE_HOST_DEVICE constexpr index_t max_active_experts(const moe_route_table& r)
{
    return min(r.num_experts, r.M * r.top_k);
}

} // namespace moe_mx

/// Gate/up projection + SwiGLU + MX requant of z (the down projection's activation).
///
/// @tparam ActType_ activation element type of p and z (fp8_t: A8W4).
/// @tparam kK_      reduction dim, the model dim (4096)
/// @tparam ZSink_   where z and its scales go: moe_mx::local_sink (Args::z, Args::z_scale) or a
///                  fan-out to every rank (moe_z_fanout; z and z_scale are then unused)
template <typename ActType_   = fp8_t,
          index_t kK_         = 4096,
          index_t kTileN_     = 32,
          index_t kKSplit_    = 4,
          index_t kBlockSize_ = 256,
          typename ZSink_     = moe_mx::local_sink>
struct MoeGateUpPhase
{
    using Tile    = moe_mx::expert_gemv_tile<ActType_, 2, kK_, kTileN_, kKSplit_, kBlockSize_>;
    using ActType = typename Tile::ActType;
    using ZSink   = ZSink_;

    struct Args
    {
        moe_route_table route;
        const ActType* p;          ///< [M, K], one row per token
        const uint8_t* p_scale;    ///< [M, K / 32] e8m0
        const pk_fp4_t* gate;      ///< [E][w_rows][K / 2], expert stride w_rows * K / 2 bytes
        const uint8_t* gate_scale; ///< [E][w_rows][K / 32] e8m0
        const pk_fp4_t* up;
        const uint8_t* up_scale;
        ActType* z;       ///< [M * top_k, N], indexed by route
        uint8_t* z_scale; ///< [M * top_k, N / 32] e8m0
        index_t N;        ///< expert intermediate dim, full width (4096)
        index_t w_rows;   ///< weight rows stored per expert: N (full) or N / world (rank-local)
        index_t w_row0;   ///< first weight row of this rank's slice: rank * N / world or 0
        index_t rank;
        index_t world;
        /// ZSink_'s arguments. The local sink has none and adds nothing to the layout.
        [[no_unique_address]] typename ZSink::Args sink{};
    };

    static constexpr index_t kBlockSize = Tile::kBlockSize;
    static constexpr index_t kSlotRows  = 1;
    using barrier_pipeline              = void;

    CK_TILE_HOST_DEVICE static constexpr index_t GetSmemSize() { return Tile::GetSmemSize(); }

    CK_TILE_HOST_DEVICE static index_t Tiles(const Args& a) { return a.N / a.world / Tile::kTileN; }
    CK_TILE_HOST_DEVICE static index_t NumWork(const Args& a)
    {
        return moe_mx::max_active_experts(a.route) * Tiles(a);
    }
    /// Megakernel runtime work count: the items of the experts that got a route.
    static constexpr bool kHasActiveWork = true;
    CK_TILE_DEVICE static index_t ActiveWork(const Args& a)
    {
        return a.route.num_active[0] * Tiles(a);
    }
    CK_TILE_HOST_DEVICE static index_t NumSlots(const Args& a)
    {
        return moe_mx::max_active_experts(a.route);
    }
    CK_TILE_HOST_DEVICE static index_t ItemsPerSlot(const Args& a, index_t) { return Tiles(a); }
    CK_TILE_DEVICE static index_t SlotOf(const Args& a, index_t work) { return work / Tiles(a); }
    /// Rows are active-expert indices (see the file comment).
    CK_TILE_DEVICE static tuple<index_t, index_t> RowRange(const Args& a, index_t work)
    {
        const index_t s = SlotOf(a, work);
        return make_tuple(s, s + 1);
    }

    CK_TILE_HOST static bool IsSupportedArgument(const Args& a)
    {
        const index_t slice = a.world > 0 ? a.N / a.world : 0;
        return a.world > 0 && a.rank >= 0 && a.rank < a.world && a.N % a.world == 0 &&
               slice % Tile::kTileN == 0 && a.w_row0 + slice <= a.w_rows &&
               a.route.max_m >= a.route.M && a.route.top_k > 0;
    }

    template <typename Token>
    CK_TILE_DEVICE static void
    Run(const Args& a, index_t work, void* smem, const Token&, const megakernel_context& ctx)
    {
        constexpr index_t K = Tile::kK;
        CK_TILE_MOE_TS(0);
        const index_t tiles      = Tiles(a);
        const index_t act        = amd_wave_read_first_lane(work / tiles);
        const index_t num_active = amd_wave_read_first_lane(a.route.num_active[0]);
        if(act >= num_active)
            return;
        const index_t tile   = work - act * tiles;
        const index_t e      = amd_wave_read_first_lane(a.route.active[act]);
        const index_t cnt    = amd_wave_read_first_lane(a.route.expert_count[e]);
        const int32_t* route = a.route.expert_routes + static_cast<long_index_t>(e) * a.route.max_m;
        const index_t top_k  = a.route.top_k;
        CK_TILE_MOE_TS(1);

        [[maybe_unused]] const index_t slice = a.N / a.world;
        const index_t n_tile                 = tile * Tile::kTileN; // within the rank's slice
        const long_index_t w_off             = static_cast<long_index_t>(e) * a.w_rows * (K / 2);
        const long_index_t s_off =
            static_cast<long_index_t>(e) * a.w_rows * (K / moe_mx::kScaleBlock);
        const uint8_t* const w[2]  = {reinterpret_cast<const uint8_t*>(a.gate) + w_off,
                                      reinterpret_cast<const uint8_t*>(a.up) + w_off};
        const uint8_t* const ws[2] = {a.gate_scale + s_off, a.up_scale + s_off};

        // This workgroup's next item (megakernel_context::grid further on), if it is a real one.
        const index_t next_work   = work + ctx.grid;
        const bool has_next       = next_work < num_active * tiles;
        const index_t next_act    = has_next ? next_work / tiles : act;
        const index_t next_e      = amd_wave_read_first_lane(a.route.active[next_act]);
        const long_index_t nw_off = static_cast<long_index_t>(next_e) * a.w_rows * (K / 2);
        const long_index_t ns_off =
            static_cast<long_index_t>(next_e) * a.w_rows * (K / moe_mx::kScaleBlock);

        float* red = static_cast<float*>(smem);
        for(index_t g0 = 0; g0 < cnt; g0 += Tile::kTokGroup)
        {
            if(g0 > 0)
                __syncthreads(); // the previous group's epilogue has read red
            typename Tile::NextTile next;
            // The previous item of this workgroup started this item's stream (its first group).
            next.started = work >= ctx.grid && g0 == 0;
            next.valid   = has_next && g0 + Tile::kTokGroup >= cnt;
            next.w[0]    = reinterpret_cast<const uint8_t*>(a.gate) + nw_off;
            next.w[1]    = reinterpret_cast<const uint8_t*>(a.up) + nw_off;
            next.ws[0]   = a.gate_scale + ns_off;
            next.ws[1]   = a.up_scale + ns_off;
            next.w_row0  = a.w_row0 + (next_work - next_act * tiles) * Tile::kTileN;
            Tile::Accumulate(
                w,
                ws,
                a.w_row0 + n_tile,
                reinterpret_cast<const uint8_t*>(a.p),
                a.p_scale,
                g0,
                cnt,
                [&](index_t t) { return route[t] / top_k; },
                red,
                next);
            CK_TILE_MOE_TS(2);

            index_t tok, f;
            if(Tile::EpilogueThread(tok, f))
            {
                float g[8], u[8];
                fp32x8_t z;
                Tile::Reduce(red, 0, f, tok, g);
                Tile::Reduce(red, 1, f, tok, u);
                float amax = 0;
                static_for<0, 8, 1>{}([&](auto i) {
                    z[i.value] = g[i] / (1.0f + __expf(-g[i])) * u[i];
                    amax       = max(amax, abs(z[i.value]));
                });
                // The 4 lanes of one 32-feature block.
                amax = max(amax, __shfl_xor(amax, 1));
                amax = max(amax, __shfl_xor(amax, 2));

                // MX quantisation: z / scale as 8 fp8 (or bf8) bytes, and the scale as e8m0.
                const float scale       = moe_mx::mx_scale<ActType>(amax);
                const e8m0_t scale_e8m0 = type_convert<e8m0_t>(scale);
                uint32x2_t packed;
                if constexpr(std::is_same_v<ActType, fp8_t>)
                    packed = bit_cast<uint32x2_t>(fp32x8_to_fp8x8(z, scale));
                else
                    packed = bit_cast<uint32x2_t>(fp32x8_to_bf8x8(z, scale));

                const index_t t = g0 + tok;
                if(t < cnt)
                {
                    const long_index_t r = route[t];
                    if constexpr(ZSink::kLocal)
                    {
                        const index_t col = a.rank * slice + n_tile + f;
                        uint8_t* zp       = reinterpret_cast<uint8_t*>(a.z) + r * a.N + col;
                        *reinterpret_cast<uint32x2_t*>(zp) = packed;
                        if(f % moe_mx::kScaleBlock == 0)
                            a.z_scale[r * (a.N / moe_mx::kScaleBlock) + col / moe_mx::kScaleBlock] =
                                scale_e8m0.get();
                    }
                    else
                    {
                        // Every thread of a 32-block holds the block's scale (the shuffles above).
                        ZSink::Store(a.sink,
                                     ctx,
                                     static_cast<index_t>(r),
                                     n_tile + f,
                                     packed,
                                     static_cast<uint32_t>(scale_e8m0.get()));
                    }
                }
            }
        }
        CK_TILE_MOE_TS(3);
    }
};

/// Down projection: y[route, cols of this rank] = bf16(z[route] @ down[e]^T), full K.
/// @tparam YSink_ where y goes: moe_mx::local_sink (Args::y) or a fan-out to every rank
///                (moe_y_fanout; y is then unused)
template <typename ActType_   = fp8_t,
          index_t kK_         = 4096,
          index_t kTileN_     = 32,
          index_t kKSplit_    = 4,
          index_t kBlockSize_ = 256,
          typename YSink_     = moe_mx::local_sink>
struct MoeDownPhase
{
    using Tile    = moe_mx::expert_gemv_tile<ActType_, 1, kK_, kTileN_, kKSplit_, kBlockSize_>;
    using ActType = typename Tile::ActType;
    using YSink   = YSink_;

    struct Args
    {
        moe_route_table route;
        const ActType* z;          ///< [M * top_k, K] by route, all K gathered
        const uint8_t* z_scale;    ///< [M * top_k, K / 32]
        const pk_fp4_t* down;      ///< [E][w_rows][K / 2]
        const uint8_t* down_scale; ///< [E][w_rows][K / 32]
        bf16_t* y;                 ///< [M * top_k, N] by route
        index_t N;                 ///< model dim, full width (4096)
        index_t w_rows;
        index_t w_row0;
        index_t rank;
        index_t world;
        /// YSink_'s arguments. The local sink has none and adds nothing to the layout.
        [[no_unique_address]] typename YSink::Args sink{};
    };

    static constexpr index_t kBlockSize = Tile::kBlockSize;
    static constexpr index_t kSlotRows  = 1;
    using barrier_pipeline              = void;

    CK_TILE_HOST_DEVICE static constexpr index_t GetSmemSize() { return Tile::GetSmemSize(); }

    CK_TILE_HOST_DEVICE static index_t Tiles(const Args& a) { return a.N / a.world / Tile::kTileN; }
    CK_TILE_HOST_DEVICE static index_t NumWork(const Args& a)
    {
        return moe_mx::max_active_experts(a.route) * Tiles(a);
    }
    /// Megakernel runtime work count: the items of the experts that got a route.
    static constexpr bool kHasActiveWork = true;
    CK_TILE_DEVICE static index_t ActiveWork(const Args& a)
    {
        return a.route.num_active[0] * Tiles(a);
    }
    // One slot: the combine needs every expert of its row anyway.
    CK_TILE_HOST_DEVICE static index_t NumSlots(const Args&) { return 1; }
    CK_TILE_HOST_DEVICE static index_t ItemsPerSlot(const Args& a, index_t) { return NumWork(a); }
    CK_TILE_DEVICE static index_t SlotOf(const Args&, index_t) { return 0; }
    /// The z of active expert a: slot a of the gate/up phase.
    CK_TILE_DEVICE static tuple<index_t, index_t> RowRange(const Args& a, index_t work)
    {
        const index_t s = work / Tiles(a);
        return make_tuple(s, s + 1);
    }

    CK_TILE_HOST static bool IsSupportedArgument(const Args& a)
    {
        const index_t slice = a.world > 0 ? a.N / a.world : 0;
        return a.world > 0 && a.rank >= 0 && a.rank < a.world && a.N % a.world == 0 &&
               slice % Tile::kTileN == 0 && a.w_row0 + slice <= a.w_rows &&
               a.route.max_m >= a.route.M;
    }

    template <typename Token>
    CK_TILE_DEVICE static void
    Run(const Args& a, index_t work, void* smem, const Token&, const megakernel_context& ctx)
    {
        constexpr index_t K      = Tile::kK;
        const index_t tiles      = Tiles(a);
        const index_t act        = amd_wave_read_first_lane(work / tiles);
        const index_t num_active = amd_wave_read_first_lane(a.route.num_active[0]);
        if(act >= num_active)
            return;
        const index_t tile   = work - act * tiles;
        const index_t e      = amd_wave_read_first_lane(a.route.active[act]);
        const index_t cnt    = amd_wave_read_first_lane(a.route.expert_count[e]);
        const int32_t* route = a.route.expert_routes + static_cast<long_index_t>(e) * a.route.max_m;

        [[maybe_unused]] const index_t slice = a.N / a.world;
        const index_t n_tile                 = tile * Tile::kTileN;
        const uint8_t* const w[1]            = {reinterpret_cast<const uint8_t*>(a.down) +
                                                static_cast<long_index_t>(e) * a.w_rows * (K / 2)};
        const uint8_t* const ws[1] = {a.down_scale + static_cast<long_index_t>(e) * a.w_rows *
                                                         (K / moe_mx::kScaleBlock)};

        // This workgroup's next item (megakernel_context::grid further on), if it is a real one.
        const index_t next_work = work + ctx.grid;
        const bool has_next     = next_work < num_active * tiles;
        const index_t next_act  = has_next ? next_work / tiles : act;
        const index_t next_e    = amd_wave_read_first_lane(a.route.active[next_act]);

        float* red = static_cast<float*>(smem);
        for(index_t g0 = 0; g0 < cnt; g0 += Tile::kTokGroup)
        {
            if(g0 > 0)
                __syncthreads();
            typename Tile::NextTile next;
            // The previous item of this workgroup started this item's stream (its first group).
            next.started = work >= ctx.grid && g0 == 0;
            next.valid   = has_next && g0 + Tile::kTokGroup >= cnt;
            next.w[0]    = reinterpret_cast<const uint8_t*>(a.down) +
                        static_cast<long_index_t>(next_e) * a.w_rows * (K / 2);
            next.ws[0] = a.down_scale +
                         static_cast<long_index_t>(next_e) * a.w_rows * (K / moe_mx::kScaleBlock);
            next.w_row0 = a.w_row0 + (next_work - next_act * tiles) * Tile::kTileN;
            Tile::Accumulate(
                w,
                ws,
                a.w_row0 + n_tile,
                reinterpret_cast<const uint8_t*>(a.z),
                a.z_scale,
                g0,
                cnt,
                [&](index_t t) { return route[t]; },
                red,
                next);

            index_t tok, f;
            if(Tile::EpilogueThread(tok, f) && g0 + tok < cnt)
            {
                float v[8];
                Tile::Reduce(red, 0, f, tok, v);
                bf16x8_t packed;
                static_for<0, 8, 1>{}([&](auto i) {
                    packed[i.value] = float_to_bf16<moe_mx::kRounding>(v[i.value]);
                });
                const long_index_t r = route[g0 + tok];
                if constexpr(YSink::kLocal)
                {
                    bf16_t* yp = a.y + r * a.N + a.rank * slice + n_tile + f;
                    *c_style_pointer_cast<bf16x8_t*>(yp) = packed;
                }
                else
                {
                    YSink::Store(a.sink,
                                 ctx,
                                 static_cast<index_t>(r),
                                 (n_tile + f) * static_cast<index_t>(sizeof(bf16_t)),
                                 bit_cast<int32x4_t>(packed)); // the sink moves 16 raw bytes
                }
            }
        }
    }
};

/// Post-expert InputScaledRMSNorm of each route's y and the routing-weighted sum over a row's
/// slots. One work item owns one row, so acc needs no zeroing and no atomics:
///   v = bf16(y * (1 + w_norm)); n = bf16(v * rsqrt(mean(v^2) + eps)); acc[row] = sum_slot w * n
/// Accumulates in fp32 and rounds once (the HF reference index_adds bf16 per expert).
/// Requires the full y rows (after the bf16 all-gather when world > 1).
///
/// Expert parallelism (kLocalRoutes_): route.topk_ids holds -1 for the routes of another rank's
/// experts (RouterFinalizePhase with kLocal: its Args::local.ids). The phase then reads only this
/// rank's routes' y rows, and out is this rank's partial of the sum (float): all-reduce the
/// ranks' partials for acc. The sum runs over a rank's slots in order, then over the ranks.
///
/// @tparam OutType_ bf16_t or float
/// @tparam kN_     row width (4096); kN % (8 * kBlockSize_) == 0
template <typename OutType_   = bf16_t,
          index_t kN_         = 4096,
          index_t kMaxTopK_   = 8,
          index_t kBlockSize_ = 256,
          bool kLocalRoutes_  = false,
          bool kDryRun_       = false>
struct MoeCombinePhase
{
    /// As a megakernel stage, run every row dry before its wait (megakernel.hpp, kHasDryRun).
    static constexpr bool kHasDryRun   = kDryRun_;
    static constexpr bool kLocalRoutes = kLocalRoutes_;
    using OutType                      = OutType_;
    static constexpr index_t kN        = kN_;
    static constexpr index_t kMaxTopK  = kMaxTopK_;
    static constexpr index_t kThreads  = kBlockSize_; // threads on the device (wave32)
    static constexpr index_t kWaves    = kThreads / 32;
    /// Megakernel contract: waves * get_warp_size() of the compile pass. Device code uses
    /// kThreads.
    static constexpr index_t kBlockSize = kWaves * get_warp_size();
    static constexpr index_t kChunks    = kN / (8 * kThreads); // 8 bf16 per chunk
    static_assert(kN % (8 * kThreads) == 0);
    static_assert(std::is_same_v<OutType, bf16_t> || std::is_same_v<OutType, float>);

    struct Args
    {
        moe_route_table route;
        const bf16_t* y;      ///< [M * top_k, kN] by route
        const bf16_t* norm_w; ///< [kN] post_expert_norm weight
        OutType* out;         ///< [M, kN]
        float eps;            ///< post_norm_eps (1e-8)
    };

    static constexpr index_t kSlotRows = 1;
    using barrier_pipeline             = void;

    CK_TILE_HOST_DEVICE static constexpr index_t GetSmemSize()
    {
        return kWaves * kMaxTopK * sizeof(float);
    }
    CK_TILE_HOST_DEVICE static index_t NumWork(const Args& a) { return a.route.M; }
    CK_TILE_HOST_DEVICE static index_t NumSlots(const Args& a) { return a.route.M; }
    CK_TILE_HOST_DEVICE static index_t ItemsPerSlot(const Args&, index_t) { return 1; }
    CK_TILE_DEVICE static index_t SlotOf(const Args&, index_t work) { return work; }
    CK_TILE_DEVICE static tuple<index_t, index_t> RowRange(const Args&, index_t work)
    {
        return make_tuple(work, work + 1);
    }
    CK_TILE_HOST static bool IsSupportedArgument(const Args& a)
    {
        return a.route.top_k > 0 && a.route.top_k <= kMaxTopK;
    }

    CK_TILE_DEVICE static void Load(const bf16_t* src, index_t c, float (&v)[8])
    {
        const bf16x8_t raw = *c_style_pointer_cast<const bf16x8_t*>(src + 8 * c);
        static_for<0, 8, 1>{}([&](auto i) { v[i.value] = type_convert<float>(raw[i.value]); });
    }

    template <typename Token>
    CK_TILE_DEVICE static void Run(const Args& a, index_t row, void* smem, const Token&)
    {
        RunRow<false>(a, row, smem, false);
    }

    /// The megakernel's two passes over the row (kHasDryRun).
    template <typename Token>
    CK_TILE_DEVICE static void
    Run(const Args& a, index_t row, void* smem, const Token&, megakernel_dry pass)
    {
        RunRow<true>(a, row, smem, pass.dry);
    }

    private:
    /// The row. kCanBeDry: `dry` is a run-time value, and a dry pass does the same loads and math
    /// and stores nothing. Else `dry` is unused and the code is that of a phase without dry runs.
    template <bool kCanBeDry>
    CK_TILE_DEVICE static void RunRow(const Args& a, index_t row, void* smem, bool dry)
    {
        const index_t top_k = a.route.top_k;
        const index_t tid   = static_cast<index_t>(threadIdx.x);
        float* red          = static_cast<float*>(smem);

        float w1[kChunks][8]; // 1 + norm weight
        static_for<0, kChunks, 1>{}([&](auto c) {
            Load(a.norm_w, tid + c * kThreads, w1[c]);
            static_for<0, 8, 1>{}([&](auto i) { w1[c][i] += 1.0f; });
        });

        // Pass 1: sum of squares of every slot, one block reduction for all of them.
        float ss[kMaxTopK];
        static_for<0, kMaxTopK, 1>{}([&](auto s) {
            ss[s]     = 0;
            bool live = s < top_k;
            // kLocalRoutes: another rank's route has no y row here.
            if constexpr(kLocalRoutes)
            {
                if(live)
                {
                    const int32_t id = a.route.topk_ids[static_cast<long_index_t>(row) * top_k + s];
                    live             = id >= 0 && id < a.route.num_experts;
                }
            }
            if(live)
            {
                const long_index_t r = static_cast<long_index_t>(row) * top_k + s;
                static_for<0, kChunks, 1>{}([&](auto c) {
                    float v[8];
                    Load(a.y + r * kN, tid + c * kThreads, v);
                    static_for<0, 8, 1>{}([&](auto i) {
                        const float x = moe_mx::bf16_round(v[i] * w1[c][i]);
                        ss[s] += x * x;
                    });
                });
            }
        });
        static_for<0, kMaxTopK, 1>{}([&](auto s) {
            for(index_t o = 16; o > 0; o /= 2)
                ss[s] += __shfl_xor(ss[s], o);
        });
        const index_t wave = tid / 32;
        if(tid % 32 == 0)
            static_for<0, kMaxTopK, 1>{}([&](auto s) { red[wave * kMaxTopK + s] = ss[s]; });
        __syncthreads();

        float scale[kMaxTopK];
        static_for<0, kMaxTopK, 1>{}([&](auto s) {
            float t = 0;
            static_for<0, kWaves, 1>{}([&](auto wv) { t += red[wv * kMaxTopK + s]; });
            scale[s] = rsqrtf(t / kN + a.eps);
        });

        // Pass 2: the y rows were just read by this workgroup, so this reread hits the caches.
        float acc[kChunks][8] = {};
        static_for<0, kMaxTopK, 1>{}([&](auto s) {
            const long_index_t r = static_cast<long_index_t>(row) * top_k + s;
            if(s < top_k && a.route.topk_ids[r] >= 0 && a.route.topk_ids[r] < a.route.num_experts)
            {
                const float wt = a.route.topk_weights[r];
                static_for<0, kChunks, 1>{}([&](auto c) {
                    float v[8];
                    Load(a.y + r * kN, tid + c * kThreads, v);
                    static_for<0, 8, 1>{}([&](auto i) {
                        const float x = moe_mx::bf16_round(v[i] * w1[c][i]);
                        acc[c][i] += wt * moe_mx::bf16_round(x * scale[s]);
                    });
                });
            }
        });

        if constexpr(kCanBeDry)
        {
            if(dry)
                return;
        }
        static_for<0, kChunks, 1>{}([&](auto c) {
            OutType* dst = a.out + static_cast<long_index_t>(row) * kN + 8 * (tid + c * kThreads);
            if constexpr(std::is_same_v<OutType, float>)
            {
                static_for<0, 8, 1>{}([&](auto i) { dst[i] = acc[c][i]; });
            }
            else
            {
                bf16x8_t pk;
                static_for<0, 8, 1>{}(
                    [&](auto i) { pk[i.value] = float_to_bf16<moe_mx::kRounding>(acc[c][i]); });
                *c_style_pointer_cast<bf16x8_t*>(dst) = pk;
            }
        });
        // The next item's smem writes wait at the megakernel's per-item barrier.
    }
};

/// MoeCombinePhase in column tiles, for routes whose norm scale is known before the stage starts:
/// scale[route] = rsqrt(mean(v^2) + eps), formed where y is gathered (MoeGatherYScalePhase). A
/// work item owns kN / kTiles columns of one row, so a row is spread over kTiles workgroups and
/// each reads its columns of y once. Every element's sum runs over the row's slots in order with
/// MoeCombinePhase's rounding points, so acc is the same.
///
/// @tparam OutType_ bf16_t or float
/// @tparam kN_     row width (4096); kN / kTiles_ % (8 * kBlockSize_) == 0
template <typename OutType_   = bf16_t,
          index_t kN_         = 4096,
          index_t kMaxTopK_   = 8,
          index_t kBlockSize_ = 256,
          index_t kTiles_     = 4>
struct MoeCombineTilesPhase
{
    using OutType                     = OutType_;
    static constexpr index_t kN       = kN_;
    static constexpr index_t kMaxTopK = kMaxTopK_;
    static constexpr index_t kThreads = kBlockSize_; // threads on the device (wave32)
    static constexpr index_t kWaves   = kThreads / 32;
    /// Megakernel contract: waves * get_warp_size() of the compile pass. Device code uses
    /// kThreads.
    static constexpr index_t kBlockSize = kWaves * get_warp_size();
    static constexpr index_t kTiles     = kTiles_;
    static constexpr index_t kTileCols  = kN / kTiles;
    static constexpr index_t kChunks    = kTileCols / (8 * kThreads); // 8 bf16 per chunk
    static_assert(kN % kTiles == 0 && kTileCols % (8 * kThreads) == 0);
    static_assert(std::is_same_v<OutType, bf16_t> || std::is_same_v<OutType, float>);

    struct Args
    {
        moe_route_table route;
        const bf16_t* y;      ///< [M * top_k, kN] by route
        const bf16_t* norm_w; ///< [kN] post_expert_norm weight
        const float* scale;   ///< [M * top_k] by route: rsqrt(mean(v^2) + eps)
        OutType* out;         ///< [M, kN]
    };

    static constexpr index_t kSlotRows = 1;
    using barrier_pipeline             = void;

    CK_TILE_HOST_DEVICE static constexpr index_t GetSmemSize() { return 0; }
    CK_TILE_HOST_DEVICE static index_t NumWork(const Args& a) { return a.route.M * kTiles; }
    CK_TILE_HOST_DEVICE static index_t NumSlots(const Args& a) { return a.route.M; }
    CK_TILE_HOST_DEVICE static index_t ItemsPerSlot(const Args&, index_t) { return kTiles; }
    CK_TILE_DEVICE static index_t SlotOf(const Args&, index_t work) { return work / kTiles; }
    CK_TILE_DEVICE static tuple<index_t, index_t> RowRange(const Args&, index_t work)
    {
        const index_t r = work / kTiles;
        return make_tuple(r, r + 1);
    }
    CK_TILE_HOST static bool IsSupportedArgument(const Args& a)
    {
        return a.route.top_k > 0 && a.route.top_k <= kMaxTopK && a.scale != nullptr;
    }

    CK_TILE_DEVICE static void Load(const bf16_t* src, index_t c, float (&v)[8])
    {
        const bf16x8_t raw = *c_style_pointer_cast<const bf16x8_t*>(src + 8 * c);
        static_for<0, 8, 1>{}([&](auto i) { v[i.value] = type_convert<float>(raw[i.value]); });
    }

    template <typename Token>
    CK_TILE_DEVICE static void Run(const Args& a, index_t work, void* smem, const Token&)
    {
        ignore              = smem;
        const index_t top_k = a.route.top_k;
        const index_t row   = work / kTiles;
        const index_t col0  = (work % kTiles) * kTileCols;
        const index_t tid   = static_cast<index_t>(threadIdx.x);

        float w1[kChunks][8]; // 1 + norm weight
        static_for<0, kChunks, 1>{}([&](auto c) {
            Load(a.norm_w + col0, tid + c * kThreads, w1[c]);
            static_for<0, 8, 1>{}([&](auto i) { w1[c][i] += 1.0f; });
        });

        float acc[kChunks][8] = {};
        static_for<0, kMaxTopK, 1>{}([&](auto s) {
            const long_index_t r = static_cast<long_index_t>(row) * top_k + s;
            if(s < top_k && a.route.topk_ids[r] >= 0 && a.route.topk_ids[r] < a.route.num_experts)
            {
                const float wt    = a.route.topk_weights[r];
                const float scale = a.scale[r];
                static_for<0, kChunks, 1>{}([&](auto c) {
                    float v[8];
                    Load(a.y + r * kN + col0, tid + c * kThreads, v);
                    static_for<0, 8, 1>{}([&](auto i) {
                        const float x = moe_mx::bf16_round(v[i] * w1[c][i]);
                        acc[c][i] += wt * moe_mx::bf16_round(x * scale);
                    });
                });
            }
        });

        static_for<0, kChunks, 1>{}([&](auto c) {
            OutType* dst =
                a.out + static_cast<long_index_t>(row) * kN + col0 + 8 * (tid + c * kThreads);
            if constexpr(std::is_same_v<OutType, float>)
            {
                static_for<0, 8, 1>{}([&](auto i) { dst[i] = acc[c][i]; });
            }
            else
            {
                bf16x8_t pk;
                static_for<0, 8, 1>{}(
                    [&](auto i) { pk[i.value] = float_to_bf16<moe_mx::kRounding>(acc[c][i]); });
                *c_style_pointer_cast<bf16x8_t*>(dst) = pk;
            }
        });
    }
};

} // namespace ck_tile
