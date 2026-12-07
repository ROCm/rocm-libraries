// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// Correctness check and timed benchmark for MX FP8 GEMM on GemmPipelineAgBgCrCompTDMV3 (gfx1250),
// for any M x N x K with K a multiple of 128.
//
// fp8 (e4m3) A row-major and B column-major, one E8M0 scale per 32 K elements of every A row and
// every B column, fp32 accumulate, C row-major in fp16 (-c_dtype=fp16) or bf16 (-c_dtype=bf16).
// The scaled WMMA. Instances, chosen at run time:
//   -tile     32x256x256 | 32x128x256 | 32x64x256 | 64x256x256    4 waves (warps 2x2x1)
//             16x512x256 | 16x256x256 | 16x128x256 | 16x64x256    4 waves (warps 1x4x1)
//             256x256x256                             16 waves (warps 4x4x1)
//             Warp tile 16x16x128, except 256x256x256: 32x32x128, which keeps its 16 waves
//             within the 256-VGPR budget (16x16x128 spills there).
//             128x16x256 | 128x16x512 | 64x16x512                  4 waves (warps 4x1x1), for a
//             narrow N (16 columns)
//   -cluster  1x1 | 2x2         256x256x256 only: launch 2x2 workgroup clusters, each A and B
//                               tile loaded once by TDM and multicast to the two workgroups that
//                               share it.
//   -warps=2x2 -wt=16           4 waves (warps 2x2x1), warp tile 16x16x128, bf16 C, TDM epilogue:
//                               the tiles and M x N clusters of dispatch_w2x2 (256x256x256,
//                               128x128x256, 128x64x256, 64x64x256, 64x32x512), the sweep configs'
//                               instances. Built with -DCK_EX55_RA (the read-ahead K loop, see
//                               Ex55Policy) the binary holds only these, without 64x32x512.
//   -epilogue tdm | cshuffle   TdmEpilogue writes C with one TDM store clipped to M x N.
//                              CShuffle is padded (kPadM, kPadN) and also runs split-K.
//   -k_batch  N                split K into N ranges added into C atomically (CShuffle only; C is
//                              zeroed before every launch, inside the timed loop).
//
// Modes (-mode=):
//   verify-sparse  A and B elements nonzero with probability sqrt(16 / K), each -2, -1, 1 or 2;
//                  every scale 1/2, 1 or 2, chosen at random per (row or column, 32-element K
//                  block), so a scale applied to the wrong K block or row changes the result.
//                  Every product is a multiple of 1/4 of magnitude at most 16 and sum|terms| stays
//                  far below 2^24, so fp32 accumulation is exact in any order. Every partial sum
//                  of an output is a multiple of 1/4 no larger than its sum|terms|, which C holds
//                  exactly up to 2^(p-2) (p: C's significand bits, 11 fp16, 8 bf16); an output
//                  whose sum|terms| is at most half that, 256 for fp16 and 32 for bf16, is exact
//                  after any number of roundings of partial sums and must equal the reference bit
//                  for bit at any -k_batch. The rest use the bound below.
//   verify-rand    normal(0, sigma) rounded to e4m3, scales 2^e with e uniform in [-2, 2]. Checked
//                  against a double reference with |got - ref| <= |ref| * u + k_batch * S * u,
//                  where S = sum|terms| and u is C's unit roundoff (2^-11 fp16, 2^-8 bf16).
//   peak           -rounds samples; before each, -gap_ms of idle, -warmup untimed launches, then
//                  -repeat launches between two hipEvents. A sample is the mean time per launch.
//   sustained      the same loop with 50 warmup, 100 repeat, no idle gap and one round.
// The verify modes launch -verify_launches times; with k_batch 1 every output must be
// byte-identical to the first. The reference covers every output when M*N*K <= 2^33 (-check=auto)
// or -check=full, else -check_per_tile points in every 256x256 output tile plus its corners.
//
// Output: JSON lines ("type":"info", "verify", "sample", "summary"). Exit code: 0 pass, 1 wrong
// result, 2 rejected or bad arguments, 3 error.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <hip/hip_runtime.h>

#include "ck_tile/core.hpp"
#include "ck_tile/host/arg_parser.hpp"
#include "ck_tile/host/kernel_launch.hpp"
#include "ck_tile/host/mx_processing.hpp"
#include "ck_tile/ops/epilogue.hpp"
#include "ck_tile/ops/gemm.hpp"
#include "ck_tile/ops/gemm/kernel/mx_gemm_kernel.hpp"

namespace {

// -DCK_EX55_REBASE_E=1: the TDM epilogue rebases C's view per tile (64-bit pointer), so
// C may exceed 2^31 elements
#if defined(CK_EX55_REBASE_E)
constexpr bool kRebaseE = CK_EX55_REBASE_E != 0;
#else
[[maybe_unused]] constexpr bool kRebaseE = false;
#endif

// -DCK_EX55_SPLITK_WS=1: split-K into an f32 workspace. Each of the k_batch splits stores its
// partial C into its own M x N slice (the partitioner's GetOutputOffset, plain TDM or CShuffle
// stores), and a reduction kernel sums the slices into C. Timed and verified as one GEMM.
#if defined(CK_EX55_SPLITK_WS)
constexpr bool kSplitKWs = CK_EX55_SPLITK_WS != 0;
#else
constexpr bool kSplitKWs = false;
#endif

// -DCK_EX55_SPLITK_COOP=1: split-K with the in-kernel cooperative reduction (MxGemmKernel
// kSplitKCoop). The workspace (k_batch slices of M x N in C's type) and one int32 counter per tile
// follow C in its allocation; the counters are zeroed once. Every workgroup must be resident at
// once (as for Stream-K): the launch is refused when the grid exceeds CUs x occupancy.
#if defined(CK_EX55_SPLITK_COOP)
constexpr bool kSplitKCoop = CK_EX55_SPLITK_COOP != 0;
#else
constexpr bool kSplitKCoop = false;
#endif

// C, then the workspace (256-byte aligned), then the counters.
template <typename Base, typename CData>
struct SplitKCoopPartitioner : Base
{
    using Base::Base;
    // no slice offset for C: the kernel stores C itself
    template <typename KernelArgs>
    CK_TILE_HOST_DEVICE static ck_tile::index_t GetOutputOffset(const KernelArgs&,
                                                                ck_tile::index_t) noexcept
    {
        return 0;
    }
    CK_TILE_HOST_DEVICE static size_t WsOffset(ck_tile::index_t M, ck_tile::index_t N)
    {
        return (static_cast<size_t>(M) * N * sizeof(CData) + 255) / 256 * 256;
    }
    template <typename KernelArgs>
    CK_TILE_HOST_DEVICE static void* GetSplitKCoopWorkspace(const KernelArgs& kargs)
    {
        return static_cast<char*>(kargs.e_ptr) + WsOffset(kargs.M, kargs.N);
    }
    template <typename KernelArgs>
    CK_TILE_HOST_DEVICE static int32_t* GetSplitKCoopCounters(const KernelArgs& kargs)
    {
        return reinterpret_cast<int32_t*>(static_cast<char*>(GetSplitKCoopWorkspace(kargs)) +
                                          static_cast<size_t>(kargs.k_batch) * kargs.M * kargs.N *
                                              sizeof(CData));
    }
};

// -DCK_EX55_STREAMK=1 (with CK_EX55_SPLITK_COOP): cluster-level Stream-K. A group is the
// ClusterM x ClusterN tiles of one cluster; the flattened (group, K tile) space is dealt in
// contiguous ranges, one per cluster (-sk_clusters, default CUs / cluster size); a range that
// crosses groups is cut into segments (at most 3). A tile's pieces are the clusters that overlap
// its group; the in-kernel reduction sums them.
#if defined(CK_EX55_STREAMK)
constexpr bool kStreamK = CK_EX55_STREAMK != 0;
#else
constexpr bool kStreamK = false;
#endif

template <typename Base, typename CData, ck_tile::index_t CM, ck_tile::index_t CN>
struct StreamKPartitioner : SplitKCoopPartitioner<Base, CData>
{
    using Coop = SplitKCoopPartitioner<Base, CData>;
    using Coop::Coop;
    static constexpr ck_tile::index_t kMaxPieces = 8; // workspace slices
    struct Work
    {
        ck_tile::index_t i_m, i_n, it0, it1, piece, pieces;
    };
#if defined(CK_EX55_SK_MAXSEG)
    static constexpr ck_tile::index_t kMaxSegments = CK_EX55_SK_MAXSEG; // per cluster
#else
    static constexpr ck_tile::index_t kMaxSegments = 3; // per cluster
#endif
    // Cluster c of C: its range [a, b) of the flattened (group, K tile) space, cut at group
    // boundaries into segments; segment s's tile is the group's tile at (wm, wn).
    CK_TILE_HOST_DEVICE static void Range(ck_tile::index_t M,
                                          ck_tile::index_t N,
                                          ck_tile::index_t K,
                                          ck_tile::index_t c,
                                          ck_tile::index_t C,
                                          ck_tile::index_t& a,
                                          ck_tile::index_t& b,
                                          ck_tile::index_t& iters,
                                          ck_tile::long_index_t& T,
                                          ck_tile::index_t& gn)
    {
        gn                            = ck_tile::integer_divide_ceil(N, Base::NPerBlock) / CN;
        const ck_tile::index_t groups = ck_tile::integer_divide_ceil(M, Base::MPerBlock) / CM * gn;
        iters                         = K / Base::KPerBlock;
        T                             = static_cast<ck_tile::long_index_t>(groups) * iters;
        a                             = static_cast<ck_tile::index_t>(T * c / C);
        b                             = static_cast<ck_tile::index_t>(T * (c + 1) / C);
    }
    CK_TILE_HOST_DEVICE static ck_tile::index_t NumSegments(ck_tile::index_t M,
                                                            ck_tile::index_t N,
                                                            ck_tile::index_t K,
                                                            ck_tile::index_t c,
                                                            ck_tile::index_t C)
    {
        ck_tile::index_t a, b, iters, gn;
        ck_tile::long_index_t T;
        Range(M, N, K, c, C, a, b, iters, T, gn);
        return b > a ? (b - 1) / iters - a / iters + 1 : 0;
    }
    CK_TILE_HOST_DEVICE static Work MakeSegment(ck_tile::index_t M,
                                                ck_tile::index_t N,
                                                ck_tile::index_t K,
                                                ck_tile::index_t c,
                                                ck_tile::index_t C,
                                                ck_tile::index_t s,
                                                ck_tile::index_t wm,
                                                ck_tile::index_t wn)
    {
        ck_tile::index_t a, b, iters, gn;
        ck_tile::long_index_t T;
        Range(M, N, K, c, C, a, b, iters, T, gn);
        const ck_tile::index_t g  = a / iters + s;
        const ck_tile::index_t g0 = g * iters;
        const auto owner          = [&](ck_tile::long_index_t p) {
            return static_cast<ck_tile::index_t>(((p + 1) * C - 1) / T);
        };
        const ck_tile::index_t first = owner(g0);
        const ck_tile::index_t last  = owner(static_cast<ck_tile::long_index_t>(g0) + iters - 1);
        Work w;
        w.it0    = (a > g0 ? a : g0) - g0;
        w.it1    = (b < g0 + iters ? b : g0 + iters) - g0;
        w.piece  = c - first;
        w.pieces = last - first + 1;
        w.i_m    = ((g / gn) * CM + wm) * Base::MPerBlock;
        w.i_n    = ((g % gn) * CN + wn) * Base::NPerBlock;
        return w;
    }
    // The range a hardware cluster takes. Clusters are dispatched in order, so with C a multiple
    // of the group count G, cluster L takes range (L mod G) x (C / G) + L / G: the clusters that
    // run together cover all groups at the same K position and share their A and B reads in L2,
    // as split-K's grid does. Otherwise the ranges go in order.
    CK_TILE_HOST_DEVICE static ck_tile::index_t
    RangeOf(ck_tile::index_t M, ck_tile::index_t N, ck_tile::index_t L, ck_tile::index_t C)
    {
        const ck_tile::index_t G = ck_tile::integer_divide_ceil(M, Base::MPerBlock) / CM *
                                   (ck_tile::integer_divide_ceil(N, Base::NPerBlock) / CN);
        return C % G == 0 ? (L % G) * (C / G) + L / G : L;
    }
    // grid: x = CM, y = CN x clusters (one cluster per CN rows of the grid)
    template <typename KernelArgs>
    CK_TILE_DEVICE static ck_tile::index_t GetStreamKNumSegments(const KernelArgs& kargs)
    {
        const ck_tile::index_t C = ck_tile::amd_wave_read_first_lane(gridDim.y / CN);
        return NumSegments(
            kargs.M,
            kargs.N,
            kargs.K,
            RangeOf(kargs.M, kargs.N, ck_tile::amd_wave_read_first_lane(blockIdx.y / CN), C),
            C);
    }
    template <typename KernelArgs>
    CK_TILE_DEVICE static Work GetStreamKSegment(const KernelArgs& kargs, ck_tile::index_t s)
    {
        const ck_tile::index_t C = ck_tile::amd_wave_read_first_lane(gridDim.y / CN);
        return MakeSegment(
            kargs.M,
            kargs.N,
            kargs.K,
            RangeOf(kargs.M, kargs.N, ck_tile::amd_wave_read_first_lane(blockIdx.y / CN), C),
            C,
            s,
            blockIdx.x % CM,
            blockIdx.y % CN);
    }
    // counters after kMaxPieces workspace slices (kargs.k_batch is 1 for Stream-K)
    template <typename KernelArgs>
    CK_TILE_HOST_DEVICE static int32_t* GetSplitKCoopCounters(const KernelArgs& kargs)
    {
        return reinterpret_cast<int32_t*>(static_cast<char*>(Coop::GetSplitKCoopWorkspace(kargs)) +
                                          static_cast<size_t>(kMaxPieces) * kargs.M * kargs.N *
                                              sizeof(CData));
    }
};

// The partitioner with one M x N workspace slice per split (row-major C, stride N).
template <typename Base>
struct SplitKWsPartitioner : Base
{
    using Base::Base;
    template <typename KernelArgs>
    CK_TILE_HOST_DEVICE static ck_tile::index_t GetOutputOffset(const KernelArgs& kargs,
                                                                ck_tile::index_t k_id) noexcept
    {
        return k_id * kargs.M * kargs.N;
    }
};

// C[i] = sum over the k_batch slices of ws[s * n + i]: 4 elements per thread, 128-bit loads (n is a
// multiple of 4: M * N with N a multiple of the tile).
template <typename CDataType>
__global__ void
splitk_ws_reduce(const float* __restrict__ ws, CDataType* __restrict__ c, size_t n, int k_batch)
{
    const size_t q = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if(q * 4 >= n)
        return;
    const float4* w = reinterpret_cast<const float4*>(ws);
    const size_t n4 = n / 4;
    float4 x        = w[q];
    for(int sl = 1; sl < k_batch; ++sl)
    {
        const float4 y = w[sl * n4 + q];
        x.x += y.x;
        x.y += y.y;
        x.z += y.z;
        x.w += y.w;
    }
    c[4 * q + 0] = ck_tile::type_convert<CDataType>(x.x);
    c[4 * q + 1] = ck_tile::type_convert<CDataType>(x.y);
    c[4 * q + 2] = ck_tile::type_convert<CDataType>(x.z);
    c[4 * q + 3] = ck_tile::type_convert<CDataType>(x.w);
}

using ADataType      = ck_tile::fp8_t;
using BDataType      = ck_tile::fp8_t;
using ScaleDataType  = ck_tile::e8m0_t;
using AccDataType    = float;
using RowMajor       = ck_tile::tensor_layout::gemm::RowMajor;
using ColumnMajor    = ck_tile::tensor_layout::gemm::ColumnMajor;
using ALayout        = RowMajor;
using BLayout        = ColumnMajor;
using CLayout        = RowMajor;
constexpr int kScale = 32; // K elements per scale

#if defined(CK_EX55_A_ROW_PREFETCH) || defined(CK_EX55_WMMA_K16) || \
    defined(CK_EX55_MX_SCALE_LDS) || defined(CK_EX55_MX_SCALE_WIDE) || defined(CK_EX55_RA)
// Pipeline policy options (compile time, every instance of the binary):
//   -DCK_EX55_WMMA_K16=1           kWmmaK1PerLane16: fp8 WMMA with 16-byte per-lane K chunks
//                                   (implied by -DCK_EX55_RA)
//   -DCK_EX55_A_ROW_PREFETCH=1      kStreamARowPrefetch
//   -DCK_EX55_A_ROW_PREFETCH_DEPTH=N kStreamARowPrefetchDepth
//   -DCK_EX55_MX_SCALE_WIDE=1       kMxScaleWide: swizzled scales, 128-bit global loads
//   -DCK_EX55_MX_SCALE_LDS=1        kMxScaleLds: swizzled scales staged in LDS (the read-ahead loop
//                                   needs it); the host lays the scales out, see
//                                   ck_tile::mx_scale_swizzle_comp_tdm_v3
//   -DCK_EX55_RA=1                  kReadAhead: the read-ahead K loop. Its options:
//     _RA_CB=1 | 2                    cluster barriers (2: with the early signal)
//     _RA_SPLITA=1                    A in halves too
//     _RA_LATEAT=N                    the last reads of a buffer N WMMAs into the second half
//     _RA_BLOCKB=0 | 1                B in halves (0) or all of the next K atom's B at once (1)
//     _RA_GL2=D                       L2 prefetch D K tiles ahead (_RA_GL2_SCALES=1: scales too)
//     _RA_GL2_HOIST=1                 the prefetch setup computed once before the K loop
//     _RA_PACK=1                      packed scale registers
//     _RA_ANYK=1                      any K tile count and a partial last K tile
struct Ex55Policy : ck_tile::GemmPipelineAgBgCrCompTDMV3Policy
{
#if defined(CK_EX55_MX_SCALE_LDS)
    [[maybe_unused]] static constexpr bool kMxScaleLds = CK_EX55_MX_SCALE_LDS != 0;
#endif
#if defined(CK_EX55_MX_SCALE_WIDE)
    [[maybe_unused]] static constexpr bool kMxScaleWide = CK_EX55_MX_SCALE_WIDE != 0;
#endif
#if defined(CK_EX55_A_ROW_PREFETCH)
    [[maybe_unused]] static constexpr bool kStreamARowPrefetch = CK_EX55_A_ROW_PREFETCH != 0;
#endif
#if defined(CK_EX55_A_ROW_PREFETCH_DEPTH)
    [[maybe_unused]] static constexpr ck_tile::index_t kStreamARowPrefetchDepth =
        CK_EX55_A_ROW_PREFETCH_DEPTH;
#endif
#if defined(CK_EX55_WMMA_K16)
    [[maybe_unused]] static constexpr bool kWmmaK1PerLane16 = CK_EX55_WMMA_K16 != 0;
#endif
#if defined(CK_EX55_RA)
    [[maybe_unused]] static constexpr bool kReadAhead = CK_EX55_RA != 0;
#endif
#if defined(CK_EX55_RA_CB)
    [[maybe_unused]] static constexpr bool kReadAheadCluster      = CK_EX55_RA_CB != 0;
    [[maybe_unused]] static constexpr bool kReadAheadClusterEarly = CK_EX55_RA_CB == 2;
#endif
#if defined(CK_EX55_RA_SPLITA)
    [[maybe_unused]] static constexpr bool kReadAheadSplitA = CK_EX55_RA_SPLITA != 0;
#endif
#if defined(CK_EX55_RA_LATEAT)
    [[maybe_unused]] static constexpr ck_tile::index_t kReadAheadLateAt = CK_EX55_RA_LATEAT;
#endif
#if defined(CK_EX55_RA_BLOCKB)
    [[maybe_unused]] static constexpr bool kReadAheadBlockB = CK_EX55_RA_BLOCKB != 0;
#endif
#if defined(CK_EX55_RA_GL2)
    [[maybe_unused]] static constexpr ck_tile::index_t kReadAheadGl2Dist = CK_EX55_RA_GL2;
#endif
#if defined(CK_EX55_RA_GL2_SCALES)
    [[maybe_unused]] static constexpr bool kReadAheadGl2Scales = CK_EX55_RA_GL2_SCALES != 0;
#endif
#if defined(CK_EX55_RA_GL2_HOIST)
    [[maybe_unused]] static constexpr bool kReadAheadGl2Hoist = CK_EX55_RA_GL2_HOIST != 0;
#endif
#if defined(CK_EX55_RA_PACK)
    [[maybe_unused]] static constexpr bool kReadAheadPackScales = CK_EX55_RA_PACK != 0;
#endif
#if defined(CK_EX55_RA_ANYK)
    [[maybe_unused]] static constexpr bool kReadAheadAnyK = CK_EX55_RA_ANYK != 0;
#endif
};
#else
using Ex55Policy = ck_tile::GemmPipelineAgBgCrCompTDMV3Policy;
#endif

constexpr ck_tile::index_t kWarpK = 128;

// One compiled kernel per (tile, epilogue, C type, cluster). The configuration follows the
// gfx1250 MX gtests (test_mx_gemm_pipeline_util.hpp): transposed C for row-major C and a square
// warp tile, and an unpacked C tile for the CShuffle epilogue (comp_tdm_v3's block GEMM does not
// pack). With Cluster > 1 the workgroups launch in Cluster x Cluster clusters
// (ClusterTileGemmShape, GemmClusterTilePartitioner), as in the MX gtests' cluster rows.
template <ck_tile::index_t TileM,
          ck_tile::index_t TileN,
          ck_tile::index_t TileK,
          ck_tile::index_t WarpsM,
          ck_tile::index_t WarpsN,
          bool TdmEpi,
          typename CDataType_,
          ck_tile::index_t WarpTile = 16,
          ck_tile::index_t ClusterM = 1,
          ck_tile::index_t ClusterN = ClusterM>
struct Instance
{
    using CDataType                             = CDataType_;
    static constexpr bool kPad                  = !TdmEpi; // CShuffle: partial C tiles; TDM clips
    static constexpr bool kTransC               = true;
    static constexpr ck_tile::index_t kTileM    = TileM;
    static constexpr ck_tile::index_t kTileN    = TileN;
    static constexpr ck_tile::index_t kWarpM    = WarpTile;
    static constexpr ck_tile::index_t kWarpN    = WarpTile;
    static constexpr bool kCluster              = ClusterM * ClusterN > 1;
    static constexpr ck_tile::index_t kClusterM = ClusterM;
    static constexpr ck_tile::index_t kClusterN = ClusterN;
    using TileShape =
        std::conditional_t<kCluster,
                           ck_tile::ClusterTileGemmShape<ck_tile::sequence<ClusterM, ClusterN, 1>,
                                                         ck_tile::sequence<TileM, TileN, TileK>,
                                                         ck_tile::sequence<WarpsM, WarpsN, 1>,
                                                         ck_tile::sequence<kWarpM, kWarpN, kWarpK>>,
                           ck_tile::TileGemmShape<ck_tile::sequence<TileM, TileN, TileK>,
                                                  ck_tile::sequence<WarpsM, WarpsN, 1>,
                                                  ck_tile::sequence<kWarpM, kWarpN, kWarpK>>>;
    using BasePartitioner =
        std::conditional_t<kCluster,
                           ck_tile::GemmClusterTilePartitioner<TileShape>,
                           ck_tile::GemmSpatiallyLocalTilePartitioner<TileShape, 8, 4>>;
    using Partitioner = std::conditional_t<
        kSplitKCoop,
        std::conditional_t<kStreamK,
                           StreamKPartitioner<BasePartitioner, CDataType, ClusterM, ClusterN>,
                           SplitKCoopPartitioner<BasePartitioner, CDataType>>,
        std::conditional_t<kSplitKWs, SplitKWsPartitioner<BasePartitioner>, BasePartitioner>>;
    // the GEMM's output: f32 workspace slices with CK_EX55_SPLITK_WS, else C
    using GemmCDataType = std::conditional_t<kSplitKWs, float, CDataType>;
    using Traits        = ck_tile::TileGemmUniversalTraits<kPad,
                                                           kPad,
                                                           false, // kPadK (MX GEMM forbids it)
                                                           true,  // DoubleSmemBuffer
                                                           ALayout,
                                                           BLayout,
                                                           CLayout,
                                                           kTransC,
                                                           false,  // StructuredSparsity
                                                           false,  // Persistent
                                                           1,      // NumWaveGroups
                                                           false>; // Preshuffle
    using Problem       = ck_tile::MxGemmPipelineProblem<ADataType,
                                                         BDataType,
                                                         AccDataType,
                                                         TileShape,
                                                         Traits,
                                                         ck_tile::GemmPipelineScheduler::Intrawave,
                                                         ck_tile::element_wise::PassThrough,
                                                         ck_tile::element_wise::PassThrough,
                                                         ADataType,
                                                         BDataType,
                                                         ScaleDataType,
                                                         ScaleDataType,
                                                         kScale>;
#if defined(CK_EX55_RA_STAGES) // SCRATCH: kReadAheadStages for the 128-wide K tile instances only
    struct Ex55PolicyStages : Ex55Policy
    {
        static constexpr ck_tile::index_t kReadAheadStages = CK_EX55_RA_STAGES;
#if defined(CK_EX55_RA_PA)
        static constexpr bool kReadAheadPublishAhead = CK_EX55_RA_PA != 0;
#endif
    };
    using PipelinePolicy = std::conditional_t<TileK == 128, Ex55PolicyStages, Ex55Policy>;
#else
    using PipelinePolicy = Ex55Policy;
#endif
    using Pipeline        = ck_tile::GemmPipelineAgBgCrCompTDMV3<Problem, PipelinePolicy>;
    using EpilogueProblem = ck_tile::CShuffleEpilogueProblem<ADataType,
                                                             BDataType,
                                                             ck_tile::tuple<>,
                                                             AccDataType,
                                                             GemmCDataType,
                                                             ck_tile::tuple<>,
                                                             CLayout,
                                                             ck_tile::element_wise::PassThrough,
                                                             TileM,
                                                             TileN,
                                                             WarpsM,
                                                             WarpsN,
                                                             kWarpM,
                                                             kWarpN,
                                                             kWarpK,
                                                             Problem::TransposeC,
                                                             1,     // kNumWaveGroups
                                                             false, // FixedVectorSize
                                                             1,     // VectorSizeC
                                                             1,     // BlockedXDLN_PerWarp
                                                             true,  // DoubleSmemBuffer
                                                             ADataType,
                                                             BDataType,
                                                             false>; // TilesPacked
#if defined(CK_EX55_EPI_DIRECT) // SCRATCH: C stored straight from registers (no LDS, no TDM)
    using TdmEpi_ = ck_tile::DefaultGemm2DEpilogue<
        ck_tile::DefaultGemm2DEpilogueProblem<ADataType,
                                              BDataType,
                                              ck_tile::tuple<>,
                                              AccDataType,
                                              GemmCDataType,
                                              ck_tile::tuple<>,
                                              CLayout,
                                              ck_tile::element_wise::PassThrough,
                                              TileM,
                                              TileN,
                                              false,
                                              false,
                                              kWarpM,
                                              kWarpN,
                                              kWarpK,
                                              Problem::TransposeC,
                                              true>>;
#elif defined(CK_EX55_EPI_STAGE) // SCRATCH: staged TDM epilogue (M iterations per slab, buffers)
#if !defined(CK_EX55_EPI_BUFS)
#define CK_EX55_EPI_BUFS 2
#endif
    static constexpr ck_tile::index_t kEpiMIter = TileM / (WarpsM * kWarpM);
    using TdmEpi_                               = std::conditional_t<
                                      kEpiMIter % CK_EX55_EPI_STAGE == 0 && kEpiMIter / CK_EX55_EPI_STAGE >= 2,
                                      ck_tile::TdmEpilogueStaged<EpilogueProblem, CK_EX55_EPI_STAGE, CK_EX55_EPI_BUFS>,
                                      ck_tile::TdmEpilogue<EpilogueProblem>>;
#else
    using TdmEpi_ = std::conditional_t<kRebaseE,
                                       ck_tile::TdmEpilogueRebaseE<EpilogueProblem>,
                                       ck_tile::TdmEpilogue<EpilogueProblem>>;
#endif
    using Epilogue =
        std::conditional_t<TdmEpi, TdmEpi_, ck_tile::CShuffleEpilogue<EpilogueProblem>>;
    using Kernel = ck_tile::MxGemmKernel<Partitioner, Pipeline, Epilogue>;
};

#define BENCH_HIP_CHECK(expr)                                                                    \
    do                                                                                           \
    {                                                                                            \
        const hipError_t bench_err_ = (expr);                                                    \
        if(bench_err_ != hipSuccess)                                                             \
        {                                                                                        \
            throw std::runtime_error(std::string("HIP error ") + hipGetErrorString(bench_err_) + \
                                     " at " + __FILE__ + ":" + std::to_string(__LINE__));        \
        }                                                                                        \
    } while(0)

uint64_t splitmix64(uint64_t x)
{
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

template <typename F>
void parallel_for(size_t n, F&& f)
{
    const unsigned hc = std::thread::hardware_concurrency();
    const size_t nt   = std::min<size_t>(hc == 0 ? 8u : std::min(hc, 64u), std::max<size_t>(n, 1));
    std::vector<std::thread> th;
    for(size_t t = 0; t < nt; ++t)
        th.emplace_back([&, t] {
            for(size_t i = n * t / nt; i < n * (t + 1) / nt; ++i)
                f(i);
        });
    for(auto& x : th)
        x.join();
}

// The reference rounded once to C's type, as raw bits, for the bit-for-bit checks.
template <typename CDataType>
uint16_t c_bits(double x)
{
    return ck_tile::bit_cast<uint16_t>(ck_tile::type_convert<CDataType>(static_cast<float>(x)));
}

template <typename CDataType>
constexpr double unit_roundoff()
{
    return std::is_same_v<CDataType, ck_tile::bf16_t> ? 0x1p-8 : 0x1p-11;
}

// verify-sparse: the largest sum|terms| whose output must be exact at any k_batch. Partial sums
// are multiples of 1/4, which C holds exactly up to 2^(p-2); half of that leaves a margin.
template <typename CDataType>
constexpr double sparse_exact_limit()
{
    return std::is_same_v<CDataType, ck_tile::bf16_t> ? 32.0 : 256.0;
}

struct Problem3
{
    ck_tile::index_t M, N, K;
};

double tflops(const Problem3& p, double ms)
{
    return 2.0 * p.M * p.N * static_cast<double>(p.K) / (ms * 1e-3) / 1e12;
}

struct DeviceBuffers
{
    void* a  = nullptr;
    void* b  = nullptr;
    void* sa = nullptr;
    void* sb = nullptr;
    void* c  = nullptr;
    void* ws = nullptr;
    ~DeviceBuffers()
    {
        for(void* p : {a, b, sa, sb, c, ws})
            if(p != nullptr)
                (void)hipFree(p);
    }
};

// Host operands: element values and per-(row, K block) scale exponents, plus the encoded bytes.
struct HostOperand
{
    std::vector<ADataType> q;       // rows x K, fp8
    std::vector<float> v;           // rows x K, decoded fp8 values
    std::vector<int8_t> e;          // rows x ceil(K / 32), scale exponents
    std::vector<ScaleDataType> raw; // padded_rows x ScaleRowBytes(K), E8M0 (natural layout)
};

// Scale blocks of a row (the last one partial when K is not a multiple of 32), and the bytes of a
// natural scale row: whole 128-K packs of four, the padding E8M0 1.0.
ck_tile::index_t ScaleBlocks(ck_tile::index_t K) { return ck_tile::integer_divide_ceil(K, kScale); }
ck_tile::index_t ScaleRowBytes(ck_tile::index_t K)
{
    return ck_tile::integer_least_multiple(ScaleBlocks(K), 4);
}

HostOperand make_operand(ck_tile::index_t rows,
                         ck_tile::index_t padded_rows,
                         ck_tile::index_t K,
                         bool sparse,
                         float sigma,
                         uint64_t seed,
                         uint64_t id)
{
    const ck_tile::index_t ks  = ScaleBlocks(K);
    const ck_tile::index_t ksr = ScaleRowBytes(K);
    HostOperand o;
    o.q.resize(static_cast<size_t>(rows) * K);
    o.v.resize(o.q.size());
    o.e.resize(static_cast<size_t>(rows) * ks);
    o.raw.assign(static_cast<size_t>(padded_rows) * ksr, ScaleDataType{static_cast<uint8_t>(127)});
    const double density = std::min(1.0, std::sqrt(16.0 / static_cast<double>(K)));
    parallel_for(static_cast<size_t>(rows), [&](size_t r) {
        std::mt19937_64 g(splitmix64(seed ^ splitmix64(id * 0x100000000ull + r)));
        std::uniform_real_distribution<double> du(0.0, 1.0);
        std::uniform_int_distribution<int> ds(0, 3);
        std::normal_distribution<float> dn(0.f, sigma);
        std::uniform_int_distribution<int> de(sparse ? -1 : -2, sparse ? 1 : 2);
        static constexpr float kSparse[4] = {-2.f, -1.f, 1.f, 2.f};
        for(ck_tile::index_t k = 0; k < K; ++k)
        {
            const float x  = sparse ? (du(g) < density ? kSparse[ds(g)] : 0.f) : dn(g);
            const size_t i = r * K + k;
            o.q[i]         = ck_tile::type_convert<ADataType>(x);
            o.v[i]         = ck_tile::type_convert<float>(o.q[i]);
        }
        for(ck_tile::index_t b = 0; b < ks; ++b)
        {
            const int ex       = de(g);
            o.e[r * ks + b]    = static_cast<int8_t>(ex);
            o.raw[r * ksr + b] = ScaleDataType{static_cast<uint8_t>(127 + ex)};
        }
    });
    return o;
}

template <typename Inst>
int run_impl(const ck_tile::ArgParser& arg, const std::string& bench_name)
{
    using Kernel    = typename Inst::Kernel;
    using CDataType = typename Inst::CDataType;
    const Problem3 p{arg.get_int("m"), arg.get_int("n"), arg.get_int("k")};
    const std::string mode = arg.get_str("mode");
    const uint64_t seed    = arg.get_uint64("seed");
    const float sigma      = arg.get_float("sigma");
    const int k_batch      = arg.get_int("k_batch");
    const bool is_verify   = mode == "verify-sparse" || mode == "verify-rand";
    const bool is_peak     = mode == "peak";
    if(!is_verify && !is_peak && mode != "sustained")
    {
        std::printf("unknown -mode=%s (verify-sparse, verify-rand, peak, sustained)\n",
                    mode.c_str());
        return 2;
    }
    // (the swizzled scale layouts take any K, a partial last K tile included; the gfx1250
    // pre-shuffle of the other scale paths needs whole 128-K packs)
    constexpr bool kAnyK = Inst::Pipeline::kMxScaleSwizzled;
    if(p.M <= 0 || p.N <= 0 || p.K <= 0 || (!kAnyK && p.K % 128 != 0) || k_batch < 1)
    {
        std::printf(
            "need M, N > 0, K > 0 (a multiple of 128 without swizzled scales) and k_batch >= 1; "
            "got %d %d %d %d\n",
            p.M,
            p.N,
            p.K,
            k_batch);
        return 2;
    }
    const bool sparse = mode == "verify-sparse" || (!is_verify && arg.get_str("data") == "sparse");
    int warmup = arg.get_int("warmup"), repeat = arg.get_int("repeat");
    int rounds = arg.get_int("rounds"), gap_ms = arg.get_int("gap_ms");
    if(warmup < 0)
        warmup = is_peak ? 1 : 50;
    if(repeat < 0)
        repeat = is_peak ? 3 : 100;
    if(rounds < 0)
        rounds = is_peak ? 15 : 1;
    if(gap_ms < 0)
        gap_ms = is_peak ? 25 : 0;

    int dev = 0;
    BENCH_HIP_CHECK(hipGetDevice(&dev));
    hipDeviceProp_t prop;
    BENCH_HIP_CHECK(hipGetDeviceProperties(&prop, dev));
    std::printf("{\"type\":\"info\",\"bench\":\"%s\",\"kernel\":\"%s\",\"device\":\"%s\","
                "\"arch\":\"%s\",\"cus\":%d,\"hip_version\":%d}\n",
                bench_name.c_str(),
                Kernel::GetName().c_str(),
                prop.name,
                prop.gcnArchName,
                prop.multiProcessorCount,
                HIP_VERSION);

    // Scales: natural (rows, K / 32) E8M0, rows padded as the gtests do, then pre-shuffled into
    // the device layout.
    const ck_tile::index_t ks  = ScaleBlocks(p.K);
    const ck_tile::index_t ksr = ScaleRowBytes(p.K);
    const ck_tile::index_t pad_m =
        ck_tile::integer_least_multiple(p.M, std::max<ck_tile::index_t>(Inst::kTileM, 32));
    const ck_tile::index_t pad_n =
        ck_tile::integer_least_multiple(p.N, std::max<ck_tile::index_t>(Inst::kTileN, 32));
    const auto t_fill   = std::chrono::steady_clock::now();
    const HostOperand a = make_operand(p.M, pad_m, p.K, sparse, sigma, seed, 0);
    const HostOperand b = make_operand(p.N, pad_n, p.K, sparse, sigma, seed, 1);
    std::vector<ScaleDataType> sa_dev(a.raw.size()), sb_dev(b.raw.size());
    if constexpr(Inst::Pipeline::kMxScaleSwizzled)
    {
        // the swizzled layout, whole K tiles (see ck_tile::mx_scale_swizzle_comp_tdm_v3)
        using BW = typename Inst::TileShape::BlockWarps;
        sa_dev   = ck_tile::mx_scale_swizzle_comp_tdm_v3(a.raw.data(),
                                                       pad_m,
                                                       ksr,
                                                       Inst::kTileM,
                                                       BW::at(ck_tile::number<0>{}),
                                                       Inst::kWarpM,
                                                       Inst::TileShape::kK,
                                                       Inst::Pipeline::kMxScaleLdsActive);
        sb_dev   = ck_tile::mx_scale_swizzle_comp_tdm_v3(b.raw.data(),
                                                       pad_n,
                                                       ksr,
                                                       Inst::kTileN,
                                                       BW::at(ck_tile::number<1>{}),
                                                       Inst::kWarpN,
                                                       Inst::TileShape::kK,
                                                       Inst::Pipeline::kMxScaleLdsActive);
    }
    else
    {
        ck_tile::preShuffleScaleBuffer_gfx1250<ScaleDataType, kScale, true>(
            a.raw.data(), sa_dev.data(), pad_m, ksr, Inst::kWarpM);
        ck_tile::preShuffleScaleBuffer_gfx1250<ScaleDataType, kScale, true>(
            b.raw.data(), sb_dev.data(), pad_n, ksr, Inst::kWarpN);
    }
    std::printf("host fill (%s, seed %llu): %.1f s\n",
                sparse ? "sparse" : "rand",
                static_cast<unsigned long long>(seed),
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t_fill).count());

    const size_t c_elems = static_cast<size_t>(p.M) * p.N;
    DeviceBuffers d;
    BENCH_HIP_CHECK(hipMalloc(&d.a, a.q.size()));
    BENCH_HIP_CHECK(hipMalloc(&d.b, b.q.size()));
    BENCH_HIP_CHECK(hipMalloc(&d.sa, sa_dev.size()));
    BENCH_HIP_CHECK(hipMalloc(&d.sb, sb_dev.size()));
    if constexpr(kSplitKCoop)
    {
        using P             = typename Inst::Partitioner;
        const size_t slices = kStreamK ? 8 : static_cast<size_t>(k_batch); // kMaxPieces
        const size_t bytes  = P::WsOffset(p.M, p.N) + c_elems * slices * sizeof(CDataType) +
                             static_cast<size_t>(ck_tile::integer_divide_ceil(p.M, Inst::kTileM)) *
                                 ck_tile::integer_divide_ceil(p.N, Inst::kTileN) * sizeof(int32_t);
        BENCH_HIP_CHECK(hipMalloc(&d.c, bytes));
        BENCH_HIP_CHECK(hipMemset(d.c, 0, bytes)); // the counters start at 0, once
    }
    else
        BENCH_HIP_CHECK(hipMalloc(&d.c, c_elems * sizeof(CDataType)));
    BENCH_HIP_CHECK(hipMemcpy(d.a, a.q.data(), a.q.size(), hipMemcpyHostToDevice));
    BENCH_HIP_CHECK(hipMemcpy(d.b, b.q.data(), b.q.size(), hipMemcpyHostToDevice));
    BENCH_HIP_CHECK(hipMemcpy(d.sa, sa_dev.data(), sa_dev.size(), hipMemcpyHostToDevice));
    BENCH_HIP_CHECK(hipMemcpy(d.sb, sb_dev.data(), sb_dev.size(), hipMemcpyHostToDevice));
    BENCH_HIP_CHECK(hipMemset(d.c, 0, c_elems * sizeof(CDataType)));
    if constexpr(kSplitKWs)
        BENCH_HIP_CHECK(hipMalloc(&d.ws, c_elems * k_batch * sizeof(float)));

    const ck_tile::MxGemmHostArgs<1, 1, 0> args({static_cast<const void*>(d.a)},
                                                {static_cast<const void*>(d.sa)},
                                                {static_cast<const void*>(d.b)},
                                                {static_cast<const void*>(d.sb)},
                                                {},
                                                kSplitKWs ? d.ws : d.c,
                                                k_batch,
                                                p.M,
                                                p.N,
                                                p.K,
                                                {p.K},
                                                {p.K},
                                                {},
                                                p.N);
    const auto kargs = Kernel::MakeKernelArgs(args);
    if(!Kernel::IsSupportedArgument(kargs))
    {
        std::printf("{\"type\":\"reject\",\"bench\":\"%s\",\"M\":%d,\"N\":%d,\"K\":%d,"
                    "\"k_batch\":%d,\"reason\":\"Kernel::IsSupportedArgument (set "
                    "CK_TILE_LOGGING=1 for details)\"}\n",
                    bench_name.c_str(),
                    p.M,
                    p.N,
                    p.K,
                    k_batch);
        return 2;
    }
    hipStream_t stream = nullptr;
#if defined(CK_TILE_EXP_TILES_PER_WG) // SCRATCH: N tiles per workgroup (MxGemmKernel loops)
    dim3 grids =
        Kernel::GridSize(p.M,
                         static_cast<ck_tile::index_t>(
                             ck_tile::integer_divide_ceil(
                                 p.N,
                                 static_cast<ck_tile::index_t>(Inst::kTileN * Inst::kClusterN *
                                                               CK_TILE_EXP_TILES_PER_WG)) *
                             Inst::kTileN * Inst::kClusterN),
                         k_batch);
#else
    dim3 grids = Kernel::GridSize(p.M, p.N, k_batch);
#endif
    if constexpr(kStreamK)
    {
        // one cluster per CN rows of the grid; the decomposition must be one segment per cluster
        // (milestone 1) and at most 8 pieces per tile
        constexpr ck_tile::index_t CM = Inst::kClusterM, CN = Inst::kClusterN;
        using P = typename Inst::Partitioner;
        int C   = arg.get_int("sk_clusters");
        if(C <= 0)
            C = prop.multiProcessorCount / (CM * CN);
        const ck_tile::index_t tiles_m = ck_tile::integer_divide_ceil(p.M, Inst::kTileM);
        const ck_tile::index_t tiles_n = ck_tile::integer_divide_ceil(p.N, Inst::kTileN);
        bool ok = tiles_m % CM == 0 && tiles_n % CN == 0 && p.K % Inst::TileShape::kK == 0;
        for(int c = 0; ok && c < C; ++c)
        {
            const ck_tile::index_t ns = P::NumSegments(p.M, p.N, p.K, c, C);
            ok                        = ns >= 1 && ns <= P::kMaxSegments;
            for(ck_tile::index_t sg = 0; ok && sg < ns; ++sg)
            {
                const auto w = P::MakeSegment(p.M, p.N, p.K, c, C, sg, 0, 0);
                ok           = w.it1 > w.it0 && w.pieces <= P::kMaxPieces;
            }
        }
        if(!ok)
        {
            std::printf("{\"type\":\"reject\",\"bench\":\"%s\",\"reason\":\"Stream-K: %d "
                        "clusters: more than 3 segments per cluster or 8 pieces per tile\"}\n",
                        bench_name.c_str(),
                        C);
            return 2;
        }
        grids = dim3(CM, CN * C, 1);
    }
    const dim3 blocks = Kernel::BlockSize();
    if constexpr(kSplitKCoop)
    {
        // every workgroup must be resident at once: the grid within CUs x occupancy
        const long long wgs = static_cast<long long>(grids.x) * grids.y * grids.z;
        const long long cap = Kernel::MaxOccupancyGridSize(ck_tile::stream_config{stream}).x;
#if defined(CK_TILE_EXP_COOP_CLUSTER) // co-scheduled clusters: no residency precondition
        if(false)
#else
        if((k_batch > 1 || kStreamK) && wgs > cap)
#endif
        {
            std::printf("{\"type\":\"reject\",\"bench\":\"%s\",\"reason\":\"split-K coop: %lld "
                        "workgroups > %lld resident\"}\n",
                        bench_name.c_str(),
                        wgs,
                        cap);
            return 2;
        }
    }
    dim3 cluster_dim = dim3(1, 1, 1);
    if constexpr(Inst::kCluster)
        cluster_dim = Kernel::ClusterSize();
#if defined(CK_TILE_EXP_COOP_CLUSTER) // SCRATCH: the K splits in the cluster's z
    cluster_dim.z = static_cast<unsigned>(k_batch);
    if(cluster_dim.x * cluster_dim.y * cluster_dim.z > 16 || grids.z != cluster_dim.z)
    {
        std::printf("{\"type\":\"reject\",\"bench\":\"%s\",\"reason\":\"coop cluster: "
                    "%ux%ux%u cluster, grid z %u\"}\n",
                    bench_name.c_str(),
                    cluster_dim.x,
                    cluster_dim.y,
                    cluster_dim.z,
                    grids.z);
        return 2;
    }
#endif
    auto launch = [&] {
        if(k_batch > 1 && !kSplitKWs && !kSplitKCoop)
            BENCH_HIP_CHECK(hipMemsetAsync(d.c, 0, c_elems * sizeof(CDataType), stream));
        if constexpr(Inst::kCluster)
            ck_tile::launch_kernel(
                ck_tile::stream_config{stream, false},
                ck_tile::make_kernel<1>(Kernel{}, cluster_dim, grids, blocks, 0, kargs));
        else
            ck_tile::launch_kernel(ck_tile::stream_config{stream, false},
                                   ck_tile::make_kernel<1>(Kernel{}, grids, blocks, 0, kargs));
        static const bool ws_noreduce = std::getenv("CK_EX55_WS_NOREDUCE") != nullptr;
        if constexpr(kSplitKWs)
            if(!ws_noreduce)
            {
                constexpr int kThreads = 256;
                const size_t blocks_r  = (c_elems / 4 + kThreads - 1) / kThreads;
                splitk_ws_reduce<CDataType>
                    <<<dim3(static_cast<unsigned>(blocks_r)), dim3(kThreads), 0, stream>>>(
                        static_cast<const float*>(d.ws),
                        static_cast<CDataType*>(d.c),
                        c_elems,
                        k_batch);
            }
    };

    if(is_verify)
    {
        const int launches  = std::max(1, arg.get_int("verify_launches"));
        const std::string c = arg.get_str("check");
        const bool full     = c == "full" || (c == "auto" && static_cast<double>(p.M) * p.N * p.K <=
                                                             8589934592.0); // 2^33
        std::vector<CDataType> out(c_elems), first(c_elems);
        size_t nondeterministic = 0;
        for(int l = 0; l < launches; ++l)
        {
            BENCH_HIP_CHECK(hipMemset(d.c, 0, c_elems * sizeof(CDataType)));
            launch();
            BENCH_HIP_CHECK(hipGetLastError());
            BENCH_HIP_CHECK(hipDeviceSynchronize());
            BENCH_HIP_CHECK(
                hipMemcpy(out.data(), d.c, c_elems * sizeof(CDataType), hipMemcpyDeviceToHost));
            if(l == 0)
                first = out;
            else if(std::memcmp(first.data(), out.data(), c_elems * sizeof(CDataType)) != 0)
                ++nondeterministic;
        }

        // Points: every output, or a sample per 256x256 tile plus its corners.
        std::vector<std::pair<ck_tile::index_t, ck_tile::index_t>> pts;
        if(full)
        {
            pts.reserve(c_elems);
            for(ck_tile::index_t m = 0; m < p.M; ++m)
                for(ck_tile::index_t n = 0; n < p.N; ++n)
                    pts.emplace_back(m, n);
        }
        else
        {
            std::mt19937_64 g(splitmix64(seed ^ 0x5A5A5A5Aull));
            const int per_tile = arg.get_int("check_per_tile");
            for(ck_tile::index_t tm = 0; tm < p.M; tm += 256)
                for(ck_tile::index_t tn = 0; tn < p.N; tn += 256)
                {
                    const ck_tile::index_t m1 = std::min(p.M, tm + 256) - 1;
                    const ck_tile::index_t n1 = std::min(p.N, tn + 256) - 1;
                    pts.emplace_back(tm, tn);
                    pts.emplace_back(tm, n1);
                    pts.emplace_back(m1, tn);
                    pts.emplace_back(m1, n1);
                    std::uniform_int_distribution<ck_tile::index_t> dm(tm, m1), dn(tn, n1);
                    for(int i = 0; i < per_tile; ++i)
                        pts.emplace_back(dm(g), dn(g));
                }
        }
        // Reference in double: sum over K of a * 2^ea * b * 2^eb.
        std::vector<double> refs(pts.size()), sabs(pts.size());
        const auto t_ref = std::chrono::steady_clock::now();
        parallel_for(pts.size(), [&](size_t i) {
            const auto [m, n] = pts[i];
            const float* pa   = &a.v[static_cast<size_t>(m) * p.K];
            const float* pb   = &b.v[static_cast<size_t>(n) * p.K];
            const int8_t* ea  = &a.e[static_cast<size_t>(m) * ks];
            const int8_t* eb  = &b.e[static_cast<size_t>(n) * ks];
            double s = 0, sa = 0;
            for(ck_tile::index_t blk = 0; blk < ks; ++blk)
            {
                double part = 0, part_abs = 0;
                const int len = std::min<ck_tile::index_t>(kScale, p.K - blk * kScale);
                for(int j = 0; j < len; ++j)
                {
                    const double prod = static_cast<double>(pa[blk * kScale + j]) *
                                        static_cast<double>(pb[blk * kScale + j]);
                    part += prod;
                    part_abs += std::fabs(prod);
                }
                const double sc = std::ldexp(1.0, ea[blk] + eb[blk]);
                s += part * sc;
                sa += part_abs * sc;
            }
            refs[i] = s;
            sabs[i] = sa;
        });
        const double ref_s =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t_ref).count();

        constexpr double u  = unit_roundoff<CDataType>();
        size_t bad          = 0;
        size_t exact_points = 0;
        double max_abs      = 0;
        for(size_t i = 0; i < pts.size(); ++i)
        {
            const auto [m, n]       = pts[i];
            const CDataType got     = first[static_cast<size_t>(m) * p.N + n];
            const double gotf       = ck_tile::type_convert<float>(got);
            const double err        = std::fabs(gotf - refs[i]);
            const bool exact_sparse = sparse && sabs[i] <= sparse_exact_limit<CDataType>();
            exact_points += exact_sparse;
            const bool ok = exact_sparse
                                ? ck_tile::bit_cast<uint16_t>(got) == c_bits<CDataType>(refs[i])
                                : err <= std::fabs(refs[i]) * u + k_batch * sabs[i] * u;
            max_abs       = std::max(max_abs, err);
            if(!ok && bad++ < 5)
                std::printf("mismatch m=%d n=%d ref=%.9g got=%.9g sum|terms|=%.6g\n",
                            m,
                            n,
                            refs[i],
                            gotf,
                            sabs[i]);
        }
        const bool pass = bad == 0 && (nondeterministic == 0 || k_batch > 1);
        std::printf("{\"type\":\"verify\",\"bench\":\"%s\",\"mode\":\"%s\",\"M\":%d,\"N\":%d,"
                    "\"K\":%d,\"k_batch\":%d,\"seed\":%llu,\"check\":\"%s\",\"checked\":%zu,"
                    "\"exact_checked\":%zu,\"bad\":%zu,\"launches\":%d,"
                    "\"nondeterministic_launches\":%zu,\"max_abs_err\":%.6g,\"ref_seconds\":%.1f,"
                    "\"result\":\"%s\"}\n",
                    bench_name.c_str(),
                    mode.c_str(),
                    p.M,
                    p.N,
                    p.K,
                    k_batch,
                    static_cast<unsigned long long>(seed),
                    full ? "full" : "sample",
                    pts.size(),
                    exact_points,
                    bad,
                    launches,
                    nondeterministic,
                    max_abs,
                    ref_s,
                    pass ? "PASS" : "FAIL");
        return pass ? 0 : 1;
    }

    // Timed modes.
    hipEvent_t start, stop;
    BENCH_HIP_CHECK(hipEventCreate(&start));
    BENCH_HIP_CHECK(hipEventCreate(&stop));
    std::vector<double> samples;
    for(int r = 0; r < rounds; ++r)
    {
        BENCH_HIP_CHECK(hipDeviceSynchronize());
        if(gap_ms > 0)
            std::this_thread::sleep_for(std::chrono::milliseconds(gap_ms));
        for(int w = 0; w < warmup; ++w)
            launch();
        BENCH_HIP_CHECK(hipEventRecord(start, stream));
        for(int i = 0; i < repeat; ++i)
            launch();
        BENCH_HIP_CHECK(hipEventRecord(stop, stream));
        BENCH_HIP_CHECK(hipEventSynchronize(stop));
        BENCH_HIP_CHECK(hipGetLastError());
        float total_ms = 0;
        BENCH_HIP_CHECK(hipEventElapsedTime(&total_ms, start, stop));
        const double ms = static_cast<double>(total_ms) / std::max(repeat, 1);
        samples.push_back(ms);
        std::printf("{\"type\":\"sample\",\"bench\":\"%s\",\"mode\":\"%s\",\"round\":%d,\"M\":%d,"
                    "\"N\":%d,\"K\":%d,\"k_batch\":%d,\"warmup\":%d,\"repeat\":%d,\"gap_ms\":%d,"
                    "\"ms\":%.6f,\"tflops\":%.2f}\n",
                    bench_name.c_str(),
                    mode.c_str(),
                    r,
                    p.M,
                    p.N,
                    p.K,
                    k_batch,
                    warmup,
                    repeat,
                    gap_ms,
                    ms,
                    tflops(p, ms));
        std::fflush(stdout);
    }
    BENCH_HIP_CHECK(hipEventDestroy(start));
    BENCH_HIP_CHECK(hipEventDestroy(stop));
#if defined(CK_TILE_EXP_TIMESTAMPS) // SCRATCH: dump the last launch's per-workgroup stamps
    {
        std::vector<unsigned long long> ts_buf(ck_tile::kExpTsBlocks * ck_tile::kExpTsSlots);
        BENCH_HIP_CHECK(hipMemcpyFromSymbol(
            ts_buf.data(), HIP_SYMBOL(ck_tile::ck_exp_ts), ts_buf.size() * sizeof(ts_buf[0])));
        for(int wg = 0; wg < ck_tile::kExpTsBlocks; ++wg)
            if(ts_buf[wg * ck_tile::kExpTsSlots] != 0)
            {
                std::printf("TS %d", wg);
                for(int i = 0; i < ck_tile::kExpTsSlots; ++i)
                    std::printf(" %llu", ts_buf[wg * ck_tile::kExpTsSlots + i]);
                std::printf("\n");
            }
    }
#endif

    std::vector<double> sorted = samples;
    std::sort(sorted.begin(), sorted.end());
    const size_t n      = sorted.size();
    const double median = n % 2 ? sorted[n / 2] : 0.5 * (sorted[n / 2 - 1] + sorted[n / 2]);
    const double best   = sorted.front();
    std::printf("{\"type\":\"summary\",\"bench\":\"%s\",\"mode\":\"%s\",\"M\":%d,\"N\":%d,"
                "\"K\":%d,\"k_batch\":%d,\"warmup\":%d,\"repeat\":%d,\"rounds\":%d,\"gap_ms\":%d,"
                "\"median_ms\":%.6f,\"best_ms\":%.6f,\"median_tflops\":%.2f,\"best_tflops\":%.2f,"
                "\"best_over_median\":%.4f}\n",
                bench_name.c_str(),
                mode.c_str(),
                p.M,
                p.N,
                p.K,
                k_batch,
                warmup,
                repeat,
                rounds,
                gap_ms,
                median,
                best,
                tflops(p, median),
                tflops(p, best),
                median / best);
    return 0;
}

template <typename Inst>
int run(const ck_tile::ArgParser& arg, const std::string& bench_name)
{
    return run_impl<Inst>(arg, bench_name);
}

// 2x2-wave instances at warp tile 16 (-warps=2x2 -wt=16), bf16 C and the TDM epilogue: the tiles
// and clusters of the sweep configs. With -DCK_EX55_RA these are the only instances, in the
// read-ahead K loop, which needs two M and N iterations per wave (so not 64x32).
// -cluster=MxN: an M x N cluster of workgroups (TDM multicast within it).
template <bool TdmEpi, typename CDataType>
int dispatch_w2x2(const ck_tile::ArgParser& arg, const std::string& name)
{
    const std::string t  = arg.get_str("tile");
    const std::string cl = arg.get_str("cluster");
#define CK_EX55_W2X2(TM, TN, TK, CM, CN)              \
    if(t == #TM "x" #TN "x" #TK && cl == #CM "x" #CN) \
        return run<Instance<TM, TN, TK, 2, 2, TdmEpi, CDataType, 16, CM, CN>>(arg, name);
    CK_EX55_W2X2(256, 256, 256, 1, 1)
    CK_EX55_W2X2(256, 256, 256, 4, 4)
    CK_EX55_W2X2(256, 256, 256, 1, 2) // M = 512: at most two rows of 256-row tiles
    CK_EX55_W2X2(256, 256, 256, 1, 4)
    CK_EX55_W2X2(256, 256, 256, 2, 2)
    CK_EX55_W2X2(256, 256, 256, 2, 4)
    CK_EX55_W2X2(128, 128, 256, 2, 2)
    CK_EX55_W2X2(128, 128, 256, 4, 4)
    CK_EX55_W2X2(128, 64, 256, 2, 2)
    CK_EX55_W2X2(128, 64, 256, 2, 4)
    CK_EX55_W2X2(128, 64, 256, 4, 4)
    CK_EX55_W2X2(64, 64, 256, 2, 2)
    CK_EX55_W2X2(64, 64, 256, 2, 4)
#if defined(CK_EX55_K128) // SCRATCH: 128-wide K tile check
    CK_EX55_W2X2(256, 256, 128, 2, 2)
#endif
#if !defined(CK_EX55_RA)
    CK_EX55_W2X2(64, 32, 512, 2, 4)
#endif
#undef CK_EX55_W2X2
    std::printf("-warps=2x2 -wt=16 (bf16 C, TDM epilogue): unsupported -tile=%s -cluster=%s "
                "(256x256x256 1x1|4x4|1x2|1x4|2x2|2x4, 128x128x256 2x2|4x4, "
                "128x64x256 2x2|2x4|4x4, 64x64x256 2x2|2x4%s)\n",
                t.c_str(),
                cl.c_str(),
#if defined(CK_EX55_RA)
                "");
#else
                ", 64x32x512 2x4");
#endif
    return 2;
}

template <bool TdmEpi, typename CDataType>
int dispatch_tile(const ck_tile::ArgParser& arg, const std::string& name)
{
    const std::string tile    = arg.get_str("tile");
    const std::string cluster = arg.get_str("cluster");
    if(arg.get_str("warps") == "2x2")
    {
        if constexpr(TdmEpi && std::is_same_v<CDataType, ck_tile::bf16_t>)
        {
#if defined(CK_EX55_W2X2_224) // SCRATCH: 224-wide 2x2-wave tiles (7 N iterations per wave)
            if(arg.get_str("wt") == "16" && tile == "256x224x256")
            {
#define CK_EX55_W2X2_224_INST(CM, CN) \
    if(cluster == #CM "x" #CN)        \
        return run<Instance<256, 224, 256, 2, 2, TdmEpi, CDataType, 16, CM, CN>>(arg, name);
                CK_EX55_W2X2_224_INST(1, 1)
                CK_EX55_W2X2_224_INST(2, 2)
                CK_EX55_W2X2_224_INST(2, 4)
#undef CK_EX55_W2X2_224_INST
                std::printf("-warps=2x2 -tile=256x224x256: no such cluster\n");
                return 2;
            }
#endif
            if(arg.get_str("wt") == "16")
                return dispatch_w2x2<TdmEpi, CDataType>(arg, name);
        }
        std::printf("-warps=2x2 needs -wt=16 -c_dtype=bf16 -epilogue=tdm\n");
        return 2;
    }
#if defined(CK_EX55_W4X1) // SCRATCH: 4x1 waves (all along M), 224-wide tiles
    if(arg.get_str("warps") == "4x1")
    {
        if constexpr(TdmEpi && std::is_same_v<CDataType, ck_tile::bf16_t>)
        {
#define CK_EX55_W4X1_INST(TM, TN, TK, CM, CN)                 \
    if(tile == #TM "x" #TN "x" #TK && cluster == #CM "x" #CN) \
        return run<Instance<TM, TN, TK, 4, 1, TdmEpi, CDataType, 16, CM, CN>>(arg, name);
            CK_EX55_W4X1_INST(128, 224, 256, 1, 1)
            CK_EX55_W4X1_INST(128, 224, 256, 2, 2)
            CK_EX55_W4X1_INST(128, 224, 256, 4, 4)
            CK_EX55_W4X1_INST(256, 224, 256, 2, 2)
            CK_EX55_W4X1_INST(256, 224, 256, 1, 1)
            CK_EX55_W4X1_INST(256, 224, 256, 2, 4)
            CK_EX55_W4X1_INST(256, 224, 256, 2, 8)
            CK_EX55_W4X1_INST(256, 224, 256, 1, 8)
            CK_EX55_W4X1_INST(256, 224, 256, 1, 4)
            CK_EX55_W4X1_INST(256, 224, 256, 2, 1)
#undef CK_EX55_W4X1_INST
        }
        std::printf("-warps=4x1: no such instance\n");
        return 2;
    }
#endif
#if defined(CK_EX55_RA)
    std::printf("read-ahead build (-DCK_EX55_RA): -warps=2x2 -wt=16 -c_dtype=bf16 -epilogue=tdm "
                "only\n");
    return 2;
#else
    if(tile == "256x256x256" && cluster == "2x2")
        return run<Instance<256, 256, 256, 4, 4, TdmEpi, CDataType, 32, 2>>(arg, name);
    if(cluster != "1x1")
    {
        std::printf("unsupported -cluster=%s for -tile=%s (2x2 is for 256x256x256 only)\n",
                    cluster.c_str(),
                    tile.c_str());
        return 2;
    }
    if(tile == "32x256x256")
        return run<Instance<32, 256, 256, 2, 2, TdmEpi, CDataType>>(arg, name);
    if(tile == "32x128x256")
        return run<Instance<32, 128, 256, 2, 2, TdmEpi, CDataType>>(arg, name);
    if(tile == "32x64x256")
        return run<Instance<32, 64, 256, 2, 2, TdmEpi, CDataType>>(arg, name);
    if(tile == "64x256x256")
        return run<Instance<64, 256, 256, 2, 2, TdmEpi, CDataType>>(arg, name);
    if(tile == "256x256x256")
        return run<Instance<256, 256, 256, 4, 4, TdmEpi, CDataType, 32>>(arg, name);
    // 16-row tiles: one warp tile in M, the four waves along N (warps 1x4x1)
    if(tile == "16x512x256")
        return run<Instance<16, 512, 256, 1, 4, TdmEpi, CDataType>>(arg, name);
    if(tile == "16x256x256")
        return run<Instance<16, 256, 256, 1, 4, TdmEpi, CDataType>>(arg, name);
    if(tile == "16x128x256")
        return run<Instance<16, 128, 256, 1, 4, TdmEpi, CDataType>>(arg, name);
    if(tile == "16x64x256")
        return run<Instance<16, 64, 256, 1, 4, TdmEpi, CDataType>>(arg, name);
    // 16-column tiles (narrow N, e.g. 49152 x 16): the four waves along M (warps 4x1x1), each
    // M / 4 rows of one 16-wide warp tile in N
    if(tile == "128x16x256")
        return run<Instance<128, 16, 256, 4, 1, TdmEpi, CDataType>>(arg, name);
    if(tile == "128x16x512")
        return run<Instance<128, 16, 512, 4, 1, TdmEpi, CDataType>>(arg, name);
    if(tile == "64x16x512")
        return run<Instance<64, 16, 512, 4, 1, TdmEpi, CDataType>>(arg, name);
    std::printf("unknown -tile=%s (32x256x256, 32x128x256, 32x64x256, 64x256x256, 256x256x256, "
                "16x512x256, 16x256x256, 16x128x256, 16x64x256, 128x16x256, 128x16x512, "
                "64x16x512)\n",
                tile.c_str());
    return 2;
#endif
}

template <typename CDataType>
int dispatch_epilogue(const ck_tile::ArgParser& arg, const std::string& name)
{
    const std::string epi = arg.get_str("epilogue");
    if(epi == "tdm")
        return dispatch_tile<true, CDataType>(arg, name);
    if(epi == "cshuffle")
        return dispatch_tile<false, CDataType>(arg, name);
    std::printf("unknown -epilogue=%s (tdm, cshuffle)\n", epi.c_str());
    return 2;
}

int dispatch(const ck_tile::ArgParser& arg)
{
    const std::string c    = arg.get_str("c_dtype");
    const std::string tile = arg.get_str("tile");
    const bool w2x2        = arg.get_str("warps") == "2x2";
    const std::string wt   = w2x2 ? arg.get_str("wt") + "x" + arg.get_str("wt") + "x128"
                             : tile == "256x256x256" ? "32x32x128"
                                                     : "16x16x128";
    const std::string name =
        "ck_comp_tdm_v3_mxfp8_e8m0x32_rcr_c" + c + "_" + tile + (w2x2 ? "_w2x2x1" : "") + "_wt" +
        wt + "_" + arg.get_str("epilogue") +
        (arg.get_str("cluster") != "1x1" ? "_cl" + arg.get_str("cluster") : "") +
        (arg.get_int("k_batch") > 1 ? "_kb" + arg.get_str("k_batch") : "");
    if(c == "fp16")
        return dispatch_epilogue<ck_tile::half_t>(arg, name);
    if(c == "bf16")
        return dispatch_epilogue<ck_tile::bf16_t>(arg, name);
    std::printf("unknown -c_dtype=%s (fp16, bf16)\n", c.c_str());
    return 2;
}

} // namespace

int main(int argc, char* argv[])
{
    ck_tile::ArgParser arg;
    arg.insert("m", "16", "M")
        .insert("n", "49152", "N")
        .insert("k", "32768", "K (a multiple of 128)")
        .insert("c_dtype", "fp16", "C data type: fp16 | bf16")
        .insert("epilogue", "tdm", "tdm | cshuffle (padded; split-K)")
        .insert("tile",
                "32x256x256",
                "default warps: 32x256x256 | 32x128x256 | 32x64x256 | 64x256x256 | 256x256x256 | "
                "16x512x256 | 16x256x256 | 16x128x256 | 16x64x256 | 128x16x256 | 128x16x512 | "
                "64x16x512; -warps=2x2: see dispatch_w2x2")
        .insert("cluster",
                "1x1",
                "MxN workgroup cluster (TDM multicast): default warps 1x1 | 2x2 (256x256x256); "
                "-warps=2x2: see dispatch_w2x2")
        .insert("warps", "default", "default | 2x2 (4 waves, warp tile -wt, bf16 C, TDM epilogue)")
        .insert("wt", "16", "with -warps=2x2: warp tile 16 (16x16x128)")
        .insert("k_batch", "1", "split K into this many atomically added ranges (CShuffle only)")
        .insert("sk_clusters",
                "0",
                "Stream-K builds: clusters to deal the work over (0: CUs / cluster)")
        .insert("mode", "verify-sparse", "verify-sparse | verify-rand | peak | sustained")
        .insert("data", "rand", "input data for peak/sustained: rand | sparse")
        .insert("seed", "12345", "RNG seed for the inputs")
        .insert("sigma", "1.0", "standard deviation of the rand inputs (before e4m3 rounding)")
        .insert("warmup", "-1", "untimed launches per sample (-1: peak 1, sustained 50)")
        .insert("repeat", "-1", "timed launches per sample (-1: peak 3, sustained 100)")
        .insert("rounds", "-1", "samples (-1: peak 15, sustained 1)")
        .insert("gap_ms", "-1", "idle before each sample in ms (-1: peak 25, sustained 0)")
        .insert("verify_launches", "3", "verify modes: launches; with k_batch 1 all must match")
        .insert("check", "auto", "verify modes: full | sample | auto (full if M*N*K <= 2^33)")
        .insert("check_per_tile", "64", "verify modes, sampled check: points per 256x256 tile");
    if(!arg.parse(argc, argv))
        return 2;
    try
    {
        return dispatch(arg);
    }
    catch(const std::exception& e)
    {
        std::printf("error: %s\n", e.what());
        return 3;
    }
}
