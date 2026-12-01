// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// Timed benchmark and verifier for GemmPipelineAgBgCrCompTDMV3 on gfx1250.
//
// fp8 e4m3 A and B, fp32 accumulate, bf16 C, A row-major, B column-major, C row-major (RCR),
// double LDS buffer, alternating TDM issuers (the default GemmPipelineAgBgCrCompTDMV3Policy),
// GemmTile1DPartitioner. Instances, chosen at run time:
//   -tile     256x256x256                              16 waves (warps 4x4x1), warp tile 32x32x128
//             64x256x256 | 32x256x256 | 32x128x256 | 32x64x256
//                                                      4 waves (warps 2x2x1), warp tile 16x16x128
//             16x512x256 | 16x256x256 | 16x128x256 | 16x64x256
//                                                      4 waves (warps 1x4x1), warp tile 16x16x128
//   -epilogue cshuffle | tdm   CShuffle is padded (kPadM, kPadN); TdmEpilogue writes C with one
//                              TDM store clipped to M x N.
//   -k_batch  N                split K into N ranges added into C atomically (CShuffle only; C is
//                              zeroed before every launch, inside the timed loop).
//   -cluster  1x1 | 2x2         256x256x256 only: launch 2x2 workgroup clusters, each A and B
//                               tile loaded once by TDM and multicast to the two workgroups that
//                               share it (ClusterTileGemmShape, GemmClusterTilePartitioner).
// TDM clips every A/B box to the real extent, so M and N need not be multiples of the tile;
// Kernel::IsSupportedArgument decides which M, N, K and k_batch an instance takes.
//
// Modes (-mode=):
//   verify-int   integers in [-5, 5] (exact in e4m3). Every partial sum is an integer below 2^24,
//                so fp32 accumulation is exact in any order; C must equal the exact sum rounded
//                once to bf16 (round to nearest even), bit for bit.
//   verify-rand  normal(0, sigma) rounded to e4m3. Checked against a double reference with the
//                tolerance |got - ref| <= |ref| * 2^-7 + sum|a*b| * 2^-16; max errors are reported.
//   peak         -rounds samples; before each, -gap_ms of idle, -warmup untimed launches, then
//                -repeat launches between two hipEvents. A sample is the mean time per launch.
//   sustained    the same loop with 50 warmup, 100 repeat, no idle gap and one round.
// With -k_batch > 1 every split rounds its partial sum to bf16 and adds it into C atomically, in
// no fixed order, so both verify modes use |got - ref| <= |ref| * 2^-7 + k_batch * sum|a*b| * 2^-7
// and the outputs of the launches need not be identical.
// The verify modes launch the kernel -verify_launches times and require every output to be
// byte-identical to the first (k_batch 1). The reference covers every output (-check=full) or, for
// large problems, a sample of -check_per_tile points in every 256x256 output tile plus its four
// corners
// (-check=sample). -check=auto picks full when M*N*K <= 2^33.
//
// Output: one JSON line per timed sample ("type":"sample") and one summary line
// ("type":"summary"); verify modes print one "type":"verify" line. Exit code: 0 pass, 1 wrong
// result, 2 rejected or bad arguments, 3 error.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

#include <hip/hip_runtime.h>

#include "ck_tile/core.hpp"
#include "ck_tile/host/arg_parser.hpp"
#include "ck_tile/host/kernel_launch.hpp"
#include "ck_tile/ops/epilogue.hpp"
#include "ck_tile/ops/gemm.hpp"

#if defined(CK_TILE_EXP_CLK)
namespace ck_tile {
__device__ unsigned long long ck_tile_exp_clk[kExpClkSlots];
__device__ unsigned long long ck_tile_exp_fill[kExpFillSlots];
__device__ unsigned long long ck_tile_exp_bar[kExpBarSlots];
} // namespace ck_tile
#endif

namespace {

// EXPERIMENT: -DCK_EX53_REBASE_E=1: the TDM epilogue rebases C's view per tile (64-bit pointer), so
// C may exceed 2^31 elements
#if defined(CK_EX53_REBASE_E)
constexpr bool kRebaseE = CK_EX53_REBASE_E != 0;
#else
constexpr bool kRebaseE = false;
#endif

using ADataType   = ck_tile::fp8_t;
using BDataType   = ck_tile::fp8_t;
using AccDataType = float;
using CDataType   = ck_tile::bf16_t;
using ALayout     = ck_tile::tensor_layout::gemm::RowMajor;
using BLayout     = ck_tile::tensor_layout::gemm::ColumnMajor;
using CLayout     = ck_tile::tensor_layout::gemm::RowMajor;

#if defined(CK_EX53_TDM_MASK_MODE) || defined(CK_EX53_A_ROW_PREFETCH) || defined(CK_EX53_RA)
// EXPERIMENT: -DCK_EX53_A_ROW_PREFETCH=1 sets kStreamARowPrefetch. -DCK_EX53_TDM_MASK_MODE=N
// overrides the TDM multicast masks of a cluster launch. 1: a mask that names only the issuing
// workgroup becomes 0 (plain load); 2: every mask is 0 (cluster launch and placement kept, nothing
// merged). -DCK_EX53_REFILL_AFTER_ARRIVE=1 also selects RefillPoint::AfterArrive.
struct Ex53Policy : ck_tile::GemmPipelineAgBgCrCompTDMV3Policy
{
#if defined(CK_EX53_REFILL_AFTER_ARRIVE)
    // 1: RefillPoint::AfterArrive; 2: RefillPoint::AfterFirstRow
    [[maybe_unused]] static constexpr RefillPoint kRefillPoint =
        CK_EX53_REFILL_AFTER_ARRIVE == 2 ? RefillPoint::AfterFirstRow : RefillPoint::AfterArrive;
#endif
#if defined(CK_EX53_A_ROW_PREFETCH)
    [[maybe_unused]] static constexpr bool kStreamARowPrefetch = CK_EX53_A_ROW_PREFETCH != 0;
#endif
#if defined(CK_EX53_A_ROW_PREFETCH_DEPTH)
    [[maybe_unused]] static constexpr ck_tile::index_t kStreamARowPrefetchDepth =
        CK_EX53_A_ROW_PREFETCH_DEPTH;
#endif
#if defined(CK_EX53_REFILL_ROW)
    [[maybe_unused]] static constexpr ck_tile::index_t kRefillAfterRow = CK_EX53_REFILL_ROW;
#endif
#if defined(CK_EX53_RA)
    // EXPERIMENT: -DCK_EX53_RA=1 sets kReadAhead (the read-ahead K loop, as in example 55);
    // -DCK_EX53_RA_SPLITA, _RA_SPLIT, _RA_CB (1: cluster barriers, 2: with the early signal),
    // _RA_GL2=D (L2 prefetch D K tiles ahead), _RA_LATEAT, _RA_BLOCKB set the matching
    // kReadAhead* policy flags.
    [[maybe_unused]] static constexpr bool kReadAhead = CK_EX53_RA != 0;
#endif
#if defined(CK_EX53_RA_SPLITA)
    [[maybe_unused]] static constexpr bool kReadAheadSplitA = CK_EX53_RA_SPLITA != 0;
#endif
#if defined(CK_EX53_RA_SPLIT)
    [[maybe_unused]] static constexpr bool kReadAheadSplitLoad = CK_EX53_RA_SPLIT != 0;
#endif
#if defined(CK_EX53_RA_CB)
    [[maybe_unused]] static constexpr bool kReadAheadCluster      = CK_EX53_RA_CB != 0;
    [[maybe_unused]] static constexpr bool kReadAheadClusterEarly = CK_EX53_RA_CB == 2;
#endif
#if defined(CK_EX53_RA_GL2)
    [[maybe_unused]] static constexpr ck_tile::index_t kReadAheadGl2Dist = CK_EX53_RA_GL2;
#endif
#if defined(CK_EX53_RA_ANYK)
    // -DCK_EX53_RA_ANYK=1: the read-ahead loop takes any K tile count and a partial last K tile
    [[maybe_unused]] static constexpr bool kReadAheadAnyK = CK_EX53_RA_ANYK != 0;
#endif
#if defined(CK_EX53_RA_GL2_HOIST)
    // -DCK_EX53_RA_GL2_HOIST=1: the L2 prefetch's wave-uniform setup computed once before the loop
    [[maybe_unused]] static constexpr bool kReadAheadGl2Hoist = CK_EX53_RA_GL2_HOIST != 0;
#endif
#if defined(CK_EX53_RA_LATEAT)
    [[maybe_unused]] static constexpr ck_tile::index_t kReadAheadLateAt = CK_EX53_RA_LATEAT;
#endif
#if defined(CK_EX53_RA_BLOCKB)
    [[maybe_unused]] static constexpr bool kReadAheadBlockB = CK_EX53_RA_BLOCKB != 0;
#endif
    template <ck_tile::MultiCastDirection Direction, typename Problem>
    CK_TILE_DEVICE static uint16_t GetTDMWorkgroupMask(dim3 block_id_in_cluster)
    {
        const uint16_t m =
            ck_tile::GemmPipelineAgBgCrCompTDMV3Policy::template GetTDMWorkgroupMask<Direction,
                                                                                     Problem>(
                block_id_in_cluster);
#if !defined(CK_EX53_TDM_MASK_MODE)
        return m;
#else
        if constexpr(CK_EX53_TDM_MASK_MODE == 2)
            return 0;
        else
            return (m & (m - 1)) == 0 ? uint16_t{0} : m;
#endif
    }
};
#else
using Ex53Policy = ck_tile::GemmPipelineAgBgCrCompTDMV3Policy;
#endif

// EXPERIMENT (B0 8 PF): cluster tile partitioner that gives each XCD one RegM x RegN region of
// output tiles. Assumes the hardware places clusters round-robin over NumXcd XCDs by linear
// cluster id (x fastest) and that the grid splits into exactly NumXcd regions; otherwise it
// falls back to the contiguous cluster mapping. Needs ClusterN == 1 and RegM % ClusterM == 0.
// A region is filled with clusters (ClusterM M-tiles x 1 N-tile) M-group-major, so the
// ClusterM members of a cluster share their N-tile (the B multicast group).
template <typename Shape, ck_tile::index_t RegM, ck_tile::index_t RegN, ck_tile::index_t NumXcd = 8>
struct XcdRegionClusterPartitioner : ck_tile::GemmClusterTilePartitioner<Shape>
{
    using Base = ck_tile::GemmClusterTilePartitioner<Shape>;
    using Base::Base;
    static_assert(Base::ClusterN == 1 && RegM % Base::ClusterM == 0);

    CK_TILE_DEVICE static auto GetOutputTileIndex(ck_tile::index_t blockIdx,
                                                  ck_tile::index_t blockIdy) noexcept
        -> const ck_tile::tuple<ck_tile::index_t, ck_tile::index_t>
    {
        using ck_tile::amd_wave_read_first_lane;
        using ck_tile::index_t;
        const index_t iM    = amd_wave_read_first_lane(blockIdx);
        const index_t iN    = amd_wave_read_first_lane(blockIdy);
        const index_t gridM = amd_wave_read_first_lane(gridDim.x);
        const index_t gridN = amd_wave_read_first_lane(gridDim.y);
        if(gridM % RegM != 0 || gridN % RegN != 0 || (gridM / RegM) * (gridN / RegN) != NumXcd)
            return ck_tile::make_tuple(iM, iN);
        constexpr index_t CM = Base::ClusterM;
        const index_t cid    = amd_wave_read_first_lane(ck_tile::get_cluster_id_x() +
                                                     ck_tile::get_cluster_id_y() * (gridM / CM));
        const index_t xcd    = cid % NumXcd;
        const index_t slot   = cid / NumXcd;
        const index_t nreg_n = gridN / RegN;
        const index_t tileM  = (xcd / nreg_n) * RegM + (slot / RegN) * CM + iM % CM;
        const index_t tileN  = (xcd % nreg_n) * RegN + slot % RegN;
        return ck_tile::make_tuple(tileM, tileN);
    }
};

// One compiled kernel per (tile, epilogue, cluster). The CShuffle epilogue needs kPadM/kPadN for a
// partial C tile; TDM clips the A/B boxes and the C store, so its instances are unpadded. With
// Cluster > 1 the workgroups launch in Cluster x Cluster clusters.
template <ck_tile::index_t TileM,
          ck_tile::index_t TileN,
          ck_tile::index_t TileK,
          ck_tile::index_t WarpsM,
          ck_tile::index_t WarpsN,
          ck_tile::index_t WarpM,
          ck_tile::index_t WarpN,
          ck_tile::index_t WarpK,
          bool TdmEpi,
          ck_tile::index_t ClusterM = 1,
          ck_tile::index_t ClusterN = ClusterM,
          ck_tile::index_t RegM     = 0, // > 0: XcdRegionClusterPartitioner (EXPERIMENT)
          ck_tile::index_t RegN     = 0>
struct Instance
{
    static constexpr bool kPad     = !TdmEpi;
    static constexpr bool kCluster = ClusterM * ClusterN > 1;
    using TileShape =
        std::conditional_t<kCluster,
                           ck_tile::ClusterTileGemmShape<ck_tile::sequence<ClusterM, ClusterN, 1>,
                                                         ck_tile::sequence<TileM, TileN, TileK>,
                                                         ck_tile::sequence<WarpsM, WarpsN, 1>,
                                                         ck_tile::sequence<WarpM, WarpN, WarpK>>,
                           ck_tile::TileGemmShape<ck_tile::sequence<TileM, TileN, TileK>,
                                                  ck_tile::sequence<WarpsM, WarpsN, 1>,
                                                  ck_tile::sequence<WarpM, WarpN, WarpK>>>;
    using Partitioner = std::conditional_t<
        (RegM > 0),
        XcdRegionClusterPartitioner<TileShape, (RegM > 0 ? RegM : ClusterM), (RegN > 0 ? RegN : 1)>,
        std::conditional_t<kCluster,
                           ck_tile::GemmClusterTilePartitioner<TileShape>,
                           ck_tile::GemmTile1DPartitioner<TileShape>>>;
    using Traits = ck_tile::TileGemmUniversalTraits<kPad,
                                                    kPad,
                                                    false, // kPadK
                                                    true,  // DoubleSmemBuffer
                                                    ALayout,
                                                    BLayout,
                                                    CLayout>;
    using Problem =
        ck_tile::UniversalGemmPipelineProblem<ADataType,
                                              BDataType,
                                              AccDataType,
                                              TileShape,
                                              Traits,
                                              ck_tile::GemmPipelineScheduler::Intrawave>;
    using Pipeline        = ck_tile::GemmPipelineAgBgCrCompTDMV3<Problem, Ex53Policy>;
    using EpilogueProblem = ck_tile::CShuffleEpilogueProblem<ADataType,
                                                             BDataType,
                                                             ck_tile::tuple<>,
                                                             AccDataType,
                                                             CDataType,
                                                             ck_tile::tuple<>,
                                                             CLayout,
                                                             ck_tile::element_wise::PassThrough,
                                                             TileM,
                                                             TileN,
                                                             WarpsM,
                                                             WarpsN,
                                                             WarpM,
                                                             WarpN,
                                                             WarpK,
                                                             false, // isCTransposed
                                                             1,     // kNumWaveGroups
                                                             false, // FixedVectorSize
                                                             1,     // VectorSizeC
                                                             1,     // BlockedXDLN_PerWarp
                                                             true>; // DoubleSmemBuffer
    using Epilogue        = std::conditional_t<TdmEpi,
                                               ck_tile::TdmEpilogue<EpilogueProblem, kRebaseE>,
                                               ck_tile::CShuffleEpilogue<EpilogueProblem>>;
    using Kernel          = ck_tile::GemmKernel<Partitioner, Pipeline, Epilogue>;
};

// The sampled check draws its points per 256x256 output region, whatever the tile.
constexpr ck_tile::index_t kCheckTile = 256;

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

// ---------------------------------------------------------------------------------------------
// fp8 e4m3 (OCP, "fn": no inf, max 448) encode with round to nearest even and saturation.
// Written out here because the per-element host conversion is slow for 2 x 256 MiB of inputs;
// main() checks it against ck_tile::type_convert before use.
uint8_t encode_e4m3(float x)
{
    if(std::isnan(x))
        return 0x7F;
    const uint8_t sign = std::signbit(x) ? 0x80 : 0x00;
    const float a      = std::fabs(x);
    if(a >= 464.f) // halfway between 448 (max) and 480: saturate
        return sign | 0x7E;
    if(a < 0x1p-6f) // subnormal range, step 2^-9; 8 * 2^-9 rounds up into the first normal
    {
        const int q = static_cast<int>(std::nearbyint(a * 512.f));
        return static_cast<uint8_t>(sign | q);
    }
    int e          = 0;
    const float fr = std::frexp(a, &e); // a = fr * 2^e, fr in [0.5, 1)
    int exp2       = e - 1;             // a = (2 * fr) * 2^exp2
    int man        = static_cast<int>(std::nearbyint((2.f * fr - 1.f) * 8.f));
    if(man == 8)
    {
        man = 0;
        ++exp2;
    }
    int code = ((exp2 + 7) << 3) | man;
    if(code > 0x7E)
        code = 0x7E;
    return static_cast<uint8_t>(sign | code);
}

uint16_t bf16_rne(float f)
{
    const uint32_t u = ck_tile::bit_cast<uint32_t>(f);
    return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

float bf16_to_float(uint16_t b) { return ck_tile::bit_cast<float>(static_cast<uint32_t>(b) << 16); }

std::vector<float> make_decode_table()
{
    std::vector<float> t(256);
    for(int i = 0; i < 256; ++i)
        t[static_cast<size_t>(i)] =
            ck_tile::type_convert<float>(ck_tile::bit_cast<ADataType>(static_cast<uint8_t>(i)));
    return t;
}

// The custom encoder must agree with CK's host conversion bit for bit.
size_t check_encoder(uint64_t seed)
{
    std::mt19937_64 g(seed);
    std::normal_distribution<float> dn(0.f, 1.f);
    std::uniform_real_distribution<float> du(-600.f, 600.f);
    std::vector<float> xs = {0.f,
                             -0.f,
                             1.f,
                             -1.f,
                             448.f,
                             463.9f,
                             464.f,
                             500.f,
                             -1e9f,
                             0x1p-9f,
                             0x1p-10f,
                             0x3p-11f,
                             0x1p-6f,
                             0x0.fp-6f,
                             0x1.0fp0f,
                             0x1.1p0f};
    for(int i = 0; i < 200000; ++i)
        xs.push_back(i % 3 == 0 ? du(g) : dn(g) * (i % 3 == 1 ? 0.1f : 0.002f));
    for(int i = -5; i <= 5; ++i)
        xs.push_back(static_cast<float>(i));
    size_t bad = 0;
    for(float x : xs)
    {
        const uint8_t ref = ck_tile::bit_cast<uint8_t>(ck_tile::type_convert<ADataType>(x));
        if(ref != encode_e4m3(x) && bad++ < 5)
            std::printf("encoder mismatch x=%a ck=0x%02x ours=0x%02x\n",
                        static_cast<double>(x),
                        ref,
                        encode_e4m3(x));
    }
    return bad;
}

uint64_t splitmix64(uint64_t x)
{
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

unsigned num_threads()
{
    const unsigned hc = std::thread::hardware_concurrency();
    return hc == 0 ? 8u : std::min(hc, 64u);
}

template <typename F>
void parallel_for(size_t n, F&& f)
{
    const size_t nt = std::min<size_t>(num_threads(), std::max<size_t>(n, 1));
    std::vector<std::thread> th;
    for(size_t t = 0; t < nt; ++t)
        th.emplace_back([&, t] {
            for(size_t i = n * t / nt; i < n * (t + 1) / nt; ++i)
                f(i);
        });
    for(auto& x : th)
        x.join();
}

enum class Data
{
    Int,
    Rand
};

// Deterministic for a given seed whatever the thread count: 1 Mi-element chunks, each with its
// own generator seeded from (seed, tensor id, chunk index).
void fill(std::vector<uint8_t>& v, Data data, uint64_t seed, uint64_t tensor_id, float sigma)
{
    constexpr size_t kChunk = size_t{1} << 20;
    const size_t chunks     = (v.size() + kChunk - 1) / kChunk;
    parallel_for(chunks, [&](size_t c) {
        std::mt19937_64 g(splitmix64(seed ^ splitmix64(tensor_id * 0x100000000ull + c)));
        std::uniform_int_distribution<int> di(-5, 5);
        std::normal_distribution<float> dn(0.f, sigma);
        const size_t end = std::min(v.size(), (c + 1) * kChunk);
        for(size_t i = c * kChunk; i < end; ++i)
            v[i] = encode_e4m3(data == Data::Int ? static_cast<float>(di(g)) : dn(g));
    });
}

struct Point
{
    ck_tile::index_t m, n;
};

std::vector<Point>
check_points(ck_tile::index_t M, ck_tile::index_t N, bool full, int per_tile, uint64_t seed)
{
    std::vector<Point> pts;
    if(full)
    {
        pts.reserve(static_cast<size_t>(M) * N);
        for(ck_tile::index_t m = 0; m < M; ++m)
            for(ck_tile::index_t n = 0; n < N; ++n)
                pts.push_back({m, n});
        return pts;
    }
    std::mt19937_64 g(splitmix64(seed ^ 0x5A5A5A5Aull));
    for(ck_tile::index_t tm = 0; tm < M; tm += kCheckTile)
        for(ck_tile::index_t tn = 0; tn < N; tn += kCheckTile)
        {
            const ck_tile::index_t m1 = std::min(M, tm + kCheckTile) - 1;
            const ck_tile::index_t n1 = std::min(N, tn + kCheckTile) - 1;
            pts.push_back({tm, tn});
            pts.push_back({tm, n1});
            pts.push_back({m1, tn});
            pts.push_back({m1, n1});
            std::uniform_int_distribution<ck_tile::index_t> dm(tm, m1), dn(tn, n1);
            for(int i = 0; i < per_tile; ++i)
                pts.push_back({dm(g), dn(g)});
        }
    return pts;
}

struct Problem3
{
    ck_tile::index_t M, N, K;
};

struct DeviceBuffers
{
    void* a = nullptr;
    void* b = nullptr;
    void* c = nullptr;
    ~DeviceBuffers()
    {
        for(void* p : {a, b, c})
            if(p != nullptr)
                (void)hipFree(p);
    }
};

double tflops(const Problem3& p, double ms)
{
    return 2.0 * p.M * p.N * static_cast<double>(p.K) / (ms * 1e-3) / 1e12;
}

// EXPERIMENT: -DCK_EX_SLICE=i -DCK_EX_NSLICES=n keep only the instances whose type hash is i mod n
// (the others are not instantiated), so a full build can be split into n parallel compiles.
template <typename T>
constexpr unsigned ex_type_hash()
{
    unsigned h = 2166136261u;
    for(const char* c = __PRETTY_FUNCTION__; *c != 0; ++c)
        h = (h ^ static_cast<unsigned char>(*c)) * 16777619u;
    return h;
}

template <typename Inst>
int run_impl(const ck_tile::ArgParser& arg, const std::string& bench_name)
{
    using Kernel = typename Inst::Kernel;
    const Problem3 p{arg.get_int("m"), arg.get_int("n"), arg.get_int("k")};
    const int k_batch      = arg.get_int("k_batch");
    const std::string mode = arg.get_str("mode");
    const uint64_t seed    = arg.get_uint64("seed");
    const float sigma      = arg.get_float("sigma");
    const bool is_verify   = mode == "verify-int" || mode == "verify-rand";
    const bool is_peak     = mode == "peak";
    if(!is_verify && !is_peak && mode != "sustained")
    {
        std::printf("unknown -mode=%s (verify-int, verify-rand, peak, sustained)\n", mode.c_str());
        return 2;
    }
    if(p.M <= 0 || p.N <= 0 || p.K <= 0 || k_batch < 1)
    {
        std::printf("M, N and K must be positive and k_batch at least 1; got %d %d %d %d\n",
                    p.M,
                    p.N,
                    p.K,
                    k_batch);
        return 2;
    }
    Data data = Data::Rand;
    if(mode == "verify-int" || (!is_verify && arg.get_str("data") == "int"))
        data = Data::Int;
    const char* data_name = data == Data::Int ? "int" : "rand";

    // Timing defaults per mode; -1 means "use the mode default".
    int warmup = arg.get_int("warmup"), repeat = arg.get_int("repeat");
    int rounds = arg.get_int("rounds");
    int gap_ms = arg.get_int("gap_ms");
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
                "\"arch\":\"%s\",\"cus\":%d,\"hip_version\":%d,\"compiler\":\"%s\"}\n",
                bench_name.c_str(),
                Kernel::GetName().c_str(),
                prop.name,
                prop.gcnArchName,
                prop.multiProcessorCount,
                HIP_VERSION,
                __clang_version__);

    if(const size_t bad = check_encoder(seed); bad != 0)
    {
        std::printf("host e4m3 encoder disagrees with ck_tile::type_convert on %zu values\n", bad);
        return 5;
    }

    const size_t a_elems = static_cast<size_t>(p.M) * p.K;
    const size_t b_elems = static_cast<size_t>(p.N) * p.K;
    const size_t c_elems = static_cast<size_t>(p.M) * p.N;
    std::vector<uint8_t> a(a_elems), b(b_elems);
    const auto t_fill = std::chrono::steady_clock::now();
    fill(a, data, seed, 0, sigma);
    fill(b, data, seed, 1, sigma);
    std::printf("host fill (%s, seed %llu, sigma %g): %.1f s\n",
                data_name,
                static_cast<unsigned long long>(seed),
                static_cast<double>(sigma),
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t_fill).count());

    DeviceBuffers d;
    BENCH_HIP_CHECK(hipMalloc(&d.a, a_elems));
    BENCH_HIP_CHECK(hipMalloc(&d.b, b_elems));
    BENCH_HIP_CHECK(hipMalloc(&d.c, c_elems * sizeof(CDataType)));
    BENCH_HIP_CHECK(hipMemcpy(d.a, a.data(), a_elems, hipMemcpyHostToDevice));
    BENCH_HIP_CHECK(hipMemcpy(d.b, b.data(), b_elems, hipMemcpyHostToDevice));
    BENCH_HIP_CHECK(hipMemset(d.c, 0, c_elems * sizeof(CDataType)));

    const ck_tile::GemmHostArgs args(d.a, d.b, d.c, k_batch, p.M, p.N, p.K, p.K, p.K, p.N);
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
    const dim3 grids   = Kernel::GridSize(p.M, p.N, k_batch);
    const dim3 blocks  = Kernel::BlockSize();
    auto launch        = [&] {
        // The splits add into C, so it starts from zero every launch.
        if(k_batch > 1)
            BENCH_HIP_CHECK(hipMemsetAsync(d.c, 0, c_elems * sizeof(CDataType), stream));
        if constexpr(Inst::kCluster)
            ck_tile::launch_kernel(
                ck_tile::stream_config{stream, false},
                ck_tile::make_kernel<1>(Kernel{}, Kernel::ClusterSize(), grids, blocks, 0, kargs));
        else
            ck_tile::launch_kernel(ck_tile::stream_config{stream, false},
                                   ck_tile::make_kernel<1>(Kernel{}, grids, blocks, 0, kargs));
    };

    if(is_verify)
    {
        const int launches  = std::max(1, arg.get_int("verify_launches"));
        const std::string c = arg.get_str("check");
        const bool full     = c == "full" || (c == "auto" && static_cast<double>(p.M) * p.N * p.K <=
                                                             8589934592.0); // 2^33
        std::vector<uint16_t> out(c_elems), first(c_elems);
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
            else if(std::memcmp(first.data(), out.data(), c_elems * sizeof(uint16_t)) != 0)
                ++nondeterministic;
        }

        const std::vector<float> dec = make_decode_table();
        const auto pts = check_points(p.M, p.N, full, arg.get_int("check_per_tile"), seed);
        std::vector<double> refs(pts.size()), sabs(pts.size());
        const auto t_ref = std::chrono::steady_clock::now();
        parallel_for(pts.size(), [&](size_t i) {
            const uint8_t* pa = &a[static_cast<size_t>(pts[i].m) * p.K];
            const uint8_t* pb = &b[static_cast<size_t>(pts[i].n) * p.K];
            double s = 0, sa = 0;
            for(ck_tile::index_t k = 0; k < p.K; ++k)
            {
                const double prod = static_cast<double>(dec[pa[k]]) * dec[pb[k]];
                s += prod;
                sa += std::fabs(prod);
            }
            refs[i] = s;
            sabs[i] = sa;
        });
        const double ref_s =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t_ref).count();

        double sum_sq = 0;
        for(double r : refs)
            sum_sq += r * r;
        const double rms = std::sqrt(sum_sq / static_cast<double>(refs.size()));
        size_t bad = 0, rel_counted = 0;
        double max_abs = 0, max_rel = 0;
        for(size_t i = 0; i < pts.size(); ++i)
        {
            const uint16_t got = first[static_cast<size_t>(pts[i].m) * p.N + pts[i].n];
            const double gotf  = bf16_to_float(got);
            const double err   = std::fabs(gotf - refs[i]);
            bool ok;
            if(k_batch > 1)
                ok = err <= std::fabs(refs[i]) * 0x1p-7 + k_batch * sabs[i] * 0x1p-7;
            else if(data == Data::Int)
                ok = got == bf16_rne(static_cast<float>(refs[i]));
            else
                ok = err <= std::fabs(refs[i]) * 0x1p-7 + sabs[i] * 0x1p-16;
            max_abs = std::max(max_abs, err);
            if(std::fabs(refs[i]) >= 0.01 * rms && std::fabs(refs[i]) > 0)
            {
                max_rel = std::max(max_rel, err / std::fabs(refs[i]));
                ++rel_counted;
            }
            if(!ok && bad++ < 5)
                std::printf(
                    "mismatch m=%d n=%d ref=%.9g got=%.9g\n", pts[i].m, pts[i].n, refs[i], gotf);
        }
        const bool pass = bad == 0 && (nondeterministic == 0 || k_batch > 1);
        std::printf(
            "{\"type\":\"verify\",\"bench\":\"%s\",\"mode\":\"%s\",\"M\":%d,\"N\":%d,"
            "\"K\":%d,\"k_batch\":%d,\"data\":\"%s\",\"seed\":%llu,\"sigma\":%g,\"check\":\"%s\","
            "\"checked\":%zu,\"bad\":%zu,\"launches\":%d,\"nondeterministic_launches\":%zu,"
            "\"max_abs_err\":%.6g,\"max_rel_err\":%.6g,\"rel_err_points\":%zu,"
            "\"ref_seconds\":%.1f,\"result\":\"%s\"}\n",
            bench_name.c_str(),
            mode.c_str(),
            p.M,
            p.N,
            p.K,
            k_batch,
            data_name,
            static_cast<unsigned long long>(seed),
            static_cast<double>(sigma),
            full ? "full" : "sample",
            pts.size(),
            bad,
            launches,
            nondeterministic,
            max_abs,
            max_rel,
            rel_counted,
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
                    "\"N\":%d,\"K\":%d,\"k_batch\":%d,\"data\":\"%s\",\"seed\":%llu,\"warmup\":%d,"
                    "\"repeat\":%d,"
                    "\"gap_ms\":%d,\"ms\":%.6f,\"tflops\":%.2f}\n",
                    bench_name.c_str(),
                    mode.c_str(),
                    r,
                    p.M,
                    p.N,
                    p.K,
                    k_batch,
                    data_name,
                    static_cast<unsigned long long>(seed),
                    warmup,
                    repeat,
                    gap_ms,
                    ms,
                    tflops(p, ms));
        std::fflush(stdout);
    }
    BENCH_HIP_CHECK(hipEventDestroy(start));
    BENCH_HIP_CHECK(hipEventDestroy(stop));
#if defined(CK_TILE_EXP_CLK)
    {
        // the last launch's stamps: median over waves of cycles per KPerBlock K step and of clock
        std::vector<unsigned long long> st(ck_tile::kExpClkSlots);
        BENCH_HIP_CHECK(hipMemcpyFromSymbol(st.data(),
                                            HIP_SYMBOL(ck_tile::ck_tile_exp_clk),
                                            st.size() * sizeof(unsigned long long)));
        std::vector<double> cyc, mhz;
        const double steps = static_cast<double>(p.K) / 256.0;
        for(size_t w = 0; w + 3 < st.size(); w += 4)
        {
            if(st[w + 1] == 0 || st[w + 3] <= st[w + 1])
                continue;
            const double dc = static_cast<double>(st[w + 2] - st[w]);
            const double dt = static_cast<double>(st[w + 3] - st[w + 1]) / 100.0e6;
            cyc.push_back(dc / steps);
            mhz.push_back(dc / dt / 1.0e6);
        }
        auto med = [](std::vector<double> v) {
            if(v.empty())
                return 0.0;
            std::sort(v.begin(), v.end());
            return v[v.size() / 2];
        };
        std::printf("{\"type\":\"clk\",\"bench\":\"%s\",\"waves\":%zu,\"cyc_per_kstep\":%.0f,"
                    "\"mhz\":%.0f}\n",
                    bench_name.c_str(),
                    cyc.size(),
                    med(cyc),
                    med(mhz));
        // TDM fills of the issuer waves (steady state: skip the first and last 2 fills of a wave)
        std::vector<unsigned long long> fs(ck_tile::kExpFillSlots);
        BENCH_HIP_CHECK(hipMemcpyFromSymbol(fs.data(),
                                            HIP_SYMBOL(ck_tile::ck_tile_exp_fill),
                                            fs.size() * sizeof(unsigned long long)));
        // per operand: with alternating issuers waves 0 and 2 issue A, waves 1 and 3 issue B
        std::vector<double> lat[2], lead[2], stall[2];
        const size_t per_wave = static_cast<size_t>(ck_tile::kExpFillTiles) * 3;
        for(size_t w = 0; w + per_wave <= fs.size(); w += per_wave)
        {
            const size_t op = (w / per_wave) % 2; // wave id parity (16 slots per workgroup)
            size_t nf       = 0;
            while(nf < static_cast<size_t>(ck_tile::kExpFillTiles) && fs[w + nf * 3] != 0 &&
                  fs[w + nf * 3 + 2] != 0)
                ++nf;
            for(size_t t = 2; t + 2 < nf; ++t)
            {
                const double is = static_cast<double>(fs[w + t * 3]);
                const double ws = static_cast<double>(fs[w + t * 3 + 1]);
                const double wd = static_cast<double>(fs[w + t * 3 + 2]);
                if(wd < is || ws < is)
                    continue;
                lat[op].push_back(wd - is);
                lead[op].push_back(ws - is);
                stall[op].push_back(wd - ws);
            }
        }
        // top-of-tile barrier waits of every wave (skip the first and last 2 of a wave)
        std::vector<unsigned long long> bs(ck_tile::kExpBarSlots);
        BENCH_HIP_CHECK(hipMemcpyFromSymbol(bs.data(),
                                            HIP_SYMBOL(ck_tile::ck_tile_exp_bar),
                                            bs.size() * sizeof(unsigned long long)));
        std::vector<double> bw[2]; // [wave parity]
        const size_t per_wave_b = static_cast<size_t>(ck_tile::kExpFillTiles) * 2;
        for(size_t w = 0; w + per_wave_b <= bs.size(); w += per_wave_b)
        {
            const size_t par = (w / per_wave_b) % 2;
            size_t nb        = 0;
            while(nb < static_cast<size_t>(ck_tile::kExpFillTiles) && bs[w + nb * 2] != 0 &&
                  bs[w + nb * 2 + 1] != 0)
                ++nb;
            for(size_t t = 2; t + 2 < nb; ++t)
                if(bs[w + t * 2 + 1] >= bs[w + t * 2])
                    bw[par].push_back(static_cast<double>(bs[w + t * 2 + 1] - bs[w + t * 2]));
        }
        for(int par = 0; par < 2; ++par)
        {
            std::vector<double> v = bw[par];
            std::sort(v.begin(), v.end());
            std::printf("{\"type\":\"barwait\",\"waves\":\"%s\",\"n\":%zu,\"med\":%.0f,"
                        "\"p90\":%.0f}\n",
                        par == 0 ? "even(A issuers)" : "odd(B issuers)",
                        v.size(),
                        v.empty() ? 0.0 : v[v.size() / 2],
                        v.empty() ? 0.0 : v[v.size() * 9 / 10]);
        }
        for(int op = 0; op < 2; ++op)
            std::printf("{\"type\":\"fill\",\"bench\":\"%s\",\"op\":\"%s\",\"fills\":%zu,"
                        "\"lat\":%.0f,\"lead\":%.0f,\"stall\":%.0f}\n",
                        bench_name.c_str(),
                        op == 0 ? "A" : "B",
                        lat[op].size(),
                        med(lat[op]),
                        med(lead[op]),
                        med(stall[op]));
    }
#endif

    std::vector<double> sorted = samples;
    std::sort(sorted.begin(), sorted.end());
    const size_t n      = sorted.size();
    const double median = n % 2 ? sorted[n / 2] : 0.5 * (sorted[n / 2 - 1] + sorted[n / 2]);
    const double best   = sorted.front();
    double mean         = 0;
    for(double s : samples)
        mean += s / static_cast<double>(n);
    std::printf("{\"type\":\"summary\",\"bench\":\"%s\",\"mode\":\"%s\",\"M\":%d,\"N\":%d,"
                "\"K\":%d,\"k_batch\":%d,\"data\":\"%s\",\"seed\":%llu,\"warmup\":%d,\"repeat\":%d,"
                "\"rounds\":%d,"
                "\"gap_ms\":%d,\"median_ms\":%.6f,\"best_ms\":%.6f,\"mean_ms\":%.6f,"
                "\"median_tflops\":%.2f,\"best_tflops\":%.2f,\"best_over_median\":%.4f}\n",
                bench_name.c_str(),
                mode.c_str(),
                p.M,
                p.N,
                p.K,
                k_batch,
                data_name,
                static_cast<unsigned long long>(seed),
                warmup,
                repeat,
                rounds,
                gap_ms,
                median,
                best,
                mean,
                tflops(p, median),
                tflops(p, best),
                median / best);
    return 0;
}

template <typename Inst>
int run(const ck_tile::ArgParser& arg, const std::string& bench_name)
{
#if defined(CK_EX_SLICE)
    if constexpr(ex_type_hash<Inst>() % CK_EX_NSLICES != CK_EX_SLICE)
    {
        ck_tile::ignore = arg;
        ck_tile::ignore = bench_name;
        return 2;
    }
    else
#endif
        return run_impl<Inst>(arg, bench_name);
}

// Run time -> instance. Each (tile, epilogue) is one compiled kernel.
template <bool TdmEpi>
int dispatch_tile(const ck_tile::ArgParser& arg, const std::string& name)
{
#if defined(CK_EX53_FOCUS)
    // EXPERIMENT: -DCK_EX53_FOCUS builds only the B0 focus instances (a few-minute build instead of
    // every tile): 256x256x256, warps 2x2, 16x16x128 warp tile, cluster 2x1 or 4x1, 8x4 placement,
    // tdm epilogue.
    if constexpr(TdmEpi)
    {
        const std::string cluster = arg.get_str("cluster");
        if(arg.get_str("tile") == "256x256x256" && arg.get_str("warps") == "2x2" &&
           arg.get_str("wt") == "16" && cluster == "1x1" && arg.get_str("place") == "default")
            return run<Instance<256, 256, 256, 2, 2, 16, 16, 128, TdmEpi>>(arg, name);
        // 2x2 and 4x4 clusters (the read-ahead loop's bests in example 55 use 4x4)
        if(arg.get_str("tile") == "256x256x256" && arg.get_str("warps") == "2x2" &&
           arg.get_str("wt") == "16" && arg.get_str("place") == "default" &&
           (cluster == "2x2" || cluster == "4x4"))
            return cluster == "4x4"
                       ? run<Instance<256, 256, 256, 2, 2, 16, 16, 128, TdmEpi, 4, 4>>(arg, name)
                       : run<Instance<256, 256, 256, 2, 2, 16, 16, 128, TdmEpi, 2, 2>>(arg, name);
        if(arg.get_str("tile") == "256x256x256" && arg.get_str("warps") == "2x2" &&
           arg.get_str("wt") == "16" && arg.get_str("place") == "8x4" &&
           (cluster == "2x1" || cluster == "4x1"))
            return cluster == "4x1"
                       ? run<Instance<256, 256, 256, 2, 2, 16, 16, 128, TdmEpi, 4, 1, 8, 4>>(arg,
                                                                                             name)
                       : run<Instance<256, 256, 256, 2, 2, 16, 16, 128, TdmEpi, 2, 1, 8, 4>>(arg,
                                                                                             name);
    }
    std::printf("CK_EX53_FOCUS build: only -tile=256x256x256 -warps=2x2 -wt=16 -cluster=2x1|4x1 "
                "-place=8x4 (or -cluster=1x1|2x2|4x4) -epilogue=tdm\n");
    return 2;
#else
    const std::string tile    = arg.get_str("tile");
    const std::string cluster = arg.get_str("cluster");
    // EXPERIMENT (B0 8 PF): 256x256x256 with 4 fat waves (warps 2x2x1, 128x128 per wave).
    if(arg.get_str("warps") == "2x2")
    {
        const std::string wt    = arg.get_str("wt");
        const std::string place = arg.get_str("place");
        // B-only multicast (ClusterN == 1) and the XCD-region placement: wt 32 or 16.
        if(tile == "256x256x256" && (wt == "32" || wt == "16") &&
           (cluster == "4x1" || cluster == "2x1"))
        {
            auto go = [&](auto wt_c) -> int {
                constexpr int W = decltype(wt_c)::value;
                if(place == "8x4")
                    return cluster == "4x1"
                               ? run<Instance<256, 256, 256, 2, 2, W, W, 128, TdmEpi, 4, 1, 8, 4>>(
                                     arg, name)
                               : run<Instance<256, 256, 256, 2, 2, W, W, 128, TdmEpi, 2, 1, 8, 4>>(
                                     arg, name);
                if(place == "default")
                    return cluster == "4x1"
                               ? run<Instance<256, 256, 256, 2, 2, W, W, 128, TdmEpi, 4, 1>>(arg,
                                                                                             name)
                               : run<Instance<256, 256, 256, 2, 2, W, W, 128, TdmEpi, 2, 1>>(arg,
                                                                                             name);
                std::printf("-place=%s: default | 8x4\n", place.c_str());
                return 2;
            };
            return wt == "32" ? go(ck_tile::number<32>{}) : go(ck_tile::number<16>{});
        }
        if(place != "default")
        {
            std::printf("-place needs -warps=2x2 -wt=32|16 -cluster=4x1|2x1\n");
            return 2;
        }
        if(tile != "256x256x256" || (cluster != "1x1" && cluster != "2x2") ||
           (wt != "32" && wt != "16"))
        {
            std::printf("-warps=2x2 needs -tile=256x256x256, -cluster=1x1|2x2|4x1|2x1, "
                        "-wt=32|16\n");
            return 2;
        }
        if(wt == "32")
            return cluster == "2x2"
                       ? run<Instance<256, 256, 256, 2, 2, 32, 32, 128, TdmEpi, 2>>(arg, name)
                       : run<Instance<256, 256, 256, 2, 2, 32, 32, 128, TdmEpi>>(arg, name);
        return cluster == "2x2"
                   ? run<Instance<256, 256, 256, 2, 2, 16, 16, 128, TdmEpi, 2>>(arg, name)
                   : run<Instance<256, 256, 256, 2, 2, 16, 16, 128, TdmEpi>>(arg, name);
    }
    if(tile == "256x256x256" && cluster == "2x2")
        return run<Instance<256, 256, 256, 4, 4, 32, 32, 128, TdmEpi, 2>>(arg, name);
    if(cluster != "1x1")
    {
        std::printf("unsupported -cluster=%s for -tile=%s (2x2 is for 256x256x256 only)\n",
                    cluster.c_str(),
                    tile.c_str());
        return 2;
    }
    if(tile == "256x256x256")
        return run<Instance<256, 256, 256, 4, 4, 32, 32, 128, TdmEpi>>(arg, name);
    if(tile == "64x256x256")
        return run<Instance<64, 256, 256, 2, 2, 16, 16, 128, TdmEpi>>(arg, name);
    if(tile == "32x256x256")
        return run<Instance<32, 256, 256, 2, 2, 16, 16, 128, TdmEpi>>(arg, name);
    if(tile == "32x128x256")
        return run<Instance<32, 128, 256, 2, 2, 16, 16, 128, TdmEpi>>(arg, name);
    if(tile == "32x64x256")
        return run<Instance<32, 64, 256, 2, 2, 16, 16, 128, TdmEpi>>(arg, name);
    // 16-row tiles: one warp tile in M, the four waves along N (warps 1x4x1)
    if(tile == "16x512x256")
        return run<Instance<16, 512, 256, 1, 4, 16, 16, 128, TdmEpi>>(arg, name);
    if(tile == "16x256x256")
        return run<Instance<16, 256, 256, 1, 4, 16, 16, 128, TdmEpi>>(arg, name);
    if(tile == "16x128x256")
        return run<Instance<16, 128, 256, 1, 4, 16, 16, 128, TdmEpi>>(arg, name);
    if(tile == "16x64x256")
        return run<Instance<16, 64, 256, 1, 4, 16, 16, 128, TdmEpi>>(arg, name);
    std::printf("unknown -tile=%s (256x256x256, 64x256x256, 32x256x256, 32x128x256, 32x64x256, "
                "16x512x256, 16x256x256, 16x128x256, 16x64x256)\n",
                tile.c_str());
    return 2;
#endif
}

int dispatch(const ck_tile::ArgParser& arg)
{
    // The default (256x256x256, CShuffle, no split-K) keeps the name it had as the only instance.
    const std::string tile = arg.get_str("tile");
    const std::string epi  = arg.get_str("epilogue");
    const std::string name =
        "ck_comp_tdm_v3_fp8_bf16_rcr_" + tile +
        (arg.get_str("warps") == "2x2"
             ? "_w2x2x1_wt" + arg.get_str("wt") + "x" + arg.get_str("wt") + "x128"
         : tile == "256x256x256"
             ? "_w4x4x1_wt32x32x128"
             : (tile.rfind("16x", 0) == 0 ? "_w1x4x1_wt16x16x128" : "_w2x2x1_wt16x16x128")) +
        (epi == "tdm" ? "_tdm" : "") +
        (arg.get_str("cluster") != "1x1" ? "_cl" + arg.get_str("cluster") : "") +
        (arg.get_str("place") != "default" ? "_xcd" + arg.get_str("place") : "") +
        (arg.get_int("k_batch") > 1 ? "_kb" + arg.get_str("k_batch") : "");
    if(epi == "cshuffle")
        return dispatch_tile<false>(arg, name);
    if(epi == "tdm")
        return dispatch_tile<true>(arg, name);
    std::printf("unknown -epilogue=%s (cshuffle, tdm)\n", epi.c_str());
    return 2;
}

} // namespace

int main(int argc, char* argv[])
{
    ck_tile::ArgParser arg;
    arg.insert("m", "4096", "M")
        .insert("n", "4096", "N")
        .insert("k", "65536", "K")
        .insert("tile",
                "256x256x256",
                "256x256x256 (16 waves) | 64x256x256 | 32x256x256 | 32x128x256 | 32x64x256 | "
                "16x512x256 | 16x256x256 | 16x128x256 | 16x64x256 (4 waves)")
        .insert("epilogue", "cshuffle", "cshuffle (padded; split-K) | tdm")
        .insert(
            "cluster", "1x1", "1x1 | 2x2 (256x256x256 only): workgroup cluster with TDM multicast")
        .insert("warps", "default", "default | 2x2 (EXPERIMENT: 256x256x256 with 4 waves)")
        .insert("wt", "32", "with -warps=2x2: warp tile 32 (32x32x128) | 16 (16x16x128)")
        .insert("place",
                "default",
                "with -warps=2x2 -wt=32 -cluster=4x1|2x1: default | 8x4 (EXPERIMENT: each XCD "
                "covers an 8M x 4N tile region)")
        .insert("k_batch", "1", "split K into this many atomically added ranges (CShuffle only)")
        .insert("mode", "peak", "verify-int | verify-rand | peak | sustained")
        .insert("data", "rand", "input data for peak/sustained: rand | int")
        .insert("seed", "12345", "RNG seed for the inputs")
        .insert("sigma", "0.1", "standard deviation of the rand inputs (before e4m3 rounding)")
        .insert("warmup", "-1", "untimed launches per sample (-1: peak 1, sustained 50)")
        .insert("repeat", "-1", "timed launches per sample (-1: peak 3, sustained 100)")
        .insert("rounds", "-1", "samples (-1: peak 15, sustained 1)")
        .insert("gap_ms", "-1", "idle before each sample in ms (-1: peak 25, sustained 0)")
        .insert("verify_launches", "5", "verify modes: launches, all outputs must be identical")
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
