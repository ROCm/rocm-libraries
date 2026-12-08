// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

/**
 * @file
 * @brief MX FP8 GEMM on comp_tdm_v3 with the swizzled scale layout of
 *        ck_tile::mx_scale_swizzle_comp_tdm_v3: the read-ahead K loop (Policy::kReadAhead) with
 *        the scales staged in LDS (Policy::kMxScaleLds), and the default K loop with wide scale
 *        reads (Policy::kMxScaleWide), as tuned in example 55.
 * @details fp8 x fp8, 32-element E8M0 scales, bf16 C, 256x256x256 block tiles with 2x2 waves and
 *          16x16x128 warp tiles; the TDM epilogue without a cluster and with 4x4 clusters, and the
 *          CShuffle epilogue for split-K.
 *          - Without kReadAheadAnyK, even K tile counts run and odd ones are rejected on the host.
 *          - With kReadAheadAnyK, odd counts and a single K tile run.
 *          - Split-K: every split must start on a K tile boundary of the swizzled layout, and
 *            without kReadAheadAnyK hold an even K tile count.
 *          - Host only: the per-M-tile scale row stride (GetScalePacksKRowStride) rounds up to
 *            whole K tiles in every swizzled configuration.
 *          - The default K loop with wide scale reads takes K tails: a partial last K tile and K
 *            not a multiple of 128 or of 32 (the scale rows hold ceil(K / 32) blocks, padded to
 *            whole 4-block packs with 1.0). Several M tiles check that each row block reads its
 *            own scales.
 *          - The L2 prefetch of the read-ahead loop (kReadAheadGl2Dist) at partial last M and N
 *            tiles, with K deep enough that the rows past M or N would leave the allocations, and
 *            with 4x4 clusters, whose padding workgroups own tiles entirely past M and N.
 *          A and B are integers in [-3, 3] and the scale exponents in [-2, 2], so the fp32
 *          accumulation is exact and C is checked against a double reference to bf16 rounding
 *          (plus k_batch roundings of the split-K partial sums).
 */

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <random>
#include <vector>

#include <gtest/gtest.h>

#include "ck_tile/core.hpp"
#include "ck_tile/host.hpp"
#include "ck_tile/host/mx_processing.hpp"
#include "ck_tile/ops/epilogue.hpp"
#include "ck_tile/ops/gemm.hpp"
#include "ck_tile/ops/gemm/kernel/mx_gemm_kernel.hpp"

// Outside the anonymous namespace: the host pass never reads the policy flags.
namespace mx_tdm_v3_readahead_test {
// The MX read-ahead settings of example 55 (sweep_mx_ra.json, ra_pf6): scales in LDS, packed
// scale registers, cluster barriers with the early signal, B and A in halves with the last reads
// of a buffer 8 WMMAs into the second half, L2 prefetch 6 K tiles ahead.
struct ReadAheadPolicy : ck_tile::GemmPipelineAgBgCrCompTDMV3Policy
{
    static constexpr bool kWmmaK1PerLane16              = true;
    static constexpr bool kMxScaleWide                  = true;
    static constexpr bool kStreamARowPrefetch           = true;
    static constexpr bool kMxScaleLds                   = true;
    static constexpr bool kReadAhead                    = true;
    static constexpr bool kReadAheadCluster             = true;
    static constexpr bool kReadAheadClusterEarly        = true;
    static constexpr bool kReadAheadBlockB              = false;
    static constexpr bool kReadAheadSplitA              = true;
    static constexpr ck_tile::index_t kReadAheadLateAt  = 8;
    static constexpr bool kReadAheadPackScales          = true;
    static constexpr ck_tile::index_t kReadAheadGl2Dist = 6;
};
struct ReadAheadAnyKPolicy : ReadAheadPolicy
{
    static constexpr bool kReadAheadAnyK = true;
};
// Example 55's -policy=readahead_anyk_nopf: any K, no L2 prefetch.
struct ReadAheadAnyKNoPrefetchPolicy : ReadAheadAnyKPolicy
{
    static constexpr ck_tile::index_t kReadAheadGl2Dist = 0;
};
// The read-ahead loop of example 55's -policy=readahead_staged: any K, no cluster barriers and no
// L2 prefetch (paired with the staged TDM epilogue).
struct ReadAheadStagedPolicy : ck_tile::GemmPipelineAgBgCrCompTDMV3Policy
{
    static constexpr bool kWmmaK1PerLane16             = true;
    static constexpr bool kMxScaleWide                 = true;
    static constexpr bool kStreamARowPrefetch          = true;
    static constexpr bool kMxScaleLds                  = true;
    static constexpr bool kReadAhead                   = true;
    static constexpr bool kReadAheadBlockB             = false;
    static constexpr bool kReadAheadSplitA             = true;
    static constexpr ck_tile::index_t kReadAheadLateAt = 8;
    static constexpr bool kReadAheadPackScales         = true;
    static constexpr bool kReadAheadAnyK               = true;
};
// Example 55's -policy=readahead_splitk: cluster-fused split-K (MxGemmKernel::kClusterSplitK)
// on the read-ahead loop with cluster barriers, without the L2 prefetch, an even K tile count per
// split; and with kReadAheadAnyK, any K tile count per split.
struct ClusterSplitKPolicy : ReadAheadPolicy
{
    static constexpr ck_tile::index_t kReadAheadGl2Dist = 0;
    static constexpr bool kClusterSplitK                = true;
};
struct ClusterSplitKAnyKPolicy : ClusterSplitKPolicy
{
    static constexpr bool kReadAheadAnyK = true;
};
// The default K loop of example 55 (its -policy=wide): wide scale reads from global memory.
struct WideScalePolicy : ck_tile::GemmPipelineAgBgCrCompTDMV3Policy
{
    static constexpr bool kWmmaK1PerLane16    = true;
    static constexpr bool kMxScaleWide        = true;
    static constexpr bool kStreamARowPrefetch = true;
};
} // namespace mx_tdm_v3_readahead_test

namespace {

using ADataType     = ck_tile::fp8_t;
using BDataType     = ck_tile::fp8_t;
using ScaleDataType = ck_tile::e8m0_t;
using CDataType     = ck_tile::bf16_t;
using RowMajor      = ck_tile::tensor_layout::gemm::RowMajor;
using ColumnMajor   = ck_tile::tensor_layout::gemm::ColumnMajor;

constexpr ck_tile::index_t kScale = 32;
constexpr ck_tile::index_t kTile  = 256;
constexpr ck_tile::index_t kWarps = 2;
constexpr ck_tile::index_t kWarp  = 16;
constexpr ck_tile::index_t kWarpK = 128;

// Block tile TileM x TileN x TileK on WarpsM x WarpsN waves (2x2 by default); ClusterM x ClusterN
// workgroup clusters; with EpiStage > 0 the TDM epilogue stores C in slabs of EpiStage M
// iterations through EpiBuffers LDS buffers (TdmEpilogueStaged), slab rows padded by EpiLdsPad
// elements.
template <typename Policy_,
          bool TdmEpi_,
          ck_tile::index_t ClusterM_,
          ck_tile::index_t ClusterN_   = ClusterM_,
          ck_tile::index_t TileM_      = kTile,
          ck_tile::index_t TileN_      = kTile,
          ck_tile::index_t TileK_      = kTile,
          ck_tile::index_t EpiStage_   = 0,
          ck_tile::index_t EpiBuffers_ = 2,
          ck_tile::index_t EpiLdsPad_  = 0,
          ck_tile::index_t WarpsM_     = kWarps,
          ck_tile::index_t WarpsN_     = kWarps>
struct Config
{
    using Policy                              = Policy_;
    static constexpr bool TdmEpi              = TdmEpi_;
    static constexpr ck_tile::index_t kTileM  = TileM_;
    static constexpr ck_tile::index_t kTileN  = TileN_;
    static constexpr ck_tile::index_t kTileK  = TileK_;
    static constexpr ck_tile::index_t kWarpsM = WarpsM_;
    static constexpr ck_tile::index_t kWarpsN = WarpsN_;
    static constexpr bool kCluster            = ClusterM_ * ClusterN_ > 1;
    static constexpr bool kPad                = !TdmEpi_; // CShuffle: partial C tiles; TDM clips
    using TileShape =
        std::conditional_t<kCluster,
                           ck_tile::ClusterTileGemmShape<ck_tile::sequence<ClusterM_, ClusterN_, 1>,
                                                         ck_tile::sequence<TileM_, TileN_, TileK_>,
                                                         ck_tile::sequence<WarpsM_, WarpsN_, 1>,
                                                         ck_tile::sequence<kWarp, kWarp, kWarpK>>,
                           ck_tile::TileGemmShape<ck_tile::sequence<TileM_, TileN_, TileK_>,
                                                  ck_tile::sequence<WarpsM_, WarpsN_, 1>,
                                                  ck_tile::sequence<kWarp, kWarp, kWarpK>>>;
    using Partitioner =
        std::conditional_t<kCluster,
                           ck_tile::GemmClusterTilePartitioner<TileShape>,
                           ck_tile::GemmSpatiallyLocalTilePartitioner<TileShape, 8, 4>>;
    using Traits          = ck_tile::TileGemmUniversalTraits<kPad,
                                                             kPad,
                                                             false, // kPadK
                                                             true,  // DoubleSmemBuffer
                                                             RowMajor,
                                                             ColumnMajor,
                                                             RowMajor,
                                                             true,   // TransposeC
                                                             false,  // StructuredSparsity
                                                             false,  // Persistent
                                                             1,      // NumWaveGroups
                                                             false>; // Preshuffle
    using Problem         = ck_tile::MxGemmPipelineProblem<ADataType,
                                                           BDataType,
                                                           float,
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
    using Pipeline        = ck_tile::GemmPipelineAgBgCrCompTDMV3<Problem, Policy>;
    using EpilogueProblem = ck_tile::CShuffleEpilogueProblem<ADataType,
                                                             BDataType,
                                                             ck_tile::tuple<>,
                                                             float,
                                                             CDataType,
                                                             ck_tile::tuple<>,
                                                             RowMajor,
                                                             ck_tile::element_wise::PassThrough,
                                                             TileM_,
                                                             TileN_,
                                                             WarpsM_,
                                                             WarpsN_,
                                                             kWarp,
                                                             kWarp,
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
    using TdmEpilogue_ =
        std::conditional_t<(EpiStage_ > 0),
                           ck_tile::TdmEpilogueStaged<EpilogueProblem,
                                                      EpiStage_,
                                                      EpiBuffers_,
                                                      ck_tile::element_wise::PassThrough,
                                                      false,
                                                      EpiLdsPad_>,
                           ck_tile::TdmEpilogue<EpilogueProblem>>;
    using Epilogue =
        std::conditional_t<TdmEpi_, TdmEpilogue_, ck_tile::CShuffleEpilogue<EpilogueProblem>>;
    using Kernel = ck_tile::MxGemmKernel<Partitioner, Pipeline, Epilogue>;
    static_assert(Pipeline::kMxScaleSwizzled, "the swizzled scale layout is under test");
    static_assert(!Policy::kReadAhead || Pipeline::kMxScaleLdsActive,
                  "the read-ahead loop needs the scales in LDS");
};

using mx_tdm_v3_readahead_test::ClusterSplitKAnyKPolicy;
using mx_tdm_v3_readahead_test::ClusterSplitKPolicy;
using mx_tdm_v3_readahead_test::ReadAheadAnyKNoPrefetchPolicy;
using mx_tdm_v3_readahead_test::ReadAheadAnyKPolicy;
using mx_tdm_v3_readahead_test::ReadAheadPolicy;
using mx_tdm_v3_readahead_test::ReadAheadStagedPolicy;
using mx_tdm_v3_readahead_test::WideScalePolicy;

// A non-null, 16-byte aligned workspace address for the host checks of cluster-fused split-K
// (never dereferenced).
void* const kHostWorkspace = reinterpret_cast<void*>(std::uintptr_t{1} << 20);

// Host check only (no device buffers are read). Cluster-fused split-K kernels get the workspace
// `ws`.
template <typename Cfg>
bool HostSupported(ck_tile::index_t M,
                   ck_tile::index_t N,
                   ck_tile::index_t K,
                   ck_tile::index_t k_batch = 1,
                   void* ws                 = kHostWorkspace)
{
    using Kernel = typename Cfg::Kernel;
    const ck_tile::MxGemmHostArgs<1, 1, 0> args(
        {nullptr}, {nullptr}, {nullptr}, {nullptr}, {}, nullptr, k_batch, M, N, K, {K}, {K}, {}, N);
    auto kargs = Kernel::MakeKernelArgs(args);
    if constexpr(Kernel::kClusterSplitK)
        Kernel::SetWorkSpacePointer(kargs, ws);
    else
        ck_tile::ignore = ws;
    return Kernel::IsSupportedArgument(kargs);
}

// Scale blocks of a row (the last one partial when K is not a multiple of 32), and the E8M0 bytes
// of a natural scale row: whole 4-block packs.
ck_tile::index_t ScaleBlocks(ck_tile::index_t K) { return ck_tile::integer_divide_ceil(K, kScale); }
ck_tile::index_t ScaleRowBytes(ck_tile::index_t K)
{
    return ck_tile::integer_least_multiple(ScaleBlocks(K), 4);
}

// One operand: `rows` rows of K values (integers in [-3, 3]), padded to `pad` rows, and its
// natural scales, ScaleRowBytes(K) E8M0 bytes per row: ScaleBlocks(K) exponents in [-2, 2], the
// rest of the row and the padded rows 1.0. e holds the exponents, ScaleBlocks(K) per row.
struct Operand
{
    std::vector<ADataType> q;
    std::vector<float> v;
    std::vector<ScaleDataType> s;
    std::vector<int> e;
};

Operand MakeOperand(ck_tile::index_t rows, ck_tile::index_t pad, ck_tile::index_t K, uint32_t seed)
{
    const ck_tile::index_t ks  = ScaleBlocks(K);
    const ck_tile::index_t ksr = ScaleRowBytes(K);
    Operand o;
    o.q.assign(static_cast<size_t>(rows) * K, ck_tile::type_convert<ADataType>(0.f));
    o.v.assign(o.q.size(), 0.f);
    o.s.assign(static_cast<size_t>(pad) * ksr, ck_tile::bit_cast<ScaleDataType>(uint8_t{127}));
    o.e.assign(static_cast<size_t>(rows) * ks, 0);
    std::mt19937 g(seed);
    std::uniform_int_distribution<int> dv(-3, 3), de(-2, 2);
    for(size_t i = 0; i < o.q.size(); ++i)
    {
        o.q[i] = ck_tile::type_convert<ADataType>(static_cast<float>(dv(g)));
        o.v[i] = ck_tile::type_convert<float>(o.q[i]);
    }
    for(size_t r = 0; r < static_cast<size_t>(rows); ++r)
        for(ck_tile::index_t b = 0; b < ks; ++b)
        {
            const int ex     = de(g);
            o.e[r * ks + b]  = ex;
            o.s[r * ksr + b] = ck_tile::bit_cast<ScaleDataType>(static_cast<uint8_t>(127 + ex));
        }
    return o;
}

template <typename Cfg>
class TestMxGemmTdmV3ReadAhead : public ::testing::Test
{
    protected:
    void SetUp() override
    {
        if(!ck_tile::is_gfx125_supported())
            GTEST_SKIP() << "TDM requires gfx1250";
        // As the MX harness: cluster multicast is not enabled on gfx1250 asicRevision 0.
        // Cluster-fused split-K always launches clusters.
        if((Cfg::kCluster || Cfg::Kernel::kClusterSplitK) && ck_tile::get_device_revision() == 0)
            GTEST_SKIP() << "cluster launch is not enabled on gfx1250 asicRevision=0";
    }

    void
    Run(ck_tile::index_t M, ck_tile::index_t N, ck_tile::index_t K, ck_tile::index_t k_batch = 1)
    {
        using Kernel                 = typename Cfg::Kernel;
        using Pipeline               = typename Cfg::Pipeline;
        const ck_tile::index_t ks    = ScaleBlocks(K);
        const ck_tile::index_t ksr   = ScaleRowBytes(K);
        const ck_tile::index_t pad_m = ck_tile::integer_least_multiple(M, Cfg::kTileM);
        const ck_tile::index_t pad_n = ck_tile::integer_least_multiple(N, Cfg::kTileN);
        const Operand a              = MakeOperand(M, pad_m, K, 11u + K + M);
        const Operand b              = MakeOperand(N, pad_n, K, 23u + K + N);
        const auto sa                = ck_tile::mx_scale_swizzle_comp_tdm_v3(a.s.data(),
                                                              pad_m,
                                                              ksr,
                                                              Cfg::kTileM,
                                                              Cfg::kWarpsM,
                                                              kWarp,
                                                              Cfg::kTileK,
                                                              Pipeline::kMxScaleLdsActive);
        const auto sb                = ck_tile::mx_scale_swizzle_comp_tdm_v3(b.s.data(),
                                                              pad_n,
                                                              ksr,
                                                              Cfg::kTileN,
                                                              Cfg::kWarpsN,
                                                              kWarp,
                                                              Cfg::kTileK,
                                                              Pipeline::kMxScaleLdsActive);

        const size_t c_elems = static_cast<size_t>(M) * N;
        ck_tile::DeviceMem a_dev(a.q.size() * sizeof(ADataType));
        ck_tile::DeviceMem b_dev(b.q.size() * sizeof(BDataType));
        ck_tile::DeviceMem sa_dev(sa.size());
        ck_tile::DeviceMem sb_dev(sb.size());
        ck_tile::DeviceMem c_dev(c_elems * sizeof(CDataType));
        a_dev.ToDevice(a.q.data());
        b_dev.ToDevice(b.q.data());
        sa_dev.ToDevice(sa.data());
        sb_dev.ToDevice(sb.data());
        c_dev.SetZero();

        const ck_tile::MxGemmHostArgs<1, 1, 0> args({a_dev.GetDeviceBuffer()},
                                                    {sa_dev.GetDeviceBuffer()},
                                                    {b_dev.GetDeviceBuffer()},
                                                    {sb_dev.GetDeviceBuffer()},
                                                    {},
                                                    c_dev.GetDeviceBuffer(),
                                                    k_batch,
                                                    M,
                                                    N,
                                                    K,
                                                    {K},
                                                    {K},
                                                    {},
                                                    N);
        auto kargs = Kernel::MakeKernelArgs(args);
        // Cluster-fused split-K: the workspace (uninitialised; none at k_batch 1), and C filled
        // with a NaN pattern so that an output the reduction misses fails.
        std::unique_ptr<ck_tile::DeviceMem> ws_dev;
        if constexpr(Kernel::kClusterSplitK)
        {
            const std::size_t ws_bytes = Kernel::GetWorkSpaceSize(kargs);
            EXPECT_EQ(ws_bytes,
                      k_batch > 1 ? static_cast<std::size_t>(k_batch) * c_elems * sizeof(CDataType)
                                  : 0u);
            if(ws_bytes > 0)
            {
                ws_dev = std::make_unique<ck_tile::DeviceMem>(ws_bytes);
                ASSERT_EQ(hipMemset(ws_dev->GetDeviceBuffer(), 0x7F, ws_bytes), hipSuccess);
                Kernel::SetWorkSpacePointer(kargs, ws_dev->GetDeviceBuffer());
            }
            ASSERT_EQ(hipMemset(c_dev.GetDeviceBuffer(), 0xFF, c_elems * sizeof(CDataType)),
                      hipSuccess);
        }
        ASSERT_TRUE(Kernel::IsSupportedArgument(kargs))
            << "M=" << M << " N=" << N << " K=" << K << " k_batch=" << k_batch;
        const dim3 grids  = Kernel::GridSize(M, N, k_batch);
        const dim3 blocks = Kernel::BlockSize();
        if constexpr(Cfg::kCluster || Kernel::kClusterSplitK)
            ck_tile::launch_kernel(
                ck_tile::stream_config{nullptr, false},
                ck_tile::make_kernel<1>(
                    Kernel{}, Kernel::ClusterSize(k_batch), grids, blocks, 0, kargs));
        else
            ck_tile::launch_kernel(ck_tile::stream_config{nullptr, false},
                                   ck_tile::make_kernel<1>(Kernel{}, grids, blocks, 0, kargs));
        ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);

        std::vector<CDataType> c(c_elems);
        c_dev.FromDevice(c.data());
        constexpr double u = 0x1p-8; // bf16 unit roundoff
        size_t bad         = 0;
        for(ck_tile::index_t m = 0; m < M; ++m)
            for(ck_tile::index_t n = 0; n < N; ++n)
            {
                double s = 0, s_abs = 0;
                for(ck_tile::index_t blk = 0; blk < ks; ++blk)
                {
                    double part = 0, part_abs = 0;
                    for(ck_tile::index_t j = blk * kScale; j < std::min(K, (blk + 1) * kScale); ++j)
                    {
                        const double p = static_cast<double>(a.v[static_cast<size_t>(m) * K + j]) *
                                         b.v[static_cast<size_t>(n) * K + j];
                        part += p;
                        part_abs += std::fabs(p);
                    }
                    const double sc = std::ldexp(1.0,
                                                 a.e[static_cast<size_t>(m) * ks + blk] +
                                                     b.e[static_cast<size_t>(n) * ks + blk]);
                    s += part * sc;
                    s_abs += part_abs * sc;
                }
                const double got = ck_tile::type_convert<float>(c[static_cast<size_t>(m) * N + n]);
                const double tol = std::fabs(s) * u + (k_batch > 1 ? k_batch * s_abs * u : 0.0);
                if(!(std::fabs(got - s) <= tol) && bad++ < 8)
                    ADD_FAILURE() << "C(" << m << ", " << n << ") = " << got << ", expected " << s
                                  << " (M=" << M << " N=" << N << " K=" << K
                                  << " k_batch=" << k_batch << ")";
            }
        EXPECT_EQ(bad, 0u) << "mismatches, M=" << M << " N=" << N << " K=" << K
                           << " k_batch=" << k_batch;
    }
};

// --- without kReadAheadAnyK: even K tile counts -------------------------------------------------

template <typename Cfg>
class TestMxGemmTdmV3ReadAheadEvenK : public TestMxGemmTdmV3ReadAhead<Cfg>
{
};
using EvenKConfigs =
    ::testing::Types<Config<ReadAheadPolicy, true, 1>, Config<ReadAheadPolicy, true, 4>>;
TYPED_TEST_SUITE(TestMxGemmTdmV3ReadAheadEvenK, EvenKConfigs);

TYPED_TEST(TestMxGemmTdmV3ReadAheadEvenK, EvenKTiles)
{
    for(ck_tile::index_t k : {512, 2048})
        this->Run(512, 512, k);
    // partial M and N tiles
    this->Run(640, 384, 1024);
}
TYPED_TEST(TestMxGemmTdmV3ReadAheadEvenK, RejectsOddKTileCounts)
{
    for(ck_tile::index_t k : {512, 1024})
        EXPECT_TRUE(HostSupported<TypeParam>(512, 512, k)) << "K=" << k;
    for(ck_tile::index_t k : {256, 768, 1280})
        EXPECT_FALSE(HostSupported<TypeParam>(512, 512, k)) << "K=" << k;
}
// The scale row stride rounds up to whole K tiles here too (the gate rejects such K).
TYPED_TEST(TestMxGemmTdmV3ReadAheadEvenK, ScaleRowStrideRoundsToKTiles)
{
    using Kernel = typename TypeParam::Kernel;
    EXPECT_EQ(Kernel::GetScalePacksKRowStride(512), 4);
    EXPECT_EQ(Kernel::GetScalePacksKRowStride(640), 6);
}
// L2 prefetch at the partial last M and N tiles (2.5 M tiles, 1.25 N tiles; 34 K tiles): the rows
// past M (N) of the last tile lie up to 1 MB past the end of A (B). Then one M tile by three N
// tiles, which the 4x4 cluster rows round up to a 4 x 4 grid of workgroups: before the prefetch
// rows were clamped, both faulted (illegal memory access) on gfx1250.
TYPED_TEST(TestMxGemmTdmV3ReadAheadEvenK, PrefetchAtMNEdges)
{
    this->Run(640, 320, 8704);
    this->Run(256, 768, 8704);
}

// --- with kReadAheadAnyK ----------------------------------------------------------------------

template <typename Cfg>
class TestMxGemmTdmV3ReadAheadAnyK : public TestMxGemmTdmV3ReadAhead<Cfg>
{
};
using AnyKConfigs =
    ::testing::Types<Config<ReadAheadAnyKPolicy, true, 1>,
                     Config<ReadAheadAnyKPolicy, true, 4>,
                     Config<ReadAheadAnyKPolicy, true, 2, 4>,
                     Config<ReadAheadAnyKNoPrefetchPolicy, true, 4, 4, 128, 128, 256>>;
TYPED_TEST_SUITE(TestMxGemmTdmV3ReadAheadAnyK, AnyKConfigs);

// One, three and five K tiles, and a 128-deep partial last K tile (1.5 and 4.5 K tiles), then
// partial M and N tiles with an odd count.
TYPED_TEST(TestMxGemmTdmV3ReadAheadAnyK, AnyKTiles)
{
    for(ck_tile::index_t k : {256, 768, 1280, 384, 1152, 512})
    {
        EXPECT_TRUE(HostSupported<TypeParam>(512, 512, k)) << "K=" << k;
        this->Run(512, 512, k);
    }
    this->Run(640, 384, 768);
}
// L2 prefetch at the partial last M and N tiles and on cluster padding, with a partial last K tile
// (K = 8576: 33.5 K tiles); see the even-K case.
TYPED_TEST(TestMxGemmTdmV3ReadAheadAnyK, PrefetchAtMNEdges)
{
    this->Run(640, 320, 8576);
    this->Run(256, 768, 8576);
}
// The A-scale pointer moves by whole K tiles of packs per M tile (5 packs: 3 K tiles' worth).
TYPED_TEST(TestMxGemmTdmV3ReadAheadAnyK, ScaleRowStrideRoundsToKTiles)
{
    using Kernel = typename TypeParam::Kernel;
    EXPECT_EQ(Kernel::GetScalePacksKRowStride(512), 4);
    EXPECT_EQ(Kernel::GetScalePacksKRowStride(640), 6);
    EXPECT_EQ(Kernel::GetScalePacksKRowStride(128), 2);
}

// --- default K loop with wide scale reads: K tails ---------------------------------------------

template <typename Cfg>
class TestMxGemmTdmV3WideScale : public TestMxGemmTdmV3ReadAhead<Cfg>
{
};
// 256x256x256 without and with 4x4 clusters, and the small tiles of example 55's -policy=wide on
// 2x4 clusters: 64x64x256 and 64x32x512 (two 256-deep K tiles per 512-deep one).
using WideScaleConfigs = ::testing::Types<Config<WideScalePolicy, true, 1>,
                                          Config<WideScalePolicy, true, 4>,
                                          Config<WideScalePolicy, true, 2, 4, 64, 64, 256>,
                                          Config<WideScalePolicy, true, 2, 4, 64, 32, 512>>;
TYPED_TEST_SUITE(TestMxGemmTdmV3WideScale, WideScaleConfigs);

// Whole K tiles, then a partial last K tile: a single 128-deep one (K = 128, where every M tile
// read the first M tile's scales before the K tile count was rounded up), 1.5 and 2.5 K tiles,
// K not a multiple of 128 (1000) and not of 32 (3535, an odd row length), each over two M and
// two N tiles; then partial M and N tiles.
TYPED_TEST(TestMxGemmTdmV3WideScale, KTails)
{
    for(ck_tile::index_t k : {512, 128, 384, 640, 1000, 3535})
    {
        EXPECT_TRUE(HostSupported<TypeParam>(512, 512, k)) << "K=" << k;
        this->Run(512, 512, k);
    }
    this->Run(640, 384, 1152);
}
// The row stride is ceil(K / 128) packs rounded up to whole K tiles (TileK / 128 packs each).
TYPED_TEST(TestMxGemmTdmV3WideScale, ScaleRowStrideRoundsToKTiles)
{
    using Kernel                       = typename TypeParam::Kernel;
    constexpr ck_tile::index_t kPacksK = TypeParam::kTileK / 128;
    for(ck_tile::index_t k : {512, 640, 128, 1000})
        EXPECT_EQ(Kernel::GetScalePacksKRowStride(k),
                  ck_tile::integer_least_multiple(ck_tile::integer_divide_ceil(k, 128), kPacksK))
            << "K=" << k;
    // 256-deep K tiles: 5 packs round up to 6
    if constexpr(kPacksK == 2)
        EXPECT_EQ(Kernel::GetScalePacksKRowStride(640), 6);
}

// --- read-ahead loop with the staged TDM epilogue -----------------------------------------------

template <typename Cfg>
class TestMxGemmTdmV3ReadAheadStaged : public TestMxGemmTdmV3ReadAhead<Cfg>
{
};
// Example 55's -policy=readahead_staged: 2x4 clusters, C in slabs of 2 of the 8 M iterations
// through 4 LDS buffers, slab rows padded by 8 elements; and one unpadded buffer, where every slab
// waits for the previous slab's store.
using StagedConfigs =
    ::testing::Types<Config<ReadAheadStagedPolicy, true, 2, 4, kTile, kTile, kTile, 2, 4, 8>,
                     Config<ReadAheadStagedPolicy, true, 1, 1, kTile, kTile, kTile, 2, 1>>;
TYPED_TEST_SUITE(TestMxGemmTdmV3ReadAheadStaged, StagedConfigs);

// Short K (one and a half K tiles) with many N tiles, as in the short, wide GEMMs this targets;
// then partial M and N tiles, whose slabs the TDM store clips.
TYPED_TEST(TestMxGemmTdmV3ReadAheadStaged, StagedEpilogue)
{
    this->Run(512, 2048, 384);
    this->Run(512, 512, 1536);
    this->Run(640, 320, 768);
}

// --- split-K (CShuffle epilogue) ---------------------------------------------------------------

template <typename Cfg>
class TestMxGemmTdmV3ReadAheadSplitK : public TestMxGemmTdmV3ReadAhead<Cfg>
{
};
using SplitKConfigs =
    ::testing::Types<Config<ReadAheadPolicy, false, 1>, Config<ReadAheadAnyKPolicy, false, 1>>;
TYPED_TEST_SUITE(TestMxGemmTdmV3ReadAheadSplitK, SplitKConfigs);

TYPED_TEST(TestMxGemmTdmV3ReadAheadSplitK, SplitK)
{
    constexpr bool kAnyK = TypeParam::Policy::kReadAheadAnyK;
    // Splits on K tile boundaries: 4 and 2 K tiles per split run.
    EXPECT_TRUE(HostSupported<TypeParam>(512, 512, 2048, 2));
    EXPECT_TRUE(HostSupported<TypeParam>(512, 512, 2048, 4));
    // A split that starts inside a K tile of the swizzled scale layout (2.5 and 5.33 K tiles per
    // split) is rejected with and without kReadAheadAnyK.
    EXPECT_FALSE(HostSupported<TypeParam>(512, 512, 1280, 2));
    EXPECT_FALSE(HostSupported<TypeParam>(512, 512, 4096, 3));
    // Three K tiles per split: kReadAheadAnyK only.
    EXPECT_EQ(HostSupported<TypeParam>(512, 512, 1536, 2), kAnyK);

    this->Run(512, 512, 2048, 2);
    this->Run(512, 512, 2048, 4);
    if constexpr(kAnyK)
        this->Run(512, 512, 1536, 2);
}

// --- cluster-fused split-K (TDM epilogue) --------------------------------------------------------

template <typename Cfg>
class TestMxGemmTdmV3ClusterSplitK : public TestMxGemmTdmV3ReadAhead<Cfg>
{
};
// Example 55's -policy=readahead_splitk instance: 256x224x256 on 4x1 waves (14 N iterations) in
// 2x2 clusters; the same with kReadAheadAnyK; and 256x256x256 on 2x2 waves without a cluster in
// the block shape (clusters of 1 x 1 x k_batch, up to 16 splits).
using ClusterSplitKConfigs =
    ::testing::Types<Config<ClusterSplitKPolicy, true, 2, 2, 256, 224, 256, 0, 2, 0, 4, 1>,
                     Config<ClusterSplitKAnyKPolicy, true, 2, 2, 256, 224, 256, 0, 2, 0, 4, 1>,
                     Config<ClusterSplitKAnyKPolicy, true, 1, 1>>;
TYPED_TEST_SUITE(TestMxGemmTdmV3ClusterSplitK, ClusterSplitKConfigs);

// k_batch 2 and 4 (and 1, the plain GEMM), whole tiles; then partial M and N tiles (640 x 480:
// 2.5 M and 2.1 N tiles) whose tile counts the 2x2 cluster rounds up (padding workgroups), and
// one M tile on a 2x2 cluster (a padding row of workgroups).
TYPED_TEST(TestMxGemmTdmV3ClusterSplitK, SplitK)
{
    constexpr ck_tile::index_t kN = TypeParam::kTileN;
    this->Run(512, 2 * kN, 2048, 4);
    this->Run(512, 2 * kN, 2048, 2);
    this->Run(512, 2 * kN, 1024, 1);
    this->Run(640, 480, 4096, 4);
    this->Run(640, 480, 1024, 2);
    this->Run(256, 3 * kN, 2048, 2);
}

// kReadAheadAnyK: an odd K tile count per split (one and three), and one K tile per split for
// 8 and 16 splits where the cluster allows them.
TYPED_TEST(TestMxGemmTdmV3ClusterSplitK, OddKTilesPerSplit)
{
    if constexpr(!TypeParam::Policy::kReadAheadAnyK)
    {
        GTEST_SKIP() << "an even K tile count per split without kReadAheadAnyK";
    }
    else
    {
        this->Run(512, 480, 1536, 2);
        this->Run(640, 480, 1024, 4);
        if constexpr(!TypeParam::kCluster)
        {
            this->Run(512, 264, 2048, 8);
            this->Run(300, 264, 4096, 16);
        }
    }
}

TYPED_TEST(TestMxGemmTdmV3ClusterSplitK, HostChecks)
{
    using Kernel = typename TypeParam::Kernel;
    static_assert(Kernel::kClusterSplitK);
    constexpr bool kAnyK            = TypeParam::Policy::kReadAheadAnyK;
    constexpr ck_tile::index_t kCMN = TypeParam::kCluster ? 4 : 1; // workgroups per z plane

    // The workspace: k_batch slices of M x N bf16, none at k_batch 1.
    const ck_tile::MxGemmHostArgs<1, 1, 0> args({nullptr},
                                                {nullptr},
                                                {nullptr},
                                                {nullptr},
                                                {},
                                                nullptr,
                                                4,
                                                512,
                                                448,
                                                2048,
                                                {2048},
                                                {2048},
                                                {},
                                                448);
    const auto kargs = Kernel::MakeKernelArgs(args);
    EXPECT_EQ(kargs.workspace_ptr, nullptr);
    EXPECT_EQ(Kernel::GetWorkSpaceSize(kargs), 4u * 512u * 448u * sizeof(CDataType));
    const dim3 cluster = Kernel::ClusterSize(4);
    EXPECT_EQ(cluster.x * cluster.y, static_cast<unsigned>(kCMN));
    EXPECT_EQ(cluster.z, 4u);

    EXPECT_TRUE(HostSupported<TypeParam>(512, 448, 2048, 1, nullptr)); // no workspace at k_batch 1
    EXPECT_TRUE(HostSupported<TypeParam>(512, 448, 2048, 2));
    EXPECT_TRUE(HostSupported<TypeParam>(512, 448, 2048, 4));
    // a workspace is needed, aligned to 16 bytes
    EXPECT_FALSE(HostSupported<TypeParam>(512, 448, 2048, 2, nullptr));
    EXPECT_FALSE(
        HostSupported<TypeParam>(512, 448, 2048, 2, static_cast<char*>(kHostWorkspace) + 8));
    // the reduction takes 2, 4, 8 or 16 splits
    EXPECT_FALSE(HostSupported<TypeParam>(512, 448, 3 * 512, 3));
    // at most 16 workgroups per cluster
    EXPECT_EQ(HostSupported<TypeParam>(512, 448, 8 * 256, 8), kCMN * 8 <= 16);
    EXPECT_EQ(HostSupported<TypeParam>(512, 448, 16 * 256, 16), kCMN * 16 <= 16);
    EXPECT_FALSE(HostSupported<TypeParam>(512, 448, 32 * 256, 32));
    // splits must start on K tile boundaries: 4.5 and 1.5 K tiles per split
    EXPECT_FALSE(HostSupported<TypeParam>(512, 448, 2304, 2));
    EXPECT_FALSE(HostSupported<TypeParam>(512, 448, 1536, 4));
    // three K tiles per split: kReadAheadAnyK only
    EXPECT_EQ(HostSupported<TypeParam>(512, 448, 1536, 2), kAnyK);
    // C stored in 16-byte groups: N a multiple of 8 bf16
    EXPECT_FALSE(HostSupported<TypeParam>(512, 452, 2048, 2));
    EXPECT_TRUE(HostSupported<TypeParam>(512, 456, 2048, 2));
}

} // namespace
