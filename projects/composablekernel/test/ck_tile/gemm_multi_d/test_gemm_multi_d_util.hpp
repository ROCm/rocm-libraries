// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
#pragma once
#include <algorithm>
#include <memory>
#include <numeric>
#include <sstream>
#include <vector>
#include <gtest/gtest.h>

#include "ck_tile/core.hpp"
#include "ck_tile/host.hpp"
#include "ck_tile/host/kernel_launch.hpp"
#include "ck_tile/ops/epilogue.hpp"
#include "ck_tile/ops/gemm.hpp"
#include "ck_tile/ops/gemm/kernel/gemm_multi_d_kernel.hpp"
#include "ck_tile/ops/elementwise/unary_element_wise_operation.hpp"

struct ElementWiseAddAdd
{
    template <typename E, typename C, typename D0, typename D1>
    CK_TILE_HOST_DEVICE auto operator()(E& e, const C& c, const D0& d0, const D1& d1) const -> void
    {
        const float x0_f = ck_tile::type_convert<float>(c) + ck_tile::type_convert<float>(d0) +
                           ck_tile::type_convert<float>(d1);

        e = ck_tile::type_convert<E>(x0_f);
    }
};

struct MultiplyMultiply
{
    template <typename E, typename C, typename D0, typename D1>
    CK_TILE_HOST_DEVICE auto operator()(E& e, const C& c, const D0& d0, const D1& d1) const -> void
    {
        const float x0_f = ck_tile::type_convert<float>(c) * ck_tile::type_convert<float>(d0) *
                           ck_tile::type_convert<float>(d1);

        e = ck_tile::type_convert<E>(x0_f);
    }
};

// Epilogue/pipeline selectors for tuple element 12 of TestCkTileGemmMultiD:
//   std::true_type  -> CompV3 pipeline + CShuffleEpilogue
//   std::false_type -> CompV3 pipeline + DefaultGemm2DEpilogue
//   MultiDTdmV1     -> CompTDMV1 pipeline + TdmMultiDEpilogue (gfx1250 only)
//   MultiDTdmV2     -> CompTDMV2 pipeline + TdmMultiDEpilogue (gfx1250 only)
//   MultiDTdmPC     -> CompTDMProducerConsumer pipeline + TdmMultiDEpilogue (gfx1250 only)
//   MultiDTdmV1Staged -> CompTDMV1 pipeline + TdmMultiDEpilogueStagedForPipeline, one M iteration
//                        per slab (gfx1250 only)
//   MultiDTdmRA       -> CompTDMRunAhead pipeline (default ring) + TdmMultiDEpilogue (gfx1250 only)
//   MultiDTdmRAStaged -> CompTDMRunAhead pipeline + TdmMultiDEpilogueStagedForPipeline, one M
//                        iteration per slab (gfx1250 only)
// For the TDM selectors, tuple element 13 is TransposeC (default std::false_type), element 14
// is the block tile as ck_tile::sequence<M, N, K> (default 128x128x64) and element 15 is the
// epilogue's DsRowBroadcastMask as std::integral_constant<ck_tile::index_t, Mask> (default 0;
// std::true_type means bit 0): every D_i whose bit is set is an N-vector passed with row stride 0.
struct MultiDTdmV1
{
};
struct MultiDTdmV2
{
};
struct MultiDTdmPC
{
};
struct MultiDTdmV1Staged
{
};
struct MultiDTdmRA
{
};
struct MultiDTdmRAStaged
{
};

template <typename T>
inline constexpr bool is_multi_d_tdm_v =
    std::is_same_v<T, MultiDTdmV1> || std::is_same_v<T, MultiDTdmV2> ||
    std::is_same_v<T, MultiDTdmPC> || std::is_same_v<T, MultiDTdmV1Staged> ||
    std::is_same_v<T, MultiDTdmRA> || std::is_same_v<T, MultiDTdmRAStaged>;

// How the D tensors are filled by TestCkTileGemmMultiD::Run.
enum class MultiDFill
{
    Uniform,          // D0, D1 uniform in [-1, 1]
    RampD0IdentityD1, // D0(m, n) = small ramp in (m, n) (in n alone for a stride-0 D0),
                      // D1 = identity of CDElementWiseFn, or for a row-broadcast D1 a
                      // small ramp in n around that identity
};

// How D0 varies over the batch in TestCkTileGemmMultiD::RunBatched. D1 is always a full M x N
// tensor per batch (an N-vector per batch if it is row-broadcast).
enum class D0Batch
{
    Full,       // a full M x N D0 per batch
    Bias,       // an N-vector per batch: row stride 0, batch stride N
    SharedBias, // one N-vector for every batch: row stride 0, batch stride 0
};

template <typename ADataType,
          typename BDataType,
          typename AccDataType,
          typename EDataType,
          typename DsDataType>
auto calculate_rtol_atol(const ck_tile::index_t K,
                         const ck_tile::index_t kbatch,
                         const float max_accumulated_value)
{
    using ComputeTypeAB =
        std::conditional_t<sizeof(ADataType) < sizeof(BDataType), ADataType, BDataType>;

    using ComputeType =
        std::conditional_t<sizeof(ComputeTypeAB) < sizeof(DsDataType), ComputeTypeAB, DsDataType>;

    // Calculate thresholds
    const auto rtol = ck_tile::get_relative_threshold<ComputeType, EDataType, AccDataType>(
        ck_tile::integer_divide_ceil(K, kbatch));
    const auto atol = ck_tile::get_absolute_threshold<ComputeType, EDataType, AccDataType>(
        max_accumulated_value / kbatch, ck_tile::integer_divide_ceil(K, kbatch));
    // Calculate error due to split_k accumulation
    const auto rtol_split_k =
        ck_tile::get_relative_threshold<EDataType, EDataType, EDataType>(kbatch);
    const auto atol_split_k = ck_tile::get_absolute_threshold<EDataType, EDataType, EDataType>(
        max_accumulated_value, kbatch);
    // Use higher threshold
    return ck_tile::make_tuple(std::max(rtol, rtol_split_k), std::max(atol, atol_split_k));
}

template <typename Tuple>
class TestCkTileGemmMultiD : public ::testing::Test
{
    protected:
    using ALayout           = std::tuple_element_t<0, Tuple>;
    using BLayout           = std::tuple_element_t<1, Tuple>;
    using D0Layout          = std::tuple_element_t<2, Tuple>;
    using D1Layout          = std::tuple_element_t<3, Tuple>;
    using ELayout           = std::tuple_element_t<4, Tuple>;
    using ADataType         = std::tuple_element_t<5, Tuple>;
    using BDataType         = std::tuple_element_t<6, Tuple>;
    using D0DataType        = std::tuple_element_t<7, Tuple>;
    using D1DataType        = std::tuple_element_t<8, Tuple>;
    using AccDataType       = std::tuple_element_t<9, Tuple>;
    using EDataType         = std::tuple_element_t<10, Tuple>;
    using CDElementWiseFn   = std::tuple_element_t<11, Tuple>;
    using UseCshuffleEpilog = std::tuple_element_t<12, Tuple>;
    using DsLayout          = ck_tile::tuple<D0Layout, D1Layout>;

    using DsDataType = ck_tile::tuple<D0DataType, D1DataType>;
    using ComputeType =
        std::conditional_t<sizeof(ADataType) < sizeof(BDataType), ADataType, BDataType>;

    static constexpr bool kIsTdm = is_multi_d_tdm_v<UseCshuffleEpilog>;
    static constexpr bool kTdmTransposeC =
        ck_tile::tuple_element_or_default_t<Tuple, 13, std::false_type>::value;
    using TdmBlockTile =
        ck_tile::tuple_element_or_default_t<Tuple, 14, ck_tile::sequence<128, 128, 64>>;
    static constexpr ck_tile::index_t kDsRowBroadcastMask = static_cast<ck_tile::index_t>(
        ck_tile::tuple_element_or_default_t<Tuple, 15, std::false_type>::value);
    static constexpr bool kD0RowBroadcast = (kDsRowBroadcastMask & 1) != 0;
    static constexpr bool kD1RowBroadcast = (kDsRowBroadcastMask & 2) != 0;

    // RunBatched launches the same pipeline and epilogue through BatchedGemmKernel.
    template <typename HostArgs>
    static constexpr bool kIsBatchedArgs =
        std::is_same_v<HostArgs, ck_tile::BatchedGemmMultiDHostArgs<DsDataType::size()>>;

    template <typename TilePartitioner,
              typename GemmPipeline,
              typename GemmEpilogue,
              typename HostArgs = ck_tile::GemmMultiDHostArgs<DsDataType::size()>>
    using KernelFor =
        std::conditional_t<kIsBatchedArgs<HostArgs>,
                           ck_tile::BatchedGemmKernel<TilePartitioner, GemmPipeline, GemmEpilogue>,
                           ck_tile::GemmKernelMultiD<TilePartitioner, GemmPipeline, GemmEpilogue>>;

    template <typename Kernel, int kBlockPerCu, typename HostArgs>
    static void launch_kernel_checked(const HostArgs& args, const ck_tile::stream_config& s)
    {
        auto kargs        = Kernel::MakeKernelArgs(args);
        const dim3 blocks = Kernel::BlockSize();
        const dim3 grids  = [&] {
            if constexpr(kIsBatchedArgs<HostArgs>)
                return Kernel::GridSize(args.M, args.N, args.k_batch, args.batch_count);
            else
                return Kernel::GridSize(args.M, args.N, args.k_batch);
        }();

        if(!Kernel::IsSupportedArgument(kargs))
        {
            throw std::runtime_error("Wrong! Arguments not supported! Skipping gemm!\n");
        }

        if(s.log_level_ > 0)
        {
            std::cout << "Launching kernel with args: " << Kernel::GetName() << '\n'
                      << "grid: {" << grids.x << ", " << grids.y << ", " << grids.z << "}"
                      << ", blocks: {" << blocks.x << ", " << blocks.y << ", " << blocks.z << "}"
                      << std::endl;
        }

        ck_tile::ignore = ck_tile::launch_kernel(
            s, ck_tile::make_kernel<kBlockPerCu>(Kernel{}, grids, blocks, 0, kargs));
    }

#if CK_TILE_USE_WMMA
    struct GemmWarpConfig_Wmma
    {
        static constexpr ck_tile::index_t M_Tile      = 128;
        static constexpr ck_tile::index_t N_Tile      = 128;
        static constexpr ck_tile::index_t K_Tile      = 64;
        static constexpr ck_tile::index_t M_Warp_Tile = 16;
        static constexpr ck_tile::index_t N_Warp_Tile = 16;
        static constexpr ck_tile::index_t K_Warp_Tile =
            ck_tile::get_k_warp_tile<ComputeType, M_Warp_Tile>();
    };
#else
    struct GemmWarpConfig_Mfma
    {
        static constexpr ck_tile::index_t M_Tile      = 256;
        static constexpr ck_tile::index_t N_Tile      = 256;
        static constexpr ck_tile::index_t K_Tile      = 64;
        static constexpr ck_tile::index_t M_Warp_Tile = 32;
        static constexpr ck_tile::index_t N_Warp_Tile = 32;
        static constexpr ck_tile::index_t K_Warp_Tile = 16;
    };
#endif

    template <typename GemmWarpConfig,
              typename ADataType,
              typename BDataType,
              typename DsDataType,
              typename AccDataType,
              typename EDataType,
              typename ALayout,
              typename BLayout,
              typename DsLayout,
              typename ELayout,
              typename CDEElementWise = ck_tile::element_wise::PassThrough,
              typename HostArgs>
    void invoke_gemm_multi_d(const HostArgs& args, const ck_tile::stream_config& s)
    {
        constexpr ck_tile::index_t M_Tile = GemmWarpConfig::M_Tile;
        constexpr ck_tile::index_t N_Tile = GemmWarpConfig::N_Tile;
        constexpr ck_tile::index_t K_Tile = GemmWarpConfig::K_Tile;

        constexpr ck_tile::index_t M_Warp = 2;
        constexpr ck_tile::index_t N_Warp = 2;
        constexpr ck_tile::index_t K_Warp = 1;

        constexpr ck_tile::index_t M_Warp_Tile = GemmWarpConfig::M_Warp_Tile;
        constexpr ck_tile::index_t N_Warp_Tile = GemmWarpConfig::N_Warp_Tile;
        constexpr ck_tile::index_t K_Warp_Tile = GemmWarpConfig::K_Warp_Tile;

        constexpr bool DoubleSmemBuffer = false;

        constexpr bool kPadM = false;
        constexpr bool kPadN = false;
        constexpr bool kPadK = false;

        constexpr bool TransposeC = false;

        constexpr int kBlockPerCu                         = 1;
        constexpr ck_tile::index_t TileParitionerGroupNum = 8;
        constexpr ck_tile::index_t TileParitionerM01      = 4;

        using GemmShape =
            ck_tile::TileGemmShape<ck_tile::sequence<M_Tile, N_Tile, K_Tile>,
                                   ck_tile::sequence<M_Warp, N_Warp, K_Warp>,
                                   ck_tile::sequence<M_Warp_Tile, N_Warp_Tile, K_Warp_Tile>>;
        using TilePartitioner = ck_tile::
            GemmSpatiallyLocalTilePartitioner<GemmShape, TileParitionerGroupNum, TileParitionerM01>;

        using GemmUniversalTraits = ck_tile::TileGemmUniversalTraits<kPadM,
                                                                     kPadN,
                                                                     kPadK,
                                                                     DoubleSmemBuffer,
                                                                     ALayout,
                                                                     BLayout,
                                                                     ELayout,
                                                                     TransposeC>;

        constexpr auto scheduler = ck_tile::GemmPipelineScheduler::Intrawave;

        using UniversalGemmProblem = ck_tile::UniversalGemmPipelineProblem<ADataType,
                                                                           BDataType,
                                                                           AccDataType,
                                                                           GemmShape,
                                                                           GemmUniversalTraits,
                                                                           scheduler>;

        using GemmPipeline = ck_tile::GemmPipelineAgBgCrCompV3<UniversalGemmProblem>;

        using DefaultGemmEpilogue = ck_tile::DefaultGemm2DEpilogue<
            ck_tile::DefaultGemm2DEpilogueProblem<ADataType,
                                                  BDataType,
                                                  DsDataType,
                                                  AccDataType,
                                                  EDataType,
                                                  DsLayout,
                                                  ELayout,
                                                  CDEElementWise,
                                                  TilePartitioner::MPerBlock,
                                                  TilePartitioner::NPerBlock,
                                                  kPadM,
                                                  kPadN,
                                                  M_Warp_Tile,
                                                  N_Warp_Tile,
                                                  K_Warp_Tile,
                                                  UniversalGemmProblem::TransposeC,
                                                  true>>;

        using CShuffleGemmEpilogue = ck_tile::CShuffleEpilogue<
            ck_tile::CShuffleEpilogueProblem<ADataType,
                                             BDataType,
                                             DsDataType,
                                             AccDataType,
                                             EDataType,
                                             DsLayout,
                                             ELayout,
                                             CDEElementWise,
                                             TilePartitioner::MPerBlock,
                                             TilePartitioner::NPerBlock,
                                             M_Warp,
                                             N_Warp,
                                             M_Warp_Tile,
                                             N_Warp_Tile,
                                             K_Warp_Tile,
                                             UniversalGemmProblem::TransposeC>>;

        using GemmEpilogue =
            std::conditional_t<UseCshuffleEpilog::value, CShuffleGemmEpilogue, DefaultGemmEpilogue>;

        using Kernel = KernelFor<TilePartitioner, GemmPipeline, GemmEpilogue, HostArgs>;
        launch_kernel_checked<Kernel, kBlockPerCu>(args, s);
    }

    // TDM kernel: CompTDMV1/V2/ProducerConsumer pipeline, no padding (TDM clips A/B/E), double LDS
    // buffer, spatially local partitioner without cluster, TdmMultiDEpilogue for the D fusion.
    template <typename TdmSelector = UseCshuffleEpilog>
    struct TdmKernelBuilder
    {
        static_assert(is_multi_d_tdm_v<TdmSelector>);

        static constexpr ck_tile::index_t M_Tile = TdmBlockTile::at(ck_tile::number<0>{});
        static constexpr ck_tile::index_t N_Tile = TdmBlockTile::at(ck_tile::number<1>{});
        static constexpr ck_tile::index_t K_Tile = TdmBlockTile::at(ck_tile::number<2>{});

        static constexpr ck_tile::index_t M_Warp = 2;
        static constexpr ck_tile::index_t N_Warp = 2;
        static constexpr ck_tile::index_t K_Warp = 1;

        static constexpr ck_tile::index_t M_Warp_Tile = 16;
        static constexpr ck_tile::index_t N_Warp_Tile = 16;
        static constexpr ck_tile::index_t K_Warp_Tile =
            ck_tile::get_k_warp_tile<ComputeType, M_Warp_Tile>();

        static constexpr bool DoubleSmemBuffer = true;
        static constexpr bool kPadM            = false;
        static constexpr bool kPadN            = false;
        static constexpr bool kPadK            = false;
        static constexpr bool TransposeC       = kTdmTransposeC;

        using GemmShape =
            ck_tile::TileGemmShape<ck_tile::sequence<M_Tile, N_Tile, K_Tile>,
                                   ck_tile::sequence<M_Warp, N_Warp, K_Warp>,
                                   ck_tile::sequence<M_Warp_Tile, N_Warp_Tile, K_Warp_Tile>>;
        using TilePartitioner = ck_tile::GemmSpatiallyLocalTilePartitioner<GemmShape, 8, 4>;

        using GemmUniversalTraits = ck_tile::TileGemmUniversalTraits<kPadM,
                                                                     kPadN,
                                                                     kPadK,
                                                                     DoubleSmemBuffer,
                                                                     ALayout,
                                                                     BLayout,
                                                                     ELayout,
                                                                     TransposeC>;

        using UniversalGemmProblem =
            ck_tile::UniversalGemmPipelineProblem<ADataType,
                                                  BDataType,
                                                  AccDataType,
                                                  GemmShape,
                                                  GemmUniversalTraits,
                                                  ck_tile::GemmPipelineScheduler::Intrawave>;

        static constexpr bool kRunAhead = std::is_same_v<TdmSelector, MultiDTdmRA> ||
                                          std::is_same_v<TdmSelector, MultiDTdmRAStaged>;
        static constexpr bool kStaged = std::is_same_v<TdmSelector, MultiDTdmV1Staged> ||
                                        std::is_same_v<TdmSelector, MultiDTdmRAStaged>;

        using GemmPipeline = std::conditional_t<
            kRunAhead,
            ck_tile::GemmPipelineAgBgCrCompTDMRunAhead<UniversalGemmProblem>,
            std::conditional_t<
                std::is_same_v<TdmSelector, MultiDTdmPC>,
                ck_tile::GemmPipelineAgBgCrCompTDMProducerConsumer<UniversalGemmProblem>,
                std::conditional_t<std::is_same_v<TdmSelector, MultiDTdmV2>,
                                   ck_tile::GemmPipelineAgBgCrCompTDMV2<UniversalGemmProblem>,
                                   ck_tile::GemmPipelineAgBgCrCompTDMV1<UniversalGemmProblem>>>>;

        using EpilogueProblem = ck_tile::CShuffleEpilogueProblem<ADataType,
                                                                 BDataType,
                                                                 DsDataType,
                                                                 AccDataType,
                                                                 EDataType,
                                                                 DsLayout,
                                                                 ELayout,
                                                                 CDElementWiseFn,
                                                                 TilePartitioner::MPerBlock,
                                                                 TilePartitioner::NPerBlock,
                                                                 M_Warp,
                                                                 N_Warp,
                                                                 M_Warp_Tile,
                                                                 N_Warp_Tile,
                                                                 K_Warp_Tile,
                                                                 UniversalGemmProblem::TransposeC,
                                                                 1,     /*kNumWaveGroups_*/
                                                                 false, /*FixedVectorSize_*/
                                                                 1,     /*VectorSizeC_*/
                                                                 1,     /*BlockedXDLN_PerWarp_*/
                                                                 DoubleSmemBuffer>;

        using GemmEpilogue =
            std::conditional_t<kStaged,
                               ck_tile::TdmMultiDEpilogueStagedForPipeline<EpilogueProblem,
                                                                           1,
                                                                           GemmPipeline,
                                                                           kDsRowBroadcastMask>,
                               ck_tile::TdmMultiDEpilogue<EpilogueProblem, kDsRowBroadcastMask>>;
        static_assert(ck_tile::is_tdm_epilogue_v<GemmEpilogue>);

        using Kernel = ck_tile::GemmKernelMultiD<TilePartitioner, GemmPipeline, GemmEpilogue>;
    };

    template <typename TdmSelector = UseCshuffleEpilog>
    using TdmKernel = typename TdmKernelBuilder<TdmSelector>::Kernel;

    template <typename HostArgs>
    void invoke_gemm_multi_d_tdm(const HostArgs& args, const ck_tile::stream_config& s)
    {
        using B      = TdmKernelBuilder<>;
        using Kernel = KernelFor<typename B::TilePartitioner,
                                 typename B::GemmPipeline,
                                 typename B::GemmEpilogue,
                                 HostArgs>;
        launch_kernel_checked<Kernel, 1>(args, s);
    }

    // The TDM or CompV3 multi-D kernel for HostArgs (GemmKernelMultiD or BatchedGemmKernel).
    template <typename HostArgs>
    void launch_multi_d(const HostArgs& args)
    {
        const ck_tile::stream_config s{nullptr, false};
        if constexpr(kIsTdm)
        {
            invoke_gemm_multi_d_tdm(args, s);
        }
        else
        {
#if CK_TILE_USE_WMMA
            invoke_gemm_multi_d<GemmWarpConfig_Wmma,
                                ADataType,
                                BDataType,
                                DsDataType,
                                AccDataType,
                                EDataType,
                                ALayout,
                                BLayout,
                                DsLayout,
                                ELayout,
                                CDElementWiseFn>(args, s);
#else
            invoke_gemm_multi_d<GemmWarpConfig_Mfma,
                                ADataType,
                                BDataType,
                                DsDataType,
                                AccDataType,
                                EDataType,
                                ALayout,
                                BLayout,
                                DsLayout,
                                ELayout,
                                CDElementWiseFn>(args, s);
#endif
        }
    }

    template <typename Layout>
    static auto host_tensor_descriptor(std::size_t row, std::size_t col, std::size_t stride, Layout)
    {
        using namespace ck_tile::literals;
        if constexpr(std::is_same_v<Layout, ck_tile::tensor_layout::gemm::RowMajor>)
        {
            return ck_tile::HostTensorDescriptor({row, col}, {stride, 1_uz});
        }
        else
        {
            return ck_tile::HostTensorDescriptor({row, col}, {1_uz, stride});
        }
    }

    // The packed stride for a stride of 0.
    template <typename Layout>
    static std::size_t default_stride(std::size_t row, std::size_t col, std::size_t stride, Layout)
    {
        if(stride != 0)
            return stride;
        if constexpr(std::is_same_v<Layout, ck_tile::tensor_layout::gemm::RowMajor>)
            return col;
        else
            return row;
    }

    // True if the D fusion visibly changed E: at least half of the elements of e differ from
    // the GEMM of a and b without Ds by more than atol + rtol * |plain|, and at least half are
    // non-zero.
    static bool differs_from_plain_gemm(const ck_tile::HostTensor<ADataType>& a,
                                        const ck_tile::HostTensor<BDataType>& b,
                                        const ck_tile::HostTensor<EDataType>& e,
                                        const double rtol,
                                        const double atol)
    {
        ck_tile::HostTensor<EDataType> plain(e.get_lengths(), e.get_strides());
        plain.SetZero();
        ck_tile::reference_gemm<ADataType, BDataType, AccDataType, EDataType>(a, b, plain);
        const std::size_t M     = e.get_length(0);
        const std::size_t N     = e.get_length(1);
        std::size_t num_diff    = 0;
        std::size_t num_nonzero = 0;
        for(std::size_t m = 0; m < M; ++m)
        {
            for(std::size_t n = 0; n < N; ++n)
            {
                const double dev = ck_tile::type_convert<float>(e(m, n));
                const double ref = ck_tile::type_convert<float>(plain(m, n));
                if(std::abs(dev - ref) > atol + rtol * std::abs(ref))
                {
                    ++num_diff;
                }
                if(dev != 0.0)
                {
                    ++num_nonzero;
                }
            }
        }
        std::cout << "Elements differing from the GEMM without Ds: " << num_diff
                  << ", non-zero elements: " << num_nonzero << std::endl;
        const std::size_t num_elems = M * N;
        return (num_diff >= num_elems / 2) && (num_nonzero >= num_elems / 2);
    }

    public:
    void SetUp() override
    {
        if constexpr(kIsTdm)
        {
            if(!ck_tile::is_gfx125_supported())
            {
                // Off gfx125 the host-side argument check must reject the TDM kernel.
                EXPECT_FALSE(IsTdmSupported(256, 256, 256, 1));
                GTEST_SKIP() << "TDM multi-D GEMM requires gfx1250.";
            }
        }
    }

    // Host-only check of Kernel::IsSupportedArgument for the TDM kernel (no launch). A negative
    // stride_d0 / stride_d1 passes the stride the kernel expects: 0 for a row-broadcast D, N
    // otherwise.
    bool IsTdmSupported(const int M,
                        const int N,
                        const int K,
                        const int k_batch,
                        const int stride_d0 = -1,
                        const int stride_d1 = -1)
    {
        static_assert(kIsTdm, "IsTdmSupported is only meaningful for TDM kernels");
        using Kernel                                                = TdmKernel<>;
        std::array<const void*, DsDataType::size()> ds_ptr          = {nullptr, nullptr};
        std::array<ck_tile::index_t, DsDataType::size()> strides_ds = {
            stride_d0 >= 0 ? stride_d0 : (kD0RowBroadcast ? 0 : N),
            stride_d1 >= 0 ? stride_d1 : (kD1RowBroadcast ? 0 : N)};
        ck_tile::GemmMultiDHostArgs<DsDataType::size()> args(
            nullptr, nullptr, ds_ptr, nullptr, k_batch, M, N, K, K, K, strides_ds, N);
        return Kernel::IsSupportedArgument(Kernel::MakeKernelArgs(args));
    }

    bool Run(const int M,
             const int N,
             const int K,
             const int k_batch,
             int StrideA                         = 0,
             int StrideB                         = 0,
             int StrideD0                        = 0,
             int StrideD1                        = 0,
             int StrideE                         = 0,
             MultiDFill d_fill                   = MultiDFill::Uniform,
             bool expect_differs_from_plain_gemm = false,
             bool d0_stride0                     = kD0RowBroadcast,
             bool zero_a                         = false)
    {
        using namespace ck_tile::literals;

        StrideA = default_stride(M, K, StrideA, ALayout{});
        StrideB = default_stride(K, N, StrideB, BLayout{});
        // A stride-0 D0 is one N-vector repeated over the rows (a bias); a row-broadcast D0
        // requires it.
        StrideD0 = d0_stride0 ? 0 : default_stride(M, N, StrideD0, D0Layout{});
        StrideD1 = kD1RowBroadcast ? 0 : default_stride(M, N, StrideD1, D1Layout{});
        StrideE  = default_stride(M, N, StrideE, ELayout{});

        ck_tile::HostTensor<ADataType> a_m_k_tesnor(
            host_tensor_descriptor(M, K, StrideA, ALayout{}));
        ck_tile::HostTensor<BDataType> b_k_n_tensors(
            host_tensor_descriptor(K, N, StrideB, BLayout{}));
        ck_tile::HostTensor<D0DataType> d0_m_n_tensors(
            host_tensor_descriptor(M, N, StrideD0, D0Layout{}));
        ck_tile::HostTensor<D1DataType> d1_m_n_tensors(
            host_tensor_descriptor(M, N, StrideD1, D1Layout{}));
        ck_tile::HostTensor<EDataType> e_m_n_device_result(
            host_tensor_descriptor(M, N, StrideE, ELayout{}));

        // zero_a: E is the D fusion alone, so the reference is small and so is the tolerance.
        if(zero_a)
            a_m_k_tesnor.SetZero();
        else
            ck_tile::FillUniformDistribution<ADataType>{-5.f, 5.f}(a_m_k_tesnor);
        ck_tile::FillUniformDistribution<BDataType>{-5.f, 5.f}(b_k_n_tensors);
        if(d_fill == MultiDFill::Uniform)
        {
            ck_tile::FillUniformDistribution<D0DataType>{-1.f, 1.f}(d0_m_n_tensors);
            ck_tile::FillUniformDistribution<D1DataType>{-1.f, 1.f}(d1_m_n_tensors);
        }
        else
        {
            // Distinct D0 value per (m, n) so a wrong D row/column is visible. D1 is the identity
            // of the elementwise op (1 for multiply, 0 for add), so E depends on D0 only, except
            // that a row-broadcast D1 is a small ramp in n around that identity, so a misplaced
            // D1 column is visible too.
            d0_m_n_tensors.ForEach([&](auto& self, const auto& idx) {
                const auto m  = d0_stride0 ? 0 : idx[0];
                const float v = 0.125f * static_cast<float>((m * 7 + idx[1] * 3) % 17) + 0.5f;
                self(idx)     = ck_tile::type_convert<D0DataType>(v);
            });
            constexpr float d1_identity =
                std::is_same_v<CDElementWiseFn, MultiplyMultiply> ? 1.f : 0.f;
            d1_m_n_tensors.ForEach([&](auto& self, const auto& idx) {
                const float ramp =
                    kD1RowBroadcast ? 0.0625f * static_cast<float>((idx[1] * 5) % 11) : 0.f;
                self(idx) = ck_tile::type_convert<D1DataType>(d1_identity + ramp);
            });
        }

        ck_tile::DeviceMem a_m_k_dev_buf(a_m_k_tesnor.get_element_space_size_in_bytes());
        ck_tile::DeviceMem b_k_n_dev_buf(b_k_n_tensors.get_element_space_size_in_bytes());
        ck_tile::DeviceMem d0_m_n_dev_buf(d0_m_n_tensors.get_element_space_size_in_bytes());
        ck_tile::DeviceMem d1_m_n_dev_buf(d1_m_n_tensors.get_element_space_size_in_bytes());
        ck_tile::DeviceMem e_m_n_dev_buf(e_m_n_device_result.get_element_space_size_in_bytes());

        a_m_k_dev_buf.ToDevice(a_m_k_tesnor.mData.data());
        b_k_n_dev_buf.ToDevice(b_k_n_tensors.mData.data());
        d0_m_n_dev_buf.ToDevice(d0_m_n_tensors.mData.data());
        d1_m_n_dev_buf.ToDevice(d1_m_n_tensors.mData.data());

        e_m_n_dev_buf.SetZero();
        e_m_n_device_result.SetZero();
        if constexpr(kIsTdm)
        {
            // Pre-fill every logical E element with a sentinel so a kernel that skips the E store
            // cannot pass a test whose expected output is zero. Stride gaps stay zero, matching
            // the host reference.
            e_m_n_device_result.ForEach([](auto& self, const auto& idx) {
                self(idx) = ck_tile::type_convert<EDataType>(-777.f);
            });
            e_m_n_dev_buf.ToDevice(e_m_n_device_result.data());
            e_m_n_device_result.SetZero();
        }

        std::array<const void*, DsDataType::size()> ds_ptr_buf = {d0_m_n_dev_buf.GetDeviceBuffer(),
                                                                  d1_m_n_dev_buf.GetDeviceBuffer()};
        std::array<ck_tile::index_t, DsDataType::size()> stridesDs = {StrideD0, StrideD1};

        ck_tile::GemmMultiDHostArgs<DsDataType::size()> args({a_m_k_dev_buf.GetDeviceBuffer(),
                                                              b_k_n_dev_buf.GetDeviceBuffer(),
                                                              ds_ptr_buf,
                                                              e_m_n_dev_buf.GetDeviceBuffer(),
                                                              k_batch,
                                                              M,
                                                              N,
                                                              K,
                                                              StrideA,
                                                              StrideB,
                                                              stridesDs,
                                                              StrideE});
        launch_multi_d(args);

        std::cout << "Run kernel with M =" << M << " N =" << N << " K =" << K
                  << " StrideA =" << StrideA << " StrideB =" << StrideB << " StrideE =" << StrideE
                  << " StrideD0 =" << StrideD0 << " StrideD1 =" << StrideD1 << std::endl;

        e_m_n_dev_buf.FromDevice(e_m_n_device_result.data());
        bool pass = true;

        ck_tile::HostTensor<EDataType> e_m_n_host_ref(
            host_tensor_descriptor(M, N, StrideE, ELayout{}));
        e_m_n_host_ref.SetZero();

        ck_tile::reference_gemm_multiple_d<ADataType,
                                           BDataType,
                                           DsDataType,
                                           AccDataType,
                                           EDataType,
                                           CDElementWiseFn>(
            a_m_k_tesnor, b_k_n_tensors, {d0_m_n_tensors, d1_m_n_tensors}, e_m_n_host_ref);

        const float max_accumulated_value =
            *std::max_element(e_m_n_host_ref.mData.begin(), e_m_n_host_ref.mData.end());
        const auto rtol_atol =
            calculate_rtol_atol<ADataType, BDataType, AccDataType, EDataType, DsDataType>(
                K, k_batch, max_accumulated_value);
        pass = ck_tile::check_err(e_m_n_device_result,
                                  e_m_n_host_ref,
                                  "Error: Incorrect results!",
                                  rtol_atol.at(ck_tile::number<0>{}),
                                  rtol_atol.at(ck_tile::number<1>{}));
        std::cout << "Relative error threshold: " << rtol_atol.at(ck_tile::number<0>{})
                  << " Absolute error threshold: " << rtol_atol.at(ck_tile::number<1>{})
                  << std::endl;

        if(expect_differs_from_plain_gemm)
        {
            // The smallest ramp value of D0 is 0.5; atol alone can exceed it (bf16 E).
            const double atol = std::min<double>(rtol_atol.at(ck_tile::number<1>{}), 0.25);

            pass = differs_from_plain_gemm(
                       a_m_k_tesnor, b_k_n_tensors, e_m_n_device_result, 0.0, atol) &&
                   pass;
        }

        return pass;
    }

    template <typename T, typename Layout>
    static std::vector<ck_tile::HostTensor<T>>
    make_batches(int count, std::size_t row, std::size_t col, std::size_t stride, Layout layout)
    {
        std::vector<ck_tile::HostTensor<T>> v;
        for(int i = 0; i < count; ++i)
            v.emplace_back(host_tensor_descriptor(row, col, stride, layout));
        return v;
    }

    // Stores the tensors in one device buffer, each followed by pad unused (zero) elements; the
    // batch stride is the element space of one tensor plus pad.
    template <typename T>
    static std::unique_ptr<ck_tile::DeviceMem>
    upload_batches(const std::vector<ck_tile::HostTensor<T>>& tensors, std::size_t pad = 0)
    {
        std::vector<T> staging;
        for(const auto& t : tensors)
        {
            staging.insert(staging.end(), t.mData.begin(), t.mData.end());
            staging.resize(staging.size() + pad);
        }
        auto buf = std::make_unique<ck_tile::DeviceMem>(staging.size() * sizeof(T));
        buf->ToDevice(staging.data());
        return buf;
    }

    // batch_count GEMMs through BatchedGemmKernel, each with its own A, B, D1 and E stored back to
    // back, and D0 per batch or shared (d0_batch). Each batch is checked against its own
    // reference, so a wrong batch offset of any tensor fails. A per-batch D0 is followed by
    // d0_batch_pad unused elements, so its batch stride is not E's; a negative pad only lowers
    // the batch stride passed to the kernel. Throws if the kernel rejects the arguments.
    bool RunBatched(const int M,
                    const int N,
                    const int K,
                    const int batch_count,
                    const D0Batch d0_batch,
                    const int k_batch                   = 1,
                    const ck_tile::index_t d0_batch_pad = 0)
    {
        const bool d0_vector       = d0_batch != D0Batch::Full;
        const std::size_t StrideA  = default_stride(M, K, 0, ALayout{});
        const std::size_t StrideB  = default_stride(K, N, 0, BLayout{});
        const std::size_t StrideD0 = d0_vector ? 0 : default_stride(M, N, 0, D0Layout{});
        const std::size_t StrideD1 = kD1RowBroadcast ? 0 : default_stride(M, N, 0, D1Layout{});
        const std::size_t StrideE  = default_stride(M, N, 0, ELayout{});

        const int num_d0 = d0_batch == D0Batch::SharedBias ? 1 : batch_count;
        auto a           = make_batches<ADataType>(batch_count, M, K, StrideA, ALayout{});
        auto b           = make_batches<BDataType>(batch_count, K, N, StrideB, BLayout{});
        auto d0          = make_batches<D0DataType>(num_d0, M, N, StrideD0, D0Layout{});
        auto d1          = make_batches<D1DataType>(batch_count, M, N, StrideD1, D1Layout{});
        // The tolerance on a bf16 E is a few ULPs of max |E|, up to about 16 here, so added Ds
        // come from [16, 48]: a dropped D (D0 + D1 >= 32) or another batch's D then fails the
        // check. Multiplied Ds stay in [-1, 1] so E keeps its range.
        constexpr bool kMultiplyDs = std::is_same_v<CDElementWiseFn, MultiplyMultiply>;
        const float d_lo           = kMultiplyDs ? -1.f : 16.f;
        const float d_hi           = kMultiplyDs ? 1.f : 48.f;
        uint32_t seed              = 11939u;
        for(int i = 0; i < batch_count; ++i)
        {
            ck_tile::FillUniformDistribution<ADataType>{-5.f, 5.f, seed++}(a[i]);
            ck_tile::FillUniformDistribution<BDataType>{-5.f, 5.f, seed++}(b[i]);
            ck_tile::FillUniformDistribution<D1DataType>{d_lo, d_hi, seed++}(d1[i]);
        }
        for(auto& t : d0)
            ck_tile::FillUniformDistribution<D0DataType>{d_lo, d_hi, seed++}(t);

        const auto batch_stride = [](const auto& tensors) {
            return static_cast<ck_tile::index_t>(tensors[0].get_element_space_size());
        };
        const ck_tile::index_t BatchStrideD0 =
            d0_batch == D0Batch::SharedBias ? 0 : batch_stride(d0) + d0_batch_pad;
        const ck_tile::index_t BatchStrideE = static_cast<ck_tile::index_t>(
            host_tensor_descriptor(M, N, StrideE, ELayout{}).get_element_space_size());

        auto a_buf  = upload_batches(a);
        auto b_buf  = upload_batches(b);
        auto d0_buf = upload_batches(d0, std::max<ck_tile::index_t>(d0_batch_pad, 0));
        auto d1_buf = upload_batches(d1);
        ck_tile::DeviceMem e_buf(static_cast<std::size_t>(BatchStrideE) * batch_count *
                                 sizeof(EDataType));
        e_buf.SetZero();

        ck_tile::BatchedGemmMultiDHostArgs<DsDataType::size()> args(
            a_buf->GetDeviceBuffer(),
            b_buf->GetDeviceBuffer(),
            {d0_buf->GetDeviceBuffer(), d1_buf->GetDeviceBuffer()},
            e_buf.GetDeviceBuffer(),
            k_batch,
            M,
            N,
            K,
            StrideA,
            StrideB,
            {static_cast<ck_tile::index_t>(StrideD0), static_cast<ck_tile::index_t>(StrideD1)},
            StrideE,
            batch_stride(a),
            batch_stride(b),
            {BatchStrideD0, batch_stride(d1)},
            BatchStrideE,
            batch_count);
        launch_multi_d(args);

        std::vector<EDataType> e_all(static_cast<std::size_t>(BatchStrideE) * batch_count);
        e_buf.FromDevice(e_all.data());

        bool pass = true;
        for(int i = 0; i < batch_count; ++i)
        {
            ck_tile::HostTensor<EDataType> e_dev(host_tensor_descriptor(M, N, StrideE, ELayout{}));
            std::copy_n(e_all.begin() + static_cast<std::size_t>(i) * BatchStrideE,
                        e_dev.mData.size(),
                        e_dev.mData.begin());
            ck_tile::HostTensor<EDataType> e_ref(host_tensor_descriptor(M, N, StrideE, ELayout{}));
            e_ref.SetZero();
            ck_tile::reference_gemm_multiple_d<ADataType,
                                               BDataType,
                                               DsDataType,
                                               AccDataType,
                                               EDataType,
                                               CDElementWiseFn>(
                a[i], b[i], {d0[i % num_d0], d1[i]}, e_ref);

            const float max_accumulated_value = std::accumulate(
                e_ref.mData.begin(), e_ref.mData.end(), 0.0f, [](float acc, auto v) {
                    return std::max(acc, std::abs(ck_tile::type_convert<float>(v)));
                });
            const auto rtol_atol =
                calculate_rtol_atol<ADataType, BDataType, AccDataType, EDataType, DsDataType>(
                    K, k_batch, max_accumulated_value);
            // CShuffleEpilogue rounds the accumulator to EDataType before it adds the Ds and
            // rounds again after, one E rounding more than the reference (the TDM epilogue adds
            // the Ds in fp32). With a bf16 E this is a 2-ULP difference on gfx12.
            const double epilogue_rtol =
                kIsTdm ? 0.0 : ck_tile::get_relative_threshold<EDataType, EDataType, EDataType>();
            const double epilogue_atol =
                kIsTdm ? 0.0
                       : ck_tile::get_absolute_threshold<EDataType, EDataType, EDataType>(
                             max_accumulated_value);
            const double rtol = rtol_atol.at(ck_tile::number<0>{}) + epilogue_rtol;
            const double atol = rtol_atol.at(ck_tile::number<1>{}) + epilogue_atol;

            pass = ck_tile::check_err(e_dev,
                                      e_ref,
                                      "Error: Incorrect results in batch " + std::to_string(i),
                                      rtol,
                                      atol) &&
                   pass;
            // check_err can only see a dropped D if the Ds move E by more than the tolerance.
            pass = differs_from_plain_gemm(a[i], b[i], e_dev, rtol, atol) && pass;
        }
        return pass;
    }
};
