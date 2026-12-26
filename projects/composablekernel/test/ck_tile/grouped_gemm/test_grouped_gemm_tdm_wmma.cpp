// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// Grouped GEMM with the gfx1250 TDM block pipelines and TDM or CShuffle stores.
// Non-persistent kernel only, k_batch == 1 only.

#include <tuple>

#include "gtest/gtest.h"

#include "ck_tile/host.hpp"
#include "test_grouped_gemm_util.hpp"

using F8    = ck_tile::fp8_t;
using F16   = ck_tile::half_t;
using BF16  = ck_tile::bf16_t;
using F32   = float;
using Row   = ck_tile::tensor_layout::gemm::RowMajor;
using Col   = ck_tile::tensor_layout::gemm::ColumnMajor;
using False = ck_tile::bool_constant<false>;
using TDMV1 = GroupedGemmPipelineTypeConstant<GroupedGemmPipelineType::CompTDMV1>;
using TDMV2 = GroupedGemmPipelineTypeConstant<GroupedGemmPipelineType::CompTDMV2>;
using TDMPC = GroupedGemmPipelineTypeConstant<GroupedGemmPipelineType::CompTDMPC>;
using TDMRA = GroupedGemmPipelineTypeConstant<GroupedGemmPipelineType::CompTDMRA>;
using TDMV3 = GroupedGemmPipelineTypeConstant<GroupedGemmPipelineType::CompTDMV3>;

// clang-format off
using KernelTypes = ::testing::Types<
    //         ALayout, BLayout, CLayout, ADataType, BDataType, AccDataType, CDataType, Persistent, Pipeline
    std::tuple<    Row,     Col,     Row,       F16,       F16,         F32,       F16,      False,    TDMV1>,
    std::tuple<    Col,     Col,     Row,       F16,       F16,         F32,       F16,      False,    TDMV1>,
    std::tuple<    Row,     Row,     Row,       F16,       F16,         F32,       F16,      False,    TDMV1>,
    std::tuple<    Col,     Row,     Row,       F16,       F16,         F32,       F16,      False,    TDMV1>,
    std::tuple<    Row,     Col,     Row,       F16,       F16,         F32,       F16,      False,    TDMV2>,
    std::tuple<    Col,     Col,     Row,       F16,       F16,         F32,       F16,      False,    TDMV2>,
    std::tuple<    Row,     Row,     Row,       F16,       F16,         F32,       F16,      False,    TDMV2>,
    std::tuple<    Col,     Row,     Row,       F16,       F16,         F32,       F16,      False,    TDMV2>,
    std::tuple<    Row,     Row,     Row,        F8,        F8,         F32,       F16,      False,    TDMV1>,
    std::tuple<    Col,     Row,     Row,        F8,        F8,         F32,       F16,      False,    TDMV1>,
    std::tuple<    Row,     Col,     Row,       F16,       F16,         F32,       F16,      False,    TDMPC>,
    std::tuple<    Col,     Col,     Row,       F16,       F16,         F32,       F16,      False,    TDMPC>,
    std::tuple<    Row,     Row,     Row,       F16,       F16,         F32,       F16,      False,    TDMPC>,
    std::tuple<    Col,     Row,     Row,       F16,       F16,         F32,       F16,      False,    TDMPC>,
    std::tuple<    Row,     Col,     Row,      BF16,      BF16,         F32,      BF16,      False,    TDMV1>,
    std::tuple<    Row,     Col,     Row,      BF16,      BF16,         F32,      BF16,      False,    TDMV2>,
    std::tuple<    Row,     Col,     Row,        F8,        F8,         F32,       F16,      False,    TDMV2>,
    std::tuple<    Row,     Col,     Row,      BF16,      BF16,         F32,      BF16,      False,    TDMPC>,
    std::tuple<    Row,     Col,     Row,        F8,        F8,         F32,       F16,      False,    TDMPC>,
    std::tuple<    Row,     Col,     Row,      BF16,      BF16,         F32,      BF16,      False,    TDMRA>,
    std::tuple<    Row,     Col,     Row,        F8,        F8,         F32,       F16,      False,    TDMRA>,
    std::tuple<    Row,     Col,     Row,      BF16,      BF16,         F32,      BF16,      False,    TDMV3>,
    std::tuple<    Row,     Col,     Row,      BF16,      BF16,         F32,      BF16,      False,    TDMPC, std::true_type>,
    std::tuple<    Row,     Col,     Row,        F8,        F8,         F32,       F16,      False,    TDMRA, std::true_type>
    >;
// clang-format on

template <typename Tuple>
class TestCkTileGroupedGemmTdmWmma : public TestCkTileGroupedGemm<Tuple>
{
    using Base  = TestCkTileGroupedGemm<Tuple>;
    using Param = typename Base::ActiveKernelParam;

#if defined(CK_USE_GFX1250)
    // Same filter the universal TDM GEMM tests apply through check_data_type: the dtype and
    // warp tile combination must have a gfx1250 WMMA instruction.
    static_assert(ck_tile::has_wmma_traits_v<ck_tile::gfx125_t,
                                             typename Base::ADataType,
                                             typename Base::BDataType,
                                             typename Base::AccDataType,
                                             Param::M_Warp_Tile,
                                             Param::N_Warp_Tile,
                                             Param::K_Warp_Tile>,
                  "Unsupported gfx1250 WMMA dtype / warp tile combination");
#endif

    public:
    // No asicRevision == 0 skip, unlike test_gemm_pipeline_util.hpp: that skip exists because
    // the universal TDM tests use cluster launch (multicast), which revision 0 lacks. The
    // grouped TDM kernel static_asserts that cluster launch is off, so the reason does not
    // apply. Add a skip here only if a revision 0 run actually fails.
    // Device run: skip when no gfx125 device is present (host-only cases do not call this).
    void RunOnDevice(const std::vector<int>& Ms,
                     const std::vector<int>& Ns,
                     const std::vector<int>& Ks,
                     const int group_count)
    {
        if(!ck_tile::is_gfx125_supported())
        {
            GTEST_SKIP() << "TDM grouped GEMM requires a gfx125 device.";
        }
        std::vector<int> stride_As(group_count, 0);
        std::vector<int> stride_Bs(group_count, 0);
        std::vector<int> stride_Cs(group_count, 0);
        this->Run(Ms, Ns, Ks, stride_As, stride_Bs, stride_Cs, /*kbatch=*/1, group_count);
    }
};

TYPED_TEST_SUITE(TestCkTileGroupedGemmTdmWmma, KernelTypes);

#define TEST_CKTILE_GGEMM_TDM_SUITE_NAME TestCkTileGroupedGemmTdmWmma

#include "test_grouped_gemm_tdm_ut_cases.inc"

#undef TEST_CKTILE_GGEMM_TDM_SUITE_NAME

// The fixup plan is constructed on the CPU. Pin the workgroup budget so this
// covers a CTA contributing to two split tiles even without an attached GPU.
TEST(TestGroupedStreamK, PartialTileOwnership)
{
    using Shape = ck_tile::TileGemmShape<ck_tile::sequence<64, 64, 32>,
                                         ck_tile::sequence<2, 2, 1>,
                                         ck_tile::sequence<16, 16, 32>>;
    using Traits =
        ck_tile::TileGemmUniversalTraits<false, false, false, true, Row, Col, Row, false>;
    using Problem =
        ck_tile::UniversalGemmPipelineProblem<BF16,
                                              BF16,
                                              F32,
                                              Shape,
                                              Traits,
                                              ck_tile::GemmPipelineScheduler::Intrawave>;
    using Pipeline = ck_tile::GemmPipelineAgBgCrCompTDMRunAhead<Problem>;
    using Epilogue =
        ck_tile::TdmEpilogue<ck_tile::CShuffleEpilogueProblem<BF16,
                                                              BF16,
                                                              ck_tile::tuple<>,
                                                              F32,
                                                              BF16,
                                                              ck_tile::tuple<>,
                                                              Row,
                                                              ck_tile::element_wise::PassThrough,
                                                              64,
                                                              64,
                                                              2,
                                                              2,
                                                              16,
                                                              16,
                                                              32,
                                                              false>>;
    using Partitioner =
        ck_tile::StreamKTilePartitioner<Shape, ck_tile::StreamKReductionStrategy::Linear, false>;
    using Kernel = ck_tile::GroupedStreamKKernel<Partitioner, Pipeline, Epilogue>;

    std::vector<Kernel::SplitTile> splits;
    const auto emit = [&](Kernel::SplitTile tile) { splits.push_back(tile); };
    Kernel::ForEachSplitTile(Partitioner{64, 256, 160, 4}, 0, emit); // all DP
    Kernel::ForEachSplitTile(Partitioner{64, 64, 32, 4}, 1, emit);   // too little work
    EXPECT_TRUE(splits.empty());

    // K-iteration boundaries 4, 8, 12 fall inside tiles 0, 1, 2, respectively.
    Kernel::ForEachSplitTile(Partitioner{64, 192, 160, 4}, 2, emit);
    Kernel::ForEachSplitTile(Partitioner{64, 64, 288, 4}, 3, emit);
    ASSERT_EQ(splits.size(), 4u);
    for(int i = 0; i < 3; ++i)
    {
        EXPECT_EQ(splits[i].group, 2);
        EXPECT_EQ(splits[i].tile, i);
        EXPECT_EQ(splits[i].first, i);
        EXPECT_EQ(splits[i].last, i + 1);
    }
    EXPECT_EQ(splits.back().group, 3);
    EXPECT_EQ(splits.back().tile, 0);
    EXPECT_EQ(splits.back().first, 0);
    EXPECT_EQ(splits.back().last, 3);
}
