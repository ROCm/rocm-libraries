// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <set>
#include <string>
#include <type_traits>
#include <vector>

#include <gtest/gtest.h>

#include <hip/hip_runtime_api.h>

#include <hipdnn_data_sdk/types/Bfloat16.hpp>
#include <hipdnn_data_sdk/types/Half.hpp>
#include <hipdnn_plugin_sdk/PluginApiDataTypes.h>
#include <hipdnn_plugin_sdk/PluginException.hpp>
#include <hipdnn_plugin_sdk/ingestor/Descriptors.hpp>
#include <hipdnn_plugin_sdk/ingestor/KernelDefinition.hpp>
#include <hipdnn_plugin_sdk/ingestor/MatchContext.hpp>

#include "engines/kernel_ingestor_engine/IngestorPacks.hpp"
#include "engines/kernel_ingestor_engine/packs/IngestorPackTestSupport.hpp"
#include "engines/kernel_ingestor_engine/packs/RockeLayernormBwdTestGraphs.hpp"
#include "engines/kernel_ingestor_engine/packs/RockeLayernormDeviceTestSupport.hpp"

/**
 * @file TestRockeLayernormBwdEngine.cpp
 * @brief hipkernel:RockeLayernormBwd across its native seams: the shared graph_match, each
 *        slot's kernel_match, and each slot's dispatch (workspace and the matcher-vs-dispatch
 *        contract), plus real launches of both slots against this engine's own catalog kernels
 *        when they are staged for the current device.
 *
 * The census over what the pack SHIPS (slots, kernel counts, launch sets, knobs) lives next
 * door in TestRockeLayernormBwdPacks.cpp.
 */
namespace hip_kernel_provider::kernel_ingestor_engine
{
namespace
{

using namespace hipdnn_plugin_sdk::ingestor;
using namespace hip_kernel_provider::kernel_ingestor_engine::testing;

namespace data_objects = hipdnn_flatbuffers_sdk::data_objects;

using data_objects::DataType;

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

bool matches(const MatchContext& context)
{
    return matchesGraph(ROCKE_LAYERNORM_BWD_DX, context).has_value();
}

BoundTokens bindingsFor(const MatchContext& context)
{
    auto bound = matchesGraph(ROCKE_LAYERNORM_BWD_DX, context);
    if(!bound.has_value())
    {
        throw std::logic_error("test graph does not match the engine it is dispatched against");
    }
    return std::move(*bound);
}

/// Builds the default backward graph with @p extras and checks the verdict.
bool matchesBwd(DataType dataType,
                const std::vector<int64_t>& xDims,
                int64_t normalizedDimCount,
                const LayernormBwdGraphExtras& extras = {})
{
    const GraphFixture fixture(
        buildRockeLayernormBwdGraph(dataType, xDims, normalizedDimCount, extras));
    return matches(fixture.context());
}

/// A dx-slot kernel carrying exactly the metadata that slot's KMD declares
/// (rocke_layernorm_bwd/dx.kmd.json): dtype, stats_f32, block_threads, vec, fast_reduce.
KernelDefinition dxKernel(const std::string& dtype,
                          int64_t statsF32 = 1,
                          int64_t blockThreads = 256,
                          int64_t vec = 4,
                          int64_t fastReduce = 0)
{
    KernelDefinition kernel;
    kernel.name = "rocke_layernorm2d_bwd_dx_" + dtype + "_b" + std::to_string(blockThreads);
    kernel.metadata = {{std::string(ROCKE_LN_DTYPE_FIELD), dtype},
                       {std::string(ROCKE_LN_STATS_F32_FIELD), statsF32},
                       {std::string(ROCKE_LN_BLOCK_THREADS_FIELD), blockThreads},
                       {std::string(ROCKE_LN_VEC_FIELD), vec},
                       {std::string(ROCKE_LN_FAST_REDUCE_FIELD), fastReduce}};
    return kernel;
}

/// A dwdb-slot kernel (rocke_layernorm_bwd/dwdb.kmd.json): dtype, stats_f32, block_threads, vec,
/// unroll.
KernelDefinition dwdbKernel(const std::string& dtype,
                            int64_t statsF32 = 1,
                            int64_t blockThreads = 256,
                            int64_t vec = 4,
                            int64_t unroll = 4)
{
    KernelDefinition kernel;
    kernel.name = "rocke_layernorm2d_bwd_dwdb_" + dtype + "_b" + std::to_string(blockThreads);
    kernel.metadata = {{std::string(ROCKE_LN_DTYPE_FIELD), dtype},
                       {std::string(ROCKE_LN_STATS_F32_FIELD), statsF32},
                       {std::string(ROCKE_LN_BLOCK_THREADS_FIELD), blockThreads},
                       {std::string(ROCKE_LN_VEC_FIELD), vec},
                       {std::string(ROCKE_LN_UNROLL_FIELD), unroll}};
    return kernel;
}

/// The device a workspace test runs "on": a gfx950 with 304 compute units.
DeviceProperties deviceWith304Cus()
{
    auto properties = gfx950Properties();
    properties.multiProcessorCount = 304;
    return properties;
}

// ---------------------------------------------------------------------------
// graph_match: what this engine accepts
// ---------------------------------------------------------------------------

TEST(TestRockeLayernormBwdGraphMatch, AcceptsDefaultBf16Graph)
{
    const GraphFixture fixture(buildRockeLayernormBwdGraph());
    EXPECT_TRUE(matches(fixture.context()));
}

TEST(TestRockeLayernormBwdGraphMatch, AcceptsF16Graph)
{
    EXPECT_TRUE(matchesBwd(DataType::HALF, {8, 4096}, 1));
}

TEST(TestRockeLayernormBwdGraphMatch, AcceptsAnUnsetComputeType)
{
    LayernormBwdGraphExtras extras;
    extras.computeDataType = DataType::UNSET;
    EXPECT_TRUE(matchesBwd(DataType::BFLOAT16, {8, 4096}, 1, extras));
}

TEST(TestRockeLayernormBwdGraphMatch, RejectsANonFloatComputeType)
{
    LayernormBwdGraphExtras extras;
    extras.computeDataType = DataType::HALF;
    EXPECT_FALSE(matchesBwd(DataType::BFLOAT16, {8, 4096}, 1, extras));
}

TEST(TestRockeLayernormBwdGraphMatch, IgnoresTheEpsilonTensor)
{
    // The saved inverse variance already folds epsilon in.
    LayernormBwdGraphExtras extras;
    extras.withEpsilon = true;
    EXPECT_TRUE(matchesBwd(DataType::BFLOAT16, {8, 4096}, 1, extras));
}

TEST(TestRockeLayernormBwdGraphMatch, RejectsABackwardThatRecomputesTheStatistics)
{
    LayernormBwdGraphExtras none;
    none.withMean = false;
    none.withInvVariance = false;
    EXPECT_FALSE(matchesBwd(DataType::BFLOAT16, {8, 4096}, 1, none));

    LayernormBwdGraphExtras onlyMean;
    onlyMean.withInvVariance = false;
    EXPECT_FALSE(matchesBwd(DataType::BFLOAT16, {8, 4096}, 1, onlyMean));

    LayernormBwdGraphExtras onlyInvVariance;
    onlyInvVariance.withMean = false;
    EXPECT_FALSE(matchesBwd(DataType::BFLOAT16, {8, 4096}, 1, onlyInvVariance));
}

TEST(TestRockeLayernormBwdGraphMatch, AcceptsStatisticsInTheActivationDtype)
{
    LayernormBwdGraphExtras extras;
    extras.statsDataType = DataType::BFLOAT16;
    EXPECT_TRUE(matchesBwd(DataType::BFLOAT16, {8, 4096}, 1, extras));
    extras.statsDataType = DataType::HALF;
    EXPECT_TRUE(matchesBwd(DataType::HALF, {8, 4096}, 1, extras));
}

TEST(TestRockeLayernormBwdGraphMatch, RejectsStatisticsInAnotherHalfDtype)
{
    LayernormBwdGraphExtras extras;
    extras.statsDataType = DataType::HALF;
    EXPECT_FALSE(matchesBwd(DataType::BFLOAT16, {8, 4096}, 1, extras));
}

TEST(TestRockeLayernormBwdGraphMatch, RejectsMeanAndInvVarianceInDifferentDtypes)
{
    LayernormBwdGraphExtras extras;
    extras.invVarianceDataType = DataType::BFLOAT16; // mean stays f32.
    EXPECT_FALSE(matchesBwd(DataType::BFLOAT16, {8, 4096}, 1, extras));
}

TEST(TestRockeLayernormBwdGraphMatch, RejectsStatisticsThatAreNotOnePerRow)
{
    LayernormBwdGraphExtras perElement;
    perElement.meanDims = std::vector<int64_t>{8, 4096};
    EXPECT_FALSE(matchesBwd(DataType::BFLOAT16, {8, 4096}, 1, perElement));

    LayernormBwdGraphExtras wrongRows;
    wrongRows.invVarianceDims = std::vector<int64_t>{4, 1};
    EXPECT_FALSE(matchesBwd(DataType::BFLOAT16, {8, 4096}, 1, wrongRows));

    LayernormBwdGraphExtras anotherRank;
    anotherRank.meanDims = std::vector<int64_t>{8};
    EXPECT_FALSE(matchesBwd(DataType::BFLOAT16, {8, 4096}, 1, anotherRank));
}

TEST(TestRockeLayernormBwdGraphMatch, RejectsAStridedMean)
{
    LayernormBwdGraphExtras extras;
    extras.meanDims = std::vector<int64_t>{8, 1};
    extras.meanStrides = std::vector<int64_t>{2, 1};
    EXPECT_FALSE(matchesBwd(DataType::BFLOAT16, {8, 4096}, 1, extras));
}

TEST(TestRockeLayernormBwdGraphMatch, RejectsAVirtualStatistic)
{
    LayernormBwdGraphExtras extras;
    extras.virtualMean = true;
    EXPECT_FALSE(matchesBwd(DataType::BFLOAT16, {8, 4096}, 1, extras));
}

TEST(TestRockeLayernormBwdGraphMatch, RejectsUnsupportedFp32Dtype)
{
    EXPECT_FALSE(matchesBwd(DataType::FLOAT, {8, 4096}, 1));
}

TEST(TestRockeLayernormBwdGraphMatch, RejectsOperandDtypesMismatchedWithX)
{
    for(const auto which : {0, 1, 2, 3, 4})
    {
        LayernormBwdGraphExtras extras;
        switch(which)
        {
        case 0:
            extras.dyDataType = DataType::HALF;
            break;
        case 1:
            extras.dxDataType = DataType::HALF;
            break;
        case 2:
            extras.scaleDataType = DataType::FLOAT;
            break;
        case 3:
            extras.dscaleDataType = DataType::FLOAT;
            break;
        default:
            extras.dbiasDataType = DataType::FLOAT;
            break;
        }
        EXPECT_FALSE(matchesBwd(DataType::BFLOAT16, {8, 4096}, 1, extras)) << "case " << which;
    }
}

TEST(TestRockeLayernormBwdGraphMatch, RejectsAffineShapesMismatchedWithTheNormalizedAxes)
{
    LayernormBwdGraphExtras scale;
    scale.scaleDims = std::vector<int64_t>{2048}; // x's normalized axis is 4096 wide.
    EXPECT_FALSE(matchesBwd(DataType::BFLOAT16, {8, 4096}, 1, scale));

    LayernormBwdGraphExtras dscale;
    dscale.dscaleDims = std::vector<int64_t>{2048};
    EXPECT_FALSE(matchesBwd(DataType::BFLOAT16, {8, 4096}, 1, dscale));

    LayernormBwdGraphExtras dbias;
    dbias.dbiasDims = std::vector<int64_t>{2048};
    EXPECT_FALSE(matchesBwd(DataType::BFLOAT16, {8, 4096}, 1, dbias));
}

TEST(TestRockeLayernormBwdGraphMatch, RejectsGradientsOfAnotherShapeThanX)
{
    LayernormBwdGraphExtras extras;
    extras.dxDims = std::vector<int64_t>{8, 2048};
    EXPECT_FALSE(matchesBwd(DataType::BFLOAT16, {8, 4096}, 1, extras));
}

TEST(TestRockeLayernormBwdGraphMatch, RejectsNonPackedLayouts)
{
    LayernormBwdGraphExtras x;
    x.xStrides = std::vector<int64_t>{8192, 1};
    EXPECT_FALSE(matchesBwd(DataType::BFLOAT16, {8, 4096}, 1, x));

    LayernormBwdGraphExtras dy;
    dy.dyStrides = std::vector<int64_t>{8192, 1};
    EXPECT_FALSE(matchesBwd(DataType::BFLOAT16, {8, 4096}, 1, dy));

    LayernormBwdGraphExtras dx;
    dx.dxStrides = std::vector<int64_t>{8192, 1};
    EXPECT_FALSE(matchesBwd(DataType::BFLOAT16, {8, 4096}, 1, dx));
}

TEST(TestRockeLayernormBwdGraphMatch, RejectsVirtualDy)
{
    LayernormBwdGraphExtras extras;
    extras.virtualDy = true;
    EXPECT_FALSE(matchesBwd(DataType::BFLOAT16, {8, 4096}, 1, extras));
}

TEST(TestRockeLayernormBwdGraphMatch, RejectsOperandsWithoutDeclaredVectorAlignment)
{
    LayernormBwdGraphExtras extras;
    extras.alignment = 2;
    EXPECT_FALSE(matchesBwd(DataType::BFLOAT16, {8, 4096}, 1, extras));
}

TEST(TestRockeLayernormBwdGraphMatch, RejectsGraphsWithMoreThanOneNode)
{
    LayernormBwdGraphExtras extras;
    extras.secondNode = true;
    EXPECT_FALSE(matchesBwd(DataType::BFLOAT16, {8, 4096}, 1, extras));
}

TEST(TestRockeLayernormBwdGraphMatch, RejectsOverrideShapeEnabledGraphs)
{
    LayernormBwdGraphExtras extras;
    extras.overrideShapeEnabled = true;
    EXPECT_FALSE(matchesBwd(DataType::BFLOAT16, {8, 4096}, 1, extras));
}

TEST(TestRockeLayernormBwdGraphMatch, AcceptsMultiAxisNormalizationOverARank3Input)
{
    // x: [batch, D0, D1]; the last two axes are normalized together, so the statistics are
    // {batch, 1, 1}.
    EXPECT_TRUE(matchesBwd(DataType::BFLOAT16, {4, 16, 32}, 2));
}

TEST(TestRockeLayernormBwdGraphMatch, BindsRowsColumnsAndEveryOperand)
{
    const GraphFixture fixture(buildRockeLayernormBwdGraph(DataType::BFLOAT16, {8, 4096}));
    const auto bound = bindingsFor(fixture.context());
    EXPECT_EQ(tryGetBoundInt(bound, ROCKE_LN_BWD_ROWS_TOKEN), 8);
    EXPECT_EQ(tryGetBoundInt(bound, ROCKE_LN_BWD_COLUMNS_TOKEN), 4096);
    EXPECT_EQ(tryGetBoundInt(bound, ROCKE_LAYERNORM_BWD_DX.inputAToken), ROCKE_LN_BWD_DY_UID);
    EXPECT_EQ(tryGetBoundInt(bound, ROCKE_LAYERNORM_BWD_DX.inputBToken), ROCKE_LN_BWD_X_UID);
    EXPECT_EQ(tryGetBoundInt(bound, ROCKE_LAYERNORM_BWD_DX.outputToken), ROCKE_LN_BWD_DX_UID);
    EXPECT_EQ(tryGetBoundInt(bound, ROCKE_LN_BWD_SCALE_TOKEN), ROCKE_LN_BWD_SCALE_UID);
    EXPECT_EQ(tryGetBoundInt(bound, ROCKE_LN_BWD_MEAN_TOKEN), ROCKE_LN_BWD_MEAN_UID);
    EXPECT_EQ(tryGetBoundInt(bound, ROCKE_LN_BWD_INV_VARIANCE_TOKEN),
              ROCKE_LN_BWD_INV_VARIANCE_UID);
    EXPECT_EQ(tryGetBoundInt(bound, ROCKE_LN_BWD_DSCALE_TOKEN), ROCKE_LN_BWD_DSCALE_UID);
    EXPECT_EQ(tryGetBoundInt(bound, ROCKE_LN_BWD_DBIAS_TOKEN), ROCKE_LN_BWD_DBIAS_UID);
}

// ---------------------------------------------------------------------------
// kernel_match: which catalog kernels serve a matched graph, per slot
// ---------------------------------------------------------------------------

TEST(TestRockeLayernormBwdKernelMatch, DxMatchesAKernelOfTheSameDtypeAndStatisticsDtype)
{
    const GraphFixture fixture(buildRockeLayernormBwdGraph(DataType::BFLOAT16));
    const auto bound = bindingsFor(fixture.context());
    EXPECT_TRUE(matchesKernel(ROCKE_LAYERNORM_BWD_DX, fixture.context(), dxKernel("bf16"), bound));
    EXPECT_FALSE(matchesKernel(ROCKE_LAYERNORM_BWD_DX, fixture.context(), dxKernel("f16"), bound));
    EXPECT_FALSE(matchesKernel(
        ROCKE_LAYERNORM_BWD_DX, fixture.context(), dxKernel("bf16", /*statsF32=*/0), bound));
}

TEST(TestRockeLayernormBwdKernelMatch, DwdbMatchesAKernelOfTheSameDtypeAndStatisticsDtype)
{
    const GraphFixture fixture(buildRockeLayernormBwdGraph(DataType::BFLOAT16));
    const auto bound = bindingsFor(fixture.context());
    EXPECT_TRUE(
        matchesKernel(ROCKE_LAYERNORM_BWD_DWDB, fixture.context(), dwdbKernel("bf16"), bound));
    EXPECT_FALSE(
        matchesKernel(ROCKE_LAYERNORM_BWD_DWDB, fixture.context(), dwdbKernel("f16"), bound));
    EXPECT_FALSE(matchesKernel(
        ROCKE_LAYERNORM_BWD_DWDB, fixture.context(), dwdbKernel("bf16", /*statsF32=*/0), bound));
}

TEST(TestRockeLayernormBwdKernelMatch, StatisticsInTheActivationDtypeTakeTheStatsF32ZeroKernels)
{
    LayernormBwdGraphExtras extras;
    extras.statsDataType = DataType::HALF;
    const GraphFixture fixture(buildRockeLayernormBwdGraph(DataType::HALF, {8, 4096}, 1, extras));
    const auto bound = bindingsFor(fixture.context());
    EXPECT_TRUE(matchesKernel(
        ROCKE_LAYERNORM_BWD_DX, fixture.context(), dxKernel("f16", /*statsF32=*/0), bound));
    EXPECT_FALSE(matchesKernel(
        ROCKE_LAYERNORM_BWD_DX, fixture.context(), dxKernel("f16", /*statsF32=*/1), bound));
    EXPECT_TRUE(matchesKernel(
        ROCKE_LAYERNORM_BWD_DWDB, fixture.context(), dwdbKernel("f16", /*statsF32=*/0), bound));
    EXPECT_FALSE(matchesKernel(
        ROCKE_LAYERNORM_BWD_DWDB, fixture.context(), dwdbKernel("f16", /*statsF32=*/1), bound));
}

TEST(TestRockeLayernormBwdKernelMatch, DxServesAnyRowWidth)
{
    // The dx kernel has a masked tail, so a width no vec divides is still served.
    const GraphFixture fixture(buildRockeLayernormBwdGraph(DataType::BFLOAT16, {8, 1001}));
    const auto bound = bindingsFor(fixture.context());
    EXPECT_TRUE(matchesKernel(
        ROCKE_LAYERNORM_BWD_DX, fixture.context(), dxKernel("bf16", 1, 64, 8), bound));
}

TEST(TestRockeLayernormBwdKernelMatch, DwdbNeedsVecToDivideTheRowWidth)
{
    const GraphFixture fixture(buildRockeLayernormBwdGraph(DataType::BFLOAT16, {8, 1000}));
    const auto bound = bindingsFor(fixture.context());
    // 1000 is a multiple of 8, so every vec divides it; 1002 is a multiple of 2 only.
    EXPECT_TRUE(matchesKernel(
        ROCKE_LAYERNORM_BWD_DWDB, fixture.context(), dwdbKernel("bf16", 1, 64, 8), bound));

    const GraphFixture odd(buildRockeLayernormBwdGraph(DataType::BFLOAT16, {8, 1002}));
    const auto oddBound = bindingsFor(odd.context());
    EXPECT_FALSE(matchesKernel(ROCKE_LAYERNORM_BWD_DWDB,
                               odd.context(),
                               dwdbKernel("bf16", 1, 64, 8),
                               oddBound)); // 1002 % 8
    EXPECT_FALSE(matchesKernel(ROCKE_LAYERNORM_BWD_DWDB,
                               odd.context(),
                               dwdbKernel("bf16", 1, 64, 4),
                               oddBound)); // 1002 % 4
    EXPECT_TRUE(matchesKernel(ROCKE_LAYERNORM_BWD_DWDB,
                              odd.context(),
                              dwdbKernel("bf16", 1, 64, 2),
                              oddBound)); // 1002 % 2
}

TEST(TestRockeLayernormBwdKernelMatch, IsIndifferentToBlockSizeAndTheSlotsOtherKnobs)
{
    const GraphFixture fixture(buildRockeLayernormBwdGraph(DataType::HALF));
    const auto bound = bindingsFor(fixture.context());
    EXPECT_TRUE(matchesKernel(
        ROCKE_LAYERNORM_BWD_DX, fixture.context(), dxKernel("f16", 1, 1024, 8, 1), bound));
    EXPECT_TRUE(matchesKernel(
        ROCKE_LAYERNORM_BWD_DX, fixture.context(), dxKernel("f16", 1, 64, 2, 0), bound));
    EXPECT_TRUE(matchesKernel(
        ROCKE_LAYERNORM_BWD_DWDB, fixture.context(), dwdbKernel("f16", 1, 1024, 8, 8), bound));
    EXPECT_TRUE(matchesKernel(
        ROCKE_LAYERNORM_BWD_DWDB, fixture.context(), dwdbKernel("f16", 1, 64, 2, 1), bound));
}

// ---------------------------------------------------------------------------
// dispatch: workspace and the matcher-vs-dispatch contract, without a device
// ---------------------------------------------------------------------------

TEST(TestRockeLayernormBwdDispatch, DxNeedsNoWorkspace)
{
    const GraphFixture fixture(buildRockeLayernormBwdGraph(DataType::BFLOAT16, {4096, 4096}),
                               deviceWith304Cus());
    const auto bound = bindingsFor(fixture.context());
    EXPECT_EQ(dispatchHandler(ROCKE_LAYERNORM_BWD_DX)
                  .workspaceBytes(fixture.context(), bound, dxKernel("bf16")),
              0U);
}

TEST(TestRockeLayernormBwdDispatch, DwdbWorkspaceHoldsOneF32PartialPairPerRowSplit)
{
    // 4096 rows x 4096 columns on 304 CUs with block 256 x vec 4: four column CTAs, so a target
    // of 4 * 304 / 4 = 304 splits, capped by sqrt(4096) = 64 -> P = 64 (rocke's
    // default_row_splits gives the same). WS[P][2][N] f32 = 64 * 2 * 4096 * 4 bytes.
    const GraphFixture fixture(buildRockeLayernormBwdGraph(DataType::BFLOAT16, {4096, 4096}),
                               deviceWith304Cus());
    const auto bound = bindingsFor(fixture.context());
    EXPECT_EQ(dispatchHandler(ROCKE_LAYERNORM_BWD_DWDB)
                  .workspaceBytes(fixture.context(), bound, dwdbKernel("bf16", 1, 256, 4)),
              64U * 2U * 4096U * 4U);
}

TEST(TestRockeLayernormBwdDispatch, DwdbNeedsNoWorkspaceForASingleRowSplit)
{
    // Too few rows to split (P stays 1): dgamma and dbeta are written directly.
    const GraphFixture fixture(buildRockeLayernormBwdGraph(DataType::BFLOAT16, {3, 1280}),
                               deviceWith304Cus());
    const auto bound = bindingsFor(fixture.context());
    EXPECT_EQ(dispatchHandler(ROCKE_LAYERNORM_BWD_DWDB)
                  .workspaceBytes(fixture.context(), bound, dwdbKernel("bf16", 1, 64, 4)),
              0U);
}

TEST(TestRockeLayernormBwdDispatch, DwdbSplitsFollowTheKernelsOwnTiling)
{
    // The same graph, two tilings: 1280 columns in 64 x 4 = 256-wide CTAs is five column CTAs,
    // target 4 * 304 / 5 = 243, rows 64 cap P at 8; in 1024 x 8 = 8192-wide CTAs it is one,
    // target 1216, still capped at 8 -- here the sqrt cap binds both, so the workspace agrees.
    const GraphFixture fixture(buildRockeLayernormBwdGraph(DataType::BFLOAT16, {64, 1280}),
                               deviceWith304Cus());
    const auto bound = bindingsFor(fixture.context());
    const auto& handler = dispatchHandler(ROCKE_LAYERNORM_BWD_DWDB);
    EXPECT_EQ(handler.workspaceBytes(fixture.context(), bound, dwdbKernel("bf16", 1, 64, 4)),
              8U * 2U * 1280U * 4U);
    EXPECT_EQ(handler.workspaceBytes(fixture.context(), bound, dwdbKernel("bf16", 1, 1024, 8)),
              8U * 2U * 1280U * 4U);
}

TEST(TestRockeLayernormBwdDispatch, DwdbCapsTheSplitsByTheComputeUnits)
{
    // Few CUs bind before the sqrt cap: 8 CUs, 1280 columns in five CTAs -> target
    // 4 * 8 / 5 = 6 -> P = 4 (powers of two only).
    auto properties = gfx950Properties();
    properties.multiProcessorCount = 8;
    const GraphFixture fixture(buildRockeLayernormBwdGraph(DataType::BFLOAT16, {4096, 1280}),
                               properties);
    const auto bound = bindingsFor(fixture.context());
    EXPECT_EQ(dispatchHandler(ROCKE_LAYERNORM_BWD_DWDB)
                  .workspaceBytes(fixture.context(), bound, dwdbKernel("bf16", 1, 64, 4)),
              4U * 2U * 1280U * 4U);
}

TEST(TestRockeLayernormBwdDispatch, DwdbDeclaresItsTwoLaunchesAndDxOne)
{
    EXPECT_EQ(dispatchHandler(ROCKE_LAYERNORM_BWD_DWDB).launchNames(),
              (std::set<std::string>{"dwdb", "dwdb_reduce"}));
    EXPECT_TRUE(dispatchHandler(ROCKE_LAYERNORM_BWD_DX).launchNames().empty());
}

TEST(TestRockeLayernormBwdDispatch, BothSlotsRefuseToPrepareWithoutTheMatchersBindings)
{
    const GraphFixture fixture(buildRockeLayernormBwdGraph(DataType::BFLOAT16));
    EXPECT_THROW(dispatchHandler(ROCKE_LAYERNORM_BWD_DX)
                     .prepare(fixture.context(), BoundTokens{}, dxKernel("bf16")),
                 hipdnn_plugin_sdk::HipdnnPluginException);
    EXPECT_THROW(dispatchHandler(ROCKE_LAYERNORM_BWD_DWDB)
                     .prepare(fixture.context(), BoundTokens{}, dwdbKernel("bf16")),
                 hipdnn_plugin_sdk::HipdnnPluginException);
}

// ---------------------------------------------------------------------------
// dispatch on device: real launches out of the staged catalog
// ---------------------------------------------------------------------------

/// A staged catalog kernel of @p slot matching (dtype, stats_f32, block_threads, vec) and the
/// slot's last knob, promoted to a KernelDefinition the handler can prepare against. False when
/// nothing staged matches -- the normal answer on a build that did not pack this engine for the
/// current arch.
bool findStagedBwdKernel(const std::string& slot,
                         const std::string& dtype,
                         int64_t statsF32,
                         int64_t blockThreads,
                         int64_t vec,
                         const char* lastKnob,
                         int64_t lastKnobValue,
                         KernelDefinition& out)
{
    const auto* staged = findLoadedSet(ROCKE_LAYERNORM_BWD_DX.engineName);
    if(staged == nullptr)
    {
        return false;
    }
    const auto device = rockeLayernormDeviceProperties().gcnArchName;
    // A slotted engine keeps its packs under their slots, not on the set itself.
    for(const auto& slotSet : staged->slots)
    {
        if(slotSet.name != slot)
        {
            continue;
        }
        for(const auto& pack : slotSet.packs)
        {
            for(const auto& kernel : pack.kernels)
            {
                const auto& arches = kernel.arch.empty() ? pack.arch : kernel.arch;
                if(!device.empty() && !arches.empty()
                   && std::find(arches.begin(), arches.end(), device) == arches.end())
                {
                    continue;
                }
                const auto* kernelDtype
                    = tryGetMetadataField<std::string>(kernel.metadata, ROCKE_LN_DTYPE_FIELD);
                if(kernelDtype == nullptr || *kernelDtype != dtype)
                {
                    continue;
                }
                const auto matchesField = [&](const char* field, int64_t wanted) {
                    const auto* value = tryGetMetadataField<int64_t>(kernel.metadata, field);
                    return value != nullptr && *value == wanted;
                };
                if(!matchesField(ROCKE_LN_STATS_F32_FIELD, statsF32)
                   || !matchesField(ROCKE_LN_BLOCK_THREADS_FIELD, blockThreads)
                   || !matchesField(ROCKE_LN_VEC_FIELD, vec)
                   || !matchesField(lastKnob, lastKnobValue))
                {
                    continue;
                }
                out = KernelDefinition{kernel.id,
                                       pack.id,
                                       pack.dispatchId,
                                       kernel.source,
                                       kernel.metadata,
                                       kernel.priority,
                                       arches,
                                       kernel.originDirectory,
                                       kernel.name,
                                       kernel.treeRoot,
                                       kernel.sources,
                                       nullptr,
                                       nullptr};
                return true;
            }
        }
    }
    return false;
}

/// Host and device dy, x, gamma, the saved statistics, dx, dgamma, dbeta and a workspace for one
/// LayerNorm backward, freed on scope exit. @p S is the statistics' type: float for the f32
/// kernels, T for the ones reading x's dtype.
///
/// Values are eighths times a power of two, exact in bf16's 8 mantissa bits, so the only error
/// the comparison can see is the kernels' reductions, not quantization of the inputs.
template <typename T, typename S>
class LayernormBwdBuffers
{
public:
    LayernormBwdBuffers(int64_t rows, int64_t columns, size_t workspaceBytes)
        : _rows(rows)
        , _columns(columns)
        , _dy(static_cast<size_t>(rows * columns))
        , _x(static_cast<size_t>(rows * columns))
        , _gamma(static_cast<size_t>(columns))
        , _mean(static_cast<size_t>(rows))
        , _rstd(static_cast<size_t>(rows))
    {
        for(int64_t row = 0; row < rows; ++row)
        {
            for(int64_t column = 0; column < columns; ++column)
            {
                const auto at = static_cast<size_t>(row * columns + column);
                _x[at] = T(std::ldexp(0.5F + static_cast<float>((row + column) % 8) * 0.125F,
                                      static_cast<int>(row % 4) - 1));
                _dy[at] = T(std::ldexp(0.25F + static_cast<float>((row * 3 + column) % 7) * 0.125F,
                                       static_cast<int>(column % 3) - 1));
            }
        }
        for(int64_t column = 0; column < columns; ++column)
        {
            _gamma[static_cast<size_t>(column)] = T(0.5F + static_cast<float>(column % 4) * 0.25F);
        }
        // The statistics a training forward would save, computed in fp64 from the quantised x
        // and stored in S: the kernels read exactly these.
        for(int64_t row = 0; row < rows; ++row)
        {
            double sum = 0.0;
            for(int64_t column = 0; column < columns; ++column)
            {
                sum += xAt(row, column);
            }
            const double mean = sum / static_cast<double>(columns);
            double variance = 0.0;
            for(int64_t column = 0; column < columns; ++column)
            {
                variance += (xAt(row, column) - mean) * (xAt(row, column) - mean);
            }
            variance /= static_cast<double>(columns);
            _mean[static_cast<size_t>(row)] = S(static_cast<float>(mean));
            _rstd[static_cast<size_t>(row)] = S(static_cast<float>(
                1.0 / std::sqrt(variance + static_cast<double>(ROCKE_LN_TEST_EPSILON))));
        }

        const auto elementBytes = static_cast<size_t>(rows * columns) * sizeof(T);
        const auto rowBytes = static_cast<size_t>(rows) * sizeof(S);
        const auto columnBytes = static_cast<size_t>(columns) * sizeof(T);
        EXPECT_EQ(hipSuccess, hipMalloc(&_dyDevice, elementBytes));
        EXPECT_EQ(hipSuccess, hipMalloc(&_xDevice, elementBytes));
        EXPECT_EQ(hipSuccess, hipMalloc(&_gammaDevice, columnBytes));
        EXPECT_EQ(hipSuccess, hipMalloc(&_meanDevice, rowBytes));
        EXPECT_EQ(hipSuccess, hipMalloc(&_rstdDevice, rowBytes));
        EXPECT_EQ(hipSuccess, hipMalloc(&_dxDevice, elementBytes));
        EXPECT_EQ(hipSuccess, hipMalloc(&_dscaleDevice, columnBytes));
        EXPECT_EQ(hipSuccess, hipMalloc(&_dbiasDevice, columnBytes));
        if(workspaceBytes > 0)
        {
            EXPECT_EQ(hipSuccess, hipMalloc(&_workspace, workspaceBytes));
            EXPECT_EQ(hipSuccess, hipMemset(_workspace, 0xFF, workspaceBytes));
        }
        EXPECT_EQ(hipSuccess,
                  hipMemcpy(_dyDevice, _dy.data(), elementBytes, hipMemcpyHostToDevice));
        EXPECT_EQ(hipSuccess, hipMemcpy(_xDevice, _x.data(), elementBytes, hipMemcpyHostToDevice));
        EXPECT_EQ(hipSuccess,
                  hipMemcpy(_gammaDevice, _gamma.data(), columnBytes, hipMemcpyHostToDevice));
        EXPECT_EQ(hipSuccess,
                  hipMemcpy(_meanDevice, _mean.data(), rowBytes, hipMemcpyHostToDevice));
        EXPECT_EQ(hipSuccess,
                  hipMemcpy(_rstdDevice, _rstd.data(), rowBytes, hipMemcpyHostToDevice));
        // NaN-filled outputs, so an element a kernel never wrote fails the comparison.
        EXPECT_EQ(hipSuccess, hipMemset(_dxDevice, 0xFF, elementBytes));
        EXPECT_EQ(hipSuccess, hipMemset(_dscaleDevice, 0xFF, columnBytes));
        EXPECT_EQ(hipSuccess, hipMemset(_dbiasDevice, 0xFF, columnBytes));
    }

    ~LayernormBwdBuffers()
    {
        static_cast<void>(hipFree(_dyDevice));
        static_cast<void>(hipFree(_xDevice));
        static_cast<void>(hipFree(_gammaDevice));
        static_cast<void>(hipFree(_meanDevice));
        static_cast<void>(hipFree(_rstdDevice));
        static_cast<void>(hipFree(_dxDevice));
        static_cast<void>(hipFree(_dscaleDevice));
        static_cast<void>(hipFree(_dbiasDevice));
        static_cast<void>(hipFree(_workspace));
    }

    LayernormBwdBuffers(const LayernormBwdBuffers&) = delete;
    LayernormBwdBuffers& operator=(const LayernormBwdBuffers&) = delete;

    std::vector<hipdnnPluginDeviceBuffer_t> descriptors() const
    {
        return {hipdnnPluginDeviceBuffer_t{ROCKE_LN_BWD_DY_UID, _dyDevice},
                hipdnnPluginDeviceBuffer_t{ROCKE_LN_BWD_X_UID, _xDevice},
                hipdnnPluginDeviceBuffer_t{ROCKE_LN_BWD_SCALE_UID, _gammaDevice},
                hipdnnPluginDeviceBuffer_t{ROCKE_LN_BWD_MEAN_UID, _meanDevice},
                hipdnnPluginDeviceBuffer_t{ROCKE_LN_BWD_INV_VARIANCE_UID, _rstdDevice},
                hipdnnPluginDeviceBuffer_t{ROCKE_LN_BWD_DX_UID, _dxDevice},
                hipdnnPluginDeviceBuffer_t{ROCKE_LN_BWD_DSCALE_UID, _dscaleDevice},
                hipdnnPluginDeviceBuffer_t{ROCKE_LN_BWD_DBIAS_UID, _dbiasDevice}};
    }

    void* workspace() const
    {
        return _workspace;
    }

    std::vector<double> read(const T* device, size_t count) const
    {
        std::vector<T> raw(count);
        EXPECT_EQ(hipSuccess,
                  hipMemcpy(raw.data(), device, count * sizeof(T), hipMemcpyDeviceToHost));
        std::vector<double> result;
        for(const auto value : raw)
        {
            result.push_back(static_cast<double>(static_cast<float>(value)));
        }
        return result;
    }

    std::vector<double> readDx() const
    {
        return read(_dxDevice, _x.size());
    }

    std::vector<double> readDscale() const
    {
        return read(_dscaleDevice, _gamma.size());
    }

    std::vector<double> readDbias() const
    {
        return read(_dbiasDevice, _gamma.size());
    }

    struct Reference
    {
        std::vector<double> dx;
        std::vector<double> dscale;
        std::vector<double> dbias;
    };

    /// fp64 throughout, from the quantised inputs and the statistics exactly as stored:
    /// xhat = (x - mean) * rstd; dx = rstd * (dyg - mean(dyg) - xhat * mean(dyg * xhat)) with
    /// dyg = dy * gamma; dgamma = sum_m dy * xhat; dbeta = sum_m dy.
    Reference reference() const
    {
        Reference expected;
        expected.dx.resize(_x.size());
        expected.dscale.assign(static_cast<size_t>(_columns), 0.0);
        expected.dbias.assign(static_cast<size_t>(_columns), 0.0);
        for(int64_t row = 0; row < _rows; ++row)
        {
            const double mean
                = static_cast<double>(static_cast<float>(_mean[static_cast<size_t>(row)]));
            const double rstd
                = static_cast<double>(static_cast<float>(_rstd[static_cast<size_t>(row)]));
            double sumDyg = 0.0;
            double sumDygXhat = 0.0;
            for(int64_t column = 0; column < _columns; ++column)
            {
                const double xhat = (xAt(row, column) - mean) * rstd;
                const double dyg = dyAt(row, column) * gammaAt(column);
                sumDyg += dyg;
                sumDygXhat += dyg * xhat;
                expected.dscale[static_cast<size_t>(column)] += dyAt(row, column) * xhat;
                expected.dbias[static_cast<size_t>(column)] += dyAt(row, column);
            }
            for(int64_t column = 0; column < _columns; ++column)
            {
                const double xhat = (xAt(row, column) - mean) * rstd;
                const double dyg = dyAt(row, column) * gammaAt(column);
                expected.dx[static_cast<size_t>(row * _columns + column)]
                    = rstd
                      * (dyg - sumDyg / static_cast<double>(_columns)
                         - xhat * sumDygXhat / static_cast<double>(_columns));
            }
        }
        return expected;
    }

private:
    double xAt(int64_t row, int64_t column) const
    {
        return static_cast<double>(
            static_cast<float>(_x[static_cast<size_t>(row * _columns + column)]));
    }

    double dyAt(int64_t row, int64_t column) const
    {
        return static_cast<double>(
            static_cast<float>(_dy[static_cast<size_t>(row * _columns + column)]));
    }

    double gammaAt(int64_t column) const
    {
        return static_cast<double>(static_cast<float>(_gamma[static_cast<size_t>(column)]));
    }

    int64_t _rows;
    int64_t _columns;
    std::vector<T> _dy;
    std::vector<T> _x;
    std::vector<T> _gamma;
    std::vector<S> _mean;
    std::vector<S> _rstd;
    T* _dyDevice = nullptr;
    T* _xDevice = nullptr;
    T* _gammaDevice = nullptr;
    S* _meanDevice = nullptr;
    S* _rstdDevice = nullptr;
    T* _dxDevice = nullptr;
    T* _dscaleDevice = nullptr;
    T* _dbiasDevice = nullptr;
    void* _workspace = nullptr;
};

/// Worst |got - want| relative to the largest |want|: a gradient's scale is the problem's, so a
/// per-element relative bound would be dominated by elements near zero.
double worstRelativeToMax(const std::vector<double>& got, const std::vector<double>& want)
{
    if(got.size() != want.size())
    {
        return std::numeric_limits<double>::infinity();
    }
    double scale = 0.0;
    for(const auto value : want)
    {
        scale = std::max(scale, std::abs(value));
    }
    double worst = 0.0;
    for(size_t i = 0; i < got.size(); ++i)
    {
        const double error = std::isfinite(got[i]) ? std::abs(got[i] - want[i])
                                                   : std::numeric_limits<double>::infinity();
        worst = std::max(worst, error / std::max(scale, 1e-30));
    }
    return worst;
}

double bwdRelativeTolerance(const std::string& dtype)
{
    return dtype == "f16" ? 4e-3 : 2e-2;
}

enum class Slot
{
    DX,
    DWDB
};

/// Prepares and launches one slot of the backward over the staged kernels and checks its
/// outputs against fp64: dx for the dx slot, dgamma and dbeta for the dwdb slot.
template <typename T, typename S = float>
void expectBwdSlotMatchesReference(Slot slot,
                                   const std::string& dtype,
                                   int64_t blockThreads,
                                   int64_t vec,
                                   int64_t unrollOrFastReduce,
                                   int64_t rows,
                                   int64_t columns,
                                   bool expectSplit = false)
{
    constexpr int64_t STATS_F32 = std::is_same_v<S, float> ? 1 : 0;
    const bool dx = slot == Slot::DX;
    KernelDefinition kernel;
    if(!findStagedBwdKernel(dx ? "dx" : "dwdb",
                            dtype,
                            STATS_F32,
                            blockThreads,
                            vec,
                            dx ? ROCKE_LN_FAST_REDUCE_FIELD : ROCKE_LN_UNROLL_FIELD,
                            unrollOrFastReduce,
                            kernel))
    {
        reportRockeLayernormUnstaged("nothing staged for slot=" + std::string(dx ? "dx" : "dwdb")
                                     + " dtype=" + dtype + " stats_f32=" + std::to_string(STATS_F32)
                                     + " block_threads=" + std::to_string(blockThreads)
                                     + " vec=" + std::to_string(vec));
        return;
    }

    const auto dataType = dtype == "f16" ? DataType::HALF : DataType::BFLOAT16;
    LayernormBwdGraphExtras extras;
    extras.statsDataType = STATS_F32 == 1 ? DataType::FLOAT : dataType;
    const GraphFixture fixture(buildRockeLayernormBwdGraph(dataType, {rows, columns}, 1, extras),
                               rockeLayernormDeviceProperties());
    const auto& handler = dispatchHandler(dx ? ROCKE_LAYERNORM_BWD_DX : ROCKE_LAYERNORM_BWD_DWDB);
    const auto bound = bindingsFor(fixture.context());

    const auto workspaceBytes = handler.workspaceBytes(fixture.context(), bound, kernel);
    if(expectSplit)
    {
        ASSERT_GT(workspaceBytes, 0U) << "the case was meant to exercise P > 1";
    }
    const auto prepared = handler.prepare(fixture.context(), bound, kernel);
    ASSERT_NE(prepared, nullptr);

    const LayernormBwdBuffers<T, S> buffers(rows, columns, workspaceBytes);
    const auto descriptors = buffers.descriptors();
    const Handle handle;
    handler.launch(handle,
                   *prepared,
                   descriptors.data(),
                   static_cast<uint32_t>(descriptors.size()),
                   buffers.workspace());
    ASSERT_EQ(hipSuccess, hipDeviceSynchronize());

    const auto expected = buffers.reference();
    const auto tolerance = bwdRelativeTolerance(dtype);
    if(dx)
    {
        EXPECT_LE(worstRelativeToMax(buffers.readDx(), expected.dx), tolerance) << "dx";
    }
    else
    {
        EXPECT_LE(worstRelativeToMax(buffers.readDscale(), expected.dscale), tolerance) << "dscale";
        EXPECT_LE(worstRelativeToMax(buffers.readDbias(), expected.dbias), tolerance) << "dbias";
    }
}

using bf16 = hipdnn_data_sdk::types::bfloat16;
using f16 = hipdnn_data_sdk::types::half;

TEST(TestRockeLayernormBwdDevice, DxBf16MatchesFp64ReferenceWithF32Statistics)
{
    expectBwdSlotMatchesReference<bf16>(Slot::DX, "bf16", 256, 4, 0, 64, 1280);
}

TEST(TestRockeLayernormBwdDevice, DxF16MatchesFp64ReferenceWithF32Statistics)
{
    expectBwdSlotMatchesReference<f16>(Slot::DX, "f16", 256, 4, 0, 64, 1280);
}

TEST(TestRockeLayernormBwdDevice, DxMatchesFp64ReferenceWithStatisticsInTheActivationDtype)
{
    expectBwdSlotMatchesReference<bf16, bf16>(Slot::DX, "bf16", 256, 4, 0, 64, 1280);
    expectBwdSlotMatchesReference<f16, f16>(Slot::DX, "f16", 256, 4, 0, 64, 1280);
}

TEST(TestRockeLayernormBwdDevice, DxMatchesFp64ReferenceOnANarrowRowWithAMaskedTail)
{
    expectBwdSlotMatchesReference<bf16>(Slot::DX, "bf16", 64, 2, 0, 3, 131);
}

TEST(TestRockeLayernormBwdDevice, DxWithFastReduceMatchesFp64Reference)
{
    expectBwdSlotMatchesReference<f16>(Slot::DX, "f16", 128, 2, 1, 16, 1000);
}

TEST(TestRockeLayernormBwdDevice, DwdbMatchesFp64ReferenceWithASingleRowSplit)
{
    // Three rows: P stays 1, so dgamma and dbeta are written directly (no workspace).
    expectBwdSlotMatchesReference<bf16>(Slot::DWDB, "bf16", 64, 4, 2, 3, 1280);
}

TEST(TestRockeLayernormBwdDevice, DwdbMatchesFp64ReferenceThroughTheRowSplitWorkspace)
{
    // 64 rows split across several CTAs per column tile; dwdb_reduce folds the f32 partials.
    expectBwdSlotMatchesReference<bf16>(
        Slot::DWDB, "bf16", 64, 4, 2, 64, 1280, /*expectSplit=*/true);
    expectBwdSlotMatchesReference<f16>(Slot::DWDB, "f16", 64, 4, 2, 64, 1280, /*expectSplit=*/true);
}

TEST(TestRockeLayernormBwdDevice, DwdbMatchesFp64ReferenceWithStatisticsInTheActivationDtype)
{
    expectBwdSlotMatchesReference<bf16, bf16>(
        Slot::DWDB, "bf16", 64, 4, 2, 64, 1280, /*expectSplit=*/true);
}

} // namespace
} // namespace hip_kernel_provider::kernel_ingestor_engine

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
