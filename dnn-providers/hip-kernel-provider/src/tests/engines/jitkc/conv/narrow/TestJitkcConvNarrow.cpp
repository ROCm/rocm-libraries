// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_JITKC)

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include <hipdnn_data_sdk/utilities/EngineNames.hpp>

#include "core/ApplicabilityManager.hpp"
#include "engines/jitkc/conv/common/JitkcConvPlan.hpp"
#include "engines/jitkc/conv/common/JitkcConvProblem.hpp"
#include "engines/jitkc/conv/common/JitkcConvTestGraphs.hpp"
#include "engines/kernel_ingestor_engine/packs/IngestorPackTestSupport.hpp"

/**
 * @file TestJitkcConvNarrow.cpp
 * @brief Host-only checks of jitkc:conv_narrow_{fwd,bwd,wrw}: which graphs each engine takes and one
 *        refusal per gated field; each catalog field of the kernel matcher, against the real jitkc
 *        descriptors (constraints, facts and applicability without compiling), including the plan's
 *        auxiliary and its workspace; and the engines' order after the provider's other conv
 *        engines. No device is used.
 */
namespace
{

using namespace hip_kernel_provider::kernel_ingestor_engine;
using namespace hip_kernel_provider::kernel_ingestor_engine::testing;
using namespace hip_kernel_provider::kernel_ingestor_engine::testing::jitkc_conv_test;
using hipdnn_plugin_sdk::ingestor::KernelDefinition;
using jitkc_conv::ConvDirection;

std::string engineName(ConvDirection direction)
{
    static const std::array<std::string, 3> s_names{
        "conv_narrow_fwd", "conv_narrow_bwd", "conv_narrow_wrw"};
    return s_names.at(static_cast<size_t>(direction));
}

PackSymbols narrowPack(ConvDirection direction)
{
    // PackSymbols holds views: the strings live for the process.
    static const std::array<std::array<std::string, 5>, 3> s_symbols = [] {
        std::array<std::array<std::string, 5>, 3> symbols{};
        for(const auto d :
            {ConvDirection::FORWARD, ConvDirection::BACKWARD_DATA, ConvDirection::BACKWARD_WEIGHTS})
        {
            const auto name = engineName(d);
            symbols.at(static_cast<size_t>(d)) = {"jitkc:" + name,
                                                  "jitkc." + name + ".graph_match",
                                                  "jitkc." + name + ".kernel_match",
                                                  "jitkc." + name + ".score",
                                                  "jitkc." + name + ".dispatch"};
        }
        return symbols;
    }();
    const auto& sym = s_symbols.at(static_cast<size_t>(direction));
    return {sym[0],
            sym[1],
            "",
            sym[2],
            sym[3],
            sym[4],
            "jitkc_conv.x.uid",
            "jitkc_conv.w.uid",
            "jitkc_conv.y.uid"};
}

std::filesystem::path narrowDirectory(ConvDirection direction)
{
#ifdef HKP_JITKC_ENGINES_DIR
    const std::string dir
        = direction == ConvDirection::BACKWARD_WEIGHTS ? "conv_narrow_wrw" : "conv_narrow";
    auto directory
        = (std::filesystem::path(HKP_JITKC_ENGINES_DIR) / "conv") / "narrow" / "kernels" / dir;
    if(std::filesystem::is_regular_file(directory / (engineName(direction) + ".jitkcd.json")))
    {
        return directory;
    }
#endif
    (void)direction;
    return {};
}

hipdnn_plugin_sdk::ingestor::DeviceProperties deviceOf(const std::string& arch, int units, int wave)
{
    auto properties = testDeviceProperties();
    properties.gcnArchName = arch;
    properties.multiProcessorCount = units;
    properties.warpSize = wave;
    return properties;
}

/// A forward / backward-data UKD from the source tree.
KernelDefinition narrowKernel(ConvDirection direction,
                              const std::string& dtype,
                              const std::string& atom,
                              int64_t av,
                              int64_t ko,
                              const std::string& filt,
                              int64_t cm,
                              const std::string& tile,
                              bool withAuxiliary = true)
{
    KernelDefinition kernel;
    kernel.name = engineName(direction) + "." + atom + "." + tile;
    kernel.source.kind = hipdnn_plugin_sdk::ingestor::KernelSourceKind::JITKC;
    kernel.source.sourceFile = engineName(direction) + ".jitkcd.json";
    kernel.metadata = {{"dtype", dtype},
                       {"bwd", direction == ConvDirection::BACKWARD_DATA},
                       {"atom", atom},
                       {"av", av},
                       {"ko", ko},
                       {"filt", filt},
                       {"cm", cm},
                       {"tile", tile}};
    if(withAuxiliary)
    {
        kernel.metadata[jitkc_conv::AUXILIARIES_FIELD]
            = std::string(R"({"conv_narrow_prepare":"conv_narrow_prepare.jitkcd.json"})");
    }
    kernel.originDirectory = narrowDirectory(direction);
    kernel.treeRoot = kernel.originDirectory.parent_path();
    return kernel;
}

KernelDefinition wrwKernel(const std::string& dtype,
                           const std::string& side,
                           const std::string& atom,
                           int64_t av,
                           int64_t ko,
                           const std::string& filt,
                           int64_t xs,
                           const std::string& tile)
{
    KernelDefinition kernel;
    kernel.name = "conv_narrow_wrw." + side + "." + atom + "." + tile;
    kernel.source.kind = hipdnn_plugin_sdk::ingestor::KernelSourceKind::JITKC;
    kernel.source.sourceFile = "conv_narrow_wrw.jitkcd.json";
    kernel.metadata
        = {{"dtype", dtype},
           {"side", side},
           {"atom", atom},
           {"av", av},
           {"ko", ko},
           {"filt", filt},
           {"xs", xs},
           {"tile", tile},
           {jitkc_conv::AUXILIARIES_FIELD,
            std::string(R"({"conv_narrow_wrw_reduce":"conv_narrow_wrw_reduce.jitkcd.json"})")}};
    kernel.originDirectory = narrowDirectory(ConvDirection::BACKWARD_WEIGHTS);
    kernel.treeRoot = kernel.originDirectory.parent_path();
    return kernel;
}

/// An output-layer head: 3x3, C 32 into K 3, padding 1, channels-last f16.
ConvShape head()
{
    ConvShape shape;
    shape.n = 1;
    shape.c = 32;
    shape.k = 3;
    shape.input = {13, 17};
    shape.filter = {3, 3};
    shape.prePadding = {1, 1};
    shape.postPadding = {1, 1};
    shape.channelsLast = true;
    shape.dataType = data_objects::DataType::HALF;
    return shape;
}

/// A stem input gradient: 3x3 stride 2, C 3 (dx) from K 24 (dy), channels-last f16.
ConvShape stem()
{
    ConvShape shape;
    shape.n = 1;
    shape.c = 3;
    shape.k = 24;
    shape.input = {15, 19};
    shape.filter = {3, 3};
    shape.prePadding = {1, 1};
    shape.postPadding = {1, 1};
    shape.stride = {2, 2};
    shape.channelsLast = true;
    shape.dataType = data_objects::DataType::HALF;
    return shape;
}

bool graphMatches(const ConvShape& shape, ConvDirection asked, ConvDirection built)
{
    const GraphFixture fixture(buildGraph(specFor(shape, built)), deviceOf("gfx942", 304, 64));
    return matchesGraph(narrowPack(asked), fixture.context()).has_value();
}

// ---------------------------------------------------------------------------
// Graph match: one refusal per gated field
// ---------------------------------------------------------------------------

TEST(TestJitkcConvNarrowGraph, EachEngineTakesItsNarrowSide)
{
    EXPECT_TRUE(graphMatches(head(), ConvDirection::FORWARD, ConvDirection::FORWARD));
    EXPECT_TRUE(graphMatches(stem(), ConvDirection::BACKWARD_DATA, ConvDirection::BACKWARD_DATA));
    EXPECT_TRUE(
        graphMatches(head(), ConvDirection::BACKWARD_WEIGHTS, ConvDirection::BACKWARD_WEIGHTS));
    EXPECT_TRUE(
        graphMatches(stem(), ConvDirection::BACKWARD_WEIGHTS, ConvDirection::BACKWARD_WEIGHTS));
    // the other side of each direction
    EXPECT_FALSE(graphMatches(stem(), ConvDirection::FORWARD, ConvDirection::FORWARD));
    EXPECT_FALSE(graphMatches(head(), ConvDirection::BACKWARD_DATA, ConvDirection::BACKWARD_DATA));
    // the wrong direction
    EXPECT_FALSE(graphMatches(head(), ConvDirection::FORWARD, ConvDirection::BACKWARD_WEIGHTS));
}

TEST(TestJitkcConvNarrowGraph, DeclinesANarrowSideOfMoreThanEightChannels)
{
    auto shape = head();
    shape.k = 8;
    EXPECT_TRUE(graphMatches(shape, ConvDirection::FORWARD, ConvDirection::FORWARD));
    shape.k = 9;
    EXPECT_FALSE(graphMatches(shape, ConvDirection::FORWARD, ConvDirection::FORWARD));
    auto s = stem();
    s.c = 9;
    EXPECT_FALSE(graphMatches(s, ConvDirection::BACKWARD_DATA, ConvDirection::BACKWARD_DATA));
    EXPECT_FALSE(graphMatches(s, ConvDirection::BACKWARD_WEIGHTS, ConvDirection::BACKWARD_WEIGHTS));
}

TEST(TestJitkcConvNarrowGraph, DeclinesANarrowSideNotNarrowerThanTheWideOne)
{
    auto shape = head();
    shape.c = 3;
    EXPECT_FALSE(graphMatches(shape, ConvDirection::FORWARD, ConvDirection::FORWARD));
    EXPECT_FALSE(
        graphMatches(shape, ConvDirection::BACKWARD_WEIGHTS, ConvDirection::BACKWARD_WEIGHTS));
}

TEST(TestJitkcConvNarrowGraph, DeclinesGroups)
{
    auto shape = head();
    shape.c = 32;
    shape.k = 4;
    shape.groups = 2;
    EXPECT_FALSE(graphMatches(shape, ConvDirection::FORWARD, ConvDirection::FORWARD));
}

TEST(TestJitkcConvNarrowGraph, DeclinesHalfComputeAndTakesFloatCompute)
{
    auto shape = head();
    shape.computeType = data_objects::DataType::HALF;
    EXPECT_FALSE(graphMatches(shape, ConvDirection::FORWARD, ConvDirection::FORWARD));
    shape.computeType = data_objects::DataType::FLOAT;
    EXPECT_TRUE(graphMatches(shape, ConvDirection::FORWARD, ConvDirection::FORWARD));
}

TEST(TestJitkcConvNarrowGraph, DeclinesAnImageOfTwoGibibytes)
{
    auto shape = head();
    shape.dataType = data_objects::DataType::FLOAT;
    shape.c = 64;
    shape.input = {2048, 4096}; // 64 x 2048 x 4096 x 4 bytes = 2 GiB
    EXPECT_FALSE(graphMatches(shape, ConvDirection::FORWARD, ConvDirection::FORWARD));
    shape.input = {2048, 4095};
    EXPECT_TRUE(graphMatches(shape, ConvDirection::FORWARD, ConvDirection::FORWARD));
}

// ---------------------------------------------------------------------------
// Kernel match against the real descriptors: one refusal per catalog field
// ---------------------------------------------------------------------------

class TestJitkcConvNarrowKernel : public ::testing::Test
{
protected:
    void SetUp() override
    {
        if(narrowDirectory(ConvDirection::FORWARD).empty()
           || narrowDirectory(ConvDirection::BACKWARD_WEIGHTS).empty())
        {
            GTEST_SKIP() << "the jitkc source tree is not beside this binary";
        }
    }

    static bool admits(const ConvShape& shape,
                       ConvDirection direction,
                       const KernelDefinition& kernel,
                       const std::string& arch = "gfx942",
                       int wave = 64)
    {
        const GraphFixture fixture(buildGraph(specFor(shape, direction)),
                                   deviceOf(arch, 304, wave));
        const auto pack = narrowPack(direction);
        const auto bound = matchesGraph(pack, fixture.context());
        return bound.has_value() && matchesKernel(pack, fixture.context(), kernel, *bound);
    }
};

// The reference config: 16-bit MFMA, channels-last vector loads, ko 3 (2-3 channels), 3x3 stride 1,
// cm 32 (C 32 padded to 32), the 64x1 tile.
KernelDefinition headKernel()
{
    return narrowKernel(
        ConvDirection::FORWARD, "f16", "mfma16_f16", 1, 3, "1x3x3s1", 32, "w64r1n4o2p3d0");
}

TEST_F(TestJitkcConvNarrowKernel, AdmitsTheMatchingConfig)
{
    EXPECT_TRUE(admits(head(), ConvDirection::FORWARD, headKernel()));
}

TEST_F(TestJitkcConvNarrowKernel, EachFieldDeclines)
{
    const auto shape = head();
    auto k = headKernel();
    k.metadata["dtype"] = std::string("bf16");
    EXPECT_FALSE(admits(shape, ConvDirection::FORWARD, k)) << "dtype";
    k = headKernel();
    k.metadata["filt"] = std::string("1x1x1s1");
    EXPECT_FALSE(admits(shape, ConvDirection::FORWARD, k)) << "filter class";
    k = headKernel();
    k.metadata["ko"] = int64_t{4};
    EXPECT_FALSE(admits(shape, ConvDirection::FORWARD, k)) << "ko tier (4 serves 4)";
    k = headKernel();
    k.metadata["ko"] = int64_t{1};
    EXPECT_FALSE(admits(shape, ConvDirection::FORWARD, k)) << "ko tier (1 serves 1)";
    k = headKernel();
    k.metadata["cm"] = int64_t{64};
    EXPECT_FALSE(admits(shape, ConvDirection::FORWARD, k)) << "cm tier (64 serves 33-64)";
    k = headKernel();
    k.metadata["av"] = int64_t{0};
    EXPECT_FALSE(admits(shape, ConvDirection::FORWARD, k)) << "av 0 on a vectorizable problem";
    k = headKernel();
    k.metadata["atom"] = std::string("wmma11_f16");
    EXPECT_FALSE(admits(shape, ConvDirection::FORWARD, k)) << "atom not on the device";
    EXPECT_FALSE(admits(shape, ConvDirection::FORWARD, headKernel(), "gfx1100", 32))
        << "MFMA on RDNA";
    k = narrowKernel(
        ConvDirection::FORWARD, "f16", "mfma16_f16", 1, 3, "1x3x3s1", 32, "w64r1n4o2p3d0", false);
    EXPECT_FALSE(admits(shape, ConvDirection::FORWARD, k)) << "no auxiliary named";
}

TEST_F(TestJitkcConvNarrowKernel, ChannelsFirstTakesOnlyAvZero)
{
    auto shape = head();
    shape.channelsLast = false;
    auto k = headKernel();
    EXPECT_FALSE(admits(shape, ConvDirection::FORWARD, k));
    k.metadata["av"] = int64_t{0};
    EXPECT_TRUE(admits(shape, ConvDirection::FORWARD, k));
}

TEST_F(TestJitkcConvNarrowKernel, ExactlyOneTierAdmitsAProblemPerAtomAndTile)
{
    const auto shape = head();
    int admitted = 0;
    for(const int64_t av : {0, 1})
    {
        for(const int64_t ko : {1, 3, 4, 8})
        {
            for(const int64_t cm : {0, 32, 64, 128, 320, 512})
            {
                admitted += admits(shape,
                                   ConvDirection::FORWARD,
                                   narrowKernel(ConvDirection::FORWARD,
                                                "f16",
                                                "mfma16_f16",
                                                av,
                                                ko,
                                                "1x3x3s1",
                                                cm,
                                                "w64r1n4o2p3d0"))
                                ? 1
                                : 0;
            }
        }
    }
    EXPECT_EQ(admitted, 1);
}

TEST_F(TestJitkcConvNarrowKernel, DepthStreamingNeedsUnitDepthStride)
{
    ConvShape shape = head();
    shape.input = {9, 11, 13};
    shape.filter = {3, 3, 3};
    shape.prePadding = {1, 1, 1};
    shape.postPadding = {1, 1, 1};
    shape.stride = {1, 1, 1};
    shape.dilation = {1, 1, 1};
    const auto stream = narrowKernel(
        ConvDirection::FORWARD, "f16", "mfma16_f16", 1, 3, "3x3x3s1", 32, "w32r2n4o2p1d1");
    EXPECT_TRUE(admits(shape, ConvDirection::FORWARD, stream));
    shape.stride = {2, 1, 1};
    EXPECT_FALSE(admits(shape, ConvDirection::FORWARD, stream));
    EXPECT_TRUE(admits(
        shape,
        ConvDirection::FORWARD,
        narrowKernel(
            ConvDirection::FORWARD, "f16", "mfma16_f16", 1, 3, "3x3x3s1", 32, "w64r1n4o2p3d0")));
}

TEST_F(TestJitkcConvNarrowKernel, BackwardDataMatchesTheStemClassAndWidthStride)
{
    const auto k = narrowKernel(
        ConvDirection::BACKWARD_DATA, "f16", "mfma16_f16", 1, 3, "1x3x3s2", 32, "w64r1n4o2p3d0");
    EXPECT_TRUE(admits(stem(), ConvDirection::BACKWARD_DATA, k));
    auto s1 = stem();
    s1.stride = {2, 1};
    EXPECT_FALSE(admits(s1, ConvDirection::BACKWARD_DATA, k)) << "width stride";
}

TEST_F(TestJitkcConvNarrowKernel, BackwardWeightsMatchesItsSideAndStrideClass)
{
    const auto k = wrwKernel("f16", "c", "mfma16_f16", 0, 3, "1x3x3", 2, "w32r2n4m1");
    EXPECT_TRUE(admits(stem(), ConvDirection::BACKWARD_WEIGHTS, k));
    auto other = k;
    other.metadata["side"] = std::string("k");
    other.metadata["xs"] = int64_t{1};
    EXPECT_FALSE(admits(stem(), ConvDirection::BACKWARD_WEIGHTS, other)) << "side";
    other = k;
    other.metadata["xs"] = int64_t{4};
    EXPECT_FALSE(admits(stem(), ConvDirection::BACKWARD_WEIGHTS, other)) << "stride class";
    EXPECT_TRUE(admits(head(),
                       ConvDirection::BACKWARD_WEIGHTS,
                       wrwKernel("f16", "k", "mfma16_f16", 0, 3, "1x3x3", 1, "w32r2n4m1")));
}

// ---------------------------------------------------------------------------
// N6: the kernel match's cost per UKD (graph parse, plan and the descriptor checks of every launch)
// ---------------------------------------------------------------------------

TEST_F(TestJitkcConvNarrowKernel, ReportsTheKernelMatchCostPerUkd)
{
    const auto shape = head();
    const GraphFixture fixture(buildGraph(specFor(shape, ConvDirection::FORWARD)),
                               deviceOf("gfx942", 304, 64));
    const auto pack = narrowPack(ConvDirection::FORWARD);
    const auto bound = matchesGraph(pack, fixture.context());
    ASSERT_TRUE(bound.has_value());
    std::vector<KernelDefinition> kernels;
    for(const std::string atom : {"valu", "mfma16_f16", "mfma16_bf16", "mfma16_f32", "wmma11_f16"})
    {
        for(const int64_t av : {0, 1})
        {
            for(const int64_t ko : {1, 3, 4, 8})
            {
                for(const int64_t cm : {0, 32, 64, 128, 320, 512})
                {
                    for(const std::string tile :
                        {"w64r1n4o2p3d0", "w32r2n4o2p1d1", "w32r4n4o2p0d0"})
                    {
                        kernels.push_back(narrowKernel(
                            ConvDirection::FORWARD, "f16", atom, av, ko, "1x3x3s1", cm, tile));
                    }
                }
            }
        }
    }
    int admitted = 0;
    const auto start = std::chrono::steady_clock::now();
    for(const auto& kernel : kernels)
    {
        admitted += matchesKernel(pack, fixture.context(), kernel, *bound) ? 1 : 0;
    }
    const double us
        = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start)
              .count();
    const double perUkd = us / static_cast<double>(kernels.size());
    std::printf(
        "kernel match: %zu UKDs, %d admitted, %.1f us per UKD\n", kernels.size(), admitted, perUkd);
    RecordProperty("us_per_ukd", static_cast<int>(perUkd));
    EXPECT_GT(admitted, 0);
}

// ---------------------------------------------------------------------------
// The plan's workspace
// ---------------------------------------------------------------------------

TEST_F(TestJitkcConvNarrowKernel, ForwardWorkspaceHoldsThePreparedFilter)
{
    const auto shape = head();
    const GraphFixture fixture(buildGraph(specFor(shape, ConvDirection::FORWARD)),
                               deviceOf("gfx942", 304, 64));
    const auto pack = narrowPack(ConvDirection::FORWARD);
    const auto bound = matchesGraph(pack, fixture.context());
    ASSERT_TRUE(bound.has_value());
    // 3 x 9 = 27 columns padded to 32, C 32 (a whole step of 32), one column group, f16.
    EXPECT_EQ(dispatchHandler(pack).workspaceBytes(fixture.context(), *bound, headKernel()),
              size_t{32} * 32 * 2);
    // valu: [ci][ncp] f32; 32x4 tile on wave64: 2 column groups, 28 columns.
    const auto valu
        = narrowKernel(ConvDirection::FORWARD, "f16", "valu", 1, 3, "1x3x3s1", 0, "w32r4n4o2p0d0");
    EXPECT_EQ(dispatchHandler(pack).workspaceBytes(fixture.context(), *bound, valu),
              size_t{32} * 28 * 4);
}

// gfx1250's own atoms: 16x16x32 on 16-bit (32 channels a k-step, runs of 16 a lane) and exact fp32
// 16x16x4 (two k-steps a 16-byte run: 8 channels a step). The planner pads the reduction to that step
// (the descriptor's cstep), so the prepared filter and the cpad argument follow the atom.
TEST_F(TestJitkcConvNarrowKernel, Gfx1250AtomsPadTheReductionToTheirStep)
{
    auto shape = head();
    shape.c = 48;
    const GraphFixture fixture(buildGraph(specFor(shape, ConvDirection::FORWARD)),
                               deviceOf("gfx1250", 256, 32));
    const auto pack = narrowPack(ConvDirection::FORWARD);
    const auto bound = matchesGraph(pack, fixture.context());
    ASSERT_TRUE(bound.has_value());
    // 16-bit: C 48 pads to 64 (cm 64 serves 33-64); gfx12's 16-channel step would give 48.
    const auto k16 = narrowKernel(
        ConvDirection::FORWARD, "f16", "wmma125_f16", 1, 3, "1x3x3s1", 64, "w64r1n4o2p3d0");
    EXPECT_TRUE(admits(shape, ConvDirection::FORWARD, k16, "gfx1250", 32));
    EXPECT_EQ(dispatchHandler(pack).workspaceBytes(fixture.context(), *bound, k16),
              size_t{32} * 64 * 2);
    EXPECT_FALSE(admits(shape, ConvDirection::FORWARD, k16, "gfx1201", 32)) << "gfx1250 atom";
    auto gfx12 = k16;
    gfx12.metadata["atom"] = std::string("wmma12_f16");
    EXPECT_FALSE(admits(shape, ConvDirection::FORWARD, gfx12, "gfx1250", 32)) << "gfx12 atom";
    EXPECT_TRUE(admits(shape, ConvDirection::FORWARD, gfx12, "gfx1201", 32));
    // Vector loads take whole 16-channel runs: C 40 is not one.
    auto c40 = shape;
    c40.c = 40;
    EXPECT_FALSE(admits(c40, ConvDirection::FORWARD, k16, "gfx1250", 32)) << "av 1 at C 40";
    auto k16av0 = k16;
    k16av0.metadata["av"] = int64_t{0};
    EXPECT_TRUE(admits(c40, ConvDirection::FORWARD, k16av0, "gfx1250", 32));

    // exact fp32: C 36 pads to 40 (8 channels a step), cm 64.
    auto f32 = shape;
    f32.c = 36;
    f32.dataType = data_objects::DataType::FLOAT;
    const GraphFixture fixture32(buildGraph(specFor(f32, ConvDirection::FORWARD)),
                                 deviceOf("gfx1250", 256, 32));
    const auto bound32 = matchesGraph(pack, fixture32.context());
    ASSERT_TRUE(bound32.has_value());
    const auto k32 = narrowKernel(
        ConvDirection::FORWARD, "f32", "wmma125_f32", 1, 3, "1x3x3s1", 64, "w64r1n4o2p3d0");
    EXPECT_TRUE(admits(f32, ConvDirection::FORWARD, k32, "gfx1250", 32));
    EXPECT_EQ(dispatchHandler(pack).workspaceBytes(fixture32.context(), *bound32, k32),
              size_t{32} * 40 * 4);
    EXPECT_FALSE(admits(f32, ConvDirection::FORWARD, k32, "gfx942", 64)) << "gfx1250 atom";

    // backward data and backward weights take the same atoms
    EXPECT_TRUE(admits(stem(),
                       ConvDirection::BACKWARD_DATA,
                       narrowKernel(ConvDirection::BACKWARD_DATA,
                                    "f16",
                                    "wmma125_f16",
                                    0,
                                    3,
                                    "1x3x3s2",
                                    32,
                                    "w64r1n4o2p3d0"),
                       "gfx1250",
                       32));
    EXPECT_TRUE(admits(stem(),
                       ConvDirection::BACKWARD_WEIGHTS,
                       wrwKernel("f16", "c", "wmma125_f16", 0, 3, "1x3x3", 2, "w32r2n4m1"),
                       "gfx1250",
                       32));
}

// ---------------------------------------------------------------------------
// Order: after the provider's other conv engines of each direction
// ---------------------------------------------------------------------------

std::ptrdiff_t position(const std::vector<int64_t>& ids, int64_t id)
{
    return std::find(ids.begin(), ids.end(), id) - ids.begin();
}

TEST(TestJitkcConvNarrowOrder, RanksAfterTheOtherConvEnginesAndBeforeTheNaiveFloor)
{
    const auto narrow = hipdnn_data_sdk::utilities::engineNameToId("jitkc:conv_narrow_fwd");
    const auto aot = hipdnn_data_sdk::utilities::engineNameToId("hipkernel:Gfx950ConvFwdAot");
    const auto naive = hipdnn_data_sdk::utilities::engineNameToId("jitkc:conv_naive_fwd");
    std::vector<int64_t> ids{naive, narrow, 0x41, aot};
    hip_kernel_provider::core::applyEngineOrderRules(ids);
    EXPECT_LT(position(ids, aot), position(ids, narrow));
    EXPECT_LT(position(ids, narrow), position(ids, naive));

    const auto narrowBwd = hipdnn_data_sdk::utilities::engineNameToId("jitkc:conv_narrow_bwd");
    const auto dgrad = hipdnn_data_sdk::utilities::engineNameToId("hipkernel:Gfx950ConvDgradAot");
    const auto naiveBwd = hipdnn_data_sdk::utilities::engineNameToId("jitkc:conv_naive_bwd");
    std::vector<int64_t> bwd{naiveBwd, narrowBwd, dgrad};
    hip_kernel_provider::core::applyEngineOrderRules(bwd);
    EXPECT_LT(position(bwd, dgrad), position(bwd, narrowBwd));
    EXPECT_LT(position(bwd, narrowBwd), position(bwd, naiveBwd));
}

} // namespace

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_JITKC
