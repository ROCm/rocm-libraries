// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_JITKC)

#include <algorithm>
#include <array>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <limits>
#include <optional>
#include <set>
#include <string>
#include <variant>
#include <vector>

#include <gtest/gtest.h>

#include <hipdnn_data_sdk/utilities/EngineNames.hpp>

#include "core/ApplicabilityManager.hpp"
#include "engines/jitkc/conv/common/JitkcConvEngine.hpp"
#include "engines/jitkc/conv/common/JitkcConvPlan.hpp"
#include "engines/jitkc/conv/common/JitkcConvProblem.hpp"
#include "engines/jitkc/conv/common/JitkcConvTestGraphs.hpp"
#include "engines/jitkc/conv/winograd_nd/JitkcConvWinogradNd.hpp"
#include "engines/kernel_ingestor_engine/packs/IngestorPackTestSupport.hpp"

/**
 * @file TestJitkcConvWinogradNd.cpp
 * @brief Host-only checks of jitkc:conv_winograd_nd_fwd on a gfx1250 device description: the
 *        graphs it accepts (dilated 3x3 FLOAT forward, NCHW / NHWC / padded and mixed views,
 *        groups, both conv modes, one axis dilated), one mutation-checked refusal per field it
 *        gates (the same graph without the mutation is accepted, and the shared parse accepts the
 *        mutated one), the planner (residue classes and chunks that write every output once, the
 *        workspace of U plus one chunk, the limit, the chunk cap, overflow), the descriptor through
 *        the kernel matcher (no compile), the score and the order after the provider's other
 *        forward conv engines. Ports the cases of the hip kernel provider's
 *        TestConvWinogradNdProblem.cpp. No device is used.
 */
namespace
{

using namespace hip_kernel_provider::kernel_ingestor_engine;
using namespace hip_kernel_provider::kernel_ingestor_engine::testing;
using namespace hip_kernel_provider::kernel_ingestor_engine::testing::jitkc_conv_test;
using hipdnn_flatbuffers_sdk::data_objects::ConvMode;
using hipdnn_flatbuffers_sdk::data_objects::DataType;
using jitkc_conv::ConvDirection;
namespace nd = jitkc_conv;

PackSymbols ndPack()
{
    return {"jitkc:conv_winograd_nd_fwd",
            "jitkc.conv_winograd_nd_fwd.graph_match",
            "",
            "jitkc.conv_winograd_nd_fwd.kernel_match",
            "jitkc.conv_winograd_nd_fwd.score",
            "jitkc.conv_winograd_nd_fwd.dispatch",
            "jitkc_conv.x.uid",
            "jitkc_conv.w.uid",
            "jitkc_conv.y.uid"};
}

hipdnn_plugin_sdk::ingestor::DeviceProperties deviceOf(const std::string& arch)
{
    auto properties = testDeviceProperties();
    properties.gcnArchName = arch;
    properties.multiProcessorCount = 256;
    properties.warpSize = arch.rfind("gfx9", 0) == 0 ? 64 : 32;
    return properties;
}

/// The original's test shape: 6 -> 10 channels in 2 groups on 17 x 19, padding (2, 4), dilation
/// (2, 4): the output keeps the input's extents.
ConvShape ndShape(bool channelsLast = false)
{
    ConvShape s;
    s.n = 1;
    s.c = 6;
    s.k = 10;
    s.groups = 2;
    s.input = {17, 19};
    s.filter = {3, 3};
    s.prePadding = {2, 4};
    s.postPadding = {2, 4};
    s.dilation = {2, 4};
    s.stride = {1, 1};
    s.channelsLast = channelsLast;
    s.dataType = DataType::FLOAT;
    return s;
}

bool accepts(const ConvGraphSpec& spec, const std::string& arch = "gfx1250")
{
    const GraphFixture fixture(buildGraph(spec), deviceOf(arch));
    return matchesGraph(ndPack(), fixture.context()).has_value();
}

std::optional<jitkc_conv::ConvProblem> problemOf(const ConvGraphSpec& spec)
{
    const GraphFixture fixture(buildGraph(spec), deviceOf("gfx1250"));
    return jitkc_conv::parseConvProblem(fixture.context(), ConvDirection::FORWARD);
}

std::filesystem::path ndDirectory()
{
#ifdef HKP_JITKC_ENGINES_DIR
    auto directory = (std::filesystem::path(HKP_JITKC_ENGINES_DIR) / "conv") / "winograd_nd"
                     / "kernels" / "conv_winograd_nd";
    if(std::filesystem::is_regular_file(directory / "conv_winograd_nd_fwd.jitkcd.json"))
    {
        return directory;
    }
#endif
    return {};
}

hipdnn_plugin_sdk::ingestor::KernelDefinition
    ndKernel(int64_t bm, int64_t chunk, const std::string& dtype = "f32")
{
    hipdnn_plugin_sdk::ingestor::KernelDefinition kernel;
    kernel.name = "conv_winograd_nd_fwd." + dtype + ".m" + std::to_string(bm) + ".chunk"
                  + std::to_string(chunk);
    kernel.source.kind = hipdnn_plugin_sdk::ingestor::KernelSourceKind::JITKC;
    kernel.source.sourceFile = "conv_winograd_nd_fwd.jitkcd.json";
    kernel.metadata = {{"dtype", dtype}, {"gemm_bm", bm}, {"chunk", chunk}};
    kernel.originDirectory = ndDirectory();
    kernel.treeRoot = kernel.originDirectory.parent_path();
    return kernel;
}

nd::WinogradNdConfig config(int64_t bm, int64_t chunk)
{
    nd::WinogradNdConfig c;
    c.gemmBm = bm;
    c.chunk = chunk;
    return c;
}

std::optional<int64_t> intOf(const nd::ConvLaunch& launch, const std::string& name)
{
    for(const auto& [key, value] : launch.ints)
    {
        if(key == name)
        {
            return value;
        }
    }
    return std::nullopt;
}

// ---------------------------------------------------------------------------
// Graphs: accepted, and one mutation-checked refusal per gated field
// ---------------------------------------------------------------------------

TEST(TestJitkcConvWinogradNdAdmits, DilatedLayersInBothLayoutsGroupsAndModes)
{
    for(const bool cl : {false, true})
    {
        for(const auto mode : {ConvMode::CROSS_CORRELATION, ConvMode::CONVOLUTION})
        {
            for(const auto& dilation : {std::vector<int64_t>{2, 4},
                                        std::vector<int64_t>{4, 2},
                                        std::vector<int64_t>{2, 1},
                                        std::vector<int64_t>{1, 3},
                                        std::vector<int64_t>{24, 36}})
            {
                auto shape = ndShape(cl);
                shape.mode = mode;
                shape.dilation = dilation;
                shape.prePadding = {dilation[0] + 1, dilation[1] - 1};
                shape.postPadding = {dilation[0] - 1, dilation[1] + 1};
                EXPECT_TRUE(accepts(specFor(shape, ConvDirection::FORWARD)))
                    << "dilation " << dilation[0] << "x" << dilation[1] << " cl " << cl;
            }
        }
    }
}

TEST(TestJitkcConvWinogradNdAdmits, PaddedAndMixedViewsAndAnOverlappingInput)
{
    auto spec = specFor(ndShape(), ConvDirection::FORWARD);
    spec.y.strides = packedStrides(spec.y.dims, true);
    for(auto& stride : spec.x.strides)
    {
        stride *= 2;
    }
    EXPECT_TRUE(accepts(spec));
    // The original refuses an input view whose elements overlap. The kernels only read x, so the
    // port serves it (DESIGN.md, "Differences from the original").
    spec.x.strides.back() = spec.x.strides[spec.x.strides.size() - 2];
    EXPECT_TRUE(accepts(spec));
    // A written tensor whose elements overlap is refused by the shared parse.
    auto overlapping = specFor(ndShape(), ConvDirection::FORWARD);
    overlapping.y.strides.back() = overlapping.y.strides[overlapping.y.strides.size() - 2];
    EXPECT_FALSE(problemOf(overlapping).has_value());
    EXPECT_FALSE(accepts(overlapping));
}

struct Refusal
{
    std::string name;
    std::function<void(ConvShape&)> shape;
    std::string arch = "gfx1250";
};

std::vector<Refusal> refusals()
{
    return {
        {"ArchGfx942", [](ConvShape&) {}, "gfx942"},
        {"ArchGfx950", [](ConvShape&) {}, "gfx950"},
        {"ArchGfx1201", [](ConvShape&) {}, "gfx1201"},
        {"ArchGfx1151", [](ConvShape&) {}, "gfx1151"},
        {"Rank3",
         [](ConvShape& s) {
             s.input = {5, 7, 9};
             s.filter = {3, 3, 3};
             s.prePadding = {2, 2, 4};
             s.postPadding = {2, 2, 4};
             s.dilation = {2, 2, 4};
             s.stride = {1, 1, 1};
         }},
        {"Rank1",
         [](ConvShape& s) {
             s.input = {19};
             s.filter = {3};
             s.prePadding = {4};
             s.postPadding = {4};
             s.dilation = {4};
             s.stride = {1};
         }},
        {"Half", [](ConvShape& s) { s.dataType = DataType::HALF; }},
        {"BFloat16", [](ConvShape& s) { s.dataType = DataType::BFLOAT16; }},
        {"UnitDilation",
         [](ConvShape& s) {
             s.dilation = {1, 1};
             s.prePadding = {1, 1};
             s.postPadding = {1, 1};
         }},
        {"StrideH", [](ConvShape& s) { s.stride = {2, 1}; }},
        {"StrideW", [](ConvShape& s) { s.stride = {1, 2}; }},
        {"FilterHeight",
         [](ConvShape& s) {
             s.filter = {5, 3};
             s.prePadding = {4, 4};
             s.postPadding = {4, 4};
         }},
        {"FilterWidth",
         [](ConvShape& s) {
             s.filter = {3, 1};
             s.prePadding = {2, 0};
             s.postPadding = {2, 0};
         }},
        {"Groups",
         [](ConvShape& s) {
             s.groups = 4096;
             s.c = 4096;
             s.k = 4096;
         }},
        {"ChannelsNear2To31",
         [](ConvShape& s) {
             s.groups = 1;
             s.c = std::numeric_limits<int32_t>::max() - 64;
             s.k = 2;
         }},
        {"SizePast32Bits", [](ConvShape& s) { s.n = int64_t{1} << 31; }},
    };
}

TEST(TestJitkcConvWinogradNdRefuses, OneFieldAtATime)
{
    for(const bool cl : {false, true})
    {
        for(const auto& refusal : refusals())
        {
            SCOPED_TRACE(refusal.name);
            auto shape = ndShape(cl);
            ASSERT_TRUE(accepts(specFor(shape, ConvDirection::FORWARD)));
            refusal.shape(shape);
            const auto spec = specFor(shape, ConvDirection::FORWARD);
            // The shared parse accepts the graph: the refusal is this engine's.
            ASSERT_TRUE(problemOf(spec).has_value());
            EXPECT_FALSE(accepts(spec, refusal.arch));
        }
    }
}

TEST(TestJitkcConvWinogradNdRefuses, BackwardGraphsHaveNoNdEngine)
{
    // The engine is forward only: a backward graph is not a forward graph to its parse.
    for(const auto direction : {ConvDirection::BACKWARD_DATA, ConvDirection::BACKWARD_WEIGHTS})
    {
        const GraphFixture fixture(buildGraph(specFor(ndShape(), direction)), deviceOf("gfx1250"));
        ASSERT_TRUE(jitkc_conv::parseConvProblem(fixture.context(), direction).has_value());
        EXPECT_FALSE(matchesGraph(ndPack(), fixture.context()).has_value());
    }
}

// ---------------------------------------------------------------------------
// The planner
// ---------------------------------------------------------------------------

TEST(TestJitkcConvWinogradNdPlan, ResidueClassesAndChunksWriteEveryOutputOnceAndEachFuses)
{
    for(const int64_t chunk : {int64_t{3}, int64_t{256}, int64_t{4096}})
    {
        SCOPED_TRACE(chunk);
        for(const int64_t n : {int64_t{1}, int64_t{3}})
        {
            auto shape = ndShape();
            shape.n = n;
            const auto problem = problemOf(specFor(shape, ConvDirection::FORWARD));
            ASSERT_TRUE(problem.has_value());
            const auto tiling = nd::winogradNdTiling(*problem);
            ASSERT_TRUE(tiling.has_value());
            EXPECT_EQ(tiling->rh, 2);
            EXPECT_EQ(tiling->rw, 4);
            const auto plan = nd::winogradNdPlan(*problem, config(64, chunk), 16384);
            ASSERT_FALSE(plan.launches.empty());
            const auto layout = nd::carveWorkspace(plan.workspace);
            ASSERT_TRUE(layout.has_value());
            EXPECT_LE(layout->totalBytes, 16384);
            EXPECT_EQ(nd::checkPlan(plan, int64_t{1} << 30), "");
            ASSERT_EQ(plan.launches.front().label, "filter");
            ASSERT_EQ((plan.launches.size() - 1) % 3, 0u);
            // A fused epilogue runs on every chunk's output launch, at the graph's own image numbering.
            ASSERT_EQ(plan.epilogueLaunches.size(), (plan.launches.size() - 1) / 3);
            for(size_t e = 0; e < plan.epilogueLaunches.size(); ++e)
            {
                EXPECT_EQ(plan.epilogueLaunches[e].launch, 3 + 3 * e);
                EXPECT_EQ(plan.epilogueLaunches[e].firstImage, 0);
                EXPECT_FALSE(plan.epilogueLaunches[e].hook.has_value());
            }
            std::set<std::array<int64_t, 3>> writes;
            int64_t next = 0;
            for(size_t i = 1; i < plan.launches.size(); i += 3)
            {
                const auto& input = plan.launches[i];
                const auto& gemm = plan.launches[i + 1];
                const auto& output = plan.launches[i + 2];
                EXPECT_EQ(std::get<std::string>(input.knobs.at("stage")), "input");
                EXPECT_TRUE(gemm.knobs.empty()); // the UKD's own (main) kernel
                EXPECT_EQ(std::get<std::string>(output.knobs.at("stage")), "output");
                const auto n0 = intOf(input, "n0");
                const auto r0 = intOf(input, "r0");
                const auto tiles = intOf(input, "tiles");
                ASSERT_TRUE(n0 && r0 && tiles);
                EXPECT_LE(*tiles, chunk);
                EXPECT_EQ(*n0 * tiling->perImage + *r0, next);
                for(const auto* other : {&gemm, &output})
                {
                    EXPECT_EQ(intOf(*other, "n0"), n0);
                    EXPECT_EQ(intOf(*other, "r0"), r0);
                    EXPECT_EQ(intOf(*other, "tiles"), tiles);
                }
                // The kernel's decomposition (tile_origin), per tile of the chunk.
                for(int64_t t = 0; t < *tiles; ++t)
                {
                    const int64_t q = *r0 + t;
                    const int64_t image = *n0 + q / tiling->perImage;
                    const int64_t rem = q % tiling->perImage;
                    const int64_t qh = rem / tiling->atw;
                    const int64_t qw = rem % tiling->atw;
                    const int64_t oh
                        = qh % tiling->rh + 2 * problem->dilation[1] * (qh / tiling->rh);
                    const int64_t ow
                        = qw % tiling->rw + 2 * problem->dilation[2] * (qw / tiling->rw);
                    for(int64_t i2 = 0; i2 < 2; ++i2)
                    {
                        for(int64_t j2 = 0; j2 < 2; ++j2)
                        {
                            const std::array<int64_t, 3> pos{image,
                                                             oh + i2 * problem->dilation[1],
                                                             ow + j2 * problem->dilation[2]};
                            if(pos[1] < problem->out[1] && pos[2] < problem->out[2])
                            {
                                EXPECT_TRUE(writes.insert(pos).second)
                                    << pos[0] << " " << pos[1] << " " << pos[2];
                            }
                        }
                    }
                }
                next += *tiles;
            }
            EXPECT_EQ(next, tiling->total);
            EXPECT_EQ(static_cast<int64_t>(writes.size()),
                      problem->n * problem->out[1] * problem->out[2]);
        }
    }
}

TEST(TestJitkcConvWinogradNdPlan, WorkspaceIsTheFilterAndOneChunk)
{
    auto shape = ndShape();
    shape.n = 4;
    const auto problem = problemOf(specFor(shape, ConvDirection::FORWARD));
    ASSERT_TRUE(problem.has_value());
    const auto tiling = nd::winogradNdTiling(*problem);
    ASSERT_TRUE(tiling.has_value());
    for(const int64_t chunk : {int64_t{256}, int64_t{4096}})
    {
        const auto plan = nd::winogradNdPlan(*problem, config(128, chunk));
        ASSERT_FALSE(plan.launches.empty());
        const int64_t tiles = std::min(chunk, tiling->total);
        ASSERT_EQ(plan.workspace.size(), 3u);
        EXPECT_EQ(plan.workspace[0].bytes, 2 * 16 * 5 * 3 * 4); // G 16 K/G C/G f32
        EXPECT_EQ(plan.workspace[1].bytes, 6 * 16 * tiles * 4); // C 16 tiles
        EXPECT_EQ(plan.workspace[2].bytes, 10 * 16 * tiles * 4); // K 16 tiles
        EXPECT_EQ(plan.launches.size(),
                  1 + 3 * static_cast<size_t>((tiling->total + tiles - 1) / tiles));
    }

    // The handler's workspace query is the carved plan.
    const GraphFixture fixture(buildGraph(specFor(shape, ConvDirection::FORWARD)),
                               deviceOf("gfx1250"));
    const auto bound = matchesGraph(ndPack(), fixture.context());
    ASSERT_TRUE(bound.has_value());
    const auto plan = nd::winogradNdPlan(*problem, config(64, 256));
    const auto layout = nd::carveWorkspace(plan.workspace);
    ASSERT_TRUE(layout.has_value());
    EXPECT_EQ(
        dispatchHandler(ndPack()).workspaceBytes(fixture.context(), *bound, ndKernel(64, 256)),
        static_cast<size_t>(layout->totalBytes));
}

TEST(TestJitkcConvWinogradNdPlan, FilterMustFitTheLimitAndTileProductsMustNotOverflow)
{
    const auto problem = problemOf(specFor(ndShape(), ConvDirection::FORWARD));
    ASSERT_TRUE(problem.has_value());
    std::string why;
    EXPECT_TRUE(nd::winogradNdPlan(*problem, config(64, 4096), 512, &why).launches.empty());
    EXPECT_FALSE(why.empty());
    // U (1920 bytes) fits, one tile's V and M (1024 bytes) does not.
    EXPECT_TRUE(nd::winogradNdPlan(*problem, config(64, 4096), 2304 + 512).launches.empty());
    EXPECT_FALSE(
        nd::winogradNdPlan(*problem, config(64, 4096), 2304 + 512 + 1024).launches.empty());
    auto huge = *problem;
    huge.n = std::numeric_limits<int64_t>::max();
    EXPECT_FALSE(nd::winogradNdTiling(huge).has_value());
    EXPECT_TRUE(nd::winogradNdPlan(huge, config(64, 4096)).launches.empty());
}

TEST(TestJitkcConvWinogradNdPlan, RefusesConfigsOutsideTheCatalog)
{
    const auto problem = problemOf(specFor(ndShape(), ConvDirection::FORWARD));
    ASSERT_TRUE(problem.has_value());
    EXPECT_FALSE(nd::winogradNdPlan(*problem, config(64, 256)).launches.empty());
    EXPECT_FALSE(nd::winogradNdPlan(*problem, config(128, 4096)).launches.empty());
    EXPECT_TRUE(nd::winogradNdPlan(*problem, config(32, 256)).launches.empty());
    EXPECT_TRUE(nd::winogradNdPlan(*problem, config(256, 256)).launches.empty());
    EXPECT_TRUE(nd::winogradNdPlan(*problem, config(64, 0)).launches.empty());
    auto half = config(64, 256);
    half.dtype = "f16";
    EXPECT_TRUE(nd::winogradNdPlan(*problem, half).launches.empty());
    // Metadata: every field is required.
    EXPECT_TRUE(nd::winogradNdConfigOf(ndKernel(64, 256)).has_value());
    for(const char* field : {"dtype", "gemm_bm", "chunk"})
    {
        auto kernel = ndKernel(64, 256);
        kernel.metadata.erase(field);
        EXPECT_FALSE(nd::winogradNdConfigOf(kernel).has_value()) << field;
    }
}

TEST(TestJitkcConvWinogradNdPlan, TheChunkCapDeclinesOnlyTheSmallChunk)
{
    // 32 images of 256 x 256 outputs at dilation 2: 16384 tiles an image, 524288 in all: 2048
    // chunks of 256 tiles (past the cap) or 128 of 4096.
    auto shape = ndShape();
    shape.n = 32;
    shape.c = 4;
    shape.k = 4;
    shape.groups = 1;
    shape.input = {256, 256};
    shape.dilation = {2, 2};
    shape.prePadding = {2, 2};
    shape.postPadding = {2, 2};
    const auto problem = problemOf(specFor(shape, ConvDirection::FORWARD));
    ASSERT_TRUE(problem.has_value());
    const auto tiling = nd::winogradNdTiling(*problem);
    ASSERT_TRUE(tiling.has_value());
    ASSERT_GT(tiling->total / 256, nd::WINOGRAD_ND_MAX_CHUNKS);
    ASSERT_LE((tiling->total + 4095) / 4096, nd::WINOGRAD_ND_MAX_CHUNKS);
    std::string why;
    EXPECT_TRUE(nd::winogradNdPlan(*problem, config(64, 256), nd::WINOGRAD_ND_WORKSPACE_LIMIT, &why)
                    .launches.empty());
    EXPECT_NE(why.find("chunks"), std::string::npos) << why;
    EXPECT_FALSE(nd::winogradNdPlan(*problem, config(64, 4096)).launches.empty());
}

// ---------------------------------------------------------------------------
// Kernel matcher against the real descriptor (no compile), score and order
// ---------------------------------------------------------------------------

bool kernelServes(const ConvShape& shape,
                  const hipdnn_plugin_sdk::ingestor::KernelDefinition& kernel,
                  const std::string& arch = "gfx1250")
{
    const GraphFixture fixture(buildGraph(specFor(shape, ConvDirection::FORWARD)), deviceOf(arch));
    const auto bound = matchesGraph(ndPack(), fixture.context());
    return bound.has_value() && matchesKernel(ndPack(), fixture.context(), kernel, *bound);
}

TEST(TestJitkcConvWinogradNdKernel, TheCatalogServesOnGfx1250)
{
    if(ndDirectory().empty())
    {
        GTEST_SKIP() << "the jitkc source tree is not beside this binary";
    }
    for(const bool cl : {false, true})
    {
        for(const int64_t bm : {int64_t{64}, int64_t{128}})
        {
            for(const int64_t chunk : {int64_t{256}, int64_t{4096}})
            {
                EXPECT_TRUE(kernelServes(ndShape(cl), ndKernel(bm, chunk)))
                    << bm << " " << chunk << " cl " << cl;
                EXPECT_FALSE(kernelServes(ndShape(cl), ndKernel(bm, chunk), "gfx1201"));
            }
        }
    }
    // A knob value outside the descriptor's domain, and a dtype other than the graph's.
    EXPECT_FALSE(kernelServes(ndShape(), ndKernel(32, 256)));
    EXPECT_FALSE(kernelServes(ndShape(), ndKernel(64, 512)));
    EXPECT_FALSE(kernelServes(ndShape(), ndKernel(64, 256, "f16")));
}

TEST(TestJitkcConvWinogradNdEngine, ScoresTheOriginalsOrder)
{
    const GraphFixture fixture(buildGraph(specFor(ndShape(), ConvDirection::FORWARD)),
                               deviceOf("gfx1250"));
    const auto pack = ndPack();
    const double m64c256 = scoreKernel(pack, fixture.context(), ndKernel(64, 256));
    const double m64c4096 = scoreKernel(pack, fixture.context(), ndKernel(64, 4096));
    const double m128c256 = scoreKernel(pack, fixture.context(), ndKernel(128, 256));
    const double m128c4096 = scoreKernel(pack, fixture.context(), ndKernel(128, 4096));
    EXPECT_GT(m64c256, m64c4096);
    EXPECT_GT(m64c4096, m128c256);
    EXPECT_GT(m128c256, m128c4096);
    EXPECT_GT(m128c4096, 0.0);
}

std::ptrdiff_t position(const std::vector<int64_t>& ids, int64_t id)
{
    return std::find(ids.begin(), ids.end(), id) - ids.begin();
}

TEST(TestJitkcConvWinogradNdOrder, RanksAfterTheOtherEnginesAndBeforeTheFloor)
{
    using hipdnn_data_sdk::utilities::engineNameToId;
    const auto engine = engineNameToId("jitkc:conv_winograd_nd_fwd");
    const auto floor = engineNameToId("jitkc:conv_naive_fwd");
    const auto aot = engineNameToId("hipkernel:Gfx950ConvFwdAot");
    std::vector<int64_t> ids{floor, engine, 0x41, aot};
    hip_kernel_provider::core::applyEngineOrderRules(ids);
    EXPECT_LT(position(ids, aot), position(ids, engine));
    EXPECT_LT(position(ids, engine), position(ids, floor));
}

} // namespace

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_JITKC
