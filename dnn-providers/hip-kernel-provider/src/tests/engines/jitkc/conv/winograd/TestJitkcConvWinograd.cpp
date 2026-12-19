// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_JITKC)

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <map>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include <hipdnn_data_sdk/utilities/EngineNames.hpp>

#include "core/ApplicabilityManager.hpp"
#include "engines/jitkc/conv/common/JitkcConvProblem.hpp"
#include "engines/jitkc/conv/common/JitkcConvTestGraphs.hpp"
#include "engines/jitkc/conv/winograd/JitkcConvWinograd.hpp"
#include "engines/kernel_ingestor_engine/packs/IngestorPackTestSupport.hpp"

/**
 * @file TestJitkcConvWinograd.cpp
 * @brief Host-only checks of jitkc:conv_winograd_{fwd,bwd}{,_bf16,_f43} (JitkcConvWinograd.hpp): the gate (one
 *        refusal per field), the forward form (backward data, stride-2 phases), the multipass plan (its launches,
 *        workspace, batch slicing under the engine's limit, the llc plan, the layout rule), and the engines'
 *        wiring against the real descriptors without compiling. No device.
 */
namespace
{

using namespace hip_kernel_provider::kernel_ingestor_engine;
using namespace hip_kernel_provider::kernel_ingestor_engine::testing;
using namespace hip_kernel_provider::kernel_ingestor_engine::testing::jitkc_conv_test;
using hipdnn_flatbuffers_sdk::data_objects::DataType;
using jitkc_conv::ConvDirection;
using jitkc_conv::ConvOperand;

/// A served shape: 3x3 padding 1, 16 in and 24 out channels on 14 x 14.
ConvShape servedShape(DataType dataType = DataType::FLOAT, bool channelsLast = false)
{
    ConvShape shape;
    shape.n = 2;
    shape.c = 16;
    shape.k = 24;
    shape.input = {14, 14};
    shape.filter = {3, 3};
    shape.prePadding = {1, 1};
    shape.postPadding = {1, 1};
    shape.channelsLast = channelsLast;
    shape.dataType = dataType;
    return shape;
}

std::optional<jitkc_conv::ConvProblem> parse(const ConvShape& shape, ConvDirection direction)
{
    const GraphFixture fixture(buildGraph(specFor(shape, direction)));
    return jitkc_conv::parseConvProblem(fixture.context(), direction);
}

hipdnn_plugin_sdk::ingestor::DeviceProperties deviceOf(const std::string& arch, int units = 64)
{
    auto properties = testDeviceProperties();
    properties.gcnArchName = arch;
    properties.multiProcessorCount = units;
    return properties;
}

jitkc_conv::WinogradConfig multipass(int m, const std::string& layout, bool llc = false)
{
    jitkc_conv::WinogradConfig config;
    config.variant = "multipass";
    config.m = m;
    config.layout = layout;
    config.llc = llc;
    config.gemmBm = 128;
    config.gemmBn = 64;
    config.gemmBk = 8;
    return config;
}

int64_t intOf(const jitkc_conv::ConvLaunch& launch, const std::string& name)
{
    const auto it = std::find_if(
        launch.ints.begin(), launch.ints.end(), [&](const auto& v) { return v.first == name; });
    return it == launch.ints.end() ? int64_t{-1} : it->second;
}

/// Sets an environment variable for the scope of the object.
class ScopedEnv
{
public:
    ScopedEnv(const char* name, const char* value)
        : _name(name)
    {
        // NOLINTNEXTLINE(concurrency-mt-unsafe) -- single-threaded test
        setenv(name, value, 1);
    }
    ~ScopedEnv()
    {
        // NOLINTNEXTLINE(concurrency-mt-unsafe) -- single-threaded test
        unsetenv(_name);
    }
    ScopedEnv(const ScopedEnv&) = delete;
    ScopedEnv& operator=(const ScopedEnv&) = delete;

private:
    const char* _name;
};

// ---------------------------------------------------------------------------
// Gate and forward form
// ---------------------------------------------------------------------------

TEST(TestJitkcConvWinogradGate, AdmitsTheServedShape)
{
    const auto problem = parse(servedShape(), ConvDirection::FORWARD);
    ASSERT_TRUE(problem.has_value());
    EXPECT_EQ(jitkc_conv::winogradGate(*problem), "");
}

TEST(TestJitkcConvWinogradGate, DeclinesEachFieldAlone)
{
    const auto declined = [](ConvShape shape) {
        const auto problem = parse(shape, ConvDirection::FORWARD);
        return !problem.has_value() || !jitkc_conv::winogradGate(*problem).empty();
    };
    {
        auto s = servedShape();
        s.filter = {3, 2};
        EXPECT_TRUE(declined(s));
    }
    {
        auto s = servedShape();
        s.dilation = {1, 2};
        s.postPadding = {1, 2};
        s.prePadding = {1, 2};
        EXPECT_TRUE(declined(s));
    }
    {
        auto s = servedShape();
        s.stride = {2, 1};
        EXPECT_TRUE(declined(s));
    }
    {
        auto s = servedShape();
        s.stride = {3, 3};
        EXPECT_TRUE(declined(s));
    }
    {
        auto s = servedShape();
        s.stride = {2, 2};
        EXPECT_FALSE(declined(s));
    }
    {
        auto s = servedShape();
        s.input = {14};
        s.filter = {3};
        s.prePadding = {1};
        s.postPadding = {1};
        s.stride = {1};
        s.dilation = {1};
        EXPECT_TRUE(declined(s)); // 1-D
    }
    {
        auto s = servedShape();
        s.input = {5, 14, 14};
        s.filter = {3, 3, 3};
        s.prePadding = {1, 1, 1};
        s.postPadding = {1, 1, 1};
        s.stride = {1, 1, 1};
        s.dilation = {1, 1, 1};
        EXPECT_TRUE(declined(s)); // 3-D
    }
}

TEST(TestJitkcConvWinogradForm, BackwardDataPadsTwoMinusPre)
{
    auto shape = servedShape();
    shape.prePadding = {0, 2};
    shape.postPadding = {0, 2};
    const auto problem = parse(shape, ConvDirection::BACKWARD_DATA);
    ASSERT_TRUE(problem.has_value());
    const auto f = jitkc_conv::winogradForm(*problem, "gfx942");
    EXPECT_FALSE(f.forward);
    EXPECT_EQ(f.ci, 24);
    EXPECT_EQ(f.co, 16);
    EXPECT_EQ(f.ph, 2);
    EXPECT_EQ(f.pw, 0);
    EXPECT_EQ(f.ho, 14);
    EXPECT_EQ(f.mode, 0);
}

TEST(TestJitkcConvWinogradForm, StrideTwoRunsByPhases)
{
    auto shape = servedShape();
    shape.stride = {2, 2};
    const auto fwd = parse(shape, ConvDirection::FORWARD);
    ASSERT_TRUE(fwd.has_value());
    const auto f = jitkc_conv::winogradForm(*fwd, "gfx942");
    EXPECT_EQ(f.mode, 1);
    EXPECT_EQ(f.ci, 4 * 16);
    EXPECT_EQ(f.hi, f.ho + 1);
    EXPECT_EQ(f.ph, 0);
    const auto bwd = parse(shape, ConvDirection::BACKWARD_DATA);
    ASSERT_TRUE(bwd.has_value());
    const auto b = jitkc_conv::winogradForm(*bwd, "gfx942");
    EXPECT_EQ(b.mode, 2);
    EXPECT_EQ(b.co, 4 * 16);
    EXPECT_EQ(b.ph, 1);
    EXPECT_EQ(b.ho, (14 - 1 + 1) / 2 + 1);
}

TEST(TestJitkcConvWinogradForm, ClassifiesTheActivationPair)
{
    const auto nchw = parse(servedShape(), ConvDirection::FORWARD);
    const auto nhwc = parse(servedShape(DataType::FLOAT, true), ConvDirection::FORWARD);
    ASSERT_TRUE(nchw.has_value() && nhwc.has_value());
    EXPECT_EQ(jitkc_conv::winogradForm(*nchw, "gfx942").activations,
              jitkc_conv::WinogradLayout::NCHW);
    EXPECT_EQ(jitkc_conv::winogradForm(*nhwc, "gfx942").activations,
              jitkc_conv::WinogradLayout::NHWC);
}

// ---------------------------------------------------------------------------
// Multipass plan
// ---------------------------------------------------------------------------

TEST(TestJitkcConvWinogradPlan, MultipassIsFourPassesOverOneSlice)
{
    const auto problem = parse(servedShape(DataType::HALF), ConvDirection::FORWARD);
    ASSERT_TRUE(problem.has_value());
    std::string why;
    const auto plan
        = jitkc_conv::winogradPlan(*problem, multipass(2, "nchw"), deviceOf("gfx942"), &why);
    ASSERT_EQ(plan.launches.size(), 4u) << why;
    EXPECT_EQ(plan.launches[0].label, "filter");
    EXPECT_EQ(std::get<std::string>(plan.launches[0].knobs.at("stage")), "filter");
    EXPECT_EQ(std::get<std::string>(plan.launches[1].knobs.at("stage")), "input");
    EXPECT_TRUE(plan.launches[2].knobs.empty()); // the UKD's own vector: the GEMM
    EXPECT_EQ(std::get<std::string>(plan.launches[3].knobs.at("stage")), "output");
    ASSERT_EQ(plan.epilogueLaunches.size(), 1u);
    EXPECT_EQ(plan.epilogueLaunches[0].launch, 3u);
    EXPECT_EQ(plan.epilogueLaunches[0].firstImage, 0);
    // 16 positions; 7 x 7 tiles an image; f16 operands, f32 products.
    ASSERT_EQ(plan.workspace.size(), 3u);
    EXPECT_EQ(plan.workspace[0].bytes, 16 * 24 * 16 * 2);
    EXPECT_EQ(plan.workspace[1].bytes, 16 * 16 * 49 * 2 * 2);
    EXPECT_EQ(plan.workspace[2].bytes, 16 * 24 * 49 * 2 * 4);
    const auto& gemm = plan.launches[2];
    EXPECT_EQ(intOf(gemm, "ni"), 2);
    EXPECT_EQ(intOf(gemm, "tiles"), 98);
    EXPECT_EQ(intOf(gemm, "th"), 7);
    EXPECT_EQ(intOf(gemm, "s_c"), 14 * 14);
    EXPECT_EQ(intOf(gemm, "f_k"), 16 * 9);
}

TEST(TestJitkcConvWinogradPlan, SlicesTheBatchUnderTheWorkspaceLimit)
{
    auto shape = servedShape();
    shape.n = 64;
    shape.input = {64, 64};
    const auto problem = parse(shape, ConvDirection::FORWARD);
    ASSERT_TRUE(problem.has_value());
    const ScopedEnv limit(jitkc_conv::WINOGRAD_WORKSPACE_ENV, "16"); // 16 MiB
    // V + M an image: 16 positions x 1024 tiles x (16 x 4 + 24 x 4) bytes = 2.5 MiB.
    const auto plan = jitkc_conv::winogradPlan(*problem, multipass(2, "nchw"), deviceOf("gfx942"));
    ASSERT_FALSE(plan.launches.empty());
    const auto images = intOf(plan.launches[1], "ni");
    EXPECT_EQ(images, 6);
    EXPECT_EQ(plan.launches.size(), 1u + 3u * ((64 + 5) / 6));
    // The second slice starts at image 6: its src / dst pointers move by six images.
    const auto& input = plan.launches[4];
    EXPECT_EQ(intOf(input, "n0"), 6);
    EXPECT_EQ(input.pointers[0].offsetBytes, 6 * 16 * 64 * 64 * 4);
    // The last slice holds the remainder.
    EXPECT_EQ(intOf(plan.launches[plan.launches.size() - 2], "ni"), 64 - 6 * 10);
    // Every output pass applies a fused epilogue; the kernels add n0 to the hook's n themselves.
    ASSERT_EQ(plan.epilogueLaunches.size(), size_t{(64 + 5) / 6});
    for(size_t i = 0; i < plan.epilogueLaunches.size(); ++i)
    {
        EXPECT_EQ(plan.epilogueLaunches[i].launch, 3 * i + 3);
        EXPECT_EQ(plan.epilogueLaunches[i].firstImage, 0);
    }
}

TEST(TestJitkcConvWinogradPlan, LlcPlanSlicesOrDeclines)
{
    auto shape = servedShape();
    shape.n = 8;
    const auto problem = parse(shape, ConvDirection::FORWARD);
    ASSERT_TRUE(problem.has_value());
    EXPECT_TRUE(jitkc_conv::winogradPlan(*problem, multipass(2, "nchw", true), deviceOf("gfx942"))
                    .launches.empty()); // no MALL table entry
    EXPECT_TRUE(jitkc_conv::winogradPlan(*problem, multipass(2, "nchw", true), deviceOf("gfx1201"))
                    .launches.empty()); // the 64 MiB cache holds the whole batch: no distinct plan
    const ScopedEnv llc(jitkc_conv::WINOGRAD_LLC_ENV, "100000");
    const auto plan
        = jitkc_conv::winogradPlan(*problem, multipass(2, "nchw", true), deviceOf("gfx942"));
    ASSERT_FALSE(plan.launches.empty());
    EXPECT_EQ(intOf(plan.launches[1], "ni"), 1);
}

TEST(TestJitkcConvWinogradPlan, LayoutRuleAndTileRule)
{
    const auto nhwc = parse(servedShape(DataType::FLOAT, true), ConvDirection::FORWARD);
    const auto nchw = parse(servedShape(), ConvDirection::FORWARD);
    ASSERT_TRUE(nhwc.has_value() && nchw.has_value());
    const auto dev = deviceOf("gfx942");
    EXPECT_FALSE(jitkc_conv::winogradPlan(*nhwc, multipass(2, "nhwc"), dev).launches.empty());
    EXPECT_TRUE(jitkc_conv::winogradPlan(*nhwc, multipass(2, "nchw"), dev).launches.empty());
    EXPECT_TRUE(jitkc_conv::winogradPlan(*nchw, multipass(2, "nhwc"), dev).launches.empty());
    EXPECT_TRUE(jitkc_conv::winogradPlan(*nchw, multipass(3, "nchw"), dev)
                    .launches.empty()); // F(3,2): stride 2
    EXPECT_FALSE(jitkc_conv::winogradPlan(*nchw, multipass(4, "nchw"), dev).launches.empty());
}

jitkc_conv::WinogradConfig persistent(const std::string& variant)
{
    jitkc_conv::WinogradConfig config;
    config.variant = variant;
    config.m = 2;
    config.layout = "nchw";
    if(variant == "fused")
    {
        config.bk = 64;
        config.bt = 32;
        config.ccv = 4;
        config.tm = 8;
        config.tn = 8;
    }
    else if(variant == "sreg")
    {
        config.bk = 16;
        config.bt = 64;
    }
    else if(variant == "wmma")
    {
        config.bk = 64;
        config.bt = 32;
        config.waves = 8;
    }
    else if(variant == "wreg")
    {
        config.bk = 32;
        config.bt = 32;
        config.waves = 8;
        config.bins = 4;
        config.f16math = 1;
    }
    else
    {
        config.catom = "mfma";
        config.mt = 2;
        config.nt = 2;
        config.kw = 1;
        config.f16math = 1;
    }
    return config;
}

TEST(TestJitkcConvWinogradPlan, PersistentVariantsRunTheFilterPassThenOneKernel)
{
    const auto problem = parse(servedShape(DataType::HALF), ConvDirection::FORWARD);
    ASSERT_TRUE(problem.has_value());
    for(const std::string variant : {"fused", "coop", "sreg", "wmma", "wreg"})
    {
        std::string why;
        const auto plan = jitkc_conv::winogradPlan(
            *problem, persistent(variant), deviceOf("gfx942", 304), &why);
        ASSERT_EQ(plan.launches.size(), 2u) << variant << ": " << why;
        EXPECT_EQ(std::get<std::string>(plan.launches[0].knobs.at("stage")), "filter");
        EXPECT_TRUE(plan.launches[1].knobs.empty());
        // The grid: min(items, units x blocks a unit); this problem has few items.
        EXPECT_GE(intOf(plan.launches[1], "pblocks"), 1);
        EXPECT_LE(intOf(plan.launches[1], "pblocks"), 608);
        ASSERT_EQ(plan.workspace.back().name, "u");
    }
    // fused U: G x 16 x ceil(C / 2) x K dwords (f16 channel pairs); sreg adds one K block.
    EXPECT_EQ(jitkc_conv::winogradPlan(*problem, persistent("fused"), deviceOf("gfx942", 304))
                  .workspace[0]
                  .bytes,
              16 * 8 * 24 * 4);
    EXPECT_EQ(jitkc_conv::winogradPlan(*problem, persistent("sreg"), deviceOf("gfx942", 304))
                  .workspace[0]
                  .bytes,
              16 * 8 * 24 * 4 + 16 * 4);
    // The 16-bin layout: 4 K waves by 2 tile waves, 16 x 2 tiles an item; U as the transform-row layout's.
    auto bins16 = persistent("coop");
    bins16.catom = "wmma";
    bins16.mt = 1;
    bins16.nt = 1;
    bins16.kw = 4;
    bins16.waves = 8;
    bins16.bins = 16;
    const auto plan16 = jitkc_conv::winogradPlan(*problem, bins16, deviceOf("gfx1201", 32));
    ASSERT_EQ(plan16.launches.size(), 2u);
    EXPECT_EQ(plan16.workspace[0].bytes, 16 * 32 * 16 * 2);
    // 2 x 7 x 7 tiles in blocks of 32, K 24 in one block: 4 items.
    EXPECT_EQ(intOf(plan16.launches[1], "pblocks"), 4);
    // wmma / wreg U: G x 16 bins x K x C rounded up to 16, f16.
    for(const std::string variant : {"wmma", "wreg"})
    {
        EXPECT_EQ(jitkc_conv::winogradPlan(*problem, persistent(variant), deviceOf("gfx1201", 32))
                      .workspace[0]
                      .bytes,
                  16 * 24 * 16 * 2)
            << variant;
        auto f32 = persistent(variant);
        f32.m = 3;
        EXPECT_TRUE(
            jitkc_conv::winogradPlan(*problem, f32, deviceOf("gfx1201", 32)).launches.empty())
            << variant << ": F(2,3) only";
    }
    // A device that reports no units: no persistent grid.
    EXPECT_TRUE(jitkc_conv::winogradPlan(*problem, persistent("fused"), deviceOf("gfx942", 0))
                    .launches.empty());
    // fused: a filter offset past 32 bits (the fix-up's direct sum) declines; one element less admits.
    auto wide = *problem;
    // K = 24; the packed C x 3 x 3 rest reaches 15 x 9 + 2 x 3 + 2.
    wide.wStrides[0] = (int64_t{2147483647} - (15 * 9 + 2 * 3 + 2)) / 23;
    std::string why;
    EXPECT_FALSE(jitkc_conv::winogradPlan(wide, persistent("fused"), deviceOf("gfx942", 304), &why)
                     .launches.empty())
        << why;
    wide.wStrides[0] += 1;
    EXPECT_TRUE(jitkc_conv::winogradPlan(wide, persistent("fused"), deviceOf("gfx942", 304), &why)
                    .launches.empty());
    EXPECT_EQ(why, "a filter offset past 32 bits");
}

TEST(TestJitkcConvWinogradPlan, Gfx1250MatrixChunkPadsU)
{
    // gfx1250's native atoms take 32 channels a step (16-bit 16x16x32): wmma / wreg U rows and coop's U units
    // pad the input channels to 32, not 16 (the original's matrixChunk).
    const auto problem = parse(servedShape(DataType::HALF), ConvDirection::FORWARD);
    ASSERT_TRUE(problem.has_value());
    for(const std::string variant : {"wmma", "wreg"})
    {
        std::string why;
        const auto plan = jitkc_conv::winogradPlan(
            *problem, persistent(variant), deviceOf("gfx1250", 32), &why);
        ASSERT_EQ(plan.launches.size(), 2u) << variant << ": " << why;
        EXPECT_EQ(plan.workspace[0].bytes, 16 * 24 * 32 * 2) << variant;
    }
    auto coop = persistent("coop");
    coop.catom = "wmma";
    std::string why;
    const auto plan = jitkc_conv::winogradPlan(*problem, coop, deviceOf("gfx1250", 32), &why);
    ASSERT_EQ(plan.launches.size(), 2u) << why;
    // G x 16 bins x K rounded up to 16 x C rounded up to 32, f16.
    EXPECT_EQ(plan.workspace[0].bytes, 16 * 32 * 32 * 2);
}

TEST(TestJitkcConvWinogradPlan, RowInputVariantsStageChannelsLastInput)
{
    const auto problem = parse(servedShape(DataType::HALF, true), ConvDirection::FORWARD);
    ASSERT_TRUE(problem.has_value());
    const auto plan
        = jitkc_conv::winogradPlan(*problem, persistent("coop"), deviceOf("gfx942", 304));
    ASSERT_EQ(plan.launches.size(), 3u);
    EXPECT_EQ(plan.launches[0].auxiliary, "conv_transpose");
    EXPECT_EQ(plan.workspace[0].name, "in");
    const auto& main = plan.launches[2];
    EXPECT_EQ(main.pointers[0].region, "in");
    EXPECT_EQ(intOf(main, "s_w"), 1);
    EXPECT_EQ(intOf(main, "s_c"), 14 * 14);
    // The fused kernel reads channels-last input through its strides: no staging.
    EXPECT_EQ(jitkc_conv::winogradPlan(*problem, persistent("fused"), deviceOf("gfx942", 304))
                  .launches.size(),
              2u);
}

// ---------------------------------------------------------------------------
// Backward weights
// ---------------------------------------------------------------------------

jitkc_conv::WinogradWrwConfig wrwConfig(int r, const std::string& atom)
{
    jitkc_conv::WinogradWrwConfig config;
    config.r = r;
    config.optype = "f32";
    config.atom = atom;
    config.gemmBm = 64;
    config.gemmBn = 64;
    config.gemmBk = 16;
    config.tm = 4;
    config.tn = 4;
    return config;
}

TEST(TestJitkcConvWinogradWrw, TransformsGemmThenTheDwPass)
{
    const auto problem = parse(servedShape(), ConvDirection::BACKWARD_WEIGHTS);
    ASSERT_TRUE(problem.has_value());
    std::string why;
    const auto plan
        = jitkc_conv::winogradWrwPlan(*problem, wrwConfig(2, "fma"), deviceOf("gfx942", 304), &why);
    ASSERT_EQ(plan.launches.size(), 4u) << why;
    EXPECT_EQ(std::get<std::string>(plan.launches[0].knobs.at("stage")), "x");
    EXPECT_EQ(std::get<std::string>(plan.launches[1].knobs.at("stage")), "dy");
    EXPECT_TRUE(plan.launches[2].knobs.empty());
    EXPECT_EQ(std::get<std::string>(plan.launches[3].knobs.at("stage")), "out");
    EXPECT_EQ(intOf(plan.launches[2], "accumulate"), 0);
    // 7 x 7 tiles an image, 2 images: 98 tiles padded to 128.
    EXPECT_EQ(intOf(plan.launches[2], "ldt"), 128);
    EXPECT_EQ(intOf(plan.launches[2], "split_tiles") % 64, 0);
    ASSERT_EQ(plan.workspace.size(), 3u);
    EXPECT_EQ(plan.workspace[0].bytes, 16 * 24 * 128 * 4);
    EXPECT_EQ(plan.workspace[1].bytes, 16 * 16 * 128 * 4);
}

TEST(TestJitkcConvWinogradWrw, StagesPackedChannelsLastOperands)
{
    const auto problem = parse(servedShape(DataType::HALF, true), ConvDirection::BACKWARD_WEIGHTS);
    ASSERT_TRUE(problem.has_value());
    std::string why;
    const auto plan
        = jitkc_conv::winogradWrwPlan(*problem, wrwConfig(2, "fma"), deviceOf("gfx942", 304), &why);
    // stage_x, x, stage_dy, dy, main, out.
    ASSERT_EQ(plan.launches.size(), 6u) << why;
    const auto& sx = plan.launches[0];
    EXPECT_EQ(sx.auxiliary, "conv_transpose");
    EXPECT_EQ(intOf(sx, "rows"), 14 * 14);
    EXPECT_EQ(intOf(sx, "cols"), 16);
    EXPECT_EQ(sx.pointers[1].region, "xs");
    const auto& x = plan.launches[1];
    EXPECT_EQ(std::get<std::string>(x.knobs.at("stage")), "x");
    EXPECT_EQ(x.pointers[0].region, "xs");
    EXPECT_EQ(intOf(x, "x_sc"), 14 * 14);
    EXPECT_EQ(intOf(x, "x_sw"), 1);
    EXPECT_EQ(plan.launches[2].auxiliary, "conv_transpose");
    EXPECT_EQ(intOf(plan.launches[2], "cols"), 24);
    EXPECT_EQ(plan.launches[3].pointers[1].region, "ys");
    EXPECT_EQ(intOf(plan.launches[3], "y_sk"), 14 * 14);
    // The dW pass's non-finite fix-up reads the graph's x and dy through their own strides.
    EXPECT_TRUE(plan.launches[5].pointers[0].region.empty());
    ASSERT_EQ(plan.workspace.size(), 5u);
    EXPECT_EQ(plan.workspace[3].bytes, 2 * 16 * 14 * 14 * 2);
    EXPECT_EQ(plan.workspace[4].bytes, 2 * 24 * 14 * 14 * 2);
    // Channels-first operands are read in place.
    EXPECT_EQ(jitkc_conv::winogradWrwPlan(
                  *parse(servedShape(DataType::HALF), ConvDirection::BACKWARD_WEIGHTS),
                  wrwConfig(2, "fma"),
                  deviceOf("gfx942", 304))
                  .launches.size(),
              4u);
}

TEST(TestJitkcConvWinogradWrw, SlicesAddOntoThePartials)
{
    auto shape = servedShape();
    shape.n = 16;
    shape.input = {64, 64};
    const auto problem = parse(shape, ConvDirection::BACKWARD_WEIGHTS);
    ASSERT_TRUE(problem.has_value());
    const ScopedEnv limit(jitkc_conv::WINOGRAD_WORKSPACE_ENV, "8");
    const auto plan
        = jitkc_conv::winogradWrwPlan(*problem, wrwConfig(2, "fma"), deviceOf("gfx942", 304));
    ASSERT_GT(plan.launches.size(), 4u);
    EXPECT_EQ(intOf(plan.launches[2], "accumulate"), 0);
    EXPECT_EQ(intOf(plan.launches[5], "accumulate"), 1);
    EXPECT_GT(plan.launches[3].pointers[0].offsetBytes, 0);
    EXPECT_EQ(std::get<std::string>(plan.launches.back().knobs.at("stage")), "out");
    // The dW pass sees the whole batch from image 0 (its non-finite fix-up sums over every image); its tiles stay
    // a slice's (ldt covers them).
    EXPECT_EQ(intOf(plan.launches.back(), "ni"), 16);
    EXPECT_EQ(plan.launches.back().pointers[0].offsetBytes, 0);
    EXPECT_LE(intOf(plan.launches.back(), "tiles"), intOf(plan.launches.back(), "ldt"));
}

TEST(TestJitkcConvWinogradWrw, Fp32F34NeedsTwoThousandFortyEightProducts)
{
    auto shape = servedShape();
    shape.input = {31, 33}; // 2046 products a dW element
    const auto below = parse(shape, ConvDirection::BACKWARD_WEIGHTS);
    ASSERT_TRUE(below.has_value());
    EXPECT_TRUE(jitkc_conv::winogradWrwPlan(*below, wrwConfig(4, "fma"), deviceOf("gfx942"))
                    .launches.empty());
    EXPECT_FALSE(jitkc_conv::winogradWrwPlan(*below, wrwConfig(2, "fma"), deviceOf("gfx942"))
                     .launches.empty());
    shape.input = {32, 32}; // 2048
    const auto at = parse(shape, ConvDirection::BACKWARD_WEIGHTS);
    ASSERT_TRUE(at.has_value());
    EXPECT_FALSE(
        jitkc_conv::winogradWrwPlan(*at, wrwConfig(4, "fma"), deviceOf("gfx942")).launches.empty());
}

// ---------------------------------------------------------------------------
// Engine wiring against the descriptors (no compile)
// ---------------------------------------------------------------------------

std::filesystem::path winogradDirectory()
{
#ifdef HKP_JITKC_ENGINES_DIR
    auto directory = (std::filesystem::path(HKP_JITKC_ENGINES_DIR) / "conv") / "winograd"
                     / "kernels" / "conv_winograd";
    if(std::filesystem::is_regular_file(directory / "conv_winograd_fwd.jitkcd.json"))
    {
        return directory;
    }
#endif
    return {};
}

hipdnn_plugin_sdk::ingestor::KernelDefinition winogradKernel(const std::string& engine,
                                                             const std::string& dtype,
                                                             const std::string& direction,
                                                             int64_t m,
                                                             const std::string& layout = "nchw")
{
    hipdnn_plugin_sdk::ingestor::KernelDefinition kernel;
    kernel.name = engine + "." + dtype;
    kernel.source.kind = hipdnn_plugin_sdk::ingestor::KernelSourceKind::JITKC;
    kernel.source.sourceFile = engine + ".jitkcd.json";
    kernel.metadata = {{"dtype", dtype},
                       {"direction", direction},
                       {"variant", std::string("multipass")},
                       {"m", m},
                       {"layout", layout},
                       {"llc", int64_t{0}},
                       {"gemm_bm", int64_t{128}},
                       {"gemm_bn", int64_t{64}},
                       {"gemm_bk", int64_t{8}},
                       {"bk", int64_t{0}},
                       {"bt", int64_t{0}},
                       {"ccv", int64_t{0}},
                       {"tm", int64_t{0}},
                       {"tn", int64_t{0}},
                       {"pf", int64_t{0}},
                       {"catom", std::string("none")},
                       {"mt", int64_t{0}},
                       {"nt", int64_t{0}},
                       {"kw", int64_t{0}},
                       {"f16math", int64_t{0}},
                       {"sb", int64_t{0}},
                       {"waves", int64_t{0}},
                       {"bins", int64_t{0}}};
    kernel.originDirectory = winogradDirectory();
    kernel.treeRoot = kernel.originDirectory.parent_path();
    return kernel;
}

PackSymbols packOf(const std::string& engine)
{
    // PackSymbols holds views: the names live as long as the process.
    static std::map<std::string, std::array<std::string, 5>> s_names;
    auto& n = s_names[engine];
    if(n[0].empty())
    {
        n = {"jitkc:" + engine,
             "jitkc." + engine + ".graph_match",
             "jitkc." + engine + ".kernel_match",
             "jitkc." + engine + ".score",
             "jitkc." + engine + ".dispatch"};
    }
    return {n[0],
            n[1],
            "",
            n[2],
            n[3],
            n[4],
            "jitkc_conv.x.uid",
            "jitkc_conv.w.uid",
            "jitkc_conv.y.uid"};
}

bool serves(const std::string& engine,
            const ConvShape& shape,
            ConvDirection direction,
            const hipdnn_plugin_sdk::ingestor::KernelDefinition& kernel)
{
    const GraphFixture fixture(buildGraph(specFor(shape, direction)), deviceOf("gfx942"));
    const auto pack = packOf(engine);
    const auto bound = matchesGraph(pack, fixture.context());
    return bound.has_value() && matchesKernel(pack, fixture.context(), kernel, *bound);
}

class TestJitkcConvWinogradEngine : public ::testing::Test
{
protected:
    void SetUp() override
    {
        if(winogradDirectory().empty())
        {
            GTEST_SKIP() << "the jitkc source tree is not beside this binary";
        }
    }
};

TEST_F(TestJitkcConvWinogradEngine, EachEngineServesItsDtypeAndTile)
{
    const auto fwd = ConvDirection::FORWARD;
    const auto bwd = ConvDirection::BACKWARD_DATA;
    EXPECT_TRUE(serves("conv_winograd_fwd",
                       servedShape(DataType::HALF),
                       fwd,
                       winogradKernel("conv_winograd_fwd", "f16", "fwd", 2)));
    EXPECT_TRUE(serves("conv_winograd_bwd",
                       servedShape(),
                       bwd,
                       winogradKernel("conv_winograd_bwd", "f32", "bwd", 2)));
    EXPECT_FALSE(serves("conv_winograd_fwd",
                        servedShape(DataType::BFLOAT16),
                        fwd,
                        winogradKernel("conv_winograd_fwd", "f16", "fwd", 2)));
    EXPECT_TRUE(serves("conv_winograd_fwd_bf16",
                       servedShape(DataType::BFLOAT16),
                       fwd,
                       winogradKernel("conv_winograd_fwd_bf16", "bf16", "fwd", 2)));
    EXPECT_TRUE(serves("conv_winograd_fwd_f43",
                       servedShape(),
                       fwd,
                       winogradKernel("conv_winograd_fwd_f43", "f32", "fwd", 4)));
    auto strided = servedShape();
    strided.stride = {2, 2};
    EXPECT_TRUE(serves(
        "conv_winograd_bwd", strided, bwd, winogradKernel("conv_winograd_bwd", "f32", "bwd", 3)));
    EXPECT_FALSE(serves(
        "conv_winograd_bwd", strided, bwd, winogradKernel("conv_winograd_bwd", "f32", "bwd", 2)));
}

TEST_F(TestJitkcConvWinogradEngine, WorkspaceIsThePlans)
{
    const auto shape = servedShape(DataType::HALF);
    const GraphFixture fixture(buildGraph(specFor(shape, ConvDirection::FORWARD)),
                               deviceOf("gfx942"));
    const auto pack = packOf("conv_winograd_fwd");
    const auto bound = matchesGraph(pack, fixture.context());
    ASSERT_TRUE(bound.has_value());
    const auto kernel = winogradKernel("conv_winograd_fwd", "f16", "fwd", 2);
    // u, v and m, each at a 256-byte multiple.
    const size_t u = 16 * 24 * 16 * 2;
    const size_t v = 16 * 16 * 98 * 2;
    const size_t m = 16 * 24 * 98 * 4;
    const auto up = [](size_t b) { return (b + 255) / 256 * 256; };
    EXPECT_EQ(dispatchHandler(pack).workspaceBytes(fixture.context(), *bound, kernel),
              up(u) + up(v) + m);
}

TEST(TestJitkcConvWinogradOrder, RanksBeforeTheNaiveFloor)
{
    const auto naive = hipdnn_data_sdk::utilities::engineNameToId("jitkc:conv_naive_fwd");
    const auto wino = hipdnn_data_sdk::utilities::engineNameToId("jitkc:conv_winograd_fwd");
    std::vector<int64_t> ids{naive, 0x41, wino};
    hip_kernel_provider::core::applyEngineOrderRules(ids);
    EXPECT_LT(std::find(ids.begin(), ids.end(), wino), std::find(ids.begin(), ids.end(), naive));
}

} // namespace

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_JITKC
