// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_JITKC)

#include <algorithm>
#include <array>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <map>
#include <optional>
#include <string>
#include <variant>
#include <vector>

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include <hipdnn_data_sdk/utilities/EngineNames.hpp>

#include "core/ApplicabilityManager.hpp"
#include "engines/jitkc/conv/common/JitkcConvProblem.hpp"
#include "engines/jitkc/conv/common/JitkcConvTestGraphs.hpp"
#include "engines/jitkc/conv/common/JitkcConvTestTree.hpp"
#include "engines/jitkc/conv/direct/JitkcConvDirect.hpp"
#include "engines/kernel_ingestor_engine/packs/IngestorPackTestSupport.hpp"

/**
 * @file TestJitkcConvDirect.cpp
 * @brief Host-only checks of jitkc:conv_direct_{fwd,bwd}{,_tf32}: the gates (one refusal per gated field),
 *        the forward form of backward data, the planner ported from the HIP engine (halo bound, depth split,
 *        run tiles, the K2_LARGE switch at the exact byte, windows), the launch list and workspace (staging
 *        transposes and copies, the weight format, the three-bf16 split), the kernel matcher against the real
 *        descriptors' catalog entries (without compiling), and the order after the provider's other conv
 *        engines. No device is used.
 */
namespace
{

using namespace hip_kernel_provider::kernel_ingestor_engine;
using namespace hip_kernel_provider::kernel_ingestor_engine::testing;
using namespace hip_kernel_provider::kernel_ingestor_engine::testing::jitkc_conv_test;
using namespace hip_kernel_provider::kernel_ingestor_engine::testing::jitkc_conv_tree_test;
using hipdnn_flatbuffers_sdk::data_objects::DataType;
using jitkc_conv::ConvDirection;
using jitkc_conv::DirectConfig;
using jitkc_conv::parseConvProblem;

std::optional<jitkc_conv::ConvProblem> parse(const ConvShape& shape, ConvDirection direction)
{
    const GraphFixture fixture(buildGraph(specFor(shape, direction)));
    return parseConvProblem(fixture.context(), direction);
}

ConvShape shape2d(int64_t c, int64_t k, std::vector<int64_t> input, std::vector<int64_t> filter)
{
    ConvShape shape;
    shape.n = 2;
    shape.c = c;
    shape.k = k;
    shape.input = std::move(input);
    shape.filter = filter;
    shape.prePadding.assign(filter.size(), 0);
    shape.postPadding.assign(filter.size(), 0);
    for(size_t axis = 0; axis < filter.size(); ++axis)
    {
        shape.prePadding[axis] = filter[axis] / 2;
        shape.postPadding[axis] = filter[axis] / 2;
    }
    shape.stride.assign(filter.size(), 1);
    shape.dilation.assign(filter.size(), 1);
    shape.channelsLast = true;
    shape.dataType = DataType::HALF;
    return shape;
}

DirectConfig mmaConfig()
{
    DirectConfig c;
    c.kind = "mma";
    c.atom = "mfma16";
    c.dtype = "f16";
    c.xt = "f16";
    c.kd = 1;
    c.r = 3;
    c.s = 3;
    c.bm = 128;
    c.bn = 64;
    c.bc = 32;
    c.wm = 2;
    c.wn = 2;
    c.vec = 8;
    c.ring = 1;
    return c;
}

// ---------------------------------------------------------------------------
// Gates
// ---------------------------------------------------------------------------

TEST(TestJitkcConvDirectGates, AcceptsForwardAndBackwardDataOfEveryInstantiatedFilter)
{
    for(const auto& f : jitkc_conv::DIRECT_FILTERS)
    {
        const auto shape = f[0] == 1 ? shape2d(16, 24, {13, 15}, {f[1], f[2]})
                                     : shape2d(16, 24, {7, 9, 11}, {f[0], f[1], f[2]});
        for(const auto direction : {ConvDirection::FORWARD, ConvDirection::BACKWARD_DATA})
        {
            const auto problem = parse(shape, direction);
            ASSERT_TRUE(problem.has_value());
            EXPECT_EQ(jitkc_conv::directAdmits(*problem), "") << f[0] << "x" << f[1] << "x" << f[2];
        }
    }
}

TEST(TestJitkcConvDirectGates, RefusesOneFieldAtATime)
{
    const auto base = shape2d(16, 24, {13, 15}, {3, 3});
    struct Refusal
    {
        std::string what;
        ConvShape shape;
        ConvDirection direction = ConvDirection::FORWARD;
    };
    std::vector<Refusal> refusals;
    refusals.reserve(6);
    refusals.push_back({"backward weights", base, ConvDirection::BACKWARD_WEIGHTS});
    auto grouped = base;
    grouped.groups = 2;
    refusals.push_back({"groups", grouped});
    auto strided = base;
    strided.stride = {1, 2};
    refusals.push_back({"stride", strided});
    auto dilated = base;
    dilated.dilation = {2, 1};
    refusals.push_back({"dilation", dilated});
    auto filter = base;
    filter.filter = {3, 2};
    refusals.push_back({"filter", filter});
    auto oneD = base;
    oneD.input = {15};
    oneD.filter = {2}; // not a line tile's width (3, 5, 7, 11)
    oneD.prePadding = {0};
    oneD.postPadding = {1};
    oneD.stride = {1};
    oneD.dilation = {1};
    refusals.push_back({"1-D", oneD});
    for(const auto& r : refusals)
    {
        const auto problem = parse(r.shape, r.direction);
        ASSERT_TRUE(problem.has_value()) << r.what;
        EXPECT_NE(jitkc_conv::directAdmits(*problem), "") << r.what;
    }
    // A dilation on an axis the filter does not span changes nothing.
    auto line = base;
    line.filter = {1, 7};
    line.prePadding = {0, 3};
    line.postPadding = {0, 3};
    line.dilation = {4, 1};
    const auto problem = parse(line, ConvDirection::FORWARD);
    ASSERT_TRUE(problem.has_value());
    EXPECT_EQ(jitkc_conv::directAdmits(*problem), "");
}

// ---------------------------------------------------------------------------
// The forward form
// ---------------------------------------------------------------------------

TEST(TestJitkcConvDirectForm, BackwardDataIsTheForwardConvolutionOfDyWithReachLessPadding)
{
    auto shape = shape2d(16, 24, {7, 9, 11}, {3, 3, 3});
    shape.prePadding = {0, 1, 2};
    shape.postPadding = {2, 1, 0};
    const auto fwd = parse(shape, ConvDirection::FORWARD);
    const auto bwd = parse(shape, ConvDirection::BACKWARD_DATA);
    ASSERT_TRUE(fwd.has_value() && bwd.has_value());
    const auto f = jitkc_conv::directFormOf(*fwd);
    const auto b = jitkc_conv::directFormOf(*bwd);
    EXPECT_EQ(f.c, 16);
    EXPECT_EQ(f.k, 24);
    EXPECT_EQ(b.c, 24);
    EXPECT_EQ(b.k, 16);
    EXPECT_EQ(b.di, f.dout);
    EXPECT_EQ(b.hi, f.ho);
    EXPECT_EQ(b.wi, f.wo);
    EXPECT_EQ(b.dout, f.di);
    EXPECT_EQ(b.ho, f.hi);
    EXPECT_EQ(b.wo, f.wi);
    EXPECT_EQ(f.pd, 0);
    EXPECT_EQ(f.ph, 1);
    EXPECT_EQ(f.pw, 2);
    EXPECT_EQ(b.pd, 2);
    EXPECT_EQ(b.ph, 1);
    EXPECT_EQ(b.pw, 0);
}

// ---------------------------------------------------------------------------
// Planner
// ---------------------------------------------------------------------------

TEST(TestJitkcConvDirectPlanner, TileStaysWithinTheHaloBoundAndTheBlockPixels)
{
    const auto config = mmaConfig();
    for(const int64_t width : {5, 16, 17, 33, 130})
    {
        jitkc_conv::DirectForm form;
        form.n = 1;
        form.c = 32;
        form.k = 64;
        form.di = form.dout = 1;
        form.hi = form.ho = 40;
        form.wi = form.wo = width;
        const auto tile = jitkc_conv::directTileFor(form, config, 1, 100);
        ASSERT_TRUE(tile.has_value()) << width;
        EXPECT_LE(tile->th * tile->tw, config.bm);
        // k2HaloMax(128, 3, 3): th = 128 / 8 = 16, (16 + 2) * (8 + 2) = 180, the largest of tw 8 to 16.
        EXPECT_LE((tile->th + 2) * (tile->tw + 2), 180) << width;
        EXPECT_GE(tile->tilesW * tile->tw, width);
        EXPECT_GE(tile->tilesH * tile->th, form.ho);
    }
}

TEST(TestJitkcConvDirectPlanner, SplitsDepthUntilTheGridFillsTheDevice)
{
    auto config = mmaConfig();
    config.kd = 3;
    config.ring = 1;
    jitkc_conv::DirectForm form;
    form.n = 1;
    form.c = 32;
    form.k = 64;
    form.di = form.dout = 64;
    // A 64 x 64 plane is many 128-pixel tiles: on one unit the grid already holds the 4 ring blocks
    // a unit wants, so depth stays whole.
    form.hi = form.ho = form.wi = form.wo = 64;
    const auto few = jitkc_conv::directTileFor(form, config, 1, 1);
    const auto many = jitkc_conv::directTileFor(form, config, 1, 304);
    ASSERT_TRUE(few.has_value() && many.has_value());
    const int64_t spatial = few->tilesW * few->tilesH;
    ASSERT_GE(spatial, 4);
    EXPECT_EQ(few->ds, 64);
    EXPECT_EQ(few->tilesD, 1);
    // On 304 units depth halves (rounding up) until the grid reaches 4 blocks a unit, or a ring tile
    // reaches KD planes.
    int64_t ds = 64;
    while(ds > 3 && spatial * ((64 + ds - 1) / ds) < int64_t{4} * 304)
    {
        ds = std::max<int64_t>(3, (ds + 1) / 2);
    }
    EXPECT_EQ(many->ds, ds);
    EXPECT_LT(many->ds, 64);
    EXPECT_GE(many->ds, 3); // a ring tile keeps at least KD planes
    EXPECT_EQ(many->tilesD, (64 + ds - 1) / ds);
    // A small plane on one unit splits too: 2 tiles of a 16 x 16 plane are below 4 blocks.
    form.hi = form.ho = form.wi = form.wo = 16;
    const auto small = jitkc_conv::directTileFor(form, config, 1, 1);
    ASSERT_TRUE(small.has_value());
    EXPECT_EQ(small->tilesW * small->tilesH * ((64 + small->ds - 1) / small->ds) >= 4, true);
    EXPECT_LT(small->ds, 64);
}

TEST(TestJitkcConvDirectPlanner, RunTilesCutSixteenColumnStripsAndDeclineAnOversizedStage)
{
    auto config = mmaConfig();
    config.kd = 3;
    config.ring = 0;
    config.run = 264;
    jitkc_conv::DirectForm form;
    form.n = 1;
    form.c = 32;
    form.k = 64;
    form.di = form.dout = 4;
    form.hi = form.ho = 34;
    form.wi = form.wo = 34;
    form.ph = form.pw = form.pd = 1;
    const auto tile = jitkc_conv::directRunTileFor(form, config, 1);
    ASSERT_TRUE(tile.has_value());
    EXPECT_EQ(tile->tw, 16);
    EXPECT_GE(tile->th, form.ho);
    config.run = 100; // the 16-wide strip's 128-pixel run stages 10 x 18 = 180 pixels
    EXPECT_FALSE(jitkc_conv::directRunTileFor(form, config, 1).has_value());
}

TEST(TestJitkcConvDirectPlanner, TakesTheLargeBuildExactlyPastTheThirtyOneBitImage)
{
    const auto config = mmaConfig();
    // C 16, f16: an image of h * w * 32 bytes. 2^31 - 1 bytes is the first that does not fit.
    for(const auto& [h, large] :
        std::array<std::pair<int64_t, bool>, 2>{{{8191, false}, {8193, true}}})
    {
        auto shape = shape2d(16, 16, {h, 8192}, {3, 3});
        shape.n = 1;
        const auto problem = parse(shape, ConvDirection::FORWARD);
        ASSERT_TRUE(problem.has_value());
        std::string why;
        const auto plan = jitkc_conv::directPlanFor(*problem, config, 304, 8, &why);
        ASSERT_TRUE(plan.has_value()) << why;
        EXPECT_EQ(plan->large, large) << h;
    }
}

TEST(TestJitkcConvDirectPlanner, DeclinesWhatItCannotRun)
{
    const auto problem = parse(shape2d(16, 24, {13, 15}, {3, 3}), ConvDirection::FORWARD);
    ASSERT_TRUE(problem.has_value());
    auto config = mmaConfig();
    std::string why;
    EXPECT_TRUE(jitkc_conv::directPlanFor(*problem, config, 64, 0, &why).has_value()) << why;
    auto otherFilter = config;
    otherFilter.r = 5;
    otherFilter.s = 5;
    EXPECT_FALSE(jitkc_conv::directPlanFor(*problem, otherFilter, 64, 0).has_value());
    auto vec = config;
    vec.vec = 32; // does not divide 16 reduction channels
    EXPECT_FALSE(jitkc_conv::directPlanFor(*problem, vec, 64, 0).has_value());
    auto split = config;
    split.split = 1; // TODO(w0core): float launch args for the reduce
    EXPECT_FALSE(jitkc_conv::directPlanFor(*problem, split, 64, 0).has_value());
    EXPECT_FALSE(jitkc_conv::directPlanFor(*problem, config, 0, 0).has_value());
}

// ---------------------------------------------------------------------------
// Launches and workspace
// ---------------------------------------------------------------------------

std::vector<std::string> labels(const jitkc_conv::ConvPlan& plan)
{
    std::vector<std::string> out;
    out.reserve(plan.launches.size());
    for(const auto& launch : plan.launches)
    {
        out.push_back(launch.label + (launch.auxiliary.empty() ? "" : ":" + launch.auxiliary));
    }
    return out;
}

TEST(TestJitkcConvDirectLaunches, ChannelsLastRunsTheFormatThenTheConvolution)
{
    const auto problem = parse(shape2d(16, 24, {13, 15}, {3, 3}), ConvDirection::FORWARD);
    ASSERT_TRUE(problem.has_value());
    const auto config = mmaConfig();
    const auto plan = jitkc_conv::directPlanFor(*problem, config, 64, 8);
    ASSERT_TRUE(plan.has_value());
    const auto launches = jitkc_conv::directLaunches(*problem, config, *plan, {});
    EXPECT_EQ(labels(launches), (std::vector<std::string>{"format:conv_direct_format", "main"}));
    ASSERT_EQ(launches.workspace.size(), 1u);
    EXPECT_EQ(launches.workspace[0].name, "wf");
    // 9 taps x 32 padded reduction channels x 64 padded columns, f16.
    EXPECT_EQ(launches.workspace[0].bytes, 9 * 32 * 64 * 2);
    EXPECT_EQ(jitkc_conv::checkPlan(launches, int64_t{1} << 30), "");
}

TEST(TestJitkcConvDirectLaunches, PackedChannelsFirstIsTransposedInAndOut)
{
    auto shape = shape2d(16, 24, {13, 15}, {3, 3});
    shape.channelsLast = false;
    for(const auto direction : {ConvDirection::FORWARD, ConvDirection::BACKWARD_DATA})
    {
        const auto problem = parse(shape, direction);
        ASSERT_TRUE(problem.has_value());
        const auto config = mmaConfig();
        const auto plan = jitkc_conv::directPlanFor(*problem, config, 64, 0);
        ASSERT_TRUE(plan.has_value());
        const auto launches = jitkc_conv::directLaunches(*problem, config, *plan, {});
        EXPECT_EQ(labels(launches),
                  (std::vector<std::string>{"stage_in:conv_transpose",
                                            "format:conv_direct_format",
                                            "main",
                                            "stage_out:conv_transpose"}));
        // A fused epilogue belongs on the convolution, not on the copy that moves y out.
        ASSERT_TRUE(launches.epilogueLaunch.has_value());
        EXPECT_EQ(*launches.epilogueLaunch, 2u);
        EXPECT_EQ(jitkc_conv::checkPlan(launches, int64_t{1} << 30), "");
        // The input transposes [C][HW] to [HW][C] per image: rows C, columns HW.
        const auto& in = launches.launches.front();
        const int64_t c = direction == ConvDirection::FORWARD ? 16 : 24;
        EXPECT_NE(std::find(in.ints.begin(), in.ints.end(), std::make_pair(std::string("rows"), c)),
                  in.ints.end());
    }
}

int64_t intNamed(const jitkc_conv::ConvLaunch& launch, const std::string& name)
{
    for(const auto& [key, value] : launch.ints)
    {
        if(key == name)
        {
            return value;
        }
    }
    ADD_FAILURE() << launch.label << " has no int " << name;
    return -1;
}

TEST(TestJitkcConvDirectLaunches, SplitCWritesPartialsAndReducesThemInOrderIntoTheOutput)
{
    // One 8 x 8 tile on 64 units: below 2 blocks a unit, and 8 chunks of 32 channels.
    auto shape = shape2d(256, 64, {8, 8}, {3, 3});
    shape.n = 1;
    const auto problem = parse(shape, ConvDirection::FORWARD);
    ASSERT_TRUE(problem.has_value());
    auto config = mmaConfig();
    config.split = 1;
    std::string why;
    const auto plan = jitkc_conv::directPlanFor(*problem, config, 64, 8, &why);
    ASSERT_TRUE(plan.has_value()) << why;
    EXPECT_EQ(plan->splits, 4);
    EXPECT_EQ(plan->cps, 2);
    EXPECT_EQ(plan->xcds, 0); // XCD runs only without a split
    EXPECT_FALSE(plan->stageOut);
    const auto launches = jitkc_conv::directLaunches(*problem, config, *plan, {});
    EXPECT_EQ(labels(launches),
              (std::vector<std::string>{
                  "format:conv_direct_format", "main", "reduce:conv_split_reduce"}));
    EXPECT_FALSE(launches.epilogueLaunch.has_value()); // the reduce, last, applies it
    const auto& reduce = launches.launches.back();
    EXPECT_EQ(reduce.floats,
              (std::vector<std::pair<std::string, double>>{{"alpha", 1.0}, {"beta", 0.0}}));
    EXPECT_EQ(intNamed(reduce, "splits"), 4);
    EXPECT_EQ(intNamed(reduce, "slab"), 64 * 64);
    // The packed NHWC output is one run indexed like the partials: rows of the reduce's full 1024
    // lanes' width (8 x 8 x 64 = 2^12), not rows of the 64 channels.
    EXPECT_EQ(intNamed(reduce, "e4"), 4);
    EXPECT_EQ(intNamed(reduce, "e5"), 1024);
    EXPECT_EQ(intNamed(reduce, "y_s4"), 1024);
    EXPECT_EQ(intNamed(reduce, "y_s5"), 1);
    EXPECT_EQ(reduce.pointers.back().region, "");
    EXPECT_EQ(jitkc_conv::checkPlan(launches, int64_t{1} << 30), "");
    // A grid that fills the device declines the split config (its split-0 twin serves it).
    const auto big = parse(shape2d(256, 64, {64, 64}, {3, 3}), ConvDirection::FORWARD);
    ASSERT_TRUE(big.has_value());
    EXPECT_FALSE(jitkc_conv::directPlanFor(*big, config, 8, 8).has_value());
}

TEST(TestJitkcConvDirectLaunches, SplitCIntoChannelsFirstReducesIntoTheStagedCopy)
{
    // NCHW y, as the original: the reduce writes the staged channels-last copy in full-lane rows,
    // and the transpose moves it out (reducing straight through NCHW strides scatters the stores).
    auto shape = shape2d(256, 64, {8, 8}, {3, 3});
    shape.n = 1;
    shape.channelsLast = false;
    const auto problem = parse(shape, ConvDirection::FORWARD);
    ASSERT_TRUE(problem.has_value());
    auto config = mmaConfig();
    config.split = 1;
    const auto plan = jitkc_conv::directPlanFor(*problem, config, 64, 8);
    ASSERT_TRUE(plan.has_value());
    EXPECT_EQ(plan->splits, 4);
    EXPECT_TRUE(plan->stageOut);
    const auto launches = jitkc_conv::directLaunches(*problem, config, *plan, {});
    EXPECT_EQ(labels(launches),
              (std::vector<std::string>{"stage_in:conv_transpose",
                                        "format:conv_direct_format",
                                        "main",
                                        "reduce:conv_split_reduce",
                                        "stage_out:conv_transpose"}));
    // The reduce applies a fused epilogue; the copy-out only moves the values.
    ASSERT_TRUE(launches.epilogueLaunch.has_value());
    EXPECT_EQ(*launches.epilogueLaunch, 3u);
    const auto& reduce = launches.launches[3];
    EXPECT_EQ(reduce.pointers.back().param, "y");
    EXPECT_EQ(reduce.pointers.back().region, "y_cl");
    EXPECT_EQ(intNamed(reduce, "e4"), 4);
    EXPECT_EQ(intNamed(reduce, "e5"), 1024);
    EXPECT_EQ(intNamed(reduce, "y_s5"), 1);
    EXPECT_EQ(jitkc_conv::checkPlan(launches, int64_t{1} << 30), "");
}

TEST(TestJitkcConvDirectLaunches, FusedSplitCReduceKeepsChannelRows)
{
    // A fused epilogue reads the channel coordinate (i5) at the reduce: rows of the k channels
    // through the staged copy's packed channels-last strides.
    auto shape = shape2d(256, 64, {8, 8}, {3, 3});
    shape.n = 1;
    shape.channelsLast = false;
    auto problem = parse(shape, ConvDirection::FORWARD);
    ASSERT_TRUE(problem.has_value());
    jitkc_conv::EpilogueStep relu;
    relu.op = "relu";
    problem->epilogue.steps.push_back(relu);
    auto config = mmaConfig();
    config.split = 1;
    const auto plan = jitkc_conv::directPlanFor(*problem, config, 64, 8);
    ASSERT_TRUE(plan.has_value());
    const auto launches = jitkc_conv::directLaunches(*problem, config, *plan, {});
    ASSERT_EQ(launches.launches.size(), 5u);
    const auto& reduce = launches.launches[3];
    EXPECT_EQ(reduce.label, "reduce");
    EXPECT_EQ(intNamed(reduce, "e1"), 1);
    EXPECT_EQ(intNamed(reduce, "e3"), 8);
    EXPECT_EQ(intNamed(reduce, "e4"), 8);
    EXPECT_EQ(intNamed(reduce, "e5"), 64);
    EXPECT_EQ(intNamed(reduce, "y_s3"), 8 * 64);
    EXPECT_EQ(intNamed(reduce, "y_s4"), 64);
    EXPECT_EQ(intNamed(reduce, "y_s5"), 1);
}

TEST(TestJitkcConvDirectLaunches, ThreeBf16SplitsTheInputIntoTheWorkspace)
{
    auto shape = shape2d(16, 24, {13, 15}, {3, 3});
    shape.dataType = DataType::FLOAT;
    const auto problem = parse(shape, ConvDirection::FORWARD);
    ASSERT_TRUE(problem.has_value());
    auto config = mmaConfig();
    config.dtype = "f32";
    config.xt = "bf16";
    config.math = 1;
    const auto plan = jitkc_conv::directPlanFor(*problem, config, 64, 0);
    ASSERT_TRUE(plan.has_value());
    const auto launches = jitkc_conv::directLaunches(*problem, config, *plan, {});
    EXPECT_EQ(labels(launches),
              (std::vector<std::string>{
                  "format:conv_direct_format", "split_input:conv_tf32_split", "main"}));
    const auto& main = launches.launches.back();
    EXPECT_NE(std::find(main.ints.begin(),
                        main.ints.end(),
                        std::make_pair(std::string("c"), int64_t{48})),
              main.ints.end()); // 3C reduction channels
    EXPECT_EQ(jitkc_conv::checkPlan(launches, int64_t{1} << 30), "");
}

// A large 3-D packed channels-first fp32 layer on the gfx12 three-bf16 config: the staged channels-last copies
// of x and y and the three-bf16 split of the reduction input are the workspace, which fits a quarter of a 32 GiB
// device and not of a 16 GiB one. Admission (the kernel match's workspace cap) follows the device's memory, so
// one gfx1201 model admits the layer and another declines it; the channels-last layer needs no staging and fits
// both.
TEST(TestJitkcConvDirectLaunches, ThreeBf16ChannelsFirstWorkspaceFollowsTheDevicesMemory)
{
    hipdnn_plugin_sdk::ingestor::DeviceProperties small;
    small.totalGlobalMem = std::size_t{17095983104}; // a 16 GiB gfx1201 board as hipDNN reports it
    hipdnn_plugin_sdk::ingestor::DeviceProperties large;
    large.totalGlobalMem = std::size_t{32} << 30;
    DirectConfig config;
    config.kind = "mma";
    config.atom = "wmma";
    config.dtype = "f32";
    config.xt = "bf16";
    config.math = 1;
    config.kd = 3;
    config.r = 3;
    config.s = 3;
    config.bm = 128;
    config.bn = 128;
    config.bc = 32;
    config.wm = 2;
    config.wn = 4;
    config.vec = 8;
    const int64_t pixels = int64_t{2} * 160 * 160 * 160; // N D H W
    for(const auto direction : {ConvDirection::FORWARD, ConvDirection::BACKWARD_DATA})
    {
        for(const bool channelsLast : {false, true})
        {
            auto shape = shape2d(64, 32, {160, 160, 160}, {3, 3, 3});
            shape.dataType = DataType::FLOAT;
            shape.channelsLast = channelsLast;
            const auto problem = parse(shape, direction);
            ASSERT_TRUE(problem.has_value());
            std::string why;
            const auto plan = jitkc_conv::directPlanFor(*problem, config, 32, 0, &why);
            ASSERT_TRUE(plan.has_value()) << why;
            const auto launches = jitkc_conv::directLaunches(*problem, config, *plan, {});
            // The forward form's input and output channels: backward data reads dy (32) and writes dx (64).
            const int64_t cin = direction == ConvDirection::FORWARD ? 64 : 32;
            const int64_t cout = direction == ConvDirection::FORWARD ? 32 : 64;
            std::map<std::string, int64_t> regions;
            for(const auto& region : launches.workspace)
            {
                regions[region.name] = region.bytes;
            }
            EXPECT_EQ(regions.at("xs"), pixels * 3 * cin * 2);
            EXPECT_EQ(regions.count("x_cl"), channelsLast ? 0u : 1u);
            EXPECT_EQ(regions.count("y_cl"), channelsLast ? 0u : 1u);
            if(!channelsLast)
            {
                EXPECT_EQ(regions.at("x_cl"), pixels * cin * 4);
                EXPECT_EQ(regions.at("y_cl"), pixels * cout * 4);
            }
            EXPECT_EQ(jitkc_conv::checkPlan(launches, jitkc_conv::workspaceCapBytes(large)), "");
            EXPECT_EQ(jitkc_conv::checkPlan(launches, jitkc_conv::workspaceCapBytes(small)).empty(),
                      channelsLast)
                << (direction == ConvDirection::FORWARD ? "fwd" : "bwd") << " channelsLast "
                << channelsLast;
        }
    }
}

TEST(TestJitkcConvDirectLaunches, CdnaOneBf16AtomsFormatTheWeightsAtTheirOwnReductionStep)
{
    auto shape = shape2d(16, 24, {13, 15}, {3, 3});
    shape.dataType = DataType::BFLOAT16;
    const auto problem = parse(shape, ConvDirection::FORWARD);
    ASSERT_TRUE(problem.has_value());
    const auto intOf = [](const auto& launch, const std::string& name) {
        for(const auto& [key, value] : launch.ints)
        {
            if(key == name)
            {
                return value;
            }
        }
        return int64_t{-1};
    };
    // 16x16x8 and 32x32x4 bf16 (gfx908): the format granule and the main kernel's chunk count follow KA.
    for(const auto& [atom, ka] :
        {std::pair<std::string, int64_t>{"mfma16_908", 8}, {"mfma32_908", 4}})
    {
        auto config = mmaConfig();
        config.atom = atom;
        config.dtype = "bf16";
        config.xt = "bf16";
        const auto plan = jitkc_conv::directPlanFor(*problem, config, 120, 8);
        ASSERT_TRUE(plan.has_value()) << atom;
        const auto launches = jitkc_conv::directLaunches(*problem, config, *plan, {});
        ASSERT_EQ(labels(launches),
                  (std::vector<std::string>{"format:conv_direct_format", "main"}));
        EXPECT_EQ(intOf(launches.launches.front(), "ka"), ka) << atom;
        EXPECT_EQ(intOf(launches.launches.back(), "ca"), plan->cpad / ka) << atom;
        EXPECT_EQ(jitkc_conv::checkPlan(launches, int64_t{1} << 30), "") << atom;
    }
}

DirectConfig rowsConfig()
{
    DirectConfig c;
    c.kind = "rows";
    c.atom = "mfma16";
    c.dtype = "f16";
    c.xt = "f16";
    c.kd = 1;
    c.r = 3;
    c.s = 3;
    c.bc = 16;
    c.vec = 8;
    c.pw = 8;
    c.fn = 2;
    c.wp = 2;
    c.wq = 2;
    c.wk = 2;
    c.un = 1;
    c.bm = 16;
    c.bn = 64;
    return c;
}

TEST(TestJitkcConvDirectRows, FixedTileAndAPersistentGridOfBpuBlocksAUnit)
{
    const auto problem = parse(shape2d(16, 100, {40, 70}, {3, 3}), ConvDirection::FORWARD);
    ASSERT_TRUE(problem.has_value());
    auto config = rowsConfig();
    std::string why;
    const auto few = jitkc_conv::directPlanFor(*problem, config, 4, 0, &why);
    ASSERT_TRUE(few.has_value()) << why;
    // 16 rows x 32 columns: 3 x 3 tiles of each of 2 images, 2 channel blocks of 64.
    EXPECT_EQ(few->tile.th, 16);
    EXPECT_EQ(few->tile.tw, 32);
    EXPECT_EQ(few->tile.blocks, 3 * 3 * 2 * 2);
    EXPECT_EQ(few->rowsGrid, 4);
    config.bpu = 2;
    const auto two = jitkc_conv::directPlanFor(*problem, config, 4, 0);
    ASSERT_TRUE(two.has_value());
    EXPECT_EQ(two->rowsGrid, 8);
    const auto many = jitkc_conv::directPlanFor(*problem, config, 304, 0);
    ASSERT_TRUE(many.has_value());
    EXPECT_EQ(many->rowsGrid, many->tile.blocks);
    const auto launches = jitkc_conv::directLaunches(*problem, config, *few, {});
    ASSERT_EQ(launches.launches.size(), 2u);
    const auto& format = launches.launches.front();
    EXPECT_EQ(std::get<std::string>(format.knobs.at("form")), "rows");
    EXPECT_NE(std::find(format.ints.begin(),
                        format.ints.end(),
                        std::make_pair(std::string("fn"), int64_t{2})),
              format.ints.end());
}

TEST(TestJitkcConvDirectRows, WeightFormatTakesTheLdsTiledFormOfTheConfigsTile)
{
    // The rows format runs the original's LDS-tiled transpose (k2rFormatWeights): tiles of 16 fn
    // columns x ka = 4 KPL reduction elements; forward and backward data, channels-last and
    // channels-first filters alike.
    for(const bool channelsLast : {true, false})
    {
        for(const auto direction : {ConvDirection::FORWARD, ConvDirection::BACKWARD_DATA})
        {
            auto shape = shape2d(64, 96, {16, 16}, {3, 3});
            shape.channelsLast = channelsLast;
            const auto problem = parse(shape, direction);
            ASSERT_TRUE(problem.has_value());
            const auto config = rowsConfig();
            const auto plan = jitkc_conv::directPlanFor(*problem, config, 64, 0);
            ASSERT_TRUE(plan.has_value());
            const auto launches = jitkc_conv::directLaunches(*problem, config, *plan, {});
            const auto format = std::find_if(launches.launches.begin(),
                                             launches.launches.end(),
                                             [](const auto& l) { return l.label == "format"; });
            ASSERT_NE(format, launches.launches.end());
            EXPECT_EQ(std::get<std::string>(format->knobs.at("form")), "rows");
            EXPECT_EQ(std::get<int64_t>(format->knobs.at("tfn")), 2);
            // mfma16 16-bit: ka 16, 4 elements a lane.
            EXPECT_EQ(std::get<int64_t>(format->knobs.at("tkpl")), 4);
            EXPECT_EQ(plan->kpad % (16 * 2), 0);
        }
    }
    // The three-bf16 values stay one element a thread (the original's fallback).
    auto f32 = shape2d(64, 96, {16, 16}, {3, 3});
    f32.dataType = DataType::FLOAT;
    const auto problem = parse(f32, ConvDirection::FORWARD);
    ASSERT_TRUE(problem.has_value());
    auto split3 = rowsConfig();
    split3.dtype = "f32";
    split3.xt = "bf16";
    split3.math = 1;
    const auto plan = jitkc_conv::directPlanFor(*problem, split3, 64, 0);
    if(plan.has_value())
    {
        const auto launches = jitkc_conv::directLaunches(*problem, split3, *plan, {});
        for(const auto& launch : launches.launches)
        {
            if(launch.label == "format")
            {
                EXPECT_EQ(launch.knobs.count("tfn"), 0u);
                EXPECT_TRUE(std::get<bool>(launch.knobs.at("rsplit3")));
            }
        }
    }
}

TEST(TestJitkcConvDirectRows, TheConfigFixesTheDilationAndLineTilesTakeOneRowImages)
{
    auto dilated = shape2d(16, 64, {40, 70}, {3, 3});
    dilated.dilation = {2, 2};
    dilated.prePadding = {2, 2};
    dilated.postPadding = {2, 2};
    const auto problem = parse(dilated, ConvDirection::FORWARD);
    ASSERT_TRUE(problem.has_value());
    EXPECT_EQ(jitkc_conv::directAdmits(*problem), "");
    auto config = rowsConfig();
    EXPECT_FALSE(jitkc_conv::directPlanFor(*problem, config, 64, 0).has_value());
    config.dil = 2;
    EXPECT_TRUE(jitkc_conv::directPlanFor(*problem, config, 64, 0).has_value());
    // A 1-D graph (a one-row image) under a 1 x 5 filter: line configs only.
    const auto line = shape2d(16, 64, {300}, {5});
    const auto row = parse(line, ConvDirection::FORWARD);
    ASSERT_TRUE(row.has_value());
    EXPECT_EQ(jitkc_conv::directAdmits(*row), "");
    auto lineConfig = rowsConfig();
    lineConfig.r = 1;
    lineConfig.s = 5;
    EXPECT_FALSE(jitkc_conv::directPlanFor(*row, lineConfig, 64, 0).has_value());
    lineConfig.line = 1;
    const auto plan = jitkc_conv::directPlanFor(*row, lineConfig, 64, 0);
    ASSERT_TRUE(plan.has_value());
    EXPECT_EQ(plan->tile.th, 1);
    EXPECT_EQ(plan->tile.tw, 2 * 8 * 2 * 16);
    // A 3-D problem with a dilated filter is not a direct-kernel problem.
    auto deep = shape2d(16, 64, {5, 7, 9}, {3, 3, 3});
    deep.dilation = {2, 2, 2};
    const auto d3 = parse(deep, ConvDirection::FORWARD);
    ASSERT_TRUE(d3.has_value());
    EXPECT_NE(jitkc_conv::directAdmits(*d3), "");
}

TEST(TestJitkcConvDirectRows, BatchUnfoldReadsItsImageGroupThroughOneBuffer)
{
    // 512 MiB images (4096 x 4096 x 16 f16): one fits a buffer, two do, four reach 2 GiB.
    const auto problem = parse(shape2d(16, 64, {4096, 4096}, {3, 3}), ConvDirection::FORWARD);
    ASSERT_TRUE(problem.has_value());
    auto config = rowsConfig();
    std::string why;
    for(const int un : {1, 2})
    {
        config.un = un;
        const auto plan = jitkc_conv::directPlanFor(*problem, config, 304, 0, &why);
        ASSERT_TRUE(plan.has_value()) << "un " << un << ": " << why;
        EXPECT_FALSE(plan->large) << "un " << un;
        // 16 / un columns of each of un images: the tile is 16 wq / un columns wide over divUp(n, un) groups.
        EXPECT_EQ(plan->tile.tw, 32 / un);
        EXPECT_EQ(plan->tile.blocks, plan->tile.tilesW * plan->tile.tilesH * ((2 + un - 1) / un));
    }
    config.un = 4;
    EXPECT_FALSE(jitkc_conv::directPlanFor(*problem, config, 304, 0, &why).has_value());
    EXPECT_EQ(why, "an input window of 2 GiB or more");
}

TEST(TestJitkcConvDirectRows, SplitCOnlyWhereTheTilesLeaveMostUnitsIdle)
{
    // 40 x 70, 2 images, 100 output channels: 3 x 3 tiles x 2 images x 2 channel blocks = 36 blocks; 128 input
    // channels are 8 chunks of 16.
    const auto problem = parse(shape2d(128, 100, {40, 70}, {3, 3}), ConvDirection::FORWARD);
    ASSERT_TRUE(problem.has_value());
    auto config = rowsConfig();
    config.split = 1;
    std::string why;
    // 304 units: 36 blocks fill under a quarter, so min(16, 8 / 2, divUp(304, 36)) = 4 splits of 2 chunks.
    const auto plan = jitkc_conv::directPlanFor(*problem, config, 304, 0, &why);
    ASSERT_TRUE(plan.has_value()) << why;
    EXPECT_EQ(plan->tile.blocks, 36);
    EXPECT_EQ(plan->splits, 4);
    EXPECT_EQ(plan->cps, 2);
    EXPECT_EQ(plan->rowsGrid, 36 * 4);
    EXPECT_FALSE(plan->stageOut);
    // 100 units: 36 blocks fill more than a quarter; the split-0 twin serves it.
    EXPECT_FALSE(jitkc_conv::directPlanFor(*problem, config, 100, 0, &why).has_value());
    EXPECT_EQ(why, "a rows split-C config serves only grids that leave most units idle");
}

TEST(TestJitkcConvDirectRows, ChannelsFirstReadsAndWritesPackedChannelsFirstInPlace)
{
    auto config = rowsConfig();
    config.cf = 1;
    std::string why;
    auto shape = shape2d(16, 100, {40, 70}, {3, 3});
    shape.channelsLast = false;
    const auto cf = parse(shape, ConvDirection::FORWARD);
    ASSERT_TRUE(cf.has_value());
    const auto plan = jitkc_conv::directPlanFor(*cf, config, 304, 0, &why);
    ASSERT_TRUE(plan.has_value()) << why;
    EXPECT_FALSE(plan->stageIn);
    EXPECT_FALSE(plan->stageOut);
    const auto launches = jitkc_conv::directLaunches(*cf, config, *plan, {});
    ASSERT_EQ(launches.launches.size(), 2u); // the weight format, then the convolution: no staging
    for(const auto& region : launches.workspace)
    {
        EXPECT_NE(region.name, "x_cl");
        EXPECT_NE(region.name, "y_cl");
    }
    EXPECT_EQ(launches.launches.back().pointers.at(0).region, ""); // x read in place
    // Channels-last activations: the channels-last configs serve them.
    const auto cl = parse(shape2d(16, 100, {40, 70}, {3, 3}), ConvDirection::FORWARD);
    ASSERT_TRUE(cl.has_value());
    EXPECT_FALSE(jitkc_conv::directPlanFor(*cl, config, 304, 0, &why).has_value());
    EXPECT_EQ(
        why,
        "a channels-first rows config needs packed channels-first activations and rows of whole "
        "dwords");
    // An odd 16-bit row is not whole dwords.
    shape.input = {40, 71};
    const auto odd = parse(shape, ConvDirection::FORWARD);
    ASSERT_TRUE(odd.has_value());
    EXPECT_FALSE(jitkc_conv::directPlanFor(*odd, config, 304, 0, &why).has_value());
    // The same config without cf stages both activations.
    config.cf = 0;
    const auto staged = jitkc_conv::directPlanFor(*cf, config, 304, 0, &why);
    ASSERT_TRUE(staged.has_value()) << why;
    EXPECT_TRUE(staged->stageIn);
    EXPECT_TRUE(staged->stageOut);
}

TEST(TestJitkcConvDirectPlanner, ChannelsFirstHaloTilesAreWideAndReadInPlace)
{
    DirectConfig config;
    config.kind = "mma";
    config.atom = "mfma16";
    config.dtype = "f16";
    config.xt = "f16";
    config.kd = 3;
    config.r = 3;
    config.s = 3;
    config.bm = 128;
    config.bn = 128;
    config.bc = 16;
    config.wm = 2;
    config.wn = 2;
    config.vec = 8;
    config.cf = 1;
    std::string why;
    auto shape = shape2d(32, 128, {5, 20, 70}, {3, 3, 3});
    shape.channelsLast = false;
    const auto cf = parse(shape, ConvDirection::FORWARD);
    ASSERT_TRUE(cf.has_value());
    const auto plan = jitkc_conv::directPlanFor(*cf, config, 304, 0, &why);
    ASSERT_TRUE(plan.has_value()) << why;
    EXPECT_FALSE(plan->stageIn);
    EXPECT_FALSE(plan->stageOut);
    // At least 32 columns where the output is, in whole 8-column runs.
    EXPECT_GE(plan->tile.tw, 32);
    EXPECT_EQ(plan->tile.tw % 8, 0);
    // Channels-last activations, odd input rows: declined.
    const auto cl = parse(shape2d(32, 128, {5, 20, 70}, {3, 3, 3}), ConvDirection::FORWARD);
    ASSERT_TRUE(cl.has_value());
    EXPECT_FALSE(jitkc_conv::directPlanFor(*cl, config, 304, 0, &why).has_value());
    EXPECT_EQ(
        why,
        "a channels-first halo config needs packed channels-first activations, even input rows and "
        "outputs 8 columns wide");
    shape.input = {5, 20, 69};
    const auto odd = parse(shape, ConvDirection::FORWARD);
    ASSERT_TRUE(odd.has_value());
    EXPECT_FALSE(jitkc_conv::directPlanFor(*odd, config, 304, 0, &why).has_value());
}

DirectConfig zringConfig()
{
    DirectConfig c;
    c.kind = "zring";
    c.atom = "mfma16";
    c.dtype = "f16";
    c.xt = "f16";
    c.kd = 3;
    c.r = 3;
    c.s = 3;
    c.bm = 256;
    c.bn = 64;
    c.bc = 32;
    c.wm = 2;
    c.wn = 4;
    c.vec = 8;
    c.ring = 2;
    return c;
}

TEST(TestJitkcConvDirectZring, WholeTilesOneBlockPerUnitAndEdgeTilesThroughTheVariantBuild)
{
    const auto config = zringConfig();
    std::string why;
    // 8 x 64 x 64, 2 images, 64 channels: 4 x 4 tiles of 16 x 16 x 8 planes x 2 images = 256 units.
    const auto whole = parse(shape2d(64, 64, {8, 64, 64}, {3, 3, 3}), ConvDirection::FORWARD);
    ASSERT_TRUE(whole.has_value());
    const auto plan = jitkc_conv::directPlanFor(*whole, config, 4, 0, &why);
    ASSERT_TRUE(plan.has_value()) << why;
    EXPECT_FALSE(plan->edges);
    EXPECT_EQ(plan->tile.th, 16);
    EXPECT_EQ(plan->tile.tw, 16);
    EXPECT_EQ(plan->tile.blocks, 4 * 4 * 8 * 2);
    EXPECT_EQ(plan->rowsGrid, 4); // one block per unit
    EXPECT_EQ(plan->xcds, 0);
    const auto wholeLaunches = jitkc_conv::directLaunches(*whole, config, *plan, {});
    EXPECT_EQ(wholeLaunches.launches.back().auxiliary, ""); // the engine's own build
    // 8 x 60 x 70: 4 whole strips x 4 tile rows, and the 6 columns left over in narrow tiles of 8 fragments x 2
    // rows: 4 of them.
    const auto edge = parse(shape2d(64, 64, {8, 60, 70}, {3, 3, 3}), ConvDirection::FORWARD);
    ASSERT_TRUE(edge.has_value());
    const auto ep = jitkc_conv::directPlanFor(*edge, config, 4, 0, &why);
    ASSERT_TRUE(ep.has_value()) << why;
    EXPECT_TRUE(ep->edges);
    EXPECT_EQ(ep->tile.tilesW, 4);
    EXPECT_EQ(ep->tile.tilesH, 4);
    EXPECT_EQ(ep->tile.tilesD, 4);
    const auto edgeLaunches = jitkc_conv::directLaunches(*edge, config, *ep, {});
    const auto& main = edgeLaunches.launches.back();
    EXPECT_EQ(main.auxiliary, "conv_direct_large");
    EXPECT_EQ(std::get<int64_t>(main.knobs.at("edges")), 1);
    EXPECT_EQ(std::get<int64_t>(main.knobs.at("large")), 0);
    // Declines: reduction channels not whole stages; too few units a dispatch unit.
    const auto partial = parse(shape2d(48, 64, {8, 64, 64}, {3, 3, 3}), ConvDirection::FORWARD);
    ASSERT_TRUE(partial.has_value());
    EXPECT_FALSE(jitkc_conv::directPlanFor(*partial, config, 4, 0, &why).has_value());
    EXPECT_EQ(
        why,
        "a z-ring tile needs whole channel stages, output channels in fours and an output plane "
        "under 2 GiB");
    EXPECT_FALSE(jitkc_conv::directPlanFor(*whole, config, 304, 0, &why).has_value());
    EXPECT_EQ(why, "a z-ring grid of too few (tile, plane) units a dispatch unit");
}

TEST(TestJitkcConvDirectRows, SmallGfx950TilesDeclinePastEightPersistentRounds)
{
    auto config = rowsConfig();
    config.atom = "mfma16x32";
    config.bc = 32;
    // 16 x 32 x 64 against the 16 x 32 x 128 reference tile, on K = 128: smaller.
    const auto big = parse(shape2d(32, 128, {256, 256}, {3, 3}), ConvDirection::FORWARD);
    const auto small = parse(shape2d(32, 128, {32, 64}, {3, 3}), ConvDirection::FORWARD);
    ASSERT_TRUE(big.has_value() && small.has_value());
    // 256 x 256: 16 x 8 tiles x 2 images x 2 channel blocks = 512 blocks > 8 rounds of 32 units.
    EXPECT_FALSE(jitkc_conv::directPlanFor(*big, config, 32, 0).has_value());
    EXPECT_TRUE(jitkc_conv::directPlanFor(*small, config, 32, 0).has_value());
    // On K = 64 the tile computes every channel the reference would: not smaller.
    const auto narrow = parse(shape2d(32, 64, {256, 256}, {3, 3}), ConvDirection::FORWARD);
    ASSERT_TRUE(narrow.has_value());
    EXPECT_TRUE(jitkc_conv::directPlanFor(*narrow, config, 32, 0).has_value());
}

// ---------------------------------------------------------------------------
// Engine wiring: the kernel matcher against the real descriptors' catalog
// ---------------------------------------------------------------------------

std::filesystem::path directDirectory()
{
#ifdef HKP_JITKC_ENGINES_DIR
    auto dir = (std::filesystem::path(HKP_JITKC_ENGINES_DIR) / "conv") / "direct" / "kernels"
               / "conv_direct";
    if(std::filesystem::is_regular_file(dir / "conv_direct_fwd.jitkcd.json"))
    {
        return dir;
    }
#endif
    return {};
}

PackSymbols directPack(const std::string& name)
{
    // PackSymbols holds views: the names live as long as the process.
    static std::map<std::string, std::array<std::string, 5>> s_names;
    auto& n = s_names[name];
    if(n[0].empty())
    {
        n = {"jitkc:" + name,
             "jitkc." + name + ".graph_match",
             "jitkc." + name + ".kernel_match",
             "jitkc." + name + ".score",
             "jitkc." + name + ".dispatch"};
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

/// A UKD of @p name's descriptor from one of its catalog entries (as jitkc hipdnn writes it, with the
/// auxiliaries resolved in the source tree).
hipdnn_plugin_sdk::ingestor::KernelDefinition directKernel(const std::string& name,
                                                           const nlohmann::json& entry)
{
    hipdnn_plugin_sdk::ingestor::KernelDefinition kernel;
    kernel.name = name + "." + entry.dump();
    kernel.source.kind = hipdnn_plugin_sdk::ingestor::KernelSourceKind::JITKC;
    kernel.source.sourceFile = name + ".jitkcd.json";
    for(const auto& [key, value] : entry.items())
    {
        if(value.is_string())
        {
            kernel.metadata[key] = value.get<std::string>();
        }
        else
        {
            kernel.metadata[key] = value.get<int64_t>();
        }
    }
    const nlohmann::json aux = {
        {"conv_direct_format", "conv_direct_format.jitkcd.json"},
        {"conv_direct_large", "conv_direct_large.jitkcd.json"},
        {"conv_split_reduce",
         "../../../common/kernels/conv_split_reduce/conv_split_reduce.jitkcd.json"},
        {"conv_tf32_split", "../../../common/kernels/conv_tf32_split/conv_tf32_split.jitkcd.json"},
        {"conv_copy_strided",
         "../../../common/kernels/conv_copy_strided/conv_copy_strided.jitkcd.json"},
        {"conv_transpose", "../../../common/kernels/conv_transpose/conv_transpose.jitkcd.json"}};
    kernel.metadata[jitkc_conv::AUXILIARIES_FIELD] = aux.dump();
    kernel.originDirectory = directDirectory();
    kernel.treeRoot = convTreeRoot(kernel.originDirectory);
    return kernel;
}

std::vector<nlohmann::json> catalog(const std::string& name)
{
    std::ifstream in(directDirectory() / (name + ".jitkcd.json"));
    const auto d = nlohmann::json::parse(in);
    return {d["hipdnn"]["catalog"].begin(), d["hipdnn"]["catalog"].end()};
}

hipdnn_plugin_sdk::ingestor::DeviceProperties deviceOf(const std::string& arch, int units)
{
    auto properties = testDeviceProperties();
    properties.gcnArchName = arch;
    properties.multiProcessorCount = units;
    return properties;
}

TEST(TestJitkcConvDirectEngine, KernelMatcherTakesTheConfigsOfTheGraphsFilterAndDtypeOnTheirArches)
{
    if(directDirectory().empty())
    {
        GTEST_SKIP() << "the jitkc source tree is not beside this binary";
    }
    const auto pack = directPack("conv_direct_fwd");
    const auto matchedOn = [&](const ConvShape& shape, bool channelsFirstRows) {
        const GraphFixture fixture(buildGraph(specFor(shape, ConvDirection::FORWARD)),
                                   deviceOf("gfx942", 304));
        const auto bound = matchesGraph(pack, fixture.context());
        EXPECT_TRUE(bound.has_value());
        int matched = 0;
        int matchedCf = 0;
        for(const auto& entry : catalog("conv_direct_fwd"))
        {
            // Channels-first rows configs read packed channels-first activations in place, whole-dword
            // rows only; every other config takes any layout (staged through the transposes).
            const bool layoutOk = entry["cf"] == 0 || channelsFirstRows;
            const bool expected = entry["dtype"] == "f16" && entry["kd"] == 1 && entry["r"] == 3
                                  && entry["s"] == 3 && (entry["ship"].get<int>() & 8) != 0
                                  && entry["split"] == 0 && entry["atom"] != "wmma"
                                  && entry["atom"] != "mfma16x32" && entry["atom"] != "mfma32x16"
                                  && 16 % entry["vec"].get<int>() == 0 && entry["dil"] == 1
                                  && entry["line"] == 0 && layoutOk;
            const bool got
                = bound.has_value()
                  && matchesKernel(
                      pack, fixture.context(), directKernel("conv_direct_fwd", entry), *bound);
            EXPECT_EQ(got, expected) << entry.dump();
            matched += got ? 1 : 0;
            matchedCf += got && entry["cf"] != 0 ? 1 : 0;
        }
        return std::make_pair(matched, matchedCf);
    };
    // Channels-last, odd width: no channels-first rows config.
    const auto channelsLast = matchedOn(shape2d(16, 24, {13, 15}, {3, 3}), false);
    EXPECT_GT(channelsLast.first, 0);
    EXPECT_EQ(channelsLast.second, 0);
    // Channels-last with whole-dword rows: the layout alone declines the channels-first rows configs.
    const auto channelsLastEven = matchedOn(shape2d(16, 24, {13, 16}, {3, 3}), false);
    EXPECT_GT(channelsLastEven.first, 0);
    EXPECT_EQ(channelsLastEven.second, 0);
    // Packed channels-first with 16-column (whole-dword) rows: the channels-first rows configs too.
    auto packed = shape2d(16, 24, {13, 16}, {3, 3});
    packed.channelsLast = false;
    const auto channelsFirst = matchedOn(packed, true);
    EXPECT_GT(channelsFirst.second, 0);
}

TEST(TestJitkcConvDirectEngine, WorkspaceIsThePlansCarvedSize)
{
    if(directDirectory().empty())
    {
        GTEST_SKIP() << "the jitkc source tree is not beside this binary";
    }
    auto shape = shape2d(16, 24, {13, 15}, {3, 3});
    shape.channelsLast = false;
    const GraphFixture fixture(buildGraph(specFor(shape, ConvDirection::FORWARD)),
                               deviceOf("gfx942", 304));
    const auto pack = directPack("conv_direct_fwd");
    const auto bound = matchesGraph(pack, fixture.context());
    ASSERT_TRUE(bound.has_value());
    for(const auto& entry : catalog("conv_direct_fwd"))
    {
        const auto kernel = directKernel("conv_direct_fwd", entry);
        if(!matchesKernel(pack, fixture.context(), kernel, *bound))
        {
            continue;
        }
        // Staged x (2 x 16 x 13 x 15 f16), staged y (2 x 24 x 13 x 15), and the formatted weights, each
        // region 256-byte aligned.
        EXPECT_GT(dispatchHandler(pack).workspaceBytes(fixture.context(), *bound, kernel),
                  static_cast<size_t>((2 * 16 + 2 * 24) * 13 * 15 * 2));
        return;
    }
    FAIL() << "no catalog config matched";
}

// ---------------------------------------------------------------------------
// Order: after the provider's other conv engines of the direction (literal names).
// ---------------------------------------------------------------------------

std::ptrdiff_t position(const std::vector<int64_t>& ids, int64_t id)
{
    return std::find(ids.begin(), ids.end(), id) - ids.begin();
}

TEST(TestJitkcConvDirectOrder, ForwardEnginesComeAfterTheOtherForwardConvEnginesAndBeforeTheFloor)
{
    const auto aot = hipdnn_data_sdk::utilities::engineNameToId("hipkernel:Gfx950ConvFwdAot");
    const auto naive = hipdnn_data_sdk::utilities::engineNameToId("jitkc:conv_naive_fwd");
    for(const char* name : {"jitkc:conv_direct_fwd", "jitkc:conv_direct_fwd_tf32"})
    {
        const auto direct = hipdnn_data_sdk::utilities::engineNameToId(name);
        std::vector<int64_t> ids{naive, direct, 0x41, aot};
        hip_kernel_provider::core::applyEngineOrderRules(ids);
        EXPECT_LT(position(ids, aot), position(ids, direct)) << name;
        EXPECT_LT(position(ids, direct), position(ids, naive)) << name;
    }
}

TEST(TestJitkcConvDirectOrder, BackwardDataEnginesComeAfterTheOtherBackwardDataConvEngines)
{
    const auto aot = hipdnn_data_sdk::utilities::engineNameToId("hipkernel:Gfx950ConvDgradAot");
    const auto naive = hipdnn_data_sdk::utilities::engineNameToId("jitkc:conv_naive_bwd");
    for(const char* name : {"jitkc:conv_direct_bwd", "jitkc:conv_direct_bwd_tf32"})
    {
        const auto direct = hipdnn_data_sdk::utilities::engineNameToId(name);
        std::vector<int64_t> ids{naive, direct, 0x41, aot};
        hip_kernel_provider::core::applyEngineOrderRules(ids);
        EXPECT_LT(position(ids, aot), position(ids, direct)) << name;
        EXPECT_LT(position(ids, direct), position(ids, naive)) << name;
    }
}

} // namespace

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_JITKC
