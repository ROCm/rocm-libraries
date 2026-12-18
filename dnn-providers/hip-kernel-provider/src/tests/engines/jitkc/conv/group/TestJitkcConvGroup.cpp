// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_JITKC)

#include <algorithm>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

#include <gtest/gtest.h>

#include "engines/jitkc/conv/common/JitkcConvProblem.hpp"
#include "engines/jitkc/conv/common/JitkcConvTestGraphs.hpp"
#include "engines/jitkc/conv/group/JitkcConvGroup.hpp"
#include "engines/jitkc/conv/group/JitkcConvGroupTestSupport.hpp"

/**
 * @file TestJitkcConvGroup.cpp
 * @brief Host-only checks of jitkc:conv_group_{fwd,bwd,wrw} and the _tf32 siblings: the graph gate
 *        (one refusal per gated field), the backward-data stride phases against a brute-force
 *        gather, the plan (staging, filter expansion per phase, phase fusion, the three-bf16
 *        split, the UKD's baked classes) and the kernel matchers against the real descriptors
 *        without compiling. No device is used.
 */
namespace
{

using namespace hip_kernel_provider::kernel_ingestor_engine;
using namespace hip_kernel_provider::kernel_ingestor_engine::testing;
using namespace hip_kernel_provider::kernel_ingestor_engine::testing::jitkc_conv_test;
using namespace hip_kernel_provider::kernel_ingestor_engine::testing::jitkc_conv_group_test;
using jitkc_conv::ConvDirection;

ConvShape grouped(int64_t c, int64_t groups, std::vector<int64_t> input, bool channelsLast)
{
    ConvShape shape;
    shape.c = c;
    shape.k = c;
    shape.groups = groups;
    shape.input = std::move(input);
    shape.filter.assign(shape.input.size(), 3);
    shape.prePadding.assign(shape.input.size(), 1);
    shape.postPadding.assign(shape.input.size(), 1);
    shape.stride.assign(shape.input.size(), 1);
    shape.dilation.assign(shape.input.size(), 1);
    shape.channelsLast = channelsLast;
    return shape;
}

std::optional<jitkc_conv::ConvProblem> parse(const ConvShape& shape, ConvDirection direction)
{
    const GraphFixture fixture(buildGraph(specFor(shape, direction)));
    return jitkc_conv::parseConvProblem(fixture.context(), direction);
}

std::string admitted(const ConvShape& shape, ConvDirection direction = ConvDirection::FORWARD)
{
    const auto problem = parse(shape, direction);
    return problem.has_value() ? jitkc_conv::groupAdmits(*problem) : std::string("parse declined");
}

// ---------------------------------------------------------------------------
// The graph gate
// ---------------------------------------------------------------------------

TEST(TestJitkcConvGroupAdmits, AcceptsSmallAndWideGroupsIn2dAnd3d)
{
    EXPECT_EQ(admitted(grouped(64, 16, {9, 13}, true)), "");
    EXPECT_EQ(admitted(grouped(32, 16, {9, 13}, false)), ""); // 2 channels a group
    EXPECT_EQ(admitted(grouped(64, 4, {9, 13}, true)), ""); // 16
    EXPECT_EQ(admitted(grouped(64, 2, {9, 13}, true)), ""); // 32 (wide)
    EXPECT_EQ(admitted(grouped(112, 2, {9, 13}, false)), ""); // 56 (wide)
    EXPECT_EQ(admitted(grouped(32, 8, {4, 6, 9}, true)), ""); // 3x3x3
    auto flat = grouped(32, 8, {4, 6, 9}, false);
    flat.filter = {1, 3, 3};
    flat.prePadding = flat.postPadding = {0, 1, 1};
    EXPECT_EQ(admitted(flat), "");
    auto strided = grouped(64, 16, {9, 13}, true);
    strided.stride = {2, 2};
    EXPECT_EQ(admitted(strided, ConvDirection::BACKWARD_DATA), "");
}

TEST(TestJitkcConvGroupAdmits, DeclinesEveryUnservedGraphField)
{
    const auto ungrouped = grouped(64, 1, {9, 13}, true);
    EXPECT_NE(admitted(ungrouped), "");
    auto ck = grouped(64, 16, {9, 13}, true);
    ck.k = 128;
    EXPECT_NE(admitted(ck), "");
    EXPECT_NE(admitted(grouped(48, 16, {9, 13}, true)), ""); // 3 channels a group
    EXPECT_NE(admitted(grouped(144, 2, {9, 13}, true)), ""); // 72: past 64
    EXPECT_NE(admitted(grouped(40, 2, {9, 13}, true)), ""); // 20: not a multiple of 8
    EXPECT_NE(admitted(grouped(48, 1, {9, 13}, true)), "");
    const auto notWhole = grouped(24, 3, {9, 13}, true); // 8 a group, C not a multiple of 16
    EXPECT_NE(admitted(notWhole), "");
    auto dilated = grouped(64, 16, {9, 13}, true);
    dilated.dilation = {1, 2};
    dilated.prePadding = dilated.postPadding = {1, 2};
    EXPECT_NE(admitted(dilated), "");
    auto rows = grouped(64, 16, {9, 13}, true);
    rows.stride = {1, 2};
    EXPECT_NE(admitted(rows), "");
    auto three = grouped(64, 16, {13, 13}, true);
    three.stride = {3, 3};
    EXPECT_EQ(admitted(three), ""); // forward takes any equal stride
    EXPECT_NE(admitted(three, ConvDirection::BACKWARD_DATA), "");
    auto five = grouped(64, 16, {9, 13}, true);
    five.filter = {5, 5};
    five.prePadding = five.postPadding = {2, 2};
    EXPECT_NE(admitted(five), "");
    auto twoDeep = grouped(32, 8, {4, 6, 9}, true);
    twoDeep.filter = {2, 3, 3};
    EXPECT_NE(admitted(twoDeep), "");
    auto deepStride = grouped(32, 8, {7, 6, 9}, true);
    deepStride.stride = {3, 1, 1};
    EXPECT_NE(admitted(deepStride, ConvDirection::BACKWARD_DATA), "");
}

// ---------------------------------------------------------------------------
// Stride phases: every dx position, the dy positions and filter taps the phase's compact gather
// reaches equal the brute-force set.
// ---------------------------------------------------------------------------

/// The (dy position, filter tap) pairs reaching dx position @p dx: brute force, then the phase's
/// compact gather.
std::vector<std::pair<int64_t, int64_t>>
    bruteForce(int64_t dx, int64_t out, int64_t pad, int64_t filter, int64_t stride)
{
    std::vector<std::pair<int64_t, int64_t>> pairs;
    for(int64_t z = 0; z < out; ++z)
    {
        const int64_t f = dx + pad - stride * z;
        if(f >= 0 && f < filter)
        {
            pairs.emplace_back(z, f);
        }
    }
    return pairs;
}

std::vector<std::pair<int64_t, int64_t>> compact(
    const jitkc_conv::GroupPhaseAxis& axis, int64_t j, int64_t out, int64_t filter, int64_t stride)
{
    std::vector<std::pair<int64_t, int64_t>> pairs;
    for(int64_t q = 0; q < (filter + stride - 1) / stride; ++q)
    {
        const int64_t z = j - axis.pad + q;
        const int64_t f = axis.tapBase - stride * q;
        if(z >= 0 && z < out && f >= 0 && f < filter)
        {
            pairs.emplace_back(z, f);
        }
    }
    std::sort(pairs.begin(), pairs.end());
    return pairs;
}

TEST(TestJitkcConvGroupPhases, LiveTapsAreTheCompactTapsThatReachTheFilter)
{
    // 3x3, stride 2, padding 1: row (column) phase 0 reaches filter tap 1 only, phase 1 taps 2 and 0.
    auto shape = grouped(64, 16, {9, 13}, true);
    shape.stride = {2, 2};
    const auto problem = parse(shape, ConvDirection::BACKWARD_DATA);
    ASSERT_TRUE(problem.has_value());
    const auto phases = jitkc_conv::groupPhases(*problem);
    ASSERT_EQ(phases.size(), 4u);
    // Compact taps (kr, ks), bit kr * 2 + ks: phase (0,0) one, (0,1) two along columns, (1,0) two along
    // rows, (1,1) all four.
    EXPECT_EQ(jitkc_conv::groupLiveTaps(*problem, phases, 0, 1), 0b0001);
    EXPECT_EQ(jitkc_conv::groupLiveTaps(*problem, phases, 1, 1), 0b0011);
    EXPECT_EQ(jitkc_conv::groupLiveTaps(*problem, phases, 2, 1), 0b0101);
    EXPECT_EQ(jitkc_conv::groupLiveTaps(*problem, phases, 3, 1), 0b1111);
    // Phase-fused: the four phases' masks, 4 bits apart.
    EXPECT_EQ(jitkc_conv::groupLiveTaps(*problem, phases, 0, 4), 0b1111010100110001);
    // Stride 1: one phase, every tap live.
    shape.stride = {1, 1};
    const auto unit = parse(shape, ConvDirection::BACKWARD_DATA);
    ASSERT_TRUE(unit.has_value());
    EXPECT_EQ(jitkc_conv::groupLiveTaps(*unit, jitkc_conv::groupPhases(*unit), 0, 1), (1 << 9) - 1);
}

TEST(TestJitkcConvGroupPhases, CompactGathersReachExactlyTheContributingTaps)
{
    for(int64_t stride = 1; stride <= 2; ++stride)
    {
        for(int64_t filter = 1; filter <= 3; ++filter)
        {
            for(int64_t pad = 0; pad <= 2; ++pad)
            {
                for(int64_t in = 1; in <= 9; ++in)
                {
                    const int64_t out = (in + 2 * pad - filter) / stride + 1;
                    for(int64_t phase = 0; out >= 1 && phase < stride; ++phase)
                    {
                        const auto axis
                            = jitkc_conv::groupPhaseAxis(in, pad, filter, stride, phase);
                        EXPECT_EQ(axis.out, (in - phase + stride - 1) / stride);
                        for(int64_t j = 0; j < axis.out; ++j)
                        {
                            const int64_t dx = stride * j + phase;
                            EXPECT_EQ(compact(axis, j, out, filter, stride),
                                      bruteForce(dx, out, pad, filter, stride))
                                << "in " << in << " pad " << pad << " filter " << filter
                                << " stride " << stride << " dx " << dx;
                        }
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// The plan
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

std::vector<std::string> regions(const jitkc_conv::ConvPlan& plan)
{
    std::vector<std::string> out;
    out.reserve(plan.workspace.size());
    for(const auto& region : plan.workspace)
    {
        out.push_back(region.name);
    }
    return out;
}

int64_t intOf(const jitkc_conv::ConvLaunch& launch, const std::string& name)
{
    for(const auto& [n, v] : launch.ints)
    {
        if(n == name)
        {
            return v;
        }
    }
    ADD_FAILURE() << "launch " << launch.label << " has no int " << name;
    return -1;
}

jitkc_conv::ConvPlan planOf(const ConvShape& shape,
                            ConvDirection direction,
                            const GroupConfig& config,
                            bool tf32 = false,
                            int64_t dstride = 1)
{
    const auto problem = parse(shape, direction);
    EXPECT_TRUE(problem.has_value());
    const std::string dir = direction == ConvDirection::FORWARD ? "fwd" : "bwd";
    const auto kernel
        = groupKernel("conv_group_" + dir,
                      groupKnobs(dir,
                                 std::string(jitkc_conv::jitkcDataTypeName(shape.dataType)),
                                 config,
                                 shape.filter.size() == 3 ? shape.filter[0] : 1,
                                 shape.stride.back(),
                                 dstride,
                                 tf32));
    return jitkc_conv::groupPlan(*problem, kernel, tf32);
}

TEST(TestJitkcConvGroupPlan, ChannelsLastForwardIsTheExpansionThenTheGather)
{
    const auto plan = planOf(grouped(64, 16, {9, 13}, true), ConvDirection::FORWARD, GroupConfig{});
    EXPECT_EQ(labels(plan), (std::vector<std::string>{"expand0:conv_group_expand", "gather0"}));
    EXPECT_EQ(regions(plan), std::vector<std::string>{"wexp0"});
    // 64 / 16 blocks x 9 taps x 256, f32
    EXPECT_EQ(plan.workspace.at(0).bytes, 4 * 9 * 256 * 4);
    const auto& gather = plan.launches.at(1);
    EXPECT_EQ(intOf(gather, "OH"), 9);
    EXPECT_EQ(intOf(gather, "OW"), 13);
    EXPECT_EQ(intOf(gather, "PH"), 1);
    EXPECT_EQ(intOf(gather, "YSH"), 1);
    EXPECT_EQ(intOf(plan.launches.at(0), "SWAP"), 0);
}

TEST(TestJitkcConvGroupPlan, ChannelsFirstActivationsAreTransposedOrReadInPlace)
{
    const auto shape = grouped(64, 16, {9, 13}, false);
    const auto staged = planOf(shape, ConvDirection::FORWARD, GroupConfig{});
    EXPECT_EQ(labels(staged),
              (std::vector<std::string>{"stage_in:conv_transpose",
                                        "expand0:conv_group_expand",
                                        "gather0",
                                        "stage_out:conv_transpose"}));
    EXPECT_EQ(regions(staged), (std::vector<std::string>{"in", "out", "wexp0"}));
    EXPECT_EQ(intOf(staged.launches.at(0), "rows"), 64);
    EXPECT_EQ(intOf(staged.launches.at(0), "cols"), 9 * 13);
    EXPECT_EQ(intOf(staged.launches.at(3), "rows"), 9 * 13);
    GroupConfig cf;
    cf.cf = 1;
    const auto inPlace = planOf(shape, ConvDirection::FORWARD, cf);
    EXPECT_EQ(labels(inPlace), (std::vector<std::string>{"expand0:conv_group_expand", "gather0"}));
    // An in-place config needs packed channels-first activations.
    EXPECT_TRUE(
        planOf(grouped(64, 16, {9, 13}, true), ConvDirection::FORWARD, cf).launches.empty());
}

TEST(TestJitkcConvGroupPlan, OtherStridesAreStagedByTheStridedCopy)
{
    const auto shape = grouped(64, 16, {9, 13}, true);
    auto spec = specFor(shape, ConvDirection::FORWARD);
    spec.x.strides = {int64_t{9} * 13 * 80,
                      1,
                      int64_t{13} * 80,
                      80}; // channels-last pixels padded to 80 channels
    const GraphFixture fixture(buildGraph(spec));
    const auto problem = jitkc_conv::parseConvProblem(fixture.context(), ConvDirection::FORWARD);
    ASSERT_TRUE(problem.has_value());
    const auto kernel
        = groupKernel("conv_group_fwd", groupKnobs("fwd", "f32", GroupConfig{}, 1, 1, 1, false));
    const auto plan = jitkc_conv::groupPlan(*problem, kernel, false);
    EXPECT_EQ(labels(plan),
              (std::vector<std::string>{
                  "stage_in:conv_copy_strided", "expand0:conv_group_expand", "gather0"}));
    EXPECT_EQ(intOf(plan.launches.at(0), "e5"), 64);
    EXPECT_EQ(intOf(plan.launches.at(0), "s4"), 80);
}

TEST(TestJitkcConvGroupPlan, BackwardDataRunsEachStridePhaseOrFusesThem)
{
    auto shape = grouped(64, 16, {9, 13}, true);
    shape.stride = {2, 2};
    const auto plan = planOf(shape, ConvDirection::BACKWARD_DATA, GroupConfig{});
    EXPECT_EQ(plan.launches.size(), 8u); // 4 expansions, 4 gathers
    EXPECT_EQ(intOf(plan.launches.at(0), "SWAP"), 1);
    EXPECT_EQ(intOf(plan.launches.at(0), "RSTEP"), -2);
    EXPECT_EQ(intOf(plan.launches.at(0), "RC"), 2);
    const auto& last = plan.launches.at(7);
    EXPECT_EQ(intOf(last, "YOH"), 1);
    EXPECT_EQ(intOf(last, "YOW"), 1);
    EXPECT_EQ(intOf(last, "YSH"), 2);
    EXPECT_EQ(intOf(last, "WPS"), 0); // the descriptor's phase-fused params, unused, still bound
    GroupConfig pf;
    pf.th = 2;
    pf.wp = 1;
    pf.pf = 1;
    const auto fused = planOf(shape, ConvDirection::BACKWARD_DATA, pf);
    EXPECT_EQ(fused.launches.size(), 5u); // 4 expansions, one gather
    const auto& gather = fused.launches.back();
    EXPECT_EQ(intOf(gather, "WPS"), 4 * 4 * 256); // 4 blocks x 4 compact taps x 256
    EXPECT_EQ(intOf(gather, "YOH"), 0);
    // A one-row dx has no second row phase: the fused form declines.
    auto thin = grouped(32, 8, {1, 21}, true);
    thin.stride = {2, 2};
    EXPECT_TRUE(planOf(thin, ConvDirection::BACKWARD_DATA, pf).launches.empty());
    EXPECT_FALSE(planOf(thin, ConvDirection::BACKWARD_DATA, GroupConfig{}).launches.empty());
}

// A 3-D phase-fused backward-data launch fills all 32 bits of its live-tap mask (4 row/column phases
// x 8 compact taps): bit 31 is the odd depth phase's (1, 1, 1) tap. LIVE is an i32 parameter, and jitkc
// refuses an integer outside its signed range at launch, so the plan passes the mask's bit pattern as a
// signed 32-bit value.
TEST(TestJitkcConvGroupPlan, ThreeDPhaseFusedLiveMaskBindsAsASigned32BitPattern)
{
    auto shape = grouped(32, 8, {6, 8, 8}, true);
    shape.stride = {2, 2, 2};
    const auto problem = parse(shape, ConvDirection::BACKWARD_DATA);
    ASSERT_TRUE(problem.has_value());
    const auto phases = jitkc_conv::groupPhases(*problem);
    ASSERT_EQ(phases.size(), 8u);
    // The odd depth phase (phases 4-7): both depth taps live, so bit 31 is set.
    const int64_t mask = jitkc_conv::groupLiveTaps(*problem, phases, 4, 4);
    EXPECT_EQ(mask, int64_t{0xFF553311});
    EXPECT_EQ(jitkc_conv::groupLiveTapsParam(mask), int64_t{static_cast<int32_t>(0xFF553311u)});
    GroupConfig pf;
    pf.th = 2;
    pf.wp = 1;
    pf.cb = 1;
    pf.pf = 1;
    const auto plan = planOf(shape, ConvDirection::BACKWARD_DATA, pf, false, 2);
    ASSERT_FALSE(plan.launches.empty());
    int gathers = 0;
    for(const auto& launch : plan.launches)
    {
        if(launch.auxiliary.empty())
        {
            ++gathers;
            const int64_t live = intOf(launch, "LIVE");
            EXPECT_GE(live, int64_t{std::numeric_limits<int32_t>::min()}) << launch.label;
            EXPECT_LE(live, int64_t{std::numeric_limits<int32_t>::max()}) << launch.label;
        }
    }
    EXPECT_EQ(gathers, 2); // one phase-fused gather a depth phase
    EXPECT_EQ(intOf(plan.launches.back(), "LIVE"), int64_t{static_cast<int32_t>(0xFF553311u)});
}

TEST(TestJitkcConvGroupPlan, TheUkdsFilterStrideAndDepthClassesMustBeTheGraphs)
{
    const auto shape = grouped(64, 16, {9, 13}, true);
    const auto problem = parse(shape, ConvDirection::FORWARD);
    ASSERT_TRUE(problem.has_value());
    const auto plan = [&](int64_t t, int64_t stride) {
        return jitkc_conv::groupPlan(
            *problem,
            groupKernel("conv_group_fwd",
                        groupKnobs("fwd", "f32", GroupConfig{}, t, stride, 1, false)),
            false);
    };
    EXPECT_FALSE(plan(1, 1).launches.empty());
    EXPECT_TRUE(plan(3, 1).launches.empty());
    EXPECT_TRUE(plan(1, 2).launches.empty());
    auto deep = grouped(32, 8, {5, 6, 9}, true);
    deep.stride = {2, 1, 1};
    EXPECT_FALSE(
        planOf(deep, ConvDirection::BACKWARD_DATA, GroupConfig{}, false, 2).launches.empty());
    EXPECT_TRUE(
        planOf(deep, ConvDirection::BACKWARD_DATA, GroupConfig{}, false, 1).launches.empty());
}

TEST(TestJitkcConvGroupPlan, ThreeBf16SplitsTheInputAndEachPhaseFilter)
{
    const auto shape = grouped(64, 2, {9, 13}, true);
    GroupConfig wide;
    wide.form = "wide";
    wide.cb = 0;
    wide.nbi = 2;
    wide.nbo = 2;
    wide.wp = 1;
    const auto plan = planOf(shape, ConvDirection::FORWARD, wide, true);
    EXPECT_EQ(labels(plan),
              (std::vector<std::string>{
                  "expand0:conv_group_expand", "split0:conv_tf32_split", "gather0"}));
    EXPECT_EQ(regions(plan), (std::vector<std::string>{"wexp0", "xsplit", "wsplit0"}));
    const auto& gather = plan.launches.back();
    EXPECT_EQ(intOf(gather, "XPS"), 2 * 64 * 9 * 13);
    EXPECT_EQ(intOf(gather, "WPT"), 2 * 2 * 2 * 9 * 256);
}

TEST(TestJitkcConvGroupPlan, ThreeBf16DeclinesAnInputPast32BitElements)
{
    // The parts are XPS (i32) elements apart: 2^31 - 1 input elements plan, 2^31 do not.
    GroupConfig wide;
    wide.form = "wide";
    wide.cb = 0;
    wide.nbi = 2;
    wide.nbo = 2;
    wide.wp = 1;
    auto shape = grouped(64, 2, {1, 33554431}, true);
    shape.n = 1; // 64 x 33554431 = 2^31 - 64 elements
    EXPECT_FALSE(planOf(shape, ConvDirection::FORWARD, wide, true).launches.empty());
    shape.input = {1, 33554432}; // 64 x 2^25 = 2^31
    EXPECT_TRUE(planOf(shape, ConvDirection::FORWARD, wide, true).launches.empty());
    EXPECT_FALSE(planOf(shape, ConvDirection::FORWARD, wide, false).launches.empty())
        << "the exact form has no such parameter";
}

// ---------------------------------------------------------------------------
// The engines against their real descriptors (no compile)
// ---------------------------------------------------------------------------

TEST(TestJitkcConvGroupEngine, KernelMatchersTakeTheConfigsTheirDescriptorsAdmit)
{
    if(groupDirectory().empty())
    {
        GTEST_SKIP() << "the jitkc source tree is not beside this binary";
    }
    for(const std::string arch : {"gfx942", "gfx1201"})
    {
        auto shape = grouped(64, 16, {9, 13}, true);
        shape.dataType = data_objects::DataType::HALF;
        const GraphFixture fixture(buildGraph(specFor(shape, ConvDirection::FORWARD)),
                                   gfx950Properties(arch));
        const auto pack = groupPack("conv_group_fwd");
        const auto bound = matchesGraph(pack, fixture.context());
        ASSERT_TRUE(bound.has_value());
        EXPECT_TRUE(matchesKernel(
            pack,
            fixture.context(),
            groupKernel("conv_group_fwd", groupKnobs("fwd", "f16", GroupConfig{}, 1, 1, 1, false)),
            *bound))
            << arch;
        // Another dtype, a wide config for small groups, a filter class of another graph.
        EXPECT_FALSE(matchesKernel(
            pack,
            fixture.context(),
            groupKernel("conv_group_fwd", groupKnobs("fwd", "bf16", GroupConfig{}, 1, 1, 1, false)),
            *bound));
        GroupConfig wide;
        wide.form = "wide";
        wide.cb = 0;
        wide.nbi = 2;
        wide.nbo = 2;
        EXPECT_FALSE(matchesKernel(
            pack,
            fixture.context(),
            groupKernel("conv_group_fwd", groupKnobs("fwd", "f16", wide, 1, 1, 1, false)),
            *bound));
        EXPECT_FALSE(matchesKernel(
            pack,
            fixture.context(),
            groupKernel("conv_group_fwd", groupKnobs("fwd", "f16", GroupConfig{}, 3, 1, 1, false)),
            *bound));
        EXPECT_GT(dispatchHandler(pack).workspaceBytes(
                      fixture.context(),
                      *bound,
                      groupKernel("conv_group_fwd",
                                  groupKnobs("fwd", "f16", GroupConfig{}, 1, 1, 1, false))),
                  0u);
    }
}

TEST(TestJitkcConvGroupEngine, RowsConfigsOfWideGroupsServeExactlyTheirBlocksAGroup)
{
    if(groupDirectory().empty())
    {
        GTEST_SKIP() << "the jitkc source tree is not beside this binary";
    }
    // Row streaming with nbi 2: groups of exactly 32 channels, whole groups a workgroup.
    GroupConfig rows;
    rows.form = "rows";
    rows.th = 32;
    rows.wp = 1;
    rows.cb = 4;
    rows.nbi = 2;
    rows.rs = 1;
    const auto rowsKernel
        = groupKernel("conv_group_fwd", groupKnobs("fwd", "f16", rows, 1, 1, 1, false));
    const auto pack = groupPack("conv_group_fwd");
    for(const auto& [c, g, served] :
        std::vector<std::tuple<int64_t, int64_t, bool>>{{128, 4, true}, {96, 4, false}})
    {
        auto shape = grouped(c, g, {16, 16}, true);
        shape.dataType = data_objects::DataType::HALF;
        const GraphFixture fixture(buildGraph(specFor(shape, ConvDirection::FORWARD)),
                                   gfx950Properties("gfx942"));
        const auto bound = matchesGraph(pack, fixture.context());
        ASSERT_TRUE(bound.has_value()) << c / g;
        EXPECT_EQ(matchesKernel(pack, fixture.context(), rowsKernel, *bound), served) << c / g;
    }
}

TEST(TestJitkcConvGroupEngine, FmaConfigsServeOnlyTheirDtypeAndChannelsAGroup)
{
    if(groupDirectory().empty())
    {
        GTEST_SKIP() << "the jitkc source tree is not beside this binary";
    }
    GroupConfig fma;
    fma.form = "fma";
    fma.th = 4;
    fma.wp = 0;
    fma.cb = 1;
    fma.cg = 4;
    fma.oc = 4;
    fma.px = 2;
    const auto pack = groupPack("conv_group_fwd");
    for(const auto dataType : {data_objects::DataType::FLOAT,
                               data_objects::DataType::HALF,
                               data_objects::DataType::BFLOAT16})
    {
        auto shape = grouped(64, 16, {9, 13}, true); // 4 channels a group
        shape.dataType = dataType;
        const GraphFixture fixture(buildGraph(specFor(shape, ConvDirection::FORWARD)),
                                   gfx950Properties("gfx1201"));
        const auto bound = matchesGraph(pack, fixture.context());
        ASSERT_TRUE(bound.has_value());
        // The fma catalog ships f32 only: an f32 config serves only f32 tensors.
        EXPECT_EQ(matchesKernel(
                      pack,
                      fixture.context(),
                      groupKernel("conv_group_fwd", groupKnobs("fwd", "f32", fma, 1, 1, 1, false)),
                      *bound),
                  dataType == data_objects::DataType::FLOAT);
        // A 16-bit fma config serves no tensor: the form is fp32 only (gfx942's LLVM cannot
        // select the 16-bit fma code).
        if(dataType != data_objects::DataType::FLOAT)
        {
            const std::string dt(jitkc_conv::jitkcDataTypeName(dataType));
            EXPECT_FALSE(matchesKernel(
                pack,
                fixture.context(),
                groupKernel("conv_group_fwd", groupKnobs("fwd", dt, fma, 1, 1, 1, false)),
                *bound))
                << dt;
        }
        // A config baked for another channels-a-group.
        auto other = fma;
        other.cg = 8;
        EXPECT_FALSE(matchesKernel(
            pack,
            fixture.context(),
            groupKernel("conv_group_fwd", groupKnobs("fwd", "f32", other, 1, 1, 1, false)),
            *bound));
    }
}

TEST(TestJitkcConvGroupEngine, Tf32EnginesServeFp32WideGroupsOnly)
{
    const auto pack = groupPack("conv_group_fwd_tf32");
    auto wide = grouped(64, 2, {9, 13}, true);
    {
        const GraphFixture fixture(buildGraph(specFor(wide, ConvDirection::FORWARD)),
                                   gfx950Properties("gfx942"));
        EXPECT_TRUE(matchesGraph(pack, fixture.context()).has_value());
    }
    const auto small = grouped(64, 16, {9, 13}, true);
    {
        const GraphFixture fixture(buildGraph(specFor(small, ConvDirection::FORWARD)),
                                   gfx950Properties("gfx942"));
        EXPECT_FALSE(matchesGraph(pack, fixture.context()).has_value());
    }
    wide.dataType = data_objects::DataType::HALF;
    {
        const GraphFixture fixture(buildGraph(specFor(wide, ConvDirection::FORWARD)),
                                   gfx950Properties("gfx942"));
        EXPECT_FALSE(matchesGraph(pack, fixture.context()).has_value());
    }
}

// ---------------------------------------------------------------------------
// Backward weights
// ---------------------------------------------------------------------------

std::string wrwAdmitted(const ConvShape& shape)
{
    const auto problem = parse(shape, ConvDirection::BACKWARD_WEIGHTS);
    return problem.has_value() ? jitkc_conv::groupWrwAdmits(*problem)
                               : std::string("parse declined");
}

TEST(TestJitkcConvGroupWrw, AdmitsSmallAndWideGroupsInEitherPackedLayout)
{
    EXPECT_EQ(wrwAdmitted(grouped(64, 16, {9, 13}, true)), "");
    EXPECT_EQ(wrwAdmitted(grouped(64, 16, {9, 13}, false)), "");
    EXPECT_EQ(wrwAdmitted(grouped(48, 2, {9, 13}, true)), ""); // 24 a group
    EXPECT_EQ(wrwAdmitted(grouped(64, 2, {9, 13}, true)), ""); // 32 a group
    EXPECT_EQ(wrwAdmitted(grouped(32, 8, {4, 6, 9}, true)), "");
}

TEST(TestJitkcConvGroupWrw, DeclinesEveryUnservedGraphField)
{
    EXPECT_NE(wrwAdmitted(grouped(96, 2, {9, 13}, true)), ""); // 48 a group: K3's
    EXPECT_NE(wrwAdmitted(grouped(64, 1, {9, 13}, true)), "");
    EXPECT_NE(wrwAdmitted(grouped(48, 16, {9, 13}, true)), "");
    auto dilated = grouped(64, 16, {9, 13}, true);
    dilated.dilation = {2, 2};
    dilated.prePadding = dilated.postPadding = {2, 2};
    EXPECT_NE(wrwAdmitted(dilated), "");
    auto rows = grouped(64, 16, {9, 13}, true);
    rows.stride = {2, 1};
    EXPECT_NE(wrwAdmitted(rows), "");
    auto five = grouped(64, 16, {9, 13}, true);
    five.filter = {5, 5};
    five.prePadding = five.postPadding = {2, 2};
    EXPECT_NE(wrwAdmitted(five), "");
    // x channels-last, dy channels-first
    const auto mixed = grouped(64, 16, {9, 13}, true);
    auto spec = specFor(mixed, ConvDirection::BACKWARD_WEIGHTS);
    spec.y.strides = packedStrides(spec.y.dims, false);
    const GraphFixture fixture(buildGraph(spec));
    const auto problem
        = jitkc_conv::parseConvProblem(fixture.context(), ConvDirection::BACKWARD_WEIGHTS);
    ASSERT_TRUE(problem.has_value());
    EXPECT_NE(jitkc_conv::groupWrwAdmits(*problem), "");
}

TEST(TestJitkcConvGroupWrw, SplitsFillTheDeviceInWholeRoundsWithinTheCaps)
{
    // 64 blocks on 304 units, plenty of tiles: about WRW_BLOCKS_PER_UNIT (4) deep, whole rounds.
    static_assert(jitkc_conv::WRW_BLOCKS_PER_UNIT == 4);
    const auto splits = jitkc_conv::groupWrwSplits(64, 100000, 1000, 304);
    EXPECT_GE(splits, 10);
    EXPECT_LE(splits, 19);
    // 128 channels of 4-channel groups at 56x56 in 4x7 tiles of 4 blocks, 128 images, on 304 units: the
    // original's bpu 4 split count (whole rounds), half its bpu 8 one.
    EXPECT_EQ(jitkc_conv::groupWrwSplits(2, 128 * 14 * 8, 128 * 4 * 9, 304), 608);
    // At least four tiles a split.
    EXPECT_EQ(jitkc_conv::groupWrwSplits(1, 8, 1000, 304), 2);
    // The partials within 1 GiB.
    EXPECT_EQ(jitkc_conv::groupWrwSplits(1, 1 << 30, int64_t{1} << 27, 304), 2);
    // No units count as one: 2 blocks fill it 4 deep in 2 splits.
    EXPECT_EQ(jitkc_conv::groupWrwSplits(2, 1000, 1000, 0), 2);
}

TEST(TestJitkcConvGroupWrw, ReduceGroupsAreTheSplitsRoundedUpToAPowerOfTwoAtMost16)
{
    // The original's k4WrwReduceGroups: the reduce's association, so equal splits sum bitwise alike.
    const std::vector<std::pair<int64_t, int64_t>> want{
        {1, 1}, {2, 2}, {3, 4}, {4, 4}, {5, 8}, {8, 8}, {9, 16}, {16, 16}, {17, 16}, {1216, 16}};
    for(const auto& [splits, groups] : want)
    {
        EXPECT_EQ(jitkc_conv::groupWrwReduceGroups(splits), groups) << splits << " splits";
    }
}

TEST(TestJitkcConvGroupWrw, PlanIsOneLaunchWritingDwAtOneSplit)
{
    const auto shape = grouped(64, 16, {9, 13}, true);
    const auto problem = parse(shape, ConvDirection::BACKWARD_WEIGHTS);
    ASSERT_TRUE(problem.has_value());
    const Knobs knobs{{"dtype", std::string("f16")},
                      {"form", std::string("mma")},
                      {"stride", int64_t{1}},
                      {"th", int64_t{4}},
                      {"tw", int64_t{16}},
                      {"cb", int64_t{1}},
                      {"cf", int64_t{0}},
                      {"nbi", int64_t{0}},
                      {"nbo", int64_t{0}},
                      {"cg", int64_t{0}},
                      {"px", int64_t{0}}};
    const auto plan = jitkc_conv::groupWrwPlan(*problem, groupKernel("conv_group_wrw", knobs), 304);
    ASSERT_EQ(plan.launches.size(), 1u);
    EXPECT_TRUE(plan.workspace.empty());
    EXPECT_EQ(intOf(plan.launches.at(0), "DIRECT"), 1);
    EXPECT_EQ(intOf(plan.launches.at(0), "SPLITS"), 1);
    EXPECT_EQ(intOf(plan.launches.at(0), "sC"), 1); // the channels-last graph's K R S C/g filter
    EXPECT_EQ(intOf(plan.launches.at(0), "sK"), 9 * 4);
    // A channels-first config for channels-last tensors, a stride-2 config: declined.
    auto cf = knobs;
    cf.at(6).second = int64_t{1};
    EXPECT_TRUE(jitkc_conv::groupWrwPlan(*problem, groupKernel("conv_group_wrw", cf), 304)
                    .launches.empty());
    auto st = knobs;
    st.at(2).second = int64_t{2};
    EXPECT_TRUE(jitkc_conv::groupWrwPlan(*problem, groupKernel("conv_group_wrw", st), 304)
                    .launches.empty());
}

TEST(TestJitkcConvGroupWrw, ManyTilesSplitIntoPartialsAndTheFixedOrderReduce)
{
    auto shape = grouped(64, 16, {56, 56}, true);
    shape.n = 8;
    const auto problem = parse(shape, ConvDirection::BACKWARD_WEIGHTS);
    ASSERT_TRUE(problem.has_value());
    const Knobs knobs{{"dtype", std::string("f16")},
                      {"form", std::string("mma")},
                      {"stride", int64_t{1}},
                      {"th", int64_t{4}},
                      {"tw", int64_t{16}},
                      {"cb", int64_t{1}},
                      {"cf", int64_t{0}},
                      {"nbi", int64_t{0}},
                      {"nbo", int64_t{0}},
                      {"cg", int64_t{0}},
                      {"px", int64_t{0}}};
    const auto plan = jitkc_conv::groupWrwPlan(*problem, groupKernel("conv_group_wrw", knobs), 304);
    ASSERT_EQ(plan.launches.size(), 2u);
    const int64_t splits = intOf(plan.launches.at(0), "SPLITS");
    EXPECT_GT(splits, 1);
    EXPECT_EQ(intOf(plan.launches.at(0), "DIRECT"), 0);
    // [split][64 k][4 c][9 taps] fp32
    ASSERT_EQ(plan.workspace.size(), 1u);
    EXPECT_EQ(plan.workspace.at(0).bytes, splits * 64 * 4 * 9 * 4);
    const auto& reduce = plan.launches.at(1);
    EXPECT_EQ(reduce.auxiliary, "conv_split_reduce");
    EXPECT_EQ(intOf(reduce, "splits"), splits);
    // The reduce's split groups follow the split count (the original's association).
    ASSERT_EQ(reduce.knobs.count("groups"), 1u);
    EXPECT_EQ(std::get<int64_t>(reduce.knobs.at("groups")),
              jitkc_conv::groupWrwReduceGroups(splits));
    ASSERT_EQ(reduce.floats.size(), 2u);
    EXPECT_EQ(reduce.floats.at(0).first, "alpha");
    EXPECT_EQ(reduce.floats.at(0).second, 1.0);
}

TEST(TestJitkcConvGroupWrw, KernelMatcherTakesAMultiSplitPlanWithItsReduce)
{
    if(groupDirectory().empty())
    {
        GTEST_SKIP() << "the jitkc source tree is not beside this binary";
    }
    auto shape = grouped(64, 16, {56, 56}, true);
    shape.n = 8;
    shape.dataType = data_objects::DataType::HALF;
    auto device = gfx950Properties("gfx1201");
    device.multiProcessorCount = 32;
    const GraphFixture fixture(buildGraph(specFor(shape, ConvDirection::BACKWARD_WEIGHTS)), device);
    const auto pack = groupPack("conv_group_wrw");
    const auto bound = matchesGraph(pack, fixture.context());
    ASSERT_TRUE(bound.has_value());
    const Knobs knobs{{"dtype", std::string("f16")},
                      {"form", std::string("mma")},
                      {"stride", int64_t{1}},
                      {"th", int64_t{4}},
                      {"tw", int64_t{16}},
                      {"cb", int64_t{1}},
                      {"cf", int64_t{0}},
                      {"nbi", int64_t{0}},
                      {"nbo", int64_t{0}},
                      {"cg", int64_t{0}},
                      {"px", int64_t{0}}};
    const auto kernel = groupKernel("conv_group_wrw", knobs);
    const auto problem = parse(shape, ConvDirection::BACKWARD_WEIGHTS);
    ASSERT_TRUE(problem.has_value());
    ASSERT_GT(jitkc_conv::groupWrwPlan(*problem, kernel, 32).launches.size(), 1u);
    // The reduce resolves by name from the UKD's auxiliaries and takes the plan's arguments.
    EXPECT_TRUE(matchesKernel(pack, fixture.context(), kernel, *bound));
    EXPECT_GT(dispatchHandler(pack).workspaceBytes(fixture.context(), *bound, kernel), 0u);
}

// ---------------------------------------------------------------------------
// Backward weights, TF32 sibling (three bf16 parts)
// ---------------------------------------------------------------------------

std::string wrwTf32Admitted(const ConvShape& shape)
{
    const auto problem = parse(shape, ConvDirection::BACKWARD_WEIGHTS);
    return problem.has_value() ? jitkc_conv::groupWrwTf32Admits(*problem)
                               : std::string("parse declined");
}

/// The TF32 sibling's accepted base graph: fp32, 32 channels a group (wide), channels-last.
ConvShape wrwTf32Base()
{
    return grouped(64, 2, {9, 13}, true);
}

Knobs wrwTf32Knobs(int64_t cf, int64_t stride)
{
    return {{"dtype", std::string("f32")},
            {"math", int64_t{1}},
            {"form", std::string("wide")},
            {"stride", stride},
            {"th", int64_t{4}},
            {"tw", int64_t{16}},
            {"cb", int64_t{0}},
            {"cf", cf},
            {"nbi", int64_t{2}},
            {"nbo", int64_t{1}},
            {"cg", int64_t{0}},
            {"px", int64_t{0}}};
}

TEST(TestJitkcConvGroupWrwTf32, AdmitsFp32WideGroupsInEitherPackedLayout)
{
    EXPECT_EQ(wrwTf32Admitted(wrwTf32Base()), "");
    EXPECT_EQ(wrwTf32Admitted(grouped(64, 2, {9, 13}, false)), "");
    EXPECT_EQ(wrwTf32Admitted(grouped(48, 2, {9, 13}, true)), ""); // 24 a group
    EXPECT_EQ(wrwTf32Admitted(grouped(64, 2, {4, 6, 9}, true)), ""); // 3x3x3
}

TEST(TestJitkcConvGroupWrwTf32, DeclinesEveryUnservedGraphField)
{
    // Each graph below is the accepted base with one field changed.
    ASSERT_EQ(wrwTf32Admitted(wrwTf32Base()), "");
    for(const auto dataType : {data_objects::DataType::HALF, data_objects::DataType::BFLOAT16})
    {
        auto narrow = wrwTf32Base();
        narrow.dataType = dataType;
        EXPECT_NE(wrwTf32Admitted(narrow), "");
    }
    EXPECT_NE(wrwTf32Admitted(grouped(64, 4, {9, 13}, true)), ""); // 16 a group: small
    EXPECT_NE(wrwTf32Admitted(grouped(96, 2, {9, 13}, true)), ""); // 48 a group: past 32
    EXPECT_NE(wrwTf32Admitted(grouped(64, 1, {9, 13}, true)), ""); // not grouped
    EXPECT_NE(wrwTf32Admitted(grouped(80, 2, {9, 13}, true)), ""); // 40 a group
    auto images = wrwTf32Base();
    images.n = int64_t{std::numeric_limits<int32_t>::max()} / 3 + 1; // three times past 32 bits
    EXPECT_NE(wrwTf32Admitted(images), "");
    images.n = int64_t{std::numeric_limits<int32_t>::max()} / 3;
    EXPECT_EQ(wrwTf32Admitted(images), "");
    auto dilated = wrwTf32Base();
    dilated.dilation = {2, 2};
    dilated.prePadding = dilated.postPadding = {2, 2};
    EXPECT_NE(wrwTf32Admitted(dilated), "");
    auto rows = wrwTf32Base();
    rows.stride = {2, 1};
    EXPECT_NE(wrwTf32Admitted(rows), "");
    auto five = wrwTf32Base();
    five.filter = {5, 5};
    five.prePadding = five.postPadding = {2, 2};
    EXPECT_NE(wrwTf32Admitted(five), "");
    // x channels-last, dy channels-first
    auto spec = specFor(wrwTf32Base(), ConvDirection::BACKWARD_WEIGHTS);
    spec.y.strides = packedStrides(spec.y.dims, false);
    const GraphFixture fixture(buildGraph(spec));
    const auto problem
        = jitkc_conv::parseConvProblem(fixture.context(), ConvDirection::BACKWARD_WEIGHTS);
    ASSERT_TRUE(problem.has_value());
    EXPECT_NE(jitkc_conv::groupWrwTf32Admits(*problem), "");
}

TEST(TestJitkcConvGroupWrwTf32, PlanSplitsXAndDyThenRunsTheWrwOnThreeTimesTheImages)
{
    auto shape = grouped(64, 2, {56, 56}, true);
    shape.n = 8;
    const auto problem = parse(shape, ConvDirection::BACKWARD_WEIGHTS);
    ASSERT_TRUE(problem.has_value());
    const auto kernel = groupKernel("conv_group_wrw_tf32", wrwTf32Knobs(0, 1));
    const auto plan = jitkc_conv::groupWrwTf32Plan(*problem, kernel, 304);
    ASSERT_EQ(plan.launches.size(), 3u);
    EXPECT_EQ(
        labels(plan),
        (std::vector<std::string>{"split:conv_tf32_split", "wrw", "reduce:conv_split_reduce"}));
    EXPECT_EQ(regions(plan), (std::vector<std::string>{"xs", "ys", "partial"}));
    const int64_t image = 64 * 56 * 56;
    EXPECT_EQ(plan.workspace.at(0).bytes, 3 * 8 * image * 2);
    EXPECT_EQ(plan.workspace.at(1).bytes, 3 * 8 * image * 2);
    // The split: x [hi | hi' | lo] and dy [hi | lo | hi'], each the graph's 8 packed images.
    const auto& split = plan.launches.at(0);
    EXPECT_EQ(intOf(split, "a_cg"), 8);
    EXPECT_EQ(intOf(split, "a_inner"), image);
    EXPECT_EQ(intOf(split, "a_pattern"), jitkc_conv::GROUP_WRW_TF32_X_PATTERN);
    EXPECT_EQ(intOf(split, "b_cg"), 8);
    EXPECT_EQ(intOf(split, "b_inner"), image);
    EXPECT_EQ(intOf(split, "b_pattern"), jitkc_conv::GROUP_WRW_TF32_DY_PATTERN);
    EXPECT_EQ(jitkc_conv::GROUP_WRW_TF32_X_PATTERN, 24);
    EXPECT_EQ(jitkc_conv::GROUP_WRW_TF32_DY_PATTERN, 36);
    // The wrw reads the parts as 24 images; its splits are the exact plan's for 24 images.
    const auto& wrw = plan.launches.at(1);
    EXPECT_EQ(intOf(wrw, "N"), 24);
    for(const auto& binding : wrw.pointers)
    {
        if(binding.param == "x")
        {
            EXPECT_EQ(binding.region, "xs");
        }
        if(binding.param == "dy")
        {
            EXPECT_EQ(binding.region, "ys");
        }
    }
    auto tripled = *problem;
    tripled.n = 24;
    const auto exact = jitkc_conv::groupWrwPlan(tripled, kernel, 304);
    ASSERT_FALSE(exact.launches.empty());
    EXPECT_EQ(intOf(wrw, "SPLITS"), intOf(exact.launches.front(), "SPLITS"));
    EXPECT_EQ(plan.workspace.at(2).bytes, exact.workspace.at(0).bytes);
    // A channels-first config for channels-last tensors, a stride-2 config: declined.
    EXPECT_TRUE(jitkc_conv::groupWrwTf32Plan(
                    *problem, groupKernel("conv_group_wrw_tf32", wrwTf32Knobs(1, 1)), 304)
                    .launches.empty());
    EXPECT_TRUE(jitkc_conv::groupWrwTf32Plan(
                    *problem, groupKernel("conv_group_wrw_tf32", wrwTf32Knobs(0, 2)), 304)
                    .launches.empty());
}

TEST(TestJitkcConvGroupWrwTf32, OneImageWithAnyBatchStrideReadsThePackedParts)
{
    // N 1: the graph's batch stride is free, the parts are packed images; the parts problem the
    // wrw plans on carries the packed image stride, so the layout check holds.
    auto shape = grouped(64, 2, {9, 13}, false);
    shape.n = 1;
    auto spec = specFor(shape, ConvDirection::BACKWARD_WEIGHTS);
    spec.x.strides.at(0) *= 2;
    spec.y.strides.at(0) *= 2;
    const GraphFixture fixture(buildGraph(spec));
    const auto problem
        = jitkc_conv::parseConvProblem(fixture.context(), ConvDirection::BACKWARD_WEIGHTS);
    ASSERT_TRUE(problem.has_value());
    ASSERT_EQ(jitkc_conv::groupWrwTf32Admits(*problem), "");
    const auto plan = jitkc_conv::groupWrwTf32Plan(
        *problem, groupKernel("conv_group_wrw_tf32", wrwTf32Knobs(1, 1)), 304);
    ASSERT_FALSE(plan.launches.empty());
    EXPECT_EQ(intOf(plan.launches.at(1), "N"), 3);
}

TEST(TestJitkcConvGroupWrwTf32, EngineServesFp32WideGroupsOnMfmaTargetsWithItsSplit)
{
    if(groupDirectory().empty())
    {
        GTEST_SKIP() << "the jitkc source tree is not beside this binary";
    }
    const auto pack = groupPack("conv_group_wrw_tf32");
    const auto kernel = groupKernel("conv_group_wrw_tf32", wrwTf32Knobs(0, 1));
    auto shape = grouped(64, 2, {56, 56}, true);
    shape.n = 8;
    for(const auto& [arch, served] : std::vector<std::pair<std::string, bool>>{{"gfx942", true},
                                                                               {"gfx950", true},
                                                                               {"gfx90a", true},
                                                                               {"gfx908", false},
                                                                               {"gfx1201", false}})
    {
        const GraphFixture fixture(buildGraph(specFor(shape, ConvDirection::BACKWARD_WEIGHTS)),
                                   gfx950Properties(arch));
        const auto bound = matchesGraph(pack, fixture.context());
        ASSERT_TRUE(bound.has_value()) << arch;
        // The split and the reduce resolve from the UKD's auxiliaries and take the plan's arguments.
        EXPECT_EQ(matchesKernel(pack, fixture.context(), kernel, *bound), served) << arch;
        if(served)
        {
            EXPECT_GT(dispatchHandler(pack).workspaceBytes(fixture.context(), *bound, kernel), 0u);
        }
    }
    // A half graph, a small-group graph: no graph match.
    auto half = shape;
    half.dataType = data_objects::DataType::HALF;
    auto small = grouped(64, 16, {56, 56}, true);
    for(const auto& declined : {half, small})
    {
        const GraphFixture fixture(buildGraph(specFor(declined, ConvDirection::BACKWARD_WEIGHTS)),
                                   gfx950Properties("gfx942"));
        EXPECT_FALSE(matchesGraph(pack, fixture.context()).has_value());
    }
}

} // namespace

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_JITKC
