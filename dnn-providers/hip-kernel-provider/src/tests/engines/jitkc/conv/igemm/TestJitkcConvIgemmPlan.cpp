// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_JITKC)

#include <algorithm>
#include <array>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include <gtest/gtest.h>

#include <hipdnn_test_sdk/utilities/ScopedEnvironmentVariableSetter.hpp>

#include "engines/jitkc/conv/common/JitkcConvPlan.hpp"
#include "engines/jitkc/conv/common/JitkcConvProblem.hpp"
#include "engines/jitkc/conv/common/JitkcConvTestGraphs.hpp"
#include "engines/jitkc/conv/common/JitkcConvTestTree.hpp"
#include "engines/jitkc/conv/common/JitkcConvXf32.hpp"
#include "engines/jitkc/conv/igemm/JitkcConvIgemmPlan.hpp"
#include "engines/kernel_ingestor_engine/packs/IngestorPackTestSupport.hpp"

/**
 * @file TestJitkcConvIgemmPlan.cpp
 * @brief Host-only checks of the implicit-GEMM engines' launch plan (igemmPlan): which tensors it
 *        stages and how (transpose for packed channels-first, strided copy otherwise, the
 *        reflected filter of convolution mode through negative strides), backward data's staged
 *        [g][tap][c][k] filter against the in-place one, the analytic split-K count per device
 *        family, the split plan's reduce into the output's own strides, and the kernel matcher's
 *        verdicts on the configs those plans need (no compile). No device is used.
 */
namespace
{

using namespace hip_kernel_provider::kernel_ingestor_engine;
using namespace hip_kernel_provider::kernel_ingestor_engine::testing;
using namespace hip_kernel_provider::kernel_ingestor_engine::testing::jitkc_conv_test;
using namespace hip_kernel_provider::kernel_ingestor_engine::testing::jitkc_conv_tree_test;
using hipdnn_flatbuffers_sdk::data_objects::ConvMode;
using hipdnn_flatbuffers_sdk::data_objects::DataType;
using jitkc_conv::ConvDirection;
using jitkc_conv::ConvLaunch;
using jitkc_conv::ConvPlan;

hipdnn_plugin_sdk::ingestor::DeviceProperties deviceOf(const std::string& arch, int units)
{
    auto properties = testDeviceProperties();
    properties.gcnArchName = arch;
    properties.multiProcessorCount = units;
    properties.warpSize = arch.rfind("gfx1", 0) == 0 ? 32 : 64;
    return properties;
}

ConvShape nhwc3x3()
{
    ConvShape shape;
    shape.c = 64;
    shape.k = 64;
    shape.input = {12, 10};
    shape.filter = {3, 3};
    shape.prePadding = {1, 1};
    shape.postPadding = {1, 1};
    shape.channelsLast = true;
    shape.dataType = DataType::HALF;
    return shape;
}

/// Few output positions over a deep reduction: under-fills every device.
ConvShape deep()
{
    ConvShape shape = nhwc3x3();
    shape.n = 1;
    shape.c = 512;
    shape.k = 64;
    shape.input = {7, 7};
    return shape;
}

struct Knobs
{
    std::string dtype = "f16";
    std::string atom = "mfma32";
    int64_t bm = 128, bn = 128, bk = 32, wm = 2, wn = 2, vec = 8;
    int64_t wdirect = 0, split = 0, pack = 0, flex = 0, patch = 0, fuse = 0, cf = 0, cfx = 0,
            halo = 0;
};

std::filesystem::path igemmDirectory()
{
#ifdef HKP_JITKC_ENGINES_DIR
    auto directory = (std::filesystem::path(HKP_JITKC_ENGINES_DIR) / "conv") / "igemm" / "kernels"
                     / "conv_igemm";
    if(std::filesystem::is_regular_file(directory / "conv_igemm_fwd.jitkcd.json"))
    {
        return directory;
    }
#endif
    return {};
}

/// The auxiliaries field `jitkc hipdnn` writes into each UKD (descriptor hipdnn.auxiliaries).
const char* const IGEMM_AUXILIARIES
    = R"({"conv_igemm_col2im": "conv_igemm_col2im.jitkcd.json", )"
      R"("conv_igemm_expand": "conv_igemm_expand.jitkcd.json", )"
      R"("conv_copy_strided": )"
      R"("../../../common/kernels/conv_copy_strided/conv_copy_strided.jitkcd.json", )"
      R"("conv_transpose": "../../../common/kernels/conv_transpose/conv_transpose.jitkcd.json", )"
      R"("conv_split_reduce": )"
      R"("../../../common/kernels/conv_split_reduce/conv_split_reduce.jitkcd.json"})";

hipdnn_plugin_sdk::ingestor::KernelDefinition igemmKernel(ConvDirection direction, const Knobs& k)
{
    const bool forward = direction == ConvDirection::FORWARD;
    const std::string name = forward ? "conv_igemm_fwd" : "conv_igemm_bwd";
    hipdnn_plugin_sdk::ingestor::KernelDefinition kernel;
    kernel.name = name + "." + k.dtype + "." + k.atom;
    kernel.source.kind = hipdnn_plugin_sdk::ingestor::KernelSourceKind::JITKC;
    kernel.source.sourceFile = name + ".jitkcd.json";
    kernel.metadata = {{"dir", std::string(forward ? "fwd" : "bwd")},
                       {"dtype", k.dtype},
                       {"atom", k.atom},
                       {"bm", k.bm},
                       {"bn", k.bn},
                       {"bk", k.bk},
                       {"wm", k.wm},
                       {"wn", k.wn},
                       {"vec", k.vec},
                       {"xcd", int64_t{0}},
                       {"halo", k.halo},
                       {"swz", int64_t{0}},
                       {"dma", int64_t{0}},
                       {"pack", k.pack},
                       {"split", k.split},
                       {"flex", k.flex},
                       {"patch", k.patch},
                       {"fuse", k.fuse},
                       {"cf", k.cf},
                       {"cfx", k.cfx}};
    if(!forward)
    {
        kernel.metadata.emplace("wdirect", k.wdirect);
    }
    kernel.metadata.emplace(jitkc_conv::AUXILIARIES_FIELD, std::string(IGEMM_AUXILIARIES));
    kernel.originDirectory = igemmDirectory();
    kernel.treeRoot = convTreeRoot(kernel.originDirectory);
    return kernel;
}

/// The plan of @p knobs for the graph @p spec on @p device.
ConvPlan planOf(const ConvGraphSpec& spec,
                const Knobs& knobs,
                const hipdnn_plugin_sdk::ingestor::DeviceProperties& device
                = deviceOf("gfx942", 304))
{
    const GraphFixture fixture(buildGraph(spec), device);
    const auto problem = jitkc_conv::parseConvProblem(fixture.context(), spec.direction);
    EXPECT_TRUE(problem.has_value());
    if(!problem.has_value())
    {
        return {};
    }
    return jitkc_conv::igemmPlan(*problem, fixture.context(), igemmKernel(spec.direction, knobs));
}

std::vector<std::string> labelsOf(const ConvPlan& plan)
{
    std::vector<std::string> labels;
    labels.reserve(plan.launches.size());
    for(const auto& launch : plan.launches)
    {
        labels.push_back(launch.label + (launch.auxiliary.empty() ? "" : ":" + launch.auxiliary));
    }
    return labels;
}

std::vector<std::string> regionsOf(const ConvPlan& plan)
{
    std::vector<std::string> names;
    names.reserve(plan.workspace.size());
    for(const auto& region : plan.workspace)
    {
        names.push_back(region.name);
    }
    return names;
}

int64_t intOf(const ConvLaunch& launch, const std::string& name)
{
    for(const auto& [n, v] : launch.ints)
    {
        if(n == name)
        {
            return v;
        }
    }
    ADD_FAILURE() << launch.label << " has no int " << name;
    return 0;
}

const ConvLaunch& launchNamed(const ConvPlan& plan, const std::string& label)
{
    for(const auto& launch : plan.launches)
    {
        if(launch.label == label)
        {
            return launch;
        }
    }
    ADD_FAILURE() << "no launch " << label;
    return plan.launches.front();
}

std::string regionOf(const ConvLaunch& launch, const std::string& param)
{
    for(const auto& binding : launch.pointers)
    {
        if(binding.param == param)
        {
            return binding.region;
        }
    }
    ADD_FAILURE() << launch.label << " binds no " << param;
    return {};
}

constexpr std::array<ConvDirection, 2> DIRECTIONS
    = {ConvDirection::FORWARD, ConvDirection::BACKWARD_DATA};

// ---------------------------------------------------------------------------
// Staging
// ---------------------------------------------------------------------------

TEST(TestJitkcConvIgemmPlan, ChannelsLastNeedsNoStaging)
{
    for(const auto direction : DIRECTIONS)
    {
        Knobs k;
        k.wdirect = 1;
        const auto plan = planOf(specFor(nhwc3x3(), direction), k);
        EXPECT_EQ(labelsOf(plan), std::vector<std::string>{"main"});
        EXPECT_TRUE(plan.workspace.empty());
        EXPECT_EQ(intOf(plan.launches.front(), "xcds"), 8);
    }
}

TEST(TestJitkcConvIgemmPlan, ChannelsFirstActivationsAreTransposedInAndOut)
{
    auto shape = nhwc3x3();
    shape.channelsLast = false;
    // Forward: x in, y out; the K C R S filter by a transpose per output channel.
    const auto fwd = planOf(specFor(shape, ConvDirection::FORWARD), Knobs{});
    EXPECT_EQ(labelsOf(fwd),
              (std::vector<std::string>{"stage_in:conv_transpose",
                                        "stage_w:conv_transpose",
                                        "main",
                                        "stage_out:conv_transpose"}));
    EXPECT_EQ(regionsOf(fwd), (std::vector<std::string>{"in_cl", "w_st", "out_cl"}));
    ASSERT_EQ(fwd.epilogueLaunches.size(), 1u);
    EXPECT_EQ(fwd.epilogueLaunches.front().launch, 2u);
    const auto& in = launchNamed(fwd, "stage_in");
    EXPECT_EQ(intOf(in, "batches"), 2);
    EXPECT_EQ(intOf(in, "rows"), 64);
    EXPECT_EQ(intOf(in, "cols"), 120);
    const auto& w = launchNamed(fwd, "stage_w");
    EXPECT_EQ(intOf(w, "batches"), 64);
    EXPECT_EQ(intOf(w, "rows"), 64);
    EXPECT_EQ(intOf(w, "cols"), 9);
    const auto& main = launchNamed(fwd, "main");
    EXPECT_EQ(regionOf(main, "x"), "in_cl");
    EXPECT_EQ(regionOf(main, "w"), "w_st");
    EXPECT_EQ(regionOf(main, "y"), "out_cl");

    // Backward data: dy in, dx out; the staged [g][tap][c][k] filter by a strided copy.
    const auto bwd = planOf(specFor(shape, ConvDirection::BACKWARD_DATA), Knobs{});
    EXPECT_EQ(labelsOf(bwd),
              (std::vector<std::string>{"stage_in:conv_transpose",
                                        "stage_w:conv_copy_strided",
                                        "main",
                                        "stage_out:conv_transpose"}));
    const auto& bmain = launchNamed(bwd, "main");
    EXPECT_EQ(regionOf(bmain, "y"), "in_cl");
    EXPECT_EQ(regionOf(bmain, "x"), "out_cl");
}

TEST(TestJitkcConvIgemmPlan, ChannelsFirstOutputConfigsWriteItInPlace)
{
    for(const auto direction : DIRECTIONS)
    {
        auto shape = nhwc3x3();
        shape.channelsLast = false;
        Knobs k;
        k.cf = 1;
        const auto plan = planOf(specFor(shape, direction), k);
        ASSERT_FALSE(plan.launches.empty());
        EXPECT_EQ(plan.launches.back().label, "main");
        EXPECT_EQ(regionOf(plan.launches.back(), direction == ConvDirection::FORWARD ? "y" : "x"),
                  "");
        // Only channels-first outputs.
        EXPECT_TRUE(planOf(specFor(nhwc3x3(), direction), k).launches.empty());
    }
}

TEST(TestJitkcConvIgemmPlan, ChannelsFirstInputConfigsReadItInPlace)
{
    for(const auto direction : DIRECTIONS)
    {
        auto shape = nhwc3x3();
        shape.channelsLast = false;
        Knobs k;
        k.cf = 1;
        k.cfx = 1;
        k.halo = 1;
        const auto plan = planOf(specFor(shape, direction), k);
        ASSERT_FALSE(plan.launches.empty());
        const bool forward = direction == ConvDirection::FORWARD;
        // No activation staged: the main launch reads the graph's input and writes its output.
        for(const auto& launch : plan.launches)
        {
            EXPECT_EQ(launch.label.rfind("stage_in", 0), std::string::npos);
            EXPECT_EQ(launch.label.rfind("stage_out", 0), std::string::npos);
        }
        const auto& main = launchNamed(plan, "main");
        EXPECT_EQ(regionOf(main, forward ? "x" : "y"), "");
        EXPECT_EQ(regionOf(main, forward ? "y" : "x"), "");
        // Only channels-first inputs.
        EXPECT_TRUE(planOf(specFor(nhwc3x3(), direction), k).launches.empty());
    }
}

TEST(TestJitkcConvIgemmPlan, OtherStridesAreCopied)
{
    auto spec = specFor(nhwc3x3(), ConvDirection::FORWARD);
    const int64_t row = spec.x.dims[1] + 8;
    spec.x.strides = {spec.x.dims[2] * spec.x.dims[3] * row, 1, spec.x.dims[3] * row, row};
    const Knobs k;
    const auto plan = planOf(spec, k);
    EXPECT_EQ(labelsOf(plan), (std::vector<std::string>{"stage_in:conv_copy_strided", "main"}));
    const auto& in = launchNamed(plan, "stage_in");
    // (1, n, d, h, w, c) from the padded rows into packed channels-last.
    EXPECT_EQ(intOf(in, "e5"), 64);
    EXPECT_EQ(intOf(in, "s4"), row);
    EXPECT_EQ(intOf(in, "d4"), 64);
}

TEST(TestJitkcConvIgemmPlan, ConvolutionModeReflectsTheFilterThroughNegativeStrides)
{
    auto shape = nhwc3x3();
    shape.filter = {3, 2};
    shape.postPadding = {1, 0};
    auto spec = specFor(shape, ConvDirection::FORWARD);
    spec.mode = ConvMode::CONVOLUTION;
    const auto plan = planOf(spec, Knobs{});
    EXPECT_EQ(labelsOf(plan), (std::vector<std::string>{"stage_w:conv_copy_strided", "main"}));
    const auto& w = launchNamed(plan, "stage_w");
    // (1, k, t, r, s, c) of a K R S C filter (2-D: t of extent 1): r and s run backwards from
    // the last tap.
    EXPECT_EQ(intOf(w, "s3"), -2 * 64);
    EXPECT_EQ(intOf(w, "s4"), -64);
    EXPECT_EQ(w.pointers.front().offsetBytes, (2 * 2 * 64 + 1 * 64) * 2);
}

TEST(TestJitkcConvIgemmPlan, BackwardDataFilterFormFollowsWdirect)
{
    const auto spec = specFor(nhwc3x3(), ConvDirection::BACKWARD_DATA);
    const Knobs staged;
    const auto plan = planOf(spec, staged);
    EXPECT_EQ(labelsOf(plan), (std::vector<std::string>{"stage_w:conv_transpose", "main"}));
    const auto& w = launchNamed(plan, "stage_w");
    EXPECT_EQ(intOf(w, "batches"), 1);
    EXPECT_EQ(intOf(w, "rows"), 64);
    EXPECT_EQ(intOf(w, "cols"), 9 * 64);
    Knobs direct;
    direct.wdirect = 1;
    EXPECT_EQ(labelsOf(planOf(spec, direct)), std::vector<std::string>{"main"});
    // In place needs K T R S C/g: a K C R S filter declines the direct config.
    auto kcrs = spec;
    kcrs.w.strides = packedStrides(kcrs.w.dims, false);
    EXPECT_TRUE(planOf(kcrs, direct).launches.empty());
    EXPECT_FALSE(planOf(kcrs, staged).launches.empty());
}

// ---------------------------------------------------------------------------
// Split-K
// ---------------------------------------------------------------------------

std::optional<jitkc_conv::ConvProblem> problemOf(const ConvGraphSpec& spec,
                                                 const GraphFixture& fixture)
{
    return jitkc_conv::parseConvProblem(fixture.context(), spec.direction);
}

int64_t splitsOf(const ConvShape& shape,
                 ConvDirection direction,
                 const Knobs& k,
                 const hipdnn_plugin_sdk::ingestor::DeviceProperties& device)
{
    const auto spec = specFor(shape, direction);
    const GraphFixture fixture(buildGraph(spec), device);
    const auto problem = problemOf(spec, fixture);
    EXPECT_TRUE(problem.has_value());
    const auto config = jitkc_conv::igemmConfigOf(igemmKernel(direction, k));
    EXPECT_TRUE(config.has_value());
    return problem.has_value() && config.has_value()
               ? jitkc_conv::igemmSplitsFor(*problem, *config, device)
               : 0;
}

TEST(TestJitkcConvIgemmPlan, SplitCountFollowsTheOriginalsAnalyticPlan)
{
    const auto fwd = ConvDirection::FORWARD;
    // One 128 x 128 tile over 144 k-steps: gfx9 wants 2 blocks a CU (at least 2 k-steps a
    // split), capped at 16.
    EXPECT_EQ(splitsOf(deep(), fwd, Knobs{}, deviceOf("gfx942", 304)), 16);
    // WGP-reporting RDNA: 1 block a WGP and at least 64 k-steps a split.
    Knobs wmma;
    wmma.atom = "wmma";
    wmma.bn = 64;
    wmma.wn = 4;
    EXPECT_EQ(splitsOf(deep(), fwd, wmma, deviceOf("gfx1201", 32)), 2);
    // A filled grid does not split; no units reported, no plan.
    EXPECT_EQ(splitsOf(nhwc3x3(), fwd, Knobs{}, deviceOf("gfx90a", 1)), 1);
    EXPECT_EQ(splitsOf(deep(), fwd, Knobs{}, deviceOf("gfx942", 0)), 1);
    // A short reduction keeps at least 2 k-steps a split: 9 k-steps, at most 4 splits.
    auto shallow = deep();
    shallow.c = 32;
    EXPECT_EQ(splitsOf(shallow, fwd, Knobs{}, deviceOf("gfx942", 304)), 4);
}

TEST(TestJitkcConvIgemmPlan, FlexTileSplitsByRoundCost)
{
    const auto fwd = ConvDirection::FORWARD;
    Knobs flex;
    flex.atom = "mfma16";
    flex.bm = 256;
    flex.bn = 128;
    flex.bk = 64;
    flex.wm = 4;
    flex.wn = 2;
    flex.flex = 1;
    // One tile of 72 k-steps on 304 CUs (one flex block a CU): the first count of the fewest k-steps
    // a round, 15 splits of 5 steps plus the split cost of 14 (16 splits cost the same).
    EXPECT_EQ(splitsOf(deep(), fwd, flex, deviceOf("gfx942", 304)), 15);
    // The 256-wide forward runs unsplit on grids under the units; backward data still splits.
    flex.bn = 256;
    flex.bk = 32;
    EXPECT_EQ(splitsOf(deep(), fwd, flex, deviceOf("gfx942", 304)), 1);
    // gfx950's LDS-DMA flex tile fills a CU's LDS too: 256 tiles of 72 k-steps on 256 CUs are one
    // round, so splitting in two (two rounds of 36 + 20 k-steps) costs more and the plan runs unsplit.
    Knobs dma = flex;
    dma.atom = "mfma16x32";
    dma.bn = 128;
    dma.bk = 64;
    auto round = nhwc3x3();
    round.n = 1;
    round.c = 512;
    round.k = 512;
    round.input = {128, 128};
    EXPECT_EQ(splitsOf(round, fwd, dma, deviceOf("gfx950", 256)), 1);
    auto wide = deep(); // backward data over 512 output channels into 64 input channels
    wide.c = 64;
    wide.k = 512;
    EXPECT_GT(splitsOf(wide, ConvDirection::BACKWARD_DATA, flex, deviceOf("gfx942", 304)), 1);
}

TEST(TestJitkcConvIgemmPlan, Col2imWritesColumnsAndSumsThemIntoDx)
{
    auto shape = nhwc3x3();
    shape.c = 16;
    shape.k = 24;
    shape.input = {4, 5};
    shape.prePadding = {0, 0};
    shape.postPadding = {0, 0};
    shape.channelsLast = false; // K C R S filter, NCHW dx: staged filter, no copy-out
    Knobs k;
    k.patch = 3;
    k.wdirect = 1;
    const auto plan = planOf(specFor(shape, ConvDirection::BACKWARD_DATA), k);
    EXPECT_EQ(labelsOf(plan),
              (std::vector<std::string>{"stage_in:conv_transpose",
                                        "stage_w:conv_transpose",
                                        "main",
                                        "col2im:conv_igemm_col2im"}));
    EXPECT_EQ(regionsOf(plan), (std::vector<std::string>{"in_cl", "w_st", "columns"}));
    EXPECT_EQ(plan.workspace.back().bytes, 2 * 2 * 3 * 16 * 9 * 4);
    EXPECT_EQ(regionOf(launchNamed(plan, "main"), "x"), "columns");
    EXPECT_EQ(regionOf(launchNamed(plan, "col2im"), "x"), "");
    // A patch convolution takes the patch view instead.
    auto patch = nhwc3x3();
    patch.input = {12, 9};
    patch.filter = {3, 3};
    patch.stride = {3, 3};
    patch.prePadding = {0, 0};
    patch.postPadding = {0, 0};
    EXPECT_TRUE(planOf(specFor(patch, ConvDirection::BACKWARD_DATA), k).launches.empty());
}

TEST(TestJitkcConvIgemmPlan, GroupFusionExpandsTheFilterAndRunsFewerGroups)
{
    for(const auto direction : DIRECTIONS)
    {
        auto shape = nhwc3x3();
        shape.c = 32;
        shape.k = 32;
        shape.groups = 8; // groups of 4 channels
        Knobs k;
        k.fuse = 4;
        k.wdirect = 1;
        const auto plan = planOf(specFor(shape, direction), k);
        EXPECT_EQ(labelsOf(plan), (std::vector<std::string>{"expand_w:conv_igemm_expand", "main"}));
        EXPECT_EQ(regionsOf(plan), std::vector<std::string>{"w_fused"});
        EXPECT_EQ(plan.workspace.front().bytes, 32 * 9 * 4 * 4 * 2);
        EXPECT_EQ(intOf(launchNamed(plan, "main"), "G"), 2);
        EXPECT_EQ(intOf(launchNamed(plan, "expand_w"), "fuse"), 4);
        EXPECT_EQ(regionOf(launchNamed(plan, "main"), "w"), "w_fused");
        k.fuse = 16; // 8 groups are no multiple of 16
        EXPECT_TRUE(planOf(specFor(shape, direction), k).launches.empty());
    }
}

TEST(TestJitkcConvIgemmPlan, FlexTailSplitRunsWholeRoundsUnsplit)
{
    // 314 row tiles of one column tile on 304 CUs, 72 k-steps each: the first 304 tiles fill one
    // round unsplit; the last 10 split 15 ways (5 steps + the split cost of 14 a round).
    auto shape = nhwc3x3();
    shape.n = 314;
    shape.c = 512;
    shape.k = 128;
    shape.input = {16, 16};
    Knobs flex;
    flex.atom = "mfma16";
    flex.bm = 256;
    flex.bn = 128;
    flex.bk = 64;
    flex.wm = 4;
    flex.wn = 2;
    flex.flex = 1;
    flex.split = 1;
    const auto spec = specFor(shape, ConvDirection::FORWARD);
    const auto plan = planOf(spec, flex);
    EXPECT_EQ(labelsOf(plan),
              (std::vector<std::string>{"head", "main", "reduce:conv_split_reduce"}));
    ASSERT_EQ(plan.launchGrids.size(), 2u);
    EXPECT_EQ(plan.launchGrids[0].launch, 0u);
    EXPECT_EQ(plan.launchGrids[0].grid[0], 304);
    EXPECT_EQ(plan.launchGrids[1].launch, 1u);
    EXPECT_EQ(plan.launchGrids[1].grid[0], 10);
    const auto& head = launchNamed(plan, "head");
    EXPECT_EQ(regionOf(head, "y"), "");
    const auto& reduce = launchNamed(plan, "reduce");
    EXPECT_EQ(intOf(reduce, "splits"), 15);
    // The tail's 10 x 256 rows of 128 channels as rows of the reduce's full 1024-element width.
    EXPECT_EQ(intOf(reduce, "slab"), 10 * 256 * 128);
    EXPECT_EQ(intOf(reduce, "e4"), 10 * 256 * 128 / 1024);
    EXPECT_EQ(intOf(reduce, "e5"), 1024);
    EXPECT_EQ(intOf(reduce, "y_s4"), 1024);
    EXPECT_EQ(reduce.pointers.back().offsetBytes, int64_t{304} * 256 * 128 * 2);
    EXPECT_EQ(plan.workspace.back().bytes, 15 * 10 * 256 * 128 * 4);
}

TEST(TestJitkcConvIgemmPlan, SplitPlansReduceIntoTheOutputsOwnStrides)
{
    for(const auto direction : DIRECTIONS)
    {
        auto shape = deep();
        shape.channelsLast = false; // the reduce writes NCHW itself: no copy-out
        Knobs k;
        k.split = 1;
        const auto plan = planOf(specFor(shape, direction), k);
        EXPECT_EQ(labelsOf(plan),
                  (std::vector<std::string>{"stage_in:conv_transpose",
                                            direction == ConvDirection::FORWARD
                                                ? "stage_w:conv_transpose"
                                                : "stage_w:conv_copy_strided",
                                            "main",
                                            "reduce:conv_split_reduce"}));
        EXPECT_EQ(regionsOf(plan), (std::vector<std::string>{"in_cl", "w_st", "partials"}));
        const auto& main = launchNamed(plan, "main");
        const auto& reduce = launchNamed(plan, "reduce");
        EXPECT_EQ(intOf(main, "splits"), intOf(reduce, "splits"));
        EXPECT_GT(intOf(reduce, "splits"), 1);
        EXPECT_EQ(regionOf(main, direction == ConvDirection::FORWARD ? "y" : "x"), "partials");
        EXPECT_EQ(regionOf(reduce, "partial"), "partials");
        EXPECT_EQ(regionOf(reduce, "y"), "");
        // The output channel's stride in the graph's NCHW tensor: one plane of 7 x 7.
        EXPECT_EQ(intOf(reduce, "y_s5"), 49);
        EXPECT_EQ(intOf(reduce, "e5"), direction == ConvDirection::FORWARD ? 64 : 512);
        // A fused epilogue applies at the reduce (the last launch), on its own hook coordinates.
        ASSERT_EQ(plan.epilogueLaunches.size(), 1u);
        EXPECT_EQ(plan.epilogueLaunches.front().launch, plan.launches.size() - 1);
        ASSERT_TRUE(plan.epilogueLaunches.front().hook.has_value());
        EXPECT_EQ(plan.epilogueLaunches.front().hook->coords,
                  (std::array<std::string, 5>{"i1", "i5", "i2", "i3", "i4"}));
    }
}

int64_t knobOf(const ConvLaunch& launch, const std::string& name)
{
    const auto it = launch.knobs.find(name);
    if(it == launch.knobs.end() || !std::holds_alternative<int64_t>(it->second))
    {
        ADD_FAILURE() << launch.label << " has no int knob " << name;
        return 0;
    }
    return std::get<int64_t>(it->second);
}

/// The flex tile of the tail-split test: 256 x 128 x 64, register-staged.
Knobs flexSplitKnobs()
{
    Knobs flex;
    flex.atom = "mfma16";
    flex.bm = 256;
    flex.bn = 128;
    flex.bk = 64;
    flex.wm = 4;
    flex.wn = 2;
    flex.flex = 1;
    flex.split = 1;
    return flex;
}

TEST(TestJitkcConvIgemmPlan, SplitReduceAddsSplitsInTheOriginalsOrder)
{
    // The original's ConvIgemmReduce adds the splits one after the other from +0: one lane group
    // (groups 1), whatever the split count, so the sums are bitwise the original's. Lane groups
    // (the grouped wrw reduce's power of two) would reassociate them.
    std::vector<ConvPlan> plans;
    for(const auto direction : DIRECTIONS)
    {
        for(const bool channelsLast : {false, true})
        {
            auto shape = deep();
            shape.channelsLast = channelsLast;
            Knobs k;
            k.split = 1;
            plans.push_back(planOf(specFor(shape, direction), k));
        }
    }
    auto tail = nhwc3x3();
    tail.n = 314;
    tail.c = 512;
    tail.k = 128;
    tail.input = {16, 16};
    plans.push_back(planOf(specFor(tail, ConvDirection::FORWARD), flexSplitKnobs()));
    for(const auto& plan : plans)
    {
        ASSERT_FALSE(plan.launches.empty());
        const auto& reduce = launchNamed(plan, "reduce");
        EXPECT_GT(intOf(reduce, "splits"), 1);
        EXPECT_EQ(knobOf(reduce, "groups"), 1);
    }
    // 15 and 16 splits alike (the tail plan and the deep forward plan): still one group.
    EXPECT_EQ(intOf(launchNamed(plans.back(), "reduce"), "splits"), 15);
    EXPECT_EQ(intOf(launchNamed(plans.front(), "reduce"), "splits"), 16);
}

TEST(TestJitkcConvIgemmPlan, PackedSplitReduceWalksFullLaneRows)
{
    // A packed channels-last output is one run indexed like the partials: the reduce walks it in
    // rows of the widest 4 x 2^k (at most 1024) dividing it, so no lane idles. 7 x 7 x 384 =
    // 2^7 x 147 elements: rows of 128 (rows of the 384 channels would leave a quarter idle).
    auto shape = deep();
    shape.k = 384;
    Knobs k;
    k.split = 1;
    const auto fwd = planOf(specFor(shape, ConvDirection::FORWARD), k);
    ASSERT_FALSE(fwd.launches.empty());
    const auto& reduce = launchNamed(fwd, "reduce");
    EXPECT_EQ(intOf(reduce, "slab"), 49 * 384);
    EXPECT_EQ(intOf(reduce, "e3"), 1);
    EXPECT_EQ(intOf(reduce, "e4"), 147);
    EXPECT_EQ(intOf(reduce, "e5"), 128);
    EXPECT_EQ(intOf(reduce, "y_s4"), 128);
    EXPECT_EQ(intOf(reduce, "y_s5"), 1);
    EXPECT_EQ(reduce.pointers.back().offsetBytes, 0);
    // Backward data into 512 channels: 7 x 7 x 512 = 2^9 x 49, rows of 512.
    const auto bwd = planOf(specFor(deep(), ConvDirection::BACKWARD_DATA), k);
    ASSERT_FALSE(bwd.launches.empty());
    EXPECT_EQ(intOf(launchNamed(bwd, "reduce"), "e4"), 49);
    EXPECT_EQ(intOf(launchNamed(bwd, "reduce"), "e5"), 512);
    // A run that 4 does not divide (7 x 7 x 70) keeps rows of the output channels, through the
    // output's own strides (h, w, k).
    shape.k = 70;
    const auto odd = planOf(specFor(shape, ConvDirection::FORWARD), k);
    ASSERT_FALSE(odd.launches.empty());
    EXPECT_EQ(intOf(launchNamed(odd, "reduce"), "e3"), 7);
    EXPECT_EQ(intOf(launchNamed(odd, "reduce"), "e4"), 7);
    EXPECT_EQ(intOf(launchNamed(odd, "reduce"), "e5"), 70);
    EXPECT_EQ(intOf(launchNamed(odd, "reduce"), "y_s4"), 70);
}

TEST(TestJitkcConvIgemmPlan, FusedSplitReduceKeepsChannelRows)
{
    // A fused epilogue reads the channel coordinate (i5) at the reduce: its rows stay the output
    // channels even where the run would take full lane rows.
    auto shape = deep();
    shape.k = 384;
    Knobs k;
    k.split = 1;
    const auto spec = specFor(shape, ConvDirection::FORWARD);
    const auto device = deviceOf("gfx942", 304);
    const GraphFixture fixture(buildGraph(spec), device);
    auto problem = problemOf(spec, fixture);
    ASSERT_TRUE(problem.has_value());
    jitkc_conv::EpilogueStep relu;
    relu.op = "relu";
    problem->epilogue.steps.push_back(relu);
    const auto plan = jitkc_conv::igemmPlan(
        *problem, fixture.context(), igemmKernel(ConvDirection::FORWARD, k));
    ASSERT_FALSE(plan.launches.empty());
    const auto& reduce = launchNamed(plan, "reduce");
    EXPECT_EQ(knobOf(reduce, "groups"), 1);
    EXPECT_EQ(intOf(reduce, "e4"), 7);
    EXPECT_EQ(intOf(reduce, "e5"), 384);
    EXPECT_EQ(intOf(reduce, "y_s4"), 384);
    EXPECT_EQ(intOf(reduce, "y_s5"), 1);
}

TEST(TestJitkcConvIgemmPlan, SplitConfigsRunOnlyWhereThePlanSplits)
{
    Knobs k;
    k.split = 1;
    EXPECT_FALSE(planOf(specFor(deep(), ConvDirection::FORWARD), k).launches.empty());
    EXPECT_TRUE(planOf(specFor(nhwc3x3(), ConvDirection::FORWARD), k, deviceOf("gfx90a", 1))
                    .launches.empty());
}

// ---------------------------------------------------------------------------
// Grids past one dispatch: 2^32 - 1 work items along x (the row tiles)
// ---------------------------------------------------------------------------

/// A pointwise 16-bit channels-last batch of @p n images of @p side x @p side, one channel.
ConvShape pointwise(int64_t n, int64_t side)
{
    ConvShape shape;
    shape.n = n;
    shape.c = 1;
    shape.k = 1;
    shape.input = {side, side};
    shape.filter = {1, 1};
    shape.channelsLast = true;
    shape.dataType = DataType::HALF;
    return shape;
}

/// The plan of @p knobs for @p spec and the decline reason (empty when it plans).
std::pair<ConvPlan, std::string> planWhy(const ConvGraphSpec& spec, const Knobs& knobs)
{
    const GraphFixture fixture(buildGraph(spec), deviceOf("gfx950", 256));
    const auto problem = jitkc_conv::parseConvProblem(fixture.context(), spec.direction);
    EXPECT_TRUE(problem.has_value());
    if(!problem.has_value())
    {
        return {};
    }
    std::string why;
    auto plan = jitkc_conv::igemmPlan(
        *problem, fixture.context(), igemmKernel(spec.direction, knobs), &why);
    return {std::move(plan), why};
}

TEST(TestJitkcConvIgemmPlan, GridsPastOneDispatchRunAsBatchSlices)
{
    // 131073 images of 128 x 128: 2^31 + 2^14 rows; at 128 rows and 256 threads a tile the grid
    // is 2^32 + 2^15 work items along x. A dispatch takes 2^32 - 1: 16777215 tiles, 131071
    // images.
    constexpr int64_t IMAGES = 131073;
    constexpr int64_t PER_SLICE = 131071;
    constexpr int64_t IMAGE_BYTES = int64_t{128} * 128 * 2;
    Knobs k;
    k.vec = 1;
    k.wdirect = 1;
    for(const auto direction : DIRECTIONS)
    {
        const auto [plan, why] = planWhy(specFor(pointwise(IMAGES, 128), direction), k);
        ASSERT_TRUE(why.empty()) << why;
        EXPECT_EQ(labelsOf(plan), (std::vector<std::string>{"main@0", "main@131071"}));
        EXPECT_TRUE(plan.workspace.empty());
        const auto& head = plan.launches.at(0);
        const auto& tail = plan.launches.at(1);
        EXPECT_EQ(intOf(head, "N"), PER_SLICE);
        EXPECT_EQ(intOf(tail, "N"), IMAGES - PER_SLICE);
        EXPECT_LE((PER_SLICE * 128 * 128 + 127) / 128 * 256, int64_t{0xffffffff});
        for(size_t p = 0; p < 3; ++p)
        {
            // The gathered input and the output start at the slice's first image; the filter
            // does not move.
            EXPECT_EQ(head.pointers.at(p).offsetBytes, 0);
            EXPECT_EQ(tail.pointers.at(p).offsetBytes, p == 1 ? 0 : PER_SLICE * IMAGE_BYTES);
        }
        ASSERT_EQ(plan.epilogueLaunches.size(), 2U);
        EXPECT_EQ(plan.epilogueLaunches.at(0).firstImage, 0);
        EXPECT_EQ(plan.epilogueLaunches.at(1).launch, 1U);
        EXPECT_EQ(plan.epilogueLaunches.at(1).firstImage, PER_SLICE);
        // One image fewer than a dispatch holds: one launch, the graph's own N.
        const auto [whole, wholeWhy] = planWhy(specFor(pointwise(PER_SLICE, 128), direction), k);
        ASSERT_TRUE(wholeWhy.empty()) << wholeWhy;
        EXPECT_EQ(labelsOf(whole), std::vector<std::string>{"main"});
        EXPECT_TRUE(whole.epilogueLaunches.empty());
    }
}

TEST(TestJitkcConvIgemmPlan, StagedBatchSlicesOffsetIntoTheStagedCopies)
{
    // Packed channels-first activations go through in_cl / out_cl: each slice reads and writes
    // its images there, and the copy-out runs once after the slices.
    auto shape = pointwise(131073, 128);
    shape.c = 2; // one channel is channels-last too
    shape.k = 2;
    shape.channelsLast = false;
    Knobs k;
    k.vec = 1;
    k.wdirect = 0;
    const auto [plan, why] = planWhy(specFor(shape, ConvDirection::FORWARD), k);
    ASSERT_TRUE(why.empty()) << why;
    EXPECT_EQ(labelsOf(plan),
              (std::vector<std::string>{
                  "stage_in:conv_transpose", "main@0", "main@131071", "stage_out:conv_transpose"}));
    const auto& tail = launchNamed(plan, "main@131071");
    EXPECT_EQ(tail.pointers.front().region, "in_cl");
    EXPECT_EQ(tail.pointers.back().region, "out_cl");
    EXPECT_EQ(tail.pointers.front().offsetBytes, int64_t{131071} * 128 * 128 * 2 * 2);
    EXPECT_EQ(tail.pointers.back().offsetBytes, int64_t{131071} * 128 * 128 * 2 * 2);
    ASSERT_EQ(plan.epilogueLaunches.size(), 2U);
    EXPECT_EQ(plan.epilogueLaunches.at(1).launch, 2U);
}

TEST(TestJitkcConvIgemmRefuses, OneImagePastOneDispatch)
{
    // 32-row tiles of 512 threads: a dispatch holds 8388607 tiles, 268435424 rows. Two images of
    // 16385^2 rows need a slice each and one of them does not fit; 16383^2 does (two slices).
    Knobs k;
    k.atom = "mfma16";
    k.bm = 32;
    k.wm = 2;
    k.wn = 4;
    k.vec = 1;
    k.wdirect = 1;
    for(const auto direction : DIRECTIONS)
    {
        const auto [over, overWhy] = planWhy(specFor(pointwise(2, 16385), direction), k);
        EXPECT_TRUE(over.launches.empty());
        EXPECT_NE(overWhy.find("one image's row tiles"), std::string::npos) << overWhy;
        const auto [fits, fitsWhy] = planWhy(specFor(pointwise(2, 16383), direction), k);
        ASSERT_TRUE(fitsWhy.empty()) << fitsWhy;
        EXPECT_EQ(labelsOf(fits), (std::vector<std::string>{"main@0", "main@1"}));
    }
}

TEST(TestJitkcConvIgemmRefuses, Col2imPastOneDispatch)
{
    // Col2im's columns are indexed by the whole batch: no batch slices.
    Knobs k;
    k.vec = 1;
    k.patch = 3;
    k.wdirect = 1;
    const auto [over, overWhy]
        = planWhy(specFor(pointwise(131073, 128), ConvDirection::BACKWARD_DATA), k);
    EXPECT_TRUE(over.launches.empty());
    EXPECT_NE(overWhy.find("past one dispatch"), std::string::npos) << overWhy;
    const auto [fits, fitsWhy]
        = planWhy(specFor(pointwise(131071, 128), ConvDirection::BACKWARD_DATA), k);
    EXPECT_TRUE(fitsWhy.empty()) << fitsWhy;
}

// ---------------------------------------------------------------------------
// The kernel matcher on the configs the plans need (real descriptors, no compile)
// ---------------------------------------------------------------------------

/// The engine of each direction, by the symbols its descriptor names. PackSymbols holds views,
/// so the names live in static storage.
PackSymbols igemmPack(ConvDirection direction)
{
    static const std::array<std::array<std::string, 5>, 2> s_symbols = [] {
        std::array<std::array<std::string, 5>, 2> symbols{};
        for(size_t i = 0; i < 2; ++i)
        {
            const std::string name = i == 0 ? "conv_igemm_fwd" : "conv_igemm_bwd";
            symbols.at(i) = {"jitkc:" + name,
                             "jitkc." + name + ".graph_match",
                             "jitkc." + name + ".kernel_match",
                             "jitkc." + name + ".score",
                             "jitkc." + name + ".dispatch"};
        }
        return symbols;
    }();
    const auto& sym = s_symbols.at(direction == ConvDirection::FORWARD ? 0 : 1);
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

bool kernelServes(const ConvGraphSpec& spec, const std::string& arch, const Knobs& knobs)
{
    const GraphFixture fixture(buildGraph(spec), deviceOf(arch, 304));
    const auto pack = igemmPack(spec.direction);
    const auto bound = matchesGraph(pack, fixture.context());
    return bound.has_value()
           && matchesKernel(pack, fixture.context(), igemmKernel(spec.direction, knobs), *bound);
}

TEST(TestJitkcConvIgemmPlan, OddOutputChannelsPerGroupTakeTheStagedFilter)
{
    if(igemmDirectory().empty())
    {
        GTEST_SKIP() << "the jitkc source tree is not beside this binary";
    }
    auto shape = nhwc3x3();
    shape.c = 8;
    shape.k = 6;
    shape.groups = 2; // 3 output channels a group: no 16-bit pairs for the in-place filter
    const auto spec = specFor(shape, ConvDirection::BACKWARD_DATA);
    Knobs k;
    k.atom = "mfma16";
    k.bm = 64;
    k.bn = 64;
    k.bk = 16;
    k.vec = 1;
    EXPECT_TRUE(kernelServes(spec, "gfx942", k));
    k.wdirect = 1;
    EXPECT_FALSE(kernelServes(spec, "gfx942", k));
}

TEST(TestJitkcConvIgemmPlan, StagedLayoutsMatchThroughTheEngine)
{
    if(igemmDirectory().empty())
    {
        GTEST_SKIP() << "the jitkc source tree is not beside this binary";
    }
    for(const auto direction : DIRECTIONS)
    {
        auto shape = nhwc3x3();
        shape.channelsLast = false;
        auto spec = specFor(shape, direction);
        spec.mode = ConvMode::CONVOLUTION;
        EXPECT_TRUE(kernelServes(spec, "gfx942", Knobs{}));
        Knobs split;
        split.split = 1;
        const auto deepSpec = specFor(deep(), direction);
        EXPECT_TRUE(kernelServes(deepSpec, "gfx942", split));
    }
}

TEST(TestJitkcConvIgemmPlan, GridsPastOneDispatchMatchThroughTheEngine)
{
    if(igemmDirectory().empty())
    {
        GTEST_SKIP() << "the jitkc source tree is not beside this binary";
    }
    // 2^31 + 2^14 rows of one channel: one launch would pass 2^32 - 1 work items (jitkc's
    // dispatch check refuses it); the batch slices each fit, so the engine serves the graph.
    // Backward data takes the staged filter (wdirect 0): the in-place filter reads 16-bit output
    // channels in pairs, and the graph has one (its descriptor declines kg % 2 != 0).
    Knobs k;
    k.vec = 1;
    k.wdirect = 0;
    for(const auto direction : DIRECTIONS)
    {
        EXPECT_TRUE(kernelServes(specFor(pointwise(131073, 128), direction), "gfx950", k))
            << (direction == ConvDirection::FORWARD ? "forward" : "backward data");
    }
    Knobs inPlace = k;
    inPlace.wdirect = 1;
    EXPECT_FALSE(kernelServes(
        specFor(pointwise(131073, 128), ConvDirection::BACKWARD_DATA), "gfx950", inPlace))
        << "one 16-bit output channel has no pair for the in-place filter";
}

// ---------------------------------------------------------------------------
// The TF32-class siblings (jitkc:conv_igemm_{fwd,bwd}_tf32 bf16x3, _xf32 xf32)
// ---------------------------------------------------------------------------

/// The engine of a direction and form: _tf32 (bf16x3) or _xf32.
std::string tf32Name(ConvDirection direction, const std::string& math)
{
    return std::string(direction == ConvDirection::FORWARD ? "conv_igemm_fwd" : "conv_igemm_bwd")
           + (math == "xf32" ? "_xf32" : "_tf32");
}

PackSymbols tf32Pack(ConvDirection direction, const std::string& math = "bf16x3")
{
    static const std::array<std::array<std::string, 5>, 4> s_symbols = [] {
        std::array<std::array<std::string, 5>, 4> symbols{};
        for(size_t i = 0; i < 4; ++i)
        {
            const std::string name
                = tf32Name(i % 2 == 0 ? ConvDirection::FORWARD : ConvDirection::BACKWARD_DATA,
                           i < 2 ? "bf16x3" : "xf32");
            symbols.at(i) = {"jitkc:" + name,
                             "jitkc." + name + ".graph_match",
                             "jitkc." + name + ".kernel_match",
                             "jitkc." + name + ".score",
                             "jitkc." + name + ".dispatch"};
        }
        return symbols;
    }();
    const auto& sym
        = s_symbols.at((direction == ConvDirection::FORWARD ? 0 : 1) + (math == "xf32" ? 2 : 0));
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

hipdnn_plugin_sdk::ingestor::KernelDefinition
    tf32Kernel(ConvDirection direction, const std::string& math, const std::string& atom)
{
    Knobs k;
    k.dtype = "f32";
    k.atom = atom;
    k.bk = 16;
    k.vec = 4;
    auto kernel = igemmKernel(direction, k);
    const std::string name = tf32Name(direction, math);
    kernel.name = name + "." + math + "." + atom;
    kernel.source.sourceFile = name + ".jitkcd.json";
    kernel.metadata["math"] = math;
    return kernel;
}

bool tf32Serves(const ConvGraphSpec& spec,
                const std::string& arch,
                const std::string& math,
                const std::string& atom)
{
    const GraphFixture fixture(buildGraph(spec), deviceOf(arch, 304));
    const auto pack = tf32Pack(spec.direction, math);
    const auto bound = matchesGraph(pack, fixture.context());
    return bound.has_value()
           && matchesKernel(
               pack, fixture.context(), tf32Kernel(spec.direction, math, atom), *bound);
}

TEST(TestJitkcConvIgemmPlan, Tf32SiblingsServeFloatGraphsOnTheirAtoms)
{
    if(igemmDirectory().empty())
    {
        GTEST_SKIP() << "the jitkc source tree is not beside this binary";
    }
    // xf32 is opt-in (JitkcConvXf32.hpp): absent without the variable, served with it.
    hipdnn_test_sdk::utilities::ScopedEnvironmentVariableSetter optIn(jitkc_conv::XF32_OPT_IN_ENV);
    for(const auto direction : DIRECTIONS)
    {
        auto shape = nhwc3x3();
        shape.dataType = DataType::FLOAT;
        shape.channelsLast = false; // staged like the exact engine
        const auto spec = specFor(shape, direction);
        optIn.setValue("");
        EXPECT_TRUE(tf32Serves(spec, "gfx942", "bf16x3", "mfma32"));
        EXPECT_FALSE(tf32Serves(spec, "gfx942", "xf32", "mfma32"));
        optIn.setValue("0");
        EXPECT_FALSE(tf32Serves(spec, "gfx942", "xf32", "mfma32"));
        optIn.setValue("1");
        EXPECT_TRUE(tf32Serves(spec, "gfx942", "bf16x3", "mfma32"));
        EXPECT_TRUE(tf32Serves(spec, "gfx942", "xf32", "mfma32"));
        EXPECT_TRUE(tf32Serves(spec, "gfx90a", "bf16x3", "mfma32"));
        EXPECT_FALSE(tf32Serves(spec, "gfx90a", "xf32", "mfma32")); // xf32 MFMA: gfx942 only
        EXPECT_FALSE(tf32Serves(spec, "gfx950", "xf32", "mfma32"));
        auto half = shape;
        half.dataType = DataType::HALF;
        const GraphFixture fixture(buildGraph(specFor(half, direction)), deviceOf("gfx942", 304));
        EXPECT_FALSE(matchesGraph(tf32Pack(direction), fixture.context()).has_value());
        EXPECT_FALSE(matchesGraph(tf32Pack(direction, "xf32"), fixture.context()).has_value());
    }
}

} // namespace

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_JITKC
