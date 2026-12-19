// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_JITKC)

#include <array>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include <hipdnn_plugin_sdk/PluginException.hpp>
#include <nlohmann/json.hpp>

#include "engines/jitkc/conv/common/JitkcConvEngine.hpp"
#include "engines/jitkc/conv/common/JitkcConvEpilogue.hpp"
#include "engines/jitkc/conv/common/JitkcConvPlan.hpp"
#include "engines/jitkc/conv/common/JitkcConvPlanTestSpec.hpp"
#include "engines/jitkc/conv/common/JitkcConvTestGraphs.hpp"
#include "engines/kernel_ingestor_engine/packs/IngestorPackTestSupport.hpp"

/**
 * @file TestJitkcConvPlan.cpp
 * @brief Host-only checks of the jitkc convolution plans (JitkcConvPlan.hpp): workspace carving,
 *        the workspace cap, plan checks, auxiliary launch definitions, and the shared engine's
 *        matcher and workspace query for a two-launch test engine. No device is used.
 */
namespace
{

using namespace hip_kernel_provider::kernel_ingestor_engine;
using namespace hip_kernel_provider::kernel_ingestor_engine::testing;
using namespace hip_kernel_provider::kernel_ingestor_engine::testing::jitkc_conv_test;
using namespace hip_kernel_provider::kernel_ingestor_engine::testing::jitkc_conv_plan_test;
using jitkc_conv::carveWorkspace;
using jitkc_conv::checkPlan;
using jitkc_conv::ConvLaunch;
using jitkc_conv::ConvOperand;
using jitkc_conv::ConvPlan;
using jitkc_conv::WorkspaceRegion;

constexpr int64_t BIG_CAP = int64_t{1} << 40;

TEST(TestJitkcConvPlanWorkspace, CarvesRegionsInOrderAtAlignedOffsets)
{
    const auto layout = carveWorkspace({{"a", 100}, {"b", 300}, {"c", 256}});
    ASSERT_TRUE(layout.has_value());
    EXPECT_EQ(layout->offsetOf("a"), 0);
    EXPECT_EQ(layout->offsetOf("b"), 256);
    EXPECT_EQ(layout->offsetOf("c"), 768);
    EXPECT_EQ(layout->totalBytes, 1024);
    EXPECT_FALSE(layout->offsetOf("d").has_value());
}

TEST(TestJitkcConvPlanWorkspace, AZeroByteRegionTakesNoSpaceAndNoRegionsNeedNone)
{
    const auto layout = carveWorkspace({{"a", 0}, {"b", 1}});
    ASSERT_TRUE(layout.has_value());
    EXPECT_EQ(layout->offsetOf("a"), 0);
    EXPECT_EQ(layout->offsetOf("b"), 0);
    EXPECT_EQ(layout->totalBytes, 256);
    const auto empty = carveWorkspace({});
    ASSERT_TRUE(empty.has_value());
    EXPECT_EQ(empty->totalBytes, 0);
}

TEST(TestJitkcConvPlanWorkspace, RefusesEachMalformedRegion)
{
    constexpr int64_t MAX = std::numeric_limits<int64_t>::max();
    const std::vector<std::vector<WorkspaceRegion>> bad{
        {{"", 1}},
        {{"a", 1}, {"a", 2}},
        {{"a", -1}},
        {{"a", MAX}},
        {{"a", MAX / 2}, {"b", MAX / 2}},
    };
    for(const auto& regions : bad)
    {
        std::string why;
        EXPECT_FALSE(carveWorkspace(regions, &why).has_value());
        EXPECT_FALSE(why.empty());
    }
    // Just under the overflow guard: the largest region that still aligns within int64.
    EXPECT_TRUE(carveWorkspace({{"a", MAX - 255}}).has_value());
}

TEST(TestJitkcConvPlanWorkspace, CapIsAQuarterOfTheDevicesMemory)
{
    hipdnn_plugin_sdk::ingestor::DeviceProperties device;
    device.totalGlobalMem = std::size_t{64} << 30;
    EXPECT_EQ(jitkc_conv::workspaceCapBytes(device), int64_t{16} << 30);
    device.totalGlobalMem = 0;
    EXPECT_EQ(jitkc_conv::workspaceCapBytes(device), jitkc_conv::FALLBACK_DEVICE_MEMORY_BYTES / 4);
}

TEST(TestJitkcConvPlanCheck, AcceptsTheSingleLaunchPlan)
{
    EXPECT_EQ(checkPlan(jitkc_conv::singleLaunchPlan(), BIG_CAP), "");
}

TEST(TestJitkcConvPlanCheck, RefusesEachUnrunnablePlan)
{
    ConvPlan none;
    EXPECT_NE(checkPlan(none, BIG_CAP), "");

    auto overCap = jitkc_conv::singleLaunchPlan();
    overCap.workspace = {{"a", 4096}};
    EXPECT_EQ(checkPlan(overCap, 4096), "");
    EXPECT_NE(checkPlan(overCap, 4095), "");

    auto unknownRegion = jitkc_conv::singleLaunchPlan();
    unknownRegion.workspace = {{"a", 16}};
    unknownRegion.launches.at(0).pointers = {{"y", ConvOperand::Y, "b"}};
    EXPECT_NE(checkPlan(unknownRegion, BIG_CAP), "");
    unknownRegion.launches.at(0).pointers.at(0).region = "a";
    EXPECT_EQ(checkPlan(unknownRegion, BIG_CAP), "");

    auto unnamedParam = jitkc_conv::singleLaunchPlan();
    unnamedParam.launches.at(0).pointers = {{"", ConvOperand::X, {}}};
    EXPECT_NE(checkPlan(unnamedParam, BIG_CAP), "");

    auto badWorkspace = jitkc_conv::singleLaunchPlan();
    badWorkspace.workspace = {{"a", -1}};
    EXPECT_NE(checkPlan(badWorkspace, BIG_CAP), "");
}

TEST(TestJitkcConvPlanCheck, TheEpilogueLaunchesAreTheLastUnlessThePlanNamesThem)
{
    auto plan = jitkc_conv::singleLaunchPlan();
    plan.launches.push_back(plan.launches.at(0));
    plan.launches.push_back(plan.launches.at(0));
    auto launches = jitkc_conv::epilogueLaunchesOf(plan);
    ASSERT_EQ(launches.size(), 1u);
    EXPECT_EQ(launches[0].launch, 2u);
    EXPECT_EQ(launches[0].firstImage, 0);

    // A sliced plan: every launch that writes y, each at its slice's first image.
    plan.epilogueLaunches = {{0, 0}, {2, 6}};
    launches = jitkc_conv::epilogueLaunchesOf(plan);
    ASSERT_EQ(launches.size(), 2u);
    EXPECT_EQ(launches[1].launch, 2u);
    EXPECT_EQ(launches[1].firstImage, 6);
    EXPECT_EQ(checkPlan(plan, BIG_CAP), "");

    plan.epilogueLaunches = {{3, 0}};
    EXPECT_NE(checkPlan(plan, BIG_CAP), "") << "past the last launch";
    plan.epilogueLaunches = {{1, 0}, {1, 4}};
    EXPECT_NE(checkPlan(plan, BIG_CAP), "") << "named twice";
    plan.epilogueLaunches = {{1, -1}};
    EXPECT_NE(checkPlan(plan, BIG_CAP), "") << "negative first image";
}

TEST(TestJitkcConvPlanCheck, ALaunchsGridOverrideIsCheckedPerAxis)
{
    auto plan = jitkc_conv::singleLaunchPlan();
    plan.launches.push_back(plan.launches.at(0));
    EXPECT_FALSE(jitkc_conv::launchGridOf(plan, 0)[0].has_value()) << "the descriptor's by default";
    plan.launchGrids = {{0, {int64_t{3}, std::nullopt, int64_t{0xffffffff}}}};
    EXPECT_EQ(checkPlan(plan, BIG_CAP), "");
    EXPECT_EQ(jitkc_conv::launchGridOf(plan, 0)[0], 3);
    EXPECT_FALSE(jitkc_conv::launchGridOf(plan, 0)[1].has_value());
    EXPECT_FALSE(jitkc_conv::launchGridOf(plan, 1)[0].has_value()) << "an unnamed launch";
    for(const int64_t bad : {int64_t{0}, int64_t{-2}, int64_t{1} << 32})
    {
        for(size_t axis = 0; axis < 3; ++axis)
        {
            auto refused = plan;
            refused.launchGrids = {{1, {}}};
            refused.launchGrids[0].grid[axis] = bad;
            EXPECT_NE(checkPlan(refused, BIG_CAP), "") << bad << " on axis " << axis;
        }
    }
    auto past = plan;
    past.launchGrids = {{2, {int64_t{1}, std::nullopt, std::nullopt}}};
    EXPECT_NE(checkPlan(past, BIG_CAP), "") << "past the last launch";
    auto twice = plan;
    twice.launchGrids = {{1, {int64_t{1}, std::nullopt, std::nullopt}},
                         {1, {int64_t{2}, std::nullopt, std::nullopt}}};
    EXPECT_NE(checkPlan(twice, BIG_CAP), "") << "named twice";
}

TEST(TestJitkcConvPlanCheck, AnEpilogueLaunchsOwnHookIsChecked)
{
    auto plan = jitkc_conv::singleLaunchPlan();
    plan.launches.push_back(plan.launches.at(0));
    jitkc_conv::EpilogueHook reduce;
    reduce.name = "o";
    reduce.coords = {"i0", "i1", "i2", "i3", "i4"};
    reduce.strideType = "i32";
    plan.epilogueLaunches = {{1, 0, reduce}};
    EXPECT_EQ(checkPlan(plan, BIG_CAP), "");
    EXPECT_EQ(jitkc_conv::epilogueLaunchesOf(plan).at(0).hook->name, "o");

    auto unnamed = reduce;
    unnamed.name.clear();
    plan.epilogueLaunches = {{1, 0, unnamed}};
    EXPECT_NE(checkPlan(plan, BIG_CAP), "") << "a hook without a name";
    auto blankCoord = reduce;
    blankCoord.coords[3].clear();
    plan.epilogueLaunches = {{1, 0, blankCoord}};
    EXPECT_NE(checkPlan(plan, BIG_CAP), "") << "an unnamed coordinate";
    auto wideStride = reduce;
    wideStride.strideType = "u64";
    plan.epilogueLaunches = {{1, 0, wideStride}};
    EXPECT_NE(checkPlan(plan, BIG_CAP), "") << "a stride type other than i32 or i64";
}

// The single-launch form (ConvPlan::epilogueLaunch) still names the epilogue launch, at image 0.
TEST(TestJitkcConvPlanCheck, TheSingleEpilogueLaunchFieldStillNamesTheLaunch)
{
    auto plan = jitkc_conv::singleLaunchPlan();
    plan.launches.push_back(plan.launches.at(0));
    plan.launches.push_back(plan.launches.at(0));
    plan.epilogueLaunch = 1;
    EXPECT_EQ(checkPlan(plan, BIG_CAP), "");
    const auto launches = jitkc_conv::epilogueLaunchesOf(plan);
    ASSERT_EQ(launches.size(), 1u);
    EXPECT_EQ(launches[0].launch, 1u);
    EXPECT_EQ(launches[0].firstImage, 0);
    EXPECT_FALSE(launches[0].hook.has_value());
    EXPECT_EQ(jitkc_conv::epilogueLaunchIndex(plan), 1u);

    auto past = plan;
    past.epilogueLaunch = 3;
    EXPECT_NE(checkPlan(past, BIG_CAP), "") << "past the last launch";
    auto both = plan;
    both.epilogueLaunches = {{2, 0}};
    EXPECT_NE(checkPlan(both, BIG_CAP), "") << "both forms set";
}

TEST(TestJitkcConvPlanCheck, OnlyAPerElementOperandMovesWithTheSlice)
{
    using jitkc_conv::EpilogueOperand;
    EpilogueOperand residual;
    residual.form = EpilogueOperand::Form::PER_ELEMENT;
    residual.dataType = hipdnn_flatbuffers_sdk::data_objects::DataType::HALF;
    residual.strides = {640, 1, 0, 80, 8};
    EXPECT_EQ(jitkc_conv::epilogueOperandOffsetBytes(residual, 0), 0);
    EXPECT_EQ(jitkc_conv::epilogueOperandOffsetBytes(residual, 3), 3 * 640 * 2);
    residual.dataType = hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT;
    EXPECT_EQ(jitkc_conv::epilogueOperandOffsetBytes(residual, 3), 3 * 640 * 4);

    EpilogueOperand bias;
    bias.form = EpilogueOperand::Form::PER_CHANNEL;
    bias.dataType = hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT;
    EXPECT_EQ(jitkc_conv::epilogueOperandOffsetBytes(bias, 3), 0);
    EpilogueOperand scalar;
    scalar.form = EpilogueOperand::Form::ELEMENT0;
    scalar.dataType = hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT;
    EXPECT_EQ(jitkc_conv::epilogueOperandOffsetBytes(scalar, 3), 0);
}

TEST(TestJitkcConvPlanLaunch, TheMainLaunchIsTheUkdAndAnAuxiliaryOneNamesItsDescriptor)
{
    hipdnn_plugin_sdk::ingestor::KernelDefinition main;
    main.name = "engine.dtype=f32";
    main.source.kind = hipdnn_plugin_sdk::ingestor::KernelSourceKind::JITKC;
    main.source.sourceFile = "engine.jitkcd.json";
    main.metadata = {{"dtype", std::string("f32")},
                     {"tile", int64_t{64}},
                     {jitkc_conv::AUXILIARIES_FIELD,
                      std::string(R"({"reduce":"jitkc_aux/reduce/reduce.jitkcd.json"})")}};
    main.originDirectory = "/tree/engine";
    main.treeRoot = "/tree";

    const auto same = jitkc_conv::launchDefinition(main, ConvLaunch{"main", {}, {}, {}, {}, {}});
    EXPECT_EQ(same.name, main.name);
    EXPECT_EQ(same.source.sourceFile, main.source.sourceFile);
    EXPECT_EQ(same.metadata, main.metadata);

    ConvLaunch reduce;
    reduce.label = "reduce";
    reduce.auxiliary = "reduce";
    reduce.knobs = {{"dtype", std::string("f32")}};
    const auto aux = jitkc_conv::launchDefinition(main, reduce);
    EXPECT_EQ(aux.source.kind, hipdnn_plugin_sdk::ingestor::KernelSourceKind::JITKC);
    EXPECT_EQ(aux.source.sourceFile, "jitkc_aux/reduce/reduce.jitkcd.json");
    EXPECT_EQ(aux.source.knobs, reduce.knobs);
    EXPECT_EQ(aux.metadata, reduce.knobs); // none of the UKD's own knobs
    EXPECT_EQ(aux.originDirectory, main.originDirectory);
    EXPECT_EQ(aux.treeRoot, main.treeRoot);
    EXPECT_NE(aux.name, main.name);
    EXPECT_TRUE(aux.sources.empty());

    // An auxiliary the UKD does not name, or a UKD naming none, is an error.
    ConvLaunch unknown = reduce;
    unknown.auxiliary = "transpose";
    EXPECT_THROW(jitkc_conv::launchDefinition(main, unknown),
                 hipdnn_plugin_sdk::HipdnnPluginException);
    auto bare = main;
    bare.metadata.erase(jitkc_conv::AUXILIARIES_FIELD);
    EXPECT_THROW(jitkc_conv::launchDefinition(bare, reduce),
                 hipdnn_plugin_sdk::HipdnnPluginException);
}

TEST(TestJitkcConvPlanLaunch, KnobsOnTheMainLaunchOverlayTheUkdsVector)
{
    using hipdnn_plugin_sdk::ingestor::KernelSourceKind;
    hipdnn_plugin_sdk::ingestor::KernelDefinition main;
    main.name = "engine.dtype=f32";
    main.source.kind = KernelSourceKind::JITKC;
    main.source.sourceFile = "engine.jitkcd.json";
    main.metadata = {{"dtype", std::string("f32")},
                     {"tile", int64_t{64}},
                     {jitkc_conv::AUXILIARIES_FIELD, std::string("{}")}};
    main.originDirectory = "/tree/engine";
    main.treeRoot = "/tree";

    ConvLaunch plain{"main", {}, {}, {}, {}, {}};
    EXPECT_EQ(jitkc_conv::launchDefinition(main, plain).name, main.name);

    // Metadata knob vector (jitkc_* fields are not knobs): overlaid, explicit, same descriptor.
    ConvLaunch wide = plain;
    wide.knobs = {{"tile", int64_t{128}}, {"stage", std::string("prepare")}};
    const auto overlaid = jitkc_conv::launchDefinition(main, wide);
    EXPECT_EQ(overlaid.source.kind, KernelSourceKind::JITKC);
    EXPECT_EQ(overlaid.source.sourceFile, "engine.jitkcd.json");
    const hipdnn_plugin_sdk::ingestor::MetadataValues expected{
        {"dtype", std::string("f32")}, {"tile", int64_t{128}}, {"stage", std::string("prepare")}};
    EXPECT_EQ(overlaid.source.knobs, expected);
    EXPECT_EQ(overlaid.originDirectory, main.originDirectory);
    EXPECT_EQ(overlaid.treeRoot, main.treeRoot);
    EXPECT_NE(overlaid.name, main.name);

    // An explicit kernel_source.knobs is the base when present.
    auto explicitKnobs = main;
    explicitKnobs.source.knobs = {{"dtype", std::string("f16")}, {"tile", int64_t{32}}};
    EXPECT_EQ(jitkc_conv::launchDefinition(explicitKnobs, wide).source.knobs,
              (hipdnn_plugin_sdk::ingestor::MetadataValues{{"dtype", std::string("f16")},
                                                           {"tile", int64_t{128}},
                                                           {"stage", std::string("prepare")}}));

    // A shipped object: its artifact's full vector and its bundled descriptor.
    hipdnn_plugin_sdk::ingestor::KernelDefinition shipped;
    shipped.name = "engine.aot";
    shipped.source.kind = KernelSourceKind::KPACK;
    shipped.metadata
        = {{"dtype", std::string("f32")},
           {"jitkc_descriptor", std::string("engine.jitkcd.json")},
           {"jitkc_artifact", std::string(R"({"knobs":{"dtype":"f32","tile":64,"fast":true}})")}};
    const auto fromShipped = jitkc_conv::launchDefinition(shipped, wide);
    EXPECT_EQ(fromShipped.source.kind, KernelSourceKind::JITKC);
    EXPECT_EQ(fromShipped.source.sourceFile, "engine.jitkcd.json");
    EXPECT_EQ(fromShipped.source.knobs,
              (hipdnn_plugin_sdk::ingestor::MetadataValues{{"dtype", std::string("f32")},
                                                           {"tile", int64_t{128}},
                                                           {"fast", true},
                                                           {"stage", std::string("prepare")}}));
    EXPECT_EQ(fromShipped.metadata.count("jitkc_artifact"), 0u);

    // Not a jitkc kernel: nothing to overlay.
    hipdnn_plugin_sdk::ingestor::KernelDefinition other;
    other.name = "hip";
    other.source.kind = KernelSourceKind::EMBEDDED_SOURCE;
    EXPECT_THROW(jitkc_conv::launchDefinition(other, wide),
                 hipdnn_plugin_sdk::HipdnnPluginException);
}

TEST(TestJitkcConvPlanLaunch, APointerBindingAddsItsByteOffset)
{
    jitkc_conv::ConvProblem problem;
    problem.operands = {11, 12, 13};
    std::array<char, 64> x{};
    std::array<char, 64> w{};
    std::array<char, 64> y{};
    const std::array<hipdnnPluginDeviceBuffer_t, 3> buffers{
        hipdnnPluginDeviceBuffer_t{11, x.data()},
        hipdnnPluginDeviceBuffer_t{12, w.data()},
        hipdnnPluginDeviceBuffer_t{13, y.data()}};
    const auto layout = carveWorkspace({{"pad", 10}, {"partial", 100}});
    ASSERT_TRUE(layout.has_value());
    std::array<char, 1024> workspace{};
    const auto bound = [&](const jitkc_conv::PointerBinding& binding) {
        return static_cast<char*>(jitkc_conv::boundPointer(
            binding, problem, *layout, buffers.data(), 3, workspace.data()));
    };
    EXPECT_EQ(bound({"x", ConvOperand::X, {}}), x.data());
    EXPECT_EQ(bound({"w", ConvOperand::W, {}, 8}), w.data() + 8);
    EXPECT_EQ(bound({"y", ConvOperand::Y, {}, 4}), y.data() + 4);
    EXPECT_EQ(bound({"p", {}, "partial"}), workspace.data() + 256);
    EXPECT_EQ(bound({"p", {}, "pad", 256}), workspace.data() + 256);
    EXPECT_EQ(bound({"p", {}, "partial", 12}), workspace.data() + 268);
}

ConvShape oneByOne()
{
    ConvShape shape;
    shape.n = 2;
    shape.c = 8;
    shape.k = 8;
    shape.input = {5, 7};
    shape.filter = {1, 1};
    return shape;
}

hipdnn_plugin_sdk::ingestor::DeviceProperties gfx950()
{
    auto properties = testDeviceProperties();
    properties.gcnArchName = "gfx950";
    properties.multiProcessorCount = 16;
    properties.totalGlobalMem = std::size_t{64} << 30;
    return properties;
}

TEST(TestJitkcConvPlanEngine, TheWorkspaceQueryIsThePlansCarvedSize)
{
    const GraphFixture fixture(buildGraph(specFor(oneByOne(), ConvDirection::FORWARD)), gfx950());
    const auto bound = jitkc_conv::graphMatches<TwiceForward>(fixture.context());
    ASSERT_TRUE(bound.has_value());
    hipdnn_plugin_sdk::ingestor::KernelDefinition kernel;
    kernel.source.sourceFile = "conv_naive_fwd.jitkcd.json";
    const jitkc_conv::DispatchHandler<TwiceForward> handler;
    // "pad" (100 bytes) rounds up to 256; "mid" holds y: 2 * 8 * 5 * 7 floats.
    const size_t mid = size_t{2} * 8 * 5 * 7 * 4;
    EXPECT_EQ(handler.workspaceBytes(fixture.context(), *bound, kernel),
              256 + (mid + 255) / 256 * 256);

    // A graph the engine does not serve needs no workspace.
    auto threeByThree = oneByOne();
    threeByThree.filter = {3, 3};
    const GraphFixture refused(buildGraph(specFor(threeByThree, ConvDirection::FORWARD)), gfx950());
    EXPECT_FALSE(jitkc_conv::graphMatches<TwiceForward>(refused.context()).has_value());
    EXPECT_EQ(handler.workspaceBytes(refused.context(), *bound, kernel), 0u);
}

TEST(TestJitkcConvPlanEngine, TheKernelMatcherChecksEveryLaunchAndTheCap)
{
    const auto kernel = naiveForwardKernel("f32");
    if(!kernel.has_value())
    {
        GTEST_SKIP() << "the jitkc source tree is not beside this binary";
    }
    const GraphFixture fixture(buildGraph(specFor(oneByOne(), ConvDirection::FORWARD)), gfx950());
    const auto bound = jitkc_conv::graphMatches<TwiceForward>(fixture.context());
    ASSERT_TRUE(bound.has_value());
    EXPECT_TRUE(jitkc_conv::kernelMatches<TwiceForward>(fixture.context(), *bound, *kernel));
    EXPECT_FALSE(jitkc_conv::kernelMatches<OverCap>(fixture.context(), *bound, *kernel));

    // An auxiliary the UKD does not name declines it, without an error.
    struct MissingAux : TwiceForward
    {
        static ConvPlan plan(const jitkc_conv::ConvProblem& problem,
                             const hipdnn_plugin_sdk::ingestor::MatchContext& context,
                             const hipdnn_plugin_sdk::ingestor::KernelDefinition& ukd)
        {
            auto plan = TwiceForward::plan(problem, context, ukd);
            plan.launches.at(0).auxiliary = "no_such_kernel";
            return plan;
        }
    };
    EXPECT_FALSE(jitkc_conv::kernelMatches<MissingAux>(fixture.context(), *bound, *kernel));
}

/// TwiceForward whose main launch overlays @p Knob on the UKD's vector.
template <typename Knob>
struct OverlaidMain : TwiceForward
{
    static ConvPlan plan(const jitkc_conv::ConvProblem& problem,
                         const hipdnn_plugin_sdk::ingestor::MatchContext& context,
                         const hipdnn_plugin_sdk::ingestor::KernelDefinition& ukd)
    {
        auto plan = TwiceForward::plan(problem, context, ukd);
        plan.launches.at(1).knobs = Knob::knobs();
        return plan;
    }
};

struct SameDtype
{
    static hipdnn_plugin_sdk::ingestor::MetadataValues knobs()
    {
        return {{"dtype", std::string("f32")}};
    }
};

struct UnknownKnob
{
    static hipdnn_plugin_sdk::ingestor::MetadataValues knobs()
    {
        return {{"no_such_knob", int64_t{1}}};
    }
};

struct ValueOutsideTheDomain
{
    static hipdnn_plugin_sdk::ingestor::MetadataValues knobs()
    {
        return {{"dtype", std::string("f64")}};
    }
};

TEST(TestJitkcConvPlanEngine, AnOverlaidKnobVectorIsCheckedStrictly)
{
    const auto kernel = naiveForwardKernel("f32");
    if(!kernel.has_value())
    {
        GTEST_SKIP() << "the jitkc source tree is not beside this binary";
    }
    const GraphFixture fixture(buildGraph(specFor(oneByOne(), ConvDirection::FORWARD)), gfx950());
    const auto bound = jitkc_conv::graphMatches<TwiceForward>(fixture.context());
    ASSERT_TRUE(bound.has_value());
    EXPECT_TRUE(
        jitkc_conv::kernelMatches<OverlaidMain<SameDtype>>(fixture.context(), *bound, *kernel));
    EXPECT_FALSE(
        jitkc_conv::kernelMatches<OverlaidMain<UnknownKnob>>(fixture.context(), *bound, *kernel));
    EXPECT_FALSE(jitkc_conv::kernelMatches<OverlaidMain<ValueOutsideTheDomain>>(
        fixture.context(), *bound, *kernel));
}

TEST(TestJitkcConvPlanEngine, EveryLaunchsBoundsRunBeforeAnyFullCheck)
{
#ifdef HKP_JITKC_ENGINES_DIR
    // The stem backward-data UKD and its filter transform, launched before it: a bound of the
    // main kernel (C <= 4) declines a wide problem without the transform's full check, which
    // these launch values fail (its buffer would pass 2^31 elements).
    const std::filesystem::path convRoot = (std::filesystem::path(HKP_JITKC_ENGINES_DIR) / "conv");
    const auto directory = convRoot / "stem_bwd" / "kernels" / "conv_stem_bwd";
    if(!std::filesystem::is_regular_file(directory / "conv_stem_bwd.jitkcd.json"))
    {
        GTEST_SKIP() << "the jitkc source tree is not beside this binary";
    }
    hipdnn_plugin_sdk::ingestor::KernelDefinition kernel;
    kernel.name = "conv_stem_bwd";
    kernel.source.kind = hipdnn_plugin_sdk::ingestor::KernelSourceKind::JITKC;
    kernel.source.sourceFile = "conv_stem_bwd.jitkcd.json";
    kernel.metadata = {
        {"dtype", std::string("f32")},
        {"atom", std::string("fma")},
        {"geom", std::string("s2u4")},
        {"layout", int64_t{0}},
        {"vec", int64_t{1}},
        {"nb", int64_t{48}},
        {"kc", int64_t{8}},
        {"th", int64_t{8}},
        {"fm", int64_t{1}},
        {jitkc_conv::AUXILIARIES_FIELD,
         std::string(
             R"({"conv_stem_bwd_transform":"../conv_stem_bwd_transform/conv_stem_bwd_transform.jitkcd.json"})")}};
    kernel.originDirectory = directory;
    kernel.treeRoot = convRoot;

    ConvLaunch transform;
    transform.label = "transform";
    transform.auxiliary = "conv_stem_bwd_transform";
    transform.knobs = {{"dtype", std::string("f32")}};
    transform.ints = {{"sb_nb", int64_t{1} << 20}, {"sb_u", 64}, {"sb_kp", 1024}};
    ConvLaunch main;
    main.label = "main";
    ConvPlan plan;
    plan.launches = {transform, main};

    const GraphFixture fixture(buildGraph(specFor(oneByOne(), ConvDirection::FORWARD)), gfx950());
    // Stride 2 and dilation 1 on every axis meet the main kernel's other bounds (the geometry's
    // stride, unit dilation), so only C <= 4 tells the two problems apart.
    jitkc_conv::ConvProblem problem;
    problem.n = 1;
    problem.k = 8;
    problem.c = 64;
    problem.stride.fill(2);
    problem.dilation.fill(1);
    const auto wide = jitkc_conv::checkPlanLaunches(fixture.context(), kernel, problem, plan);
    EXPECT_EQ(wide.rfind("launch 'main': jitkc: the applicability needs C <= 4", 0), 0u) << wide;
    // With the bound met, the transform's full check is what declines.
    problem.c = 3;
    const auto narrow = jitkc_conv::checkPlanLaunches(fixture.context(), kernel, problem, plan);
    EXPECT_EQ(narrow.rfind("launch 'transform': ", 0), 0u) << narrow;
#else
    GTEST_SKIP() << "built without the jitkc conv engines";
#endif
}

// gfx1250 only: a launch's LDS is bounded by the reported per-block size too (the hip kernel
// provider's gfx1250 rule); other targets keep their architectural allowance.
TEST(TestJitkcConvPlan, ReportedLdsBoundsGfx1250Only)
{
    hipdnn_plugin_sdk::ingestor::DeviceProperties device;
    device.gcnArchName = "gfx1250";
    device.sharedMemPerBlock = 160 * 1024;
    EXPECT_EQ(jitkc_conv::overReportedLds(device, 128 * 1024, 32 * 1024), "");
    EXPECT_NE(jitkc_conv::overReportedLds(device, 128 * 1024, 32 * 1024 + 4), "");
    device.gcnArchName = "gfx1250:sramecc+:xnack-";
    EXPECT_NE(jitkc_conv::overReportedLds(device, 200 * 1024, 0), "");
    device.sharedMemPerBlock = 0; // not reported: not clamped
    EXPECT_EQ(jitkc_conv::overReportedLds(device, 300 * 1024, 0), "");
    device.gcnArchName = "gfx950";
    device.sharedMemPerBlock = 64 * 1024; // gfx950 keeps its 160 KiB allowance
    EXPECT_EQ(jitkc_conv::overReportedLds(device, 150 * 1024, 0), "");
}

nlohmann::json resources(int64_t vgpr, int64_t lds)
{
    return nlohmann::json{
        {"resources", {{"vgpr", vgpr}, {"lds_bytes", lds}, {"wavefront_size", 64}}}};
}

TEST(TestJitkcConvPlanOccupancy, WorkgroupsAUnitByRegistersAndLds)
{
    using jitkc_conv::resourceWorkgroupsPerUnit;
    // 256 threads (4 waves, one a SIMD): 130 unified VGPRs (136 allocated) fit 3 waves a SIMD.
    EXPECT_EQ(resourceWorkgroupsPerUnit(resources(130, 0), 256, "gfx942"), 3);
    // LDS binds on gfx942 (64 KiB): 28 KiB, two; gfx950 (160 KiB): registers bind, three.
    EXPECT_EQ(resourceWorkgroupsPerUnit(resources(130, 28672), 256, "gfx942"), 2);
    EXPECT_EQ(resourceWorkgroupsPerUnit(resources(130, 28672), 256, "gfx950"), 3);
    // At most 8 waves a SIMD; 512 threads take two waves a SIMD.
    EXPECT_EQ(resourceWorkgroupsPerUnit(resources(32, 0), 256, "gfx90a"), 8);
    EXPECT_EQ(resourceWorkgroupsPerUnit(resources(32, 0), 512, "gfx90a"), 4);
    // 411 VGPRs: one wave a SIMD.
    EXPECT_EQ(resourceWorkgroupsPerUnit(resources(411, 55296), 256, "gfx942"), 1);
    // Targets it does not model, and missing facts: 0.
    EXPECT_EQ(resourceWorkgroupsPerUnit(resources(130, 0), 256, "gfx1151"), 0);
    EXPECT_EQ(resourceWorkgroupsPerUnit(nlohmann::json::object(), 256, "gfx942"), 0);
    EXPECT_EQ(resourceWorkgroupsPerUnit(resources(130, 0), 0, "gfx942"), 0);
}

} // namespace

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_JITKC
