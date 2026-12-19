// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_JITKC)

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <optional>
#include <set>
#include <string>
#include <variant>
#include <vector>

#include <gtest/gtest.h>
#include <hipdnn_data_sdk/utilities/EngineNames.hpp>
#include <jitkc/jitkc.h>
#include <nlohmann/json.hpp>

#include "core/ApplicabilityManager.hpp"
#include "engines/jitkc/conv/common/JitkcConvPlan.hpp"
#include "engines/jitkc/conv/common/JitkcConvProblem.hpp"
#include "engines/jitkc/conv/common/JitkcConvTestGraphs.hpp"
#include "engines/jitkc/conv/common/JitkcConvTestTree.hpp"
#include "engines/jitkc/conv/group_valu/JitkcConvGroupValuWrw.hpp"
#include "engines/kernel_ingestor_engine/JitkcKernelCode.hpp"
#include "engines/kernel_ingestor_engine/packs/IngestorPackTestSupport.hpp"

/**
 * @file TestJitkcConvGroupValuWrw.cpp
 * @brief Host-only checks of jitkc:conv_group_valu_wrw through the symbols its descriptor names: a
 *        served problem matches and its workspace is the split partials (none with one split);
 *        one refusal per gated field (each case changes one field of a served problem); the arch
 *        split (every mma tile also ships in the valu set, so only valu-only tiles decline); the
 *        ring form's limits (2-D, unit height stride, channels-first; its pass reach counted in
 *        items); the occupancy reservation only where the waves stream rows (the descriptor's
 *        lets for the planned launch); and the order before the naive floor. No device is used.
 */
namespace
{

using namespace hip_kernel_provider::kernel_ingestor_engine;
using namespace hip_kernel_provider::kernel_ingestor_engine::testing;
using namespace hip_kernel_provider::kernel_ingestor_engine::testing::jitkc_conv_test;
using namespace hip_kernel_provider::kernel_ingestor_engine::testing::jitkc_conv_tree_test;
using hipdnn_flatbuffers_sdk::data_objects::DataType;
using hipdnn_plugin_sdk::ingestor::KernelDefinition;
using jitkc_conv::ConvDirection;

PackSymbols wrwPack()
{
    return {"jitkc:conv_group_valu_wrw",
            "jitkc.conv_group_valu_wrw.graph_match",
            "",
            "jitkc.conv_group_valu_wrw.kernel_match",
            "jitkc.conv_group_valu_wrw.score",
            "jitkc.conv_group_valu_wrw.dispatch",
            "jitkc_conv.x.uid",
            "jitkc_conv.w.uid",
            "jitkc_conv.y.uid"};
}

std::filesystem::path descriptorDirectory()
{
#ifdef HKP_JITKC_ENGINES_DIR
    std::filesystem::path directory = (std::filesystem::path(HKP_JITKC_ENGINES_DIR) / "conv")
                                      / "group_valu" / "kernels" / "conv_group_valu_wrw";
    if(std::filesystem::is_regular_file(directory / "conv_group_valu_wrw.jitkcd.json"))
    {
        return directory;
    }
#endif
    return {};
}

struct WrwTileSpec
{
    std::string layout = "nchw";
    int64_t cb = 1;
    int64_t kb = 4;
    int64_t p = 4;
    int64_t nw = 2;
    int64_t fr = 3;
    int64_t sw = 1;
    int64_t pw = 1;
    bool ring = false;
    bool dot2 = false;
};

/// A catalog UKD (its metadata as `jitkc hipdnn` writes it). The default is an mma pass tile.
KernelDefinition wrwKernel(const WrwTileSpec& t, const std::string& dtype = "f32")
{
    KernelDefinition kernel;
    kernel.name = "conv_group_valu_wrw.test";
    kernel.source.kind = hipdnn_plugin_sdk::ingestor::KernelSourceKind::JITKC;
    kernel.source.sourceFile = "conv_group_valu_wrw.jitkcd.json";
    kernel.metadata
        = {{"dtype", dtype},
           {"layout", t.layout},
           {"fr", t.fr},
           {"fs", t.fr},
           {"sw", t.sw},
           {"dw", int64_t{1}},
           {"pw", t.pw},
           {"cb", t.cb},
           {"kb", t.kb},
           {"p", t.p},
           {"nw", t.nw},
           {"ring", t.ring},
           {"dot2", t.dot2},
           {"jitkc_auxiliaries",
            std::string(
                R"({"conv_split_reduce":)"
                R"("../../../common/kernels/conv_split_reduce/conv_split_reduce.jitkcd.json"})")}};
    kernel.originDirectory = descriptorDirectory();
    kernel.treeRoot = convTreeRoot(kernel.originDirectory);
    return kernel;
}

hipdnn_plugin_sdk::ingestor::DeviceProperties deviceOf(const std::string& arch, int units, int wave)
{
    auto properties = testDeviceProperties();
    properties.gcnArchName = arch;
    properties.multiProcessorCount = units;
    properties.warpSize = wave;
    return properties;
}

/// A served problem: g4, 8 channels a group, 3x3 pad 1, 16 x 16, f32 NCHW.
ConvShape servedShape()
{
    ConvShape shape;
    shape.n = 2;
    shape.c = 32;
    shape.k = 32;
    shape.groups = 4;
    shape.input = {16, 16};
    shape.filter = {3, 3};
    shape.prePadding = {1, 1};
    shape.postPadding = {1, 1};
    return shape;
}

bool served(const ConvGraphSpec& spec,
            const WrwTileSpec& tile,
            const hipdnn_plugin_sdk::ingestor::DeviceProperties& device
            = deviceOf("gfx942", 304, 64))
{
    const GraphFixture fixture(buildGraph(spec), device);
    const auto pack = wrwPack();
    const auto bound = matchesGraph(pack, fixture.context());
    if(!bound.has_value())
    {
        return false;
    }
    const std::string dtype(jitkc_conv::jitkcDataTypeName(spec.x.dataType));
    return matchesKernel(pack, fixture.context(), wrwKernel(tile, dtype), *bound);
}

ConvGraphSpec wrwSpec(const ConvShape& shape)
{
    return specFor(shape, ConvDirection::BACKWARD_WEIGHTS);
}

/// The planner's answer for @p spec and @p tile (no pack symbols: host-only, no registry).
std::optional<jitkc_conv::WrwPlan>
    planOf(const ConvGraphSpec& spec,
           const WrwTileSpec& tile,
           std::string& why,
           const hipdnn_plugin_sdk::ingestor::DeviceProperties& device
           = deviceOf("gfx942", 304, 64))
{
    const GraphFixture fixture(buildGraph(spec), device);
    const auto problem = jitkc_conv::parseConvProblem(fixture.context(), spec.direction, &why);
    if(!problem.has_value())
    {
        return std::nullopt;
    }
    const std::string dtype(jitkc_conv::jitkcDataTypeName(spec.x.dataType));
    return jitkc_conv::planWrw(*problem, fixture.context(), wrwKernel(tile, dtype), why);
}

#define SKIP_WITHOUT_TREE()                                                \
    if(descriptorDirectory().empty())                                      \
    {                                                                      \
        GTEST_SKIP() << "the jitkc source tree is not beside this binary"; \
    }

TEST(TestJitkcConvGroupValuWrwEngine, ServesAProblemAndSizesTheSplitPartials)
{
    SKIP_WITHOUT_TREE();
    ASSERT_TRUE(served(wrwSpec(servedShape()), WrwTileSpec{}));
    // Few tiles and many rows on a large device: several splits, a workspace of f32 partials
    // (whole slabs of dw's elements).
    auto shape = servedShape();
    shape.n = 64;
    shape.groups = 1;
    shape.c = 4;
    shape.k = 4;
    const GraphFixture fixture(buildGraph(wrwSpec(shape)), deviceOf("gfx942", 304, 64));
    const auto pack = wrwPack();
    const auto bound = matchesGraph(pack, fixture.context());
    ASSERT_TRUE(bound.has_value());
    const auto kernel = wrwKernel(WrwTileSpec{});
    ASSERT_TRUE(matchesKernel(pack, fixture.context(), kernel, *bound));
    const size_t bytes = dispatchHandler(pack).workspaceBytes(fixture.context(), *bound, kernel);
    const size_t slab = size_t{4} * 4 * 9 * 4; // K x C/G x R x S f32
    EXPECT_GT(bytes, slab);
    EXPECT_EQ(bytes % slab, 0u);
    // One tile a CU at most and few rows: one split, no workspace.
    const GraphFixture small(buildGraph(wrwSpec(servedShape())), deviceOf("gfx942", 4, 64));
    const auto smallBound = matchesGraph(pack, small.context());
    ASSERT_TRUE(smallBound.has_value());
    EXPECT_EQ(dispatchHandler(pack).workspaceBytes(small.context(), *smallBound, kernel), 0u);
}

TEST(TestJitkcConvGroupValuWrwEngine, GraphMatcherDeclinesHalfCompute)
{
    auto shape = servedShape();
    shape.dataType = DataType::HALF;
    const GraphFixture ok(buildGraph(wrwSpec(shape)), deviceOf("gfx942", 304, 64));
    EXPECT_TRUE(matchesGraph(wrwPack(), ok.context()).has_value());
    shape.computeType = DataType::HALF;
    const GraphFixture half(buildGraph(wrwSpec(shape)), deviceOf("gfx942", 304, 64));
    EXPECT_FALSE(matchesGraph(wrwPack(), half.context()).has_value());
}

struct DeclineCase
{
    std::string name;
    std::function<void(ConvShape&, WrwTileSpec&, std::string&)> mutate;
};

std::vector<DeclineCase> declineCases()
{
    return {
        {"ValuTileOnMatrixCoreArch",
         [](ConvShape&, WrwTileSpec& t, std::string&) {
             t.cb = 2;
             t.kb = 8;
             t.p = 8;
         }},
        {"FilterRows",
         [](ConvShape& s, WrwTileSpec&, std::string&) {
             s.filter = {5, 3};
             s.prePadding = {2, 1};
             s.postPadding = {2, 1};
         }},
        {"FilterColumns", [](ConvShape& s, WrwTileSpec&, std::string&) { s.filter = {3, 1}; }},
        {"WidthStride", [](ConvShape& s, WrwTileSpec&, std::string&) { s.stride = {1, 2}; }},
        {"WidthDilation",
         [](ConvShape& s, WrwTileSpec&, std::string&) {
             s.dilation = {1, 2};
             s.prePadding = {1, 2};
             s.postPadding = {1, 2};
         }},
        {"WidthPadding",
         [](ConvShape& s, WrwTileSpec&, std::string&) {
             s.prePadding = {1, 0};
             s.postPadding = {1, 0};
         }},
        {"Layout", [](ConvShape& s, WrwTileSpec&, std::string&) { s.channelsLast = true; }},
        {"OutputChannelsAGroup",
         [](ConvShape& s, WrwTileSpec&, std::string&) { s.k = int64_t{4} * 6; }},
        {"RowWiderThanAWave", [](ConvShape& s, WrwTileSpec&, std::string&) { s.input = {4, 300}; }},
        {"PassPast2GiB", [](ConvShape& s, WrwTileSpec&, std::string&) { s.input = {65536, 256}; }},
        {"BatchPast32Bits",
         [](ConvShape& s, WrwTileSpec&, std::string&) {
             s.n = int64_t{1} << 31;
             s.input = {3, 8};
         }},
    };
}

class TestJitkcConvGroupValuWrwDeclinesByField : public ::testing::TestWithParam<DeclineCase>
{
};

TEST_P(TestJitkcConvGroupValuWrwDeclinesByField, OneFieldAtATime)
{
    SKIP_WITHOUT_TREE();
    ASSERT_TRUE(served(wrwSpec(servedShape()), WrwTileSpec{}));
    auto shape = servedShape();
    WrwTileSpec tile;
    std::string arch = "gfx942";
    GetParam().mutate(shape, tile, arch);
    EXPECT_FALSE(served(wrwSpec(shape), tile, deviceOf(arch, 304, 64))) << GetParam().name;
}

INSTANTIATE_TEST_SUITE_P(,
                         TestJitkcConvGroupValuWrwDeclinesByField,
                         ::testing::ValuesIn(declineCases()),
                         [](const auto& info) { return info.param.name; });

TEST(TestJitkcConvGroupValuWrwDeclines, DepthwiseTilesServeEveryArch)
{
    SKIP_WITHOUT_TREE();
    auto shape = servedShape();
    shape.c = 16;
    shape.k = 16;
    shape.groups = 16;
    WrwTileSpec depthwise;
    depthwise.kb = 1;
    depthwise.p = 2;
    for(const std::string arch : {"gfx906", "gfx908", "gfx90a", "gfx942", "gfx950"})
    {
        EXPECT_TRUE(served(wrwSpec(shape), depthwise, deviceOf(arch, 60, 64))) << arch;
    }
    EXPECT_TRUE(served(wrwSpec(shape), depthwise, deviceOf("gfx1201", 32, 32)));
}

TEST(TestJitkcConvGroupValuWrwDeclines, RingFormNeedsTwoDUnitHeightStrideChannelsFirst)
{
    SKIP_WITHOUT_TREE();
    WrwTileSpec ring;
    ring.ring = true;
    ring.cb = 2;
    ring.kb = 4;
    ring.p = 4;
    EXPECT_TRUE(served(wrwSpec(servedShape()), ring));
    auto strided = servedShape();
    strided.stride = {2, 1};
    EXPECT_FALSE(served(wrwSpec(strided), ring));
    auto dilated = servedShape();
    dilated.dilation = {2, 1};
    dilated.prePadding = {2, 1};
    dilated.postPadding = {2, 1};
    EXPECT_FALSE(served(wrwSpec(dilated), ring));
    auto threeD = servedShape();
    threeD.input = {4, 16, 16};
    threeD.filter = {1, 3, 3};
    threeD.prePadding = {0, 1, 1};
    threeD.postPadding = {0, 1, 1};
    threeD.stride = {1, 1, 1};
    threeD.dilation = {1, 1, 1};
    EXPECT_FALSE(served(wrwSpec(threeD), ring));
}

TEST(TestJitkcConvGroupValuWrwDeclines, RingPassReachCountsItems)
{
    SKIP_WITHOUT_TREE();
    // Short rows (2 lanes a row, 32 items a wave64 pass) of small images whose batch stride is
    // just under 2^31 / 8 bytes: a pass of rows spans few images, a ring pass many more.
    auto shape = servedShape();
    shape.n = 64;
    shape.input = {6, 16};
    WrwTileSpec ring;
    ring.ring = true;
    ring.cb = 2;
    ring.kb = 4;
    ring.p = 8;
    auto spec = wrwSpec(shape);
    for(auto* tensor : {&spec.x, &spec.y})
    {
        tensor->strides[0] = (int64_t{1} << 31) / 4 / 8 - 1024;
    }
    WrwTileSpec pass = ring;
    pass.ring = false;
    pass.cb = 1;
    pass.p = 8;
    EXPECT_TRUE(served(spec, pass));
    EXPECT_FALSE(served(spec, ring));
}

TEST(TestJitkcConvGroupValuWrwPlan, ServesTheBaseProblemWithOverlaysOnly)
{
    std::string why;
    const auto plan = planOf(wrwSpec(servedShape()), WrwTileSpec{}, why);
    ASSERT_TRUE(plan.has_value()) << why;
    // Overlays only (the UKD's metadata also carries jitkc_auxiliaries, which is no knob).
    for(const auto& [name, value] : plan->knobs)
    {
        EXPECT_NE(name.rfind("jitkc_", 0), 0u) << name;
    }
    EXPECT_EQ(plan->knobs.count("kb"), 0u);
    EXPECT_EQ(std::get<int64_t>(plan->knobs.at("vbx")), 16);
    EXPECT_FALSE(std::get<bool>(plan->knobs.at("d3")));
    EXPECT_EQ(plan->elements, int64_t{32} * 8 * 9);
}

TEST(TestJitkcConvGroupValuWrwPlan, EveryOverlayNamesADescriptorKnob)
{
    std::set<std::string> knobs;
#ifdef HKP_JITKC_ENGINES_DIR
    std::ifstream in((std::filesystem::path(HKP_JITKC_ENGINES_DIR) / "conv") / "group_valu"
                     / "kernels" / "conv_group_valu_wrw" / "conv_group_valu_wrw.jitkcd.json");
    if(in)
    {
        // Held for the loop: a range-for over parse(in).at(...) iterates a destroyed document.
        const auto descriptor = nlohmann::json::parse(in);
        for(const auto& knob : descriptor.at("knobs"))
        {
            knobs.insert(knob.at("name").get<std::string>());
        }
    }
#endif
    if(knobs.empty())
    {
        GTEST_SKIP() << "the jitkc source tree is not beside this binary";
    }
    std::string why;
    const auto plan = planOf(wrwSpec(servedShape()), WrwTileSpec{}, why);
    ASSERT_TRUE(plan.has_value()) << why;
    for(const auto& [name, value] : plan->knobs)
    {
        EXPECT_EQ(knobs.count(name), 1u) << name;
    }
}

TEST(TestJitkcConvGroupValuWrwPlan, ManyRowsOnALargeDeviceSplit)
{
    auto shape = servedShape();
    shape.n = 64;
    shape.groups = 1;
    shape.c = 4;
    shape.k = 4;
    std::string why;
    const auto plan = planOf(wrwSpec(shape), WrwTileSpec{}, why);
    ASSERT_TRUE(plan.has_value()) << why;
    EXPECT_GT(plan->splits, 1);
    EXPECT_TRUE(std::get<bool>(plan->knobs.at("split")));
    const auto small
        = planOf(wrwSpec(servedShape()), WrwTileSpec{}, why, deviceOf("gfx942", 4, 64));
    ASSERT_TRUE(small.has_value()) << why;
    EXPECT_EQ(small->splits, 1);
}

// `onerow` (a pass is one output row) comes from the rows a pass: a 256-wide row fills the wave's
// 64 lanes of 4 columns (one row a pass); a 16-wide row puts 16 rows in a pass.
TEST(TestJitkcConvGroupValuWrwPlan, OneRowFromTheRowsAPass)
{
    WrwTileSpec last;
    last.layout = "nhwc";
    auto wide = servedShape();
    wide.channelsLast = true;
    wide.input = {4, 256};
    std::string why;
    const auto one = planOf(wrwSpec(wide), last, why);
    ASSERT_TRUE(one.has_value()) << why;
    EXPECT_TRUE(std::get<bool>(one->knobs.at("onerow")));
    auto narrow = servedShape();
    narrow.channelsLast = true;
    const auto many = planOf(wrwSpec(narrow), last, why);
    ASSERT_TRUE(many.has_value()) << why;
    EXPECT_FALSE(std::get<bool>(many->knobs.at("onerow")));
}

TEST(TestJitkcConvGroupValuWrwPlan, RingPassReachCountsItems)
{
    auto shape = servedShape();
    shape.n = 64;
    shape.input = {6, 16};
    auto spec = wrwSpec(shape);
    for(auto* tensor : {&spec.x, &spec.y})
    {
        tensor->strides[0] = (int64_t{1} << 31) / 4 / 8 - 1024;
    }
    WrwTileSpec ring;
    ring.ring = true;
    ring.cb = 2;
    ring.kb = 4;
    ring.p = 8;
    WrwTileSpec pass = ring;
    pass.ring = false;
    pass.cb = 1;
    std::string why;
    EXPECT_TRUE(planOf(spec, pass, why).has_value()) << why;
    EXPECT_FALSE(planOf(spec, ring, why).has_value());
    EXPECT_NE(why.find("ring pass"), std::string::npos) << why;
}

/// The descriptor's let @p let for the planned launch of @p spec (the UKD's knobs with the plan's
/// overlays, the problem's values and the plan's integers) on @p device, or -1 when unresolved.
int64_t plannedLet(const ConvGraphSpec& spec,
                   const WrwTileSpec& tile,
                   const hipdnn_plugin_sdk::ingestor::DeviceProperties& device,
                   const std::string& let)
{
    const GraphFixture fixture(buildGraph(spec), device);
    std::string why;
    const auto problem = jitkc_conv::parseConvProblem(fixture.context(), spec.direction, &why);
    if(!problem.has_value())
    {
        return -1;
    }
    const std::string dtype(jitkc_conv::jitkcDataTypeName(spec.x.dataType));
    const auto kernel = wrwKernel(tile, dtype);
    const auto plan = jitkc_conv::planWrw(*problem, fixture.context(), kernel, why);
    if(!plan.has_value())
    {
        return -1;
    }
    jitkcContext_t* ctx = nullptr;
    jitkcContextCreate(nullptr, &ctx);
    jitkcKernel_t* descriptor = nullptr;
    const auto path = (descriptorDirectory() / "conv_group_valu_wrw.jitkcd.json").string();
    int64_t value = -1;
    if(jitkcKernelLoadFile(ctx, path.c_str(), &descriptor, nullptr) == JITKC_STATUS_SUCCESS)
    {
        jitkcKnobs_t* knobs = nullptr;
        jitkcKnobsCreate(descriptor, &knobs);
        const auto setKnob = [&](const std::string& name, const auto& v) {
            if(const auto* text = std::get_if<std::string>(&v))
            {
                jitkcKnobsSetEnum(knobs, name.c_str(), text->c_str(), nullptr);
            }
            else if(const auto* number = std::get_if<int64_t>(&v))
            {
                jitkcKnobsSetInt(knobs, name.c_str(), *number, nullptr);
            }
            else if(const auto* flag = std::get_if<bool>(&v))
            {
                jitkcKnobsSetBool(knobs, name.c_str(), *flag ? 1 : 0, nullptr);
            }
        };
        for(const auto& [name, v] : kernel.metadata)
        {
            if(name != jitkc_conv::AUXILIARIES_FIELD)
            {
                setKnob(name, v);
            }
        }
        for(const auto& [name, v] : plan->knobs)
        {
            setKnob(name, v);
        }
        auto args = makeJitkcArgs();
        jitkc_conv::bindConvArgs(*problem, *args);
        for(const auto& [name, v] : plan->ints)
        {
            jitkcArgsSetInt(args.get(), name.c_str(), v);
        }
        const char* json = nullptr;
        if(jitkcKernelResolveJson(
               descriptor, knobs, device.gcnArchName.c_str(), args.get(), &json, nullptr)
           == JITKC_STATUS_SUCCESS)
        {
            const auto lets = nlohmann::json::parse(json, nullptr, false);
            if(lets.is_object() && lets.contains("let") && lets["let"].contains(let)
               && lets["let"][let].is_number_integer())
            {
                value = lets["let"][let].get<int64_t>();
            }
        }
        jitkcKnobsDestroy(knobs);
        jitkcKernelDestroy(descriptor);
    }
    jitkcContextDestroy(ctx);
    return value;
}

// The LDS reservation (one wave a SIMD on wave64 CDNA) applies only to channels-last plans whose
// waves walk 8 or more rows: a one-pass plan, and every channels-first plan (a wave's loads take
// whole lines of a row), keep the occupancy their registers allow.
TEST(TestJitkcConvGroupValuWrwPlan, OccupancyReservationOnlyWhereWavesStreamRows)
{
    SKIP_WITHOUT_TREE();
    WrwTileSpec last;
    last.layout = "nhwc";
    // 2 images of 16 rows on a 304-unit device: one split, one pass a wave (rows a pass 16, 2 waves).
    auto fewShape = servedShape();
    fewShape.channelsLast = true;
    const auto few = wrwSpec(fewShape);
    EXPECT_EQ(plannedLet(few, last, deviceOf("gfx942", 304, 64), "wave_rows"), 1);
    EXPECT_EQ(plannedLet(few, last, deviceOf("gfx942", 304, 64), "occupancy_pad"), 0);
    // 64 images on a 4-unit device: one split of 1024 rows, 32 a wave.
    auto shape = servedShape();
    shape.n = 64;
    shape.channelsLast = true;
    const auto many = wrwSpec(shape);
    EXPECT_EQ(plannedLet(many, last, deviceOf("gfx942", 4, 64), "wave_rows"), 32);
    EXPECT_GT(plannedLet(many, last, deviceOf("gfx942", 4, 64), "occupancy_pad"), 0);
    EXPECT_GT(plannedLet(many, last, deviceOf("gfx950", 4, 64), "occupancy_pad"), 0);
    // RDNA (wave32): never reserved.
    EXPECT_EQ(plannedLet(many, last, deviceOf("gfx1201", 4, 32), "occupancy_pad"), 0);
    // Channels-first: never reserved, however many rows a wave walks.
    auto first = servedShape();
    first.n = 64;
    const auto manyFirst = wrwSpec(first);
    EXPECT_EQ(plannedLet(manyFirst, WrwTileSpec{}, deviceOf("gfx950", 4, 64), "wave_rows"), 32);
    EXPECT_EQ(plannedLet(manyFirst, WrwTileSpec{}, deviceOf("gfx950", 4, 64), "occupancy_pad"), 0);
}

// A reserved plan (channels-last, 8 or more rows a wave) runs 4 / nw workgroups a unit, so its
// grid is split into whole rounds: 9 tiles on a 4-unit device (8 resident at nw 2) take 4 splits
// (36 workgroups, 4.5 rounds of 5: 90 %), still 16 rows a wave and reserved. Waves that stream
// 128 or more rows unsplit, and the same problem channels-first (never reserved), keep one split.
TEST(TestJitkcConvGroupValuWrwPlan, ReservedPlansFillTheirRounds)
{
    SKIP_WITHOUT_TREE();
    WrwTileSpec last;
    last.layout = "nhwc";
    auto shape = servedShape();
    shape.n = 128;
    shape.groups = 1;
    shape.c = 9;
    shape.k = 4;
    shape.channelsLast = true;
    const auto device = deviceOf("gfx950", 4, 64);
    std::string why;
    const auto plan = planOf(wrwSpec(shape), last, why, device);
    ASSERT_TRUE(plan.has_value()) << why;
    EXPECT_EQ(plan->splits, 4);
    EXPECT_EQ(plannedLet(wrwSpec(shape), last, device, "wave_rows"), 16);
    EXPECT_GT(plannedLet(wrwSpec(shape), last, device, "occupancy_pad"), 0);
    // Waves that stream 128 or more rows unsplit keep one split (256 rows a wave here).
    auto streaming = shape;
    streaming.n = 512;
    const auto longRows = planOf(wrwSpec(streaming), last, why, device);
    ASSERT_TRUE(longRows.has_value()) << why;
    EXPECT_EQ(longRows->splits, 1);
    EXPECT_EQ(plannedLet(wrwSpec(streaming), last, device, "wave_rows"), 256);
    // RDNA has no reservation, so no rounds to fill: the planner's own rule stands, about two
    // workgroups a compute unit. gfx1201 reports work-group processors, so 4 reported units are 8
    // CUs: 2 splits (18 workgroups), not the 4 a reserved plan would take.
    const auto rdna = planOf(wrwSpec(shape), last, why, deviceOf("gfx1201", 4, 32));
    ASSERT_TRUE(rdna.has_value()) << why;
    EXPECT_EQ(rdna->splits, 2);
    auto first = shape;
    first.channelsLast = false;
    const auto unreserved = planOf(wrwSpec(first), WrwTileSpec{}, why, device);
    ASSERT_TRUE(unreserved.has_value()) << why;
    EXPECT_EQ(unreserved->splits, 1);
}

std::ptrdiff_t position(const std::vector<int64_t>& ids, int64_t id)
{
    return std::find(ids.begin(), ids.end(), id) - ids.begin();
}

TEST(TestJitkcConvGroupValuWrwOrder, RanksBeforeTheNaiveFloor)
{
    const auto gv = hipdnn_data_sdk::utilities::engineNameToId("jitkc:conv_group_valu_wrw");
    const auto naive = hipdnn_data_sdk::utilities::engineNameToId("jitkc:conv_naive_wrw");
    std::vector<int64_t> ids{naive, 0x41, gv, 0x42};
    hip_kernel_provider::core::applyEngineOrderRules(ids);
    EXPECT_LT(position(ids, gv), position(ids, naive));
}

} // namespace

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_JITKC
