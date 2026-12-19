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
#include <vector>

#include <gtest/gtest.h>
#include <hipdnn_data_sdk/utilities/EngineNames.hpp>
#include <nlohmann/json.hpp>

#include "core/ApplicabilityManager.hpp"
#include "engines/jitkc/conv/common/JitkcConvProblem.hpp"
#include "engines/jitkc/conv/common/JitkcConvTestGraphs.hpp"
#include "engines/jitkc/conv/group_valu/JitkcConvGroupValu.hpp"
#include "engines/kernel_ingestor_engine/packs/IngestorPackTestSupport.hpp"

/**
 * @file TestJitkcConvGroupValu.cpp
 * @brief Host-only checks of jitkc:conv_group_valu_{fwd,bwd}: the plan a served problem gets
 *        (launches' knob vectors, rows a workgroup, the prepared filter's bytes), one refusal per
 *        gated field (each case changes one field of a served problem), the arch split, the
 *        engine wiring (each kernel matcher against its real descriptor, without compiling) and
 *        the order after the provider's other conv engines. No device is used.
 */
namespace
{

using namespace hip_kernel_provider::kernel_ingestor_engine;
using namespace hip_kernel_provider::kernel_ingestor_engine::testing;
using namespace hip_kernel_provider::kernel_ingestor_engine::testing::jitkc_conv_test;
using hipdnn_flatbuffers_sdk::data_objects::DataType;
using hipdnn_plugin_sdk::ingestor::KernelDefinition;
using hipdnn_plugin_sdk::ingestor::MetadataValue;
using jitkc_conv::ConvDirection;

struct TileSpec
{
    std::string layout = "nchw";
    int64_t kb = 4;
    int64_t cb = 2;
    int64_t p = 8;
    int64_t nw = 2;
    int64_t fd = 1;
    int64_t sw = 1;
};

std::string directionStem(ConvDirection direction)
{
    return direction == ConvDirection::FORWARD ? "conv_group_valu_fwd" : "conv_group_valu_bwd";
}

/// The descriptor directory in the jitkc source tree; empty without the source tree.
std::filesystem::path descriptorDirectory()
{
#ifdef HKP_JITKC_ENGINES_DIR
    std::filesystem::path directory = (std::filesystem::path(HKP_JITKC_ENGINES_DIR) / "conv")
                                      / "group_valu" / "kernels" / "conv_group_valu";
    if(std::filesystem::is_regular_file(directory / "conv_group_valu_fwd.jitkcd.json"))
    {
        return directory;
    }
#endif
    return {};
}

/// A catalog UKD of the direction's descriptor (its metadata as `jitkc hipdnn` writes it).
KernelDefinition
    groupValuKernel(ConvDirection direction, const TileSpec& t, const std::string& dtype = "f32")
{
    KernelDefinition kernel;
    kernel.name = directionStem(direction) + ".test";
    kernel.source.kind = hipdnn_plugin_sdk::ingestor::KernelSourceKind::JITKC;
    kernel.source.sourceFile = directionStem(direction) + ".jitkcd.json";
    kernel.metadata
        = {{"direction", std::string(direction == ConvDirection::FORWARD ? "fwd" : "bwd")},
           {"dtype", dtype},
           {"layout", t.layout},
           {"fd", t.fd},
           {"fr", int64_t{3}},
           {"fs", int64_t{3}},
           {"sw", t.sw},
           {"dw", int64_t{1}},
           {"pw", int64_t{1}},
           {"kb", t.kb},
           {"cb", t.cb},
           {"p", t.p},
           {"nw", t.nw}};
    kernel.originDirectory = descriptorDirectory();
    kernel.treeRoot = kernel.originDirectory.parent_path();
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

/// A served problem: g4, 16 channels a group, 3x3 pad 1, 16 x 16, f32 NCHW.
ConvShape servedShape()
{
    ConvShape shape;
    shape.n = 2;
    shape.c = 64;
    shape.k = 64;
    shape.groups = 4;
    shape.input = {16, 16};
    shape.filter = {3, 3};
    shape.prePadding = {1, 1};
    shape.postPadding = {1, 1};
    return shape;
}

struct Planned
{
    std::optional<jitkc_conv::GroupValuPlan> plan;
    std::string why;
};

Planned planOf(const ConvGraphSpec& spec,
               const TileSpec& tile,
               const hipdnn_plugin_sdk::ingestor::DeviceProperties& device
               = deviceOf("gfx942", 304, 64))
{
    const GraphFixture fixture(buildGraph(spec), device);
    std::string why;
    const auto problem = jitkc_conv::parseConvProblem(fixture.context(), spec.direction, &why);
    if(!problem.has_value())
    {
        return {std::nullopt, "parse: " + why};
    }
    Planned planned;
    planned.plan = jitkc_conv::planGroupValu(
        *problem, fixture.context(), groupValuKernel(spec.direction, tile), planned.why);
    return planned;
}

int64_t intKnob(const hipdnn_plugin_sdk::ingestor::MetadataValues& knobs, const std::string& name)
{
    return std::get<int64_t>(knobs.at(name));
}

bool boolKnob(const hipdnn_plugin_sdk::ingestor::MetadataValues& knobs, const std::string& name)
{
    return std::get<bool>(knobs.at(name));
}

// ---------------------------------------------------------------------------
// The plan of a served problem
// ---------------------------------------------------------------------------

TEST(TestJitkcConvGroupValuPlan, AlignedNchwTakesWideLoadsAndStores)
{
    for(const auto direction : {ConvDirection::FORWARD, ConvDirection::BACKWARD_DATA})
    {
        const auto planned = planOf(specFor(servedShape(), direction), TileSpec{});
        ASSERT_TRUE(planned.plan.has_value()) << planned.why;
        const auto& knobs = planned.plan->mainKnobs;
        // Eight f32 columns a lane (32 bytes) on 64-byte rows: 16-byte accesses.
        EXPECT_EQ(intKnob(knobs, "vbx"), 16);
        EXPECT_EQ(intKnob(knobs, "vby"), 16);
        EXPECT_FALSE(boolKnob(knobs, "ragged"));
        EXPECT_FALSE(boolKnob(knobs, "colmask"));
        EXPECT_EQ(std::get<std::string>(knobs.at("stage")), "main");
        // Overlays only: the UKD's own knobs (and its non-knob metadata) are not repeated.
        EXPECT_EQ(knobs.count("kb"), 0u);
        EXPECT_EQ(knobs.count("dtype"), 0u);
        // Prepared filter: G x 16 x 16 x 9 floats.
        EXPECT_EQ(planned.plan->preparedBytes, 4 * 16 * 16 * 9 * 4);
        // 16 columns over 8 a lane: 2 lanes a row, 32 rows a pass; 32 rows in all, so one
        // block of one pass.
        EXPECT_EQ(planned.plan->rowsPerBlock, 32);
    }
}

TEST(TestJitkcConvGroupValuPlan, PrepareOverlaysOnlyTheStage)
{
    const auto planned = planOf(specFor(servedShape(), ConvDirection::FORWARD), TileSpec{});
    ASSERT_TRUE(planned.plan.has_value()) << planned.why;
    const auto& knobs = planned.plan->prepareKnobs;
    ASSERT_EQ(knobs.size(), 1u);
    EXPECT_EQ(std::get<std::string>(knobs.at("stage")), "prepare");
}

/// The knob names of a descriptor in the jitkc source tree (empty without it).
std::set<std::string> descriptorKnobs(const std::string& stem)
{
    std::set<std::string> names;
#ifdef HKP_JITKC_ENGINES_DIR
    std::ifstream in((std::filesystem::path(HKP_JITKC_ENGINES_DIR) / "conv") / "group_valu"
                     / "kernels" / "conv_group_valu" / (stem + ".jitkcd.json"));
    if(in)
    {
        // Held for the loop: a range-for over parse(in).at(...) iterates a destroyed document.
        const auto descriptor = nlohmann::json::parse(in);
        for(const auto& knob : descriptor.at("knobs"))
        {
            names.insert(knob.at("name").get<std::string>());
        }
    }
#endif
    (void)stem;
    return names;
}

TEST(TestJitkcConvGroupValuPlan, EveryOverlayNamesADescriptorKnob)
{
    // A UKD's metadata carries non-knob fields too (jitkc_*); an overlay naming one declines the
    // UKD, so the plan overlays only knobs.
    for(const auto direction : {ConvDirection::FORWARD, ConvDirection::BACKWARD_DATA})
    {
        const auto knobs = descriptorKnobs(
            direction == ConvDirection::FORWARD ? "conv_group_valu_fwd" : "conv_group_valu_bwd");
        if(knobs.empty())
        {
            GTEST_SKIP() << "the jitkc source tree is not beside this binary";
        }
        auto shape = servedShape();
        shape.stride = {2, 1};
        const auto planned = planOf(specFor(shape, direction), TileSpec{});
        ASSERT_TRUE(planned.plan.has_value()) << planned.why;
        for(const auto* overlay : {&planned.plan->mainKnobs, &planned.plan->prepareKnobs})
        {
            for(const auto& [name, value] : *overlay)
            {
                EXPECT_EQ(knobs.count(name), 1u) << name;
            }
        }
    }
}

TEST(TestJitkcConvGroupValuPlan, RaggedWidthMasksAndLoadsElements)
{
    auto shape = servedShape();
    shape.input = {16, 13};
    const auto planned = planOf(specFor(shape, ConvDirection::FORWARD), TileSpec{});
    ASSERT_TRUE(planned.plan.has_value()) << planned.why;
    const auto& knobs = planned.plan->mainKnobs;
    EXPECT_TRUE(boolKnob(knobs, "ragged"));
    EXPECT_TRUE(boolKnob(knobs, "colmask"));
    EXPECT_EQ(intKnob(knobs, "vbx"), 0);
    EXPECT_EQ(intKnob(knobs, "vby"), 0);
}

TEST(TestJitkcConvGroupValuPlan, ChannelsLastLoadsAChannelVectorAColumn)
{
    auto shape = servedShape();
    shape.channelsLast = true;
    TileSpec tile;
    tile.layout = "nhwc";
    tile.kb = 8;
    tile.p = 4;
    const auto planned = planOf(specFor(shape, ConvDirection::FORWARD), tile);
    ASSERT_TRUE(planned.plan.has_value()) << planned.why;
    const auto& knobs = planned.plan->mainKnobs;
    // cb = 2 f32 channels: 8 bytes; kb = 8 output channels: 32 bytes, so 16-byte stores.
    EXPECT_EQ(intKnob(knobs, "vbx"), 8);
    EXPECT_EQ(intKnob(knobs, "vby"), 16);
    EXPECT_FALSE(boolKnob(knobs, "ragged"));
    EXPECT_FALSE(boolKnob(knobs, "colmask"));
}

TEST(TestJitkcConvGroupValuPlan, BackwardDataAtAHeightStrideNeedsNoKnob)
{
    // Height / depth upsampling is a runtime check in the kernel: a strided plan overlays the same
    // knobs as a unit-stride one.
    auto shape = servedShape();
    TileSpec tile;
    tile.sw = 2;
    tile.p = 4;
    shape.stride = {1, 2};
    const auto unit = planOf(specFor(shape, ConvDirection::BACKWARD_DATA), tile);
    ASSERT_TRUE(unit.plan.has_value()) << unit.why;
    shape.stride = {2, 2};
    const auto planned = planOf(specFor(shape, ConvDirection::BACKWARD_DATA), tile);
    ASSERT_TRUE(planned.plan.has_value()) << planned.why;
    EXPECT_EQ(planned.plan->mainKnobs.count("uprows"), 0u);
    EXPECT_EQ(planned.plan->mainKnobs.size(), unit.plan->mainKnobs.size());
}

TEST(TestJitkcConvGroupValuPlan, AMisalignedPointerNarrowsTheAccesses)
{
    auto spec = specFor(servedShape(), ConvDirection::FORWARD);
    spec.x.alignment = 8;
    spec.y.alignment = 4;
    const auto planned = planOf(spec, TileSpec{});
    ASSERT_TRUE(planned.plan.has_value()) << planned.why;
    EXPECT_EQ(intKnob(planned.plan->mainKnobs, "vbx"), 8);
    EXPECT_EQ(intKnob(planned.plan->mainKnobs, "vby"), 0);
}

TEST(TestJitkcConvGroupValuPlan, RowsABlockFollowTheComputeUnits)
{
    auto shape = servedShape();
    shape.n = 64;
    const auto big
        = planOf(specFor(shape, ConvDirection::FORWARD), TileSpec{}, deviceOf("gfx942", 304, 64));
    const auto small
        = planOf(specFor(shape, ConvDirection::FORWARD), TileSpec{}, deviceOf("gfx942", 8, 64));
    ASSERT_TRUE(big.plan.has_value() && small.plan.has_value());
    EXPECT_LT(big.plan->rowsPerBlock, small.plan->rowsPerBlock);
    EXPECT_EQ(big.plan->rowsPerBlock % 32, 0); // whole passes (32 rows a pass)
}

// ---------------------------------------------------------------------------
// One refusal per gated field: each case changes one field of a served problem
// ---------------------------------------------------------------------------

struct DeclineCase
{
    std::string name;
    std::function<void(ConvShape&, ConvGraphSpec&, TileSpec&, std::string&)> mutate;
    std::string why; ///< a substring of the reason
};

std::vector<DeclineCase> declineCases()
{
    return {
        {"ValuTileOnMatrixCoreArch",
         [](ConvShape&, ConvGraphSpec&, TileSpec& t, std::string&) { t.cb = 1; },
         "does not ship for this arch"},
        {"MmaTileOnGfx906",
         [](ConvShape&, ConvGraphSpec&, TileSpec&, std::string& arch) { arch = "gfx906"; },
         "does not ship for this arch"},
        {"FilterRows",
         [](ConvShape& s, ConvGraphSpec&, TileSpec&, std::string&) {
             s.filter = {5, 3};
             s.prePadding = {2, 1};
             s.postPadding = {2, 1};
         },
         "filter class"},
        {"FilterColumns",
         [](ConvShape& s, ConvGraphSpec&, TileSpec&, std::string&) { s.filter = {3, 1}; },
         "filter class"},
        {"FilterDepth",
         [](ConvShape& s, ConvGraphSpec&, TileSpec&, std::string&) {
             s.input = {4, 16, 16};
             s.filter = {3, 3, 3};
             s.prePadding = {1, 1, 1};
             s.postPadding = {1, 1, 1};
             s.stride = {1, 1, 1};
             s.dilation = {1, 1, 1};
         },
         "filter class"},
        {"WidthStride",
         [](ConvShape& s, ConvGraphSpec&, TileSpec&, std::string&) { s.stride = {1, 2}; },
         "filter class"},
        {"WidthDilation",
         [](ConvShape& s, ConvGraphSpec&, TileSpec&, std::string&) {
             s.dilation = {1, 2};
             s.prePadding = {1, 2};
             s.postPadding = {1, 2};
         },
         "filter class"},
        {"WidthPadding",
         [](ConvShape& s, ConvGraphSpec&, TileSpec&, std::string&) {
             s.prePadding = {1, 0};
             s.postPadding = {1, 0};
         },
         "filter class"},
        {"Layout",
         [](ConvShape& s, ConvGraphSpec&, TileSpec&, std::string&) { s.channelsLast = true; },
         "layout"},
        {"OutputChannelsAGroup",
         [](ConvShape& s, ConvGraphSpec&, TileSpec&, std::string&) { s.k = int64_t{4} * 5; },
         "divide"},
        {"InputChannelsAGroup",
         [](ConvShape& s, ConvGraphSpec&, TileSpec&, std::string&) { s.c = int64_t{4} * 3; },
         "divide"},
        {"RowWiderThanAWave",
         [](ConvShape& s, ConvGraphSpec&, TileSpec&, std::string&) { s.input = {4, 520}; },
         "fit a wave"},
        {"PassPast2GiB",
         [](ConvShape& s, ConvGraphSpec&, TileSpec&, std::string&) { s.input = {16384, 512}; },
         "2^31 bytes"},
        {"GridY",
         [](ConvShape& s, ConvGraphSpec&, TileSpec&, std::string&) {
             s.groups = 65536;
             s.c = int64_t{65536} * 4;
             s.k = int64_t{65536} * 4;
             s.n = 1;
             s.input = {3, 8};
         },
         "grid"},
        {"BatchPast32Bits",
         [](ConvShape& s, ConvGraphSpec&, TileSpec&, std::string&) {
             s.n = int64_t{1} << 31;
             s.input = {3, 8};
         },
         "32 bits"},
    };
}

class TestJitkcConvGroupValuDeclinesByField : public ::testing::TestWithParam<DeclineCase>
{
};

TEST_P(TestJitkcConvGroupValuDeclinesByField, OneFieldAtATime)
{
    for(const auto direction : {ConvDirection::FORWARD, ConvDirection::BACKWARD_DATA})
    {
        // The unchanged problem is served, so the change alone declines it.
        ASSERT_TRUE(planOf(specFor(servedShape(), direction), TileSpec{}).plan.has_value());
        // The shape's change first, then the graph's (on the spec built from the changed shape).
        auto shape = servedShape();
        TileSpec tile;
        std::string arch = "gfx942";
        ConvGraphSpec unused;
        GetParam().mutate(shape, unused, tile, arch);
        auto spec = specFor(shape, direction);
        ConvShape again = shape;
        GetParam().mutate(again, spec, tile, arch);
        const auto planned = planOf(spec, tile, deviceOf(arch, 304, 64));
        EXPECT_FALSE(planned.plan.has_value()) << GetParam().name;
        EXPECT_NE(planned.why.find(GetParam().why), std::string::npos)
            << GetParam().name << ": " << planned.why;
    }
}

INSTANTIATE_TEST_SUITE_P(,
                         TestJitkcConvGroupValuDeclinesByField,
                         ::testing::ValuesIn(declineCases()),
                         [](const auto& info) { return info.param.name; });

TEST(TestJitkcConvGroupValuDeclines, BackwardDataPaddingPastTheFilterSpan)
{
    auto shape = servedShape();
    shape.prePadding = {3, 1};
    shape.postPadding = {3, 1};
    const auto planned = planOf(specFor(shape, ConvDirection::BACKWARD_DATA), TileSpec{});
    EXPECT_FALSE(planned.plan.has_value());
    EXPECT_NE(planned.why.find("filter span"), std::string::npos) << planned.why;
    EXPECT_TRUE(planOf(specFor(shape, ConvDirection::FORWARD), TileSpec{}).plan.has_value());
}

TEST(TestJitkcConvGroupValuDeclines, ValuTilesServeGfx906AndGfx908)
{
    TileSpec valu;
    valu.cb = 1;
    for(const std::string arch : {"gfx906", "gfx908:sramecc+:xnack-"})
    {
        EXPECT_TRUE(
            planOf(specFor(servedShape(), ConvDirection::FORWARD), valu, deviceOf(arch, 60, 64))
                .plan.has_value())
            << arch;
    }
    for(const std::string arch : {"gfx90a", "gfx942", "gfx950", "gfx1201"})
    {
        EXPECT_FALSE(planOf(specFor(servedShape(), ConvDirection::FORWARD),
                            valu,
                            deviceOf(arch, 60, arch == "gfx1201" ? 32 : 64))
                         .plan.has_value())
            << arch;
    }
}

// ---------------------------------------------------------------------------
// Engine wiring: the symbols the descriptors name
// ---------------------------------------------------------------------------

PackSymbols groupValuPack(ConvDirection direction)
{
    if(direction == ConvDirection::FORWARD)
    {
        return {"jitkc:conv_group_valu_fwd",
                "jitkc.conv_group_valu_fwd.graph_match",
                "",
                "jitkc.conv_group_valu_fwd.kernel_match",
                "jitkc.conv_group_valu_fwd.score",
                "jitkc.conv_group_valu_fwd.dispatch",
                "jitkc_conv.x.uid",
                "jitkc_conv.w.uid",
                "jitkc_conv.y.uid"};
    }
    return {"jitkc:conv_group_valu_bwd",
            "jitkc.conv_group_valu_bwd.graph_match",
            "",
            "jitkc.conv_group_valu_bwd.kernel_match",
            "jitkc.conv_group_valu_bwd.score",
            "jitkc.conv_group_valu_bwd.dispatch",
            "jitkc_conv.x.uid",
            "jitkc_conv.w.uid",
            "jitkc_conv.y.uid"};
}

TEST(TestJitkcConvGroupValuEngine, GraphMatcherDeclinesHalfCompute)
{
    auto shape = servedShape();
    shape.dataType = DataType::HALF;
    const GraphFixture served(buildGraph(specFor(shape, ConvDirection::FORWARD)),
                              deviceOf("gfx942", 304, 64));
    EXPECT_TRUE(matchesGraph(groupValuPack(ConvDirection::FORWARD), served.context()).has_value());
    shape.computeType = DataType::HALF;
    const GraphFixture half(buildGraph(specFor(shape, ConvDirection::FORWARD)),
                            deviceOf("gfx942", 304, 64));
    EXPECT_FALSE(matchesGraph(groupValuPack(ConvDirection::FORWARD), half.context()).has_value());
}

TEST(TestJitkcConvGroupValuEngine, KernelMatcherChecksEveryLaunchAgainstTheDescriptor)
{
    if(descriptorDirectory().empty())
    {
        GTEST_SKIP() << "the jitkc source tree is not beside this binary";
    }
    for(const auto direction : {ConvDirection::FORWARD, ConvDirection::BACKWARD_DATA})
    {
        for(const auto dataType : {DataType::FLOAT, DataType::HALF, DataType::BFLOAT16})
        {
            auto shape = servedShape();
            shape.dataType = dataType;
            const GraphFixture fixture(buildGraph(specFor(shape, direction)),
                                       deviceOf("gfx942", 304, 64));
            const auto pack = groupValuPack(direction);
            const auto bound = matchesGraph(pack, fixture.context());
            ASSERT_TRUE(bound.has_value());
            const std::string own(jitkc_conv::jitkcDataTypeName(dataType));
            for(const std::string dtype : {"f32", "f16", "bf16"})
            {
                const auto kernel = groupValuKernel(direction, TileSpec{}, dtype);
                EXPECT_EQ(matchesKernel(pack, fixture.context(), kernel, *bound), dtype == own)
                    << own << " graph, " << dtype << " kernel";
                if(dtype == own)
                {
                    // The workspace is the prepared filter: G x 16 x 16 x 9 floats.
                    EXPECT_EQ(
                        dispatchHandler(pack).workspaceBytes(fixture.context(), *bound, kernel),
                        size_t{4} * 16 * 16 * 9 * 4);
                    EXPECT_EQ(scoreKernel(pack, fixture.context(), kernel, *bound), 1.0);
                }
            }
            // A tile that does not ship for the arch is declined at kernel match.
            TileSpec valu;
            valu.cb = 1;
            EXPECT_FALSE(matchesKernel(
                pack, fixture.context(), groupValuKernel(direction, valu, own), *bound));
        }
    }
}

// ---------------------------------------------------------------------------
// Order: after the provider's other conv engines of the direction, before its naive floor. The
// names are literals, so no constant or spec edit can make these pass.
// ---------------------------------------------------------------------------

std::ptrdiff_t position(const std::vector<int64_t>& ids, int64_t id)
{
    return std::find(ids.begin(), ids.end(), id) - ids.begin();
}

TEST(TestJitkcConvGroupValuOrder, ForwardRanksAfterTheOtherForwardEnginesAndBeforeTheFloor)
{
    const auto gv = hipdnn_data_sdk::utilities::engineNameToId("jitkc:conv_group_valu_fwd");
    const auto naive = hipdnn_data_sdk::utilities::engineNameToId("jitkc:conv_naive_fwd");
    const auto aot = hipdnn_data_sdk::utilities::engineNameToId("hipkernel:Gfx950ConvFwdAot");
    std::vector<int64_t> ids{naive, gv, 0x41, 0x42, aot};
    hip_kernel_provider::core::applyEngineOrderRules(ids);
    EXPECT_LT(position(ids, aot), position(ids, gv));
    EXPECT_LT(position(ids, gv), position(ids, naive));
}

TEST(TestJitkcConvGroupValuOrder,
     BackwardDataRanksAfterTheOtherBackwardDataEnginesAndBeforeTheFloor)
{
    const auto gv = hipdnn_data_sdk::utilities::engineNameToId("jitkc:conv_group_valu_bwd");
    const auto naive = hipdnn_data_sdk::utilities::engineNameToId("jitkc:conv_naive_bwd");
    const auto gfx950 = hipdnn_data_sdk::utilities::engineNameToId("hipkernel:Gfx950ConvDgradAot");
    const auto gfx1250
        = hipdnn_data_sdk::utilities::engineNameToId("hipkernel:Gfx1250ConvDgradAot");
    std::vector<int64_t> ids{naive, gv, 0x41, gfx1250, 0x42, gfx950};
    hip_kernel_provider::core::applyEngineOrderRules(ids);
    EXPECT_LT(position(ids, gfx950), position(ids, gv));
    EXPECT_LT(position(ids, gfx1250), position(ids, gv));
    EXPECT_LT(position(ids, gv), position(ids, naive));
}

} // namespace

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_JITKC
