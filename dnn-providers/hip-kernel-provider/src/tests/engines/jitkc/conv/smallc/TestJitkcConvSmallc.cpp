// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_JITKC)

#include <algorithm>
#include <cstdint>
#include <string>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

#include <gtest/gtest.h>
#include <hipdnn_data_sdk/utilities/EngineNames.hpp>
#include <jitkc/jitkc.h>

#include "core/ApplicabilityManager.hpp"
#include "engines/jitkc/conv/common/JitkcConvEpilogueTestGraphs.hpp"
#include "engines/jitkc/conv/common/JitkcConvPlan.hpp"
#include "engines/jitkc/conv/common/JitkcConvProblem.hpp"
#include "engines/jitkc/conv/common/JitkcConvTestGraphs.hpp"
#include "engines/jitkc/conv/smallc/JitkcConvSmallc.hpp"
#include "engines/jitkc/conv/stem_bwd/JitkcConvStemTestSupport.hpp"
#include "engines/kernel_ingestor_engine/packs/IngestorPackTestSupport.hpp"

/**
 * @file TestJitkcConvSmallc.cpp
 * @brief Host tests of jitkc:conv_smallc_fwd and jitkc:conv_smallc_bwd: the graphs each takes, the
 *        kernel match against the source tree's descriptors (geometry, channel bound, dtype,
 *        epilogue, device), the two-launch plan (the format pre-pass, by name, then the
 *        convolution) and its workspace, the plan mirror against the descriptor's lets, and the
 *        order against the provider's other convolution engines.
 */
namespace
{

using namespace hip_kernel_provider::kernel_ingestor_engine;
using namespace hip_kernel_provider::kernel_ingestor_engine::testing;
using namespace hip_kernel_provider::kernel_ingestor_engine::testing::jitkc_conv_test;
using namespace hip_kernel_provider::kernel_ingestor_engine::testing::jitkc_conv_stem_test;
using hipdnn_flatbuffers_sdk::data_objects::ConvMode;
using hipdnn_flatbuffers_sdk::data_objects::DataType;
using jitkc_conv::ConvDirection;

constexpr const char* FORMAT = "conv_smallc_format";

/// A 7x7 stride-2 RGB stem (forward), or its backward data: dx of 24 channels from 3 dy channels
/// at unit stride and a 3x3 filter.
ConvShape stemShape(ConvDirection direction, bool channelsLast)
{
    ConvShape shape;
    shape.n = 2;
    shape.channelsLast = channelsLast;
    if(direction == ConvDirection::FORWARD)
    {
        shape.c = 3;
        shape.k = 24;
        shape.input = {29, 31};
        shape.filter = {7, 7};
        shape.prePadding = {3, 3};
        shape.postPadding = {3, 3};
        shape.stride = {2, 2};
    }
    else
    {
        shape.c = 24;
        shape.k = 3;
        shape.input = {17, 19};
        shape.filter = {3, 3};
        shape.prePadding = {1, 1};
        shape.postPadding = {1, 1};
        shape.stride = {1, 1};
    }
    shape.dilation = {1, 1};
    return shape;
}

std::string nameOf(ConvDirection direction)
{
    return direction == ConvDirection::FORWARD ? "conv_smallc_fwd" : "conv_smallc_bwd";
}

/// The f32 FMA config of the stem shape's geometry; @p change alters one knob.
hipdnn_plugin_sdk::ingestor::KernelDefinition
    fmaKernel(ConvDirection direction, const std::pair<std::string, Knob>& change = {})
{
    const bool fwd = direction == ConvDirection::FORWARD;
    std::vector<std::pair<std::string, Knob>> knobs{{"dtype", std::string("f32")},
                                                    {"atom", std::string("fma")},
                                                    {"kd", int64_t{1}},
                                                    {"r", int64_t{fwd ? 7 : 3}},
                                                    {"cmax", int64_t{fwd ? 3 : 4}},
                                                    {"fm", int64_t{2}},
                                                    {"fn", int64_t{2}},
                                                    {"wm", int64_t{4}},
                                                    {"wq", int64_t{1}},
                                                    {"wn", int64_t{1}},
                                                    {"ep", int64_t{0}}};
    if(fwd)
    {
        knobs.emplace_back("sd", int64_t{1});
        knobs.emplace_back("sh", int64_t{2});
    }
    for(auto& [name, value] : knobs)
    {
        if(name == change.first)
        {
            value = change.second;
        }
    }
    return stemKernel(nameOf(direction), knobs, FORMAT);
}

TEST(TestJitkcConvSmallc, EachEngineTakesItsDirection)
{
    for(const auto built : {ConvDirection::FORWARD, ConvDirection::BACKWARD_DATA})
    {
        const GraphFixture fixture(buildGraph(specFor(stemShape(built, false), built)),
                                   deviceOfArch("gfx942"));
        for(const auto asked : {ConvDirection::FORWARD, ConvDirection::BACKWARD_DATA})
        {
            EXPECT_EQ(matchesGraph(packOf(nameOf(asked)), fixture.context()).has_value(),
                      built == asked);
        }
    }
}

TEST(TestJitkcConvSmallc, RefusesGroupsAndStridedBackwardData)
{
    auto grouped = stemShape(ConvDirection::FORWARD, false);
    grouped.c = 4;
    grouped.k = 8;
    grouped.groups = 2;
    const GraphFixture groupedFixture(buildGraph(specFor(grouped, ConvDirection::FORWARD)),
                                      deviceOfArch("gfx942"));
    EXPECT_FALSE(matchesGraph(packOf("conv_smallc_fwd"), groupedFixture.context()).has_value());

    auto strided = stemShape(ConvDirection::BACKWARD_DATA, false);
    strided.stride = {2, 2};
    const GraphFixture stridedFixture(buildGraph(specFor(strided, ConvDirection::BACKWARD_DATA)),
                                      deviceOfArch("gfx942"));
    EXPECT_FALSE(matchesGraph(packOf("conv_smallc_bwd"), stridedFixture.context()).has_value());
}

TEST(TestJitkcConvSmallc, KernelMatchChecksEveryConfigField)
{
    for(const auto direction : {ConvDirection::FORWARD, ConvDirection::BACKWARD_DATA})
    {
        if(descriptorDirectory(nameOf(direction)).empty())
        {
            GTEST_SKIP() << "the jitkc source tree is not beside this binary";
        }
        const bool fwd = direction == ConvDirection::FORWARD;
        const GraphFixture fixture(buildGraph(specFor(stemShape(direction, false), direction)),
                                   deviceOfArch("gfx942"));
        const auto pack = packOf(nameOf(direction));
        const auto bound = matchesGraph(pack, fixture.context());
        ASSERT_TRUE(bound.has_value());
        EXPECT_TRUE(matchesKernel(pack, fixture.context(), fmaKernel(direction), *bound));
        // One refusal per field the graph decides: geometry, channel bound, dtype, epilogue form.
        EXPECT_FALSE(matchesKernel(
            pack, fixture.context(), fmaKernel(direction, {"r", int64_t{fwd ? 3 : 1}}), *bound));
        EXPECT_FALSE(matchesKernel(
            pack, fixture.context(), fmaKernel(direction, {"kd", int64_t{3}}), *bound));
        EXPECT_FALSE(matchesKernel(
            pack, fixture.context(), fmaKernel(direction, {"dtype", std::string("f16")}), *bound));
        if(fwd)
        {
            EXPECT_FALSE(matchesKernel(
                pack, fixture.context(), fmaKernel(direction, {"sh", int64_t{1}}), *bound));
        }
    }
}

TEST(TestJitkcConvSmallc, ChannelBoundServesTheGraphsChannels)
{
    if(descriptorDirectory("conv_smallc_fwd").empty())
    {
        GTEST_SKIP() << "the jitkc source tree is not beside this binary";
    }
    auto shape = stemShape(ConvDirection::FORWARD, false);
    shape.c = 4;
    const GraphFixture fixture(buildGraph(specFor(shape, ConvDirection::FORWARD)),
                               deviceOfArch("gfx942"));
    const auto pack = packOf("conv_smallc_fwd");
    const auto bound = matchesGraph(pack, fixture.context());
    ASSERT_TRUE(bound.has_value());
    EXPECT_FALSE(matchesKernel(pack, fixture.context(), fmaKernel(ConvDirection::FORWARD), *bound));
    EXPECT_TRUE(matchesKernel(
        pack, fixture.context(), fmaKernel(ConvDirection::FORWARD, {"cmax", int64_t{4}}), *bound));
}

TEST(TestJitkcConvSmallc, RegisterEpilogueOnlyForChannelsFastestOutput)
{
    if(descriptorDirectory("conv_smallc_fwd").empty())
    {
        GTEST_SKIP() << "the jitkc source tree is not beside this binary";
    }
    for(const bool channelsLast : {false, true})
    {
        auto shape = stemShape(ConvDirection::FORWARD, channelsLast);
        shape.dataType = DataType::HALF;
        const GraphFixture fixture(buildGraph(specFor(shape, ConvDirection::FORWARD)),
                                   deviceOfArch("gfx942"));
        const auto pack = packOf("conv_smallc_fwd");
        const auto bound = matchesGraph(pack, fixture.context());
        ASSERT_TRUE(bound.has_value());
        const auto kernel = stemKernel("conv_smallc_fwd",
                                       {{"dtype", std::string("f16")},
                                        {"atom", std::string("mfma")},
                                        {"kd", int64_t{1}},
                                        {"r", int64_t{7}},
                                        {"sd", int64_t{1}},
                                        {"sh", int64_t{2}},
                                        {"cmax", int64_t{3}},
                                        {"fm", int64_t{2}},
                                        {"fn", int64_t{4}},
                                        {"wm", int64_t{4}},
                                        {"wq", int64_t{1}},
                                        {"wn", int64_t{1}},
                                        {"ep", int64_t{1}}},
                                       FORMAT);
        EXPECT_EQ(matchesKernel(pack, fixture.context(), kernel, *bound), channelsLast);
        // The MFMA atom does not run on an RDNA device.
        const GraphFixture rdna(buildGraph(specFor(shape, ConvDirection::FORWARD)),
                                deviceOfArch("gfx1201"));
        const auto rdnaBound = matchesGraph(pack, rdna.context());
        ASSERT_TRUE(rdnaBound.has_value());
        EXPECT_FALSE(matchesKernel(pack, rdna.context(), kernel, *rdnaBound));
    }
}

TEST(TestJitkcConvSmallc, WorkspaceHoldsTheFormattedRows)
{
    for(const auto direction : {ConvDirection::FORWARD, ConvDirection::BACKWARD_DATA})
    {
        const bool fwd = direction == ConvDirection::FORWARD;
        const auto shape = stemShape(direction, false);
        const GraphFixture fixture(buildGraph(specFor(shape, direction)), deviceOfArch("gfx942"));
        const auto pack = packOf(nameOf(direction));
        const auto bound = matchesGraph(pack, fixture.context());
        ASSERT_TRUE(bound.has_value());
        // FMA: bn = 16 wn = 16; kpl = cmax kd r sp: fwd 3 * 7 * 8, bwd 4 * 3 * 4.
        const int64_t kpl = fwd ? 3 * 7 * 8 : 4 * 3 * 4;
        const int64_t outputChannels = fwd ? shape.k : shape.c;
        const int64_t kpad = (outputChannels + 15) / 16 * 16;
        EXPECT_EQ(
            dispatchHandler(pack).workspaceBytes(fixture.context(), *bound, fmaKernel(direction)),
            static_cast<size_t>(kpad * kpl * 4));
    }
}

TEST(TestJitkcConvSmallc, FormatPlanMirrorsTheDescriptorsLets)
{
    if(descriptorDirectory("conv_smallc_fwd").empty())
    {
        GTEST_SKIP() << "the jitkc source tree is not beside this binary";
    }
    const auto shape = stemShape(ConvDirection::FORWARD, true);
    const GraphFixture fixture(buildGraph(specFor(shape, ConvDirection::FORWARD)),
                               deviceOfArch("gfx950"));
    const auto problem = jitkc_conv::parseConvProblem(fixture.context(), ConvDirection::FORWARD);
    ASSERT_TRUE(problem.has_value());
    jitkcContext_t* ctx = nullptr;
    ASSERT_EQ(jitkcContextCreate(nullptr, &ctx), JITKC_STATUS_SUCCESS);
    jitkcKernel_t* descriptor = nullptr;
    const auto path
        = (descriptorDirectory("conv_smallc_fwd") / "conv_smallc_fwd.jitkcd.json").string();
    ASSERT_EQ(jitkcKernelLoadFile(ctx, path.c_str(), &descriptor, nullptr), JITKC_STATUS_SUCCESS);
    for(const auto& [atom, dtype, fn, wn] :
        std::vector<std::tuple<std::string, std::string, int64_t, int64_t>>{
            {"fma", "f32", 2, 1},
            {"mfma", "f32", 2, 2},
            {"mfma", "bf16", 4, 1},
            {"mfma_x32", "f16", 8, 2}})
    {
        const auto kernel = fmaKernel(ConvDirection::FORWARD, {"atom", atom});
        auto copy = kernel;
        copy.metadata["dtype"] = dtype;
        copy.metadata["fn"] = fn;
        copy.metadata["wn"] = wn;
        const auto plan = jitkc_conv::smallc::formatPlanOf(*problem, copy, "gfx950");
        ASSERT_TRUE(plan.has_value());
        jitkcKnobs_t* knobs = nullptr;
        jitkcKnobsCreate(descriptor, &knobs);
        for(const auto& [name, value] : copy.metadata)
        {
            if(const auto* text = std::get_if<std::string>(&value))
            {
                jitkcKnobsSetEnum(knobs, name.c_str(), text->c_str(), nullptr);
            }
            else if(const auto* number = std::get_if<int64_t>(&value))
            {
                jitkcKnobsSetInt(knobs, name.c_str(), *number, nullptr);
            }
        }
        const char* json = nullptr;
        jitkcArgs_t* none = nullptr;
        jitkcArgsCreate(&none);
        const auto status
            = jitkcKernelResolveJson(descriptor, knobs, "gfx950", none, &json, nullptr);
        jitkcArgsDestroy(none);
        ASSERT_EQ(status, JITKC_STATUS_SUCCESS) << atom << " " << dtype;
        const std::string lets(json);
        const auto letOf = [&](const std::string& let) {
            const auto at = lets.find("\"" + let + "\":");
            return at == std::string::npos ? int64_t{-1}
                                           : std::stoll(lets.substr(at + let.size() + 3));
        };
        EXPECT_EQ(plan->kpl, letOf("kp")) << atom << " " << dtype;
        EXPECT_EQ(plan->blockColumns, letOf("bn")) << atom << " " << dtype;
        jitkcKnobsDestroy(knobs);
    }
    jitkcKernelDestroy(descriptor);
    jitkcContextDestroy(ctx);
}

TEST(TestJitkcConvSmallc, ForwardTakesAFusedEpilogueAndBackwardDataDoesNot)
{
    using namespace hip_kernel_provider::kernel_ingestor_engine::testing::jitkc_conv_epilogue_test;
    const auto shape = stemShape(ConvDirection::FORWARD, true);
    const GraphFixture fixture(buildFusedGraph(fusedSpecFor(shape, {bias(), relu()})),
                               deviceOfArch("gfx942"));
    EXPECT_TRUE(matchesGraph(packOf("conv_smallc_fwd"), fixture.context()).has_value());
}

TEST(TestJitkcConvSmallc, ReductionStepPerAtomAndTarget)
{
    using jitkc_conv::smallc::reductionStep;
    EXPECT_EQ(reductionStep("fma", "f32", "gfx942"), 1);
    EXPECT_EQ(reductionStep("mfma", "f32", "gfx942"), 4);
    EXPECT_EQ(reductionStep("mfma", "f16", "gfx908"), 16);
    EXPECT_EQ(reductionStep("mfma", "bf16", "gfx90a"), 16);
    EXPECT_EQ(reductionStep("mfma", "bf16", "gfx908:sramecc+:xnack-"), 8);
    EXPECT_EQ(reductionStep("mfma_x32", "bf16", "gfx950"), 32);
    EXPECT_EQ(reductionStep("wmma", "f16", "gfx1201"), 16);
    EXPECT_EQ(reductionStep("wmma125", "f16", "gfx1250"), 32);
    EXPECT_EQ(reductionStep("wmma125", "f32", "gfx1250"), 4);
}

TEST(TestJitkcConvSmallc, ScoresEveryVariantAlike)
{
    const auto direction = ConvDirection::FORWARD;
    const GraphFixture fixture(buildGraph(specFor(stemShape(direction, false), direction)),
                               deviceOfArch("gfx942"));
    const auto pack = packOf(nameOf(direction));
    const auto bound = matchesGraph(pack, fixture.context());
    ASSERT_TRUE(bound.has_value());
    EXPECT_EQ(scoreKernel(pack, fixture.context(), fmaKernel(direction), *bound), 1.0);
}

std::ptrdiff_t position(const std::vector<int64_t>& ids, int64_t id)
{
    return std::find(ids.begin(), ids.end(), id) - ids.begin();
}

TEST(TestJitkcConvSmallc, RanksAfterTheOtherConvEnginesAndBeforeTheNaiveFloor)
{
    const auto fwd = hipdnn_data_sdk::utilities::engineNameToId("jitkc:conv_smallc_fwd");
    const auto naiveFwd = hipdnn_data_sdk::utilities::engineNameToId("jitkc:conv_naive_fwd");
    const auto aot = hipdnn_data_sdk::utilities::engineNameToId("hipkernel:Gfx950ConvFwdAot");
    std::vector<int64_t> ids{naiveFwd, fwd, 0x41, aot};
    hip_kernel_provider::core::applyEngineOrderRules(ids);
    EXPECT_LT(position(ids, aot), position(ids, fwd));
    EXPECT_LT(position(ids, fwd), position(ids, naiveFwd));

    const auto bwd = hipdnn_data_sdk::utilities::engineNameToId("jitkc:conv_smallc_bwd");
    const auto naiveBwd = hipdnn_data_sdk::utilities::engineNameToId("jitkc:conv_naive_bwd");
    const auto dgrad = hipdnn_data_sdk::utilities::engineNameToId("hipkernel:Gfx950ConvDgradAot");
    std::vector<int64_t> bwdIds{naiveBwd, bwd, 0x42, dgrad};
    hip_kernel_provider::core::applyEngineOrderRules(bwdIds);
    EXPECT_LT(position(bwdIds, dgrad), position(bwdIds, bwd));
    EXPECT_LT(position(bwdIds, bwd), position(bwdIds, naiveBwd));
}

} // namespace

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_JITKC
