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
#include "engines/jitkc/conv/common/JitkcConvPlan.hpp"
#include "engines/jitkc/conv/common/JitkcConvProblem.hpp"
#include "engines/jitkc/conv/common/JitkcConvTestGraphs.hpp"
#include "engines/jitkc/conv/stem_bwd/JitkcConvStemBwd.hpp"
#include "engines/jitkc/conv/stem_bwd/JitkcConvStemTestSupport.hpp"
#include "engines/kernel_ingestor_engine/JitkcKernelCode.hpp"
#include "engines/kernel_ingestor_engine/packs/IngestorPackTestSupport.hpp"

/**
 * @file TestJitkcConvStemBwd.cpp
 * @brief Host tests of jitkc:conv_stem_bwd: the graphs it takes, the kernel match against the
 *        source tree's descriptor (geometry, layout and vector, columns, dtype, device), the
 *        two-launch plan (the filter transform, by name, then the main kernel) and its
 *        workspace, the transform values against the descriptor's lets, and the order.
 */
namespace
{

using namespace hip_kernel_provider::kernel_ingestor_engine;
using namespace hip_kernel_provider::kernel_ingestor_engine::testing;
using namespace hip_kernel_provider::kernel_ingestor_engine::testing::jitkc_conv_test;
using namespace hip_kernel_provider::kernel_ingestor_engine::testing::jitkc_conv_stem_test;
using hipdnn_flatbuffers_sdk::data_objects::DataType;
using jitkc_conv::ConvDirection;

constexpr const char* NAME = "conv_stem_bwd";
constexpr const char* TRANSFORM = "conv_stem_bwd_transform";

/// Backward data of a 7x7 stride-2 RGB stem (window 4), channels-last.
ConvShape stemShape()
{
    ConvShape shape;
    shape.n = 2;
    shape.c = 3;
    shape.k = 16;
    shape.input = {30, 34};
    shape.filter = {7, 7};
    shape.prePadding = {3, 3};
    shape.postPadding = {3, 3};
    shape.stride = {2, 2};
    shape.dilation = {1, 1};
    shape.channelsLast = true;
    return shape;
}

/// The descriptor-default config (f32 FMA, s2u4, channels-last vectors); @p change alters one knob.
hipdnn_plugin_sdk::ingestor::KernelDefinition stemConfig(const std::pair<std::string, Knob>& change
                                                         = {})
{
    std::vector<std::pair<std::string, Knob>> knobs{{"dtype", std::string("f32")},
                                                    {"atom", std::string("fma")},
                                                    {"geom", std::string("s2u4")},
                                                    {"layout", int64_t{1}},
                                                    {"vec", int64_t{4}},
                                                    {"nb", int64_t{12}},
                                                    {"kc", int64_t{8}},
                                                    {"th", int64_t{16}},
                                                    {"fm", int64_t{2}}};
    for(auto& [name, value] : knobs)
    {
        if(name == change.first)
        {
            value = change.second;
        }
    }
    return stemKernel(NAME, knobs, TRANSFORM);
}

TEST(TestJitkcConvStemBwd, TakesBackwardDataOfFewChannelsOnly)
{
    const auto pack = packOf(NAME);
    const GraphFixture bwd(buildGraph(specFor(stemShape(), ConvDirection::BACKWARD_DATA)),
                           deviceOfArch("gfx942"));
    EXPECT_TRUE(matchesGraph(pack, bwd.context()).has_value());
    const GraphFixture fwd(buildGraph(specFor(stemShape(), ConvDirection::FORWARD)),
                           deviceOfArch("gfx942"));
    EXPECT_FALSE(matchesGraph(pack, fwd.context()).has_value());
    auto grouped = stemShape();
    grouped.c = 4;
    grouped.k = 16;
    grouped.groups = 2;
    const GraphFixture groupedFixture(buildGraph(specFor(grouped, ConvDirection::BACKWARD_DATA)),
                                      deviceOfArch("gfx942"));
    EXPECT_FALSE(matchesGraph(pack, groupedFixture.context()).has_value());
}

TEST(TestJitkcConvStemBwd, KernelMatchChecksEveryConfigField)
{
    if(descriptorDirectory(NAME).empty())
    {
        GTEST_SKIP() << "the jitkc source tree is not beside this binary";
    }
    const GraphFixture fixture(buildGraph(specFor(stemShape(), ConvDirection::BACKWARD_DATA)),
                               deviceOfArch("gfx942"));
    const auto pack = packOf(NAME);
    const auto bound = matchesGraph(pack, fixture.context());
    ASSERT_TRUE(bound.has_value());
    EXPECT_TRUE(matchesKernel(pack, fixture.context(), stemConfig(), *bound));
    // The window, the stride, the layout, the vector loads, the columns, the dtype.
    EXPECT_FALSE(
        matchesKernel(pack, fixture.context(), stemConfig({"geom", std::string("s2u3")}), *bound));
    EXPECT_FALSE(
        matchesKernel(pack, fixture.context(), stemConfig({"geom", std::string("s4u4")}), *bound));
    EXPECT_FALSE(
        matchesKernel(pack, fixture.context(), stemConfig({"layout", int64_t{0}}), *bound));
    EXPECT_FALSE(matchesKernel(pack, fixture.context(), stemConfig({"vec", int64_t{1}}), *bound));
    EXPECT_FALSE(
        matchesKernel(pack, fixture.context(), stemConfig({"dtype", std::string("f16")}), *bound));
    auto four = stemShape();
    four.c = 4;
    const GraphFixture fourFixture(buildGraph(specFor(four, ConvDirection::BACKWARD_DATA)),
                                   deviceOfArch("gfx942"));
    const auto fourBound = matchesGraph(pack, fourFixture.context());
    ASSERT_TRUE(fourBound.has_value());
    EXPECT_FALSE(matchesKernel(pack, fourFixture.context(), stemConfig(), *fourBound))
        << "12 columns cannot hold 4 channels x 4 phases";
    EXPECT_TRUE(
        matchesKernel(pack, fourFixture.context(), stemConfig({"nb", int64_t{16}}), *fourBound));
}

TEST(TestJitkcConvStemBwd, WorkspaceHoldsTheTransformedFilter)
{
    const GraphFixture fixture(buildGraph(specFor(stemShape(), ConvDirection::BACKWARD_DATA)),
                               deviceOfArch("gfx942"));
    const auto pack = packOf(NAME);
    const auto bound = matchesGraph(pack, fixture.context());
    ASSERT_TRUE(bound.has_value());
    // nb 12 x window 4 x 4 x kp (K = 16 in chunks of 8) x 4 bytes.
    EXPECT_EQ(dispatchHandler(pack).workspaceBytes(fixture.context(), *bound, stemConfig()),
              size_t{12} * 4 * 4 * 16 * 4);
}

TEST(TestJitkcConvStemBwd, TransformPlanMirrorsTheDescriptorsLets)
{
    if(descriptorDirectory(NAME).empty())
    {
        GTEST_SKIP() << "the jitkc source tree is not beside this binary";
    }
    jitkcContext_t* ctx = nullptr;
    ASSERT_EQ(jitkcContextCreate(nullptr, &ctx), JITKC_STATUS_SUCCESS);
    jitkcKernel_t* descriptor = nullptr;
    const auto path = (descriptorDirectory(NAME) / (std::string(NAME) + ".jitkcd.json")).string();
    ASSERT_EQ(jitkcKernelLoadFile(ctx, path.c_str(), &descriptor, nullptr), JITKC_STATUS_SUCCESS);
    // 2-D stride 2; stride 1 on the space-to-depth view (scalars and column vectors); 3-D.
    struct Variant
    {
        std::string geom;
        int64_t layout, vec, nb, kc, th, fm;
        std::vector<int64_t> input, filter, pad, stride;
        bool channelsLast;
    };
    const std::vector<Variant> variants{
        {"s2u4", 1, 4, 12, 8, 16, 2, {30, 34}, {7, 7}, {3, 3}, {2, 2}, true},
        {"sd2u2", 0, 1, 16, 16, 4, 2, {19, 23}, {3, 3}, {1, 1}, {1, 1}, false},
        {"sd2u3", 0, 8, 16, 16, 4, 2, {19, 16}, {5, 5}, {2, 2}, {1, 1}, false},
        {"s1u3t3", 1, 8, 16, 16, 4, 2, {4, 9, 11}, {3, 3, 3}, {1, 1, 1}, {1, 1, 1}, true},
    };
    for(const auto& v : variants)
    {
        ConvShape shape;
        shape.n = 1;
        shape.c = 3;
        shape.k = 24;
        shape.input = v.input;
        shape.filter = v.filter;
        shape.prePadding = v.pad;
        shape.postPadding = v.pad;
        shape.stride = v.stride;
        shape.dilation = std::vector<int64_t>(v.input.size(), 1);
        shape.channelsLast = v.channelsLast;
        shape.dataType = v.layout == 0 || v.vec == 8 ? DataType::HALF : DataType::FLOAT;
        const std::string dtype = shape.dataType == DataType::HALF ? "f16" : "f32";
        const std::string atom = dtype == "f16" ? "mfma" : "fma";
        const GraphFixture fixture(buildGraph(specFor(shape, ConvDirection::BACKWARD_DATA)),
                                   deviceOfArch("gfx942"));
        const auto problem
            = jitkc_conv::parseConvProblem(fixture.context(), ConvDirection::BACKWARD_DATA);
        ASSERT_TRUE(problem.has_value()) << v.geom;
        const auto kernel = stemKernel(NAME,
                                       {{"dtype", dtype},
                                        {"atom", atom},
                                        {"geom", v.geom},
                                        {"layout", v.layout},
                                        {"vec", v.vec},
                                        {"nb", v.nb},
                                        {"kc", v.kc},
                                        {"th", v.th},
                                        {"fm", v.fm}},
                                       TRANSFORM);
        const auto plan = jitkc_conv::stem_bwd::transformPlanOf(*problem, kernel);
        ASSERT_TRUE(plan.has_value()) << v.geom;
        jitkcKnobs_t* knobs = nullptr;
        jitkcKnobsCreate(descriptor, &knobs);
        for(const auto& [name, value] : kernel.metadata)
        {
            if(name == jitkc_conv::AUXILIARIES_FIELD)
            {
                continue;
            }
            if(const auto* text = std::get_if<std::string>(&value))
            {
                jitkcKnobsSetEnum(knobs, name.c_str(), text->c_str(), nullptr);
            }
            else if(const auto* number = std::get_if<int64_t>(&value))
            {
                jitkcKnobsSetInt(knobs, name.c_str(), *number, nullptr);
            }
        }
        auto args = makeJitkcArgs();
        jitkc_conv::bindConvArgs(*problem, *args);
        const char* json = nullptr;
        ASSERT_EQ(jitkcKernelResolveJson(descriptor, knobs, "gfx942", args.get(), &json, nullptr),
                  JITKC_STATUS_SUCCESS)
            << v.geom;
        const std::string lets(json);
        const auto letOf = [&](const std::string& let) {
            const auto at = lets.find("\"" + let + "\":");
            return at == std::string::npos ? int64_t{-1}
                                           : std::stoll(lets.substr(at + let.size() + 3));
        };
        EXPECT_EQ(plan->kp, letOf("kp")) << v.geom;
        EXPECT_EQ(plan->kpr, letOf("kpr")) << v.geom;
        EXPECT_EQ(plan->oh, letOf("woh")) << v.geom;
        EXPECT_EQ(plan->ow, letOf("wow")) << v.geom;
        EXPECT_EQ(plan->dh, letOf("sdh")) << v.geom;
        EXPECT_EQ(plan->dw, letOf("sdw")) << v.geom;
        EXPECT_EQ(plan->sdv, letOf("sdv")) << v.geom;
        EXPECT_EQ(plan->phases, letOf("ph")) << v.geom;
        jitkcKnobsDestroy(knobs);
    }
    jitkcKernelDestroy(descriptor);
    jitkcContextDestroy(ctx);
}

std::ptrdiff_t position(const std::vector<int64_t>& ids, int64_t id)
{
    return std::find(ids.begin(), ids.end(), id) - ids.begin();
}

TEST(TestJitkcConvStemBwd, RanksAfterTheOtherBackwardDataEnginesAndBeforeTheNaiveFloor)
{
    const auto stem = hipdnn_data_sdk::utilities::engineNameToId("jitkc:conv_stem_bwd");
    const auto naive = hipdnn_data_sdk::utilities::engineNameToId("jitkc:conv_naive_bwd");
    const auto dgrad = hipdnn_data_sdk::utilities::engineNameToId("hipkernel:Gfx950ConvDgradAot");
    std::vector<int64_t> ids{naive, stem, 0x41, dgrad};
    hip_kernel_provider::core::applyEngineOrderRules(ids);
    EXPECT_LT(position(ids, dgrad), position(ids, stem));
    EXPECT_LT(position(ids, stem), position(ids, naive));
}

} // namespace

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_JITKC
