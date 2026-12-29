// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <cstdint>
#include <exception>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <vector>

#include <gtest/gtest.h>

#include "engines/kernel_ingestor_engine/packs/ConvWgradAotGeometry.hpp"
#include "tests/engines/kernel_ingestor_engine/packs/ConvWgradMatcherTestSupport.hpp"
#include "tests/engines/kernel_ingestor_engine/packs/ConvWgradTestCatalog.hpp"
#include "tests/engines/kernel_ingestor_engine/packs/IngestorPackTestSupport.hpp"

/**
 * @file TestGfx1250ConvWgradMatchers.cpp
 * @brief hipkernel:Gfx1250ConvWgradAot's native symbols, reached through the registry by
 *        the names its descriptors carry: the graph matcher (the checks shared with the
 *        gfx950 engine in ConvWgradMatcherTestSupport.hpp, plus the gfx1250 wave32 gate),
 *        and the kernel matcher, fallback score and dispatch preparation over the catalog
 *        prepared by the engine's KernelPrepareFn: they serve exactly the adapter's served
 *        matrix (Gfx1250ConvWgradAotTestVectors.hpp), and each direct family's plan finds
 *        the fold or reduce helper it names (taps and fold block shape, or replica count).
 *        Host-only.
 */
namespace
{

using namespace hip_kernel_provider::kernel_ingestor_engine::testing;
using namespace hip_kernel_provider::kernel_ingestor_engine::wgrad_matcher_test;
namespace vectors = hip_kernel_provider::kernel_ingestor_engine::gfx1250_wgrad_test_vectors;
using hipdnn_plugin_sdk::ingestor::DeviceProperties;
using hipdnn_plugin_sdk::ingestor::KernelDefinition;

constexpr PackSymbols GFX1250_CONV_WGRAD_AOT{"hipkernel:Gfx1250ConvWgradAot",
                                             "hipkernel.gfx1250_conv_wgrad_aot.graph_match",
                                             "",
                                             "hipkernel.gfx1250_conv_wgrad_aot.kernel_match",
                                             "hipkernel.gfx1250_conv_wgrad_aot.score",
                                             "hipkernel.gfx1250_conv_wgrad_aot.dispatch",
                                             "gfx1250_conv_wgrad.dy.uid",
                                             "gfx1250_conv_wgrad.x.uid",
                                             "gfx1250_conv_wgrad.dw.uid"};
constexpr std::string_view PROBLEM_TOKEN = "_gfx1250_conv_wgrad.problem";
constexpr std::string_view NODE_NAME = "gfx1250_conv_wgrad_test";
constexpr std::string_view KERNEL_PREFIX = "gfx1250_conv_wgrad_aot_";

/// A gfx1250 (wave32) device, by value: the matcher tests run on CPU-only hosts.
DeviceProperties gfx1250Properties(int warpSize = 32)
{
    DeviceProperties properties;
    properties.gcnArchName = "gfx1250";
    properties.warpSize = warpSize;
    return properties;
}

TEST(TestGfx1250ConvWgradGraphMatcher, BindsTheBackwardWeightTensorsAndTheProblem)
{
    expectBindsTheBackwardWeightTensorsAndTheProblem(
        GFX1250_CONV_WGRAD_AOT, PROBLEM_TOKEN, gfx1250Properties(), NODE_NAME);
}

TEST(TestGfx1250ConvWgradGraphMatcher, RefusesTensorsThatDisagreeWithTheProblem)
{
    expectRefusesTensorsThatDisagreeWithTheProblem(
        GFX1250_CONV_WGRAD_AOT, gfx1250Properties(), NODE_NAME);
}

// Its bundle ships no NCHW transposes and its catalog is measured on NHWC graphs alone, so
// any packed NCHW operand is refused at the graph -- also the full-window filter, which the
// gfx950 engine views as a 1x1 conv.
TEST(TestGfx1250ConvWgradGraphMatcher, RefusesPackedNchwOperands)
{
    const auto toNchw = [](TensorSpec& tensor) {
        const auto& d = tensor.dims;
        tensor.strides = {d[1] * d[2] * d[3], d[2] * d[3], d[3], 1};
    };
    for(size_t operand = 0; operand < 3; ++operand)
    {
        SCOPED_TRACE(operand);
        GraphSpec spec;
        toNchw(spec.tensors[operand]);
        const GraphFixture fixture(buildGraph(spec, NODE_NAME), gfx1250Properties());
        EXPECT_FALSE(matchesGraph(GFX1250_CONV_WGRAD_AOT, fixture.context()));
    }
    GraphSpec fullWindow;
    fullWindow.tensors = {nhwc(2, 64, 1, 1), nhwc(2, 16, 5, 5), nhwc(64, 16, 5, 5)};
    fullWindow.prePadding = fullWindow.postPadding = {0, 0};
    {
        const GraphFixture fixture(buildGraph(fullWindow, NODE_NAME), gfx1250Properties());
        EXPECT_TRUE(matchesGraph(GFX1250_CONV_WGRAD_AOT, fixture.context()));
    }
    toNchw(fullWindow.tensors[1]);
    toNchw(fullWindow.tensors[2]);
    const GraphFixture fixture(buildGraph(fullWindow, NODE_NAME), gfx1250Properties());
    EXPECT_FALSE(matchesGraph(GFX1250_CONV_WGRAD_AOT, fixture.context()));
}

// A batch whose dY and X pass the i32 kernel ABI while one image fits: the gfx950 engine runs
// it as batch slices, this one refuses the graph.
TEST(TestGfx1250ConvWgradGraphMatcher, RefusesBatchesPastTheI32Abi)
{
    GraphSpec spec;
    spec.tensors = {nhwc(32, 64, 768, 768), nhwc(32, 64, 768, 768), nhwc(64, 64, 3, 3)};
    const GraphFixture fixture(buildGraph(spec, NODE_NAME), gfx1250Properties());
    EXPECT_FALSE(matchesGraph(GFX1250_CONV_WGRAD_AOT, fixture.context()));
}

// The engine of one architecture at its wave size: a gfx950 device, or a gfx1250 one
// reporting wave64, is not this engine's, so the matcher refuses it whatever the tensors.
TEST(TestGfx1250ConvWgradGraphMatcher, RefusesAnotherArchitectureOrWaveSize)
{
    for(const auto& properties : {gfx950Properties(), gfx1250Properties(64)})
    {
        const GraphFixture fixture(buildGraph(GraphSpec{}, NODE_NAME), properties);
        EXPECT_FALSE(matchesGraph(GFX1250_CONV_WGRAD_AOT, fixture.context()));
    }
}

TEST(TestGfx1250ConvWgradKernelMatcher, ServesExactlyWhatTheAdapterServesOverTheCatalog)
{
    expectServesWhatTheAdapterServes<catalog::Gfx1250Vectors>(
        GFX1250_CONV_WGRAD_AOT, vectors::servedMatrix(), gfx1250Properties(), NODE_NAME, 1);
}

/// Whether helper @p entry is the one a plan step of @p step's kind looks up with @p extras.
bool isNamedHelper(const catalog::Entry& entry,
                   wgrad::PlanKernel step,
                   const wgrad::HelperExtras& extras)
{
    if(step == wgrad::PlanKernel::HELPER_FOLD)
    {
        return entry.text("direct_variant") == "direct_wgrad_fold"
               && entry.integer("taps") == extras.taps
               && entry.integer("fold_cols") == extras.fold.cols
               && entry.integer("fold_slices") == extras.fold.slices
               && entry.integer("fold_unroll") == extras.fold.unroll;
    }
    return entry.text("direct_variant") == "direct_wgrad_reduce"
           && entry.integer("reduce_ws_replicas") == extras.reduceWsReplicas;
}

/// @p main in pack @p pack beside @p helpers, prepared by the engine, on @p problem: the
/// kernel matcher serves it, the workspace is the plan's and preparation passes the plan
/// and helper lookups exactly when @p served.
void expectServedWithHelpers(const catalog::Entry& main,
                             const std::vector<catalog::Entry>& helpers,
                             const wgrad::Problem& problem,
                             const wgrad::Plan& plan,
                             uint8_t pack,
                             bool served)
{
    // An archive per pack: a helper missing from the pack is also looked up in the archive's
    // other packs.
    const std::string archive
        = "test_gfx1250_conv_wgrad_helpers_" + std::to_string(pack) + ".kpack";
    std::vector<KernelDefinition> kernels{kernelOf(main, pack, KERNEL_PREFIX, archive)};
    for(const auto& helper : helpers)
    {
        kernels.push_back(kernelOf(helper, pack, KERNEL_PREFIX, archive));
    }
    prepareKernels(kernels, GFX1250_CONV_WGRAD_AOT);
    const auto spec = graphSpec(problem, dataTypeOf(main.dtype));
    ASSERT_TRUE(spec);
    const GraphFixture fixture(buildGraph(*spec, NODE_NAME), gfx1250Properties());
    const auto bound = matchesGraph(GFX1250_CONV_WGRAD_AOT, fixture.context());
    ASSERT_TRUE(bound);
    EXPECT_EQ(matchesKernel(GFX1250_CONV_WGRAD_AOT, fixture.context(), kernels[0], *bound), served);
    const auto& handler = dispatchHandler(GFX1250_CONV_WGRAD_AOT);
    EXPECT_EQ(handler.workspaceBytes(fixture.context(), *bound, kernels[0]),
              served ? static_cast<size_t>(plan.workspaceBytes()) : 0U);
    try
    {
        handler.prepare(fixture.context(), *bound, kernels[0]);
        EXPECT_TRUE(served) << "prepared a kernel whose helper is not in its pack";
    }
    catch(const std::exception& error)
    {
        // With its helper present, preparation passes the plan and fails only loading the
        // kernel's code from an archive this test never wrote.
        const std::string message = error.what();
        EXPECT_EQ(message.find("does not satisfy") == std::string::npos, served) << message;
        EXPECT_EQ(message.find("no fold/reduce helper"), std::string::npos) << message;
    }
}

// Every direct family plans a helper step after its own: the fold helper of the tap count
// and fold block shape the instance implies (direct_wgrad_grouped_wmma's own narrower,
// deeper shape), or the reduce helper of its replica count. Served beside that helper alone,
// the instance matches and prepares; beside every other helper of its catalog, plus a fold
// helper of its taps at another block shape, it does not.
TEST(TestGfx1250ConvWgradKernelMatcher, LooksUpTheHelperItsPlanNames)
{
    std::set<std::string> families;
    for(const auto* dtype : {"fp16", "bf16"})
    {
        for(const auto& entry : catalog::gfx1250::catalog(dtype))
        {
            if(!entry.isHelper() && entry.instance->direct)
            {
                families.insert(entry.text("direct_variant"));
            }
        }
    }
    std::map<std::string, wgrad::PlanKernel> checked;
    uint8_t pack = 100;
    for(const auto& row : vectors::servedMatrix())
    {
        const auto problem = catalog::toProblem(row.problem);
        const auto& entries = catalog::gfx1250::catalog(row.dtype);
        for(size_t i = 0; i < entries.size(); ++i)
        {
            const auto& entry = entries[i];
            if(row.served[i] != '1' || entry.isHelper() || !entry.instance->direct
               || checked.count(entry.text("direct_variant")) != 0
               || !graphSpec(problem, dataTypeOf(row.dtype)))
            {
                continue;
            }
            const auto family = entry.text("direct_variant");
            SCOPED_TRACE(family + " " + entry.text("instance_id") + " on "
                         + catalog::describe(problem) + " " + row.dtype);
            const auto plan = wgrad::instancePlan(problem, *entry.instance);
            ASSERT_TRUE(plan);
            ASSERT_EQ(plan->steps.size(), 2U);
            const auto step = plan->steps[1].kernel;
            ASSERT_NE(step, wgrad::PlanKernel::SELF);
            const auto extras = wgrad::helperExtras(problem, *entry.instance);
            if(step == wgrad::PlanKernel::HELPER_FOLD)
            {
                EXPECT_TRUE(extras.fold == wgrad::foldShape(entry.instance->direct->variant));
            }
            std::vector<catalog::Entry> named;
            std::vector<catalog::Entry> others;
            for(const auto& helper : entries)
            {
                if(helper.isHelper())
                {
                    (isNamedHelper(helper, step, extras) ? named : others).push_back(helper);
                }
            }
            ASSERT_EQ(named.size(), 1U);
            if(step == wgrad::PlanKernel::HELPER_FOLD)
            {
                // The same taps at the default block shape when the instance names its own,
                // else at grouped WMMA's.
                auto reshaped = named.front();
                const auto other = extras.fold == wgrad::FoldShape{} ? wgrad::FoldShape{32, 32, 8}
                                                                     : wgrad::FoldShape{};
                reshaped.fields["fold_cols"] = other.cols;
                reshaped.fields["fold_slices"] = other.slices;
                reshaped.fields["fold_unroll"] = other.unroll;
                reshaped.fields["instance_id"] = entry.text("instance_id") + "_reshaped_fold";
                others.push_back(std::move(reshaped));
            }
            expectServedWithHelpers(entry, named, problem, *plan, pack++, true);
            expectServedWithHelpers(entry, others, problem, *plan, pack++, false);
            checked[family] = step;
        }
    }
    for(const auto& family : families)
    {
        EXPECT_EQ(checked.count(family), 1U) << family;
    }
    ASSERT_EQ(checked.count("direct_wgrad_grouped_wmma"), 1U);
    EXPECT_EQ(checked.at("direct_wgrad_grouped_wmma"), wgrad::PlanKernel::HELPER_FOLD);
    EXPECT_GT(std::count_if(
                  checked.begin(),
                  checked.end(),
                  [](const auto& item) { return item.second == wgrad::PlanKernel::HELPER_REDUCE; }),
              0);
}

} // namespace

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
