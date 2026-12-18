// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <algorithm>
#include <cstdint>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <vector>

#include <gtest/gtest.h>

#include "engines/kernel_ingestor_engine/packs/ConvWgradAotGeometry.hpp"
#include "tests/engines/kernel_ingestor_engine/packs/ConvWgradTestCatalog.hpp"

/**
 * @file TestGfx1250ConvWgradGeometry.cpp
 * @brief The hipkernel:Gfx1250ConvWgradAot launch plan against the rocKE adapter's own:
 *        every shipped catalog instance on every golden problem, compared plan for plan by
 *        digest (and a few in full). The golden vectors are Gfx1250ConvWgradAotTestVectors.hpp,
 *        which tools/make_conv_wgrad_aot_test_vectors.py --arch gfx1250 wrote from
 *        convolution_backward_filter.py. Host-only.
 */
namespace
{

namespace wgrad = hip_kernel_provider::kernel_ingestor_engine::conv_wgrad_aot;
namespace vectors = hip_kernel_provider::kernel_ingestor_engine::gfx1250_wgrad_test_vectors;
namespace catalog = hip_kernel_provider::kernel_ingestor_engine::wgrad_test_catalog;
namespace gfx1250 = catalog::gfx1250;

using catalog::describe;

TEST(TestGfx1250ConvWgradGeometry, EveryCatalogInstanceParses)
{
    for(const auto* dtype : {"fp16", "bf16"})
    {
        size_t helpers = 0;
        for(const auto& entry : gfx1250::catalog(dtype))
        {
            ASSERT_TRUE(entry.instance)
                << entry.text("direct_variant") << " " << entry.text("instance_id");
            EXPECT_EQ(entry.instance->implicit.has_value(), entry.integer("kernel_family") == 0);
            EXPECT_EQ(entry.instance->target.arch, wgrad::GFX1250.arch);
            EXPECT_EQ(entry.instance->waveSize, 32);
            helpers += entry.isHelper() ? 1 : 0;
        }
        EXPECT_GT(helpers, 0U) << dtype;
    }
}

// A gfx1250 instance's metadata is not a gfx950 one (wave size, families, knob fields): the
// gfx950 engine refuses every gfx1250 kernel, so a pack can never be served by the other
// engine's plan.
TEST(TestGfx1250ConvWgradGeometry, TheGfx950EngineRefusesEveryGfx1250Instance)
{
    for(const auto* dtype : {"fp16", "bf16"})
    {
        for(const auto& entry : gfx1250::catalog(dtype))
        {
            EXPECT_FALSE(
                wgrad::parseAotInstance(catalog::FieldsMetadata{entry.fields}, wgrad::GFX950))
                << entry.text("instance_id");
        }
    }
}

TEST(TestGfx1250ConvWgradGeometry, PlansMatchTheAdapterOverTheCatalog)
{
    std::map<std::string, size_t> servedByVariant;
    for(const auto& row : vectors::servedMatrix())
    {
        const auto problem = catalog::toProblem(row.problem);
        const auto& entries = gfx1250::catalog(row.dtype);
        ASSERT_EQ(std::string_view(row.served).size(), entries.size());
        uint64_t folded = catalog::FNV_OFFSET;
        for(size_t i = 0; i < entries.size(); ++i)
        {
            const auto& entry = entries[i];
            const bool expected = row.served[i] == '1';
            const auto plan
                = entry.isHelper() ? std::nullopt : wgrad::instancePlan(problem, *entry.instance);
            EXPECT_EQ(plan.has_value(), expected)
                << entry.text("direct_variant") << " " << entry.text("instance_id") << " on "
                << describe(problem) << " " << row.dtype;
            if(!plan)
            {
                continue;
            }
            catalog::foldPlanDigest(folded, wgrad::planDigest(*plan));
            const bool implicitGemm = !entry.isHelper() && entry.instance->implicit;
            ++servedByVariant[implicitGemm ? std::string("implicit_gemm")
                                           : entry.text("direct_variant")];
        }
        EXPECT_EQ(folded, row.digest) << describe(problem) << " " << row.dtype;
    }
    // Every family of the catalog has a golden plan.
    std::set<std::string> families;
    for(const auto* dtype : {"fp16", "bf16"})
    {
        for(const auto& entry : gfx1250::catalog(dtype))
        {
            if(!entry.isHelper())
            {
                families.insert(entry.instance->implicit ? std::string("implicit_gemm")
                                                         : entry.text("direct_variant"));
            }
        }
    }
    for(const auto& family : families)
    {
        EXPECT_GT(servedByVariant[family], 0U) << family;
    }
}

TEST(TestGfx1250ConvWgradGeometry, FullPlansMatchTheAdapter)
{
    ASSERT_GT(vectors::fullPlans().size(), 2U);
    for(const auto& full : vectors::fullPlans())
    {
        const auto& row = vectors::servedMatrix()[full.row];
        const auto problem = catalog::toProblem(row.problem);
        const auto& entry = gfx1250::catalog(row.dtype)[full.instance];
        SCOPED_TRACE(entry.text("direct_variant") + " " + entry.text("instance_id") + " on "
                     + describe(problem));
        const auto plan = wgrad::instancePlan(problem, *entry.instance);
        ASSERT_TRUE(plan);
        EXPECT_EQ(wgrad::serializePlan(*plan), full.serialized);
    }
}

// The kernel-argument names and kinds of each plan ABI, as the adapter's
// conv_wgrad_aot_step_signature records them: the same five ABIs as gfx950's.
TEST(TestGfx1250ConvWgradGeometry, StepArgumentsMatchTheAdaptersSignatures)
{
    ASSERT_EQ(vectors::stepSignatures().size(), 5U);
    for(const auto& signature : vectors::stepSignatures())
    {
        std::vector<std::string> expected;
        std::string_view rest(signature.arguments);
        while(!rest.empty())
        {
            const auto end = rest.find(';');
            expected.emplace_back(rest.substr(0, end));
            rest = end == std::string_view::npos ? std::string_view{} : rest.substr(end + 1);
        }
        std::vector<std::string> actual;
        for(const auto& argument : wgrad::stepArguments(static_cast<wgrad::Abi>(signature.abi)))
        {
            actual.push_back(std::string(argument.name) + (argument.pointer ? ":p" : ":i"));
        }
        EXPECT_EQ(actual, expected) << "abi " << signature.abi;
    }
}

// Every direct instance that writes fp32 dW runs into a zeroed workspace of its replica count
// that the reduce helper at that count folds into dW (helperExtras keys the same count), and
// a folded one's fold helper is looked up by its block shape as well as its taps.
TEST(TestGfx1250ConvWgradGeometry, DirectPlansReduceOrFoldTheirWidePartials)
{
    size_t reduced = 0;
    size_t folded = 0;
    for(const auto& row : vectors::servedMatrix())
    {
        const auto problem = catalog::toProblem(row.problem);
        for(const auto& entry : gfx1250::catalog(row.dtype))
        {
            if(entry.isHelper() || !entry.instance->direct)
            {
                continue;
            }
            const auto plan = wgrad::instancePlan(problem, *entry.instance);
            if(!plan)
            {
                continue;
            }
            const auto extras = wgrad::helperExtras(problem, *entry.instance);
            ASSERT_EQ(plan->steps.size(), 2U) << describe(problem);
            EXPECT_EQ(plan->steps[0].buffers[2], wgrad::Buffer::WS);
            EXPECT_EQ(plan->steps[1].buffers[2], wgrad::Buffer::DW);
            EXPECT_FALSE(plan->zeroDw);
            if(plan->steps[1].kernel == wgrad::PlanKernel::HELPER_REDUCE)
            {
                ++reduced;
                EXPECT_TRUE(plan->zeroWs);
                EXPECT_GT(extras.reduceWsReplicas, 0);
                EXPECT_EQ(extras.reduceWsReplicas,
                          wgrad::fp32DwReplicas(*entry.instance->direct, wgrad::GFX1250));
            }
            else
            {
                ++folded;
                EXPECT_EQ(plan->steps[1].kernel, wgrad::PlanKernel::HELPER_FOLD);
                EXPECT_GT(extras.taps, 0);
                EXPECT_TRUE(extras.fold == wgrad::foldShape(entry.instance->direct->variant));
            }
        }
    }
    EXPECT_GT(reduced + folded, 0U);
}

} // namespace
