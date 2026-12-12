// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <cstdint>
#include <limits>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include <gtest/gtest.h>

#include "engines/kernel_ingestor_engine/packs/ConvWgradAotGeometry.hpp"
#include "tests/engines/kernel_ingestor_engine/packs/ConvWgradTestCatalog.hpp"

/**
 * @file TestGfx950ConvWgradGeometry.cpp
 * @brief The hipkernel:Gfx950ConvWgradAot launch plan against the rocKE adapter's own:
 *        every shipped catalog instance on every golden problem, compared plan for plan by
 *        digest (and a few in full). The golden vectors are Gfx950ConvWgradAotTestVectors.hpp,
 *        which tools/make_conv_wgrad_aot_test_vectors.py wrote from
 *        convolution_backward_filter.py. Host-only.
 */
namespace
{

namespace wgrad = hip_kernel_provider::kernel_ingestor_engine::conv_wgrad_aot;
namespace vectors = hip_kernel_provider::kernel_ingestor_engine::gfx950_wgrad_test_vectors;
namespace catalog = hip_kernel_provider::kernel_ingestor_engine::wgrad_test_catalog;

using catalog::describe;

TEST(TestGfx950ConvWgradGeometry, EveryCatalogInstanceParses)
{
    for(const auto* dtype : {"fp16", "bf16"})
    {
        size_t helpers = 0;
        size_t twoStage = 0;
        size_t gatherGrouped = 0;
        for(const auto& entry : catalog::catalog(dtype))
        {
            ASSERT_TRUE(entry.instance) << entry.text("instance_id");
            EXPECT_EQ(entry.instance->implicit.has_value(), entry.integer("kernel_family") == 0);
            helpers += entry.isHelper() ? 1 : 0;
            if(entry.instance->implicit && entry.instance->implicit->twoStage)
            {
                ++twoStage;
            }
            if(entry.instance->direct && entry.instance->direct->gatherGrouped)
            {
                ++gatherGrouped;
            }
        }
        // The shipped catalog, exactly: 111 implicit-GEMM, 123 direct and 11 helper
        // instances per dtype. A change here is a catalog change and regenerates these
        // vectors (tools/make_conv_wgrad_aot_test_vectors.py).
        EXPECT_EQ(catalog::catalog(dtype).size(), 245U) << dtype;
        EXPECT_GT(helpers, 0U) << dtype;
        EXPECT_GT(twoStage, 0U) << dtype << ": no two-stage instance in the catalog";
        EXPECT_GT(gatherGrouped, 0U) << dtype << ": no grouped-gather instance in the catalog";
    }
}

TEST(TestGfx950ConvWgradGeometry, PlansMatchTheAdapterOverTheCatalog)
{
    std::map<std::string, size_t> servedByVariant;
    size_t twoStagePlans = 0;
    for(const auto& row : vectors::servedMatrix())
    {
        const auto problem = catalog::toProblem(row.problem);
        const auto& entries = catalog::catalog(row.dtype);
        ASSERT_EQ(std::string_view(row.served).size(), entries.size());
        uint64_t folded = catalog::FNV_OFFSET;
        for(size_t i = 0; i < entries.size(); ++i)
        {
            const auto& entry = entries[i];
            const bool expected = row.served[i] == '1';
            const auto plan = entry.isHelper()
                                  ? std::nullopt
                                  : wgrad::instancePlan(problem, *entry.instance, true);
            EXPECT_EQ(plan.has_value(), expected)
                << entry.text("direct_variant") << " " << entry.text("instance_id") << " on "
                << describe(problem) << " " << row.dtype;
            if(!plan)
            {
                continue;
            }
            const auto digest = wgrad::planDigest(*plan);
            catalog::foldPlanDigest(folded, digest);
            const bool implicitGemm = !entry.isHelper() && entry.instance->implicit;
            ++servedByVariant[implicitGemm ? std::string("implicit_gemm")
                                           : entry.text("direct_variant")];
            if(entry.instance->implicit && entry.instance->implicit->twoStage)
            {
                ++twoStagePlans;
                EXPECT_TRUE(plan->zeroWs);
                EXPECT_FALSE(plan->zeroDw);
                EXPECT_EQ(plan->steps.size(), 2U);
            }
        }
        EXPECT_EQ(folded, row.digest) << describe(problem) << " " << row.dtype;
    }
    EXPECT_GT(twoStagePlans, 0U) << "no two-stage plan was ever built over the golden problems";
    for(const auto* variant : {"implicit_gemm",
                               "direct_wgrad_tiled",
                               "direct_wgrad_dw",
                               "direct_wgrad_dw_mfma",
                               "direct_wgrad_gather",
                               "direct_wgrad_grouped_mfma"})
    {
        EXPECT_GT(servedByVariant[variant], 0U) << variant;
    }
}

TEST(TestGfx950ConvWgradGeometry, FullPlansMatchTheAdapter)
{
    ASSERT_GT(vectors::fullPlans().size(), 4U);
    for(const auto& full : vectors::fullPlans())
    {
        const auto& row = vectors::servedMatrix()[full.row];
        const auto problem = catalog::toProblem(row.problem);
        const auto& entry = catalog::catalog(row.dtype)[full.instance];
        SCOPED_TRACE(entry.text("direct_variant") + " " + entry.text("instance_id") + " on "
                     + describe(problem));
        const auto plan = wgrad::instancePlan(problem, *entry.instance, true);
        ASSERT_TRUE(plan);
        EXPECT_EQ(wgrad::serializePlan(*plan), full.serialized);
    }
}

TEST(TestGfx950ConvWgradGeometry, DisablingThe16BitAtomicRefusesOnlySingleStageSplitK)
{
    size_t refused = 0;
    size_t twoStageKept = 0;
    for(const auto& row : vectors::servedMatrix())
    {
        const auto problem = catalog::toProblem(row.problem);
        const auto geometry = wgrad::deriveGeometry(problem);
        if(!geometry)
        {
            continue;
        }
        for(const auto& entry : catalog::catalog(row.dtype))
        {
            if(entry.isHelper() || !entry.instance->implicit)
            {
                continue;
            }
            const auto& instance = *entry.instance->implicit;
            const bool admitted = wgrad::implicitAdmits(problem, *geometry, instance, true);
            const bool atomicSplit = instance.splitK > 1 && !instance.twoStage;
            EXPECT_EQ(wgrad::implicitAdmits(problem, *geometry, instance, false),
                      admitted && !atomicSplit)
                << entry.text("instance_id") << " on " << describe(problem) << " " << row.dtype;
            refused += (admitted && atomicSplit) ? 1 : 0;
            twoStageKept += (admitted && instance.twoStage) ? 1 : 0;
        }
    }
    EXPECT_GT(refused, 0U) << "no single-stage split-K instance served a golden problem";
    EXPECT_GT(twoStageKept, 0U) << "no two-stage instance served a golden problem";
}

TEST(TestGfx950ConvWgradGeometry, GridWithMoreThan32BitWorkItemsAlongXIsRefused)
{
    constexpr int64_t I32_MAX = std::numeric_limits<int32_t>::max();
    // 2^22 blocks of 1024 threads is 2^32 work-items: under the block-count cap, over the
    // launch's 32-bit x extent.
    EXPECT_FALSE(wgrad::gridFits({int64_t{1} << 22, 1, 1}, 1024, I32_MAX));
    EXPECT_TRUE(wgrad::gridFits({(int64_t{1} << 22) - 1, 1, 1}, 1024, I32_MAX));
    EXPECT_TRUE(wgrad::gridFits({I32_MAX, 1, 1}, 1, I32_MAX));
}

TEST(TestGfx950ConvWgradGeometry, UnknownOrIncompleteMetadataIsRefused)
{
    const auto& implicit = catalog::firstEntry(
        "fp16", [](const catalog::Entry& e) { return e.integer("kernel_family") == 0; });
    const auto& tiled = catalog::firstEntry("fp16", [](const catalog::Entry& e) {
        return e.text("direct_variant") == "direct_wgrad_tiled";
    });
    // parseAotInstance is deliberately not as exhaustively defensive as
    // ConvDgradAotGeometry.hpp's own parser (no per-knob "this variant does
    // not use this field" cross-check -- see the geometry header's own
    // comment on it): only the fields each branch actually reads are
    // required; a direct instance's unread implicit-GEMM placeholder fields
    // (tile_m, warp_m, ...) are not read at all, so removing one is not
    // refused. This test only names fields the parser does read for each
    // entry, not every KMD field.
    const std::vector<std::string> implicitRequired{"dtype",
                                                    "layout",
                                                    "wave_size",
                                                    "kernel_family",
                                                    "direct_variant",
                                                    "tile_m",
                                                    "tile_n",
                                                    "tile_k",
                                                    "warp_m",
                                                    "warp_n",
                                                    "group_merge",
                                                    "ws_replicas",
                                                    "split_k",
                                                    "two_stage",
                                                    "vector_size_a",
                                                    "vector_size_b",
                                                    "vector_size_c",
                                                    "grouped"};
    const std::vector<std::string> tiledRequired{
        "dtype",        "layout",        "wave_size", "kernel_family", "direct_variant",
        "filter_h",     "filter_w",      "stride_h",  "stride_w",      "pad_h",
        "pad_w",        "cpg",           "kpg",       "prefetch",      "row_unroll",
        "rows_per_seg", "target_blocks", "unfold_n",  "wave_c16",      "wave_k16",
        "waves_c",      "waves_k",       "pingpong",  "pp_tight",      "q_groups",
        "row_tail",     "gpack",         "one_split", "dw16"};
    for(const auto& [entry, required] :
        {std::pair{&implicit, implicitRequired}, std::pair{&tiled, tiledRequired}})
    {
        ASSERT_TRUE(wgrad::parseAotInstance(catalog::FieldsMetadata{entry->fields}));
        for(const auto& [field, value] : std::vector<std::pair<std::string, catalog::FieldValue>>{
                {"direct_variant", std::string("bogus")},
                {"kernel_family", int64_t{3}},
                {"layout", std::string("NCHW")},
                {"wave_size", int64_t{32}},
                {"dtype", std::string("fp32")}})
        {
            auto fields = entry->fields;
            fields[field] = value;
            EXPECT_FALSE(wgrad::parseAotInstance(catalog::FieldsMetadata{fields}))
                << entry->text("direct_variant") << " " << field;
        }
        for(const auto& field : required)
        {
            auto fields = entry->fields;
            fields.erase(field);
            EXPECT_FALSE(wgrad::parseAotInstance(catalog::FieldsMetadata{fields}))
                << entry->text("direct_variant") << " without " << field;
        }
    }
}

// The per-channel folds (gather, grouped MFMA) sum KH*KW*cpg taps, the per-group ones KH*KW:
// a fold helper looked up with the wrong tap count sums the partitions misaligned.
TEST(TestGfx950ConvWgradGeometry, PerChannelFoldHelpersSumFilterTapsTimesChannelsPerGroup)
{
    // 4 groups of 8 channels each.
    const wgrad::Problem problem{2, 14, 14, 32, 32, 3, 5, 1, 1, 1, 2, 1, 1, 4};
    const auto geometry = wgrad::deriveGeometry(problem);
    ASSERT_TRUE(geometry);
    ASSERT_EQ(geometry->cpg, 8);

    const auto taps = [&](wgrad::DirectVariant variant) {
        wgrad::AotInstance instance;
        instance.family = wgrad::KernelFamily::DIRECT;
        instance.dtype = "fp16";
        instance.direct = wgrad::DirectInstance{};
        instance.direct->variant = variant;
        instance.direct->filterH = problem.y;
        instance.direct->filterW = problem.x;
        return wgrad::helperExtras(problem, instance).first;
    };
    EXPECT_EQ(taps(wgrad::DirectVariant::DIRECT_WGRAD_GATHER), 3 * 5 * 8);
    EXPECT_EQ(taps(wgrad::DirectVariant::DIRECT_WGRAD_GROUPED_MFMA), 3 * 5 * 8);
    EXPECT_EQ(taps(wgrad::DirectVariant::DIRECT_WGRAD_DW), 3 * 5);
    EXPECT_EQ(taps(wgrad::DirectVariant::DIRECT_WGRAD_DW_COLS), 3 * 5);
    // Not folded: no helper step, so no tap count.
    EXPECT_EQ(taps(wgrad::DirectVariant::DIRECT_WGRAD_TILED), 0);

    // Ungrouped, one channel per group: the same count either way.
    const wgrad::Problem depthwise{2, 14, 14, 32, 32, 3, 5, 1, 1, 1, 2, 1, 1, 32};
    wgrad::AotInstance gather;
    gather.family = wgrad::KernelFamily::DIRECT;
    gather.direct = wgrad::DirectInstance{};
    gather.direct->variant = wgrad::DirectVariant::DIRECT_WGRAD_GATHER;
    gather.direct->filterH = 3;
    gather.direct->filterW = 5;
    EXPECT_EQ(wgrad::helperExtras(depthwise, gather).first, 3 * 5);
}

// The engine allocates dW at its native 16-bit width, so only the dw16 (whole-store) mode
// of direct_wgrad_tiled writes it; any other mode writes fp32, into a zeroed workspace of
// dW's element count that the one-replica reduce helper casts into dW.
TEST(TestGfx950ConvWgradGeometry, Fp32DwTiledInstancesCastAWorkspaceIntoDw)
{
    const auto& tiled = catalog::firstEntry("fp16", [](const catalog::Entry& e) {
        return e.text("direct_variant") == "direct_wgrad_tiled" && e.integer("dw16") == 0;
    });
    ASSERT_TRUE(tiled.instance);
    EXPECT_FALSE(tiled.instance->direct->dw16);
    for(const auto& [dw16, oneSplit] : std::vector<std::pair<int64_t, int64_t>>{{1, 0}, {2, 1}})
    {
        auto fields = tiled.fields;
        fields["dw16"] = dw16;
        fields["one_split"] = oneSplit;
        EXPECT_FALSE(wgrad::parseAotInstance(catalog::FieldsMetadata{fields}))
            << "dw16=" << dw16 << " one_split=" << oneSplit;
    }
    size_t served = 0;
    for(const auto& row : vectors::servedMatrix())
    {
        const auto problem = catalog::toProblem(row.problem);
        const auto plan = wgrad::instancePlan(problem, *tiled.instance, true);
        if(!plan)
        {
            continue;
        }
        ++served;
        EXPECT_EQ(wgrad::helperExtras(problem, *tiled.instance).second,
                  wgrad::TILED_CAST_WS_REPLICAS);
        ASSERT_EQ(plan->steps.size(), 2U) << describe(problem);
        EXPECT_EQ(plan->steps[0].buffers[2], wgrad::Buffer::WS) << describe(problem);
        EXPECT_EQ(plan->steps[1].kernel, wgrad::PlanKernel::HELPER_REDUCE) << describe(problem);
        EXPECT_EQ(plan->steps[1].buffers[2], wgrad::Buffer::DW) << describe(problem);
        EXPECT_TRUE(plan->zeroWs);
        EXPECT_FALSE(plan->zeroDw);
        ASSERT_EQ(plan->workspaces.size(), 1U);
        EXPECT_EQ(plan->workspaces[0].bytes,
                  problem.k * problem.y * problem.x * plan->geometry.cpg * 4)
            << describe(problem);
    }
    EXPECT_GT(served, 0U) << "the fp32-dW tiled instance served no golden problem";

    const auto& dw16 = catalog::firstEntry("fp16", [](const catalog::Entry& e) {
        return e.text("direct_variant") == "direct_wgrad_tiled" && e.integer("dw16") == 1;
    });
    ASSERT_TRUE(dw16.instance);
    for(const auto& row : vectors::servedMatrix())
    {
        const auto problem = catalog::toProblem(row.problem);
        if(const auto plan = wgrad::instancePlan(problem, *dw16.instance, true))
        {
            EXPECT_EQ(plan->steps.size(), 1U) << describe(problem);
            EXPECT_EQ(wgrad::helperExtras(problem, *dw16.instance).second, 0);
        }
    }
}

TEST(TestGfx950ConvWgradGeometry, The16BitAtomicOptOutAcceptsOnlyUnsetOrOne)
{
    EXPECT_EQ(wgrad::parseAtomic16BitSplitKAllowed(""), std::optional<bool>(true));
    EXPECT_EQ(wgrad::parseAtomic16BitSplitKAllowed("1"), std::optional<bool>(false));
    for(const auto* malformed : {"0", "true", "yes", "2", " 1"})
    {
        EXPECT_EQ(wgrad::parseAtomic16BitSplitKAllowed(malformed), std::nullopt) << malformed;
    }
}

} // namespace
