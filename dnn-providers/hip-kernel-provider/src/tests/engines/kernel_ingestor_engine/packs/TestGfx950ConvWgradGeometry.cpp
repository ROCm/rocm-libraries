// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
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
namespace conv_aot = hip_kernel_provider::kernel_ingestor_engine::conv_aot;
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
        std::map<std::string, size_t> perFamily;
        for(const auto& entry : catalog::catalog(dtype))
        {
            ASSERT_TRUE(entry.instance) << entry.text("instance_id");
            EXPECT_EQ(entry.instance->implicit.has_value(), entry.integer("kernel_family") == 0);
            helpers += entry.isHelper() ? 1 : 0;
            ++perFamily[entry.text("direct_variant")];
            if(entry.instance->implicit && entry.instance->implicit->twoStage)
            {
                ++twoStage;
            }
            if(entry.instance->direct && entry.instance->direct->gatherGrouped)
            {
                ++gatherGrouped;
            }
        }
        // The catalog's identity (exactly which instances it holds) is
        // test_the_vectors_hold_exactly_the_shipped_instances' to own; here every family the
        // engine serves, and both helpers, are present. direct_wgrad_dw_cols is held back
        // (rocKE's PROVIDER_HELD_DIRECT_VARIANTS) until a ranker codes it.
        EXPECT_EQ(perFamily["direct_wgrad_dw_cols"], 0U) << dtype;
        for(const auto* family : {"none",
                                  "direct_wgrad_tiled",
                                  "direct_wgrad_dw",
                                  "direct_wgrad_dw_mfma",
                                  "direct_wgrad_gather",
                                  "direct_wgrad_grouped_mfma",
                                  "direct_wgrad_fold",
                                  "direct_wgrad_reduce"})
        {
            EXPECT_GT(perFamily[family], 0U) << dtype << " " << family;
        }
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
            const auto plan
                = entry.isHelper() ? std::nullopt : wgrad::instancePlan(problem, *entry.instance);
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

// A batch whose dY or X passes the i32 kernel ABI while one image fits runs as balanced
// batch slices: each slice's compute steps over its windows of dY and X, adding into one
// accumulator, and the helper steps once at the end.
TEST(TestGfx950ConvWgradGeometry, ABatchPastTheI32AbiRunsAsBatchSlices)
{
    // 768 x 768 x 64 channels: 72 MiB per image, 28 images within the ABI.
    const wgrad::Problem whole{32, 768, 768, 64, 64, 3, 3, 1, 1, 1, 1, 1, 1, 1};
    EXPECT_FALSE(wgrad::deriveGeometry(whole));
    ASSERT_EQ(wgrad::batchSliceImages(whole), 16);
    // A batch that fits, or one image that does not, takes no slices.
    auto fits = whole;
    fits.n = 16;
    EXPECT_EQ(wgrad::batchSliceImages(fits), std::nullopt);
    auto one = whole;
    one.n = 1;
    EXPECT_EQ(wgrad::batchSliceImages(one), std::nullopt);
    const int64_t image = int64_t{768} * 768 * 64 * 2;
    size_t sliced = 0;
    size_t packedAtomic = 0;
    for(const auto& entry : catalog::catalog("fp16"))
    {
        if(entry.isHelper())
        {
            continue;
        }
        // A batch slice's plan: the whole fitting batch's, its two-stage degree held to the
        // numerics floor.
        const auto slicePlan = wgrad::instancePlan(fits, *entry.instance, /*batchSlice=*/true);
        const auto plan = wgrad::batchSplitPlan(whole, *entry.instance);
        // A single-stage split-K instance (packed 16-bit atomics into dW) is never sliced.
        if(entry.instance->implicit && wgrad::usesPacked16BitAtomic(*entry.instance->implicit))
        {
            EXPECT_FALSE(plan) << entry.text("instance_id");
            ++packedAtomic;
            continue;
        }
        if(!plan)
        {
            continue;
        }
        ASSERT_TRUE(slicePlan) << entry.text("instance_id");
        ++sliced;
        EXPECT_EQ(plan->launched.n, 32);
        EXPECT_EQ(plan->workspaces.size(), slicePlan->workspaces.size());
        // The slice's compute steps twice, then its helper steps once.
        size_t compute = 0;
        while(compute < slicePlan->steps.size()
              && slicePlan->steps[compute].kernel == wgrad::PlanKernel::SELF)
        {
            ++compute;
        }
        ASSERT_EQ(plan->steps.size(), slicePlan->steps.size() + compute);
        for(size_t i = 0; i < 2 * compute; ++i)
        {
            const auto& window = plan->steps[i].window;
            ASSERT_TRUE(window) << i;
            const int64_t first = i < compute ? 0 : 16;
            EXPECT_EQ((*window)[0], first * image) << i;
            EXPECT_EQ((*window)[1], 16 * image) << i;
            EXPECT_EQ((*window)[2], first * image) << i;
            EXPECT_EQ((*window)[3], 16 * image) << i;
        }
        for(size_t i = 2 * compute; i < plan->steps.size(); ++i)
        {
            EXPECT_FALSE(plan->steps[i].window) << i;
            // A helper launches once, unwindowed: it binds neither dY nor X.
            for(const auto buffer : plan->steps[i].buffers)
            {
                EXPECT_NE(buffer, wgrad::Buffer::DY) << i;
                EXPECT_NE(buffer, wgrad::Buffer::X) << i;
            }
        }
        // Only plans that add into one zeroed workspace are sliced, and the sliced plan
        // keeps the slice plan's members: its split-K degree, its zero fills and its
        // ws-store slabs (none: a ws-store instance is not sliced).
        EXPECT_TRUE(plan->zeroWs && !plan->zeroDw);
        EXPECT_EQ(plan->splitK, slicePlan->splitK) << entry.text("instance_id");
        EXPECT_EQ(plan->wsStoreSlabs, 0) << entry.text("instance_id");
        EXPECT_EQ(plan->zeroWs, slicePlan->zeroWs) << entry.text("instance_id");
        EXPECT_EQ(plan->workspaceBytes(), slicePlan->workspaceBytes());
        if(entry.instance->implicit && entry.instance->implicit->twoStage)
        {
            EXPECT_GT(plan->splitK, 1) << entry.text("instance_id");
        }
    }
    EXPECT_GT(sliced, 0U) << "no catalog instance runs as batch slices";
    // The catalog ships no single-stage split-K instance; one a descriptor states is still
    // never sliced, though it serves a slice-sized batch whole.
    EXPECT_EQ(packedAtomic, 0U) << "a single-stage split-K instance is back in the catalog";
    for(const auto& single : catalog::singleStageSplitKEntries("fp16"))
    {
        ASSERT_TRUE(single.instance) << single.text("instance_id");
        if(!wgrad::instancePlan(fits, *single.instance))
        {
            continue;
        }
        ++packedAtomic;
        EXPECT_FALSE(wgrad::batchSplitPlan(whole, *single.instance)) << single.text("instance_id");
    }
    EXPECT_GT(packedAtomic, 0U) << "no single-stage split-K instance serves a slice";
}

// batchSliceImages sizes its slices from one image's tensorBytes: every problem past the
// i32 ABI whose one image fits is sliced, and every slice size it returns derives. A slicer
// whose per-image size drifts from deriveGeometry's refuses some of them and fails here.
TEST(TestGfx950ConvWgradGeometry, EverySliceSizeDerives)
{
    size_t sliced = 0;
    for(const int64_t n : {2, 3, 7, 32, 257})
    {
        for(const int64_t hw : {64, 255, 768, 1024})
        {
            for(const int64_t c : {1, 3, 64, 100, 512})
            {
                for(const int64_t k : {1, 64, 1000})
                {
                    for(const int64_t stride : {1, 2})
                    {
                        const wgrad::Problem p{n, hw, hw, c, k, 3, 3, stride, stride, 1, 1};
                        auto one = p;
                        one.n = 1;
                        // Past the ABI as a whole while one image fits: sliced, always.
                        const bool sliceable
                            = !wgrad::deriveGeometry(p) && wgrad::deriveGeometry(one);
                        const auto images = wgrad::batchSliceImages(p);
                        EXPECT_EQ(images.has_value(), sliceable)
                            << n << " " << hw << " " << c << " " << k << " " << stride;
                        if(!images)
                        {
                            continue;
                        }
                        ++sliced;
                        ASSERT_GE(*images, 1);
                        ASSERT_LT(*images, n);
                        auto slice = p;
                        slice.n = *images;
                        EXPECT_TRUE(wgrad::deriveGeometry(slice))
                            << n << " " << hw << " " << c << " " << k << " " << stride;
                    }
                }
            }
        }
    }
    EXPECT_GT(sliced, 0U);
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
        const auto plan = wgrad::instancePlan(problem, *entry.instance);
        ASSERT_TRUE(plan);
        EXPECT_EQ(wgrad::serializePlan(*plan), full.serialized);
    }
}

// The launch signature is load-bearing by NAME (every problem argument is a by-value i32, so
// kind and size cannot tell p_Hi from p_Wi) and the plan digest folds only values: each ABI's
// argument names and kinds are compared with the adapter's gfx950_conv_wgrad_aot_step_signature,
// as the generator recorded them (STEP_SIGNATURES), so a reordered or renamed kernarg fails on
// the host instead of at a kpack load.
TEST(TestGfx950ConvWgradGeometry, StepArgumentsMatchTheAdaptersSignatures)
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

// planScore is the engine's fallback order, used only when the bound ranker does not load. It is
// a stated policy, not a measured one (see its comment): every direct plan ranks above every
// implicit-GEMM plan of the same problem, and implicit GEMM orders by how well its grid fills
// the device. Pinned on every golden problem that both kinds serve, so a change to the policy
// is a deliberate edit here.
TEST(TestGfx950ConvWgradGeometry, FallbackScoreRanksDirectAboveImplicit)
{
    size_t mixed = 0;
    for(const auto& row : vectors::servedMatrix())
    {
        const auto problem = catalog::toProblem(row.problem);
        double bestImplicit = -1.0;
        double worstDirect = 1e30;
        for(const auto& entry : catalog::catalog(row.dtype))
        {
            if(entry.isHelper())
            {
                continue;
            }
            const auto plan = wgrad::instancePlan(problem, *entry.instance);
            if(!plan)
            {
                continue;
            }
            const auto score = wgrad::planScore(*entry.instance, *plan);
            if(entry.instance->direct)
            {
                EXPECT_GE(score, 3.0) << entry.text("instance_id");
                EXPECT_LE(score, 3.49) << entry.text("instance_id");
                worstDirect = std::min(worstDirect, score);
            }
            else
            {
                EXPECT_GT(score, 0.0) << entry.text("instance_id");
                EXPECT_LE(score, 1.0) << entry.text("instance_id");
                bestImplicit = std::max(bestImplicit, score);
            }
        }
        if(bestImplicit >= 0.0 && worstDirect < 1e30)
        {
            ++mixed;
            EXPECT_LT(bestImplicit, worstDirect) << describe(problem);
        }
    }
    EXPECT_GT(mixed, 0U) << "no golden problem is served by both kinds";
}

// The 16-bit atomic opt-out is the atomic_16bit_split_k knob: pinning it to 0 drops exactly
// the single-stage split_k > 1 instances (usesPacked16BitAtomic) and keeps the two-stage
// ones, so every instance must state the field as the predicate decides it. The catalog
// ships no single-stage split-K instance (none is marked, and two-stage ones serve golden
// problems); a hand-built one is marked and still serves one.
TEST(TestGfx950ConvWgradGeometry, The16BitAtomicKnobMarksOnlySingleStageSplitK)
{
    size_t atomic = 0;
    size_t handBuiltAtomic = 0;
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
                EXPECT_EQ(entry.integer("atomic_16bit_split_k"), 0) << entry.text("instance_id");
                continue;
            }
            const auto& instance = *entry.instance->implicit;
            const bool packedAtomic = instance.splitK > 1 && !instance.twoStage;
            EXPECT_EQ(wgrad::usesPacked16BitAtomic(instance), packedAtomic);
            EXPECT_EQ(entry.integer("atomic_16bit_split_k"), packedAtomic ? 1 : 0)
                << entry.text("instance_id");
            if(wgrad::implicitAdmits(problem, *geometry, instance))
            {
                atomic += packedAtomic ? 1 : 0;
                twoStageKept += instance.twoStage ? 1 : 0;
            }
        }
        for(const auto& single : catalog::singleStageSplitKEntries(row.dtype))
        {
            ASSERT_TRUE(single.instance && single.instance->implicit);
            const auto& instance = *single.instance->implicit;
            EXPECT_TRUE(wgrad::usesPacked16BitAtomic(instance)) << single.text("instance_id");
            EXPECT_EQ(single.integer("atomic_16bit_split_k"), 1);
            handBuiltAtomic += wgrad::implicitAdmits(problem, *geometry, instance) ? 1 : 0;
        }
    }
    EXPECT_EQ(atomic, 0U) << "a shipped single-stage split-K instance served a golden problem";
    EXPECT_GT(handBuiltAtomic, 0U) << "no single-stage split-K instance admits a golden problem";
    EXPECT_GT(twoStageKept, 0U) << "no two-stage instance served a golden problem";
}

// A KDP that misstates atomic_16bit_split_k would let a packed-atomic instance past a knob pin
// of 0 (or drop a two-stage one), so parseAotInstance refuses any disagreement.
TEST(TestGfx950ConvWgradGeometry, MisstatedAtomic16BitKnobIsRefused)
{
    for(const bool atomicInstance : {true, false})
    {
        // The catalog ships no packed-atomic instance: that side is a hand-built one.
        const auto& implicit = atomicInstance
                                   ? catalog::singleStageSplitKEntry("fp16")
                                   : catalog::firstEntry("fp16", [&](const catalog::Entry& e) {
                                         return e.integer("kernel_family") == 0
                                                && e.integer("atomic_16bit_split_k") == 0;
                                     });
        ASSERT_TRUE(wgrad::parseAotInstance(catalog::FieldsMetadata{implicit.fields}));
        auto fields = implicit.fields;
        fields["atomic_16bit_split_k"] = int64_t{atomicInstance ? 0 : 1};
        EXPECT_FALSE(wgrad::parseAotInstance(catalog::FieldsMetadata{fields})) << atomicInstance;
        fields["atomic_16bit_split_k"] = int64_t{2};
        EXPECT_FALSE(wgrad::parseAotInstance(catalog::FieldsMetadata{fields})) << atomicInstance;
        fields.erase("atomic_16bit_split_k");
        EXPECT_FALSE(wgrad::parseAotInstance(catalog::FieldsMetadata{fields})) << atomicInstance;
    }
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

// Every plan (implicit, direct, fold, reduce, cast) goes through gridFits: y and z are held to
// 65535 and the block to 1024 threads, as the adapter's grid_reason holds them.
TEST(TestGfx950ConvWgradGeometry, GridYOrZOrBlockPastTheHardwareCapIsRefused)
{
    constexpr int64_t I32_MAX = std::numeric_limits<int32_t>::max();
    EXPECT_TRUE(wgrad::gridFits({1, 65535, 65535}, 1024, I32_MAX));
    EXPECT_FALSE(wgrad::gridFits({1, 65536, 1}, 64, I32_MAX));
    EXPECT_FALSE(wgrad::gridFits({1, 1, 65536}, 64, I32_MAX));
    EXPECT_FALSE(wgrad::gridFits({1, 1, 1}, 1025, I32_MAX));
    EXPECT_FALSE(wgrad::gridFits({0, 1, 1}, 64, I32_MAX));
}

// The C++ mirror of conv_split_k.WGRAD_ATOMIC_16BIT_MAX_SPLIT_K, pinned by value on both
// sides (test_the_wgrad_16bit_atomic_cap_is_lowered_on_gfx950_only).
static_assert(wgrad::WGRAD_ATOMIC_16BIT_MAX_SPLIT_K == 64);

TEST(TestGfx950ConvWgradGeometry, UnknownOrIncompleteMetadataIsRefused)
{
    const auto& implicit = catalog::firstEntry(
        "fp16", [](const catalog::Entry& e) { return e.integer("kernel_family") == 0; });
    const auto& tiled = catalog::firstEntry("fp16", [](const catalog::Entry& e) {
        return e.text("direct_variant") == "direct_wgrad_tiled";
    });
    // Each branch requires the fields it reads; a direct instance also
    // requires every implicit-GEMM placeholder (CorruptedFieldsAreRefused
    // covers those). This test names the fields each branch reads for its
    // own launch, not every KMD field.
    const std::vector<std::string> implicitRequired{
        "dtype",         "layout",        "wave_size", "kernel_family", "direct_variant",
        "tile_m",        "tile_n",        "tile_k",    "warp_m",        "warp_n",
        "group_merge",   "ws_replicas",   "split_k",   "two_stage",     "vector_size_a",
        "vector_size_b", "vector_size_c", "grouped",   "epilogue",      "atomic_16bit_split_k"};
    const std::vector<std::string> tiledRequired{
        "dtype",     "layout",   "wave_size",  "kernel_family", "direct_variant", "filter_h",
        "filter_w",  "stride_h", "stride_w",   "pad_h",         "pad_w",          "cpg",
        "kpg",       "prefetch", "row_unroll", "rows_per_seg",  "target_blocks",  "unfold_n",
        "wave_c16",  "wave_k16", "waves_c",    "waves_k",       "pingpong",       "pp_tight",
        "q_groups",  "row_tail", "gpack",      "one_split",     "dw16",           "dilation_h",
        "dilation_w"};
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

// A hand-edited or regenerated KDP the adapter would refuse is refused here too: integers past
// signed 32 bits, flags outside 0/1, async_dma (not modelled by this engine's plan), a direct
// instance off its implicit-GEMM placeholders, and a helper family naming a non-helper variant
// or a nonzero capability field (supports_gfx950_conv_wgrad_aot / _direct_error).
TEST(TestGfx950ConvWgradGeometry, CorruptedFieldsAreRefused)
{
    constexpr int64_t PAST_I32 = int64_t{std::numeric_limits<int32_t>::max()} + 1;
    using Mutations = std::vector<std::pair<std::string, catalog::FieldValue>>;
    const auto& implicit = catalog::firstEntry(
        "fp16", [](const catalog::Entry& e) { return e.integer("kernel_family") == 0; });
    const auto& tiled = catalog::firstEntry("fp16", [](const catalog::Entry& e) {
        return e.text("direct_variant") == "direct_wgrad_tiled";
    });
    const auto& fold = catalog::firstEntry("fp16", [](const catalog::Entry& e) {
        return e.text("direct_variant") == "direct_wgrad_fold";
    });
    const auto& reduce = catalog::firstEntry("fp16", [](const catalog::Entry& e) {
        return e.text("direct_variant") == "direct_wgrad_reduce";
    });
    const Mutations implicitMutations{{"tile_m", PAST_I32},
                                      {"warp_n", PAST_I32},
                                      {"group_merge", PAST_I32},
                                      // wgrad_group_merge_available: 1 or 2..64, powers of two.
                                      {"group_merge", int64_t{3}},
                                      {"group_merge", int64_t{128}},
                                      {"vector_size_a", PAST_I32},
                                      // lds_k_pad is in [0, INT32_MAX].
                                      {"lds_k_pad", PAST_I32},
                                      {"lds_k_pad", int64_t{-1}},
                                      // A block holds at most 1024 threads: two warp counts
                                      // near INT32_MAX would overflow the plan's product.
                                      {"warp_m", int64_t{std::numeric_limits<int32_t>::max()}},
                                      {"warp_tile_m", int64_t{0}},
                                      {"warp_tile_k", PAST_I32},
                                      {"lds_k_outer", int64_t{2}},
                                      {"prefetch_addr", int64_t{2}},
                                      {"prefetch_global_regs", int64_t{-1}},
                                      {"unroll_k", int64_t{2}},
                                      {"async_dma", int64_t{1}},
                                      // _FAMILY_DEFAULTS: no direct capability or knob.
                                      {"filter_h", int64_t{3}},
                                      {"cpg", int64_t{8}},
                                      {"dw16", int64_t{1}},
                                      {"lanes_c", int64_t{4}},
                                      {"swz", int64_t{1}},
                                      {"taps", int64_t{9}},
                                      {"reduce_ws_replicas", int64_t{8}}};
    const Mutations directMutations{{"tile_m", int64_t{64}},
                                    {"warp_tile_k", int64_t{32}},
                                    {"group_merge", int64_t{2}},
                                    {"split_k", int64_t{2}},
                                    {"two_stage", int64_t{1}},
                                    {"async_dma", int64_t{1}},
                                    {"lds_k_pad", int64_t{1}},
                                    {"grouped", int64_t{1}},
                                    {"pipeline", std::string("mem")},
                                    {"epilogue", std::string("cshuffle")},
                                    {"lds_layout", std::string("swizzled")},
                                    {"prefetch", PAST_I32},
                                    {"waves_k", int64_t{std::numeric_limits<int32_t>::max()}},
                                    {"q_groups", int64_t{std::numeric_limits<int32_t>::max()}},
                                    {"target_blocks", PAST_I32},
                                    {"filter_h", PAST_I32},
                                    // Knobs direct_wgrad_tiled does not read (_direct_error).
                                    {"lanes_c", int64_t{4}},
                                    {"swz", int64_t{1}},
                                    {"q_tiles", int64_t{2}},
                                    {"taps", int64_t{9}},
                                    {"reduce_ws_replicas", int64_t{8}}};
    const Mutations helperMutations{{"direct_variant", std::string("none")},
                                    {"direct_variant", std::string("direct_wgrad_tiled")},
                                    {"filter_h", int64_t{3}},
                                    {"stride_w", int64_t{1}},
                                    {"cpg", int64_t{8}},
                                    {"tile_m", int64_t{64}},
                                    {"prefetch", int64_t{1}},
                                    {"dw16", int64_t{1}}};
    // Each helper reads its own size knob only.
    auto foldMutations = helperMutations;
    foldMutations.emplace_back("reduce_ws_replicas", int64_t{8});
    auto reduceMutations = helperMutations;
    reduceMutations.emplace_back("taps", int64_t{9});
    for(const auto& [entry, mutations] : {std::pair{&implicit, implicitMutations},
                                          std::pair{&tiled, directMutations},
                                          std::pair{&fold, foldMutations},
                                          std::pair{&reduce, reduceMutations}})
    {
        ASSERT_TRUE(wgrad::parseAotInstance(catalog::FieldsMetadata{entry->fields}))
            << entry->text("direct_variant");
        for(const auto& [field, value] : mutations)
        {
            auto fields = entry->fields;
            fields[field] = value;
            EXPECT_FALSE(wgrad::parseAotInstance(catalog::FieldsMetadata{fields}))
                << entry->text("direct_variant") << " " << field;
        }
    }
}

// supports_gfx950_conv_wgrad_aot: a single-stage split-K instance must state vector_size_c
// (the native plan has no default store width), so one that leaves it 0 is refused at parse
// time instead of staying in the candidate list and refusing every problem.
TEST(TestGfx950ConvWgradGeometry, SingleStageSplitKWithoutVectorSizeCIsRefused)
{
    // The catalog ships no single-stage split-K instance: a hand-built one.
    const auto& single = catalog::singleStageSplitKEntry("fp16");
    ASSERT_TRUE(wgrad::parseAotInstance(catalog::FieldsMetadata{single.fields}));
    auto fields = single.fields;
    fields["vector_size_c"] = int64_t{0};
    EXPECT_FALSE(wgrad::parseAotInstance(catalog::FieldsMetadata{fields}));
    // The same field is legal where the reduce helper (and a two-stage instance) leaves it.
    const auto& twoStage = catalog::firstEntry("fp16", [](const catalog::Entry& e) {
        return e.integer("kernel_family") == 0 && e.integer("two_stage") == 1;
    });
    fields = twoStage.fields;
    fields["vector_size_c"] = int64_t{0};
    EXPECT_TRUE(wgrad::parseAotInstance(catalog::FieldsMetadata{fields}));
}

// A direct_wgrad_dw block of lanes_c * lanes_w threads past 1024 is refused when parsed.
TEST(TestGfx950ConvWgradGeometry, DwLaneCountsPastTheBlockSizeAreRefused)
{
    const auto& dw = catalog::firstEntry("fp16", [](const catalog::Entry& e) {
        return e.text("direct_variant") == "direct_wgrad_dw";
    });
    ASSERT_TRUE(wgrad::parseAotInstance(catalog::FieldsMetadata{dw.fields}));
    for(const auto* field : {"lanes_c", "lanes_w"})
    {
        auto fields = dw.fields;
        fields[field] = int64_t{std::numeric_limits<int32_t>::max()};
        EXPECT_FALSE(wgrad::parseAotInstance(catalog::FieldsMetadata{fields})) << field;
    }
}

// wgrad_group_merge_available: a merged tile cannot use the packed-atomic split-K epilogue, so
// a single-stage instance that splits refuses group_merge > 1, while a two-stage one (whose
// scratch atomic masks the off-diagonal group pairs) takes it.
TEST(TestGfx950ConvWgradGeometry, MergedSingleStageSplitKIsRefused)
{
    // The catalog ships no single-stage split-K instance: a hand-built one.
    const auto& single = catalog::singleStageSplitKEntry("fp16");
    const auto& twoStage = catalog::firstEntry("fp16", [](const catalog::Entry& e) {
        return e.integer("kernel_family") == 0 && e.integer("two_stage") == 1;
    });
    ASSERT_TRUE(wgrad::parseAotInstance(catalog::FieldsMetadata{single.fields}));
    ASSERT_TRUE(wgrad::parseAotInstance(catalog::FieldsMetadata{twoStage.fields}));
    for(const int64_t merge : {2, 4, 64})
    {
        auto fields = single.fields;
        fields["group_merge"] = merge;
        EXPECT_FALSE(wgrad::parseAotInstance(catalog::FieldsMetadata{fields})) << merge;
        fields = twoStage.fields;
        fields["group_merge"] = merge;
        EXPECT_TRUE(wgrad::parseAotInstance(catalog::FieldsMetadata{fields})) << merge;
    }
}

// DIRECT_KNOB_FIELDS is _KNOB_DEFAULTS: every KMD field the generator defaults that is neither
// a family selector, a capability field nor the matcher-only atomic knob.
TEST(TestGfx950ConvWgradGeometry, KnobFieldsAreTheKmdDefaultedKnobs)
{
    const auto defaults
        = catalog::parseFields(std::string_view(vectors::DEFAULT_FIELDS), vectors::STRING_FIELDS);
    std::set<std::string> expected;
    for(const auto& [name, value] : defaults)
    {
        const bool capability = std::find(wgrad::DIRECT_CAPABILITY_FIELDS.begin(),
                                          wgrad::DIRECT_CAPABILITY_FIELDS.end(),
                                          name)
                                != wgrad::DIRECT_CAPABILITY_FIELDS.end();
        if(!capability && name != "kernel_family" && name != "direct_variant"
           && name != "atomic_16bit_split_k")
        {
            expected.insert(name);
        }
    }
    const std::set<std::string> knobs(wgrad::DIRECT_KNOB_FIELDS.begin(),
                                      wgrad::DIRECT_KNOB_FIELDS.end());
    EXPECT_EQ(knobs, expected);
    EXPECT_EQ(knobs.size(), wgrad::DIRECT_KNOB_FIELDS.size());
}

// supports_gfx950_conv_wgrad_aot: the packed 16-bit atomic is emitted by the cshuffle epilogue
// only, so a single-stage split-K instance naming another epilogue is refused (rocKE would
// resolve it to degree 1); a two-stage one keeps its own epilogue.
TEST(TestGfx950ConvWgradGeometry, SingleStageSplitKNeedsTheCshuffleEpilogue)
{
    // The catalog ships no single-stage split-K instance: a hand-built one.
    const auto& single = catalog::singleStageSplitKEntry("fp16");
    const auto& twoStage = catalog::firstEntry("fp16", [](const catalog::Entry& e) {
        return e.integer("kernel_family") == 0 && e.integer("two_stage") == 1;
    });
    ASSERT_EQ(single.text("epilogue"), "cshuffle");
    ASSERT_TRUE(wgrad::parseAotInstance(catalog::FieldsMetadata{single.fields}));
    for(const auto* epilogue : {"default", "direct"})
    {
        auto fields = single.fields;
        fields["epilogue"] = std::string(epilogue);
        EXPECT_FALSE(wgrad::parseAotInstance(catalog::FieldsMetadata{fields})) << epilogue;
    }
    auto fields = single.fields;
    fields.erase("epilogue");
    EXPECT_FALSE(wgrad::parseAotInstance(catalog::FieldsMetadata{fields}));
    ASSERT_NE(twoStage.text("epilogue"), "cshuffle");
    EXPECT_TRUE(wgrad::parseAotInstance(catalog::FieldsMetadata{twoStage.fields}));
}

// _direct_error refuses a direct instance whose dilation is not 1; parseAotInstance reads the
// KDP's dilation_h/dilation_w and refuses the same, for every direct family the catalog ships,
// rather than serving the kernel as if it were undilated.
TEST(TestGfx950ConvWgradGeometry, DirectInstanceWithDilationOtherThanOneIsRefused)
{
    std::map<std::string, const catalog::Entry*> firstOfVariant;
    for(const auto& entry : catalog::catalog("fp16"))
    {
        if(entry.integer("kernel_family") == 1)
        {
            firstOfVariant.emplace(entry.text("direct_variant"), &entry);
        }
    }
    ASSERT_FALSE(firstOfVariant.empty());
    for(const auto& [variant, entry] : firstOfVariant)
    {
        ASSERT_TRUE(wgrad::parseAotInstance(catalog::FieldsMetadata{entry->fields})) << variant;
        for(const auto* field : {"dilation_h", "dilation_w"})
        {
            for(const int64_t dilation : {int64_t{0}, int64_t{2}, int64_t{3}})
            {
                auto fields = entry->fields;
                fields[field] = dilation;
                EXPECT_FALSE(wgrad::parseAotInstance(catalog::FieldsMetadata{fields}))
                    << variant << " " << field << "=" << dilation;
            }
            auto fields = entry->fields;
            fields.erase(field);
            EXPECT_FALSE(wgrad::parseAotInstance(catalog::FieldsMetadata{fields}))
                << variant << " without " << field;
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
TEST(TestGfx950ConvWgradGeometry, WideDwTiledInstancesCastAWorkspaceIntoDw)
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
        const auto plan = wgrad::instancePlan(problem, *tiled.instance);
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
        if(const auto plan = wgrad::instancePlan(problem, *dw16.instance))
        {
            EXPECT_EQ(plan->steps.size(), 1U) << describe(problem);
            EXPECT_EQ(wgrad::helperExtras(problem, *dw16.instance).second, 0);
        }
    }
}

// supports_gfx950_conv_wgrad_aot accepts split_k 1 or > 1 for a single-stage instance (its
// binary bakes a plain store or the packed-atomic epilogue, so auto, -1, would run the atomic at
// degree 1 into an unzeroed dW) and -1 (auto) or > 1 for a two-stage one; the parser refuses
// the rest, so the two engines' gates agree on a malformed KDP.
TEST(TestGfx950ConvWgradGeometry, ImplicitSplitKOutsideItsStageRangeIsRefused)
{
    const auto& implicit = catalog::firstEntry("fp16", [](const catalog::Entry& e) {
        return e.integer("kernel_family") == 0 && e.integer("two_stage") == 0;
    });
    for(const int64_t splitK : {int64_t{1}, int64_t{2}})
    {
        auto fields = implicit.fields;
        fields["split_k"] = splitK;
        // The opt-out's knob follows split_k (a single-stage split > 1 is the packed atomic).
        fields["atomic_16bit_split_k"] = int64_t{splitK > 1 ? 1 : 0};
        EXPECT_TRUE(wgrad::parseAotInstance(catalog::FieldsMetadata{fields})) << splitK;
    }
    for(const int64_t splitK : {int64_t{-1}, int64_t{0}, int64_t{-2}, int64_t{-64}})
    {
        auto fields = implicit.fields;
        fields["split_k"] = splitK;
        fields["atomic_16bit_split_k"] = int64_t{0};
        EXPECT_FALSE(wgrad::parseAotInstance(catalog::FieldsMetadata{fields})) << splitK;
    }
    const auto& twoStage = catalog::firstEntry("fp16", [](const catalog::Entry& e) {
        return e.integer("kernel_family") == 0 && e.integer("two_stage") == 1;
    });
    for(const int64_t splitK : {int64_t{-1}, int64_t{2}})
    {
        auto fields = twoStage.fields;
        fields["split_k"] = splitK;
        EXPECT_TRUE(wgrad::parseAotInstance(catalog::FieldsMetadata{fields})) << splitK;
    }
    for(const int64_t splitK : {int64_t{1}, int64_t{0}, int64_t{-2}})
    {
        auto fields = twoStage.fields;
        fields["split_k"] = splitK;
        EXPECT_FALSE(wgrad::parseAotInstance(catalog::FieldsMetadata{fields})) << splitK;
    }
    // The resolver mirrors resolve_wgrad_identity_split_k: a single-stage auto instance has no
    // degree (Python raises), one with split_k 1 runs at 1.
    const wgrad::Problem problem{2, 14, 14, 64, 64, 3, 3, 1, 1, 1, 1, 1, 1, 1};
    const auto geometry = wgrad::deriveGeometry(problem);
    ASSERT_TRUE(geometry);
    auto single = *implicit.instance->implicit;
    single.splitK = -1;
    EXPECT_EQ(wgrad::resolveWgradSplitK(problem, *geometry, single), std::nullopt);
    single.splitK = 1;
    EXPECT_EQ(wgrad::resolveWgradSplitK(problem, *geometry, single), std::optional<int64_t>(1));
}

// On a batch slice of up to 2^21 rows a two-stage Stage 1 slice sums at most
// TWO_STAGE_NUMERICS_CHAIN of them: the floor is the fewest such slices, capped at
// TWO_STAGE_NUMERICS_MAX_SPLIT_K (longer reductions run longer slices), and the slice's degree
// is the cost model's raised to it. A whole batch within the ABI and a ws-store
// instance (at most its slabs) keep the cost model's degree, and a floor past the z budget
// refuses the instance.
TEST(TestGfx950ConvWgradGeometry, ABatchSliceHoldsEachTwoStageSliceToTheMeasuredChain)
{
    EXPECT_EQ(wgrad::TWO_STAGE_NUMERICS_CHAIN, 2048);
    EXPECT_EQ(wgrad::TWO_STAGE_NUMERICS_MAX_SPLIT_K, 1024);
    EXPECT_EQ(wgrad::twoStageNumericsFloor(0), 1);
    EXPECT_EQ(wgrad::twoStageNumericsFloor(2048), 1);
    EXPECT_EQ(wgrad::twoStageNumericsFloor(2049), 2);
    EXPECT_EQ(wgrad::twoStageNumericsFloor(4097), 3);
    EXPECT_EQ(wgrad::twoStageNumericsFloor(int64_t{2048} * 1024), 1024);
    EXPECT_EQ(wgrad::twoStageNumericsFloor(int64_t{2048} * 1024 + 1), 1024);

    size_t raised = 0;
    // 4 x 768 x 768 rows: a slice of a batch past the i32 ABI, whose floor is the cap.
    const wgrad::Problem slice{4, 768, 768, 256, 256, 3, 3, 1, 1, 1, 1, 1, 1, 1};
    const auto g = wgrad::deriveGeometry(slice);
    ASSERT_TRUE(g);
    for(const auto& entry : catalog::catalog("bf16"))
    {
        if(!entry.instance || !entry.instance->implicit || !entry.instance->implicit->twoStage
           || entry.instance->implicit->wsStore)
        {
            continue;
        }
        const auto& instance = *entry.instance->implicit;
        const auto whole = wgrad::resolveWgradSplitK(slice, *g, instance);
        const auto sliced = wgrad::resolveWgradSplitK(slice, *g, instance, true);
        if(!whole)
        {
            continue;
        }
        ASSERT_TRUE(sliced) << entry.text("instance_id");
        EXPECT_EQ(*sliced, std::max<int64_t>(*whole, 1024)) << entry.text("instance_id");
        auto wsStore = instance;
        wsStore.wsStore = true;
        EXPECT_EQ(wgrad::resolveWgradSplitK(slice, *g, wsStore, true),
                  wgrad::resolveWgradSplitK(slice, *g, wsStore))
            << entry.text("instance_id");
        raised += *sliced > *whole ? 1 : 0;
    }
    EXPECT_GT(raised, 0U) << "the floor raises no two-stage degree";

    // A z budget below the floor refuses the instance rather than clamp the floor: 128
    // groups leave 65535 / 128 = 511 slices, and 2048 * 511 + 1 rows need 512.
    const auto& entry = catalog::firstEntry("fp16", [](const catalog::Entry& e) {
        return e.instance && e.instance->implicit && e.instance->implicit->twoStage
               && !e.instance->implicit->wsStore && e.instance->implicit->groupMerge == 1;
    });
    const auto& instance = *entry.instance->implicit;
    ASSERT_EQ(wgrad::MAX_GRID_DIM / 128, 511);
    const wgrad::Problem past{1, 1, int64_t{2048} * 511 + 1, 128, 128, 1, 1, 1, 1, 0, 0, 1, 1, 128};
    const auto gPast = wgrad::deriveGeometry(past);
    ASSERT_TRUE(gPast);
    EXPECT_EQ(wgrad::resolveWgradSplitK(past, *gPast, instance, true), std::nullopt);
    const wgrad::Problem atBudget{1, 1, int64_t{2048} * 511, 128, 128, 1, 1, 1, 1, 0, 0, 1, 1, 128};
    const auto gAt = wgrad::deriveGeometry(atBudget);
    ASSERT_TRUE(gAt);
    EXPECT_EQ(wgrad::resolveWgradSplitK(atBudget, *gAt, instance, true),
              std::optional<int64_t>(511));
}

// _direct_error's capability rules, which parseAotInstance mirrors: a corrupted direct KDP is
// refused, not served under a contract its binary does not have.
TEST(TestGfx950ConvWgradGeometry, DirectCapabilityOutsideItsFamilyIsRefused)
{
    const auto entryOf = [](const std::string& variant) -> const catalog::Entry& {
        return catalog::firstEntry(
            "fp16", [&](const catalog::Entry& e) { return e.text("direct_variant") == variant; });
    };
    const auto refused = [](const catalog::Fields& fields, const std::string& what) {
        EXPECT_FALSE(wgrad::parseAotInstance(catalog::FieldsMetadata{fields})) << what;
    };
    const auto& tiled = entryOf("direct_wgrad_tiled");
    const auto& dw = entryOf("direct_wgrad_dw");
    const auto& gather = entryOf("direct_wgrad_gather");
    const auto& dwMfma = entryOf("direct_wgrad_dw_mfma");
    for(const auto* entry : {&tiled, &dw, &gather, &dwMfma})
    {
        ASSERT_TRUE(wgrad::parseAotInstance(catalog::FieldsMetadata{entry->fields}))
            << entry->text("direct_variant");
        auto fields = entry->fields;
        fields["stride_w"] = entry->integer("stride_h") + 1;
        refused(fields, entry->text("direct_variant") + " with stride_w != stride_h");
    }
    // Non-square filter and per-axis padding: only direct_wgrad_tiled takes them.
    for(const auto* entry : {&dw, &gather, &dwMfma})
    {
        auto fields = entry->fields;
        fields["filter_w"] = entry->integer("filter_h") + 2;
        fields["pad_w"] = entry->integer("pad_h") + 1;
        refused(fields, entry->text("direct_variant") + " non-square");
        fields = entry->fields;
        fields["pad_w"] = entry->integer("pad_h") + 1;
        refused(fields, entry->text("direct_variant") + " per-axis padding");
    }
    {
        auto fields = tiled.fields;
        fields["filter_w"] = tiled.integer("filter_h") + 2;
        fields["pad_w"] = tiled.integer("pad_h") + 1;
        EXPECT_TRUE(wgrad::parseAotInstance(catalog::FieldsMetadata{fields}))
            << "direct_wgrad_tiled takes a non-square filter with its own padding";
    }
    // cpg/kpg: tiled takes both at runtime (0), gather bakes cpg only, the rest bake both.
    for(const auto* field : {"cpg", "kpg"})
    {
        auto fields = tiled.fields;
        fields[field] = int64_t{8};
        refused(fields, std::string("tiled with ") + field);
        fields = dw.fields;
        fields[field] = int64_t{0};
        refused(fields, std::string("dw without ") + field);
    }
    {
        auto fields = gather.fields;
        fields["cpg"] = int64_t{0};
        refused(fields, "gather without cpg");
        fields = gather.fields;
        fields["kpg"] = int64_t{8};
        refused(fields, "gather with kpg");
    }
    // rows_per_seg 0 would divide by zero in dwGeometry/gatherGeometry; tiled keeps 0 legal.
    for(const auto* entry : {&dw, &gather})
    {
        auto fields = entry->fields;
        fields["rows_per_seg"] = int64_t{0};
        refused(fields, entry->text("direct_variant") + " rows_per_seg 0");
    }
    {
        auto fields = tiled.fields;
        fields["rows_per_seg"] = int64_t{0};
        EXPECT_TRUE(wgrad::parseAotInstance(catalog::FieldsMetadata{fields}))
            << "tiled rows_per_seg 0 is the whole strip";
    }
}

// kernel_identity._grid_fits caps each implicit-GEMM grid axis at 65535 before any split:
// gx = ceil(Y*X*cpg / tile_n). A wg_N past 65535 * tile_n is refused, one tile short of it is
// not.
TEST(TestGfx950ConvWgradGeometry, ImplicitGridPastTheHardwareCapIsRefused)
{
    const auto& entry = catalog::firstEntry("fp16", [](const catalog::Entry& e) {
        return e.integer("kernel_family") == 0 && e.integer("two_stage") == 0
               && e.integer("group_merge") == 1;
    });
    const auto& instance = *entry.instance->implicit;
    const auto vec = std::max<int64_t>(
        {int64_t{1}, instance.vectorSizeA, instance.vectorSizeB, instance.vectorSizeC, int64_t{2}});
    const auto admits = [&](int64_t c) {
        const wgrad::Problem problem{1, 1, 1, c, vec, 1, 1, 1, 1, 0, 0, 1, 1, 1};
        const auto geometry = wgrad::deriveGeometry(problem);
        return geometry && wgrad::implicitAdmits(problem, *geometry, instance);
    };
    const auto fits = wgrad::MAX_GRID_DIM * instance.tileN;
    EXPECT_TRUE(admits(fits - fits % vec)) << describe({1, 1, 1, fits, vec, 1, 1});
    EXPECT_FALSE(admits(fits + vec)) << "wg_N one vector past " << fits;
}

// The y axis of the same grid: gy = ceil(kpg * Gm / tile_m) within 65535. Its z axis,
// groups / Gm, cannot pass 65535 once deriveGeometry has held groups to it.
TEST(TestGfx950ConvWgradGeometry, ImplicitGridYPastTheHardwareCapIsRefused)
{
    const auto& entry = catalog::firstEntry("fp16", [](const catalog::Entry& e) {
        return e.integer("kernel_family") == 0 && e.integer("two_stage") == 0
               && e.integer("group_merge") == 1;
    });
    const auto& instance = *entry.instance->implicit;
    const auto vec = std::max<int64_t>(
        {int64_t{1}, instance.vectorSizeA, instance.vectorSizeB, instance.vectorSizeC, int64_t{2}});
    const auto admits = [&](int64_t k) {
        const wgrad::Problem problem{1, 1, 1, vec, k, 1, 1, 1, 1, 0, 0, 1, 1, 1};
        const auto geometry = wgrad::deriveGeometry(problem);
        return geometry && wgrad::implicitAdmits(problem, *geometry, instance);
    };
    const auto fits = wgrad::MAX_GRID_DIM * instance.tileM;
    EXPECT_TRUE(admits(fits - fits % vec)) << "kpg " << fits;
    EXPECT_FALSE(admits(fits + vec)) << "kpg one vector past " << fits;
    // groups past grid z never reaches admission.
    EXPECT_TRUE(wgrad::deriveGeometry({1, 1, 1, 65535, 65535, 1, 1, 1, 1, 0, 0, 1, 1, 65535}));
    EXPECT_FALSE(wgrad::deriveGeometry({1, 1, 1, 65536, 65536, 1, 1, 1, 1, 0, 0, 1, 1, 65536}));
}

// A padded extent one short of the effective filter, with stride 2, has no output on that
// axis (Python's flooring division gives 0 rows; truncating -1 / 2 + 1 would give 1 and
// admit it): deriveGeometry checks padded >= effective filter before it divides.
TEST(TestGfx950ConvWgradGeometry, PaddedExtentBelowTheFilterIsRefusedPerAxis)
{
    // {n, hi, wi, c, k, y, x, strideH, strideW, padH, padW, dilationH, dilationW, groups}
    EXPECT_FALSE(wgrad::deriveGeometry({1, 2, 8, 8, 8, 3, 3, 2, 1, 0, 1, 1, 1, 1}))
        << "height 2 < filter 3";
    EXPECT_FALSE(wgrad::deriveGeometry({1, 8, 2, 8, 8, 3, 3, 1, 2, 1, 0, 1, 1, 1}))
        << "width 2 < filter 3";
    // Dilation widens the effective filter: (2 - 1) * 2 + 1 = 3 over a height of 2.
    EXPECT_FALSE(wgrad::deriveGeometry({1, 2, 8, 8, 8, 2, 3, 2, 1, 0, 1, 2, 1, 1}));
    EXPECT_TRUE(wgrad::deriveGeometry({1, 3, 8, 8, 8, 3, 3, 2, 1, 0, 1, 1, 1, 1}));
    EXPECT_TRUE(wgrad::deriveGeometry({1, 8, 3, 8, 8, 3, 3, 1, 2, 1, 0, 1, 1, 1}));
}

// selectSplitKDegree's z cap: the split-K degree multiplies the grid's z extent (batch =
// groups / Gm), so a batch past 65535 has no degree at all (zCap < 1), and a batch of 65535
// can only run unsplit.
TEST(TestGfx950ConvWgradGeometry, SplitKDegreeIsCappedByTheGridZ)
{
    const wgrad::SplitKReduction atomic{};
    const auto degree = [&](int64_t batch) {
        return wgrad::selectSplitKDegree(64, 64, 1 << 20, batch, 2, 2, 64, 64, 32, 4, atomic, true);
    };
    ASSERT_TRUE(degree(1));
    EXPECT_GT(*degree(1), 1);
    ASSERT_TRUE(degree(wgrad::MAX_GRID_DIM));
    EXPECT_EQ(*degree(wgrad::MAX_GRID_DIM), 1);
    EXPECT_FALSE(degree(wgrad::MAX_GRID_DIM + 1));
}

// reduceStep's grid: (ceil(wg_N / 64), ceil(wg_M / 4), groups), y within 65535, so a wg_M
// (kpg) past 4 * 65535 = 262140 has no Stage 2 step.
TEST(TestGfx950ConvWgradGeometry, ReduceStepGridPastTheHardwareCapIsRefused)
{
    const wgrad::Problem problem{1, 1, 1, 8, 8, 1, 1, 1, 1, 0, 0, 1, 1, 1};
    const auto geometry = wgrad::deriveGeometry(problem);
    ASSERT_TRUE(geometry);
    const auto fits = wgrad::MAX_GRID_DIM * wgrad::REDUCE_TILE_M;
    EXPECT_TRUE(wgrad::reduceStep(problem, *geometry, fits, 64, 1024));
    EXPECT_FALSE(wgrad::reduceStep(problem, *geometry, fits + 1, 64, 1024));
    EXPECT_FALSE(wgrad::reduceStep(problem, *geometry, 4, 64, int64_t{1} << 31));
}

// deriveGeometry holds dY, X and dW (at fp32, the widest a family bakes) each to the i32
// kernel ABI as a whole tensor.
TEST(TestGfx950ConvWgradGeometry, TensorsPastTheI32AbiAreRefused)
{
    // N, Hi, Wi, C, K, Y, X, sH, sW, pH, pW, dH, dW, groups.
    const wgrad::Problem fits{1, 7, 7, 4096, 4096, 3, 3, 1, 1, 1, 1, 1, 1, 1};
    ASSERT_TRUE(wgrad::deriveGeometry(fits));
    // dW = 16384 * 3 * 3 * 16384 elements: 2.4e9 bytes at fp16, 9.7e9 at fp32.
    const wgrad::Problem wideDw{1, 7, 7, 16384, 16384, 3, 3, 1, 1, 1, 1, 1, 1, 1};
    EXPECT_FALSE(wgrad::deriveGeometry(wideDw));
    // dW at fp32 just past 2^31 - 1 bytes while it still fits at fp16:
    // 8192 * 3 * 3 * 7282 * 4 > 2^31 - 1 > 8192 * 3 * 3 * 7282 * 2.
    const wgrad::Problem dwOnlyAtFp32{1, 7, 7, 7282, 8192, 3, 3, 1, 1, 1, 1, 1, 1, 1};
    EXPECT_FALSE(wgrad::deriveGeometry(dwOnlyAtFp32));
    // X = 64 * 256 * 256 * 2048 * 2 bytes.
    const wgrad::Problem wideX{64, 256, 256, 2048, 64, 1, 1, 1, 1, 0, 0, 1, 1, 1};
    EXPECT_FALSE(wgrad::deriveGeometry(wideX));
    // dY = 64 * 256 * 256 * 2048 * 2 bytes.
    const wgrad::Problem wideDy{64, 256, 256, 64, 2048, 1, 1, 1, 1, 0, 0, 1, 1, 1};
    EXPECT_FALSE(wgrad::deriveGeometry(wideDy));
}

// conv_aot::outputExtent/deriveGeometry refuse every operand outside the i32 descriptor
// arithmetic the kernels index with, and a nonpositive dY, before anything is planned.
TEST(TestGfx950ConvWgradGeometry, ProblemOperandsOutsideTheirBoundsAreRefused)
{
    constexpr int64_t I32_MAX = std::numeric_limits<int32_t>::max();
    // One spatial axis: input, filter, stride, pad, dilation.
    EXPECT_EQ(conv_aot::outputExtent(7, 3, 1, 1, 1), std::optional<int64_t>(7));
    EXPECT_FALSE(conv_aot::outputExtent(7, 3, 1, I32_MAX + 1, 1)); // pad past i32
    EXPECT_FALSE(conv_aot::outputExtent(7, 3, 1, -1, 1));
    EXPECT_FALSE(conv_aot::outputExtent(7, 3, 0, 1, 1));
    EXPECT_FALSE(conv_aot::outputExtent(7, 3, -1, 1, 1));
    EXPECT_FALSE(conv_aot::outputExtent(7, 3, I32_MAX + 1, 1, 1));
    EXPECT_FALSE(conv_aot::outputExtent(7, 3, 1, 1, 0));
    EXPECT_FALSE(conv_aot::outputExtent(7, 3, 1, 1, I32_MAX + 1));
    // The padded input in i32 although pad alone is.
    EXPECT_FALSE(conv_aot::outputExtent(I32_MAX, 1, 1, 1, 1));
    // A dilated filter wider than the padded input: 1 * (8 - 1) + 1 = 8 > 7 is refused,
    // 7 still fits; the effective filter in i32 although filter and dilation each are.
    EXPECT_FALSE(conv_aot::outputExtent(7, 8, 1, 0, 1));
    EXPECT_EQ(conv_aot::outputExtent(7, 4, 1, 0, 2), std::optional<int64_t>(1));
    EXPECT_FALSE(conv_aot::outputExtent(7, 5, 1, 0, 2));
    EXPECT_FALSE(conv_aot::outputExtent(7, 3, 1, 0, I32_MAX));

    // N, Hi, Wi, C, K, Y, X, sH, sW, pH, pW, dH, dW, groups.
    const wgrad::Problem base{2, 14, 14, 32, 32, 3, 3, 1, 1, 1, 1, 1, 1, 1};
    ASSERT_TRUE(wgrad::deriveGeometry(base));
    // groups is a grid dimension: [1, 65535], and it must divide C and K.
    const wgrad::Problem maxGroups{1, 1, 1, 65535, 65535, 1, 1, 1, 1, 0, 0, 1, 1, 65535};
    EXPECT_TRUE(wgrad::deriveGeometry(maxGroups));
    const wgrad::Problem pastGroups{1, 1, 1, 65536, 65536, 1, 1, 1, 1, 0, 0, 1, 1, 65536};
    EXPECT_FALSE(wgrad::deriveGeometry(pastGroups));
    for(const int64_t groups : {int64_t{0}, int64_t{-1}, int64_t{3}})
    {
        auto p = base;
        p.groups = groups;
        EXPECT_FALSE(wgrad::deriveGeometry(p)) << groups;
    }
    const auto refused = [&](auto edit, const char* what) {
        auto p = base;
        edit(p);
        EXPECT_FALSE(wgrad::deriveGeometry(p)) << what;
    };
    refused([](wgrad::Problem& p) { p.padH = I32_MAX + 1; }, "padH past i32");
    refused([](wgrad::Problem& p) { p.padW = -1; }, "negative padW");
    refused([](wgrad::Problem& p) { p.strideW = 0; }, "zero strideW");
    refused([](wgrad::Problem& p) { p.strideH = I32_MAX + 1; }, "strideH past i32");
    refused([](wgrad::Problem& p) { p.dilationW = 0; }, "zero dilationW");
    refused([](wgrad::Problem& p) { p.dilationH = I32_MAX + 1; }, "dilationH past i32");
    refused([](wgrad::Problem& p) { p.y = 17; }, "filter wider than the padded input");
    refused(
        [](wgrad::Problem& p) {
            p.y = 5;
            p.dilationH = 4;
        },
        "dilated filter wider than the padded input");
    refused([](wgrad::Problem& p) { p.n = 0; }, "empty batch");

    // Every extent, stride and dilation of wgrad_abi_errors' positive-i32 loop: 1 admitted
    // (on a problem it keeps valid), 0, -1 and one past INT32_MAX refused. A stride or
    // dilation of INT32_MAX itself is admitted (with a 1x1 filter for the dilations); an
    // extent of INT32_MAX is refused by the tensor byte counts, not this check.
    using Field = int64_t wgrad::Problem::*;
    const std::vector<std::pair<const char*, Field>> fields{{"N", &wgrad::Problem::n},
                                                            {"Hi", &wgrad::Problem::hi},
                                                            {"Wi", &wgrad::Problem::wi},
                                                            {"C", &wgrad::Problem::c},
                                                            {"K", &wgrad::Problem::k},
                                                            {"Y", &wgrad::Problem::y},
                                                            {"X", &wgrad::Problem::x},
                                                            {"sH", &wgrad::Problem::strideH},
                                                            {"sW", &wgrad::Problem::strideW},
                                                            {"dH", &wgrad::Problem::dilationH},
                                                            {"dW", &wgrad::Problem::dilationW}};
    for(const auto& [name, field] : fields)
    {
        auto p = base;
        p.*field = 1;
        EXPECT_TRUE(wgrad::deriveGeometry(p)) << name << " = 1";
        for(const int64_t value : {int64_t{0}, int64_t{-1}, I32_MAX + 1})
        {
            p.*field = value;
            EXPECT_FALSE(wgrad::deriveGeometry(p)) << name << " = " << value;
        }
    }
    for(const auto field : {&wgrad::Problem::strideH,
                            &wgrad::Problem::strideW,
                            &wgrad::Problem::dilationH,
                            &wgrad::Problem::dilationW})
    {
        auto p = base;
        p.y = 1;
        p.x = 1;
        p.*field = I32_MAX;
        EXPECT_TRUE(wgrad::deriveGeometry(p));
    }
}

// The two-stage workspace is groups * replicas fp32 slabs of dW's GEMM extent, addressed
// through the i32 ws_bytes kernarg: a plan whose workspace leaves it is refused even though
// every tensor fits.
TEST(TestGfx950ConvWgradGeometry, TwoStageWorkspacePastTheI32KernargIsRefused)
{
    const auto& twoStage = catalog::firstEntry("fp16", [](const catalog::Entry& e) {
        return e.integer("kernel_family") == 0 && e.integer("two_stage") == 1
               && e.integer("group_merge") == 1;
    });
    ASSERT_TRUE(twoStage.instance && twoStage.instance->implicit);
    const auto& instance = *twoStage.instance->implicit;
    const auto replicas
        = instance.wsReplicas != 0 ? instance.wsReplicas : wgrad::DEFAULT_WS_REPLICAS;

    // N=1, 7x7, C=K=4096, 3x3: dW fits at fp32 (0.6e9 bytes), its replicated workspace
    // (replicas * 4096 * 36864 * 4 bytes) does not.
    const wgrad::Problem wide{1, 7, 7, 4096, 4096, 3, 3, 1, 1, 1, 1, 1, 1, 1};
    const auto wideGeometry = wgrad::deriveGeometry(wide);
    ASSERT_TRUE(wideGeometry);
    EXPECT_FALSE(wgrad::wgradWorkspaceBytes(1, replicas, 4096, int64_t{4096} * 9));
    EXPECT_FALSE(wgrad::implicitTwoStagePlan(
        wide, *wideGeometry, instance, {1, 1, 2}, instance.warpM * instance.warpN * 64, 2));
    EXPECT_FALSE(wgrad::instancePlan(wide, *twoStage.instance));

    // The same instance and degree on C=K=512 builds, its workspace exactly the formula's.
    const wgrad::Problem narrow{1, 7, 7, 512, 512, 3, 3, 1, 1, 1, 1, 1, 1, 1};
    const auto narrowGeometry = wgrad::deriveGeometry(narrow);
    ASSERT_TRUE(narrowGeometry);
    const auto plan = wgrad::implicitTwoStagePlan(
        narrow, *narrowGeometry, instance, {1, 1, 2}, instance.warpM * instance.warpN * 64, 2);
    ASSERT_TRUE(plan);
    ASSERT_EQ(plan->workspaces.size(), 1U);
    EXPECT_EQ(std::optional<int64_t>(plan->workspaces[0].bytes),
              wgrad::wgradWorkspaceBytes(1, replicas, 512, int64_t{512} * 9));
    EXPECT_EQ(plan->workspaces[0].bytes, replicas * 512 * 512 * 9 * 4);
}

// A single-stage split-K instance reduces through the packed <2 x dtype> atomic, which needs
// an even dW row whatever the store width; an unstated store width (vector_size_c == 0) is
// refused, failing closed, until Python's default_vector_sizes fallback is ported.
TEST(TestGfx950ConvWgradGeometry, PackedAtomicGateFailsClosed)
{
    wgrad::ImplicitInstance instance{};
    instance.tileM = 64;
    instance.tileN = 64;
    instance.tileK = 32;
    instance.warpM = 2;
    instance.warpN = 2;
    instance.splitK = 2;
    instance.twoStage = false;
    instance.vectorSizeC = 2;
    // cpg 8, 3x3: an even row of 72.
    const wgrad::Problem even{2, 14, 14, 8, 8, 3, 3, 1, 1, 1, 1, 1, 1, 1};
    // cpg 3, 3x3: an odd row of 27.
    const wgrad::Problem odd{2, 14, 14, 3, 8, 3, 3, 1, 1, 1, 1, 1, 1, 1};
    const auto evenGeometry = wgrad::deriveGeometry(even);
    const auto oddGeometry = wgrad::deriveGeometry(odd);
    ASSERT_TRUE(evenGeometry && oddGeometry);
    EXPECT_TRUE(wgrad::implicitAdmits(even, *evenGeometry, instance));
    instance.vectorSizeC = 0;
    EXPECT_FALSE(wgrad::implicitAdmits(even, *evenGeometry, instance));
    EXPECT_FALSE(wgrad::implicitAdmits(odd, *oddGeometry, instance));
    instance.vectorSizeC = 1;
    EXPECT_FALSE(wgrad::implicitAdmits(even, *evenGeometry, instance));
    // A two-stage or unsplit instance never meets the packed atomic.
    instance.vectorSizeC = 0;
    instance.twoStage = true;
    EXPECT_TRUE(wgrad::implicitAdmits(odd, *oddGeometry, instance));
    instance.twoStage = false;
    instance.splitK = 1;
    EXPECT_TRUE(wgrad::implicitAdmits(odd, *oddGeometry, instance));
}

// helperExtras (which keys the fold helper) and directPlan (which sizes the workspace and
// launches the fold) read one tap-count formula.
TEST(TestGfx950ConvWgradGeometry, FoldTapsIsTheOneFormulaBothPlanAndHelperRead)
{
    const wgrad::Problem problem{2, 14, 14, 32, 32, 3, 5, 1, 1, 1, 2, 1, 1, 4};
    const auto geometry = wgrad::deriveGeometry(problem);
    ASSERT_TRUE(geometry);
    for(const auto variant : {wgrad::DirectVariant::DIRECT_WGRAD_GATHER,
                              wgrad::DirectVariant::DIRECT_WGRAD_GROUPED_MFMA,
                              wgrad::DirectVariant::DIRECT_WGRAD_DW,
                              wgrad::DirectVariant::DIRECT_WGRAD_DW_COLS,
                              wgrad::DirectVariant::DIRECT_WGRAD_DW_MFMA})
    {
        wgrad::AotInstance instance;
        instance.family = wgrad::KernelFamily::DIRECT;
        instance.direct = wgrad::DirectInstance{};
        instance.direct->variant = variant;
        instance.direct->filterH = problem.y;
        instance.direct->filterW = problem.x;
        EXPECT_EQ(wgrad::helperExtras(problem, instance).first,
                  wgrad::foldTaps(*geometry, *instance.direct));
    }
}

// direct_wgrad (plain, non-tiled) is not yet implemented in this pack: no shipped instance
// exists to validate a port against, so an instance of it is refused on every problem. This
// is a temporary gap, not a hardware limit.
TEST(TestGfx950ConvWgradGeometry, PlainDirectWgradIsNotYetImplemented)
{
    wgrad::AotInstance instance;
    instance.family = wgrad::KernelFamily::DIRECT;
    instance.dtype = "fp16";
    instance.direct = wgrad::DirectInstance{};
    instance.direct->variant = wgrad::DirectVariant::DIRECT_WGRAD;
    instance.direct->filterH = 3;
    instance.direct->filterW = 3;
    instance.direct->strideH = 1;
    instance.direct->strideW = 1;
    instance.direct->padH = 1;
    instance.direct->padW = 1;
    for(const auto& row : vectors::servedMatrix())
    {
        const auto problem = catalog::toProblem(row.problem);
        EXPECT_FALSE(wgrad::instancePlan(problem, instance)) << describe(problem);
    }
    // ... and a KDP naming it is refused at parse, as _direct_error refuses it.
    auto fields = catalog::firstEntry("fp16", [](const catalog::Entry& e) {
                      return e.text("direct_variant") == "direct_wgrad_tiled";
                  }).fields;
    fields["direct_variant"] = std::string("direct_wgrad");
    for(const auto* knob : {"ho_per_block", "mfma_k", "waves_c", "waves_k", "waves_q"})
    {
        fields[knob] = int64_t{1};
    }
    EXPECT_FALSE(wgrad::parseAotInstance(catalog::FieldsMetadata{fields}));
}

// launch()'s buffer checks, host-side: dY, X and dW non-null, 16-byte aligned and pairwise
// disjoint, and a non-null aligned workspace whenever the plan lays one out.
TEST(TestGfx950ConvWgradGeometry, LaunchBuffersAreCheckedBeforeAnyLaunch)
{
    constexpr uintptr_t BASE = 0x100000;
    const std::array<int64_t, 3> bytes{4096, 4096, 1024};
    const std::array<uintptr_t, 3> good{BASE, BASE + 4096, BASE + 8192};
    EXPECT_EQ(wgrad::launchBuffersError(good, bytes, false, 0, 0), std::nullopt);
    EXPECT_EQ(wgrad::launchBuffersError(good, bytes, true, BASE + 16384, 2048), std::nullopt);
    for(size_t i = 0; i < good.size(); ++i)
    {
        auto nullOne = good;
        nullOne[i] = 0;
        EXPECT_TRUE(wgrad::launchBuffersError(nullOne, bytes, false, 0, 0)) << "null " << i;
        auto misaligned = good;
        misaligned[i] += 8;
        EXPECT_TRUE(wgrad::launchBuffersError(misaligned, bytes, false, 0, 0))
            << "misaligned " << i;
    }
    // X starting inside dY, and dW overlapping X's last 16 bytes.
    EXPECT_TRUE(wgrad::launchBuffersError({BASE, BASE + 2048, BASE + 8192}, bytes, false, 0, 0));
    EXPECT_TRUE(
        wgrad::launchBuffersError({BASE, BASE + 4096, BASE + 8192 - 16}, bytes, false, 0, 0));
    // An empty extent cannot be laid out.
    EXPECT_TRUE(wgrad::launchBuffersError(good, {4096, 0, 1024}, false, 0, 0));
    // A plan with a workspace needs one, aligned; without one the pointer is not read.
    EXPECT_TRUE(wgrad::launchBuffersError(good, bytes, true, 0, 2048));
    EXPECT_TRUE(wgrad::launchBuffersError(good, bytes, true, BASE + 16384 + 4, 2048));
    EXPECT_EQ(wgrad::launchBuffersError(good, bytes, false, BASE + 4, 0), std::nullopt);
    // The workspace must overlap no tensor: one starting inside dY, X or dW, one that begins
    // before a tensor and runs into it, and one that wraps the address space are refused.
    for(size_t i = 0; i < good.size(); ++i)
    {
        EXPECT_TRUE(wgrad::launchBuffersError(good, bytes, true, good[i] + 16, 2048))
            << "workspace inside tensor " << i;
        EXPECT_TRUE(wgrad::launchBuffersError(good, bytes, true, good[i] - 1024, 2048))
            << "workspace running into tensor " << i;
    }
    EXPECT_TRUE(wgrad::launchBuffersError(
        good, bytes, true, std::numeric_limits<uintptr_t>::max() - 31, 2048));
}

// The degree the split-K resolver runs a single-stage split-K instance (packed 16-bit
// atomics into dW) at on two long reductions (IntegrationGpuGfx950ConvWgrad's
// longReductionProblem and stride2LongReductionProblem): at or near the cap,
// WGRAD_ATOMIC_16BIT_MAX_SPLIT_K, which bounds the error of its one rounding per split. The
// catalog ships none, so these are the hand-built ones; dW is zeroed before the atomics.
TEST(TestGfx950ConvWgradGeometry, PackedAtomicDegreeOfTheErrorCases)
{
    const std::array<wgrad::Problem, 2> shapes{{
        {32, 28, 28, 16, 16, 3, 3, 1, 1, 1, 1},
        {64, 56, 56, 16, 16, 3, 3, 2, 2, 1, 1},
    }};
    for(const char* dtype : {"fp16", "bf16"})
    {
        for(const auto& p : shapes)
        {
            size_t served = 0;
            size_t atCap = 0;
            for(const auto& entry : catalog::singleStageSplitKEntries(dtype))
            {
                ASSERT_TRUE(entry.instance && entry.instance->implicit);
                ASSERT_TRUE(wgrad::usesPacked16BitAtomic(*entry.instance->implicit));
                const auto plan = wgrad::instancePlan(p, *entry.instance);
                if(!plan)
                {
                    continue;
                }
                ++served;
                EXPECT_TRUE(plan->zeroDw) << entry.text("instance_id");
                EXPECT_GE(plan->splitK, wgrad::WGRAD_ATOMIC_16BIT_MAX_SPLIT_K * 3 / 4)
                    << dtype << " " << describe(p) << " " << entry.text("instance_id");
                EXPECT_LE(plan->splitK, wgrad::WGRAD_ATOMIC_16BIT_MAX_SPLIT_K);
                atCap += plan->splitK == wgrad::WGRAD_ATOMIC_16BIT_MAX_SPLIT_K ? 1 : 0;
            }
            EXPECT_GT(served, 0U) << dtype << " " << describe(p);
            EXPECT_GT(atCap * 2, served) << dtype << " " << describe(p);
        }
    }
}

// A single-stage split-K instance bakes the atomic epilogue, so even where the resolver runs
// it at degree 1 (a short reduction into a wide dW) the kernel atomic-adds into dW: the plan
// zeroes dW first, or the result would be the reference plus dW's stale contents. (The
// catalog ships no such instance any more; this was the GPU test
// AtomicEpilogueInstanceAtDegreeOneOverwritesDw.)
TEST(TestGfx950ConvWgradGeometry, SingleStageSplitKAtDegreeOneStillZeroesDw)
{
    const wgrad::Problem wide{2, 14, 14, 256, 256, 3, 3, 1, 1, 1, 1, 1, 1, 1};
    for(const char* dtype : {"fp16", "bf16"})
    {
        size_t degreeOne = 0;
        for(const auto& entry : catalog::singleStageSplitKEntries(dtype))
        {
            ASSERT_TRUE(entry.instance);
            const auto plan = wgrad::instancePlan(wide, *entry.instance);
            if(!plan || plan->splitK != 1)
            {
                continue;
            }
            ++degreeOne;
            EXPECT_TRUE(plan->zeroDw) << dtype << " " << entry.text("instance_id");
            EXPECT_FALSE(plan->zeroWs) << dtype << " " << entry.text("instance_id");
        }
        EXPECT_GT(degreeOne, 0U) << dtype << ": no single-stage split-K plan at degree 1";
    }
}

} // namespace
