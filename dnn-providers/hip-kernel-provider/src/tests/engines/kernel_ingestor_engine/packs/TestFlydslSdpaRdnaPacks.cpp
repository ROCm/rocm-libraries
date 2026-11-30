// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

// Redundant with the CMake gate on purpose: a future edit that puts this file back on
// an ungated source list then yields an empty translation unit rather than a suite that
// reads a staged shard nothing produced.
#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_FLYDSL)

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

#include <gtest/gtest.h>

#include <hipdnn_data_sdk/utilities/PlatformUtils.hpp>
#include <hipdnn_plugin_sdk/ingestor/Descriptors.hpp>
#include <hipdnn_plugin_sdk/ingestor/KernelDefinition.hpp>
#include <hipdnn_plugin_sdk/ingestor/MatchContext.hpp>

#include "engines/kernel_ingestor_engine/packs/FlydslRmsNormTestGraphs.hpp"
#include "engines/kernel_ingestor_engine/packs/FlydslSdpaRdnaTestGraphs.hpp"

/**
 * @file TestFlydslSdpaRdnaPacks.cpp
 * @brief A census of what hipkernel:flydsl_sdpa_rdna (the prefill kernel's engine) actually
 *        loads, read from the shard the census entry names rather than from anything built
 *        in-process. The decode kernel's engine has its own, TestFlydslSdpaRdnaDecodePacks.cpp.
 *
 * Belongs to the census binary for the reason TestFlydslRmsNormPacks.cpp does: every case
 * opens by reading loadedSet(), none skips, and none touches a device, so an empty shard
 * fails here instead of passing silently. The seam suites -- matchers, bindings, dispatch
 * and the real launches -- are in TestFlydslSdpaRdnaEngine.cpp.
 *
 * The knob-tuple sweep of the three RDNA-family engines (rdna, rdna_decode and aiw, which share one
 * graph builder and one sweep) sits at the end: a suite per engine, Test<Engine>KnobTuples, so
 * HKP_PACK_test_categories_external.yaml places those census entries in the standard tier.
 *
 * Registered with hkp_register_census_tests() in src/tests/CMakeLists.txt.
 */
namespace hip_kernel_provider::kernel_ingestor_engine
{
namespace
{

using namespace hipdnn_plugin_sdk::ingestor;
using namespace hip_kernel_provider::kernel_ingestor_engine::testing;

TEST(TestFlydslSdpaRdnaPacks, IsOnePackWithAGraphMatchAndOneKernelScopedMatcher)
{
    const auto& set = loadedSet(FLYDSL_SDPA_RDNA.engineName);

    EXPECT_EQ(distinctPackIdCount(set), 1U);
    EXPECT_EQ(set.engine.graphMatchNativeSymbol, FLYDSL_SDPA_RDNA.graphMatcher);

    // SdpaAttributes is its own union arm, so admitting the node type IS the operation
    // test: there is no graph-scoped matcher to do it a second time.
    size_t graphScoped = 0;
    size_t kernelScoped = 0;
    for(const auto& matcher : set.matchers)
    {
        (matcher.scope == MatchScope::GRAPH ? graphScoped : kernelScoped) += 1;
    }
    EXPECT_EQ(graphScoped, 0U);
    EXPECT_EQ(kernelScoped, 1U);
}

TEST(TestFlydslSdpaRdnaPacks, ShipsEverySpecializedAndGenericVariantOnce)
{
    const auto& set = loadedSet(FLYDSL_SDPA_RDNA.engineName);

    // dtype x head_dim x causal x has_bias x bias_q x head_dim_max x has_sink is the whole
    // instance key (a generic object's head_dim is 0, read at runtime up to its max;
    // bias_q says the bias is in the query's dtype rather than f32): everything else the
    // kernel needs is a runtime argument. A missing class would decline silently -- the graph
    // would simply plan on another engine -- and a duplicate would make the choice
    // between two objects for one class an accident of descriptor ids.
    // The pair tiers (v_mask) are classes of their own: they serve only graphs whose Q/K and V
    // head dims differ.
    std::set<std::tuple<std::string,
                        int64_t,
                        int64_t,
                        int64_t,
                        int64_t,
                        int64_t,
                        int64_t,
                        int64_t,
                        int64_t>>
        classes;
    size_t kernels = 0;
    // (dtype, head_dim, head_dim_v, causal) of every object whose V is narrower (MLA).
    std::set<std::tuple<std::string, int64_t, int64_t, int64_t>> mla;
    for(const auto& pack : set.packs)
    {
        for(const auto& kernel : pack.kernels)
        {
            const auto* dtype
                = tryGetMetadataField<std::string>(kernel.metadata, FLYDSL_SDPA_RDNA_DTYPE_FIELD);
            const auto* headDim
                = tryGetMetadataField<int64_t>(kernel.metadata, FLYDSL_SDPA_RDNA_HEAD_DIM_FIELD);
            const auto* causal
                = tryGetMetadataField<int64_t>(kernel.metadata, FLYDSL_SDPA_RDNA_CAUSAL_FIELD);
            const auto* hasBias
                = tryGetMetadataField<int64_t>(kernel.metadata, FLYDSL_SDPA_RDNA_HAS_BIAS_FIELD);
            ASSERT_NE(dtype, nullptr) << kernel.name;
            ASSERT_NE(headDim, nullptr) << kernel.name;
            ASSERT_NE(causal, nullptr) << kernel.name;
            const auto* headDimMax = tryGetMetadataField<int64_t>(
                kernel.metadata, FLYDSL_SDPA_RDNA_HEAD_DIM_MAX_FIELD);
            ASSERT_NE(hasBias, nullptr) << kernel.name;
            const auto* biasQ
                = tryGetMetadataField<int64_t>(kernel.metadata, FLYDSL_SDPA_RDNA_BIAS_Q_FIELD);
            ASSERT_NE(biasQ, nullptr) << kernel.name;
            ASSERT_NE(headDimMax, nullptr) << kernel.name;
            const auto* hasSink
                = tryGetMetadataField<int64_t>(kernel.metadata, FLYDSL_SDPA_RDNA_HAS_SINK_FIELD);
            ASSERT_NE(hasSink, nullptr) << kernel.name;
            const auto* hasDropout
                = tryGetMetadataField<int64_t>(kernel.metadata, FLYDSL_SDPA_AIW_HAS_DROPOUT_FIELD);
            ASSERT_NE(hasDropout, nullptr) << kernel.name;
            const auto* vMask
                = tryGetMetadataField<int64_t>(kernel.metadata, FLYDSL_SDPA_RDNA_V_MASK_FIELD);
            ASSERT_NE(vMask, nullptr) << kernel.name;
            classes.emplace(*dtype,
                            *headDim,
                            *causal,
                            *hasBias,
                            *biasQ,
                            *headDimMax,
                            *hasSink,
                            *hasDropout,
                            *vMask);
            const auto* headDimV
                = tryGetMetadataField<int64_t>(kernel.metadata, FLYDSL_SDPA_RDNA_HEAD_DIM_V_FIELD);
            ASSERT_NE(headDimV, nullptr) << kernel.name;
            if(*headDimV != *headDim)
            {
                mla.emplace(*dtype, *headDim, *headDimV, *causal);
            }
            ++kernels;

            // Only ever kpack: pre-built flyDSL code objects with no source to fall back to.
            EXPECT_EQ(kernel.source.kind, KernelSourceKind::KPACK) << kernel.name;
            EXPECT_FALSE(kernel.source.tocKey.empty()) << kernel.name;
            EXPECT_FALSE(kernel.source.symbol.empty()) << kernel.name;
            EXPECT_FALSE(kernel.source.sha256.empty()) << kernel.name;
        }
    }

    EXPECT_EQ(kernels, classes.size()) << "two objects claim one class";
    // Multi-head latent attention, un-absorbed (Q/K 192, V 128), both causal variants. The
    // absorbed form is a decode engine's.
    EXPECT_EQ(mla.size(), 4U);
    for(const char* dtype : {"bf16", "f16"})
    {
        for(const int64_t causal : {0, 1})
        {
            EXPECT_EQ(mla.count({dtype, 192, 128, causal}), 1U) << dtype << " causal=" << causal;
            // With a bias, f32 and in the query's dtype.
            for(const int64_t biasQ : {0, 1})
            {
                EXPECT_EQ(classes.count({dtype, 192, causal, 1, biasQ, 192, 0, 0, 0}), 1U)
                    << dtype << " MLA bias causal=" << causal << " bias_q=" << biasQ;
            }
        }
    }
    for(const char* dtype : {"bf16", "f16"})
    {
        for(const int64_t headDim : {64, 96, 128, 256})
        {
            for(const int64_t causal : {0, 1})
            {
                // No bias, an f32 bias, and a bias in the query's dtype.
                for(const auto& [hasBias, biasQ] :
                    {std::pair<int64_t, int64_t>{0, 0}, {1, 0}, {1, 1}})
                {
                    EXPECT_EQ(
                        classes.count({dtype, headDim, causal, hasBias, biasQ, headDim, 0, 0, 0}),
                        1U)
                        << dtype << " head_dim=" << headDim << " causal=" << causal
                        << " has_bias=" << hasBias << " bias_q=" << biasQ;
                }
            }
        }
        // The generic tiers: head_dim read at runtime, each up to its largest head, without a
        // bias, with an f32 one and with one in the query's dtype, as the specialized ones.
        for(const int64_t headDimMax : {64, 96, 128, 160, 224, 256})
        {
            for(const int64_t causal : {0, 1})
            {
                for(const auto& [hasBias, biasQ] :
                    {std::pair<int64_t, int64_t>{0, 0}, {1, 0}, {1, 1}})
                {
                    EXPECT_EQ(
                        classes.count({dtype, 0, causal, hasBias, biasQ, headDimMax, 0, 0, 0}), 1U)
                        << dtype << " generic head_dim up to " << headDimMax << " causal=" << causal
                        << " has_bias=" << hasBias << " bias_q=" << biasQ;
                }
            }
        }
        // Attention sinks: gpt-oss's head dims, alone and with a bias in f32 or the query's
        // dtype.
        for(const int64_t headDim : {64, 128})
        {
            for(const int64_t causal : {0, 1})
            {
                for(const auto& [hasBias, biasQ] :
                    {std::pair<int64_t, int64_t>{0, 0}, {1, 0}, {1, 1}})
                {
                    EXPECT_EQ(
                        classes.count({dtype, headDim, causal, hasBias, biasQ, headDim, 1, 0, 0}),
                        1U)
                        << dtype << " sink head_dim=" << headDim << " causal=" << causal
                        << " has_bias=" << hasBias << " bias_q=" << biasQ;
                }
            }
        }
        // Dropout twins (kernel modification 27), on gfx11 only: the specialized head dims, no
        // bias, no sink. On gfx12 the aiw objects serve dropout (COVERAGE §5.10).
        // The census checks one arch's shard; its packs name the arch.
        const bool gfx11 = std::any_of(set.packs.begin(), set.packs.end(), [](const auto& pack) {
            return std::any_of(pack.arch.begin(), pack.arch.end(), [](const std::string& arch) {
                return arch.rfind("gfx11", 0) == 0;
            });
        });
        for(const int64_t headDim : {64, 96, 128, 256})
        {
            for(const int64_t causal : {0, 1})
            {
                // Without a bias, with an f32 one and with one in the query's dtype.
                for(const auto& [hasBias, biasQ] :
                    {std::pair<int64_t, int64_t>{0, 0}, {1, 0}, {1, 1}})
                {
                    EXPECT_EQ(
                        classes.count({dtype, headDim, causal, hasBias, biasQ, headDim, 0, 1, 0}),
                        gfx11 ? 1U : 0U)
                        << dtype << " dropout head_dim=" << headDim << " causal=" << causal
                        << " has_bias=" << hasBias << " bias_q=" << biasQ;
                }
            }
        }
        // Dropout on the generic tiers (AOTriton's dropout widths), gfx11 only: up to 64, 96,
        // 160 and 256, without a bias, with an f32 one and with one in the query's dtype.
        for(const int64_t headDimMax : {64, 96, 160, 256})
        {
            for(const int64_t causal : {0, 1})
            {
                for(const auto& [hasBias, biasQ] :
                    {std::pair<int64_t, int64_t>{0, 0}, {1, 0}, {1, 1}})
                {
                    EXPECT_EQ(
                        classes.count({dtype, 0, causal, hasBias, biasQ, headDimMax, 0, 1, 0}),
                        gfx11 ? 1U : 0U)
                        << dtype << " generic dropout up to " << headDimMax << " causal=" << causal
                        << " has_bias=" << hasBias << " bias_q=" << biasQ;
                }
            }
        }
        // The pair tiers (kernel modification 32): any Q/K and V head dims that differ, up to
        // 64, 128 and 256, no sink or dropout, on both targets; with a bias (f32 or the query's
        // dtype) on gfx11, where no aiw object serves a pair with a mask.
        for(const int64_t headDimMax : {64, 128, 256})
        {
            for(const int64_t causal : {0, 1})
            {
                EXPECT_EQ(classes.count({dtype, 0, causal, 0, 0, headDimMax, 0, 0, 1}), 1U)
                    << dtype << " pair tier up to " << headDimMax << " causal=" << causal;
                for(const int64_t biasQ : {0, 1})
                {
                    EXPECT_EQ(classes.count({dtype, 0, causal, 1, biasQ, headDimMax, 0, 0, 1}),
                              gfx11 ? 1U : 0U)
                        << dtype << " pair tier with a bias up to " << headDimMax
                        << " causal=" << causal << " bias_q=" << biasQ;
                }
            }
        }
    }
    const bool gfx11Shard = std::any_of(set.packs.begin(), set.packs.end(), [](const auto& pack) {
        return std::any_of(pack.arch.begin(), pack.arch.end(), [](const std::string& arch) {
            return arch.rfind("gfx11", 0) == 0;
        });
    });
    const auto pairs = std::count_if(
        classes.begin(), classes.end(), [](const auto& c) { return std::get<8>(c) == 1; });
    EXPECT_EQ(pairs, gfx11Shard ? 36 : 12);
    // Exact f32 (kernel modification 34), on both targets: generic tiers up to 64, 128 and
    // 256, causal or not, without and with an f32 bias, without and with dropout; no sink, no
    // pair tier, no bias in another dtype.
    for(const int64_t headDimMax : {64, 128, 256})
    {
        for(const int64_t causal : {0, 1})
        {
            for(const int64_t hasBias : {0, 1})
            {
                for(const int64_t hasDropout : {0, 1})
                {
                    EXPECT_EQ(
                        classes.count({"f32", 0, causal, hasBias, 0, headDimMax, 0, hasDropout, 0}),
                        1U)
                        << "f32 up to " << headDimMax << " causal=" << causal
                        << " has_bias=" << hasBias << " has_dropout=" << hasDropout;
                }
            }
        }
    }
    const auto f32Classes = std::count_if(
        classes.begin(), classes.end(), [](const auto& c) { return std::get<0>(c) == "f32"; });
    EXPECT_EQ(f32Classes, 24);
}

TEST(TestFlydslSdpaRdnaPacks, RanksTheNarrowestServingObjectFirst)
{
    const auto& set = loadedSet(FLYDSL_SDPA_RDNA.engineName);

    // Several objects can serve one graph and the highest priority wins, so the ordering
    // is part of the content: an object built for the exact head_dim above every generic
    // tier, and among the generic tiers the narrower above the wider -- equal priorities
    // would leave the choice to descriptor order. Per (dtype, causal, generic):
    // [(head_dim_max, priority)]. Which engine serves a graph the decode engine could too is
    // not this ranking's to say.
    struct Ranked
    {
        int64_t headDimMax;
        int64_t priority;
    };
    // A pair tier (v_mask) is its own family: it serves only graphs whose two head dims
    // differ, which no other object here serves, so it ranks only against other pair tiers.
    // So is a dropout object (has_dropout): it serves only graphs that drop.
    std::map<std::tuple<std::string, int64_t, bool, int64_t, int64_t, int64_t, int64_t>,
             std::vector<Ranked>>
        families;
    size_t checked = 0;
    for(const auto& pack : set.packs)
    {
        for(const auto& kernel : pack.kernels)
        {
            const auto* dtype
                = tryGetMetadataField<std::string>(kernel.metadata, FLYDSL_SDPA_RDNA_DTYPE_FIELD);
            const auto* headDim
                = tryGetMetadataField<int64_t>(kernel.metadata, FLYDSL_SDPA_RDNA_HEAD_DIM_FIELD);
            const auto* causal
                = tryGetMetadataField<int64_t>(kernel.metadata, FLYDSL_SDPA_RDNA_CAUSAL_FIELD);
            const auto* headDimMax = tryGetMetadataField<int64_t>(
                kernel.metadata, FLYDSL_SDPA_RDNA_HEAD_DIM_MAX_FIELD);
            const auto* hasBias
                = tryGetMetadataField<int64_t>(kernel.metadata, FLYDSL_SDPA_RDNA_HAS_BIAS_FIELD);
            const auto* biasQ
                = tryGetMetadataField<int64_t>(kernel.metadata, FLYDSL_SDPA_RDNA_BIAS_Q_FIELD);
            const auto* vMask
                = tryGetMetadataField<int64_t>(kernel.metadata, FLYDSL_SDPA_RDNA_V_MASK_FIELD);
            const auto* hasDropout
                = tryGetMetadataField<int64_t>(kernel.metadata, FLYDSL_SDPA_AIW_HAS_DROPOUT_FIELD);
            ASSERT_TRUE(dtype != nullptr && headDim != nullptr && causal != nullptr
                        && headDimMax != nullptr && hasBias != nullptr && biasQ != nullptr
                        && vMask != nullptr && hasDropout != nullptr)
                << kernel.name;
            families[{*dtype, *causal, *headDim == 0, *hasBias, *biasQ, *vMask, *hasDropout}]
                .push_back({*headDimMax, static_cast<int64_t>(kernel.priority)});
            ++checked;
        }
    }
    ASSERT_GT(checked, 0U);

    const auto lowest = [](const std::vector<Ranked>& v) {
        int64_t p = std::numeric_limits<int64_t>::max();
        for(const auto& r : v)
        {
            p = std::min(p, r.priority);
        }
        return p;
    };
    const auto highest = [](const std::vector<Ranked>& v) {
        int64_t p = std::numeric_limits<int64_t>::lowest();
        for(const auto& r : v)
        {
            p = std::max(p, r.priority);
        }
        return p;
    };
    for(const auto& [key, ranked] : families)
    {
        const auto& [dtype, causal, generic, hasBias, biasQ, vMask, hasDropout] = key;
        if(generic)
        {
            auto tiers = ranked;
            std::sort(tiers.begin(), tiers.end(), [](const Ranked& a, const Ranked& b) {
                return a.headDimMax < b.headDimMax;
            });
            for(size_t i = 1; i < tiers.size(); ++i)
            {
                EXPECT_GT(tiers[i - 1].priority, tiers[i].priority)
                    << dtype << " causal=" << causal << ": the tier up to "
                    << tiers[i - 1].headDimMax << " must outrank the one up to "
                    << tiers[i].headDimMax;
            }
            // The f32 objects (kernel modification 34) are generic tiers only.
            if(dtype == "f32")
            {
                EXPECT_EQ(families.count({dtype, causal, false, hasBias, biasQ, 0, hasDropout}),
                          0U);
                continue;
            }
            const auto exact = families.find({dtype, causal, false, hasBias, biasQ, 0, hasDropout});
            ASSERT_NE(exact, families.end());
            EXPECT_GT(lowest(exact->second), highest(ranked))
                << dtype << " causal=" << causal
                << ": an exact head_dim object must outrank every generic tier";
            if(vMask == 1)
            {
                const auto equal
                    = families.find({dtype, causal, true, hasBias, biasQ, 0, hasDropout});
                ASSERT_NE(equal, families.end());
                EXPECT_GT(lowest(equal->second), highest(ranked))
                    << dtype << " causal=" << causal
                    << ": every generic tier must outrank every pair tier";
            }
        }
    }
}

TEST(TestFlydslSdpaRdnaPacks, EveryKernelDeclaresTheFortySevenSlotSignature)
{
    const auto& set = loadedSet(FLYDSL_SDPA_RDNA.engineName);

    // Q, K, V, O, LSE pointers; eight i32 (seq_len_q, seq_len_kv, num_heads, kv_group,
    // right_bound, left_bound, align_bottom_right, flags); the f32 scale; fifteen i64
    // strides from offset 80; then the bias pointer at 200 and its four i64 strides from
    // 208, then the runtime head_dim (i32) at 240, the query heads per V head (i32) at 244,
    // the sink pointer at 248 and its i64 head stride at 256; the per-batch length and
    // packed-sequence offset pointers and the dropout seed and offset1 pointers from 264,
    // dropout offset2 (i64) at 312, the threshold (i32) at 320 and the scale (f32) at 324
    // (kernel modification 26) -- each appended so every earlier slot kept its offset.
    // Most slots share a size
    // with a neighbour, so a permutation is invisible to the loader's kind-and-size check --
    // the semantic names in the manifest are the only record of which is which, and this
    // table is what a regenerated layout has to agree with.
    constexpr size_t SLOTS = 47;
    size_t checked = 0;
    for(const auto& pack : set.packs)
    {
        for(const auto& kernel : pack.kernels)
        {
            ++checked;
            ASSERT_EQ(kernel.source.signature.size(), SLOTS) << kernel.name;
            for(size_t slot = 0; slot < SLOTS; ++slot)
            {
                const auto& argument = kernel.source.signature[slot];
                std::string kind = "by_value";
                uint32_t size = 8;
                uint32_t offset = 0;
                if(slot < 5)
                {
                    kind = "global_buffer";
                    offset = static_cast<uint32_t>(8 * slot);
                }
                else if(slot < 14)
                {
                    size = 4;
                    offset = static_cast<uint32_t>(40 + 4 * (slot - 5));
                }
                else if(slot < 29)
                {
                    offset = static_cast<uint32_t>(80 + 8 * (slot - 14));
                }
                else if(slot == 29)
                {
                    kind = "global_buffer";
                    offset = 200;
                }
                else if(slot < 34)
                {
                    offset = static_cast<uint32_t>(208 + 8 * (slot - 30));
                }
                else if(slot < 36)
                {
                    size = 4;
                    offset = static_cast<uint32_t>(240 + 4 * (slot - 34));
                }
                else if(slot < 38)
                {
                    kind = slot == 36 ? "global_buffer" : "by_value";
                    offset = static_cast<uint32_t>(248 + 8 * (slot - 36));
                }
                else if(slot < 44)
                {
                    kind = "global_buffer";
                    offset = static_cast<uint32_t>(264 + 8 * (slot - 38));
                }
                else if(slot == 44)
                {
                    offset = 312;
                }
                else
                {
                    size = 4;
                    offset = static_cast<uint32_t>(320 + 4 * (slot - 45));
                }
                EXPECT_EQ(argument.kind, kind) << kernel.name << " slot " << slot;
                EXPECT_EQ(argument.size, size) << kernel.name << " slot " << slot;
                EXPECT_EQ(argument.offset, offset) << kernel.name << " slot " << slot;
            }
        }
    }
    EXPECT_GT(checked, 0U);
}

/// The metadata field @p field of @p values when it is an integer, or nullptr.
const int64_t* tryGetIntegerField(const MetadataValues& values, const char* field)
{
    const auto it = values.find(std::string(field));
    return it == values.end() ? nullptr : std::get_if<int64_t>(&it->second);
}

/// The kernel @p kernel of @p pack as the engine's matchers read it, promoted from the loaded
/// descriptors. A kernel may narrow the arch list its pack claims but never reach outside it,
/// so an empty list on the kernel means "the pack's".
template <typename Pack, typename Kernel>
KernelDefinition definitionOf(const Pack& pack, const Kernel& kernel)
{
    return KernelDefinition{kernel.id,
                            pack.id,
                            pack.dispatchId,
                            kernel.source,
                            kernel.metadata,
                            kernel.priority,
                            kernel.arch.empty() ? pack.arch : kernel.arch,
                            kernel.originDirectory,
                            kernel.name,
                            kernel.treeRoot,
                            kernel.sources,
                            nullptr,
                            nullptr};
}

/// The first pair of @p kernels (the candidates of one graph) whose tuples of @p knobs are
/// equal, as "name and name"; nullopt when every tuple is unique.
///
/// The predicate of GenericPlanBuilder's enumeration ("Ambiguous enrolled knob tuple"): two
/// candidates with the same value of every enrolled knob cannot be told apart by an
/// EngineVariant's knob settings. A kernel enters with the knobs it carries.
std::optional<std::string> ambiguousKnobTuple(const std::vector<const KernelDefinition*>& kernels,
                                              const std::vector<std::string>& knobs)
{
    std::map<std::vector<std::pair<std::string, MetadataValue>>, std::string> identities;
    for(const auto* kernel : kernels)
    {
        std::vector<std::pair<std::string, MetadataValue>> tuple;
        for(const auto& knob : knobs)
        {
            const auto found = kernel->metadata.find(knob);
            if(found != kernel->metadata.end())
            {
                tuple.emplace_back(knob, found->second);
            }
        }
        const auto inserted = identities.emplace(std::move(tuple), kernel->name);
        if(!inserted.second)
        {
            return inserted.first->second + " and " + kernel->name;
        }
    }
    return std::nullopt;
}

/// The bias of kind @p kind (0 none, 1 packed in the query dtype, 2 packed FLOAT, 3 keys not
/// contiguous, 4 broadcast along the keys) on @p spec. The FLOAT bias declares the 32-byte base
/// alignment the aiw kernels' vector load of it needs.
void setCensusBias(SdpaGraphSpec& spec, int kind)
{
    using hipdnn_flatbuffers_sdk::data_objects::DataType;

    spec.withBias = kind != 0;
    const auto sq = spec.seqLenQ;
    const auto skv = spec.seqLenKv;
    switch(kind)
    {
    case 1:
        spec.biasDataType = spec.dataType;
        break;
    case 2:
        spec.biasDataType = DataType::FLOAT;
        spec.alignment[FLYDSL_SDPA_RDNA_BIAS_UID] = 32;
        break;
    case 3:
        spec.biasDataType = spec.dataType;
        spec.biasDims = {1, 1, sq, skv};
        spec.biasStrides = {2 * sq * skv, 2 * sq * skv, 2 * skv, 2};
        break;
    case 4:
        spec.biasDataType = spec.dataType;
        spec.biasDims = {1, 1, sq, 1};
        spec.biasStrides = {sq, sq, 1, 1};
        break;
    default:
        break;
    }
}

/// Per census arch, every pair of candidates (the kernels @p matchers' graph and kernel matchers
/// both admit) of one graph has distinct values of the UED's knobs; and every kernel of the shard
/// is a candidate of some graph, so the sweep leaves no object unchecked. Over the graph set of
/// the knob census: f16, bf16 and f32; the head dims of a fixed ladder and of the shipped
/// objects, each within 8 of them, up to 640; a V head dim equal to Q/K's or one of 32 to 512;
/// every mask kind; aligned and unaligned key lengths, with and without a diagonal offset, and
/// decode-sized query lengths; MHA and grouped heads; no bias, a packed bias in the query dtype
/// and in FLOAT, a bias with non-contiguous keys and one broadcast along the keys; a sink;
/// dropout.
void expectDistinctKnobTuplesForEveryGraph(const PackSymbols& matchers)
{
    using hipdnn_flatbuffers_sdk::data_objects::DataType;

    const auto arch = hipdnn_data_sdk::utilities::getEnv("HIPDNN_TEST_EXPECTED_ARCH");
    ASSERT_FALSE(arch.empty())
        << "HIPDNN_TEST_EXPECTED_ARCH is unset, so this census has no arch to match on; the "
           "architecture is supplied by the census entry.";
    const std::string engineName(matchers.engineName);
    const auto& set = loadedSet(engineName);

    // The definitions the engine's matchers read; the vector is complete before any pointer into it.
    std::vector<KernelDefinition> definitions;
    std::set<int64_t> headDims
        = {16, 32, 40, 48, 56, 64, 72, 80, 96, 112, 120, 128, 136, 160, 192, 224, 256};
    for(const auto& pack : set.packs)
    {
        for(const auto& kernel : pack.kernels)
        {
            const auto& definition = definitions.emplace_back(definitionOf(pack, kernel));
            for(const char* field : {"head_dim", "head_dim_v", "head_dim_max"})
            {
                if(const auto* shipped = tryGetIntegerField(definition.metadata, field))
                {
                    for(const int64_t delta : {-8, 0, 8})
                    {
                        headDims.insert(*shipped + delta);
                    }
                }
            }
        }
    }
    std::vector<const KernelDefinition*> kernels;
    kernels.reserve(definitions.size());
    for(const auto& definition : definitions)
    {
        kernels.push_back(&definition);
    }
    headDims.erase(headDims.begin(), headDims.upper_bound(0));
    headDims.erase(headDims.upper_bound(640), headDims.end());

    auto properties = testDeviceProperties();
    properties.gcnArchName = arch;
    properties.multiProcessorCount = 64;

    const std::array<std::pair<const char*, DataType>, 3> dtypes
        = {{{"f16", DataType::HALF}, {"bf16", DataType::BFLOAT16}, {"f32", DataType::FLOAT}}};
    const std::array<SdpaMask, 4> masks = {SdpaMask::NONE,
                                           SdpaMask::TOP_LEFT_CAUSAL,
                                           SdpaMask::BOTTOM_RIGHT_CAUSAL,
                                           SdpaMask::SLIDING_WINDOW};
    const std::array<std::pair<int64_t, int64_t>, 10> lengths = {{{256, 256},
                                                                  {128, 256},
                                                                  {256, 252},
                                                                  {256, 100},
                                                                  {256, 334},
                                                                  {1, 256},
                                                                  {1, 252},
                                                                  {1, 1000},
                                                                  {4, 256},
                                                                  {16, 334}}};

    // Resolved once: each lookup copies the registered function and builds its name string.
    const auto graphMatch = graphMatcher(matchers);
    const auto kernelMatch = kernelMatcher(matchers);

    std::set<std::vector<const KernelDefinition*>> seen;
    std::set<const KernelDefinition*> reached;
    std::set<std::string> failures;
    size_t checked = 0;
    for(const auto& [dtypeName, dtype] : dtypes)
    {
        for(const int64_t headDim : headDims)
        {
            const std::set<int64_t> valueHeadDims = {headDim, 32, 64, 128, 256, 512};
            for(const int64_t valueHeadDim : valueHeadDims)
            {
                for(const auto mask : masks)
                {
                    for(const auto& [seqLenQ, seqLenKv] : lengths)
                    {
                        for(const int64_t kvHeads : {int64_t{2}, int64_t{8}})
                        {
                            for(int bias = 0; bias < 5; ++bias)
                            {
                                for(const bool sink : {false, true})
                                {
                                    for(const bool dropout : {false, true})
                                    {
                                        SdpaGraphSpec spec;
                                        spec.batch = 1;
                                        spec.heads = 8;
                                        spec.kvHeads = kvHeads;
                                        spec.seqLenQ = seqLenQ;
                                        spec.seqLenKv = seqLenKv;
                                        spec.headDim = headDim;
                                        spec.dataType = dtype;
                                        spec.mask = mask;
                                        spec.scaleKind = SdpaScale::ABSENT;
                                        spec.withSink = sink;
                                        if(valueHeadDim != headDim)
                                        {
                                            spec.valueHeadDim = valueHeadDim;
                                        }
                                        if(dropout)
                                        {
                                            setDropout(spec, 0.1F);
                                        }
                                        setCensusBias(spec, bias);

                                        const GraphFixture fixture(buildFlydslSdpaRdnaGraph(spec),
                                                                   properties);
                                        const auto bound = graphMatch(fixture.context());
                                        if(!bound.has_value())
                                        {
                                            continue;
                                        }
                                        std::vector<const KernelDefinition*> candidates;
                                        for(const auto* kernel : kernels)
                                        {
                                            if(kernelMatch(fixture.context(), *bound, *kernel))
                                            {
                                                candidates.push_back(kernel);
                                                reached.insert(kernel);
                                            }
                                        }
                                        if(candidates.empty() || !seen.insert(candidates).second)
                                        {
                                            continue;
                                        }
                                        ++checked;
                                        if(const auto pair
                                           = ambiguousKnobTuple(candidates, set.engine.knobs))
                                        {
                                            std::ostringstream graph;
                                            graph << dtypeName << " head_dim " << headDim << "/"
                                                  << valueHeadDim << " mask "
                                                  << static_cast<int>(mask) << " Sq/Skv " << seqLenQ
                                                  << "/" << seqLenKv << " Hkv " << kvHeads
                                                  << " bias " << bias << " sink " << sink
                                                  << " dropout " << dropout << ": " << *pair;
                                            failures.insert(graph.str());
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    EXPECT_GT(checked, 0U) << "no graph of the set is served by " << engineName << " on " << arch;
    for(const auto* kernel : kernels)
    {
        EXPECT_TRUE(reached.count(kernel) != 0)
            << kernel->name << " is a candidate of no graph of the set on " << arch;
    }
    std::ostringstream report;
    size_t shown = 0;
    for(const auto& failure : failures)
    {
        if(shown++ == 10)
        {
            break;
        }
        report << "\n  " << failure;
    }
    EXPECT_TRUE(failures.empty()) << failures.size() << " of " << checked
                                  << " distinct candidate sets of " << engineName << " on " << arch
                                  << " have two candidates with one knob tuple; first:"
                                  << report.str();
}

/// The knob census of the three engines of the RDNA kernel family, which share one graph builder:
/// per arch, the candidates of every graph of the set have distinct knob tuples, as the plan
/// builder's enumeration requires. One suite per engine, because each registration pins its own
/// case-name set; the KnobTuples suffix places their census entries in the standard tier
/// (HKP_PACK_test_categories_external.yaml).
TEST(TestFlydslSdpaRdnaKnobTuples, EveryGraphsCandidatesHaveDistinctKnobTuples)
{
    expectDistinctKnobTuplesForEveryGraph(FLYDSL_SDPA_RDNA);
}

TEST(TestFlydslSdpaRdnaDecodeKnobTuples, EveryGraphsCandidatesHaveDistinctKnobTuples)
{
    expectDistinctKnobTuplesForEveryGraph(FLYDSL_SDPA_RDNA_DECODE);
}

TEST(TestFlydslSdpaAiwKnobTuples, EveryGraphsCandidatesHaveDistinctKnobTuples)
{
    expectDistinctKnobTuplesForEveryGraph(FLYDSL_SDPA_AIW);
}

} // namespace
} // namespace hip_kernel_provider::kernel_ingestor_engine

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_FLYDSL
