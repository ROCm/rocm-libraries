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
#include <vector>

#include <gtest/gtest.h>

#include <hipdnn_data_sdk/utilities/PlatformUtils.hpp>
#include <hipdnn_plugin_sdk/ingestor/Descriptors.hpp>
#include <hipdnn_plugin_sdk/ingestor/KernelDefinition.hpp>
#include <hipdnn_plugin_sdk/ingestor/MatchContext.hpp>

#include "engines/kernel_ingestor_engine/packs/FlydslRmsNormTestGraphs.hpp"
#include "engines/kernel_ingestor_engine/packs/FlydslSdpaObjectTestSupport.hpp"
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

    // dtype x head_dim x causal x has_bias x bias_q x head_dim_max x has_sink x has_dropout x
    // v_mask identifies a functional class; (block_m, block_n) distinguishes tile variants shipped
    // within one class (currently d64 non-causal plain ships 64x32, 64x64 and 128x64 for bf16/f16).
    using ClassKey = std::
        tuple<std::string, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t>;
    std::set<ClassKey> classes;
    std::set<std::tuple<ClassKey, int64_t, int64_t>> variants;
    std::map<std::string, std::set<std::pair<int64_t, int64_t>>> d64PlainTiles;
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
            const auto* blockM
                = tryGetMetadataField<int64_t>(kernel.metadata, FLYDSL_SDPA_RDNA_BLOCK_M_FIELD);
            const auto* blockN
                = tryGetMetadataField<int64_t>(kernel.metadata, FLYDSL_SDPA_RDNA_BLOCK_N_FIELD);
            ASSERT_NE(blockM, nullptr) << kernel.name;
            ASSERT_NE(blockN, nullptr) << kernel.name;
            const ClassKey cls{*dtype,
                               *headDim,
                               *causal,
                               *hasBias,
                               *biasQ,
                               *headDimMax,
                               *hasSink,
                               *hasDropout,
                               *vMask};
            classes.insert(cls);
            variants.emplace(cls, *blockM, *blockN);
            if(*headDim == 64 && *causal == 0 && *hasBias == 0 && *hasSink == 0 && *hasDropout == 0
               && *vMask == 0 && (*dtype == "bf16" || *dtype == "f16"))
            {
                d64PlainTiles[*dtype].emplace(*blockM, *blockN);
            }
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

    EXPECT_EQ(kernels, variants.size()) << "two objects claim one class and tile";
    const bool gfx11Pack = std::any_of(set.packs.begin(), set.packs.end(), [](const auto& pack) {
        return std::any_of(pack.arch.begin(), pack.arch.end(), [](const std::string& arch) {
            return arch.rfind("gfx11", 0) == 0;
        });
    });
    const size_t expectedExtraTiles = gfx11Pack ? 8U : 6U;
    EXPECT_EQ(kernels, classes.size() + expectedExtraTiles)
        << "unexpected extra tile variants beyond d64 and d96g non-causal plain tiles";
    for(const char* dtype : {"bf16", "f16"})
    {
        const std::set<std::pair<int64_t, int64_t>> expectedTiles{{64, 32}, {64, 64}, {128, 64}};
        EXPECT_EQ(d64PlainTiles[dtype], expectedTiles) << dtype << " d64 non-causal plain tiles";
    }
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
        for(const int64_t headDim : {32, 64, 96, 128, 256})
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
        for(const int64_t headDim : {32, 64, 96, 128, 256})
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
    EXPECT_EQ(pairs, gfx11Shard ? 48 : 24);
    // Exact f32 (kernel modification 34), on both targets: generic tiers up to 32, 64, 128 and
    // 256, causal or not, without and with an f32 bias, without and with dropout; plus
    // v_mask=1 pair tiers up to 64, 128 and 256 (without and with an f32 bias on both targets);
    // no sink, no bias in another dtype.
    for(const int64_t headDimMax : {32, 64, 128, 256})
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
    for(const int64_t headDimMax : {64, 128, 256})
    {
        for(const int64_t causal : {0, 1})
        {
            EXPECT_EQ(classes.count({"f32", 0, causal, 0, 0, headDimMax, 0, 0, 1}), 1U)
                << "f32 pair tier up to " << headDimMax << " causal=" << causal;
            EXPECT_EQ(classes.count({"f32", 0, causal, 1, 0, headDimMax, 0, 0, 1}), 1U)
                << "f32 pair tier with an f32 bias up to " << headDimMax << " causal=" << causal;
        }
    }
    const auto f32Classes = std::count_if(
        classes.begin(), classes.end(), [](const auto& c) { return std::get<0>(c) == "f32"; });
    EXPECT_EQ(f32Classes, 44);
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
                if(tiers[i - 1].headDimMax < tiers[i].headDimMax)
                {
                    EXPECT_GT(tiers[i - 1].priority, tiers[i].priority)
                        << dtype << " causal=" << causal << ": the tier up to "
                        << tiers[i - 1].headDimMax << " must outrank the one up to "
                        << tiers[i].headDimMax;
                }
            }
            // The f32 objects (kernel modification 34) are generic tiers only, with v_mask=0
            // equal-D tiers and v_mask=1 pair tiers.
            if(dtype == "f32")
            {
                EXPECT_EQ(families.count({dtype, causal, false, hasBias, biasQ, 0, hasDropout}),
                          0U);
                if(vMask == 1)
                {
                    const auto equal
                        = families.find({dtype, causal, true, hasBias, biasQ, 0, hasDropout});
                    ASSERT_NE(equal, families.end());
                    EXPECT_GT(lowest(equal->second), highest(ranked))
                        << dtype << " causal=" << causal
                        << ": every generic tier must outrank every pair tier";
                }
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

TEST(TestFlydslSdpaRdnaPacks, RanksNarrowerTiersAboveWiderPreferredTiles)
{
    const auto& set = loadedSet(FLYDSL_SDPA_RDNA.engineName);
    const bool gfx11Shard = std::any_of(set.packs.begin(), set.packs.end(), [](const auto& pack) {
        return std::any_of(pack.arch.begin(), pack.arch.end(), [](const std::string& arch) {
            return arch.rfind("gfx11", 0) == 0;
        });
    });

    const auto intField = [](const KernelDescriptor& k, const char* name) -> int64_t {
        const auto* v = tryGetMetadataField<int64_t>(k.metadata, name);
        return v == nullptr ? -1 : *v;
    };
    const auto strField = [](const KernelDescriptor& k, const char* name) -> std::string {
        const auto* v = tryGetMetadataField<std::string>(k.metadata, name);
        return v == nullptr ? std::string{} : *v;
    };

    const KernelDescriptor* d32 = nullptr;
    const KernelDescriptor* d64 = nullptr;
    const KernelDescriptor* d96 = nullptr;
    const KernelDescriptor* dmax64 = nullptr;
    const KernelDescriptor* dmax96Bm32 = nullptr;
    const KernelDescriptor* dmax96Bm64 = nullptr;
    const KernelDescriptor* dmax96Bm128 = nullptr;
    std::map<std::string, std::set<int64_t>> d64Priorities;

    for(const auto& pack : set.packs)
    {
        for(const auto& kernel : pack.kernels)
        {
            const auto dtype = strField(kernel, FLYDSL_SDPA_RDNA_DTYPE_FIELD);
            const auto causal = intField(kernel, FLYDSL_SDPA_RDNA_CAUSAL_FIELD);
            const auto hasBias = intField(kernel, FLYDSL_SDPA_RDNA_HAS_BIAS_FIELD);
            const auto hasSink = intField(kernel, FLYDSL_SDPA_RDNA_HAS_SINK_FIELD);
            const auto hasDropout = intField(kernel, FLYDSL_SDPA_AIW_HAS_DROPOUT_FIELD);
            const auto vMask = intField(kernel, FLYDSL_SDPA_RDNA_V_MASK_FIELD);
            const auto headDim = intField(kernel, FLYDSL_SDPA_RDNA_HEAD_DIM_FIELD);
            const auto headDimMax = intField(kernel, FLYDSL_SDPA_RDNA_HEAD_DIM_MAX_FIELD);
            const auto blockM = intField(kernel, FLYDSL_SDPA_RDNA_BLOCK_M_FIELD);
            if(causal != 0 || hasBias != 0 || hasSink != 0 || hasDropout != 0 || vMask != 0)
            {
                continue;
            }
            if(headDim == 64 && (dtype == "bf16" || dtype == "f16"))
            {
                d64Priorities[dtype].insert(kernel.priority);
            }
            if(dtype != "bf16")
            {
                continue;
            }
            if(headDim == 32)
            {
                d32 = &kernel;
            }
            else if(headDim == 64 && d64 == nullptr)
            {
                d64 = &kernel;
            }
            else if(headDim == 96)
            {
                d96 = &kernel;
            }
            else if(headDim == 0 && headDimMax == 64)
            {
                dmax64 = &kernel;
            }
            else if(headDim == 0 && headDimMax == 96)
            {
                if(blockM == 32)
                {
                    dmax96Bm32 = &kernel;
                }
                else if(blockM == 64)
                {
                    dmax96Bm64 = &kernel;
                }
                else if(blockM == 128)
                {
                    dmax96Bm128 = &kernel;
                }
            }
        }
    }

    for(const char* dtype : {"bf16", "f16"})
    {
        const std::set<int64_t> expected{98, 99, 100};
        EXPECT_EQ(d64Priorities[dtype], expected) << dtype;
    }

    ASSERT_NE(d32, nullptr);
    ASSERT_NE(d64, nullptr);
    ASSERT_NE(d96, nullptr);
    ASSERT_NE(dmax64, nullptr);
    ASSERT_NE(dmax96Bm32, nullptr);

    const auto scoreAt = [](int64_t headDim, int64_t seqLenQ, const KernelDescriptor& kernel) {
        SdpaGraphSpec spec;
        spec.headDim = headDim;
        spec.seqLenQ = seqLenQ;
        spec.seqLenKv = 128;
        const GraphFixture fixture(buildFlydslSdpaRdnaGraph(spec));
        const auto bound = matchesGraph(FLYDSL_SDPA_RDNA, fixture.context());
        EXPECT_TRUE(bound.has_value());
        KernelDefinition def;
        def.kernelId = kernel.id;
        def.name = kernel.name;
        def.priority = kernel.priority;
        def.metadata = kernel.metadata;
        return scoreKernel(FLYDSL_SDPA_RDNA, fixture.context(), def, *bound);
    };

    EXPECT_GT(scoreAt(32, 16, *d32), scoreAt(32, 16, *dmax96Bm32));
    EXPECT_GT(scoreAt(64, 16, *d64), scoreAt(64, 16, *dmax96Bm32));
    EXPECT_GT(scoreAt(96, 16, *d96), scoreAt(96, 16, *dmax96Bm32));
    EXPECT_GT(scoreAt(48, 16, *dmax64), scoreAt(48, 16, *dmax96Bm32));

    if(dmax96Bm64 != nullptr)
    {
        EXPECT_GT(scoreAt(72, 16, *dmax96Bm32), scoreAt(72, 16, *dmax96Bm64));
    }
    if(dmax96Bm128 != nullptr)
    {
        EXPECT_GT(scoreAt(72, 16, *dmax96Bm32), scoreAt(72, 16, *dmax96Bm128));
        EXPECT_GT(scoreAt(72, 128, *dmax96Bm128), scoreAt(72, 128, *dmax96Bm32));
    }
    if(gfx11Shard && dmax96Bm64 != nullptr && dmax96Bm128 != nullptr)
    {
        EXPECT_GT(scoreAt(72, 48, *dmax96Bm64), scoreAt(72, 48, *dmax96Bm32));
        EXPECT_GT(scoreAt(72, 48, *dmax96Bm64), scoreAt(72, 48, *dmax96Bm128));
    }
}

TEST(TestFlydslSdpaRdnaPacks, EveryKernelDeclaresTheFiftyFiveSlotSignature)
{
    const auto& set = loadedSet(FLYDSL_SDPA_RDNA.engineName);

    // Q, K, V, O, LSE pointers; eight i32 (seq_len_q, seq_len_kv, num_heads, kv_group,
    // right_bound, left_bound, align_bottom_right, flags); the f32 scale; fifteen i64
    // strides from offset 80; then the bias pointer at 200 and its four i64 strides from
    // 208, then the runtime head_dim (i32) at 240, the query heads per V head (i32) at 244,
    // the sink pointer at 248 and its i64 head stride at 256; the per-batch length and
    // Q/K packed-sequence offset pointers and the dropout seed and offset1 pointers from 264,
    // dropout offset2 (i64) at 312, the threshold (i32) at 320 and the scale (f32) at 324
    // (kernel modification 26); then V, O, LSE packed-sequence offset pointers from 328 and
    // five i64 per-operand multipliers from 352 -- each appended so every earlier slot kept
    // its offset.
    // Most slots share a size with a neighbour, so a permutation is invisible to the loader's
    // kind-and-size check -- the semantic names in the manifest are the only record of which
    // is which, and this table is what a regenerated layout has to agree with.
    constexpr size_t SLOTS = 55;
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
                else if(slot < 47)
                {
                    size = 4;
                    offset = static_cast<uint32_t>(320 + 4 * (slot - 45));
                }
                else if(slot < 50)
                {
                    kind = "global_buffer";
                    offset = static_cast<uint32_t>(328 + 8 * (slot - 47));
                }
                else
                {
                    offset = static_cast<uint32_t>(352 + 8 * (slot - 50));
                }
                EXPECT_EQ(argument.kind, kind) << kernel.name << " slot " << slot;
                EXPECT_EQ(argument.size, size) << kernel.name << " slot " << slot;
                EXPECT_EQ(argument.offset, offset) << kernel.name << " slot " << slot;
            }
        }
    }
    EXPECT_GT(checked, 0U);
}

/// The graph-set axes of one engine's census beyond the ones every RDNA-family kernel match
/// branches on (dtype, head_dim, head_dim_v, has_sink, has_dropout, which every census sweeps in
/// full). Each engine lists the values its own matchers tell apart; the constant that defines a
/// list says why the values left out add no candidate set.
struct SweepAxes
{
    /// (query length, key length) pairs.
    std::vector<std::pair<int64_t, int64_t>> lengths;
    /// The K/V head counts, against queryHeads.
    std::vector<int64_t> kvHeads;
    std::vector<SdpaMask> masks;
    /// setCensusBias kinds.
    std::vector<int> biasKinds;
    SdpaScale scaleKind = SdpaScale::ABSENT;
    int64_t queryHeads = 8;
    int64_t maxHeadDim = 640;
    SdpaStats stats = SdpaStats::NONE;
    std::vector<int64_t> extraHeadDims;
};

/// Per census arch, every pair of candidates (the kernels @p matchers' graph and kernel matchers
/// both admit) of one graph has distinct values of the UED's knobs; and every kernel of the shard
/// is a candidate of some graph, so the sweep leaves no object unchecked. Over the graph set of
/// the knob census: f16, bf16 and f32; the head dims of a fixed ladder and of the shipped
/// objects, each within 8 of them, up to 640; a V head dim equal to Q/K's or one of 32 to 512; a
/// sink; dropout; and the @p axes of the engine: mask kinds, query and key lengths, K/V head
/// counts and bias kinds (none, packed in the query dtype and in FLOAT, with non-contiguous keys,
/// broadcast along the keys).
void expectDistinctKnobTuplesForEveryGraph(const PackSymbols& matchers, const SweepAxes& axes)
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
            auto& definition = definitions.emplace_back(definitionOf(pack, kernel));
            fillStagedMetadataDefaults(definition, set.schema);
            for(const char* field : {"head_dim", "head_dim_v", "head_dim_max"})
            {
                if(const auto* shipped = tryGetMetadataField<int64_t>(definition.metadata, field))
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
    headDims.insert(axes.extraHeadDims.begin(), axes.extraHeadDims.end());
    headDims.erase(headDims.begin(), headDims.upper_bound(0));
    headDims.erase(headDims.upper_bound(axes.maxHeadDim), headDims.end());

    auto properties = testDeviceProperties();
    properties.gcnArchName = arch;
    properties.multiProcessorCount = 64;

    const std::array<std::pair<const char*, DataType>, 3> dtypes
        = {{{"f16", DataType::HALF}, {"bf16", DataType::BFLOAT16}, {"f32", DataType::FLOAT}}};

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
                for(const auto mask : axes.masks)
                {
                    for(const auto& [seqLenQ, seqLenKv] : axes.lengths)
                    {
                        for(const int64_t kvHeads : axes.kvHeads)
                        {
                            for(const int bias : axes.biasKinds)
                            {
                                for(const bool sink : {false, true})
                                {
                                    for(const bool dropout : {false, true})
                                    {
                                        SdpaGraphSpec spec;
                                        spec.batch = 1;
                                        spec.heads = axes.queryHeads;
                                        spec.kvHeads = kvHeads;
                                        spec.seqLenQ = seqLenQ;
                                        spec.seqLenKv = seqLenKv;
                                        spec.headDim = headDim;
                                        spec.dataType = dtype;
                                        spec.mask = mask;
                                        spec.scaleKind = axes.scaleKind;
                                        spec.stats = axes.stats;
                                        spec.withSink = sink;
                                        if(valueHeadDim != headDim)
                                        {
                                            spec.valueHeadDim = valueHeadDim;
                                        }
                                        if(dropout)
                                        {
                                            setDropout(spec, 0.1F);
                                        }
                                        setCensusBias(spec, bias, true);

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

// The axes of each engine's graph set. All three engines share the graph match
// (flydslSdpaRdnaGraphMatchesFor), whose checks on these axes are accept-or-decline, and a
// declined graph has no candidates; the kernel matchers decide which candidate set an accepted
// graph has, and each list below holds the values they tell apart.
//
// Mask kinds: the RDNA and decode kernel matches read the mask as the `causal` token alone
// (right bound >= 0, familyMatches), so NONE and one causal kind stand for all four kinds; the
// window bounds and the diagonal alignment travel to dispatch as tokens. The aiw kernel match
// reads whether any bound applies (needsMask) and, for padded or packed graphs only
// (maskServesEverySequence), which kind; the set has no padded or packed graph. NONE and one
// causal kind stand for all four there as well.
//
// K/V head counts: the prefill and aiw kernel matches see the head counts only through the grid
// (heads) and the graph match's divisibility check, which 8 over 2 and 8 over 8 both pass. The
// decode kernel match packs the GQA group into its row tile (decodeServes, decodeRowTiles), so
// it keeps both.
//
// Lengths: the prefill kernel match reads them only through the launch grid and the 32-bit extents
// of the K, V and bias slices (candidateGrid, kvSliceFits), none of which the set's lengths
// approach, so one pair stands for all. The aiw kernel match reads the key length through a bias
// whose rows must start on an 8-element boundary unless the object is key-strided
// (flydslSdpaAiwKernelMatches): one aligned and one unaligned key length. The decode kernel match
// reads the query length through its row-tile capacity ((Hq / Hkv) * Sq <= 16 vs > 16 in
// decodeServes); with Hq = 8 and Hkv in {2, 8}, Sq in {1, 4, 16} spans 1, 4, 16 and 64 rows.
//
// Bias kinds: the prefill and decode kernel matches read a bias as absent, or present in the
// query dtype or FLOAT (bias_q), so kinds 0 to 2 (the small census shapes fit decodeBiasFits for
// every bias layout); the aiw kernel match also reads whether the key axis is contiguous (kinds 3
// and 4 need a key-strided object), so aiw keeps all five.
const std::vector<std::pair<int64_t, int64_t>> DECODE_LENGTHS = {{1, 256}, {4, 256}, {16, 256}};
const std::vector<SdpaMask> CAUSAL_OR_NOT = {SdpaMask::NONE, SdpaMask::TOP_LEFT_CAUSAL};

const SweepAxes RDNA_AXES{
    {{256, 256}}, {2}, CAUSAL_OR_NOT, {0, 1, 2}, SdpaScale::ABSENT, 8, 512, SdpaStats::NONE, {}};
const SweepAxes AIW_AXES{{{256, 256}, {256, 252}},
                         {2},
                         CAUSAL_OR_NOT,
                         {0, 1, 2, 3, 4},
                         SdpaScale::ABSENT,
                         8,
                         512,
                         SdpaStats::NONE,
                         {}};
const SweepAxes DECODE_AXES{DECODE_LENGTHS,
                            {2, 8},
                            CAUSAL_OR_NOT,
                            {0, 1, 2},
                            SdpaScale::ABSENT,
                            8,
                            640,
                            SdpaStats::NONE,
                            {}};
// The concrete objects require baked scale, 1 <= Sq <= 16, and Skv >= 64.
const SweepAxes GFX1250_DECODE_AXES{{{1, 64}, {1, 101}, {1, 512}, {1, 32768}, {16, 256}},
                                    {2, 8},
                                    CAUSAL_OR_NOT,
                                    {0, 1, 2},
                                    SdpaScale::VALUE,
                                    8,
                                    512,
                                    SdpaStats::NONE,
                                    {}};
// Concrete gfx1250 broad catalog: spans generic dmax 64..512, MLA 576..1024 (maxHeadDim 1024),
// wide_transport (Sq >= 512), fp32_wmma, and direct_odd (odd widths with LSE stats).
const SweepAxes GFX1250_AXES{{{256, 256}, {512, 512}},
                             {2},
                             CAUSAL_OR_NOT,
                             {0, 1, 2},
                             SdpaScale::ABSENT,
                             8,
                             1024,
                             SdpaStats::LSE,
                             {59, 111, 203}};
// Concrete gfx1250 prefill catalog: GQA ratios {1, 4, 8, 16} against 16 query heads,
// single_kv_tile (Sq <= 64), aligned_causal (Sq == Skv multiple of 32), streaming bn64
// (Sq > 128), and carry_zero (Sq >= 16384 for ratios 1/4/8, any causal Sq for ratio 16).
const SweepAxes GFX1250_PREFILL_AXES{{{64, 64}, {256, 256}, {16384, 16384}},
                                     {16, 4, 2, 1},
                                     CAUSAL_OR_NOT,
                                     {0},
                                     SdpaScale::ABSENT,
                                     16,
                                     256,
                                     SdpaStats::LSE,
                                     {}};

/// The knob census of the three engines of the RDNA kernel family, which share one graph builder:
/// per arch, the candidates of every graph of the set have distinct knob tuples, as the plan
/// builder's enumeration requires. One suite per engine, because each registration pins its own
/// case-name set; the KnobTuples suffix places their census entries in the comprehensive tier
/// (HKP_PACK_test_categories_external.yaml).
TEST(TestFlydslSdpaRdnaKnobTuples, EveryGraphsCandidatesHaveDistinctKnobTuples)
{
    expectDistinctKnobTuplesForEveryGraph(FLYDSL_SDPA_RDNA, RDNA_AXES);
}

TEST(TestFlydslSdpaRdnaDecodeKnobTuples, EveryGraphsCandidatesHaveDistinctKnobTuples)
{
    const auto arch = hipdnn_data_sdk::utilities::getEnv("HIPDNN_TEST_EXPECTED_ARCH");
    expectDistinctKnobTuplesForEveryGraph(FLYDSL_SDPA_RDNA_DECODE,
                                          arch == "gfx1250" ? GFX1250_DECODE_AXES : DECODE_AXES);
}

TEST(TestFlydslSdpaAiwKnobTuples, EveryGraphsCandidatesHaveDistinctKnobTuples)
{
    expectDistinctKnobTuplesForEveryGraph(FLYDSL_SDPA_AIW, AIW_AXES);
}

TEST(TestFlydslSdpaGfx1250KnobTuples, EveryGraphsCandidatesHaveDistinctKnobTuples)
{
    expectDistinctKnobTuplesForEveryGraph(FLYDSL_SDPA_GFX1250, GFX1250_AXES);
}

TEST(TestFlydslSdpaGfx1250PrefillKnobTuples, EveryGraphsCandidatesHaveDistinctKnobTuples)
{
    expectDistinctKnobTuplesForEveryGraph(FLYDSL_SDPA_GFX1250_PREFILL, GFX1250_PREFILL_AXES);
}

} // namespace
} // namespace hip_kernel_provider::kernel_ingestor_engine

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_FLYDSL
