// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

// Redundant with the CMake gate on purpose: a future edit that puts this file back on
// an ungated source list then yields an empty translation unit rather than a suite that
// reads a staged shard nothing produced.
#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_FLYDSL)

#include <cstddef>
#include <cstdint>
#include <set>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include <hipdnn_plugin_sdk/ingestor/Descriptors.hpp>

#include "engines/kernel_ingestor_engine/packs/FlydslRmsNormTestGraphs.hpp"
#include "engines/kernel_ingestor_engine/packs/FlydslSdpaRdnaTestGraphs.hpp"

/**
 * @file TestFlydslSdpaAiwPacks.cpp
 * @brief A census of what hipkernel:flydsl_sdpa_aiw (AOTriton's FlyDSL gfx1201 kernel's engine)
 *        actually loads, read from the shard the census entry names.
 *
 * Belongs to the census binary for the reason TestFlydslSdpaRdnaPacks.cpp does: every case
 * opens by reading loadedSet(), none skips, and none touches a device. Registered with
 * hkp_register_census_tests() in src/tests/CMakeLists.txt, over the gfx12 shards only.
 */
namespace hip_kernel_provider::kernel_ingestor_engine
{
namespace
{

using namespace hipdnn_plugin_sdk::ingestor;
using namespace hip_kernel_provider::kernel_ingestor_engine::testing;

TEST(TestFlydslSdpaAiwPacks, IsOnePackWithAGraphMatchAndOneKernelScopedMatcher)
{
    const auto& set = loadedSet(FLYDSL_SDPA_AIW.engineName);

    EXPECT_EQ(distinctPackIdCount(set), 1U);
    EXPECT_EQ(set.engine.graphMatchNativeSymbol, FLYDSL_SDPA_AIW.graphMatcher);

    size_t graphScoped = 0;
    size_t kernelScoped = 0;
    for(const auto& matcher : set.matchers)
    {
        (matcher.scope == MatchScope::GRAPH ? graphScoped : kernelScoped) += 1;
    }
    EXPECT_EQ(graphScoped, 0U);
    EXPECT_EQ(kernelScoped, 1U);
}

TEST(TestFlydslSdpaAiwPacks, ShipsEveryVariantOnce)
{
    const auto& set = loadedSet(FLYDSL_SDPA_AIW.engineName);

    // dtype x head_dim x head_dim_v x masked x has_bias x bias_f32 x head_dim_max x has_sink x
    // has_dropout is the whole instance key; the schedule fields beside it are what the
    // kernel's tuning table chose for each.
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
    // A mask read one key at a time (bias_kstrided) is a build of its own beside its
    // contiguous twin (the same class key), so the uniqueness check counts those apart.
    std::set<std::tuple<std::string, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t>> strided;
    size_t kernels = 0;
    for(const auto& pack : set.packs)
    {
        for(const auto& kernel : pack.kernels)
        {
            const auto field = [&kernel](const char* name) {
                const auto* value = tryGetMetadataField<int64_t>(kernel.metadata, name);
                EXPECT_NE(value, nullptr) << kernel.name << " has no " << name;
                return value == nullptr ? int64_t{-1} : *value;
            };
            const auto* dtype
                = tryGetMetadataField<std::string>(kernel.metadata, FLYDSL_SDPA_RDNA_DTYPE_FIELD);
            ASSERT_NE(dtype, nullptr) << kernel.name;
            classes.emplace(*dtype,
                            field(FLYDSL_SDPA_RDNA_HEAD_DIM_FIELD),
                            field(FLYDSL_SDPA_RDNA_HEAD_DIM_V_FIELD),
                            field(FLYDSL_SDPA_RDNA_CAUSAL_FIELD),
                            field(FLYDSL_SDPA_RDNA_HAS_BIAS_FIELD),
                            field(FLYDSL_SDPA_AIW_BIAS_F32_FIELD),
                            field(FLYDSL_SDPA_RDNA_HEAD_DIM_MAX_FIELD),
                            field(FLYDSL_SDPA_RDNA_HAS_SINK_FIELD),
                            field(FLYDSL_SDPA_AIW_HAS_DROPOUT_FIELD));
            if(field(FLYDSL_SDPA_AIW_BIAS_KSTRIDED_FIELD) == 1)
            {
                strided.emplace(*dtype,
                                field(FLYDSL_SDPA_RDNA_HEAD_DIM_FIELD),
                                field(FLYDSL_SDPA_RDNA_CAUSAL_FIELD),
                                field(FLYDSL_SDPA_AIW_BIAS_F32_FIELD),
                                field(FLYDSL_SDPA_RDNA_HEAD_DIM_MAX_FIELD),
                                field(FLYDSL_SDPA_RDNA_HAS_SINK_FIELD),
                                field(FLYDSL_SDPA_AIW_HAS_DROPOUT_FIELD));
            }
            EXPECT_GT(field(FLYDSL_SDPA_RDNA_BLOCK_M_FIELD), 0) << kernel.name;
            EXPECT_GT(field(FLYDSL_SDPA_AIW_BLOCK_THREADS_FIELD), 0) << kernel.name;
            ++kernels;

            EXPECT_EQ(kernel.source.kind, KernelSourceKind::KPACK) << kernel.name;
            EXPECT_FALSE(kernel.source.symbol.empty()) << kernel.name;
            EXPECT_FALSE(kernel.source.sha256.empty()) << kernel.name;
        }
    }

    EXPECT_EQ(kernels, classes.size() + strided.size() + 2U) << "two objects claim one class";
    for(const char* dtype : {"bf16", "f16"})
    {
        for(const int64_t masked : {0, 1})
        {
            for(const int64_t headDim : {32, 64, 128, 256})
            {
                for(const auto& [hasBias, f32] :
                    {std::pair<int64_t, int64_t>{0, 0}, {1, 0}, {1, 1}})
                {
                    EXPECT_EQ(classes.count(
                                  {dtype, headDim, headDim, masked, hasBias, f32, headDim, 0, 0}),
                              1U)
                        << dtype << " head_dim=" << headDim << " masked=" << masked
                        << " bias=" << hasBias << " f32=" << f32;
                }
            }
            EXPECT_EQ(classes.count({dtype, 80, 80, masked, 0, 0, 80, 0, 0}), 1U)
                << dtype << " head_dim=80 masked=" << masked;
            EXPECT_EQ(classes.count({dtype, 0, 0, masked, 0, 0, 80, 0, 0}), 1U)
                << dtype << " padded tier 80 masked=" << masked;
            // Sinks: plain, with a mask in Q's dtype and with an f32 one.
            for(const int64_t headDim : {64, 128})
            {
                for(const auto& [hasBias, f32] :
                    {std::pair<int64_t, int64_t>{0, 0}, {1, 0}, {1, 1}})
                {
                    EXPECT_EQ(classes.count(
                                  {dtype, headDim, headDim, masked, hasBias, f32, headDim, 1, 0}),
                              1U)
                        << dtype << " sink head_dim=" << headDim << " masked=" << masked
                        << " bias=" << hasBias << " f32=" << f32;
                }
            }
            // Dropout twins: the exact head dims, no sink; without a mask, with one in Q's
            // dtype and with an f32 one.
            for(const int64_t headDim : {64, 128, 256})
            {
                for(const auto& [hasBias, f32] :
                    {std::pair<int64_t, int64_t>{0, 0}, {1, 0}, {1, 1}})
                {
                    EXPECT_EQ(classes.count(
                                  {dtype, headDim, headDim, masked, hasBias, f32, headDim, 0, 1}),
                              1U)
                        << dtype << " dropout head_dim=" << headDim << " masked=" << masked
                        << " bias=" << hasBias << " f32=" << f32;
                }
            }
            // Dropout on the padded tiers: 96 and AOTriton's widths past 128 (160 and 224;
            // 192 on the 224 tier), without a mask, with one in Q's dtype and with an f32 one.
            for(const int64_t tier : {96, 160, 224})
            {
                for(const auto& [hasBias, f32] :
                    {std::pair<int64_t, int64_t>{0, 0}, {1, 0}, {1, 1}})
                {
                    EXPECT_EQ(classes.count({dtype, 0, 0, masked, hasBias, f32, tier, 0, 1}), 1U)
                        << dtype << " padded dropout tier " << tier << " masked=" << masked
                        << " bias=" << hasBias << " f32=" << f32;
                }
            }
            EXPECT_EQ(classes.count({dtype, 192, 128, masked, 0, 0, 192, 0, 0}), 1U)
                << dtype << " MLA masked=" << masked;
            // Padded tiers: plain, with a mask in Q's dtype and with an f32 one; 384 and 512
            // serve the head dims past 256.
            for(const int64_t tier : {64, 96, 128, 160, 224, 256, 384, 512})
            {
                for(const auto& [hasBias, f32] :
                    {std::pair<int64_t, int64_t>{0, 0}, {1, 0}, {1, 1}})
                {
                    EXPECT_EQ(classes.count({dtype, 0, 0, masked, hasBias, f32, tier, 0, 0}), 1U)
                        << dtype << " padded tier " << tier << " masked=" << masked
                        << " bias=" << hasBias << " f32=" << f32;
                }
            }
        }
    }
}

TEST(TestFlydslSdpaAiwPacks, EveryKernelDeclaresTheFiftyEightSlotSignature)
{
    const auto& set = loadedSet(FLYDSL_SDPA_AIW.engineName);

    // Q, K, V, B, O, LSE and four varlen pointers; six i32; two dropout pointers, an i64 and
    // two more pointers; an i32, an f32, four i32, the f32 scale; fifteen i64 strides; SINK,
    // its i64 stride, the mask's i64 key stride, num_head_v (i32) and the LSE's three i64
    // strides; then V, O, LSE ragged-offset pointers and five i64 per-operand offset
    // multipliers -- each at the next offset its size aligns to.
    std::vector<std::pair<std::string, uint32_t>> kinds;
    const auto add = [&kinds](const char* kind, uint32_t size, int count) {
        for(int i = 0; i < count; ++i)
        {
            kinds.emplace_back(kind, size);
        }
    };
    add("global_buffer", 8, 10);
    add("by_value", 4, 6);
    add("global_buffer", 8, 2);
    add("by_value", 8, 1);
    add("global_buffer", 8, 2);
    add("by_value", 4, 7);
    add("by_value", 8, 15);
    add("global_buffer", 8, 1);
    add("by_value", 8, 2);
    add("by_value", 4, 1);
    add("by_value", 8, 3);
    add("global_buffer", 8, 3);
    add("by_value", 8, 5);
    ASSERT_EQ(kinds.size(), 58U);
    std::vector<uint32_t> offsets;
    uint32_t offset = 0;
    for(const auto& [kind, size] : kinds)
    {
        offset = (offset + size - 1) / size * size;
        offsets.push_back(offset);
        offset += size;
    }

    size_t checked = 0;
    for(const auto& pack : set.packs)
    {
        for(const auto& kernel : pack.kernels)
        {
            ASSERT_EQ(kernel.source.signature.size(), kinds.size()) << kernel.name;
            for(size_t slot = 0; slot < kinds.size(); ++slot)
            {
                const auto& argument = kernel.source.signature[slot];
                EXPECT_EQ(argument.kind, kinds[slot].first) << kernel.name << " slot " << slot;
                EXPECT_EQ(argument.size, kinds[slot].second) << kernel.name << " slot " << slot;
                EXPECT_EQ(argument.offset, offsets[slot]) << kernel.name << " slot " << slot;
            }
            ++checked;
        }
    }
    EXPECT_GT(checked, 0U);
}

TEST(TestFlydslSdpaAiwPacks, RanksNarrowerTiersAboveWiderPreferredTiles)
{
    const auto& set = loadedSet(FLYDSL_SDPA_AIW.engineName);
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
    const KernelDescriptor* d80 = nullptr;
    const KernelDescriptor* dmax64 = nullptr;
    const KernelDescriptor* dmax80Pref = nullptr;
    const KernelDescriptor* dmax80Default = nullptr;

    for(const auto& pack : set.packs)
    {
        for(const auto& kernel : pack.kernels)
        {
            const auto dtype = strField(kernel, FLYDSL_SDPA_RDNA_DTYPE_FIELD);
            const auto causal = intField(kernel, FLYDSL_SDPA_RDNA_CAUSAL_FIELD);
            const auto hasBias = intField(kernel, FLYDSL_SDPA_RDNA_HAS_BIAS_FIELD);
            const auto hasSink = intField(kernel, FLYDSL_SDPA_RDNA_HAS_SINK_FIELD);
            const auto hasDropout = intField(kernel, FLYDSL_SDPA_AIW_HAS_DROPOUT_FIELD);
            const auto headDim = intField(kernel, FLYDSL_SDPA_RDNA_HEAD_DIM_FIELD);
            const auto headDimV = intField(kernel, FLYDSL_SDPA_RDNA_HEAD_DIM_V_FIELD);
            const auto headDimMax = intField(kernel, FLYDSL_SDPA_RDNA_HEAD_DIM_MAX_FIELD);
            const auto preferFeature = strField(kernel, "prefer_feature");
            if(dtype != "bf16" || causal != 0 || hasBias != 0 || hasSink != 0 || hasDropout != 0
               || headDim != headDimV)
            {
                continue;
            }
            if(headDim == 32)
            {
                d32 = &kernel;
            }
            else if(headDim == 64)
            {
                d64 = &kernel;
            }
            else if(headDim == 80)
            {
                d80 = &kernel;
            }
            else if(headDim == 0 && headDimMax == 64)
            {
                dmax64 = &kernel;
            }
            else if(headDim == 0 && headDimMax == 80)
            {
                if(preferFeature != "none" && !preferFeature.empty())
                {
                    dmax80Pref = &kernel;
                }
                else
                {
                    dmax80Default = &kernel;
                }
            }
        }
    }

    ASSERT_NE(d32, nullptr);
    ASSERT_NE(d64, nullptr);
    ASSERT_NE(d80, nullptr);
    ASSERT_NE(dmax64, nullptr);
    ASSERT_NE(dmax80Pref, nullptr);
    ASSERT_NE(dmax80Default, nullptr);

    const auto scoreAt = [](int64_t headDim, int64_t seqLenQ, const KernelDescriptor& kernel) {
        SdpaGraphSpec spec;
        spec.headDim = headDim;
        spec.seqLenQ = seqLenQ;
        spec.seqLenKv = 128;
        const GraphFixture fixture(buildFlydslSdpaRdnaGraph(spec));
        const auto bound = matchesGraph(FLYDSL_SDPA_AIW, fixture.context());
        EXPECT_TRUE(bound.has_value());
        KernelDefinition def;
        def.kernelId = kernel.id;
        def.name = kernel.name;
        def.priority = kernel.priority;
        def.metadata = kernel.metadata;
        return scoreKernel(FLYDSL_SDPA_AIW, fixture.context(), def, *bound);
    };

    EXPECT_GT(scoreAt(32, 16, *d32), scoreAt(32, 16, *dmax80Pref));
    EXPECT_GT(scoreAt(64, 16, *d64), scoreAt(64, 16, *dmax80Pref));
    EXPECT_GT(scoreAt(80, 16, *d80), scoreAt(80, 16, *dmax80Pref));
    EXPECT_GT(scoreAt(48, 16, *dmax64), scoreAt(48, 16, *dmax80Pref));
    EXPECT_GT(scoreAt(72, 16, *dmax80Pref), scoreAt(72, 16, *dmax80Default));
}

} // namespace
} // namespace hip_kernel_provider::kernel_ingestor_engine

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_FLYDSL
