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
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include <gtest/gtest.h>

#include <hipdnn_data_sdk/utilities/PlatformUtils.hpp>
#include <hipdnn_plugin_sdk/ingestor/Descriptors.hpp>
#include <hipdnn_plugin_sdk/ingestor/KernelDefinition.hpp>
#include <hipdnn_plugin_sdk/ingestor/MatchContext.hpp>

#include "engines/kernel_ingestor_engine/packs/FlydslSdpaObjectTestSupport.hpp"
#include "engines/kernel_ingestor_engine/packs/FlydslSdpaRdnaTestGraphs.hpp"
#include "engines/kernel_ingestor_engine/packs/IngestorPackTestSupport.hpp"

/**
 * @file TestFlydslSdpaCdnaPacks.cpp
 * @brief A census of what the three CDNA SDPA engines actually load, read from the shards the
 *        census entries name rather than from anything built in-process.
 *
 * One kernel family per engine: the generic MFMA kernel's prefill objects
 * (hipkernel:flydsl_sdpa_cdna), gfx950's dual-wave kernel (..._cdna_dualwave) and the
 * generic kernel's split-KV decode objects (..._cdna_decode). One suite each, over the
 * shared checks below. The knob-tuple sweep of each engine is a suite of its own
 * (Test<Engine>KnobTuples): the generic sweep runs 15-25 s per arch and every such suite
 * follows it by the shared KnobTuples suffix, so HKP_PACK_test_categories_external.yaml
 * places those census entries in the standard tier and keeps the other census entries in quick.
 *
 * Every case opens by reading loadedSet(), none skips, and none touches a device, so an
 * empty shard fails here instead of passing silently. The seam suites -- matchers, bindings
 * and the real launches -- are in TestFlydslSdpaCdnaEngine.cpp.
 *
 * Registered with hkp_register_census_tests() in src/tests/CMakeLists.txt, each suite over
 * the architectures its engine's objects ship for.
 */
namespace hip_kernel_provider::kernel_ingestor_engine
{
namespace
{

using namespace hipdnn_plugin_sdk::ingestor;
using namespace hip_kernel_provider::kernel_ingestor_engine::testing;

/// A metadata field of type @p T, or nullptr when absent or of another type.
template <typename T>
const T* tryGetMetadataField(const MetadataValues& values, const char* field)
{
    const auto it = values.find(std::string(field));
    return it == values.end() ? nullptr : std::get_if<T>(&it->second);
}

/// One tensor parameter: a pointer and FlyDSL's 40-byte rank-4 dynamic layout.
constexpr uint32_t POINTER_BYTES = 8;
constexpr uint32_t LAYOUT_BYTES = 40;
constexpr uint32_t I32_BYTES = 4;

/// One engine's contract, and the knobs its family does not carry because they hold one
/// value across it (`_instances.SDPA_CDNA_FAMILY_CONSTANTS`).
struct CdnaEngine
{
    const char* name;
    const char* graphMatcher;
    bool dualwave;
    std::map<std::string, int64_t> constants;
};

const CdnaEngine GENERIC{"hipkernel:flydsl_sdpa_cdna",
                         "hipkernel.flydsl_sdpa_cdna.graph_match",
                         false,
                         {{"any_diagonal", 1}, {"split_kv", 0}, {"pack_gqa", 0}}};
const CdnaEngine DUALWAVE{"hipkernel:flydsl_sdpa_cdna_dualwave",
                          "hipkernel.flydsl_sdpa_cdna_dualwave.graph_match",
                          true,
                          {{"kv_align", 0},
                           {"dv_split", 1},
                           {"split_kv", 0},
                           {"pack_gqa", 0},
                           {"bias_kstrided", 0},
                           {"has_dropout", 0},
                           {"v_mask", 0}}};
const CdnaEngine DECODE{"hipkernel:flydsl_sdpa_cdna_decode",
                        "hipkernel.flydsl_sdpa_cdna_decode.graph_match",
                        false,
                        {{"any_diagonal", 1},
                         {"kv_align", 0},
                         {"split_kv", 1},
                         {"pack_gqa", 1},
                         {"bias_kstrided", 0},
                         {"has_dropout", 0},
                         {"v_mask", 0}}};

void expectOnePackWithAGraphMatchAndOneKernelScopedMatcher(const CdnaEngine& engine)
{
    const auto& set = loadedSet(engine.name);

    EXPECT_EQ(distinctPackIdCount(set), 1U);
    EXPECT_EQ(set.engine.graphMatchNativeSymbol, engine.graphMatcher);

    size_t graphScoped = 0;
    size_t kernelScoped = 0;
    for(const auto& matcher : set.matchers)
    {
        (matcher.scope == MatchScope::GRAPH ? graphScoped : kernelScoped) += 1;
    }
    EXPECT_EQ(graphScoped, 0U);
    EXPECT_EQ(kernelScoped, 1U);
}

/// Every object built once, and per graph class one serve-all object -- one taking any key
/// length and any diagonal -- that outranks the rest, so the untuned pick never depends on a
/// key length or a diagonal and every other object is a measured companion below it.
void expectUniqueObjectsAndOneTopServeAllPerClass(const CdnaEngine& engine)
{
    const auto& set = loadedSet(engine.name);

    // Everything an object was built with, in one string: a duplicate would make the choice
    // between two objects an accident of ids.
    std::set<std::string> builds;
    // Per graph class -- (dtype, head_dim, head_dim_v, causal, has_bias, has_sink,
    // has_dropout, v_mask) -- the priorities of the objects that serve every shape of it. A
    // pair bucket (v_mask) serves only graphs whose two head dims differ, a class of its own.
    using ClassKey
        = std::tuple<std::string, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t>;
    std::map<ClassKey, std::vector<int64_t>> serveAll;
    const std::set<std::string> features = {"none", "rows", "seq_q"};
    size_t kernels = 0;
    for(const auto& pack : set.packs)
    {
        for(const auto& kernel : pack.kernels)
        {
            const auto field = [&](const char* name) {
                const auto constant = engine.constants.find(name);
                if(constant != engine.constants.end())
                {
                    EXPECT_EQ(kernel.metadata.count(name), 0U)
                        << kernel.name << " carries " << name << ", its family's constant";
                    return constant->second;
                }
                const auto* value = tryGetMetadataField<int64_t>(kernel.metadata, name);
                EXPECT_NE(value, nullptr) << kernel.name << " has no " << name;
                return value == nullptr ? int64_t{-1} : *value;
            };
            const auto* dtype = tryGetMetadataField<std::string>(kernel.metadata, "dtype");
            ASSERT_NE(dtype, nullptr) << kernel.name;
            EXPECT_EQ(kernel.metadata.count("kernel"), 0U)
                << kernel.name << ": an engine is one kernel family, so it needs no kernel knob";
            const auto* feature
                = tryGetMetadataField<std::string>(kernel.metadata, "prefer_feature");
            if(feature != nullptr)
            {
                EXPECT_EQ(features.count(*feature), 1U) << kernel.name << ": " << *feature;
            }

            std::ostringstream build;
            for(const auto& [key, value] : kernel.metadata)
            {
                build << key << '=';
                std::visit(
                    [&build](const auto& v) {
                        if constexpr(std::is_same_v<std::decay_t<decltype(v)>,
                                                    std::vector<int64_t>>)
                        {
                            for(const auto element : v)
                            {
                                build << element << ',';
                            }
                        }
                        else
                        {
                            build << v;
                        }
                    },
                    value);
                build << ';';
            }
            builds.insert(build.str());

            const auto classKey = std::make_tuple(*dtype,
                                                  field("head_dim"),
                                                  field("head_dim_v"),
                                                  field("causal"),
                                                  field("has_bias"),
                                                  field("has_sink"),
                                                  field("has_dropout"),
                                                  field("v_mask"));
            // Every class, so one whose objects all need an aligned key length (or offset 0)
            // is caught for having no object that serves any graph of it.
            serveAll[classKey];
            if(field("kv_align") == 0 && field("any_diagonal") == 1)
            {
                serveAll[classKey].push_back(static_cast<int64_t>(kernel.priority));
            }
            ++kernels;

            EXPECT_EQ(kernel.source.kind, KernelSourceKind::KPACK) << kernel.name;
            EXPECT_FALSE(kernel.source.symbol.empty()) << kernel.name;
            EXPECT_FALSE(kernel.source.sha256.empty()) << kernel.name;
        }
    }
    EXPECT_GT(kernels, 0U);
    EXPECT_EQ(kernels, builds.size()) << "two objects share one build";
    for(const auto& [key, priorities] : serveAll)
    {
        if(priorities.empty())
        {
            ADD_FAILURE() << std::get<0>(key) << " head_dim " << std::get<1>(key) << "/"
                          << std::get<2>(key) << " causal " << std::get<3>(key) << " bias "
                          << std::get<4>(key) << " sink " << std::get<5>(key) << " dropout "
                          << std::get<6>(key) << " v_mask " << std::get<7>(key)
                          << ": no object serves any key length and diagonal";
            continue;
        }
        const auto top = *std::max_element(priorities.begin(), priorities.end());
        EXPECT_EQ(std::count(priorities.begin(), priorities.end(), top), 1)
            << std::get<0>(key) << " head_dim " << std::get<1>(key) << "/" << std::get<2>(key)
            << " causal " << std::get<3>(key) << " bias " << std::get<4>(key) << " sink "
            << std::get<5>(key) << " dropout " << std::get<6>(key) << " v_mask " << std::get<7>(key)
            << ": two serve-all objects tie at the top";
    }
}

/// Dual-wave: 12 tensors, then 8 i32, the f32 scale, the two head counts, lse_on,
/// diag_offset, seven operand strides, two bias strides, window_lo, three V strides,
/// sink_stride, sink_on, three LSE strides, and varlen_flags. Generic (prefill and decode
/// alike): 5 tensors, 2 i32, 3 tensors, then 1 i32, the f32 scale, the two head counts, the
/// two token strides, lse_on, diag_offset and the same seven strides, the window, the bias,
/// its three strides, V's three strides and the Q/K head dim, then the split workspace's two
/// tensors and the split count, then the sink tensor, its head stride and the sink switch,
/// then the LSE's three strides, then the bias's key stride and f32 switch (vendored-kernel
/// modification 31), then four tensors (Q/K row offsets, dropout seed and offset) and four
/// scalars (the offset's two by-value words, the keep threshold, the scale; modification 32),
/// then V's own group size, Hq / Hv (modification 42), then three per-operand row-offset
/// tensors (V, O, LSE) and five per-operand offset multipliers (Q, K, V, O, LSE). Every
/// scalar slot is 4 bytes.
void expectEveryKernelDeclaresItsFamilysSignature(const CdnaEngine& engine)
{
    const auto& set = loadedSet(engine.name);

    using Slot = std::pair<std::string, uint32_t>;
    std::vector<Slot> slots;
    const auto tensors = [&slots](int count) {
        for(int i = 0; i < count; ++i)
        {
            slots.emplace_back("global_buffer", POINTER_BYTES);
            slots.emplace_back("by_value", LAYOUT_BYTES);
        }
    };
    const auto scalars = [&slots](int count) {
        for(int i = 0; i < count; ++i)
        {
            slots.emplace_back("by_value", I32_BYTES);
        }
    };
    if(engine.dualwave)
    {
        tensors(12);
        scalars(32);
    }
    else
    {
        tensors(5);
        scalars(2);
        tensors(3);
        scalars(16);
        tensors(1);
        scalars(7);
        tensors(2);
        scalars(1);
        tensors(1);
        scalars(2);
        scalars(3);
        scalars(2);
        tensors(4);
        scalars(4);
        scalars(1);
        tensors(3);
        scalars(5);
    }

    size_t checked = 0;
    for(const auto& pack : set.packs)
    {
        for(const auto& kernel : pack.kernels)
        {
            const auto& signature = kernel.source.signature;
            ASSERT_EQ(signature.size(), slots.size()) << kernel.name;
            for(size_t i = 0; i < slots.size(); ++i)
            {
                EXPECT_EQ(signature[i].kind, slots[i].first) << kernel.name << " argument " << i;
                EXPECT_EQ(signature[i].size, slots[i].second) << kernel.name << " argument " << i;
            }
            ++checked;
        }
    }
    EXPECT_GT(checked, 0U);
}

/// The engine's UED authors `numerical_notes: []`, the claim that no note applies: the engine
/// is run-to-run deterministic. An absent key states nothing, so a lost key fails here.
void expectAnExplicitEmptyNumericalNoteList(const CdnaEngine& engine)
{
    const auto& set = loadedSet(engine.name);

    ASSERT_TRUE(set.engine.numericalNotes.has_value());
    EXPECT_TRUE(set.engine.numericalNotes->empty());
}

/// The matchers and scorer of the generic engine, restated rather than shared with the pack
/// so a rename on either side fails here.
constexpr PackSymbols GENERIC_MATCHERS{"hipkernel:flydsl_sdpa_cdna",
                                       "hipkernel.flydsl_sdpa_cdna.graph_match",
                                       "",
                                       "hipkernel.flydsl_sdpa_cdna.kernel_match",
                                       "hipkernel.flydsl_sdpa_cdna.score",
                                       "",
                                       "",
                                       "",
                                       ""};
constexpr PackSymbols DUALWAVE_MATCHERS{"hipkernel:flydsl_sdpa_cdna_dualwave",
                                        "hipkernel.flydsl_sdpa_cdna_dualwave.graph_match",
                                        "",
                                        "hipkernel.flydsl_sdpa_cdna_dualwave.kernel_match",
                                        "",
                                        "",
                                        "",
                                        "",
                                        ""};
constexpr PackSymbols DECODE_MATCHERS{"hipkernel:flydsl_sdpa_cdna_decode",
                                      "hipkernel.flydsl_sdpa_cdna_decode.graph_match",
                                      "",
                                      "hipkernel.flydsl_sdpa_cdna_decode.kernel_match",
                                      "",
                                      "",
                                      "",
                                      "",
                                      ""};

/// Graph-set axes per CDNA engine: each engine lists only the values familyKernelMatches()
/// branches on for that family so the sweep exercises every distinct candidate set without
/// redundant Cartesian combinations.
struct CdnaSweepAxes
{
    std::vector<std::pair<const char*, hipdnn_flatbuffers_sdk::data_objects::DataType>> dtypes;
    std::vector<SdpaMask> masks;
    std::vector<std::pair<int64_t, int64_t>> lengths;
    std::vector<int> biasKinds;
    std::vector<bool> sinks;
    std::vector<bool> dropouts;
};

const CdnaSweepAxes GENERIC_AXES{
    {{"f16", hipdnn_flatbuffers_sdk::data_objects::DataType::HALF},
     {"bf16", hipdnn_flatbuffers_sdk::data_objects::DataType::BFLOAT16},
     {"f32", hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT}},
    // Generic prefill fixes any_diagonal = 1 and reads the mask as CAUSAL_TOKEN alone.
    {SdpaMask::NONE, SdpaMask::TOP_LEFT_CAUSAL},
    // kv_align (0 vs 64) and biasVectorized (Skv % 8 == 0 vs != 0).
    {{256, 256}, {256, 252}},
    // 0 none, 1 packed query-dtype (vectorized at aligned 16-bit Skv), 2 FLOAT (strided).
    {0, 1, 2},
    {false, true},
    {false, true}};

const CdnaSweepAxes DUALWAVE_AXES{
    // Dual-wave declines f32 and dropout; distinguishes any_diagonal (diagOffset == 0 vs != 0) and sink.
    {{"f16", hipdnn_flatbuffers_sdk::data_objects::DataType::HALF},
     {"bf16", hipdnn_flatbuffers_sdk::data_objects::DataType::BFLOAT16}},
    {SdpaMask::NONE, SdpaMask::TOP_LEFT_CAUSAL, SdpaMask::BOTTOM_RIGHT_CAUSAL},
    {{256, 256}, {128, 256}},
    {0, 1},
    {false, true},
    {false}};

const CdnaSweepAxes DECODE_AXES{
    // Split-KV decode declines f32 and dropout; distinguishes kv_align and causal (Sq <= Skv).
    {{"f16", hipdnn_flatbuffers_sdk::data_objects::DataType::HALF},
     {"bf16", hipdnn_flatbuffers_sdk::data_objects::DataType::BFLOAT16}},
    {SdpaMask::NONE, SdpaMask::TOP_LEFT_CAUSAL},
    {{256, 256}, {256, 252}},
    {0, 1},
    {false, true},
    {false}};

/// Per engine and census arch, every pair of candidates (the kernels the engine's graph and
/// kernel matchers both admit) of one graph has distinct values of the UED's knobs; and every
/// kernel of the shard is a candidate of some graph, so the sweep leaves no object unchecked.
/// Sweeps the head dims of a seed ladder and the shipped objects (±8, up to 1024), V head dims
/// equal to Q/K or {32, 64, 128, 256, 512}, and each engine's @p axes.
void expectDistinctKnobTuplesForEveryGraph(const CdnaEngine& engine,
                                           const PackSymbols& matchers,
                                           const CdnaSweepAxes& axes)
{
    const auto arch = hipdnn_data_sdk::utilities::getEnv("HIPDNN_TEST_EXPECTED_ARCH");
    ASSERT_FALSE(arch.empty())
        << "HIPDNN_TEST_EXPECTED_ARCH is unset, so this census has no arch to match on; the "
           "architecture is supplied by the census entry.";
    const auto& set = loadedSet(engine.name);

    // The definitions the engine's matchers read; the vector is complete before any pointer into it.
    std::vector<KernelDefinition> definitions;
    std::set<int64_t> headDims = {16, 32, 64, 128, 256};
    for(const auto& pack : set.packs)
    {
        for(const auto& kernel : pack.kernels)
        {
            const auto& definition = definitions.emplace_back(definitionOf(pack, kernel));
            for(const char* field : {"head_dim", "head_dim_v"})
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
    headDims.erase(headDims.begin(), headDims.upper_bound(0));
    headDims.erase(headDims.upper_bound(1024), headDims.end());

    auto properties = testDeviceProperties();
    properties.gcnArchName = arch;
    properties.multiProcessorCount = 64;

    // Resolved once: each lookup copies the registered function and builds its name string.
    const auto graphMatch = graphMatcher(matchers);
    const auto kernelMatch = kernelMatcher(matchers);

    std::set<std::vector<const KernelDefinition*>> seen;
    std::set<const KernelDefinition*> reached;
    std::set<std::string> failures;
    size_t checked = 0;
    for(const auto& [dtypeName, dtype] : axes.dtypes)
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
                        for(const int bias : axes.biasKinds)
                        {
                            for(const bool sink : axes.sinks)
                            {
                                for(const bool dropout : axes.dropouts)
                                {
                                    SdpaGraphSpec spec;
                                    spec.batch = 1;
                                    spec.heads = 8;
                                    spec.kvHeads = 2;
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
                                              << valueHeadDim << " mask " << static_cast<int>(mask)
                                              << " Sq/Skv " << seqLenQ << "/" << seqLenKv
                                              << " bias " << bias << " sink " << sink << " dropout "
                                              << dropout << ": " << *pair;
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
    EXPECT_GT(checked, 0U) << "no graph of the set is served by " << engine.name << " on " << arch;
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
                                  << " distinct candidate sets of " << engine.name << " on " << arch
                                  << " have two candidates with one knob tuple; first:"
                                  << report.str();
}

TEST(TestFlydslSdpaCdnaPacks, IsOnePackWithAGraphMatchAndOneKernelScopedMatcher)
{
    expectOnePackWithAGraphMatchAndOneKernelScopedMatcher(GENERIC);
}

TEST(TestFlydslSdpaCdnaPacks, ShipsUniqueObjectsAndOneTopServeAllPerClass)
{
    expectUniqueObjectsAndOneTopServeAllPerClass(GENERIC);
}

/// The exact-f32 objects (vendored-kernel modification 35) on every arch, on the generic kernel
/// only, each causal and not: the plain buckets up to 64, 128 and 256 (and on gfx942 and gfx90a
/// head_dim 256 exactly, both splitting O's columns there); every bucket's builds with dropout,
/// a bias read one key at a time, and both (AOTriton's fp32 suite); and the pair buckets
/// (`v_mask == 1`) at 64 and 128. No sink.
TEST(TestFlydslSdpaCdnaPacks, ShipsTheF32Objects)
{
    const auto& set = loadedSet(GENERIC.name);
    using Class = std::tuple<int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t>;
    std::map<std::string, std::multiset<Class>> classes;
    for(const auto& pack : set.packs)
    {
        for(const auto& kernel : pack.kernels)
        {
            const auto* dtype = tryGetMetadataField<std::string>(kernel.metadata, "dtype");
            ASSERT_NE(dtype, nullptr) << kernel.name;
            if(*dtype != "f32")
            {
                continue;
            }
            const auto value = [&kernel](const char* name) {
                const auto* field = tryGetMetadataField<int64_t>(kernel.metadata, name);
                return field == nullptr ? int64_t{-1} : *field;
            };
            EXPECT_EQ(value("has_sink"), 0) << kernel.name;
            EXPECT_EQ(value("head_dim_v"), value("head_dim")) << kernel.name;
            const auto& arches = kernel.arch.empty() ? pack.arch : kernel.arch;
            for(const auto& arch : arches)
            {
                classes[arch].emplace(value("head_dim"),
                                      value("qk_mask"),
                                      value("v_mask"),
                                      value("causal"),
                                      value("has_dropout"),
                                      value("has_bias"),
                                      value("bias_kstrided"));
            }
        }
    }
    ASSERT_FALSE(classes.empty()) << "no f32 object loaded";
    for(const auto& [arch, shipped] : classes)
    {
        std::multiset<Class> expected;
        for(const int64_t causal : {0, 1})
        {
            for(const int64_t bucket : {64, 128, 256})
            {
                for(const auto& [dropout, kstrided] :
                    {std::pair<int64_t, int64_t>{0, 0}, {1, 0}, {0, 1}, {1, 1}})
                {
                    expected.emplace(bucket, 1, 0, causal, dropout, kstrided, kstrided);
                }
            }
            for(const int64_t bucket : {64, 128})
            {
                expected.emplace(bucket, 1, 1, causal, 0, 0, 0);
            }
            for(const auto& [hasBias, kstrided] :
                {std::pair<int64_t, int64_t>{0, 0}, {1, 0}, {1, 1}})
            {
                expected.emplace(32, 0, 0, causal, 0, hasBias, kstrided);
            }
            for(const auto& [hasBias, kstrided] : {std::pair<int64_t, int64_t>{0, 0}, {1, 0}})
            {
                expected.emplace(64, 0, 0, causal, 0, hasBias, kstrided);
            }
            if(arch != "gfx950")
            {
                expected.emplace(256, 0, 0, causal, 0, 0, 0);
            }
        }
        EXPECT_EQ(shipped, expected) << arch;
    }
}

/// Among the generic kernel's bucket objects (qk_mask, V following Q/K, no bias or sink) of
/// one arch, dtype and causal flag, each width's default outranks every wider width's, and
/// its companions rank below every width's default: a graph several buckets serve gets the
/// narrowest, which does the least wasted matrix work, unless autotune measures otherwise.
TEST(TestFlydslSdpaCdnaPacks, RanksTheNarrowerBucketFirst)
{
    const auto& set = loadedSet(GENERIC.name);
    using Key = std::tuple<std::string, std::string, int64_t>;
    std::map<Key, std::map<int64_t, std::vector<int64_t>>> byWidth;
    for(const auto& pack : set.packs)
    {
        for(const auto& kernel : pack.kernels)
        {
            const auto value = [&kernel](const char* name) {
                const auto* field = tryGetMetadataField<int64_t>(kernel.metadata, name);
                return field == nullptr ? int64_t{-1} : *field;
            };
            const auto headDim = value("head_dim");
            if(value("qk_mask") != 1 || value("head_dim_v") != headDim || value("has_bias") != 0
               || value("has_sink") != 0 || value("v_mask") != 0)
            {
                continue;
            }
            const auto* dtype = tryGetMetadataField<std::string>(kernel.metadata, "dtype");
            ASSERT_NE(dtype, nullptr) << kernel.name;
            const auto& arches = kernel.arch.empty() ? pack.arch : kernel.arch;
            for(const auto& arch : arches)
            {
                byWidth[{arch, *dtype, value("causal")}][headDim].push_back(
                    static_cast<int64_t>(kernel.priority));
            }
        }
    }
    for(const auto& [key, widths] : byWidth)
    {
        int64_t lowestDefault = std::numeric_limits<int64_t>::max();
        int64_t highestCompanion = std::numeric_limits<int64_t>::min();
        int64_t previous = std::numeric_limits<int64_t>::max();
        for(const auto& [width, priorities] : widths) // ascending width
        {
            const auto top = *std::max_element(priorities.begin(), priorities.end());
            EXPECT_LT(top, previous)
                << std::get<0>(key) << " " << std::get<1>(key) << " causal " << std::get<2>(key)
                << ": bucket " << width << " does not rank below the narrower one";
            previous = top;
            lowestDefault = std::min(lowestDefault, top);
            for(const auto priority : priorities)
            {
                if(priority != top)
                {
                    highestCompanion = std::max(highestCompanion, priority);
                }
            }
        }
        EXPECT_LT(highestCompanion, lowestDefault)
            << std::get<0>(key) << " " << std::get<1>(key) << " causal " << std::get<2>(key)
            << ": a bucket companion outranks a bucket default";
    }
}

/// Short-query companions (bm=32, prefer seq_q < 33) win at Sq = 16, while each class's
/// non-bm=32 default outranks bm=32 and all other admitted candidates at long sequences
/// (Sq = 512, rows >= 100000).
TEST(TestFlydslSdpaCdnaPacks, RanksDefaultTilesAboveShortQueryCompanionsAtLongSeq)
{
    const auto arch = hipdnn_data_sdk::utilities::getEnv("HIPDNN_TEST_EXPECTED_ARCH");
    ASSERT_FALSE(arch.empty()) << "HIPDNN_TEST_EXPECTED_ARCH is unset";
    const auto& set = loadedSet(GENERIC.name);

    const auto intField = [](const KernelDefinition& k, const char* name) -> int64_t {
        const auto* v = tryGetMetadataField<int64_t>(k.metadata, name);
        return v == nullptr ? -1 : *v;
    };

    std::vector<KernelDefinition> definitions;
    for(const auto& pack : set.packs)
    {
        for(const auto& kernel : pack.kernels)
        {
            definitions.emplace_back(definitionOf(pack, kernel));
        }
    }
    ASSERT_FALSE(definitions.empty());

    auto properties = testDeviceProperties();
    properties.gcnArchName = arch;
    properties.multiProcessorCount = 64;
    const auto graphMatch = graphMatcher(GENERIC_MATCHERS);
    const auto kernelMatch = kernelMatcher(GENERIC_MATCHERS);

    const auto rankCandidates = [&](const std::string& dtype,
                                    int64_t headDim,
                                    int64_t causal,
                                    int64_t batch,
                                    int64_t seqLenQ,
                                    int64_t seqLenKv) {
        SdpaGraphSpec spec;
        spec.batch = batch;
        spec.heads = 16;
        spec.kvHeads = 4;
        spec.headDim = headDim;
        spec.seqLenQ = seqLenQ;
        spec.seqLenKv = seqLenKv;
        spec.dataType = dtype == "bf16" ? hipdnn_flatbuffers_sdk::data_objects::DataType::BFLOAT16
                                        : hipdnn_flatbuffers_sdk::data_objects::DataType::HALF;
        spec.mask = causal != 0 ? SdpaMask::TOP_LEFT_CAUSAL : SdpaMask::NONE;
        const GraphFixture fixture(buildFlydslSdpaRdnaGraph(spec), properties);
        const auto bound = graphMatch(fixture.context());
        std::vector<std::pair<double, const KernelDefinition*>> ranked;
        if(!bound.has_value())
        {
            ADD_FAILURE() << "graphMatch failed";
            return ranked;
        }
        for(const auto& def : definitions)
        {
            if(kernelMatch(fixture.context(), *bound, def))
            {
                ranked.emplace_back(scoreKernel(GENERIC_MATCHERS, fixture.context(), def, *bound),
                                    &def);
            }
        }
        std::sort(ranked.begin(), ranked.end(), [](const auto& a, const auto& b) {
            return a.first > b.first;
        });
        return ranked;
    };

    for(const std::string& dtype : {"bf16", "f16"})
    {
        for(const int64_t headDim : {64, 128, 256, 512})
        {
            for(const int64_t causal : {0, 1})
            {
                SCOPED_TRACE(::testing::Message()
                             << arch << " " << dtype << " d" << headDim << " causal" << causal);
                const auto shortRanked = rankCandidates(dtype, headDim, causal, 1, 16, 256);
                ASSERT_GE(shortRanked.size(), 2U);
                EXPECT_GT(shortRanked[0].first, shortRanked[1].first)
                    << "tie at top for Sq=16: " << shortRanked[0].second->name << " vs "
                    << shortRanked[1].second->name;
                EXPECT_EQ(intField(*shortRanked[0].second, "block_m"), 32)
                    << shortRanked[0].second->name;

                // B=16, Hq=16, Sq=512 -> rows = 131072 (>= 100000); Skv=500 avoids kva64.
                const auto longRanked = rankCandidates(dtype, headDim, causal, 16, 512, 500);
                ASSERT_GE(longRanked.size(), 2U);
                EXPECT_GT(longRanked[0].first, longRanked[1].first)
                    << "tie at top for Sq=512: " << longRanked[0].second->name << " vs "
                    << longRanked[1].second->name;
                EXPECT_GT(intField(*longRanked[0].second, "block_m"), 32)
                    << longRanked[0].second->name;
                if(arch == "gfx950" && (headDim == 64 || headDim == 128))
                {
                    EXPECT_EQ(intField(*longRanked[0].second, "block_m"), 64)
                        << longRanked[0].second->name;
                }
                const auto bm32It
                    = std::find_if(longRanked.begin(), longRanked.end(), [&](const auto& entry) {
                          return intField(*entry.second, "block_m") == 32;
                      });
                ASSERT_NE(bm32It, longRanked.end());
                EXPECT_GT(longRanked[0].first, bm32It->first);
            }
        }
    }
}

/// The buckets past 256 and the pair buckets, per arch and 16-bit dtype, causal and not: the
/// 512 bucket whose V follows Q/K with O split four ways (vendored-kernel modification 39), and
/// the pair buckets 64, 128, 256 and 512 whose V has a width of its own (modification 40), as
/// `_instances.SDPA_CDNA_PAIR_BUCKETS` and `SDPA_CDNA_WIDE_BUCKET_TIERS` list them. Each width
/// ships three ways, the generator's rows for them: plain, and with a bias read vectorized or
/// one key at a time. None has a sink or dropout. Within one way
/// the pair buckets rank narrower first, and a bias read one key at a time ranks below the
/// vectorized read of the same bucket, which serves the same graphs.
TEST(TestFlydslSdpaCdnaPacks, ShipsTheWideAndPairBuckets)
{
    const auto& set = loadedSet(GENERIC.name);
    // (has_bias, bias_kstrided): the three ways each bucket ships.
    using Bias = std::pair<int64_t, int64_t>;
    const std::set<Bias> ways = {{0, 0}, {1, 0}, {1, 1}};
    using Key = std::tuple<std::string, std::string, int64_t, Bias>;
    std::map<Key, std::set<int64_t>> wide;
    std::map<Key, std::map<int64_t, int64_t>> pairs;
    for(const auto& pack : set.packs)
    {
        for(const auto& kernel : pack.kernels)
        {
            const auto value = [&kernel](const char* name) {
                const auto* field = tryGetMetadataField<int64_t>(kernel.metadata, name);
                return field == nullptr ? int64_t{-1} : *field;
            };
            const auto* dtype = tryGetMetadataField<std::string>(kernel.metadata, "dtype");
            ASSERT_NE(dtype, nullptr) << kernel.name;
            const auto headDim = value("head_dim");
            const bool pair = value("v_mask") == 1;
            if(value("qk_mask") != 1 || (!pair && headDim <= 256))
            {
                continue;
            }
            const Bias bias{value("has_bias"), value("bias_kstrided")};
            EXPECT_EQ(ways.count(bias), 1U) << kernel.name << ": bias " << bias.first
                                            << " read one key at a time " << bias.second;
            EXPECT_EQ(value("head_dim_v"), headDim) << kernel.name;
            EXPECT_EQ(value("has_sink"), 0) << kernel.name;
            EXPECT_EQ(value("has_dropout"), 0) << kernel.name;
            EXPECT_EQ(value("dv_split"), headDim == 512 ? 2 : 1) << kernel.name;
            const auto& arches = kernel.arch.empty() ? pack.arch : kernel.arch;
            for(const auto& arch : arches)
            {
                const Key key{arch, *dtype, value("causal"), bias};
                if(pair)
                {
                    EXPECT_EQ(pairs[key].count(headDim), 0U) << kernel.name;
                    pairs[key][headDim] = static_cast<int64_t>(kernel.priority);
                }
                else
                {
                    EXPECT_EQ(wide[key].count(headDim), 0U) << kernel.name;
                    wide[key].insert(headDim);
                }
            }
        }
    }
    ASSERT_FALSE(pairs.empty()) << "no pair bucket loaded";
    std::set<std::tuple<std::string, std::string, int64_t>> classes;
    size_t sixteenBitPairs = 0;
    size_t f32PairClasses = 0;
    for(const auto& [key, widths] : pairs)
    {
        const auto& [arch, dtype, causal, bias] = key;
        std::ostringstream text;
        text << arch << " " << dtype << " causal " << causal << " bias " << bias.first
             << " read one key at a time " << bias.second;
        const auto where = text.str();
        std::set<int64_t> shipped;
        int64_t previous = std::numeric_limits<int64_t>::max();
        for(const auto& [width, priority] : widths) // ascending width
        {
            shipped.insert(width);
            EXPECT_LT(priority, previous)
                << where << ": pair bucket " << width << " outranks a narrower";
            previous = priority;
        }
        if(dtype == "f32")
        {
            EXPECT_EQ(bias, (Bias{0, 0})) << where;
            EXPECT_EQ(shipped, (std::set<int64_t>{64, 128})) << where;
            ++f32PairClasses;
            continue;
        }
        ++sixteenBitPairs;
        classes.emplace(arch, dtype, causal);
        EXPECT_EQ(shipped, (std::set<int64_t>{64, 128, 256, 512})) << where;
        EXPECT_EQ(wide[key], (std::set<int64_t>{512})) << where;
        if(bias == Bias{1, 1})
        {
            const auto vectorized = pairs.find(Key{arch, dtype, causal, Bias{1, 0}});
            ASSERT_NE(vectorized, pairs.end()) << where << ": no vectorized bias read";
            for(const auto& [width, priority] : widths)
            {
                const auto other = vectorized->second.find(width);
                ASSERT_NE(other, vectorized->second.end()) << where << " pair bucket " << width;
                EXPECT_LT(priority, other->second)
                    << where << ": pair bucket " << width << " outranks its vectorized read";
            }
        }
    }
    // Every 16-bit class ships all three ways, no wide bucket ships apart from a 16-bit pair
    // bucket, and each loaded arch ships both causal modes of f32 pair buckets (64, 128).
    EXPECT_EQ(sixteenBitPairs, classes.size() * ways.size());
    EXPECT_EQ(wide.size(), sixteenBitPairs);
    EXPECT_GT(f32PairClasses, 0U);
}

/// The plain head_dim 256 prefill objects (16-bit, V as wide, no mask, bias, sink or dropout)
/// on the 64 KiB-LDS parts, gfx942 and gfx90a, stage K in 128-column chunks without the KV
/// global prefetch, which keeps their K and transposed-V tiles padded; every class ships them
/// (causal and not, the non-causal key-aligned build too). gfx950's 160 KiB holds the whole K
/// tile padded, so none of its objects chunks K there.
TEST(TestFlydslSdpaCdnaPacks, StagesTheHeadDim256KeysInChunksOn64KiBParts)
{
    const auto& set = loadedSet(GENERIC.name);
    using Class = std::tuple<std::string, int64_t, int64_t>;
    std::map<std::string, std::set<Class>> classes;
    size_t plain = 0;
    for(const auto& pack : set.packs)
    {
        for(const auto& kernel : pack.kernels)
        {
            const auto value = [&kernel](const char* name) {
                const auto* field = tryGetMetadataField<int64_t>(kernel.metadata, name);
                return field == nullptr ? int64_t{-1} : *field;
            };
            const auto* dtype = tryGetMetadataField<std::string>(kernel.metadata, "dtype");
            ASSERT_NE(dtype, nullptr) << kernel.name;
            if(*dtype == "f32" || value("head_dim") != 256 || value("head_dim_v") != 256
               || value("qk_mask") != 0 || value("has_bias") != 0 || value("has_sink") != 0
               || value("has_dropout") != 0)
            {
                continue;
            }
            ++plain;
            const auto& arches = kernel.arch.empty() ? pack.arch : kernel.arch;
            for(const auto& arch : arches)
            {
                const bool smallLds = arch == "gfx942" || arch == "gfx90a";
                const bool bn32 = value("block_n") == 32;
                EXPECT_EQ(value("k_chunk"), (smallLds && !bn32) ? 128 : 0)
                    << arch << " " << kernel.name;
                if(smallLds)
                {
                    EXPECT_EQ(value("kv_gpfetch"), bn32 ? 1 : 0) << arch << " " << kernel.name;
                    classes[arch].emplace(*dtype, value("causal"), value("kv_align"));
                }
            }
        }
    }
    EXPECT_GT(plain, 0U) << "no plain head_dim 256 object loaded";
    const std::set<Class> every = {{"bf16", 0, 0},
                                   {"bf16", 0, 64},
                                   {"bf16", 1, 0},
                                   {"f16", 0, 0},
                                   {"f16", 0, 64},
                                   {"f16", 1, 0}};
    for(const auto& [arch, shipped] : classes)
    {
        EXPECT_EQ(shipped, every) << arch;
    }
}

TEST(TestFlydslSdpaCdnaPacks, EveryKernelDeclaresItsFamilysSignature)
{
    expectEveryKernelDeclaresItsFamilysSignature(GENERIC);
}

/// The knob census: per arch, the candidates of every graph of the set have distinct knob tuples,
/// as the plan builder's enumeration requires.
TEST(TestFlydslSdpaCdnaKnobTuples, EveryGraphsCandidatesHaveDistinctKnobTuples)
{
    expectDistinctKnobTuplesForEveryGraph(GENERIC, GENERIC_MATCHERS, GENERIC_AXES);
}

TEST(TestFlydslSdpaCdnaDualwavePacks, IsOnePackWithAGraphMatchAndOneKernelScopedMatcher)
{
    expectOnePackWithAGraphMatchAndOneKernelScopedMatcher(DUALWAVE);
}

TEST(TestFlydslSdpaCdnaDualwavePacks, ShipsUniqueObjectsAndOneTopServeAllPerClass)
{
    expectUniqueObjectsAndOneTopServeAllPerClass(DUALWAVE);
}

TEST(TestFlydslSdpaCdnaDualwavePacks, EveryKernelDeclaresItsFamilysSignature)
{
    expectEveryKernelDeclaresItsFamilysSignature(DUALWAVE);
}

/// The dual-wave kernel's row tile follows the head dim: 256 rows (8 waves) at 64 and 128, 128
/// rows (4 waves, one per SIMD) at 256 (vendored-kernel modification 43). head_dim 256 ships in
/// both dtypes, causal and not, with no bias.
TEST(TestFlydslSdpaCdnaDualwavePacks, ServesHeadDim256OnFourWaves)
{
    const auto& set = loadedSet(DUALWAVE.name);
    std::set<std::pair<std::string, int64_t>> wide;
    for(const auto& pack : set.packs)
    {
        for(const auto& kernel : pack.kernels)
        {
            const auto value = [&kernel](const char* name) {
                const auto* field = tryGetMetadataField<int64_t>(kernel.metadata, name);
                return field == nullptr ? int64_t{-1} : *field;
            };
            const auto* dtype = tryGetMetadataField<std::string>(kernel.metadata, "dtype");
            ASSERT_NE(dtype, nullptr) << kernel.name;
            if(value("head_dim") == 192 || value("head_dim") == 256)
            {
                EXPECT_EQ(value("block_m"), 128) << kernel.name;
                EXPECT_EQ(value("waves_per_eu"), 1) << kernel.name;
                EXPECT_EQ(value("has_bias"), 0) << kernel.name;
                if(value("head_dim") == 256)
                {
                    wide.emplace(*dtype, value("causal"));
                }
                continue;
            }
            EXPECT_TRUE(value("block_m") == 128 || value("block_m") == 256) << kernel.name;
            if(value("qk_mask") == 1)
            {
                EXPECT_EQ(value("waves_per_eu"), value("causal") == 0 ? 2 : 1) << kernel.name;
            }
        }
    }
    const std::set<std::pair<std::string, int64_t>> every
        = {{"bf16", 0}, {"bf16", 1}, {"f16", 0}, {"f16", 1}};
    EXPECT_EQ(wide, every);
}

TEST(TestFlydslSdpaCdnaDualwavePacks, DeclaresItsNumericalNotes)
{
    expectAnExplicitEmptyNumericalNoteList(DUALWAVE);
}

/// The knob census: per arch, the candidates of every graph of the set have distinct knob tuples,
/// as the plan builder's enumeration requires.
TEST(TestFlydslSdpaCdnaDualwaveKnobTuples, EveryGraphsCandidatesHaveDistinctKnobTuples)
{
    expectDistinctKnobTuplesForEveryGraph(DUALWAVE, DUALWAVE_MATCHERS, DUALWAVE_AXES);
}

TEST(TestFlydslSdpaCdnaDecodePacks, IsOnePackWithAGraphMatchAndOneKernelScopedMatcher)
{
    expectOnePackWithAGraphMatchAndOneKernelScopedMatcher(DECODE);
}

TEST(TestFlydslSdpaCdnaDecodePacks, ShipsUniqueObjectsAndOneTopServeAllPerClass)
{
    expectUniqueObjectsAndOneTopServeAllPerClass(DECODE);
}

TEST(TestFlydslSdpaCdnaDecodePacks, EveryKernelDeclaresItsFamilysSignature)
{
    expectEveryKernelDeclaresItsFamilysSignature(DECODE);
}

TEST(TestFlydslSdpaCdnaDecodePacks, DeclaresItsNumericalNotes)
{
    expectAnExplicitEmptyNumericalNoteList(DECODE);
}

/// The knob census: per arch, the candidates of every graph of the set have distinct knob tuples,
/// as the plan builder's enumeration requires. The decode engine needs no entry in
/// FORWARD_ALTERNATIVE_KNOBS (gen_descriptors.py): its enrolled knobs alone tell its objects apart.
TEST(TestFlydslSdpaCdnaDecodeKnobTuples, EveryGraphsCandidatesHaveDistinctKnobTuples)
{
    expectDistinctKnobTuplesForEveryGraph(DECODE, DECODE_MATCHERS, DECODE_AXES);
}

} // namespace
} // namespace hip_kernel_provider::kernel_ingestor_engine

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_FLYDSL
