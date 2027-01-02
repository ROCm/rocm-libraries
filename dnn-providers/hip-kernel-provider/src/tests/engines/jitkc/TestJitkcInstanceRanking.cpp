// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_JITKC)

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/GraphWrapper.hpp>
#include <hipdnn_plugin_sdk/ingestor/Catalog.hpp>
#include <hipdnn_plugin_sdk/ingestor/DeviceProperties.hpp>
#include <hipdnn_plugin_sdk/ingestor/IKernelHeuristic.hpp>
#include <hipdnn_plugin_sdk/ingestor/KernelDefinition.hpp>
#include <hipdnn_plugin_sdk/ingestor/MatchContext.hpp>
#include <hipdnn_plugin_sdk/ingestor/NativeHooks.hpp>
#include <hipdnn_plugin_sdk/ingestor/SymbolScope.hpp>
#include <hipdnn_test_sdk/utilities/ScratchDirectory.hpp>
#include <jitkc/jitkc.h>

#include "TestDescriptorRoot.hpp"
#include "core/Handle.hpp"
#include "engines/jitkc/adapter/JitkcFamilyPack.hpp"
#include "engines/jitkc/adapter/JitkcKernelCode.hpp"
#include "engines/kernel_ingestor_engine/IngestorPacks.hpp"
#include "engines/kernel_ingestor_engine/KernelIngestorEngine.hpp"

/**
 * @file TestJitkcInstanceRanking.cpp
 * @brief jitKC engines' interim instance ranking (docs/jitkc-engines.md, "Instance ranking"):
 *        the jitKC family pack registers it under a jitKC engine's score symbol, and it ranks a
 *        specific entry before a generic one, then by the engine's tie-break, then an instance for
 *        the device's processor before a generic-target one, then a shipped object before a JIT
 *        entry. A non-jitKC engine's catalog order is unchanged by it.
 *
 * The catalog is a test descriptor written beside a copy of jitKC's `vadd` test kernel (from the
 * test-kernel directory the jitKC package exports): knob `width` adds `n % width == 0`, knob
 * `exact` adds `n == exact`. Host only; nothing compiles.
 */
namespace hip_kernel_provider::kernel_ingestor_engine
{
namespace
{

using namespace hipdnn_plugin_sdk::ingestor;

constexpr std::string_view TEST_ENGINE = "jitkc:test_ranking";
constexpr std::string_view TEST_SCORE = "test.jitkc_ranking.score";
constexpr std::string_view NON_JITKC_SCORE = "test.non_jitkc_ranking.score";

/// An empty graph: the adapter reads only the device from a MatchContext.
class Context
{
public:
    explicit Context(std::string arch)
        : _builder(buildEmptyGraph())
        , _graph(_builder.GetBufferPointer(), _builder.GetSize())
    {
        _properties.gcnArchName = std::move(arch);
        _properties.warpSize = 64;
    }

    MatchContext get() const
    {
        return MatchContext{_graph, 0, _properties};
    }

private:
    static flatbuffers::FlatBufferBuilder buildEmptyGraph()
    {
        flatbuffers::FlatBufferBuilder builder;
        const hipdnn_flatbuffers_sdk::data_objects::GraphT graph;
        builder.Finish(hipdnn_flatbuffers_sdk::data_objects::CreateGraph(builder, &graph));
        return builder;
    }

    flatbuffers::FlatBufferBuilder _builder;
    hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper _graph;
    DeviceProperties _properties;
};

/// The engine's own tie-break, deliberately the reverse of specificity: it prefers the generic
/// entry (smaller width, no fixed extent), so the ranking must override it.
double preferGeneric(const MatchContext& /*context*/,
                     const BoundTokens& /*bound*/,
                     const KernelDefinition& kernel)
{
    return -100.0 * static_cast<double>(kernel.getIntMetadata("width"))
           - static_cast<double>(kernel.getIntMetadata("exact"));
}

void registerNothing(SymbolScope<Handle>& /*scope*/) {}

JitkcEngineDescription testRankingEngine()
{
    return JitkcEngineDescription{
        TEST_ENGINE, &registerNothing, nullptr, {}, TEST_SCORE, &preferGeneric};
}

/// Registers the test engine through the jitKC family pack, as a jitKC engine's pack does, and
/// drops its score symbol again at the end.
class RegisteredTestEngine
{
public:
    RegisteredTestEngine()
    {
        SymbolScope<Handle> unused;
        jitkcFamilyPack<&testRankingEngine>("test:ranking").pack.registerSymbols(unused);
    }
    ~RegisteredTestEngine()
    {
        ScoreRegistry::unregisterSymbol(std::string(TEST_SCORE));
    }
    RegisteredTestEngine(const RegisteredTestEngine&) = delete;
    RegisteredTestEngine& operator=(const RegisteredTestEngine&) = delete;
};

constexpr const char* DESCRIPTOR = R"json({
  "schema": "jitkc.descriptor/v0",
  "name": "vadd",
  "kernel": "vadd.jitkc",
  "params": [
    {"name": "a", "type": "ptr<f32,global>", "tensor": {"dims": ["n"]}, "noalias": true, "readonly": true},
    {"name": "b", "type": "ptr<f32,global>", "tensor": {"dims": ["n"]}, "noalias": true, "readonly": true},
    {"name": "c", "type": "ptr<f32,global>", "tensor": {"dims": ["n"]}, "noalias": true, "writeonly": true},
    {"name": "n", "type": "i32", "facts": ["n >= 1"]}
  ],
  "knobs": [
    {"name": "block", "type": "int", "values": [64, 256], "default": 256},
    {"name": "width", "type": "int", "values": [1, 2, 8], "default": 1},
    {"name": "exact", "type": "int", "values": [0, 512], "default": 0}
  ],
  "constraints": ["block % target.wave_size == 0"],
  "applicability": ["n % width == 0", "exact == 0 || n == exact"],
  "launch": {"workgroup": ["block"], "grid": ["ceil_div(n, block)"]}
})json";

/// The test descriptor and its kernel file in @p directory, or false without the copy of jitkc's
/// vadd test kernel staged beside this binary (HKP_JITKC_TEST_DATA_RELDIR, cmake/HkpJitkc.cmake).
bool writeRankedDescriptor(const std::filesystem::path& directory)
{
#ifdef HKP_JITKC_TEST_DATA_RELDIR
    const std::filesystem::path kernel
        = hip_kernel_provider::testing::descriptorSetRoot(HKP_JITKC_TEST_DATA_RELDIR)
          / "test_kernels" / "vadd" / "vadd.jitkc";
    if(!std::filesystem::is_regular_file(kernel))
    {
        return false;
    }
    std::filesystem::create_directories(directory);
    std::filesystem::copy_file(kernel, directory / "vadd.jitkc");
    std::ofstream(directory / "ranked.jitkcd.json") << DESCRIPTOR;
    return true;
#else
    (void)directory;
    return false;
#endif
}

/// A `jitkc` (JIT) entry of the test descriptor.
KernelDefinition jitEntry(const std::filesystem::path& directory,
                          uint8_t id,
                          int64_t width,
                          int64_t exact,
                          const std::string& name)
{
    KernelDefinition kernel;
    kernel.kernelId[0] = id;
    kernel.name = name;
    kernel.source.kind = KernelSourceKind::JITKC;
    kernel.source.sourceFile = "ranked.jitkcd.json";
    kernel.metadata = {{"block", int64_t{256}},
                       {"width", width},
                       {"exact", exact},
                       {"jitkc_artifact", std::string()},
                       {"jitkc_descriptor", std::string()}};
    kernel.originDirectory = directory;
    kernel.treeRoot = directory.parent_path();
    return kernel;
}

/// A shipped (`kpack`) entry of the test descriptor, its object compiled for @p target. The
/// archive does not exist: nothing loads.
KernelDefinition shippedEntry(const std::filesystem::path& directory,
                              uint8_t id,
                              const std::string& target,
                              int64_t width,
                              int64_t exact,
                              const std::string& name)
{
    const nlohmann::json artifact
        = {{"schema", "jitkc.artifact/v0"},
           {"symbol", "vadd"},
           {"target", target},
           {"knobs", {{"block", 256}, {"width", width}, {"exact", exact}}}};
    KernelDefinition kernel = jitEntry(directory, id, width, exact, name);
    kernel.source = {};
    kernel.source.kind = KernelSourceKind::KPACK;
    kernel.source.library = "../kpack/absent.kpack";
    kernel.source.symbol = "vadd";
    kernel.metadata["jitkc_artifact"] = artifact.dump();
    kernel.metadata["jitkc_descriptor"] = std::string("ranked.jitkcd.json");
    return kernel;
}

/// The names of @p entries the kernel matcher accepts for a problem of @p n elements, ranked by
/// the heuristic the engine's UHD names (a native ranker on the engine's score symbol).
std::vector<std::string> rankedFor(const Context& context,
                                   const std::vector<KernelDefinition>& entries,
                                   int64_t n,
                                   std::string_view scoreSymbol = TEST_SCORE)
{
    const auto problem = makeJitkcArgs();
    jitkcArgsSetInt(problem.get(), "n", n);
    Catalog catalog;
    for(const auto& entry : entries)
    {
        if(checkJitkcMatch(context.get(), entry, *problem).empty())
        {
            catalog.entries.push_back(&entry);
        }
    }
    const NativeKernelHeuristic ranker{std::string(scoreSymbol)};
    std::vector<std::string> names;
    for(const auto* kernel : ranker.rank(catalog, context.get()))
    {
        names.push_back(kernel->name);
    }
    return names;
}

/// The staged test kernels are part of the test binary's data: without them the binary is
/// installed wrong.
#define REQUIRE_TEST_KERNELS(written)                                                          \
    do                                                                                         \
    {                                                                                          \
        if(!(written))                                                                         \
        {                                                                                      \
            GTEST_FAIL() << "the jitkc vadd test kernel staged beside this binary is missing"; \
        }                                                                                      \
    } while(false)

// The rule itself: a generic entry (accepts every n), a divisibility-specific one (n % 8) and a
// fixed-extent one (n == 512) all serve n = 512. The most specific ranks first although the
// engine's own tie-break prefers the generic entry.
TEST(TestJitkcInstanceRanking, ASpecificEntryRanksBeforeAGenericOneThatAlsoServesTheProblem)
{
    const auto scratch = hipdnn_test_sdk::utilities::claimScratchDirectory("jitkcranking");
    const auto directory = scratch.path() / "tree" / "ranked";
    REQUIRE_TEST_KERNELS(writeRankedDescriptor(directory));
    const RegisteredTestEngine registered;
    const Context context("gfx942");
    const std::vector<KernelDefinition> entries{jitEntry(directory, 0x01, 1, 0, "generic"),
                                                jitEntry(directory, 0x02, 8, 0, "multiple_of_8"),
                                                jitEntry(directory, 0x03, 1, 512, "exactly_512")};

    EXPECT_EQ(jitkcSpecificity(context.get(), entries[0]), 0);
    EXPECT_EQ(jitkcSpecificity(context.get(), entries[1]), JITKC_SPECIFICITY_LATTICE / 8 * 7);
    EXPECT_EQ(jitkcSpecificity(context.get(), entries[2]), JITKC_SPECIFICITY_LATTICE - 1);

    EXPECT_EQ(rankedFor(context, entries, 512),
              (std::vector<std::string>{"exactly_512", "multiple_of_8", "generic"}));
    EXPECT_EQ(rankedFor(context, entries, 64),
              (std::vector<std::string>{"multiple_of_8", "generic"}));
}

// A problem only the generic entry serves gets the generic entry.
TEST(TestJitkcInstanceRanking, AProblemOnlyTheGenericEntryServesGetsTheGenericEntry)
{
    const auto scratch = hipdnn_test_sdk::utilities::claimScratchDirectory("jitkcranking");
    const auto directory = scratch.path() / "tree" / "ranked";
    REQUIRE_TEST_KERNELS(writeRankedDescriptor(directory));
    const RegisteredTestEngine registered;
    const Context context("gfx942");
    const std::vector<KernelDefinition> entries{jitEntry(directory, 0x01, 1, 0, "generic"),
                                                jitEntry(directory, 0x02, 8, 0, "multiple_of_8"),
                                                jitEntry(directory, 0x03, 1, 512, "exactly_512")};

    EXPECT_EQ(rankedFor(context, entries, 511), (std::vector<std::string>{"generic"}));
}

// Three entries of one knob vector, so one specificity and one tie-break score: a shipped object
// for the device ranks before the JIT entry. An object compiled for another target is not shipped
// for this device, and falls to the ranker's own last tie-break (descriptor id).
TEST(TestJitkcInstanceRanking, AShippedObjectRanksBeforeAnEquallySpecificJitEntry)
{
    const auto scratch = hipdnn_test_sdk::utilities::claimScratchDirectory("jitkcranking");
    const auto directory = scratch.path() / "tree" / "ranked";
    REQUIRE_TEST_KERNELS(writeRankedDescriptor(directory));
    const RegisteredTestEngine registered;
    const Context context("gfx942");
    // The JIT entry has the smaller id, which would win the ranker's last tie-break.
    const std::vector<KernelDefinition> entries{
        jitEntry(directory, 0x01, 2, 0, "jit"),
        shippedEntry(directory, 0x02, "gfx942", 2, 0, "shipped"),
        shippedEntry(directory, 0x03, "gfx950", 2, 0, "other_target")};

    EXPECT_TRUE(isJitkcShippedFor(context.get(), entries[1]));
    EXPECT_FALSE(isJitkcShippedFor(context.get(), entries[0]));
    EXPECT_FALSE(isJitkcShippedFor(context.get(), entries[2]));
    EXPECT_EQ(rankedFor(context, entries, 64),
              (std::vector<std::string>{"shipped", "jit", "other_target"}));
}

// The score's keys never cross: no tie-break, however large, and no shipped bonus lifts an entry
// over one more specific; NaN ranks last within its specificity.
TEST(TestJitkcInstanceRanking, SpecificityDominatesTheTieBreakAndTheShippedBonus)
{
    constexpr double MAX_FINITE = std::numeric_limits<double>::max();
    constexpr double INF = std::numeric_limits<double>::infinity();
    const double nan = std::numeric_limits<double>::quiet_NaN();
    for(const int64_t s : {int64_t{0}, int64_t{1}, int64_t{896}, JITKC_SPECIFICITY_LATTICE - 1})
    {
        SCOPED_TRACE(s);
        const double floor = jitkcInstanceRankScore(s + 1, -MAX_FINITE, false, false);
        for(const double tie : {-MAX_FINITE, -1.0, 0.0, 0.5, 8000.0, MAX_FINITE, INF, -INF, nan})
        {
            EXPECT_LT(jitkcInstanceRankScore(s, tie, true, true), floor) << tie;
            EXPECT_LT(jitkcInstanceRankScore(s, tie, false, false),
                      jitkcInstanceRankScore(s, tie, false, true));
            // An instance for the device's processor ranks before a generic-target one, shipped
            // or not.
            EXPECT_LT(jitkcInstanceRankScore(s, tie, false, true),
                      jitkcInstanceRankScore(s, tie, true, false));
        }
        EXPECT_LT(jitkcInstanceRankScore(s, 7999.9, true, true),
                  jitkcInstanceRankScore(s, 8000.0, false, false));
        EXPECT_LT(jitkcInstanceRankScore(s, -0.5, true, true),
                  jitkcInstanceRankScore(s, 0.0, false, false));
        EXPECT_LT(jitkcInstanceRankScore(s, nan, true, true),
                  jitkcInstanceRankScore(s, -MAX_FINITE, false, false));
    }
}

// One knob vector on a gfx1101 device, as a processor-specific instance and as a gfx11-generic
// one, each shipped and as a JIT entry. Every one serves the problem with one specificity and one
// tie-break score; the processor's instances rank first, shipped before JIT, then the generic
// target's. The generic entries have the smaller ids, which would win the ranker's last
// tie-break.
TEST(TestJitkcInstanceRanking, AProcessorSpecificEntryRanksBeforeAGenericTargetOne)
{
    const auto scratch = hipdnn_test_sdk::utilities::claimScratchDirectory("jitkcranking");
    const auto directory = scratch.path() / "tree" / "ranked";
    REQUIRE_TEST_KERNELS(writeRankedDescriptor(directory));
    const RegisteredTestEngine registered;
    const Context context("gfx1101");
    auto genericJit = jitEntry(directory, 0x01, 2, 0, "generic_jit");
    genericJit.arch = {"gfx1101"};
    genericJit.metadata["jitkc_target"] = std::string("gfx11-generic");
    auto processorJit = jitEntry(directory, 0x04, 2, 0, "processor_jit");
    processorJit.arch = {"gfx1101"};
    const std::vector<KernelDefinition> entries{
        genericJit,
        shippedEntry(directory, 0x02, "gfx11-generic", 2, 0, "generic_shipped"),
        shippedEntry(directory, 0x03, "gfx1101", 2, 0, "processor_shipped"),
        processorJit};

    EXPECT_EQ(jitkcInstanceTarget(context.get(), entries[0]), "gfx11-generic");
    EXPECT_EQ(jitkcInstanceTarget(context.get(), entries[1]), "gfx11-generic");
    EXPECT_EQ(jitkcInstanceTarget(context.get(), entries[2]), "gfx1101");
    EXPECT_EQ(jitkcInstanceTarget(context.get(), entries[3]), "gfx1101");
    EXPECT_TRUE(isJitkcShippedFor(context.get(), entries[1]));
    EXPECT_EQ(rankedFor(context, entries, 64),
              (std::vector<std::string>{
                  "processor_shipped", "processor_jit", "generic_shipped", "generic_jit"}));
}

// The ranking is registered only under jitKC engines' score symbols: a non-jitKC engine's native
// ranker orders its catalog the same before and after every jitKC family pack registers.
TEST(TestJitkcInstanceRanking, ANonJitkcEnginesCatalogOrderIsUnchanged)
{
    const auto byRank = [](const MatchContext& /*context*/,
                           const BoundTokens& /*bound*/,
                           const KernelDefinition& kernel) {
        return static_cast<double>(kernel.getIntMetadata("rank"));
    };
    ScoreRegistry::registerSymbol(std::string(NON_JITKC_SCORE), byRank);
    std::vector<KernelDefinition> kernels(4);
    const std::vector<int64_t> ranks{3, 1, 4, 2};
    Catalog catalog;
    for(size_t i = 0; i < kernels.size(); ++i)
    {
        kernels[i].kernelId[0] = static_cast<uint8_t>(i + 1);
        kernels[i].name = "k" + std::to_string(ranks[i]);
        kernels[i].metadata = {{"rank", ranks[i]}};
        catalog.entries.push_back(&kernels[i]);
    }
    const Context context("gfx942");
    const auto order = [&] {
        const NativeKernelHeuristic ranker{std::string(NON_JITKC_SCORE)};
        std::vector<std::string> names;
        for(const auto* kernel : ranker.rank(catalog, context.get()))
        {
            names.push_back(kernel->name);
        }
        return names;
    };
    const auto before = order();
    registerNativeIngestorSymbols();
    const auto after = order();
    ScoreRegistry::unregisterSymbol(std::string(NON_JITKC_SCORE));
    EXPECT_EQ(before, (std::vector<std::string>{"k4", "k3", "k2", "k1"}));
    EXPECT_EQ(after, before);
}

} // namespace
} // namespace hip_kernel_provider::kernel_ingestor_engine

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_JITKC
