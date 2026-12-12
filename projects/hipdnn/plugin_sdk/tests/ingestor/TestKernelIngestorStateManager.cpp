// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <iterator>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include <hipdnn_plugin_sdk/ingestor/BindingPublication.hpp>
#include <hipdnn_plugin_sdk/ingestor/CompiledCriteria.hpp>
#include <hipdnn_plugin_sdk/ingestor/Descriptors.hpp>
#include <hipdnn_plugin_sdk/ingestor/IKernelHeuristic.hpp>
#include <hipdnn_plugin_sdk/ingestor/KernelIngestorStateManager.hpp>
#include <hipdnn_plugin_sdk/ingestor/MakeEngine.hpp>
#include <hipdnn_plugin_sdk/ingestor/MatchContext.hpp>
#include <hipdnn_plugin_sdk/ingestor/NativeHooks.hpp>
#include <hipdnn_test_sdk/utilities/LogRecorder.hpp>

#include "GraphPatternTestSupport.hpp"
#include "KernelIngestorTestFixtures.hpp"

/**
 * @file TestKernelIngestorStateManager.cpp
 * @brief Unit tests for KernelIngestorStateManager: matching, pruning, caching, ranking,
 *        knob discovery, metadata completion, and construction-time validation.
 */
namespace
{

using namespace hipdnn_plugin_sdk::ingestor;
using namespace hipdnn_plugin_sdk::ingestor::testing;
using hipdnn_flatbuffers_sdk::data_objects::PointwiseMode;
using hipdnn_flatbuffers_sdk::flatbuffer_utilities::testing::ContentCarryingTestGraph;

inline bool rejectSecondCriterion(const MatchContext& /*context*/, const BoundTokens& /*bound*/)
{
    ++counters().graphCalls;
    return false;
}

inline bool rejectEveryKernel(const MatchContext& /*context*/,
                              const BoundTokens& /*bound*/,
                              const KernelDefinition& /*kernel*/)
{
    ++counters().kernelCalls;
    return false;
}

constexpr const char* IN_UID_TOKEN = "test.in_uid";
constexpr const char* OUT_UID_TOKEN = "test.out_uid";

/// Binds raw tensor uids the way shipped graph matches do, so a test can tell whose
/// numbering a catalog's bound state carries.
inline std::optional<BoundTokens> bindTensorUids(const MatchContext& context)
{
    ++counters().graphMatchCalls;
    const auto* tensors = context.graph.getGraph().tensors();
    BoundTokens bound;
    bound[IN_UID_TOKEN] = tensors->Get(0)->uid();
    bound[OUT_UID_TOKEN] = tensors->Get(1)->uid();
    return bound;
}

/// Declines override-shape graphs the way hip-kernel-provider plan builders do, reading a
/// graph-level field `GraphContentKey` ignores.
inline std::optional<BoundTokens> declineOverrideShapes(const MatchContext& context)
{
    ++counters().graphMatchCalls;
    if(context.graph.getGraph().is_override_shape_enabled())
    {
        return std::nullopt;
    }
    return BoundTokens{};
}

ContentCarryingTestGraph::Spec specWithUids(int64_t inUid, int64_t outUid)
{
    ContentCarryingTestGraph::Spec spec;
    spec.tensors = {ContentCarryingTestGraph::TensorSpec{inUid},
                    ContentCarryingTestGraph::TensorSpec{outUid}};
    spec.nodes[0].in0TensorUid = inUid;
    spec.nodes[0].out0TensorUid = outUid;
    return spec;
}

TEST(TestKernelIngestorStateManager, KernelLevelMatcherPrunesTheCatalog)
{
    const ScopedSymbols symbols("test.graph", acceptGraph, "test.kernel", countingFloatKernels);
    const auto manager = makeStateManager();
    const TestGraph graph(makeGraphId(1));
    const auto properties = testDeviceProperties();
    const MatchContext context{graph, 0, properties};

    const auto definitions = manager->unsortedDefinitions(context);

    ASSERT_EQ(definitions.size(), 2U);
    for(const KernelDefinition* definition : definitions)
    {
        EXPECT_EQ(definition->getStringMetadata(DTYPE), "FLOAT");
    }
}

namespace prepare_test
{
int callCount = 0;

std::shared_ptr<const void> countingPrepare(const KernelDefinition& /*kernel*/)
{
    ++callCount;
    return std::make_shared<const int>(callCount);
}
} // namespace prepare_test

/// RAII: registers a KernelPrepareFn under a kernel-scoped matcher's own symbol, the way
/// hipkernel:Gfx950ConvFwdAot registers its AOT_KERNEL_MATCHER's preparer -- this
/// mechanism had zero coverage in the SDK's own tests before this.
class ScopedKernelPrepare
{
public:
    ScopedKernelPrepare(std::string symbol, KernelPrepareFn prepare)
        : _symbol(std::move(symbol))
    {
        KernelPrepareRegistry::registerSymbol(_symbol, prepare);
    }

    ~ScopedKernelPrepare()
    {
        KernelPrepareRegistry::unregisterSymbol(_symbol);
    }

    ScopedKernelPrepare(const ScopedKernelPrepare&) = delete;
    ScopedKernelPrepare& operator=(const ScopedKernelPrepare&) = delete;

private:
    std::string _symbol;
};

TEST(TestKernelIngestorStateManager, PrepareDefinitionsRunsTheKernelScopedPreparerOnEveryDefinition)
{
    const ScopedSymbols symbols("test.graph", acceptGraph, "test.kernel", countingFloatKernels);
    prepare_test::callCount = 0;
    const ScopedKernelPrepare prepare("test.kernel", &prepare_test::countingPrepare);

    const auto manager = makeStateManager();
    const TestGraph graph(makeGraphId(1));
    const auto properties = testDeviceProperties();
    const MatchContext context{graph, 0, properties};

    const auto definitions = manager->unsortedDefinitions(context);

    // Preparation runs once per pack definition at indexing time, over every kernel of
    // the pack -- not only the ones that go on to serve this particular graph.
    ASSERT_EQ(definitions.size(), 2U);
    EXPECT_GE(prepare_test::callCount, static_cast<int>(definitions.size()));
    for(const KernelDefinition* definition : definitions)
    {
        ASSERT_NE(definition->prepared, nullptr);
        EXPECT_EQ(definition->preparedBy, &prepare_test::countingPrepare);
    }
}

TEST(TestKernelIngestorStateManager, GraphLevelMatcherFailurePrunesTheWholePack)
{
    const ScopedSymbols symbols("test.graph", acceptGraph, "test.kernel", countingFloatKernels);
    const auto criterion = scopedGraphMatcher("test.graph_criterion", &rejectCriterion);

    const StateManager manager(makeSchema(),
                               makeTestMatchers(),
                               makeTestDispatches(),
                               {makePack({GRAPH_MATCHER_ID, KERNEL_MATCHER_ID})},
                               std::make_shared<NativeKernelHeuristic>(SCORE_SYMBOL),
                               "test.graph");

    const TestGraph graph(makeGraphId(2));
    const auto properties = testDeviceProperties();
    const MatchContext context{graph, 0, properties};

    EXPECT_TRUE(manager.unsortedDefinitions(context).empty());
    EXPECT_EQ(counters().graphCalls, 1);
    EXPECT_EQ(counters().kernelCalls, 0);
}

TEST(TestKernelIngestorStateManager, MatchesOncePerGraphAndDevice)
{
    const ScopedSymbols symbols("test.graph", acceptGraph, "test.kernel", countingFloatKernels);
    const auto criterion = scopedGraphMatcher("test.graph_criterion", &acceptCriterion);

    const StateManager manager(makeSchema(),
                               makeTestMatchers(),
                               makeTestDispatches(),
                               {makePack({GRAPH_MATCHER_ID, KERNEL_MATCHER_ID})},
                               std::make_shared<NativeKernelHeuristic>(SCORE_SYMBOL),
                               "test.graph");

    const TestGraph graph(makeGraphId(3));
    const auto properties = testDeviceProperties();
    const MatchContext context{graph, 0, properties};

    manager.unsortedDefinitions(context);
    manager.unsortedDefinitions(context);
    manager.unsortedDefinitions(context);

    // The engine's graph match and its criterion each run once; the catalog cache serves
    // the other two queries.
    EXPECT_EQ(counters().graphMatchCalls, 1);
    EXPECT_EQ(counters().graphCalls, 1);
    EXPECT_EQ(counters().kernelCalls, 3);
}

TEST(TestKernelIngestorStateManager, EvaluatesASharedGraphMatcherOncePerGraphNotOncePerPack)
{
    const ScopedSymbols symbols("test.graph", acceptGraph, "test.kernel", countingFloatKernels);
    const auto shared = scopedGraphMatcher("test.graph_criterion", &acceptCriterion);
    const auto unsharedFail
        = scopedGraphMatcher("test.cross_pack_criterion_reuse.fail", &rejectSecondCriterion);
    const auto unsharedFailMatcherId = testId(0x84);

    const KernelDescriptorPack first = makePack({GRAPH_MATCHER_ID, unsharedFailMatcherId});
    KernelDescriptorPack second = makePack({GRAPH_MATCHER_ID, KERNEL_MATCHER_ID});
    second.id = testId(0x80);
    second.kernels = {makeKernel(testId(0x81), "second_pack_kernel", 512, "FLOAT")};

    const StateManager manager(
        makeSchema(),
        {{GRAPH_MATCHER_ID, "graph scoped", MatchScope::GRAPH, "test.graph_criterion"},
         {unsharedFailMatcherId,
          "always fails",
          MatchScope::GRAPH,
          "test.cross_pack_criterion_reuse.fail"},
         {KERNEL_MATCHER_ID, "kernel scoped", MatchScope::KERNEL, "test.kernel"}},
        makeTestDispatches(),
        {first, second},
        std::make_shared<NativeKernelHeuristic>(SCORE_SYMBOL),
        "test.graph");

    const TestGraph graph(makeGraphId(20));
    const auto properties = testDeviceProperties();
    const auto catalog = manager.unsortedCatalog(MatchContext{graph, 0, properties});

    // The shared criterion is memoized by descriptor id, so two packs listing it cost one
    // evaluation; the unshared one adds the second.
    EXPECT_EQ(counters().graphCalls, 2);
    ASSERT_EQ(catalog.entries.size(), 1U);
    EXPECT_EQ(catalog.entries.front()->packId, second.id);
}

TEST(TestKernelIngestorStateManager, ASharedGraphMatcherFailurePrunesEveryPackListingIt)
{
    const ScopedSymbols symbols("test.graph", acceptGraph, "test.kernel", countingFloatKernels);
    const auto criterion = scopedGraphMatcher("test.graph_criterion", &rejectCriterion);

    const auto first = makePack({GRAPH_MATCHER_ID, KERNEL_MATCHER_ID});
    auto second = makePack({GRAPH_MATCHER_ID, KERNEL_MATCHER_ID});
    second.id = testId(0x82);
    second.kernels = {makeKernel(testId(0x83), "second_pack_kernel", 512, "FLOAT")};

    const StateManager manager(makeSchema(),
                               makeTestMatchers(),
                               makeTestDispatches(),
                               {first, second},
                               std::make_shared<NativeKernelHeuristic>(SCORE_SYMBOL),
                               "test.graph");

    const TestGraph graph(makeGraphId(21));
    const auto properties = testDeviceProperties();

    EXPECT_TRUE(manager.unsortedDefinitions(MatchContext{graph, 0, properties}).empty());
    // One failing evaluation disqualifies both packs, and no per-kernel work runs at all.
    EXPECT_EQ(counters().graphCalls, 1);
    EXPECT_EQ(counters().kernelCalls, 0);
}

/// Per-arch shards ship the same logical kernel built for different targets, so their
/// completed tuples are identical by construction. Tuple uniqueness is per
/// overlapping-arch group, not per engine: no device sees both, so neither is ambiguous.
/// Asserted per device rather than as "construction succeeded", which cannot tell an
/// admitted pair from a silently deduplicated one.
TEST(TestKernelIngestorStateManager, AdmitsTwoPacksSharingATupleUnderDisjointArch)
{
    const ScopedSymbols symbols("test.graph", acceptGraph, "test.kernel", countingFloatKernels);
    const auto criterion = scopedGraphMatcher("test.graph_criterion", &acceptCriterion);

    auto first = makePack({GRAPH_MATCHER_ID}, {"gfx90a"});
    first.kernels = {makeKernel(testId(0x90), "kernel_gfx90a", 64, "FLOAT")};
    auto second = makePack({GRAPH_MATCHER_ID}, {"gfx942"});
    second.id = testId(0x91);
    second.kernels = {makeKernel(testId(0x92), "kernel_gfx942", 64, "FLOAT")};

    const StateManager manager(makeSchema(),
                               makeTestMatchers(),
                               makeTestDispatches(),
                               {first, second},
                               std::make_shared<NativeKernelHeuristic>(SCORE_SYMBOL),
                               "test.graph");

    const TestGraph graph(makeGraphId(22));
    // Distinct device ids as well as arch strings: the catalog cache is keyed by
    // (graph, device id), so two devices sharing an id would answer from one catalog.
    const auto definitionsFor = [&](int deviceId, const char* deviceArch) {
        auto properties = testDeviceProperties();
        properties.gcnArchName = deviceArch;
        return manager.unsortedDefinitions(MatchContext{graph, deviceId, properties});
    };

    const auto onGfx90a = definitionsFor(0, "gfx90a:sramecc+:xnack-");
    ASSERT_EQ(onGfx90a.size(), 1u);
    EXPECT_EQ(onGfx90a.front()->kernelId, testId(0x90));

    const auto onGfx942 = definitionsFor(1, "gfx942:sramecc+");
    ASSERT_EQ(onGfx942.size(), 1u);
    EXPECT_EQ(onGfx942.front()->kernelId, testId(0x92));
}

/// The same thing one level down, and the reason a kernel carries an arch at all: two
/// implementations of ONE problem shape in ONE pack, each built for what it can run on.
/// Their completed tuples are identical -- same block_size, same dtype -- so claiming by
/// the pack would throw, and both would have to be split into separate packs to coexist.
TEST(TestKernelIngestorStateManager, AdmitsTwoKernelsOfOnePackSharingATupleUnderDisjointArch)
{
    const ScopedSymbols symbols("test.graph", acceptGraph, "test.kernel", countingFloatKernels);
    const auto criterion = scopedGraphMatcher("test.graph_criterion", &acceptCriterion);

    auto pack = makePack({GRAPH_MATCHER_ID}, {"gfx90a", "gfx942"});
    auto portable = makeKernel(testId(0x90), "portable", 64, "FLOAT");
    portable.arch = {"gfx90a"};
    auto accelerated = makeKernel(testId(0x92), "mfma", 64, "FLOAT");
    accelerated.arch = {"gfx942"};
    pack.kernels = {portable, accelerated};

    const StateManager manager(makeSchema(),
                               makeTestMatchers(),
                               makeTestDispatches(),
                               {pack},
                               std::make_shared<NativeKernelHeuristic>(SCORE_SYMBOL),
                               "test.graph");

    const TestGraph graph(makeGraphId(23));
    const auto definitionsFor = [&](int deviceId, const char* deviceArch) {
        auto properties = testDeviceProperties();
        properties.gcnArchName = deviceArch;
        return manager.unsortedDefinitions(MatchContext{graph, deviceId, properties});
    };

    // The pack passes the arch gate on both devices, so only the per-kernel gate can be
    // what separates these -- a pack-level filter alone would hand both to both.
    const auto onGfx90a = definitionsFor(0, "gfx90a:sramecc+:xnack-");
    ASSERT_EQ(onGfx90a.size(), 1u);
    EXPECT_EQ(onGfx90a.front()->kernelId, testId(0x90));

    const auto onGfx942 = definitionsFor(1, "gfx942:sramecc+");
    ASSERT_EQ(onGfx942.size(), 1u);
    EXPECT_EQ(onGfx942.front()->kernelId, testId(0x92));
}

/// Narrowing does not buy an escape from uniqueness: two kernels a gfx942 device would
/// both see still name one catalog key, whether they narrowed to reach it or inherited
/// the pack. Overlapping is enough -- the two lists need not be equal.
TEST(TestKernelIngestorStateManager, RejectsTwoKernelsOfOnePackNarrowedToOverlappingArch)
{
    const ScopedSymbols symbols("test.graph", acceptGraph, "test.kernel", countingFloatKernels);
    const auto criterion = scopedGraphMatcher("test.graph_criterion", &acceptCriterion);

    auto pack = makePack({GRAPH_MATCHER_ID}, {"gfx942", "gfx950"});
    auto broad = makeKernel(testId(0x90), "broad", 64, "FLOAT");
    broad.arch = {"gfx942", "gfx950"};
    auto narrow = makeKernel(testId(0x92), "narrow", 64, "FLOAT");
    narrow.arch = {"gfx942"};
    pack.kernels = {broad, narrow};

    EXPECT_THROW(StateManager(makeSchema(),
                              makeTestMatchers(),
                              makeTestDispatches(),
                              {pack},
                              std::make_shared<NativeKernelHeuristic>(SCORE_SYMBOL),
                              "test.graph"),
                 std::invalid_argument);
}

/// A kernel that declares nothing runs wherever its pack does. Pinned because the gate
/// reads the kernel's list, so an empty one must stay the widest value rather than
/// becoming a claim on nothing and filtering every unstamped kernel out.
TEST(TestKernelIngestorStateManager, OffersAnUnstampedKernelEverywhereItsPackReaches)
{
    const ScopedSymbols symbols("test.graph", acceptGraph, "test.kernel", countingFloatKernels);
    const auto criterion = scopedGraphMatcher("test.graph_criterion", &acceptCriterion);

    auto pack = makePack({GRAPH_MATCHER_ID}, {"gfx90a", "gfx942"});
    pack.kernels = {makeKernel(testId(0x90), "unstamped", 64, "FLOAT")};

    const StateManager manager(makeSchema(),
                               makeTestMatchers(),
                               makeTestDispatches(),
                               {pack},
                               std::make_shared<NativeKernelHeuristic>(SCORE_SYMBOL),
                               "test.graph");

    const TestGraph graph(makeGraphId(24));
    int deviceId = 0;
    for(const auto* deviceArch : {"gfx90a:sramecc+:xnack-", "gfx942:sramecc+"})
    {
        // A fresh device id per arch: the catalog is cached by (graph, device id), so
        // reusing one would answer the second arch from the first one's catalog.
        auto properties = testDeviceProperties();
        properties.gcnArchName = deviceArch;
        const auto definitions
            = manager.unsortedDefinitions(MatchContext{graph, deviceId++, properties});
        EXPECT_EQ(definitions.size(), 1u) << "unstamped kernel missing on " << deviceArch;
    }
}

/// One tuple offered at all three tiers keeps only the best per device. Every pack order
/// and an interleaved second query per device (served from the catalog cache) are exercised.
TEST(TestKernelIngestorStateManager, KeepsOnlyTheBestArchTierOfASharedTuplePerDevice)
{
    const ScopedSymbols symbols("test.graph", acceptGraph, "test.kernel", countingFloatKernels);
    const auto criterion = scopedGraphMatcher("test.graph_criterion", &acceptCriterion);

    auto anywhere = makePack({GRAPH_MATCHER_ID});
    anywhere.kernels = {makeKernel(testId(0x93), "kernel_anywhere", 64, "FLOAT")};
    auto generic = makePack({GRAPH_MATCHER_ID}, {"gfx11-generic"});
    generic.id = testId(0x94);
    generic.kernels = {makeKernel(testId(0x95), "kernel_generic", 64, "FLOAT")};
    auto member = makePack({GRAPH_MATCHER_ID}, {"gfx1151"});
    member.id = testId(0x96);
    member.kernels = {makeKernel(testId(0x97), "kernel_gfx1151", 64, "FLOAT")};

    const std::vector<std::vector<KernelDescriptorPack>> orders{
        {anywhere, generic, member}, {member, generic, anywhere}, {generic, member, anywhere}};
    uint8_t graphIndex = 0x25;
    for(const auto& packs : orders)
    {
        const StateManager manager(makeSchema(),
                                   makeTestMatchers(),
                                   makeTestDispatches(),
                                   packs,
                                   std::make_shared<NativeKernelHeuristic>(SCORE_SYMBOL),
                                   "test.graph");

        const TestGraph graph(makeGraphId(graphIndex++));
        const auto winnerOn = [&](int deviceId, const char* deviceArch) {
            auto properties = testDeviceProperties();
            properties.gcnArchName = deviceArch;
            const auto definitions
                = manager.unsortedDefinitions(MatchContext{graph, deviceId, properties});
            EXPECT_EQ(definitions.size(), 1U) << deviceArch;
            return definitions.empty() ? DescriptorId{} : definitions.front()->kernelId;
        };

        for(int round = 0; round < 2; ++round)
        {
            EXPECT_EQ(winnerOn(0, "gfx1151:sramecc+"), testId(0x97)) << "round " << round;
            EXPECT_EQ(winnerOn(1, "gfx1100"), testId(0x95)) << "round " << round;
            EXPECT_EQ(winnerOn(2, "gfx942:sramecc+"), testId(0x93)) << "round " << round;
        }
    }
}

/// Same generic, same tuple: both rank GENERIC on every member, so the tie is rejected.
TEST(TestKernelIngestorStateManager, RejectsATupleSharedByTwoPacksAtTheSameGenericTier)
{
    const ScopedSymbols symbols("test.graph", acceptGraph, "test.kernel", countingFloatKernels);
    const auto criterion = scopedGraphMatcher("test.graph_criterion", &acceptCriterion);

    auto first = makePack({GRAPH_MATCHER_ID}, {"gfx11-generic"});
    first.kernels = {makeKernel(testId(0x93), "kernel_generic_a", 64, "FLOAT")};
    auto second = makePack({GRAPH_MATCHER_ID}, {"gfx11-generic"});
    second.id = testId(0x94);
    second.kernels = {makeKernel(testId(0x95), "kernel_generic_b", 64, "FLOAT")};

    EXPECT_THROW(StateManager(makeSchema(),
                              makeTestMatchers(),
                              makeTestDispatches(),
                              {first, second},
                              std::make_shared<NativeKernelHeuristic>(SCORE_SYMBOL),
                              "test.graph"),
                 std::invalid_argument);
}

inline bool declineTheExplicitKernel(const MatchContext& context,
                                     const BoundTokens& bound,
                                     const KernelDefinition& kernel)
{
    return kernel.name != "kernel_gfx942" && acceptFloatKernels(context, bound, kernel);
}

/// A better-tier kernel a matcher declined must not hide the lower-tier one.
TEST(TestKernelIngestorStateManager, ADeclinedBetterTierKernelDoesNotHideALowerTierOne)
{
    const ScopedSymbols symbols("test.graph", acceptGraph, "test.kernel", declineTheExplicitKernel);
    const auto criterion = scopedGraphMatcher("test.graph_criterion", &acceptCriterion);

    for(const bool explicitFirst : {true, false})
    {
        auto anywhere = makePack({GRAPH_MATCHER_ID, KERNEL_MATCHER_ID});
        anywhere.kernels = {makeKernel(testId(0x93), "kernel_anywhere", 64, "FLOAT")};
        auto pinned = makePack({GRAPH_MATCHER_ID, KERNEL_MATCHER_ID}, {"gfx942"});
        pinned.id = testId(0x94);
        pinned.kernels = {makeKernel(testId(0x95), "kernel_gfx942", 64, "FLOAT")};

        const StateManager manager(makeSchema(),
                                   makeTestMatchers(),
                                   makeTestDispatches(),
                                   explicitFirst ? std::vector{pinned, anywhere}
                                                 : std::vector{anywhere, pinned},
                                   std::make_shared<NativeKernelHeuristic>(SCORE_SYMBOL),
                                   "test.graph");

        const TestGraph graph(makeGraphId(0x28));
        auto properties = testDeviceProperties();
        properties.gcnArchName = "gfx942:sramecc+";
        const auto definitions = manager.unsortedDefinitions(MatchContext{graph, 0, properties});

        ASSERT_EQ(definitions.size(), 1U) << "explicitFirst=" << explicitFirst;
        EXPECT_EQ(definitions.front()->kernelId, testId(0x93)) << "explicitFirst=" << explicitFirst;
    }
}

/// A winner-cache record naming a shadowed kernel cannot resurrect it; it is declined.
TEST(TestKernelIngestorStateManager, AWinnerRecordNamingAShadowedKernelFallsBackToHeuristicOrdering)
{
    const ScopedSymbols symbols("test.graph", acceptGraph, "test.kernel", countingFloatKernels);
    const auto criterion = scopedGraphMatcher("test.graph_criterion", &acceptCriterion);

    auto anywhere = makePack({GRAPH_MATCHER_ID});
    anywhere.kernels = {makeKernel(testId(0x93), "kernel_anywhere_64", 64, "FLOAT"),
                        makeKernel(testId(0x96), "kernel_anywhere_256", 256, "FLOAT")};
    auto pinned = makePack({GRAPH_MATCHER_ID}, {"gfx942"});
    pinned.id = testId(0x94);
    pinned.kernels = {makeKernel(testId(0x95), "kernel_gfx942", 64, "FLOAT")};

    const StateManager manager(makeSchema(),
                               makeTestMatchers(),
                               makeTestDispatches(),
                               {anywhere, pinned},
                               std::make_shared<NativeKernelHeuristic>(SCORE_SYMBOL),
                               "test.graph");

    const TestGraph graph(makeGraphId(0x29));
    auto properties = testDeviceProperties();
    properties.gcnArchName = "gfx942:sramecc+";
    const MatchContext context{graph, 0, properties};

    const auto baseline = manager.sortedCatalog(context);
    ASSERT_EQ(baseline.entries.size(), 2U);
    ASSERT_EQ(baseline.measuredRecord, nullptr);

    const WinnerRecord record{
        RankedEntry{testId(0x93), anywhere.id, DISPATCH_ID, 0.1},
        RankedEntry{testId(0x96), anywhere.id, DISPATCH_ID, 0.2},
    };
    manager.recordWinner(
        WinnerKey{hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphContentKey{graph},
                  DeviceKey{properties}},
        record,
        WinnerWriteCause::FRESH_MISS);

    const auto after = manager.sortedCatalog(context);
    EXPECT_EQ(after.measuredRecord, nullptr);
    ASSERT_EQ(after.entries.size(), baseline.entries.size());
    for(size_t i = 0; i < after.entries.size(); ++i)
    {
        EXPECT_EQ(after.entries[i]->kernelId, baseline.entries[i]->kernelId);
        EXPECT_NE(after.entries[i]->kernelId, testId(0x93)) << "a shadowed kernel was resurrected";
    }
}

/// A ranking or a candidate page names a kernel by id, so two definitions a gfx942 device
/// would both see cannot share one, even with distinct tuples.
TEST(TestKernelIngestorStateManager, RejectsAKernelIdDeclaredTwiceUnderOverlappingArch)
{
    const ScopedSymbols symbols("test.graph", acceptGraph, "test.kernel", countingFloatKernels);
    const auto criterion = scopedGraphMatcher("test.graph_criterion", &acceptCriterion);

    auto narrow = makePack({GRAPH_MATCHER_ID}, {"gfx942"});
    narrow.kernels = {makeKernel(testId(0x96), "kernel_narrow", 64, "FLOAT")};
    auto broad = makePack({GRAPH_MATCHER_ID}, {"gfx942", "gfx950"});
    broad.id = testId(0x97);
    broad.kernels = {makeKernel(testId(0x96), "kernel_broad", 256, "FLOAT")};

    EXPECT_THROW(StateManager(makeSchema(),
                              makeTestMatchers(),
                              makeTestDispatches(),
                              {narrow, broad},
                              std::make_shared<NativeKernelHeuristic>(SCORE_SYMBOL),
                              "test.graph"),
                 std::invalid_argument);
}

/// Per-arch shards may reuse a kernel id: no device sees both definitions, and each device
/// gets its own.
TEST(TestKernelIngestorStateManager, AdmitsAKernelIdDeclaredOncePerDisjointArch)
{
    const ScopedSymbols symbols("test.graph", acceptGraph, "test.kernel", countingFloatKernels);
    const auto criterion = scopedGraphMatcher("test.graph_criterion", &acceptCriterion);

    auto first = makePack({GRAPH_MATCHER_ID}, {"gfx90a"});
    first.kernels = {makeKernel(testId(0x96), "kernel_gfx90a", 64, "FLOAT")};
    auto second = makePack({GRAPH_MATCHER_ID}, {"gfx942"});
    second.id = testId(0x97);
    second.kernels = {makeKernel(testId(0x96), "kernel_gfx942", 256, "FLOAT")};

    const StateManager manager(makeSchema(),
                               makeTestMatchers(),
                               makeTestDispatches(),
                               {first, second},
                               std::make_shared<NativeKernelHeuristic>(SCORE_SYMBOL),
                               "test.graph");

    const TestGraph graph(makeGraphId(25));
    const auto blockSizeOn = [&](int deviceId, const char* deviceArch) {
        auto properties = testDeviceProperties();
        properties.gcnArchName = deviceArch;
        const auto definitions
            = manager.unsortedDefinitions(MatchContext{graph, deviceId, properties});
        EXPECT_EQ(definitions.size(), 1u) << deviceArch;
        return definitions.empty()
                   ? int64_t{0}
                   : std::get<int64_t>(definitions.front()->metadata.at(BLOCK_SIZE));
    };
    EXPECT_EQ(blockSizeOn(0, "gfx90a:sramecc+:xnack-"), 64);
    EXPECT_EQ(blockSizeOn(1, "gfx942:sramecc+"), 256);
}

TEST(TestKernelIngestorStateManager, APackIsPrunedWhenAnyOfItsCriteriaFails)
{
    // A pack passes only if every criterion it lists passes: the first admits it, the
    // second rejects, and the pack does not reach its kernels.
    const ScopedSymbols symbols("test.graph", acceptGraph, "test.kernel", countingFloatKernels);
    const auto passes = scopedGraphMatcher("test.conjunction.pass", &acceptCriterion);
    const auto fails = scopedGraphMatcher("test.conjunction.fail", &rejectSecondCriterion);

    const auto passMatcherId = testId(0xA4);
    const auto failMatcherId = testId(0xA6);

    KernelDescriptorPack survivingPack;
    survivingPack.id = testId(0xA0);
    survivingPack.name = "surviving pack";
    survivingPack.matcherIds = {passMatcherId};
    survivingPack.engineId = ENGINE_ID;
    survivingPack.dispatchId = DISPATCH_ID;
    survivingPack.kernels = {makeKernel(testId(0xA1), "surviving_kernel", 64, "FLOAT")};

    KernelDescriptorPack prunedPack;
    prunedPack.id = testId(0xA2);
    prunedPack.name = "pruned pack";
    prunedPack.matcherIds = {passMatcherId, failMatcherId};
    prunedPack.engineId = ENGINE_ID;
    prunedPack.dispatchId = DISPATCH_ID;
    prunedPack.kernels = {makeKernel(testId(0xA3), "pruned_kernel", 128, "FLOAT")};

    const StateManager manager(
        makeSchema(),
        {{passMatcherId, "passes", MatchScope::GRAPH, "test.conjunction.pass"},
         {failMatcherId, "always fails", MatchScope::GRAPH, "test.conjunction.fail"}},
        makeTestDispatches(),
        {survivingPack, prunedPack},
        std::make_shared<NativeKernelHeuristic>(SCORE_SYMBOL),
        "test.graph");

    const TestGraph graph(makeGraphId(50));
    const auto properties = testDeviceProperties();
    const auto catalog = manager.unsortedCatalog(MatchContext{graph, 0, properties});

    ASSERT_EQ(catalog.entries.size(), 1U);
    EXPECT_EQ(catalog.entries.front()->packId, survivingPack.id);
}

TEST(TestKernelIngestorStateManager, EveryPackOfOneEngineSharesWhatTheGraphMatchBound)
{
    // Two packs, one engine: the engine's graph match runs once and both packs' kernels
    // land in a catalog carrying its tokens.
    const ScopedSymbols symbols("test.graph", acceptGraph, "test.kernel", countingFloatKernels);

    const auto first = makePack({});
    KernelDescriptorPack second = makePack({});
    second.id = testId(0xB4);
    second.kernels = {makeKernel(testId(0xB5), "second_pack_kernel", 512, "FLOAT")};

    const StateManager manager(
        makeSchema(),
        std::vector<MatchDescriptor>{
            {KERNEL_MATCHER_ID, "kernel scoped", MatchScope::KERNEL, "test.kernel"}},
        makeTestDispatches(),
        {first, second},
        std::make_shared<NativeKernelHeuristic>(SCORE_SYMBOL),
        "test.graph");

    const TestGraph graph(makeGraphId(22));
    const auto properties = testDeviceProperties();
    const auto catalog = manager.unsortedCatalog(MatchContext{graph, 0, properties});

    EXPECT_EQ(counters().graphMatchCalls, 1);
    EXPECT_EQ(catalog.entries.size(), 4U);
    EXPECT_EQ(tryGetBoundInt(catalog.bound, "test.bound_token"), BOUND_TOKEN_VALUE);
}

/// What the last candidate filter call saw: each kernel's block size, in order, and the
/// bound token.
struct CandidateFilterCalls
{
    int calls = 0;
    std::vector<int64_t> seen;
    std::optional<int64_t> boundToken;
};

inline CandidateFilterCalls& candidateFilterCalls()
{
    static CandidateFilterCalls s_calls;
    return s_calls;
}

/// Keeps only the kernels of the largest block size it is shown: a rule about the set,
/// which no per-kernel matcher can state.
std::vector<bool> keepLargestBlocks(const MatchContext& /*context*/,
                                    const BoundTokens& bound,
                                    const std::vector<const KernelDefinition*>& candidates)
{
    auto& calls = candidateFilterCalls();
    ++calls.calls;
    calls.seen.clear();
    calls.boundToken = tryGetBoundInt(bound, "test.bound_token");
    calls.seen.reserve(candidates.size());
    int64_t largest = 0;
    for(const auto* kernel : candidates)
    {
        calls.seen.push_back(kernel->getIntMetadata(BLOCK_SIZE));
        largest = std::max(largest, calls.seen.back());
    }
    std::vector<bool> keep;
    keep.reserve(calls.seen.size());
    for(const auto blockSize : calls.seen)
    {
        keep.push_back(blockSize == largest);
    }
    return keep;
}

std::vector<bool> answerWithNoFlags(const MatchContext& /*context*/,
                                    const BoundTokens& /*bound*/,
                                    const std::vector<const KernelDefinition*>& /*candidates*/)
{
    return {};
}

/// RAII: registers @p filter under @p symbol, the symbol of a kernel-scoped matcher.
hipdnn_data_sdk::utilities::ScopedResource<const char*>
    scopedCandidateFilter(const char* symbol, CandidateFilterFn filter)
{
    candidateFilterCalls() = {};
    CandidateFilterRegistry::registerSymbol(symbol, filter);
    return {symbol,
            [](const char* registered) { CandidateFilterRegistry::unregisterSymbol(registered); }};
}

TEST(TestKernelIngestorStateManager, ACandidateFilterNarrowsWhatItsKernelMatcherAdmitted)
{
    const ScopedSymbols symbols("test.graph", acceptGraph, "test.kernel", countingFloatKernels);
    const auto filter = scopedCandidateFilter("test.kernel", &keepLargestBlocks);
    const auto manager = makeStateManager();
    const TestGraph graph(makeGraphId(0xC1));
    const auto properties = testDeviceProperties();

    const auto catalog = manager->unsortedCatalog(MatchContext{graph, 0, properties});

    // The matcher admitted the two FLOAT kernels; the filter saw exactly those, in
    // catalog order, with the graph match's tokens, and kept the larger.
    EXPECT_EQ(counters().kernelCalls, 3);
    EXPECT_EQ(candidateFilterCalls().calls, 1);
    EXPECT_EQ(candidateFilterCalls().seen, (std::vector<int64_t>{64, 256}));
    EXPECT_EQ(candidateFilterCalls().boundToken, BOUND_TOKEN_VALUE);
    ASSERT_EQ(catalog.entries.size(), 1U);
    EXPECT_EQ(catalog.entries.front()->getIntMetadata(BLOCK_SIZE), 256);

    // The narrowed catalog is what is cached and ranked.
    EXPECT_EQ(manager->sortedDefinitions(MatchContext{graph, 0, properties}).size(), 1U);
    EXPECT_EQ(candidateFilterCalls().calls, 1);
}

TEST(TestKernelIngestorStateManager, ACandidateFilterSeesEveryPackListingItsMatcherAtOnce)
{
    const ScopedSymbols symbols("test.graph", acceptGraph, "test.kernel", countingFloatKernels);
    const auto filter = scopedCandidateFilter("test.kernel", &keepLargestBlocks);

    const auto first = makePack({KERNEL_MATCHER_ID});
    KernelDescriptorPack second = makePack({KERNEL_MATCHER_ID});
    second.id = testId(0xC2);
    second.kernels = {makeKernel(testId(0xC3), "second_pack_kernel", 512, "FLOAT")};
    const StateManager manager(
        makeSchema(),
        std::vector<MatchDescriptor>{
            {KERNEL_MATCHER_ID, "kernel scoped", MatchScope::KERNEL, "test.kernel"}},
        makeTestDispatches(),
        {first, second},
        std::make_shared<NativeKernelHeuristic>(SCORE_SYMBOL),
        "test.graph");

    const TestGraph graph(makeGraphId(0xC4));
    const auto properties = testDeviceProperties();
    const auto catalog = manager.unsortedCatalog(MatchContext{graph, 0, properties});

    // One call over both shards, so the widest kernel of the whole set wins.
    EXPECT_EQ(candidateFilterCalls().calls, 1);
    EXPECT_EQ(candidateFilterCalls().seen, (std::vector<int64_t>{64, 256, 512}));
    ASSERT_EQ(catalog.entries.size(), 1U);
    EXPECT_EQ(catalog.entries.front()->packId, second.id);
}

TEST(TestKernelIngestorStateManager, AKernelMatcherWithoutACandidateFilterKeepsWhatItAdmitted)
{
    const ScopedSymbols symbols("test.graph", acceptGraph, "test.kernel", countingFloatKernels);
    // Registered under another symbol, so no matcher of this engine names it.
    const auto filter = scopedCandidateFilter("test.other_kernel", &keepLargestBlocks);
    const auto manager = makeStateManager();
    const TestGraph graph(makeGraphId(0xC5));
    const auto properties = testDeviceProperties();

    EXPECT_EQ(manager->unsortedDefinitions(MatchContext{graph, 0, properties}).size(), 2U);
    EXPECT_EQ(candidateFilterCalls().calls, 0);
}

TEST(TestKernelIngestorStateManager, ACandidateFilterMustAnswerForEveryKernel)
{
    const ScopedSymbols symbols("test.graph", acceptGraph, "test.kernel", countingFloatKernels);
    const auto filter = scopedCandidateFilter("test.kernel", &answerWithNoFlags);
    const auto manager = makeStateManager();
    const TestGraph graph(makeGraphId(0xC6));
    const auto properties = testDeviceProperties();

    EXPECT_THROW(manager->unsortedDefinitions(MatchContext{graph, 0, properties}),
                 std::runtime_error);
}

TEST(TestKernelIngestorStateManager, AGraphTheMatchDeclinesEmptiesTheCatalogWithoutCriteria)
{
    // nullopt from the engine's graph match is the whole answer: no criterion and no
    // kernel matcher runs, because there is nothing left to narrow.
    const ScopedSymbols symbols("test.graph", rejectGraph, "test.kernel", countingFloatKernels);
    const auto criterion = scopedGraphMatcher("test.graph_criterion", &acceptCriterion);

    const StateManager manager(makeSchema(),
                               makeTestMatchers(),
                               makeTestDispatches(),
                               {makePack({GRAPH_MATCHER_ID, KERNEL_MATCHER_ID})},
                               std::make_shared<NativeKernelHeuristic>(SCORE_SYMBOL),
                               "test.graph");

    const TestGraph graph(makeGraphId(23));
    const auto properties = testDeviceProperties();
    const auto catalog = manager.unsortedCatalog(MatchContext{graph, 0, properties});

    EXPECT_TRUE(catalog.entries.empty());
    EXPECT_TRUE(catalog.bound.empty());
    EXPECT_EQ(counters().graphMatchCalls, 1);
    EXPECT_EQ(counters().graphCalls, 0);
    EXPECT_EQ(counters().kernelCalls, 0);
}

TEST(TestKernelIngestorStateManager, CachedVerdictIsAMissUntilMatchedThenApplicable)
{
    const ScopedSymbols symbols("test.graph", acceptGraph, "test.kernel", countingFloatKernels);
    const auto manager = makeStateManager();
    const TestGraph graph(makeGraphId(24));
    const auto properties = testDeviceProperties();
    const MatchContext context{graph, 0, properties};
    const auto key = manager->cacheKey(context);
    ASSERT_TRUE(key.has_value());

    EXPECT_FALSE(manager->cachedVerdict(context, *key).has_value());
    ASSERT_FALSE(manager->unsortedDefinitions(context).empty());
    EXPECT_EQ(manager->cachedVerdict(context, *key), std::optional<bool>(true));
}

TEST(TestKernelIngestorStateManager, CachedVerdictForADeclinedGraphIsAHitThatSaysNo)
{
    const ScopedSymbols symbols("test.graph", rejectGraph, "test.kernel", countingFloatKernels);
    const auto manager = makeStateManager();
    const TestGraph graph(makeGraphId(25));
    const auto properties = testDeviceProperties();
    const MatchContext context{graph, 0, properties};
    const auto key = manager->cacheKey(context);
    ASSERT_TRUE(key.has_value());

    ASSERT_TRUE(manager->unsortedDefinitions(context).empty());
    EXPECT_EQ(manager->cachedVerdict(context, *key), std::optional<bool>(false));
}

TEST(TestKernelIngestorStateManager, AnEngineWithNoGraphMatchStillMatchesOnItsCriteria)
{
    // A graph_match is optional: an engine that declares none is admitted or declined by
    // its criteria alone, and presents an empty token map to dispatch.
    const ScopedSymbols symbols("test.graph", acceptGraph, "test.kernel", countingFloatKernels);
    const auto criterion = scopedGraphMatcher("test.graph_criterion", &acceptCriterion);

    const StateManager manager(makeSchema(),
                               makeTestMatchers(),
                               makeTestDispatches(),
                               {makePack({GRAPH_MATCHER_ID, KERNEL_MATCHER_ID})},
                               std::make_shared<NativeKernelHeuristic>(SCORE_SYMBOL),
                               std::string{});

    const TestGraph graph(makeGraphId(24));
    const auto properties = testDeviceProperties();
    const auto catalog = manager.unsortedCatalog(MatchContext{graph, 0, properties});

    EXPECT_EQ(catalog.entries.size(), 2U);
    EXPECT_TRUE(catalog.bound.empty());
    EXPECT_EQ(counters().graphMatchCalls, 0);
    EXPECT_EQ(counters().graphCalls, 1);
}

TEST(TestKernelIngestorStateManager, ACompiledPatternBindsTheCatalogOrDeclinesIt)
{
    // The declarative graph_match: a matching graph's tokens reach the catalog, and a
    // graph the pattern declines empties it before any kernel matcher runs.
    const ScopedSymbols symbols("test.graph", acceptGraph, "test.kernel", countingFloatKernels);

    const StateManager manager(
        makeSchema(),
        std::vector<MatchDescriptor>{
            {KERNEL_MATCHER_ID, "kernel scoped", MatchScope::KERNEL, "test.kernel"}},
        makeTestDispatches(),
        {makePack({KERNEL_MATCHER_ID})},
        std::make_shared<NativeKernelHeuristic>(SCORE_SYMBOL),
        GraphMatch{compilePatternText(BINARY_POINTWISE_PATTERN)});
    const auto properties = testDeviceProperties();

    PatternGraphBuilder add;
    add.tensor(1).tensor(2).tensor(3).node(pointwiseNode(PointwiseMode::ADD, 1, 2, 3));
    const auto addGraph = add.build();
    const auto matched
        = manager.unsortedCatalog(MatchContext{addGraph.context().graph, 0, properties});

    EXPECT_EQ(matched.entries.size(), 2U);
    EXPECT_EQ(std::get<std::string>(matched.bound.at("pointwise.operation")), "ADD");
    EXPECT_EQ(tryGetBoundInt(matched.bound, "input_b"), 2);

    // A unary node leaves the pattern's required in_1 slot empty.
    PatternGraphBuilder abs;
    abs.tensor(1).tensor(3).node(pointwiseNode(PointwiseMode::ABS, 1, std::nullopt, 3));
    const auto absGraph = abs.build();
    const auto kernelCallsBefore = counters().kernelCalls;
    const auto declined
        = manager.unsortedCatalog(MatchContext{absGraph.context().graph, 0, properties});

    EXPECT_TRUE(declined.entries.empty());
    EXPECT_TRUE(declined.bound.empty());
    EXPECT_EQ(counters().kernelCalls, kernelCallsBefore);
}

TEST(TestKernelIngestorStateManager, DeclarativeCriteriaNarrowTheCatalogOverThePatternsBinding)
{
    // Both UMDs are expressions over what the compiled pattern published: the graph-scoped
    // one reads a node attribute, the kernel-scoped one relates a bound tensor's dtype to
    // each candidate's metadata. No native criterion is registered.
    const ScopedBlockSizeScore score;
    const DescriptorId addMatcherId = testId(0xC1);
    const DescriptorId kernelMatcherId = testId(0xC2);
    const auto criteria = [](const char* text, MatchScope scope) {
        return compileCriteria(nlohmann::json::parse(text), scope, "criteria");
    };

    const StateManager manager(
        makeSchema(),
        {{addMatcherId,
          "operation is add",
          MatchScope::GRAPH,
          "",
          {},
          criteria(R"({"==": ["$pointwise.operation", "ADD"]})", MatchScope::GRAPH)},
         {kernelMatcherId,
          "kernel serves the dtype",
          MatchScope::KERNEL,
          "",
          {},
          criteria(R"({"and": [{"==": ["$input_a.dtype", "$kernel.dtype"]},
                               {">=": ["$kernel.block_size", 128]}]})",
                   MatchScope::KERNEL)}},
        makeTestDispatches(),
        {makePack({addMatcherId, kernelMatcherId})},
        std::make_shared<NativeKernelHeuristic>(SCORE_SYMBOL),
        GraphMatch{compilePatternText(BINARY_POINTWISE_PATTERN)});
    const auto properties = testDeviceProperties();

    PatternGraphBuilder add;
    add.tensor(1).tensor(2).tensor(3).node(pointwiseNode(PointwiseMode::ADD, 1, 2, 3));
    const auto addGraph = add.build();
    const auto matched
        = manager.unsortedCatalog(MatchContext{addGraph.context().graph, 0, properties});

    // Of FLOAT/64, FLOAT/256 and HALF/64, only FLOAT/256 serves a FLOAT graph at >= 128.
    ASSERT_EQ(matched.entries.size(), 1U);
    EXPECT_EQ(matched.entries.front()->kernelId, testId(0x65));

    PatternGraphBuilder mul;
    mul.tensor(1).tensor(2).tensor(3).node(pointwiseNode(PointwiseMode::MUL, 1, 2, 3));
    const auto mulGraph = mul.build();
    const auto declined
        = manager.unsortedCatalog(MatchContext{mulGraph.context().graph, 0, properties});

    EXPECT_TRUE(declined.entries.empty());
}

TEST(TestKernelIngestorStateManager, DeclarativeKernelCriteriaReadTheQueriedDevicesProperties)
{
    // A kernel-scoped criterion relating each candidate's metadata to a `$device.*` value:
    // the catalog follows the properties of the device the query names.
    const ScopedBlockSizeScore score;
    const DescriptorId ldsMatcherId = testId(0xC3);

    auto pack = makePack({ldsMatcherId});
    pack.kernels = {makeKernel(testId(0x64), "kernel_64_float", 64, "FLOAT"),
                    makeKernel(testId(0x65), "kernel_256_float", 256, "FLOAT")};

    const StateManager manager(
        makeSchema(),
        {{ldsMatcherId,
          "kernel fits the device's lds",
          MatchScope::KERNEL,
          "",
          {},
          compileCriteria(
              nlohmann::json::parse(R"({"<=": ["$kernel.block_size", "$device.lds_size"]})"),
              MatchScope::KERNEL,
              "criteria")}},
        makeTestDispatches(),
        {std::move(pack)},
        std::make_shared<NativeKernelHeuristic>(SCORE_SYMBOL),
        GraphMatch{});
    const TestGraph graph(makeGraphId(0x25));

    // `$device.lds_size` is the device's sharedMemPerBlock.
    auto smallDevice = testDeviceProperties();
    smallDevice.sharedMemPerBlock = 128;
    const auto small = manager.unsortedCatalog(MatchContext{graph, 0, smallDevice});

    ASSERT_EQ(small.entries.size(), 1U);
    EXPECT_EQ(small.entries.front()->kernelId, testId(0x64));

    auto largeDevice = testDeviceProperties();
    largeDevice.sharedMemPerBlock = 256;
    const auto large = manager.unsortedCatalog(MatchContext{graph, 1, largeDevice});

    EXPECT_EQ(large.entries.size(), 2U);
}

// A graph_match symbol is a string; only a GraphMatch carries a compiled pattern.
static_assert(!std::is_constructible_v<GraphMatch, const char*>);
static_assert(!std::is_constructible_v<GraphMatch, std::string>);
static_assert(std::is_constructible_v<GraphMatch, NativeGraphMatch>);

// The resolved graph match is public API, named in the ingestor namespace.
static_assert(std::is_same_v<
              decltype(std::declval<const KernelIngestorSharedState<TestHandle>&>().graphMatch()),
              const hipdnn_plugin_sdk::ingestor::ResolvedGraphMatch&>);

using SharedState = KernelIngestorSharedState<TestHandle>;

std::vector<MatchDescriptor> kernelScopedMatchers()
{
    return {{KERNEL_MATCHER_ID, "kernel scoped", MatchScope::KERNEL, "test.kernel"}};
}

std::vector<KernelDescriptorPack> kernelScopedPacks()
{
    return {makePack({KERNEL_MATCHER_ID})};
}

/// One slot with no packs: enough for a slotted engine to construct and evaluate its
/// graph_match.
std::vector<KernelSlotInput> singleSlot()
{
    std::vector<KernelSlotInput> slots;
    slots.push_back(
        {"only", makeSchema(), {}, std::make_shared<NativeKernelHeuristic>(SCORE_SYMBOL)});
    return slots;
}

constexpr const char* SHARED_WORKSPACE_TOKEN = "test.ws_bytes";

/// A manager over @p state, which the caller keeps alive for the manager's lifetime. The
/// shared state cannot be moved, so a test that spells a constructor argument at the call
/// site builds it in place and lends it here without ownership.
std::unique_ptr<StateManager> managerOver(const SharedState& state)
{
    return std::make_unique<StateManager>(
        std::shared_ptr<const SharedState>(std::shared_ptr<void>(), &state));
}

/// One way of spelling a shared-state constructor call. Returns the state by value, built in
/// place through guaranteed copy elision.
struct SharedStateSpelling
{
    std::string name;
    SharedState (*build)();
};

class TestKernelIngestorSharedStateSpelling : public ::testing::TestWithParam<SharedStateSpelling>
{
};

TEST_P(TestKernelIngestorSharedStateSpelling, AnEmptyOrBracedSymbolMeansNoGraphMatch)
{
    const ScopedSymbols symbols("test.graph", acceptGraph, "test.kernel", countingFloatKernels);
    const SharedState state = GetParam().build();

    EXPECT_EQ(state.graphMatchFn(), nullptr);
    EXPECT_TRUE(std::holds_alternative<std::monostate>(state.graphMatch()));

    const TestGraph graph(makeGraphId(0x90));
    const auto properties = testDeviceProperties();
    const auto bound = managerOver(state)->graphBindings(MatchContext{graph, 0, properties});
    ASSERT_TRUE(bound.has_value());
    EXPECT_TRUE(bound->empty());
    EXPECT_EQ(counters().graphMatchCalls, 0);
}

INSTANTIATE_TEST_SUITE_P(
    NoGraphMatch,
    TestKernelIngestorSharedStateSpelling,
    ::testing::Values(
        SharedStateSpelling{"UnslottedEmptyLiteral",
                            []() -> SharedState {
                                return SharedState(
                                    makeSchema(),
                                    kernelScopedMatchers(),
                                    makeTestDispatches(),
                                    kernelScopedPacks(),
                                    std::make_shared<NativeKernelHeuristic>(SCORE_SYMBOL),
                                    "");
                            }},
        SharedStateSpelling{"UnslottedEmptyString",
                            []() -> SharedState {
                                return SharedState(
                                    makeSchema(),
                                    kernelScopedMatchers(),
                                    makeTestDispatches(),
                                    kernelScopedPacks(),
                                    std::make_shared<NativeKernelHeuristic>(SCORE_SYMBOL),
                                    std::string{});
                            }},
        SharedStateSpelling{"UnslottedBraced",
                            []() -> SharedState {
                                return SharedState(
                                    makeSchema(),
                                    kernelScopedMatchers(),
                                    makeTestDispatches(),
                                    kernelScopedPacks(),
                                    std::make_shared<NativeKernelHeuristic>(SCORE_SYMBOL),
                                    {});
                            }},
        SharedStateSpelling{"SlottedEmptyLiteral",
                            []() -> SharedState {
                                return SharedState(singleSlot(),
                                                   std::vector<MatchDescriptor>{},
                                                   makeTestDispatches(),
                                                   "",
                                                   SHARED_WORKSPACE_TOKEN);
                            }},
        SharedStateSpelling{"SlottedEmptyString",
                            []() -> SharedState {
                                return SharedState(singleSlot(),
                                                   std::vector<MatchDescriptor>{},
                                                   makeTestDispatches(),
                                                   std::string{},
                                                   SHARED_WORKSPACE_TOKEN);
                            }},
        SharedStateSpelling{"SlottedBraced",
                            []() -> SharedState {
                                return SharedState(singleSlot(),
                                                   std::vector<MatchDescriptor>{},
                                                   makeTestDispatches(),
                                                   {},
                                                   SHARED_WORKSPACE_TOKEN);
                            }}),
    [](const ::testing::TestParamInfo<SharedStateSpelling>& info) { return info.param.name; });

TEST(TestKernelIngestorSharedState, AStringSymbolResolvesTheNativeFunction)
{
    const ScopedSymbols symbols("test.graph", acceptGraph, "test.kernel", countingFloatKernels);
    const auto expected = GraphMatchRegistry::resolve("test.graph");

    const SharedState unslotted(makeSchema(),
                                kernelScopedMatchers(),
                                makeTestDispatches(),
                                kernelScopedPacks(),
                                std::make_shared<NativeKernelHeuristic>(SCORE_SYMBOL),
                                "test.graph");
    EXPECT_EQ(unslotted.graphMatchFn(), expected);
    EXPECT_TRUE(std::holds_alternative<GraphMatchFn>(unslotted.graphMatch()));

    const SharedState slotted(singleSlot(),
                              std::vector<MatchDescriptor>{},
                              makeTestDispatches(),
                              "test.graph",
                              SHARED_WORKSPACE_TOKEN);
    EXPECT_EQ(slotted.graphMatchFn(), expected);
    EXPECT_TRUE(std::holds_alternative<GraphMatchFn>(slotted.graphMatch()));
}

TEST(TestKernelIngestorSharedState, ACompiledPatternLeavesGraphMatchFnNull)
{
    // graphMatchFn() reports only the native arm, so an engine serving a pattern reads as
    // having no native function.
    const ScopedSymbols symbols("test.graph", acceptGraph, "test.kernel", countingFloatKernels);
    const auto pattern = compilePatternText(BINARY_POINTWISE_PATTERN);

    const SharedState unslotted(makeSchema(),
                                kernelScopedMatchers(),
                                makeTestDispatches(),
                                kernelScopedPacks(),
                                std::make_shared<NativeKernelHeuristic>(SCORE_SYMBOL),
                                GraphMatch{pattern});
    EXPECT_EQ(unslotted.graphMatchFn(), nullptr);
    const auto* unslottedPattern
        = std::get_if<std::shared_ptr<const CompiledGraphPattern>>(&unslotted.graphMatch());
    ASSERT_NE(unslottedPattern, nullptr);
    EXPECT_EQ(unslottedPattern->get(), pattern.get());

    const SharedState slotted(singleSlot(),
                              std::vector<MatchDescriptor>{},
                              makeTestDispatches(),
                              GraphMatch{pattern},
                              SHARED_WORKSPACE_TOKEN);
    EXPECT_EQ(slotted.graphMatchFn(), nullptr);
    const auto* slottedPattern
        = std::get_if<std::shared_ptr<const CompiledGraphPattern>>(&slotted.graphMatch());
    ASSERT_NE(slottedPattern, nullptr);
    EXPECT_EQ(slottedPattern->get(), pattern.get());
}

TEST(TestKernelIngestorStateManager, StringConstructorsMatchTheirGraphMatchCounterparts)
{
    // Each string spelling binds exactly what its GraphMatch counterpart binds: a symbol
    // reaches the native function, and an empty or braced one declares no graph_match.
    const ScopedSymbols symbols("test.graph", acceptGraph, "test.kernel", countingFloatKernels);
    const TestGraph graph(makeGraphId(0x91));
    const auto properties = testDeviceProperties();
    const MatchContext context{graph, 0, properties};
    const std::string symbol = "test.graph";

    const auto unslotted = [](auto graphMatch) {
        return std::make_unique<StateManager>(makeSchema(),
                                              kernelScopedMatchers(),
                                              makeTestDispatches(),
                                              kernelScopedPacks(),
                                              std::make_shared<NativeKernelHeuristic>(SCORE_SYMBOL),
                                              std::move(graphMatch));
    };
    const auto slotted = [](auto graphMatch) {
        return std::make_unique<StateManager>(singleSlot(),
                                              std::vector<MatchDescriptor>{},
                                              makeTestDispatches(),
                                              std::move(graphMatch),
                                              SHARED_WORKSPACE_TOKEN);
    };
    const auto bindings = [&context](const std::unique_ptr<StateManager>& manager) {
        return manager->graphBindings(context);
    };

    const auto nativeUnslotted = bindings(unslotted(NativeGraphMatch{symbol}));
    ASSERT_TRUE(nativeUnslotted.has_value());
    EXPECT_EQ(tryGetBoundInt(*nativeUnslotted, "test.bound_token"), BOUND_TOKEN_VALUE);
    const auto noneUnslotted = bindings(unslotted(GraphMatch{}));
    ASSERT_TRUE(noneUnslotted.has_value());
    EXPECT_TRUE(noneUnslotted->empty());

    // The string spellings go straight to the constructor, so overload resolution sees them
    // exactly as an integrator writes them.
    const StateManager literalUnslotted(makeSchema(),
                                        kernelScopedMatchers(),
                                        makeTestDispatches(),
                                        kernelScopedPacks(),
                                        std::make_shared<NativeKernelHeuristic>(SCORE_SYMBOL),
                                        "test.graph");
    EXPECT_EQ(literalUnslotted.graphBindings(context), nativeUnslotted);
    const StateManager stringUnslotted(makeSchema(),
                                       kernelScopedMatchers(),
                                       makeTestDispatches(),
                                       kernelScopedPacks(),
                                       std::make_shared<NativeKernelHeuristic>(SCORE_SYMBOL),
                                       symbol);
    EXPECT_EQ(stringUnslotted.graphBindings(context), nativeUnslotted);
    const StateManager bracedUnslotted(makeSchema(),
                                       kernelScopedMatchers(),
                                       makeTestDispatches(),
                                       kernelScopedPacks(),
                                       std::make_shared<NativeKernelHeuristic>(SCORE_SYMBOL),
                                       {});
    EXPECT_EQ(bracedUnslotted.graphBindings(context), noneUnslotted);

    const auto nativeSlotted = bindings(slotted(NativeGraphMatch{symbol}));
    ASSERT_TRUE(nativeSlotted.has_value());
    EXPECT_EQ(tryGetBoundInt(*nativeSlotted, "test.bound_token"), BOUND_TOKEN_VALUE);
    const auto noneSlotted = bindings(slotted(GraphMatch{}));
    ASSERT_TRUE(noneSlotted.has_value());
    EXPECT_TRUE(noneSlotted->empty());

    const StateManager literalSlotted(singleSlot(),
                                      std::vector<MatchDescriptor>{},
                                      makeTestDispatches(),
                                      "test.graph",
                                      SHARED_WORKSPACE_TOKEN);
    EXPECT_EQ(literalSlotted.graphBindings(context), nativeSlotted);
    const StateManager stringSlotted(singleSlot(),
                                     std::vector<MatchDescriptor>{},
                                     makeTestDispatches(),
                                     symbol,
                                     SHARED_WORKSPACE_TOKEN);
    EXPECT_EQ(stringSlotted.graphBindings(context), nativeSlotted);
    const StateManager bracedSlotted(singleSlot(),
                                     std::vector<MatchDescriptor>{},
                                     makeTestDispatches(),
                                     {},
                                     SHARED_WORKSPACE_TOKEN);
    EXPECT_EQ(bracedSlotted.graphBindings(context), noneSlotted);
}

TEST(TestKernelIngestorStateManager, RefusesToConstructAgainstAnUnregisteredGraphMatchSymbol)
{
    // Same eager-resolution contract the matcher and dispatch symbols get: a misspelled
    // graph_match excludes the engine at construction, not at the first query. And the
    // failure names the engine, as the matcher and dispatch failures name their own
    // descriptors -- graph_match has no descriptor of its own, so the caller-supplied
    // description is the only thing that can point at the file to fix.
    const ScopedSymbols symbols("test.graph", acceptGraph, "test.kernel", countingFloatKernels);

    try
    {
        const StateManager manager(
            makeSchema(),
            std::vector<MatchDescriptor>{
                {KERNEL_MATCHER_ID, "kernel scoped", MatchScope::KERNEL, "test.kernel"}},
            makeTestDispatches(),
            {makePack({KERNEL_MATCHER_ID})},
            std::make_shared<NativeKernelHeuristic>(SCORE_SYMBOL),
            "test.graph.not_registered",
            "engine 'test:misspelled_graph_match'");
        FAIL() << "expected an unresolved-symbol failure";
    }
    catch(const std::runtime_error& error)
    {
        const std::string message = error.what();
        EXPECT_NE(message.find("test.graph.not_registered"), std::string::npos) << message;
        EXPECT_NE(message.find("test:misspelled_graph_match"), std::string::npos) << message;
    }
}

TEST(TestKernelIngestorStateManager, MatchesSeparatelyPerDevice)
{
    const ScopedSymbols symbols("test.graph", acceptGraph, "test.kernel", countingFloatKernels);
    const auto manager = makeStateManager();
    const TestGraph graph(makeGraphId(4));
    const auto properties = testDeviceProperties();

    manager->unsortedDefinitions(MatchContext{graph, 0, properties});
    manager->unsortedDefinitions(MatchContext{graph, 1, properties});

    EXPECT_EQ(counters().graphMatchCalls, 2);
}

TEST(TestKernelIngestorStateManager, NoDeviceYieldsAnEmptyCatalogEvenWhenMatchersWouldAccept)
{
    const ScopedSymbols symbols("test.graph", acceptAnyGraph, "test.kernel", countingFloatKernels);
    const auto manager = makeStateManager();
    const TestGraph graph(makeGraphId(0x61));
    const auto properties = testDeviceProperties();

    // Positive half first: same manager and graph, a real device, matchers that accept.
    ASSERT_FALSE(manager->unsortedCatalog(MatchContext{graph, 0, properties}).entries.empty());

    // Only the device id changes; the catalog must go empty before any matcher runs.
    EXPECT_TRUE(
        manager->unsortedCatalog(MatchContext{graph, NO_DEVICE, properties}).entries.empty());
}

TEST(TestKernelIngestorStateManager, RematchesEveryCallWhenTheGraphSuppliesNoBytes)
{
    const ScopedSymbols symbols("test.graph", acceptGraph, "test.kernel", countingFloatKernels);
    const auto manager = makeStateManager();
    // A valid graph id does not make a graph cacheable; only its content does.
    const BytelessTestGraph graph(makeGraphId(0x5C));
    const auto properties = testDeviceProperties();
    const MatchContext context{graph, 0, properties};

    const auto first = manager->unsortedDefinitions(context);
    const auto second = manager->unsortedDefinitions(context);

    EXPECT_EQ(first.size(), 2U);
    EXPECT_EQ(second.size(), 2U);
    EXPECT_EQ(counters().graphMatchCalls, 2);
}

TEST(TestKernelIngestorStateManager, ServesFreshlyBuiltIdenticalGraphsFromOneCatalogEntry)
{
    const ScopedSymbols symbols("test.graph", acceptGraph, "test.kernel", countingFloatKernels);
    const auto manager = makeStateManager();
    const auto properties = testDeviceProperties();

    // A rebuild of the same problem: same content and uids, a fresh graph id.
    auto firstSpec = specWithUids(1, 2);
    firstSpec.graphId = makeGraphId(0x31);
    auto secondSpec = specWithUids(1, 2);
    secondSpec.graphId = makeGraphId(0x32);
    const ContentCarryingTestGraph first{firstSpec};
    const ContentCarryingTestGraph second{secondSpec};

    const auto firstDefinitions = manager->unsortedDefinitions(MatchContext{first, 0, properties});
    const auto secondDefinitions
        = manager->unsortedDefinitions(MatchContext{second, 0, properties});

    EXPECT_EQ(counters().graphMatchCalls, 1);
    EXPECT_EQ(firstDefinitions.size(), 2U);
    EXPECT_EQ(secondDefinitions.size(), 2U);
}

TEST(TestKernelIngestorStateManager, MatchesGraphsWithDifferentContentSeparately)
{
    const ScopedSymbols symbols("test.graph", acceptGraph, "test.kernel", countingFloatKernels);
    const auto manager = makeStateManager();
    const auto properties = testDeviceProperties();

    auto widerSpec = specWithUids(1, 2);
    widerSpec.tensors[0].dims = {4, 16};
    const ContentCarryingTestGraph narrow{specWithUids(1, 2)};
    const ContentCarryingTestGraph wider{widerSpec};

    manager->unsortedDefinitions(MatchContext{narrow, 0, properties});
    manager->unsortedDefinitions(MatchContext{wider, 0, properties});

    EXPECT_EQ(counters().graphMatchCalls, 2);
}

TEST(TestKernelIngestorStateManager, ARenumberedGraphGetsItsOwnUidsBound)
{
    const ScopedSymbols symbols("test.graph", bindTensorUids, "test.kernel", countingFloatKernels);
    const auto manager = makeStateManager();
    const auto properties = testDeviceProperties();

    // Equal under GraphContentKey, which folds tensor references as ordinals.
    const ContentCarryingTestGraph low{specWithUids(1, 2)};
    const ContentCarryingTestGraph high{specWithUids(1000, 2000)};

    static_cast<void>(manager->unsortedCatalog(MatchContext{low, 0, properties}));
    const auto bound = manager->unsortedCatalog(MatchContext{high, 0, properties}).bound;

    EXPECT_EQ(counters().graphMatchCalls, 2);
    EXPECT_EQ(tryGetBoundInt(bound, IN_UID_TOKEN), 1000);
    EXPECT_EQ(tryGetBoundInt(bound, OUT_UID_TOKEN), 2000);
}

TEST(TestKernelIngestorStateManager, AnOverrideShapeGraphGetsItsOwnCatalogVerdict)
{
    const ScopedSymbols symbols(
        "test.graph", declineOverrideShapes, "test.kernel", countingFloatKernels);
    const auto manager = makeStateManager();
    const auto properties = testDeviceProperties();

    // Equal under GraphContentKey, which ignores is_override_shape_enabled. Matching the
    // accepted graph first means a shared entry would serve its catalog to the other.
    auto enabledSpec = specWithUids(1, 2);
    enabledSpec.isOverrideShapeEnabled = true;
    const ContentCarryingTestGraph disabled{specWithUids(1, 2)};
    const ContentCarryingTestGraph enabled{enabledSpec};

    const auto disabledDefinitions
        = manager->unsortedDefinitions(MatchContext{disabled, 0, properties});
    const auto enabledDefinitions
        = manager->unsortedDefinitions(MatchContext{enabled, 0, properties});

    EXPECT_EQ(counters().graphMatchCalls, 2);
    EXPECT_EQ(disabledDefinitions.size(), 2U);
    EXPECT_TRUE(enabledDefinitions.empty());
}

TEST(TestKernelIngestorStateManager, CarriesWhatTheGraphMatchBoundThroughToDispatch)
{
    const ScopedSymbols symbols("test.graph", acceptGraph, "test.kernel", countingFloatKernels);
    const auto manager = makeStateManager();
    const auto properties = testDeviceProperties();
    const TestGraph graph;
    const MatchContext context{graph, 0, properties};

    const auto bound = manager->unsortedCatalog(context).bound;

    ASSERT_EQ(bound.count("test.bound_token"), 1U);
    EXPECT_EQ(tryGetBoundInt(bound, "test.bound_token"), BOUND_TOKEN_VALUE);
}

TEST(TestKernelIngestorStateManager, ReadingBoundStateAfterMatchingDoesNotRematch)
{
    const ScopedSymbols symbols("test.graph", acceptGraph, "test.kernel", countingFloatKernels);
    const auto manager = makeStateManager();
    const auto properties = testDeviceProperties();
    const TestGraph graph(makeGraphId(11));
    const MatchContext context{graph, 0, properties};

    static_cast<void>(manager->unsortedCatalog(context));
    const auto afterMatching = counters().graphMatchCalls;

    const auto secondRead = manager->unsortedCatalog(context).bound;
    const auto thirdRead = manager->sortedCatalog(context).bound;

    EXPECT_EQ(counters().graphMatchCalls, afterMatching);
    EXPECT_EQ(tryGetBoundInt(secondRead, "test.bound_token"), BOUND_TOKEN_VALUE);
    EXPECT_EQ(tryGetBoundInt(thirdRead, "test.bound_token"), BOUND_TOKEN_VALUE);
}

TEST(TestKernelIngestorStateManager, ResidentCanonicalPublicationOutlivesItsSourceGraph)
{
    const auto publish = [](const MatchContext& context) -> std::optional<BoundTokens> {
        ++counters().graphMatchCalls;
        BoundTokens bound;
        publishGraph(bound, context.graph);
        if(!publishTensor(bound, "input", context.graph.getTensorMap().at(1)))
        {
            return std::nullopt;
        }
        return bound;
    };
    const auto dtypeMatches
        = [](const MatchContext&, const BoundTokens& bound, const KernelDefinition& kernel) {
              const auto* dtype = tryGetBoundValue<std::string>(bound, "input.dtype");
              return dtype != nullptr && *dtype == kernel.getStringMetadata(DTYPE);
          };
    const ScopedSymbols symbols("test.graph", publish, "test.kernel", dtypeMatches);
    const auto manager = makeStateManager();
    using ContentGraph
        = hipdnn_flatbuffers_sdk::flatbuffer_utilities::testing::ContentCarryingTestGraph;
    ContentGraph::Spec spec;
    spec.graphId = makeGraphId(0x71);
    const auto properties = testDeviceProperties();
    {
        const ContentGraph graph(spec);
        const auto catalog = manager->unsortedCatalog(MatchContext{graph, 0, properties});
        ASSERT_EQ(catalog.entries.size(), 2U);
        EXPECT_EQ(tryGetBoundInt(catalog.bound, "input"), 1);
    }

    // The same finalized graph may arrive through a new serialized wrapper.
    const ContentGraph restored(spec);
    const MatchContext context{restored, 0, properties};
    auto snapshot = manager->sortedCatalog(context);
    ASSERT_EQ(snapshot.entries.size(), 2U);
    EXPECT_EQ(std::get<std::string>(snapshot.bound.at("input.dtype")), "FLOAT");
    EXPECT_EQ(std::get<std::vector<int64_t>>(snapshot.bound.at("input.stride_order")),
              (std::vector<int64_t>{1, 0}));
    EXPECT_EQ(tryGetBoundInt(snapshot.bound, "input.dims[1]"), 8);
    EXPECT_EQ(snapshot.bound.count("input.value_f32"), 0U);
    snapshot.bound.at("input.dtype") = std::string("HALF");
    const auto resident = manager->unsortedCatalog(context);
    EXPECT_EQ(std::get<std::string>(resident.bound.at("input.dtype")), "FLOAT");
    EXPECT_EQ(counters().graphMatchCalls, 1);
}

TEST(TestKernelIngestorStateManager, RematchesAfterCacheEviction)
{
    const ScopedSymbols symbols("test.graph", acceptGraph, "test.kernel", countingFloatKernels);
    const auto manager = makeStateManager(SCORE_SYMBOL, 1);
    const auto properties = testDeviceProperties();
    auto secondSpec = specWithUids(1, 2);
    secondSpec.tensors[0].dims = {4, 16};
    const ContentCarryingTestGraph first{specWithUids(1, 2)};
    const ContentCarryingTestGraph second{secondSpec};

    manager->unsortedDefinitions(MatchContext{first, 0, properties});
    manager->unsortedDefinitions(MatchContext{second, 0, properties});
    manager->unsortedDefinitions(MatchContext{first, 0, properties});

    EXPECT_EQ(counters().graphMatchCalls, 3);
}

TEST(TestKernelIngestorStateManager, SortedDefinitionsAreRankedBestFirst)
{
    const ScopedSymbols symbols("test.graph", acceptGraph, "test.kernel", countingFloatKernels);
    const auto manager = makeStateManager();
    const TestGraph graph(makeGraphId(7));
    const auto properties = testDeviceProperties();
    const MatchContext context{graph, 0, properties};

    const auto sorted = manager->sortedDefinitions(context);

    ASSERT_EQ(sorted.size(), 2U);
    EXPECT_EQ(sorted.front()->getIntMetadata(BLOCK_SIZE), 256);
}

TEST(TestKernelIngestorStateManager, RankingReusesTheAlreadyMatchedCatalog)
{
    const ScopedSymbols symbols("test.graph", acceptGraph, "test.kernel", countingFloatKernels);
    const auto manager = makeStateManager();
    const TestGraph graph(makeGraphId(8));
    const auto properties = testDeviceProperties();
    const MatchContext context{graph, 0, properties};

    manager->unsortedDefinitions(context);
    manager->sortedDefinitions(context);
    manager->sortedDefinitions(context);

    EXPECT_EQ(counters().graphMatchCalls, 1);
    EXPECT_EQ(counters().kernelCalls, 3);
}

/// A catalog references the manager's own definitions instead of carrying copies of them:
/// every lookup of a cached graph, and the ranking built from it, hands back the same
/// addresses. A catalog holding copies would produce fresh ones per lookup.
TEST(TestKernelIngestorStateManager, CatalogLookupsReferenceTheManagersOwnDefinitions)
{
    const ScopedSymbols symbols("test.graph", acceptGraph, "test.kernel", countingFloatKernels);
    const auto manager = makeStateManager();
    const TestGraph graph(makeGraphId(0x42));
    const auto properties = testDeviceProperties();
    const MatchContext context{graph, 0, properties};

    const auto first = manager->unsortedCatalog(context);
    const auto second = manager->unsortedCatalog(context);
    const auto sorted = manager->sortedCatalog(context);

    ASSERT_EQ(counters().graphMatchCalls, 1) << "the second lookup must be a cache hit";
    ASSERT_EQ(first.entries.size(), 2U);
    ASSERT_EQ(second.entries.size(), first.entries.size());
    for(size_t i = 0; i < first.entries.size(); ++i)
    {
        EXPECT_EQ(second.entries[i], first.entries[i])
            << "entry " << i << " is not the definition the manager holds";
    }

    ASSERT_EQ(sorted.entries.size(), first.entries.size());
    for(const KernelDefinition* entry : sorted.entries)
    {
        EXPECT_NE(std::find(first.entries.begin(), first.entries.end(), entry), first.entries.end())
            << "ranking must reorder the manager's definitions, not copies of them";
    }
}

TEST(TestKernelIngestorStateManager, KnobValuesComeFromTheCatalogInRankedOrder)
{
    const ScopedSymbols symbols("test.graph", acceptGraph, "test.kernel", countingFloatKernels);
    const auto manager = makeStateManager();
    const TestGraph graph(makeGraphId(9));
    const auto properties = testDeviceProperties();
    const MatchContext context{graph, 0, properties};

    const auto values = StateManager::knobValues(manager->sortedDefinitions(context), BLOCK_SIZE);

    ASSERT_EQ(values.size(), 2U);
    EXPECT_EQ(std::get<int64_t>(values[0]), 256);
    EXPECT_EQ(std::get<int64_t>(values[1]), 64);
}

/// Throws on one candidate, so rankScored degrades the whole ranking to static order
/// (RFC 0019 §5 step 8). That makes the candidate set a ranking was decided over observable.
class DegradesOnAnUnscorableCandidate : public IKernelHeuristic
{
public:
    /// Stands in for a dangling `$kernel.*` reference or an untrained feature.
    static constexpr int64_t UNSCORABLE_BLOCK_SIZE = 999;

    double score(const MatchContext& /*context*/,
                 const BoundTokens& /*bound*/,
                 const KernelDefinition& kernel) const override
    {
        const auto blockSize = kernel.getIntMetadata(BLOCK_SIZE);
        if(blockSize == UNSCORABLE_BLOCK_SIZE)
        {
            throw std::runtime_error("no feature for block size 999");
        }
        return static_cast<double>(blockSize);
    }

    std::vector<ScoredKernel> calibratedRanking(const Catalog& catalog,
                                                const MatchContext& context,
                                                std::string& modelId) const override
    {
        modelId = "test-calibrated-model";
        return rankScored(catalog, context);
    }
};

/// Highest score, lowest priority: the model's pick, and never static order's.
inline const DescriptorId FASTEST_ID = testId(0x7A);
/// Lowest score, highest priority: static order's pick, and never the model's.
inline const DescriptorId PREFERRED_ID = testId(0x7B);
inline const DescriptorId UNSCORABLE_ID = testId(0x7C);

std::unique_ptr<StateManager> makeCalibratedStateManager()
{
    KernelDescriptorPack pack;
    pack.id = PACK_ID;
    pack.name = "calibrated pack";
    pack.engineId = ENGINE_ID;
    pack.dispatchId = DISPATCH_ID;
    // No matchers: every kernel reaches the catalog, and only the test narrows it.
    pack.kernels = {makeKernel(FASTEST_ID, "fastest", 512, "FLOAT", /*priority=*/0),
                    makeKernel(PREFERRED_ID, "preferred", 128, "FLOAT", /*priority=*/10),
                    makeKernel(UNSCORABLE_ID,
                               "unscorable",
                               DegradesOnAnUnscorableCandidate::UNSCORABLE_BLOCK_SIZE,
                               "FLOAT",
                               /*priority=*/0)};

    return std::make_unique<StateManager>(makeSchema(),
                                          std::vector<MatchDescriptor>{},
                                          makeTestDispatches(),
                                          std::vector<KernelDescriptorPack>{std::move(pack)},
                                          std::make_shared<DegradesOnAnUnscorableCandidate>(),
                                          "test.graph");
}

/// Everything in @p ranking that names a kernel other than @p excluded, in order.
std::vector<const KernelDefinition*>
    withoutKernel(const std::vector<const KernelDefinition*>& entries, const DescriptorId& excluded)
{
    std::vector<const KernelDefinition*> kept;
    std::copy_if(
        entries.begin(),
        entries.end(),
        std::back_inserter(kept),
        [&excluded](const KernelDefinition* kernel) { return kernel->kernelId != excluded; });
    return kept;
}

/// RFC 0019 §9.2: a filtered request restricts the cached order rather than ranking its own
/// subset. Static order puts `preferred` first; the model puts `fastest` first.
TEST(TestKernelIngestorStateManager, ANarrowedCalibratedRankingRestrictsTheCachedFullOrder)
{
    const ScopedSymbols symbols("test.graph", acceptGraph, "test.kernel", countingFloatKernels);
    const auto manager = makeCalibratedStateManager();
    const TestGraph graph(makeGraphId(0x7A));
    const auto properties = testDeviceProperties();
    const MatchContext context{graph, 0, properties};
    const auto catalog = manager->unsortedCatalog(context);
    ASSERT_EQ(catalog.entries.size(), 3U);

    std::string modelId;
    const auto wide = manager->calibratedRanking(catalog, catalog.entries, context, modelId);
    const auto narrowed = manager->calibratedRanking(
        catalog, withoutKernel(catalog.entries, UNSCORABLE_ID), context, modelId);

    ASSERT_EQ(wide.size(), 3U);
    ASSERT_EQ(narrowed.size(), 2U);
    EXPECT_EQ(wide.front().kernelId, PREFERRED_ID)
        << "one unscorable candidate degrades the whole ranking to static order";
    EXPECT_EQ(narrowed.front().kernelId, PREFERRED_ID)
        << "the narrowed request must read the cached full order, not rank its own subset";
    EXPECT_EQ(narrowed.back().kernelId, FASTEST_ID);
    EXPECT_DOUBLE_EQ(narrowed.front().score, 0.0)
        << "the scores are the full catalog's too; a fresh subset ranking would score 128";
}

/// RFC 0019 §5 step 8: a cold pinned request also ranks the canonical candidate set, not its
/// subset. Separate managers keep both requests on the cold path.
TEST(TestKernelIngestorStateManager, AColdPinnedCalibratedRankingAgreesWithAnUnpinnedOne)
{
    const ScopedSymbols symbols("test.graph", acceptGraph, "test.kernel", countingFloatKernels);
    const auto pinnedOnly = makeCalibratedStateManager();
    const auto unpinnedOnly = makeCalibratedStateManager();
    const TestGraph graph(makeGraphId(0x7B));
    const auto properties = testDeviceProperties();
    const MatchContext context{graph, 0, properties};
    const auto catalog = pinnedOnly->unsortedCatalog(context);
    ASSERT_EQ(catalog.entries.size(), 3U);

    std::string modelId;
    const auto pinned = pinnedOnly->calibratedRanking(
        catalog, withoutKernel(catalog.entries, UNSCORABLE_ID), context, modelId);
    const auto unpinned
        = unpinnedOnly->calibratedRanking(catalog, catalog.entries, context, modelId);

    ASSERT_EQ(pinned.size(), 2U);
    ASSERT_EQ(unpinned.size(), 3U);

    std::vector<std::string> pinnedOrder;
    pinnedOrder.reserve(pinned.size());
    for(const auto& scored : pinned)
    {
        pinnedOrder.push_back(toString(scored.kernelId));
    }
    std::vector<std::string> survivingOrder;
    for(const auto& scored : unpinned)
    {
        if(scored.kernelId != UNSCORABLE_ID)
        {
            survivingOrder.push_back(toString(scored.kernelId));
        }
    }

    EXPECT_EQ(pinnedOrder, survivingOrder)
        << "a pin may remove candidates; it may not reorder the ones that survive";
    EXPECT_EQ(pinned.front().kernelId, PREFERRED_ID)
        << "the candidate the scorer throws on is part of the basis either way, so both "
           "rankings are static order";
    EXPECT_DOUBLE_EQ(pinned.front().score, 0.0)
        << "a subset ranking of its own would have scored `fastest` at 512";
}

/// Ranks by block size for a throughput request and by the inverse for a time request, so
/// the two metrics pick different winners over the same catalog.
class RanksByTheRequestedMetric : public IKernelHeuristic
{
public:
    double score(const MatchContext& context,
                 const BoundTokens& /*bound*/,
                 const KernelDefinition& kernel) const override
    {
        const auto blockSize = static_cast<double>(kernel.getIntMetadata(BLOCK_SIZE));
        return context.rankingMetric == "time" ? -blockSize : blockSize;
    }
};

/// RFC 0019 §11.4: the sorted-catalog cache is keyed by metric, so the second request matches
/// every key component but the metric.
TEST(TestKernelIngestorStateManager, ASortedCatalogIsCachedPerRankingMetric)
{
    const ScopedSymbols symbols("test.graph", acceptGraph, "test.kernel", countingFloatKernels);
    KernelDescriptorPack pack;
    pack.id = PACK_ID;
    pack.name = "metric pack";
    pack.engineId = ENGINE_ID;
    pack.dispatchId = DISPATCH_ID;
    pack.kernels = {makeKernel(FASTEST_ID, "fastest", 512, "FLOAT", /*priority=*/0),
                    makeKernel(PREFERRED_ID, "preferred", 128, "FLOAT", /*priority=*/0)};
    const auto manager
        = std::make_unique<StateManager>(makeSchema(),
                                         std::vector<MatchDescriptor>{},
                                         makeTestDispatches(),
                                         std::vector<KernelDescriptorPack>{std::move(pack)},
                                         std::make_shared<RanksByTheRequestedMetric>(),
                                         "test.graph");
    const TestGraph graph(makeGraphId(0x7D));
    const auto properties = testDeviceProperties();

    const auto tflops = manager->sortedDefinitions(MatchContext{graph, 0, properties, "tflops"});
    const auto time = manager->sortedDefinitions(MatchContext{graph, 0, properties, "time"});

    ASSERT_EQ(tflops.size(), 2U);
    ASSERT_EQ(time.size(), 2U);
    EXPECT_EQ(tflops.front()->kernelId, FASTEST_ID);
    EXPECT_EQ(time.front()->kernelId, PREFERRED_ID)
        << "the time request was served the order cached for tflops";
}

constexpr const char* ENGINE_NAME = "test.decline.engine";

// A pack whose kernel matchers reject everything contributes nothing, so it must read
// as excluded rather than as a participant that happened to score zero. The two declines
// ahead of it, arch and graph-scoped, both say plainly that the pack is out.
TEST(TestKernelIngestorStateManager, APackAdmittingNoKernelSaysSoRatherThanReportingZero)
{
    const auto recorder
        = hipdnn_test_sdk::utilities::SharedLogRecorder::withOverrideLevel(HIPDNN_SEV_INFO);

    const ScopedSymbols symbols("test.graph", acceptGraph, "test.kernel", rejectEveryKernel);
    const auto manager = makeNamedStateManager(ENGINE_NAME);
    const TestGraph graph(makeGraphId(0x5E));
    const auto properties = testDeviceProperties();

    EXPECT_TRUE(manager->unsortedDefinitions(MatchContext{graph, 0, properties}).empty());

    EXPECT_TRUE(recorder.hasLogContaining(HIPDNN_SEV_INFO,
                                          "engine '" + std::string(ENGINE_NAME) + "' pack "
                                              + toString(PACK_ID)
                                              + " admitted no kernel of 3 at the arch gate, a "
                                                "kernel-scoped matcher or its declarative launch"))
        << "a pack that contributed nothing must not read as one that scored zero:\n"
        << recorder.getRecordedLogsAsString();

    EXPECT_FALSE(recorder.hasLogContaining(HIPDNN_SEV_INFO, "admitted 0 of"))
        << "the zero-admit case must not fall through to the contributor message:\n"
        << recorder.getRecordedLogsAsString();
}

// A cached decline is reused without re-running the engine's matchers, so the repeat call
// must name the engine itself for a reader attributing the decline.
TEST(TestKernelIngestorStateManager, ReusingACachedDeclineNamesTheEngine)
{
    const auto recorder
        = hipdnn_test_sdk::utilities::SharedLogRecorder::withOverrideLevel(HIPDNN_SEV_INFO);

    const ScopedSymbols symbols("test.graph", acceptGraph, "test.kernel", rejectEveryKernel);
    const auto manager = makeNamedStateManager(ENGINE_NAME);
    const TestGraph graph(makeGraphId(0x60));
    const auto properties = testDeviceProperties();
    const MatchContext context{graph, 0, properties};
    const std::string reuse
        = "engine '" + std::string(ENGINE_NAME) + "' reuses its cached decline for device 0";

    EXPECT_TRUE(manager->unsortedDefinitions(context).empty());
    EXPECT_FALSE(recorder.hasLogContaining(HIPDNN_SEV_INFO, reuse))
        << "the first query builds the catalog, it does not reuse one:\n"
        << recorder.getRecordedLogsAsString();

    EXPECT_TRUE(manager->unsortedDefinitions(context).empty());
    EXPECT_TRUE(recorder.hasLogContaining(HIPDNN_SEV_INFO, reuse))
        << recorder.getRecordedLogsAsString();
}

TEST(TestKernelIngestorStateManager, APackAdmittingSomeKernelsStillReportsTheCount)
{
    const auto recorder
        = hipdnn_test_sdk::utilities::SharedLogRecorder::withOverrideLevel(HIPDNN_SEV_INFO);

    const ScopedSymbols symbols("test.graph", acceptGraph, "test.kernel", countingFloatKernels);
    const auto manager = makeNamedStateManager(ENGINE_NAME);
    const TestGraph graph(makeGraphId(0x5F));
    const auto properties = testDeviceProperties();

    EXPECT_EQ(manager->unsortedDefinitions(MatchContext{graph, 0, properties}).size(), 2U);

    EXPECT_TRUE(recorder.hasLogContaining(
        HIPDNN_SEV_INFO,
        "engine '" + std::string(ENGINE_NAME) + "' pack " + toString(PACK_ID)
            + " admitted 2 of 3 kernel(s) after kernel-scoped matching"))
        << recorder.getRecordedLogsAsString();
}

// Several engines share one process log, so every applicability decline names its engine.
TEST(TestKernelIngestorStateManager, AGraphMatchDeclineNamesTheEngine)
{
    const auto recorder
        = hipdnn_test_sdk::utilities::SharedLogRecorder::withOverrideLevel(HIPDNN_SEV_INFO);

    const ScopedSymbols symbols("test.graph", rejectGraph, "test.kernel", countingFloatKernels);
    const auto manager = makeNamedStateManager(ENGINE_NAME);
    const TestGraph graph(makeGraphId(0x61));
    const auto properties = testDeviceProperties();

    EXPECT_TRUE(manager->unsortedDefinitions(MatchContext{graph, 0, properties}).empty());

    EXPECT_TRUE(recorder.hasLogContaining(HIPDNN_SEV_INFO,
                                          "engine '" + std::string(ENGINE_NAME)
                                              + "' declined graph_match for device 0"))
        << recorder.getRecordedLogsAsString();
}

TEST(TestKernelIngestorStateManager, AKernelForAnotherArchIsDeclinedUnderTheEngineName)
{
    const auto recorder
        = hipdnn_test_sdk::utilities::SharedLogRecorder::withOverrideLevel(HIPDNN_SEV_INFO);

    const ScopedSymbols symbols("test.graph", acceptGraph, "test.kernel", countingFloatKernels);
    auto pack = makePack({KERNEL_MATCHER_ID});
    auto foreign = makeKernel(testId(0x9A), "foreign_arch", 64, "FLOAT");
    foreign.arch = {"gfx942"};
    pack.kernels = {foreign};
    const auto manager = makeNamedStateManager(ENGINE_NAME, std::move(pack));
    const TestGraph graph(makeGraphId(0x62));
    const auto properties = testDeviceProperties();

    EXPECT_TRUE(manager->unsortedDefinitions(MatchContext{graph, 0, properties}).empty());

    EXPECT_TRUE(recorder.hasLogContaining(
        HIPDNN_SEV_INFO,
        "engine '" + std::string(ENGINE_NAME) + "' kernel " + toString(testId(0x9A))
            + " does not support device arch '" + properties.gcnArchName + "'"))
        << recorder.getRecordedLogsAsString();
}

TEST(TestKernelIngestorStateManager, RefusesToConstructAgainstAnUnregisteredDispatchSymbol)
{
    // Descriptor and native halves agree on dispatch symbols by string with no
    // compile-time check; eager resolution must catch a misspelled one.
    const ScopedSymbols symbols("test.graph", acceptGraph, "test.kernel", countingFloatKernels);
    const auto criterion = scopedGraphMatcher("test.graph_criterion", &acceptCriterion);

    try
    {
        const StateManager manager(
            makeSchema(),
            makeTestMatchers(),
            std::vector<DispatchDescriptor>{
                {DISPATCH_ID, "misspelled dispatch", "test.dispatch.not_registered"}},
            std::vector<KernelDescriptorPack>{makePack({GRAPH_MATCHER_ID, KERNEL_MATCHER_ID})},
            std::make_shared<NativeKernelHeuristic>(SCORE_SYMBOL),
            std::string{});
        FAIL() << "expected an unresolved-symbol failure";
    }
    catch(const std::runtime_error& error)
    {
        const std::string message = error.what();
        EXPECT_NE(message.find("test.dispatch.not_registered"), std::string::npos);
        EXPECT_NE(message.find("misspelled dispatch"), std::string::npos);
    }
}

TEST(TestKernelIngestorStateManager, DispatchLookupsThrowOnADanglingDispatchId)
{
    // Built directly since validation cannot see a definition never in a pack. The
    // dangling id must not be one the manager registered, or this fails at resolve
    // before reaching the branch under test.
    const ScopedSymbols symbols("test.graph", acceptGraph, "test.kernel", countingFloatKernels);
    const auto manager = makeStateManager();
    auto kernel = makeDefinition(testId(0x01), 64);
    kernel.dispatchId = testId(0xDD);

    // Workspace sizing takes the handler-only lookup and plan construction the copying
    // one; both must fail the same way rather than hand back a null handler.
    const std::vector<std::pair<std::string, std::function<void()>>> lookups{
        {"dispatchHandlerFor", [&] { static_cast<void>(manager->dispatchHandlerFor(kernel)); }},
        {"getDispatchDetails", [&] { static_cast<void>(manager->getDispatchDetails(kernel)); }}};
    for(const auto& [name, lookup] : lookups)
    {
        try
        {
            lookup();
            ADD_FAILURE() << name << ": expected an unknown-dispatch-descriptor failure";
        }
        catch(const std::runtime_error& error)
        {
            EXPECT_NE(std::string(error.what()).find("names unknown dispatch descriptor"),
                      std::string::npos)
                << name << " threw for the wrong reason: " << error.what();
        }
    }
}

TEST(TestKernelIngestorStateManager, CompletesAnOmittedFieldFromItsSchemaDefault)
{
    const ScopedSymbols symbols("test.graph", acceptGraph, "test.kernel", countingFloatKernels);
    const auto criterion = scopedGraphMatcher("test.graph_criterion", &acceptCriterion);

    KernelDescriptorPack pack = makePack({GRAPH_MATCHER_ID, KERNEL_MATCHER_ID});
    KernelDescriptor sparse;
    sparse.id = testId(0x70);
    sparse.name = "kernel_defaults";
    sparse.metadata = {{DTYPE, MetadataValue{std::string{"FLOAT"}}}};
    pack.kernels = {sparse};

    const StateManager manager(makeSchema(),
                               makeTestMatchers(),
                               makeTestDispatches(),
                               {pack},
                               std::make_shared<NativeKernelHeuristic>(SCORE_SYMBOL),
                               std::string{});

    const TestGraph graph(makeGraphId(10));
    const auto properties = testDeviceProperties();
    const auto definitions = manager.unsortedDefinitions(MatchContext{graph, 0, properties});

    ASSERT_EQ(definitions.size(), 1U);
    EXPECT_EQ(definitions.front()->getIntMetadata(BLOCK_SIZE), 64);
    EXPECT_EQ(definitions.front()->getStringMetadata(DTYPE), "FLOAT");
}

// The source-kind gate: KPACK indexes, the two kinds with no adapter are dropped, and a
// drop costs only its own kernel.

/// A hand-built pack reaches only this gate -- the loader's own is upstream of it -- so
/// this is where a KPACK kernel built in memory proves it indexes like an embedded one.
TEST(TestKernelIngestorStateManager, IndexesAKpackKernel)
{
    const ScopedSymbols symbols("test.graph", acceptGraph, "test.kernel", countingFloatKernels);
    const auto criterion = scopedGraphMatcher("test.graph_criterion", &acceptCriterion);

    KernelDescriptorPack pack = makePack({KERNEL_MATCHER_ID});
    KernelDescriptor kernel = makeKernel(testId(0x76), "kernel_kpack", 64, "FLOAT");
    kernel.source = makeKpackSource();
    pack.kernels = {kernel};

    const StateManager manager(makeSchema(),
                               makeTestMatchers(),
                               makeTestDispatches(),
                               {pack},
                               std::make_shared<NativeKernelHeuristic>(SCORE_SYMBOL),
                               std::string{});

    const TestGraph graph(makeGraphId(0x76));
    const auto properties = testDeviceProperties();
    const auto definitions = manager.unsortedDefinitions(MatchContext{graph, 0, properties});

    ASSERT_EQ(definitions.size(), 1U);
    const auto& source = definitions.front()->source;
    EXPECT_EQ(source.kind, KernelSourceKind::KPACK);
    EXPECT_EQ(source.library, "kpack/hip_kernel_provider_gfx942.kpack");
    EXPECT_EQ(source.tocKey, "test-toc-key");
    EXPECT_EQ(source.symbol, "TestKernel");
    EXPECT_EQ(source.sha256, std::string(64, 'a'));
    EXPECT_EQ(definitions.front()->name, "kernel_kpack");
}

/// Admitting KPACK must not admit the two kinds nothing can dispatch. They are dropped
/// rather than thrown on, so the evidence is their absence from the catalog plus an ERROR
/// naming each.
TEST(TestKernelIngestorStateManager, RejectsAnUnadaptedSourceKind)
{
    const auto recorder
        = hipdnn_test_sdk::utilities::SharedLogRecorder::withOverrideLevel(HIPDNN_SEV_ERROR);

    const ScopedSymbols symbols("test.graph", acceptGraph, "test.kernel", countingFloatKernels);
    const auto criterion = scopedGraphMatcher("test.graph_criterion", &acceptCriterion);

    KernelDescriptorPack pack = makePack({KERNEL_MATCHER_ID});
    KernelDescriptor hsaco = makeKernel(testId(0x77), "kernel_hsaco", 64, "FLOAT");
    hsaco.source.kind = KernelSourceKind::HSACO_FILE;
    KernelDescriptor rocke = makeKernel(testId(0x78), "kernel_rocke", 256, "FLOAT");
    rocke.source.kind = KernelSourceKind::ROCKE_BUILDER;
    pack.kernels = {hsaco, rocke};

    const StateManager manager(makeSchema(),
                               makeTestMatchers(),
                               makeTestDispatches(),
                               {pack},
                               std::make_shared<NativeKernelHeuristic>(SCORE_SYMBOL),
                               std::string{});

    const TestGraph graph(makeGraphId(0x77));
    const auto properties = testDeviceProperties();

    EXPECT_TRUE(manager.unsortedDefinitions(MatchContext{graph, 0, properties}).empty());

    EXPECT_TRUE(recorder.hasLogContaining(HIPDNN_SEV_ERROR, "kernel 'kernel_hsaco'"))
        << recorder.getRecordedLogsAsString();
    EXPECT_TRUE(recorder.hasLogContaining(HIPDNN_SEV_ERROR, "kernel 'kernel_rocke'"))
        << recorder.getRecordedLogsAsString();
    EXPECT_TRUE(recorder.hasLogContaining(HIPDNN_SEV_ERROR,
                                          "declares a source kind this build has no "
                                          "adapter for"))
        << recorder.getRecordedLogsAsString();
}

/// Failure granularity is the kernel, not the pack: an artifact this build cannot load
/// must not cost the siblings it ships beside.
TEST(TestKernelIngestorStateManager, DropsOnlyTheUnadaptedKernelAndKeepsItsPack)
{
    const auto recorder
        = hipdnn_test_sdk::utilities::SharedLogRecorder::withOverrideLevel(HIPDNN_SEV_ERROR);

    const ScopedSymbols symbols("test.graph", acceptGraph, "test.kernel", countingFloatKernels);
    const auto criterion = scopedGraphMatcher("test.graph_criterion", &acceptCriterion);

    KernelDescriptorPack pack = makePack({KERNEL_MATCHER_ID});
    KernelDescriptor unadapted = makeKernel(testId(0x79), "kernel_hsaco", 64, "FLOAT");
    unadapted.source.kind = KernelSourceKind::HSACO_FILE;
    pack.kernels = {unadapted, makeKernel(testId(0x7A), "kernel_sibling", 256, "FLOAT")};

    const StateManager manager(makeSchema(),
                               makeTestMatchers(),
                               makeTestDispatches(),
                               {pack},
                               std::make_shared<NativeKernelHeuristic>(SCORE_SYMBOL),
                               std::string{});

    const TestGraph graph(makeGraphId(0x79));
    const auto properties = testDeviceProperties();
    const auto definitions = manager.unsortedDefinitions(MatchContext{graph, 0, properties});

    ASSERT_EQ(definitions.size(), 1U);
    EXPECT_EQ(definitions.front()->getIntMetadata(BLOCK_SIZE), 256);
    EXPECT_EQ(definitions.front()->name, "kernel_sibling");
    EXPECT_TRUE(recorder.hasLogContaining(HIPDNN_SEV_ERROR, "kernel 'kernel_hsaco'"))
        << recorder.getRecordedLogsAsString();
}

namespace
{

/// A FLOAT kernel packaged as kpack with @p signature.
KernelDescriptor makeKpackKernel(const DescriptorId& id,
                                 const std::string& name,
                                 int64_t blockSize,
                                 const std::vector<KernelArgument>& signature)
{
    KernelDescriptor kernel = makeKernel(id, name, blockSize, "FLOAT");
    kernel.source = makeKpackSource();
    kernel.source.signature = signature;
    return kernel;
}

/// The catalog of one pack holding @p kernels under a declarative UDD whose launch passes
/// only the workspace, for the graph and device the other tests here use.
std::vector<KernelDefinition>
    definitionsUnderDeclarativeLaunch(const std::vector<KernelDescriptor>& kernels)
{
    const ScopedSymbols symbols("test.graph", acceptGraph, "test.kernel", countingFloatKernels);
    const auto criterion = scopedGraphMatcher("test.graph_criterion", &acceptCriterion);

    KernelDescriptorPack pack = makePack({KERNEL_MATCHER_ID});
    pack.kernels = kernels;

    const StateManager manager(makeSchema(),
                               makeTestMatchers(),
                               {makeDeclarativeDispatch<TestHandle>(workspaceOnlyLaunch())},
                               {pack},
                               std::make_shared<NativeKernelHeuristic>(SCORE_SYMBOL),
                               GraphMatch{});

    const TestGraph graph(makeGraphId(0x90));
    const auto properties = testDeviceProperties();
    std::vector<KernelDefinition> owned;
    for(const KernelDefinition* definition :
        manager.unsortedDefinitions(MatchContext{graph, 0, properties}))
    {
        owned.push_back(*definition);
    }
    return owned;
}

} // namespace

/// The declarative handler reads the launch from the kernel it is handed, so every kernel
/// of a declarative pack carries its UDD's compiled launch.
TEST(TestKernelIngestorStateManager, AttachesTheDeclarativeLaunchToEveryKernelOfItsPack)
{
    const auto definitions = definitionsUnderDeclarativeLaunch(
        {makeKpackKernel(testId(0x91), "kernel_64", 64, {{"global_buffer", 8, 0, ""}}),
         makeKpackKernel(testId(0x92), "kernel_256", 256, {{"global_buffer", 8, 0, ""}})});

    ASSERT_EQ(definitions.size(), 2U);
    for(const auto& definition : definitions)
    {
        ASSERT_NE(definition.launch, nullptr) << definition.name;
        EXPECT_EQ(definition.launch->source(), workspaceOnlyLaunch()) << definition.name;
    }
}

/// A declarative launch carries no compile options, so it runs precompiled code only: an
/// EMBEDDED_SOURCE kernel under it is dropped alone, and its sibling still serves.
TEST(TestKernelIngestorStateManager, DropsAnEmbeddedSourceKernelUnderADeclarativeLaunch)
{
    const auto recorder
        = hipdnn_test_sdk::utilities::SharedLogRecorder::withOverrideLevel(HIPDNN_SEV_ERROR);

    const auto definitions = definitionsUnderDeclarativeLaunch(
        {makeKernel(testId(0x93), "embedded", 64, "FLOAT"),
         makeKpackKernel(testId(0x94), "kpack", 256, {{"global_buffer", 8, 0, ""}})});

    ASSERT_EQ(definitions.size(), 1U);
    EXPECT_EQ(definitions.front().name, "kpack");
    EXPECT_TRUE(recorder.hasLogContaining(HIPDNN_SEV_ERROR, "kernel 'embedded'"))
        << recorder.getRecordedLogsAsString();
    EXPECT_TRUE(recorder.hasLogContaining(HIPDNN_SEV_ERROR, "precompiled kernels only"))
        << recorder.getRecordedLogsAsString();
}

/// The launch marshals exactly what its args_signature lists, so a kernel packaged with a
/// different argument count, kind or size could never launch. An empty packaged signature
/// is a kernel that takes no arguments, not an unknown one. Each is dropped alone.
TEST(TestKernelIngestorStateManager, DropsAKernelWhoseSignatureDisagreesWithTheDeclarativeLaunch)
{
    const std::vector<std::pair<std::string, std::vector<KernelArgument>>> mismatches{
        {"count", {{"global_buffer", 8, 0, ""}, {"global_buffer", 8, 8, ""}}},
        {"none", {}},
        {"kind", {{"by_value", 8, 0, ""}}},
        {"size", {{"global_buffer", 4, 0, ""}}}};
    for(const auto& [label, signature] : mismatches)
    {
        SCOPED_TRACE(label);
        const auto recorder
            = hipdnn_test_sdk::utilities::SharedLogRecorder::withOverrideLevel(HIPDNN_SEV_ERROR);

        const auto definitions = definitionsUnderDeclarativeLaunch(
            {makeKpackKernel(testId(0x95), "mismatched", 64, signature),
             makeKpackKernel(testId(0x96), "matching", 256, {{"global_buffer", 8, 0, ""}})});

        ASSERT_EQ(definitions.size(), 1U);
        EXPECT_EQ(definitions.front().name, "matching");
        EXPECT_TRUE(recorder.hasLogContaining(HIPDNN_SEV_ERROR, "kernel 'mismatched'"))
            << recorder.getRecordedLogsAsString();
    }
}

/// A packaged signature that records argument names (a kernel clang did not compile as
/// `extern "C"`) must carry the authored names in order, or the launch would pass operands to
/// the wrong parameters. One that records none, as for an `extern "C"` kernel, matches on
/// kind and size alone. The launch's only argument is named `ws`.
TEST(TestKernelIngestorStateManager, DropsAKernelWhoseNamedSignatureDisagreesWithTheLaunchsNames)
{
    const auto recorder
        = hipdnn_test_sdk::utilities::SharedLogRecorder::withOverrideLevel(HIPDNN_SEV_ERROR);

    const auto definitions = definitionsUnderDeclarativeLaunch(
        {makeKpackKernel(testId(0x97), "misnamed", 64, {{"global_buffer", 8, 0, "workspace"}}),
         makeKpackKernel(testId(0x98), "named", 256, {{"global_buffer", 8, 0, "ws"}}),
         makeKpackKernel(testId(0x99), "unnamed", 512, {{"global_buffer", 8, 0, ""}})});

    std::vector<std::string> names;
    names.reserve(definitions.size());
    for(const auto& definition : definitions)
    {
        names.push_back(definition.name);
    }
    EXPECT_EQ(names, (std::vector<std::string>{"named", "unnamed"}));
    EXPECT_TRUE(recorder.hasLogContaining(HIPDNN_SEV_ERROR, "kernel 'misnamed'"))
        << recorder.getRecordedLogsAsString();
}

namespace
{

/// A native handler that launches the named stages of a multi-launch kernel. Its stages are
/// the only thing it declares; the checks under test never call prepare or launch.
class LaunchesHandler : public NoopDispatchHandler<TestHandle>
{
public:
    explicit LaunchesHandler(std::set<std::string> launches)
        : _launches(std::move(launches))
    {
    }

    std::set<std::string> launchNames() const override
    {
        return _launches;
    }

private:
    std::set<std::string> _launches;
};

/// The catalog of one pack holding @p kernels under a handler that launches
/// @p handlerLaunches, for the graph and device the other tests here use.
std::vector<KernelDefinition> definitionsUnderHandler(const std::set<std::string>& handlerLaunches,
                                                      const std::vector<KernelDescriptor>& kernels)
{
    const ScopedSymbols symbols("test.graph", acceptGraph, "test.kernel", countingFloatKernels);
    const auto criterion = scopedGraphMatcher("test.graph_criterion", &acceptCriterion);
    const LaunchesHandler handler(handlerLaunches);
    const ScopedDispatchRegistration<TestHandle> registration("test.dispatch", handler);

    KernelDescriptorPack pack = makePack({KERNEL_MATCHER_ID});
    pack.kernels = kernels;

    const StateManager manager(makeSchema(),
                               makeTestMatchers(),
                               makeTestDispatches(),
                               {pack},
                               std::make_shared<NativeKernelHeuristic>(SCORE_SYMBOL),
                               std::string{});

    const TestGraph graph(makeGraphId(0x80));
    const auto properties = testDeviceProperties();
    // The manager owns the definitions the pointers address, so hand back copies.
    std::vector<KernelDefinition> owned;
    for(const KernelDefinition* definition :
        manager.unsortedDefinitions(MatchContext{graph, 0, properties}))
    {
        owned.push_back(*definition);
    }
    return owned;
}

} // namespace

/// RFC 0017 §8.6: a kernel that applicability accepts must be launchable. A handler launches
/// the launches it declares, so a kernel carrying the same set is kept, with every entry
/// reaching the definition under its name.
TEST(TestKernelIngestorStateManager, KeepsAMultiLaunchKernelWhoseLaunchesTheHandlerDeclares)
{
    const auto definitions = definitionsUnderHandler(
        {"decode", "merge"},
        {withLaunches(makeKernel(testId(0x81), "decode_merge", 64, "FLOAT"), {"decode", "merge"})});

    ASSERT_EQ(definitions.size(), 1U);
    ASSERT_EQ(definitions.front().sources.size(), 2U);
    EXPECT_EQ(definitions.front().sources.at("decode").symbol, "decode_kernel");
    EXPECT_EQ(definitions.front().sources.at("merge").symbol, "merge_kernel");
}

/// Two launch names may name one kernel (the same library, toc_key and symbol): the handler
/// declares both names, so the kernel is kept and both entries reach the definition.
TEST(TestKernelIngestorStateManager, KeepsAKernelWhoseTwoLaunchesNameOneKernel)
{
    auto kernel = withLaunches(makeKernel(testId(0x8C), "twice", 64, "FLOAT"), {"decode", "merge"});
    kernel.sources.at("merge") = kernel.sources.at("decode");

    const auto definitions = definitionsUnderHandler({"decode", "merge"}, {kernel});

    ASSERT_EQ(definitions.size(), 1U);
    ASSERT_EQ(definitions.front().sources.size(), 2U);
    EXPECT_EQ(definitions.front().sources.at("merge").symbol, "decode_kernel");
    EXPECT_EQ(definitions.front().sources.at("decode").symbol, "decode_kernel");
}

/// A multi-launch kernel is adaptable only if every launch is: with all launches adaptable it
/// is kept, and one launch this build has no adapter for drops the whole kernel (alone -- its
/// sibling still serves) even though the other launch is adaptable.
TEST(TestKernelIngestorStateManager, AMultiLaunchKernelIsAdaptableOnlyIfEveryLaunchIs)
{
    const auto recorder
        = hipdnn_test_sdk::utilities::SharedLogRecorder::withOverrideLevel(HIPDNN_SEV_ERROR);

    const auto allAdaptable
        = withLaunches(makeKernel(testId(0x8D), "all_adaptable", 64, "FLOAT"), {"decode", "merge"});
    auto oneNot
        = withLaunches(makeKernel(testId(0x8E), "one_not", 128, "FLOAT"), {"decode", "merge"});
    oneNot.sources.at("merge").kind = KernelSourceKind::HSACO_FILE;

    const auto definitions = definitionsUnderHandler({"decode", "merge"}, {allAdaptable, oneNot});

    ASSERT_EQ(definitions.size(), 1U);
    EXPECT_EQ(definitions.front().name, "all_adaptable");
    EXPECT_TRUE(recorder.hasLogContaining(HIPDNN_SEV_ERROR, "kernel 'one_not'"))
        << recorder.getRecordedLogsAsString();
}

/// The default handler launches one kernel from `kernel_source`: a two-launch kernel under it
/// would reach prepare() with no `source` to read. Dropped alone -- its sibling still serves.
TEST(TestKernelIngestorStateManager, DropsAMultiLaunchKernelUnderASingleLaunchHandler)
{
    const auto recorder
        = hipdnn_test_sdk::utilities::SharedLogRecorder::withOverrideLevel(HIPDNN_SEV_ERROR);

    const auto definitions = definitionsUnderHandler(
        {},
        {withLaunches(makeKernel(testId(0x82), "decode_merge", 64, "FLOAT"), {"decode", "merge"}),
         makeKernel(testId(0x83), "kernel_sibling", 256, "FLOAT")});

    ASSERT_EQ(definitions.size(), 1U);
    EXPECT_EQ(definitions.front().name, "kernel_sibling");
    EXPECT_TRUE(recorder.hasLogContaining(HIPDNN_SEV_ERROR, "kernel 'decode_merge'"))
        << recorder.getRecordedLogsAsString();
    EXPECT_TRUE(recorder.hasLogContaining(HIPDNN_SEV_ERROR, "{decode, merge}"))
        << recorder.getRecordedLogsAsString();
}

/// The reverse: a handler that launches two stages cannot launch a kernel that has one.
TEST(TestKernelIngestorStateManager, DropsASingleLaunchKernelUnderAMultiLaunchHandler)
{
    const auto recorder
        = hipdnn_test_sdk::utilities::SharedLogRecorder::withOverrideLevel(HIPDNN_SEV_ERROR);

    const auto definitions = definitionsUnderHandler(
        {"decode", "merge"},
        {makeKernel(testId(0x84), "kernel_single", 64, "FLOAT"),
         withLaunches(makeKernel(testId(0x85), "decode_merge", 256, "FLOAT"),
                      {"decode", "merge"})});

    ASSERT_EQ(definitions.size(), 1U);
    EXPECT_EQ(definitions.front().name, "decode_merge");
    EXPECT_TRUE(recorder.hasLogContaining(HIPDNN_SEV_ERROR, "kernel 'kernel_single'"))
        << recorder.getRecordedLogsAsString();
    EXPECT_TRUE(recorder.hasLogContaining(HIPDNN_SEV_ERROR, "(one launch, 'kernel_source')"))
        << recorder.getRecordedLogsAsString();
}

/// The count matching is not enough: a renamed launch is a kernel the handler cannot find
/// the entry of, and a kernel with an extra launch is one it does not launch.
TEST(TestKernelIngestorStateManager, DropsAKernelWhoseLaunchNamesDifferFromTheHandlers)
{
    const auto definitions = definitionsUnderHandler(
        {"decode", "merge"},
        {withLaunches(makeKernel(testId(0x86), "renamed", 64, "FLOAT"), {"decode", "reduce"}),
         withLaunches(makeKernel(testId(0x87), "extra", 128, "FLOAT"),
                      {"decode", "merge", "reduce"}),
         withLaunches(makeKernel(testId(0x88), "missing_one", 192, "FLOAT"), {"merge", "other"}),
         withLaunches(makeKernel(testId(0x89), "exact", 256, "FLOAT"), {"merge", "decode"})});

    ASSERT_EQ(definitions.size(), 1U);
    EXPECT_EQ(definitions.front().name, "exact");
}

/// A dropped kernel claims nothing. The two kernels below share their whole metadata tuple and
/// arch, which the state manager refuses to construct if both claim it, so the one that survives
/// loading is proof the dropped one never reached the claim.
TEST(TestKernelIngestorStateManager, ADroppedMultiLaunchKernelDoesNotClaimItsMetadataTuple)
{
    const auto definitions = definitionsUnderHandler(
        {},
        {withLaunches(makeKernel(testId(0x8A), "dropped", 64, "FLOAT"), {"decode", "merge"}),
         makeKernel(testId(0x8B), "kept", 64, "FLOAT")});

    ASSERT_EQ(definitions.size(), 1U);
    EXPECT_EQ(definitions.front().name, "kept");
}

/// `source.library` is relative, so a definition is only usable together with the
/// directory of the descriptor that declared it. The state manager carries the anchor
/// through unchanged; the loader is what fills it.
TEST(TestKernelIngestorStateManager, CarriesTheOriginDirectoryIntoTheDefinition)
{
    const ScopedSymbols symbols("test.graph", acceptGraph, "test.kernel", countingFloatKernels);
    const auto criterion = scopedGraphMatcher("test.graph_criterion", &acceptCriterion);
    const std::filesystem::path origin("/descriptors/gfx942");

    KernelDescriptorPack pack = makePack({KERNEL_MATCHER_ID});
    KernelDescriptor kernel = makeKernel(testId(0x7B), "kernel_kpack", 64, "FLOAT");
    kernel.source = makeKpackSource();
    kernel.originDirectory = origin;
    pack.kernels = {kernel};

    const StateManager manager(makeSchema(),
                               makeTestMatchers(),
                               makeTestDispatches(),
                               {pack},
                               std::make_shared<NativeKernelHeuristic>(SCORE_SYMBOL),
                               std::string{});

    const TestGraph graph(makeGraphId(0x7B));
    const auto properties = testDeviceProperties();
    const auto definitions = manager.unsortedDefinitions(MatchContext{graph, 0, properties});

    ASSERT_EQ(definitions.size(), 1U);
    EXPECT_EQ(definitions.front()->originDirectory, origin);
}

struct StateManagerConstructionThrowCase
{
    std::string name;
    std::string expectedMessageSubstring;
    std::function<std::unique_ptr<StateManager>()> construct;
};

class TestKernelIngestorStateManagerConstructionThrows
    : public ::testing::TestWithParam<StateManagerConstructionThrowCase>
{
};

TEST_P(TestKernelIngestorStateManagerConstructionThrows, RejectsAtConstruction)
{
    const ScopedSymbols symbols("test.graph", acceptGraph, "test.kernel", countingFloatKernels);
    const auto criterion = scopedGraphMatcher("test.graph_criterion", &acceptCriterion);

    try
    {
        GetParam().construct();
        FAIL() << "expected std::invalid_argument";
    }
    catch(const std::invalid_argument& error)
    {
        EXPECT_NE(std::string(error.what()).find(GetParam().expectedMessageSubstring),
                  std::string::npos)
            << "message did not explain the rejection: " << error.what();
    }
}

INSTANTIATE_TEST_SUITE_P(
    EagerValidationChecks,
    TestKernelIngestorStateManagerConstructionThrows,
    ::testing::Values(
        StateManagerConstructionThrowCase{
            "RejectsAKernelOmittingAFieldWithNoDefault",
            "which declares no default",
            [] {
                KernelDescriptorPack pack = makePack({GRAPH_MATCHER_ID, KERNEL_MATCHER_ID});
                KernelDescriptor missingDtype;
                missingDtype.id = testId(0x71);
                missingDtype.name = "kernel_missing_dtype";
                missingDtype.metadata = {{BLOCK_SIZE, MetadataValue{int64_t{64}}}};
                pack.kernels = {missingDtype};
                return std::make_unique<StateManager>(
                    makeSchema(),
                    makeTestMatchers(),
                    makeTestDispatches(),
                    std::vector<KernelDescriptorPack>{pack},
                    std::make_shared<NativeKernelHeuristic>(SCORE_SYMBOL),
                    std::string{});
            }},
        StateManagerConstructionThrowCase{
            "RejectsAKernelSupplyingAFieldTheSchemaDoesNotDeclare",
            "does not declare",
            [] {
                KernelDescriptorPack pack = makePack({GRAPH_MATCHER_ID, KERNEL_MATCHER_ID});
                KernelDescriptor undeclared;
                undeclared.id = testId(0x74);
                undeclared.name = "kernel_undeclared_field";
                undeclared.metadata = {{BLOCK_SIZE, MetadataValue{int64_t{64}}},
                                       {DTYPE, MetadataValue{std::string{"FLOAT"}}},
                                       {"blocksize", MetadataValue{int64_t{128}}}};
                pack.kernels = {undeclared};
                return std::make_unique<StateManager>(
                    makeSchema(),
                    makeTestMatchers(),
                    makeTestDispatches(),
                    std::vector<KernelDescriptorPack>{pack},
                    std::make_shared<NativeKernelHeuristic>(SCORE_SYMBOL),
                    std::string{});
            }},
        StateManagerConstructionThrowCase{
            "RejectsAKernelSupplyingAFieldOfTheWrongType",
            "a value of the wrong type",
            [] {
                KernelDescriptorPack pack = makePack({GRAPH_MATCHER_ID, KERNEL_MATCHER_ID});
                KernelDescriptor wrongType;
                wrongType.id = testId(0x72);
                wrongType.name = "kernel_wrong_type";
                wrongType.metadata = {{BLOCK_SIZE, MetadataValue{std::string{"64"}}},
                                      {DTYPE, MetadataValue{std::string{"FLOAT"}}}};
                pack.kernels = {wrongType};
                return std::make_unique<StateManager>(
                    makeSchema(),
                    makeTestMatchers(),
                    makeTestDispatches(),
                    std::vector<KernelDescriptorPack>{pack},
                    std::make_shared<NativeKernelHeuristic>(SCORE_SYMBOL),
                    std::string{});
            }},
        StateManagerConstructionThrowCase{
            "RejectsAPackNamingAnUnknownMatcher",
            "names unknown matcher",
            [] {
                return std::make_unique<StateManager>(
                    makeSchema(),
                    std::vector<MatchDescriptor>{},
                    makeTestDispatches(),
                    std::vector<KernelDescriptorPack>{makePack({testId(0xFF)})},
                    std::make_shared<NativeKernelHeuristic>(SCORE_SYMBOL),
                    std::string{});
            }},
        StateManagerConstructionThrowCase{
            "RejectsAPackNamingAnUnknownDispatchDescriptor",
            "names unknown dispatch descriptor",
            [] {
                return std::make_unique<StateManager>(
                    makeSchema(),
                    makeTestMatchers(),
                    std::vector<DispatchDescriptor>{},
                    std::vector<KernelDescriptorPack>{makePack({GRAPH_MATCHER_ID})},
                    std::make_shared<NativeKernelHeuristic>(SCORE_SYMBOL),
                    std::string{});
            }},
        StateManagerConstructionThrowCase{
            "RejectsTwoKernelsSharingAMetadataTuple",
            "duplicates the metadata tuple",
            [] {
                KernelDescriptorPack pack = makePack({GRAPH_MATCHER_ID});
                pack.kernels.push_back(makeKernel(testId(0x73), "kernel_duplicate", 64, "FLOAT"));
                return std::make_unique<StateManager>(
                    makeSchema(),
                    makeTestMatchers(),
                    makeTestDispatches(),
                    std::vector<KernelDescriptorPack>{pack},
                    std::make_shared<NativeKernelHeuristic>(SCORE_SYMBOL),
                    std::string{});
            }},
        StateManagerConstructionThrowCase{
            "RejectsTwoKernelsSharingAKernelId",
            "is declared twice on an arch both declarations reach",
            [] {
                KernelDescriptorPack pack = makePack({GRAPH_MATCHER_ID});
                // testId(0x64) is already "kernel_64_float"; this one differs in tuple only.
                pack.kernels.push_back(makeKernel(testId(0x64), "kernel_same_id", 512, "FLOAT"));
                return std::make_unique<StateManager>(
                    makeSchema(),
                    makeTestMatchers(),
                    makeTestDispatches(),
                    std::vector<KernelDescriptorPack>{pack},
                    std::make_shared<NativeKernelHeuristic>(SCORE_SYMBOL),
                    "test.graph");
            }},
        // The tuple is the completed one: a kernel leaving BLOCK_SIZE to its default of 64
        // is kernel_64_half under another spelling.
        StateManagerConstructionThrowCase{
            "RejectsAKernelWhoseDefaultCompletesToAnotherKernelsTuple",
            "duplicates the metadata tuple",
            [] {
                KernelDescriptorPack pack = makePack({GRAPH_MATCHER_ID});
                KernelDescriptor defaulted;
                defaulted.id = testId(0x75);
                defaulted.name = "kernel_defaulted_half";
                defaulted.metadata = {{DTYPE, MetadataValue{std::string{"HALF"}}}};
                pack.kernels.push_back(defaulted);
                return std::make_unique<StateManager>(
                    makeSchema(),
                    makeTestMatchers(),
                    makeTestDispatches(),
                    std::vector<KernelDescriptorPack>{pack},
                    std::make_shared<NativeKernelHeuristic>(SCORE_SYMBOL),
                    std::string{});
            }},
        // Overlapping lists need not be equal: a gfx942 device satisfies both, so the
        // tuple really is ambiguous. Plain string equality would let this construct.
        StateManagerConstructionThrowCase{
            "RejectsTwoPacksSharingATupleUnderOverlappingArch",
            "duplicates the metadata tuple",
            [] {
                auto first = makePack({GRAPH_MATCHER_ID}, {"gfx942"});
                first.kernels = {makeKernel(testId(0x93), "kernel_narrow", 64, "FLOAT")};
                auto second = makePack({GRAPH_MATCHER_ID}, {"gfx942", "gfx950"});
                second.id = testId(0x94);
                second.kernels = {makeKernel(testId(0x95), "kernel_broad", 64, "FLOAT")};
                return std::make_unique<StateManager>(
                    makeSchema(),
                    makeTestMatchers(),
                    makeTestDispatches(),
                    std::vector<KernelDescriptorPack>{first, second},
                    std::make_shared<NativeKernelHeuristic>(SCORE_SYMBOL),
                    std::string{});
            }},
        StateManagerConstructionThrowCase{
            "RejectsADuplicateMatchDescriptorId",
            "duplicate match descriptor id",
            [] {
                std::vector<MatchDescriptor> matchers = makeTestMatchers();
                matchers.push_back({GRAPH_MATCHER_ID,
                                    "a different matcher entirely",
                                    MatchScope::KERNEL,
                                    "test.kernel"});
                return std::make_unique<StateManager>(
                    makeSchema(),
                    matchers,
                    makeTestDispatches(),
                    std::vector<KernelDescriptorPack>{makePack({GRAPH_MATCHER_ID})},
                    std::make_shared<NativeKernelHeuristic>(SCORE_SYMBOL),
                    std::string{});
            }},
        StateManagerConstructionThrowCase{
            "RejectsADuplicateDispatchDescriptorId",
            "duplicate dispatch descriptor id",
            [] {
                std::vector<DispatchDescriptor> dispatches = makeTestDispatches();
                dispatches.push_back(
                    {DISPATCH_ID, "a different dispatch entirely", "test.dispatch"});
                return std::make_unique<StateManager>(
                    makeSchema(),
                    makeTestMatchers(),
                    dispatches,
                    std::vector<KernelDescriptorPack>{makePack({GRAPH_MATCHER_ID})},
                    std::make_shared<NativeKernelHeuristic>(SCORE_SYMBOL),
                    std::string{});
            }},
        StateManagerConstructionThrowCase{
            "RejectsANullCompiledPattern",
            "null compiled graph pattern",
            [] {
                return std::make_unique<StateManager>(
                    makeSchema(),
                    makeTestMatchers(),
                    makeTestDispatches(),
                    std::vector<KernelDescriptorPack>{makePack({GRAPH_MATCHER_ID})},
                    std::make_shared<NativeKernelHeuristic>(SCORE_SYMBOL),
                    GraphMatch{std::shared_ptr<const CompiledGraphPattern>{}});
            }},
        StateManagerConstructionThrowCase{"RejectsAMissingHeuristic",
                                          "requires a heuristic",
                                          [] {
                                              return std::make_unique<StateManager>(
                                                  makeSchema(),
                                                  std::vector<MatchDescriptor>{},
                                                  std::vector<DispatchDescriptor>{},
                                                  std::vector<KernelDescriptorPack>{},
                                                  nullptr,
                                                  std::string{});
                                          }}),
    [](const ::testing::TestParamInfo<StateManagerConstructionThrowCase>& info) {
        return info.param.name;
    });

namespace
{

/// Keeps only kernels whose block_size is at least 256, by index position -- for a test
/// registered under a kernel-scoped matcher's own symbol (see CandidateFilterFn).
std::vector<bool> keepBlockSizeAtLeast256(const MatchContext& /*context*/,
                                          const BoundTokens& /*bound*/,
                                          const std::vector<const KernelDefinition*>& candidates)
{
    std::vector<bool> kept;
    kept.reserve(candidates.size());
    for(const auto* kernel : candidates)
    {
        kept.push_back(kernel->getIntMetadata(BLOCK_SIZE) >= 256);
    }
    return kept;
}

/// Always answers one flag short, to exercise the length-mismatch guard.
std::vector<bool> returnsOneFlagTooFew(const MatchContext& /*context*/,
                                       const BoundTokens& /*bound*/,
                                       const std::vector<const KernelDefinition*>& candidates)
{
    return std::vector<bool>(candidates.empty() ? 0 : candidates.size() - 1, true);
}

/// Counts how often it is called with the graph match's own bound token present, and keeps
/// every candidate -- for a test asserting the filter sees what the kernel matchers see.
int filterSawBoundTokenCount = 0;

std::vector<bool> countBoundTokenSightings(const MatchContext& /*context*/,
                                           const BoundTokens& bound,
                                           const std::vector<const KernelDefinition*>& candidates)
{
    if(tryGetBoundInt(bound, "test.bound_token") == BOUND_TOKEN_VALUE)
    {
        ++filterSawBoundTokenCount;
    }
    return std::vector<bool>(candidates.size(), true);
}

/// Two distinct KernelPrepareFn identities (pointer equality decides "different" in
/// prepareDefinitions()), for a pack listing both their matchers.
std::shared_ptr<const void> prepareAsFirstPayload(const KernelDefinition& /*kernel*/)
{
    return std::make_shared<int>(1);
}

std::shared_ptr<const void> prepareAsSecondPayload(const KernelDefinition& /*kernel*/)
{
    return std::make_shared<int>(2);
}

/// RAII registration of a CandidateFilterFn under a kernel-scoped matcher's own symbol
/// (resolveCandidateFilters() looks the filter up by that same symbol).
class ScopedCandidateFilter
{
public:
    ScopedCandidateFilter(std::string symbol, CandidateFilterFn filter)
        : _symbol(std::move(symbol))
    {
        CandidateFilterRegistry::registerSymbol(_symbol, filter);
    }

    ~ScopedCandidateFilter()
    {
        CandidateFilterRegistry::unregisterSymbol(_symbol);
    }

    ScopedCandidateFilter(const ScopedCandidateFilter&) = delete;
    ScopedCandidateFilter& operator=(const ScopedCandidateFilter&) = delete;

private:
    std::string _symbol;
};

} // namespace

/// A CandidateFilterFn registered under KERNEL_MATCHER_ID's own symbol narrows the whole
/// set admitted across every pack listing that matcher, as one sharded run (not once per
/// pack), and what survives keeps its original pack-then-kernel order.
TEST(TestKernelIngestorStateManager, ACandidateFilterNarrowsASetSharedAcrossPacksKeepingOrder)
{
    const ScopedSymbols symbols("test.graph", acceptGraph, "test.kernel", countingFloatKernels);
    const auto criterion = scopedGraphMatcher("test.graph_criterion", &acceptCriterion);
    const ScopedCandidateFilter filter("test.kernel", &keepBlockSizeAtLeast256);

    const auto first = makePack({GRAPH_MATCHER_ID, KERNEL_MATCHER_ID});
    auto second = makePack({GRAPH_MATCHER_ID, KERNEL_MATCHER_ID});
    second.id = testId(0x86);
    second.kernels = {makeKernel(testId(0x87), "second_pack_small", 32, "FLOAT"),
                      makeKernel(testId(0x88), "second_pack_big", 512, "FLOAT")};

    const StateManager manager(makeSchema(),
                               makeTestMatchers(),
                               makeTestDispatches(),
                               {first, second},
                               std::make_shared<NativeKernelHeuristic>(SCORE_SYMBOL),
                               "test.graph");

    const TestGraph graph(makeGraphId(0x89));
    const auto properties = testDeviceProperties();
    const auto catalog = manager.unsortedCatalog(MatchContext{graph, 0, properties});

    std::vector<DescriptorId> survivingIds;
    survivingIds.reserve(catalog.entries.size());
    for(const KernelDefinition* entry : catalog.entries)
    {
        survivingIds.push_back(entry->kernelId);
    }
    // first's kernel_256_float, then second's second_pack_big: both packs' small (64) and
    // first's kernel_64_half (wrong dtype, pruned before the filter even runs) are dropped.
    EXPECT_EQ(survivingIds, (std::vector<DescriptorId>{testId(0x65), testId(0x88)}));
}

/// A filter that answers a different number of flags than it was asked about is the
/// author's bug, not a narrowed set: it must throw rather than silently misattribute a
/// flag to the wrong kernel.
TEST(TestKernelIngestorStateManager, ACandidateFilterReturningTheWrongLengthThrows)
{
    const ScopedSymbols symbols("test.graph", acceptGraph, "test.kernel", countingFloatKernels);
    const auto criterion = scopedGraphMatcher("test.graph_criterion", &acceptCriterion);
    const ScopedCandidateFilter filter("test.kernel", &returnsOneFlagTooFew);

    const StateManager manager(makeSchema(),
                               makeTestMatchers(),
                               makeTestDispatches(),
                               {makePack({GRAPH_MATCHER_ID, KERNEL_MATCHER_ID})},
                               std::make_shared<NativeKernelHeuristic>(SCORE_SYMBOL),
                               "test.graph");

    const TestGraph graph(makeGraphId(0x8A));
    const auto properties = testDeviceProperties();
    EXPECT_THROW(manager.unsortedCatalog(MatchContext{graph, 0, properties}), std::runtime_error);
}

/// The graph match's bound tokens must reach the candidate filter, not just the
/// kernel-scoped matchers: NativeHooks.hpp promises the filter "only the widest variant
/// the graph admits", which requires seeing what the graph matched.
TEST(TestKernelIngestorStateManager, ACandidateFilterSeesTheGraphsBoundTokens)
{
    filterSawBoundTokenCount = 0;
    const ScopedSymbols symbols("test.graph", acceptGraph, "test.kernel", countingFloatKernels);
    const auto criterion = scopedGraphMatcher("test.graph_criterion", &acceptCriterion);
    const ScopedCandidateFilter filter("test.kernel", &countBoundTokenSightings);

    const StateManager manager(makeSchema(),
                               makeTestMatchers(),
                               makeTestDispatches(),
                               {makePack({GRAPH_MATCHER_ID, KERNEL_MATCHER_ID})},
                               std::make_shared<NativeKernelHeuristic>(SCORE_SYMBOL),
                               "test.graph");

    const TestGraph graph(makeGraphId(0x8D));
    const auto properties = testDeviceProperties();
    manager.unsortedCatalog(MatchContext{graph, 0, properties});

    EXPECT_EQ(filterSawBoundTokenCount, 1);
}

/// Two kernel-scoped matchers on one pack must agree on at most one KernelPrepareFn: a
/// kernel carries a single prepared payload, so two different preparers naming the same
/// pack is the descriptor's mistake.
TEST(TestKernelIngestorStateManager, TwoMatchersWithDifferentPreparersInOnePackThrows)
{
    const ScopedBlockSizeScore score;
    GraphMatchRegistry::registerSymbol("test.graph", &acceptGraph);
    const auto firstKernelMatcher = testId(0x8B);
    const auto secondKernelMatcher = testId(0x8C);
    KernelMatcherRegistry::registerSymbol("test.kernel_matcher.first", &acceptFloatKernels);
    KernelMatcherRegistry::registerSymbol("test.kernel_matcher.second", &acceptFloatKernels);
    KernelPrepareRegistry::registerSymbol("test.kernel_matcher.first", &prepareAsFirstPayload);
    KernelPrepareRegistry::registerSymbol("test.kernel_matcher.second", &prepareAsSecondPayload);

    const auto pack = makePack({firstKernelMatcher, secondKernelMatcher});
    EXPECT_THROW(
        (StateManager(
            makeSchema(),
            {{firstKernelMatcher, "first", MatchScope::KERNEL, "test.kernel_matcher.first"},
             {secondKernelMatcher, "second", MatchScope::KERNEL, "test.kernel_matcher.second"}},
            makeTestDispatches(),
            {pack},
            std::make_shared<NativeKernelHeuristic>(SCORE_SYMBOL),
            "test.graph")),
        std::invalid_argument);

    KernelMatcherRegistry::unregisterSymbol("test.kernel_matcher.first");
    KernelMatcherRegistry::unregisterSymbol("test.kernel_matcher.second");
    KernelPrepareRegistry::unregisterSymbol("test.kernel_matcher.first");
    KernelPrepareRegistry::unregisterSymbol("test.kernel_matcher.second");
    GraphMatchRegistry::unregisterSymbol("test.graph");
}

TEST(TestKernelIngestorStateManager, ConstructionOverANullSharedStateThrows)
{
    EXPECT_THROW((StateManager{std::shared_ptr<const KernelIngestorSharedState<TestHandle>>{}}),
                 std::invalid_argument);
}

TEST(TestKernelIngestorStateManager, MakeEngineOverANullSharedStateThrows)
{
    const StubDeviceResolver resolver;
    DescriptorSet set;
    set.engine = makeEngineWithKnobs({});

    EXPECT_THROW(
        (makeEngine<StubHandle, StubSettings, StubContext>(
            set, std::shared_ptr<const KernelIngestorSharedState<StubHandle>>{}, resolver)),
        std::invalid_argument);
}

/// A catalog's entries point into the shared state's definitions, not the manager: holding
/// the shared state (sharedState()) independently of the manager keeps them valid, and
/// unchanged, after that manager is destroyed -- as Container churn can leave a caller
/// holding the shared state past its manager's lifetime.
TEST(TestKernelIngestorStateManager, ACatalogOutlivesTheManagerThatProducedItsSharedState)
{
    const ScopedSymbols symbols("test.graph", acceptGraph, "test.kernel", countingFloatKernels);
    auto manager = makeStateManager();
    const auto state = manager->sharedState();
    const TestGraph graph(makeGraphId(0x91));
    const auto properties = testDeviceProperties();
    const auto catalog = manager->unsortedCatalog(MatchContext{graph, 0, properties});
    ASSERT_FALSE(catalog.entries.empty());
    const auto expectedKernelId = catalog.entries.front()->kernelId;
    const auto expectedPackId = catalog.entries.front()->packId;

    manager.reset();

    ASSERT_FALSE(catalog.entries.empty());
    EXPECT_EQ(catalog.entries.front()->kernelId, expectedKernelId);
    EXPECT_EQ(catalog.entries.front()->packId, expectedPackId);
}

/// Two managers over one shared state (as separate Containers get per
/// KernelIngestorEngine.cpp's shared-state discovery) keep their own winner cache: a
/// winner recorded through one is invisible to the other.
TEST(TestKernelIngestorStateManager, TwoManagersOverOneSharedStateKeepSeparateWinnerCaches)
{
    const ScopedSymbols symbols("test.graph", acceptGraph, "test.kernel", countingFloatKernels);
    const auto state = makeStateManager()->sharedState();
    const StateManager first(state);
    const StateManager second(state);

    const TestGraph graph(makeGraphId(0x92));
    const auto properties = testDeviceProperties();
    const WinnerKey key{hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphContentKey{graph},
                        DeviceKey{properties}};
    const WinnerRecord record{{testId(0x93), testId(0x94), testId(0x95), 1.0}};

    first.recordWinner(key, record, WinnerWriteCause::FRESH_MISS);

    EXPECT_TRUE(first.winnerFor(key).has_value());
    EXPECT_FALSE(second.winnerFor(key).has_value())
        << "a winner cache is each manager's own, not shared with the state";
}

TEST(TestKernelIngestorStateManager, MakeEngineRejectsANullStateManager)
{
    const StubDeviceResolver resolver;
    DescriptorSet set;
    set.engine = makeEngineWithKnobs({});

    EXPECT_THROW((makeEngine<StubHandle, StubSettings, StubContext>(
                     set, std::unique_ptr<KernelIngestorStateManager<StubHandle>>{}, resolver)),
                 std::invalid_argument);
}

/// An engine over a prebuilt state manager still carries the set's `predict_engine`
/// bindings: a model the loader refused reports distrust, not a missing model.
TEST(TestKernelIngestorStateManager, MakeEngineOverAPrebuiltStateManagerKeepsPredictionBindings)
{
    using hipdnn_flatbuffers_sdk::data_objects::PredictionStatus;
    const ScopedTestSymbols symbols;
    const StubDeviceResolver resolver;
    DescriptorSet set;
    set.engine = makeEngineWithKnobs({BLOCK_SIZE});
    set.unavailableEnginePredictionArches = {{"tflops", {"default"}}};

    const auto engine
        = makeEngine<StubHandle, StubSettings, StubContext>(set, makeStubStateManager(), resolver);

    StubHandle handle;
    const TestGraph graph(makeGraphId(0x6D));
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::EngineConfigWrapper config(nullptr, 0);
    const auto prediction
        = engine->getPrediction(handle, graph, config, HIPDNN_ENGINE_PREDICTION_ENGINE, true);
    EXPECT_EQ(prediction.status, PredictionStatus::INVALID) << prediction.reason;
    EXPECT_NE(prediction.reason.find("missing or incompatible"), std::string::npos)
        << prediction.reason;
}

} // namespace

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
