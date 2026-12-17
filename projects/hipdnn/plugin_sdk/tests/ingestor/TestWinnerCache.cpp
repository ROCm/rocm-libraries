// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <algorithm>
#include <atomic>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include <hipdnn_data_sdk/utilities/PlatformUtils.hpp>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/GraphContentKey.hpp>
#include <hipdnn_plugin_sdk/ingestor/WinnerCache.hpp>
#include <hipdnn_plugin_sdk/ingestor/WinnerCacheFile.hpp>
#include <hipdnn_test_sdk/utilities/LogRecorder.hpp>

#include "KernelIngestorTestFixtures.hpp"
#include "flatbuffer_utilities/ContentCarryingTestGraph.hpp"

namespace hipdnn_plugin_sdk::ingestor::testing
{
namespace
{

using hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphContentKey;
using hipdnn_flatbuffers_sdk::flatbuffer_utilities::testing::ContentCarryingTestGraph;

KernelDefinition definitionFor(uint8_t kernel, uint8_t pack = 0xF0, uint8_t dispatch = 0xD0)
{
    KernelDefinition definition;
    definition.kernelId = testId(kernel);
    definition.packId = testId(pack);
    definition.dispatchId = testId(dispatch);
    return definition;
}

RankedEntry entryFor(const KernelDefinition& definition, double timeMs)
{
    return RankedEntry{definition.kernelId, definition.packId, definition.dispatchId, timeMs};
}

TEST(TestIngestorWinnerCache, ARecordCoveringEveryCandidateIsCovered)
{
    const auto first = definitionFor(0x01);
    const auto second = definitionFor(0x02);
    const WinnerRecord record{entryFor(second, 1.0), entryFor(first, 2.0)};

    EXPECT_TRUE(recordCovers(record, {&first, &second}));
}

TEST(TestIngestorWinnerCache, ARecordMissingACandidateIsNotCovered)
{
    const auto first = definitionFor(0x01);
    const auto second = definitionFor(0x02);
    const WinnerRecord record{entryFor(first, 2.0)};

    EXPECT_FALSE(recordCovers(record, {&first, &second}));
}

// The asymmetry is the point: a wider record still covers the candidate set. Treating
// extra entries as a failure would re-benchmark on every narrowed knob filter.
TEST(TestIngestorWinnerCache, ARecordWiderThanTheCandidateSetStillCoversIt)
{
    const auto first = definitionFor(0x01);
    const auto second = definitionFor(0x02);
    const WinnerRecord record{entryFor(first, 1.0), entryFor(second, 2.0)};

    EXPECT_TRUE(recordCovers(record, {&first}));
}

TEST(TestIngestorWinnerCache, AnEmptyCandidateSetIsVacuouslyCovered)
{
    EXPECT_TRUE(recordCovers(WinnerRecord{entryFor(definitionFor(0x01), 1.0)}, {}));
}

TEST(TestIngestorWinnerCache, AnEmptyRecordCoversNothing)
{
    const auto candidate = definitionFor(0x01);
    EXPECT_FALSE(recordCovers(WinnerRecord{}, {&candidate}));
}

TEST(TestIngestorWinnerCache, OrderByRecordPutsCandidatesIntoMeasuredOrder)
{
    const auto slow = definitionFor(0x01);
    const auto fast = definitionFor(0x02);
    const WinnerRecord record{entryFor(fast, 0.5), entryFor(slow, 5.0)};

    const auto ordered = orderByRecord(record, {&slow, &fast});

    ASSERT_EQ(ordered.size(), 2U);
    EXPECT_EQ(ordered[0]->kernelId, fast.kernelId) << "the measured winner must come first";
    EXPECT_EQ(ordered[1]->kernelId, slow.kernelId);
}

// Coverage asks "was this kernel measured"; agreement asks "is it still the same kernel".
// A pack replaced between runs can leave the id intact while the kernel behind it moved.
TEST(TestIngestorWinnerCache, OrderByRecordSkipsAnEntryWhosePackNoLongerAgrees)
{
    const auto current = definitionFor(0x01, 0xA1);
    const WinnerRecord record{entryFor(definitionFor(0x01, 0xB2), 1.0)};

    EXPECT_TRUE(orderByRecord(record, {&current}).empty())
        << "a kernel id that now resolves to a different pack is a different kernel";
}

TEST(TestIngestorWinnerCache, OrderByRecordSkipsAnEntryWhoseDispatchNoLongerAgrees)
{
    const auto current = definitionFor(0x01, 0xF0, 0xD1);
    const WinnerRecord record{entryFor(definitionFor(0x01, 0xF0, 0xD2), 1.0)};

    EXPECT_TRUE(orderByRecord(record, {&current}).empty());
}

TEST(TestIngestorWinnerCache, OrderByRecordDropsRecordEntriesAbsentFromTheCandidates)
{
    const auto present = definitionFor(0x01);
    const WinnerRecord record{entryFor(definitionFor(0x02), 0.5), entryFor(present, 1.0)};

    const auto ordered = orderByRecord(record, {&present});

    ASSERT_EQ(ordered.size(), 1U);
    EXPECT_EQ(ordered[0]->kernelId, present.kernelId);
}

// Rank 0's kernelId is present in the candidates, but its pack no longer agrees; the
// entry must be skipped (not treated as terminal), letting rank 1 take over. Distinct
// from the single-entry skip tests above, which only prove exhaustion.
TEST(TestIngestorWinnerCache, OrderByRecordFallsThroughToRankOneWhenRankZeroPackIsStale)
{
    const auto staleRankZero = definitionFor(0x01, 0xA1);
    const auto validRankOne = definitionFor(0x02);
    const WinnerRecord record{entryFor(definitionFor(0x01, 0xB2), 1.0),
                              entryFor(validRankOne, 2.0)};

    const auto ordered = orderByRecord(record, {&staleRankZero, &validRankOne});

    ASSERT_EQ(ordered.size(), 1U);
    EXPECT_EQ(ordered[0]->kernelId, validRankOne.kernelId)
        << "a stale rank 0 must fall through to rank 1, not empty the result";
}

// Same fall-through, but the disagreement is on dispatchId instead of packId.
TEST(TestIngestorWinnerCache, OrderByRecordFallsThroughToRankOneWhenRankZeroDispatchIsStale)
{
    const auto staleRankZero = definitionFor(0x01, 0xF0, 0xD1);
    const auto validRankOne = definitionFor(0x02);
    const WinnerRecord record{entryFor(definitionFor(0x01, 0xF0, 0xD2), 1.0),
                              entryFor(validRankOne, 2.0)};

    const auto ordered = orderByRecord(record, {&staleRankZero, &validRankOne});

    ASSERT_EQ(ordered.size(), 1U);
    EXPECT_EQ(ordered[0]->kernelId, validRankOne.kernelId)
        << "a stale rank 0 must fall through to rank 1, not empty the result";
}

/// The quadratic scans recordCovers and orderByRecord replaced, kept verbatim as the
/// oracle the hashed versions must agree with.
bool referenceRecordCovers(const WinnerRecord& record, const std::vector<KernelDefinition>& kernels)
{
    return std::all_of(kernels.begin(), kernels.end(), [&record](const KernelDefinition& kernel) {
        return std::any_of(record.begin(), record.end(), [&kernel](const RankedEntry& entry) {
            return entry.kernelId == kernel.kernelId;
        });
    });
}

std::vector<KernelDefinition> referenceOrderByRecord(const WinnerRecord& record,
                                                     const std::vector<KernelDefinition>& kernels)
{
    std::vector<KernelDefinition> ordered;
    for(const auto& entry : record)
    {
        const auto match = std::find_if(
            kernels.begin(), kernels.end(), [&entry](const KernelDefinition& kernel) {
                return kernel.kernelId == entry.kernelId && kernel.packId == entry.packId
                       && kernel.dispatchId == entry.dispatchId;
            });
        if(match != kernels.end())
        {
            ordered.push_back(*match);
        }
    }
    return ordered;
}

/// Small id alphabets so collisions are common: repeated kernels in the candidates (the
/// first must win), repeated record entries (each repeats its kernel), ids the record
/// covers under a stale pack or dispatch, and record entries no candidate carries.
TEST(TestIngestorWinnerCache, HashedRecordFunctionsAgreeWithTheLinearScansOnRandomInputs)
{
    std::mt19937 random(0x5eed);
    const auto pick
        = [&random](int bound) { return std::uniform_int_distribution<int>(0, bound - 1)(random); };

    constexpr int TRIALS = 2000;
    for(int trial = 0; trial < TRIALS; ++trial)
    {
        const int kernelAlphabet = 1 + pick(24);
        const int packAlphabet = 1 + pick(3);
        const int dispatchAlphabet = 1 + pick(2);
        const auto randomDefinition = [&] {
            return definitionFor(static_cast<uint8_t>(pick(kernelAlphabet)),
                                 static_cast<uint8_t>(0xA0 + pick(packAlphabet)),
                                 static_cast<uint8_t>(0xD0 + pick(dispatchAlphabet)));
        };

        std::vector<KernelDefinition> kernels(static_cast<size_t>(pick(20)));
        for(size_t index = 0; index < kernels.size(); ++index)
        {
            kernels[index] = randomDefinition();
            // Tells two candidates sharing a triple apart, so "the first one wins" is checked.
            kernels[index].priority = static_cast<int64_t>(index);
        }
        std::vector<const KernelDefinition*> view;
        view.reserve(kernels.size());
        for(const auto& kernel : kernels)
        {
            view.push_back(&kernel);
        }

        WinnerRecord record(static_cast<size_t>(pick(24)));
        for(auto& entry : record)
        {
            // Mostly entries taken from the candidates, so full coverage happens often.
            entry = !kernels.empty() && pick(4) != 0
                        ? entryFor(
                              kernels[static_cast<size_t>(pick(static_cast<int>(kernels.size())))],
                              1.0)
                        : entryFor(randomDefinition(), 1.0);
        }

        ASSERT_EQ(recordCovers(record, view), referenceRecordCovers(record, kernels))
            << "trial " << trial;

        const auto ordered = orderByRecord(record, view);
        const auto expected = referenceOrderByRecord(record, kernels);
        ASSERT_EQ(ordered.size(), expected.size()) << "trial " << trial;
        for(size_t index = 0; index < ordered.size(); ++index)
        {
            ASSERT_EQ(ordered[index]->kernelId, expected[index].kernelId) << "trial " << trial;
            ASSERT_EQ(ordered[index]->packId, expected[index].packId) << "trial " << trial;
            ASSERT_EQ(ordered[index]->dispatchId, expected[index].dispatchId) << "trial " << trial;
            ASSERT_EQ(ordered[index]->priority, expected[index].priority)
                << "trial " << trial << ": a repeated triple must resolve to its first candidate";
        }

        const auto served = orderIfFullyCovered(record, view);
        // Each candidate's priority is its index, so the ordering is a permutation of the
        // candidates exactly when every index appears once among the placed priorities.
        bool isPermutation = expected.size() == kernels.size();
        std::vector<bool> placed(kernels.size(), false);
        for(const auto& kernel : expected)
        {
            const auto index = static_cast<size_t>(kernel.priority);
            if(!isPermutation || placed[index])
            {
                isPermutation = false;
                break;
            }
            placed[index] = true;
        }
        const bool expectServed = referenceRecordCovers(record, kernels) && isPermutation;
        ASSERT_EQ(served.has_value(), expectServed) << "trial " << trial;
        if(served.has_value())
        {
            ASSERT_EQ(served->size(), expected.size()) << "trial " << trial;
            for(size_t index = 0; index < expected.size(); ++index)
            {
                ASSERT_EQ((*served)[index]->priority, expected[index].priority)
                    << "trial " << trial;
                ASSERT_EQ((*served)[index]->kernelId, expected[index].kernelId)
                    << "trial " << trial;
                ASSERT_EQ((*served)[index]->packId, expected[index].packId) << "trial " << trial;
                ASSERT_EQ((*served)[index]->dispatchId, expected[index].dispatchId)
                    << "trial " << trial;
            }
        }
    }
}

TEST(TestIngestorWinnerCache, OrderByRecordResolvesARepeatedTripleToItsFirstCandidate)
{
    auto first = definitionFor(0x01);
    first.priority = 1;
    auto repeat = definitionFor(0x01);
    repeat.priority = 2;
    const WinnerRecord record{entryFor(first, 1.0), entryFor(first, 2.0)};

    const auto ordered = orderByRecord(record, {&first, &repeat});

    ASSERT_EQ(ordered.size(), 2U) << "a repeated record entry repeats its kernel";
    EXPECT_EQ(ordered[0]->priority, 1);
    EXPECT_EQ(ordered[1]->priority, 1);
}

// No record can order two candidates that share a triple: each entry resolves to the
// first of them, so the second is never placed.
TEST(TestIngestorWinnerCache, CandidatesSharingATripleAreNotServed)
{
    auto first = definitionFor(0x01);
    first.priority = 1;
    auto repeat = definitionFor(0x01);
    repeat.priority = 2;
    const WinnerRecord record{entryFor(first, 1.0), entryFor(first, 2.0)};

    EXPECT_FALSE(orderIfFullyCovered(record, {&first, &repeat}).has_value());
}

TEST(TestIngestorWinnerCache, RepeatedEntryDoesNotMakeUpForADroppedStaleCandidate)
{
    const auto a = definitionFor(0x01);
    const auto b = definitionFor(0x02, 0xA1);
    const WinnerRecord record{
        entryFor(a, 1.0), entryFor(a, 2.0), entryFor(definitionFor(0x02, 0xB2), 3.0)};

    EXPECT_FALSE(orderIfFullyCovered(record, {&a, &b}).has_value());
}

TEST(TestIngestorWinnerCache,
     RepeatedEntryDoesNotMakeUpForACandidateSharingItsKernelIdUnderAnotherPack)
{
    const auto first = definitionFor(0x02, 0xA1);
    const auto second = definitionFor(0x02, 0xA2);
    // recordCovers passes here: both candidates share the kernelId the record carries.
    const WinnerRecord record{entryFor(first, 1.0), entryFor(first, 2.0)};

    EXPECT_FALSE(orderIfFullyCovered(record, {&first, &second}).has_value());
}

TEST(TestIngestorWinnerCache,
     RepeatedEntryDoesNotMakeUpForACandidateSharingItsKernelIdUnderAnotherDispatch)
{
    const auto first = definitionFor(0x02, 0xF0, 0xD1);
    const auto second = definitionFor(0x02, 0xF0, 0xD2);
    // recordCovers passes here: both candidates share the kernelId the record carries.
    const WinnerRecord record{entryFor(first, 1.0), entryFor(first, 2.0)};

    EXPECT_FALSE(orderIfFullyCovered(record, {&first, &second}).has_value());
}

TEST(TestIngestorWinnerCache, ARepeatBesideAnEntryForEveryCandidateIsNotServed)
{
    const auto a = definitionFor(0x01);
    const auto b = definitionFor(0x02);
    const WinnerRecord record{entryFor(a, 1.0), entryFor(a, 2.0), entryFor(b, 3.0)};

    EXPECT_FALSE(orderIfFullyCovered(record, {&a, &b}).has_value());
}

TEST(TestIngestorWinnerCache, ARecordShorterThanTheCandidatesIsNotServed)
{
    const auto a = definitionFor(0x01);
    const auto b = definitionFor(0x02);
    const WinnerRecord record{entryFor(a, 1.0)};

    EXPECT_FALSE(orderIfFullyCovered(record, {&a, &b}).has_value());
}

TEST(TestIngestorWinnerCache, CandidatesSharingAKernelIdAreServedWhenTheRecordOrdersEach)
{
    const auto first = definitionFor(0x02, 0xA1);
    const auto second = definitionFor(0x02, 0xA2);
    const WinnerRecord record{entryFor(second, 1.0), entryFor(first, 2.0)};

    const auto served = orderIfFullyCovered(record, {&first, &second});

    ASSERT_TRUE(served.has_value());
    ASSERT_EQ(served->size(), 2U);
    EXPECT_EQ((*served)[0], &second);
    EXPECT_EQ((*served)[1], &first);
}

TEST(TestIngestorWinnerCache, KeysDifferingOnlyInDeviceAreDistinct)
{
    const ContentCarryingTestGraph graph{ContentCarryingTestGraph::Spec{}};
    DeviceProperties first;
    first.gcnArchName = "gfx942";
    DeviceProperties second;
    second.gcnArchName = "gfx950";

    const WinnerKey firstKey{GraphContentKey{graph}, DeviceKey{first}};
    const WinnerKey secondKey{GraphContentKey{graph}, DeviceKey{second}};

    EXPECT_NE(firstKey, secondKey);
    EXPECT_NE(WinnerKeyHash{}(firstKey), WinnerKeyHash{}(secondKey));
}

TEST(TestIngestorWinnerCache, KeysDifferingOnlyInGraphAreDistinct)
{
    ContentCarryingTestGraph::Spec narrow;
    narrow.tensors[0].dims = {4, 8};
    ContentCarryingTestGraph::Spec wide;
    wide.tensors[0].dims = {4, 16};

    DeviceProperties properties;
    properties.gcnArchName = "gfx942";

    const WinnerKey firstKey{GraphContentKey{ContentCarryingTestGraph{narrow}},
                             DeviceKey{properties}};
    const WinnerKey secondKey{GraphContentKey{ContentCarryingTestGraph{wide}},
                              DeviceKey{properties}};

    EXPECT_NE(firstKey, secondKey);
}

TEST(TestIngestorWinnerCache, EmptySlotKeyMatchesAggregateInitKeyAndHash)
{
    const ContentCarryingTestGraph graph{ContentCarryingTestGraph::Spec{}};
    DeviceProperties properties;
    properties.gcnArchName = "gfx942";
    const WinnerKey plain{GraphContentKey{graph}, DeviceKey{properties}};
    const WinnerKey explicitEmpty{GraphContentKey{graph}, DeviceKey{properties}, std::string{}};

    EXPECT_EQ(plain, explicitEmpty);
    EXPECT_EQ(WinnerKeyHash{}(plain), WinnerKeyHash{}(explicitEmpty));
}

TEST(TestIngestorWinnerCache, KeysDifferingOnlyInSlotAreDistinct)
{
    const ContentCarryingTestGraph graph{ContentCarryingTestGraph::Spec{}};
    DeviceProperties properties;
    properties.gcnArchName = "gfx942";
    const WinnerKey unslotted{GraphContentKey{graph}, DeviceKey{properties}};
    const WinnerKey slotA{GraphContentKey{graph}, DeviceKey{properties}, "a"};
    const WinnerKey slotB{GraphContentKey{graph}, DeviceKey{properties}, "b"};

    EXPECT_NE(unslotted, slotA);
    EXPECT_NE(slotA, slotB);
    EXPECT_NE(WinnerKeyHash{}(unslotted), WinnerKeyHash{}(slotA));
    EXPECT_NE(WinnerKeyHash{}(slotA), WinnerKeyHash{}(slotB));
}

TEST(TestIngestorWinnerCache, EqualGraphAndDeviceProduceEqualKeys)
{
    DeviceProperties properties;
    properties.gcnArchName = "gfx942";

    const WinnerKey firstKey{GraphContentKey{ContentCarryingTestGraph{}}, DeviceKey{properties}};
    const WinnerKey secondKey{GraphContentKey{ContentCarryingTestGraph{}}, DeviceKey{properties}};

    EXPECT_EQ(firstKey, secondKey);
    EXPECT_EQ(WinnerKeyHash{}(firstKey), WinnerKeyHash{}(secondKey));
}

// ---------------------------------------------------------------------------
// The cache inside KernelIngestorStateManager: no eviction, the soft growth-warning
// threshold, ordering a covering record, and thread safety
// ---------------------------------------------------------------------------

/// Builds a distinct key per index without needing a distinct graph: the device half is
/// enough to separate them, and it keeps the loop cheap.
WinnerKey keyForIndex(const ContentCarryingTestGraph& graph, int index)
{
    DeviceProperties properties;
    properties.gcnArchName = "gfx942";
    properties.warpSize = 64;
    properties.multiProcessorCount = index;
    return WinnerKey{GraphContentKey{graph}, DeviceKey{properties}};
}

/// RFC 0019 §9.2: the winner cache is capacity-bounded.
TEST(TestIngestorWinnerCacheStateManager, TheWinnerCacheHoldsNoMoreEntriesThanItsCapacity)
{
    const ScopedSymbols symbols("test.graph", acceptGraph, "test.kernel", countingFloatKernels);
    constexpr size_t CAPACITY = 4;
    // No engine name, so nothing reaches disk: this is purely about the in-memory bound.
    const auto manager = makeIdentifiedStateManager(EngineIdentity{}, CAPACITY);
    const ContentCarryingTestGraph graph{ContentCarryingTestGraph::Spec{}};
    const WinnerRecord record{entryFor(definitionFor(0x01), 1.0)};

    for(int index = 0; index < static_cast<int>(CAPACITY) * 3; ++index)
    {
        manager->recordWinner(keyForIndex(graph, index), record, WinnerWriteCause::FRESH_MISS);
    }

    EXPECT_EQ(manager->winnerCacheSize(), CAPACITY);
}

/// Eviction is by disuse, so the bound costs a re-measure of an idle graph, not the hot one.
TEST(TestIngestorWinnerCacheStateManager, ALookupSavesARankingFromEvictionAndAnIdleOnePays)
{
    const ScopedSymbols symbols("test.graph", acceptGraph, "test.kernel", countingFloatKernels);
    const auto manager = makeIdentifiedStateManager(EngineIdentity{}, 2);
    const ContentCarryingTestGraph graph{ContentCarryingTestGraph::Spec{}};
    const auto stillUsed = keyForIndex(graph, 0);
    const auto idle = keyForIndex(graph, 1);
    const WinnerRecord record{entryFor(definitionFor(0x01), 1.0)};

    manager->recordWinner(stillUsed, record, WinnerWriteCause::FRESH_MISS);
    manager->recordWinner(idle, record, WinnerWriteCause::FRESH_MISS);

    // The lookup is the "still being executed" signal; `idle` is not asked for again.
    ASSERT_TRUE(manager->winnerFor(stillUsed).has_value());

    manager->recordWinner(keyForIndex(graph, 2), record, WinnerWriteCause::FRESH_MISS);

    EXPECT_TRUE(manager->winnerFor(stillUsed).has_value())
        << "the ranking that was looked up most recently must survive the bound";
    EXPECT_FALSE(manager->winnerFor(idle).has_value())
        << "the ranking nothing asked for is the one the bound spends";
}

TEST(TestIngestorWinnerCacheStateManager, RecordingTheSameKeyTwiceReplacesRatherThanAccumulates)
{
    const ScopedSymbols symbols("test.graph", acceptGraph, "test.kernel", countingFloatKernels);
    const auto manager = makeStateManager();
    const ContentCarryingTestGraph graph{ContentCarryingTestGraph::Spec{}};
    const auto key = keyForIndex(graph, 7);

    manager->recordWinner(
        key, WinnerRecord{entryFor(definitionFor(0x01), 5.0)}, WinnerWriteCause::FRESH_MISS);
    manager->recordWinner(
        key,
        WinnerRecord{entryFor(definitionFor(0x02), 1.0), entryFor(definitionFor(0x03), 2.0)},
        WinnerWriteCause::FRESH_MISS);

    EXPECT_EQ(manager->winnerCacheSize(), 1U);
    const auto stored = manager->winnerFor(key);
    ASSERT_TRUE(stored.has_value());
    ASSERT_EQ(stored->size(), 2U) << "the later, wider sweep must win";
    EXPECT_EQ(stored->front().kernelId, testId(0x02));
}

TEST(TestIngestorWinnerCacheStateManager, AnEmptyRecordIsNotStored)
{
    const ScopedSymbols symbols("test.graph", acceptGraph, "test.kernel", countingFloatKernels);
    const auto manager = makeStateManager();
    const ContentCarryingTestGraph graph{ContentCarryingTestGraph::Spec{}};

    manager->recordWinner(keyForIndex(graph, 1), WinnerRecord{}, WinnerWriteCause::FRESH_MISS);

    EXPECT_EQ(manager->winnerCacheSize(), 0U)
        << "an all-unusable sweep has no ranking; storing one would read as a covered hit";
}

/// A key whose graph yields no bytes matches nothing on lookup, so storing under one
/// would strand an entry the cache can never serve or evict.
TEST(TestIngestorWinnerCacheStateManager, ARecordUnderAnUnusableGraphKeyIsNotStored)
{
    const ScopedSymbols symbols("test.graph", acceptGraph, "test.kernel", countingFloatKernels);
    const auto manager = makeStateManager();
    const ContentCarryingTestGraph validGraph{ContentCarryingTestGraph::Spec{}};

    // A valid record is present first, so the assertion below distinguishes "the
    // unusable-key record was rejected" from "recordWinner() does nothing at all".
    manager->recordWinner(keyForIndex(validGraph, 0),
                          WinnerRecord{entryFor(definitionFor(0x01), 1.0)},
                          WinnerWriteCause::FRESH_MISS);
    ASSERT_EQ(manager->winnerCacheSize(), 1U);

    // Supplies no bytes(), taking IGraph's default: valid or not, it cannot be keyed.
    class BytelessGraph : public hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph
    {
    public:
        const hipdnn_flatbuffers_sdk::data_objects::Graph& getGraph() const override
        {
            throw std::logic_error("BytelessGraph carries no graph");
        }
        bool isValid() const override
        {
            return false;
        }
        uint32_t nodeCount() const override
        {
            return 0;
        }
        bool hasOnlySupportedAttributes(
            std::set<hipdnn_flatbuffers_sdk::data_objects::NodeAttributes> /*supported*/)
            const override
        {
            return false;
        }
        const hipdnn_flatbuffers_sdk::data_objects::Node& getNode(uint32_t /*index*/) const override
        {
            throw std::logic_error("BytelessGraph carries no nodes");
        }
        const hipdnn_flatbuffers_sdk::flatbuffer_utilities::INodeWrapper&
            getNodeWrapper(uint32_t /*index*/) const override
        {
            throw std::logic_error("BytelessGraph carries no nodes");
        }
        const std::vector<
            std::unique_ptr<hipdnn_flatbuffers_sdk::flatbuffer_utilities::INodeWrapper>>&
            nodeWrappers() const override
        {
            throw std::logic_error("BytelessGraph carries no nodes");
        }
        const std::unordered_map<int64_t,
                                 const hipdnn_flatbuffers_sdk::data_objects::TensorAttributes*>&
            getTensorMap() const override
        {
            throw std::logic_error("BytelessGraph carries no tensors");
        }
    };

    const BytelessGraph graph;
    DeviceProperties properties;
    properties.gcnArchName = "gfx942";
    properties.warpSize = 64;
    properties.multiProcessorCount = 304;
    const WinnerKey key{GraphContentKey{graph}, DeviceKey{properties}};
    ASSERT_FALSE(key.graph.isUsable()) << "the fixture must actually be unkeyable";

    manager->recordWinner(
        key, WinnerRecord{entryFor(definitionFor(0x01), 1.0)}, WinnerWriteCause::FRESH_MISS);

    EXPECT_EQ(manager->winnerCacheSize(), 1U)
        << "an unkeyable graph never matches on lookup, so the entry would be unreachable";
}

TEST(TestIngestorWinnerCacheStateManager, AMissReturnsNulloptRatherThanAnEmptyRecord)
{
    const ScopedSymbols symbols("test.graph", acceptGraph, "test.kernel", countingFloatKernels);
    const auto manager = makeStateManager();
    const ContentCarryingTestGraph graph{ContentCarryingTestGraph::Spec{}};

    EXPECT_FALSE(manager->winnerFor(keyForIndex(graph, 99)).has_value());
}

/// A record covering the WHOLE catalog orders it, and rank() is never consulted. The
/// heuristic is rigged to invert the order to make this observable.
TEST(TestIngestorWinnerCacheStateManager, ACoveringRecordOrdersTheCatalogWithoutTheHeuristic)
{
    const ScopedSymbols symbols("test.graph", acceptGraph, "test.kernel", countingFloatKernels);
    const auto manager = makeStateManager();
    const TestGraph graph(makeGraphId(0xE1));
    const auto properties = testDeviceProperties();
    const MatchContext context{graph, 0, properties};

    const auto catalog = manager->sortedDefinitions(context);
    ASSERT_GE(catalog.size(), 2U) << "this test needs at least two candidates to reorder";

    // Record the heuristic's order reversed, then assert selection follows the record.
    WinnerRecord record;
    double time = 1.0;
    for(auto entry = catalog.rbegin(); entry != catalog.rend(); ++entry)
    {
        record.push_back(entryFor(**entry, time));
        time += 1.0;
    }

    const auto freshManager = makeStateManager();
    freshManager->recordWinner(WinnerKey{GraphContentKey{graph}, DeviceKey{properties}},
                               record,
                               WinnerWriteCause::FRESH_MISS);
    const auto ordered = freshManager->sortedDefinitions(context);

    ASSERT_EQ(ordered.size(), catalog.size());
    EXPECT_EQ(ordered.front()->kernelId, catalog.back()->kernelId)
        << "a covering record must decide the order, not the heuristic";
}

/// A resolved device that names no arch cannot be told apart from another one: folding
/// two of them into one winner-cache key would serve a measurement taken elsewhere.
/// `GenericPlanBuilder::contextFor` throws on this, so the guard here defends callers
/// that build a MatchContext directly.
TEST(TestIngestorWinnerCacheStateManager, AnEmptyArchNameYieldsAnEmptyCatalog)
{
    const ScopedSymbols symbols("test.graph", acceptGraph, "test.kernel", countingFloatKernels);
    const auto manager = makeStateManager();
    const TestGraph graph(makeGraphId(0xE9));

    auto properties = testDeviceProperties();
    ASSERT_FALSE(manager->sortedDefinitions(MatchContext{graph, 0, properties}).empty())
        << "this test needs a catalog that is non-empty when the arch is named";

    properties.gcnArchName.clear();

    EXPECT_TRUE(manager->sortedDefinitions(MatchContext{graph, 0, properties}).empty())
        << "an unidentified device must match no kernel";

    // The catalog cache is keyed on (graph, device ordinal), not arch: an empty-arch
    // lookup that wrote its rejected, empty catalog under that key would permanently
    // hide this device's real catalog once the arch is known again.
    properties.gcnArchName = testDeviceProperties().gcnArchName;
    EXPECT_FALSE(manager->sortedDefinitions(MatchContext{graph, 0, properties}).empty())
        << "an unresolved-arch lookup must not poison this device's cached catalog";
}

/// The production sequence, on ONE manager: sort (heuristic, memoized), then record,
/// then sort again. A benchmark sweep always writes after buildPlan already sorted and
/// cached the catalog, so a memoized heuristic order must yield to a later measurement.
TEST(TestIngestorWinnerCacheStateManager, ARecordAdoptedAfterTheCatalogWasAlreadySorted)
{
    const ScopedSymbols symbols("test.graph", acceptGraph, "test.kernel", countingFloatKernels);
    const auto manager = makeStateManager();
    const TestGraph graph(makeGraphId(0xE7));
    const auto properties = testDeviceProperties();
    const MatchContext context{graph, 0, properties};

    // First sort: no record exists, so this is the heuristic order, and it is memoized.
    const auto heuristicOrder = manager->sortedDefinitions(context);
    ASSERT_GE(heuristicOrder.size(), 2U) << "this test needs at least two candidates";

    // The sweep finishes and writes a record that reverses that order.
    WinnerRecord reversed;
    double time = 1.0;
    for(auto entry = heuristicOrder.rbegin(); entry != heuristicOrder.rend(); ++entry)
    {
        reversed.push_back(entryFor(**entry, time));
        time += 1.0;
    }
    manager->recordWinner(WinnerKey{GraphContentKey{graph}, DeviceKey{properties}},
                          reversed,
                          WinnerWriteCause::FRESH_MISS);

    // Second sort, same manager: the measured order must now win.
    const auto measuredOrder = manager->sortedDefinitions(context);

    ASSERT_EQ(measuredOrder.size(), heuristicOrder.size());
    EXPECT_EQ(measuredOrder.front()->kernelId, heuristicOrder.back()->kernelId)
        << "a memoized heuristic order must yield to a measurement that arrives later";

    // And a third call is stable: once ordered from a record, it stays that way.
    const auto thirdCall = manager->sortedDefinitions(context);
    EXPECT_EQ(thirdCall.front()->kernelId, measuredOrder.front()->kernelId);
}

/// A partial record leaves the heuristic order intact: interleaving measured entries
/// with unmeasured ones would invent an order nobody took.
TEST(TestIngestorWinnerCacheStateManager, APartialRecordLeavesTheHeuristicOrderIntact)
{
    const ScopedSymbols symbols("test.graph", acceptGraph, "test.kernel", countingFloatKernels);
    const auto reference = makeStateManager();
    const TestGraph graph(makeGraphId(0xE2));
    const auto properties = testDeviceProperties();
    const MatchContext context{graph, 0, properties};

    const auto heuristicOrder = reference->sortedDefinitions(context);
    ASSERT_GE(heuristicOrder.size(), 2U);

    // Record only the LAST candidate, so coverage fails.
    const auto manager = makeStateManager();
    manager->recordWinner(WinnerKey{GraphContentKey{graph}, DeviceKey{properties}},
                          WinnerRecord{entryFor(*heuristicOrder.back(), 0.1)},
                          WinnerWriteCause::FRESH_MISS);

    const auto ordered = manager->sortedDefinitions(context);

    ASSERT_EQ(ordered.size(), heuristicOrder.size());
    EXPECT_EQ(ordered.front()->kernelId, heuristicOrder.front()->kernelId)
        << "an uncovering record must not reorder anything";
}

/// Stress concurrent readers and writers. These assertions check entry survival and
/// whole-record reads; they do not prove race freedom without ThreadSanitizer.
TEST(TestIngestorWinnerCacheStateManager, ConcurrentWritersAndReadersKeepEveryEntry)
{
    const ScopedSymbols symbols("test.graph", acceptGraph, "test.kernel", countingFloatKernels);
    const auto manager = makeStateManager();
    const ContentCarryingTestGraph graph{ContentCarryingTestGraph::Spec{}};
    const WinnerRecord record{entryFor(definitionFor(0x01), 1.0)};

    constexpr int THREADS = 8;
    constexpr int PER_THREAD = 250;
    std::vector<std::thread> threads;
    threads.reserve(THREADS);

    for(int thread = 0; thread < THREADS; ++thread)
    {
        threads.emplace_back([&manager, &graph, &record, thread]() {
            for(int index = 0; index < PER_THREAD; ++index)
            {
                const int unique = thread * PER_THREAD + index;
                manager->recordWinner(
                    keyForIndex(graph, unique), record, WinnerWriteCause::FRESH_MISS);
                // Interleave reads so writers and readers genuinely overlap.
                (void)manager->winnerFor(keyForIndex(graph, unique));
                (void)manager->winnerCacheSize();
            }
        });
    }
    for(auto& thread : threads)
    {
        thread.join();
    }

    EXPECT_EQ(manager->winnerCacheSize(), static_cast<size_t>(THREADS * PER_THREAD))
        << "every distinct key must survive concurrent insertion";
    for(int unique = 0; unique < THREADS * PER_THREAD; ++unique)
    {
        ASSERT_TRUE(manager->winnerFor(keyForIndex(graph, unique)).has_value())
            << "entry " << unique << " was lost under concurrency";
    }
}

/// Readers and writers contend on ONE key -- disjoint keys would make this a crash
/// canary rather than a lock test. `winnerFor` returns a copy taken under the lock, so
/// every read must be one whole record, never a mixture of two.
TEST(TestIngestorWinnerCacheStateManager, ConcurrentReadsOfOneKeyNeverSeeATornRecord)
{
    const ScopedSymbols symbols("test.graph", acceptGraph, "test.kernel", countingFloatKernels);
    const auto manager = makeStateManager();
    const ContentCarryingTestGraph graph{ContentCarryingTestGraph::Spec{}};
    const auto contended = keyForIndex(graph, 0);

    // Two records of different lengths and contents. A torn read would show a length or
    // an id belonging to neither.
    const WinnerRecord shortRecord{entryFor(definitionFor(0x01), 1.0)};
    const WinnerRecord longRecord{entryFor(definitionFor(0x02), 1.0),
                                  entryFor(definitionFor(0x03), 2.0),
                                  entryFor(definitionFor(0x04), 3.0)};
    manager->recordWinner(contended, shortRecord, WinnerWriteCause::FRESH_MISS);

    std::atomic<bool> torn{false};
    std::atomic<int> reads{0};
    std::vector<std::thread> threads;
    threads.reserve(8);

    for(int writer = 0; writer < 4; ++writer)
    {
        threads.emplace_back([&, writer]() {
            for(int index = 0; index < 500; ++index)
            {
                manager->recordWinner(contended,
                                      (writer + index) % 2 == 0 ? shortRecord : longRecord,
                                      WinnerWriteCause::FRESH_MISS);
            }
        });
    }
    for(int reader = 0; reader < 4; ++reader)
    {
        threads.emplace_back([&]() {
            for(int index = 0; index < 500; ++index)
            {
                const auto seen = manager->winnerFor(contended);
                if(!seen.has_value())
                {
                    torn = true;
                    continue;
                }
                reads.fetch_add(1, std::memory_order_relaxed);

                const bool isShort = seen->size() == 1 && seen->front().kernelId == testId(0x01);
                const bool isLong = seen->size() == 3 && seen->front().kernelId == testId(0x02)
                                    && seen->back().kernelId == testId(0x04);
                if(!isShort && !isLong)
                {
                    torn = true;
                }
            }
        });
    }
    for(auto& thread : threads)
    {
        thread.join();
    }

    EXPECT_FALSE(torn) << "every read must be one whole record, never a mixture";
    EXPECT_EQ(reads.load(), 2000) << "the key exists throughout, so no read may miss";
}

/// The suffixed arch a real gfx942 reports, with nonzero memory properties so a codec that
/// drops one is caught.
DeviceProperties suffixedDeviceProperties(int multiProcessorCount = 304)
{
    DeviceProperties properties;
    properties.gcnArchName = "gfx942:sramecc+:xnack-";
    properties.warpSize = 64;
    properties.multiProcessorCount = multiProcessorCount;
    // MI300X: 192 GiB of HBM3 -- past 2^32, so a 32-bit round trip would truncate it.
    properties.totalGlobalMem = std::size_t{206'141'652'992};
    properties.memoryBusWidth = 8192;
    properties.memoryClockRate = 2'600'000;
    properties.sharedMemPerBlock = 65'536;
    properties.clockRate = 2'100'000;
    properties.l2CacheSize = 4'194'304;
    properties.regsPerBlock = 32'768;
    properties.xcdCount = 8;
    properties.physicalMultiProcessorCount = multiProcessorCount + 64;
    return properties;
}

WinnerKey keyFor(const ContentCarryingTestGraph& graph, const DeviceProperties& properties)
{
    return WinnerKey{GraphContentKey{graph}, DeviceKey{properties}};
}

/// A ranking a manager can record, distinct per @p kernel so two records do not alias.
WinnerRecord recordFor(uint8_t kernel, double timeMs)
{
    return WinnerRecord{entryFor(definitionFor(kernel), timeMs)};
}

/// UUID text is already a plain path component, so it reaches the shard path verbatim.
const std::string UHD_ID = toString(HEURISTIC_ID);

// Golden pins of the unslotted on-disk contract: expected values are literal so a change to
// persisted bytes or shard location fails here rather than silently orphaning caches.

/// The graph payload is base64 of the graph's serialized bytes, so it is spliced in from
/// GraphContentKey::toJson() instead of spelled out; its envelope is pinned separately.
TEST(TestIngestorWinnerCache, UnslottedGoldenWinnerRecordLineBytesAreFormatV4)
{
    const ContentCarryingTestGraph graph{ContentCarryingTestGraph::Spec{}};
    const auto key = keyFor(graph, suffixedDeviceProperties());
    const WinnerRecord record{entryFor(definitionFor(0x01), 1.5),
                              entryFor(definitionFor(0x02), 0.25)};

    const auto graphJson = key.graph.toJson();
    ASSERT_TRUE(graphJson.is_object());
    ASSERT_EQ(graphJson.size(), 1U);
    ASSERT_TRUE(graphJson.contains("content_base64"));

    const std::string expected
        = std::string(
              R"({"device":{"clock_rate":2100000,"gcn_arch_name":"gfx942:sramecc+:xnack-",)"
              R"("l2_cache_size":4194304,"memory_bus_width":8192,"memory_clock_rate":2600000,)"
              R"("multi_processor_count":304,"physical_multi_processor_count":368,)"
              R"("regs_per_block":32768,"shared_mem_per_block":65536,)"
              R"("total_global_mem":206141652992,"warp_size":64,"xcd_count":8},)"
              R"("entries":[{"dispatch_id":"d0d0d0d0-d0d0-d0d0-d0d0-d0d0d0d0d0d0",)"
              R"("kernel_id":"01010101-0101-0101-0101-010101010101",)"
              R"("pack_id":"f0f0f0f0-f0f0-f0f0-f0f0-f0f0f0f0f0f0","time_ms":1.5},)"
              R"({"dispatch_id":"d0d0d0d0-d0d0-d0d0-d0d0-d0d0d0d0d0d0",)"
              R"("kernel_id":"02020202-0202-0202-0202-020202020202",)"
              R"("pack_id":"f0f0f0f0-f0f0-f0f0-f0f0-f0f0f0f0f0f0","time_ms":0.25}],"graph":)")
          + graphJson.dump() + R"(,"v":4})";

    EXPECT_EQ(encodeWinnerRecordLine(key, record), expected);
    EXPECT_EQ(detail::WINNER_LINE_FORMAT_VERSION, 4);
}

std::string relativeShardPath(const EngineIdentity& engine, std::string_view gcnArchName)
{
    const auto path = winnerCacheShardPath(engine, gcnArchName);
    return path.lexically_relative(hipdnn_data_sdk::utilities::cacheRoot()).generic_string();
}

/// The sanitized engine component is `<stem>-<FNV-1a of the whole name>`; for "test:Golden"
/// that is `test_Golden-89323a9478aa8f9c`.
TEST(TestIngestorWinnerCache, UnslottedGoldenShardPathLayoutForAnEngineWithAModel)
{
    const ScopedCacheDir cacheDir("unslotted_golden_path_model");
    const EngineIdentity engine{
        "test:Golden", {1, 2, 3}, "e2e2e2e2-e2e2-e2e2-e2e2-e2e2e2e2e2e2", "0123456789abcdef0123"};

    EXPECT_EQ(relativeShardPath(engine, "gfx942:sramecc+:xnack-"),
              "ingestor-winners/" + std::string(winnerCacheVersion())
                  + "/test_Golden-89323a9478aa8f9c/e2e2e2e2-e2e2-e2e2-e2e2-e2e2e2e2e2e2/"
                    "1.2.3-0123456789abcdef/gfx942/winners.jsonl");
}

TEST(TestIngestorWinnerCache, UnslottedGoldenShardPathLayoutForAnEngineWithoutAModel)
{
    const ScopedCacheDir cacheDir("unslotted_golden_path_no_model");
    const EngineIdentity engine{"test:Golden", {1, 0, 0}};

    EXPECT_EQ(relativeShardPath(engine, "gfx950"),
              "ingestor-winners/" + std::string(winnerCacheVersion())
                  + "/test_Golden-89323a9478aa8f9c/no-uhd/1.0.0-unhashed/gfx950/winners.jsonl");
}

TEST(TestIngestorWinnerCacheStateManager,
     UnslottedGoldenShardHoldsTheVersionLineThenTheEncodedRecord)
{
    const ScopedSymbols symbols("test.graph", acceptGraph, "test.kernel", countingFloatKernels);
    const ScopedCacheDir cacheDir("unslotted_golden_shard");
    const ContentCarryingTestGraph graph{ContentCarryingTestGraph::Spec{}};
    const auto properties = suffixedDeviceProperties();
    const auto key = keyFor(graph, properties);
    const EngineIdentity engine{"test:UnslottedGoldenShard"};
    const auto first = recordFor(0x01, 1.5);

    {
        const auto writer = makeIdentifiedStateManager(engine);
        writer->recordWinner(key, first, WinnerWriteCause::FRESH_MISS);
    }

    const auto path = winnerCacheShardPath(engine, properties.gcnArchName);
    ASSERT_TRUE(std::filesystem::exists(path));
    EXPECT_EQ(path.filename().string(), "winners.jsonl");
    {
        std::ifstream shardFile(path);
        ASSERT_TRUE(shardFile.is_open());
        std::vector<std::string> rawLines;
        for(std::string line; std::getline(shardFile, line);)
        {
            rawLines.push_back(line);
        }
        ASSERT_EQ(rawLines.size(), 2U);
        EXPECT_EQ(rawLines[0], std::string(winnerCacheVersion()));
        EXPECT_EQ(rawLines[1], encodeWinnerRecordLine(key, first));
    }
}

/// Proves the codec plus the read-once path across two manager lifetimes; the
/// cross-process case is a separate ctest-driven pair below.
TEST(TestIngestorWinnerCacheStateManager, ARecordSurvivesIntoAFreshManagerThroughTheShard)
{
    const ScopedSymbols symbols("test.graph", acceptGraph, "test.kernel", countingFloatKernels);
    const ScopedCacheDir cacheDir("cross_instance");
    const ContentCarryingTestGraph graph{ContentCarryingTestGraph::Spec{}};
    const auto properties = suffixedDeviceProperties();
    const auto key = keyFor(graph, properties);

    {
        const auto writer = makeNamedStateManager("test:CrossInstance");
        writer->recordWinner(key, recordFor(0x11, 1.5), WinnerWriteCause::FRESH_MISS);
    }

    const auto reader = makeNamedStateManager("test:CrossInstance");
    const auto served = reader->winnerFor(key);

    ASSERT_TRUE(served.has_value())
        << "a fresh manager did not read back the record the previous one wrote";
    ASSERT_EQ(served->size(), 1U);
    EXPECT_EQ(served->front().kernelId, testId(0x11));
    EXPECT_EQ(served->front().packId, definitionFor(0x11).packId);
    EXPECT_EQ(served->front().dispatchId, definitionFor(0x11).dispatchId);
    EXPECT_DOUBLE_EQ(served->front().timeMs, 1.5);
}

/// RFC 0019 §9.2: a retrained model keeps its UHD id, so the content hash must separate it.
/// Checked through the real shard, since what matters is what a later process serves.
TEST(TestIngestorWinnerCacheStateManager, ANewModelDoesNotInheritTheOldModelsPersistedRankings)
{
    const ScopedSymbols symbols("test.graph", acceptGraph, "test.kernel", countingFloatKernels);
    const ScopedCacheDir cacheDir("model_identity");
    const ContentCarryingTestGraph graph{ContentCarryingTestGraph::Spec{}};
    const auto properties = suffixedDeviceProperties();
    const auto key = keyFor(graph, properties);

    const EngineIdentity trained{"test:ModelIdentity", {1, 0, 0}, UHD_ID, "aaaa1111bbbb2222"};
    {
        const auto writer = makeIdentifiedStateManager(trained);
        writer->recordWinner(key, recordFor(0x21, 1.5), WinnerWriteCause::FRESH_MISS);
    }

    // Same engine, same revision, same UHD id: only the model artifact was retrained.
    EngineIdentity retrained = trained;
    retrained.modelHash = "cccc3333dddd4444";
    const auto afterRetraining = makeIdentifiedStateManager(retrained);

    EXPECT_FALSE(afterRetraining->winnerFor(key).has_value())
        << "a retrained model must not be handed the previous model's measured order";

    // The original identity still reads its record, so the miss above is invalidation.
    const auto rereader = makeIdentifiedStateManager(trained);
    ASSERT_TRUE(rereader->winnerFor(key).has_value());
    EXPECT_EQ(rereader->winnerFor(key)->front().kernelId, testId(0x21));
}

/// With no content identity, later weights are indistinguishable, so the disk cache is
/// declined; the in-memory cache still works.
TEST(TestIngestorWinnerCacheStateManager, AnEngineWithoutContentIdentityPersistsNoRankings)
{
    const ScopedSymbols symbols("test.graph", acceptGraph, "test.kernel", countingFloatKernels);
    const ScopedCacheDir cacheDir("no_content_identity");
    const ContentCarryingTestGraph graph{ContentCarryingTestGraph::Spec{}};
    const auto properties = suffixedDeviceProperties();
    const auto key = keyFor(graph, properties);

    EngineIdentity unidentified{"test:NoContentIdentity", {1, 0, 0}, UHD_ID};
    unidentified.contentIdentified = false;
    EXPECT_TRUE(winnerCacheShardPath(unidentified, properties.gcnArchName).empty());
    {
        const auto writer = makeIdentifiedStateManager(unidentified);
        writer->recordWinner(key, recordFor(0x23, 1.5), WinnerWriteCause::FRESH_MISS);
        ASSERT_TRUE(writer->winnerFor(key).has_value())
            << "declining the disk cache must not cost the in-memory one";
    }

    EXPECT_FALSE(makeIdentifiedStateManager(unidentified)->winnerFor(key).has_value())
        << "a model with no content identity must not hand a later process its ranking";
}

/// A UED revision bump can change what a pack admits or a knob means with the UHD unchanged.
TEST(TestIngestorWinnerCacheStateManager, ANewEngineRevisionDoesNotInheritPersistedRankings)
{
    const ScopedSymbols symbols("test.graph", acceptGraph, "test.kernel", countingFloatKernels);
    const ScopedCacheDir cacheDir("revision_identity");
    const ContentCarryingTestGraph graph{ContentCarryingTestGraph::Spec{}};
    const auto properties = suffixedDeviceProperties();
    const auto key = keyFor(graph, properties);

    const EngineIdentity released{"test:RevisionIdentity", {1, 0, 0}, UHD_ID, "aaaa1111bbbb2222"};
    {
        const auto writer = makeIdentifiedStateManager(released);
        writer->recordWinner(key, recordFor(0x22, 1.5), WinnerWriteCause::FRESH_MISS);
    }

    EngineIdentity bumped = released;
    bumped.version = {1, 1, 0};
    const auto afterBump = makeIdentifiedStateManager(bumped);

    EXPECT_FALSE(afterBump->winnerFor(key).has_value())
        << "a bumped engine revision must not read the previous revision's records";
}

/// "No UHD" leaves every model component defaulted; it must not collide with a real UHD,
/// whose measured order says nothing about declared-order selection.
TEST(TestIngestorWinnerCache, AnEngineWithNoUhdGetsItsOwnShardDirectory)
{
    const ScopedCacheDir cacheDir("no_uhd_identity");
    const EngineIdentity withModel{"test:NoUhd", {1, 0, 0}, UHD_ID, "aaaa1111bbbb2222"};
    const EngineIdentity withoutModel{"test:NoUhd", {1, 0, 0}};

    const auto modelled = winnerCacheShardPath(withModel, "gfx942");
    const auto bare = winnerCacheShardPath(withoutModel, "gfx942");

    ASSERT_FALSE(modelled.empty());
    ASSERT_FALSE(bare.empty());
    EXPECT_NE(modelled, bare);
    // The arch stays the last directory either way, so one arch's cache can be deleted by eye.
    EXPECT_EQ(modelled.parent_path().filename().string(), "gfx942");
    EXPECT_EQ(bare.parent_path().filename().string(), "gfx942");
}

/// gcnArchName is raw, driver-supplied and suffixed. The arch directory is required to be
/// the stripped base target id and to stay readable, so a user can find and delete one
/// arch's cache by eye: `gfx942`, not `gfx942-<hash>` and not an opaque digest. Run on
/// Linux CI, where a Windows-only break in the ':' handling would otherwise never surface.
///
/// Falsifying mutation: wrap the arch in sanitizeForPath(). The exact-equality check below
/// fails on the appended hash suffix.
TEST(TestIngestorWinnerCache, TheArchShardComponentIsTheReadableBaseTargetId)
{
    const ScopedCacheDir cacheDir("arch_component");

    const auto path = winnerCacheShardPath({"test:ArchComponent"}, "gfx942:sramecc+:xnack-");
    ASSERT_FALSE(path.empty());

    EXPECT_EQ(path.parent_path().filename().string(), "gfx942")
        << "the arch directory must be the readable stripped base id, verbatim";

    // The engine component is sanitized: a conforming scoped name contains a colon, which
    // is illegal on Windows, and an engine name has no restricted alphabet to lean on.
    const auto engineComponent = path.parent_path().parent_path().filename().string();
    EXPECT_EQ(engineComponent.find(':'), std::string::npos);
}

/// The arch is validated, not reshaped: a string that is not a plain path component is a
/// driver anomaly, and declining the disk cache is safer than folding separators into a
/// name that reads like a different arch. Callers already treat an empty path as
/// in-memory-only.
///
/// Falsifying mutation: drop the isPlainPathComponent() guard in winnerCacheShardPath().
/// Every case below then yields a non-empty path, and the first walks out of the tree.
TEST(TestIngestorWinnerCache, AnArchThatIsNotAPlainComponentDeclinesTheShard)
{
    const ScopedCacheDir cacheDir("arch_reject");

    for(const std::string_view hostile :
        {"../../../evil", "gfx942/../../escape", "gfx942\\evil", ".", "..", "", "gfx942 evil"})
    {
        EXPECT_TRUE(winnerCacheShardPath({"test:ArchComponent"}, hostile).empty())
            << "an arch that is not a plain path component produced a shard path: \"" << hostile
            << "\"";
    }
}

/// The shard is per-arch but the key is per-device: two parts reporting the same arch with
/// different compute-unit counts do not share a measurement, yet do share a file.
TEST(TestIngestorWinnerCacheStateManager, TwoDevicesOnOneArchShareAShardAndStayDistinctRecords)
{
    const ScopedSymbols symbols("test.graph", acceptGraph, "test.kernel", countingFloatKernels);
    const ScopedCacheDir cacheDir("coarse_shard");
    const ContentCarryingTestGraph graph{ContentCarryingTestGraph::Spec{}};
    const auto fewerUnits = suffixedDeviceProperties(228);
    const auto moreUnits = suffixedDeviceProperties(304);
    ASSERT_NE(DeviceKey{fewerUnits}, DeviceKey{moreUnits});

    {
        const auto manager = makeNamedStateManager("test:CoarseShard");
        manager->recordWinner(
            keyFor(graph, fewerUnits), recordFor(0x21, 1.0), WinnerWriteCause::FRESH_MISS);
        manager->recordWinner(
            keyFor(graph, moreUnits), recordFor(0x22, 2.0), WinnerWriteCause::FRESH_MISS);
    }

    const auto path = winnerCacheShardPath({"test:CoarseShard"}, fewerUnits.gcnArchName);
    ASSERT_EQ(path, winnerCacheShardPath({"test:CoarseShard"}, moreUnits.gcnArchName));
    ASSERT_TRUE(std::filesystem::exists(path));

    const auto reader = makeNamedStateManager("test:CoarseShard");
    const auto forFewerUnits = reader->winnerFor(keyFor(graph, fewerUnits));
    const auto forMoreUnits = reader->winnerFor(keyFor(graph, moreUnits));
    ASSERT_TRUE(forFewerUnits.has_value());
    ASSERT_TRUE(forMoreUnits.has_value());
    EXPECT_EQ(forFewerUnits->front().kernelId, testId(0x21));
    EXPECT_EQ(forMoreUnits->front().kernelId, testId(0x22));
}

/// A shard written by a different build is declined rather than misread, and says so once.
TEST(TestIngestorWinnerCacheStateManager, AVersionMismatchedShardIsDeclinedAndLogged)
{
    const ScopedSymbols symbols("test.graph", acceptGraph, "test.kernel", countingFloatKernels);
    const ScopedCacheDir cacheDir("version_mismatch");
    const ContentCarryingTestGraph graph{ContentCarryingTestGraph::Spec{}};
    const auto properties = suffixedDeviceProperties();

    const auto path = winnerCacheShardPath({"test:VersionMismatch"}, properties.gcnArchName);
    ASSERT_FALSE(path.empty());
    std::filesystem::create_directories(path.parent_path());
    {
        std::ofstream out(path);
        out << "not-the-version-this-build-writes\n";
    }

    const auto recorder
        = hipdnn_test_sdk::utilities::SharedLogRecorder::withOverrideLevel(HIPDNN_SEV_WARN);
    const auto manager = makeNamedStateManager("test:VersionMismatch");

    EXPECT_FALSE(manager->winnerFor(keyFor(graph, properties)).has_value())
        << "a version-mismatched shard must decline, not serve";
    EXPECT_TRUE(recorder.hasLogContaining(HIPDNN_SEV_WARN, "version mismatch"))
        << "the decline must say why, rather than failing silently:\n"
        << recorder.getRecordedLogsAsString();
}

/// One unparseable line costs itself and nothing else -- a shard is not poisoned by a
/// record a newer build wrote or a partial write left behind. The second good record
/// lives AFTER the garbage line specifically: an abort-on-first-bad `readAllLines()`
/// (e.g. `break` instead of `continue`/skip on a decode failure) would still pass the
/// first assertion below, since that record predates the garbage -- it can only be
/// caught by a record the reader must continue PAST the bad line to reach.
///
/// Falsifying mutation: change `readAllLines()`'s malformed-line handling from "skip
/// this line, keep scanning" to "stop at the first line `parseLine` rejects" (e.g. add
/// `break;` where the `if(auto parsed = parseLine(...))` fails). `laterKey`'s record
/// below is then never decoded.
TEST(TestIngestorWinnerCacheStateManager, AMalformedLineCostsOnlyItself)
{
    const ScopedSymbols symbols("test.graph", acceptGraph, "test.kernel", countingFloatKernels);
    const ScopedCacheDir cacheDir("malformed_line");
    const ContentCarryingTestGraph graph{ContentCarryingTestGraph::Spec{}};
    const auto properties = suffixedDeviceProperties();
    const auto key = keyFor(graph, properties);
    // A second, distinct key (same shard: same engine/arch, different device), whose
    // record is written after the garbage line.
    const auto laterProperties = suffixedDeviceProperties(400);
    const auto laterKey = keyFor(graph, laterProperties);

    {
        const auto writer = makeNamedStateManager("test:MalformedLine");
        writer->recordWinner(key, recordFor(0x31, 1.0), WinnerWriteCause::FRESH_MISS);
    }

    const auto path = winnerCacheShardPath({"test:MalformedLine"}, properties.gcnArchName);
    ASSERT_TRUE(std::filesystem::exists(path));
    {
        std::ofstream out(path, std::ios::app);
        out << "{not valid json at all\n";
        out << encodeWinnerRecordLine(laterKey, recordFor(0x32, 2.0)) << "\n";
    }

    const auto reader = makeNamedStateManager("test:MalformedLine");
    const auto served = reader->winnerFor(key);
    ASSERT_TRUE(served.has_value()) << "the good line before the garbage one must still load";
    EXPECT_EQ(served->front().kernelId, testId(0x31));

    const auto servedAfterGarbage = reader->winnerFor(laterKey);
    ASSERT_TRUE(servedAfterGarbage.has_value())
        << "the good line AFTER the garbage one must still load -- an implementation "
           "that aborts on the first bad line loses it";
    EXPECT_EQ(servedAfterGarbage->front().kernelId, testId(0x32));
}

/// A record line missing the per-line format-version field is a foreign or pre-upgrade
/// line: skip it like any other malformed line, per the per-line format-version stamp
/// design, rather than parsing it as version 1 by default.
TEST(TestIngestorWinnerCacheStateManager, ALineMissingTheFormatFieldIsSkipped)
{
    const ScopedSymbols symbols("test.graph", acceptGraph, "test.kernel", countingFloatKernels);
    const ScopedCacheDir cacheDir("format_field_missing");
    const ContentCarryingTestGraph graph{ContentCarryingTestGraph::Spec{}};
    const auto properties = suffixedDeviceProperties();
    const auto key = keyFor(graph, properties);
    const auto laterProperties = suffixedDeviceProperties(400);
    const auto laterKey = keyFor(graph, laterProperties);

    {
        const auto writer = makeNamedStateManager("test:FormatFieldMissing");
        writer->recordWinner(key, recordFor(0x31, 1.0), WinnerWriteCause::FRESH_MISS);
    }

    const auto path = winnerCacheShardPath({"test:FormatFieldMissing"}, properties.gcnArchName);
    ASSERT_TRUE(std::filesystem::exists(path));
    {
        auto malformed
            = nlohmann::json::parse(encodeWinnerRecordLine(laterKey, recordFor(0x32, 2.0)));
        malformed.erase("v");
        std::ofstream out(path, std::ios::app);
        out << malformed.dump() << "\n";
        out << encodeWinnerRecordLine(keyFor(graph, suffixedDeviceProperties(500)),
                                      recordFor(0x33, 3.0))
            << "\n";
    }

    const auto reader = makeNamedStateManager("test:FormatFieldMissing");
    EXPECT_TRUE(reader->winnerFor(key).has_value());
    EXPECT_FALSE(reader->winnerFor(laterKey).has_value())
        << "a line with no 'v' field must be skipped, not adopted as version 1";
    EXPECT_TRUE(reader->winnerFor(keyFor(graph, suffixedDeviceProperties(500))).has_value())
        << "the good line after the malformed one must still load";
}

/// A record line stamped with a format version this build does not recognize is a
/// future or otherwise-incompatible line: skip it, don't parse fields whose meaning
/// may have changed.
TEST(TestIngestorWinnerCacheStateManager, ALineWithAWrongFormatVersionIsSkipped)
{
    const ScopedSymbols symbols("test.graph", acceptGraph, "test.kernel", countingFloatKernels);
    const ScopedCacheDir cacheDir("format_field_wrong_version");
    const ContentCarryingTestGraph graph{ContentCarryingTestGraph::Spec{}};
    const auto properties = suffixedDeviceProperties();
    const auto key = keyFor(graph, properties);
    const auto laterProperties = suffixedDeviceProperties(400);
    const auto laterKey = keyFor(graph, laterProperties);

    {
        const auto writer = makeNamedStateManager("test:FormatFieldWrongVersion");
        writer->recordWinner(key, recordFor(0x31, 1.0), WinnerWriteCause::FRESH_MISS);
    }

    const auto path
        = winnerCacheShardPath({"test:FormatFieldWrongVersion"}, properties.gcnArchName);
    ASSERT_TRUE(std::filesystem::exists(path));
    {
        auto malformed
            = nlohmann::json::parse(encodeWinnerRecordLine(laterKey, recordFor(0x32, 2.0)));
        malformed["v"] = detail::WINNER_LINE_SLOTTED_FORMAT_VERSION + 1;
        std::ofstream out(path, std::ios::app);
        out << malformed.dump() << "\n";
        out << encodeWinnerRecordLine(keyFor(graph, suffixedDeviceProperties(500)),
                                      recordFor(0x33, 3.0))
            << "\n";
    }

    const auto reader = makeNamedStateManager("test:FormatFieldWrongVersion");
    EXPECT_TRUE(reader->winnerFor(key).has_value());
    EXPECT_FALSE(reader->winnerFor(laterKey).has_value())
        << "a line stamped with a future format version must be skipped";
    EXPECT_TRUE(reader->winnerFor(keyFor(graph, suffixedDeviceProperties(500))).has_value())
        << "the good line after the malformed one must still load";
}

/// A non-integer warp_size (e.g. a float) must not silently truncate through
/// nlohmann's get<int>(); decodeWinnerRecordLine() must decline the line instead.
TEST(TestIngestorWinnerCacheStateManager, ALineWithANonIntegerWarpSizeIsSkipped)
{
    const ScopedSymbols symbols("test.graph", acceptGraph, "test.kernel", countingFloatKernels);
    const ScopedCacheDir cacheDir("warp_size_non_integer");
    const ContentCarryingTestGraph graph{ContentCarryingTestGraph::Spec{}};
    const auto properties = suffixedDeviceProperties();
    const auto key = keyFor(graph, properties);
    const auto laterProperties = suffixedDeviceProperties(400);
    const auto laterKey = keyFor(graph, laterProperties);

    {
        const auto writer = makeNamedStateManager("test:WarpSizeNonInteger");
        writer->recordWinner(key, recordFor(0x31, 1.0), WinnerWriteCause::FRESH_MISS);
    }

    const auto path = winnerCacheShardPath({"test:WarpSizeNonInteger"}, properties.gcnArchName);
    ASSERT_TRUE(std::filesystem::exists(path));
    {
        auto malformed
            = nlohmann::json::parse(encodeWinnerRecordLine(laterKey, recordFor(0x32, 2.0)));
        malformed["device"]["warp_size"] = 64.5;
        std::ofstream out(path, std::ios::app);
        out << malformed.dump() << "\n";
        out << encodeWinnerRecordLine(keyFor(graph, suffixedDeviceProperties(500)),
                                      recordFor(0x33, 3.0))
            << "\n";
    }

    const auto reader = makeNamedStateManager("test:WarpSizeNonInteger");
    EXPECT_TRUE(reader->winnerFor(key).has_value());
    EXPECT_FALSE(reader->winnerFor(laterKey).has_value())
        << "a non-integer warp_size must be declined, not truncated";
    EXPECT_TRUE(reader->winnerFor(keyFor(graph, suffixedDeviceProperties(500))).has_value())
        << "the good line after the malformed one must still load";
}

/// A multi_processor_count outside int's range must not silently wrap through a
/// static_cast from int64_t; decodeWinnerRecordLine() must decline the line instead.
TEST(TestIngestorWinnerCacheStateManager, ALineWithAnOutOfRangeMultiProcessorCountIsSkipped)
{
    const ScopedSymbols symbols("test.graph", acceptGraph, "test.kernel", countingFloatKernels);
    const ScopedCacheDir cacheDir("multi_processor_count_out_of_range");
    const ContentCarryingTestGraph graph{ContentCarryingTestGraph::Spec{}};
    const auto properties = suffixedDeviceProperties();
    const auto key = keyFor(graph, properties);
    const auto laterProperties = suffixedDeviceProperties(400);
    const auto laterKey = keyFor(graph, laterProperties);

    {
        const auto writer = makeNamedStateManager("test:MultiProcessorCountOutOfRange");
        writer->recordWinner(key, recordFor(0x31, 1.0), WinnerWriteCause::FRESH_MISS);
    }

    const auto path
        = winnerCacheShardPath({"test:MultiProcessorCountOutOfRange"}, properties.gcnArchName);
    ASSERT_TRUE(std::filesystem::exists(path));
    {
        auto malformed
            = nlohmann::json::parse(encodeWinnerRecordLine(laterKey, recordFor(0x32, 2.0)));
        malformed["device"]["multi_processor_count"] = 4294967296LL;
        std::ofstream out(path, std::ios::app);
        out << malformed.dump() << "\n";
        out << encodeWinnerRecordLine(keyFor(graph, suffixedDeviceProperties(500)),
                                      recordFor(0x33, 3.0))
            << "\n";
    }

    const auto reader = makeNamedStateManager("test:MultiProcessorCountOutOfRange");
    EXPECT_TRUE(reader->winnerFor(key).has_value());
    EXPECT_FALSE(reader->winnerFor(laterKey).has_value())
        << "an out-of-int-range multi_processor_count must be declined, not wrapped";
    EXPECT_TRUE(reader->winnerFor(keyFor(graph, suffixedDeviceProperties(500))).has_value())
        << "the good line after the malformed one must still load";
}

/// The codec must carry the memory fields DeviceKey compares: a separately built key for the
/// same live device must still hit.
TEST(TestIngestorWinnerCacheStateManager, ARecordForARealDeviceIsServedToTheLiveDevicesKey)
{
    const ScopedSymbols symbols("test.graph", acceptGraph, "test.kernel", countingFloatKernels);
    const ScopedCacheDir cacheDir("memory_identity");
    const ContentCarryingTestGraph graph{ContentCarryingTestGraph::Spec{}};

    {
        const auto writer = makeNamedStateManager("test:MemoryIdentity");
        writer->recordWinner(keyFor(graph, suffixedDeviceProperties()),
                             recordFor(0x41, 1.0),
                             WinnerWriteCause::FRESH_MISS);
    }

    const auto liveKey = keyFor(graph, suffixedDeviceProperties());
    const auto served = makeNamedStateManager("test:MemoryIdentity")->winnerFor(liveKey);
    ASSERT_TRUE(served.has_value())
        << "a persisted record must be found again by the device that measured it";
    EXPECT_EQ(served->front().kernelId, testId(0x41));

    // A board of the same arch and CU count with different HBM must miss.
    auto otherBoard = suffixedDeviceProperties();
    otherBoard.totalGlobalMem /= 2;
    EXPECT_FALSE(makeNamedStateManager("test:MemoryIdentity")
                     ->winnerFor(keyFor(graph, otherBoard))
                     .has_value());
}

/// A version-2 line has no compute, cache, or partition fields; decoding them as zero would
/// serve it to any device whose properties are unresolved.
TEST(TestIngestorWinnerCacheStateManager, APreviousFormatLineIsAMissNeverAZeroMemoryDevice)
{
    const ScopedSymbols symbols("test.graph", acceptGraph, "test.kernel", countingFloatKernels);
    const ScopedCacheDir cacheDir("previous_format");
    const ContentCarryingTestGraph graph{ContentCarryingTestGraph::Spec{}};
    DeviceProperties unresolvedMemory;
    unresolvedMemory.gcnArchName = "gfx942:sramecc+:xnack-";
    unresolvedMemory.warpSize = 64;
    unresolvedMemory.multiProcessorCount = 304;
    const auto zeroMemoryKey = keyFor(graph, unresolvedMemory);

    {
        // Creates the shard (and its version line) under an unrelated key.
        const auto writer = makeNamedStateManager("test:PreviousFormat");
        writer->recordWinner(keyFor(graph, suffixedDeviceProperties()),
                             recordFor(0x51, 1.0),
                             WinnerWriteCause::FRESH_MISS);
    }
    const auto path = winnerCacheShardPath({"test:PreviousFormat"}, unresolvedMemory.gcnArchName);
    ASSERT_TRUE(std::filesystem::exists(path));
    {
        // Exactly what the previous build wrote: version 2, without compute/cache/partition fields.
        auto previous
            = nlohmann::json::parse(encodeWinnerRecordLine(zeroMemoryKey, recordFor(0x52, 2.0)));
        previous["v"] = 2;
        for(const char* field : {"clock_rate",
                                 "l2_cache_size",
                                 "regs_per_block",
                                 "xcd_count",
                                 "physical_multi_processor_count"})
        {
            previous["device"].erase(field);
        }
        std::ofstream out(path, std::ios::app);
        out << previous.dump() << "\n";
    }

    EXPECT_FALSE(makeNamedStateManager("test:PreviousFormat")->winnerFor(zeroMemoryKey).has_value())
        << "a previous-format line must miss, not decode its absent fields as zero";
}

/// A current-format line missing any device field is declined, never decoded as zero.
TEST(TestIngestorWinnerCache, ALineMissingAnyDeviceFieldIsDeclined)
{
    const ContentCarryingTestGraph graph{ContentCarryingTestGraph::Spec{}};
    const auto line
        = encodeWinnerRecordLine(keyFor(graph, suffixedDeviceProperties()), recordFor(0x61, 1.0));
    ASSERT_TRUE(decodeWinnerRecordLine(line).has_value());

    for(const char* field : {"gcn_arch_name",
                             "warp_size",
                             "multi_processor_count",
                             "total_global_mem",
                             "memory_bus_width",
                             "memory_clock_rate",
                             "shared_mem_per_block",
                             "clock_rate",
                             "l2_cache_size",
                             "regs_per_block",
                             "xcd_count",
                             "physical_multi_processor_count"})
    {
        SCOPED_TRACE(field);
        auto truncated = nlohmann::json::parse(line);
        truncated["device"].erase(field);
        EXPECT_FALSE(decodeWinnerRecordLine(truncated.dump()).has_value());
    }
}

/// Shard A_old, B, C, A_new at capacity 2: eviction may cost a miss, but A_old must never be
/// served over A_new.
TEST(TestIngestorWinnerCacheStateManager, AnEvictedNewerLineNeverLetsAnOlderDuplicateBack)
{
    const ScopedSymbols symbols("test.graph", acceptGraph, "test.kernel", countingFloatKernels);
    const ScopedCacheDir cacheDir("last_line_wins_bounded");
    const ContentCarryingTestGraph graph{ContentCarryingTestGraph::Spec{}};
    const EngineIdentity engine{"test:LastLineWinsBounded"};
    const auto keyA = keyFor(graph, suffixedDeviceProperties(100));
    const auto keyB = keyFor(graph, suffixedDeviceProperties(200));
    const auto keyC = keyFor(graph, suffixedDeviceProperties(300));

    {
        const auto writer = makeIdentifiedStateManager(engine, 2);
        writer->recordWinner(keyA, recordFor(0x71, 1.0), WinnerWriteCause::FRESH_MISS);
    }
    const auto path = winnerCacheShardPath(engine, keyA.device.properties().gcnArchName);
    ASSERT_TRUE(std::filesystem::exists(path));
    {
        std::ofstream out(path, std::ios::app);
        out << encodeWinnerRecordLine(keyB, recordFor(0x72, 1.0)) << "\n";
        out << encodeWinnerRecordLine(keyC, recordFor(0x73, 1.0)) << "\n";
        out << encodeWinnerRecordLine(keyA, recordFor(0x74, 1.0)) << "\n";
    }

    const auto served = makeIdentifiedStateManager(engine, 2)->winnerFor(keyA);
    ASSERT_TRUE(served.has_value()) << "the shard's newest lines must be the resident ones";
    EXPECT_NE(served->front().kernelId, testId(0x71))
        << "the superseded first line for A was served over the last one";
    EXPECT_EQ(served->front().kernelId, testId(0x74));
}

/// A manager built without an engine name has no shard path to compose, so it neither
/// reads nor writes even with a writable cache directory configured.
TEST(TestIngestorWinnerCacheStateManager, AnUnnamedEngineTouchesNoFile)
{
    const ScopedSymbols symbols("test.graph", acceptGraph, "test.kernel", countingFloatKernels);
    const ScopedCacheDir cacheDir("unnamed_engine");
    const ContentCarryingTestGraph graph{ContentCarryingTestGraph::Spec{}};
    const auto properties = suffixedDeviceProperties();
    const auto key = keyFor(graph, properties);

    const auto manager = makeStateManager();
    manager->recordWinner(key, recordFor(0x41, 1.0), WinnerWriteCause::FRESH_MISS);

    EXPECT_TRUE(manager->winnerFor(key).has_value());

    EXPECT_TRUE(std::filesystem::is_empty(cacheDir.path()))
        << "an unnamed engine wrote into the cache directory; every directly-constructed "
           "test manager would then share one shard";
}

/// B1.1 -- the in-process half of A2's fix: N threads call `recordWinner()` on ONE
/// manager, half racing a shared key. Counts RAW LINES in the shard file directly,
/// never through a manager: a manager-mediated count can never see a duplicate append,
/// because duplicates collapse last-wins when merged into `_winnerCache`, and
/// `readAllLines()` (used by `winnerFor`) also only ever returns the merged view, not a
/// per-line tally. Every racing thread on the shared key writes with the DEFAULT
/// (fresh-miss) write cause, so the presence gate in `writeBackToShard()` adopts every
/// write after the first regardless of ranked-id content -- otherwise a per-thread
/// append would run and the expected count would not be fixed.
///
/// Falsifying mutation: make the in-process mutex in `acquireLineStoreLock()` a no-op,
/// leaving only the file-level fcntl lock. POSIX fcntl locks are (process, inode)-scoped,
/// not per-descriptor or per-thread: with one process-wide registry entry per shard,
/// every thread of this test shares the SAME native descriptor, so the OS lock alone
/// cannot serialize them against each other, and the shared key's raw line count exceeds
/// 1 (observed 2-35+ extra lines in a standalone repro of the exact critical section).
///
/// NOT `_winnerCacheMutex`: `recordWinner()` calls `writeBackToShard()` BEFORE taking
/// it, so the shard's own lock -- taken by `lockLineStore()` and held across the
/// read-then-append -- is what this oracle depends on. Deleting `_winnerCacheMutex`
/// races the `_winnerCache` map instead and leaves the line counts below untouched.
///
/// This guards only the in-process (mutex) half of A2; the cross-process (file-lock)
/// half, which this in-process test structurally cannot observe, is covered by B1.2 in
/// TestLineStore.cpp/LineStoreLockHelper.cpp.
TEST(TestIngestorWinnerCacheStateManager, ConcurrentRecordWinnerOnOneKeyAppendsExactlyOneLine)
{
    const ScopedSymbols symbols("test.graph", acceptGraph, "test.kernel", countingFloatKernels);
    const ScopedCacheDir cacheDir("concurrent_record_winner");
    const ContentCarryingTestGraph graph{ContentCarryingTestGraph::Spec{}};
    const auto properties = suffixedDeviceProperties();
    const auto sharedKey = keyFor(graph, properties);

    constexpr int THREADS = 8;
    constexpr int ITERATIONS_PER_THREAD = 20;

    const auto manager = makeNamedStateManager("test:ConcurrentRecordWinner");

    std::vector<std::thread> threads;
    threads.reserve(THREADS);
    for(int t = 0; t < THREADS; ++t)
    {
        threads.emplace_back([&manager, &graph, sharedKey, t]() {
            for(int i = 0; i < ITERATIONS_PER_THREAD; ++i)
            {
                if(t % 2 == 0)
                {
                    // Half the threads race the SAME key: the fresh-miss presence gate
                    // adopts every write after the first regardless of ranked-id content,
                    // so every write after the first must adopt rather than append.
                    manager->recordWinner(
                        sharedKey, recordFor(0x71, 1.0 + i), WinnerWriteCause::FRESH_MISS);
                }
                else
                {
                    // The other half touch distinct keys, so a shard-wide lock (rather
                    // than a per-key one) is exercised without perturbing the shared
                    // key's expected count.
                    DeviceProperties distinctProperties = suffixedDeviceProperties();
                    distinctProperties.multiProcessorCount = 1000 + t;
                    manager->recordWinner(keyFor(graph, distinctProperties),
                                          recordFor(static_cast<uint8_t>(0x80 + t), 1.0 + i),
                                          WinnerWriteCause::FRESH_MISS);
                }
            }
        });
    }
    for(auto& thread : threads)
    {
        thread.join();
    }

    const auto path = winnerCacheShardPath({"test:ConcurrentRecordWinner"}, properties.gcnArchName);
    ASSERT_TRUE(std::filesystem::exists(path));
    std::ifstream shardFile(path);
    ASSERT_TRUE(shardFile.is_open());

    std::vector<std::string> rawLines;
    for(std::string line; std::getline(shardFile, line);)
    {
        rawLines.push_back(line);
    }

    ASSERT_FALSE(rawLines.empty());
    // Exactly one version line: a broken lock lets two threads both take the
    // create-if-absent branch and both write one (LineStore.hpp's openLineStore()).
    int versionLines = 0;
    int sharedKeyRecordLines = 0;
    const std::string sharedKernelIdText = toString(testId(0x71));
    for(const auto& line : rawLines)
    {
        if(line == winnerCacheVersion())
        {
            ++versionLines;
        }
        else if(line.find(sharedKernelIdText) != std::string::npos)
        {
            ++sharedKeyRecordLines;
        }
    }
    EXPECT_EQ(versionLines, 1) << "a broken lock let two threads both stamp the version line";
    EXPECT_EQ(sharedKeyRecordLines, 1)
        << "the shared key's ranked ids never changed, so exactly one line for it may "
           "exist; a broken lock lets racing threads both observe \"absent/unchanged\" "
           "and both append -- got "
        << sharedKeyRecordLines << " raw lines:\n"
        << [&rawLines] {
               std::string joined;
               for(const auto& l : rawLines)
               {
                   joined += l;
                   joined += '\n';
               }
               return joined;
           }();

    // A separate CONTENT assertion, not the counter above: a fresh manager reads back
    // exactly the shared record, proving the merged view is also correct.
    const auto freshManager = makeNamedStateManager("test:ConcurrentRecordWinner");
    const auto served = freshManager->winnerFor(sharedKey);
    ASSERT_TRUE(served.has_value());
    ASSERT_EQ(served->size(), 1U);
    EXPECT_EQ(served->front().kernelId, testId(0x71));
}

/// B1.3 -- refresh semantics for A1: a superseding record widens the shard rather than
/// replacing the earlier line, and the winning value is the ranking last observed by
/// disk order.
///
/// Falsifying mutation: pass `WinnerWriteCause::FRESH_MISS` (the default) on the second
/// `recordWinner()` call below instead of `COVERAGE_REBENCHMARK`. The presence gate in
/// `writeBackToShard()` then adopts the stale 3-kernel line instead of appending the
/// genuinely different 4-kernel one: the shard stays at 2 raw lines (version + one
/// record) instead of 3.
TEST(TestIngestorWinnerCacheStateManager, ASupersedingRecordWidensTheShardAndWins)
{
    const ScopedSymbols symbols("test.graph", acceptGraph, "test.kernel", countingFloatKernels);
    const ScopedCacheDir cacheDir("superseding_record");
    const ContentCarryingTestGraph graph{ContentCarryingTestGraph::Spec{}};
    const auto properties = suffixedDeviceProperties();
    const auto key = keyFor(graph, properties);

    const WinnerRecord threeKernelRecord{entryFor(definitionFor(0x81), 1.0),
                                         entryFor(definitionFor(0x82), 2.0),
                                         entryFor(definitionFor(0x83), 3.0)};
    const WinnerRecord fourKernelRecord{entryFor(definitionFor(0x81), 1.1),
                                        entryFor(definitionFor(0x82), 2.1),
                                        entryFor(definitionFor(0x83), 3.1),
                                        entryFor(definitionFor(0x84), 4.1)};

    {
        const auto writer = makeNamedStateManager("test:SupersedingRecord");
        writer->recordWinner(key, threeKernelRecord, WinnerWriteCause::FRESH_MISS);
        writer->recordWinner(key, fourKernelRecord, WinnerWriteCause::COVERAGE_REBENCHMARK);
    }

    const auto path = winnerCacheShardPath({"test:SupersedingRecord"}, properties.gcnArchName);
    ASSERT_TRUE(std::filesystem::exists(path));
    std::ifstream shardFile(path);
    ASSERT_TRUE(shardFile.is_open());
    std::vector<std::string> rawLines;
    for(std::string line; std::getline(shardFile, line);)
    {
        rawLines.push_back(line);
    }
    // version line + one line per genuinely distinct ranking.
    ASSERT_EQ(rawLines.size(), 3U) << "the shard must hold BOTH the 3-entry and the "
                                      "4-entry line, not just the latest";

    const auto reader = makeNamedStateManager("test:SupersedingRecord");
    const auto served = reader->winnerFor(key);
    ASSERT_TRUE(served.has_value());
    EXPECT_EQ(served->size(), 4U) << "winnerFor() must return the 4-entry (last-written) "
                                     "record, not the earlier 3-entry one";
}

/// B1.3 -- writing the SAME ranking twice adopts the on-disk copy both times and never
/// grows the shard.
///
/// Falsifying mutation: change the write-back gate in `writeBackToShard()` to always
/// append regardless of `WinnerWriteCause` (drop the presence check). The shard then
/// gains a line on the identical second `recordWinner()` call, and `rawLines.size()`
/// below observes 2 record lines instead of 1.
TEST(TestIngestorWinnerCacheStateManager, WritingTheIdenticalRecordTwiceAppendsNoLine)
{
    const ScopedSymbols symbols("test.graph", acceptGraph, "test.kernel", countingFloatKernels);
    const ScopedCacheDir cacheDir("identical_record_twice");
    const ContentCarryingTestGraph graph{ContentCarryingTestGraph::Spec{}};
    const auto properties = suffixedDeviceProperties();
    const auto key = keyFor(graph, properties);
    const WinnerRecord record{entryFor(definitionFor(0x91), 1.0),
                              entryFor(definitionFor(0x92), 2.0)};

    const auto manager = makeNamedStateManager("test:IdenticalRecordTwice");
    manager->recordWinner(key, record, WinnerWriteCause::FRESH_MISS);
    // A fresh-miss write (the default) adopts whatever line is already present for the
    // key, regardless of ranked-id content -- it never compares rankings.
    manager->recordWinner(
        key,
        WinnerRecord{entryFor(definitionFor(0x91), 9.0), entryFor(definitionFor(0x92), 9.0)},
        WinnerWriteCause::FRESH_MISS);

    const auto path = winnerCacheShardPath({"test:IdenticalRecordTwice"}, properties.gcnArchName);
    ASSERT_TRUE(std::filesystem::exists(path));
    std::ifstream shardFile(path);
    ASSERT_TRUE(shardFile.is_open());
    std::vector<std::string> rawLines;
    for(std::string line; std::getline(shardFile, line);)
    {
        rawLines.push_back(line);
    }
    ASSERT_EQ(rawLines.size(), 2U) << "version line plus exactly one record line; the "
                                      "unchanged second write must not append";
}

/// B1.3 -- on the ADOPT path (a fresh-miss write finds a record already present for the
/// key), the value that reaches `_winnerCache` must be the ON-DISK record
/// `writeBackToShard()` returned, not the caller's argument re-stored under its own
/// name. `timeMs` is the only field that can tell them apart here, since the presence
/// gate adopts regardless of content.
///
/// Falsifying mutation: in `recordWinner()`, change
/// `_winnerCache[key] = std::move(adopted);` to `_winnerCache[key] = record;` (the
/// caller's original argument). The disk's original `timeMs` (1.0) would then be
/// replaced by the second caller's `timeMs` (99.0) even though nothing was appended --
/// silently reintroducing whatever the second call's measurement was, on a ranking the
/// shard says is unchanged.
TEST(TestIngestorWinnerCacheStateManager, TheValueStoredInMemoryAfterAdoptionIsTheOnDiskRecord)
{
    const ScopedSymbols symbols("test.graph", acceptGraph, "test.kernel", countingFloatKernels);
    const ScopedCacheDir cacheDir("in_memory_after_adopt");
    const ContentCarryingTestGraph graph{ContentCarryingTestGraph::Spec{}};
    const auto properties = suffixedDeviceProperties();
    const auto key = keyFor(graph, properties);

    {
        const auto writer = makeNamedStateManager("test:InMemoryAfterAdopt");
        writer->recordWinner(
            key, recordFor(0xA1, 1.0), WinnerWriteCause::FRESH_MISS); // disk's timeMs stays 1.0
    }

    // A second, independent manager: its in-memory cache does not already hold this
    // key, so the only way `timeMs` reaches it is through writeBackToShard()'s return.
    // A fresh-miss write (the default) adopts whatever is already present for the key
    // regardless of ranked-id content, so the disk's original entry (timeMs 1.0) must be
    // what is adopted.
    const auto second = makeNamedStateManager("test:InMemoryAfterAdopt");
    second->recordWinner(key, recordFor(0xA1, 99.0), WinnerWriteCause::FRESH_MISS);

    const auto inMemory = second->winnerFor(key);
    ASSERT_TRUE(inMemory.has_value());
    ASSERT_EQ(inMemory->size(), 1U);
    EXPECT_EQ(inMemory->front().kernelId, testId(0xA1));
    EXPECT_DOUBLE_EQ(inMemory->front().timeMs, 1.0)
        << "_winnerCache must hold the ON-DISK record writeBackToShard() returned on "
           "adoption, not the caller's own argument re-stored under its own timeMs";
}

/// B1.3 -- a shard already holding TWO lines for one key: a fresh-miss write's ADOPT
/// value must come from the LAST line, not the first. The presence gate no longer
/// compares rankings, so append-vs-adopt cannot falsify a first-match scan any more --
/// both scans find "some" entry and both adopt. Only the CONTENT adopted distinguishes
/// them: a first-match scan would return the stale 0xB1 line instead of the last-written
/// 0xB2 one.
TEST(TestIngestorWinnerCacheStateManager, TwoLinesOneKeyComparesAgainstTheLastLine)
{
    const ScopedSymbols symbols("test.graph", acceptGraph, "test.kernel", countingFloatKernels);
    const ScopedCacheDir cacheDir("two_lines_last_wins");
    const ContentCarryingTestGraph graph{ContentCarryingTestGraph::Spec{}};
    const auto properties = suffixedDeviceProperties();
    const auto key = keyFor(graph, properties);

    const WinnerRecord firstRecord{entryFor(definitionFor(0xB1), 1.0)};
    const WinnerRecord secondRecord{entryFor(definitionFor(0xB2), 1.0)};

    {
        const auto writer = makeNamedStateManager("test:TwoLinesLastWins");
        writer->recordWinner(
            key, firstRecord, WinnerWriteCause::FRESH_MISS); // line 1: 0xB1, fresh miss
        // A re-benchmark, forced to append even though a line for this key already
        // exists: the presence gate alone would otherwise adopt line 1 and never widen
        // the shard to two lines.
        writer->recordWinner(
            key, secondRecord, WinnerWriteCause::COVERAGE_REBENCHMARK); // line 2: 0xB2
    }

    // A third, fresh-miss write. The presence gate adopts unconditionally once ANY line
    // exists for the key, so this neither appends nor depends on which line matched --
    // but the VALUE adopted must be line 2's (0xB2, timeMs 1.0), not line 1's, which only
    // a last-match scan guarantees.
    {
        const auto writer = makeNamedStateManager("test:TwoLinesLastWins");
        writer->recordWinner(
            key, WinnerRecord{entryFor(definitionFor(0xB2), 9.0)}, WinnerWriteCause::FRESH_MISS);
    }

    const auto path = winnerCacheShardPath({"test:TwoLinesLastWins"}, properties.gcnArchName);
    ASSERT_TRUE(std::filesystem::exists(path));
    std::ifstream shardFile(path);
    ASSERT_TRUE(shardFile.is_open());
    std::vector<std::string> rawLines;
    for(std::string line; std::getline(shardFile, line);)
    {
        rawLines.push_back(line);
    }
    ASSERT_EQ(rawLines.size(), 3U)
        << "version line plus exactly two record lines; a fresh-miss write must never append";

    const auto reader = makeNamedStateManager("test:TwoLinesLastWins");
    const auto served = reader->winnerFor(key);
    ASSERT_TRUE(served.has_value());
    ASSERT_EQ(served->size(), 1U);
    EXPECT_EQ(served->front().kernelId, testId(0xB2))
        << "a first-match scan would have adopted the stale 0xB1 line instead";
    EXPECT_DOUBLE_EQ(served->front().timeMs, 1.0)
        << "adopting must return line 2's on-disk value (timeMs 1.0), not the third "
           "write's own argument (timeMs 9.0)";
}

/// The adopt-gate cost this replaced: an ordinary second run of the SAME graph, with
/// benchmark measurement noise reordering the ranking, must not widen the shard. Two
/// fresh-miss writes racing (or repeating) the same key with genuinely different ranked
/// order both count as "a record already exists" under the presence gate, so the second
/// adopts rather than appends.
///
/// Falsifying mutation: compare rankings again (e.g. reintroduce a ranking-equality
/// check gating the fresh-miss adopt). A noisy reorder would then look like a
/// genuinely different ranking and append, and `rawLines.size()` below would observe 2
/// record lines instead of 1.
TEST(TestIngestorWinnerCacheStateManager, ANoisyReorderOnAFreshMissDoesNotGrowTheShard)
{
    const ScopedSymbols symbols("test.graph", acceptGraph, "test.kernel", countingFloatKernels);
    const ScopedCacheDir cacheDir("noisy_reorder_fresh_miss");
    const ContentCarryingTestGraph graph{ContentCarryingTestGraph::Spec{}};
    const auto properties = suffixedDeviceProperties();
    const auto key = keyFor(graph, properties);

    const WinnerRecord firstOrder{entryFor(definitionFor(0xC1), 1.0),
                                  entryFor(definitionFor(0xC2), 2.0)};
    const WinnerRecord reorderedIds{entryFor(definitionFor(0xC2), 3.0),
                                    entryFor(definitionFor(0xC1), 4.0)};

    const auto manager = makeNamedStateManager("test:NoisyReorderFreshMiss");
    manager->recordWinner(key, firstOrder, WinnerWriteCause::FRESH_MISS);
    manager->recordWinner(key, reorderedIds, WinnerWriteCause::FRESH_MISS);

    const auto path = winnerCacheShardPath({"test:NoisyReorderFreshMiss"}, properties.gcnArchName);
    ASSERT_TRUE(std::filesystem::exists(path));
    std::ifstream shardFile(path);
    ASSERT_TRUE(shardFile.is_open());
    std::vector<std::string> rawLines;
    for(std::string line; std::getline(shardFile, line);)
    {
        rawLines.push_back(line);
    }
    ASSERT_EQ(rawLines.size(), 2U)
        << "version line plus exactly one record line; two fresh-miss writes for one key "
           "must never widen the shard, regardless of ranked-id order";

    const auto served = manager->winnerFor(key);
    ASSERT_TRUE(served.has_value());
    ASSERT_EQ(served->size(), 2U);
    EXPECT_EQ(served->front().kernelId, testId(0xC1))
        << "the adopted ranking must be the FIRST-written one";
}

/// The complement of the test above: a coverage-triggered re-benchmark always appends,
/// even when the newly measured ranking happens to repeat the on-disk one exactly.
///
/// Falsifying mutation: gate the `COVERAGE_REBENCHMARK` append on a ranking comparison
/// (e.g. skip the append when the new ranking equals the on-disk one). The identical
/// second write below would then adopt instead of appending, and `rawLines.size()`
/// would observe 1 record line instead of 2.
TEST(TestIngestorWinnerCacheStateManager, ACoverageRebenchmarkAppendsEvenWhenTheRankingIsUnchanged)
{
    const ScopedSymbols symbols("test.graph", acceptGraph, "test.kernel", countingFloatKernels);
    const ScopedCacheDir cacheDir("coverage_rebenchmark_unchanged_ranking");
    const ContentCarryingTestGraph graph{ContentCarryingTestGraph::Spec{}};
    const auto properties = suffixedDeviceProperties();
    const auto key = keyFor(graph, properties);

    const WinnerRecord record{entryFor(definitionFor(0xD1), 1.0),
                              entryFor(definitionFor(0xD2), 2.0)};

    const auto manager = makeNamedStateManager("test:CoverageRebenchmarkUnchanged");
    manager->recordWinner(key, record, WinnerWriteCause::FRESH_MISS);
    manager->recordWinner(key, record, WinnerWriteCause::COVERAGE_REBENCHMARK);

    const auto path
        = winnerCacheShardPath({"test:CoverageRebenchmarkUnchanged"}, properties.gcnArchName);
    ASSERT_TRUE(std::filesystem::exists(path));
    std::ifstream shardFile(path);
    ASSERT_TRUE(shardFile.is_open());
    std::vector<std::string> rawLines;
    for(std::string line; std::getline(shardFile, line);)
    {
        rawLines.push_back(line);
    }
    ASSERT_EQ(rawLines.size(), 3U)
        << "version line plus two record lines; a coverage re-benchmark must append even "
           "when the ranking it measured is unchanged from the shard's";
}

/// The pair below is driven by ctest, not gtest: the writer runs in one process, exits,
/// and the reader runs in a second process against the same shard. Both are DISABLED_ by
/// default so a plain developer run skips them; ctest passes
/// --gtest_also_run_disabled_tests.
///
/// This test pins that `mightHaveWinnerFor()` (not a bare in-memory-empty check) is what
/// lets a cold manager reach the shard: reverting it to a `winnerCacheSize() == 0` guard
/// makes only this test fail.
TEST(TestIngestorWinnerCacheStateManager, AColdManagerOrdersACatalogFromTheShardAlone)
{
    const ScopedSymbols symbols("test.graph", acceptGraph, "test.kernel", countingFloatKernels);
    const ScopedCacheDir cacheDir("cold_order");
    const ContentCarryingTestGraph graph{ContentCarryingTestGraph::Spec{}};
    const auto properties = suffixedDeviceProperties();
    const MatchContext context{graph, 0, properties};

    // Record the heuristic's order reversed, covering the whole catalog, so a served
    // record is distinguishable from a heuristic ranking.
    std::vector<DescriptorId> reversedIds;
    {
        const auto writer = makeNamedStateManager("test:ColdOrder");
        const auto catalog = writer->sortedDefinitions(context);
        ASSERT_GE(catalog.size(), 2U) << "need at least two kernels for order to be observable";

        WinnerRecord record;
        double timeMs = 1.0;
        for(auto kernel = catalog.rbegin(); kernel != catalog.rend(); ++kernel)
        {
            record.push_back(entryFor(**kernel, timeMs));
            reversedIds.push_back((*kernel)->kernelId);
            timeMs += 1.0;
        }
        writer->recordWinner(WinnerKey{GraphContentKey{graph}, DeviceKey{properties}},
                             record,
                             WinnerWriteCause::FRESH_MISS);
    }

    // A manager that has recorded nothing: its in-memory cache is empty, so the only
    // way to the measured order is through the shard.
    const auto reader = makeNamedStateManager("test:ColdOrder");
    ASSERT_EQ(reader->winnerCacheSize(), 0U) << "the reader must start cold";

    const auto ordered = reader->sortedDefinitions(context);

    ASSERT_EQ(ordered.size(), reversedIds.size());
    for(size_t i = 0; i < reversedIds.size(); ++i)
    {
        EXPECT_EQ(ordered[i]->kernelId, reversedIds[i])
            << "entry " << i << " is not in the measured order the shard holds";
    }
}

constexpr const char* CROSS_PROCESS_ENGINE = "test:CrossProcess";

/// The fixed key both halves derive, so the reader looks for exactly what the writer
/// laid down.
WinnerKey crossProcessKey()
{
    const ContentCarryingTestGraph graph{ContentCarryingTestGraph::Spec{}};
    return WinnerKey{GraphContentKey{graph}, DeviceKey{suffixedDeviceProperties()}};
}

TEST(TestIngestorWinnerCacheCrossProcess, DISABLED_WriterLeavesARecordOnDisk)
{
    const ScopedSymbols symbols("test.graph", acceptGraph, "test.kernel", countingFloatKernels);
    ASSERT_FALSE(hipdnn_data_sdk::utilities::getEnv("HIPDNN_CACHE_DIR").empty())
        << "the ctest registration must supply a shared cache directory";

    const auto manager = makeNamedStateManager(CROSS_PROCESS_ENGINE);
    manager->recordWinner(crossProcessKey(), recordFor(0x51, 4.25), WinnerWriteCause::FRESH_MISS);

    const auto path
        = winnerCacheShardPath({CROSS_PROCESS_ENGINE}, suffixedDeviceProperties().gcnArchName);
    ASSERT_FALSE(path.empty());
    EXPECT_TRUE(std::filesystem::exists(path))
        << "the writer process left no shard for the reader process to find";
}

TEST(TestIngestorWinnerCacheCrossProcess, DISABLED_ReaderServesTheRecordTheWriterLeft)
{
    const ScopedSymbols symbols("test.graph", acceptGraph, "test.kernel", countingFloatKernels);
    ASSERT_FALSE(hipdnn_data_sdk::utilities::getEnv("HIPDNN_CACHE_DIR").empty())
        << "the ctest registration must supply a shared cache directory";

    // Nothing recorded in this process, so a hit can only come from the writer's file.
    const auto manager = makeNamedStateManager(CROSS_PROCESS_ENGINE);
    const auto served = manager->winnerFor(crossProcessKey());

    ASSERT_TRUE(served.has_value())
        << "a record written by a separate process was not served in this one";
    ASSERT_EQ(served->size(), 1U);
    EXPECT_EQ(served->front().kernelId, testId(0x51));
    EXPECT_DOUBLE_EQ(served->front().timeMs, 4.25);
}

} // namespace
} // namespace hipdnn_plugin_sdk::ingestor::testing

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
