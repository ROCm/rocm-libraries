// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <regex>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include <nlohmann/json.hpp>

#include <hipdnn_data_sdk/logging/LogLevel.hpp>
#include <hipdnn_data_sdk/utilities/EngineNames.hpp>
#include <hipdnn_data_sdk/utilities/RankingMetrics.hpp>
#include <hipdnn_flatbuffers_sdk/utilities/Uuid.hpp>
#include <hipdnn_plugin_sdk/heuristics/uhd/NativeScorerRegistry.hpp>
#include <hipdnn_plugin_sdk/heuristics/uhd/UhdParser.hpp>
#include <hipdnn_plugin_sdk/ingestor/DescriptorLoader.hpp>
#include <hipdnn_plugin_sdk/ingestor/LazyDescriptorCatalog.hpp>
#include <hipdnn_test_sdk/utilities/FileUtilities.hpp>
#include <hipdnn_test_sdk/utilities/LogRecorder.hpp>
#include <hipdnn_test_sdk/utilities/ScopedEnvironmentVariableSetter.hpp>

#include "DescriptorTreeFixtures.hpp"

/**
 * @file TestLazyDescriptorCatalog.cpp
 * @brief RFC 0028 § 3: the UED stage, the descriptor index and per-engine completion, against
 * descriptor trees written to disk, each compared with what the eager loader makes of the
 * same tree.
 */
namespace
{

using namespace hipdnn_plugin_sdk::ingestor;
using hipdnn_test_sdk::utilities::ScopedDirectory;
using hipdnn_test_sdk::utilities::SharedLogRecorder;

/// DispatchRegistry is keyed on the handle type; a private one keeps this suite's
/// registrations apart from every other suite's.
struct LazyHandle
{
};

/// Named apart from ingestor::Catalog, which the using-directive above also brings in.
using LazyCatalog = LazyDescriptorCatalog<LazyHandle>;

namespace tree = hipdnn_plugin_sdk::ingestor::testing::descriptor_tree;

using ScopedSymbols = tree::ScopedSymbols<LazyHandle>;

using tree::documentOfType;
using tree::Documents;
using tree::fileName;
using tree::headerMembers;
using tree::kernelDocument;
using tree::makeSetDocuments;
using tree::Members;
using tree::membersText;
using tree::openMembersText;
using tree::packedText;
using tree::packerLayout;
using tree::referenceLastKernel;
using tree::ROLE_DISPATCH;
using tree::ROLE_ENGINE;
using tree::ROLE_GRAPH_MATCHER;
using tree::ROLE_HEURISTIC;
using tree::ROLE_KERNEL_MATCHER;
using tree::ROLE_PACK;
using tree::ROLE_SCHEMA;
using tree::TestDocument;
using tree::testUuid;
using tree::uniqueDirectory;
using tree::writeDocument;
using tree::writeDocuments;
using tree::writeRaw;

DescriptorId uuid(const std::string& text)
{
    return hipdnn_flatbuffers_sdk::utilities::parseUuid(text);
}

constexpr char ROLE_SECOND_PACK = 'b';
constexpr char ROLE_SECOND_SCHEMA = 'c';
constexpr char ROLE_EXTRA_KERNEL = 'f';
constexpr char ROLE_PREDICTION = '0';

/// `predict_engine` scorers resolve through uhd::NativeScorerRegistry, not the ScoreRegistry
/// that ScopedSymbols fills.
const std::string PREDICTION_SYMBOL = "lazycatalog.prediction";

double predictionScore(const double* values, size_t count)
{
    return count == 0 ? 0.0 : values[0];
}

void removeDocumentOfType(Documents& documents, std::string_view suffix)
{
    const auto it = std::find_if(documents.begin(), documents.end(), [suffix](const auto& doc) {
        return doc.suffix == suffix;
    });
    if(it == documents.end())
    {
        throw std::runtime_error("no document of type " + std::string(suffix));
    }
    documents.erase(it);
}

/// The packer's layout with a `kernelDescriptors` body that is not JSON.
std::string garbageBodyPackText(const nlohmann::json& pack)
{
    return openMembersText(headerMembers(pack))
           + R"(,"kernelDescriptors":[{"id": this is not JSON at all)";
}

/// The `version` and `id` a prefix read needs, then a body that is not JSON.
std::string garbageBodyText(const nlohmann::json& document)
{
    return openMembersText({{"version", document.at("version")}, {"id", document.at("id")}})
           + R"(,"name": oops not JSON)";
}

/// A slotted engine (UED 1.1) of two slots over makeSetDocuments' files: `first` names the set's
/// KMD and has no ranker; `second` names a copy of that KMD, the set's UHD as its ranker, and the
/// `block_size` knob. Each slot has one pack (KDP 1.1): `first` the set's pack of three kernels,
/// `second` a pack of two kernels of its own. The UMDs and the UDD are the set's.
Documents makeSlottedSetDocuments(char tag, const std::string& engineName)
{
    auto documents = makeSetDocuments(tag, engineName);
    const auto secondSchemaId = testUuid(tag, ROLE_SECOND_SCHEMA);

    auto secondSchema = documentOfType(documents, ".kmd.json");
    secondSchema["id"] = secondSchemaId;
    secondSchema["name"] = "second slot fields";
    auto secondPack = documentOfType(documents, ".kdp.json");
    secondPack["version"] = "1.1";
    secondPack["id"] = testUuid(tag, ROLE_SECOND_PACK);
    secondPack["name"] = "second pack";
    secondPack["slot"] = "second";
    secondPack["kernelDescriptors"] = nlohmann::json::array(
        {kernelDocument(tag, 'd', 64, "FLOAT"), kernelDocument(tag, 'e', 128, "HALF")});

    auto& firstPack = documentOfType(documents, ".kdp.json");
    firstPack["version"] = "1.1";
    firstPack["slot"] = "first";

    auto slots = nlohmann::json::array();
    slots.push_back(nlohmann::json{{"name", "first"}, {"metadata", testUuid(tag, ROLE_SCHEMA)}});
    slots.push_back(
        nlohmann::json{{"name", "second"},
                       {"metadata", secondSchemaId},
                       {"sort_kernel_catalog", {{"default", testUuid(tag, ROLE_HEURISTIC)}}},
                       {"knobs", {"block_size"}}});
    documentOfType(documents, ".ued.json") = nlohmann::json{{"version", "1.1"},
                                                            {"id", testUuid(tag, ROLE_ENGINE)},
                                                            {"name", engineName},
                                                            {"slots", std::move(slots)}};

    documents.push_back(TestDocument{".kmd.json", std::move(secondSchema)});
    documents.push_back(TestDocument{".kdp.json", std::move(secondPack)});
    return documents;
}

int64_t engineIdOf(const std::string& name)
{
    return hipdnn_data_sdk::utilities::engineNameToId(name);
}

std::vector<DescriptorSet> eagerSets(const std::vector<std::filesystem::path>& roots)
{
    std::vector<DescriptorSet> sets;
    for(auto& validated : loadValidatedDescriptorSets<LazyHandle>(roots))
    {
        sets.push_back(std::move(validated.set));
    }
    return sets;
}

const DescriptorSet* findSet(const std::vector<DescriptorSet>& sets, const std::string& name)
{
    for(const auto& set : sets)
    {
        if(set.engine.name == name)
        {
            return &set;
        }
    }
    return nullptr;
}

std::vector<std::string> recordNames(const std::vector<UedRecord>& records)
{
    std::vector<std::string> names;
    names.reserve(records.size());
    for(const auto& record : records)
    {
        names.push_back(record.name);
    }
    return names;
}

size_t
    countLogs(const SharedLogRecorder& recorder, hipdnnSeverity_t severity, const std::string& text)
{
    const auto logs = recorder.getRecordedLogs();
    return static_cast<size_t>(std::count_if(logs.begin(), logs.end(), [&](const auto& log) {
        return log.severity == severity && log.message.find(text) != std::string::npos;
    }));
}

size_t countLogsMentioning(const SharedLogRecorder& recorder, const std::string& text)
{
    const auto logs = recorder.getRecordedLogs();
    return static_cast<size_t>(std::count_if(logs.begin(), logs.end(), [&](const auto& log) {
        return log.message.find(text) != std::string::npos;
    }));
}

template <typename TValue>
std::vector<std::string> keysOf(const std::map<std::string, TValue>& map)
{
    std::vector<std::string> keys;
    keys.reserve(map.size());
    for(const auto& entry : map)
    {
        keys.push_back(entry.first);
    }
    return keys;
}

/// The authored content operator== compares, plus every field the loader derives from the
/// file's location or backfills from the role map that names the model.
void expectSameHeuristic(const HeuristicDescriptor& lazy, const HeuristicDescriptor& eager)
{
    EXPECT_EQ(lazy, eager);
    EXPECT_EQ(lazy.modelArtifactPath, eager.modelArtifactPath);
    EXPECT_EQ(lazy.baseDir, eager.baseDir);
    EXPECT_EQ(lazy.treeRoot, eager.treeRoot);
    EXPECT_EQ(lazy.engineName, eager.engineName);
    EXPECT_EQ(lazy.role, eager.role);
    EXPECT_EQ(lazy.arch, eager.arch);
}

using ModelsByMetric = std::map<std::string, std::map<std::string, HeuristicDescriptor>>;

/// Models by metric, then architecture key: the same keys at both levels, and each model
/// compared as expectSameHeuristic compares it.
void expectSameModels(const ModelsByMetric& lazy, const ModelsByMetric& eager)
{
    ASSERT_EQ(keysOf(lazy), keysOf(eager));
    for(const auto& [metric, eagerByArch] : eager)
    {
        SCOPED_TRACE("metric '" + metric + "'");
        const auto& lazyByArch = lazy.at(metric);
        ASSERT_EQ(keysOf(lazyByArch), keysOf(eagerByArch));
        for(const auto& [arch, eagerModel] : eagerByArch)
        {
            SCOPED_TRACE("arch '" + arch + "'");
            expectSameHeuristic(lazyByArch.at(arch), eagerModel);
        }
    }
}

/// Every field the eager loader fills, including the ones stamped from where a file was found
/// and the ones backfilled from the role map, which the descriptors' operator== leaves out.
void expectSameSet(const DescriptorSet& lazy, const DescriptorSet& eager)
{
    SCOPED_TRACE("engine " + eager.engine.name);
    EXPECT_EQ(lazy.engine, eager.engine);
    EXPECT_EQ(lazy.engine.heuristicId, eager.engine.heuristicId);
    EXPECT_EQ(lazy.schema, eager.schema);
    EXPECT_EQ(lazy.matchers, eager.matchers);
    EXPECT_EQ(lazy.dispatches, eager.dispatches);
    EXPECT_EQ(lazy.packs, eager.packs);
    EXPECT_EQ(lazy.unavailableHeuristicArches, eager.unavailableHeuristicArches);
    EXPECT_EQ(lazy.unavailableEnginePredictionArches, eager.unavailableEnginePredictionArches);
    EXPECT_EQ(engineSelectorDocument(lazy).dump(2), engineSelectorDocument(eager).dump(2));
    {
        SCOPED_TRACE("heuristicsByMetric");
        expectSameModels(lazy.heuristicsByMetric, eager.heuristicsByMetric);
    }
    {
        SCOPED_TRACE("enginePredictionsByMetric");
        expectSameModels(lazy.enginePredictionsByMetric, eager.enginePredictionsByMetric);
    }
    ASSERT_EQ(lazy.heuristic.has_value(), eager.heuristic.has_value());
    if(lazy.heuristic)
    {
        expectSameHeuristic(*lazy.heuristic, *eager.heuristic);
    }
    const auto expectSameOrigins = [](const std::vector<KernelDescriptorPack>& lazyPacks,
                                      const std::vector<KernelDescriptorPack>& eagerPacks) {
        ASSERT_EQ(lazyPacks.size(), eagerPacks.size());
        for(size_t p = 0; p < lazyPacks.size(); ++p)
        {
            ASSERT_EQ(lazyPacks[p].kernels.size(), eagerPacks[p].kernels.size());
            for(size_t k = 0; k < lazyPacks[p].kernels.size(); ++k)
            {
                EXPECT_EQ(lazyPacks[p].kernels[k].originDirectory,
                          eagerPacks[p].kernels[k].originDirectory);
                EXPECT_EQ(lazyPacks[p].kernels[k].treeRoot, eagerPacks[p].kernels[k].treeRoot);
            }
        }
    };
    expectSameOrigins(lazy.packs, eager.packs);
    ASSERT_EQ(lazy.slots.size(), eager.slots.size());
    for(size_t s = 0; s < lazy.slots.size(); ++s)
    {
        const auto& lazySlot = lazy.slots[s];
        const auto& eagerSlot = eager.slots[s];
        SCOPED_TRACE("slot " + eagerSlot.name);
        EXPECT_EQ(lazySlot.name, eagerSlot.name);
        EXPECT_EQ(lazySlot.schema, eagerSlot.schema);
        EXPECT_EQ(lazySlot.packs, eagerSlot.packs);
        ASSERT_EQ(lazySlot.heuristic.has_value(), eagerSlot.heuristic.has_value());
        if(lazySlot.heuristic)
        {
            expectSameHeuristic(*lazySlot.heuristic, *eagerSlot.heuristic);
        }
        {
            SCOPED_TRACE("heuristicsByMetric");
            expectSameModels(lazySlot.heuristicsByMetric, eagerSlot.heuristicsByMetric);
        }
        EXPECT_EQ(lazySlot.unavailableHeuristicArches, eagerSlot.unavailableHeuristicArches);
        expectSameOrigins(lazySlot.packs, eagerSlot.packs);
    }
}

/// Completes every advertised engine and compares it with the eager load of @p roots: an engine
/// the eager load keeps completes to the same set, and one it drops declines.
void expectCompletionMatchesEager(LazyCatalog& catalog,
                                  const std::vector<std::filesystem::path>& roots)
{
    ASSERT_FALSE(catalog.records().empty());
    const auto eager = eagerSets(roots);
    for(const auto& record : catalog.records())
    {
        const auto completed = catalog.complete(record.engineId);
        const auto* expected = findSet(eager, record.name);
        if(expected == nullptr)
        {
            EXPECT_EQ(completed, nullptr) << record.name << " completed; the eager load drops it";
            EXPECT_EQ(catalog.completionState(record.engineId), CompletionState::DECLINED);
            continue;
        }
        ASSERT_NE(completed, nullptr) << record.name << " declined; the eager load keeps it";
        ASSERT_NE(completed->state, nullptr);
        expectSameSet(completed->set, *expected);
    }
    // Every engine the eager load keeps is advertised.
    for(const auto& set : eager)
    {
        const auto names = recordNames(catalog.records());
        EXPECT_NE(std::find(names.begin(), names.end(), set.engine.name), names.end())
            << set.engine.name;
    }
}

std::string declineText(const std::string& name)
{
    return "engine '" + name + "' declined";
}

/// ERROR lines in which @p file fails to parse over its key @p key: the line the eager walk logs
/// for a file that fails to parse, which a repeated-key disagreement makes a candidate log. Only
/// a KDP reaches the disagreement check; every other type fails on the repeated key first (see
/// countDuplicateKeyFailures).
size_t countRepeatedKeyFailures(const SharedLogRecorder& recorder,
                                const std::string& file,
                                const std::string& key)
{
    const auto logs = recorder.getRecordedLogs();
    return static_cast<size_t>(std::count_if(logs.begin(), logs.end(), [&](const auto& log) {
        return log.severity == HIPDNN_SEV_ERROR
               && log.message.find("failed to parse") != std::string::npos
               && log.message.find(file) != std::string::npos
               && log.message.find("key '" + key + "'") != std::string::npos
               && log.message.find("is repeated after the leading keys") != std::string::npos;
    }));
}

/// ERROR lines in which @p file fails to parse because @p key repeats within one object: the
/// line the eager walk logs for a non-KDP file with a repeated key.
size_t countDuplicateKeyFailures(const SharedLogRecorder& recorder,
                                 const std::string& file,
                                 const std::string& key)
{
    const auto logs = recorder.getRecordedLogs();
    return static_cast<size_t>(std::count_if(logs.begin(), logs.end(), [&](const auto& log) {
        return log.severity == HIPDNN_SEV_ERROR
               && log.message.find("failed to parse") != std::string::npos
               && log.message.find(file) != std::string::npos
               && log.message.find("duplicate key '" + key + "'") != std::string::npos;
    }));
}

/// @p members, then @p key once more with @p later: the prefix read keeps the first value, a
/// full parse refuses the repeated key, and a KDP's single-pass scan keeps the last value.
std::string
    repeatedKeyText(const Members& members, const std::string& key, const nlohmann::json& later)
{
    return openMembersText(members) + "," + nlohmann::json(key).dump() + ":" + later.dump() + "}";
}

/// The authored layout of @p pack: its header without `arch`, the kernels, then @p arch.
std::string archAfterKernelsText(const nlohmann::json& pack, const nlohmann::json& arch)
{
    Members members;
    for(auto& member : headerMembers(pack))
    {
        if(member.first != "arch")
        {
            members.push_back(std::move(member));
        }
    }
    members.emplace_back("kernelDescriptors", pack.at("kernelDescriptors"));
    members.emplace_back("arch", arch);
    return membersText(members);
}

} // namespace

// ---------------------------------------------------------------------------
// Tier 0: the UED stage
// ---------------------------------------------------------------------------

/// RFC 0028 § 3.1: plugin load reads every UED and opens no other descriptor, so a corrupt
/// file of every other type beside a valid UED costs nothing at load.
TEST(TestLazyDescriptorCatalog, UedStageOpensNoOtherDescriptorFile)
{
    const ScopedSymbols symbols;
    const auto recorder = SharedLogRecorder::withOverrideLevel(HIPDNN_SEV_INFO);
    const ScopedDirectory dir(uniqueDirectory("ued_only"));
    auto documents = makeSetDocuments('1', "lazytest:ued_only");
    writeDocument(dir.path(), {".ued.json", documentOfType(documents, ".ued.json")});
    const std::vector<std::string> corrupt = {"corrupt_kmd.kmd.json",
                                              "corrupt_uhd.uhd.json",
                                              "corrupt_umd.umd.json",
                                              "corrupt_udd.udd.json",
                                              "corrupt_kdp.kdp.json",
                                              "corrupt_ukd.ukd.json"};
    for(const auto& name : corrupt)
    {
        writeRaw(dir.path(), name, "this is not JSON");
    }

    const LazyCatalog catalog({dir.path()});
    const auto stage = detail::loadUedStage({dir.path()});

    ASSERT_EQ(catalog.records().size(), 1u);
    const auto& record = catalog.records().front();
    EXPECT_EQ(record.name, "lazytest:ued_only");
    EXPECT_EQ(record.engineId, engineIdOf("lazytest:ued_only"));
    EXPECT_EQ(record.id, uuid(testUuid('1', ROLE_ENGINE)));
    EXPECT_EQ(record.path.filename(),
              fileName({".ued.json", documentOfType(documents, ".ued.json")}));
    EXPECT_TRUE(record.operations.empty());
    ASSERT_EQ(stage.records.size(), 1u);
    EXPECT_EQ(stage.records.front().name, "lazytest:ued_only");
    EXPECT_EQ(stage.engines.size(), 1u);
    EXPECT_FALSE(catalog.indexBuilt());
    for(const auto& name : corrupt)
    {
        EXPECT_EQ(countLogsMentioning(recorder, name), 0u) << name;
    }

    // Positive control: the eager catalog opens every one of them and says so.
    static_cast<void>(loadDescriptorCatalog(dir.path()));
    for(const auto& name : corrupt)
    {
        EXPECT_GE(countLogsMentioning(recorder, name), 1u) << name;
    }
}

/// The record carries what the provider builds its proxy from (RFC 0028 § 3.1): an absent
/// `operations_match` reads as ANY, an authored "only" as ONLY.
TEST(TestLazyDescriptorCatalog, UedRecordCarriesOperationsAndSdkVersion)
{
    const ScopedDirectory dir(uniqueDirectory("record_fields"));
    auto documents = makeSetDocuments('1', "lazytest:record_fields");
    auto& ued = documentOfType(documents, ".ued.json");
    ued["version"] = "1.2";
    ued["operations"] = {"sdpa", "sdpa_bwd"};
    writeDocument(dir.path(), {".ued.json", ued});
    auto allDocuments = makeSetDocuments('2', "lazytest:record_fields_only");
    auto& allUed = documentOfType(allDocuments, ".ued.json");
    allUed["version"] = "1.2";
    allUed["operations"] = {"pointwise"};
    allUed["operations_match"] = "only";
    writeDocument(dir.path(), {".ued.json", allUed});

    const auto stage = detail::loadUedStage({dir.path()});
    const auto eager = loadDescriptorCatalog(dir.path());

    ASSERT_EQ(stage.records.size(), 2u);
    const auto& record = stage.records.front();
    EXPECT_EQ(record.name, "lazytest:record_fields");
    EXPECT_EQ(record.operations, (std::vector<std::string>{"sdpa", "sdpa_bwd"}));
    EXPECT_EQ(record.operationsMatch, OperationsMatch::ANY);
    const auto& parsed = eager.engines.at(uuid(testUuid('1', ROLE_ENGINE))).descriptor;
    EXPECT_EQ(record.sdkVersion, parsed.sdkVersion);
    EXPECT_EQ(record.operations, parsed.operations);
    EXPECT_EQ(record.operationsMatch, parsed.operationsMatch);

    const auto& allRecord = stage.records.back();
    EXPECT_EQ(allRecord.name, "lazytest:record_fields_only");
    EXPECT_EQ(allRecord.operations, (std::vector<std::string>{"pointwise"}));
    EXPECT_EQ(allRecord.operationsMatch, OperationsMatch::ONLY);
    const auto& allParsed = eager.engines.at(uuid(testUuid('2', ROLE_ENGINE))).descriptor;
    EXPECT_EQ(allRecord.operationsMatch, allParsed.operationsMatch);
}

/// RFC 0028 § 4.2: the advertised set is a superset of the eager set, and differs from it only
/// by engines the eager resolve drops after the UED-level checks.
TEST(TestLazyDescriptorCatalog, AdvertisedSetDiffersFromEagerOnlyByEnginesDroppedLater)
{
    const ScopedSymbols symbols;
    const ScopedDirectory dir(uniqueDirectory("advertised"));

    writeDocuments(dir.path(), makeSetDocuments('1', "lazytest:adv_ok"));

    // Two UEDs claiming one name: both dropped (RFC 0020 § 13.2.1).
    writeDocuments(dir.path(), makeSetDocuments('2', "lazytest:adv_duplicate"));
    writeDocuments(dir.path(), makeSetDocuments('3', "lazytest:adv_duplicate"));

    // Disabled by name.
    writeDocuments(dir.path(), makeSetDocuments('4', "lazytest:adv_disabled"));
    const hipdnn_test_sdk::utilities::ScopedEnvironmentVariableSetter disable(
        "HIPDNN_DISABLE_ENGINES", "lazytest:adv_disabled");

    // Two differing files defining one UED id in one root: the id is poisoned.
    auto conflicted = makeSetDocuments('5', "lazytest:adv_conflicted_a");
    writeDocuments(dir.path(), conflicted);
    auto other = documentOfType(conflicted, ".ued.json");
    other["name"] = "lazytest:adv_conflicted_b";
    writeRaw(dir.path(), "zz_conflicted_copy.ued.json", other.dump(2));

    // A name hashing onto an engine another component already registered.
    static const std::string s_claimed = "lazytest:adv_already_claimed";
    static const hipdnn_data_sdk::utilities::EngineRegistrar s_registrar{s_claimed};
    writeDocuments(dir.path(), makeSetDocuments('6', s_claimed));

    // An unregistered graph_match symbol drops the engine before it is advertised (§ 4.2).
    auto unmatched = makeSetDocuments('7', "lazytest:adv_graph_match_missing");
    documentOfType(unmatched, ".ued.json")["graph_match"]
        = {{"native", "lazycatalog.unregistered_graph_match"}};
    writeDocuments(dir.path(), unmatched);

    // A missing KMD: the eager resolve drops it; the UED stage advertises it.
    auto missingKmd = makeSetDocuments('8', "lazytest:adv_missing_kmd");
    removeDocumentOfType(missingKmd, ".kmd.json");
    writeDocuments(dir.path(), missingKmd);

    const LazyCatalog catalog({dir.path()});
    const auto eager = eagerSets({dir.path()});

    std::vector<std::string> eagerNames;
    eagerNames.reserve(eager.size());
    for(const auto& set : eager)
    {
        eagerNames.push_back(set.engine.name);
    }
    auto advertised = recordNames(catalog.records());
    std::sort(advertised.begin(), advertised.end());
    std::sort(eagerNames.begin(), eagerNames.end());

    EXPECT_EQ(eagerNames, (std::vector<std::string>{"lazytest:adv_ok"}));
    EXPECT_EQ(advertised,
              (std::vector<std::string>{"lazytest:adv_missing_kmd", "lazytest:adv_ok"}));
}

/// Definition order is the eager resolver's: ascending UED UUID.
TEST(TestLazyDescriptorCatalog, RecordsAreInAscendingUuidOrder)
{
    const ScopedDirectory dir(uniqueDirectory("record_order"));
    writeDocuments(dir.path(), makeSetDocuments('3', "lazytest:order_c"));
    writeDocuments(dir.path(), makeSetDocuments('1', "lazytest:order_a"));
    writeDocuments(dir.path(), makeSetDocuments('2', "lazytest:order_b"));

    const auto stage = detail::loadUedStage({dir.path()});

    EXPECT_EQ(
        recordNames(stage.records),
        (std::vector<std::string>{"lazytest:order_a", "lazytest:order_b", "lazytest:order_c"}));
}

// ---------------------------------------------------------------------------
// Tier 1: the descriptor index
// ---------------------------------------------------------------------------

/// RFC 0028 § 3.2: a packed KDP is indexed from its header; its kernels are never read.
TEST(TestLazyDescriptorCatalog, IndexReadsThePackedHeaderOfAPackWithGarbageKernels)
{
    const ScopedDirectory dir(uniqueDirectory("index_packed_garbage"));
    auto documents = makeSetDocuments('1', "lazytest:index_packed");
    auto pack = documentOfType(documents, ".kdp.json");
    pack["arch"] = {"gfx942"};
    removeDocumentOfType(documents, ".kdp.json");
    writeDocuments(dir.path(), documents);
    writeRaw(dir.path(), "garbage.kdp.json", garbageBodyPackText(pack));

    const auto index = detail::buildDescriptorIndex({dir.path()});

    const ArchKey key{uuid(testUuid('1', ROLE_PACK)), {"gfx942"}};
    ASSERT_EQ(index.packs.count(key), 1u);
    const auto& candidates = index.packs.at(key);
    ASSERT_EQ(candidates.size(), 1u);
    EXPECT_EQ(candidates.front().engine, uuid(testUuid('1', ROLE_ENGINE)));
    EXPECT_EQ(candidates.front().arch, (std::vector<std::string>{"gfx942"}));
    EXPECT_EQ(candidates.front().root, 0u);
    EXPECT_EQ(candidates.front().path.filename(), "garbage.kdp.json");
    ASSERT_EQ(index.enginePacks.count(uuid(testUuid('1', ROLE_ENGINE))), 1u);
    EXPECT_EQ(index.enginePacks.at(uuid(testUuid('1', ROLE_ENGINE))).count(key), 1u);
    EXPECT_EQ(index.schemas.count(uuid(testUuid('1', ROLE_SCHEMA))), 1u);
    EXPECT_EQ(index.heuristics.count(uuid(testUuid('1', ROLE_HEURISTIC))), 1u);
    EXPECT_EQ(index.matchers.count(uuid(testUuid('1', ROLE_GRAPH_MATCHER))), 1u);
    EXPECT_EQ(index.matchers.count(uuid(testUuid('1', ROLE_KERNEL_MATCHER))), 1u);
    EXPECT_EQ(index.dispatches.count(uuid(testUuid('1', ROLE_DISPATCH))), 1u);
    EXPECT_EQ(index.roots, (std::vector<std::filesystem::path>{dir.path()}));
}

/// A KDP with no `arch` before its kernels is filed under its id and engine from its prefix, its
/// key left to completion. Its kernels are never read, so a body that is not JSON costs nothing
/// at index build.
TEST(TestLazyDescriptorCatalog, IndexFilesAPackWithoutArchInItsPrefixByIdAndEngine)
{
    const auto recorder = SharedLogRecorder::withOverrideLevel(HIPDNN_SEV_INFO);
    const ScopedDirectory dir(uniqueDirectory("index_arch_deferred"));
    auto documents = makeSetDocuments('1', "lazytest:index_arch_deferred");
    const auto pack = documentOfType(documents, ".kdp.json");
    removeDocumentOfType(documents, ".kdp.json");
    writeDocuments(dir.path(), documents);
    writeRaw(dir.path(), "deferred.kdp.json", garbageBodyPackText(pack));

    const auto index = detail::buildDescriptorIndex({dir.path()});

    const auto packId = uuid(testUuid('1', ROLE_PACK));
    const auto engineId = uuid(testUuid('1', ROLE_ENGINE));
    EXPECT_TRUE(index.packs.empty());
    EXPECT_EQ(index.enginePacks.count(engineId), 0u);
    ASSERT_EQ(index.archDeferredPacks.count(packId), 1u);
    const auto& candidates = index.archDeferredPacks.at(packId);
    ASSERT_EQ(candidates.size(), 1u);
    EXPECT_EQ(candidates.front().engine, engineId);
    EXPECT_TRUE(candidates.front().arch.empty());
    EXPECT_EQ(candidates.front().name, "pack");
    EXPECT_EQ(candidates.front().version, "1.0");
    EXPECT_EQ(candidates.front().path.filename(), "deferred.kdp.json");
    ASSERT_EQ(index.engineArchDeferredPacks.count(engineId), 1u);
    EXPECT_EQ(index.engineArchDeferredPacks.at(engineId), (std::set<DescriptorId>{packId}));
    EXPECT_EQ(countLogsMentioning(recorder, "deferred.kdp.json"), 0u)
        << recorder.getRecordedLogsAsString();

    // Positive control: the eager load parses the kernels and fails the file.
    static_cast<void>(loadDescriptorCatalog(dir.path()));
    EXPECT_GE(countLogsMentioning(recorder, "deferred.kdp.json"), 1u);
}

/// A KDP whose `engine` follows its kernels is read whole, so its `arch` after the kernels is
/// read too, and the pack is filed under the key the full parse gives it.
TEST(TestLazyDescriptorCatalog, IndexReadsWholeAPackWhoseEngineFollowsTheKernels)
{
    const ScopedDirectory dir(uniqueDirectory("index_engine_after"));
    auto documents = makeSetDocuments('1', "lazytest:index_engine_after");
    const auto pack = documentOfType(documents, ".kdp.json");
    removeDocumentOfType(documents, ".kdp.json");
    writeDocuments(dir.path(), documents);
    Members members;
    for(auto& member : headerMembers(pack))
    {
        if(member.first != "engine")
        {
            members.push_back(std::move(member));
        }
    }
    members.emplace_back("kernelDescriptors", pack.at("kernelDescriptors"));
    members.emplace_back("engine", pack.at("engine"));
    members.emplace_back("arch", nlohmann::json::array({"gfx950", "gfx942"}));
    writeRaw(dir.path(), "engine_after.kdp.json", membersText(members));

    const auto index = detail::buildDescriptorIndex({dir.path()});
    const auto eager = loadDescriptorCatalog(dir.path());

    EXPECT_TRUE(index.archDeferredPacks.empty());
    ASSERT_EQ(eager.packs.size(), 1u);
    ASSERT_EQ(index.packs.size(), 1u);
    EXPECT_EQ(index.packs.begin()->first, eager.packs.begin()->first);
    const auto& candidate = index.packs.begin()->second.front();
    EXPECT_EQ(candidate.engine, eager.packs.begin()->second.descriptor.engineId);
    EXPECT_EQ(candidate.arch, (std::vector<std::string>{"gfx950", "gfx942"}));
}

/// A standalone UKD is indexed by (id, arch), as the eager catalog keys it.
TEST(TestLazyDescriptorCatalog, IndexKeysAStandaloneKernelByIdAndArch)
{
    const ScopedDirectory dir(uniqueDirectory("index_ukd"));
    auto documents = makeSetDocuments('1', "lazytest:index_ukd");
    referenceLastKernel(documents);
    documentOfType(documents, ".ukd.json")["arch"] = {"gfx942"};
    writeDocuments(dir.path(), documents);

    const auto index = detail::buildDescriptorIndex({dir.path()});
    const auto eager = loadDescriptorCatalog(dir.path());

    ASSERT_EQ(eager.kernels.size(), 1u);
    ASSERT_EQ(index.kernels.size(), 1u);
    EXPECT_EQ(index.kernels.begin()->first, eager.kernels.begin()->first);
    EXPECT_EQ(index.kernels.begin()->first, (ArchKey{uuid(testUuid('1', 'a')), {"gfx942"}}));
}

/// Candidates of one key are kept in root order, so resolution can fall through.
TEST(TestLazyDescriptorCatalog, IndexKeepsEveryCandidateOfAKeyInRootOrder)
{
    const ScopedDirectory first(uniqueDirectory("index_roots_first"));
    const ScopedDirectory second(uniqueDirectory("index_roots_second"));
    auto documents = makeSetDocuments('1', "lazytest:index_roots");
    writeDocuments(first.path(), documents);
    writeDocument(second.path(), {".kmd.json", documentOfType(documents, ".kmd.json")});

    const auto index = detail::buildDescriptorIndex({first.path(), second.path()});

    const auto schemaId = uuid(testUuid('1', ROLE_SCHEMA));
    ASSERT_EQ(index.schemas.count(schemaId), 1u);
    const auto& candidates = index.schemas.at(schemaId);
    ASSERT_EQ(candidates.size(), 2u);
    EXPECT_EQ(candidates[0].root, 0u);
    EXPECT_EQ(candidates[1].root, 1u);
    EXPECT_EQ(candidates[0].path.parent_path(), first.path());
    EXPECT_EQ(candidates[1].path.parent_path(), second.path());
}

/// The prefix read keeps the UHD reader's depth and size bounds, so a UHD the full read refuses
/// is not indexed. The size bound is exercised through a lowered limit on the set's own UHD; the
/// index build's own limit is the next case's.
TEST(TestLazyDescriptorCatalog, IndexKeepsTheUhdReadersDepthAndSizeBounds)
{
    const auto recorder = SharedLogRecorder::withOverrideLevel(HIPDNN_SEV_ERROR);
    const ScopedDirectory dir(uniqueDirectory("index_uhd_bounds"));
    auto documents = makeSetDocuments('1', "lazytest:index_uhd_bounds");
    writeDocuments(dir.path(), documents);

    const auto deepId = testUuid('2', ROLE_HEURISTIC);
    std::string deep = R"({"x-deep":)";
    deep += std::string(500, '[') + std::string(500, ']');
    deep += R"(,"version":"1.0","id":")" + deepId + R"(","name":"deep"})";
    writeRaw(dir.path(), "deep.uhd.json", deep);

    const auto index = detail::buildDescriptorIndex({dir.path()});
    const auto eager = loadDescriptorCatalog(dir.path());

    ASSERT_EQ(index.heuristics.count(uuid(testUuid('1', ROLE_HEURISTIC))), 1u);
    EXPECT_EQ(eager.heuristics.count(uuid(deepId)), 0u);
    EXPECT_EQ(index.heuristics.count(uuid(deepId)), 0u);

    // A limit of the file's exact size admits it; one byte less refuses it.
    const auto uhdPath
        = dir.path() / fileName({".uhd.json", documentOfType(documents, ".uhd.json")});
    const auto size = static_cast<size_t>(std::filesystem::file_size(uhdPath));
    const auto& uhdType = detail::fileTypeForSuffix(detail::SUFFIX_UHD);
    const auto atLimit
        = detail::readDescriptorHeader(uhdPath, uhdType, detail::PREFIX_PACK_REQUIRED, size);
    ASSERT_TRUE(atLimit.has_value()) << recorder.getRecordedLogsAsString();
    EXPECT_EQ(atLimit->at("id").get<std::string>(), testUuid('1', ROLE_HEURISTIC));
    EXPECT_EQ(countLogs(recorder, HIPDNN_SEV_ERROR, "UHD exceeds input-size bound"), 0u);
    EXPECT_FALSE(
        detail::readDescriptorHeader(uhdPath, uhdType, detail::PREFIX_PACK_REQUIRED, size - 1)
            .has_value());
    EXPECT_EQ(countLogs(recorder, HIPDNN_SEV_ERROR, "UHD exceeds input-size bound"), 1u)
        << recorder.getRecordedLogsAsString();
}

/// The index build bounds a UHD by the UHD reader's input-size limit: a UHD one byte over it is
/// refused unread and logged once. The file is extended sparse, not written.
TEST(TestLazyDescriptorCatalog, IndexRefusesAUhdOneByteOverTheUhdReadersSizeBound)
{
    const auto recorder = SharedLogRecorder::withOverrideLevel(HIPDNN_SEV_ERROR);
    const ScopedDirectory dir(uniqueDirectory("index_uhd_default_bound"));
    writeDocuments(dir.path(), makeSetDocuments('1', "lazytest:index_uhd_default_bound"));
    const auto oversized = writeRaw(dir.path(), "x.uhd.json", "");
    std::filesystem::resize_file(oversized,
                                 hipdnn_plugin_sdk::uhd::parser_detail::MAX_DOCUMENT_BYTES + 1);

    const auto index = detail::buildDescriptorIndex({dir.path()});

    ASSERT_EQ(index.heuristics.size(), 1u) << recorder.getRecordedLogsAsString();
    const auto setHeuristic = uuid(testUuid('1', ROLE_HEURISTIC));
    ASSERT_EQ(index.heuristics.count(setHeuristic), 1u);
    const auto& candidates = index.heuristics.at(setHeuristic);
    ASSERT_EQ(candidates.size(), 1u);
    EXPECT_NE(candidates[0].path.filename(), oversized.filename());
    EXPECT_EQ(countLogs(recorder, HIPDNN_SEV_ERROR, "UHD exceeds input-size bound"), 1u)
        << recorder.getRecordedLogsAsString();
    EXPECT_EQ(countLogsMentioning(recorder, "x.uhd.json"), 1u)
        << recorder.getRecordedLogsAsString();
}

/// Plugin load builds no index; the first completion builds it.
TEST(TestLazyDescriptorCatalog, TheFirstCompletionBuildsTheIndex)
{
    const ScopedSymbols symbols;
    const ScopedDirectory dir(uniqueDirectory("index_latch"));
    writeDocuments(dir.path(), makeSetDocuments('1', "lazytest:index_latch"));

    LazyCatalog catalog({dir.path()});
    EXPECT_FALSE(catalog.indexBuilt());
    EXPECT_EQ(catalog.completionState(engineIdOf("lazytest:index_latch")),
              CompletionState::NOT_STARTED);
    EXPECT_FALSE(catalog.indexBuilt());

    EXPECT_NE(catalog.complete(engineIdOf("lazytest:index_latch")), nullptr);
    EXPECT_TRUE(catalog.indexBuilt());
}

/// RFC 0028 § 4: the index build logs one INFO summary line, naming the non-UED files it read
/// and the time it took, however many completions reach the built index.
TEST(TestLazyDescriptorCatalog, TheIndexBuildLogsOneSummaryLineNamingItsFileCount)
{
    const ScopedSymbols symbols;
    const auto recorder = SharedLogRecorder::withOverrideLevel(HIPDNN_SEV_INFO);
    const ScopedDirectory dir(uniqueDirectory("index_summary"));
    const auto first = makeSetDocuments('1', "lazytest:index_summary_a");
    const auto second = makeSetDocuments('2', "lazytest:index_summary_b");
    writeDocuments(dir.path(), first);
    writeDocuments(dir.path(), second);
    size_t nonUedFiles = 0;
    for(const auto* documents : {&first, &second})
    {
        nonUedFiles += static_cast<size_t>(
            std::count_if(documents->begin(), documents->end(), [](const TestDocument& document) {
                return document.suffix != ".ued.json";
            }));
    }
    ASSERT_GT(nonUedFiles, 0u);
    const std::string summary = "ingestor: descriptor index built: ";

    LazyCatalog catalog({dir.path()});
    EXPECT_EQ(countLogs(recorder, HIPDNN_SEV_INFO, summary), 0u);

    ASSERT_NE(catalog.complete(engineIdOf("lazytest:index_summary_a")), nullptr);
    ASSERT_NE(catalog.complete(engineIdOf("lazytest:index_summary_b")), nullptr);

    EXPECT_EQ(countLogs(recorder, HIPDNN_SEV_INFO, summary), 1u)
        << recorder.getRecordedLogsAsString();
    const std::regex line(summary + std::to_string(nonUedFiles)
                          + R"( file\(s\) in [0-9]+\.[0-9]{3} ms)");
    const auto logs = recorder.getRecordedLogs();
    EXPECT_EQ(std::count_if(logs.begin(),
                            logs.end(),
                            [&line](const auto& log) {
                                return log.severity == HIPDNN_SEV_INFO
                                       && std::regex_search(log.message, line);
                            }),
              1)
        << recorder.getRecordedLogsAsString();
}

/// RFC 0028 § 3.2: whole-tree diagnostics run once, at the first completion: an orphan pack is
/// reported then, and once.
TEST(TestLazyDescriptorCatalog, AnOrphanPackIsReportedOnceAtTheFirstCompletion)
{
    const ScopedSymbols symbols;
    const auto recorder = SharedLogRecorder::withOverrideLevel(HIPDNN_SEV_ERROR);
    const ScopedDirectory dir(uniqueDirectory("orphan"));
    auto documents = makeSetDocuments('1', "lazytest:orphan_owner");
    auto orphan = documentOfType(documents, ".kdp.json");
    orphan["id"] = testUuid('1', ROLE_SECOND_PACK);
    orphan["name"] = "orphan";
    const auto orphanEngine = testUuid('9', ROLE_ENGINE);
    orphan["engine"] = orphanEngine;
    documents.push_back({".kdp.json", orphan});
    writeDocuments(dir.path(), documents);
    const std::string orphanText = "names engine " + orphanEngine;

    LazyCatalog catalog({dir.path()});
    EXPECT_EQ(countLogs(recorder, HIPDNN_SEV_ERROR, orphanText), 0u);

    ASSERT_NE(catalog.complete(engineIdOf("lazytest:orphan_owner")), nullptr);
    EXPECT_EQ(countLogs(recorder, HIPDNN_SEV_ERROR, orphanText), 1u)
        << recorder.getRecordedLogsAsString();

    static_cast<void>(catalog.complete(engineIdOf("lazytest:orphan_owner")));
    EXPECT_EQ(countLogs(recorder, HIPDNN_SEV_ERROR, orphanText), 1u);
}

/// A pack of a disabled engine is not an orphan: the UED stage keeps the disabled id (§ 3.1).
TEST(TestLazyDescriptorCatalog, APackOfADisabledEngineIsNotAnOrphan)
{
    const ScopedSymbols symbols;
    const auto recorder = SharedLogRecorder::withOverrideLevel(HIPDNN_SEV_ERROR);
    const ScopedDirectory dir(uniqueDirectory("orphan_disabled"));
    writeDocuments(dir.path(), makeSetDocuments('1', "lazytest:orphan_kept"));
    writeDocuments(dir.path(), makeSetDocuments('2', "lazytest:orphan_disabled"));
    const hipdnn_test_sdk::utilities::ScopedEnvironmentVariableSetter disable(
        "HIPDNN_DISABLE_ENGINES", "lazytest:orphan_disabled");

    LazyCatalog catalog({dir.path()});
    ASSERT_EQ(recordNames(catalog.records()), (std::vector<std::string>{"lazytest:orphan_kept"}));
    ASSERT_NE(catalog.complete(engineIdOf("lazytest:orphan_kept")), nullptr);

    EXPECT_EQ(countLogs(recorder, HIPDNN_SEV_ERROR, "names engine " + testUuid('2', ROLE_ENGINE)),
              0u)
        << recorder.getRecordedLogsAsString();
}

/// RFC 0028 § 3.2, § 7.1: a standalone UKD in the tree forces no parse of other engines' files.
/// Completing engine A never parses engine B's non-UED files (each has a valid prefix and a body
/// that is not JSON, so only a full parse would log it), and the lazy path emits no
/// unreferenced-kernel WARN; the eager load of the same tree parses B's files and emits it.
TEST(TestLazyDescriptorCatalog, AStandaloneKernelForcesNoParseOfAnotherEnginesFiles)
{
    const ScopedSymbols symbols;
    const auto recorder = SharedLogRecorder::withOverrideLevel(HIPDNN_SEV_INFO);
    const ScopedDirectory dir(uniqueDirectory("standalone_lazy"));
    auto first = makeSetDocuments('1', "lazytest:standalone_a");
    referenceLastKernel(first);
    auto stray = kernelDocument('1', ROLE_EXTRA_KERNEL, 64, "FLOAT");
    stray["name"] = "stray_kernel";
    first.push_back({".ukd.json", stray});
    writeDocuments(dir.path(), first);

    auto second = makeSetDocuments('2', "lazytest:standalone_b");
    referenceLastKernel(second);
    std::vector<std::string> otherFiles;
    otherFiles.reserve(second.size());
    for(const auto& document : second)
    {
        if(document.suffix == ".ued.json")
        {
            writeDocument(dir.path(), document);
            continue;
        }
        const std::string name
            = "other_" + std::to_string(otherFiles.size()) + std::string(document.suffix);
        std::string text;
        if(document.suffix == ".kdp.json")
        {
            text = garbageBodyPackText(document.body);
        }
        else if(document.suffix == ".ukd.json")
        {
            text = openMembersText({{"version", document.body.at("version")},
                                    {"id", document.body.at("id")},
                                    {"arch", nlohmann::json::array()}})
                   + R"(,"name": oops not JSON)";
        }
        else
        {
            text = garbageBodyText(document.body);
        }
        const auto path = writeRaw(dir.path(), name, text);
        otherFiles.push_back(path.filename().string());
    }
    const std::string unreferenced = "no pack references it";

    LazyCatalog catalog({dir.path()});
    const auto completed = catalog.complete(engineIdOf("lazytest:standalone_a"));

    ASSERT_NE(completed, nullptr) << recorder.getRecordedLogsAsString();
    EXPECT_EQ(catalog.completionState(engineIdOf("lazytest:standalone_b")),
              CompletionState::NOT_STARTED);
    for(const auto& name : otherFiles)
    {
        EXPECT_EQ(countLogsMentioning(recorder, name), 0u) << name << "\n"
                                                           << recorder.getRecordedLogsAsString();
    }
    EXPECT_EQ(countLogs(recorder, HIPDNN_SEV_WARN, unreferenced), 0u)
        << recorder.getRecordedLogsAsString();

    // Positive control: the eager load parses every one of B's files and reports the kernel.
    static_cast<void>(eagerSets({dir.path()}));
    for(const auto& name : otherFiles)
    {
        EXPECT_GE(countLogsMentioning(recorder, name), 1u) << name;
    }
    EXPECT_EQ(countLogs(recorder, HIPDNN_SEV_WARN, "kernel 'stray_kernel'"), 1u)
        << recorder.getRecordedLogsAsString();
}

// ---------------------------------------------------------------------------
// Tier 2: per-engine completion
// ---------------------------------------------------------------------------

/// RFC 0028 § 3.3: completing one engine reads only its own files; another engine's files whose
/// prefix is valid and whose body is garbage are never parsed.
TEST(TestLazyDescriptorCatalog, CompletingOneEngineNeverParsesAnotherEnginesFiles)
{
    const ScopedSymbols symbols;
    const auto recorder = SharedLogRecorder::withOverrideLevel(HIPDNN_SEV_INFO);
    const ScopedDirectory dir(uniqueDirectory("own_files"));
    writeDocuments(dir.path(), makeSetDocuments('1', "lazytest:own_files_a"));

    auto other = makeSetDocuments('2', "lazytest:own_files_b");
    const auto otherKmd = documentOfType(other, ".kmd.json");
    auto otherPack = documentOfType(other, ".kdp.json");
    otherPack["arch"] = {"gfx942"};
    removeDocumentOfType(other, ".kmd.json");
    removeDocumentOfType(other, ".kdp.json");
    writeDocuments(dir.path(), other);
    writeRaw(dir.path(), "other_engine_schema.kmd.json", garbageBodyText(otherKmd));
    writeRaw(dir.path(), "other_engine_pack.kdp.json", garbageBodyPackText(otherPack));

    LazyCatalog catalog({dir.path()});
    ASSERT_NE(catalog.complete(engineIdOf("lazytest:own_files_a")), nullptr);

    EXPECT_EQ(catalog.completionState(engineIdOf("lazytest:own_files_b")),
              CompletionState::NOT_STARTED);
    EXPECT_EQ(countLogsMentioning(recorder, "other_engine_schema.kmd.json"), 0u)
        << recorder.getRecordedLogsAsString();
    EXPECT_EQ(countLogsMentioning(recorder, "other_engine_pack.kdp.json"), 0u)
        << recorder.getRecordedLogsAsString();

    // Positive control: the eager load parses both and reports them.
    static_cast<void>(loadDescriptorCatalog(dir.path()));
    EXPECT_GE(countLogsMentioning(recorder, "other_engine_schema.kmd.json"), 1u);
    EXPECT_GE(countLogsMentioning(recorder, "other_engine_pack.kdp.json"), 1u);
}

/// Completion equals the eager load engine by engine: inline and referenced kernels, a packed
/// pack with arch and one without. The file count is every distinct file the set came from.
TEST(TestLazyDescriptorCatalog, CompletionEqualsTheEagerLoad)
{
    const ScopedSymbols symbols;
    const ScopedDirectory dir(uniqueDirectory("equal_eager"));
    auto first = makeSetDocuments('1', "lazytest:equal_a");
    referenceLastKernel(first);
    writeDocuments(dir.path(), first);
    auto second = makeSetDocuments('2', "lazytest:equal_b");
    documentOfType(second, ".kdp.json")["arch"] = {"gfx942", "gfx950"};
    writeDocuments(dir.path(), second);

    LazyCatalog catalog({dir.path()});

    expectCompletionMatchesEager(catalog, {dir.path()});
    const auto referenced = catalog.complete(engineIdOf("lazytest:equal_a"));
    ASSERT_NE(referenced, nullptr);
    EXPECT_EQ(referenced->kernels, 3u);
    EXPECT_EQ(referenced->files, 8u) << "UED, KMD, UHD, two UMDs, UDD, KDP and UKD";
    const auto inlined = catalog.complete(engineIdOf("lazytest:equal_b"));
    ASSERT_NE(inlined, nullptr);
    EXPECT_EQ(inlined->kernels, 3u);
    EXPECT_EQ(inlined->files, 7u) << "UED, KMD, UHD, two UMDs, UDD and KDP";
}

/// A poisoned UHD is absent to the resolver: the engine completes with that role disabled, as
/// eagerly, and neither file of the conflict counts among the engine's files.
TEST(TestLazyDescriptorCatalog, AConflictedDescriptorContributesNoFile)
{
    const ScopedSymbols symbols;
    const ScopedDirectory dir(uniqueDirectory("conflicted_files"));
    auto documents = makeSetDocuments('1', "lazytest:conflicted_files");
    writeDocuments(dir.path(), documents);
    auto differing = documentOfType(documents, ".uhd.json");
    differing["name"] = "another selector";
    writeRaw(dir.path(), "zz_differing.uhd.json", differing.dump(2));

    LazyCatalog catalog({dir.path()});

    expectCompletionMatchesEager(catalog, {dir.path()});
    const auto completed = catalog.complete(engineIdOf("lazytest:conflicted_files"));
    ASSERT_NE(completed, nullptr);
    EXPECT_EQ(completed->files, 6u) << "UED, KMD, two UMDs, UDD and KDP";
}

/// An identical copy of a descriptor in a later root collapses into the earlier one.
TEST(TestLazyDescriptorCatalog, AnIdenticalDuplicateAcrossRootsCollapses)
{
    const ScopedSymbols symbols;
    const ScopedDirectory first(uniqueDirectory("collapse_first"));
    const ScopedDirectory second(uniqueDirectory("collapse_second"));
    auto documents = makeSetDocuments('1', "lazytest:collapse");
    writeDocuments(first.path(), documents);
    writeDocument(second.path(), {".kmd.json", documentOfType(documents, ".kmd.json")});
    writeDocument(second.path(), {".kdp.json", documentOfType(documents, ".kdp.json")});

    LazyCatalog catalog({first.path(), second.path()});

    expectCompletionMatchesEager(catalog, {first.path(), second.path()});
}

/// Two differing files defining one KMD in one root poison it: the engine declines, as the
/// eager load drops it.
TEST(TestLazyDescriptorCatalog, ADifferingDuplicateInOneRootPoisonsBoth)
{
    const ScopedSymbols symbols;
    const ScopedDirectory dir(uniqueDirectory("poison"));
    auto documents = makeSetDocuments('1', "lazytest:poison");
    writeDocuments(dir.path(), documents);
    auto differing = documentOfType(documents, ".kmd.json");
    differing["name"] = "another schema";
    writeRaw(dir.path(), "zz_differing.kmd.json", differing.dump(2));

    LazyCatalog catalog({dir.path()});

    expectCompletionMatchesEager(catalog, {dir.path()});
    EXPECT_EQ(catalog.completionState(engineIdOf("lazytest:poison")), CompletionState::DECLINED);
}

/// A differing definition in a later root is refused; the earlier root's stands.
TEST(TestLazyDescriptorCatalog, ALaterRootsDifferingDuplicateIsRefused)
{
    const ScopedSymbols symbols;
    const ScopedDirectory first(uniqueDirectory("refuse_first"));
    const ScopedDirectory second(uniqueDirectory("refuse_second"));
    auto documents = makeSetDocuments('1', "lazytest:refuse");
    writeDocuments(first.path(), documents);
    auto differing = documentOfType(documents, ".kmd.json");
    differing["name"] = "a later root's schema";
    writeRaw(second.path(), "differing.kmd.json", differing.dump(2));

    LazyCatalog catalog({first.path(), second.path()});

    expectCompletionMatchesEager(catalog, {first.path(), second.path()});
    const auto completed = catalog.complete(engineIdOf("lazytest:refuse"));
    ASSERT_NE(completed, nullptr);
    EXPECT_EQ(completed->set.schema.name, "variant fields");
}

/// A file whose prefix is valid but whose body fails to parse falls through to the next root.
TEST(TestLazyDescriptorCatalog, AFileThatFailsToParseFallsThroughToTheNextRoot)
{
    const ScopedSymbols symbols;
    const ScopedDirectory first(uniqueDirectory("fallthrough_first"));
    const ScopedDirectory second(uniqueDirectory("fallthrough_second"));
    auto documents = makeSetDocuments('1', "lazytest:fallthrough_root");
    const auto schema = documentOfType(documents, ".kmd.json");
    removeDocumentOfType(documents, ".kmd.json");
    writeDocuments(first.path(), documents);
    writeRaw(first.path(), "broken.kmd.json", garbageBodyText(schema));
    writeDocument(second.path(), {".kmd.json", schema});

    LazyCatalog catalog({first.path(), second.path()});

    expectCompletionMatchesEager(catalog, {first.path(), second.path()});
    const auto completed = catalog.complete(engineIdOf("lazytest:fallthrough_root"));
    ASSERT_NE(completed, nullptr);
    EXPECT_EQ(completed->set.schema, eagerSets({first.path(), second.path()}).front().schema);
}

/// Within one root, a candidate whose body fails at completion falls through to the next
/// retained candidate, as the eager walk skips a file that fails to parse.
TEST(TestLazyDescriptorCatalog, ACandidateWhoseBodyFailsFallsThroughWithinItsRoot)
{
    const ScopedSymbols symbols;
    const ScopedDirectory dir(uniqueDirectory("fallthrough_within"));
    auto documents = makeSetDocuments('1', "lazytest:fallthrough_within");
    const auto schema = documentOfType(documents, ".kmd.json");
    removeDocumentOfType(documents, ".kmd.json");
    writeDocuments(dir.path(), documents);
    auto invalid = schema;
    invalid["fields"] = "not an array";
    writeRaw(dir.path(), "a_invalid.kmd.json", invalid.dump(2));
    writeRaw(dir.path(), "b_valid.kmd.json", schema.dump(2));

    LazyCatalog catalog({dir.path()});

    expectCompletionMatchesEager(catalog, {dir.path()});
    EXPECT_EQ(catalog.completionState(engineIdOf("lazytest:fallthrough_within")),
              CompletionState::COMPLETED);
}

namespace
{

/// @p schema with its `id` repeated after every other key, naming @p laterId.
std::string repeatedIdText(const nlohmann::json& schema, const std::string& laterId)
{
    return repeatedKeyText({{"version", schema.at("version")},
                            {"id", schema.at("id")},
                            {"name", schema.at("name")},
                            {"fields", schema.at("fields")}},
                           "id",
                           laterId);
}

/// @p pack in the packer's layout, with @p key repeated after its kernels as @p later.
std::string packWithRepeatedKeyText(const nlohmann::json& pack,
                                    const std::string& key,
                                    const nlohmann::json& later)
{
    return repeatedKeyText(packerLayout(pack), key, later);
}

} // namespace

/// A repeated `id`: a KMD whose `id` repeats after the prefix cut-off is indexed under its first
/// `id`, but its full parse refuses the repeated key. Completion fails the candidate with the
/// eager parse-failure ERROR, so with no other candidate the engine declines, as the eager load
/// (which refuses the file) drops it.
TEST(TestLazyDescriptorCatalog, ARepeatedIdAfterThePrefixFailsItsCandidate)
{
    const ScopedSymbols symbols;
    const auto recorder = SharedLogRecorder::withOverrideLevel(HIPDNN_SEV_ERROR);
    const ScopedDirectory dir(uniqueDirectory("repeated_id_decline"));
    auto documents = makeSetDocuments('1', "lazytest:repeated_id_decline");
    const auto schema = documentOfType(documents, ".kmd.json");
    removeDocumentOfType(documents, ".kmd.json");
    writeDocuments(dir.path(), documents);
    writeRaw(
        dir.path(), "repeated_id.kmd.json", repeatedIdText(schema, testUuid('9', ROLE_SCHEMA)));

    LazyCatalog catalog({dir.path()});
    const auto completed = catalog.complete(engineIdOf("lazytest:repeated_id_decline"));

    EXPECT_EQ(completed, nullptr) << recorder.getRecordedLogsAsString();
    EXPECT_EQ(catalog.completionState(engineIdOf("lazytest:repeated_id_decline")),
              CompletionState::DECLINED);
    EXPECT_EQ(countDuplicateKeyFailures(recorder, "repeated_id.kmd.json", "id"), 1u)
        << recorder.getRecordedLogsAsString();
    expectCompletionMatchesEager(catalog, {dir.path()});
}

/// A repeated `id` within one root: the repeated-id file fails its candidate and resolution falls
/// through to the next retained candidate of the same key, as the eager load refuses the file and
/// keeps the valid one.
TEST(TestLazyDescriptorCatalog, ARepeatedIdAfterThePrefixFallsThroughWithinItsRoot)
{
    const ScopedSymbols symbols;
    const auto recorder = SharedLogRecorder::withOverrideLevel(HIPDNN_SEV_ERROR);
    const ScopedDirectory dir(uniqueDirectory("repeated_id_within"));
    auto documents = makeSetDocuments('1', "lazytest:repeated_id_within");
    const auto schema = documentOfType(documents, ".kmd.json");
    removeDocumentOfType(documents, ".kmd.json");
    writeDocuments(dir.path(), documents);
    writeRaw(
        dir.path(), "a_repeated_id.kmd.json", repeatedIdText(schema, testUuid('9', ROLE_SCHEMA)));
    writeRaw(dir.path(), "b_valid.kmd.json", schema.dump(2));

    LazyCatalog catalog({dir.path()});
    const auto completed = catalog.complete(engineIdOf("lazytest:repeated_id_within"));

    ASSERT_NE(completed, nullptr) << recorder.getRecordedLogsAsString();
    EXPECT_EQ(catalog.completionState(engineIdOf("lazytest:repeated_id_within")),
              CompletionState::COMPLETED);
    EXPECT_EQ(countDuplicateKeyFailures(recorder, "a_repeated_id.kmd.json", "id"), 1u)
        << recorder.getRecordedLogsAsString();
    expectCompletionMatchesEager(catalog, {dir.path()});
}

/// A repeated `id` across roots: the repeated-id file in the first root fails its candidate and
/// the second root's definition stands, as in the eager load, which refuses the file.
TEST(TestLazyDescriptorCatalog, ARepeatedIdAfterThePrefixFallsThroughToTheNextRoot)
{
    const ScopedSymbols symbols;
    const auto recorder = SharedLogRecorder::withOverrideLevel(HIPDNN_SEV_ERROR);
    const ScopedDirectory first(uniqueDirectory("repeated_id_first"));
    const ScopedDirectory second(uniqueDirectory("repeated_id_second"));
    auto documents = makeSetDocuments('1', "lazytest:repeated_id_roots");
    const auto schema = documentOfType(documents, ".kmd.json");
    removeDocumentOfType(documents, ".kmd.json");
    writeDocuments(first.path(), documents);
    writeRaw(
        first.path(), "repeated_id.kmd.json", repeatedIdText(schema, testUuid('9', ROLE_SCHEMA)));
    writeDocument(second.path(), {".kmd.json", schema});

    LazyCatalog catalog({first.path(), second.path()});
    const auto completed = catalog.complete(engineIdOf("lazytest:repeated_id_roots"));

    ASSERT_NE(completed, nullptr) << recorder.getRecordedLogsAsString();
    EXPECT_EQ(catalog.completionState(engineIdOf("lazytest:repeated_id_roots")),
              CompletionState::COMPLETED);
    EXPECT_EQ(countDuplicateKeyFailures(recorder, "repeated_id.kmd.json", "id"), 1u)
        << recorder.getRecordedLogsAsString();
    expectCompletionMatchesEager(catalog, {first.path(), second.path()});
}

/// A repeated `version`: a KMD whose `version` repeats after the prefix with another value fails
/// its candidate with the parse-failure ERROR, and resolution falls through to the next
/// candidate of its key.
TEST(TestLazyDescriptorCatalog, ARepeatedVersionAfterThePrefixFallsThroughWithinItsRoot)
{
    const ScopedSymbols symbols;
    const auto recorder = SharedLogRecorder::withOverrideLevel(HIPDNN_SEV_ERROR);
    const ScopedDirectory dir(uniqueDirectory("repeated_version"));
    auto documents = makeSetDocuments('1', "lazytest:repeated_version");
    const auto schema = documentOfType(documents, ".kmd.json");
    removeDocumentOfType(documents, ".kmd.json");
    writeDocuments(dir.path(), documents);
    writeRaw(dir.path(),
             "a_repeated_version.kmd.json",
             repeatedKeyText({{"version", schema.at("version")},
                              {"id", schema.at("id")},
                              {"name", "a repeated version"},
                              {"fields", schema.at("fields")}},
                             "version",
                             "2.0"));
    writeRaw(dir.path(), "b_valid.kmd.json", schema.dump(2));

    LazyCatalog catalog({dir.path()});
    const auto completed = catalog.complete(engineIdOf("lazytest:repeated_version"));

    ASSERT_NE(completed, nullptr) << recorder.getRecordedLogsAsString();
    EXPECT_EQ(completed->set.schema.name, "variant fields");
    EXPECT_EQ(countDuplicateKeyFailures(recorder, "a_repeated_version.kmd.json", "version"), 1u)
        << recorder.getRecordedLogsAsString();
    expectCompletionMatchesEager(catalog, {dir.path()});
}

/// A repeated `engine`: a KDP whose `engine` repeats after its kernels naming another engine fails
/// its candidate with the parse-failure ERROR, and the next candidate of its key stands, so the
/// two files never collide.
TEST(TestLazyDescriptorCatalog, ARepeatedEngineAfterThePrefixFallsThroughWithinItsRoot)
{
    const ScopedSymbols symbols;
    const auto recorder = SharedLogRecorder::withOverrideLevel(HIPDNN_SEV_ERROR);
    const ScopedDirectory dir(uniqueDirectory("repeated_engine"));
    auto documents = makeSetDocuments('1', "lazytest:repeated_engine");
    auto pack = documentOfType(documents, ".kdp.json");
    pack["arch"] = {"gfx942"};
    removeDocumentOfType(documents, ".kdp.json");
    writeDocuments(dir.path(), documents);
    writeRaw(dir.path(),
             "a_repeated_engine.kdp.json",
             packWithRepeatedKeyText(pack, "engine", testUuid('9', ROLE_ENGINE)));
    writeRaw(dir.path(), "b_valid.kdp.json", packedText(pack));

    LazyCatalog catalog({dir.path()});
    const auto completed = catalog.complete(engineIdOf("lazytest:repeated_engine"));

    ASSERT_NE(completed, nullptr) << recorder.getRecordedLogsAsString();
    ASSERT_EQ(completed->set.packs.size(), 1u);
    EXPECT_EQ(completed->kernels, 3u);
    EXPECT_EQ(countRepeatedKeyFailures(recorder, "a_repeated_engine.kdp.json", "engine"), 1u)
        << recorder.getRecordedLogsAsString();
    EXPECT_EQ(countLogs(recorder, HIPDNN_SEV_ERROR, "both define"), 0u)
        << recorder.getRecordedLogsAsString();
}

/// A repeated `arch`: a KDP whose `arch` repeats after its kernels with another value fails its
/// candidate with the parse-failure ERROR, and the next candidate of its key stands.
TEST(TestLazyDescriptorCatalog, ARepeatedArchAfterThePrefixFallsThroughWithinItsRoot)
{
    const ScopedSymbols symbols;
    const auto recorder = SharedLogRecorder::withOverrideLevel(HIPDNN_SEV_ERROR);
    const ScopedDirectory dir(uniqueDirectory("repeated_arch"));
    auto documents = makeSetDocuments('1', "lazytest:repeated_arch");
    auto pack = documentOfType(documents, ".kdp.json");
    pack["arch"] = {"gfx942"};
    removeDocumentOfType(documents, ".kdp.json");
    writeDocuments(dir.path(), documents);
    writeRaw(dir.path(),
             "a_repeated_arch.kdp.json",
             packWithRepeatedKeyText(pack, "arch", nlohmann::json::array({"gfx950"})));
    writeRaw(dir.path(), "b_valid.kdp.json", packedText(pack));

    LazyCatalog catalog({dir.path()});
    const auto completed = catalog.complete(engineIdOf("lazytest:repeated_arch"));

    ASSERT_NE(completed, nullptr) << recorder.getRecordedLogsAsString();
    ASSERT_EQ(completed->set.packs.size(), 1u);
    EXPECT_EQ(completed->set.packs.front().arch, (std::vector<std::string>{"gfx942"}));
    EXPECT_EQ(countRepeatedKeyFailures(recorder, "a_repeated_arch.kdp.json", "arch"), 1u)
        << recorder.getRecordedLogsAsString();
}

/// A KDP with two `kernelDescriptors` arrays resolves at completion as the eager load resolves
/// it (the last array, as a DOM keeps).
TEST(TestLazyDescriptorCatalog, ARepeatedKernelArrayResolvesAtCompletionAsTheEagerLoad)
{
    const ScopedSymbols symbols;
    const ScopedDirectory dir(uniqueDirectory("repeated_array"));
    auto documents = makeSetDocuments('1', "lazytest:repeated_array");
    auto pack = documentOfType(documents, ".kdp.json");
    pack["arch"] = {"gfx942"};
    removeDocumentOfType(documents, ".kdp.json");
    writeDocuments(dir.path(), documents);
    auto members = headerMembers(pack);
    members.emplace_back("kernelDescriptors",
                         nlohmann::json::array({kernelDocument('1', 'c', 128, "FLOAT")}));
    members.emplace_back("kernelDescriptors", pack.at("kernelDescriptors"));
    writeRaw(dir.path(), "repeated.kdp.json", membersText(members));

    LazyCatalog catalog({dir.path()});

    expectCompletionMatchesEager(catalog, {dir.path()});
}

/// RFC 0028 § 4.2: a corrupt pack among valid ones costs that pack only.
TEST(TestLazyDescriptorCatalog, ACorruptPackAmongValidOnesCostsOnlyThatPack)
{
    const ScopedSymbols symbols;
    const ScopedDirectory dir(uniqueDirectory("corrupt_pack"));
    auto documents = makeSetDocuments('1', "lazytest:corrupt_pack");
    writeDocuments(dir.path(), documents);
    auto broken = documentOfType(documents, ".kdp.json");
    broken["id"] = testUuid('1', ROLE_SECOND_PACK);
    broken["arch"] = {"gfx942"};
    writeRaw(dir.path(), "broken.kdp.json", garbageBodyPackText(broken));

    LazyCatalog catalog({dir.path()});

    expectCompletionMatchesEager(catalog, {dir.path()});
    const auto completed = catalog.complete(engineIdOf("lazytest:corrupt_pack"));
    ASSERT_NE(completed, nullptr);
    EXPECT_EQ(completed->set.packs.size(), 1u);
}

/// RFC 0028 § 3.3, § 4.2: a completion failure declines the engine for the catalog's lifetime
/// with one ERROR naming the cause; other engines are unaffected.
TEST(TestLazyDescriptorCatalog, AnEngineWhoseKmdIsMissingDeclinesOnceWithOneError)
{
    const ScopedSymbols symbols;
    const auto recorder = SharedLogRecorder::withOverrideLevel(HIPDNN_SEV_ERROR);
    const ScopedDirectory dir(uniqueDirectory("decline_kmd"));
    writeDocuments(dir.path(), makeSetDocuments('1', "lazytest:decline_healthy"));
    auto missing = makeSetDocuments('2', "lazytest:decline_missing_kmd");
    removeDocumentOfType(missing, ".kmd.json");
    writeDocuments(dir.path(), missing);

    LazyCatalog catalog({dir.path()});
    ASSERT_EQ(catalog.records().size(), 2u);
    const auto declining = engineIdOf("lazytest:decline_missing_kmd");

    EXPECT_EQ(catalog.complete(declining), nullptr);
    EXPECT_EQ(catalog.complete(declining), nullptr);
    EXPECT_EQ(catalog.completionState(declining), CompletionState::DECLINED);
    EXPECT_EQ(countLogs(recorder, HIPDNN_SEV_ERROR, declineText("lazytest:decline_missing_kmd")),
              1u)
        << recorder.getRecordedLogsAsString();
    EXPECT_EQ(
        countLogs(recorder, HIPDNN_SEV_ERROR, "metadata schema " + testUuid('2', ROLE_SCHEMA)), 2u)
        << "the resolver's diagnostic and the decline line both name the missing KMD\n"
        << recorder.getRecordedLogsAsString();

    const auto healthy = engineIdOf("lazytest:decline_healthy");
    EXPECT_NE(catalog.complete(healthy), nullptr);
    EXPECT_EQ(catalog.completionState(healthy), CompletionState::COMPLETED);
    EXPECT_EQ(countLogs(recorder, HIPDNN_SEV_ERROR, declineText("lazytest:decline_healthy")), 0u);
}

/// An engine none of whose packs loads declines, naming that cause.
TEST(TestLazyDescriptorCatalog, AnEngineWithNoLoadablePackDeclines)
{
    const ScopedSymbols symbols;
    const auto recorder = SharedLogRecorder::withOverrideLevel(HIPDNN_SEV_ERROR);
    const ScopedDirectory dir(uniqueDirectory("decline_packs"));
    auto documents = makeSetDocuments('1', "lazytest:decline_no_pack");
    auto pack = documentOfType(documents, ".kdp.json");
    pack["arch"] = {"gfx942"};
    removeDocumentOfType(documents, ".kdp.json");
    writeDocuments(dir.path(), documents);
    writeRaw(dir.path(), "broken.kdp.json", garbageBodyPackText(pack));

    LazyCatalog catalog({dir.path()});

    expectCompletionMatchesEager(catalog, {dir.path()});
    EXPECT_EQ(catalog.completionState(engineIdOf("lazytest:decline_no_pack")),
              CompletionState::DECLINED);
    EXPECT_EQ(countLogs(recorder, HIPDNN_SEV_ERROR, declineText("lazytest:decline_no_pack")), 1u);
    EXPECT_TRUE(recorder.hasLogContaining(HIPDNN_SEV_ERROR, "no loadable kernel pack"));
}

/// An engine whose every pack is dropped for a pack-level reason declines, and its decline line
/// names that reason as well as the missing pack.
TEST(TestLazyDescriptorCatalog, AnEngineWhosePacksAreAllDroppedDeclinesNamingThePackReason)
{
    const ScopedSymbols symbols;
    const auto recorder = SharedLogRecorder::withOverrideLevel(HIPDNN_SEV_ERROR);
    const ScopedDirectory dir(uniqueDirectory("decline_pack_reason"));
    auto documents = makeSetDocuments('1', "lazytest:decline_pack_reason");
    removeDocumentOfType(documents, ".udd.json");
    writeDocuments(dir.path(), documents);
    const std::string packReason = "names dispatch descriptor " + testUuid('1', ROLE_DISPATCH)
                                   + ", which no descriptor defines";

    LazyCatalog catalog({dir.path()});

    expectCompletionMatchesEager(catalog, {dir.path()});
    EXPECT_EQ(catalog.completionState(engineIdOf("lazytest:decline_pack_reason")),
              CompletionState::DECLINED);
    const auto logs = recorder.getRecordedLogs();
    const auto declines = std::count_if(logs.begin(), logs.end(), [&](const auto& log) {
        return log.severity == HIPDNN_SEV_ERROR
               && log.message.find(declineText("lazytest:decline_pack_reason")) != std::string::npos
               && log.message.find("has no loadable kernel pack") != std::string::npos
               && log.message.find(packReason) != std::string::npos;
    });
    EXPECT_EQ(declines, 1) << recorder.getRecordedLogsAsString();
}

/// A dispatch symbol nobody registered is a completion failure (RFC 0028 § 4.2).
TEST(TestLazyDescriptorCatalog, AnUnregisteredDispatchSymbolDeclines)
{
    const ScopedSymbols symbols;
    const auto recorder = SharedLogRecorder::withOverrideLevel(HIPDNN_SEV_ERROR);
    const ScopedDirectory dir(uniqueDirectory("decline_dispatch"));
    auto documents = makeSetDocuments('1', "lazytest:decline_dispatch");
    documentOfType(documents, ".udd.json")["dispatch_symbol"] = "lazycatalog.unregistered_dispatch";
    writeDocuments(dir.path(), documents);

    LazyCatalog catalog({dir.path()});
    ASSERT_EQ(catalog.records().size(), 1u);

    EXPECT_EQ(catalog.complete(engineIdOf("lazytest:decline_dispatch")), nullptr);
    EXPECT_EQ(countLogs(recorder, HIPDNN_SEV_ERROR, declineText("lazytest:decline_dispatch")), 1u);
    EXPECT_EQ(countLogs(recorder, HIPDNN_SEV_ERROR, "lazycatalog.unregistered_dispatch"), 2u)
        << "the validation diagnostic and the decline line both name the symbol\n"
        << recorder.getRecordedLogsAsString();
    expectCompletionMatchesEager(catalog, {dir.path()});
}

/// completionState is side-effect free, reports each stage, and a fresh catalog starts over,
/// retrying a decline (the reload case of RFC 0028 § 4.4).
TEST(TestLazyDescriptorCatalog, CompletionStateReportsEachStageAndAFreshCatalogStartsOver)
{
    const ScopedSymbols symbols;
    const auto recorder = SharedLogRecorder::withOverrideLevel(HIPDNN_SEV_ERROR);
    const ScopedDirectory dir(uniqueDirectory("states"));
    writeDocuments(dir.path(), makeSetDocuments('1', "lazytest:state_ok"));
    auto missing = makeSetDocuments('2', "lazytest:state_declines");
    removeDocumentOfType(missing, ".kmd.json");
    writeDocuments(dir.path(), missing);
    const auto ok = engineIdOf("lazytest:state_ok");
    const auto declines = engineIdOf("lazytest:state_declines");

    {
        LazyCatalog catalog({dir.path()});
        ASSERT_EQ(catalog.records().size(), 2u);
        for(const auto& record : catalog.records())
        {
            EXPECT_EQ(catalog.completionState(record.engineId), CompletionState::NOT_STARTED);
        }
        EXPECT_FALSE(catalog.indexBuilt());

        EXPECT_NE(catalog.complete(ok), nullptr);
        EXPECT_EQ(catalog.complete(declines), nullptr);
        EXPECT_EQ(catalog.completionState(ok), CompletionState::COMPLETED);
        EXPECT_EQ(catalog.completionState(declines), CompletionState::DECLINED);
    }

    LazyCatalog fresh({dir.path()});
    ASSERT_EQ(fresh.records().size(), 2u);
    EXPECT_EQ(fresh.completionState(ok), CompletionState::NOT_STARTED);
    EXPECT_EQ(fresh.completionState(declines), CompletionState::NOT_STARTED);
    EXPECT_FALSE(fresh.indexBuilt());
    EXPECT_EQ(fresh.complete(declines), nullptr);
    EXPECT_EQ(countLogs(recorder, HIPDNN_SEV_ERROR, declineText("lazytest:state_declines")), 2u);
}

/// An id no record carries completes nothing and records nothing.
TEST(TestLazyDescriptorCatalog, AnUnknownEngineIdCompletesNothing)
{
    const ScopedSymbols symbols;
    const ScopedDirectory dir(uniqueDirectory("unknown_id"));
    writeDocuments(dir.path(), makeSetDocuments('1', "lazytest:unknown_id"));

    LazyCatalog catalog({dir.path()});
    ASSERT_EQ(catalog.records().size(), 1u);
    const auto unknown = engineIdOf("lazytest:no_such_engine");

    EXPECT_EQ(catalog.complete(unknown), nullptr);
    EXPECT_EQ(catalog.completionState(unknown), CompletionState::NOT_STARTED);
    EXPECT_NE(catalog.complete(engineIdOf("lazytest:unknown_id")), nullptr);
}

/// A descriptor two engines share is parsed once.
TEST(TestLazyDescriptorCatalog, ASharedFileIsParsedOnceAcrossEngines)
{
    const ScopedSymbols symbols;
    const auto recorder = SharedLogRecorder::withOverrideLevel(HIPDNN_SEV_INFO);
    const ScopedDirectory dir(uniqueDirectory("shared_files"));
    auto first = makeSetDocuments('1', "lazytest:shared_a");
    writeDocuments(dir.path(), first);
    auto second = makeSetDocuments('2', "lazytest:shared_b");
    auto& ued = documentOfType(second, ".ued.json");
    ued["metadata"] = testUuid('1', ROLE_SCHEMA);
    ued["sort_kernel_catalog"] = {{"default", testUuid('1', ROLE_HEURISTIC)}};
    auto& pack = documentOfType(second, ".kdp.json");
    pack["matchers"] = {testUuid('1', ROLE_GRAPH_MATCHER), testUuid('1', ROLE_KERNEL_MATCHER)};
    pack["dispatch"] = testUuid('1', ROLE_DISPATCH);
    writeDocument(dir.path(), {".ued.json", ued});
    writeDocument(dir.path(), {".kdp.json", pack});
    const auto sharedSchema = fileName({".kmd.json", documentOfType(first, ".kmd.json")});
    const auto sharedDispatch = fileName({".udd.json", documentOfType(first, ".udd.json")});

    LazyCatalog catalog({dir.path()});
    ASSERT_NE(catalog.complete(engineIdOf("lazytest:shared_a")), nullptr);
    ASSERT_NE(catalog.complete(engineIdOf("lazytest:shared_b")), nullptr);

    EXPECT_EQ(countLogs(recorder, HIPDNN_SEV_INFO, sharedSchema), 1u)
        << recorder.getRecordedLogsAsString();
    EXPECT_EQ(countLogs(recorder, HIPDNN_SEV_INFO, sharedDispatch), 1u)
        << recorder.getRecordedLogsAsString();

    expectCompletionMatchesEager(catalog, {dir.path()});
}

/// Racing threads complete one engine once and share its result.
TEST(TestLazyDescriptorCatalog, RacingFirstCompletionsOfOneEngineCompleteItOnce)
{
    const ScopedSymbols symbols;
    const auto recorder = SharedLogRecorder::withOverrideLevel(HIPDNN_SEV_INFO);
    const ScopedDirectory dir(uniqueDirectory("race_one"));
    auto documents = makeSetDocuments('1', "lazytest:race_one");
    writeDocuments(dir.path(), documents);
    const auto schemaFile = fileName({".kmd.json", documentOfType(documents, ".kmd.json")});

    LazyCatalog catalog({dir.path()});
    constexpr size_t THREADS = 8;
    std::vector<std::shared_ptr<const CompletedEngine<LazyHandle>>> results(THREADS);
    std::atomic<bool> go{false};
    std::vector<std::thread> threads;
    threads.reserve(THREADS);
    for(size_t i = 0; i < THREADS; ++i)
    {
        threads.emplace_back([&, i] {
            while(!go.load())
            {
                std::this_thread::yield();
            }
            results[i] = catalog.complete(engineIdOf("lazytest:race_one"));
        });
    }
    go = true;
    for(auto& thread : threads)
    {
        thread.join();
    }

    ASSERT_NE(results.front(), nullptr);
    for(const auto& result : results)
    {
        EXPECT_EQ(result, results.front());
    }
    EXPECT_EQ(countLogs(recorder, HIPDNN_SEV_INFO, schemaFile), 1u)
        << recorder.getRecordedLogsAsString();
}

/// Racing first completions of different engines build the index once.
TEST(TestLazyDescriptorCatalog, RacingFirstCompletionsOfDifferentEnginesBuildTheIndexOnce)
{
    const ScopedSymbols symbols;
    const auto recorder = SharedLogRecorder::withOverrideLevel(HIPDNN_SEV_ERROR);
    const ScopedDirectory dir(uniqueDirectory("race_index"));
    const std::vector<std::string> names
        = {"lazytest:race_a", "lazytest:race_b", "lazytest:race_c", "lazytest:race_d"};
    for(size_t i = 0; i < names.size(); ++i)
    {
        writeDocuments(dir.path(), makeSetDocuments(static_cast<char>('1' + i), names[i]));
    }
    auto orphan = makeSetDocuments('8', "lazytest:race_orphan_source");
    auto orphanPack = documentOfType(orphan, ".kdp.json");
    const auto orphanEngine = testUuid('9', ROLE_ENGINE);
    orphanPack["engine"] = orphanEngine;
    writeDocument(dir.path(), {".kdp.json", orphanPack});

    LazyCatalog catalog({dir.path()});
    constexpr size_t THREADS = 8;
    std::atomic<bool> go{false};
    std::vector<std::thread> threads;
    threads.reserve(THREADS);
    for(size_t i = 0; i < THREADS; ++i)
    {
        threads.emplace_back([&, i] {
            while(!go.load())
            {
                std::this_thread::yield();
            }
            static_cast<void>(catalog.complete(engineIdOf(names[i % names.size()])));
        });
    }
    go = true;
    for(auto& thread : threads)
    {
        thread.join();
    }

    EXPECT_TRUE(catalog.indexBuilt());
    for(const auto& name : names)
    {
        EXPECT_EQ(catalog.completionState(engineIdOf(name)), CompletionState::COMPLETED) << name;
    }
    EXPECT_EQ(countLogs(recorder, HIPDNN_SEV_ERROR, "names engine " + orphanEngine), 1u)
        << recorder.getRecordedLogsAsString();
}

/// A pack with `arch` after its kernels completes under the key its full parse gives it, as the
/// eager load keys it.
TEST(TestLazyDescriptorCatalog, APackWithArchAfterTheKernelsCompletesUnderTheKeyOfTheFullParse)
{
    const ScopedSymbols symbols;
    const ScopedDirectory dir(uniqueDirectory("arch_after"));
    auto documents = makeSetDocuments('1', "lazytest:arch_after");
    const auto pack = documentOfType(documents, ".kdp.json");
    removeDocumentOfType(documents, ".kdp.json");
    writeDocuments(dir.path(), documents);
    writeRaw(dir.path(),
             "authored.kdp.json",
             archAfterKernelsText(pack, nlohmann::json::array({"gfx950", "gfx942"})));

    LazyCatalog catalog({dir.path()});

    expectCompletionMatchesEager(catalog, {dir.path()});
    const auto completed = catalog.complete(engineIdOf("lazytest:arch_after"));
    ASSERT_NE(completed, nullptr);
    ASSERT_EQ(completed->set.packs.size(), 1u);
    EXPECT_EQ(completed->set.packs.front().arch, (std::vector<std::string>{"gfx950", "gfx942"}));
}

/// A pack placed by its full parse joins the key of a pack whose prefix holds `arch`, in walk
/// order, so two differing definitions in one root poison the key, as eagerly.
TEST(TestLazyDescriptorCatalog, AnArchDeferredPackPoisonsAKeyedPackOfItsKeyInOneRoot)
{
    const ScopedSymbols symbols;
    const ScopedDirectory dir(uniqueDirectory("deferred_poison"));
    auto documents = makeSetDocuments('1', "lazytest:deferred_poison");
    auto pack = documentOfType(documents, ".kdp.json");
    removeDocumentOfType(documents, ".kdp.json");
    writeDocuments(dir.path(), documents);
    writeRaw(dir.path(),
             "a_deferred.kdp.json",
             archAfterKernelsText(pack, nlohmann::json::array({"gfx942"})));
    pack["arch"] = {"gfx942"};
    pack["name"] = "another pack";
    writeRaw(dir.path(), "b_keyed.kdp.json", packedText(pack));

    LazyCatalog catalog({dir.path()});

    expectCompletionMatchesEager(catalog, {dir.path()});
    EXPECT_EQ(catalog.completionState(engineIdOf("lazytest:deferred_poison")),
              CompletionState::DECLINED);
}

/// Across roots: an arch-deferred pack in a later root that redefines a keyed pack is refused with
/// the eager refusal line, and the earlier root's pack stands, as eagerly.
TEST(TestLazyDescriptorCatalog, ALaterRootsArchDeferredRedefinitionIsRefused)
{
    const ScopedSymbols symbols;
    const auto recorder = SharedLogRecorder::withOverrideLevel(HIPDNN_SEV_ERROR);
    const ScopedDirectory first(uniqueDirectory("deferred_refuse_first"));
    const ScopedDirectory second(uniqueDirectory("deferred_refuse_second"));
    auto documents = makeSetDocuments('1', "lazytest:deferred_refuse");
    auto& pack = documentOfType(documents, ".kdp.json");
    pack["arch"] = {"gfx942"};
    writeDocuments(first.path(), documents);
    auto later = pack;
    later["name"] = "a later root's pack";
    writeRaw(second.path(), "later.kdp.json", archAfterKernelsText(later, later.at("arch")));

    LazyCatalog catalog({first.path(), second.path()});
    const auto completed = catalog.complete(engineIdOf("lazytest:deferred_refuse"));

    ASSERT_NE(completed, nullptr);
    ASSERT_EQ(completed->set.packs.size(), 1u);
    EXPECT_EQ(completed->set.packs.front().name, "pack");
    EXPECT_EQ(
        countLogs(recorder, HIPDNN_SEV_ERROR, "under an earlier root; ignoring the redefinition"),
        1u)
        << recorder.getRecordedLogsAsString();
    EXPECT_EQ(countLogs(recorder, HIPDNN_SEV_ERROR, "later.kdp.json"), 1u)
        << recorder.getRecordedLogsAsString();
    expectCompletionMatchesEager(catalog, {first.path(), second.path()});
}

/// A repeated key on an arch-deferred pack: a pack with no `arch` in its prefix that repeats
/// `engine` after its kernels fails its full parse at placement with the parse-failure ERROR,
/// and the next candidate of its id stands, so the two files never collide.
TEST(TestLazyDescriptorCatalog, ARepeatedEngineAfterAnArchDeferredPrefixFallsThrough)
{
    const ScopedSymbols symbols;
    const auto recorder = SharedLogRecorder::withOverrideLevel(HIPDNN_SEV_ERROR);
    const ScopedDirectory dir(uniqueDirectory("deferred_repeated_engine"));
    auto documents = makeSetDocuments('1', "lazytest:deferred_repeated_engine");
    const auto pack = documentOfType(documents, ".kdp.json");
    removeDocumentOfType(documents, ".kdp.json");
    writeDocuments(dir.path(), documents);
    writeRaw(dir.path(),
             "a_deferred_repeated_engine.kdp.json",
             packWithRepeatedKeyText(pack, "engine", testUuid('9', ROLE_ENGINE)));
    writeRaw(dir.path(), "b_deferred_valid.kdp.json", packedText(pack));

    LazyCatalog catalog({dir.path()});
    const auto completed = catalog.complete(engineIdOf("lazytest:deferred_repeated_engine"));

    ASSERT_NE(completed, nullptr) << recorder.getRecordedLogsAsString();
    EXPECT_EQ(catalog.completionState(engineIdOf("lazytest:deferred_repeated_engine")),
              CompletionState::COMPLETED);
    ASSERT_EQ(completed->set.packs.size(), 1u);
    EXPECT_EQ(completed->kernels, 3u);
    EXPECT_EQ(countRepeatedKeyFailures(recorder, "a_deferred_repeated_engine.kdp.json", "engine"),
              1u)
        << recorder.getRecordedLogsAsString();
    EXPECT_EQ(countLogs(recorder, HIPDNN_SEV_ERROR, "both define"), 0u)
        << recorder.getRecordedLogsAsString();
}

/// An orphan pack whose `arch` is in its prefix is reported once, at the first completion, with
/// the eager orphan line.
TEST(TestLazyDescriptorCatalog, AnOrphanPackWithArchInItsPrefixIsReportedOnce)
{
    const ScopedSymbols symbols;
    const auto recorder = SharedLogRecorder::withOverrideLevel(HIPDNN_SEV_ERROR);
    const ScopedDirectory dir(uniqueDirectory("orphan_keyed"));
    auto documents = makeSetDocuments('1', "lazytest:orphan_keyed_owner");
    auto orphan = documentOfType(documents, ".kdp.json");
    orphan["id"] = testUuid('1', ROLE_SECOND_PACK);
    orphan["name"] = "keyed orphan";
    orphan["arch"] = {"gfx942"};
    const auto orphanEngine = testUuid('9', ROLE_ENGINE);
    orphan["engine"] = orphanEngine;
    documents.push_back({".kdp.json", orphan});
    writeDocuments(dir.path(), documents);
    const std::string orphanText = "pack 'keyed orphan' id=" + testUuid('1', ROLE_SECOND_PACK)
                                   + " names engine " + orphanEngine
                                   + ", which no descriptor defines; dropping it";

    LazyCatalog catalog({dir.path()});
    ASSERT_NE(catalog.complete(engineIdOf("lazytest:orphan_keyed_owner")), nullptr);
    static_cast<void>(catalog.complete(engineIdOf("lazytest:orphan_keyed_owner")));

    EXPECT_EQ(countLogs(recorder, HIPDNN_SEV_ERROR, orphanText), 1u)
        << recorder.getRecordedLogsAsString();

    // Positive control: the eager load logs the same line.
    static_cast<void>(eagerSets({dir.path()}));
    EXPECT_EQ(countLogs(recorder, HIPDNN_SEV_ERROR, orphanText), 2u)
        << recorder.getRecordedLogsAsString();
}

/// An orphan pack whose body fails to parse logs only that failure, as the eager load does: it
/// never reaches the catalog, so it is no orphan.
TEST(TestLazyDescriptorCatalog, AnOrphanPackWhoseBodyFailsLogsOnlyTheParseFailure)
{
    const ScopedSymbols symbols;
    const auto recorder = SharedLogRecorder::withOverrideLevel(HIPDNN_SEV_ERROR);
    const ScopedDirectory dir(uniqueDirectory("orphan_broken"));
    auto documents = makeSetDocuments('1', "lazytest:orphan_broken_owner");
    writeDocuments(dir.path(), documents);
    auto orphan = documentOfType(documents, ".kdp.json");
    orphan["id"] = testUuid('1', ROLE_SECOND_PACK);
    orphan["arch"] = {"gfx942"};
    const auto orphanEngine = testUuid('9', ROLE_ENGINE);
    orphan["engine"] = orphanEngine;
    writeRaw(dir.path(), "broken_orphan.kdp.json", garbageBodyPackText(orphan));

    LazyCatalog catalog({dir.path()});
    ASSERT_NE(catalog.complete(engineIdOf("lazytest:orphan_broken_owner")), nullptr);

    EXPECT_EQ(countLogs(recorder, HIPDNN_SEV_ERROR, "names engine " + orphanEngine), 0u)
        << recorder.getRecordedLogsAsString();
    EXPECT_EQ(countLogs(recorder, HIPDNN_SEV_ERROR, "failed to parse"), 1u)
        << recorder.getRecordedLogsAsString();
    EXPECT_TRUE(recorder.hasLogContaining(HIPDNN_SEV_ERROR, "broken_orphan.kdp.json"));

    // Positive control: the eager load logs the same parse failure and no orphan line.
    static_cast<void>(eagerSets({dir.path()}));
    EXPECT_EQ(countLogs(recorder, HIPDNN_SEV_ERROR, "names engine " + orphanEngine), 0u)
        << recorder.getRecordedLogsAsString();
    EXPECT_EQ(countLogs(recorder, HIPDNN_SEV_ERROR, "failed to parse"), 2u)
        << recorder.getRecordedLogsAsString();
}

/// A non-pack id shipped in three roots, as an identical copy (the KMD), a differing one (the
/// UHD) and a copy of each whose body is not JSON, is not parsed by the index
/// build or by completing an engine that does not name it. The broken copies make a parse
/// observable: only a full parse fails them. The engine that names the id resolves every
/// candidate as the eager load does, so each broken copy fails to parse exactly once.
TEST(TestLazyDescriptorCatalog, ACollidingNonPackIdIsParsedOnlyByTheEngineThatNamesIt)
{
    const ScopedSymbols symbols;
    const auto recorder = SharedLogRecorder::withOverrideLevel(HIPDNN_SEV_INFO);
    const ScopedDirectory first(uniqueDirectory("collide_first"));
    const ScopedDirectory second(uniqueDirectory("collide_second"));
    const ScopedDirectory third(uniqueDirectory("collide_third"));
    writeDocuments(first.path(), makeSetDocuments('1', "lazytest:collide_other"));
    auto named = makeSetDocuments('2', "lazytest:collide_named");
    const auto schema = documentOfType(named, ".kmd.json");
    const auto model = documentOfType(named, ".uhd.json");
    const auto packFile = fileName({".kdp.json", documentOfType(named, ".kdp.json")});
    removeDocumentOfType(named, ".kmd.json");
    removeDocumentOfType(named, ".uhd.json");
    writeDocuments(first.path(), named);
    writeRaw(first.path(), "collide_schema_first.kmd.json", schema.dump(2));
    writeRaw(first.path(), "collide_model_first.uhd.json", model.dump(2));
    writeRaw(second.path(), "collide_schema_second.kmd.json", schema.dump(2));
    auto differing = model;
    differing["name"] = "a later root's selector";
    writeRaw(second.path(), "collide_model_second.uhd.json", differing.dump(2));
    writeRaw(third.path(), "collide_schema_broken.kmd.json", garbageBodyText(schema));
    writeRaw(third.path(), "collide_model_broken.uhd.json", garbageBodyText(model));
    const std::vector<std::string> colliding = {"collide_schema_first.kmd.json",
                                                "collide_model_first.uhd.json",
                                                "collide_schema_second.kmd.json",
                                                "collide_model_second.uhd.json",
                                                "collide_schema_broken.kmd.json",
                                                "collide_model_broken.uhd.json"};
    const std::vector<std::filesystem::path> roots{first.path(), second.path(), third.path()};

    LazyCatalog catalog(roots);
    ASSERT_NE(catalog.complete(engineIdOf("lazytest:collide_other")), nullptr);

    EXPECT_TRUE(catalog.indexBuilt());
    EXPECT_EQ(catalog.completionState(engineIdOf("lazytest:collide_named")),
              CompletionState::NOT_STARTED);
    for(const auto& name : colliding)
    {
        EXPECT_EQ(countLogsMentioning(recorder, name), 0u) << name << "\n"
                                                           << recorder.getRecordedLogsAsString();
    }
    EXPECT_EQ(countLogsMentioning(recorder, packFile), 0u) << recorder.getRecordedLogsAsString();

    const auto completed = catalog.complete(engineIdOf("lazytest:collide_named"));
    ASSERT_NE(completed, nullptr) << recorder.getRecordedLogsAsString();
    EXPECT_EQ(countLogs(recorder, HIPDNN_SEV_INFO, "collide_schema_second.kmd.json"), 1u)
        << "the identical copy collapses\n"
        << recorder.getRecordedLogsAsString();
    EXPECT_EQ(countLogs(recorder, HIPDNN_SEV_ERROR, "collide_model_second.uhd.json"), 1u)
        << "the differing copy is refused\n"
        << recorder.getRecordedLogsAsString();
    for(const std::string broken :
        {"collide_schema_broken.kmd.json", "collide_model_broken.uhd.json"})
    {
        EXPECT_EQ(countLogsMentioning(recorder, broken), 1u) << broken << "\n"
                                                             << recorder.getRecordedLogsAsString();
        EXPECT_EQ(countLogs(recorder, HIPDNN_SEV_ERROR, broken), 1u)
            << broken << " fails to parse\n"
            << recorder.getRecordedLogsAsString();
    }
    ASSERT_TRUE(completed->set.heuristic.has_value());
    EXPECT_EQ(completed->set.heuristic->name, "selector");

    expectCompletionMatchesEager(catalog, roots);
}

/// Eager parity: a UHD reference that fails (`sort_kernel_catalog`, `predict_engine`,
/// `predict_applicable_kernels`) disables only that role. The engine completes, with no decline
/// line, as the eager load keeps it.
TEST(TestLazyDescriptorCatalog, AUhdReferenceFailureDisablesOnlyItsRole)
{
    const ScopedSymbols symbols;
    const auto recorder = SharedLogRecorder::withOverrideLevel(HIPDNN_SEV_ERROR);
    const ScopedDirectory dir(uniqueDirectory("uhd_disable"));
    auto documents = makeSetDocuments('1', "lazytest:uhd_disable");
    removeDocumentOfType(documents, ".uhd.json");
    auto& ued = documentOfType(documents, ".ued.json");
    ued["predict_engine"] = {{"default", testUuid('8', ROLE_HEURISTIC)}};
    ued["predict_applicable_kernels"] = {{"default", testUuid('9', ROLE_HEURISTIC)}};
    writeDocuments(dir.path(), documents);

    LazyCatalog catalog({dir.path()});
    const auto completed = catalog.complete(engineIdOf("lazytest:uhd_disable"));

    ASSERT_NE(completed, nullptr) << recorder.getRecordedLogsAsString();
    EXPECT_EQ(catalog.completionState(engineIdOf("lazytest:uhd_disable")),
              CompletionState::COMPLETED);
    for(const std::string role :
        {"sort_kernel_catalog", "predict_engine", "predict_applicable_kernels"})
    {
        EXPECT_EQ(countLogs(recorder, HIPDNN_SEV_ERROR, "role=" + role + " arch="), 1u)
            << role << "\n"
            << recorder.getRecordedLogsAsString();
    }
    EXPECT_EQ(countLogs(recorder, HIPDNN_SEV_ERROR, declineText("lazytest:uhd_disable")), 0u);
    expectCompletionMatchesEager(catalog, {dir.path()});
}

/// Eager parity with every UHD role resolved: a ranker under `sort_kernel_catalog`, a
/// `predict_engine` model under two architecture keys and a valid `predict_applicable_kernels`
/// reference complete to the models, origins and role-map backfill the eager load gives them.
TEST(TestLazyDescriptorCatalog, ValidUhdReferencesInEveryRoleCompleteToTheEagerModels)
{
    const ScopedSymbols symbols;
    const hipdnn_plugin_sdk::uhd::ScopedNativeScorer prediction(PREDICTION_SYMBOL,
                                                                &predictionScore);
    const auto recorder = SharedLogRecorder::withOverrideLevel(HIPDNN_SEV_ERROR);
    const ScopedDirectory dir(uniqueDirectory("uhd_roles"));
    auto documents = makeSetDocuments('1', "lazytest:uhd_roles");
    const auto rankerId = testUuid('1', ROLE_HEURISTIC);
    const auto predictionId = testUuid('1', ROLE_PREDICTION);
    auto predictionModel = documentOfType(documents, ".uhd.json");
    predictionModel["id"] = predictionId;
    predictionModel["name"] = "engine tflops";
    predictionModel["native"] = {{"symbol", PREDICTION_SYMBOL}};
    predictionModel["objective"] = std::string(hipdnn_data_sdk::utilities::objectiveOf(
        *hipdnn_data_sdk::utilities::findRankingMetric("tflops")));
    predictionModel["score"] = {{"metric", "tflops"}, {"calibrated", true}};
    auto& ued = documentOfType(documents, ".ued.json");
    ued["predict_engine"] = {{"gfx942", predictionId}, {"default", predictionId}};
    ued["predict_applicable_kernels"] = {{"default", rankerId}};
    documents.push_back({".uhd.json", std::move(predictionModel)});
    writeDocuments(dir.path(), documents);

    LazyCatalog catalog({dir.path()});
    const auto completed = catalog.complete(engineIdOf("lazytest:uhd_roles"));

    ASSERT_NE(completed, nullptr) << recorder.getRecordedLogsAsString();
    EXPECT_EQ(countLogs(recorder, HIPDNN_SEV_ERROR, ""), 0u) << recorder.getRecordedLogsAsString();
    const auto& set = completed->set;
    // Populated maps, so the parity below compares models rather than two empty maps.
    ASSERT_EQ(keysOf(set.heuristicsByMetric), std::vector<std::string>{""});
    ASSERT_EQ(keysOf(set.heuristicsByMetric.at("")), std::vector<std::string>{"default"});
    const auto& ranker = set.heuristicsByMetric.at("").at("default");
    EXPECT_EQ(toString(ranker.id), rankerId);
    EXPECT_FALSE(ranker.baseDir.empty());
    EXPECT_FALSE(ranker.treeRoot.empty());
    // The role-map backfill is for `predict_engine` models only; a ranker carries none.
    EXPECT_TRUE(ranker.role.empty());
    EXPECT_TRUE(ranker.engineName.empty());
    EXPECT_TRUE(ranker.arch.empty());
    ASSERT_EQ(keysOf(set.enginePredictionsByMetric), std::vector<std::string>{"tflops"});
    ASSERT_EQ(keysOf(set.enginePredictionsByMetric.at("tflops")),
              (std::vector<std::string>{"default", "gfx942"}));
    for(const auto& [arch, model] : set.enginePredictionsByMetric.at("tflops"))
    {
        EXPECT_EQ(toString(model.id), predictionId) << arch;
        EXPECT_EQ(model.role, "predict_engine") << arch;
        EXPECT_EQ(model.engineName, "lazytest:uhd_roles") << arch;
        EXPECT_EQ(model.arch, arch);
        EXPECT_FALSE(model.baseDir.empty()) << arch;
    }
    EXPECT_TRUE(set.unavailableHeuristicArches.empty());
    EXPECT_TRUE(set.unavailableEnginePredictionArches.empty());
    ASSERT_EQ(set.engine.predictApplicableKernels.count("default"), 1u);

    expectCompletionMatchesEager(catalog, {dir.path()});
}

/// Eager parity: a knob the metadata KMD does not declare declines the engine at
/// completion, as the eager load drops it.
TEST(TestLazyDescriptorCatalog, AnUndeclaredKnobDeclines)
{
    const ScopedSymbols symbols;
    const auto recorder = SharedLogRecorder::withOverrideLevel(HIPDNN_SEV_ERROR);
    const ScopedDirectory dir(uniqueDirectory("decline_knob"));
    auto documents = makeSetDocuments('1', "lazytest:decline_knob");
    documentOfType(documents, ".ued.json")["knobs"] = {"block_sizes"};
    writeDocuments(dir.path(), documents);

    LazyCatalog catalog({dir.path()});

    EXPECT_EQ(catalog.complete(engineIdOf("lazytest:decline_knob")), nullptr);
    EXPECT_EQ(catalog.completionState(engineIdOf("lazytest:decline_knob")),
              CompletionState::DECLINED);
    EXPECT_EQ(countLogs(recorder, HIPDNN_SEV_ERROR, declineText("lazytest:decline_knob")), 1u);
    EXPECT_TRUE(recorder.hasLogContaining(HIPDNN_SEV_ERROR, "exposes knob 'block_sizes'"));
    expectCompletionMatchesEager(catalog, {dir.path()});
}

// ---------------------------------------------------------------------------
// Slotted engines
// ---------------------------------------------------------------------------

/// A slotted engine completes to the set the eager load keeps, slot by slot: each slot's KMD,
/// pack and ranker, the ranker resolved from the slot's own `sort_kernel_catalog`. The pack-header
/// pass reads each pack's `slot` as the eager catalog does.
TEST(TestLazyDescriptorCatalog, ASlottedEngineCompletesAsTheEagerLoad)
{
    const ScopedSymbols symbols;
    const auto recorder = SharedLogRecorder::withOverrideLevel(HIPDNN_SEV_WARN);
    const ScopedDirectory dir(uniqueDirectory("slotted"));
    writeDocuments(dir.path(), makeSlottedSetDocuments('1', "lazytest:slotted"));

    LazyCatalog catalog({dir.path()});

    expectCompletionMatchesEager(catalog, {dir.path()});
    const auto completed = catalog.complete(engineIdOf("lazytest:slotted"));
    ASSERT_NE(completed, nullptr) << recorder.getRecordedLogsAsString();
    const auto& set = completed->set;
    EXPECT_TRUE(set.packs.empty());
    ASSERT_EQ(set.slots.size(), 2u);
    EXPECT_EQ(set.slots[0].name, "first");
    ASSERT_EQ(set.slots[0].packs.size(), 1u);
    EXPECT_EQ(set.slots[0].packs.front().slot, "first");
    EXPECT_FALSE(set.slots[0].heuristic.has_value());
    EXPECT_EQ(set.slots[1].name, "second");
    EXPECT_EQ(set.slots[1].schema.name, "second slot fields");
    ASSERT_EQ(set.slots[1].packs.size(), 1u);
    EXPECT_EQ(set.slots[1].packs.front().slot, "second");
    ASSERT_TRUE(set.slots[1].heuristic.has_value());
    EXPECT_EQ(set.slots[1].heuristic->name, "selector");
    EXPECT_EQ(completed->kernels, 5u);
    EXPECT_EQ(completed->files, 9u) << "UED, two KMDs, UHD, two UMDs, UDD and two KDPs";

    const auto headers = detail::loadCatalogWithPackHeaders({dir.path()});
    const auto eager = loadDescriptorCatalog(dir.path());
    ASSERT_EQ(headers.packs.size(), 2u);
    for(const auto& [key, entry] : eager.packs)
    {
        const auto found = headers.packs.find(key);
        ASSERT_NE(found, headers.packs.end());
        EXPECT_FALSE(entry.descriptor.slot.empty());
        EXPECT_EQ(found->second.descriptor.slot, entry.descriptor.slot);
    }
}

/// A slot left with no pack keeps the engine, as eagerly (RFC 0021 § 8): completion succeeds with
/// the slot empty and the eager WARN, and no decline.
TEST(TestLazyDescriptorCatalog, ASlottedEngineWithAnEmptySlotCompletesAsTheEagerLoad)
{
    const ScopedSymbols symbols;
    const auto recorder = SharedLogRecorder::withOverrideLevel(HIPDNN_SEV_WARN);
    const ScopedDirectory dir(uniqueDirectory("slotted_empty"));
    auto documents = makeSlottedSetDocuments('1', "lazytest:slotted_empty");
    // The first `.kdp.json` is the `first` slot's pack.
    removeDocumentOfType(documents, ".kdp.json");
    writeDocuments(dir.path(), documents);

    LazyCatalog catalog({dir.path()});
    const auto completed = catalog.complete(engineIdOf("lazytest:slotted_empty"));

    ASSERT_NE(completed, nullptr) << recorder.getRecordedLogsAsString();
    ASSERT_EQ(completed->set.slots.size(), 2u);
    EXPECT_TRUE(completed->set.slots[0].packs.empty());
    EXPECT_EQ(completed->set.slots[1].packs.size(), 1u);
    EXPECT_EQ(completed->kernels, 2u);
    EXPECT_EQ(countLogs(recorder,
                        HIPDNN_SEV_WARN,
                        "slot 'first' has no loadable kernel pack; the engine stays registered"),
              1u)
        << recorder.getRecordedLogsAsString();
    EXPECT_EQ(countLogs(recorder, HIPDNN_SEV_ERROR, declineText("lazytest:slotted_empty")), 0u);
    expectCompletionMatchesEager(catalog, {dir.path()});
}

/// A slot ranker that declares a metric declines the engine at completion, naming the rule, as
/// the eager load drops it (RFC 0021 § 7).
TEST(TestLazyDescriptorCatalog, ASlotRankerDeclaringAMetricDeclinesTheEngine)
{
    const ScopedSymbols symbols;
    const auto recorder = SharedLogRecorder::withOverrideLevel(HIPDNN_SEV_ERROR);
    const ScopedDirectory dir(uniqueDirectory("slotted_metric"));
    auto documents = makeSlottedSetDocuments('1', "lazytest:slotted_metric");
    documentOfType(documents, ".uhd.json")["score"]
        = nlohmann::json{{"metric", "tflops"}, {"calibrated", true}};
    writeDocuments(dir.path(), documents);

    LazyCatalog catalog({dir.path()});

    EXPECT_EQ(catalog.complete(engineIdOf("lazytest:slotted_metric")), nullptr);
    EXPECT_EQ(catalog.completionState(engineIdOf("lazytest:slotted_metric")),
              CompletionState::DECLINED);
    const auto logs = recorder.getRecordedLogs();
    const auto declines = std::count_if(logs.begin(), logs.end(), [](const auto& log) {
        return log.severity == HIPDNN_SEV_ERROR
               && log.message.find(declineText("lazytest:slotted_metric")) != std::string::npos
               && log.message.find("a slot ranker must be metric-less") != std::string::npos;
    });
    EXPECT_EQ(declines, 1) << recorder.getRecordedLogsAsString();
    expectCompletionMatchesEager(catalog, {dir.path()});
}

/// RFC 0021 § 8, RFC 0028 § 3.3: the per-engine KMD and knob checks run per slot, so one slot
/// whose `metadata` KMD is missing, or whose knob that KMD does not declare, declines the whole
/// engine at completion for the catalog's lifetime though its other slot resolves. The
/// resolver's diagnostic and the one decline line both name the failing slot reference; other
/// engines are unaffected, and the outcome equals the eager load.
TEST(TestLazyDescriptorCatalog, ASlotWhoseKmdOrKnobFailsDeclinesTheWholeEngine)
{
    const ScopedSymbols symbols;
    const auto secondSchemaId = testUuid('2', ROLE_SECOND_SCHEMA);
    for(const bool missingKmd : {true, false})
    {
        const std::string name
            = missingKmd ? "lazytest:slot_missing_kmd" : "lazytest:slot_undeclared_knob";
        SCOPED_TRACE(name);
        const auto recorder = SharedLogRecorder::withOverrideLevel(HIPDNN_SEV_ERROR);
        const ScopedDirectory dir(uniqueDirectory("slot_decline"));
        writeDocuments(dir.path(), makeSlottedSetDocuments('1', "lazytest:slot_decline_healthy"));
        auto documents = makeSlottedSetDocuments('2', name);
        std::string cause;
        if(missingKmd)
        {
            // The `second` slot's KMD: the `first` slot's still resolves.
            documents.erase(std::remove_if(documents.begin(),
                                           documents.end(),
                                           [&secondSchemaId](const TestDocument& document) {
                                               return document.suffix == ".kmd.json"
                                                      && document.body.at("id") == secondSchemaId;
                                           }),
                            documents.end());
            cause = "slot 'second' names metadata schema " + secondSchemaId;
        }
        else
        {
            documentOfType(documents, ".ued.json")["slots"][1]["knobs"] = {"block_sizes"};
            cause = "slot 'second' exposes knob 'block_sizes'";
        }
        writeDocuments(dir.path(), documents);

        LazyCatalog catalog({dir.path()});
        ASSERT_EQ(catalog.records().size(), 2u);
        const auto declining = engineIdOf(name);

        EXPECT_EQ(catalog.complete(declining), nullptr) << recorder.getRecordedLogsAsString();
        EXPECT_EQ(catalog.complete(declining), nullptr);
        EXPECT_EQ(catalog.completionState(declining), CompletionState::DECLINED);
        EXPECT_EQ(countLogs(recorder, HIPDNN_SEV_ERROR, declineText(name)), 1u)
            << recorder.getRecordedLogsAsString();
        EXPECT_EQ(countLogs(recorder, HIPDNN_SEV_ERROR, cause), 2u)
            << "the resolver's diagnostic and the decline line both name the failing slot\n"
            << recorder.getRecordedLogsAsString();
        EXPECT_EQ(countLogs(recorder, HIPDNN_SEV_ERROR, "slot 'first'"), 0u)
            << recorder.getRecordedLogsAsString();

        const auto healthy = engineIdOf("lazytest:slot_decline_healthy");
        EXPECT_NE(catalog.complete(healthy), nullptr);
        EXPECT_EQ(catalog.completionState(healthy), CompletionState::COMPLETED);
        EXPECT_EQ(
            countLogs(recorder, HIPDNN_SEV_ERROR, declineText("lazytest:slot_decline_healthy")),
            0u);
        expectCompletionMatchesEager(catalog, {dir.path()});
    }
}

/// RFC 0019 § 3.1, RFC 0021 § 4: a slot's `sort_kernel_catalog` UHD reference that fails
/// disables only that slot's arch entry, with one ERROR. The engine completes with no decline
/// line, the failed arch is marked unavailable rather than falling back to the slot's `default`
/// model, and the other slot keeps its model on the same arch, as the eager load keeps it.
TEST(TestLazyDescriptorCatalog, ASlotUhdFailureDisablesOnlyThatSlotsArchEntry)
{
    const ScopedSymbols symbols;
    const auto recorder = SharedLogRecorder::withOverrideLevel(HIPDNN_SEV_ERROR);
    const ScopedDirectory dir(uniqueDirectory("slot_uhd_disable"));
    const std::string name = "lazytest:slot_uhd_disable";
    const auto modelId = testUuid('1', ROLE_HEURISTIC);
    const auto missingModelId = testUuid('8', ROLE_HEURISTIC);
    auto documents = makeSlottedSetDocuments('1', name);
    auto& slots = documentOfType(documents, ".ued.json")["slots"];
    slots[0]["sort_kernel_catalog"] = {{"default", modelId}, {"gfx942", modelId}};
    slots[1]["sort_kernel_catalog"] = {{"default", modelId}, {"gfx942", missingModelId}};
    writeDocuments(dir.path(), documents);

    LazyCatalog catalog({dir.path()});
    const auto completed = catalog.complete(engineIdOf(name));

    ASSERT_NE(completed, nullptr) << recorder.getRecordedLogsAsString();
    EXPECT_EQ(catalog.completionState(engineIdOf(name)), CompletionState::COMPLETED);
    EXPECT_EQ(countLogs(recorder, HIPDNN_SEV_ERROR, declineText(name)), 0u);
    EXPECT_EQ(countLogs(recorder,
                        HIPDNN_SEV_ERROR,
                        "role=sort_kernel_catalog slot='second' arch='gfx942' model="
                            + missingModelId + " disabled: missing or invalid UHD descriptor"),
              1u)
        << recorder.getRecordedLogsAsString();
    EXPECT_EQ(countLogs(recorder, HIPDNN_SEV_ERROR, "missing or invalid UHD descriptor"), 1u)
        << recorder.getRecordedLogsAsString();
    EXPECT_EQ(countLogs(recorder, HIPDNN_SEV_ERROR, "slot='first'"), 0u)
        << recorder.getRecordedLogsAsString();

    const auto& set = completed->set;
    ASSERT_EQ(set.slots.size(), 2u);
    const auto& first = set.slots[0];
    const auto& second = set.slots[1];

    ASSERT_EQ(first.heuristicsByMetric.count(""), 1u);
    EXPECT_EQ(first.heuristicsByMetric.at("").count("default"), 1u);
    EXPECT_EQ(first.heuristicsByMetric.at("").count("gfx942"), 1u)
        << "the other slot keeps its model on the failed arch";
    EXPECT_TRUE(first.unavailableHeuristicArches.empty());
    ASSERT_TRUE(first.heuristic.has_value());
    EXPECT_EQ(first.heuristic->name, "selector");

    ASSERT_EQ(second.heuristicsByMetric.count(""), 1u);
    EXPECT_EQ(second.heuristicsByMetric.at("").count("default"), 1u)
        << "the slot's healthy entry stays bound";
    EXPECT_EQ(second.heuristicsByMetric.at("").count("gfx942"), 0u);
    ASSERT_TRUE(second.heuristic.has_value());
    EXPECT_EQ(second.heuristic->name, "selector");
    ASSERT_EQ(second.unavailableHeuristicArches.count(""), 1u)
        << "the failed arch is withheld, not left to fall back to `default`";
    for(const auto& [metric, arches] : second.unavailableHeuristicArches)
    {
        EXPECT_EQ(arches, (std::set<std::string>{"gfx942"})) << "metric '" << metric << "'";
    }

    expectCompletionMatchesEager(catalog, {dir.path()});
}

// ---------------------------------------------------------------------------
// A file that vanishes between the index build and completion
// ---------------------------------------------------------------------------

/// A candidate file removed after the index is built and before its engine completes takes the
/// outcome its type has in the eager load of the tree without it: completion logs the open
/// failure once, a missing KMD, UMD, UDD, sole KDP or referenced UKD declines the engine, and a
/// missing UHD disables only its role. The decline line names its cause, not the file, so the
/// open failure is the one line naming the file. Each outcome equals the eager load after the
/// removal.
TEST(TestLazyDescriptorCatalog, AFileThatVanishesBeforeCompletionTakesItsTypesEagerOutcome)
{
    struct VanishCase
    {
        std::string_view suffix;
        bool referenceKernel;
        CompletionState state;
        /// The open-failure line: the UHD reader's for a UHD, the loader's for every other type.
        std::string_view openFailure;
    };
    const std::vector<VanishCase> cases = {
        {".kmd.json", false, CompletionState::DECLINED, "failed to open"},
        {".uhd.json", false, CompletionState::COMPLETED, "cannot read UHD"},
        {".umd.json", false, CompletionState::DECLINED, "failed to open"},
        {".udd.json", false, CompletionState::DECLINED, "failed to open"},
        {".kdp.json", false, CompletionState::DECLINED, "failed to open"},
        {".ukd.json", true, CompletionState::DECLINED, "failed to open"},
    };
    const ScopedSymbols symbols;
    for(const auto& vanishCase : cases)
    {
        SCOPED_TRACE(std::string(vanishCase.suffix));
        const auto recorder = SharedLogRecorder::withOverrideLevel(HIPDNN_SEV_ERROR);
        const ScopedDirectory dir(uniqueDirectory("vanish"));
        writeDocuments(dir.path(), makeSetDocuments('1', "lazytest:vanish_first"));
        auto documents = makeSetDocuments('2', "lazytest:vanish_target");
        if(vanishCase.referenceKernel)
        {
            referenceLastKernel(documents);
        }
        writeDocuments(dir.path(), documents);
        const auto vanished
            = fileName({vanishCase.suffix, documentOfType(documents, vanishCase.suffix)});

        LazyCatalog catalog({dir.path()});
        ASSERT_NE(catalog.complete(engineIdOf("lazytest:vanish_first")), nullptr);
        ASSERT_TRUE(catalog.indexBuilt());
        ASSERT_TRUE(std::filesystem::remove(dir.path() / vanished));

        static_cast<void>(catalog.complete(engineIdOf("lazytest:vanish_target")));

        EXPECT_EQ(catalog.completionState(engineIdOf("lazytest:vanish_target")), vanishCase.state)
            << recorder.getRecordedLogsAsString();
        const auto logs = recorder.getRecordedLogs();
        const auto openFailures = std::count_if(logs.begin(), logs.end(), [&](const auto& log) {
            return log.severity == HIPDNN_SEV_ERROR
                   && log.message.find(vanishCase.openFailure) != std::string::npos
                   && log.message.find(vanished) != std::string::npos;
        });
        EXPECT_EQ(openFailures, 1) << recorder.getRecordedLogsAsString();
        EXPECT_EQ(countLogs(recorder, HIPDNN_SEV_ERROR, vanished), 1u)
            << recorder.getRecordedLogsAsString();
        const size_t declines = vanishCase.state == CompletionState::DECLINED ? 1u : 0u;
        EXPECT_EQ(countLogs(recorder, HIPDNN_SEV_ERROR, declineText("lazytest:vanish_target")),
                  declines)
            << recorder.getRecordedLogsAsString();
        expectCompletionMatchesEager(catalog, {dir.path()});
    }
}

// ---------------------------------------------------------------------------
// The pack-header alternative: full non-KDP parse plus KDP headers
// ---------------------------------------------------------------------------

/// The alternative pass equals the eager catalog on every non-KDP descriptor and on every pack
/// header, and reads no pack body, so a pack whose kernels are garbage still loads.
TEST(TestLazyDescriptorCatalog, PackHeaderCatalogEqualsTheEagerCatalogExceptPackBodies)
{
    const auto recorder = SharedLogRecorder::withOverrideLevel(HIPDNN_SEV_ERROR);
    const ScopedDirectory dir(uniqueDirectory("pack_headers"));
    auto first = makeSetDocuments('1', "lazytest:headers_a");
    referenceLastKernel(first);
    writeDocuments(dir.path(), first);
    auto second = makeSetDocuments('2', "lazytest:headers_b");
    auto garbagePack = documentOfType(second, ".kdp.json");
    garbagePack["arch"] = {"gfx942"};
    removeDocumentOfType(second, ".kdp.json");
    writeDocuments(dir.path(), second);
    writeRaw(dir.path(), "garbage_kernels.kdp.json", garbageBodyPackText(garbagePack));

    const auto headers = detail::loadCatalogWithPackHeaders({dir.path()});
    EXPECT_EQ(countLogsMentioning(recorder, "garbage_kernels.kdp.json"), 0u)
        << recorder.getRecordedLogsAsString();
    const auto eager = loadDescriptorCatalog(dir.path());

    const auto expectSameMap = [](const auto& lazy, const auto& reference, const char* what) {
        SCOPED_TRACE(what);
        ASSERT_EQ(lazy.size(), reference.size());
        for(const auto& [key, entry] : reference)
        {
            const auto found = lazy.find(key);
            ASSERT_NE(found, lazy.end());
            EXPECT_EQ(found->second.descriptor, entry.descriptor);
            EXPECT_EQ(found->second.path, entry.path);
            EXPECT_EQ(found->second.treeRoot, entry.treeRoot);
            EXPECT_EQ(found->second.conflicted, entry.conflicted);
        }
    };
    ASSERT_FALSE(eager.schemas.empty());
    expectSameMap(headers.schemas, eager.schemas, "schemas");
    expectSameMap(headers.heuristics, eager.heuristics, "heuristics");
    expectSameMap(headers.engines, eager.engines, "engines");
    expectSameMap(headers.matchers, eager.matchers, "matchers");
    expectSameMap(headers.dispatches, eager.dispatches, "dispatches");
    expectSameMap(headers.kernels, eager.kernels, "kernels");

    // Both packs, the garbage one included; headers only.
    ASSERT_EQ(headers.packs.size(), 2u);
    for(const auto& [key, entry] : eager.packs)
    {
        const auto found = headers.packs.find(key);
        ASSERT_NE(found, headers.packs.end());
        const auto& header = found->second.descriptor;
        const auto& full = entry.descriptor;
        EXPECT_EQ(header.id, full.id);
        EXPECT_EQ(header.name, full.name);
        EXPECT_EQ(header.engineId, full.engineId);
        EXPECT_EQ(header.dispatchId, full.dispatchId);
        EXPECT_EQ(header.arch, full.arch);
        EXPECT_EQ(header.matcherIds, full.matcherIds);
        EXPECT_EQ(header.slot, full.slot);
        EXPECT_TRUE(header.kernels.empty());
        EXPECT_TRUE(header.kernelIds.empty());
        EXPECT_EQ(found->second.path, entry.path);
    }
    const ArchKey garbageKey{uuid(testUuid('2', ROLE_PACK)), {"gfx942"}};
    EXPECT_EQ(eager.packs.count(garbageKey), 0u);
    ASSERT_EQ(headers.packs.count(garbageKey), 1u);
    EXPECT_EQ(headers.packs.at(garbageKey).descriptor.engineId, uuid(testUuid('2', ROLE_ENGINE)));
}
