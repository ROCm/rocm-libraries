// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// The manifests of a tensor dump: case.json after one or several engine runs, and result.json.

#include <gtest/gtest.h>

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <optional>
#include <random>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "harness/bundle/OutputDump.hpp"
#include "model-runner/CaseExecutor.hpp"
#include "model-runner/DumpManifest.hpp"
#include "model-runner/RunRecord.hpp"

namespace
{

namespace fs = std::filesystem;
namespace itb = hipdnn_integration_tests::bundle;
namespace mr = hipdnn_integration_tests::model_runner;
using nlohmann::json;

itb::DumpedTensor tensor(const std::string& id, itb::DumpRole role)
{
    return itb::DumpedTensor{id, role, 0, "bf16", {2, 3}, 12};
}

itb::OutputDumpSink sinkOf(const std::string& engineDir, const std::vector<std::string>& inputs)
{
    itb::OutputDumpSink sink;
    sink.engineDir = engineDir;
    for(const auto& id : inputs)
    {
        sink.tensors.push_back(tensor(id, itb::DumpRole::In));
    }
    return sink;
}

void addOutputs(itb::OutputDumpSink& sink)
{
    for(const char* id : {"dQ", "dK", "dV"})
    {
        sink.tensors.push_back(tensor(id, itb::DumpRole::Ref));
        sink.tensors.push_back(tensor(id, itb::DumpRole::Eng));
        sink.tolerances.push_back(itb::DumpedTolerance{id, 0.5f, 0.25f, "allclose"});
    }
}

mr::CaseRecord recordOf()
{
    mr::CaseRecord record;
    record.op = "sdpa_bwd";
    record.name = "SdpaBwd.bf16_0123456789abcdef";
    record.key = "0123456789abcdef";
    record.gpu = "gfx942";
    record.position = 3;
    record.values = "dtype_io=bf16,sequence_lengths=variable,size_class=small";
    record.verdict = "PASS";
    record.cause = "accepted";
    record.engine = "ASM_SDPA_ENGINE";
    record.wallMs = 12.5;
    return record;
}

mr::DumpListFacts factsOf()
{
    mr::DumpListFacts facts;
    facts.cases = "generated";
    facts.generator = "shapes_at_base";
    facts.tier = "full";
    facts.listSeed = 0;
    facts.dataSeed = 7;
    facts.oracle = "gpu";
    facts.node = "node-1";
    facts.nodeModel = "AMD Instinct MI300X";
    return facts;
}

json merged(const std::optional<json>& existing,
            const itb::OutputDumpSink& sink,
            bool complete,
            const mr::DumpListFacts& facts = factsOf())
{
    return mr::mergedCaseJson(existing, sink, complete, recordOf(), facts);
}

class DumpManifest : public ::testing::Test
{
protected:
    void SetUp() override
    {
        _dir = fs::temp_directory_path()
               / (std::string("hipdnn_dump_manifest_") + std::to_string(std::random_device{}())
                  + "_" + ::testing::UnitTest::GetInstance()->current_test_info()->name());
        fs::remove_all(_dir);
        fs::create_directories(_dir);
    }

    void TearDown() override
    {
        fs::remove_all(_dir);
    }

    const fs::path& dir() const
    {
        return _dir;
    }

private:
    fs::path _dir;
};

json readJson(const fs::path& path)
{
    std::ifstream in(path);
    return json::parse(in);
}

void touch(const fs::path& path)
{
    fs::create_directories(path.parent_path());
    std::ofstream file(path);
    file << "x";
}

// The outcome of one engine run that dumped its inputs and, when `captured`, its outputs, with
// the output files of the engine on disk.
mr::CaseOutcome outcomeOf(const fs::path& root, const std::string& engine, bool captured)
{
    mr::CaseOutcome outcome;
    outcome.engineRan = true;
    outcome.compared = captured;
    outcome.dump = sinkOf(engine, {"Q"});
    outcome.dump.root = root;
    outcome.dump.outputsCaptured = captured;
    if(captured)
    {
        addOutputs(outcome.dump);
    }
    for(const auto& row : outcome.dump.tensors)
    {
        if(row.role == itb::DumpRole::Eng)
        {
            touch(root / itb::dumpRelativePath(row.role, row.id, engine));
        }
    }
    return outcome;
}

} // namespace

TEST_F(DumpManifest, ACaseWithPerBatchLengthsIsNotEligibleForTheFormulaFit)
{
    auto withLengths = sinkOf("E", {"Q", "K", "SeqLenQ", "SeqLenKv"});
    EXPECT_EQ(merged(std::nullopt, withLengths, true)["fit_formula"], false);

    auto oneLength = sinkOf("E", {"Q", "SeqLenKv"});
    EXPECT_EQ(merged(std::nullopt, oneLength, true)["fit_formula"], false);

    auto dense = sinkOf("E", {"Q", "K", "V"});
    EXPECT_EQ(merged(std::nullopt, dense, true)["fit_formula"], true);

    auto ragged = sinkOf("E", {"Q"});
    ragged.raggedSkipped = true;
    EXPECT_EQ(merged(std::nullopt, ragged, true)["fit_formula"], false);
}

TEST_F(DumpManifest, FitEligibilityOnlyGoesFromTrueToFalseWhenRunsAreMerged)
{
    auto first = sinkOf("A", {"Q", "SeqLenQ"});
    const json afterFirst = merged(std::nullopt, first, false);
    auto second = sinkOf("B", {"Q"});
    EXPECT_EQ(merged(afterFirst, second, false)["fit_formula"], false);
}

TEST_F(DumpManifest, TheListSeedIsRecordedWhenTheRunKnowsIt)
{
    auto sink = sinkOf("E", {"Q"});
    auto facts = factsOf();
    facts.listSeed = 12345;
    EXPECT_EQ(merged(std::nullopt, sink, true, facts)["list"]["list_seed"], 12345);
    facts.listSeed = 0;
    EXPECT_EQ(merged(std::nullopt, sink, true, facts)["list"]["list_seed"], 0);
    facts.listSeed = std::nullopt;
    EXPECT_TRUE(merged(std::nullopt, sink, true, facts)["list"]["list_seed"].is_null());
}

TEST_F(DumpManifest, AnotherListOfTheSameCaseIsKeptAsListAlso)
{
    auto sink = sinkOf("E", {"Q"});
    const json first = merged(std::nullopt, sink, true);
    EXPECT_FALSE(first.contains("list_also"));

    auto other = factsOf();
    other.generator = "settings_stepwise_near_base";
    other.maxChanges = 4;
    const json second = merged(first, sink, true, other);
    EXPECT_EQ(second["list"], first["list"]);
    ASSERT_EQ(second["list_also"].size(), size_t{1});
    EXPECT_EQ(second["list_also"][0]["generator"], "settings_stepwise_near_base");

    const json third = merged(second, sink, true, other);
    EXPECT_EQ(third["list_also"].size(), size_t{1});
    const json same = merged(second, sink, true);
    EXPECT_EQ(same["list_also"].size(), size_t{1});
}

TEST_F(DumpManifest, OnlyAnEngineWithAllItsOutputsIsListedAndTheTableStaysReadable)
{
    auto incomplete = sinkOf("ASM", {"Q", "K"});
    const json afterIncomplete = merged(std::nullopt, incomplete, false);
    EXPECT_EQ(afterIncomplete["engines"], json::array());
    EXPECT_EQ(afterIncomplete["engines_incomplete"], json::array({"ASM"}));
    for(const auto& row : afterIncomplete["tensors"])
    {
        EXPECT_EQ(row["role"], "in");
    }

    auto complete = sinkOf("FLY", {"Q", "K"});
    addOutputs(complete);
    const json afterComplete = merged(afterIncomplete, complete, true);
    EXPECT_EQ(afterComplete["engines"], json::array({"FLY"}));
    EXPECT_EQ(afterComplete["engines_incomplete"], json::array({"ASM"}));
    EXPECT_EQ(afterComplete["tensors"].size(), size_t{2 + 6});

    auto retried = sinkOf("ASM", {"Q", "K"});
    addOutputs(retried);
    const json afterRetry = merged(afterComplete, retried, true);
    EXPECT_EQ(afterRetry["engines"], json::array({"ASM", "FLY"}));
    EXPECT_EQ(afterRetry["engines_incomplete"], json::array());
    EXPECT_EQ(afterRetry["tensors"].size(), size_t{2 + 6});
}

TEST_F(DumpManifest, TensorRowsCarryTheModelIdsAndTheCaseKeysAreThoseTheFormatNames)
{
    auto sink = sinkOf("E", {"Q"});
    addOutputs(sink);
    const json out = merged(std::nullopt, sink, true);
    for(const char* key : {"format",
                           "name",
                           "key",
                           "op",
                           "values",
                           "list",
                           "data_seed",
                           "gpu",
                           "node_model",
                           "node",
                           "runner",
                           "layout",
                           "tensors",
                           "engines",
                           "fit_formula"})
    {
        EXPECT_TRUE(out.contains(key)) << key;
    }
    EXPECT_EQ(out["tensors"][0]["label"], "Q");
    EXPECT_EQ(out["tensors"][0]["role"], "in");
    EXPECT_EQ(out["values"]["size_class"], "small");
    EXPECT_EQ(out["node_model"], "AMD Instinct MI300X");
}

TEST_F(DumpManifest, TheResultCarriesTheToleranceOfEachOutputByModelId)
{
    auto sink = sinkOf("ASM", {"Q"});
    addOutputs(sink);
    mr::CaseOutcome outcome;
    outcome.engineRan = true;
    const json result = mr::resultJson(sink, outcome, recordOf(), factsOf());
    EXPECT_EQ(result["verdict"], "PASS");
    EXPECT_EQ(result["engineRan"], true);
    EXPECT_EQ(result["tolerance"]["dK"]["atol"], 0.5);
    EXPECT_EQ(result["tolerance"]["dK"]["kind"], "allclose");
    EXPECT_TRUE(result["declineStage"].is_null());
}

TEST_F(DumpManifest, TheEngineIsPublishedByCaseJsonAfterItsResult)
{
    EXPECT_FALSE(mr::engineIsPublished(dir(), "ASM"));

    mr::writeDumpManifests(outcomeOf(dir(), "ASM", true), recordOf(), factsOf());

    EXPECT_TRUE(mr::engineIsPublished(dir(), "ASM"));
    EXPECT_FALSE(mr::engineIsPublished(dir(), "FLY"));
    EXPECT_EQ(readJson(dir() / "eng" / "ASM" / "result.json")["cause"], "accepted");
    EXPECT_EQ(readJson(dir() / "case.json")["engines"], json::array({"ASM"}));
}

TEST_F(DumpManifest, AnEngineThatIsAlreadyPublishedKeepsItsResult)
{
    auto outcome = outcomeOf(dir(), "ASM", true);
    mr::writeDumpManifests(outcome, recordOf(), factsOf());

    auto changed = recordOf();
    changed.verdict = "FAIL";
    changed.cause = "mismatch";
    outcome.dump.published = true;
    mr::writeDumpManifests(outcome, changed, factsOf());

    EXPECT_EQ(readJson(dir() / "eng" / "ASM" / "result.json")["verdict"], "PASS");
}

TEST_F(DumpManifest, AnIncompleteAttemptWritesItsResultButIsNotPublished)
{
    mr::CaseOutcome outcome;
    outcome.engineErrored = true;
    outcome.dump = sinkOf("ASM", {"Q"});
    outcome.dump.root = dir();
    mr::writeDumpManifests(outcome, recordOf(), factsOf());

    EXPECT_FALSE(mr::engineIsPublished(dir(), "ASM"));
    EXPECT_TRUE(fs::exists(dir() / "eng" / "ASM" / "result.json"));
    EXPECT_EQ(readJson(dir() / "case.json")["engines_incomplete"], json::array({"ASM"}));
}

TEST_F(DumpManifest, AnEngineThatCaseJsonListsButWhoseDirectoryIsGoneIsRebuilt)
{
    mr::writeDumpManifests(outcomeOf(dir(), "ASM", true), recordOf(), factsOf());
    mr::writeDumpManifests(outcomeOf(dir(), "FLY", true), recordOf(), factsOf());
    fs::remove_all(dir() / "eng" / "ASM");
    ASSERT_EQ(readJson(dir() / "case.json")["engines"], json::array({"ASM", "FLY"}));

    EXPECT_FALSE(mr::engineIsPublished(dir(), "ASM"));
    EXPECT_FALSE(mr::prepareEnginePublication(dir(), "ASM"));
    EXPECT_EQ(readJson(dir() / "case.json")["engines"], json::array({"FLY"}));
    EXPECT_TRUE(mr::engineIsPublished(dir(), "FLY"));
    EXPECT_TRUE(fs::exists(dir() / "eng" / "FLY" / "result.json"));

    // The run that follows is not published, so it writes the result and lists the engine.
    auto retry = outcomeOf(dir(), "ASM", true);
    retry.dump.published = false;
    mr::writeDumpManifests(retry, recordOf(), factsOf());
    EXPECT_TRUE(fs::exists(dir() / "eng" / "ASM" / "result.json"));
    EXPECT_EQ(readJson(dir() / "case.json")["engines"], json::array({"ASM", "FLY"}));
    EXPECT_TRUE(mr::engineIsPublished(dir(), "ASM"));
}

TEST_F(DumpManifest, AnEngineWithoutItsResultOrAnOutputFileIsNotPublished)
{
    mr::writeDumpManifests(outcomeOf(dir(), "ASM", true), recordOf(), factsOf());
    ASSERT_TRUE(mr::engineIsPublished(dir(), "ASM"));

    fs::remove(dir() / "eng" / "ASM" / "result.json");
    EXPECT_FALSE(mr::engineIsPublished(dir(), "ASM"));

    mr::writeDumpManifests(outcomeOf(dir(), "ASM", true), recordOf(), factsOf());
    ASSERT_TRUE(mr::engineIsPublished(dir(), "ASM"));
    fs::remove(dir() / "eng" / "ASM" / "dK.bin");
    EXPECT_FALSE(mr::engineIsPublished(dir(), "ASM"));
}

TEST_F(DumpManifest, AnIntactEngineIsKeptByThePreparation)
{
    mr::writeDumpManifests(outcomeOf(dir(), "ASM", true), recordOf(), factsOf());
    EXPECT_TRUE(mr::prepareEnginePublication(dir(), "ASM"));
    EXPECT_TRUE(fs::exists(dir() / "eng" / "ASM" / "dQ.bin"));
    EXPECT_EQ(readJson(dir() / "case.json")["engines"], json::array({"ASM"}));
}

TEST_F(DumpManifest, ARunWhoseGradingFailedAfterTheCaptureIsStillPublished)
{
    auto outcome = outcomeOf(dir(), "ASM", true);
    outcome.compared = false;
    outcome.harnessError = true;
    outcome.harnessMessage = "comparison: device error";
    mr::writeDumpManifests(outcome, recordOf(), factsOf());

    EXPECT_TRUE(mr::engineIsPublished(dir(), "ASM"));
    EXPECT_EQ(readJson(dir() / "case.json")["engines"], json::array({"ASM"}));
    EXPECT_EQ(readJson(dir() / "eng" / "ASM" / "result.json")["harness_error"],
              "comparison: device error");
}

TEST_F(DumpManifest, TheOutputRowsOfARunThatCapturedNothingAreNotMerged)
{
    auto sink = sinkOf("ASM", {"Q"});
    addOutputs(sink);
    const json out = merged(std::nullopt, sink, false);
    for(const auto& row : out["tensors"])
    {
        EXPECT_EQ(row["role"], "in");
    }
}

TEST_F(DumpManifest, ASecondListIsMergedForAnEngineThatIsAlreadyPublished)
{
    auto outcome = outcomeOf(dir(), "ASM", true);
    mr::writeDumpManifests(outcome, recordOf(), factsOf());
    const json before = readJson(dir() / "eng" / "ASM" / "result.json");

    auto other = factsOf();
    other.generator = "settings_stepwise_near_base";
    auto rerun = outcomeOf(dir(), "ASM", true);
    rerun.dump.published = true;
    auto changed = recordOf();
    changed.verdict = "FAIL";
    mr::writeDumpManifests(rerun, changed, other);

    const json caseJson = readJson(dir() / "case.json");
    EXPECT_EQ(caseJson["list"]["generator"], "shapes_at_base");
    ASSERT_EQ(caseJson["list_also"].size(), size_t{1});
    EXPECT_EQ(caseJson["list_also"][0]["generator"], "settings_stepwise_near_base");
    EXPECT_EQ(caseJson["engines"], json::array({"ASM"}));
    EXPECT_EQ(readJson(dir() / "eng" / "ASM" / "result.json"), before);
}

TEST_F(DumpManifest, ACaseJsonThatCannotBeParsedIsADumpError)
{
    {
        std::ofstream broken(dir() / "case.json");
        broken << "{ not json";
    }
    EXPECT_THROW(mr::engineIsPublished(dir(), "ASM"), itb::DumpError);
}

TEST_F(DumpManifest, ACaseJsonThatCannotBeLookedUpIsADumpErrorAndNothingIsDeleted)
{
    mr::writeDumpManifests(outcomeOf(dir(), "ASM", true), recordOf(), factsOf());
    fs::remove(dir() / "case.json");
    std::error_code error;
    fs::create_symlink("case.json", dir() / "case.json", error);
    if(error)
    {
        GTEST_SKIP() << "no symbolic links: " << error.message();
    }
    EXPECT_THROW(mr::engineIsPublished(dir(), "ASM"), itb::DumpError);
    EXPECT_THROW(mr::prepareEnginePublication(dir(), "ASM"), itb::DumpError);
    EXPECT_TRUE(fs::exists(dir() / "eng" / "ASM" / "dQ.bin"));
}

TEST_F(DumpManifest, ADirectoryInPlaceOfCaseJsonIsADumpError)
{
    fs::create_directories(dir() / "case.json");
    EXPECT_THROW(mr::engineIsPublished(dir(), "ASM"), itb::DumpError);
}

TEST_F(DumpManifest, ADirectoryInPlaceOfTheResultMakesTheEngineNotIntactAndItIsRebuilt)
{
    mr::writeDumpManifests(outcomeOf(dir(), "ASM", true), recordOf(), factsOf());
    fs::remove(dir() / "eng" / "ASM" / "result.json");
    fs::create_directories(dir() / "eng" / "ASM" / "result.json");
    EXPECT_FALSE(mr::engineIsPublished(dir(), "ASM"));

    EXPECT_FALSE(mr::prepareEnginePublication(dir(), "ASM"));
    EXPECT_FALSE(fs::exists(dir() / "eng" / "ASM"));
    EXPECT_EQ(readJson(dir() / "case.json")["engines"], json::array());

    mr::writeDumpManifests(outcomeOf(dir(), "ASM", true), recordOf(), factsOf());
    EXPECT_TRUE(mr::engineIsPublished(dir(), "ASM"));
}

TEST_F(DumpManifest, ADirectoryInPlaceOfAnOutputFileMakesTheEngineNotIntact)
{
    mr::writeDumpManifests(outcomeOf(dir(), "ASM", true), recordOf(), factsOf());
    fs::remove(dir() / "eng" / "ASM" / "dV.bin");
    fs::create_directories(dir() / "eng" / "ASM" / "dV.bin");
    EXPECT_FALSE(mr::engineIsPublished(dir(), "ASM"));
}

TEST_F(DumpManifest, PreparingAnEngineClearsBothMemberships)
{
    mr::CaseOutcome incomplete;
    incomplete.engineErrored = true;
    incomplete.dump = sinkOf("ASM", {"Q"});
    incomplete.dump.root = dir();
    mr::writeDumpManifests(incomplete, recordOf(), factsOf());
    ASSERT_EQ(readJson(dir() / "case.json")["engines_incomplete"], json::array({"ASM"}));

    EXPECT_FALSE(mr::prepareEnginePublication(dir(), "ASM"));
    const json after = readJson(dir() / "case.json");
    EXPECT_EQ(after["engines_incomplete"], json::array());
    EXPECT_EQ(after["engines"], json::array());
    EXPECT_FALSE(fs::exists(dir() / "eng" / "ASM"));
}

TEST_F(DumpManifest, TheListOfAPublishedEngineIsMergedEvenWhenTheRunDumpedNoTensor)
{
    mr::writeDumpManifests(outcomeOf(dir(), "ASM", true), recordOf(), factsOf());
    const json before = readJson(dir() / "eng" / "ASM" / "result.json");

    mr::CaseOutcome early;
    early.dump.root = dir();
    early.dump.engineDir = "ASM";
    early.dump.published = true;
    auto other = factsOf();
    other.generator = "random";
    mr::writeDumpManifests(early, recordOf(), other);

    const json caseJson = readJson(dir() / "case.json");
    ASSERT_EQ(caseJson["list_also"].size(), size_t{1});
    EXPECT_EQ(caseJson["list_also"][0]["generator"], "random");
    EXPECT_EQ(readJson(dir() / "eng" / "ASM" / "result.json"), before);
}
