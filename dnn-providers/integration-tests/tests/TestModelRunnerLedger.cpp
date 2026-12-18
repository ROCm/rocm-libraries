// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include <filesystem>
#include <fstream>
#include <set>
#include <stdexcept>
#include <string>

#include <hipdnn_data_sdk/utilities/PlatformUtils.hpp>
#include <hipdnn_test_sdk/utilities/ScratchDirectory.hpp>

#include "model-runner/Ledger.hpp"
#include "model-runner/RunRecord.hpp"

namespace mr = hipdnn_integration_tests::model_runner;

namespace
{

class ScratchLedger
{
public:
    explicit ScratchLedger(const std::string& text)
        : _dir(hipdnn_test_sdk::utilities::claimScratchDirectoryUnder(
              hipdnn_data_sdk::utilities::getCurrentExecutableDirectory(), "model_runner_ledger"))
        , _path(_dir.path() / "ledger.support.json")
    {
        std::ofstream out(_path, std::ios::binary | std::ios::trunc);
        out << text;
    }

    const std::filesystem::path& path() const
    {
        return _path;
    }

private:
    hipdnn_test_sdk::utilities::ScopedDirectory _dir;
    std::filesystem::path _path;
};

const char* const LEDGER
    = R"({"engines": {"E": {"gfx942": ["00000000000000aa", "00000000000000bb"]},
                                         "F": {"gfx950": ["00000000000000cc"]}}})";

class ScratchDir
{
public:
    ScratchDir()
        : _dir(hipdnn_test_sdk::utilities::claimScratchDirectoryUnder(
              hipdnn_data_sdk::utilities::getCurrentExecutableDirectory(),
              "model_runner_ledger_delta_files"))
    {
    }

    const std::filesystem::path& path() const
    {
        return _dir.path();
    }

private:
    hipdnn_test_sdk::utilities::ScopedDirectory _dir;
};

} // namespace

TEST(TestModelRunnerLedger, ReadsTheKeysOfOneEngineAndGpu)
{
    const ScratchLedger file(LEDGER);
    const mr::Ledger ledger = mr::Ledger::load(file.path(), "E", "gfx942");
    EXPECT_TRUE(ledger.contains("00000000000000aa"));
    EXPECT_TRUE(ledger.contains("00000000000000bb"));
    EXPECT_FALSE(ledger.contains("00000000000000cc"));
    EXPECT_FALSE(mr::Ledger::load(file.path(), "E", "gfx950").contains("00000000000000aa"));
    EXPECT_FALSE(mr::Ledger::load(file.path(), "G", "gfx942").contains("00000000000000aa"));
    EXPECT_FALSE(
        mr::Ledger::load(file.path().parent_path() / "missing.json", "E", "gfx942").contains("x"));
}

TEST(TestModelRunnerLedger, DeltaListsNewKeysAndListedKeysNowDeclined)
{
    const ScratchLedger file(LEDGER);
    mr::Ledger ledger = mr::Ledger::load(file.path(), "E", "gfx942");
    ledger.noteAcceptedCorrect("00000000000000aa");
    ledger.noteAcceptedCorrect("00000000000000ff");
    ledger.noteAcceptedCorrect("00000000000000dd");
    ledger.noteDeclined("00000000000000bb");
    ledger.noteDeclined("00000000000000ee");
    EXPECT_EQ(ledger.addedCount(), 2u);
    EXPECT_EQ(ledger.removedCount(), 1u);
    const std::string expected = R"({
  "op": "sdpa_fwd",
  "engine": "E",
  "gpu": "gfx942",
  "add": [
    "00000000000000dd",
    "00000000000000ff"
  ],
  "remove": [
    "00000000000000bb"
  ]
})";
    EXPECT_EQ(ledger.deltaJson("sdpa_fwd"), expected);
}

TEST(TestModelRunnerLedger, RejectsAFileThatIsNotALedger)
{
    const char* const bad[] = {"not json",
                               R"({"keys": []})",
                               R"({"engines": {"E": ["a"]}})",
                               R"({"engines": {"E": {"gfx942": "a"}}})",
                               R"({"engines": {"E": {"gfx942": [1]}}})"};
    for(const char* text : bad)
    {
        const ScratchLedger file(text);
        EXPECT_THROW(mr::Ledger::load(file.path(), "E", "gfx942"), std::runtime_error) << text;
    }
}

TEST(TestModelRunnerLedger, ProposesOnlyAnAcceptedOrUnclaimedSupportPinNotAlreadyListed)
{
    EXPECT_TRUE(mr::shouldProposePinEngine("pin-a", false, "PASS", "accepted"));
    EXPECT_TRUE(mr::shouldProposePinEngine("pin-a", false, "PASS", "unclaimed_support"));
    // Already listed for the engine on this GPU and platform: nothing to propose.
    EXPECT_FALSE(mr::shouldProposePinEngine("pin-a", true, "PASS", "accepted"));
    // Not a pin case.
    EXPECT_FALSE(mr::shouldProposePinEngine("", false, "PASS", "accepted"));
    // A FAIL cause is never evidence of support.
    EXPECT_FALSE(mr::shouldProposePinEngine("pin-a", false, "FAIL", "mismatch"));
}

// A declined pin case, verdict PASS, must never be proposed.
TEST(TestModelRunnerLedger, NeverProposesADeclinedPinEvenWhenTheVerdictPassed)
{
    EXPECT_FALSE(mr::shouldProposePinEngine("pin-declined", false, "PASS", "declined"));
    EXPECT_FALSE(mr::shouldProposePinEngine("pin-declined", false, "PASS", "late_decline"));
}

TEST(TestModelRunnerLedger, ProposalJsonListsTheOpEngineGpuAndSortedPins)
{
    const std::set<std::string> pins = {"pin-b", "pin-a"};
    EXPECT_EQ(mr::pinEngineProposalJson("sdpa_fwd", "E", "gfx942", pins),
              R"({"op":"sdpa_fwd","engine":"E","gpu":"gfx942","pins":["pin-a","pin-b"]})");
    EXPECT_EQ(mr::pinEngineProposalJson("sdpa_fwd", "E", "gfx942", {}),
              R"({"op":"sdpa_fwd","engine":"E","gpu":"gfx942","pins":[]})");
}

TEST(TestModelRunnerLedger, LedgerDeltaOffWritesNeitherFile)
{
    const ScratchDir dir;
    mr::writeLedgerDeltaFiles(
        dir.path(), {1, 0}, false, "{\"ignored\":true}", "{\"ignored\":true}");
    EXPECT_FALSE(std::filesystem::exists(dir.path() / "ledger-delta.json"));
    EXPECT_FALSE(std::filesystem::exists(dir.path() / "pin-engine-proposals.json"));
}

TEST(TestModelRunnerLedger, LedgerDeltaOnWritesBothFilesWithTheGivenContent)
{
    const ScratchDir dir;
    mr::writeLedgerDeltaFiles(
        dir.path(), {1, 0}, true, "{\"op\":\"sdpa_fwd\"}", "{\"pins\":[\"pin-a\"]}");
    ASSERT_TRUE(std::filesystem::exists(dir.path() / "ledger-delta.json"));
    ASSERT_TRUE(std::filesystem::exists(dir.path() / "pin-engine-proposals.json"));
    std::ifstream delta(dir.path() / "ledger-delta.json");
    std::string deltaLine;
    std::getline(delta, deltaLine);
    EXPECT_EQ(deltaLine, "{\"op\":\"sdpa_fwd\"}");
    std::ifstream proposals(dir.path() / "pin-engine-proposals.json");
    std::string proposalsLine;
    std::getline(proposals, proposalsLine);
    EXPECT_EQ(proposalsLine, "{\"pins\":[\"pin-a\"]}");
}

TEST(TestModelRunnerLedger, ShardedRunWritesLedgerDeltaFilesNamedAfterTheShard)
{
    const ScratchDir dir;
    mr::writeLedgerDeltaFiles(dir.path(), {2, 0}, true, "{\"delta\":0}", "{\"pins\":[\"pin-0\"]}");
    mr::writeLedgerDeltaFiles(dir.path(), {2, 1}, true, "{\"delta\":1}", "{\"pins\":[\"pin-1\"]}");

    const auto firstLine = [&](const char* name) {
        std::ifstream in(dir.path() / name);
        std::string line;
        std::getline(in, line);
        return line;
    };
    EXPECT_EQ(firstLine("ledger-delta.0of2.json"), "{\"delta\":0}");
    EXPECT_EQ(firstLine("ledger-delta.1of2.json"), "{\"delta\":1}");
    EXPECT_EQ(firstLine("pin-engine-proposals.0of2.json"), "{\"pins\":[\"pin-0\"]}");
    EXPECT_EQ(firstLine("pin-engine-proposals.1of2.json"), "{\"pins\":[\"pin-1\"]}");
    EXPECT_FALSE(std::filesystem::exists(dir.path() / "ledger-delta.json"));
    EXPECT_FALSE(std::filesystem::exists(dir.path() / "pin-engine-proposals.json"));
}
