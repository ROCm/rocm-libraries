// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>

#include <hipdnn_data_sdk/utilities/PlatformUtils.hpp>
#include <hipdnn_test_sdk/utilities/ScratchDirectory.hpp>

#include "model-runner/Ledger.hpp"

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
