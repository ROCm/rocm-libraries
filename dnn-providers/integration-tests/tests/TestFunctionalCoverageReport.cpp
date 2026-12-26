// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include <fstream>
#include <sstream>

#include <hipdnn_test_sdk/utilities/ScopedEnvironmentVariableSetter.hpp>
#include <hipdnn_test_sdk/utilities/ScratchDirectory.hpp>
#include <nlohmann/json.hpp>

#include "harness/FunctionalCoverageReport.hpp"

using hipdnn_integration_tests::buildFunctionalCoverageReport;
using hipdnn_integration_tests::exportFunctionalCoverageReport;
using hipdnn_integration_tests::FunctionalCoverageDestination;
using hipdnn_integration_tests::FunctionalCoverageReport;
using hipdnn_integration_tests::FunctionalCoverageTargetKind;
using hipdnn_integration_tests::resolveFunctionalCoverageDestination;
using hipdnn_integration_tests::sanitizeEngineFilenameToken;
using hipdnn_integration_tests::writeFunctionalCoverageReport;

// NOLINTBEGIN(readability-identifier-naming)

namespace
{

nlohmann::json readJson(const std::filesystem::path& path)
{
    std::ifstream input(path);
    return nlohmann::json::parse(input);
}

} // namespace

// Explicit CLI file/directory wins over HIPDNN_TEST_OUTPUT_DIR, and without either
// nothing is written so local runs stay untouched.
TEST(TestFunctionalCoverageReport, DestinationPrefersCliFileOrDirectoryOverEnvironment)
{
    const auto scratch
        = hipdnn_test_sdk::utilities::claimScratchDirectory("functional_coverage_dest");
    const auto existingDir = scratch.path() / "existing_dir";
    std::filesystem::create_directories(existingDir);

    {
        const hipdnn_test_sdk::utilities::ScopedEnvironmentVariableSetter guard(
            "HIPDNN_TEST_OUTPUT_DIR", "");
        EXPECT_FALSE(resolveFunctionalCoverageDestination(std::nullopt).has_value());
    }

    const hipdnn_test_sdk::utilities::ScopedEnvironmentVariableSetter guard(
        "HIPDNN_TEST_OUTPUT_DIR", "/from/env");

    const auto fromEnv = resolveFunctionalCoverageDestination(std::nullopt);
    ASSERT_TRUE(fromEnv.has_value());
    EXPECT_EQ(fromEnv->kind, FunctionalCoverageTargetKind::DIRECTORY);
    EXPECT_EQ(fromEnv->path, std::filesystem::path("/from/env"));

    const auto cliFile
        = resolveFunctionalCoverageDestination((scratch.path() / "custom_summary.json").string());
    ASSERT_TRUE(cliFile.has_value());
    EXPECT_EQ(cliFile->kind, FunctionalCoverageTargetKind::EXACT_FILE);
    EXPECT_EQ(cliFile->path, scratch.path() / "custom_summary.json");

    const auto cliTrailingSlash
        = resolveFunctionalCoverageDestination((scratch.path() / "new_dir").string() + "/");
    ASSERT_TRUE(cliTrailingSlash.has_value());
    EXPECT_EQ(cliTrailingSlash->kind, FunctionalCoverageTargetKind::DIRECTORY);

    const auto cliExistingDir = resolveFunctionalCoverageDestination(existingDir.string());
    ASSERT_TRUE(cliExistingDir.has_value());
    EXPECT_EQ(cliExistingDir->kind, FunctionalCoverageTargetKind::DIRECTORY);
    EXPECT_EQ(cliExistingDir->path, existingDir);
}

TEST(TestFunctionalCoverageReport, ExactFileWritesCallerChosenPathWithoutHardcodedName)
{
    const auto scratch
        = hipdnn_test_sdk::utilities::claimScratchDirectory("functional_coverage_file");
    const auto targetPath = scratch.path() / "nested" / "my_custom_coverage.json";
    const FunctionalCoverageDestination dest{FunctionalCoverageTargetKind::EXACT_FILE, targetPath};

    const auto written = writeFunctionalCoverageReport(
        dest, nlohmann::json{{"run", 1}}, "hipkernel:StandalonePointwise");
    EXPECT_EQ(written, targetPath);
    EXPECT_EQ(readJson(targetPath), nlohmann::json({{"run", 1}}));

    writeFunctionalCoverageReport(
        dest, nlohmann::json{{"run", 2}}, "hipkernel:StandalonePointwise");
    EXPECT_EQ(readJson(targetPath), nlohmann::json({{"run", 2}}));
}

// Several engines (and retries) share HIPDNN_TEST_OUTPUT_DIR in one CI shard; each
// call reserves a flat, engine-labeled file without wrapper folders or overwrites.
TEST(TestFunctionalCoverageReport, DirectoryWritesFlatEngineLabeledFilesWithoutOverwriting)
{
    EXPECT_EQ(sanitizeEngineFilenameToken("hipkernel:StandalonePointwise"),
              "hipkernel_StandalonePointwise");
    EXPECT_EQ(sanitizeEngineFilenameToken("../evil//name.."), "evil_name");
    EXPECT_EQ(sanitizeEngineFilenameToken(""), "");

    const auto scratch
        = hipdnn_test_sdk::utilities::claimScratchDirectory("functional_coverage_dir");
    const auto outDir = scratch.path() / "outputs";
    const FunctionalCoverageDestination dest{FunctionalCoverageTargetKind::DIRECTORY, outDir};

    const auto firstPath = writeFunctionalCoverageReport(
        dest, nlohmann::json{{"seq", 1}}, "hipkernel:StandalonePointwise");
    const auto secondPath = writeFunctionalCoverageReport(dest, nlohmann::json{{"seq", 2}}, "");

    EXPECT_NE(firstPath, secondPath);
    EXPECT_EQ(firstPath.parent_path(), outDir);
    EXPECT_EQ(secondPath.parent_path(), outDir);
    EXPECT_EQ(
        firstPath.filename().string().find("functional_coverage-hipkernel_StandalonePointwise-"),
        0U);
    EXPECT_EQ(secondPath.filename().string().find("functional_coverage-"), 0U);
    EXPECT_EQ(secondPath.filename().string().find("--"), std::string::npos);
    EXPECT_EQ(firstPath.extension(), ".json");
    EXPECT_EQ(readJson(firstPath), nlohmann::json({{"seq", 1}}));
    EXPECT_EQ(readJson(secondPath), nlohmann::json({{"seq", 2}}));
}

// A full disk or bad path must warn on stderr and never throw out of main()'s teardown.
TEST(TestFunctionalCoverageReport, UnwritableDestinationWarnsInsteadOfThrowing)
{
    const auto scratch
        = hipdnn_test_sdk::utilities::claimScratchDirectory("functional_coverage_bad");
    const auto regularFile = scratch.path() / "blocking_file";
    std::ofstream(regularFile).put('x');

    for(const auto kind :
        {FunctionalCoverageTargetKind::DIRECTORY, FunctionalCoverageTargetKind::EXACT_FILE})
    {
        const auto badTarget = kind == FunctionalCoverageTargetKind::DIRECTORY
                                   ? regularFile
                                   : (regularFile / "child.json");
        std::ostringstream diag;
        EXPECT_FALSE(exportFunctionalCoverageReport(
            FunctionalCoverageDestination{kind, badTarget}, FunctionalCoverageReport{}, diag));
        EXPECT_NE(diag.str().find("WARNING: could not write functional coverage report"),
                  std::string::npos)
            << diag.str();
    }
}

// graph_capture and support_claim_summary mirror the terminal: absent when the run
// did not print them, so a consumer can tell "not measured" from "all zero".
TEST(TestFunctionalCoverageReport, OptionalSectionsAppearOnlyWhenTheRunProducedThem)
{
    FunctionalCoverageReport report;
    report.passed = 3;
    report.verifiers.rejected = 2;
    const auto bare = buildFunctionalCoverageReport(report);
    EXPECT_FALSE(bare.contains("graph_capture"));
    EXPECT_FALSE(bare.contains("support_claim_summary"));
    EXPECT_EQ(bare["test_coverage"]["passed"], 3);
    EXPECT_EQ(bare["verified_by"]["rejected"], 2);

    report.captures = hipdnn_integration_tests::CaptureTally::Counts{};
    report.captures->replayed = 4;
    report.captures->allocated = 1;
    report.supportClaimSummary = nlohmann::json{{"claim_failures", nlohmann::json::array()}};
    const auto full = buildFunctionalCoverageReport(report);
    EXPECT_EQ(full["graph_capture"]["replayed"], 4);
    EXPECT_EQ(full["graph_capture"]["allocated"], 1);
    EXPECT_EQ(full["support_claim_summary"], *report.supportClaimSummary);
}

// NOLINTEND(readability-identifier-naming)
