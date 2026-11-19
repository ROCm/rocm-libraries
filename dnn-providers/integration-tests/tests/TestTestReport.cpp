// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include <fstream>
#include <sstream>

#include <hipdnn_test_sdk/utilities/ScopedEnvironmentVariableSetter.hpp>
#include <hipdnn_test_sdk/utilities/ScratchDirectory.hpp>
#include <nlohmann/json.hpp>

#include "harness/TestReport.hpp"

using hipdnn_integration_tests::buildTestReport;
using hipdnn_integration_tests::exportTestReport;
using hipdnn_integration_tests::resolveReportDir;
using hipdnn_integration_tests::TestReport;
using hipdnn_integration_tests::writeTestReport;

// NOLINTBEGIN(readability-identifier-naming)

namespace
{

nlohmann::json readJson(const std::filesystem::path& path)
{
    std::ifstream file(path);
    return nlohmann::json::parse(file);
}

} // namespace

// The flag wins over the variable CI sets, and without either the run writes no
// report at all (an empty path), so local runs stay as they were.
TEST(TestTestReport, ReportDirPrefersFlagThenEnvironment)
{
    {
        const hipdnn_test_sdk::utilities::ScopedEnvironmentVariableSetter guard(
            "HIPDNN_TEST_REPORT_DIR");
        EXPECT_TRUE(resolveReportDir(std::nullopt).empty());
    }
    const hipdnn_test_sdk::utilities::ScopedEnvironmentVariableSetter guard(
        "HIPDNN_TEST_REPORT_DIR", "/from/env");
    EXPECT_EQ(resolveReportDir(std::nullopt), std::filesystem::path("/from/env"));
    EXPECT_EQ(resolveReportDir(std::filesystem::path("/from/flag")),
              std::filesystem::path("/from/flag"));
}

// Several engines (and retries) share one report directory in a CI job; the
// uploader keeps whatever is there, so a second run must not replace the first.
TEST(TestTestReport, RepeatedWritesKeepEveryReport)
{
    const auto scratch = hipdnn_test_sdk::utilities::claimScratchDirectory("test_report");
    const auto root = scratch.path() / "outputs"; // created by the first write
    const nlohmann::json first = {{"exit_code", 1}};
    const nlohmann::json second = {{"exit_code", 0}};

    const auto firstPath = writeTestReport(root, first);
    const auto secondPath = writeTestReport(root, second);

    EXPECT_NE(firstPath.parent_path(), secondPath.parent_path());
    EXPECT_EQ(firstPath.parent_path().parent_path(), root);
    EXPECT_EQ(secondPath.parent_path().parent_path(), root);
    EXPECT_EQ(readJson(firstPath), first);
    EXPECT_EQ(readJson(secondPath), second);
}

// The report is a copy of what the run printed. A full disk or a bad path must not
// throw out of main()'s summary code and turn a passing run red.
TEST(TestTestReport, UnwritableDirectoryWarnsInsteadOfThrowing)
{
    const auto scratch = hipdnn_test_sdk::utilities::claimScratchDirectory("test_report_bad");
    const auto notADirectory = scratch.path() / "file";
    std::ofstream(notADirectory) << "existing file";
    std::ostringstream diag;

    EXPECT_FALSE(exportTestReport(notADirectory, TestReport{}, diag));
    EXPECT_NE(diag.str().find("WARNING: could not write the test report"), std::string::npos)
        << diag.str();
}

// graph_capture and support_claim_summary mirror the terminal: absent when the run
// did not print them, so a consumer can tell "not measured" from "all zero".
TEST(TestTestReport, OptionalSectionsAppearOnlyWhenTheRunProducedThem)
{
    TestReport report;
    report.passed = 3;
    report.verifiers.rejected = 2;
    const auto bare = buildTestReport(report);
    EXPECT_FALSE(bare.contains("graph_capture"));
    EXPECT_FALSE(bare.contains("support_claim_summary"));
    EXPECT_EQ(bare["test_coverage"]["passed"], 3);
    EXPECT_EQ(bare["verified_by"]["rejected"], 2);

    report.captures = hipdnn_integration_tests::CaptureTally::Counts{};
    report.captures->replayed = 4;
    report.captures->allocated = 1;
    report.supportClaimSummary = nlohmann::json{{"claim_failures", nlohmann::json::array()}};
    const auto full = buildTestReport(report);
    EXPECT_EQ(full["graph_capture"]["replayed"], 4);
    EXPECT_EQ(full["graph_capture"]["allocated"], 1);
    EXPECT_EQ(full["support_claim_summary"], *report.supportClaimSummary);
}

// NOLINTEND(readability-identifier-naming)
