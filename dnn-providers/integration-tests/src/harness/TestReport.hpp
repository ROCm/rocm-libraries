// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <filesystem>
#include <optional>
#include <ostream>
#include <string>

#include <nlohmann/json.hpp>

#include "harness/CaptureReport.hpp"
#include "harness/bundle/SupportClaimReport.hpp"
#include "harness/bundle/VerifierTally.hpp"

namespace hipdnn_integration_tests
{

/// The end-of-run summaries (TEST COVERAGE SUMMARY, Verified by, Graph capture and
/// the support-claim summary) as one machine-readable document, so CI can keep them
/// without scraping the log. main() writes it when --report-dir or
/// HIPDNN_TEST_REPORT_DIR names a directory.
struct TestReport
{
    bundle::SupportClaimRunContext run;
    std::string gtestFilter;
    int exitCode = 0;
    int total = 0;
    int passed = 0;
    int skipped = 0;
    int failed = 0;
    bundle::VerifierTally::Counts verifiers;
    // Present only for a --graph-capture or --graph-capture-first-execute run, as the terminal line is.
    std::optional<CaptureTally::Counts> captures;
    // Present only when the run printed a support-claim summary.
    std::optional<nlohmann::json> supportClaimSummary;
};

nlohmann::json buildTestReport(const TestReport& report);

/// The directory to write the report under: the --report-dir value wins, then
/// HIPDNN_TEST_REPORT_DIR. Empty when neither is set, and then no report is written.
std::filesystem::path resolveReportDir(const std::optional<std::filesystem::path>& cliValue);

/// Writes `document` as report.json in a new hipdnn-<epoch ms>-<n> directory under
/// `outputDir`. Every call gets its own directory, so repeated invocations in one
/// test job never overwrite each other. Throws on any I/O failure.
std::filesystem::path writeTestReport(const std::filesystem::path& outputDir,
                                      const nlohmann::json& document);

/// buildTestReport() and writeTestReport() for the end of main(): the report is an
/// extra copy of what the run already printed, so failing to write it is reported on
/// `diag` and never changes the run's result. Returns whether the report was written.
bool exportTestReport(const std::filesystem::path& outputDir,
                      const TestReport& report,
                      std::ostream& diag) noexcept;

} // namespace hipdnn_integration_tests
