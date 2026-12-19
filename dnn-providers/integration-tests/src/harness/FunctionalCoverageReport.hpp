// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <filesystem>
#include <optional>
#include <ostream>
#include <string>
#include <string_view>

#include <nlohmann/json.hpp>

#include "harness/CaptureReport.hpp"
#include "harness/bundle/SupportClaimReport.hpp"
#include "harness/bundle/VerifierTally.hpp"

namespace hipdnn_integration_tests
{

enum class FunctionalCoverageTargetKind
{
    EXACT_FILE,
    DIRECTORY,
};

struct FunctionalCoverageDestination
{
    FunctionalCoverageTargetKind kind = FunctionalCoverageTargetKind::DIRECTORY;
    std::filesystem::path path;
};

/// The end-of-run functional coverage and support-claim summaries (TEST COVERAGE SUMMARY,
/// Verified by, Graph capture, and SUPPORT CLAIM SUMMARY) as one machine-readable JSON
/// document, distinct from line/branch code coverage.
struct FunctionalCoverageReport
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

nlohmann::json buildFunctionalCoverageReport(const FunctionalCoverageReport& report);

/// Sanitize an engine name into a safe single filename token (or empty when unnamed).
std::string sanitizeEngineFilenameToken(std::string_view engine);

/// Resolve where to write the functional coverage JSON:
/// - Explicit `--functional-coverage-out <path>` wins: if `<path>` ends with `/` or `\`
///   or names an existing directory, it is treated as `DIRECTORY`; otherwise `EXACT_FILE`.
/// - Otherwise `HIPDNN_TEST_OUTPUT_DIR`, when non-empty, selects a `DIRECTORY`.
/// - Otherwise `std::nullopt` (write nothing).
std::optional<FunctionalCoverageDestination>
    resolveFunctionalCoverageDestination(const std::optional<std::string>& cliValue);

/// Write `document` to `destination`:
/// - `EXACT_FILE`: writes `destination.path` directly (creating parent directories if needed).
/// - `DIRECTORY`: atomically reserves a flat file
///   `functional_coverage[-<engine>]-<epoch-ms>-<n>.json` inside `destination.path` so
///   concurrent processes and retries in one CI job never overwrite each other.
/// Throws on any I/O failure.
std::filesystem::path
    writeFunctionalCoverageReport(const FunctionalCoverageDestination& destination,
                                  const nlohmann::json& document,
                                  std::string_view engine = {});

/// Non-throwing wrapper for the end of `main()`: logs the written path or a warning on
/// `diag` and never alters the test binary's exit code.
bool exportFunctionalCoverageReport(const FunctionalCoverageDestination& destination,
                                    const FunctionalCoverageReport& report,
                                    std::ostream& diag) noexcept;

} // namespace hipdnn_integration_tests
