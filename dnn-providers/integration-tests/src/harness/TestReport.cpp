// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "harness/TestReport.hpp"

#include <chrono>
#include <fstream>
#include <stdexcept>

#include <hipdnn_data_sdk/utilities/PlatformUtils.hpp>

namespace hipdnn_integration_tests
{

std::filesystem::path resolveReportDir(const std::optional<std::filesystem::path>& cliValue)
{
    if(cliValue.has_value())
    {
        return *cliValue;
    }
    return hipdnn_data_sdk::utilities::getEnv("HIPDNN_TEST_REPORT_DIR");
}

nlohmann::json buildTestReport(const TestReport& report)
{
    nlohmann::json document = {{"schema_version", 1},
                               {"run",
                                {{"engine", report.run.engine},
                                 {"arch", report.run.arch},
                                 {"platform", report.run.platform},
                                 {"gtest_filter", report.gtestFilter}}},
                               {"exit_code", report.exitCode},
                               {"test_coverage",
                                {{"total", report.total},
                                 {"passed", report.passed},
                                 {"skipped", report.skipped},
                                 {"failed", report.failed}}},
                               {"verified_by",
                                {{"golden", report.verifiers.golden},
                                 {"gpu_ref", report.verifiers.gpuReference},
                                 {"cpu_ref", report.verifiers.cpuReference},
                                 {"rejected", report.verifiers.rejected},
                                 {"none", report.verifiers.none}}}};
    if(report.captures.has_value())
    {
        document["graph_capture"] = {{"replayed", report.captures->replayed},
                                     {"mismatch", report.captures->mismatch},
                                     {"declined", report.captures->declined},
                                     {"failed", report.captures->failed},
                                     {"allocated", report.captures->allocated}};
    }
    if(report.supportClaimSummary.has_value())
    {
        document["support_claim_summary"] = *report.supportClaimSummary;
    }
    return document;
}

std::filesystem::path writeTestReport(const std::filesystem::path& outputDir,
                                      const nlohmann::json& document)
{
    std::filesystem::create_directories(outputDir);
    const auto millis = std::chrono::duration_cast<std::chrono::milliseconds>(
                            std::chrono::system_clock::now().time_since_epoch())
                            .count();
    constexpr int MAX_ATTEMPTS = 1000;
    for(int attempt = 0; attempt < MAX_ATTEMPTS; ++attempt)
    {
        // create_directory() is the reservation: it fails when another process (or
        // an earlier call this millisecond) already took the name.
        const auto directory
            = outputDir / ("hipdnn-" + std::to_string(millis) + "-" + std::to_string(attempt));
        if(!std::filesystem::create_directory(directory))
        {
            continue;
        }
        const auto path = directory / "report.json";
        std::ofstream output;
        output.exceptions(std::ios::failbit | std::ios::badbit);
        output.open(path);
        // A support-claim query message is backend text with no UTF-8 promise;
        // replace a bad byte rather than lose the report.
        output << document.dump(2, ' ', false, nlohmann::json::error_handler_t::replace) << '\n';
        output.close();
        return path;
    }
    throw std::runtime_error("no free hipdnn-* report directory under " + outputDir.string());
}

bool exportTestReport(const std::filesystem::path& outputDir,
                      const TestReport& report,
                      std::ostream& diag) noexcept
{
    try
    {
        const auto path = writeTestReport(outputDir, buildTestReport(report));
        diag << "Test report: " << path.string() << '\n';
        return true;
    }
    catch(const std::exception& e)
    {
        diag << "WARNING: could not write the test report under " << outputDir.string() << ": "
             << e.what() << '\n';
    }
    catch(...)
    {
        diag << "WARNING: could not write the test report under " << outputDir.string() << '\n';
    }
    return false;
}

} // namespace hipdnn_integration_tests
