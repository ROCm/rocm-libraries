// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "harness/FunctionalCoverageReport.hpp"

#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <system_error>

#ifndef _WIN32
#include <fcntl.h>
#include <unistd.h>
#endif

#include <hipdnn_data_sdk/utilities/PlatformUtils.hpp>

namespace hipdnn_integration_tests
{

namespace
{

constexpr size_t MAX_ENGINE_TOKEN_LEN = 80;
constexpr int MAX_ATTEMPTS = 1000;

bool isSafeEngineChar(char ch) noexcept
{
    return (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') || (ch >= '0' && ch <= '9')
           || ch == '-' || ch == '_' || ch == '.';
}

enum class ExclusiveWriteStatus
{
    WRITTEN,
    ALREADY_EXISTS,
};

ExclusiveWriteStatus tryWriteExclusiveFile(const std::filesystem::path& path,
                                           const std::string& serialized)
{
    std::FILE* rawFile = nullptr;
#ifdef _WIN32
    const errno_t openErr = ::_wfopen_s(&rawFile, path.c_str(), L"wbx");
    if(openErr == EEXIST)
    {
        return ExclusiveWriteStatus::ALREADY_EXISTS;
    }
    if(openErr != 0 || rawFile == nullptr)
    {
        throw std::runtime_error("failed to create " + path.string() + " (errno "
                                 + std::to_string(openErr) + ")");
    }
#else
    const int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0666);
    if(fd < 0)
    {
        const int openErr = errno;
        if(openErr == EEXIST)
        {
            return ExclusiveWriteStatus::ALREADY_EXISTS;
        }
        throw std::runtime_error("failed to create " + path.string() + ": "
                                 + std::strerror(openErr));
    }
    rawFile = ::fdopen(fd, "wb");
    if(rawFile == nullptr)
    {
        const int fdErr = errno;
        ::close(fd);
        std::error_code removeEc;
        std::filesystem::remove(path, removeEc);
        throw std::runtime_error("fdopen failed for " + path.string() + ": "
                                 + std::strerror(fdErr));
    }
#endif

    const size_t written = std::fwrite(serialized.data(), 1, serialized.size(), rawFile);
    const int closeRc = std::fclose(rawFile);
    if(written != serialized.size() || closeRc != 0)
    {
        std::error_code removeEc;
        std::filesystem::remove(path, removeEc);
        throw std::runtime_error("failed writing functional coverage report to " + path.string());
    }
    return ExclusiveWriteStatus::WRITTEN;
}

std::string serializeReportJson(const nlohmann::json& document)
{
    // A support-claim query message is backend text with no UTF-8 promise;
    // replace a bad byte rather than lose the report.
    return document.dump(2, ' ', false, nlohmann::json::error_handler_t::replace) + '\n';
}

} // namespace

std::string sanitizeEngineFilenameToken(std::string_view engine)
{
    std::string token;
    token.reserve(engine.size());
    bool lastWasUnderscore = true;
    for(const char ch : engine)
    {
        if(isSafeEngineChar(ch) && ch != '_')
        {
            token.push_back(ch);
            lastWasUnderscore = false;
            if(token.size() >= MAX_ENGINE_TOKEN_LEN)
            {
                break;
            }
            continue;
        }
        if(!lastWasUnderscore)
        {
            token.push_back('_');
            lastWasUnderscore = true;
            if(token.size() >= MAX_ENGINE_TOKEN_LEN)
            {
                break;
            }
        }
    }
    while(!token.empty() && (token.front() == '_' || token.front() == '.'))
    {
        token.erase(token.begin());
    }
    while(!token.empty() && (token.back() == '_' || token.back() == '.'))
    {
        token.pop_back();
    }
    return token;
}

std::optional<FunctionalCoverageDestination>
    resolveFunctionalCoverageDestination(const std::optional<std::string>& cliValue)
{
    if(cliValue.has_value())
    {
        if(cliValue->empty())
        {
            return std::nullopt;
        }
        const char lastChar = cliValue->back();
        const bool trailingSeparator = (lastChar == '/' || lastChar == '\\');
        std::filesystem::path candidate(*cliValue);
        std::error_code ec;
        const bool existingDir = std::filesystem::is_directory(candidate, ec) && !ec;
        if(trailingSeparator || existingDir)
        {
            return FunctionalCoverageDestination{FunctionalCoverageTargetKind::DIRECTORY,
                                                 std::move(candidate)};
        }
        return FunctionalCoverageDestination{FunctionalCoverageTargetKind::EXACT_FILE,
                                             std::move(candidate)};
    }

    const std::string envDir = hipdnn_data_sdk::utilities::getEnv("HIPDNN_TEST_OUTPUT_DIR");
    if(envDir.empty())
    {
        return std::nullopt;
    }
    return FunctionalCoverageDestination{FunctionalCoverageTargetKind::DIRECTORY,
                                         std::filesystem::path(envDir)};
}

nlohmann::json buildFunctionalCoverageReport(const FunctionalCoverageReport& report)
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

std::filesystem::path
    writeFunctionalCoverageReport(const FunctionalCoverageDestination& destination,
                                  const nlohmann::json& document,
                                  std::string_view engine)
{
    const std::string serialized = serializeReportJson(document);

    if(destination.kind == FunctionalCoverageTargetKind::EXACT_FILE)
    {
        if(destination.path.has_parent_path() && !destination.path.parent_path().empty())
        {
            std::filesystem::create_directories(destination.path.parent_path());
        }
        std::ofstream output;
        output.exceptions(std::ios::failbit | std::ios::badbit);
        output.open(destination.path, std::ios::out | std::ios::trunc | std::ios::binary);
        output.write(serialized.data(), static_cast<std::streamsize>(serialized.size()));
        output.close();
        return destination.path;
    }

    std::filesystem::create_directories(destination.path);
    const auto millis = std::chrono::duration_cast<std::chrono::milliseconds>(
                            std::chrono::system_clock::now().time_since_epoch())
                            .count();
    const std::string engineToken = sanitizeEngineFilenameToken(engine);
    const std::string stem
        = engineToken.empty() ? "functional_coverage" : ("functional_coverage-" + engineToken);

    for(int attempt = 0; attempt < MAX_ATTEMPTS; ++attempt)
    {
        const auto candidate
            = destination.path
              / (stem + "-" + std::to_string(millis) + "-" + std::to_string(attempt) + ".json");
        if(tryWriteExclusiveFile(candidate, serialized) == ExclusiveWriteStatus::WRITTEN)
        {
            return candidate;
        }
    }
    throw std::runtime_error("no free functional_coverage-*.json slot under "
                             + destination.path.string());
}

bool exportFunctionalCoverageReport(const FunctionalCoverageDestination& destination,
                                    const FunctionalCoverageReport& report,
                                    std::ostream& diag) noexcept
{
    try
    {
        const auto path = writeFunctionalCoverageReport(
            destination, buildFunctionalCoverageReport(report), report.run.engine);
        diag << "Functional coverage report: " << path.string() << '\n';
        return true;
    }
    catch(const std::exception& e)
    {
        diag << "WARNING: could not write functional coverage report to "
                    + destination.path.string()
             << ": " << e.what() << '\n';
    }
    catch(...)
    {
        diag << "WARNING: could not write functional coverage report to "
                    + destination.path.string()
             << '\n';
    }
    return false;
}

} // namespace hipdnn_integration_tests
