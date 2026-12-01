// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "model-runner/Fuzz.hpp"
#include "model-runner/GraphTemplate.hpp"
#include "model-runner/Model.hpp"
#include "model-runner/OpHooks.hpp"

namespace hipdnn_integration_tests::model_runner
{

enum class OracleKind
{
    Gpu,
    Cpu
};

struct ExecutorOptions
{
    // An engine name, or GPU_REF to run the GPU reference as the engine under test.
    std::string engine;
    // The plugin that holds the engine; empty for GPU_REF.
    std::filesystem::path testArticle;
    // The engine TOML; empty for none.
    std::filesystem::path testConfig;
    OracleKind oracle = OracleKind::Gpu;
    // With the CPU oracle, a case whose tensors hold more elements than this is not checked.
    std::uint64_t cpuOracleMaxElements = 16777216;
    std::uint64_t dataSeed = 0;
    // With NanInf, matching non-finite output elements count as equal.
    DataMode dataMode = DataMode::Normal;
    // With NanInf, each one-element floating-point input also gets one non-finite value.
    bool nanInfOneElement = false;
    bool validate = true;
};

// The facts of one executed case.
struct CaseOutcome
{
    enum class Oracle
    {
        NotRun,
        Ran,
        Unsupported,
        OverSizeLimit,
        Error
    };

    bool graphBuilt = false;
    std::string graphError;
    bool validateRefused = false;
    std::string validateError;
    bool accepted = false;
    std::string declineReason;
    // The engine built a plan and then declined at execute time.
    bool declinedAtExecute = false;
    bool engineRan = false;
    bool engineErrored = false;
    std::string engineError;
    Oracle oracle = Oracle::NotRun;
    std::string oracleMessage;
    // True when at least one output was compared.
    bool compared = false;
    std::vector<std::string> mismatches;
    bool harnessError = false;
    std::string harnessMessage;
};

// Runs cases of one model against one engine and one oracle. Construct it once per run: it
// loads the plugin, creates the handle and keeps the reference executors.
class CaseExecutor
{
public:
    // Throws std::runtime_error when the plugin, the engine or the TOML cannot be loaded.
    CaseExecutor(const Model& model,
                 const std::filesystem::path& modelDir,
                 ExecutorOptions options);
    ~CaseExecutor();

    CaseExecutor(const CaseExecutor&) = delete;
    CaseExecutor& operator=(const CaseExecutor&) = delete;
    CaseExecutor(CaseExecutor&&) = delete;
    CaseExecutor& operator=(CaseExecutor&&) = delete;

    // `name` is the case name; the TOML tolerance and validator filters match it.
    CaseOutcome run(const Case& c, std::uint64_t key, const std::string& name);

    // The GPU architecture name of device 0, for example gfx942.
    const std::string& gpuArch() const;

private:
    struct State;
    const Model& _model;
    std::unique_ptr<State> _state;
};

// The data seed of a case: the same case key and run seed give the same input data.
std::uint32_t caseDataSeed(std::uint64_t key, std::uint64_t dataSeed);

} // namespace hipdnn_integration_tests::model_runner
