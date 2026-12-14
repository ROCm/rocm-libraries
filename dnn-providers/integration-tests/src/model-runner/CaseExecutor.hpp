// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "harness/bundle/OutputDump.hpp"
#include "model-runner/EngineConfig.hpp"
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

// The step after which a probe run stops. A probe fills no input data and runs no kernel and no
// oracle.
enum class ProbeStage
{
    None,
    // Stop when the engine is in the ranked list.
    Ranking,
    // Stop when the engine has built its plan.
    Plan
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
    ProbeStage probe = ProbeStage::None;
};

// The facts of one executed case.
struct CaseOutcome
{
    enum class DeclineStage
    {
        None,
        Ranking,
        PlanBuild
    };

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
    DeclineStage declineStage = DeclineStage::None;
    // A probe run accepted the case and stopped before input data.
    bool probed = false;
    bool engineRan = false;
    bool engineErrored = false;
    std::string engineError;
    Oracle oracle = Oracle::NotRun;
    std::string oracleMessage;
    // Why the case does not fit the memory of the machine, or the launch limit of the GPU
    // reference. Empty when it fits.
    std::string capacityProblem;
    // True when at least one output was compared.
    bool compared = false;
    std::vector<std::string> mismatches;
    bool harnessError = false;
    std::string harnessMessage;
    // What the run wrote to the tensor dump; the root is empty when HIPDNN_TEST_DUMP_DIR is unset.
    bundle::OutputDumpSink dump;
};

// Runs cases of one model against one engine and one oracle. Construct it once per run: it
// loads the plugin, creates the handle and keeps the reference executors.
class CaseExecutor
{
public:
    // `config` must outlive the executor. Throws std::runtime_error when the plugin, the engine
    // or the TOML cannot be loaded.
    CaseExecutor(const Model& model,
                 const EngineConfig& config,
                 const std::filesystem::path& modelDir,
                 ExecutorOptions options);
    ~CaseExecutor();

    CaseExecutor(const CaseExecutor&) = delete;
    CaseExecutor& operator=(const CaseExecutor&) = delete;
    CaseExecutor(CaseExecutor&&) = delete;
    CaseExecutor& operator=(CaseExecutor&&) = delete;

    // `name` is the case name; the TOML tolerance and validator filters match it. The tolerance
    // entries of the EngineConfig are matched on `c`, the architecture and the platform.
    // `pinFill` holds the input ranges that a pin gives itself, by tensor id; `key` is the key
    // of the case with them (caseKeyOf with the same `pinFill`).
    CaseOutcome
        run(const Case& c, std::uint64_t key, const std::string& name, const FillRecipes& pinFill);

    // The GPU architecture name of device 0, for example gfx942.
    const std::string& gpuArch() const;

private:
    struct State;
    const Model& _model;
    const EngineConfig& _config;
    std::unique_ptr<State> _state;
};

// The GPU architecture name of device 0, for example gfx942; "unknown" when HIP cannot tell.
std::string currentGpuArch();

// The product name that HIP reports for device 0, for example "AMD Instinct MI300X"; "unknown"
// when HIP cannot tell.
std::string currentGpuName();

// The data seed of a case: the same case key and run seed give the same input data.
std::uint32_t caseDataSeed(std::uint64_t key, std::uint64_t dataSeed);

} // namespace hipdnn_integration_tests::model_runner
