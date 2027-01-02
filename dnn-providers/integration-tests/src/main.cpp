// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <argparse.hpp>
#include <gtest/gtest.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <hipdnn_data_sdk/utilities/PlatformUtils.hpp>
#include <hipdnn_frontend.hpp>
#include <hipdnn_plugin_sdk/PluginLogging.hpp>
#include <hipdnn_test_sdk/utilities/HipErrorHandler.hpp>
#include <hipdnn_test_sdk/utilities/LogRecorder.hpp>
#include <iomanip>
#include <iostream>
#include <map>
#include <string>
#include <vector>

#include "common/PlatformUtils.hpp"
#include "common/Utilities.hpp"
#include "harness/ArchVerificationGate.hpp"
#include "harness/Benchmark.hpp"
#include "harness/Capture.hpp"
#include "harness/CaptureReport.hpp"
#include "harness/FunctionalCoverageReport.hpp"
#include "harness/SharedHandle.hpp"
#include "harness/SupportMatrixCollector.hpp"
#include "harness/TestConfig.hpp"
#include "harness/bundle/BundleRegistration.hpp"
#include "harness/bundle/HarnessPolicy.hpp"
#include "harness/bundle/LoadedEngineTable.hpp"
#include "harness/bundle/ProductionPolicy.hpp"
#include "harness/bundle/SupportClaimReport.hpp"
#include "harness/bundle/SupportClaimWriter.hpp"
#include "harness/bundle/SupportObservationLog.hpp"
#include "harness/bundle/UnverifiableBundleReport.hpp"
#include "harness/bundle/VerifierTally.hpp"

namespace
{

// Teardown for the shared handle and stream lives in main's scope, not at each
// return site. Deliberately *not* folded into getSharedHandle()'s static: that
// would defer hipdnnDestroy to static-destruction time, whose order against the
// HIP runtime's own statics is unspecified.
class HandleGuard
{
public:
    explicit HandleGuard(hipdnnHandle_t handle)
        : _handle(handle)
    {
    }

    HandleGuard(const HandleGuard&) = delete;
    HandleGuard& operator=(const HandleGuard&) = delete;
    HandleGuard(HandleGuard&&) = delete;
    HandleGuard& operator=(HandleGuard&&) = delete;

    ~HandleGuard()
    {
        static_cast<void>(hipdnnDestroy(_handle));
    }

private:
    hipdnnHandle_t _handle;
};

class StreamGuard
{
public:
    explicit StreamGuard(hipStream_t stream)
        : _stream(stream)
    {
    }

    StreamGuard(const StreamGuard&) = delete;
    StreamGuard& operator=(const StreamGuard&) = delete;
    StreamGuard(StreamGuard&&) = delete;
    StreamGuard& operator=(StreamGuard&&) = delete;

    ~StreamGuard()
    {
        static_cast<void>(hipStreamDestroy(_stream));
    }

private:
    hipStream_t _stream;
};

} // namespace

int main(int argc, char** argv) noexcept
{
    try
    {
        // Parse and validate custom CLI arguments before checking HIP devices so
        // pure CLI-argument refusals and --help exit cleanly on host-only runners
        // without invoking HIP.
        // Parse custom arguments before InitGoogleTest to avoid unknown flag warnings
        argparse::ArgumentParser parser(
            "hipdnn_integration_tests", "", argparse::default_arguments::help);
        parser.add_argument("--ta", "--test-article")
            .help("Full path to the hipdnn engine plugin .so to test. "
                  "Omit to use hipDNN's default plugin discovery.");
        parser.add_argument("--te", "--test-engine")
            .help("Engine name to test against (e.g., MIOPEN_ENGINE). "
                  "Omit to let hipDNN select the engine.");
        parser.add_argument("--require-verified-on-arch")
            .help("Fail on the named base GPU architecture if no bundle has a numerical "
                  "oracle comparison, or if capture is enabled and no replay is verified.");
        parser.add_argument("--fail-on-unsupported")
            .default_value(false)
            .implicit_value(true)
            .help("FAIL instead of SKIP when no engine supports a graph");
        parser.add_argument("--skip-graph-validation")
            .default_value(false)
            .implicit_value(true)
            .help("PASS immediately after confirming engine support, without executing or "
                  "validating the graph. Bundles stop at the applicability rung and need "
                  "--test-engine; support claims are still enforced.");
        parser.add_argument("--tc", "--test-config")
            .help("Path to a TOML configuration file for per-test tolerance overrides.");
        parser.add_argument("--reference-executor")
            .help("Reference executor for validation: 'cpu' (default) or 'gpu'. "
                  "Can also be set via HIPDNN_TEST_REFERENCE_EXECUTOR env var.");
        parser.add_argument("--reference-compute")
            .help("Precision the reference executors compute in for nodes whose compute type is "
                  "a floating-point type narrower than float (half, bfloat16, fp8, fp6, fp4): "
                  "'float' (default; computed in float, the references being the oracle the "
                  "engines are compared against) or 'graph' (the node's own compute type). "
                  "Float, double, integer, boolean and unset compute types are never changed. "
                  "Can also be set via HIPDNN_TEST_REFERENCE_COMPUTE env var.");
        parser.add_argument("--generate-support-matrix")
            .default_value(std::string("support_matrix.md"))
            .implicit_value(std::string("support_matrix.md"))
            .help("Generate a markdown support matrix file (default: support_matrix.md).");
        parser.add_argument("--no-bundles")
            .default_value(false)
            .implicit_value(true)
            .help("Disable bundle test registration, leaving only the C++ tests built "
                  "into this binary. Equivalent to HIPDNN_TEST_ALLOW_BUNDLES=0.");
        parser.add_argument("--gd", "--golden-data-dir")
            .help("Path to the integration test bundle data directory. "
                  "Defaults to <exe>/../lib/integration-test-bundles/. "
                  "Can also be set via HIPDNN_TEST_GOLDEN_DATA_DIR env var.");
        // --verification-mode governs BUNDLE tests (how the engine's output is
        // verified). It is independent of --reference-executor, which governs the
        // parameterized tests (which ref executor is exercised as the SUT).
        parser.add_argument("--vm", "--verification-mode")
            .help("How bundle engine output is verified: 'auto' (default; golden -> "
                  "GPU ref -> CPU ref -> fail), 'golden', 'gpu', or 'cpu'. Validating "
                  "golden data against a reference (no engine involved) is not a mode "
                  "here; run the hipdnn_golden_data_tests binary instead. Can also be "
                  "set via HIPDNN_TEST_VERIFICATION_MODE env var.");
        parser.add_argument("--validator")
            .help("Where outputs are compared: 'auto' (default; follow the reference -- "
                  "the device for a GPU reference, the host for a CPU reference or golden "
                  "data), 'cpu', or 'gpu'. Applies to bundle and C++ graph tests alike. "
                  "Can also be set via HIPDNN_TEST_VALIDATOR env var.");
        parser.add_argument("--capture-bundles")
            .help("Capture C++ graph tests as JSON bundles into the given directory. "
                  "Each test writes a {suite}/{case}/{case}.json + .meta.json pair.");
        parser.add_argument("--functional-coverage-out")
            .help("Also write the end-of-run coverage and support-claim summaries as JSON. "
                  "A directory (existing or trailing separator) receives "
                  "functional_coverage[-<engine>]-<epoch-ms>-<n>.json; otherwise the given "
                  "file path is written directly. When omitted, HIPDNN_TEST_OUTPUT_DIR "
                  "selects an output directory.");
        // On by default so that a lane which forgets to ask for it still gets it: the
        // failure this guards against is a sidecar quietly going stale, and a default
        // of off means every new engine has to remember to opt in before it is
        // protected. Passing it explicitly is still meaningful -- it is the difference
        // between "check if you can" and "check, and say so if you cannot", which is
        // what the --test-engine requirement below keys on.
        //
        // An optional value rather than a bare switch: a switch cannot be turned off,
        // and one takes no value, so "=false" would be split off, handed to GTest as a
        // stray argument, and leave enforcement on without a word.
        parser.add_argument("--enforce-support-claims")
            .default_value(true)
            .nargs(argparse::nargs_pattern::optional)
            .metavar("true|false")
            .action(hipdnn_integration_tests::bundle::parseEnforceClaimsValue)
            .help("Enforce engine support claims from .support.json sidecars (default). "
                  "A broken claim (engine no longer supports a claimed graph) becomes "
                  "a test FAIL instead of a silent SKIP. Passing this explicitly also "
                  "makes a missing --test-engine an error rather than a quiet "
                  "downgrade to reporting. Use --enforce-support-claims=false to "
                  "turn enforcement off: claims are still read and the summary is "
                  "still printed, but a broken claim is reported instead of failing "
                  "the test.");
        parser.add_argument("--write-support-claims")
            .default_value(false)
            .implicit_value(true)
            .help("Observe live engine support and write .support.json sidecars. "
                  "Requires --test-article and --golden-data-dir (mode B: all "
                  "engines, or mode C with --test-engine). Implies --allow-bundles, "
                  "since bundles are what carry the claims. Idempotent: no support "
                  "change = zero git diff. Run one at a time: concurrent "
                  "--write-support-claims runs against the same bundle tree race "
                  "on the sidecars and the last writer wins.");
        parser.add_argument("--benchmark-reference")
            .default_value(false)
            .implicit_value(true)
            .help("Measure each bundle test's reference preparation, CPU/GPU compute or "
                  "golden-output loading, and expected-output transfers, excluding engine "
                  "execution and comparison (both still run). Print per-test wall times and "
                  "reference_benchmark_* properties.");
        parser.add_argument("--benchmark")
            .default_value(false)
            .implicit_value(true)
            .help("After a test verifies the engine's outputs, time the same engine on "
                  "the same tensors with Graph::autotune() and print min/robust/mean/"
                  "stddev device time per test. The values are also written as "
                  "benchmark_* properties in --gtest_output files.");
        parser.add_argument("--benchmark-iterations")
            .scan<'i', int>()
            .help("Timed executions per test (default 20). Requires --benchmark.");
        parser.add_argument("--benchmark-warmup")
            .scan<'i', int>()
            .help("Untimed executions before timing (default 30). Requires --benchmark.");
        parser.add_argument("--graph-capture")
            .default_value(false)
            .implicit_value(true)
            .help("After a bundle test verifies the engine's outputs, capture the same "
                  "execution into a HIP graph on the handle's stream, replay it a few "
                  "times into reset outputs and verify the replayed outputs against the "
                  "same oracle. The captured plan has already executed once. The "
                  "capture does not stage a bundle's start_offsets: the eager run is "
                  "staged, but its capture and replays use aligned (unstaged) buffers. "
                  "Engines that do not report the SUPPORTS_GRAPH_CAPTURE behavior note "
                  "are skipped. Needs a GPU; cannot be combined with --benchmark or "
                  "--graph-capture-first-execute.");
        parser.add_argument("--graph-capture-first-execute")
            .default_value(false)
            .implicit_value(true)
            .help("Build a plan for the bundle's graph and capture its first execute (no "
                  "eager run beforehand) into a HIP graph in the Global stream capture "
                  "mode. That capture is the verified run: its replay supplies the "
                  "outputs the test is graded on. After verification, a fresh plan for "
                  "the same graph is captured in the ThreadLocal mode and in the Relaxed "
                  "mode, and each replay is verified against the same oracle. A change in "
                  "free device memory across execute() fails the test; the check reads "
                  "the whole device, so another process on the same GPU can fail it. The "
                  "three captures run in one process, so the free-memory check is "
                  "meaningful for the first capture that loads each kernel code object "
                  "in the process; the ThreadLocal and Relaxed captures verify "
                  "capturability and replay. This lane does not stage a bundle's "
                  "start_offsets: bundles that have them are captured on aligned "
                  "(unstaged) buffers. A decline or failure of the Global-mode "
                  "capture shows as a skipped or failed test. Engines that do not report "
                  "the SUPPORTS_GRAPH_CAPTURE behavior note are skipped. Needs a GPU; "
                  "cannot be combined with --graph-capture or --benchmark.");

        std::vector<std::string> remainingArgs;
        try
        {
            remainingArgs = parser.parse_known_args(argc, argv);
        }
        catch(const std::exception& e)
        {
            std::cerr << e.what() << '\n';
            std::cerr << parser;
            return 1;
        }

        // Parse --test-engine, --fail-on-unsupported, and --test-config arguments
        std::optional<std::string> engineName;
        if(parser.is_used("--test-engine"))
        {
            engineName = parser.get<std::string>("--test-engine");
        }
        std::optional<std::string> requireVerifiedOnArch;
        if(parser.is_used("--require-verified-on-arch"))
        {
            requireVerifiedOnArch = parser.get<std::string>("--require-verified-on-arch");
            if(hipdnn_integration_tests::bundle::baseArchToken(*requireVerifiedOnArch).empty())
            {
                std::cerr << "Error: --require-verified-on-arch requires a non-empty "
                             "architecture\n";
                return 1;
            }
        }
        const auto failOnUnsupported = parser.get<bool>("--fail-on-unsupported");
        const auto skipGraphValidation = parser.get<bool>("--skip-graph-validation");

        std::optional<std::filesystem::path> configPath;
        if(parser.is_used("--test-config"))
        {
            const auto configPathArg = parser.get<std::string>("--test-config");
            try
            {
                configPath = std::filesystem::canonical(configPathArg);
            }
            catch(const std::filesystem::filesystem_error&)
            {
                std::cerr << "Error: Config path does not exist: " << configPathArg << '\n';
                return 1;
            }
        }

        // Parse --reference-executor argument (case-insensitive)
        std::optional<hipdnn_integration_tests::ReferenceExecutorType> refExecType;
        if(parser.is_used("--reference-executor"))
        {
            auto val = parser.get<std::string>("--reference-executor");
            std::transform(val.begin(), val.end(), val.begin(), [](unsigned char c) {
                return static_cast<char>(std::tolower(c));
            });
            if(val == "gpu")
            {
                refExecType = hipdnn_integration_tests::ReferenceExecutorType::GPU;
            }
            else if(val == "cpu")
            {
                refExecType = hipdnn_integration_tests::ReferenceExecutorType::CPU;
            }
            else
            {
                std::cerr << "Error: --reference-executor must be 'cpu' or 'gpu'\n";
                return 1;
            }
        }

        // Parse --reference-compute (case-insensitive); invalid value -> exit 1.
        std::optional<hipdnn_test_sdk::utilities::ReferenceComputePolicy> refComputePolicy;
        if(parser.is_used("--reference-compute"))
        {
            refComputePolicy = hipdnn_test_sdk::utilities::parseReferenceComputePolicy(
                parser.get<std::string>("--reference-compute"));
            if(!refComputePolicy.has_value())
            {
                std::cerr << "Error: --reference-compute must be 'float' or 'graph'\n";
                return 1;
            }
        }

        // Bundles are on by default; --no-bundles is the explicit opt-out.
        // HIPDNN_TEST_ALLOW_BUNDLES (handled in TestConfig) overrides.
        const auto allowBundles = !parser.get<bool>("--no-bundles");

        std::optional<std::filesystem::path> goldenDataDir;
        if(parser.is_used("--golden-data-dir"))
        {
            goldenDataDir = parser.get<std::string>("--golden-data-dir");
            if(!std::filesystem::exists(*goldenDataDir))
            {
                std::cerr << "Error: --golden-data-dir path does not exist: " << *goldenDataDir
                          << "\n";
                return 1;
            }
            if(!std::filesystem::is_directory(*goldenDataDir))
            {
                std::cerr << "Error: --golden-data-dir is not a directory: " << *goldenDataDir
                          << "\n";
                return 1;
            }
        }

        // Parse --verification-mode (case-insensitive); invalid value -> exit 1.
        std::optional<hipdnn_integration_tests::VerificationMode> verificationMode;
        if(parser.is_used("--verification-mode"))
        {
            try
            {
                verificationMode = hipdnn_integration_tests::parseVerificationMode(
                    parser.get<std::string>("--verification-mode"));
            }
            catch(const std::exception& e)
            {
                std::cerr << "Error: " << e.what() << '\n';
                return 1;
            }
        }

        // Parse --validator (case-insensitive); invalid value -> exit 1.
        std::optional<hipdnn_integration_tests::ValidatorDevice> validator;
        if(parser.is_used("--validator"))
        {
            try
            {
                validator = hipdnn_integration_tests::parseValidatorDevice(
                    parser.get<std::string>("--validator"));
            }
            catch(const std::exception& e)
            {
                std::cerr << "Error: " << e.what() << '\n';
                return 1;
            }
        }

        // Parse --capture-bundles argument
        std::optional<std::filesystem::path> captureDir;
        if(parser.is_used("--capture-bundles"))
        {
            captureDir = parser.get<std::string>("--capture-bundles");
        }

        // Unset unless --functional-coverage-out or HIPDNN_TEST_OUTPUT_DIR requests output.
        const auto functionalCoverageDest
            = hipdnn_integration_tests::resolveFunctionalCoverageDestination(
                parser.is_used("--functional-coverage-out")
                    ? std::optional<std::string>(
                          parser.get<std::string>("--functional-coverage-out"))
                    : std::nullopt);

        // Parse --test-article argument and load explicit plugin if provided
        std::optional<std::filesystem::path> articlePath;
        if(parser.is_used("--test-article"))
        {
            // Validate and canonicalize article path (resolves relative paths)
            const auto articlePathArg = parser.get<std::string>("--test-article");
            try
            {
                articlePath = std::filesystem::canonical(articlePathArg);
            }
            catch(const std::filesystem::filesystem_error&)
            {
                std::cerr << "Error: Article path does not exist: " << articlePathArg << '\n';
                return 1;
            }
        }

        std::optional<std::string> supportMatrixOutputFile;
        if(parser.is_used("--generate-support-matrix"))
        {
            supportMatrixOutputFile = parser.get<std::string>("--generate-support-matrix");
        }

        const bool writeSupportClaims = parser.get<bool>("--write-support-claims");

        hipdnn_integration_tests::bundle::ClaimModeRequest claimRequest;
        // Enforcement defaults on, so the flag's value alone cannot tell a lane that
        // typed it from one that inherited the default; only whether it was typed can,
        // and resolveClaimMode() owes those two different answers.
        if(parser.is_used("--enforce-support-claims"))
        {
            claimRequest.enforce = parser.get<bool>("--enforce-support-claims");
        }
        claimRequest.writing = writeSupportClaims;
        claimRequest.hasEngine = engineName.has_value();

        const auto claimMode = hipdnn_integration_tests::bundle::resolveClaimMode(claimRequest);
        if(claimMode.error.has_value())
        {
            std::cerr << *claimMode.error;
            return 1;
        }

        if(parser.is_used("--require-verified-on-arch") && writeSupportClaims)
        {
            std::cerr << "Error: --require-verified-on-arch cannot be combined with "
                         "--write-support-claims\n";
            return 1;
        }

        if(writeSupportClaims && !articlePath.has_value())
        {
            std::cerr << "--write-support-claims requires --test-article (mode B or C).\n"
                      << "Mode A (auto-select) cannot generate support claims.\n";
            return 1;
        }

        // Only that a directory was named -- "is this the source tree" is not
        // decidable, a build directory is just a directory. The env var is the
        // documented alternative to the flag, so it satisfies this too.
        if(writeSupportClaims && !goldenDataDir.has_value()
           && hipdnn_data_sdk::utilities::getEnv("HIPDNN_TEST_GOLDEN_DATA_DIR").empty())
        {
            std::cerr << "--write-support-claims requires a bundle data directory: pass "
                      << "--golden-data-dir or set HIPDNN_TEST_GOLDEN_DATA_DIR.\n"
                      << "Point it at the source tree -- sidecars written into a build "
                      << "directory are lost on the next clean build.\n";
            return 1;
        }

        hipdnn_integration_tests::BenchmarkRequest benchmarkRequest;
        benchmarkRequest.enabled = parser.get<bool>("--benchmark");
        benchmarkRequest.timedIterations = parser.present<int>("--benchmark-iterations");
        benchmarkRequest.warmupIterations = parser.present<int>("--benchmark-warmup");
        benchmarkRequest.skipGraphValidation = skipGraphValidation;
        benchmarkRequest.captureBundles = captureDir.has_value();
        benchmarkRequest.writeSupportClaims = writeSupportClaims;
        auto benchmark = hipdnn_integration_tests::resolveBenchmark(benchmarkRequest);
        if(benchmark.error.has_value())
        {
            std::cerr << "Error: " << *benchmark.error << "\n";
            return 1;
        }

        hipdnn_integration_tests::CaptureRequest captureRequest;
        captureRequest.enabled = parser.get<bool>("--graph-capture");
        captureRequest.firstExecute = parser.get<bool>("--graph-capture-first-execute");
        captureRequest.benchmark = benchmarkRequest.enabled;
        captureRequest.skipGraphValidation = skipGraphValidation;
        captureRequest.captureBundles = captureDir.has_value();
        captureRequest.writeSupportClaims = writeSupportClaims;
        // TestConfig applies the same env override later; it wins over --no-bundles,
        // and --write-support-claims forces bundles on.
        bool resolvedAllowBundles = allowBundles;
        {
            const auto bundlesEnv = hipdnn_data_sdk::utilities::getEnv("HIPDNN_TEST_ALLOW_BUNDLES");
            if(bundlesEnv == "0" || bundlesEnv == "false")
            {
                resolvedAllowBundles = false;
            }
            else if(bundlesEnv == "1" || bundlesEnv == "true")
            {
                resolvedAllowBundles = true;
            }
        }
        if(writeSupportClaims)
        {
            resolvedAllowBundles = true;
        }
        captureRequest.bundlesDisabled = !resolvedAllowBundles;
        auto graphCapture = hipdnn_integration_tests::resolveCapture(captureRequest);
        if(graphCapture.error.has_value())
        {
            std::cerr << "Error: " << *graphCapture.error << "\n";
            return 1;
        }

        const bool benchmarkReference = parser.get<bool>("--benchmark-reference");
        hipdnn_integration_tests::ReferenceBenchmarkRequest referenceRequest;
        referenceRequest.enabled = benchmarkReference;
        referenceRequest.skipGraphValidation = skipGraphValidation;
        referenceRequest.captureBundles = captureDir.has_value();
        referenceRequest.writeSupportClaims = writeSupportClaims;
        referenceRequest.bundlesDisabled = !resolvedAllowBundles;
        const auto referenceError
            = hipdnn_integration_tests::validateReferenceBenchmark(referenceRequest);
        if(referenceError.has_value())
        {
            std::cerr << "Error: " << *referenceError << '\n';
            return 1;
        }

        if(parser.is_used("--require-verified-on-arch"))
        {
            if(skipGraphValidation)
            {
                std::cerr << "Error: --require-verified-on-arch cannot be combined with "
                             "--skip-graph-validation\n";
                return 1;
            }
            if(!resolvedAllowBundles)
            {
                std::cerr << "Error: --require-verified-on-arch cannot be combined with "
                             "--no-bundles / HIPDNN_TEST_ALLOW_BUNDLES=0\n";
                return 1;
            }
            if(captureDir.has_value())
            {
                std::cerr << "Error: --require-verified-on-arch cannot be combined with "
                             "--capture-bundles\n";
                return 1;
            }
        }

        // Shared hipdnn handle + HIP stream are created below before any fixture
        // runs, so per-fixture SKIP_IF_NO_DEVICES is too late. Bail early on a
        // no-GPU runner so ctest reports PASS.
        int deviceCount = 0;
        const auto deviceStatus = hipGetDeviceCount(&deviceCount);
        if(deviceStatus == hipErrorNoDevice || deviceCount == 0)
        {
            std::cout << "No HIP devices available; skipping " << argv[0] << "\n";
            return 0;
        }

        if(articlePath.has_value())
        {
            // Set engine plugin path to the plugin file (not the directory)
            const std::string articlePathStr = articlePath->string();
            const char* pluginPath = articlePathStr.c_str();
            if(hipdnnSetEnginePluginPaths_ext(1, &pluginPath, HIPDNN_PLUGIN_LOADING_ABSOLUTE)
               != HIPDNN_STATUS_SUCCESS)
            {
                std::cerr << "Error: Failed to set engine plugin path\n";
                return 1;
            }
        }

        if(supportMatrixOutputFile.has_value())
        {
            hipdnn_integration_tests::SupportMatrixCollector::get().setEnabled(true);
            hipdnn_integration_tests::SupportMatrixCollector::get().setOutputPath(
                *supportMatrixOutputFile);
        }

        hipdnn_integration_tests::TestConfigOptions opts;
        opts.articlePath = std::move(articlePath);
        opts.engineName = std::move(engineName);
        opts.failOnUnsupported = failOnUnsupported;
        opts.skipGraphValidation = skipGraphValidation;
        opts.configPath = std::move(configPath);
        opts.referenceExecutorType = refExecType;
        opts.referenceComputePolicy = refComputePolicy;
        opts.allowBundles = allowBundles;
        opts.goldenDataDir = std::move(goldenDataDir);
        opts.verificationMode = verificationMode;
        opts.validatorDevice = validator;
        opts.captureDir = std::move(captureDir);
        opts.writeSupportClaims = writeSupportClaims;
        opts.benchmark = benchmark.settings;
        opts.graphCapture = graphCapture.settings;
        opts.benchmarkReference = benchmarkReference;
        opts.enforceSupportClaims
            = claimMode.mode == hipdnn_integration_tests::bundle::ClaimMode::ENFORCE;

        hipdnn_integration_tests::TestConfig::initialize(std::move(opts));
        const auto& initializedConfig = hipdnn_integration_tests::TestConfig::get();

        // Reconstruct argc/argv for GTest from remaining (unknown) args.
        // argv[0] (program name) must be first — GTest requires it.
        std::vector<char*> gtestArgv;
        gtestArgv.reserve(remainingArgs.size() + 2);
        gtestArgv.push_back(argv[0]);
        for(auto& arg : remainingArgs)
        {
            gtestArgv.push_back(arg.data());
        }
        gtestArgv.push_back(nullptr);
        auto gtestArgc = static_cast<int>(remainingArgs.size()) + 1;
        ::testing::InitGoogleTest(&gtestArgc, gtestArgv.data());

        // Fast path: when --test-config unconditionally skips every test ("*") on the
        // current arch/platform (e.g. per-arch FlyDSL CTest shards running on another SKU),
        // exit 0 before loading plugins, initializing rocRAND, or parsing bundle JSON files
        // (matching the no-GPU early exit above). When GTest XML/JSON/stream output is
        // requested, run GTest with "-*" so a valid empty report is written while preserving
        // the same exit status and fast path.
        if(!initializedConfig.writeSupportClaims()
           && !hipdnn_integration_tests::SupportMatrixCollector::get().isEnabled()
           && !GTEST_FLAG_GET(list_tests))
        {
            if(const auto skipReason = initializedConfig.findUnconditionalSkip();
               skipReason.has_value())
            {
                std::cout << "Skipping entire run on " << initializedConfig.getCurrentArch() << " ("
                          << hipdnn_integration_tests::currentPlatform() << "): " << *skipReason
                          << "\n";
                if(!GTEST_FLAG_GET(output).empty() || !GTEST_FLAG_GET(stream_result_to).empty())
                {
                    GTEST_FLAG_SET(filter, "-*");
                    (void)RUN_ALL_TESTS();
                }
                std::cerr << "\n==== TEST COVERAGE SUMMARY ====\n"
                          << "Passed:  0 / 0 (0.0%)\n"
                          << "Skipped: all (unconditional config skip)\n"
                          << "Failed:  0\n";
                return 0;
            }
        }

        // Initialize test logging infrastructure to forward logs to std::cerr based
        // on the current environment HIPDNN_LOG_LEVEL value when this function is called.
        auto recordingCallback = hipdnn_test_sdk::utilities::initializeTestLogRecordingShared();

        // Initialize plugin logger with test recording callback so that plugin logs
        // are routed to the log recorder for capture.
        hipdnn_plugin_sdk::logging::initializeCallbackLogging("hipdnn_integration_tests",
                                                              recordingCallback);

        // Register HipErrorHandler to check and clear HIP errors after each test
        testing::TestEventListeners& listeners = testing::UnitTest::GetInstance()->listeners();
        listeners.Append(new hipdnn_test_sdk::utilities::HipErrorHandler);
        // With --gtest_repeat=N the coverage summary's counts are the last iteration's;
        // the verifier and capture tallies printed beside them have to restart with each
        // iteration too.
        listeners.Append(new hipdnn_integration_tests::bundle::VerifierTallyIterationReset);
        listeners.Append(new hipdnn_integration_tests::CaptureTallyIterationReset);
        if(initializedConfig.benchmarkReference())
        {
            listeners.Append(new hipdnn_integration_tests::ReferenceBenchmarkSummary);
        }

        // Create shared handle (triggers engine loading). The guards below own
        // teardown for every exit path from here on, including the outer catch,
        // so no return site cleans up by hand. Declaration order matters: the
        // stream is destroyed first, then the handle it was set on.
        auto handle = hipdnn_integration_tests::getSharedHandle();
        const HandleGuard handleGuard(handle);

        // Set stream on shared handle
        hipStream_t stream;
        if(hipStreamCreate(&stream) != hipSuccess)
        {
            std::cerr << "Failed to create HIP stream\n";
            return 1;
        }
        const StreamGuard streamGuard(stream);

        if(hipdnnSetStream(handle, stream) != HIPDNN_STATUS_SUCCESS)
        {
            std::cerr << "Failed to set stream on shared handle\n";
            return 1;
        }

        try
        {
            hipdnn_integration_tests::bundle::LoadedEngineTable::get().build(handle);
        }
        catch(const std::exception& e)
        {
            std::cerr << e.what() << "\n";
            return 1;
        }

        if(hipdnn_integration_tests::TestConfig::get().hasEngineName()
           && !hipdnn_integration_tests::bundle::LoadedEngineTable::get().isLoaded(
               hipdnn_integration_tests::TestConfig::get().getEngineName()))
        {
            std::cerr << "Error: Engine '"
                      << hipdnn_integration_tests::TestConfig::get().getEngineName()
                      << "' is not loaded. Check the plugin path.\n";
            return 1;
        }

        // Enumerated before any test records support data (see setEngineNames); the
        // vector keeps enumeration order for the table columns below.
        std::vector<std::string> loadedEngineNames;
        if(hipdnn_integration_tests::SupportMatrixCollector::get().isEnabled())
        {
            std::map<int64_t, std::string> engineNamesById;
            size_t numEngines = 0;
            if(hipdnnGetEngineCount_ext(handle, &numEngines) == HIPDNN_STATUS_SUCCESS)
            {
                for(size_t i = 0; i < numEngines; ++i)
                {
                    auto info = hipdnn_integration_tests::getEngineInfo(handle, i);
                    loadedEngineNames.push_back(info.engineName);
                    engineNamesById.emplace(info.engineId, std::move(info.engineName));
                }
            }
            hipdnn_integration_tests::SupportMatrixCollector::get().setEngineNames(
                std::move(engineNamesById));
        }

        // Owns the rocRAND generator used to fill large inputs on the device. Created
        // here so it is destroyed when this scope ends, while HIP and rocRAND are still
        // loaded, and not with the registered tests, which GTest keeps until static
        // destruction. The tests hold it weakly.
        //
        // Device-filled inputs differ from the host fill's, so a failure seen with them
        // is reproduced bit-for-bit only on the same path. HIPDNN_TEST_HOST_INPUT_FILL=1
        // withholds the filler, which makes every input a host fill.
        const auto hostInputFill
            = hipdnn_data_sdk::utilities::getEnv("HIPDNN_TEST_HOST_INPUT_FILL");
        const bool forceHostInputFill = !hostInputFill.empty() && hostInputFill != "0";
        const auto deviceFiller
            = forceHostInputFill ? std::shared_ptr<hipdnn_integration_tests::DeviceInputFiller>()
                                 : std::make_shared<hipdnn_integration_tests::DeviceInputFiller>();
        const auto registrationStats
            = hipdnn_integration_tests::bundle::registerBundleTests(deviceFiller);

        const int result = RUN_ALL_TESTS();

        // Print bundles that ended without a verdict (no oracle / reference bug).
        // Informational only — the tests themselves already carry the verdict, so
        // this does not touch `result`.
        hipdnn_integration_tests::bundle::UnverifiableBundleReport::get().print();
        const auto& config = hipdnn_integration_tests::TestConfig::get();

        // The same arch token and platform the verdicts were recorded under, so an
        // entry only repeats them when it genuinely differs from the run.
        hipdnn_integration_tests::bundle::SupportClaimRunContext run;
        if(config.hasEngineName())
        {
            run.engine = std::string(config.getEngineName());
        }
        run.arch = hipdnn_integration_tests::bundle::baseArchToken(config.getCurrentArch());
        run.platform = hipdnn_integration_tests::currentPlatform();
        run.bundleRoot = hipdnn_integration_tests::bundle::resolveDataDir();

        if(!config.writeSupportClaims())
        {
            hipdnn_integration_tests::bundle::printSupportClaimSummary(
                hipdnn_integration_tests::bundle::supportClaimCoverage(),
                hipdnn_integration_tests::bundle::SupportClaimVerdicts::get(),
                hipdnn_integration_tests::bundle::claimMode(),
                run,
                std::cerr);
        }

        // The functional coverage and support-claim summaries printed here and below,
        // exported as JSON when requested via --functional-coverage-out or HIPDNN_TEST_OUTPUT_DIR.
        const auto exportReport = [&](int code) {
            if(!functionalCoverageDest.has_value())
            {
                return;
            }
            const auto* tests = ::testing::UnitTest::GetInstance();
            hipdnn_integration_tests::FunctionalCoverageReport report;
            report.run = run;
            report.gtestFilter = GTEST_FLAG_GET(filter);
            report.exitCode = code;
            report.total = tests->test_to_run_count();
            report.passed = tests->successful_test_count();
            report.skipped = tests->skipped_test_count();
            report.failed = tests->failed_test_count();
            report.verifiers = hipdnn_integration_tests::bundle::VerifierTally::get().counts();
            if(graphCapture.settings.has_value())
            {
                report.captures = hipdnn_integration_tests::CaptureTally::get().counts();
            }
            if(!config.writeSupportClaims())
            {
                report.supportClaimSummary
                    = hipdnn_integration_tests::bundle::buildSupportClaimSummary(
                        hipdnn_integration_tests::bundle::supportClaimCoverage(),
                        hipdnn_integration_tests::bundle::SupportClaimVerdicts::get(),
                        hipdnn_integration_tests::bundle::claimMode(),
                        run);
            }
            hipdnn_integration_tests::exportFunctionalCoverageReport(
                *functionalCoverageDest, report, std::cerr);
        };

        int exitCode = result;

        if(hipdnn_integration_tests::TestConfig::get().writeSupportClaims())
        {
            const auto& observationLog
                = hipdnn_integration_tests::bundle::SupportObservationLog::get();

            // Named field assignment, not designated initializers: this is C++17.
            hipdnn_integration_tests::bundle::AuthoringRunSummary runSummary;
            runSummary.graphsObserved = observationLog.graphsObserved();
            runSummary.graphsUnobserved = observationLog.graphsUnobserved();
            runSummary.graphsSkippedBeforeObservation
                = observationLog.graphsSkippedBeforeObservation();
            runSummary.graphsRegistered
                = hipdnn_integration_tests::bundle::supportClaimCoverage().graphsFound;
            runSummary.selectionNarrowed = hipdnn_integration_tests::bundle::selectionWasNarrowed();

            const auto authoring = hipdnn_integration_tests::bundle::authorSupportClaims(
                observationLog.all(), runSummary, std::cerr);

            if(authoring.shouldFail)
            {
                exitCode = 1;
            }
        }

        if(hipdnn_integration_tests::TestConfig::get().enforceSupportClaims()
           && hipdnn_integration_tests::bundle::verifiedNothing(
               hipdnn_integration_tests::bundle::supportClaimCoverage()))
        {
            std::cerr << "\nFATAL: --enforce-support-claims is active and "
                      << hipdnn_integration_tests::bundle::supportClaimCoverage().graphsReachedBody
                      << " graph(s) carrying support\n"
                         "       claims actually ran, but not one of them was ever queried. "
                         "Enforcement\n"
                         "       passed having verified nothing, so the run fails instead. The "
                         "usual cause\n"
                         "       is that every one of them failed to open, so the query was "
                         "never\n"
                         "       reachable; those tests are already red on their own account.\n"
                         "\n"
                         "       A missing GPU or an engine plugin that did not load is *not* a "
                         "cause:\n"
                         "       both exit non-zero long before any test body runs.\n"
                         "\n"
                         "       A --gtest_filter that selected only unclaimed graphs is *not* a "
                         "cause:\n"
                         "       the count above is seeded by the tests that ran, not by what was "
                         "discovered.\n";
            exitCode = 1;
        }

        // Guard against a silently empty run: bundles are enabled, yet nothing
        // was selected. This must be checked *after* RUN_ALL_TESTS(). GTest only
        // applies --gtest_filter inside UnitTestImpl::RunAllTests(), via
        // FilterTests(), which is the sole place TestInfo::should_run_ is set;
        // it is default-constructed to false. So test_to_run_count() is
        // unconditionally 0 before RUN_ALL_TESTS(), no matter how many tests
        // were registered, and checking it earlier fails every engine-driven run.
        const auto* unitTest = ::testing::UnitTest::GetInstance();
        if(unitTest->test_to_run_count() == 0
           && hipdnn_integration_tests::TestConfig::get().allowBundles())
        {
            const auto dataDir = hipdnn_integration_tests::bundle::resolveDataDir();
            const bool dataDirFound = std::filesystem::exists(dataDir);

            // A run that named an engine, or one whose bundle data is actually
            // present, is expected to select something. A local build with
            // neither is allowed to run empty.
            if(hipdnn_integration_tests::TestConfig::get().hasEngineName() || dataDirFound)
            {
                // Print the counts, not a guess. "0 discovered" is a build or
                // discovery problem; "N discovered, all excluded by the filter" is a
                // filter problem. They have different fixes and these numbers are the
                // only way to tell them apart from a CI log.
                const int suiteCount = unitTest->total_test_suite_count();
                const auto& registration = registrationStats;
                std::cerr << "Error: zero tests ran.\n"
                          << "  registered:      " << unitTest->total_test_count() << " test(s) in "
                          << suiteCount << " suite(s)\n"
                          << "  discovered:      " << registration.discovered << " bundle test(s), "
                          << registration.excludedByFilter
                          << " excluded by --gtest_filter before loading\n"
                          << "  selected:        0 (nothing matched --gtest_filter)\n"
                          << "  gtest_filter:    " << GTEST_FLAG_GET(filter) << "\n"
                          << "  bundle data dir: " << dataDir
                          << (dataDirFound ? " (exists)" : " (MISSING)") << "\n";

                constexpr int MAX_SUITES_TO_LIST = 10;
                for(int i = 0; i < suiteCount && i < MAX_SUITES_TO_LIST; ++i)
                {
                    std::cerr << "  registered suite: " << unitTest->GetTestSuite(i)->name()
                              << "\n";
                }
                if(suiteCount > MAX_SUITES_TO_LIST)
                {
                    std::cerr << "  ... and " << (suiteCount - MAX_SUITES_TO_LIST)
                              << " more suite(s)\n";
                }

                exportReport(1);
                return 1;
            }
        }

        {
            const int total = unitTest->test_to_run_count();
            const int passed = unitTest->successful_test_count();
            const int skip = unitTest->skipped_test_count();
            const int failed = unitTest->failed_test_count();
            const double pct = total > 0 ? 100.0 * passed / total : 0.0;

            std::cerr << "\n==== TEST COVERAGE SUMMARY ====\n"
                      << "Passed:  " << passed << " / " << total << " (" << std::fixed
                      << std::setprecision(1) << pct << "%)\n"
                      << "Skipped: " << skip << "\n"
                      << "Failed:  " << failed << "\n";

            // Which oracle graded each test body that ran: auto mode falls through
            // golden -> GPU reference -> CPU reference, and a pass alone does not say
            // where it landed.
            const auto verifiers = hipdnn_integration_tests::bundle::VerifierTally::get().counts();
            if(verifiers.total() > 0)
            {
                std::cerr << "Verified by: golden " << verifiers.golden << ", gpu_ref "
                          << verifiers.gpuReference << ", cpu_ref " << verifiers.cpuReference
                          << ", rejected " << verifiers.rejected << ", none " << verifiers.none
                          << "\n";
            }
            hipdnn_integration_tests::CaptureTally::Counts captures{};
            if(graphCapture.settings.has_value())
            {
                captures = hipdnn_integration_tests::CaptureTally::get().counts();
                std::cerr << "Graph capture: replayed " << captures.replayed << ", mismatch "
                          << captures.mismatch << ", declined " << captures.declined << ", failed "
                          << captures.failed << ", allocated " << captures.allocated << "\n";
            }

            hipdnn_integration_tests::ArchVerificationGateRequest gateRequest;
            gateRequest.requireVerifiedOnArch = std::move(requireVerifiedOnArch);
            gateRequest.currentArch = hipdnn_integration_tests::TestConfig::get().getCurrentArch();
            gateRequest.verifiers = verifiers;
            gateRequest.graphCapture = graphCapture.settings;
            gateRequest.captures = captures;
            gateRequest.passedTests = passed;
            if(hipdnn_integration_tests::evaluateArchVerificationGate(gateRequest, std::cerr) != 0)
            {
                exitCode = 1;
            }
        }

        // Generate support matrix if requested
        if(hipdnn_integration_tests::SupportMatrixCollector::get().isEnabled())
        {
            std::vector<std::string> allEngineNames;

            if(hipdnn_integration_tests::TestConfig::get().hasEngineName())
            {
                allEngineNames.emplace_back(
                    hipdnn_integration_tests::TestConfig::get().getEngineName());
            }
            else
            {
                allEngineNames = std::move(loadedEngineNames);
            }

            hipdnn_integration_tests::SupportMatrixCollector::get().writeMarkdown(allEngineNames);
        }

        exportReport(exitCode);

        // handleGuard / streamGuard clean up on the way out.
        return exitCode;
    }
    catch(const std::exception& e)
    {
        std::cerr << "Fatal error: " << e.what() << '\n';
        return 1;
    }
}
