// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <filesystem>
#include <hipdnn_data_sdk/utilities/EngineNames.hpp>
#include <hipdnn_data_sdk/utilities/PlatformUtils.hpp>
#include <hipdnn_test_sdk/utilities/DeviceQuery.hpp>
#include <hipdnn_test_sdk/utilities/ReferenceComputePolicy.hpp>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>

#include "common/PlatformUtils.hpp"
#include "harness/Benchmark.hpp"
#include "harness/Capture.hpp"
#include "harness/TestSettings.hpp"
#include "harness/ValidationSite.hpp"

namespace hipdnn_integration_tests
{

// Methods for determining acceptable tolerance when comparing reference
// implementation output to the selected engine's output.
enum class ToleranceMode
{
    DEFAULT,
};

// Selects the reference executor used for graph validation.
enum class ReferenceExecutorType
{
    CPU,
    GPU,
};

// How a bundle's engine output is verified (RFC 0010 §4.4). This governs the
// BUNDLE tests only and is independent of ReferenceExecutorType (which governs
// the parameterized tests' choice of which ref executor to exercise).
//
//   AUTO         — per-test fallback: golden -> GPU ref -> CPU ref -> SKIP+report
//   GOLDEN       — golden data only; SKIP if a bundle has no golden outputs
//   GPU          — ignore golden; compare engine against the GPU reference executor
//   CPU          — ignore golden; compare engine against the CPU reference executor
//
// Validating golden data against a reference is *not* a mode here: it involves no
// engine, so it is a separate harness selected by --validate-golden-data. Folding
// it in as a mode produced a "verification mode" that never reached an engine and
// therefore never enforced the claims this harness exists to enforce.
enum class VerificationMode
{
    AUTO,
    GOLDEN,
    GPU,
    CPU,
};

// Parse a verification-mode string (case-insensitive) into the enum. Throws
// std::runtime_error on an unrecognized value. Shared by the CLI flag parser and
// the env-var fallback so both accept exactly the same spellings.
inline VerificationMode parseVerificationMode(std::string value)
{
    std::transform(value.begin(), value.end(), value.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    if(value == "auto")
    {
        return VerificationMode::AUTO;
    }
    if(value == "golden")
    {
        return VerificationMode::GOLDEN;
    }
    if(value == "gpu")
    {
        return VerificationMode::GPU;
    }
    if(value == "cpu")
    {
        return VerificationMode::CPU;
    }
    if(value == "golden-check")
    {
        throw std::runtime_error(
            "verification-mode 'golden-check' has been retired. Validating golden data "
            "against a reference is no longer a mode of the engine harness -- run the "
            "hipdnn_golden_data_tests binary instead, and unset "
            "HIPDNN_TEST_VERIFICATION_MODE");
    }
    throw std::runtime_error("Invalid verification mode '" + value
                             + "'; expected 'auto', 'golden', 'gpu', or 'cpu'");
}

// Resolve verification mode: CLI value wins, then env var, then nullopt (caller
// defaults to AUTO). Factored out of TestConfig::initialize() so the resolution
// logic is independently testable.
inline std::optional<VerificationMode>
    resolveVerificationMode(std::optional<VerificationMode> cliValue)
{
    if(cliValue.has_value())
    {
        return cliValue;
    }
    const auto envVal = hipdnn_data_sdk::utilities::getEnv("HIPDNN_TEST_VERIFICATION_MODE");
    if(!envVal.empty())
    {
        return parseVerificationMode(envVal);
    }
    return std::nullopt;
}

// Resolve the requested validator: CLI value wins, then HIPDNN_TEST_VALIDATOR, then
// nullopt (AUTO). Kept separate from TestConfig::initialize() so the precedence logic is
// independently testable.
inline std::optional<ValidatorDevice>
    resolveValidatorDevice(std::optional<ValidatorDevice> cliValue)
{
    if(cliValue.has_value())
    {
        return cliValue;
    }
    const auto envVal = hipdnn_data_sdk::utilities::getEnv("HIPDNN_TEST_VALIDATOR");
    if(!envVal.empty())
    {
        return parseValidatorDevice(envVal);
    }
    return std::nullopt;
}

// Resolve golden data dir: CLI value wins, then env var, then nullopt.
inline std::optional<std::filesystem::path>
    resolveGoldenDataDir(std::optional<std::filesystem::path> cliValue)
{
    if(cliValue.has_value())
    {
        return cliValue;
    }
    const auto envVal = hipdnn_data_sdk::utilities::getEnv("HIPDNN_TEST_GOLDEN_DATA_DIR");
    if(!envVal.empty())
    {
        return std::filesystem::path(envVal);
    }
    return std::nullopt;
}

// Resolve the reference compute policy: CLI value wins, then HIPDNN_TEST_REFERENCE_COMPUTE, then
// nullopt (the caller defaults to AT_LEAST_FLOAT). Throws std::runtime_error on an unrecognized
// env var value, as the other env fallbacks do.
inline std::optional<hipdnn_test_sdk::utilities::ReferenceComputePolicy>
    resolveReferenceComputePolicy(
        std::optional<hipdnn_test_sdk::utilities::ReferenceComputePolicy> cliValue)
{
    if(cliValue.has_value())
    {
        return cliValue;
    }
    const auto envVal = hipdnn_data_sdk::utilities::getEnv("HIPDNN_TEST_REFERENCE_COMPUTE");
    if(envVal.empty())
    {
        return std::nullopt;
    }
    const auto policy = hipdnn_test_sdk::utilities::parseReferenceComputePolicy(envVal);
    if(!policy.has_value())
    {
        throw std::runtime_error("Invalid HIPDNN_TEST_REFERENCE_COMPUTE value '" + envVal
                                 + "'; expected 'float' or 'graph'");
    }
    return policy;
}

// Returns a warning when bundle execution is enabled, HIPDNN_TEST_REFERENCE_EXECUTOR is
// set, and neither --vm nor HIPDNN_TEST_VERIFICATION_MODE is set. Bundle tests ignore
// HIPDNN_TEST_REFERENCE_EXECUTOR and are governed by verification mode instead.
inline std::optional<std::string>
    bundleReferenceExecutorWarning(bool allowBundles,
                                   std::string_view referenceExecutorEnv,
                                   bool hasCliVerificationMode,
                                   std::string_view verificationModeEnv)
{
    if(allowBundles && !referenceExecutorEnv.empty() && !hasCliVerificationMode
       && verificationModeEnv.empty())
    {
        return "Warning: HIPDNN_TEST_REFERENCE_EXECUTOR is set, but bundle tests ignore it and "
               "use HIPDNN_TEST_VERIFICATION_MODE (--vm).";
    }
    return std::nullopt;
}

struct TestConfigOptions
{
    std::optional<std::filesystem::path> articlePath;
    std::optional<std::string> engineName;
    bool failOnUnsupported = false;
    bool skipGraphValidation = false;
    std::optional<std::filesystem::path> configPath;
    std::optional<ReferenceExecutorType> referenceExecutorType;
    std::optional<hipdnn_test_sdk::utilities::ReferenceComputePolicy> referenceComputePolicy;
    bool allowBundles = true;
    std::optional<std::filesystem::path> goldenDataDir;
    std::optional<VerificationMode> verificationMode;
    std::optional<ValidatorDevice> validatorDevice;
    std::optional<std::filesystem::path> captureDir;
    // Off here, on at the command line: main.cpp resolves --enforce-support-claims
    // (default true) and its opt-out into this field before initializing. In-process
    // callers get the inert value, so a test that never mentions claims cannot be
    // failed by one.
    bool enforceSupportClaims = false;
    bool writeSupportClaims = false;
    std::optional<BenchmarkSettings> benchmark;
    std::optional<CaptureSettings> graphCapture;
    bool benchmarkReference = false;
};

// Singleton class for storing CLI-based test configuration.
// All arguments are independently optional:
//   - articlePath: omit to use hipDNN's default plugin discovery
//   - engineName: omit to let hipDNN select the engine
//   - failOnUnsupported: when true, FAIL instead of SKIP for unsupported graphs
class TestConfig
{
public:
    // Get singleton instance
    static TestConfig& get()
    {
        static TestConfig s_instance;
        return s_instance;
    }

    TestConfig(const TestConfig&) = delete;
    TestConfig& operator=(const TestConfig&) = delete;
    TestConfig(TestConfig&&) = delete;
    TestConfig& operator=(TestConfig&&) = delete;

    // Initialize with CLI arguments. Must be called before any get() access.
    static void initialize(TestConfigOptions opts)
    {
        TestConfig& instance = get();
        if(instance._initialized)
        {
            throw std::runtime_error("TestConfig::initialize() called more than once");
        }
        instance.apply(std::move(opts));
    }

    // A configuration of its own, not the process-wide one: for unit tests that look at what a
    // set of options produces (a settings file, say) without touching the state that every other
    // suite of the binary shares.
    explicit TestConfig(TestConfigOptions opts)
    {
        apply(std::move(opts));
    }

    // Whether initialize() has run. Every other accessor throws before that, so
    // unit tests that drive harness code need a way to ask instead of guessing at
    // suite ordering.
    static bool isInitialized()
    {
        return get()._initialized;
    }

    bool hasArticlePath() const
    {
        throwIfNotInitialized();
        return _articlePath.has_value();
    }

    bool hasEngineName() const
    {
        throwIfNotInitialized();
        return _engineName.has_value();
    }

    bool failOnUnsupported() const
    {
        throwIfNotInitialized();
        return _failOnUnsupported;
    }

    bool skipGraphValidation() const
    {
        throwIfNotInitialized();
        return _skipGraphValidation;
    }

    // Get the article (plugin .so) path. Throws if not provided.
    const std::filesystem::path& getArticlePath() const
    {
        throwIfNotInitialized();
        if(!_articlePath.has_value())
        {
            throw std::runtime_error("getArticlePath() called but --test-article was not provided");
        }
        return _articlePath.value();
    }

    // Get the engine name string. Throws if not provided.
    std::string_view getEngineName() const
    {
        throwIfNotInitialized();
        if(!_engineName.has_value())
        {
            throw std::runtime_error("getEngineName() called but --test-engine was not provided");
        }
        return _engineName.value();
    }

    // Get the engine ID from the engine name. Throws if engine not provided.
    int64_t getEngineId() const
    {
        throwIfNotInitialized();
        if(!_engineName.has_value())
        {
            throw std::runtime_error("getEngineId() called but --test-engine was not provided");
        }
        return hipdnn_data_sdk::utilities::engineNameToId(_engineName.value());
    }

    // Get tolerance mode (always DEFAULT since only one mode exists)
    ToleranceMode getToleranceMode() const
    {
        throwIfNotInitialized();
        return ToleranceMode::DEFAULT;
    }

    // Check if a test settings file was provided
    bool hasTestSettings() const
    {
        throwIfNotInitialized();
        return _testSettings.has_value();
    }

    // The settings loaded from the engine's TOML, or nullptr when none was provided. The
    // [[tolerance_overrides]] and [[validator_overrides]] lookups are TestSettings'.
    const TestSettings* testSettings() const
    {
        throwIfNotInitialized();
        return _testSettings.has_value() ? &*_testSettings : nullptr;
    }

    // Raw gcnArchName for device 0 detected at init time (e.g.
    // "gfx942:sramecc+:xnack-"). Empty if detection failed.
    const std::string& getCurrentArch() const
    {
        throwIfNotInitialized();
        return _currentArch;
    }

    // Total VRAM in MB for device 0 detected at init time. Zero if detection
    // failed (e.g. no GPU present). Used by golden-ref metadata VRAM guards.
    std::size_t getCurrentDeviceVramMb() const
    {
        throwIfNotInitialized();
        return _currentDeviceVramMb;
    }

    // Lowercase platform name detected at init time ("windows" or "linux").
    const std::string& getCurrentPlatform() const
    {
        throwIfNotInitialized();
        return _currentPlatform;
    }

    // Find a [[test_skips]] entry matching the given test name on the current
    // device arch and platform. Returns the entry's reason, or std::nullopt
    // if no config is loaded or no entry matches.
    std::optional<std::string> findSkipForTest(std::string_view testName) const
    {
        throwIfNotInitialized();
        if(!_testSettings.has_value())
        {
            return std::nullopt;
        }
        return _testSettings->findSkip(testName, _currentArch, _currentPlatform);
    }

    // Return the skip reason if the loaded TOML unconditionally skips every test ("*") on
    // the current device arch and platform.
    std::optional<std::string> findUnconditionalSkip() const
    {
        throwIfNotInitialized();
        if(!_testSettings.has_value())
        {
            return std::nullopt;
        }
        return _testSettings->findUnconditionalSkip(_currentArch, _currentPlatform);
    }

    // Get the reference executor type. Value is resolved once at init time:
    // CLI flag > HIPDNN_TEST_REFERENCE_EXECUTOR env var > CPU default.
    ReferenceExecutorType getReferenceExecutorType() const
    {
        throwIfNotInitialized();
        return _referenceExecutorType.value_or(ReferenceExecutorType::CPU);
    }

    // The precision the reference executors compute in for nodes whose compute type is a
    // floating-point type narrower than FLOAT (HALF, BFLOAT16, fp8, fp6, fp4). Value is resolved
    // once at init time: CLI flag (--reference-compute) > HIPDNN_TEST_REFERENCE_COMPUTE env var >
    // AT_LEAST_FLOAT default.
    hipdnn_test_sdk::utilities::ReferenceComputePolicy getReferenceComputePolicy() const
    {
        throwIfNotInitialized();
        return _referenceComputePolicy.value_or(
            hipdnn_test_sdk::utilities::ReferenceComputePolicy::AT_LEAST_FLOAT);
    }

    bool allowBundles() const
    {
        throwIfNotInitialized();
        return _allowBundles;
    }

    bool hasGoldenDataDir() const
    {
        throwIfNotInitialized();
        return _goldenDataDir.has_value();
    }

    const std::filesystem::path& getGoldenDataDir() const
    {
        throwIfNotInitialized();
        if(!_goldenDataDir.has_value())
        {
            throw std::runtime_error(
                "getGoldenDataDir() called but --golden-data-dir was not provided");
        }
        return _goldenDataDir.value();
    }

    // Bundle verification mode. Resolved once at init: CLI flag >
    // HIPDNN_TEST_VERIFICATION_MODE env var > AUTO default.
    VerificationMode getVerificationMode() const
    {
        throwIfNotInitialized();
        return _verificationMode.value_or(VerificationMode::AUTO);
    }

    // Where comparisons run. Resolved once at init: CLI flag > HIPDNN_TEST_VALIDATOR
    // env var > AUTO default (follow the reference).
    ValidatorDevice getValidatorDevice() const
    {
        throwIfNotInitialized();
        return _validatorDevice.value_or(ValidatorDevice::AUTO);
    }

    /// Query every claim-bearing bundle against the engine under test, print the
    /// summary, and fail the test on a broken claim. One flag for all three: whether
    /// the sidecar is read and whether a break is fatal are the same decision.
    bool enforceSupportClaims() const
    {
        throwIfNotInitialized();
        return _enforceSupportClaims;
    }

    bool writeSupportClaims() const
    {
        throwIfNotInitialized();
        return _writeSupportClaims;
    }

    bool hasCaptureDir() const
    {
        throwIfNotInitialized();
        return _captureDir.has_value();
    }

    const std::filesystem::path& getCaptureDir() const
    {
        throwIfNotInitialized();
        if(!_captureDir.has_value())
        {
            throw std::runtime_error(
                "getCaptureDir() called but --capture-bundles was not provided");
        }
        return _captureDir.value();
    }

    /// Set by --benchmark-reference: time the reference of each bundle test.
    bool benchmarkReference() const
    {
        throwIfNotInitialized();
        return _benchmarkReference;
    }

    /// Set by --benchmark: how to time each verified graph. Empty when off.
    const std::optional<BenchmarkSettings>& benchmarkSettings() const
    {
        throwIfNotInitialized();
        return _benchmark;
    }

    /// Set by --graph-capture or --graph-capture-first-execute: capture and replay each
    /// verified graph. Empty when off.
    const std::optional<CaptureSettings>& graphCaptureSettings() const
    {
        throwIfNotInitialized();
        return _graphCapture;
    }

private:
    TestConfig() = default;

    // Everything initialize() does once it has checked that nothing did before.
    void apply(TestConfigOptions opts)
    {
        _articlePath = std::move(opts.articlePath);
        _engineName = std::move(opts.engineName);
        _failOnUnsupported = opts.failOnUnsupported;
        _skipGraphValidation = opts.skipGraphValidation;
        _referenceExecutorType = opts.referenceExecutorType;

        // If CLI didn't provide a value, check env var once at init
        if(!_referenceExecutorType.has_value())
        {
            auto val = hipdnn_data_sdk::utilities::getEnv("HIPDNN_TEST_REFERENCE_EXECUTOR");
            if(!val.empty())
            {
                std::transform(val.begin(), val.end(), val.begin(), [](unsigned char c) {
                    return static_cast<char>(std::tolower(c));
                });
                if(val == "gpu")
                {
                    _referenceExecutorType = ReferenceExecutorType::GPU;
                }
                else if(val == "cpu")
                {
                    _referenceExecutorType = ReferenceExecutorType::CPU;
                }
                else
                {
                    throw std::runtime_error("Invalid HIPDNN_TEST_REFERENCE_EXECUTOR value '" + val
                                             + "'; expected 'cpu' or 'gpu'");
                }
            }
        }

        _referenceComputePolicy = resolveReferenceComputePolicy(opts.referenceComputePolicy);

        if(opts.configPath.has_value())
        {
            _testSettings.emplace(*opts.configPath);
        }

        _enforceSupportClaims = opts.enforceSupportClaims;
        _writeSupportClaims = opts.writeSupportClaims;
        _benchmark = opts.benchmark;
        _graphCapture = opts.graphCapture;
        _benchmarkReference = opts.benchmarkReference;

        // Golden bundle configuration — default is ON; env var can override.
        _allowBundles = opts.allowBundles;
        const auto envVal = hipdnn_data_sdk::utilities::getEnv("HIPDNN_TEST_ALLOW_BUNDLES");
        if(envVal == "0" || envVal == "false")
        {
            _allowBundles = false;
        }
        else if(envVal == "1" || envVal == "true")
        {
            _allowBundles = true;
        }

        // Bundles are the only thing that carries a support claim, so a write run
        // with bundle registration off would walk zero graphs, write zero files and
        // still exit 0 — a silent no-op that reads as success. This sits after the
        // env override so that neither an omitted --allow-bundles nor a stray
        // HIPDNN_TEST_ALLOW_BUNDLES=0 in the environment can reintroduce it.
        if(_writeSupportClaims)
        {
            _allowBundles = true;
        }

        _goldenDataDir = resolveGoldenDataDir(std::move(opts.goldenDataDir));
        _verificationMode = resolveVerificationMode(opts.verificationMode);
        _validatorDevice = resolveValidatorDevice(opts.validatorDevice);
        _captureDir = std::move(opts.captureDir);

        // Detect device 0's gfx arch and VRAM once at startup. Used by
        // [[test_skips]] and golden-ref metadata guards (arch/VRAM checks).
        // todo: In future allow the test runner to use any specified device.
        _currentArch = hipdnn_test_sdk::utilities::currentDeviceArch();
        _currentDeviceVramMb = hipdnn_test_sdk::utilities::currentDeviceTotalVramMb();

        // Detect platform once at startup (always succeeds; PlatformUtils.hpp
        // refuses to compile on unsupported OSes).
        _currentPlatform = currentPlatform();

        _initialized = true;
    }

    void throwIfNotInitialized() const
    {
        if(!_initialized)
        {
            throw std::runtime_error("TestConfig not initialized");
        }
    }

    std::optional<std::filesystem::path> _articlePath;
    std::optional<std::string> _engineName;
    std::optional<TestSettings> _testSettings;
    std::optional<ReferenceExecutorType> _referenceExecutorType;
    std::optional<hipdnn_test_sdk::utilities::ReferenceComputePolicy> _referenceComputePolicy;
    std::optional<std::filesystem::path> _goldenDataDir;
    std::optional<VerificationMode> _verificationMode;
    std::optional<ValidatorDevice> _validatorDevice;
    std::optional<std::filesystem::path> _captureDir;
    std::optional<BenchmarkSettings> _benchmark;
    std::optional<CaptureSettings> _graphCapture;
    bool _benchmarkReference = false;
    std::string _currentArch;
    std::size_t _currentDeviceVramMb = 0;
    std::string _currentPlatform;
    bool _failOnUnsupported = false;
    bool _skipGraphValidation = false;
    bool _allowBundles = false;
    bool _enforceSupportClaims = false;
    bool _writeSupportClaims = false;
    bool _initialized = false;
};

} // namespace hipdnn_integration_tests
