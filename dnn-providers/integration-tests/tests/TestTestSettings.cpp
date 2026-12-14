// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <gtest/gtest.h>

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include <hipdnn_test_sdk/utilities/ScratchDirectory.hpp>

#include "harness/TestSettings.hpp"

using hipdnn_integration_tests::TestSettings;
using hipdnn_test_sdk::utilities::claimScratchDirectory;

// NOLINTBEGIN(readability-identifier-naming) -- gtest macro-generated names

namespace
{

// Helper to create a temporary TOML file that is auto-deleted on destruction.
//
// The name is drawn from the shared scratch directory rather than std::rand(): an
// unseeded std::rand() yields the same sequence in every process, so two concurrent
// runs of this binary both draw the same first value and race on one file.
class TempTomlFile
{
public:
    explicit TempTomlFile(const std::string& content)
        : _dir(claimScratchDirectory("test_settings"))
        , _path(_dir.path() / "settings.toml")
    {
        std::ofstream ofs(_path);
        ofs << content;
    }

    ~TempTomlFile() = default;

    TempTomlFile(const TempTomlFile&) = delete;
    TempTomlFile& operator=(const TempTomlFile&) = delete;
    TempTomlFile(TempTomlFile&&) = delete;
    TempTomlFile& operator=(TempTomlFile&&) = delete;

    const std::filesystem::path& path() const
    {
        return _path;
    }

private:
    hipdnn_test_sdk::utilities::ScopedDirectory _dir;
    std::filesystem::path _path;
};

} // namespace

// ---------------------------------------------------------------------------
// Parsing
// ---------------------------------------------------------------------------

TEST(TestSettingsParser, ParsesValidTomlWithOverrides)
{
    const TempTomlFile file(R"(
[meta]
version = 1

[[tolerance_overrides]]
filters = ["*ConvFwd*Fp16*"]
atol = 1e-3
rtol = 1e-2

[[tolerance_overrides]]
filters = ["*ConvFwd*Fp32*"]
atol = 1e-5
rtol = 1e-4
)");

    const TestSettings settings(file.path());
    EXPECT_EQ(settings.toleranceOverrideCount(), 2U);
}

TEST(TestSettingsParser, ParsesValidTomlWithNoOverrides)
{
    const TempTomlFile file(R"(
[meta]
version = 1
)");

    const TestSettings settings(file.path());
    EXPECT_EQ(settings.toleranceOverrideCount(), 0U);
}

TEST(TestSettingsParser, ThrowsOnMissingVersion)
{
    const TempTomlFile file(R"(
[meta]
)");

    EXPECT_THROW(const TestSettings settings(file.path()), std::runtime_error);
}

TEST(TestSettingsParser, ThrowsOnUnsupportedVersion)
{
    const TempTomlFile file(R"(
[meta]
version = 99
)");

    EXPECT_THROW(const TestSettings settings(file.path()), std::runtime_error);
}

TEST(TestSettingsParser, ThrowsOnMissingFilters)
{
    const TempTomlFile file(R"(
[meta]
version = 1

[[tolerance_overrides]]
atol = 1e-3
rtol = 1e-2
)");

    EXPECT_THROW(const TestSettings settings(file.path()), std::runtime_error);
}

TEST(TestSettingsParser, ThrowsOnMissingAtol)
{
    const TempTomlFile file(R"(
[meta]
version = 1

[[tolerance_overrides]]
filters = ["*test*"]
rtol = 1e-2
)");

    EXPECT_THROW(const TestSettings settings(file.path()), std::runtime_error);
}

TEST(TestSettingsParser, ThrowsOnMissingRtol)
{
    const TempTomlFile file(R"(
[meta]
version = 1

[[tolerance_overrides]]
filters = ["*test*"]
atol = 1e-3
)");

    EXPECT_THROW(const TestSettings settings(file.path()), std::runtime_error);
}

TEST(TestSettingsParser, ThrowsOnNonexistentFile)
{
    EXPECT_THROW(const TestSettings settings("/nonexistent/path.toml"), std::exception);
}

// ---------------------------------------------------------------------------
// Filter matching
// ---------------------------------------------------------------------------

TEST(TestSettingsParser, FindOverrideMatchesWildcard)
{
    const TempTomlFile file(R"(
[meta]
version = 1

[[tolerance_overrides]]
filters = ["*ConvFwd*Fp16*"]
atol = 1e-3
rtol = 1e-2
)");

    const TestSettings settings(file.path());

    auto result = settings.findToleranceOverride(
        "IntegrationGpuConvFwd2dFp16/Smoke.Correctness/NCHW_params");
    ASSERT_TRUE(result.has_value());
    EXPECT_FLOAT_EQ(result->atol, 1e-3F);
    EXPECT_FLOAT_EQ(result->rtol, 1e-2F);
}

TEST(TestSettingsParser, FindOverrideReturnsNulloptWhenNoMatch)
{
    const TempTomlFile file(R"(
[meta]
version = 1

[[tolerance_overrides]]
filters = ["*ConvFwd*Fp16*"]
atol = 1e-3
rtol = 1e-2
)");

    const TestSettings settings(file.path());

    auto result
        = settings.findToleranceOverride("IntegrationGpuBatchnormFp32/Smoke.Correctness/params");
    EXPECT_FALSE(result.has_value());
}

TEST(TestSettingsParser, FindOverrideReturnsNulloptWhenNoOverrides)
{
    const TempTomlFile file(R"(
[meta]
version = 1
)");

    const TestSettings settings(file.path());

    auto result = settings.findToleranceOverride("AnyTestName");
    EXPECT_FALSE(result.has_value());
}

TEST(TestSettingsParser, FindOverrideMatchesMultipleFiltersInEntry)
{
    const TempTomlFile file(R"(
[meta]
version = 1

[[tolerance_overrides]]
filters = ["*Fp16*", "*Half*"]
atol = 1e-3
rtol = 1e-2
)");

    const TestSettings settings(file.path());

    // Should match the first filter
    auto result1
        = settings.findToleranceOverride("IntegrationGpuConvFwd2dFp16/Smoke.Correctness/params");
    ASSERT_TRUE(result1.has_value());

    // Should match the second filter
    auto result2
        = settings.findToleranceOverride("IntegrationGpuConvFwdHalf/Smoke.Correctness/params");
    ASSERT_TRUE(result2.has_value());
}

// ---------------------------------------------------------------------------
// Precedence: later entries win
// ---------------------------------------------------------------------------

TEST(TestSettingsParser, LaterEntriesTakePrecedence)
{
    const TempTomlFile file(R"(
[meta]
version = 1

[[tolerance_overrides]]
filters = ["*ConvFwd*"]
atol = 1e-3
rtol = 1e-2

[[tolerance_overrides]]
filters = ["*ConvFwd*Fp16*"]
atol = 5e-3
rtol = 5e-2
)");

    const TestSettings settings(file.path());

    // Matches both entries - the later (more specific) one should win
    auto result
        = settings.findToleranceOverride("IntegrationGpuConvFwd2dFp16/Smoke.Correctness/params");
    ASSERT_TRUE(result.has_value());
    EXPECT_FLOAT_EQ(result->atol, 5e-3F);
    EXPECT_FLOAT_EQ(result->rtol, 5e-2F);
}

TEST(TestSettingsParser, EarlierEntryUsedWhenLaterDoesNotMatch)
{
    const TempTomlFile file(R"(
[meta]
version = 1

[[tolerance_overrides]]
filters = ["*ConvFwd*"]
atol = 1e-3
rtol = 1e-2

[[tolerance_overrides]]
filters = ["*ConvFwd*Fp16*"]
atol = 5e-3
rtol = 5e-2
)");

    const TestSettings settings(file.path());

    // Matches only the first entry (Fp32, not Fp16)
    auto result
        = settings.findToleranceOverride("IntegrationGpuConvFwd2dFp32/Smoke.Correctness/params");
    ASSERT_TRUE(result.has_value());
    EXPECT_FLOAT_EQ(result->atol, 1e-3F);
    EXPECT_FLOAT_EQ(result->rtol, 1e-2F);
}

// ---------------------------------------------------------------------------
// [[validator_overrides]]
//
// allclose is the default everywhere and this section is the only thing that can
// change it, so the parser is strict: an entry that does not say exactly what it
// means is a load error, not a silent fall-back to allclose.
// ---------------------------------------------------------------------------

namespace
{

const char* const K_RMS_CONFIG = R"(
[meta]
version = 1

[[validator_overrides]]
filters = ["*LayernormBackward*"]
tensors = ["*::DSCALE", "*::DBIAS"]
validator = "rms"
rms_threshold = 1e-4
)";

} // namespace

TEST(TestSettingsValidatorOverrides, NoOverridesMeansNoOverride)
{
    const TempTomlFile file(R"(
[meta]
version = 1
)");

    const TestSettings settings(file.path());
    EXPECT_EQ(settings.validatorOverrideCount(), 0U);
    EXPECT_FALSE(settings.findValidatorOverride("AnyTest", "AnyTensor").has_value());
}

TEST(TestSettingsValidatorOverrides, MatchesOnBothNameAndTensorGlob)
{
    const TempTomlFile file(K_RMS_CONFIG);
    const TestSettings settings(file.path());

    ASSERT_EQ(settings.validatorOverrideCount(), 1U);

    const auto hit = settings.findValidatorOverride(
        "Smoke/IntegrationGpuLayernormBackwardPure5DFp32.Correctness/9",
        "LayernormBackward_0::DSCALE");
    ASSERT_TRUE(hit.has_value());
    EXPECT_EQ(hit->kind, hipdnn_integration_tests::ValidatorOverrideKind::RMS);
    EXPECT_FLOAT_EQ(hit->rmsThreshold, 1e-4F);
}

// The tensor glob is what keeps dx on allclose while dscale moves to RMS. Matching
// on the test name alone would take the whole graph with it.
TEST(TestSettingsValidatorOverrides, OtherTensorsInTheSameCaseAreUnaffected)
{
    const TempTomlFile file(K_RMS_CONFIG);
    const TestSettings settings(file.path());

    EXPECT_FALSE(
        settings
            .findValidatorOverride("Smoke/IntegrationGpuLayernormBackwardPure5DFp32.Correctness/9",
                                   "LayernormBackward_0::DX")
            .has_value());
}

TEST(TestSettingsValidatorOverrides, OtherSuitesWithTheSameTensorAreUnaffected)
{
    const TempTomlFile file(K_RMS_CONFIG);
    const TestSettings settings(file.path());

    EXPECT_FALSE(
        settings
            .findValidatorOverride("Smoke/IntegrationGpuRMSNormBackwardPureFp32.Correctness/0",
                                   "RMSNormBackward_0::DSCALE")
            .has_value());
}

TEST(TestSettingsValidatorOverrides, LaterEntriesTakePrecedence)
{
    const TempTomlFile file(R"(
[meta]
version = 1

[[validator_overrides]]
filters = ["*LayernormBackward*"]
tensors = ["*::DSCALE"]
validator = "rms"
rms_threshold = 1e-4

[[validator_overrides]]
filters = ["*LayernormBackward*Bfp16*"]
tensors = ["*::DSCALE"]
validator = "allclose"
)");

    const TestSettings settings(file.path());

    const auto fp32
        = settings.findValidatorOverride("Smoke/LayernormBackwardFp32.C/0", "x::DSCALE");
    ASSERT_TRUE(fp32.has_value());
    EXPECT_EQ(fp32->kind, hipdnn_integration_tests::ValidatorOverrideKind::RMS);

    const auto bf16
        = settings.findValidatorOverride("Smoke/LayernormBackwardBfp16.C/0", "x::DSCALE");
    ASSERT_TRUE(bf16.has_value());
    EXPECT_EQ(bf16->kind, hipdnn_integration_tests::ValidatorOverrideKind::ALLCLOSE);
}

TEST(TestSettingsValidatorOverrides, ParsesAllcloseMatchingInfinities)
{
    const TempTomlFile file(R"(
[meta]
version = 1

[[validator_overrides]]
filters = ["*SdpaFwd*"]
tensors = ["*::LSE"]
validator = "allclose_matching_infinities"
)");

    const TestSettings settings(file.path());
    ASSERT_EQ(settings.validatorOverrideCount(), 1U);

    const auto hit
        = settings.findValidatorOverride("Smoke/SdpaFwdPure4D.Correctness/0", "Sdpa_0::LSE");
    ASSERT_TRUE(hit.has_value());
    EXPECT_EQ(hit->kind,
              hipdnn_integration_tests::ValidatorOverrideKind::ALLCLOSE_MATCHING_INFINITIES);
    // Nothing else on the entry carries a number: this kind takes its atol/rtol from
    // the tolerance the harness resolved, so rms_threshold stays zero.
    EXPECT_FLOAT_EQ(hit->rmsThreshold, 0.0F);

    EXPECT_FALSE(settings.findValidatorOverride("Smoke/SdpaFwdPure4D.Correctness/0", "Sdpa_0::O")
                     .has_value())
        << "the 'tensors' glob is what keeps the other outputs of the same graph on allclose";
    EXPECT_FALSE(settings.findValidatorOverride("Smoke/ConvFwdPure4D.Correctness/0", "Conv_0::LSE")
                     .has_value())
        << "the 'filters' glob is what keeps other tests out";
}

TEST(TestSettingsValidatorOverrides, AllcloseMatchingInfinitiesLaterEntryTakesPrecedence)
{
    const TempTomlFile file(R"(
[meta]
version = 1

[[validator_overrides]]
filters = ["*SdpaFwd*"]
tensors = ["*::LSE"]
validator = "rms"
rms_threshold = 1e-4

[[validator_overrides]]
filters = ["*SdpaFwd*Masked*"]
tensors = ["*::LSE"]
validator = "allclose_matching_infinities"
)");

    const TestSettings settings(file.path());

    const auto unmasked = settings.findValidatorOverride("Smoke/SdpaFwdPure4D.C/0", "Sdpa_0::LSE");
    ASSERT_TRUE(unmasked.has_value());
    EXPECT_EQ(unmasked->kind, hipdnn_integration_tests::ValidatorOverrideKind::RMS);

    const auto masked
        = settings.findValidatorOverride("Smoke/SdpaFwdMaskedPure4D.C/0", "Sdpa_0::LSE");
    ASSERT_TRUE(masked.has_value());
    EXPECT_EQ(masked->kind,
              hipdnn_integration_tests::ValidatorOverrideKind::ALLCLOSE_MATCHING_INFINITIES);
}

TEST(TestSettingsValidatorOverrides, ThrowsOnMissingTensors)
{
    const TempTomlFile file(R"(
[meta]
version = 1

[[validator_overrides]]
filters = ["*LayernormBackward*"]
validator = "rms"
rms_threshold = 1e-4
)");

    EXPECT_THROW(const TestSettings settings(file.path()), std::runtime_error);
}

// This entry is wrong twice over: the name is not one the parser knows, and it carries
// a threshold no non-rms validator may carry. The name is the one to report: an
// operator told to delete 'rms_threshold' would be sent to the line that is not the
// mistake.
TEST(TestSettingsValidatorOverrides, ThrowsOnUnknownValidatorKind)
{
    const TempTomlFile file(R"(
[meta]
version = 1

[[validator_overrides]]
filters = ["*LayernormBackward*"]
tensors = ["*::DSCALE"]
validator = "relative-rms"
rms_threshold = 1e-4
)");

    try
    {
        const TestSettings settings(file.path());
        FAIL() << "an unknown validator name must be a load error";
    }
    catch(const std::runtime_error& e)
    {
        EXPECT_NE(std::string(e.what()).find("unknown validator"), std::string::npos)
            << "reported the wrong line: " << e.what();
    }
}

TEST(TestSettingsValidatorOverrides, ThrowsOnRmsWithoutThreshold)
{
    const TempTomlFile file(R"(
[meta]
version = 1

[[validator_overrides]]
filters = ["*LayernormBackward*"]
tensors = ["*::DSCALE"]
validator = "rms"
)");

    EXPECT_THROW(const TestSettings settings(file.path()), std::runtime_error);
}

TEST(TestSettingsValidatorOverrides, ThrowsOnNonPositiveRmsThreshold)
{
    const TempTomlFile file(R"(
[meta]
version = 1

[[validator_overrides]]
filters = ["*LayernormBackward*"]
tensors = ["*::DSCALE"]
validator = "rms"
rms_threshold = 0.0
)");

    EXPECT_THROW(const TestSettings settings(file.path()), std::runtime_error);
}

// An allclose entry carrying a threshold means the file no longer says what its
// author meant — 'validator' was edited and 'rms_threshold' left behind, or the
// reverse. Either way, the file is wrong about which check runs.
TEST(TestSettingsValidatorOverrides, ThrowsOnAllcloseWithRmsThreshold)
{
    const TempTomlFile file(R"(
[meta]
version = 1

[[validator_overrides]]
filters = ["*LayernormBackward*"]
tensors = ["*::DSCALE"]
validator = "allclose"
rms_threshold = 1e-4
)");

    EXPECT_THROW(const TestSettings settings(file.path()), std::runtime_error);
}

// The same "does not say what it means" rule covers the matching-infinities spelling:
// it takes its atol/rtol from the resolved tolerance and has no threshold of its own.
TEST(TestSettingsValidatorOverrides, ThrowsOnAllcloseMatchingInfinitiesWithRmsThreshold)
{
    const TempTomlFile file(R"(
[meta]
version = 1

[[validator_overrides]]
filters = ["*SdpaFwd*"]
tensors = ["*::LSE"]
validator = "allclose_matching_infinities"
rms_threshold = 1e-4
)");

    EXPECT_THROW(const TestSettings settings(file.path()), std::runtime_error);
}

// An entry with 'tensors' but no 'filters' reads as "apply to every test" to a human,
// and is one of the likelier hand-edit mistakes. It is a load error instead, because
// a validator override is scoped to the tests whose numerics justified it.
TEST(TestSettingsValidatorOverrides, ThrowsOnMissingFilters)
{
    const TempTomlFile file(R"(
[meta]
version = 1

[[validator_overrides]]
tensors = ["*::DSCALE"]
validator = "rms"
rms_threshold = 1e-4
)");

    EXPECT_THROW(const TestSettings settings(file.path()), std::runtime_error);
}

TEST(TestSettingsValidatorOverrides, ThrowsOnEmptyFilters)
{
    const TempTomlFile file(R"(
[meta]
version = 1

[[validator_overrides]]
filters = []
tensors = ["*::DSCALE"]
validator = "rms"
rms_threshold = 1e-4
)");

    EXPECT_THROW(const TestSettings settings(file.path()), std::runtime_error);
}

// A bare value where a table belongs — the shape a mistyped array-of-tables takes.
// Reading it as "no overrides" would drop the entry and quietly grade with allclose.
// The key sits above [meta] so it lands at the document root: written below the
// header it would be a key of [meta] instead, which is a different mistake.
TEST(TestSettingsValidatorOverrides, ThrowsOnNonTableEntry)
{
    const TempTomlFile file(R"(
validator_overrides = ["*LayernormBackward*"]

[meta]
version = 1
)");

    EXPECT_THROW(const TestSettings settings(file.path()), std::runtime_error);
}

// ---------------------------------------------------------------------------
// [[test_skips]] parsing
// ---------------------------------------------------------------------------

TEST(TestSettingsParser, ParsesValidTomlWithSkips)
{
    const TempTomlFile file(R"(
[meta]
version = 1

[[test_skips]]
archs   = ["gfx1100", "gfx1101"]
filters = ["*Activation*Fp16*"]
reason  = "missing activation kernel on RDNA3"

[[test_skips]]
archs   = ["gfx942"]
filters = ["*ConvFwd3d*"]
reason  = "3d conv unimplemented on MI300"
)");

    const TestSettings settings(file.path());
    EXPECT_EQ(settings.skipEntryCount(), 2U);
}

TEST(TestSettingsParser, SkipsCoexistWithOverrides)
{
    const TempTomlFile file(R"(
[meta]
version = 1

[[tolerance_overrides]]
filters = ["*Fp16*"]
atol = 1e-3
rtol = 1e-2

[[test_skips]]
archs   = ["gfx942"]
filters = ["*Conv*"]
reason  = "test"
)");

    const TestSettings settings(file.path());
    EXPECT_EQ(settings.toleranceOverrideCount(), 1U);
    EXPECT_EQ(settings.skipEntryCount(), 1U);
}

TEST(TestSettingsParser, ParsesSkipWithoutArchsAsGlobal)
{
    // 'archs' omitted => global skip on every arch.
    const TempTomlFile file(R"(
[meta]
version = 1

[[test_skips]]
filters = ["*KnownBroken*"]
reason  = "tracked in #1234"
)");

    const TestSettings settings(file.path());
    EXPECT_EQ(settings.skipEntryCount(), 1U);
}

TEST(TestSettingsParser, ParsesSkipWithEmptyArchsAsGlobal)
{
    // 'archs = []' is also a global skip.
    const TempTomlFile file(R"(
[meta]
version = 1

[[test_skips]]
archs   = []
filters = ["*KnownBroken*"]
reason  = "tracked in #1234"
)");

    const TestSettings settings(file.path());
    EXPECT_EQ(settings.skipEntryCount(), 1U);
}

TEST(TestSettingsParser, ThrowsOnMissingSkipFilters)
{
    const TempTomlFile file(R"(
[meta]
version = 1

[[test_skips]]
archs  = ["gfx942"]
reason = "r"
)");

    EXPECT_THROW(const TestSettings settings(file.path()), std::runtime_error);
}

TEST(TestSettingsParser, ThrowsOnMissingSkipReason)
{
    const TempTomlFile file(R"(
[meta]
version = 1

[[test_skips]]
archs   = ["gfx942"]
filters = ["*test*"]
)");

    EXPECT_THROW(const TestSettings settings(file.path()), std::runtime_error);
}

TEST(TestSettingsParser, ThrowsOnEmptySkipReason)
{
    const TempTomlFile file(R"(
[meta]
version = 1

[[test_skips]]
archs   = ["gfx942"]
filters = ["*test*"]
reason  = ""
)");

    EXPECT_THROW(const TestSettings settings(file.path()), std::runtime_error);
}

// ---------------------------------------------------------------------------
// [[test_skips]] matching
// ---------------------------------------------------------------------------

TEST(TestSettingsParser, FindSkipMatchesArchSubstring)
{
    const TempTomlFile file(R"(
[meta]
version = 1

[[test_skips]]
archs   = ["gfx942"]
filters = ["*ConvFwd*"]
reason  = "no kernel"
)");

    const TestSettings settings(file.path());

    // Bare arch in TOML must match against the full ROCm-formatted device string.
    auto result
        = settings.findSkip("IntegrationGpuConvFwd2dFp16.Test", "gfx942:sramecc+:xnack-", "linux");
    ASSERT_TRUE(result.has_value());
    EXPECT_EQ(*result, "no kernel");
}

TEST(TestSettingsParser, FindSkipMatchesExactArchString)
{
    // A more-qualified arch string in TOML still matches when the device
    // string is identical (the substring check is symmetric for equality).
    const TempTomlFile file(R"(
[meta]
version = 1

[[test_skips]]
archs   = ["gfx942:xnack-"]
filters = ["*Conv*"]
reason  = "xnack-only issue"
)");

    const TestSettings settings(file.path());

    auto matched
        = settings.findSkip("IntegrationGpuConvFwd2dFp16.Test", "gfx942:sramecc+:xnack-", "linux");
    ASSERT_FALSE(matched.has_value())
        << "literal substring 'gfx942:xnack-' should not appear in 'gfx942:sramecc+:xnack-'";

    auto matchedExact
        = settings.findSkip("IntegrationGpuConvFwd2dFp16.Test", "gfx942:xnack-", "linux");
    ASSERT_TRUE(matchedExact.has_value());
}

TEST(TestSettingsParser, FindSkipReturnsNulloptOnArchMismatch)
{
    const TempTomlFile file(R"(
[meta]
version = 1

[[test_skips]]
archs   = ["gfx1100"]
filters = ["*ConvFwd*"]
reason  = "rdna3 only"
)");

    const TestSettings settings(file.path());

    auto result
        = settings.findSkip("IntegrationGpuConvFwd2dFp16.Test", "gfx942:sramecc+:xnack-", "linux");
    EXPECT_FALSE(result.has_value());
}

TEST(TestSettingsParser, FindSkipReturnsNulloptOnFilterMismatch)
{
    const TempTomlFile file(R"(
[meta]
version = 1

[[test_skips]]
archs   = ["gfx942"]
filters = ["*Batchnorm*"]
reason  = "batchnorm only"
)");

    const TestSettings settings(file.path());

    auto result
        = settings.findSkip("IntegrationGpuConvFwd2dFp16.Test", "gfx942:sramecc+:xnack-", "linux");
    EXPECT_FALSE(result.has_value());
}

TEST(TestSettingsParser, FindSkipArchScopedReturnsNulloptOnEmptyDeviceArch)
{
    // Arch-scoped rule + empty device arch => substring search fails, no skip.
    const TempTomlFile file(R"(
[meta]
version = 1

[[test_skips]]
archs   = ["gfx942"]
filters = ["*ConvFwd*"]
reason  = "r"
)");

    const TestSettings settings(file.path());

    auto result = settings.findSkip("IntegrationGpuConvFwd2dFp16.Test", "", "linux");
    EXPECT_FALSE(result.has_value());
}

TEST(TestSettingsParser, FindSkipGlobalRuleMatchesAnyArch)
{
    const TempTomlFile file(R"(
[meta]
version = 1

[[test_skips]]
filters = ["*KnownBroken*"]
reason  = "global"
)");

    const TestSettings settings(file.path());

    // Global rule fires on any arch.
    EXPECT_TRUE(
        settings.findSkip("KnownBroken.Test", "gfx942:sramecc+:xnack-", "linux").has_value());
    EXPECT_TRUE(settings.findSkip("KnownBroken.Test", "gfx1100", "linux").has_value());
    EXPECT_TRUE(settings.findSkip("KnownBroken.Test", "anything", "linux").has_value());
    // ...even when the device arch could not be detected.
    EXPECT_TRUE(settings.findSkip("KnownBroken.Test", "", "linux").has_value());

    // But filter still has to match.
    EXPECT_FALSE(settings.findSkip("Other.Test", "gfx942", "linux").has_value());
}

TEST(TestSettingsParser, FindSkipReturnsNulloptWhenNoSkipsConfigured)
{
    const TempTomlFile file(R"(
[meta]
version = 1
)");

    const TestSettings settings(file.path());

    auto result = settings.findSkip("AnyTest.Name", "gfx942", "linux");
    EXPECT_FALSE(result.has_value());
}

TEST(TestSettingsParser, FindSkipFirstMatchWins)
{
    const TempTomlFile file(R"(
[meta]
version = 1

[[test_skips]]
archs   = ["gfx942"]
filters = ["*ConvFwd*"]
reason  = "first"

[[test_skips]]
archs   = ["gfx942"]
filters = ["*ConvFwd*Fp16*"]
reason  = "second more specific"
)");

    const TestSettings settings(file.path());

    auto result = settings.findSkip("IntegrationGpuConvFwd2dFp16.Test", "gfx942", "linux");
    ASSERT_TRUE(result.has_value());
    EXPECT_EQ(*result, "first");
}

TEST(TestSettingsParser, FindSkipMatchesAnyArchInList)
{
    const TempTomlFile file(R"(
[meta]
version = 1

[[test_skips]]
archs   = ["gfx1100", "gfx1101", "gfx942"]
filters = ["*ConvFwd*"]
reason  = "broad arch list"
)");

    const TestSettings settings(file.path());

    EXPECT_TRUE(
        settings.findSkip("IntegrationGpuConvFwd.Test", "gfx942:xnack-", "linux").has_value());
    EXPECT_TRUE(settings.findSkip("IntegrationGpuConvFwd.Test", "gfx1100", "linux").has_value());
    EXPECT_FALSE(settings.findSkip("IntegrationGpuConvFwd.Test", "gfx906", "linux").has_value());
}

// ---------------------------------------------------------------------------
// [[test_skips]] platforms
// ---------------------------------------------------------------------------

TEST(TestSettingsParser, ParsesSkipWithPlatforms)
{
    const TempTomlFile file(R"(
[meta]
version = 1

[[test_skips]]
archs     = ["gfx1100"]
platforms = ["windows"]
filters   = ["*Foo*"]
reason    = "windows + RDNA3 only"
)");

    const TestSettings settings(file.path());
    EXPECT_EQ(settings.skipEntryCount(), 1U);
}

TEST(TestSettingsParser, FindSkipMatchesPlatform)
{
    const TempTomlFile file(R"(
[meta]
version = 1

[[test_skips]]
platforms = ["windows"]
filters   = ["*Foo*"]
reason    = "windows-only"
)");

    const TestSettings settings(file.path());

    auto winMatch = settings.findSkip("Foo.Test", "gfx942", "windows");
    ASSERT_TRUE(winMatch.has_value());
    EXPECT_EQ(*winMatch, "windows-only");

    auto linuxMiss = settings.findSkip("Foo.Test", "gfx942", "linux");
    EXPECT_FALSE(linuxMiss.has_value());
}

TEST(TestSettingsParser, FindSkipMatchesAnyPlatformInList)
{
    const TempTomlFile file(R"(
[meta]
version = 1

[[test_skips]]
platforms = ["windows", "linux"]
filters   = ["*Foo*"]
reason    = "broken everywhere"
)");

    const TestSettings settings(file.path());

    EXPECT_TRUE(settings.findSkip("Foo.Test", "gfx942", "windows").has_value());
    EXPECT_TRUE(settings.findSkip("Foo.Test", "gfx942", "linux").has_value());
}

TEST(TestSettingsParser, FindSkipPlatformIsExactNotSubstring)
{
    // Unlike archs, platform matching is exact equality. "win" must not match
    // "windows".
    const TempTomlFile file(R"(
[meta]
version = 1

[[test_skips]]
platforms = ["win"]
filters   = ["*Foo*"]
reason    = "should not fire"
)");

    const TestSettings settings(file.path());
    auto result = settings.findSkip("Foo.Test", "gfx942", "windows");
    EXPECT_FALSE(result.has_value());
}

TEST(TestSettingsParser, FindSkipOmittedPlatformsMatchesAny)
{
    // No 'platforms' field => entry matches any platform (the existing
    // arch-only behavior is unchanged).
    const TempTomlFile file(R"(
[meta]
version = 1

[[test_skips]]
archs   = ["gfx942"]
filters = ["*Foo*"]
reason  = "arch-only rule"
)");

    const TestSettings settings(file.path());

    EXPECT_TRUE(settings.findSkip("Foo.Test", "gfx942", "windows").has_value());
    EXPECT_TRUE(settings.findSkip("Foo.Test", "gfx942", "linux").has_value());
}

TEST(TestSettingsParser, FindSkipArchAndPlatformBothRequired)
{
    // When both 'archs' and 'platforms' are set, BOTH must match.
    const TempTomlFile file(R"(
[meta]
version = 1

[[test_skips]]
archs     = ["gfx1100"]
platforms = ["windows"]
filters   = ["*Foo*"]
reason    = "windows + gfx1100 only"
)");

    const TestSettings settings(file.path());

    // Both match
    EXPECT_TRUE(settings.findSkip("Foo.Test", "gfx1100", "windows").has_value());
    // Wrong arch
    EXPECT_FALSE(settings.findSkip("Foo.Test", "gfx942", "windows").has_value());
    // Wrong platform
    EXPECT_FALSE(settings.findSkip("Foo.Test", "gfx1100", "linux").has_value());
}

// ---------------------------------------------------------------------------
// [conv_fwd_tolerance]
// ---------------------------------------------------------------------------

TEST(TestSettingsParser, ConvFwdSummationOrderIsUnsetWhenTheFileSaysNothing)
{
    const TempTomlFile file(R"(
[meta]
version = 1
)");
    const TestSettings settings(file.path());
    EXPECT_FALSE(settings.convFwdSummationOrder("float").has_value());
}

TEST(TestSettingsParser, ParsesTheFloatSummationOrder)
{
    const TempTomlFile file(R"(
[meta]
version = 1

[conv_fwd_tolerance.float]
summation_order = 9.5
)");
    const TestSettings settings(file.path());
    ASSERT_TRUE(settings.convFwdSummationOrder("float").has_value());
    EXPECT_DOUBLE_EQ(*settings.convFwdSummationOrder("float"), 9.5);
    // Only the float table exists: nothing is set for another output type.
    EXPECT_FALSE(settings.convFwdSummationOrder("half").has_value());
    EXPECT_FALSE(settings.convFwdSummationOrder("bfloat16").has_value());
}

TEST(TestSettingsParser, AnIntegerSummationOrderIsANumber)
{
    const TempTomlFile file(R"(
[meta]
version = 1

[conv_fwd_tolerance.float]
summation_order = 8
)");
    const TestSettings settings(file.path());
    ASSERT_TRUE(settings.convFwdSummationOrder("float").has_value());
    EXPECT_DOUBLE_EQ(*settings.convFwdSummationOrder("float"), 8.0);
}

TEST(TestSettingsParser, RejectsASummationOrderThatIsNotFiniteAndPositive)
{
    for(const char* bad : {"0", "0.0", "-1.5", "inf", "-inf", "nan"})
    {
        const TempTomlFile file(std::string(R"(
[meta]
version = 1

[conv_fwd_tolerance.float]
summation_order = )") + bad + "\n");
        EXPECT_THROW(const TestSettings settings(file.path()), std::runtime_error) << bad;
    }
}

TEST(TestSettingsParser, RejectsASummationOrderOfTheWrongType)
{
    for(const char* bad : {R"("9")", "true", "[9.0]", "{ a = 1 }"})
    {
        const TempTomlFile file(std::string(R"(
[meta]
version = 1

[conv_fwd_tolerance.float]
summation_order = )") + bad + "\n");
        EXPECT_THROW(const TestSettings settings(file.path()), std::runtime_error) << bad;
    }
}

TEST(TestSettingsParser, RejectsAnUnknownConvFwdToleranceTypeOrKey)
{
    const std::vector<std::string> bad = {
        // an output type the harness does not read
        "[conv_fwd_tolerance.half]\nsummation_order = 2.0\n",
        "[conv_fwd_tolerance.bfloat16]\nsummation_order = 2.0\n",
        // a term it does not read
        "[conv_fwd_tolerance.float]\npartial_result = 12.0\n",
        "[conv_fwd_tolerance.float]\nsummation_order = 2.0\nextra = 1\n",
        // not tables
        "[conv_fwd_tolerance]\nfloat = 9.0\n",
    };
    for(const auto& text : bad)
    {
        const TempTomlFile file("[meta]\nversion = 1\n\n" + text);
        EXPECT_THROW(const TestSettings settings(file.path()), std::runtime_error) << text;
    }
}

TEST(TestSettingsParser, RejectsAConvFwdToleranceThatIsNotATable)
{
    const TempTomlFile file(R"(conv_fwd_tolerance = 9.0

[meta]
version = 1
)");
    EXPECT_THROW(const TestSettings settings(file.path()), std::runtime_error);
}

// A top-level key the loader does not read is an error: a misspelt section name would otherwise
// leave its setting out of the file without a word.
TEST(TestSettingsParser, RejectsATopLevelKeyThatIsNoTable)
{
    const std::vector<std::string> bad = {
        // a misspelt section of each kind
        "[conv_fwd_tolerence.float]\nsummation_order = 9.0\n",
        "[[tolerance_override]]\nfilters = [\"*\"]\natol = 1.0\nrtol = 1.0\n",
        "[[validator_override]]\nfilters = [\"*\"]\ntensors = [\"*\"]\nvalidator = \"rms\"\n"
        "rms_threshold = 1e-4\n",
        "[[test_skip]]\nfilters = [\"*\"]\nreason = \"x\"\n",
    };
    for(const auto& text : bad)
    {
        const TempTomlFile file("[meta]\nversion = 1\n\n" + text);
        EXPECT_THROW(const TestSettings settings(file.path()), std::runtime_error) << text;
    }
    // a key that is no section at all, before the first table (after [meta] it would be its)
    const TempTomlFile loose("unknown = 1\n\n[meta]\nversion = 1\n");
    EXPECT_THROW(const TestSettings settings(loose.path()), std::runtime_error);
}

TEST(TestSettingsParser, AcceptsEveryTopLevelKeyOfTheSchemaInOneFile)
{
    const TempTomlFile file(R"([meta]
version = 1

[[tolerance_overrides]]
filters = ["*"]
atol = 1.0
rtol = 1.0

[[validator_overrides]]
filters = ["*"]
tensors = ["*"]
validator = "allclose"

[[test_skips]]
filters = ["*"]
reason = "known"

[conv_fwd_tolerance.float]
summation_order = 9.0
)");
    const TestSettings settings(file.path());
    EXPECT_EQ(settings.toleranceOverrideCount(), 1u);
    EXPECT_EQ(settings.validatorOverrideCount(), 1u);
    EXPECT_EQ(settings.skipEntryCount(), 1u);
    EXPECT_TRUE(settings.convFwdSummationOrder("float").has_value());
}

namespace
{

// The load error text of a settings file with `body` after the meta table; empty when it loads.
std::string toleranceLoadError(const std::string& body)
{
    const TempTomlFile file("[meta]\nversion = 1\n" + body);
    try
    {
        const TestSettings settings(file.path());
    }
    catch(const std::runtime_error& e)
    {
        return e.what();
    }
    return "";
}

} // namespace

TEST(TestSettingsToleranceRules, ToleranceOverrideWithWhenNeedsNoFilters)
{
    const TempTomlFile withoutTicket(R"(
[meta]
version = 1

[[tolerance_overrides]]
reason = "wider bound"
when = { dtype = "bf16" }
atol = 0.5
rtol = 0.25
)");
    const TestSettings loaded(withoutTicket.path());
    ASSERT_EQ(loaded.toleranceRules().size(), 1U);
    const auto& rule = loaded.toleranceRules()[0];
    EXPECT_TRUE(rule.filters.empty());
    EXPECT_TRUE(rule.ticket.empty());
    EXPECT_EQ(rule.reason, "wider bound");
    ASSERT_EQ(rule.when.size(), 1U);
    EXPECT_EQ(rule.when[0].key, "dtype");
    EXPECT_FLOAT_EQ(rule.atol, 0.5F);
    EXPECT_FLOAT_EQ(rule.rtol, 0.25F);

    const TempTomlFile withTicket(R"(
[meta]
version = 1

[[tolerance_overrides]]
ticket = "T-1"
reason = "wider bound"
when = { dtype = "bf16" }
atol = 0.5
rtol = 0.25
)");
    const TestSettings ticketed(withTicket.path());
    ASSERT_EQ(ticketed.toleranceRules().size(), 1U);
    EXPECT_EQ(ticketed.toleranceRules()[0].ticket, "T-1");

    const std::string neither = toleranceLoadError(R"(
[[tolerance_overrides]]
reason = "r"
atol = 0.5
rtol = 0.25
)");
    EXPECT_NE(neither.find("filters"), std::string::npos) << neither;
    EXPECT_NE(neither.find("when"), std::string::npos) << neither;

    const TempTomlFile plain(R"(
[meta]
version = 1

[[tolerance_overrides]]
filters = ["*Name*"]
atol = 0.5
rtol = 0.25
)");
    const TestSettings plainSettings(plain.path());
    ASSERT_EQ(plainSettings.toleranceRules().size(), 1U);
    EXPECT_TRUE(plainSettings.toleranceRules()[0].when.empty());
    EXPECT_TRUE(plainSettings.toleranceRules()[0].reason.empty());
}

TEST(TestSettingsToleranceRules, ToleranceOverrideWithWhenNeedsAReason)
{
    const std::string missing = toleranceLoadError(R"(
[[tolerance_overrides]]
ticket = "T-1"
when = { dtype = "bf16" }
atol = 0.5
rtol = 0.25
)");
    EXPECT_NE(missing.find("[[tolerance_overrides]] entry with 'when' missing 'reason'"),
              std::string::npos)
        << missing;

    const std::string empty = toleranceLoadError(R"(
[[tolerance_overrides]]
ticket = "T-1"
reason = ""
when = { dtype = "bf16" }
atol = 0.5
rtol = 0.25
)");
    EXPECT_NE(empty.find("[[tolerance_overrides]] entry with 'when' missing 'reason'"),
              std::string::npos)
        << empty;
}

TEST(TestSettingsToleranceRules, NameLookupIgnoresRunnerEntries)
{
    const TempTomlFile file(R"(
[meta]
version = 1

[[tolerance_overrides]]
filters = ["*Name*"]
atol = 1.0
rtol = 0.5

[[tolerance_overrides]]
filters = ["*Name*"]
reason = "r"
when = { dtype = "bf16" }
atol = 2.0
rtol = 0.5

[[tolerance_overrides]]
filters = ["*Name*"]
archs = ["gfx942"]
atol = 3.0
rtol = 0.5

[[tolerance_overrides]]
filters = ["*Name*"]
op = "sdpa_fwd"
atol = 4.0
rtol = 0.5

[[tolerance_overrides]]
filters = ["*Name*"]
platforms = ["linux"]
atol = 5.0
rtol = 0.5

[[tolerance_overrides]]
filters = ["*"]
reason = "r"
when = {}
atol = 6.0
rtol = 0.5

[[tolerance_overrides]]
filters = ["*"]
archs = []
atol = 7.0
rtol = 0.5

[[tolerance_overrides]]
filters = ["*"]
platforms = []
atol = 8.0
rtol = 0.5

[[tolerance_overrides]]
filters = ["*Name*"]
tensors = ["*::dQ"]
atol = 9.0
rtol = 0.5

[[tolerance_overrides]]
filters = ["*Name*"]
tensors = []
atol = 10.0
rtol = 0.5
)");
    const TestSettings settings(file.path());
    EXPECT_EQ(settings.toleranceRules().size(), 10U);
    const auto found = settings.findToleranceOverride("MyNameTest");
    ASSERT_TRUE(found.has_value());
    EXPECT_FLOAT_EQ(found->atol, 1.0F);
}

TEST(TestSettingsToleranceRules, SelectorThatIsNotAnArrayIsALoadError)
{
    const char* const keys[] = {"filters = \"*Alpha*\"",
                                "archs = \"gfx942\"",
                                "platforms = \"linux\"",
                                "tensors = \"*::dQ\""};
    for(const char* key : keys)
    {
        const std::string error = toleranceLoadError(std::string(R"(
[[tolerance_overrides]]
reason = "r"
when = { dtype = "bf16" }
atol = 0.5
rtol = 0.25
)") + key + "\n");
        const std::string name = std::string(key).substr(0, std::string(key).find(' '));
        EXPECT_NE(error.find("'" + name + "'"), std::string::npos) << key << ": " << error;
        EXPECT_NE(error.find("array"), std::string::npos) << key << ": " << error;
    }
}

TEST(TestSettingsToleranceRules, UnknownKeyIsALoadErrorThatNamesTheKeyAndTheEntry)
{
    const std::string error = toleranceLoadError(R"(
[[tolerance_overrides]]
filters = ["*Alpha*"]
atol = 0.5
rtol = 0.25

[[tolerance_overrides]]
filters = ["*Alpha*"]
atol = 0.5
rtol = 0.25
tensor = ["*::dQ"]
)");
    EXPECT_NE(error.find("'tensor'"), std::string::npos) << error;
    EXPECT_NE(error.find("entry 2"), std::string::npos) << error;
}

TEST(TestSettingsToleranceRules, EveryAllowedKeyLoads)
{
    const TempTomlFile file(R"(
[meta]
version = 1

[[tolerance_overrides]]
filters = ["*Alpha*"]
atol = 0.5
rtol = 0.25
ticket = "T-1"
reason = "r"
op = "sdpa_bwd"
archs = ["gfx942"]
platforms = ["linux"]
when = { dtype = "bf16" }
tensors = ["*::dQ", "uid=4"]
)");
    const TestSettings settings(file.path());
    ASSERT_EQ(settings.toleranceRules().size(), 1U);
    const auto& rule = settings.toleranceRules()[0];
    EXPECT_EQ(rule.ticket, "T-1");
    EXPECT_EQ(rule.reason, "r");
    EXPECT_EQ(rule.op, "sdpa_bwd");
    EXPECT_EQ(rule.archs.size(), 1U);
    EXPECT_EQ(rule.platforms.size(), 1U);
    EXPECT_EQ(rule.when.size(), 1U);
    ASSERT_EQ(rule.tensors.size(), 2U);
    EXPECT_EQ(rule.tensors[1], "uid=4");
    EXPECT_TRUE(rule.runnerOnly);
}

TEST(TestSettingsToleranceRules, EmptyStringInTensorsIsALoadError)
{
    const std::string error = toleranceLoadError(R"(
[[tolerance_overrides]]
filters = ["*Alpha*"]
atol = 0.5
rtol = 0.25
tensors = ["*::dQ", ""]
)");
    EXPECT_NE(error.find("'tensors'"), std::string::npos) << error;
}

// ---------------------------------------------------------------------------
// [sdpa_bwd_tolerance]
// ---------------------------------------------------------------------------

TEST(TestSettingsSdpaBwdTolerance, LoadsTheKeysOfASectionAndOfItsArchitectureTable)
{
    const TempTomlFile file(R"(
[meta]
version = 1

[sdpa_bwd_tolerance.fp16]
lambda_dq = 0.9
lambda_dk = 0.6
lambda_dv = 0.5
lambda_dbias = 0.3
floor = 3e-5

[sdpa_bwd_tolerance.fp16.gfx942]
lambda_dv = 4.0

[sdpa_bwd_tolerance.bf16]
lambda_dk = 2
)");
    const TestSettings settings(file.path());

    const auto plain = settings.sdpaBwdToleranceOverride("fp16", "gfx1100");
    EXPECT_EQ(plain.lambdaDq, 0.9);
    EXPECT_EQ(plain.lambdaDk, 0.6);
    EXPECT_EQ(plain.lambdaDv, 0.5);
    EXPECT_EQ(plain.lambdaDbias, 0.3);
    EXPECT_EQ(plain.floorAtol, 3e-5);

    const auto onGfx942 = settings.sdpaBwdToleranceOverride("fp16", "gfx942");
    EXPECT_EQ(onGfx942.lambdaDv, 4.0);
    EXPECT_EQ(onGfx942.lambdaDq, 0.9);

    // Every key is optional: the keys of a section that omits them stay empty.
    const auto bf16 = settings.sdpaBwdToleranceOverride("bf16", "gfx942");
    EXPECT_EQ(bf16.lambdaDk, 2.0);
    EXPECT_FALSE(bf16.lambdaDq.has_value());
    EXPECT_FALSE(bf16.lambdaDv.has_value());
    EXPECT_FALSE(bf16.lambdaDbias.has_value());
    EXPECT_FALSE(bf16.floorAtol.has_value());

    const auto fp32 = settings.sdpaBwdToleranceOverride("fp32", "gfx942");
    EXPECT_FALSE(fp32.lambdaDq.has_value());
    EXPECT_FALSE(fp32.floorAtol.has_value());
}

TEST(TestSettingsSdpaBwdTolerance, AFileWithoutTheSectionSetsNothing)
{
    const TempTomlFile file("[meta]\nversion = 1\n");
    const TestSettings settings(file.path());
    const auto none = settings.sdpaBwdToleranceOverride("fp16", "gfx942");
    EXPECT_FALSE(none.lambdaDq.has_value());
    EXPECT_FALSE(none.lambdaDk.has_value());
    EXPECT_FALSE(none.lambdaDv.has_value());
    EXPECT_FALSE(none.lambdaDbias.has_value());
    EXPECT_FALSE(none.floorAtol.has_value());
}

TEST(TestSettingsSdpaBwdTolerance, RejectsInputThatTheLoaderDoesNotRead)
{
    const std::vector<std::pair<std::string, std::string>> bad = {
        // an output type other than bf16, fp16 and fp32
        {"[sdpa_bwd_tolerance.float]\nlambda_dq = 1.0\n", "float"},
        {"[sdpa_bwd_tolerance.half]\nlambda_dq = 1.0\n", "half"},
        // a key other than the five
        {"[sdpa_bwd_tolerance.fp16]\nlambda_dx = 1.0\n", "lambda_dx"},
        {"[sdpa_bwd_tolerance.fp16]\ntau = 1.0\n", "tau"},
        {"[sdpa_bwd_tolerance.fp16.gfx942]\ntau = 1.0\n", "tau"},
        // a nested table below an architecture table
        {"[sdpa_bwd_tolerance.fp16.gfx942.inner]\nlambda_dq = 1.0\n", "inner"},
        // a value where a table is due
        {"[sdpa_bwd_tolerance]\nfp16 = 1.0\n", "fp16"},
        {"[sdpa_bwd_tolerance.fp16]\ngfx942 = 1.0\n", "gfx942"},
        // a lambda that is negative, not a number, infinite or of the wrong type
        {"[sdpa_bwd_tolerance.fp16]\nlambda_dk = -0.5\n", "lambda_dk"},
        {"[sdpa_bwd_tolerance.fp16]\nlambda_dq = nan\n", "lambda_dq"},
        {"[sdpa_bwd_tolerance.fp16]\nlambda_dv = inf\n", "lambda_dv"},
        {"[sdpa_bwd_tolerance.fp16]\nlambda_dbias = -inf\n", "lambda_dbias"},
        {"[sdpa_bwd_tolerance.fp16]\nlambda_dq = \"1.0\"\n", "lambda_dq"},
        {"[sdpa_bwd_tolerance.fp16.gfx942]\nlambda_dv = -1.0\n", "gfx942"},
        // a floor that is zero, negative, not a number or infinite
        {"[sdpa_bwd_tolerance.fp16]\nfloor = 0\n", "floor"},
        {"[sdpa_bwd_tolerance.fp16]\nfloor = 0.0\n", "floor"},
        {"[sdpa_bwd_tolerance.fp16]\nfloor = -1e-5\n", "floor"},
        {"[sdpa_bwd_tolerance.fp16]\nfloor = nan\n", "floor"},
        {"[sdpa_bwd_tolerance.fp16]\nfloor = inf\n", "floor"},
        // a misspelt section
        {"[sdpa_bwd_tolerence.fp16]\nlambda_dq = 1.0\n", "sdpa_bwd_tolerence"},
    };
    for(const auto& [text, expected] : bad)
    {
        const std::string error = toleranceLoadError("\n" + text);
        EXPECT_NE(error.find(expected), std::string::npos) << text << " -> " << error;
    }

    const TempTomlFile notATable("sdpa_bwd_tolerance = 1.0\n\n[meta]\nversion = 1\n");
    EXPECT_THROW(const TestSettings settings(notATable.path()), std::runtime_error);
}

TEST(TestSettingsSdpaBwdTolerance, ALambdaOfZeroLoadsAndIsReturned)
{
    const TempTomlFile file(R"(
[meta]
version = 1

[sdpa_bwd_tolerance.fp32]
lambda_dq = 0
lambda_dk = 0.0
lambda_dv = 0.0
lambda_dbias = 0.0
)");
    const TestSettings settings(file.path());
    const auto zero = settings.sdpaBwdToleranceOverride("fp32", "gfx942");
    ASSERT_TRUE(zero.lambdaDq.has_value());
    ASSERT_TRUE(zero.lambdaDk.has_value());
    ASSERT_TRUE(zero.lambdaDv.has_value());
    ASSERT_TRUE(zero.lambdaDbias.has_value());
    EXPECT_EQ(*zero.lambdaDq, 0.0);
    EXPECT_EQ(*zero.lambdaDk, 0.0);
    EXPECT_EQ(*zero.lambdaDv, 0.0);
    EXPECT_EQ(*zero.lambdaDbias, 0.0);
}

// The architecture table applies to the device name that contains its name. The runner passes the
// name up to the first ':'; the bundle harness passes the full name.
TEST(TestSettingsSdpaBwdTolerance, TheArchitectureTableAppliesOnlyToItsDevice)
{
    const TempTomlFile file(R"(
[meta]
version = 1

[sdpa_bwd_tolerance.fp16]
lambda_dv = 1.0

[sdpa_bwd_tolerance.fp16.gfx942]
lambda_dv = 4.0
)");
    const TestSettings settings(file.path());
    EXPECT_EQ(settings.sdpaBwdToleranceOverride("fp16", "gfx942").lambdaDv, 4.0);
    EXPECT_EQ(settings.sdpaBwdToleranceOverride("fp16", "gfx942:sramecc+:xnack-").lambdaDv, 4.0);
    EXPECT_EQ(settings.sdpaBwdToleranceOverride("fp16", "gfx950").lambdaDv, 1.0);

    const TempTomlFile withColon(R"(
[meta]
version = 1

[sdpa_bwd_tolerance.fp16."gfx942:sramecc+"]
lambda_dv = 4.0
)");
    const TestSettings colonSettings(withColon.path());
    EXPECT_EQ(colonSettings.sdpaBwdToleranceOverride("fp16", "gfx942:sramecc+:xnack-").lambdaDv,
              4.0);
    EXPECT_FALSE(colonSettings.sdpaBwdToleranceOverride("fp16", "gfx942").lambdaDv.has_value());
}

// The architecture table with the longest matching name wins for each key that both set. A key
// that only a shorter table sets still applies, a table that does not match is ignored, and
// without a match only the section applies.
TEST(TestSettingsSdpaBwdTolerance, TheLongestMatchingArchitectureNameWinsPerKey)
{
    const TempTomlFile file(R"(
[meta]
version = 1

[sdpa_bwd_tolerance.fp16]
lambda_dq = 0.5
lambda_dk = 1.0
lambda_dv = 1.0
floor = 1e-5

[sdpa_bwd_tolerance.fp16.gfx9]
lambda_dk = 2.0
lambda_dv = 2.0

[sdpa_bwd_tolerance.fp16.gfx942]
lambda_dv = 3.0

[sdpa_bwd_tolerance.fp16.gfx950]
lambda_dv = 9.0
lambda_dq = 9.0
)");
    const TestSettings settings(file.path());

    const auto raw = settings.sdpaBwdToleranceOverride("fp16", "gfx942:sramecc+:xnack-");
    EXPECT_EQ(raw.lambdaDv, 3.0);
    EXPECT_EQ(raw.lambdaDk, 2.0);
    EXPECT_EQ(raw.lambdaDq, 0.5);
    EXPECT_EQ(raw.floorAtol, 1e-5);

    const auto other = settings.sdpaBwdToleranceOverride("fp16", "gfx1100");
    EXPECT_EQ(other.lambdaDv, 1.0);
    EXPECT_EQ(other.lambdaDk, 1.0);
}

// The order that decides is the length of the name, not the alphabet. "2:sramecc" sorts before
// "gfx" and is longer, so it wins. Two names of the same length apply in name order and the later
// name wins.
TEST(TestSettingsSdpaBwdTolerance, LengthDecidesBeforeNameOrder)
{
    const TempTomlFile file(R"(
[meta]
version = 1

[sdpa_bwd_tolerance.fp16."gfx"]
lambda_dq = 8.0
lambda_dbias = 0.5

[sdpa_bwd_tolerance.fp16."2:sramecc"]
lambda_dq = 7.0

[sdpa_bwd_tolerance.fp16."942"]
lambda_dbias = 0.25
lambda_dk = 0.75
)");
    const TestSettings settings(file.path());
    const auto raw = settings.sdpaBwdToleranceOverride("fp16", "gfx942:sramecc+:xnack-");
    EXPECT_EQ(raw.lambdaDq, 7.0);
    EXPECT_EQ(raw.lambdaDbias, 0.5);
    EXPECT_EQ(raw.lambdaDk, 0.75);
}

// NOLINTEND(readability-identifier-naming)
