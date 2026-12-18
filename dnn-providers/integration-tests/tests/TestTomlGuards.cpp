// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include <cstdint>
#include <fstream>
#include <optional>
#include <string>
#include <vector>

#include <hipdnn_data_sdk/types.hpp>
#include <hipdnn_data_sdk/utilities/Tensor.hpp>
#include <hipdnn_flatbuffers_sdk/data_objects/data_types_generated.h>
#include <hipdnn_test_sdk/utilities/ScratchDirectory.hpp>

#include "harness/TestSettings.hpp"
#include "harness/TomlGuards.hpp"
#include "harness/ValidationSite.hpp"
#include "harness/bundle/OutputComparison.hpp"
#include "harness/tolerance/ToleranceResolver.hpp"

using hipdnn_integration_tests::applyTomlToleranceOverride;
using hipdnn_integration_tests::checkTomlSkip;
using hipdnn_integration_tests::currentTestName;
using hipdnn_integration_tests::findTomlToleranceOverride;
using hipdnn_integration_tests::findTomlValidatorOverride;
using hipdnn_integration_tests::gradingForTensor;
using hipdnn_integration_tests::TestSettings;
using hipdnn_integration_tests::ToleranceOverride;
using hipdnn_integration_tests::ValidatorOverride;
using hipdnn_integration_tests::ValidatorOverrideKind;
using hipdnn_integration_tests::bundle::ValidatorKind;

// NOLINTBEGIN(readability-identifier-naming) -- gtest macro-generated names

namespace
{

// The engine TOML the fp8 output test grades under. Its filter matches no other test.
TestSettings fp8OverrideSettings()
{
    const auto dir = hipdnn_test_sdk::utilities::claimScratchDirectory("toml_guards");
    const auto path = dir.path() / "settings.toml";
    {
        std::ofstream ofs(path);
        ofs << R"(
[meta]
version = 1

[[tolerance_overrides]]
filters = ["TestTomlGuards.GradingForTensorFp8Output*"]
atol = 0.5
rtol = 0.25
)";
    }
    return TestSettings(path);
}

} // namespace

// ---------------------------------------------------------------------------
// currentTestName — pure gtest, no TestConfig dependency
// ---------------------------------------------------------------------------

TEST(TestTomlGuards, NameReturnsExpectedFormat)
{
    const auto name = currentTestName();
    EXPECT_EQ(name, "TestTomlGuards.NameReturnsExpectedFormat");
}

TEST(TestTomlGuards, NameContainsDot)
{
    const auto name = currentTestName();
    EXPECT_NE(name.find('.'), std::string::npos);
}

// ---------------------------------------------------------------------------
// checkTomlSkip / applyTomlToleranceOverride — empty-name early-return path
// ---------------------------------------------------------------------------

TEST(TestTomlGuards, CheckTomlSkipReturnsNulloptForEmptyName)
{
    EXPECT_EQ(checkTomlSkip(""), std::nullopt);
}

TEST(TestTomlGuards, ApplyTomlToleranceOverrideReturnsFalseForEmptyName)
{
    float atol = 1.0f;
    float rtol = 1.0f;
    EXPECT_FALSE(applyTomlToleranceOverride("", atol, rtol));
    EXPECT_FLOAT_EQ(atol, 1.0f);
    EXPECT_FLOAT_EQ(rtol, 1.0f);
}

TEST(TestTomlGuards, FindTomlValidatorOverrideReturnsNulloptForEmptyName)
{
    EXPECT_FALSE(findTomlValidatorOverride(nullptr, "", "LayernormBackward_0::DSCALE").has_value());
}

// ---------------------------------------------------------------------------
// checkTomlSkip / applyTomlToleranceOverride — no TOML loaded
//
// TestConfig is initialized (by TestConfigInitialized in TestTestConfig.cpp,
// same binary) without a settings file, so findSkipForTest / findToleranceOverride
// return nullopt for any test name.
// ---------------------------------------------------------------------------

TEST(TestTomlGuards, CheckTomlSkipReturnsNulloptWhenNoSettings)
{
    EXPECT_EQ(checkTomlSkip("SomeTest.Name"), std::nullopt);
}

TEST(TestTomlGuards, ApplyTomlToleranceOverrideReturnsFalseWhenNoSettings)
{
    float atol = 1.0f;
    float rtol = 1.0f;
    EXPECT_FALSE(applyTomlToleranceOverride("SomeTest.Name", atol, rtol));
    EXPECT_FLOAT_EQ(atol, 1.0f);
    EXPECT_FLOAT_EQ(rtol, 1.0f);
}

// The default is allclose, and it is the absence of a matching [[validator_overrides]]
// entry that expresses it — no config, no selected validator, on either harness.
TEST(TestTomlGuards, FindTomlValidatorOverrideReturnsNulloptWhenNoSettings)
{
    EXPECT_FALSE(findTomlValidatorOverride(nullptr, "SomeTest.Name", "LayernormBackward_0::DSCALE")
                     .has_value());
}

// Both harnesses grade every output tensor through gradingForTensor, so the no-config
// answer is the contract the whole suite runs under: the caller's own tolerance, graded
// by allclose.
TEST(TestTomlGuards, GradingForTensorKeepsTheCallersToleranceWhenNoSettings)
{
    const auto grading
        = gradingForTensor("SomeTest.Name", "LayernormBackward_0::DSCALE", nullptr, 1e-3f, 2e-3f);

    EXPECT_EQ(grading.kind, ValidatorKind::ALLCLOSE);
    EXPECT_FLOAT_EQ(grading.atol, 1e-3f);
    EXPECT_FLOAT_EQ(grading.rtol, 2e-3f);
}

// ---------------------------------------------------------------------------
// gradingForTensor — overrides resolved by the caller, no TestConfig dependency
// ---------------------------------------------------------------------------

// A matching-infinities entry still grades every finite element by atol/rtol, so with no
// [[tolerance_overrides]] entry it has to keep the tolerance the harness resolved.
TEST(TestTomlGuards, GradingForTensorMatchingInfinitiesKeepsTheCallersTolerance)
{
    const ValidatorOverride matchingInfinities{ValidatorOverrideKind::ALLCLOSE_MATCHING_INFINITIES,
                                               0.0f};

    const auto grading = gradingForTensor(
        "SdpaFwd.Masked", "SdpaFwd_0::LSE", matchingInfinities, std::nullopt, 1e-3f, 2e-3f);

    EXPECT_EQ(grading.kind, ValidatorKind::ALLCLOSE_MATCHING_INFINITIES);
    EXPECT_FLOAT_EQ(grading.atol, 1e-3f);
    EXPECT_FLOAT_EQ(grading.rtol, 2e-3f);
}

TEST(TestTomlGuards, GradingForTensorMatchingInfinitiesAppliesTheToleranceOverride)
{
    const ValidatorOverride matchingInfinities{ValidatorOverrideKind::ALLCLOSE_MATCHING_INFINITIES,
                                               0.0f};
    const ToleranceOverride tomlTolerance{5e-2f, 6e-2f};

    const auto grading = gradingForTensor(
        "SdpaFwd.Masked", "SdpaFwd_0::LSE", matchingInfinities, tomlTolerance, 1e-3f, 2e-3f);

    EXPECT_EQ(grading.kind, ValidatorKind::ALLCLOSE_MATCHING_INFINITIES);
    EXPECT_FLOAT_EQ(grading.atol, 5e-2f);
    EXPECT_FLOAT_EQ(grading.rtol, 6e-2f);
}

// The tolerance the harness resolves for a half or bfloat16 convolution-forward output is the
// dynamic one, passed here as the fallback. A [[tolerance_overrides]] entry replaces it, and
// replaces it whole: neither of the dynamic atol and rtol survives.
TEST(TestTomlGuards, GradingForTensorToleranceOverrideReplacesTheCallersTolerance)
{
    const ToleranceOverride tomlTolerance{0.5f, 0.25f};

    const auto grading = gradingForTensor("ConvolutionFwd.Fp16Case",
                                          "ConvolutionFwd_0::Y",
                                          std::nullopt,
                                          tomlTolerance,
                                          2.3e-2f,
                                          1.95e-3f);

    EXPECT_EQ(grading.kind, ValidatorKind::ALLCLOSE);
    EXPECT_FLOAT_EQ(grading.atol, 0.5f);
    EXPECT_FLOAT_EQ(grading.rtol, 0.25f);
}

// An explicit allclose entry takes the same path as no entry, so a tolerance override still
// applies to it.
TEST(TestTomlGuards, GradingForTensorExplicitAllcloseKeepsTheToleranceOverride)
{
    const ValidatorOverride allclose{ValidatorOverrideKind::ALLCLOSE, 0.0f};
    const ToleranceOverride tomlTolerance{0.5f, 0.25f};

    const auto grading = gradingForTensor("ConvolutionFwd.Fp16Case",
                                          "ConvolutionFwd_0::Y",
                                          allclose,
                                          tomlTolerance,
                                          2.3e-2f,
                                          1.95e-3f);

    EXPECT_EQ(grading.kind, ValidatorKind::ALLCLOSE);
    EXPECT_FLOAT_EQ(grading.atol, 0.5f);
    EXPECT_FLOAT_EQ(grading.rtol, 0.25f);
}

// A [[validator_overrides]] entry outranks a [[tolerance_overrides]] one: an rms entry grades by
// its threshold and ignores both tolerances.
TEST(TestTomlGuards, GradingForTensorRmsValidatorOutranksTheToleranceOverride)
{
    const ValidatorOverride rms{ValidatorOverrideKind::RMS, 1e-4f};
    const ToleranceOverride tomlTolerance{0.5f, 0.25f};

    const auto grading = gradingForTensor(
        "ConvolutionFwd.Fp16Case", "ConvolutionFwd_0::Y", rms, tomlTolerance, 2.3e-2f, 1.95e-3f);

    EXPECT_EQ(grading.kind, ValidatorKind::RMS);
    EXPECT_FLOAT_EQ(grading.rmsThreshold, 1e-4f);
}

// ---------------------------------------------------------------------------
// gradingForTensor with settings loaded — the overload both harnesses call
// ---------------------------------------------------------------------------

namespace
{

constexpr const char* const K_OVERRIDES = R"([meta]
version = 1

[[tolerance_overrides]]
filters = ["ConvolutionFwd.Fp16*"]
atol = 0.5
rtol = 0.25

[[validator_overrides]]
filters = ["ConvolutionFwd.Fp16Rms*"]
tensors = ["*::Y"]
validator = "rms"
rms_threshold = 1e-4
)";

class TestTomlGuardsWithSettings : public ::testing::Test
{
protected:
    std::optional<hipdnn_test_sdk::utilities::ScopedDirectory> _scopedDir;
    std::optional<TestSettings> _settings;

    void SetUp() override
    {
        _scopedDir.emplace(hipdnn_test_sdk::utilities::claimScratchDirectory("toml_guards"));
        useSettings(K_OVERRIDES);
    }

    void useSettings(const std::string& toml)
    {
        const auto path = _scopedDir->path() / "settings.toml";
        std::ofstream(path) << toml;
        _settings.emplace(path);
    }
};

} // namespace

// The tolerance the harness resolved is the fallback, and the entry that matches the test
// replaces it whole.
TEST_F(TestTomlGuardsWithSettings, ToleranceOverrideOfTheSettingsReplacesTheCallersTolerance)
{
    const auto grading = gradingForTensor(
        "ConvolutionFwd.Fp16Case", "ConvolutionFwd_0::Y", &*_settings, 2.3e-2f, 1.95e-3f);

    EXPECT_EQ(grading.kind, ValidatorKind::ALLCLOSE);
    EXPECT_FLOAT_EQ(grading.atol, 0.5f);
    EXPECT_FLOAT_EQ(grading.rtol, 0.25f);
}

TEST_F(TestTomlGuardsWithSettings, UnmatchedNameKeepsTheCallersTolerance)
{
    const auto grading = gradingForTensor(
        "ConvolutionFwd.Bf16Case", "ConvolutionFwd_0::Y", &*_settings, 2.3e-2f, 1.95e-3f);

    EXPECT_EQ(grading.kind, ValidatorKind::ALLCLOSE);
    EXPECT_FLOAT_EQ(grading.atol, 2.3e-2f);
    EXPECT_FLOAT_EQ(grading.rtol, 1.95e-3f);
}

TEST_F(TestTomlGuardsWithSettings, ValidatorOverrideOfTheSettingsOutranksTheToleranceOverride)
{
    const auto grading = gradingForTensor(
        "ConvolutionFwd.Fp16RmsCase", "ConvolutionFwd_0::Y", &*_settings, 2.3e-2f, 1.95e-3f);

    EXPECT_EQ(grading.kind, ValidatorKind::RMS);
    EXPECT_FLOAT_EQ(grading.rmsThreshold, 1e-4f);
}

TEST_F(TestTomlGuardsWithSettings, ValidatorOverrideIsPerTensor)
{
    const auto grading = gradingForTensor(
        "ConvolutionFwd.Fp16RmsCase", "ConvolutionFwd_0::Z", &*_settings, 2.3e-2f, 1.95e-3f);

    EXPECT_EQ(grading.kind, ValidatorKind::ALLCLOSE);
    EXPECT_FLOAT_EQ(grading.atol, 0.5f);
}

// An entry whose glob matches everything still does not apply to a test with no name.
TEST_F(TestTomlGuardsWithSettings, EmptyNameMatchesNoEntry)
{
    useSettings(R"([meta]
version = 1

[[tolerance_overrides]]
filters = ["*"]
atol = 0.5
rtol = 0.25

[[validator_overrides]]
filters = ["*"]
tensors = ["*"]
validator = "rms"
rms_threshold = 1e-4
)");
    ASSERT_TRUE(findTomlToleranceOverride(&*_settings, "Any.Name").has_value());
    ASSERT_TRUE(findTomlValidatorOverride(&*_settings, "Any.Name", "Any_0::Y").has_value());
    EXPECT_FALSE(findTomlToleranceOverride(&*_settings, "").has_value());
    EXPECT_FALSE(findTomlValidatorOverride(&*_settings, "", "ConvolutionFwd_0::Y").has_value());
}

// ---------------------------------------------------------------------------
// gradingForTensor — a [[tolerance_overrides]] entry on an fp8 output
//
// The settings are a local TestSettings, never the TestConfig singleton, so nothing
// here is visible to any other test.
// ---------------------------------------------------------------------------

TEST(TestTomlGuards, GradingForTensorFp8OutputTakesTheToleranceOverrideInOrder)
{
    using hipdnn_data_sdk::types::fp8_e4m3;
    using hipdnn_data_sdk::utilities::Tensor;
    using hipdnn_flatbuffers_sdk::data_objects::DataType;

    const auto fp8Step
        = hipdnn_integration_tests::tolerance::fp8OutputTolerance(DataType::FP8_E4M3);
    ASSERT_TRUE(fp8Step.has_value());

    const auto settings = fp8OverrideSettings();
    const auto testName = currentTestName();
    const std::string label = "SdpaFwd_0::O";

    const auto grading = gradingForTensor(testName,
                                          label,
                                          settings.findValidatorOverride(testName, label),
                                          settings.findToleranceOverride(testName),
                                          fp8Step->atol,
                                          fp8Step->rtol);

    EXPECT_EQ(grading.kind, ValidatorKind::ALLCLOSE);
    EXPECT_EQ(grading.atol, 0.5f);
    EXPECT_EQ(grading.rtol, 0.25f);

    const auto selection = hipdnn_integration_tests::bundle::makeValidator(
        DataType::FP8_E4M3, label, grading, hipdnn_integration_tests::ValidationSite::HOST);
    ASSERT_NE(selection.validator, nullptr) << selection.error;

    // Against a reference of 8, the override allows |diff| <= 0.5 + 0.25 * 8 = 2.5.
    // The fp8 default allows about 1, swapped values 4.25, and atol for both 4.5.
    const auto allCloseToEight = [&selection](float value) {
        Tensor<fp8_e4m3> reference(std::vector<int64_t>{1});
        Tensor<fp8_e4m3> actual(std::vector<int64_t>{1});
        reference.setHostValue(fp8_e4m3(8.0f), 0);
        actual.setHostValue(fp8_e4m3(value), 0);
        return selection.validator->allClose(reference, actual);
    };
    EXPECT_TRUE(allCloseToEight(10.0f));
    EXPECT_FALSE(allCloseToEight(12.0f));
}

// The output's own type selects the [sdpa_bwd_tolerance] section: each of bf16, fp16 and fp32
// holds other numbers, and each type reads its own.
TEST(TestTomlGuards, SdpaBwdOverrideIsSelectedByTheTypeOfTheOutput)
{
    using hipdnn_flatbuffers_sdk::data_objects::DataType;
    using hipdnn_integration_tests::findTomlSdpaBwdOverride;

    const auto dir = hipdnn_test_sdk::utilities::claimScratchDirectory("toml_guards");
    const auto path = dir.path() / "settings.toml";
    {
        std::ofstream ofs(path);
        ofs << R"(
[meta]
version = 1

[sdpa_bwd_tolerance.bf16]
lambda_dq = 1.0
floor = 1e-3

[sdpa_bwd_tolerance.fp16]
lambda_dq = 2.0
floor = 1e-4

[sdpa_bwd_tolerance.fp32]
lambda_dq = 3.0
floor = 1e-5
lambda_dk = 4.0

[sdpa_bwd_tolerance.fp32.gfx942]
lambda_dq = 5.0
)";
    }
    const TestSettings settings(path);

    const auto bf16 = findTomlSdpaBwdOverride(&settings, DataType::BFLOAT16, "gfx950");
    EXPECT_EQ(bf16.lambdaDq, 1.0);
    EXPECT_EQ(bf16.floorAtol, 1e-3);
    EXPECT_FALSE(bf16.lambdaDk.has_value());

    const auto fp16 = findTomlSdpaBwdOverride(&settings, DataType::HALF, "gfx950");
    EXPECT_EQ(fp16.lambdaDq, 2.0);
    EXPECT_EQ(fp16.floorAtol, 1e-4);

    const auto fp32 = findTomlSdpaBwdOverride(&settings, DataType::FLOAT, "gfx950");
    EXPECT_EQ(fp32.lambdaDq, 3.0);
    EXPECT_EQ(fp32.floorAtol, 1e-5);
    EXPECT_EQ(fp32.lambdaDk, 4.0);

    // The device name reaches the settings lookup.
    EXPECT_EQ(findTomlSdpaBwdOverride(&settings, DataType::FLOAT, "gfx942").lambdaDq, 5.0);

    const auto other = findTomlSdpaBwdOverride(&settings, DataType::DOUBLE, "gfx950");
    EXPECT_FALSE(other.lambdaDq.has_value());
    EXPECT_FALSE(other.lambdaDk.has_value());
    EXPECT_FALSE(other.lambdaDv.has_value());
    EXPECT_FALSE(other.lambdaDbias.has_value());
    EXPECT_FALSE(other.floorAtol.has_value());

    EXPECT_FALSE(findTomlSdpaBwdOverride(nullptr, DataType::HALF, "gfx950").lambdaDq.has_value());
}

// NOLINTEND(readability-identifier-naming)
