// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// The convolution tolerance of the model runner: which coefficients of a settings file reach
// tolerance::convOutputTolerance() for the direction, the output type and the device architecture.

#include <gtest/gtest.h>

#include <filesystem>
#include <fstream>
#include <optional>
#include <string>

#include <hipdnn_test_sdk/utilities/DynamicTolerancesConv.hpp>
#include <hipdnn_test_sdk/utilities/ScratchDirectory.hpp>

#include "harness/TestSettings.hpp"
#include "harness/tolerance/ConvDynamicTolerance.hpp"
#include "model-runner/ConvTolerance.hpp"

namespace sdk = hipdnn_test_sdk::utilities::conv;
namespace tol = hipdnn_integration_tests::tolerance;
namespace mr = hipdnn_integration_tests::model_runner;
using hipdnn_flatbuffers_sdk::data_objects::DataType;
using hipdnn_integration_tests::TestSettings;

namespace
{

constexpr const char* GFX942 = "gfx942:sramecc+:xnack-";

// A TestSettings loaded from a TOML file that lives as long as the object.
class SettingsFromToml
{
public:
    explicit SettingsFromToml(const std::string& tables)
        : _dir(hipdnn_test_sdk::utilities::claimScratchDirectory("model_runner_conv_tolerance"))
    {
        const auto path = _dir.path() / "settings.toml";
        std::ofstream(path) << "[meta]\nversion = 1\n\n" << tables;
        _settings.emplace(path);
    }

    const TestSettings* get() const
    {
        return &*_settings;
    }

private:
    hipdnn_test_sdk::utilities::ScopedDirectory _dir;
    std::optional<TestSettings> _settings;
};

sdk::ConvFpropErrorScale fpropScale()
{
    sdk::ConvFpropErrorScale scale;
    scale.accumulationLength = 144;
    scale.inputMeanSquare = 1.0 / 3.0;
    scale.weightMeanSquare = 1.0 / 3.0;
    return scale;
}

sdk::ConvDgradErrorScale dgradScale()
{
    sdk::ConvDgradErrorScale scale;
    scale.accumulationLength = 144;
    scale.dyMeanSquare = 1.0 / 3.0;
    scale.weightMeanSquare = 1.0 / 3.0;
    return scale;
}

sdk::ConvWrwErrorScale wrwScale()
{
    sdk::ConvWrwErrorScale scale;
    scale.accumulationLength = 144;
    scale.inputMeanSquare = 1.0 / 3.0;
    scale.dyMeanSquare = 1.0 / 3.0;
    return scale;
}

sdk::ConvToleranceCoefficients lambdaOf(double lambda)
{
    sdk::ConvToleranceCoefficients coefficients;
    coefficients.lambda = lambda;
    return coefficients;
}

void expectTolerance(const std::optional<sdk::AbsRelTolerance>& got,
                     const std::optional<sdk::AbsRelTolerance>& want)
{
    ASSERT_TRUE(got.has_value());
    ASSERT_TRUE(want.has_value());
    EXPECT_DOUBLE_EQ(got->atol, want->atol);
    EXPECT_DOUBLE_EQ(got->rtol, want->rtol);
}

} // namespace

TEST(TestModelRunnerConvToleranceFor, WithoutSettingsTheSdkCoefficientsApply)
{
    const tol::ConvErrorScale scale = fpropScale();

    expectTolerance(mr::convToleranceFor(scale, DataType::HALF, nullptr, GFX942),
                    tol::convOutputTolerance(scale, DataType::HALF, {}));
}

TEST(TestModelRunnerConvToleranceFor, ALambdaOfTheTypeTableWidensTheBand)
{
    const tol::ConvErrorScale scale = fpropScale();
    const SettingsFromToml settings("[conv_fwd_tolerance.half]\nlambda = 1000.0\n");

    const auto got = mr::convToleranceFor(scale, DataType::HALF, settings.get(), GFX942);

    expectTolerance(got, tol::convOutputTolerance(scale, DataType::HALF, lambdaOf(1000.0)));
    const auto without = tol::convOutputTolerance(scale, DataType::HALF, {});
    ASSERT_TRUE(without.has_value());
    ASSERT_TRUE(got.has_value());
    EXPECT_GT(got->atol, without->atol);
}

TEST(TestModelRunnerConvToleranceFor, ASummationOrderOfAFloatTableWidensTheBand)
{
    const tol::ConvErrorScale scale = fpropScale();
    const SettingsFromToml settings("[conv_fwd_tolerance.float]\nsummation_order = 100.0\n");

    const auto got = mr::convToleranceFor(scale, DataType::FLOAT, settings.get(), GFX942);

    sdk::ConvToleranceCoefficients coefficients;
    coefficients.summationOrder = 100.0;
    expectTolerance(got, tol::convOutputTolerance(scale, DataType::FLOAT, coefficients));
    const auto without = tol::convOutputTolerance(scale, DataType::FLOAT, {});
    ASSERT_TRUE(without.has_value());
    ASSERT_TRUE(got.has_value());
    EXPECT_GT(got->atol, without->atol);
}

TEST(TestModelRunnerConvToleranceFor, TheScaleVariantSelectsTheDirectionTable)
{
    const SettingsFromToml settings(
        "[conv_fwd_tolerance.half]\nlambda = 1000.0\n\n[conv_dgrad_tolerance.half]\nlambda = "
        "2000.0\n");
    const tol::ConvErrorScale fwd = fpropScale();
    const tol::ConvErrorScale dgrad = dgradScale();

    expectTolerance(mr::convToleranceFor(fwd, DataType::HALF, settings.get(), GFX942),
                    tol::convOutputTolerance(fwd, DataType::HALF, lambdaOf(1000.0)));
    expectTolerance(mr::convToleranceFor(dgrad, DataType::HALF, settings.get(), GFX942),
                    tol::convOutputTolerance(dgrad, DataType::HALF, lambdaOf(2000.0)));
}

TEST(TestModelRunnerConvToleranceFor, ATableOfAnotherDirectionDoesNotApply)
{
    const SettingsFromToml settings("[conv_fwd_tolerance.half]\nlambda = 1000.0\n");
    const tol::ConvErrorScale dgrad = dgradScale();

    expectTolerance(mr::convToleranceFor(dgrad, DataType::HALF, settings.get(), GFX942),
                    tol::convOutputTolerance(dgrad, DataType::HALF, {}));
}

TEST(TestModelRunnerConvToleranceFor, AWrwScaleReadsTheWrwTableAndNoOtherDirection)
{
    const SettingsFromToml allDirections("[conv_fwd_tolerance.half]\nlambda = 1000.0\n\n"
                                         "[conv_dgrad_tolerance.half]\nlambda = 2000.0\n\n"
                                         "[conv_wrw_tolerance.half]\nlambda = 3000.0\n");
    const SettingsFromToml fwdAndDgrad("[conv_fwd_tolerance.half]\nlambda = 1000.0\n\n"
                                       "[conv_dgrad_tolerance.half]\nlambda = 2000.0\n");
    const tol::ConvErrorScale wrw = wrwScale();

    expectTolerance(mr::convToleranceFor(wrw, DataType::HALF, allDirections.get(), GFX942),
                    tol::convOutputTolerance(wrw, DataType::HALF, lambdaOf(3000.0)));
    expectTolerance(mr::convToleranceFor(wrw, DataType::HALF, fwdAndDgrad.get(), GFX942),
                    tol::convOutputTolerance(wrw, DataType::HALF, {}));
}

TEST(TestModelRunnerConvToleranceFor, EachModeledOutputTypeReadsItsOwnTable)
{
    const SettingsFromToml settings("[conv_fwd_tolerance.half]\nlambda = 1000.0\n\n"
                                    "[conv_fwd_tolerance.bfloat16]\nlambda = 2000.0\n\n"
                                    "[conv_fwd_tolerance.float]\nlambda = 3000.0\n");
    const tol::ConvErrorScale scale = fpropScale();

    expectTolerance(mr::convToleranceFor(scale, DataType::HALF, settings.get(), GFX942),
                    tol::convOutputTolerance(scale, DataType::HALF, lambdaOf(1000.0)));
    expectTolerance(mr::convToleranceFor(scale, DataType::BFLOAT16, settings.get(), GFX942),
                    tol::convOutputTolerance(scale, DataType::BFLOAT16, lambdaOf(2000.0)));
    expectTolerance(mr::convToleranceFor(scale, DataType::FLOAT, settings.get(), GFX942),
                    tol::convOutputTolerance(scale, DataType::FLOAT, lambdaOf(3000.0)));
    EXPECT_FALSE(mr::convToleranceFor(scale, DataType::INT32, settings.get(), GFX942).has_value());
}

TEST(TestModelRunnerConvToleranceFor, AnArchTableAppliesOnlyToADeviceWhoseArchContainsItsName)
{
    const SettingsFromToml settings("[conv_fwd_tolerance.half.gfx942]\nlambda = 1000.0\n");
    const tol::ConvErrorScale scale = fpropScale();

    expectTolerance(mr::convToleranceFor(scale, DataType::HALF, settings.get(), GFX942),
                    tol::convOutputTolerance(scale, DataType::HALF, lambdaOf(1000.0)));
    expectTolerance(mr::convToleranceFor(scale, DataType::HALF, settings.get(), "gfx90a"),
                    tol::convOutputTolerance(scale, DataType::HALF, {}));
}
