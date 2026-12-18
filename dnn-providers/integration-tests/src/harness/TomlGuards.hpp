// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>

#include <gtest/gtest.h>

#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_plugin_sdk/PluginLogging.hpp>

#include "harness/CurrentTestName.hpp"
#include "harness/TestConfig.hpp"
#include "harness/bundle/OutputComparison.hpp"
#include "harness/tolerance/SdpaBwdDynamicTolerance.hpp"

namespace hipdnn_integration_tests
{

// The [sdpa_bwd_tolerance] constants of `settings` for an output of `outputType` on the device
// `arch`. The output's own type selects the section: half is "fp16", bfloat16 is "bf16" and
// float is "fp32". Every field is empty for no settings, another type or no entry.
inline tolerance::SdpaBwdTypeOverride
    findTomlSdpaBwdOverride(const TestSettings* settings,
                            hipdnn_flatbuffers_sdk::data_objects::DataType outputType,
                            std::string_view arch)
{
    using hipdnn_flatbuffers_sdk::data_objects::DataType;
    if(settings == nullptr)
    {
        return {};
    }
    std::string_view typeName;
    switch(outputType)
    {
    case DataType::BFLOAT16:
        typeName = "bf16";
        break;
    case DataType::HALF:
        typeName = "fp16";
        break;
    case DataType::FLOAT:
        typeName = "fp32";
        break;
    default:
        return {};
    }
    const auto found = settings->sdpaBwdToleranceOverride(typeName, arch);
    return {found.lambdaDq, found.lambdaDk, found.lambdaDv, found.lambdaDbias, found.floorAtol};
}

// The [[tolerance_overrides]] entry of `settings` that matches `testName`; nullopt for no
// settings, an empty name, or no matching entry.
inline std::optional<ToleranceOverride> findTomlToleranceOverride(const TestSettings* settings,
                                                                  const std::string& testName)
{
    if(settings == nullptr || testName.empty())
    {
        return std::nullopt;
    }
    return settings->findToleranceOverride(testName);
}

// Applies this engine's [[tolerance_overrides]] entry for `testName`, if one matches.
//
// Silent by design. A tolerance is not necessarily the check that grades a tensor — a
// [[validator_overrides]] entry outranks it — and this function cannot know: it is given
// a test, not a tensor. Logging belongs to gradingForTensor(), which knows both.
inline bool applyTomlToleranceOverride(const std::string& testName, float& atol, float& rtol)
{
    if(testName.empty())
    {
        return false;
    }
    const auto ovr = findTomlToleranceOverride(TestConfig::get().testSettings(), testName);
    if(!ovr)
    {
        return false;
    }
    atol = ovr->atol;
    rtol = ovr->rtol;
    return true;
}

// The validator this engine's TOML selects for one output tensor of one test, or
// nullopt when no [[validator_overrides]] entry matches it — which means allclose, the
// default and the only thing any other code path can produce.
//
// `tensorLabel` must be the label form the TOML globs are written against —
// bundle::tensorLabel(uid, name), never a raw tensor name.
inline std::optional<ValidatorOverride> findTomlValidatorOverride(const TestSettings* settings,
                                                                  const std::string& testName,
                                                                  const std::string& tensorLabel)
{
    if(settings == nullptr || testName.empty())
    {
        return std::nullopt;
    }
    return settings->findValidatorOverride(testName, tensorLabel);
}

// How one output tensor is graded, and the one place that says so out loud.
//
// This overload reads no TestConfig state: the caller supplies both overrides.
//
// The validator override is consulted first because it outranks atol/rtol: announcing a
// tolerance before knowing whether it survives is how a reader is told the wrong check
// ran. `atol`/`rtol` are the fallback the caller resolved. On the default allclose path
// they are logged only when a tolerance override changed them, so a quiet run means the
// defaults graded the tensor; a selected validator instead announces itself and its
// tolerances unconditionally, so a logged `atol=` there says nothing about whether a
// tolerance override matched.
inline bundle::ComparisonTolerance
    gradingForTensor(const std::string& testName,
                     const std::string& tensorLabel,
                     const std::optional<ValidatorOverride>& validatorOverride,
                     const std::optional<ToleranceOverride>& toleranceOverride,
                     float atol,
                     float rtol)
{
    if(validatorOverride)
    {
        switch(validatorOverride->kind)
        {
        case ValidatorOverrideKind::RMS:
            HIPDNN_PLUGIN_LOG_INFO("Validator override applied for "
                                   << testName << " tensor " << tensorLabel
                                   << ": rms, threshold=" << validatorOverride->rmsThreshold);
            return bundle::ComparisonTolerance::rms(validatorOverride->rmsThreshold);

        case ValidatorOverrideKind::ALLCLOSE_MATCHING_INFINITIES:
            // This kind grades finite elements by atol/rtol, so a [[tolerance_overrides]]
            // entry still applies to it exactly as it does to allclose.
            if(toleranceOverride)
            {
                atol = toleranceOverride->atol;
                rtol = toleranceOverride->rtol;
            }
            HIPDNN_PLUGIN_LOG_INFO("Validator override applied for "
                                   << testName << " tensor " << tensorLabel
                                   << ": allclose_matching_infinities, atol=" << atol
                                   << " rtol=" << rtol);
            return bundle::ComparisonTolerance::allCloseMatchingInfinities(atol, rtol);

        case ValidatorOverrideKind::ALLCLOSE:
            break; // an explicit allclose entry takes the default path below

        default:
            // Falling through to allclose would grade the tensor with a validator its
            // config did not ask for, silently.
            throw std::invalid_argument("gradingForTensor: unhandled ValidatorOverrideKind");
        }
    }

    if(toleranceOverride)
    {
        atol = toleranceOverride->atol;
        rtol = toleranceOverride->rtol;
        HIPDNN_PLUGIN_LOG_INFO("Tolerance override applied for "
                               << testName << " tensor " << tensorLabel
                               << ": allclose, atol=" << atol << " rtol=" << rtol);
    }
    return bundle::ComparisonTolerance::allClose(atol, rtol);
}

// gradingForTensor with the overrides looked up in `settings`, this engine's TOML config
// (null: none loaded, so the caller's tolerance grades by allclose).
//
// Both verification harnesses resolve every output tensor through this, so neither can
// report a check the other would not have run. Production passes TestConfig's settings;
// a test passes its own, so the lookup that runs with an override loaded is this one.
inline bundle::ComparisonTolerance gradingForTensor(const std::string& testName,
                                                    const std::string& tensorLabel,
                                                    const TestSettings* settings,
                                                    float atol,
                                                    float rtol)
{
    return gradingForTensor(testName,
                            tensorLabel,
                            findTomlValidatorOverride(settings, testName, tensorLabel),
                            findTomlToleranceOverride(settings, testName),
                            atol,
                            rtol);
}

inline std::optional<std::string> checkTomlSkip(const std::string& testName)
{
    if(testName.empty())
    {
        return std::nullopt;
    }
    return TestConfig::get().findSkipForTest(testName);
}

} // namespace hipdnn_integration_tests
