// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <hipdnn_test_sdk/utilities/ArchMatch.hpp>
#include <hipdnn_test_sdk/utilities/DynamicTolerancesConv.hpp>

#include "common/PlatformUtils.hpp"

// HIP's host_defines.h redefines __noinline__ as either
// __attribute__((noinline)) or empty, which collides with tomlplusplus's
// TOML_HAS_ATTR(__noinline__) macro.  Temporarily undefine it around the
// toml.hpp include so the tomlplusplus preprocessor logic compiles cleanly
// under clang-tidy (which processes #if operands before short-circuit).
#ifdef __noinline__
#pragma push_macro("__noinline__")
#undef __noinline__
#include <toml.hpp>
#pragma pop_macro("__noinline__")
#else
#include <toml.hpp>
#endif

namespace hipdnn_integration_tests
{

/// The direction of a convolution; each has its own [conv_<direction>_tolerance] table in an
/// engine's settings file.
enum class ConvToleranceDirection
{
    FWD,
    DGRAD,
    WRW,
};

/// The top-level tables of the settings file, by ConvToleranceDirection.
inline constexpr std::array<std::string_view, 3> K_CONV_TOLERANCE_TABLES
    = {"conv_fwd_tolerance", "conv_dgrad_tolerance", "conv_wrw_tolerance"};

/// The output types a table has a sub-table for.
inline constexpr std::array<std::string_view, 3> K_CONV_TOLERANCE_TYPES
    = {"float", "half", "bfloat16"};

struct ToleranceOverride
{
    float atol;
    float rtol;
};

// The constants that [sdpa_bwd_tolerance] sets for one output type on one device. A field that
// no table sets is empty.
struct SdpaBwdToleranceOverride
{
    std::optional<double> lambdaDq;
    std::optional<double> lambdaDk;
    std::optional<double> lambdaDv;
    std::optional<double> lambdaDbias;
    std::optional<double> floorAtol;
};

// Which comparison an output tensor is graded by. Mirrors
// bundle::ValidatorKind, kept separate so TestSettings stays free of the
// comparison headers.
enum class ValidatorOverrideKind
{
    ALLCLOSE,
    RMS,
    ALLCLOSE_MATCHING_INFINITIES,
};

struct ValidatorOverride
{
    ValidatorOverrideKind kind;
    // Relative-RMS threshold. Meaningful only when kind == RMS.
    float rmsThreshold;
};

// One term of a [[defect_skips]] 'when' table. The term holds when the case holds `key` with
// one of `values`, or, with `negated`, with a value that is not in `values`.
struct DefectSkipCondition
{
    std::string key;
    bool negated = false;
    std::vector<std::string> values;
};

// A [[defect_skips]] entry. Only hipdnn_model_runner_tests reads these entries.
struct DefectSkip
{
    std::string ticket;
    // The operation the entry applies to, for example sdpa_fwd. Empty: every operation.
    std::string op;
    // "engine" or "reference".
    std::string cause;
    std::string reason;
    std::vector<std::string> archs;
    std::vector<std::string> platforms;
    std::vector<DefectSkipCondition> when;
};

// A [[tolerance_overrides]] entry with the keys the model runner matches on besides 'filters'.
struct ToleranceRule
{
    std::vector<std::string> filters;
    float atol = 0.0F;
    float rtol = 0.0F;
    std::string ticket;
    // The operation the entry applies to. Empty: every operation.
    std::string op;
    // True when the entry has an 'op', 'when', 'archs', 'platforms' or 'tensors' key, even an
    // empty one: only the model runner applies it.
    bool runnerOnly = false;
    std::string reason;
    std::vector<std::string> archs;
    std::vector<std::string> platforms;
    std::vector<DefectSkipCondition> when;
    // Globs of the output tensor labels the entry applies to. Empty: every output tensor.
    std::vector<std::string> tensors;
};

// Loads a per-engine TOML settings file for integration tests.
// Currently supports tolerance overrides, validator overrides and arch-scoped
// test skips; additional settings (knobs, support matrix, etc.) will be added
// in future versions.
//
// TOML format:
//   [meta]
//   version = 1
//
//   [[tolerance_overrides]]
//   filters = ["*convolution*fp16*"]
//   atol = 1e-3
//   rtol = 1e-2
//
//   [[validator_overrides]]
//   filters       = ["*LayernormBackward*"]
//   tensors       = ["*::DSCALE", "*::DBIAS"]
//   validator     = "rms"
//   rms_threshold = 1e-4
//
//   [[validator_overrides]]
//   filters   = ["*SdpaFwd*Masked*"]
//   tensors   = ["*::LSE"]
//   validator = "allclose_matching_infinities"
//
//   [[test_skips]]
//   archs     = ["gfx1100", "gfx1101"]
//   platforms = ["windows"]                       # optional
//   filters   = ["*Activation*Fp16*"]
//   reason    = "missing activation kernel on Windows + RDNA3"
//
//   # Global skip (omit 'archs' and 'platforms' to skip everywhere)
//   [[test_skips]]
//   filters = ["*KnownBroken*"]
//   reason  = "tracked in #1234"
//
//   # Coefficients of the dynamic tolerance of a convolution output, one table per direction
//   # (conv_fwd_tolerance, conv_dgrad_tolerance, conv_wrw_tolerance) and one sub-table per
//   # output type (float, half, bfloat16)
//   [conv_wrw_tolerance.half]
//   lambda                    = 40.0
//   lambda_per_quartic_root_k = 1.5
//   lambda_max                = 60.0
//
//   # A table of the same keys named by an architecture applies to the devices that
//   # architecture matches, instead of the table above it
//   [conv_wrw_tolerance.half.gfx90a]
//   lambda                    = 60.0
//
//   [conv_fwd_tolerance.float]
//   summation_order = 9.0
//
//   # Model runner settings for one operation
//   [model_runner.sdpa_fwd]
//   base = "causal"
//
//   # Model runner skip of the cases that match every 'when' term
//   [[defect_skips]]
//   ticket    = "ALMIOPEN-1234"
//   op        = "sdpa_fwd"                        # optional
//   cause     = "engine"                          # or "reference"
//   reason    = "wrong output for head size 192"
//   archs     = ["gfx942"]                        # optional
//   platforms = ["linux"]                         # optional
//   when      = { head_dim_qk = "!= d128", dtype_q = ["bf16", "fp16"] }
//
// [model_runner.<op>] holds settings of hipdnn_model_runner_tests for the operation <op>.
// 'base' names a base of the operation model. The runner builds the cases of the engine around
// that base. Without it the runner uses the plain base. Other keys are load errors.
// [[defect_skips]] entries need 'ticket', 'cause' and 'reason'. 'cause' is "engine" or
// "reference". 'op' limits the entry to one operation of the runner; without it the entry
// applies to every operation. 'archs' and 'platforms' match as they do for test_skips. 'when' is optional.
// Without 'when' the entry matches every case. A 'when' value is a model value id, "= <id>",
// "!= <id>", or an array of ids (any of them). Other keys are load errors.
// The bundle harness reads neither section.
//
// The tolerance model has an allowance for kernels that sum the K products in float and round
// once (the SDK's default, see ConvDynamicTolerance.hpp). An engine whose kernels need more says
// so here, for the direction and output type it applies to; every key is optional and an unset
// one keeps the SDK's value:
//   - 'summation_order' multiplies sqrt(K) * u32 in the summation-order term (for half and
//     bfloat16 it scales the atol summation term while rtol stays 2 * eps; for float it scales
//     both). A finite positive number.
//   - 'lambda' is the allowance for intermediates and partial results, in units of eps times
//     sigma, as the SDK's is. It replaces the
//     SDK's allowance of the direction and type, it does not add to it. A finite number, not
//     negative.
//   - 'lambda_per_quartic_root_k' is added to 'lambda' per K^(1/4), for kernels that split a
//     longer reduction into more parts. A finite number, not negative, and only together with
//     'lambda'.
//   - 'lambda_max' is a ceiling on the allowance 'lambda' + 'lambda_per_quartic_root_k' *
//     K^(1/4): the need of a split-K kernel follows its split count, which is bounded, while
//     K^(1/4) is not. A finite number, not negative, not below 'lambda', and only together
//     with 'lambda'.
// A table named by an architecture, nested under an output type's table, holds the same keys
// for the devices whose gcnArchName contains that name (the match of 'archs' in
// [[test_skips]]: "gfx90a" matches "gfx90a:sramecc+:xnack-"). It replaces the coefficients of
// the output type's table whole: a key it leaves unset is the SDK's value, not the output
// type's. A device that no arch table matches takes the output type's table. Two arch tables of
// one output type whose names are one inside the other (gfx9 and gfx90a) are an error naming both,
// raised when the file loads: every device that matches the longer name matches the shorter one
// too, so the pair is certain to collide. Two arch tables whose names are not one inside the
// other (gfx90a and sramecc+) can still both match one device: that is an error naming both,
// raised when the tolerance is looked up, since the device is not known before. No table nests
// under an arch table. The name is matched as a case-sensitive substring and is not checked
// against any list: a misspelt one loads without error and never matches, so the output type's
// table applies.
// An output type other than float, half or bfloat16, a key other than these four that is not an
// arch table, a key of the wrong type or value, 'lambda_per_quartic_root_k' or 'lambda_max'
// without 'lambda', and a 'lambda_max' below 'lambda' are load errors. A matching
// [[tolerance_overrides]] entry still replaces the dynamic tolerance as a whole. The bundle
// harness and the model runner read these tables. The bundle harness matches the raw gcnArchName
// of the device; the model runner matches the name up to the first ':', so a name that needs the
// part after it (sramecc+) matches only in the bundle harness.
//
// [sdpa_bwd_tolerance.<type>] replaces constants of the dynamic tolerance of an SDPA backward
// output of that type (see SdpaBwdDynamicTolerance.hpp). <type> is bf16, fp16 or fp32. The
// keys are lambda_dq, lambda_dk, lambda_dv, lambda_dbias and floor. Each key is optional; an
// omitted key keeps the library number. A lambda is a finite number that is not negative, and
// floor is a finite number above zero. [sdpa_bwd_tolerance.<type>.<arch>] sets the same keys
// for a device whose architecture name contains <arch>. Of the sub-tables that match, the one
// with the longest name wins for each key; of equal length, the later name in name order wins.
// A sub-table name without ':' (for example gfx942) matches in both graders. The bundle harness
// matches the full name of the device (gfx942:sramecc+:xnack-), and the model runner matches
// the name up to the first ':' (gfx942). A matching [[tolerance_overrides]] entry still
// replaces the dynamic tolerance as a whole.
// Unlike the [conv_*_tolerance] tables, an architecture table here overlays only the keys
// it gives, nested names are allowed, and the output types are named bf16, fp16 and fp32.
//
// A top-level key other than meta, tolerance_overrides, validator_overrides, test_skips,
// conv_fwd_tolerance, conv_dgrad_tolerance, conv_wrw_tolerance, sdpa_bwd_tolerance,
// model_runner and defect_skips is a load error, so a misspelt section name cannot go
// unnoticed.
//
// Filters use GTest-style globs (globMatch with * wildcards).
// For tolerance_overrides, later entries take precedence over earlier
// ones when multiple entries match. An entry matches the case name through
// 'filters' (any glob). The model runner also reads 'when', 'op', 'archs', 'platforms' and
// 'tensors' of an entry. 'when', 'op', 'archs' and 'platforms' limit it to the cases that hold
// every 'when' term (same syntax as [[defect_skips]]) on an operation, architecture and
// platform. 'tensors' (globs of non-empty strings, matched like the 'tensors' of
// validator_overrides) limits it to the output tensors whose label matches one glob; an empty
// array limits nothing. The runner picks the entry for each output tensor separately. An entry
// with 'when' needs a non-empty 'reason' and may omit 'filters'; 'ticket' is optional. The
// bundle and C++ graph harnesses have no case settings and ignore an entry with 'op', 'when',
// 'archs', 'platforms' or 'tensors'. A key other than filters, atol, rtol, ticket, reason, op,
// archs, platforms, when and tensors is a load error.
// For validator_overrides, an entry applies when a 'filters' glob matches the
// gtest-formatted test name AND a 'tensors' glob matches the output tensor's
// label (its name, or "uid=N" when the graph did not name it). Later entries
// take precedence. Absent any match, allclose is used — allclose is the default
// and nothing else can select a validator.
// 'validator' is one of "allclose", "allclose_matching_infinities" or "rms".
// "allclose_matching_infinities" grades exactly as "allclose" does, at the same
// resolved atol/rtol, except that an element that is infinite with the same sign in
// both the reference and the device output compares equal; NaN, opposite-signed
// infinities and finite-versus-infinite disagreements still fail. It is defined for
// float, half, bfloat16 and double outputs only. In a C++ graph test it exists only
// as a host validator: a comparison that runs on the device (--validator gpu, or auto
// when the GPU reference produced the expected values) fails the tensor, so a run
// grading with it needs --validator cpu. A bundle test grades it on either site.
// Validator entries are parsed strictly: 'rms' requires a positive 'rms_threshold',
// and neither "allclose" nor "allclose_matching_infinities" may carry one, because
// an entry that does not say exactly what it means is a load error rather than a
// silent fall-back to allclose.
// For test_skips, an entry matches when ALL of:
//   - 'archs' is omitted/empty (any arch), OR any 'archs' value is a
//     substring of the device's raw gcnArchName.
//   - 'platforms' is omitted/empty (any platform), OR any 'platforms'
//     value exactly equals the current platform ("windows" or "linux").
//   - any 'filters' glob matches the gtest-formatted test name.
// The first matching entry wins.
class TestSettings
{
public:
    // Load config from a TOML file. Throws on parse errors or invalid format.
    explicit TestSettings(const std::filesystem::path& configPath)
    {
        auto table = toml::parse_file(configPath.string());
        validateMetaVersion(table, configPath);
        rejectUnknownTopLevelKeys(table, configPath);

        if(auto* arr = table["tolerance_overrides"].as_array())
        {
            std::size_t position = 0;
            for(const auto& node : *arr)
            {
                _overrides.push_back(parseToleranceOverride(node, ++position));
            }
        }

        if(auto* arr = table["validator_overrides"].as_array())
        {
            for(const auto& node : *arr)
            {
                _validatorOverrides.push_back(parseValidatorOverride(node));
            }
        }

        if(auto* arr = table["test_skips"].as_array())
        {
            for(const auto& node : *arr)
            {
                _skips.push_back(parseTestSkip(node));
            }
        }

        for(const auto direction : {ConvToleranceDirection::FWD,
                                    ConvToleranceDirection::DGRAD,
                                    ConvToleranceDirection::WRW})
        {
            if(const auto convTolerance
               = table[K_CONV_TOLERANCE_TABLES[static_cast<size_t>(direction)]])
            {
                parseConvTolerance(*convTolerance.node(), direction);
            }
        }

        if(const auto sdpaBwdTolerance = table["sdpa_bwd_tolerance"])
        {
            parseSdpaBwdTolerance(*sdpaBwdTolerance.node());
        }

        if(const auto modelRunner = table["model_runner"])
        {
            parseModelRunner(*modelRunner.node());
        }

        if(const auto defectSkips = table["defect_skips"])
        {
            const auto* arr = defectSkips.as_array();
            if(arr == nullptr)
            {
                throw std::runtime_error(
                    "TestSettings: [[defect_skips]] is not an array of tables");
            }
            for(const auto& node : *arr)
            {
                _defectSkips.push_back(parseDefectSkip(node));
            }
        }
    }

    // Find a tolerance override matching the given test name.
    // Returns the last matching override (later entries take precedence).
    // Returns std::nullopt if no filter matches.
    std::optional<ToleranceOverride> findToleranceOverride(std::string_view testName) const
    {
        std::optional<ToleranceOverride> result;
        const std::string testNameStr(testName);

        for(const auto& entry : _overrides)
        {
            if(entry.runnerOnly)
            {
                continue;
            }
            for(const auto& filter : entry.filters)
            {
                if(globMatch(filter, testNameStr))
                {
                    result = ToleranceOverride{entry.atol, entry.rtol};
                    break; // matched this entry, continue to next for precedence
                }
            }
        }

        return result;
    }

    size_t toleranceOverrideCount() const
    {
        return _overrides.size();
    }

    // Find a validator override for one output tensor of one test.
    // Returns the last matching entry (later entries take precedence), or
    // std::nullopt when nothing matches — which means allclose.
    std::optional<ValidatorOverride> findValidatorOverride(std::string_view testName,
                                                           std::string_view tensorLabel) const
    {
        std::optional<ValidatorOverride> result;
        const std::string testNameStr(testName);
        const std::string tensorLabelStr(tensorLabel);

        for(const auto& entry : _validatorOverrides)
        {
            const bool testMatches
                = std::any_of(entry.filters.begin(), entry.filters.end(), [&](const auto& f) {
                      return globMatch(f, testNameStr);
                  });
            if(!testMatches)
            {
                continue;
            }
            const bool tensorMatches
                = std::any_of(entry.tensors.begin(), entry.tensors.end(), [&](const auto& t) {
                      return globMatch(t, tensorLabelStr);
                  });
            if(tensorMatches)
            {
                result = ValidatorOverride{entry.kind, entry.rmsThreshold};
            }
        }

        return result;
    }

    size_t validatorOverrideCount() const
    {
        return _validatorOverrides.size();
    }

    // Find a skip rule matching the given test name, device, and platform.
    // deviceArchRaw is the unparsed gcnArchName string (e.g. "gfx942:sramecc+:xnack-").
    // platform is the lowercase platform name ("windows" or "linux").
    // An entry matches when:
    //   - the entry's 'archs' list is empty (any arch), OR any 'archs' value
    //     is a substring of deviceArchRaw, AND
    //   - the entry's 'platforms' list is empty (any platform), OR any
    //     'platforms' value exactly equals platform, AND
    //   - any 'filters' glob matches testName.
    // First matching entry wins; returns its reason. Returns nullopt if no
    // entry matches.
    std::optional<std::string> findSkip(std::string_view testName,
                                        std::string_view deviceArchRaw,
                                        std::string_view platform) const
    {
        const std::string testNameStr(testName);
        return findSkipMatching(deviceArchRaw, platform, [&](const std::string& f) {
            return globMatch(f, testNameStr);
        });
    }

    // Find a skip rule that unconditionally skips EVERY test (filter == "*") on the given
    // device arch and platform. Lets main() exit early before plugin loading and bundle
    // discovery on wrong-arch CTest shards.
    std::optional<std::string> findUnconditionalSkip(std::string_view deviceArchRaw,
                                                     std::string_view platform) const
    {
        return findSkipMatching(
            deviceArchRaw, platform, [](const std::string& f) { return f == "*"; });
    }

    // The coefficients of the dynamic tolerance of a convolution of `direction` whose output is
    // of `outputType` ("float", "half" or "bfloat16") that this engine's file sets, on a device
    // whose gcnArchName is `arch` (the raw name, e.g. "gfx942:sramecc+:xnack-", from the bundle
    // harness; the name up to the first ':' from the model runner); every one unset, which keeps
    // the default of the harness, for another type or when it sets none. The table of an
    // architecture that `arch` contains replaces the output type's own table whole. Throws when
    // two arch tables of the output type both match `arch`: names that are not one inside the
    // other cannot be checked for that before the device is known (the load rejects the others).
    hipdnn_test_sdk::utilities::conv::ConvToleranceCoefficients convToleranceCoefficients(
        ConvToleranceDirection direction, std::string_view outputType, std::string_view arch) const
    {
        const auto typeIt
            = std::find(K_CONV_TOLERANCE_TYPES.begin(), K_CONV_TOLERANCE_TYPES.end(), outputType);
        if(typeIt == K_CONV_TOLERANCE_TYPES.end())
        {
            return {};
        }
        const auto& table
            = _convTolerance[static_cast<size_t>(direction)]
                            [static_cast<size_t>(typeIt - K_CONV_TOLERANCE_TYPES.begin())];
        const std::pair<std::string, hipdnn_test_sdk::utilities::conv::ConvToleranceCoefficients>*
            matched
            = nullptr;
        for(const auto& entry : table.archTables)
        {
            if(!hipdnn_test_sdk::utilities::archMatches(
                   arch, entry.first, hipdnn_test_sdk::utilities::ArchMatchMode::SUBSTRING))
            {
                continue;
            }
            if(matched != nullptr)
            {
                std::string message = "TestSettings: [";
                message.append(K_CONV_TOLERANCE_TABLES[static_cast<size_t>(direction)])
                    .append(".")
                    .append(outputType)
                    .append(".")
                    .append(matched->first)
                    .append("] and [")
                    .append(K_CONV_TOLERANCE_TABLES[static_cast<size_t>(direction)])
                    .append(".")
                    .append(outputType)
                    .append(".")
                    .append(entry.first)
                    .append("] both match the device arch '")
                    .append(arch)
                    .append("'; make the arch names exclusive");
                throw std::runtime_error(message);
            }
            matched = &entry;
        }
        return matched != nullptr ? matched->second : table.coefficients;
    }

    // The constants of the SDPA backward dynamic tolerance that this engine's file sets for an
    // output of `outputType` ("bf16", "fp16" or "fp32") on a device named `deviceArchRaw`. The
    // keys of [sdpa_bwd_tolerance.<type>] apply first. Then the keys of each matching
    // architecture table apply, the table with the longest name last. A key that no table sets
    // is empty, which keeps the library number.
    SdpaBwdToleranceOverride sdpaBwdToleranceOverride(std::string_view outputType,
                                                      std::string_view deviceArchRaw) const
    {
        const auto section = _sdpaBwdTolerance.find(std::string(outputType));
        if(section == _sdpaBwdTolerance.end())
        {
            return {};
        }
        std::vector<const std::pair<const std::string, SdpaBwdToleranceOverride>*> matching;
        for(const auto& entry : section->second.archs)
        {
            if(hipdnn_test_sdk::utilities::archMatches(
                   deviceArchRaw,
                   entry.first,
                   hipdnn_test_sdk::utilities::ArchMatchMode::SUBSTRING))
            {
                matching.push_back(&entry);
            }
        }
        std::stable_sort(matching.begin(), matching.end(), [](const auto* a, const auto* b) {
            return a->first.size() < b->first.size();
        });

        auto result = section->second.common;
        const auto overlay = [](std::optional<double>& base, const std::optional<double>& top) {
            if(top.has_value())
            {
                base = top;
            }
        };
        for(const auto* entry : matching)
        {
            overlay(result.lambdaDq, entry->second.lambdaDq);
            overlay(result.lambdaDk, entry->second.lambdaDk);
            overlay(result.lambdaDv, entry->second.lambdaDv);
            overlay(result.lambdaDbias, entry->second.lambdaDbias);
            overlay(result.floorAtol, entry->second.floorAtol);
        }
        return result;
    }

    size_t skipEntryCount() const
    {
        return _skips.size();
    }

    // The base that [model_runner.<op>] names; nullopt when the file names none.
    std::optional<std::string> modelRunnerBase(std::string_view op) const
    {
        const auto it = _modelRunnerBases.find(std::string(op));
        if(it == _modelRunnerBases.end())
        {
            return std::nullopt;
        }
        return it->second;
    }

    // The [[defect_skips]] entries in file order.
    const std::vector<DefectSkip>& defectSkips() const
    {
        return _defectSkips;
    }

    // The [[tolerance_overrides]] entries in file order, for the model runner.
    const std::vector<ToleranceRule>& toleranceRules() const
    {
        return _overrides;
    }

private:
    struct ValidatorEntry
    {
        std::vector<std::string> filters;
        std::vector<std::string> tensors;
        ValidatorOverrideKind kind;
        float rmsThreshold;
    };

    struct SkipEntry
    {
        std::vector<std::string> archs;
        std::vector<std::string> platforms;
        std::vector<std::string> filters;
        std::string reason;
    };

    template <typename FilterPred>
    std::optional<std::string> findSkipMatching(std::string_view deviceArchRaw,
                                                std::string_view platform,
                                                FilterPred&& filterPred) const
    {
        const std::string deviceArchStr(deviceArchRaw);
        const std::string platformStr(platform);

        for(const auto& entry : _skips)
        {
            // Loose match: a skip entry's arch may be a family prefix (e.g.
            // "gfx10" covers all gfx10xx), matched as a substring of the
            // device's raw gcnArchName.
            const bool archMatched
                = entry.archs.empty()
                  || std::any_of(
                      entry.archs.begin(), entry.archs.end(), [&](const std::string& candidate) {
                          return hipdnn_test_sdk::utilities::archMatches(
                              deviceArchStr,
                              candidate,
                              hipdnn_test_sdk::utilities::ArchMatchMode::SUBSTRING);
                      });
            if(!archMatched)
            {
                continue;
            }

            const bool platformMatches
                = entry.platforms.empty()
                  || std::any_of(entry.platforms.begin(),
                                 entry.platforms.end(),
                                 [&](const std::string& p) { return p == platformStr; });
            if(!platformMatches)
            {
                continue;
            }

            if(std::any_of(entry.filters.begin(), entry.filters.end(), filterPred))
            {
                return entry.reason;
            }
        }

        return std::nullopt;
    }

    static void validateMetaVersion(const toml::table& table,
                                    const std::filesystem::path& configPath)
    {
        auto version = table["meta"]["version"].value<int64_t>();
        if(!version.has_value())
        {
            throw std::runtime_error("TestSettings: missing [meta].version in "
                                     + configPath.string());
        }
        if(*version != 1)
        {
            throw std::runtime_error("TestSettings: unsupported version " + std::to_string(*version)
                                     + " in " + configPath.string() + " (expected 1)");
        }
    }

    // A top-level key the loader does not read is a load error, so that a misspelt section name
    // ([conv_fwd_tolerence.float]) cannot leave its setting silently out of a file.
    static void rejectUnknownTopLevelKeys(const toml::table& table,
                                          const std::filesystem::path& configPath)
    {
        static constexpr std::array<std::string_view, 10> K_KNOWN = {"meta",
                                                                     "tolerance_overrides",
                                                                     "validator_overrides",
                                                                     "test_skips",
                                                                     "conv_fwd_tolerance",
                                                                     "conv_dgrad_tolerance",
                                                                     "conv_wrw_tolerance",
                                                                     "sdpa_bwd_tolerance",
                                                                     "model_runner",
                                                                     "defect_skips"};
        for(const auto& entry : table)
        {
            const std::string_view key = entry.first.str();
            if(std::find(K_KNOWN.begin(), K_KNOWN.end(), key) == K_KNOWN.end())
            {
                throw std::runtime_error("TestSettings: unknown top-level key '" + std::string(key)
                                         + "' in " + configPath.string()
                                         + " (expected meta, tolerance_overrides, "
                                           "validator_overrides, test_skips, conv_fwd_tolerance, "
                                           "conv_dgrad_tolerance, conv_wrw_tolerance, "
                                           "sdpa_bwd_tolerance, model_runner or defect_skips)");
            }
        }
    }

    // Parse a TOML string array. Returns the parsed strings, or an empty
    // vector if the key is missing. Throws if a value is present but is
    // not a string. Callers that require the array to be non-empty must
    // check the result themselves.
    static std::vector<std::string>
        parseStringArray(const toml::table& entry, std::string_view key, const char* sectionName)
    {
        std::vector<std::string> result;
        auto* arr = entry[key].as_array();
        if(arr == nullptr)
        {
            return result;
        }
        for(const auto& node : *arr)
        {
            auto str = node.value<std::string>();
            if(!str.has_value())
            {
                throw std::runtime_error(std::string(sectionName) + ": '" + std::string(key)
                                         + "' value must be a string");
            }
            result.push_back(*str);
        }
        return result;
    }

    // Like parseStringArray, but a key that is present and not an array is a load error, so a
    // selector cannot be dropped silently.
    static std::vector<std::string>
        parseSelectorArray(const toml::table& entry, std::string_view key, const char* sectionName)
    {
        if(entry.contains(key) && !entry[key].is_array())
        {
            throw std::runtime_error(std::string(sectionName) + " entry '" + std::string(key)
                                     + "' must be an array of strings");
        }
        return parseStringArray(entry, key, sectionName);
    }

    // The terms of the 'when' table of `entry`; empty when it has none.
    static std::vector<DefectSkipCondition> parseWhenTable(const toml::table& entry,
                                                           const char* section)
    {
        std::vector<DefectSkipCondition> terms;
        if(!entry.contains("when"))
        {
            return terms;
        }
        const auto* whenTable = entry["when"].as_table();
        if(whenTable == nullptr)
        {
            throw std::runtime_error(std::string(section) + " entry 'when' is not a table");
        }
        for(const auto& [key, value] : *whenTable)
        {
            terms.push_back(parseDefectSkipCondition(key.str(), value, section));
        }
        return terms;
    }

    static ToleranceRule parseToleranceOverride(const toml::node& node, std::size_t position)
    {
        static constexpr const char* K_SECTION = "TestSettings: [[tolerance_overrides]]";
        static constexpr std::array<std::string_view, 10> K_KEYS = {"filters",
                                                                    "atol",
                                                                    "rtol",
                                                                    "ticket",
                                                                    "reason",
                                                                    "op",
                                                                    "archs",
                                                                    "platforms",
                                                                    "when",
                                                                    "tensors"};

        const auto* table = node.as_table();
        if(table == nullptr)
        {
            throw std::runtime_error(std::string(K_SECTION) + " entry is not a table");
        }
        for(const auto& member : *table)
        {
            const std::string_view key = member.first.str();
            if(std::find(K_KEYS.begin(), K_KEYS.end(), key) == K_KEYS.end())
            {
                throw std::runtime_error(std::string(K_SECTION) + " entry "
                                         + std::to_string(position) + " has unknown key '"
                                         + std::string(key)
                                         + "' (expected filters, atol, rtol, ticket, reason, op, "
                                           "archs, platforms, when or tensors)");
            }
        }

        ToleranceRule parsed;
        const bool hasWhen = table->contains("when");
        parsed.runnerOnly = hasWhen || table->contains("op") || table->contains("archs")
                            || table->contains("platforms") || table->contains("tensors");
        parsed.tensors = parseSelectorArray(*table, "tensors", K_SECTION);
        if(std::any_of(parsed.tensors.begin(), parsed.tensors.end(), [](const std::string& glob) {
               return glob.empty();
           }))
        {
            throw std::runtime_error(std::string(K_SECTION) + " entry " + std::to_string(position)
                                     + " has an empty string in 'tensors'");
        }
        parsed.filters = parseSelectorArray(*table, "filters", K_SECTION);
        if(parsed.filters.empty() && !hasWhen)
        {
            throw std::runtime_error(std::string(K_SECTION) + " entry needs 'filters' or 'when'");
        }

        const auto optionalString = [&](std::string_view key) {
            std::string result;
            if(table->contains(key))
            {
                const auto value = (*table)[key].value<std::string>();
                if(!(*table)[key].is_string() || !value.has_value())
                {
                    throw std::runtime_error(std::string(K_SECTION) + " entry '" + std::string(key)
                                             + "' must be a string");
                }
                result = *value;
            }
            return result;
        };
        parsed.ticket = optionalString("ticket");
        parsed.op = optionalString("op");
        parsed.reason = optionalString("reason");
        if(hasWhen && parsed.reason.empty())
        {
            throw std::runtime_error(std::string(K_SECTION)
                                     + " entry with 'when' missing 'reason'");
        }
        parsed.archs = parseSelectorArray(*table, "archs", K_SECTION);
        parsed.platforms = parseSelectorArray(*table, "platforms", K_SECTION);
        parsed.when = parseWhenTable(*table, K_SECTION);

        auto atol = (*table)["atol"].value<double>();
        if(!atol.has_value())
        {
            throw std::runtime_error(std::string(K_SECTION) + " entry missing 'atol'");
        }
        parsed.atol = static_cast<float>(*atol);

        auto rtol = (*table)["rtol"].value<double>();
        if(!rtol.has_value())
        {
            throw std::runtime_error(std::string(K_SECTION) + " entry missing 'rtol'");
        }
        parsed.rtol = static_cast<float>(*rtol);

        return parsed;
    }

    static ValidatorEntry parseValidatorOverride(const toml::node& node)
    {
        static constexpr const char* K_SECTION = "TestSettings: [[validator_overrides]]";

        const auto* table = node.as_table();
        if(table == nullptr)
        {
            throw std::runtime_error(std::string(K_SECTION) + " entry is not a table");
        }

        ValidatorEntry parsed;
        parsed.filters = parseStringArray(*table, "filters", K_SECTION);
        if(parsed.filters.empty())
        {
            throw std::runtime_error(std::string(K_SECTION) + " entry missing 'filters' array");
        }

        parsed.tensors = parseStringArray(*table, "tensors", K_SECTION);
        if(parsed.tensors.empty())
        {
            throw std::runtime_error(std::string(K_SECTION)
                                     + " entry missing 'tensors' array — a validator override "
                                       "names the tensors it applies to, never a whole test");
        }

        auto validator = (*table)["validator"].value<std::string>();
        if(!validator.has_value())
        {
            throw std::runtime_error(std::string(K_SECTION) + " entry missing 'validator'");
        }

        const bool isAllClose = (*validator == "allclose");
        const bool isMatchingInfinities = (*validator == "allclose_matching_infinities");
        const bool isRms = (*validator == "rms");

        // The name is checked before its content. Hoisting the threshold guard above
        // this would answer an unrecognised name with a complaint about
        // 'rms_threshold', sending an operator to fix the line that is not wrong.
        if(!isAllClose && !isMatchingInfinities && !isRms)
        {
            throw std::runtime_error(
                std::string(K_SECTION) + " entry has unknown validator '" + *validator
                + R"~(' (expected "allclose", "allclose_matching_infinities" or "rms"))~");
        }

        if(!isRms)
        {
            // A threshold on an entry whose validator has none means the file does not
            // say what its author meant — either 'validator' was edited and the
            // threshold left behind, or the reverse. Ignoring it silently is how an
            // override quietly stops being the check someone thinks it is.
            if((*table)["rms_threshold"])
            {
                throw std::runtime_error(std::string(K_SECTION) + R"~( entry with validator = ")~"
                                         + *validator + R"~(" also sets 'rms_threshold')~");
            }
            parsed.kind = isAllClose ? ValidatorOverrideKind::ALLCLOSE
                                     : ValidatorOverrideKind::ALLCLOSE_MATCHING_INFINITIES;
            parsed.rmsThreshold = 0.0f;
            return parsed;
        }

        parsed.kind = ValidatorOverrideKind::RMS;
        auto threshold = (*table)["rms_threshold"].value<double>();
        if(!threshold.has_value())
        {
            throw std::runtime_error(
                std::string(K_SECTION)
                + R"~( entry with validator = "rms" missing 'rms_threshold')~");
        }
        if(!(*threshold > 0.0))
        {
            throw std::runtime_error(std::string(K_SECTION) + " entry has non-positive "
                                     + "'rms_threshold'");
        }
        parsed.rmsThreshold = static_cast<float>(*threshold);

        return parsed;
    }

    // The keys of one table of coefficients: [conv_<direction>_tolerance.<output type>], or a
    // table of one architecture under it. Only the keys of ConvToleranceCoefficients exist;
    // anything else is a load error, so that a coefficient for a term the harness does not read
    // cannot sit in a file unnoticed. A table-valued key that is not one of those keys is an arch
    // table: it is handed to `archTables` when the caller takes them, and an error when it does
    // not (no table nests under an arch table).
    static hipdnn_test_sdk::utilities::conv::ConvToleranceCoefficients
        parseConvCoefficients(const toml::table& table,
                              const std::string& where,
                              std::vector<std::pair<std::string, const toml::table*>>* archTables)
    {
        hipdnn_test_sdk::utilities::conv::ConvToleranceCoefficients parsed;
        for(const auto& [key, value] : table)
        {
            const std::string keyName(key.str());
            const bool isCoefficient = keyName == "summation_order" || keyName == "lambda"
                                       || keyName == "lambda_per_quartic_root_k"
                                       || keyName == "lambda_max";
            if(!isCoefficient && value.is_table())
            {
                if(archTables == nullptr)
                {
                    throw std::runtime_error(
                        std::string(where)
                            .append(" has a nested table '")
                            .append(keyName)
                            .append("': a table named by an arch holds coefficients only"));
                }
                if(keyName.empty())
                {
                    throw std::runtime_error(where + " has an arch table with an empty name");
                }
                archTables->emplace_back(keyName, value.as_table());
                continue;
            }
            if(!isCoefficient)
            {
                throw std::runtime_error(std::string(where)
                                             .append(" has unknown key '")
                                             .append(keyName)
                                             .append("' (expected 'summation_order', 'lambda', "
                                                     "'lambda_per_quartic_root_k', 'lambda_max' "
                                                     "or a table named by an arch)"));
            }
            const auto number = value.value<double>();
            if(!number.has_value())
            {
                throw std::runtime_error(
                    std::string(where).append(" '").append(keyName).append("' must be a number"));
            }
            if(keyName == "summation_order")
            {
                if(!std::isfinite(*number) || !(*number > 0.0))
                {
                    throw std::runtime_error(where
                                             + " 'summation_order' must be finite and positive");
                }
                parsed.summationOrder = number;
                continue;
            }
            if(!std::isfinite(*number) || *number < 0.0)
            {
                throw std::runtime_error(std::string(where).append(" '").append(keyName).append(
                    "' must be finite and not negative"));
            }
            if(keyName == "lambda")
            {
                parsed.lambda = number;
            }
            else if(keyName == "lambda_per_quartic_root_k")
            {
                parsed.lambdaPerQuarticRootK = number;
            }
            else
            {
                parsed.lambdaMax = number;
            }
        }
        if(parsed.lambdaPerQuarticRootK.has_value() && !parsed.lambda.has_value())
        {
            throw std::runtime_error(
                where + " 'lambda_per_quartic_root_k' needs 'lambda': it adds to it");
        }
        if(parsed.lambdaMax.has_value() && !parsed.lambda.has_value())
        {
            throw std::runtime_error(where + " 'lambda_max' needs 'lambda': it caps it");
        }
        if(parsed.lambdaMax.has_value() && *parsed.lambdaMax < *parsed.lambda)
        {
            throw std::runtime_error(where + " 'lambda_max' must not be below 'lambda'");
        }
        return parsed;
    }

    // [conv_<direction>_tolerance.<output type>] sets the coefficients of the dynamic tolerance
    // of a convolution of that direction whose output is of that type, and the arch tables under
    // it those of the devices of that architecture. Only the three output types exist; anything
    // else is a load error.
    void parseConvTolerance(const toml::node& node, ConvToleranceDirection direction)
    {
        const std::string_view tableName = K_CONV_TOLERANCE_TABLES[static_cast<size_t>(direction)];
        const std::string section = "TestSettings: [" + std::string(tableName) + "]";

        const auto* table = node.as_table();
        if(table == nullptr)
        {
            throw std::runtime_error(section + " is not a table");
        }
        for(const auto& [typeName, typeNode] : *table)
        {
            const auto typeIt = std::find(
                K_CONV_TOLERANCE_TYPES.begin(), K_CONV_TOLERANCE_TYPES.end(), typeName.str());
            if(typeIt == K_CONV_TOLERANCE_TYPES.end())
            {
                throw std::runtime_error(section + " has unknown output type '"
                                         + std::string(typeName.str())
                                         + R"~(' (expected "float", "half" or "bfloat16"))~");
            }
            const std::string where = "TestSettings: [" + std::string(tableName) + "."
                                      + std::string(typeName.str()) + "]";
            const auto* typeTable = typeNode.as_table();
            if(typeTable == nullptr)
            {
                throw std::runtime_error(where + " is not a table");
            }

            std::vector<std::pair<std::string, const toml::table*>> archTables;
            ConvToleranceTable parsed;
            parsed.coefficients = parseConvCoefficients(*typeTable, where, &archTables);
            std::string typePath(tableName);
            typePath.append(".").append(typeName.str());
            const auto archTableName = [&typePath](const std::string& arch) {
                std::string name = "[";
                name.append(typePath).append(".").append(arch).append("]");
                return name;
            };
            for(const auto& [arch, archTable] : archTables)
            {
                parsed.archTables.emplace_back(
                    arch,
                    parseConvCoefficients(
                        *archTable, "TestSettings: " + archTableName(arch), nullptr));
            }
            // Every device that matches the longer of two names where one contains the other
            // matches the shorter too: the pair collides on each of them.
            for(const auto& shorter : parsed.archTables)
            {
                for(const auto& longer : parsed.archTables)
                {
                    if(shorter.first.size() < longer.first.size()
                       && longer.first.find(shorter.first) != std::string::npos)
                    {
                        std::string message = "TestSettings: ";
                        message.append(archTableName(shorter.first))
                            .append(" and ")
                            .append(archTableName(longer.first))
                            .append(" both match every device whose arch contains '")
                            .append(longer.first)
                            .append("'; make the arch names exclusive");
                        throw std::runtime_error(message);
                    }
                }
            }
            _convTolerance[static_cast<size_t>(direction)]
                          [static_cast<size_t>(typeIt - K_CONV_TOLERANCE_TYPES.begin())]
                = std::move(parsed);
        }
    }

    // [sdpa_bwd_tolerance.<type>] sets constants of the SDPA backward dynamic tolerance for one
    // output type, and [sdpa_bwd_tolerance.<type>.<arch>] sets them for the devices whose
    // architecture name contains <arch>. Another type, another key and a value that is no
    // number in range are load errors, so that a constant the harness does not read cannot sit
    // in a file unnoticed.
    void parseSdpaBwdTolerance(const toml::node& node)
    {
        static constexpr const char* K_SECTION = "TestSettings: [sdpa_bwd_tolerance]";

        const auto* table = node.as_table();
        if(table == nullptr)
        {
            throw std::runtime_error(std::string(K_SECTION) + " is not a table");
        }
        for(const auto& [typeName, typeNode] : *table)
        {
            const std::string type(typeName.str());
            if(type != "bf16" && type != "fp16" && type != "fp32")
            {
                throw std::runtime_error(std::string(K_SECTION) + " has unknown output type '"
                                         + type + R"~(' (expected "bf16", "fp16" or "fp32"))~");
            }
            const std::string where = std::string(K_SECTION) + "." + type;
            const auto* typeTable = typeNode.as_table();
            if(typeTable == nullptr)
            {
                throw std::runtime_error(where + " is not a table");
            }
            SdpaBwdTypeSection section;
            section.common = parseSdpaBwdKeys(*typeTable, where, &section.archs);
            _sdpaBwdTolerance[type] = std::move(section);
        }
    }

    // The keys of one [sdpa_bwd_tolerance.<type>] table or of one of its architecture tables.
    // `archs` receives the architecture tables; it is null inside an architecture table, which
    // holds keys only.
    static SdpaBwdToleranceOverride
        parseSdpaBwdKeys(const toml::table& table,
                         const std::string& where,
                         std::map<std::string, SdpaBwdToleranceOverride>* archs)
    {
        SdpaBwdToleranceOverride parsed;
        for(const auto& [key, value] : table)
        {
            const std::string name(key.str());
            std::optional<double>* field = nullptr;
            if(name == "lambda_dq")
            {
                field = &parsed.lambdaDq;
            }
            else if(name == "lambda_dk")
            {
                field = &parsed.lambdaDk;
            }
            else if(name == "lambda_dv")
            {
                field = &parsed.lambdaDv;
            }
            else if(name == "lambda_dbias")
            {
                field = &parsed.lambdaDbias;
            }
            else if(name == "floor")
            {
                field = &parsed.floorAtol;
            }

            if(field == nullptr)
            {
                if(archs != nullptr && value.is_table())
                {
                    (*archs)[name]
                        = parseSdpaBwdKeys(*value.as_table(), where + "." + name, nullptr);
                    continue;
                }
                throw std::runtime_error(where + " has unknown key '" + name
                                         + "' (expected 'lambda_dq', 'lambda_dk', 'lambda_dv', "
                                           "'lambda_dbias' or 'floor')");
            }

            const auto number = value.value<double>();
            if(!number.has_value())
            {
                throw std::runtime_error(where + " '" + name + "' must be a number");
            }
            const bool isFloor = name == "floor";
            const bool inRange
                = std::isfinite(*number) && (isFloor ? *number > 0.0 : *number >= 0.0);
            if(!inRange)
            {
                throw std::runtime_error(where + " '" + name + "' must be finite and "
                                         + (isFloor ? "positive" : "not negative"));
            }
            *field = number;
        }
        return parsed;
    }

    static SkipEntry parseTestSkip(const toml::node& node)
    {
        static constexpr const char* K_SECTION = "TestSettings: [[test_skips]]";

        const auto* table = node.as_table();
        if(table == nullptr)
        {
            throw std::runtime_error(std::string(K_SECTION) + " entry is not a table");
        }

        SkipEntry parsed;
        // 'archs' and 'platforms' are both optional. Empty = matches any.
        parsed.archs = parseStringArray(*table, "archs", K_SECTION);
        parsed.platforms = parseStringArray(*table, "platforms", K_SECTION);
        parsed.filters = parseStringArray(*table, "filters", K_SECTION);
        if(parsed.filters.empty())
        {
            throw std::runtime_error(std::string(K_SECTION) + " entry missing 'filters' array");
        }

        auto reason = (*table)["reason"].value<std::string>();
        if(!reason.has_value() || reason->empty())
        {
            throw std::runtime_error(std::string(K_SECTION) + " entry missing 'reason'");
        }
        parsed.reason = std::move(*reason);

        return parsed;
    }

    void parseModelRunner(const toml::node& node)
    {
        static constexpr const char* K_SECTION = "TestSettings: [model_runner]";

        const auto* table = node.as_table();
        if(table == nullptr)
        {
            throw std::runtime_error(std::string(K_SECTION) + " is not a table");
        }
        for(const auto& [op, opNode] : *table)
        {
            const std::string section = std::string(K_SECTION) + "." + std::string(op.str());
            const auto* opTable = opNode.as_table();
            if(opTable == nullptr)
            {
                throw std::runtime_error(section + " is not a table");
            }
            for(const auto& [key, value] : *opTable)
            {
                if(key.str() != "base")
                {
                    throw std::runtime_error(section + " has unknown key '" + std::string(key.str())
                                             + "' (expected base)");
                }
                const auto base = value.value<std::string>();
                if(!value.is_string() || !base.has_value() || base->empty())
                {
                    throw std::runtime_error(section + ".base must be a non-empty string");
                }
                _modelRunnerBases[std::string(op.str())] = *base;
            }
        }
    }

    static std::string trimmed(std::string_view text)
    {
        const auto first = text.find_first_not_of(" \t");
        if(first == std::string_view::npos)
        {
            return "";
        }
        const auto last = text.find_last_not_of(" \t");
        return std::string(text.substr(first, last - first + 1));
    }

    static DefectSkipCondition
        parseDefectSkipCondition(std::string_view key, const toml::node& value, const char* section)
    {
        DefectSkipCondition condition;
        condition.key = std::string(key);
        const std::string where = std::string(section) + " 'when' key '" + condition.key + "'";
        if(const auto* arr = value.as_array())
        {
            for(const auto& item : *arr)
            {
                const auto text = item.value<std::string>();
                if(!item.is_string() || !text.has_value() || trimmed(*text).empty())
                {
                    throw std::runtime_error(where
                                             + ": every array value must be a non-empty string");
                }
                condition.values.push_back(trimmed(*text));
            }
            if(condition.values.empty())
            {
                throw std::runtime_error(where + ": the array is empty");
            }
            return condition;
        }
        const auto text = value.value<std::string>();
        if(!value.is_string() || !text.has_value())
        {
            throw std::runtime_error(where + ": the value must be a string or an array of strings");
        }
        const std::string head = trimmed(*text);
        if(head.rfind("!=", 0) == 0)
        {
            condition.negated = true;
            condition.values.push_back(trimmed(std::string_view(head).substr(2)));
        }
        else if(head.rfind('=', 0) == 0)
        {
            condition.values.push_back(trimmed(std::string_view(head).substr(1)));
        }
        else
        {
            condition.values.push_back(head);
        }
        if(condition.values.front().empty())
        {
            throw std::runtime_error(where + ": the value is empty");
        }
        return condition;
    }

    static DefectSkip parseDefectSkip(const toml::node& node)
    {
        static constexpr const char* K_SECTION = "TestSettings: [[defect_skips]]";
        static constexpr std::array<std::string_view, 7> K_KEYS
            = {"ticket", "op", "cause", "reason", "archs", "platforms", "when"};

        const auto* table = node.as_table();
        if(table == nullptr)
        {
            throw std::runtime_error(std::string(K_SECTION) + " entry is not a table");
        }
        for(const auto& entry : *table)
        {
            if(std::find(K_KEYS.begin(), K_KEYS.end(), entry.first.str()) == K_KEYS.end())
            {
                throw std::runtime_error(std::string(K_SECTION) + " entry has unknown key '"
                                         + std::string(entry.first.str())
                                         + "' (expected ticket, op, cause, reason, "
                                           "archs, platforms or when)");
            }
        }

        DefectSkip parsed;
        const auto requiredString = [&](std::string_view key) {
            const auto value = (*table)[key].value<std::string>();
            if(!(*table)[key].is_string() || !value.has_value() || value->empty())
            {
                throw std::runtime_error(std::string(K_SECTION) + " entry missing '"
                                         + std::string(key) + "'");
            }
            return *value;
        };
        parsed.ticket = requiredString("ticket");
        parsed.cause = requiredString("cause");
        if(parsed.cause != "engine" && parsed.cause != "reference")
        {
            throw std::runtime_error(std::string(K_SECTION) + " entry has cause '" + parsed.cause
                                     + "' (expected engine or reference)");
        }
        parsed.reason = requiredString("reason");
        if((*table).contains("op"))
        {
            parsed.op = requiredString("op");
        }
        parsed.archs = parseStringArray(*table, "archs", K_SECTION);
        parsed.platforms = parseStringArray(*table, "platforms", K_SECTION);
        parsed.when = parseWhenTable(*table, K_SECTION);
        return parsed;
    }

    struct SdpaBwdTypeSection
    {
        SdpaBwdToleranceOverride common;
        std::map<std::string, SdpaBwdToleranceOverride> archs;
    };

    std::vector<ToleranceRule> _overrides;
    std::vector<ValidatorEntry> _validatorOverrides;
    std::vector<SkipEntry> _skips;
    // One [conv_<direction>_tolerance.<output type>] table: its own coefficients, and the
    // coefficients of each arch table under it by the arch name.
    struct ConvToleranceTable
    {
        hipdnn_test_sdk::utilities::conv::ConvToleranceCoefficients coefficients;
        std::vector<
            std::pair<std::string, hipdnn_test_sdk::utilities::conv::ConvToleranceCoefficients>>
            archTables;
    };

    std::array<std::array<ConvToleranceTable, K_CONV_TOLERANCE_TYPES.size()>,
               K_CONV_TOLERANCE_TABLES.size()>
        _convTolerance{};
    std::map<std::string, SdpaBwdTypeSection> _sdpaBwdTolerance;
    std::map<std::string, std::string> _modelRunnerBases;
    std::vector<DefectSkip> _defectSkips;
};

} // namespace hipdnn_integration_tests
