// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <filesystem>
#include <optional>
#include <string>
#include <vector>

#include "model-runner/Model.hpp"

namespace hipdnn_integration_tests::model_runner
{

struct EnvelopeRule
{
    ForbidRule rule;
    // The GPUs that the rule applies on. Empty means every GPU of the envelope.
    std::vector<std::string> gpus;
};

struct EnvelopeLimit
{
    NumericLimit limit;
    // The GPUs that the limit applies on. Empty means every GPU of the envelope.
    std::vector<std::string> gpus;
};

// What the runner does with an envelope file (its `use` key).
enum class EnvelopeUse
{
    // --narrow generation and the verdict.
    NarrowAndClaim,
    // --narrow generation only. For the verdict the engine has no envelope.
    NarrowOnly
};

// The cases that one engine claims to accept. A case is inside the envelope on a GPU when it
// breaks no rule that applies on that GPU.
struct Envelope
{
    std::string engine;
    EnvelopeUse use = EnvelopeUse::NarrowAndClaim;
    // The GPUs that the envelope covers. On another GPU the engine has no envelope.
    std::vector<std::string> gpus;
    // The platforms that the envelope covers. Empty means every platform.
    std::vector<std::string> platforms;
    std::vector<EnvelopeRule> rules;
    std::vector<EnvelopeLimit> limits;

    bool covers(const std::string& gpu) const;

    // True when `platform` is one of `platforms`, or `platforms` is empty.
    bool coversPlatform(const std::string& platform) const;

    // The rules that apply on `gpu`.
    std::vector<ForbidRule> rulesFor(const std::string& gpu) const;

    // The limits that apply on `gpu`.
    std::vector<NumericLimit> limitsFor(const std::string& gpu) const;
};

// <modelDir>/envelopes/<engine>.yaml. Each ':' in the engine name becomes '_'.
std::filesystem::path envelopePath(const std::filesystem::path& modelDir,
                                   const std::string& engine);

// Reads the envelope file of `engine`. Returns std::nullopt when the file does not exist.
// Throws std::runtime_error on a malformed file.
std::optional<Envelope> loadEnvelope(const Model& model,
                                     const std::filesystem::path& modelDir,
                                     const std::string& engine);

// Parses envelope YAML text: `engine`, an optional `use` (narrow_and_claim, the default, or
// narrow_only), `gpus` (a non-empty list), an optional `platforms` list and `rules`. A rule takes
// the model rule forms, `only` and a `requires` without `when`, and an optional `gpus` list that
// is a subset of the envelope's GPUs. A rule can instead hold `limit: {expression, max}`: the
// expression reads model variables, and a case is outside when its value is above max. `where`
// names the source in error messages.
Envelope parseEnvelope(const Model& model, const std::string& text, const std::string& where);

// The rules that apply on `gpu` and `platform`. std::nullopt when there is no envelope or it does
// not cover `gpu` or `platform`: the engine then has no envelope there.
std::optional<std::vector<ForbidRule>> envelopeRules(const std::optional<Envelope>& envelope,
                                                     const std::string& gpu,
                                                     const std::string& platform);

// The rules that the verdict holds the engine to on `gpu` and `platform`: as envelopeRules, but
// std::nullopt when the envelope's use is narrow_only.
std::optional<std::vector<ForbidRule>> claimRules(const std::optional<Envelope>& envelope,
                                                  const std::string& gpu,
                                                  const std::string& platform);

// The limits that apply on `gpu` and `platform`. Empty when there is no envelope or it does not
// cover `gpu` or `platform`.
std::vector<NumericLimit> envelopeLimits(const std::optional<Envelope>& envelope,
                                         const std::string& gpu,
                                         const std::string& platform);

// True when the case breaks none of the rules.
bool insideEnvelope(const std::vector<ForbidRule>& rules, const Case& c);

// True when the case breaks none of the rules and is above none of the limits.
bool insideEnvelope(const std::vector<ForbidRule>& rules,
                    const std::vector<NumericLimit>& limits,
                    const Model& model,
                    const Case& c);

// A copy of the model that also holds `rules` and `limits`, so that the generators emit only cases
// inside them. `base` is the base case of the run; the plain base may break the rules. Throws
// std::runtime_error when `base` breaks one of the rules or limits.
Model narrowModel(const Model& model,
                  const std::vector<ForbidRule>& rules,
                  const Case& base,
                  const std::vector<NumericLimit>& limits = {});

} // namespace hipdnn_integration_tests::model_runner
