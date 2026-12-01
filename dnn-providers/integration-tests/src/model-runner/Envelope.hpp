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

// The cases that one engine claims to accept. A case is inside the envelope on a GPU when it
// breaks no rule that applies on that GPU.
struct Envelope
{
    std::string engine;
    // The GPUs that the envelope covers. On another GPU the engine has no envelope.
    std::vector<std::string> gpus;
    std::vector<EnvelopeRule> rules;

    bool covers(const std::string& gpu) const;

    // The rules that apply on `gpu`.
    std::vector<ForbidRule> rulesFor(const std::string& gpu) const;
};

// <modelDir>/envelopes/<engine>.yaml. Each ':' in the engine name becomes '_'.
std::filesystem::path envelopePath(const std::filesystem::path& modelDir,
                                   const std::string& engine);

// Reads the envelope file of `engine`. Returns std::nullopt when the file does not exist.
// Throws std::runtime_error on a malformed file.
std::optional<Envelope> loadEnvelope(const Model& model,
                                     const std::filesystem::path& modelDir,
                                     const std::string& engine);

// Parses envelope YAML text: `engine`, `gpus` (a non-empty list) and `rules`. A rule takes the
// model rule forms, `only` and a `requires` without `when`, and an optional `gpus` list that is
// a subset of the envelope's GPUs. `where` names the source in error messages.
Envelope parseEnvelope(const Model& model, const std::string& text, const std::string& where);

// True when the case breaks none of the rules.
bool insideEnvelope(const std::vector<ForbidRule>& rules, const Case& c);

// A copy of the model that also holds `rules`, so that the generators emit only cases inside
// them. Throws std::runtime_error when the plain base breaks one of the rules.
Model narrowModel(const Model& model, const std::vector<ForbidRule>& rules);

} // namespace hipdnn_integration_tests::model_runner
