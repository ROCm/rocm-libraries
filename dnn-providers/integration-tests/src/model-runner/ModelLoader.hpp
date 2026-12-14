// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <filesystem>
#include <functional>
#include <optional>
#include <string>
#include <vector>

#include "model-runner/Model.hpp"

namespace hipdnn_integration_tests::model_runner
{

namespace detail
{
struct YamlNode;
}

enum class RuleSource
{
    Model,
    Envelope
};

// <exe_dir>/../lib/integration-test-bundles/models/<op dir>. The op dir is the op name with each
// '_' after the first character replaced by '-' (sdpa_fwd -> sdpa-fwd, _selftest -> _selftest).
std::filesystem::path modelDirectory(const std::string& op);

// Gives the bytes of a file that the model names in its folder, or std::nullopt when it is
// missing.
using ModelFileReader = std::function<std::optional<std::string>(const std::string& name)>;

// Reads <dir>/model.yaml and the files that it names in <dir>. Throws std::runtime_error on a
// missing or malformed field or file.
Model loadModel(const std::filesystem::path& dir);

// Parses model YAML text. `where` names the source in error messages. `readFile` reads the files
// that the model names. Without it, a named file is missing.
Model parseModel(const std::string& text,
                 const std::string& where,
                 const ModelFileReader& readFile = {});

// Throws std::runtime_error when a rule entry of any source carries `category`, `reference` or
// `needs`: reference gaps are declared under `exclusions:`. `ruleWhere` names the entry.
void refuseGapKeys(const detail::YamlNode& rule, const std::string& ruleWhere);

// Reads one entry of a rules list and appends its forbid rules to `out`. An entry gives exactly
// one of `forbid`, `requires` (with `when` and `then`) and, in an envelope file only, `only`.
// In an envelope file, `requires` can omit `when`, and a `gpus` key is allowed (the caller reads
// it). Throws std::runtime_error for another form.
void readRule(const Model& model,
              const detail::YamlNode& rule,
              const std::string& where,
              RuleSource source,
              std::vector<ForbidRule>& out);

} // namespace hipdnn_integration_tests::model_runner
