// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <filesystem>
#include <string>

#include "model-runner/Model.hpp"

namespace hipdnn_integration_tests::model_runner
{

// <exe_dir>/../lib/integration-test-bundles/models/<op dir>. The op dir is the op name with each
// '_' after the first character replaced by '-' (sdpa_fwd -> sdpa-fwd, _selftest -> _selftest).
std::filesystem::path modelDirectory(const std::string& op);

// Reads <dir>/model.yaml. Throws std::runtime_error on a missing or malformed field.
Model loadModel(const std::filesystem::path& dir);

} // namespace hipdnn_integration_tests::model_runner
