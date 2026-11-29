// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <filesystem>

#include "model-runner/Model.hpp"

namespace hipdnn_integration_tests::model_runner::bench
{

// Reads the SDPA forward case-flow model (test-plans/sdpa-fwd/model.yaml and rules.yaml) into a
// Model: axes, child axes, usage labels, the first base case as the base, the first level's
// super_setting as an axis group, and forbid / forbid_any rules.
Model readPocModel(const std::filesystem::path& modelFile, const std::filesystem::path& rulesFile);

} // namespace hipdnn_integration_tests::model_runner::bench
