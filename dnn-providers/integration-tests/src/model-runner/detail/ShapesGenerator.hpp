// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include "model-runner/Generator.hpp"
#include "model-runner/Model.hpp"

namespace hipdnn_integration_tests::model_runner::detail
{

// The shapes_at_base generator. The seed breaks ties in the pair step and selects the walk.
// `shapes` Real runs only the group step and has no walk; Synthetic skips the group step. Throws
// std::invalid_argument when the model has no shape_axes or no cost.
std::unique_ptr<CaseGenerator> makeShapesGenerator(const Model& model,
                                                   const Case& base,
                                                   std::uint64_t seed,
                                                   ShapesMode shapes);

// Writes the lines to shapes-never-fit.txt in `dir` when there are lines. Returns false on a
// write error.
bool writeNeverFitReport(const std::filesystem::path& dir, const std::vector<std::string>& lines);

} // namespace hipdnn_integration_tests::model_runner::detail
