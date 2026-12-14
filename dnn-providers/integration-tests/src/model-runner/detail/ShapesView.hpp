// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <vector>

#include "model-runner/Model.hpp"
#include "model-runner/detail/CaseBuilder.hpp"

namespace hipdnn_integration_tests::model_runner::detail
{

// A copy of the model in which only the shape axes change. A shape axis value is live unless a
// one-term rule forbids it or it is a shape tier. A non-shape axis keeps only its value in
// `base`, or its base value when `base` does not hold it. The settings stay those of `model`.
Model shapesView(const Model& model, const Case& base);

// The view with the plain base.
Model shapesView(const Model& model);

// The values of one setting of the view, each as a list of assignments. A one-axis setting gives
// each live value. A group gives each combination that builds a valid case from `base`.
std::vector<std::vector<Assignment>>
    settingValues(const Model& view, const Case& base, int setting);

// The settings of the shape contexts in shape_contexts order. A group setting comes once.
std::vector<int> contextSettings(const Model& view);

} // namespace hipdnn_integration_tests::model_runner::detail
