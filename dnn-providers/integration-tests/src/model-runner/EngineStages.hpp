// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <optional>

#include "harness/VariantPack.hpp"
#include "harness/bundle/GraphSession.hpp"
#include "harness/bundle/IGraphEngineRunner.hpp"
#include "harness/bundle/LoadedEngine.hpp"
#include "model-runner/CaseExecutor.hpp"

namespace hipdnn_integration_tests::model_runner
{

// Builds the case's plans once. A failure is recorded on `out` by recordPlanBuildFailure().
// Returns true when the plans built.
bool buildCasePlans(bundle::IGraphEngineRunner& runner,
                    bundle::GraphSession& session,
                    const std::optional<bundle::LoadedEngine>& engine,
                    CaseOutcome& out);

// Executes the plans buildCasePlans() built, without building them again. Any failure, whatever
// its status, is recorded on `out` as an engine error. Returns true when the engine ran.
bool executeCasePlans(bundle::IGraphEngineRunner& runner,
                      bundle::GraphSession& session,
                      VariantPack& variantPack,
                      CaseOutcome& out);

} // namespace hipdnn_integration_tests::model_runner
