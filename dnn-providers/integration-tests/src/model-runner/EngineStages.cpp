// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "model-runner/EngineStages.hpp"

#include "model-runner/Verdict.hpp"

namespace hipdnn_integration_tests::model_runner
{

bool buildCasePlans(bundle::IGraphEngineRunner& runner,
                    bundle::GraphSession& session,
                    const std::optional<bundle::LoadedEngine>& engine,
                    CaseOutcome& out)
{
    const bundle::EngineOpResult plans = runner.buildPlans(session, engine);
    if(!plans.ok)
    {
        recordPlanBuildFailure(out, plans.code, plans.message);
        return false;
    }
    out.accepted = true;
    return true;
}

bool executeCasePlans(bundle::IGraphEngineRunner& runner,
                      bundle::GraphSession& session,
                      VariantPack& variantPack,
                      CaseOutcome& out)
{
    const bundle::EngineOpResult result = runner.executeBuilt(session, variantPack);
    if(!result.ok)
    {
        out.engineErrored = true;
        out.engineError = result.message;
        return false;
    }
    return true;
}

} // namespace hipdnn_integration_tests::model_runner
