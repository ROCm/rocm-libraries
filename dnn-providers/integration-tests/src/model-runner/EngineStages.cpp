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
    if(plans.declined)
    {
        out.declineReason = "plan build: " + plans.message;
        out.declineStage = CaseOutcome::DeclineStage::PlanBuild;
        return false;
    }
    if(!plans.ok)
    {
        recordEngineFailure(out, CaseOutcome::DeclineStage::PlanBuild, plans.code, plans.message);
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
    if(result.declined)
    {
        out.accepted = false;
        out.declineStage = CaseOutcome::DeclineStage::Execute;
        out.declineReason = "execute: " + result.message;
        return false;
    }
    if(!result.ok)
    {
        recordEngineFailure(out, CaseOutcome::DeclineStage::Execute, result.code, result.message);
        return false;
    }
    return true;
}

} // namespace hipdnn_integration_tests::model_runner
