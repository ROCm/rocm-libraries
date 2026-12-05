// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <memory>
#include <utility>

#include <hipdnn_plugin_sdk/PluginLogging.hpp>

#include "engines/plans/MiopenRMSNormFwdApplicabilityChecks.hpp"
#include "engines/plans/MiopenRMSNormFwdPlan.hpp"
#include "engines/plans/MiopenRMSNormFwdPlanBuilder.hpp"

namespace miopen_plugin
{

bool MiopenRMSNormFwdPlanBuilder::isApplicable(
    [[maybe_unused]] const HipdnnMiopenHandle& handle,
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph& opGraph) const
{
    return rmsnorm_fwd_applicability::isSupported(opGraph);
}

size_t MiopenRMSNormFwdPlanBuilder::getMaxWorkspaceSize(
    [[maybe_unused]] const HipdnnMiopenHandle& handle,
    [[maybe_unused]] const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph& opGraph,
    [[maybe_unused]] const HipdnnMiopenSettings& executionSettings) const
{
    return 0;
}

void MiopenRMSNormFwdPlanBuilder::initializeExecutionSettings(
    [[maybe_unused]] const HipdnnMiopenHandle& handle,
    [[maybe_unused]] const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph& opGraph,
    [[maybe_unused]] const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IEngineConfig&
        engineConfig,
    [[maybe_unused]] HipdnnMiopenSettings& executionSettings) const
{
}

void MiopenRMSNormFwdPlanBuilder::buildPlan(
    [[maybe_unused]] const HipdnnMiopenHandle& handle,
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph& opGraph,
    [[maybe_unused]] const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IEngineConfig&
        engineConfig,
    HipdnnMiopenContext& executionContext) const
{
    const auto& nodeWrapper = opGraph.getNodeWrapper(0);
    const auto nodeName = nodeWrapper.name();
    const auto& attributes
        = nodeWrapper.attributesAs<hipdnn_flatbuffers_sdk::data_objects::RMSNormAttributes>();
    HIPDNN_PLUGIN_LOG_INFO("Building RMSNorm forward plan for node: " << nodeName);
    MiopenRMSNormFwdParams params(attributes, opGraph.getTensorMap());
    executionContext.setPlan(std::make_unique<MiopenRMSNormFwdPlan>(std::move(params)));
}

std::vector<hipdnn_flatbuffers_sdk::data_objects::KnobT>
    MiopenRMSNormFwdPlanBuilder::getCustomKnobs(
        [[maybe_unused]] const HipdnnMiopenHandle& handle,
        [[maybe_unused]] const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph& opGraph) const
{
    return {};
}

} // namespace miopen_plugin
