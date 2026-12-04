// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include "engines/plans/MiopenActivationBackwardPlanBuilder.hpp"

#include "engines/plans/MiopenActivationBackwardChecks.hpp"
#include "engines/plans/MiopenActivationBackwardPlan.hpp"

namespace miopen_plugin
{
using hipdnn_flatbuffers_sdk::data_objects::PointwiseAttributes;

bool MiopenActivationBackwardPlanBuilder::isApplicable(
    [[maybe_unused]] const HipdnnMiopenHandle& handle, const IGraph& opGraph) const
{
    if(opGraph.getGraph().is_override_shape_enabled())
    {
        HIPDNN_PLUGIN_LOG_INFO("Activation backward does not support override shapes");
        return false;
    }
    return activation_backward_applicability::isSupported(opGraph);
}

size_t MiopenActivationBackwardPlanBuilder::getMaxWorkspaceSize(
    [[maybe_unused]] const HipdnnMiopenHandle& handle,
    const IGraph& opGraph,
    [[maybe_unused]] const HipdnnMiopenSettings& settings) const
{
    const auto& attrs = opGraph.getNodeWrapper(0).attributesAs<PointwiseAttributes>();
    return MiopenActivationBackwardParams(attrs, opGraph.getTensorMap()).workspaceSize();
}

void MiopenActivationBackwardPlanBuilder::initializeExecutionSettings(
    [[maybe_unused]] const HipdnnMiopenHandle& handle,
    [[maybe_unused]] const IGraph& opGraph,
    [[maybe_unused]] const IEngineConfig& engineConfig,
    [[maybe_unused]] HipdnnMiopenSettings& settings) const
{
}

void MiopenActivationBackwardPlanBuilder::buildPlan(
    [[maybe_unused]] const HipdnnMiopenHandle& handle,
    const IGraph& opGraph,
    [[maybe_unused]] const IEngineConfig& engineConfig,
    HipdnnMiopenContext& context) const
{
    const auto& attrs = opGraph.getNodeWrapper(0).attributesAs<PointwiseAttributes>();
    context.setPlan(std::make_unique<MiopenActivationBackwardPlan>(
        MiopenActivationBackwardParams(attrs, opGraph.getTensorMap())));
}

std::vector<hipdnn_flatbuffers_sdk::data_objects::KnobT>
    MiopenActivationBackwardPlanBuilder::getCustomKnobs(
        [[maybe_unused]] const HipdnnMiopenHandle& handle,
        [[maybe_unused]] const IGraph& opGraph) const
{
    return {};
}

} // namespace miopen_plugin
