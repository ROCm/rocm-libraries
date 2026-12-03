// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <memory>
#include <utility>

#include <hipdnn_plugin_sdk/PluginLogging.hpp>

#include "engines/plans/MiopenLayernormFwdApplicabilityChecks.hpp"
#include "engines/plans/MiopenLayernormFwdPlan.hpp"
#include "engines/plans/MiopenLayernormFwdPlanBuilder.hpp"

namespace miopen_plugin
{

bool MiopenLayernormFwdPlanBuilder::isApplicable(
    [[maybe_unused]] const HipdnnMiopenHandle& handle,
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph& opGraph) const
{
    return layernorm_fwd_applicability::isSupported(opGraph);
}

size_t MiopenLayernormFwdPlanBuilder::getMaxWorkspaceSize(
    [[maybe_unused]] const HipdnnMiopenHandle& handle,
    [[maybe_unused]] const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph& opGraph,
    [[maybe_unused]] const HipdnnMiopenSettings& executionSettings) const
{
    return 0;
}

void MiopenLayernormFwdPlanBuilder::initializeExecutionSettings(
    [[maybe_unused]] const HipdnnMiopenHandle& handle,
    [[maybe_unused]] const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph& opGraph,
    [[maybe_unused]] const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IEngineConfig&
        engineConfig,
    [[maybe_unused]] HipdnnMiopenSettings& executionSettings) const
{
    // The engine applies the benchmarking knob.
}

void MiopenLayernormFwdPlanBuilder::buildPlan(
    [[maybe_unused]] const HipdnnMiopenHandle& handle,
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph& opGraph,
    [[maybe_unused]] const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IEngineConfig&
        engineConfig,
    HipdnnMiopenContext& executionContext) const
{
    const auto& nodeWrapper = opGraph.getNodeWrapper(0);
    const auto nodeName = nodeWrapper.name();
    HIPDNN_PLUGIN_LOG_INFO("Building LayerNorm forward plan for node: " << nodeName);

    const auto& attrs
        = nodeWrapper.attributesAs<hipdnn_flatbuffers_sdk::data_objects::LayernormAttributes>();
    LayernormFwdParams params(attrs, opGraph.getTensorMap());
    executionContext.setPlan(std::make_unique<MiopenLayernormFwdPlan>(
        std::move(params), executionContext.executionSettings()));
}

std::vector<hipdnn_flatbuffers_sdk::data_objects::KnobT>
    MiopenLayernormFwdPlanBuilder::getCustomKnobs(
        [[maybe_unused]] const HipdnnMiopenHandle& handle,
        [[maybe_unused]] const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph& opGraph) const
{
    return {};
}

} // namespace miopen_plugin
