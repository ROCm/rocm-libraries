// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <exception>
#include <memory>

#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/FlatbufferTypeHelpers.hpp>
#include <hipdnn_plugin_sdk/DeviceQuery.hpp>
#include <hipdnn_plugin_sdk/PluginLogging.hpp>

#include "Workarounds.hpp"
#include "engines/plans/MiopenConvFwdBiasResAddActivChecks.hpp"
#include "engines/plans/MiopenConvFwdBiasResAddActivPlan.hpp"
#include "engines/plans/MiopenConvFwdBiasResAddActivPlanBuilder.hpp"

namespace miopen_plugin
{

bool MiopenConvFwdBiasResAddActivPlanBuilder::isGraphApplicable(
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph& opGraph)
{
    if(opGraph.getGraph().is_override_shape_enabled())
    {
        HIPDNN_PLUGIN_LOG_INFO(
            "ConvFwdBiasResAddActiv plan builder does not support override shapes");
        return false;
    }

    return conv_fwd_bias_res_add_activ_applicability::isSupported(opGraph);
}

bool MiopenConvFwdBiasResAddActivPlanBuilder::isApplicable(
    const HipdnnMiopenHandle& handle,
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph& opGraph) const
{
    if(opGraph.getGraph().is_override_shape_enabled())
    {
        HIPDNN_PLUGIN_LOG_INFO(
            "ConvFwdBiasResAddActiv plan builder does not support override shapes");
        return false;
    }

    try
    {
        const auto config = conv_fwd_bias_res_add_activ_applicability::resolve(opGraph);
        REJECT_IF_WORKAROUND_ISSUE_5409(handle);

        // Static CK arch/dtype/groupCount checks assume CK plugins are enabled in MIOpen;
        // a follow-up will delegate applicability once MIOpen adds a non-executing query API.
        const auto arch = hipdnn_plugin_sdk::getDeviceArch(handle.getStream());
        if(!conv_fwd_bias_res_add_activ_applicability::isArchAndDataTypeSupported(arch,
                                                                                  config.dataType))
        {
            HIPDNN_PLUGIN_LOG_INFO(
                "ConvFwdBiasResAddActiv plan builder: unsupported architecture/data type ("
                << arch << ", " << hipdnn_flatbuffers_sdk::data_objects::toString(config.dataType)
                << ")");
            return false;
        }
        if(!conv_fwd_bias_res_add_activ_applicability::isGroupCountSupportedOnArch(
               arch, config.groupCount))
        {
            HIPDNN_PLUGIN_LOG_INFO("ConvFwdBiasResAddActiv plan builder: unsupported groupCount "
                                   << config.groupCount << " on architecture " << arch);
            return false;
        }
        return true;
    }
    catch(const std::exception& e)
    {
        HIPDNN_PLUGIN_LOG_INFO("ConvFwdBiasResAddActiv plan builder: " << e.what());
        return false;
    }
}

size_t MiopenConvFwdBiasResAddActivPlanBuilder::getMaxWorkspaceSize(
    [[maybe_unused]] const HipdnnMiopenHandle& handle,
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph& opGraph,
    [[maybe_unused]] const HipdnnMiopenSettings& executionSettings) const
{
    static_cast<void>(conv_fwd_bias_res_add_activ_applicability::resolve(opGraph));
    return 0;
}

void MiopenConvFwdBiasResAddActivPlanBuilder::initializeExecutionSettings(
    [[maybe_unused]] const HipdnnMiopenHandle& handle,
    [[maybe_unused]] const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph& opGraph,
    [[maybe_unused]] const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IEngineConfig&
        engineConfig,
    [[maybe_unused]] HipdnnMiopenSettings& executionSettings) const
{
}

void MiopenConvFwdBiasResAddActivPlanBuilder::buildPlan(
    [[maybe_unused]] const HipdnnMiopenHandle& handle,
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph& opGraph,
    [[maybe_unused]] const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IEngineConfig&
        engineConfig,
    HipdnnMiopenContext& executionContext) const
{
    const auto config = conv_fwd_bias_res_add_activ_applicability::resolve(opGraph);
    auto plan = std::make_unique<MiopenConvFwdBiasResAddActivPlan>(config);
    executionContext.setPlan(std::move(plan));
}

std::vector<hipdnn_flatbuffers_sdk::data_objects::KnobT>
    MiopenConvFwdBiasResAddActivPlanBuilder::getCustomKnobs(
        [[maybe_unused]] const HipdnnMiopenHandle& handle,
        [[maybe_unused]] const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph& opGraph) const
{
    return {};
}

} // namespace miopen_plugin
