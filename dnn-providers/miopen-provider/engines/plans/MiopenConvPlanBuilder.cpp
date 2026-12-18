// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <limits>
#include <set>
#include <string>

#include "MiopenApi.hpp"
#include <hipdnn_plugin_sdk/GlobalKnobDefines.hpp>
#include <hipdnn_plugin_sdk/PluginException.hpp>
#include <hipdnn_plugin_sdk/PluginLogging.hpp>

#include "MiopenConvDescriptor.hpp"
#include "MiopenConvPlanBuilder.hpp"
#include "MiopenUtils.hpp"
#include "Workarounds.hpp"
#include "engines/plans/MiopenConvApplicabilityChecks.hpp"
#include "engines/plans/MiopenConvBwdPlan.hpp"
#include "engines/plans/MiopenConvFwdPlan.hpp"
#include "engines/plans/MiopenConvWrwPlan.hpp"
#include "engines/plans/MiopenTensorApplicabilityChecks.hpp"

namespace miopen_plugin
{

MiopenConvPlanBuilder::MiopenConvPlanBuilder(bool deterministic)
    : _deterministic(deterministic)
{
}

namespace
{

bool isApplicableFwd(const HipdnnMiopenHandle& handle,
                     const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph& opGraph,
                     bool deterministicEnabled)
{
    const auto& attr
        = opGraph.getNodeWrapper(0)
              .attributesAs<hipdnn_flatbuffers_sdk::data_objects::ConvolutionFwdAttributes>();

    size_t solutionCount = 0;
    try
    {
        // Reject tensor combinations MIOpen mis-computes before any descriptor or MIOpen call.
        // The size check reads only dims and runs first: it enforces the 2^31 - 1 element limit
        // (ALMIOPEN-3242), which the io validators do not.
        const auto& tensorMap = opGraph.getTensorMap();
        const auto& x = miopen_utils::findTensorAttributes(tensorMap, attr.x_tensor_uid());
        const auto& w = miopen_utils::findTensorAttributes(tensorMap, attr.w_tensor_uid());
        const auto& y = miopen_utils::findTensorAttributes(tensorMap, attr.y_tensor_uid());
        conv_applicability::validateConvFwdSize(x, y);
        conv_applicability::validateConvFwdIoTensors(x, w, y);
        REJECT_IF_WORKAROUND_ALMIOPEN_3776(handle, x, w, y);

        const ConvFwdParams params(attr, tensorMap, deterministicEnabled);

        if(!params.validTensors())
        {
            return false;
        }

        const auto status = miopenConvolutionForwardGetSolutionCount(handle.miopenHandle,
                                                                     params.w().tensorDescriptor(),
                                                                     params.x().tensorDescriptor(),
                                                                     params.conv().convDescriptor(),
                                                                     params.y().tensorDescriptor(),
                                                                     &solutionCount);
        if(status != miopenStatusSuccess)
        {
            return false;
        }
    }
    catch(const std::exception& e)
    {
        HIPDNN_PLUGIN_LOG_INFO(e.what());
        return false;
    }

    return solutionCount != 0;
}

bool isApplicableBwd(const HipdnnMiopenHandle& handle,
                     const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph& opGraph,
                     bool deterministicEnabled)
{
    const auto& attr
        = opGraph.getNodeWrapper(0)
              .attributesAs<hipdnn_flatbuffers_sdk::data_objects::ConvolutionBwdAttributes>();

    size_t solutionCount = 0;
    try
    {
        // Reject tensor combinations MIOpen mis-computes before any descriptor or MIOpen call. The
        // size check reads only dims and runs first: it enforces the 2^31 - 1 element limit, which
        // the io validators do not.
        const auto& tensorMap = opGraph.getTensorMap();
        const auto& dy = miopen_utils::findTensorAttributes(tensorMap, attr.dy_tensor_uid());
        const auto& w = miopen_utils::findTensorAttributes(tensorMap, attr.w_tensor_uid());
        const auto& dx = miopen_utils::findTensorAttributes(tensorMap, attr.dx_tensor_uid());
        conv_applicability::validateConvBwdDataSize(dy, dx);
        conv_applicability::validateConvBwdDataIoTensors(dy, w, dx);

        const ConvBwdParams params(attr, tensorMap, deterministicEnabled);

        if(!params.validTensors())
        {
            return false;
        }

        const auto status
            = miopenConvolutionBackwardDataGetSolutionCount(handle.miopenHandle,
                                                            params.dy().tensorDescriptor(),
                                                            params.w().tensorDescriptor(),
                                                            params.conv().convDescriptor(),
                                                            params.dx().tensorDescriptor(),
                                                            &solutionCount);
        if(status != miopenStatusSuccess)
        {
            return false;
        }
    }
    catch(const std::exception& e)
    {
        HIPDNN_PLUGIN_LOG_INFO(e.what());
        return false;
    }

    return solutionCount != 0;
}

bool isApplicableWrw(const HipdnnMiopenHandle& handle,
                     const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph& opGraph,
                     bool deterministicEnabled)
{
    const auto& attr
        = opGraph.getNodeWrapper(0)
              .attributesAs<hipdnn_flatbuffers_sdk::data_objects::ConvolutionWrwAttributes>();

    size_t solutionCount = 0;
    try
    {
        // Reject tensor combinations MIOpen mis-computes before any descriptor or MIOpen call.
        const auto& tensorMap = opGraph.getTensorMap();
        conv_applicability::validateConvWrwIoTensors(
            miopen_utils::findTensorAttributes(tensorMap, attr.x_tensor_uid()),
            miopen_utils::findTensorAttributes(tensorMap, attr.dy_tensor_uid()),
            miopen_utils::findTensorAttributes(tensorMap, attr.dw_tensor_uid()));

        const ConvWrwParams params(attr, tensorMap, deterministicEnabled);

        if(!params.validTensors())
        {
            return false;
        }

        const auto status
            = miopenConvolutionBackwardWeightsGetSolutionCount(handle.miopenHandle,
                                                               params.dy().tensorDescriptor(),
                                                               params.x().tensorDescriptor(),
                                                               params.conv().convDescriptor(),
                                                               params.dw().tensorDescriptor(),
                                                               &solutionCount);
        if(status != miopenStatusSuccess)
        {
            return false;
        }
    }
    catch(const std::exception& e)
    {
        HIPDNN_PLUGIN_LOG_INFO(e.what());
        return false;
    }

    return solutionCount != 0;
}

MiopenConvPlanBuilder::WorkspaceSizeRange
    getWorkspaceSizeRangeFwd(const HipdnnMiopenHandle& handle,
                             const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph& opGraph,
                             bool deterministicEnabled)
{
    const auto& attr
        = opGraph.getNodeWrapper(0)
              .attributesAs<hipdnn_flatbuffers_sdk::data_objects::ConvolutionFwdAttributes>();
    const ConvFwdParams params(attr, opGraph.getTensorMap(), deterministicEnabled);

    size_t minWorkspace = 0;
    size_t maxWorkspace = 0;
    THROW_ON_MIOPEN_FAILURE(
        miopenConvolutionForwardGetWorkSpaceSizeRange(handle.miopenHandle,
                                                      params.w().tensorDescriptor(),
                                                      params.x().tensorDescriptor(),
                                                      params.conv().convDescriptor(),
                                                      params.y().tensorDescriptor(),
                                                      &minWorkspace,
                                                      &maxWorkspace));

    HIPDNN_PLUGIN_LOG_INFO("Convolution Fwd: Workspace range: min=" << minWorkspace
                                                                    << ", max=" << maxWorkspace);

    return {minWorkspace, maxWorkspace};
}

MiopenConvPlanBuilder::WorkspaceSizeRange
    getWorkspaceSizeRangeBwd(const HipdnnMiopenHandle& handle,
                             const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph& opGraph,
                             bool deterministicEnabled)
{
    const auto& attr
        = opGraph.getNodeWrapper(0)
              .attributesAs<hipdnn_flatbuffers_sdk::data_objects::ConvolutionBwdAttributes>();
    const ConvBwdParams params(attr, opGraph.getTensorMap(), deterministicEnabled);

    size_t minWorkspace = 0;
    size_t maxWorkspace = 0;
    THROW_ON_MIOPEN_FAILURE(
        miopenConvolutionBackwardDataGetWorkSpaceSizeRange(handle.miopenHandle,
                                                           params.dy().tensorDescriptor(),
                                                           params.w().tensorDescriptor(),
                                                           params.conv().convDescriptor(),
                                                           params.dx().tensorDescriptor(),
                                                           &minWorkspace,
                                                           &maxWorkspace));

    HIPDNN_PLUGIN_LOG_INFO("Convolution Bwd: Workspace range: min=" << minWorkspace
                                                                    << ", max=" << maxWorkspace);

    return {minWorkspace, maxWorkspace};
}

MiopenConvPlanBuilder::WorkspaceSizeRange
    getWorkspaceSizeRangeWrw(const HipdnnMiopenHandle& handle,
                             const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph& opGraph,
                             bool deterministicEnabled)
{
    const auto& attr
        = opGraph.getNodeWrapper(0)
              .attributesAs<hipdnn_flatbuffers_sdk::data_objects::ConvolutionWrwAttributes>();
    const ConvWrwParams params(attr, opGraph.getTensorMap(), deterministicEnabled);

    size_t minWorkspace = 0;
    size_t maxWorkspace = 0;
    THROW_ON_MIOPEN_FAILURE(
        miopenConvolutionBackwardWeightsGetWorkSpaceSizeRange(handle.miopenHandle,
                                                              params.dy().tensorDescriptor(),
                                                              params.x().tensorDescriptor(),
                                                              params.conv().convDescriptor(),
                                                              params.dw().tensorDescriptor(),
                                                              &minWorkspace,
                                                              &maxWorkspace));

    HIPDNN_PLUGIN_LOG_INFO("Convolution Wrw: Workspace range: min=" << minWorkspace
                                                                    << ", max=" << maxWorkspace);

    return {minWorkspace, maxWorkspace};
}

size_t getMaxWorkspaceSizeFwd(const HipdnnMiopenHandle& handle,
                              const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph& opGraph,
                              const HipdnnMiopenSettings& executionSettings,
                              bool deterministicEnabled)
{
    size_t workSpaceSize = executionSettings.selectedWorkspaceSize();

    if(workSpaceSize == 0)
    {
        const auto& attr
            = opGraph.getNodeWrapper(0)
                  .attributesAs<hipdnn_flatbuffers_sdk::data_objects::ConvolutionFwdAttributes>();
        const ConvFwdParams params(attr, opGraph.getTensorMap(), deterministicEnabled);
        THROW_ON_MIOPEN_FAILURE(
            miopenConvolutionForwardGetWorkSpaceSize(handle.miopenHandle,
                                                     params.w().tensorDescriptor(),
                                                     params.x().tensorDescriptor(),
                                                     params.conv().convDescriptor(),
                                                     params.y().tensorDescriptor(),
                                                     &workSpaceSize));
    }

    return workSpaceSize;
}

size_t getMaxWorkspaceSizeBwd(const HipdnnMiopenHandle& handle,
                              const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph& opGraph,
                              const HipdnnMiopenSettings& executionSettings,
                              bool deterministicEnabled)
{
    size_t workSpaceSize = executionSettings.selectedWorkspaceSize();

    if(workSpaceSize == 0)
    {
        const auto& attr
            = opGraph.getNodeWrapper(0)
                  .attributesAs<hipdnn_flatbuffers_sdk::data_objects::ConvolutionBwdAttributes>();
        const ConvBwdParams params(attr, opGraph.getTensorMap(), deterministicEnabled);

        THROW_ON_MIOPEN_FAILURE(
            miopenConvolutionBackwardDataGetWorkSpaceSize(handle.miopenHandle,
                                                          params.dy().tensorDescriptor(),
                                                          params.w().tensorDescriptor(),
                                                          params.conv().convDescriptor(),
                                                          params.dx().tensorDescriptor(),
                                                          &workSpaceSize));
    }

    return workSpaceSize;
}

size_t getMaxWorkspaceSizeWrw(const HipdnnMiopenHandle& handle,
                              const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph& opGraph,
                              const HipdnnMiopenSettings& executionSettings,
                              bool deterministicEnabled)
{
    size_t workSpaceSize = executionSettings.selectedWorkspaceSize();

    if(workSpaceSize == 0)
    {
        const auto& attr
            = opGraph.getNodeWrapper(0)
                  .attributesAs<hipdnn_flatbuffers_sdk::data_objects::ConvolutionWrwAttributes>();
        const ConvWrwParams params(attr, opGraph.getTensorMap(), deterministicEnabled);

        THROW_ON_MIOPEN_FAILURE(
            miopenConvolutionBackwardWeightsGetWorkSpaceSize(handle.miopenHandle,
                                                             params.dy().tensorDescriptor(),
                                                             params.x().tensorDescriptor(),
                                                             params.conv().convDescriptor(),
                                                             params.dw().tensorDescriptor(),
                                                             &workSpaceSize));
    }

    return workSpaceSize;
}

void buildPlanFwd(const HipdnnMiopenHandle& handle,
                  const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph& opGraph,
                  HipdnnMiopenContext& executionContext,
                  bool deterministicEnabled)
{
    const auto& attr
        = opGraph.getNodeWrapper(0)
              .attributesAs<hipdnn_flatbuffers_sdk::data_objects::ConvolutionFwdAttributes>();
    ConvFwdParams params(attr, opGraph.getTensorMap(), deterministicEnabled);
    auto plan = std::make_unique<ConvFwdPlan>(
        handle, std::move(params), executionContext.executionSettings());
    executionContext.setPlan(std::move(plan));
}

void buildPlanBwd(const HipdnnMiopenHandle& handle,
                  const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph& opGraph,
                  HipdnnMiopenContext& executionContext,
                  bool deterministicEnabled)
{
    const auto& attr
        = opGraph.getNodeWrapper(0)
              .attributesAs<hipdnn_flatbuffers_sdk::data_objects::ConvolutionBwdAttributes>();
    ConvBwdParams params(attr, opGraph.getTensorMap(), deterministicEnabled);
    auto plan = std::make_unique<ConvBwdPlan>(
        handle, std::move(params), executionContext.executionSettings());
    executionContext.setPlan(std::move(plan));
}

void buildPlanWrw(const HipdnnMiopenHandle& handle,
                  const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph& opGraph,
                  HipdnnMiopenContext& executionContext,
                  bool deterministicEnabled)
{
    const auto& attr
        = opGraph.getNodeWrapper(0)
              .attributesAs<hipdnn_flatbuffers_sdk::data_objects::ConvolutionWrwAttributes>();
    ConvWrwParams params(attr, opGraph.getTensorMap(), deterministicEnabled);
    auto plan = std::make_unique<ConvWrwPlan>(
        handle, std::move(params), executionContext.executionSettings());
    executionContext.setPlan(std::move(plan));
}

} // namespace

bool MiopenConvPlanBuilder::isGraphApplicable(
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph& opGraph)
{
    // Execute-time override shapes can diverge from the compile-time dims this
    // builder matched exactly; the plan bakes those dims into the MIOpen
    // descriptors it builds, so decline rather than risk a mismatch (RFC 0008 §4.6).
    if(opGraph.getGraph().is_override_shape_enabled())
    {
        HIPDNN_PLUGIN_LOG_INFO("Convolution plan builder does not support override shapes");
        return false;
    }

    if(opGraph.nodeCount() != 1)
    {
        HIPDNN_PLUGIN_LOG_INFO(
            "Convolution plan builder is applicable only for single node graphs. Graph "
            "has "
            << opGraph.nodeCount() << " nodes");
        return false;
    }

    if(!opGraph.hasOnlySupportedAttributes(
           std::set<hipdnn_flatbuffers_sdk::data_objects::NodeAttributes>{
               hipdnn_flatbuffers_sdk::data_objects::NodeAttributes::ConvolutionFwdAttributes,
               hipdnn_flatbuffers_sdk::data_objects::NodeAttributes::ConvolutionBwdAttributes,
               hipdnn_flatbuffers_sdk::data_objects::NodeAttributes::ConvolutionWrwAttributes}))
    {
        HIPDNN_PLUGIN_LOG_INFO(
            "Convolution plan builder is not applicable for this node attribute type");
        return false;
    }

    if(conv_applicability::hasPassByValueTensor(opGraph.getTensorMap()))
    {
        HIPDNN_PLUGIN_LOG_INFO("Convolution plan builder does not support pass-by-value tensors");
        return false;
    }

    if(opGraph.getNode(0).compute_data_type()
       != hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT)
    {
        HIPDNN_PLUGIN_LOG_ERROR("Convolution plan builder only supports nodes with an fp32 "
                                "compute_data_type");
        return false;
    }

    return tensor_applicability::isGraphRaggedAndAlignmentSupported(
        opGraph, 4, "Convolution plan builder: ");
}

bool MiopenConvPlanBuilder::isApplicable(
    const HipdnnMiopenHandle& handle,
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph& opGraph) const
{
    if(!isGraphApplicable(opGraph))
    {
        return false;
    }

    const auto& node = opGraph.getNode(0);
    bool ret = false;

    switch(node.attributes_type())
    {
    case hipdnn_flatbuffers_sdk::data_objects::NodeAttributes::ConvolutionFwdAttributes:
        ret = isApplicableFwd(handle, opGraph, _deterministic);
        break;
    case hipdnn_flatbuffers_sdk::data_objects::NodeAttributes::ConvolutionBwdAttributes:
        ret = isApplicableBwd(handle, opGraph, _deterministic);
        break;
    case hipdnn_flatbuffers_sdk::data_objects::NodeAttributes::ConvolutionWrwAttributes:
        ret = isApplicableWrw(handle, opGraph, _deterministic);
        break;
    default:
        break;
    }

    if(!ret)
    {
        HIPDNN_PLUGIN_LOG_INFO("Convolution plan builder is not applicable for this graph");
    }
    return ret;
}

MiopenConvPlanBuilder::WorkspaceSizeRange MiopenConvPlanBuilder::getWorkspaceSizeRange(
    const HipdnnMiopenHandle& handle,
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph& opGraph) const
{
    if(opGraph.nodeCount() != 1)
    {
        throw hipdnn_plugin_sdk::HipdnnPluginException(
            HIPDNN_PLUGIN_STATUS_BAD_PARAM,
            "Convolution plan builder supports only single node graphs. Graph has "
                + std::to_string(opGraph.nodeCount()) + " nodes");
    }

    const auto& node = opGraph.getNode(0);

    switch(node.attributes_type())
    {
    case hipdnn_flatbuffers_sdk::data_objects::NodeAttributes::ConvolutionFwdAttributes:
        return getWorkspaceSizeRangeFwd(handle, opGraph, _deterministic);
    case hipdnn_flatbuffers_sdk::data_objects::NodeAttributes::ConvolutionBwdAttributes:
        return getWorkspaceSizeRangeBwd(handle, opGraph, _deterministic);
    case hipdnn_flatbuffers_sdk::data_objects::NodeAttributes::ConvolutionWrwAttributes:
        return getWorkspaceSizeRangeWrw(handle, opGraph, _deterministic);
    default:
        throw hipdnn_plugin_sdk::HipdnnPluginException(
            HIPDNN_PLUGIN_STATUS_BAD_PARAM,
            "Unsupported node type for convolution plan builder: "
                + std::string(
                    hipdnn_flatbuffers_sdk::data_objects::toString(node.attributes_type())));
    }
}

size_t MiopenConvPlanBuilder::getMaxWorkspaceSize(
    const HipdnnMiopenHandle& handle,
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph& opGraph,
    const HipdnnMiopenSettings& executionSettings) const
{
    if(opGraph.nodeCount() != 1)
    {
        throw hipdnn_plugin_sdk::HipdnnPluginException(
            HIPDNN_PLUGIN_STATUS_BAD_PARAM,
            "Convolution plan builder supports only single node graphs. Graph has "
                + std::to_string(opGraph.nodeCount()) + " nodes");
    }

    // Benchmarking runs Find, which should see every solver. The range max bounds them all and,
    // unlike miopen*GetWorkSpaceSize, does not change with the find-db. A default cached by
    // initializeExecutionSettings() already holds it.
    if(executionSettings.benchmarkingEnabled()
       && !executionSettings.workspaceSizeLimit().has_value()
       && !executionSettings.defaultWorkspaceSize().has_value())
    {
        return getWorkspaceSizeRange(handle, opGraph).max;
    }

    const auto& node = opGraph.getNode(0);

    switch(node.attributes_type())
    {
    case hipdnn_flatbuffers_sdk::data_objects::NodeAttributes::ConvolutionFwdAttributes:
        return getMaxWorkspaceSizeFwd(handle, opGraph, executionSettings, _deterministic);
    case hipdnn_flatbuffers_sdk::data_objects::NodeAttributes::ConvolutionBwdAttributes:
        return getMaxWorkspaceSizeBwd(handle, opGraph, executionSettings, _deterministic);
    case hipdnn_flatbuffers_sdk::data_objects::NodeAttributes::ConvolutionWrwAttributes:
        return getMaxWorkspaceSizeWrw(handle, opGraph, executionSettings, _deterministic);
    default:
        throw hipdnn_plugin_sdk::HipdnnPluginException(
            HIPDNN_PLUGIN_STATUS_BAD_PARAM,
            "Unsupported node type for convolution plan builder: "
                + std::string(
                    hipdnn_flatbuffers_sdk::data_objects::toString(node.attributes_type())));
    }
}

void MiopenConvPlanBuilder::initializeExecutionSettings(
    const HipdnnMiopenHandle& handle,
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph& opGraph,
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IEngineConfig& engineConfig,
    HipdnnMiopenSettings& executionSettings) const
{
    // Read workspace size limit knob setting
    if(engineConfig.isValid()
       && engineConfig.hasKnobSetting(hipdnn_plugin_sdk::WORKSPACE_SIZE_LIMIT_KNOB_NAME))
    {
        const auto& knobSetting
            = engineConfig.getKnobSettingByName(hipdnn_plugin_sdk::WORKSPACE_SIZE_LIMIT_KNOB_NAME);

        if(knobSetting.valueType() != hipdnn_flatbuffers_sdk::data_objects::KnobValue::IntValue)
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_BAD_PARAM,
                "Workspace size limit knob setting value is not an integer. Type: "
                    + std::string(hipdnn_flatbuffers_sdk::data_objects::EnumNameKnobValue(
                        knobSetting.valueType())));
        }

        const auto value
            = knobSetting.valueAs<hipdnn_flatbuffers_sdk::data_objects::IntValue>().value();

        if(value < 0)
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_INVALID_VALUE,
                "Invalid workspace size limit value: " + std::to_string(value) + ". Must be >= 0");
        }

        const auto range = getWorkspaceSizeRange(handle, opGraph);

        if(static_cast<size_t>(value) < range.min || static_cast<size_t>(value) > range.max)
        {
            throw hipdnn_plugin_sdk::HipdnnPluginException(
                HIPDNN_PLUGIN_STATUS_INVALID_VALUE,
                "Invalid workspace size limit value: " + std::to_string(value)
                    + ". Must be in range [" + std::to_string(range.min) + ", "
                    + std::to_string(range.max) + "]");
        }

        executionSettings.setWorkspaceSizeLimit(static_cast<size_t>(value));
        executionSettings.setDefaultWorkspaceSize(range.max);
    }

    if(!executionSettings.workspaceSizeLimit().has_value())
    {
        const auto maxWs = getMaxWorkspaceSize(handle, opGraph, executionSettings);
        executionSettings.setDefaultWorkspaceSize(maxWs);
    }
}

void MiopenConvPlanBuilder::buildPlan(
    const HipdnnMiopenHandle& handle,
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph& opGraph,
    [[maybe_unused]] const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IEngineConfig&
        engineConfig,
    HipdnnMiopenContext& executionContext) const
{
    if(opGraph.nodeCount() != 1)
    {
        throw hipdnn_plugin_sdk::HipdnnPluginException(
            HIPDNN_PLUGIN_STATUS_BAD_PARAM,
            "Convolution plan builder supports only single node graphs. Graph has "
                + std::to_string(opGraph.nodeCount()) + " nodes");
    }

    const auto& nodeWrapper = opGraph.getNodeWrapper(0);
    const auto nodeName = nodeWrapper.name();

    switch(nodeWrapper.attributesType())
    {
    case hipdnn_flatbuffers_sdk::data_objects::NodeAttributes::ConvolutionFwdAttributes:
        HIPDNN_PLUGIN_LOG_INFO("Building convolution fwd plan for node: " << nodeName);
        buildPlanFwd(handle, opGraph, executionContext, _deterministic);
        break;
    case hipdnn_flatbuffers_sdk::data_objects::NodeAttributes::ConvolutionBwdAttributes:
        HIPDNN_PLUGIN_LOG_INFO("Building convolution bwd plan for node: " << nodeName);
        buildPlanBwd(handle, opGraph, executionContext, _deterministic);
        break;
    case hipdnn_flatbuffers_sdk::data_objects::NodeAttributes::ConvolutionWrwAttributes:
        HIPDNN_PLUGIN_LOG_INFO("Building convolution wrw plan for node: " << nodeName);
        buildPlanWrw(handle, opGraph, executionContext, _deterministic);
        break;
    default:
        throw hipdnn_plugin_sdk::HipdnnPluginException(
            HIPDNN_PLUGIN_STATUS_BAD_PARAM,
            "Unsupported node type for convolution plan builder: "
                + std::string(
                    hipdnn_flatbuffers_sdk::data_objects::toString(nodeWrapper.attributesType())));
    }
}

std::vector<hipdnn_flatbuffers_sdk::data_objects::KnobT> MiopenConvPlanBuilder::getCustomKnobs(
    const HipdnnMiopenHandle& handle,
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph& opGraph) const
{
    std::vector<hipdnn_flatbuffers_sdk::data_objects::KnobT> knobs;

    if(!isApplicable(handle, opGraph))
    {
        return knobs;
    }

    // Workspace size limit knob
    const auto range = getWorkspaceSizeRange(handle, opGraph);

    // Validate that size_t values can fit into int64_t
    if(range.min > std::numeric_limits<int64_t>::max())
    {
        throw hipdnn_plugin_sdk::HipdnnPluginException(
            HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
            "Workspace size range minimum (" + std::to_string(range.min)
                + ") exceeds maximum representable int64_t value");
    }
    if(range.max > std::numeric_limits<int64_t>::max())
    {
        throw hipdnn_plugin_sdk::HipdnnPluginException(
            HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR,
            "Workspace size range maximum (" + std::to_string(range.max)
                + ") exceeds maximum representable int64_t value");
    }

    const auto minWorkspace = static_cast<int64_t>(range.min);
    const auto maxWorkspace = static_cast<int64_t>(range.max);

    hipdnn_flatbuffers_sdk::data_objects::KnobT workspaceKnob;
    workspaceKnob.knob_id = hipdnn_plugin_sdk::WORKSPACE_SIZE_LIMIT_KNOB_NAME;
    workspaceKnob.description = "Workspace size limit in bytes";

    hipdnn_flatbuffers_sdk::data_objects::IntValueT workspaceDefaultValue;
    workspaceDefaultValue.value = maxWorkspace;
    workspaceKnob.default_value.Set(workspaceDefaultValue);

    hipdnn_flatbuffers_sdk::data_objects::IntConstraintT workspaceConstraint;
    workspaceConstraint.min_value = minWorkspace;
    workspaceConstraint.max_value = maxWorkspace;
    workspaceConstraint.step = 1;
    workspaceKnob.constraint.Set(workspaceConstraint);

    knobs.push_back(std::move(workspaceKnob));

    return knobs;
}

} // namespace miopen_plugin
