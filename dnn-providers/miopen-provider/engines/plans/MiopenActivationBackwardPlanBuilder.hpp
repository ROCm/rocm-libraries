// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include <hipdnn_plugin_sdk/interfaces/IPlanBuilder.hpp>

#include "HipdnnMiopenContext.hpp"
#include "HipdnnMiopenHandle.hpp"
#include "HipdnnMiopenSettings.hpp"

namespace miopen_plugin
{

class MiopenActivationBackwardPlanBuilder
    : public hipdnn_plugin_sdk::
          IPlanBuilder<HipdnnMiopenHandle, HipdnnMiopenSettings, HipdnnMiopenContext>
{
    using IGraph = hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph;
    using IEngineConfig = hipdnn_flatbuffers_sdk::flatbuffer_utilities::IEngineConfig;

public:
    bool isApplicable(const HipdnnMiopenHandle& handle, const IGraph& opGraph) const override;
    size_t getMaxWorkspaceSize(const HipdnnMiopenHandle& handle,
                               const IGraph& opGraph,
                               const HipdnnMiopenSettings& settings) const override;
    void initializeExecutionSettings(const HipdnnMiopenHandle& handle,
                                     const IGraph& opGraph,
                                     const IEngineConfig& engineConfig,
                                     HipdnnMiopenSettings& settings) const override;
    void buildPlan(const HipdnnMiopenHandle& handle,
                   const IGraph& opGraph,
                   const IEngineConfig& engineConfig,
                   HipdnnMiopenContext& context) const override;
    std::vector<hipdnn_flatbuffers_sdk::data_objects::KnobT>
        getCustomKnobs(const HipdnnMiopenHandle& handle, const IGraph& opGraph) const override;
};

} // namespace miopen_plugin
