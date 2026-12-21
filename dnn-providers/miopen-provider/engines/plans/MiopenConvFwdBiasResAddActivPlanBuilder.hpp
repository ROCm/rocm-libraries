// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include <vector>

#include <hipdnn_flatbuffers_sdk/data_objects/knob_value_generated.h>
#include <hipdnn_plugin_sdk/interfaces/IPlanBuilder.hpp>

#include "HipdnnMiopenContext.hpp"
#include "HipdnnMiopenHandle.hpp"
#include "HipdnnMiopenSettings.hpp"

namespace miopen_plugin
{

// PlanBuilder for 4-node ConvFwd + Add(z) + Add(bias) + ReLU and 5-node
// ConvFwd + Mul(z, constant alpha2) + Add + Add(bias) + ReLU (either ADD order),
// routed to miopenConvolutionBiasActivationForward.
class MiopenConvFwdBiasResAddActivPlanBuilder
    : public hipdnn_plugin_sdk::
          IPlanBuilder<HipdnnMiopenHandle, HipdnnMiopenSettings, HipdnnMiopenContext>
{
public:
    MiopenConvFwdBiasResAddActivPlanBuilder() = default;
    ~MiopenConvFwdBiasResAddActivPlanBuilder() override = default;

    MiopenConvFwdBiasResAddActivPlanBuilder(const MiopenConvFwdBiasResAddActivPlanBuilder&)
        = delete;
    MiopenConvFwdBiasResAddActivPlanBuilder&
        operator=(const MiopenConvFwdBiasResAddActivPlanBuilder&)
        = delete;

    static bool
        isGraphApplicable(const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph& opGraph);

    bool isApplicable(
        const HipdnnMiopenHandle& handle,
        const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph& opGraph) const override;

    size_t getMaxWorkspaceSize(const HipdnnMiopenHandle& handle,
                               const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph& opGraph,
                               const HipdnnMiopenSettings& executionSettings) const override;

    void initializeExecutionSettings(
        const HipdnnMiopenHandle& handle,
        const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph& opGraph,
        const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IEngineConfig& engineConfig,
        HipdnnMiopenSettings& executionSettings) const override;

    void buildPlan(const HipdnnMiopenHandle& handle,
                   const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph& opGraph,
                   const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IEngineConfig& engineConfig,
                   HipdnnMiopenContext& executionContext) const override;

    std::vector<hipdnn_flatbuffers_sdk::data_objects::KnobT> getCustomKnobs(
        const HipdnnMiopenHandle& handle,
        const hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph& opGraph) const override;
};

} // namespace miopen_plugin
