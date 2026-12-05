// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <memory>

#include <gtest/gtest.h>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/GraphWrapper.hpp>
#include <hipdnn_test_sdk/utilities/FlatbufferGraphTestUtils.hpp>
#include <hipdnn_test_sdk/utilities/MockEngineConfig.hpp>
#include <hipdnn_test_sdk/utilities/TestUtilities.hpp>

#include "HipdnnMiopenContext.hpp"
#include "HipdnnMiopenHandle.hpp"
#include "HipdnnMiopenSettings.hpp"
#include "engines/plans/MiopenRMSNormFwdPlanBuilder.hpp"

using namespace miopen_plugin;

using hipdnn_flatbuffers_sdk::data_objects::DataType;
using hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper;
using hipdnn_test_sdk::utilities::createRMSNormFwdGraph;
using hipdnn_test_sdk::utilities::MockEngineConfig;
using hipdnn_test_sdk::utilities::RMSNormFwdGraphSpec;
using hipdnn_test_sdk::utilities::RMSNormTensorSpec;

namespace
{

// A spec the checks decline: RMSNorm with bias.
RMSNormFwdGraphSpec unsupportedSpec()
{
    RMSNormFwdGraphSpec spec;
    spec.bias = RMSNormTensorSpec{5, DataType::FLOAT, {1, 3, 4, 4}};
    return spec;
}

} // namespace

class TestGpuMiopenRMSNormFwdPlanBuilder : public ::testing::Test
{
protected:
    void SetUp() override
    {
        SKIP_IF_NO_DEVICES();
        _handle = std::make_unique<HipdnnMiopenHandle>();
    }

    bool isApplicable(const RMSNormFwdGraphSpec& spec) const
    {
        const auto fbb = createRMSNormFwdGraph(spec);
        const GraphWrapper graph(fbb.GetBufferPointer(), fbb.GetSize());
        return _planBuilder.isApplicable(*_handle, graph);
    }

    MiopenRMSNormFwdPlanBuilder _planBuilder;
    MockEngineConfig _engineConfig;
    std::unique_ptr<HipdnnMiopenHandle> _handle;
};

TEST_F(TestGpuMiopenRMSNormFwdPlanBuilder, IsApplicableDefersToTheChecks)
{
    EXPECT_TRUE(isApplicable(RMSNormFwdGraphSpec{}));
    EXPECT_FALSE(isApplicable(unsupportedSpec()));
}

TEST_F(TestGpuMiopenRMSNormFwdPlanBuilder, IsApplicableReturnsFalseForOverrideShapeEnabledGraph)
{
    RMSNormFwdGraphSpec spec;
    spec.overrideShape = true;
    EXPECT_FALSE(isApplicable(spec));
}

TEST_F(TestGpuMiopenRMSNormFwdPlanBuilder, GetMaxWorkspaceSizeReturnsZero)
{
    const auto fbb = createRMSNormFwdGraph(RMSNormFwdGraphSpec{});
    const GraphWrapper graph(fbb.GetBufferPointer(), fbb.GetSize());
    const HipdnnMiopenSettings settings;

    EXPECT_EQ(_planBuilder.getMaxWorkspaceSize(*_handle, graph, settings), 0u);
}

TEST_F(TestGpuMiopenRMSNormFwdPlanBuilder, BuildPlanSetsValidPlanWithZeroWorkspace)
{
    const auto fbb = createRMSNormFwdGraph(RMSNormFwdGraphSpec{});
    const GraphWrapper graph(fbb.GetBufferPointer(), fbb.GetSize());

    HipdnnMiopenContext context;
    ASSERT_NO_THROW(_planBuilder.buildPlan(*_handle, graph, _engineConfig, context));
    ASSERT_TRUE(context.hasValidPlan());
    EXPECT_EQ(context.plan().getWorkspaceSize(*_handle), 0u);
}

TEST_F(TestGpuMiopenRMSNormFwdPlanBuilder, InitializeExecutionSettingsLeavesSettingsUntouched)
{
    const auto fbb = createRMSNormFwdGraph(RMSNormFwdGraphSpec{});
    const GraphWrapper graph(fbb.GetBufferPointer(), fbb.GetSize());

    HipdnnMiopenSettings settings;
    EXPECT_NO_THROW(
        _planBuilder.initializeExecutionSettings(*_handle, graph, _engineConfig, settings));
    EXPECT_FALSE(settings.workspaceSizeLimit().has_value());
    EXPECT_FALSE(settings.defaultWorkspaceSize().has_value());
    EXPECT_FALSE(settings.benchmarkingEnabled());
}

TEST_F(TestGpuMiopenRMSNormFwdPlanBuilder, GetCustomKnobsReturnsEmpty)
{
    const auto fbb = createRMSNormFwdGraph(RMSNormFwdGraphSpec{});
    const GraphWrapper graph(fbb.GetBufferPointer(), fbb.GetSize());

    EXPECT_TRUE(_planBuilder.getCustomKnobs(*_handle, graph).empty());
}
