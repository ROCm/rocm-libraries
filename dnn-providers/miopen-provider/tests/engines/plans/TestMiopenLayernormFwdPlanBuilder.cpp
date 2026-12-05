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
#include "engines/plans/MiopenLayernormFwdPlanBuilder.hpp"

using namespace miopen_plugin;

namespace
{

using hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper;
using hipdnn_test_sdk::utilities::createLayernormFwdGraph;
using hipdnn_test_sdk::utilities::LayernormFwdGraphSpec;
using hipdnn_test_sdk::utilities::MockEngineConfig;

// Owns the flatbuffer a GraphWrapper views, so the two cannot be separated.
class LayernormGraph
{
public:
    explicit LayernormGraph(const LayernormFwdGraphSpec& spec)
        : _builder(createLayernormFwdGraph(spec))
        , _graph(_builder.GetBufferPointer(), _builder.GetSize())
    {
    }

    const GraphWrapper& graph() const
    {
        return _graph;
    }

private:
    flatbuffers::FlatBufferBuilder _builder;
    GraphWrapper _graph;
};

LayernormFwdGraphSpec declinedSpec()
{
    LayernormFwdGraphSpec spec;
    spec.overrideShapeEnabled = true;
    return spec;
}

} // namespace

class TestGpuMiopenLayernormFwdPlanBuilder : public ::testing::Test
{
protected:
    void SetUp() override
    {
        SKIP_IF_NO_DEVICES();
        _handle = std::make_unique<HipdnnMiopenHandle>();
    }

    MiopenLayernormFwdPlanBuilder _planBuilder;
    std::unique_ptr<HipdnnMiopenHandle> _handle;
    MockEngineConfig _mockEngineConfig;
};

// isApplicable() delegates to layernorm_fwd_applicability::isSupported(), whose rules
// TestMiopenLayernormFwdApplicabilityChecks pins one by one, so one accepted and one declined
// graph suffice.
TEST_F(TestGpuMiopenLayernormFwdPlanBuilder, IsApplicableDelegatesToGate)
{
    const LayernormGraph accepted{LayernormFwdGraphSpec{}};
    const LayernormGraph declined{declinedSpec()};

    EXPECT_TRUE(_planBuilder.isApplicable(*_handle, accepted.graph()));
    EXPECT_FALSE(_planBuilder.isApplicable(*_handle, declined.graph()));
}

TEST_F(TestGpuMiopenLayernormFwdPlanBuilder, GetCustomKnobsReturnsEmpty)
{
    const LayernormGraph graph{LayernormFwdGraphSpec{}};

    EXPECT_TRUE(_planBuilder.getCustomKnobs(*_handle, graph.graph()).empty());
}

TEST_F(TestGpuMiopenLayernormFwdPlanBuilder, InitializeExecutionSettingsLeavesSettingsUnchanged)
{
    const LayernormGraph graph{LayernormFwdGraphSpec{}};
    HipdnnMiopenSettings settings;

    _planBuilder.initializeExecutionSettings(*_handle, graph.graph(), _mockEngineConfig, settings);

    EXPECT_FALSE(settings.benchmarkingEnabled());
    EXPECT_FALSE(settings.workspaceSizeLimit().has_value());
    EXPECT_FALSE(settings.defaultWorkspaceSize().has_value());
}

TEST_F(TestGpuMiopenLayernormFwdPlanBuilder, NeedsNoWorkspace)
{
    const LayernormGraph graph{LayernormFwdGraphSpec{}};
    const HipdnnMiopenSettings settings;
    HipdnnMiopenContext context;

    EXPECT_EQ(_planBuilder.getMaxWorkspaceSize(*_handle, graph.graph(), settings), 0u);

    _planBuilder.buildPlan(*_handle, graph.graph(), _mockEngineConfig, context);
    ASSERT_TRUE(context.hasValidPlan());
    EXPECT_EQ(context.plan().getWorkspaceSize(*_handle), 0u);
}
