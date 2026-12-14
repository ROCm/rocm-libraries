// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <algorithm>
#include <memory>

#include <gtest/gtest.h>

#include <hipdnn_data_sdk/utilities/EngineNames.hpp>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/GraphWrapper.hpp>
#include <hipdnn_plugin_sdk/PluginException.hpp>
#include <hipdnn_test_sdk/utilities/MockEngineConfig.hpp>
#include <hipdnn_test_sdk/utilities/TestUtilities.hpp>

#include "HipdnnMiopenContext.hpp"
#include "HipdnnMiopenHandle.hpp"
#include "HipdnnMiopenSettings.hpp"
#include "MiopenContainer.hpp"
#include "common/ConvFwdBiasResAddActivTestUtils.hpp"
#include "engines/plans/MiopenConvFwdBiasActivPlanBuilder.hpp"
#include "engines/plans/MiopenConvFwdBiasResAddActivPlanBuilder.hpp"

using namespace miopen_plugin;
using namespace test_common;

using hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper;
using hipdnn_test_sdk::utilities::MockEngineConfig;

namespace
{

ConvFwdBiasResAddActivGraphSpec invalidSpec()
{
    ConvFwdBiasResAddActivGraphSpec spec;
    spec.prePadding = {1, 0, 0};
    spec.postPadding = {0, 0, 0};
    return spec;
}

} // namespace

TEST(TestMiopenConvFwdBiasResAddActivPlanBuilder, IsGraphApplicableAcceptsValidAndDeclinesInvalid)
{
    {
        const ConvFwdBiasResAddActivGraphSpec spec;
        const auto fbb = createConvFwdBiasResAddActivGraph(spec);
        const GraphWrapper graph(fbb.GetBufferPointer(), fbb.GetSize());
        EXPECT_TRUE(MiopenConvFwdBiasResAddActivPlanBuilder::isGraphApplicable(graph));
    }

    {
        const auto fbb = createConvFwdBiasResAddActivGraph(invalidSpec());
        const GraphWrapper graph(fbb.GetBufferPointer(), fbb.GetSize());
        EXPECT_FALSE(MiopenConvFwdBiasResAddActivPlanBuilder::isGraphApplicable(graph));
    }

    {
        ConvFwdBiasResAddActivGraphSpec spec;
        spec.initScaledResidualDefaults();
        const auto fbb = createConvFwdBiasResAddActivGraph(spec);
        const GraphWrapper graph(fbb.GetBufferPointer(), fbb.GetSize());
        EXPECT_TRUE(MiopenConvFwdBiasResAddActivPlanBuilder::isGraphApplicable(graph));
    }
}

TEST(TestMiopenConvFwdBiasResAddActivPlanBuilder, IsGraphApplicableDeclinesOverrideShape)
{
    ConvFwdBiasResAddActivGraphSpec spec;
    spec.overrideShapeEnabled = true;
    const auto fbb = createConvFwdBiasResAddActivGraph(spec);
    const GraphWrapper graph(fbb.GetBufferPointer(), fbb.GetSize());
    EXPECT_FALSE(MiopenConvFwdBiasResAddActivPlanBuilder::isGraphApplicable(graph));
}

TEST(TestMiopenConvFwdBiasResAddActivPlanBuilder, NoCollisionWithConvFwdBiasActivPlanBuilder)
{
    const ConvFwdBiasResAddActivGraphSpec spec;
    const auto fbb = createConvFwdBiasResAddActivGraph(spec);
    const GraphWrapper graph(fbb.GetBufferPointer(), fbb.GetSize());

    EXPECT_TRUE(MiopenConvFwdBiasResAddActivPlanBuilder::isGraphApplicable(graph));
    EXPECT_FALSE(MiopenConvFwdBiasActivPlanBuilder::isGraphApplicable(graph));

    ConvFwdBiasResAddActivGraphSpec scaledSpec;
    scaledSpec.initScaledResidualDefaults();
    const auto scaledFbb = createConvFwdBiasResAddActivGraph(scaledSpec);
    const GraphWrapper scaledGraph(scaledFbb.GetBufferPointer(), scaledFbb.GetSize());
    EXPECT_TRUE(MiopenConvFwdBiasResAddActivPlanBuilder::isGraphApplicable(scaledGraph));
    EXPECT_FALSE(MiopenConvFwdBiasActivPlanBuilder::isGraphApplicable(scaledGraph));
}

TEST(TestMiopenConvFwdBiasResAddActivPlanBuilder, GetMaxWorkspaceSizeReturnsZeroOrThrowsBadParam)
{
    const MiopenConvFwdBiasResAddActivPlanBuilder builder;
    const HipdnnMiopenHandle dummyHandle;
    const HipdnnMiopenSettings settings;

    {
        const ConvFwdBiasResAddActivGraphSpec spec;
        const auto fbb = createConvFwdBiasResAddActivGraph(spec);
        const GraphWrapper graph(fbb.GetBufferPointer(), fbb.GetSize());
        EXPECT_EQ(builder.getMaxWorkspaceSize(dummyHandle, graph, settings), 0u);
    }

    {
        ConvFwdBiasResAddActivGraphSpec spec;
        spec.initScaledResidualDefaults();
        const auto fbb = createConvFwdBiasResAddActivGraph(spec);
        const GraphWrapper graph(fbb.GetBufferPointer(), fbb.GetSize());
        EXPECT_EQ(builder.getMaxWorkspaceSize(dummyHandle, graph, settings), 0u);
    }

    {
        const auto fbb = createConvFwdBiasResAddActivGraph(invalidSpec());
        const GraphWrapper graph(fbb.GetBufferPointer(), fbb.GetSize());
        try
        {
            static_cast<void>(builder.getMaxWorkspaceSize(dummyHandle, graph, settings));
            FAIL() << "Expected HipdnnPluginException";
        }
        catch(const hipdnn_plugin_sdk::HipdnnPluginException& e)
        {
            EXPECT_EQ(e.getStatus(), HIPDNN_PLUGIN_STATUS_BAD_PARAM);
        }
    }
}

TEST(TestMiopenConvFwdBiasResAddActivPlanBuilder, BuildPlanCreatesZeroWorkspacePlanOrThrows)
{
    const MiopenConvFwdBiasResAddActivPlanBuilder builder;
    const HipdnnMiopenHandle dummyHandle;
    const MockEngineConfig engineConfig;

    {
        const ConvFwdBiasResAddActivGraphSpec spec;
        const auto fbb = createConvFwdBiasResAddActivGraph(spec);
        const GraphWrapper graph(fbb.GetBufferPointer(), fbb.GetSize());

        HipdnnMiopenContext context;
        ASSERT_NO_THROW(builder.buildPlan(dummyHandle, graph, engineConfig, context));
        ASSERT_TRUE(context.hasValidPlan());
        EXPECT_EQ(context.plan().getWorkspaceSize(dummyHandle), 0u);
    }

    {
        ConvFwdBiasResAddActivGraphSpec spec;
        spec.initScaledResidualDefaults();
        const auto fbb = createConvFwdBiasResAddActivGraph(spec);
        const GraphWrapper graph(fbb.GetBufferPointer(), fbb.GetSize());

        HipdnnMiopenContext context;
        ASSERT_NO_THROW(builder.buildPlan(dummyHandle, graph, engineConfig, context));
        ASSERT_TRUE(context.hasValidPlan());
        EXPECT_EQ(context.plan().getWorkspaceSize(dummyHandle), 0u);
    }

    {
        const auto fbb = createConvFwdBiasResAddActivGraph(invalidSpec());
        const GraphWrapper graph(fbb.GetBufferPointer(), fbb.GetSize());

        HipdnnMiopenContext context;
        try
        {
            builder.buildPlan(dummyHandle, graph, engineConfig, context);
            FAIL() << "Expected HipdnnPluginException";
        }
        catch(const hipdnn_plugin_sdk::HipdnnPluginException& e)
        {
            EXPECT_EQ(e.getStatus(), HIPDNN_PLUGIN_STATUS_BAD_PARAM);
        }
        EXPECT_FALSE(context.hasValidPlan());
    }
}

TEST(TestMiopenConvFwdBiasResAddActivPlanBuilder, CustomKnobsEmptyAndInitSettingsNoOp)
{
    const MiopenConvFwdBiasResAddActivPlanBuilder builder;
    const HipdnnMiopenHandle dummyHandle;
    const MockEngineConfig engineConfig;
    const ConvFwdBiasResAddActivGraphSpec spec;
    const auto fbb = createConvFwdBiasResAddActivGraph(spec);
    const GraphWrapper graph(fbb.GetBufferPointer(), fbb.GetSize());

    EXPECT_TRUE(builder.getCustomKnobs(dummyHandle, graph).empty());

    HipdnnMiopenSettings settings;
    EXPECT_NO_THROW(
        builder.initializeExecutionSettings(dummyHandle, graph, engineConfig, settings));
    EXPECT_FALSE(settings.benchmarkingEnabled());
}

class TestGpuMiopenConvFwdBiasResAddActivPlanBuilder : public ::testing::Test
{
protected:
    void SetUp() override
    {
        SKIP_IF_NO_DEVICES();
        _handle = std::make_unique<HipdnnMiopenHandle>();
    }

    std::unique_ptr<HipdnnMiopenHandle> _handle;
};

TEST_F(TestGpuMiopenConvFwdBiasResAddActivPlanBuilder, DeterministicEngineDeclinesFourNodeGraph)
{
    const ConvFwdBiasResAddActivGraphSpec spec;
    const auto fbb = createConvFwdBiasResAddActivGraph(spec);
    const GraphWrapper graph(fbb.GetBufferPointer(), fbb.GetSize());

    MiopenContainer container;
    auto& engineManager = container.getEngineManager();
    const auto applicableIds = engineManager.getApplicableEngineIds(*_handle, graph);

    const bool hasDeterministic
        = std::find(applicableIds.begin(),
                    applicableIds.end(),
                    hipdnn_data_sdk::utilities::MIOPEN_ENGINE_DETERMINISTIC_ID)
          != applicableIds.end();
    EXPECT_FALSE(hasDeterministic);
}

TEST_F(TestGpuMiopenConvFwdBiasResAddActivPlanBuilder, DeterministicEngineDeclinesFiveNodeGraph)
{
    ConvFwdBiasResAddActivGraphSpec spec;
    spec.initScaledResidualDefaults();
    const auto fbb = createConvFwdBiasResAddActivGraph(spec);
    const GraphWrapper graph(fbb.GetBufferPointer(), fbb.GetSize());

    MiopenContainer container;
    auto& engineManager = container.getEngineManager();
    const auto applicableIds = engineManager.getApplicableEngineIds(*_handle, graph);

    const bool hasDeterministic
        = std::find(applicableIds.begin(),
                    applicableIds.end(),
                    hipdnn_data_sdk::utilities::MIOPEN_ENGINE_DETERMINISTIC_ID)
          != applicableIds.end();
    EXPECT_FALSE(hasDeterministic);
}
