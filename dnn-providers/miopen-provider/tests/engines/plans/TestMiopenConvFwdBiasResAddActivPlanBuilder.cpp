// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <algorithm>
#include <memory>

#include <gtest/gtest.h>

#include <hipdnn_data_sdk/utilities/EngineNames.hpp>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/GraphWrapper.hpp>
#include <hipdnn_plugin_sdk/ArchMatch.hpp>
#include <hipdnn_plugin_sdk/DeviceQuery.hpp>
#include <hipdnn_plugin_sdk/PluginException.hpp>
#include <hipdnn_test_sdk/utilities/MockEngineConfig.hpp>
#include <hipdnn_test_sdk/utilities/TestUtilities.hpp>

#include "HipdnnMiopenContext.hpp"
#include "HipdnnMiopenHandle.hpp"
#include "HipdnnMiopenSettings.hpp"
#include "MiopenContainer.hpp"
#include "common/ConvFwdBiasResAddActivTestUtils.hpp"
#include "engines/plans/MiopenConvFwdBiasActivPlanBuilder.hpp"
#include "engines/plans/MiopenConvFwdBiasResAddActivChecks.hpp"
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

TEST_F(TestGpuMiopenConvFwdBiasResAddActivPlanBuilder,
       GetMaxWorkspaceSizeReturnsZeroOrThrowsBadParam)
{
    const MiopenConvFwdBiasResAddActivPlanBuilder builder;
    const HipdnnMiopenSettings settings;

    {
        const ConvFwdBiasResAddActivGraphSpec spec;
        const auto fbb = createConvFwdBiasResAddActivGraph(spec);
        const GraphWrapper graph(fbb.GetBufferPointer(), fbb.GetSize());
        EXPECT_EQ(builder.getMaxWorkspaceSize(*_handle, graph, settings), 0u);
    }

    {
        ConvFwdBiasResAddActivGraphSpec spec;
        spec.initScaledResidualDefaults();
        const auto fbb = createConvFwdBiasResAddActivGraph(spec);
        const GraphWrapper graph(fbb.GetBufferPointer(), fbb.GetSize());
        EXPECT_EQ(builder.getMaxWorkspaceSize(*_handle, graph, settings), 0u);
    }

    {
        const auto fbb = createConvFwdBiasResAddActivGraph(invalidSpec());
        const GraphWrapper graph(fbb.GetBufferPointer(), fbb.GetSize());
        try
        {
            static_cast<void>(builder.getMaxWorkspaceSize(*_handle, graph, settings));
            FAIL() << "Expected HipdnnPluginException";
        }
        catch(const hipdnn_plugin_sdk::HipdnnPluginException& e)
        {
            EXPECT_EQ(e.getStatus(), HIPDNN_PLUGIN_STATUS_BAD_PARAM);
        }
    }
}

TEST_F(TestGpuMiopenConvFwdBiasResAddActivPlanBuilder, BuildPlanCreatesZeroWorkspacePlanOrThrows)
{
    const MiopenConvFwdBiasResAddActivPlanBuilder builder;
    const MockEngineConfig engineConfig;

    {
        const ConvFwdBiasResAddActivGraphSpec spec;
        const auto fbb = createConvFwdBiasResAddActivGraph(spec);
        const GraphWrapper graph(fbb.GetBufferPointer(), fbb.GetSize());

        HipdnnMiopenContext context;
        ASSERT_NO_THROW(builder.buildPlan(*_handle, graph, engineConfig, context));
        ASSERT_TRUE(context.hasValidPlan());
        EXPECT_EQ(context.plan().getWorkspaceSize(*_handle), 0u);
    }

    {
        ConvFwdBiasResAddActivGraphSpec spec;
        spec.initScaledResidualDefaults();
        const auto fbb = createConvFwdBiasResAddActivGraph(spec);
        const GraphWrapper graph(fbb.GetBufferPointer(), fbb.GetSize());

        HipdnnMiopenContext context;
        ASSERT_NO_THROW(builder.buildPlan(*_handle, graph, engineConfig, context));
        ASSERT_TRUE(context.hasValidPlan());
        EXPECT_EQ(context.plan().getWorkspaceSize(*_handle), 0u);
    }

    {
        const auto fbb = createConvFwdBiasResAddActivGraph(invalidSpec());
        const GraphWrapper graph(fbb.GetBufferPointer(), fbb.GetSize());

        HipdnnMiopenContext context;
        try
        {
            builder.buildPlan(*_handle, graph, engineConfig, context);
            FAIL() << "Expected HipdnnPluginException";
        }
        catch(const hipdnn_plugin_sdk::HipdnnPluginException& e)
        {
            EXPECT_EQ(e.getStatus(), HIPDNN_PLUGIN_STATUS_BAD_PARAM);
        }
        EXPECT_FALSE(context.hasValidPlan());
    }
}

TEST_F(TestGpuMiopenConvFwdBiasResAddActivPlanBuilder, CustomKnobsEmptyAndInitSettingsNoOp)
{
    const MiopenConvFwdBiasResAddActivPlanBuilder builder;
    const MockEngineConfig engineConfig;
    const ConvFwdBiasResAddActivGraphSpec spec;
    const auto fbb = createConvFwdBiasResAddActivGraph(spec);
    const GraphWrapper graph(fbb.GetBufferPointer(), fbb.GetSize());

    EXPECT_TRUE(builder.getCustomKnobs(*_handle, graph).empty());

    HipdnnMiopenSettings settings;
    EXPECT_NO_THROW(builder.initializeExecutionSettings(*_handle, graph, engineConfig, settings));
    EXPECT_FALSE(settings.benchmarkingEnabled());
}

TEST_F(TestGpuMiopenConvFwdBiasResAddActivPlanBuilder,
       DeterministicEngineDeclinesFourAndFiveNodeGraphs)
{
    MiopenContainer container;
    auto& engineManager = container.getEngineManager();

    for(const bool fiveNode : {false, true})
    {
        SCOPED_TRACE(fiveNode ? "fiveNode=true" : "fiveNode=false");
        ConvFwdBiasResAddActivGraphSpec spec;
        if(fiveNode)
        {
            spec.initScaledResidualDefaults();
        }
        const auto fbb = createConvFwdBiasResAddActivGraph(spec);
        const GraphWrapper graph(fbb.GetBufferPointer(), fbb.GetSize());

        const auto applicableIds = engineManager.getApplicableEngineIds(*_handle, graph);
        const bool hasDeterministic
            = std::find(applicableIds.begin(),
                        applicableIds.end(),
                        hipdnn_data_sdk::utilities::MIOPEN_ENGINE_DETERMINISTIC_ID)
              != applicableIds.end();
        EXPECT_FALSE(hasDeterministic);
    }
}

TEST_F(TestGpuMiopenConvFwdBiasResAddActivPlanBuilder,
       IsApplicableMatchesDeviceSupportFor2dAnd3dFourAndFiveNode)
{
    using hipdnn_flatbuffers_sdk::data_objects::DataType;
    using miopen_plugin::conv_fwd_bias_res_add_activ_applicability::isArchAndDataTypeSupported;
    using miopen_plugin::conv_fwd_bias_res_add_activ_applicability::isGroupCountSupportedOnArch;

    const MiopenConvFwdBiasResAddActivPlanBuilder builder;
    const std::string arch = hipdnn_plugin_sdk::getDeviceArch(_handle->getStream());
    const bool isGfx90a
        = hipdnn_plugin_sdk::archMatches(arch, "gfx90a", hipdnn_plugin_sdk::ArchMatchMode::PREFIX);
    const bool expectApplicable = !isGfx90a && isArchAndDataTypeSupported(arch, DataType::HALF);

    const auto makeSpec = [](bool is2d, bool fiveNode) {
        ConvFwdBiasResAddActivGraphSpec spec;
        spec.setIoDataType(DataType::HALF);
        if(fiveNode)
        {
            spec.initScaledResidualDefaults();
        }
        if(is2d)
        {
            spec.x.dims = {1, 4, 2, 2};
            spec.w.dims = {4, 4, 1, 1};
            spec.prePadding = {0, 0};
            spec.postPadding = {0, 0};
            spec.stride = {1, 1};
            spec.dilation = {1, 1};
            spec.convY.dims = {1, 4, 2, 2};
            spec.z.dims = {1, 4, 2, 2};
            spec.scaledZ.dims = {1, 4, 2, 2};
            spec.bias.dims = {1, 4, 1, 1};
            spec.t1.dims = {1, 4, 2, 2};
            spec.t2.dims = {1, 4, 2, 2};
            spec.y.dims = {1, 4, 2, 2};
        }
        return spec;
    };

    for(const bool is2d : {true, false})
    {
        for(const bool fiveNode : {false, true})
        {
            const auto fbb = createConvFwdBiasResAddActivGraph(makeSpec(is2d, fiveNode));
            const GraphWrapper graph(fbb.GetBufferPointer(), fbb.GetSize());
            EXPECT_EQ(builder.isApplicable(*_handle, graph), expectApplicable)
                << "is2d=" << is2d << ", fiveNode=" << fiveNode << ", arch=" << arch;
        }
    }

    for(const int groupCount : {65535, 65536})
    {
        ConvFwdBiasResAddActivGraphSpec spec;
        spec.setIoDataType(DataType::HALF);
        spec.x.dims = {1, groupCount, 1, 1};
        spec.w.dims = {groupCount, 1, 1, 1};
        spec.prePadding = {0, 0};
        spec.postPadding = {0, 0};
        spec.stride = {1, 1};
        spec.dilation = {1, 1};
        spec.convY.dims = {1, groupCount, 1, 1};
        spec.z.dims = {1, groupCount, 1, 1};
        spec.scaledZ.dims = {1, groupCount, 1, 1};
        spec.bias.dims = {1, groupCount, 1, 1};
        spec.t1.dims = {1, groupCount, 1, 1};
        spec.t2.dims = {1, groupCount, 1, 1};
        spec.y.dims = {1, groupCount, 1, 1};

        const auto fbb = createConvFwdBiasResAddActivGraph(spec);
        const GraphWrapper graph(fbb.GetBufferPointer(), fbb.GetSize());
        EXPECT_EQ(builder.isApplicable(*_handle, graph),
                  expectApplicable && isGroupCountSupportedOnArch(arch, groupCount))
            << "groupCount=" << groupCount << ", arch=" << arch;
    }
}
