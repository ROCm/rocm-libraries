// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/GraphWrapper.hpp>
#include <hipdnn_test_sdk/utilities/FlatbufferGraphTestUtils.hpp>
#include <hipdnn_test_sdk/utilities/MockEngineConfig.hpp>
#include <hipdnn_test_sdk/utilities/TestUtilities.hpp>

#include "HipdnnMiopenContext.hpp"
#include "HipdnnMiopenHandle.hpp"
#include "HipdnnMiopenSettings.hpp"
#include "engines/plans/MiopenActivationBackwardPlanBuilder.hpp"

namespace
{
using hipdnn_flatbuffers_sdk::data_objects::DataType;
using hipdnn_flatbuffers_sdk::data_objects::PointwiseMode;
using hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper;
using hipdnn_test_sdk::utilities::createPointwiseGraph;
using hipdnn_test_sdk::utilities::MockEngineConfig;
using hipdnn_test_sdk::utilities::PointwiseGraphSpec;
using miopen_plugin::MiopenActivationBackwardPlanBuilder;

PointwiseGraphSpec graphSpec(PointwiseMode mode, DataType type)
{
    const std::vector<int64_t> dims{2, 3, 4, 5};
    const std::vector<int64_t> strides{60, 20, 5, 1};
    return PointwiseGraphSpec::binary(mode, dims, strides, dims, strides, dims, strides, type);
}

struct WorkspaceCase
{
    PointwiseMode mode;
    DataType type;
    size_t bytes;
    const char* name;
};

constexpr std::array WORKSPACE_CASES{
    WorkspaceCase{PointwiseMode::RELU_BWD, DataType::FLOAT, 0, "ReluFp32"},
    WorkspaceCase{PointwiseMode::RELU_BWD, DataType::HALF, 0, "ReluFp16"},
    WorkspaceCase{PointwiseMode::SIGMOID_BWD, DataType::FLOAT, 480, "SigmoidFp32"},
    WorkspaceCase{PointwiseMode::SIGMOID_BWD, DataType::HALF, 240, "SigmoidFp16"},
    WorkspaceCase{PointwiseMode::TANH_BWD, DataType::FLOAT, 480, "TanhFp32"},
    WorkspaceCase{PointwiseMode::TANH_BWD, DataType::HALF, 240, "TanhFp16"}};

class TestGpuMiopenActivationBackwardPlanBuilderModes
    : public ::testing::TestWithParam<WorkspaceCase>
{
};

TEST_P(TestGpuMiopenActivationBackwardPlanBuilderModes, WorkspaceByMode)
{
    SKIP_IF_NO_DEVICES();
    const HipdnnMiopenHandle handle;
    const auto& testCase = GetParam();
    const auto fbb = createPointwiseGraph(graphSpec(testCase.mode, testCase.type));
    const GraphWrapper graph(fbb.GetBufferPointer(), fbb.GetSize());
    const MiopenActivationBackwardPlanBuilder builder;
    const MockEngineConfig config;
    HipdnnMiopenContext context;

    ASSERT_TRUE(builder.isApplicable(handle, graph));
    EXPECT_EQ(builder.getMaxWorkspaceSize(handle, graph, context.executionSettings()),
              testCase.bytes);
    ASSERT_NO_THROW(builder.buildPlan(handle, graph, config, context));
    ASSERT_TRUE(context.hasValidPlan());
    EXPECT_EQ(context.plan().getWorkspaceSize(handle), testCase.bytes);
}

TEST(TestGpuMiopenActivationBackwardPlanBuilder, DeclinesOverrideShape)
{
    SKIP_IF_NO_DEVICES();
    const HipdnnMiopenHandle handle;
    const MiopenActivationBackwardPlanBuilder builder;
    auto spec = graphSpec(PointwiseMode::RELU_BWD, DataType::FLOAT);
    const auto normal = createPointwiseGraph(spec);
    const GraphWrapper normalGraph(normal.GetBufferPointer(), normal.GetSize());
    ASSERT_TRUE(builder.isApplicable(handle, normalGraph));

    spec.overrideShapeEnabled = true;
    const auto overridden = createPointwiseGraph(spec);
    const GraphWrapper graph(overridden.GetBufferPointer(), overridden.GetSize());
    EXPECT_FALSE(builder.isApplicable(handle, graph));
}

TEST(TestGpuMiopenActivationBackwardPlanBuilder, GetCustomKnobsReturnsEmpty)
{
    SKIP_IF_NO_DEVICES();
    const HipdnnMiopenHandle handle;
    const MiopenActivationBackwardPlanBuilder builder;
    const auto fbb = createPointwiseGraph(graphSpec(PointwiseMode::RELU_BWD, DataType::FLOAT));
    const GraphWrapper graph(fbb.GetBufferPointer(), fbb.GetSize());

    EXPECT_TRUE(builder.getCustomKnobs(handle, graph).empty());
}

TEST(TestGpuMiopenActivationBackwardPlanBuilder, InitializeExecutionSettingsLeavesSettingsUnchanged)
{
    SKIP_IF_NO_DEVICES();
    const HipdnnMiopenHandle handle;
    const MiopenActivationBackwardPlanBuilder builder;
    const MockEngineConfig config;
    const auto fbb = createPointwiseGraph(graphSpec(PointwiseMode::RELU_BWD, DataType::FLOAT));
    const GraphWrapper graph(fbb.GetBufferPointer(), fbb.GetSize());
    HipdnnMiopenSettings settings;

    builder.initializeExecutionSettings(handle, graph, config, settings);

    EXPECT_FALSE(settings.benchmarkingEnabled());
    EXPECT_FALSE(settings.workspaceSizeLimit().has_value());
    EXPECT_FALSE(settings.defaultWorkspaceSize().has_value());
}

INSTANTIATE_TEST_SUITE_P(AllCases,
                         TestGpuMiopenActivationBackwardPlanBuilderModes,
                         ::testing::ValuesIn(WORKSPACE_CASES),
                         [](const ::testing::TestParamInfo<WorkspaceCase>& info) {
                             return std::string(info.param.name);
                         });
} // namespace
