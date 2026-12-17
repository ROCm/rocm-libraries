// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <memory>

#include "MiopenApi.hpp"
#include <gtest/gtest.h>
#include <hipdnn_data_sdk/utilities/Tensor.hpp>
#include <hipdnn_data_sdk/utilities/Workspace.hpp>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/GraphWrapper.hpp>
#include <hipdnn_test_sdk/utilities/FlatbufferGraphTestUtils.hpp>
#include <hipdnn_test_sdk/utilities/TestUtilities.hpp>
#include <hipdnn_test_sdk/utilities/detail/FlatbufferTensorAttributesUtils.hpp>

#include "HipdnnMiopenHandle.hpp"
#include "HipdnnMiopenSettings.hpp"
#include "common/ConvPlanFindModeCheck.hpp"
#include "engines/plans/MiopenConvBwdPlan.hpp"

using namespace miopen_plugin;

class TestGpuConvBwdPlan : public ::testing::Test
{
protected:
    void SetUp() override
    {
        SKIP_IF_NO_DEVICES();
        _handle = std::make_unique<HipdnnMiopenHandle>();
    }

    std::unique_ptr<HipdnnMiopenHandle> _handle;
};

TEST(TestConvBwdParams, InitializesAllTensorsFromValidGraph)
{
    // Create a valid convolution graph
    const auto builder = hipdnn_test_sdk::utilities::createValidConvBwdGraph();
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
        builder.GetBufferPointer(), builder.GetSize());

    // Get the convolution node and attributes
    const auto& node = graph.getNode(0);
    auto* attrs = node.attributes_as_ConvolutionBwdAttributes();
    ASSERT_NE(attrs, nullptr);

    // Construct params
    const ConvBwdParams params(*attrs, graph.getTensorMap());

    // All required tensors should be initialized
    EXPECT_NO_THROW(params.dx());
    EXPECT_NO_THROW(params.w());
    EXPECT_NO_THROW(params.dy());
    EXPECT_NO_THROW(params.conv());
}

TEST(TestConvBwdParams, PadsOneDimensionalGraphToTwoDimensions)
{
    // NCL tensors with one spatial dimension. MIOpen has no 1D convolution, so
    // the provider pads the tensors to 4D and the convolution to 2 spatial dims.
    const std::vector<int64_t> dxDims = {1, 4, 8};
    const std::vector<int64_t> dxStrides = {32, 8, 1};
    const std::vector<int64_t> wDims = {4, 4, 3};
    const std::vector<int64_t> wStrides = {12, 3, 1};
    const std::vector<int64_t> dyDims = {1, 4, 6};
    const std::vector<int64_t> dyStrides = {24, 6, 1};
    const std::vector<int64_t> convPrePadding = {0};
    const std::vector<int64_t> convPostPadding = {0};
    const std::vector<int64_t> convStrides = {1};
    const std::vector<int64_t> convDilation = {1};

    const auto builder = hipdnn_test_sdk::utilities::createValidConvBwdGraph(dxDims,
                                                                             dxStrides,
                                                                             wDims,
                                                                             wStrides,
                                                                             dyDims,
                                                                             dyStrides,
                                                                             convPrePadding,
                                                                             convPostPadding,
                                                                             convStrides,
                                                                             convDilation);
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
        builder.GetBufferPointer(), builder.GetSize());

    const auto& node = graph.getNode(0);
    auto* attrs = node.attributes_as_ConvolutionBwdAttributes();
    ASSERT_NE(attrs, nullptr);

    const ConvBwdParams params(*attrs, graph.getTensorMap());

    for(const auto* tensor : {&params.dx(), &params.w(), &params.dy()})
    {
        int dimCount = 0;
        EXPECT_EQ(miopenGetTensorDescriptorSize(tensor->tensorDescriptor(), &dimCount),
                  miopenStatusSuccess);
        EXPECT_EQ(dimCount, 4);
    }

    int convSpatialDimCount = 0;
    EXPECT_EQ(miopenGetConvolutionSpatialDim(params.conv().convDescriptor(), &convSpatialDimCount),
              miopenStatusSuccess);
    EXPECT_EQ(convSpatialDimCount, 2);
}

TEST(TestConvBwdParams, ThrowsOnAssymetricPadding)
{
    const std::vector<int64_t> dxDims = {1, 1, 1, 1};
    const std::vector<int64_t> dxStrides = {1, 1, 1, 1};
    const std::vector<int64_t> wDims = {1, 1, 1, 1};
    const std::vector<int64_t> wStrides = {1, 1, 1, 1};
    const std::vector<int64_t> dyDims = {1, 1, 1, 1};
    const std::vector<int64_t> dyStrides = {1, 1, 1, 1};
    const std::vector<int64_t> convPrePadding = {0, 0}; // Asymmetic padding
    const std::vector<int64_t> convPostPadding = {1, 1};
    const std::vector<int64_t> convStrides = {1, 1};
    const std::vector<int64_t> convDilation = {1, 1};
    const auto builder = hipdnn_test_sdk::utilities::createValidConvBwdGraph(dxDims,
                                                                             dxStrides,
                                                                             wDims,
                                                                             wStrides,
                                                                             dyDims,
                                                                             dyStrides,
                                                                             convPrePadding,
                                                                             convPostPadding,
                                                                             convStrides,
                                                                             convDilation);
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
        builder.GetBufferPointer(), builder.GetSize());

    // Get the convolution node and attributes
    const auto& node = graph.getNode(0);
    auto* attrs = node.attributes_as_ConvolutionBwdAttributes();
    ASSERT_NE(attrs, nullptr);

    // Construct params and expect exception
    EXPECT_THROW(ConvBwdParams(*attrs, graph.getTensorMap()),
                 hipdnn_plugin_sdk::HipdnnPluginException);
}

TEST(TestConvBwdParams, ThrowsOnInvalidPostPaddingVectorSize)
{
    const std::vector<int64_t> dxDims = {1, 1, 1, 1};
    const std::vector<int64_t> dxStrides = {1, 1, 1, 1};
    const std::vector<int64_t> wDims = {1, 1, 1, 1};
    const std::vector<int64_t> wStrides = {1, 1, 1, 1};
    const std::vector<int64_t> dyDims = {1, 1, 1, 1};
    const std::vector<int64_t> dyStrides = {1, 1, 1, 1};
    const std::vector<int64_t> convPrePadding = {0, 0};
    const std::vector<int64_t> convPostPadding = {0, 0, 0}; // Invalid post padding vector size
    const std::vector<int64_t> convStrides = {1, 1};
    const std::vector<int64_t> convDilation = {1, 1};
    const auto builder = hipdnn_test_sdk::utilities::createValidConvBwdGraph(dxDims,
                                                                             dxStrides,
                                                                             wDims,
                                                                             wStrides,
                                                                             dyDims,
                                                                             dyStrides,
                                                                             convPrePadding,
                                                                             convPostPadding,
                                                                             convStrides,
                                                                             convDilation);
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
        builder.GetBufferPointer(), builder.GetSize());

    // Get the convolution node and attributes
    const auto& node = graph.getNode(0);
    auto* attrs = node.attributes_as_ConvolutionBwdAttributes();
    ASSERT_NE(attrs, nullptr);

    // Construct params and expect exception
    EXPECT_THROW(ConvBwdParams(*attrs, graph.getTensorMap()),
                 hipdnn_plugin_sdk::HipdnnPluginException);
}

TEST(TestConvBwdParams, ThrowsOnInvalidPaddingVectorsSize)
{
    // Create a convolution graph with invalid conv dims
    const std::vector<int64_t> dxDims = {1, 1, 1, 1};
    const std::vector<int64_t> dxStrides = {1, 1, 1, 1};
    const std::vector<int64_t> wDims = {1, 1, 1, 1};
    const std::vector<int64_t> wStrides = {1, 1, 1, 1};
    const std::vector<int64_t> dyDims = {1, 1, 1, 1};
    const std::vector<int64_t> dyStrides = {1, 1, 1, 1};
    const std::vector<int64_t> convPrePadding = {0, 0, 0}; // Invalid pre padding vector size
    const std::vector<int64_t> convPostPadding = {0, 0, 0}; // Invalid post padding vector size
    const std::vector<int64_t> convStrides = {1, 1};
    const std::vector<int64_t> convDilation = {1, 1};
    const auto builder = hipdnn_test_sdk::utilities::createValidConvBwdGraph(dxDims,
                                                                             dxStrides,
                                                                             wDims,
                                                                             wStrides,
                                                                             dyDims,
                                                                             dyStrides,
                                                                             convPrePadding,
                                                                             convPostPadding,
                                                                             convStrides,
                                                                             convDilation);
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
        builder.GetBufferPointer(), builder.GetSize());

    // Get the convolution node and attributes
    const auto& node = graph.getNode(0);
    auto* attrs = node.attributes_as_ConvolutionBwdAttributes();
    ASSERT_NE(attrs, nullptr);

    // Construct params and expect exception
    EXPECT_THROW(ConvBwdParams(*attrs, graph.getTensorMap()),
                 hipdnn_plugin_sdk::HipdnnPluginException);
}

TEST(TestConvBwdParams, ThrowsOnInvalidStrideVectorSize)
{
    const std::vector<int64_t> dxDims = {1, 1, 1, 1};
    const std::vector<int64_t> dxStrides = {1, 1, 1, 1};
    const std::vector<int64_t> wDims = {1, 1, 1, 1};
    const std::vector<int64_t> wStrides = {1, 1, 1, 1};
    const std::vector<int64_t> dyDims = {1, 1, 1, 1};
    const std::vector<int64_t> dyStrides = {1, 1, 1, 1};
    const std::vector<int64_t> convPrePadding = {0, 0};
    const std::vector<int64_t> convPostPadding = {0, 0};
    const std::vector<int64_t> convStrides = {1}; // Invalid strides vector size
    const std::vector<int64_t> convDilation = {1, 1};
    const auto builder = hipdnn_test_sdk::utilities::createValidConvBwdGraph(dxDims,
                                                                             dxStrides,
                                                                             wDims,
                                                                             wStrides,
                                                                             dyDims,
                                                                             dyStrides,
                                                                             convPrePadding,
                                                                             convPostPadding,
                                                                             convStrides,
                                                                             convDilation);
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
        builder.GetBufferPointer(), builder.GetSize());

    // Get the convolution node and attributes
    const auto& node = graph.getNode(0);
    auto* attrs = node.attributes_as_ConvolutionBwdAttributes();
    ASSERT_NE(attrs, nullptr);

    // Construct params and expect exception
    EXPECT_THROW(ConvBwdParams(*attrs, graph.getTensorMap()),
                 hipdnn_plugin_sdk::HipdnnPluginException);
}

TEST(TestConvBwdParams, ThrowsOnInvalidDilationVectorSize)
{
    const std::vector<int64_t> dxDims = {1, 1, 1, 1};
    const std::vector<int64_t> dxStrides = {1, 1, 1, 1};
    const std::vector<int64_t> wDims = {1, 1, 1, 1};
    const std::vector<int64_t> wStrides = {1, 1, 1, 1};
    const std::vector<int64_t> dyDims = {1, 1, 1, 1};
    const std::vector<int64_t> dyStrides = {1, 1, 1, 1};
    const std::vector<int64_t> convPrePadding = {0, 0};
    const std::vector<int64_t> convPostPadding = {0, 0};
    const std::vector<int64_t> convStrides = {1, 1};
    const std::vector<int64_t> convDilation = {1}; // Invalid dilation vector size
    const auto builder = hipdnn_test_sdk::utilities::createValidConvBwdGraph(dxDims,
                                                                             dxStrides,
                                                                             wDims,
                                                                             wStrides,
                                                                             dyDims,
                                                                             dyStrides,
                                                                             convPrePadding,
                                                                             convPostPadding,
                                                                             convStrides,
                                                                             convDilation);
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
        builder.GetBufferPointer(), builder.GetSize());

    // Get the convolution node and attributes
    const auto& node = graph.getNode(0);
    auto* attrs = node.attributes_as_ConvolutionBwdAttributes();
    ASSERT_NE(attrs, nullptr);

    // Construct params and expect exception
    EXPECT_THROW(ConvBwdParams(*attrs, graph.getTensorMap()),
                 hipdnn_plugin_sdk::HipdnnPluginException);
}

TEST_F(TestGpuConvBwdPlan, CreatesPlanWithValidGraph)
{
    // Create a valid convolution graph
    const auto builder = hipdnn_test_sdk::utilities::createValidConvBwdGraph();
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
        builder.GetBufferPointer(), builder.GetSize());

    // Get the convolution node and attributes
    const auto& node = graph.getNode(0);
    auto* attrs = node.attributes_as_ConvolutionBwdAttributes();
    ASSERT_NE(attrs, nullptr);

    // Construct params
    ConvBwdParams params(*attrs, graph.getTensorMap());

    // Create plan
    const HipdnnMiopenSettings executionSettings;
    ConvBwdPlan(*_handle, std::move(params), executionSettings);
}

TEST_F(TestGpuConvBwdPlan, BenchmarkingSelectsNormalFindMode)
{
    const auto builder = hipdnn_test_sdk::utilities::createValidConvBwdGraph();
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
        builder.GetBufferPointer(), builder.GetSize());
    auto* attrs = graph.getNode(0).attributes_as_ConvolutionBwdAttributes();
    ASSERT_NE(attrs, nullptr);

    test_conv_common::expectBenchmarkingSelectsNormalFindMode<ConvBwdParams, ConvBwdPlan>(
        *_handle, graph, *attrs);
}

TEST_F(TestGpuConvBwdPlan, PlanUsesDefaultWorkspaceSizeWhenNoLimitSet)
{
    const auto builder = hipdnn_test_sdk::utilities::createValidConvBwdGraph();
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
        builder.GetBufferPointer(), builder.GetSize());

    const auto& node = graph.getNode(0);
    auto* attrs = node.attributes_as_ConvolutionBwdAttributes();
    ASSERT_NE(attrs, nullptr);

    ConvBwdParams params(*attrs, graph.getTensorMap());

    const size_t defaultSize = 4096;
    HipdnnMiopenSettings settings;
    settings.setDefaultWorkspaceSize(defaultSize);

    const ConvBwdPlan plan(*_handle, std::move(params), settings);
    EXPECT_EQ(plan.getWorkspaceSize(*_handle), defaultSize);
}

TEST_F(TestGpuConvBwdPlan, PlanUsesKnobLimitOverDefault)
{
    const auto builder = hipdnn_test_sdk::utilities::createValidConvBwdGraph();
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
        builder.GetBufferPointer(), builder.GetSize());

    const auto& node = graph.getNode(0);
    auto* attrs = node.attributes_as_ConvolutionBwdAttributes();
    ASSERT_NE(attrs, nullptr);

    ConvBwdParams params(*attrs, graph.getTensorMap());

    const size_t defaultSize = 4096;
    const size_t knobLimit = 2048;
    HipdnnMiopenSettings settings;
    settings.setDefaultWorkspaceSize(defaultSize);
    settings.setWorkspaceSizeLimit(knobLimit);

    const ConvBwdPlan plan(*_handle, std::move(params), settings);
    EXPECT_EQ(plan.getWorkspaceSize(*_handle), knobLimit);
}

TEST_F(TestGpuConvBwdPlan, WorkspaceSizeUnchangedAfterExecute)
{
    const auto builder = hipdnn_test_sdk::utilities::createValidConvBwdGraph();
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
        builder.GetBufferPointer(), builder.GetSize());

    auto* attrs = graph.getNode(0).attributes_as_ConvolutionBwdAttributes();
    ASSERT_NE(attrs, nullptr);

    ConvBwdParams params(*attrs, graph.getTensorMap());

    const size_t configuredSize = 1024 * 1024 + 13;
    HipdnnMiopenSettings settings;
    settings.setWorkspaceSizeLimit(configuredSize);

    const ConvBwdPlan plan(*_handle, std::move(params), settings);
    ASSERT_EQ(plan.getWorkspaceSize(*_handle), configuredSize);

    const hipdnn_data_sdk::utilities::Workspace workspace(configuredSize);
    std::vector<hipdnnPluginDeviceBuffer_t> deviceBuffers;
    std::vector<std::unique_ptr<hipdnn_data_sdk::utilities::ITensor>> tensors;
    for(const auto& [uid, tensorAttrPtr] : graph.getTensorMap())
    {
        if(!tensorAttrPtr->virtual_())
        {
            const auto dims = hipdnn_flatbuffers_sdk::utilities::convertFlatBufferVectorToStdVector(
                tensorAttrPtr->dims());
            const auto strides
                = hipdnn_flatbuffers_sdk::utilities::convertFlatBufferVectorToStdVector(
                    tensorAttrPtr->strides());
            auto tensor
                = hipdnn_test_sdk::detail::createTensor(tensorAttrPtr->data_type(), dims, strides);
            deviceBuffers.push_back({tensorAttrPtr->uid(), tensor->rawDeviceData()});
            tensors.push_back(std::move(tensor));
        }
    }

    ASSERT_NO_THROW(plan.execute(*_handle,
                                 deviceBuffers.data(),
                                 static_cast<uint32_t>(deviceBuffers.size()),
                                 workspace.get()));
    EXPECT_EQ(plan.getWorkspaceSize(*_handle), configuredSize);
}

TEST_F(TestGpuConvBwdPlan, ThrowsOnInvalidDims)
{
    // Create a convolution graph with invalid conv dims
    const std::vector<int64_t> dxDims = {1, 1, 1, 1};
    const std::vector<int64_t> dxStrides = {1, 1, 1, 1};
    const std::vector<int64_t> wDims = {1, 1, 1, 1};
    const std::vector<int64_t> wStrides = {1, 1, 1, 1};
    const std::vector<int64_t> dyDims = {1, 1, 4, 4}; // dy too big
    const std::vector<int64_t> dyStrides = {1, 1, 4, 16};
    const std::vector<int64_t> convPrePadding = {0, 0};
    const std::vector<int64_t> convPostPadding = {0, 0};
    const std::vector<int64_t> convStrides = {1, 1};
    const std::vector<int64_t> convDilation = {1, 1};
    const auto builder = hipdnn_test_sdk::utilities::createValidConvBwdGraph(dxDims,
                                                                             dxStrides,
                                                                             wDims,
                                                                             wStrides,
                                                                             dyDims,
                                                                             dyStrides,
                                                                             convPrePadding,
                                                                             convPostPadding,
                                                                             convStrides,
                                                                             convDilation);
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
        builder.GetBufferPointer(), builder.GetSize());

    // Get the convolution node and attributes
    const auto& node = graph.getNode(0);
    auto* attrs = node.attributes_as_ConvolutionBwdAttributes();
    ASSERT_NE(attrs, nullptr);

    // Construct params
    ConvBwdParams params(*attrs, graph.getTensorMap());

    // Create plan and expect exception
    const HipdnnMiopenSettings executionSettings;
    EXPECT_THROW(ConvBwdPlan(*_handle, std::move(params), executionSettings),
                 hipdnn_plugin_sdk::HipdnnPluginException);
}
