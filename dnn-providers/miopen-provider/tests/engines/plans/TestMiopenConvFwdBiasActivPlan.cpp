// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

#include "MiopenApi.hpp"
#include <gtest/gtest.h>
#include <hip/hip_runtime.h>
#include <hipdnn_data_sdk/types.hpp>
#include <hipdnn_data_sdk/utilities/ShapeUtilities.hpp>
#include <hipdnn_data_sdk/utilities/Workspace.hpp>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/GraphWrapper.hpp>
#include <hipdnn_test_sdk/utilities/CpuFpReferenceValidation.hpp>
#include <hipdnn_test_sdk/utilities/FlatbufferGraphTestUtils.hpp>
#include <hipdnn_test_sdk/utilities/TestTolerances.hpp>
#include <hipdnn_test_sdk/utilities/TestUtilities.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/CpuReferenceGraphExecutor.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/GraphTensorBundle.hpp>

#include "HipdnnMiopenHandle.hpp"
#include "HipdnnMiopenSettings.hpp"
#include "engines/plans/MiopenConvFwdBiasActivPlan.hpp"
#include "engines/plans/MiopenConvFwdBiasActivPlanBuilder.hpp"
#include "tests/common/TestWorkarounds.hpp"

using namespace miopen_plugin;
using namespace hipdnn_flatbuffers_sdk::data_objects;
using namespace hipdnn_test_sdk::utilities;
using namespace hipdnn_data_sdk::utilities;

class TestGpuConvFwdBiasActivPlan : public ::testing::Test
{
protected:
    void SetUp() override
    {
        SKIP_IF_NO_DEVICES();
        _handle = std::make_unique<HipdnnMiopenHandle>();
    }

    // Per ROCm/rocm-libraries#6979 these tests must skip when the device has
    // no applicable CBA solver. Each test passes its own constructed graph so
    // the skip check uses the same shape the test would actually exercise.
    std::unique_ptr<HipdnnMiopenHandle> _handle;
    MiopenConvFwdBiasActivPlanBuilder _planBuilder;
};

TEST(TestConvFwdBiasActivParams, InitializeFromValidConvFwdActivGraph)
{
    const auto builder = createValidConvFwdActivGraph();
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
        builder.GetBufferPointer(), builder.GetSize());

    const auto& node0 = graph.getNode(0);
    const auto* convAttr = node0.attributes_as_ConvolutionFwdAttributes();
    ASSERT_NE(convAttr, nullptr);

    const auto& node1 = graph.getNode(1);
    const auto* activAttr = node1.attributes_as_PointwiseAttributes();
    ASSERT_NE(activAttr, nullptr);

    const ConvFwdBiasActivParams params(*convAttr, nullptr, *activAttr, graph.getTensorMap());
}

TEST(TestConvFwdBiasActivParams, InitializeFromValidConvFwdBiasActivGraph)
{
    const auto builder = createValidConvFwdBiasActivGraph();
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
        builder.GetBufferPointer(), builder.GetSize());

    const auto& node0 = graph.getNode(0);
    const auto* convAttr = node0.attributes_as_ConvolutionFwdAttributes();
    ASSERT_NE(convAttr, nullptr);

    const auto& node1 = graph.getNode(1);
    const auto* biasAttr = node1.attributes_as_PointwiseAttributes();
    ASSERT_NE(biasAttr, nullptr);

    const auto& node2 = graph.getNode(2);
    const auto* activAttr = node2.attributes_as_PointwiseAttributes();
    ASSERT_NE(activAttr, nullptr);

    const ConvFwdBiasActivParams params(*convAttr, biasAttr, *activAttr, graph.getTensorMap());
}

TEST(TestConvFwdBiasActivParams, PadsOneDimensionalGraphToTwoDimensions)
{
    // The fused path builds its bias descriptor through its own
    // createPaddedTensor call and pairs it with a rank-2 convolution
    // descriptor, so a 1D graph must leave every tensor -- bias included --
    // rank 4, or MIOpen sees a rank mismatch when the fusion plan is compiled.
    const std::vector<int64_t> xDims = {1, 4, 8};
    const std::vector<int64_t> xStrides = {32, 8, 1};
    const std::vector<int64_t> wDims = {4, 4, 3};
    const std::vector<int64_t> wStrides = {12, 3, 1};
    const std::vector<int64_t> yDims = {1, 4, 6};
    const std::vector<int64_t> yStrides = {24, 6, 1};
    const std::vector<int64_t> convPrePadding = {0};
    const std::vector<int64_t> convPostPadding = {0};
    const std::vector<int64_t> convStrides = {1};
    const std::vector<int64_t> convDilation = {1};

    const auto builder = createValidConvFwdBiasActivGraph(xDims,
                                                          xStrides,
                                                          wDims,
                                                          wStrides,
                                                          yDims,
                                                          yStrides,
                                                          convPrePadding,
                                                          convPostPadding,
                                                          convStrides,
                                                          convDilation);
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
        builder.GetBufferPointer(), builder.GetSize());

    const auto& node0 = graph.getNode(0);
    const auto* convAttr = node0.attributes_as_ConvolutionFwdAttributes();
    ASSERT_NE(convAttr, nullptr);

    const auto& node1 = graph.getNode(1);
    const auto* biasAttr = node1.attributes_as_PointwiseAttributes();
    ASSERT_NE(biasAttr, nullptr);

    const auto& node2 = graph.getNode(2);
    const auto* activAttr = node2.attributes_as_PointwiseAttributes();
    ASSERT_NE(activAttr, nullptr);

    const ConvFwdBiasActivParams params(*convAttr, biasAttr, *activAttr, graph.getTensorMap());

    ASSERT_TRUE(params.bias().has_value());

    for(const auto* tensor : {&params.x(), &params.w(), &params.y(), &params.bias().value()})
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

TEST(TestConvFwdBiasActivParams, ThrowOnWrongActivationMode)
{
    const std::vector<int64_t> xDims = {1, 1, 1, 1};
    const std::vector<int64_t> wDims = {1, 1, 1, 1};
    const std::vector<int64_t> yDims = {1, 1, 1, 1};
    const std::vector<int64_t> convPadding = {0, 0};
    const std::vector<int64_t> convStrides = {1, 1};
    const std::vector<int64_t> convDilation = {1, 1};

    const auto builder
        = createValidConvFwdBiasActivGraph(xDims,
                                           generateStrides(xDims),
                                           wDims,
                                           generateStrides(wDims),
                                           yDims,
                                           generateStrides(yDims),
                                           convPadding,
                                           convPadding,
                                           convStrides,
                                           convDilation,
                                           PointwiseMode::ADD); // Invalid activation mode
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
        builder.GetBufferPointer(), builder.GetSize());

    const auto& node0 = graph.getNode(0);
    const auto* convAttr = node0.attributes_as_ConvolutionFwdAttributes();
    ASSERT_NE(convAttr, nullptr);

    const auto& node1 = graph.getNode(1);
    const auto* biasAttr = node1.attributes_as_PointwiseAttributes();
    ASSERT_NE(biasAttr, nullptr);

    const auto& node2 = graph.getNode(2);
    const auto* activAttr = node2.attributes_as_PointwiseAttributes();
    ASSERT_NE(activAttr, nullptr);

    EXPECT_THROW(ConvFwdBiasActivParams(*convAttr, biasAttr, *activAttr, graph.getTensorMap()),
                 hipdnn_plugin_sdk::HipdnnPluginException);
}

TEST_F(TestGpuConvFwdBiasActivPlan, CreatePlanWithValidConvFwdActivGraph)
{
    const auto builder = createValidConvFwdActivGraph();
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
        builder.GetBufferPointer(), builder.GetSize());
    SKIP_IF_NO_APPLICABLE_CBA_ENGINE(*_handle, _planBuilder, graph);

    const auto& node0 = graph.getNode(0);
    const auto* convAttr = node0.attributes_as_ConvolutionFwdAttributes();
    ASSERT_NE(convAttr, nullptr);

    const auto& node1 = graph.getNode(1);
    const auto* activAttr = node1.attributes_as_PointwiseAttributes();
    ASSERT_NE(activAttr, nullptr);

    ConvFwdBiasActivParams params(*convAttr, nullptr, *activAttr, graph.getTensorMap());

    const HipdnnMiopenSettings executionSettings;
    ConvFwdBiasActivPlan(*_handle, std::move(params), executionSettings);
}

TEST_F(TestGpuConvFwdBiasActivPlan, CreatePlanWithValidConvFwdActivGraphCompileOnly)
{
    const auto builder = createValidConvFwdActivGraph();
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
        builder.GetBufferPointer(), builder.GetSize());
    SKIP_IF_NO_APPLICABLE_CBA_ENGINE(*_handle, _planBuilder, graph);

    const auto& node0 = graph.getNode(0);
    const auto* convAttr = node0.attributes_as_ConvolutionFwdAttributes();
    ASSERT_NE(convAttr, nullptr);

    const auto& node1 = graph.getNode(1);
    const auto* activAttr = node1.attributes_as_PointwiseAttributes();
    ASSERT_NE(activAttr, nullptr);

    ConvFwdBiasActivParams params(*convAttr, nullptr, *activAttr, graph.getTensorMap());

    const HipdnnMiopenSettings executionSettings;
    ConvFwdBiasActivPlan(*_handle, std::move(params), executionSettings, true, false);
}

TEST_F(TestGpuConvFwdBiasActivPlan, CreatePlanWithValidConvFwdActivGraphWorkspaceOnly)
{
    const auto builder = createValidConvFwdActivGraph();
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
        builder.GetBufferPointer(), builder.GetSize());
    SKIP_IF_NO_APPLICABLE_CBA_ENGINE(*_handle, _planBuilder, graph);

    const auto& node0 = graph.getNode(0);
    const auto* convAttr = node0.attributes_as_ConvolutionFwdAttributes();
    ASSERT_NE(convAttr, nullptr);

    const auto& node1 = graph.getNode(1);
    const auto* activAttr = node1.attributes_as_PointwiseAttributes();
    ASSERT_NE(activAttr, nullptr);

    ConvFwdBiasActivParams params(*convAttr, nullptr, *activAttr, graph.getTensorMap());

    const HipdnnMiopenSettings executionSettings;
    ConvFwdBiasActivPlan(*_handle, std::move(params), executionSettings, false, true);
}

TEST_F(TestGpuConvFwdBiasActivPlan, CreatePlanWithValidConvFwdBiasActivGraph)
{
    const auto builder = createValidConvFwdBiasActivGraph();
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
        builder.GetBufferPointer(), builder.GetSize());
    SKIP_IF_NO_APPLICABLE_CBA_ENGINE(*_handle, _planBuilder, graph);

    const auto& node0 = graph.getNode(0);
    const auto* convAttr = node0.attributes_as_ConvolutionFwdAttributes();
    ASSERT_NE(convAttr, nullptr);

    const auto& node1 = graph.getNode(1);
    const auto* biasAttr = node1.attributes_as_PointwiseAttributes();
    ASSERT_NE(biasAttr, nullptr);

    const auto& node2 = graph.getNode(2);
    const auto* activAttr = node2.attributes_as_PointwiseAttributes();
    ASSERT_NE(activAttr, nullptr);

    ConvFwdBiasActivParams params(*convAttr, biasAttr, *activAttr, graph.getTensorMap());

    const HipdnnMiopenSettings executionSettings;
    ConvFwdBiasActivPlan(*_handle, std::move(params), executionSettings);
}

TEST_F(TestGpuConvFwdBiasActivPlan, CreatePlanWithValidConvFwdBiasActivGraphCompileOnly)
{
    const auto builder = createValidConvFwdBiasActivGraph();
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
        builder.GetBufferPointer(), builder.GetSize());
    SKIP_IF_NO_APPLICABLE_CBA_ENGINE(*_handle, _planBuilder, graph);

    const auto& node0 = graph.getNode(0);
    const auto* convAttr = node0.attributes_as_ConvolutionFwdAttributes();
    ASSERT_NE(convAttr, nullptr);

    const auto& node1 = graph.getNode(1);
    const auto* biasAttr = node1.attributes_as_PointwiseAttributes();
    ASSERT_NE(biasAttr, nullptr);

    const auto& node2 = graph.getNode(2);
    const auto* activAttr = node2.attributes_as_PointwiseAttributes();
    ASSERT_NE(activAttr, nullptr);

    ConvFwdBiasActivParams params(*convAttr, biasAttr, *activAttr, graph.getTensorMap());

    const HipdnnMiopenSettings executionSettings;
    ConvFwdBiasActivPlan(*_handle, std::move(params), executionSettings, true, false);
}

TEST_F(TestGpuConvFwdBiasActivPlan, CreatePlanWithValidConvFwdBiasActivGraphWorkspaceOnly)
{
    const auto builder = createValidConvFwdBiasActivGraph();
    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
        builder.GetBufferPointer(), builder.GetSize());
    SKIP_IF_NO_APPLICABLE_CBA_ENGINE(*_handle, _planBuilder, graph);

    const auto& node0 = graph.getNode(0);
    const auto* convAttr = node0.attributes_as_ConvolutionFwdAttributes();
    ASSERT_NE(convAttr, nullptr);

    const auto& node1 = graph.getNode(1);
    const auto* biasAttr = node1.attributes_as_PointwiseAttributes();
    ASSERT_NE(biasAttr, nullptr);

    const auto& node2 = graph.getNode(2);
    const auto* activAttr = node2.attributes_as_PointwiseAttributes();
    ASSERT_NE(activAttr, nullptr);

    ConvFwdBiasActivParams params(*convAttr, biasAttr, *activAttr, graph.getTensorMap());

    const HipdnnMiopenSettings executionSettings;
    ConvFwdBiasActivPlan(*_handle, std::move(params), executionSettings, false, true);
}

namespace
{

struct FusedLayoutCase
{
    std::vector<int64_t> xDims;
    std::vector<int64_t> xStrides;
    std::vector<int64_t> wDims;
    std::vector<int64_t> wStrides;
    std::vector<int64_t> yDims;
    std::vector<int64_t> yStrides;
};

// checkOutputMatchesFusedDescriptor mirrors private MIOpen layout derivation because no public
// MIOpen API returns fused output strides, and MIOpen compares the output descriptor only at
// execute. These GPU cases execute and compare against CPU reference to pin that layout rule.
void verifyFusedConvOutputLayout(const HipdnnMiopenHandle& handle,
                                 const MiopenConvFwdBiasActivPlanBuilder& planBuilder,
                                 const FusedLayoutCase& tc)
{
    const size_t spatial = tc.xDims.size() - 2;
    const std::vector<int64_t> zeros(spatial, 0);
    const std::vector<int64_t> ones(spatial, 1);

    const auto base = createValidConvFwdBiasActivGraph(tc.xDims,
                                                       tc.xStrides,
                                                       tc.wDims,
                                                       tc.wStrides,
                                                       tc.yDims,
                                                       tc.yStrides,
                                                       zeros,
                                                       zeros,
                                                       ones,
                                                       ones,
                                                       true,
                                                       PointwiseMode::RELU_FWD,
                                                       std::nullopt,
                                                       std::nullopt,
                                                       std::nullopt,
                                                       std::nullopt,
                                                       std::nullopt,
                                                       std::nullopt,
                                                       DataType::HALF);
    const auto builder = mutateGraph(base, [](GraphT& graph) {
        graph.nodes.at(1)->compute_data_type = DataType::HALF;
        for(const auto& tensor : graph.tensors)
        {
            if(tensor->name == "bias")
            {
                tensor->strides = generateStrides(tensor->dims);
            }
        }
    });

    const hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper graph(
        builder.GetBufferPointer(), builder.GetSize());
    SKIP_IF_NO_APPLICABLE_CBA_ENGINE(handle, planBuilder, graph);

    const auto* convAttr = graph.getNode(0).attributes_as_ConvolutionFwdAttributes();
    const auto* biasAttr = graph.getNode(1).attributes_as_PointwiseAttributes();
    const auto* activAttr = graph.getNode(2).attributes_as_PointwiseAttributes();
    ASSERT_NE(convAttr, nullptr);
    ASSERT_NE(biasAttr, nullptr);
    ASSERT_NE(activAttr, nullptr);
    ASSERT_TRUE(biasAttr->in_1_tensor_uid().has_value());

    const int64_t biasUid = biasAttr->in_1_tensor_uid().value();
    const int64_t yUid = activAttr->out_0_tensor_uid();

    ConvFwdBiasActivParams params(*convAttr, biasAttr, *activAttr, graph.getTensorMap());
    const ConvFwdBiasActivPlan plan(handle, std::move(params), HipdnnMiopenSettings{});

    GraphTensorBundle gpuBundle(graph.getTensorMap());
    GraphTensorBundle cpuBundle(graph.getTensorMap());
    for(const int64_t uid : {convAttr->x_tensor_uid(), convAttr->w_tensor_uid()})
    {
        const auto seed = 42U + static_cast<unsigned int>(uid);
        gpuBundle.randomizeTensor(uid, -0.5f, 0.5f, seed);
        cpuBundle.randomizeTensor(uid, -0.5f, 0.5f, seed);
    }
    gpuBundle.randomizeTensor(biasUid, 0.5f, 1.5f, 42U + static_cast<unsigned int>(biasUid));
    cpuBundle.randomizeTensor(biasUid, 0.5f, 1.5f, 42U + static_cast<unsigned int>(biasUid));
    gpuBundle.getTensor(yUid).fillWithSentinelValue();
    cpuBundle.getTensor(yUid).fillWithSentinelValue();

    const auto devicePack = gpuBundle.toDeviceVariantPack();
    std::vector<hipdnnPluginDeviceBuffer_t> deviceBuffers;
    deviceBuffers.reserve(devicePack.size());
    for(const auto& [uid, ptr] : devicePack)
    {
        deviceBuffers.push_back({uid, ptr});
    }

    const Workspace workspace(plan.getWorkspaceSize(handle));
    plan.execute(
        handle, deviceBuffers.data(), static_cast<uint32_t>(deviceBuffers.size()), workspace.get());

    hipStream_t stream = nullptr;
    ASSERT_EQ(miopenGetStream(handle.miopenHandle, &stream), miopenStatusSuccess);
    ASSERT_EQ(hipStreamSynchronize(stream), hipSuccess);
    gpuBundle.getTensor(yUid).markDeviceModified();

    CpuReferenceGraphExecutor().execute(
        builder.GetBufferPointer(), builder.GetSize(), cpuBundle.toHostVariantPack());

    const auto validator
        = createAllCloseValidator(DataType::HALF,
                                  conv::getToleranceFwd<hipdnn_data_sdk::types::half>(),
                                  conv::getRelativeToleranceFwd<hipdnn_data_sdk::types::half>());
    EXPECT_TRUE(validator->allClose(cpuBundle.getTensor(yUid), gpuBundle.getTensor(yUid)));
}

} // namespace

TEST_F(TestGpuConvFwdBiasActivPlan, ExecutesAndMatchesCpuRefForSingleChannelNhwc)
{
    verifyFusedConvOutputLayout(
        *_handle,
        _planBuilder,
        {{2, 1, 3, 4}, {12, 1, 4, 1}, {4, 1, 2, 2}, {4, 1, 2, 1}, {2, 4, 2, 3}, {24, 1, 12, 4}});
}

TEST_F(TestGpuConvFwdBiasActivPlan, ExecutesAndMatchesCpuRefForUnitSpatialNhwc)
{
    verifyFusedConvOutputLayout(
        *_handle,
        _planBuilder,
        {{2, 4, 1, 1}, {4, 1, 4, 4}, {3, 4, 1, 1}, {4, 1, 4, 4}, {2, 3, 1, 1}, {3, 1, 3, 3}});
}

TEST_F(TestGpuConvFwdBiasActivPlan, ExecutesAndMatchesCpuRefForNhwc)
{
    verifyFusedConvOutputLayout(
        *_handle,
        _planBuilder,
        {{2, 4, 4, 4}, {64, 1, 16, 4}, {8, 4, 3, 3}, {36, 1, 12, 4}, {2, 8, 2, 2}, {32, 1, 16, 8}});
}

TEST_F(TestGpuConvFwdBiasActivPlan, ExecutesAndMatchesCpuRefForNcl)
{
    verifyFusedConvOutputLayout(
        *_handle,
        _planBuilder,
        {{2, 4, 8}, {32, 8, 1}, {8, 4, 3}, {12, 3, 1}, {2, 8, 6}, {48, 6, 1}});
}

TEST_F(TestGpuConvFwdBiasActivPlan, ExecutesAndMatchesCpuRefForNlc)
{
    verifyFusedConvOutputLayout(
        *_handle,
        _planBuilder,
        {{2, 4, 8}, {32, 1, 4}, {8, 4, 3}, {12, 1, 4}, {2, 8, 6}, {48, 1, 8}});
}
