// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>

#include <hipdnn_data_sdk/types.hpp>
#include <hipdnn_data_sdk/utilities/ShapeUtilities.hpp>
#include <hipdnn_data_sdk/utilities/Tensor.hpp>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/GraphWrapper.hpp>
#include <hipdnn_plugin_sdk/PluginException.hpp>
#include <hipdnn_test_sdk/utilities/MockEngineConfig.hpp>
#include <hipdnn_test_sdk/utilities/TestUtilities.hpp>

#include "HipdnnMiopenContext.hpp"
#include "HipdnnMiopenHandle.hpp"
#include "HipdnnMiopenSettings.hpp"
#include "MiopenApi.hpp"
#include "common/ConvFwdBiasResAddActivTestUtils.hpp"
#include "common/MiopenTensorTestUtils.hpp"
#include "engines/plans/MiopenConvFwdBiasResAddActivChecks.hpp"
#include "engines/plans/MiopenConvFwdBiasResAddActivPlan.hpp"
#include "engines/plans/MiopenConvFwdBiasResAddActivPlanBuilder.hpp"

using namespace miopen_plugin;
using namespace miopen_plugin::conv_fwd_bias_res_add_activ_applicability;
using namespace test_common;

using hipdnn_data_sdk::types::half;
using hipdnn_data_sdk::utilities::generateStrides;
using hipdnn_data_sdk::utilities::strideOrderNhwc;
using hipdnn_data_sdk::utilities::Tensor;
using hipdnn_flatbuffers_sdk::data_objects::DataType;
using hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper;


// ============================================================================
// Host-only descriptor inspection tests (zero GPU required)
// ============================================================================

TEST(TestMiopenConvFwdBiasResAddActivPlan, InspectsDescriptorsAndNormalizesLowerRankBias)
{
    ConvFwdBiasResAddActivGraphSpec spec;
    spec.setIoDataType(DataType::HALF);
    spec.x.dims = {2, 6, 4, 5, 3};
    spec.w.dims = {4, 3, 1, 1, 1}; // groupCount = 2
    spec.prePadding = {1, 2, 0};
    spec.postPadding = {1, 2, 0};
    spec.stride = {1, 2, 1};
    spec.dilation = {1, 1, 1};
    // out_d = 4 + 2 = 6, out_h = (5 + 4 - 1)/2 + 1 = 5, out_w = 3
    spec.convY.dims = {2, 4, 6, 5, 3};
    spec.z.dims = {2, 4, 6, 5, 3};
    spec.bias.dims = {4, 1, 1, 1}; // lower-rank right-aligned bias
    spec.bias.strides = {1, 1, 1, 1};
    spec.t1.dims = {2, 4, 6, 5, 3};
    spec.t2.dims = {2, 4, 6, 5, 3};
    spec.y.dims = {2, 4, 6, 5, 3};

    const auto fbb = createConvFwdBiasResAddActivGraph(spec);
    const GraphWrapper graph(fbb.GetBufferPointer(), fbb.GetSize());
    const auto config = resolve(graph);
    const MiopenConvFwdBiasResAddActivPlan plan(config);

    expectTensorDescriptor(plan.x(), miopenHalf, {2, 6, 4, 5, 3}, {360, 1, 90, 18, 6});
    expectTensorDescriptor(plan.w(), miopenHalf, {4, 3, 1, 1, 1}, {3, 1, 3, 3, 3});
    expectTensorDescriptor(plan.z(), miopenHalf, {2, 4, 6, 5, 3}, {360, 1, 60, 12, 4});
    expectTensorDescriptor(plan.bias(), miopenHalf, {1, 4, 1, 1, 1}, {4, 1, 4, 4, 4});
    expectTensorDescriptor(plan.y(), miopenHalf, {2, 4, 6, 5, 3}, {360, 1, 60, 12, 4});

    std::vector<int> pad(3, 0);
    std::vector<int> stride(3, 0);
    std::vector<int> dilation(3, 0);
    miopenConvolutionMode_t mode = miopenTranspose;
    ASSERT_EQ(miopenGetConvolutionNdDescriptor(plan.conv().convDescriptor(),
                                               3,
                                               nullptr,
                                               pad.data(),
                                               stride.data(),
                                               dilation.data(),
                                               &mode),
              miopenStatusSuccess);
    EXPECT_EQ(pad, (std::vector<int>{1, 2, 0}));
    EXPECT_EQ(stride, (std::vector<int>{1, 2, 1}));
    EXPECT_EQ(dilation, (std::vector<int>{1, 1, 1}));
    EXPECT_EQ(mode, miopenConvolution);

    int groupCount = 0;
    ASSERT_EQ(miopenGetConvolutionGroupCount(plan.conv().convDescriptor(), &groupCount),
              miopenStatusSuccess);
    EXPECT_EQ(groupCount, 2);

    miopenActivationMode_t activMode = miopenActivationPASTHRU;
    double alpha = -1.0;
    double beta = -1.0;
    double gamma = -1.0;
    ASSERT_EQ(miopenGetActivationDescriptor(
                  plan.activ().activationDescriptor(), &activMode, &alpha, &beta, &gamma),
              miopenStatusSuccess);
    EXPECT_EQ(activMode, miopenActivationRELU);
    EXPECT_DOUBLE_EQ(alpha, 0.0);
    EXPECT_DOUBLE_EQ(beta, 0.0);
    EXPECT_DOUBLE_EQ(gamma, 0.0);
    EXPECT_FLOAT_EQ(plan.alpha2(), 1.0f);
}

TEST(TestMiopenConvFwdBiasResAddActivPlan, InspectsFiveNodeDescriptorsAndAlpha2)
{
    ConvFwdBiasResAddActivGraphSpec spec;
    spec.initScaledResidualDefaults();
    spec.setIoDataType(DataType::HALF);
    spec.alpha2.scalarValue = 0.5;

    const auto fbb = createConvFwdBiasResAddActivGraph(spec);
    const GraphWrapper graph(fbb.GetBufferPointer(), fbb.GetSize());
    const auto config = resolve(graph);
    const MiopenConvFwdBiasResAddActivPlan plan(config);

    EXPECT_FLOAT_EQ(plan.alpha2(), 0.5f);
    expectTensorDescriptor(plan.x(), miopenHalf, {1, 4, 2, 2, 2}, {32, 1, 16, 8, 4});
    expectTensorDescriptor(plan.w(), miopenHalf, {4, 4, 1, 1, 1}, {4, 1, 4, 4, 4});
    expectTensorDescriptor(plan.z(), miopenHalf, {1, 4, 2, 2, 2}, {32, 1, 16, 8, 4});
    expectTensorDescriptor(plan.bias(), miopenHalf, {1, 4, 1, 1, 1}, {4, 1, 4, 4, 4});
    expectTensorDescriptor(plan.y(), miopenHalf, {1, 4, 2, 2, 2}, {32, 1, 16, 8, 4});
}

TEST(TestMiopenConvFwdBiasResAddActivPlan, Inspects2dNhwcDescriptorsAndNormalizesLowerRankBias)
{
    ConvFwdBiasResAddActivGraphSpec spec;
    spec.initScaledResidualDefaults();
    spec.setIoDataType(DataType::HALF);
    spec.alpha2.scalarValue = 2.0;
    spec.x.dims = {2, 4, 5, 3};
    spec.w.dims = {6, 4, 3, 3};
    spec.prePadding = {1, 1};
    spec.postPadding = {1, 1};
    spec.stride = {1, 1};
    spec.dilation = {1, 1};
    spec.convY.dims = {2, 6, 5, 3};
    spec.z.dims = {2, 6, 5, 3};
    spec.scaledZ.dims = {2, 6, 5, 3};
    spec.bias.dims = {6, 1, 1}; // lower-rank right-aligned 2D bias
    spec.bias.strides = {1, 1, 1};
    spec.t1.dims = {2, 6, 5, 3};
    spec.t2.dims = {2, 6, 5, 3};
    spec.y.dims = {2, 6, 5, 3};

    const auto fbb = createConvFwdBiasResAddActivGraph(spec);
    const GraphWrapper graph(fbb.GetBufferPointer(), fbb.GetSize());
    const auto config = resolve(graph);
    const MiopenConvFwdBiasResAddActivPlan plan(config);

    EXPECT_FLOAT_EQ(plan.alpha2(), 2.0f);
    expectTensorDescriptor(plan.x(), miopenHalf, {2, 4, 5, 3}, {60, 1, 12, 4});
    expectTensorDescriptor(plan.w(), miopenHalf, {6, 4, 3, 3}, {36, 1, 12, 4});
    expectTensorDescriptor(plan.z(), miopenHalf, {2, 6, 5, 3}, {90, 1, 18, 6});
    expectTensorDescriptor(plan.bias(), miopenHalf, {1, 6, 1, 1}, {6, 1, 6, 6});
    expectTensorDescriptor(plan.y(), miopenHalf, {2, 6, 5, 3}, {90, 1, 18, 6});

    std::vector<int> pad(2, 0);
    std::vector<int> stride(2, 0);
    std::vector<int> dilation(2, 0);
    miopenConvolutionMode_t mode = miopenTranspose;
    ASSERT_EQ(miopenGetConvolutionNdDescriptor(plan.conv().convDescriptor(),
                                               2,
                                               nullptr,
                                               pad.data(),
                                               stride.data(),
                                               dilation.data(),
                                               &mode),
              miopenStatusSuccess);
    EXPECT_EQ(pad, (std::vector<int>{1, 1}));
    EXPECT_EQ(stride, (std::vector<int>{1, 1}));
    EXPECT_EQ(dilation, (std::vector<int>{1, 1}));
    EXPECT_EQ(mode, miopenConvolution);
}

TEST(TestMiopenConvFwdBiasResAddActivPlan, InspectsDegenerateChannelAndWidthDescriptors)
{
    ConvFwdBiasResAddActivGraphSpec spec;
    spec.setIoDataType(DataType::FLOAT);
    spec.x.dims = {2, 1, 3, 4, 1};
    spec.w.dims = {1, 1, 1, 1, 1};
    spec.convY.dims = {2, 1, 3, 4, 1};
    spec.z.dims = {2, 1, 3, 4, 1};
    spec.bias.dims = {1, 1, 1, 1, 1};
    spec.t1.dims = {2, 1, 3, 4, 1};
    spec.t2.dims = {2, 1, 3, 4, 1};
    spec.y.dims = {2, 1, 3, 4, 1};

    const auto fbb = createConvFwdBiasResAddActivGraph(spec);
    const GraphWrapper graph(fbb.GetBufferPointer(), fbb.GetSize());
    const auto config = resolve(graph);
    const MiopenConvFwdBiasResAddActivPlan plan(config);

    expectTensorDescriptor(plan.x(), miopenFloat, {2, 1, 3, 4, 1}, {12, 1, 4, 1, 1});
    expectTensorDescriptor(plan.z(), miopenFloat, {2, 1, 3, 4, 1}, {12, 1, 4, 1, 1});
    expectTensorDescriptor(plan.bias(), miopenFloat, {1, 1, 1, 1, 1}, {1, 1, 1, 1, 1});
    expectTensorDescriptor(plan.y(), miopenFloat, {2, 1, 3, 4, 1}, {12, 1, 4, 1, 1});
}

// ============================================================================
// GPU fixture: missing-buffer checks and minimal plumbing smoke tests
// ============================================================================

class StandardGpuMiopenConvFwdBiasResAddActivPlan : public ::testing::Test
{
protected:
    void SetUp() override
    {
        SKIP_IF_NO_DEVICES();
        _handle = std::make_unique<HipdnnMiopenHandle>();
    }

    void runSmokeTest(size_t rank,
                      bool biasFirst,
                      std::optional<double> scaledAlpha2,
                      float biasCh1,
                      float expectedCh0,
                      float expectedCh1,
                      bool enableBenchmarking = false)
    {
        ConvFwdBiasResAddActivGraphSpec spec;
        spec.biasFirst = biasFirst;
        if(scaledAlpha2.has_value())
        {
            spec.initScaledResidualDefaults();
            spec.alpha2.scalarValue = *scaledAlpha2;
        }
        spec.setIoDataType(DataType::HALF);
        if(rank == 4)
        {
            spec.x.dims = {1, 2, 1, 1};
            spec.w.dims = {2, 2, 1, 1};
            spec.prePadding = {0, 0};
            spec.postPadding = {0, 0};
            spec.stride = {1, 1};
            spec.dilation = {1, 1};
            spec.convY.dims = {1, 2, 1, 1};
            spec.z.dims = {1, 2, 1, 1};
            spec.scaledZ.dims = {1, 2, 1, 1};
            spec.bias.dims = {1, 2, 1, 1};
            spec.t1.dims = {1, 2, 1, 1};
            spec.t2.dims = {1, 2, 1, 1};
            spec.y.dims = {1, 2, 1, 1};
        }
        else
        {
            spec.x.dims = {1, 2, 1, 1, 1};
            spec.w.dims = {2, 2, 1, 1, 1};
            spec.convY.dims = {1, 2, 1, 1, 1};
            spec.z.dims = {1, 2, 1, 1, 1};
            spec.scaledZ.dims = {1, 2, 1, 1, 1};
            spec.bias.dims = {1, 2, 1, 1, 1};
            spec.t1.dims = {1, 2, 1, 1, 1};
            spec.t2.dims = {1, 2, 1, 1, 1};
            spec.y.dims = {1, 2, 1, 1, 1};
        }

        const auto fbb = createConvFwdBiasResAddActivGraph(spec);
        const GraphWrapper graph(fbb.GetBufferPointer(), fbb.GetSize());

        const MiopenConvFwdBiasResAddActivPlanBuilder builder;
        if(!builder.isApplicable(*_handle, graph))
        {
            GTEST_SKIP() << "ConvFwdBiasResAddActiv plan builder is not applicable on this GPU";
        }

        const auto nhwc = strideOrderNhwc(rank);
        Tensor<half> x(spec.x.dims, generateStrides(spec.x.dims, nhwc));
        Tensor<half> w(spec.w.dims, generateStrides(spec.w.dims, nhwc));
        Tensor<half> z(spec.z.dims, generateStrides(spec.z.dims, nhwc));
        Tensor<half> bias(spec.bias.dims, generateStrides(spec.bias.dims, nhwc));
        Tensor<half> y(spec.y.dims, generateStrides(spec.y.dims, nhwc));

        const auto idx = [rank](int64_t c) -> std::vector<int64_t> {
            return rank == 4 ? std::vector<int64_t>{0, c, 0, 0}
                             : std::vector<int64_t>{0, c, 0, 0, 0};
        };
        const auto wIdx = [rank](int64_t k, int64_t c) -> std::vector<int64_t> {
            return rank == 4 ? std::vector<int64_t>{k, c, 0, 0}
                             : std::vector<int64_t>{k, c, 0, 0, 0};
        };

        x.setHostValue(static_cast<half>(1.0f), idx(0));
        x.setHostValue(static_cast<half>(1.0f), idx(1));
        x.markHostModified();

        w.setHostValue(static_cast<half>(2.0f), wIdx(0, 0));
        w.setHostValue(static_cast<half>(0.0f), wIdx(0, 1));
        w.setHostValue(static_cast<half>(0.0f), wIdx(1, 0));
        w.setHostValue(static_cast<half>(1.0f), wIdx(1, 1));
        w.markHostModified();

        z.setHostValue(static_cast<half>(10.0f), idx(0));
        z.setHostValue(static_cast<half>(-20.0f), idx(1));
        z.markHostModified();

        bias.setHostValue(static_cast<half>(100.0f), idx(0));
        bias.setHostValue(static_cast<half>(biasCh1), idx(1));
        bias.markHostModified();

        y.fillWithValue(static_cast<half>(-99.0f));

        std::vector<hipdnnPluginDeviceBuffer_t> buffers = {
            {spec.x.uid, x.rawDeviceData()},
            {spec.w.uid, w.rawDeviceData()},
            {spec.z.uid, z.rawDeviceData()},
            {spec.bias.uid, bias.rawDeviceData()},
            {spec.y.uid, y.rawDeviceData()},
        };

        if(enableBenchmarking)
        {
            HipdnnMiopenContext context;
            HipdnnMiopenSettings settings;
            settings.setBenchmarkingEnabled(true);
            context.setExecutionSettings(settings);
            const hipdnn_test_sdk::utilities::MockEngineConfig engineConfig;
            ASSERT_NO_THROW(builder.buildPlan(*_handle, graph, engineConfig, context));
            ASSERT_NO_THROW(context.plan().execute(
                *_handle, buffers.data(), static_cast<uint32_t>(buffers.size())));
        }
        else
        {
            const auto config = resolve(graph);
            const MiopenConvFwdBiasResAddActivPlan plan(config);
            ASSERT_NO_THROW(
                plan.execute(*_handle, buffers.data(), static_cast<uint32_t>(buffers.size())));
        }
        ASSERT_EQ(hipStreamSynchronize(_handle->getStream()), hipSuccess);
        y.markDeviceModified();
        static_cast<void>(y.memory().hostData());

        EXPECT_FLOAT_EQ(static_cast<float>(y.getHostValue(idx(0))), expectedCh0);
        EXPECT_FLOAT_EQ(static_cast<float>(y.getHostValue(idx(1))), expectedCh1);
    }

    std::unique_ptr<HipdnnMiopenHandle> _handle;
};

TEST_F(StandardGpuMiopenConvFwdBiasResAddActivPlan, ExecuteThrowsWhenAnyRequiredBufferIsMissing)
{
    const ConvFwdBiasResAddActivGraphSpec spec;
    const auto fbb = createConvFwdBiasResAddActivGraph(spec);
    const GraphWrapper graph(fbb.GetBufferPointer(), fbb.GetSize());
    const auto config = resolve(graph);
    const MiopenConvFwdBiasResAddActivPlan plan(config);

    int dummy = 0;
    const std::vector<hipdnnPluginDeviceBuffer_t> allBuffers = {
        {spec.x.uid, &dummy},
        {spec.w.uid, &dummy},
        {spec.z.uid, &dummy},
        {spec.bias.uid, &dummy},
        {spec.y.uid, &dummy},
    };

    for(size_t omit = 0; omit < allBuffers.size(); ++omit)
    {
        std::vector<hipdnnPluginDeviceBuffer_t> partial;
        for(size_t i = 0; i < allBuffers.size(); ++i)
        {
            if(i != omit)
            {
                partial.push_back(allBuffers[i]);
            }
        }
        EXPECT_THROW(plan.execute(*_handle, partial.data(), static_cast<uint32_t>(partial.size())),
                     hipdnn_plugin_sdk::HipdnnPluginException)
            << "Expected throw when omitting buffer index " << omit;
    }
}

TEST_F(StandardGpuMiopenConvFwdBiasResAddActivPlan, SmokeZFirstOrder)
{
    runSmokeTest(5, false, std::nullopt, 5.0f, 112.0f, 0.0f);
}

TEST_F(StandardGpuMiopenConvFwdBiasResAddActivPlan, SmokeBiasFirstOrder)
{
    runSmokeTest(5, true, std::nullopt, 5.0f, 112.0f, 0.0f);
}

TEST_F(StandardGpuMiopenConvFwdBiasResAddActivPlan, SmokeScaledResidualAlpha2Values)
{
    runSmokeTest(5, false, 0.5, 15.0f, 107.0f, 6.0f);
    runSmokeTest(5, false, 2.0, 15.0f, 122.0f, 0.0f);
}

TEST_F(StandardGpuMiopenConvFwdBiasResAddActivPlan, Smoke2dNhwcScaledResidualAlpha2Values)
{
    runSmokeTest(4, false, 0.5, 15.0f, 107.0f, 6.0f);
    runSmokeTest(4, false, 2.0, 15.0f, 122.0f, 0.0f);
}

TEST_F(StandardGpuMiopenConvFwdBiasResAddActivPlan,
       ExecuteWithBenchmarkingEnabledSucceedsAndPreservesTuningPolicy)
{
    runSmokeTest(4, false, 0.5, 15.0f, 107.0f, 6.0f, true);

    miopenTuningPolicy_t policy = miopenTuningPolicySearch;
    ASSERT_EQ(miopenGetTuningPolicy(_handle->miopenHandle, &policy), miopenStatusSuccess);
    EXPECT_EQ(policy, miopenTuningPolicyNone);
}

TEST_F(StandardGpuMiopenConvFwdBiasResAddActivPlan, SmokeDegenerateAndGroupedDilatedShapes)
{
    // 2D NHWC degenerate C=1, K=1, H=1, W=1
    {
        ConvFwdBiasResAddActivGraphSpec spec;
        spec.setIoDataType(DataType::HALF);
        spec.x.dims = {1, 1, 1, 1};
        spec.w.dims = {1, 1, 1, 1};
        spec.prePadding = {0, 0};
        spec.postPadding = {0, 0};
        spec.stride = {1, 1};
        spec.dilation = {1, 1};
        spec.convY.dims = {1, 1, 1, 1};
        spec.z.dims = {1, 1, 1, 1};
        spec.bias.dims = {1, 1, 1, 1};
        spec.t1.dims = {1, 1, 1, 1};
        spec.t2.dims = {1, 1, 1, 1};
        spec.y.dims = {1, 1, 1, 1};

        const auto fbb = createConvFwdBiasResAddActivGraph(spec);
        const GraphWrapper graph(fbb.GetBufferPointer(), fbb.GetSize());

        const MiopenConvFwdBiasResAddActivPlanBuilder builder;
        if(builder.isApplicable(*_handle, graph))
        {
            const auto config = resolve(graph);
            const MiopenConvFwdBiasResAddActivPlan plan(config);
            const auto nhwc = strideOrderNhwc(4);
            Tensor<half> x(spec.x.dims, generateStrides(spec.x.dims, nhwc));
            Tensor<half> w(spec.w.dims, generateStrides(spec.w.dims, nhwc));
            Tensor<half> z(spec.z.dims, generateStrides(spec.z.dims, nhwc));
            Tensor<half> bias(spec.bias.dims, generateStrides(spec.bias.dims, nhwc));
            Tensor<half> y(spec.y.dims, generateStrides(spec.y.dims, nhwc));

            x.fillWithValue(static_cast<half>(2.0f));
            w.fillWithValue(static_cast<half>(3.0f));
            z.fillWithValue(static_cast<half>(4.0f));
            bias.fillWithValue(static_cast<half>(5.0f));
            y.fillWithValue(static_cast<half>(-99.0f));

            std::vector<hipdnnPluginDeviceBuffer_t> buffers = {
                {spec.x.uid, x.rawDeviceData()},
                {spec.w.uid, w.rawDeviceData()},
                {spec.z.uid, z.rawDeviceData()},
                {spec.bias.uid, bias.rawDeviceData()},
                {spec.y.uid, y.rawDeviceData()},
            };
            ASSERT_NO_THROW(
                plan.execute(*_handle, buffers.data(), static_cast<uint32_t>(buffers.size())));
            ASSERT_EQ(hipStreamSynchronize(_handle->getStream()), hipSuccess);
            y.markDeviceModified();
            static_cast<void>(y.memory().hostData());
            EXPECT_FLOAT_EQ(static_cast<float>(y.getHostValue({0, 0, 0, 0})), 15.0f);
        }
    }

    // 3D NDHWC grouped G=2, C=4, K=4, dilation={1, 2, 2}
    {
        ConvFwdBiasResAddActivGraphSpec spec;
        spec.setIoDataType(DataType::HALF);
        spec.x.dims = {1, 4, 1, 3, 3};
        spec.w.dims = {4, 2, 1, 2, 2};
        spec.prePadding = {0, 0, 0};
        spec.postPadding = {0, 0, 0};
        spec.stride = {1, 1, 1};
        spec.dilation = {1, 2, 2};
        spec.convY.dims = {1, 4, 1, 1, 1};
        spec.z.dims = {1, 4, 1, 1, 1};
        spec.bias.dims = {1, 4, 1, 1, 1};
        spec.t1.dims = {1, 4, 1, 1, 1};
        spec.t2.dims = {1, 4, 1, 1, 1};
        spec.y.dims = {1, 4, 1, 1, 1};

        const auto fbb = createConvFwdBiasResAddActivGraph(spec);
        const GraphWrapper graph(fbb.GetBufferPointer(), fbb.GetSize());

        const MiopenConvFwdBiasResAddActivPlanBuilder builder;
        if(builder.isApplicable(*_handle, graph))
        {
            const auto config = resolve(graph);
            const MiopenConvFwdBiasResAddActivPlan plan(config);
            const auto ndhwc = strideOrderNhwc(5);
            Tensor<half> x(spec.x.dims, generateStrides(spec.x.dims, ndhwc));
            Tensor<half> w(spec.w.dims, generateStrides(spec.w.dims, ndhwc));
            Tensor<half> z(spec.z.dims, generateStrides(spec.z.dims, ndhwc));
            Tensor<half> bias(spec.bias.dims, generateStrides(spec.bias.dims, ndhwc));
            Tensor<half> y(spec.y.dims, generateStrides(spec.y.dims, ndhwc));

            x.fillWithValue(static_cast<half>(1.0f));
            w.fillWithValue(static_cast<half>(1.0f));
            z.fillWithValue(static_cast<half>(2.0f));
            bias.fillWithValue(static_cast<half>(3.0f));
            y.fillWithValue(static_cast<half>(-99.0f));

            std::vector<hipdnnPluginDeviceBuffer_t> buffers = {
                {spec.x.uid, x.rawDeviceData()},
                {spec.w.uid, w.rawDeviceData()},
                {spec.z.uid, z.rawDeviceData()},
                {spec.bias.uid, bias.rawDeviceData()},
                {spec.y.uid, y.rawDeviceData()},
            };
            ASSERT_NO_THROW(
                plan.execute(*_handle, buffers.data(), static_cast<uint32_t>(buffers.size())));
            ASSERT_EQ(hipStreamSynchronize(_handle->getStream()), hipSuccess);
            y.markDeviceModified();
            static_cast<void>(y.memory().hostData());
            // Each output channel sums 2 input channels * 2 * 2 kernel elements = 8, + z(2) + bias(3) = 13
            for(int64_t c = 0; c < 4; ++c)
            {
                EXPECT_FLOAT_EQ(static_cast<float>(y.getHostValue({0, c, 0, 0, 0})), 13.0f);
            }
        }
    }
}
