// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>
#include <hipdnn_data_sdk/utilities/ShapeUtilities.hpp>
#include <hipdnn_data_sdk/utilities/Tensor.hpp>
#include <hipdnn_data_sdk/utilities/Workspace.hpp>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/GraphWrapper.hpp>
#include <hipdnn_plugin_sdk/PluginException.hpp>
#include <hipdnn_test_sdk/utilities/FlatbufferGraphTestUtils.hpp>
#include <hipdnn_test_sdk/utilities/TestUtilities.hpp>

#include "HipdnnMiopenHandle.hpp"
#include "engines/plans/MiopenRMSNormFwdPlan.hpp"

using namespace miopen_plugin;
using hipdnn_data_sdk::utilities::generateStrides;
using hipdnn_data_sdk::utilities::Tensor;
using hipdnn_data_sdk::utilities::Workspace;
using hipdnn_flatbuffers_sdk::data_objects::DataType;
using hipdnn_flatbuffers_sdk::data_objects::NormFwdPhase;
using hipdnn_flatbuffers_sdk::data_objects::RMSNormAttributes;
using hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper;
using hipdnn_test_sdk::utilities::createRMSNormFwdGraph;
using hipdnn_test_sdk::utilities::RMSNormFwdGraphSpec;
using hipdnn_test_sdk::utilities::RMSNormTensorSpec;

namespace
{
class PlanUnderTest
{
public:
    explicit PlanUnderTest(const RMSNormFwdGraphSpec& spec)
        : _builder(createRMSNormFwdGraph(spec))
        , _graph(_builder.GetBufferPointer(), _builder.GetSize())
        , _plan(MiopenRMSNormFwdParams(_graph.getNodeWrapper(0).attributesAs<RMSNormAttributes>(),
                                       _graph.getTensorMap()))
    {
    }
    const MiopenRMSNormFwdPlan& plan() const
    {
        return _plan;
    }

private:
    flatbuffers::FlatBufferBuilder _builder;
    GraphWrapper _graph;
    MiopenRMSNormFwdPlan _plan;
};

template <class F>
::testing::AssertionResult throwsStatus(F&& fn, hipdnnPluginStatus_t status)
{
    try
    {
        fn();
    }
    catch(const hipdnn_plugin_sdk::HipdnnPluginException& e)
    {
        if(e.getStatus() == status)
        {
            return ::testing::AssertionSuccess();
        }
        return ::testing::AssertionFailure()
               << "status " << e.getStatus() << ": " << e.getMessage();
    }
    return ::testing::AssertionFailure() << "did not throw";
}

void setDims(RMSNormTensorSpec& tensor, const std::vector<int64_t>& dims)
{
    tensor.dims = dims;
    tensor.strides = generateStrides(dims);
}

RMSNormFwdGraphSpec trainingSpec(bool isVirtual = false)
{
    RMSNormFwdGraphSpec spec;
    spec.phase = NormFwdPhase::TRAINING;
    spec.invRms = spec.x;
    spec.invRms->uid = 5;
    setDims(*spec.invRms, {2, 1, 1, 1});
    spec.invRms->isVirtual = isVirtual;
    return spec;
}
} // namespace

class TestGpuMiopenRMSNormFwdPlan : public ::testing::Test
{
protected:
    void SetUp() override
    {
        SKIP_IF_NO_DEVICES();
        _handle = std::make_unique<HipdnnMiopenHandle>();
        _storage = std::make_unique<Workspace<>>(4 * XY_BYTES);
        ASSERT_EQ(hipMemset(_storage->get(), 0x3f, 4 * XY_BYTES), hipSuccess);
    }
    void* at(size_t bytes) const
    {
        return static_cast<char*>(_storage->get()) + bytes;
    }
    void execute(const MiopenRMSNormFwdPlan& plan,
                 const std::vector<hipdnnPluginDeviceBuffer_t>& buffers) const
    {
        plan.execute(*_handle, buffers.data(), static_cast<uint32_t>(buffers.size()), nullptr);
    }
    static constexpr size_t XY_BYTES = size_t{2} * 3 * 4 * 4 * sizeof(float);
    std::unique_ptr<HipdnnMiopenHandle> _handle;
    std::unique_ptr<Workspace<>> _storage;
};

TEST_F(TestGpuMiopenRMSNormFwdPlan, ExecuteBindsFlattenedRowsAndOptionalStatistics)
{
    for(const bool isVirtual : {false, true})
    {
        SCOPED_TRACE(isVirtual);
        auto spec = trainingSpec(isVirtual);
        setDims(spec.x, {2, 2, 2});
        setDims(spec.scale, {1, 2, 2});
        setDims(*spec.invRms, {2, 1, 1});
        spec.epsilon.bakedValue = 0.0;
        const PlanUnderTest p(spec);

        // The rows have RMS 5 and 1. Splitting at the last axis instead gives the wrong rows.
        constexpr std::array X_VALUES{1.0f, 1.0f, 7.0f, 7.0f, 1.0f, 1.0f, 1.0f, 1.0f};
        constexpr std::array SCALE_VALUES{1.0f, 2.0f, 3.0f, 4.0f};
        Tensor<float> x(spec.x.dims);
        Tensor<float> scale(spec.scale.dims);
        Tensor<float> y(spec.x.dims);
        Tensor<float> invRms(spec.invRms->dims);
        std::copy(X_VALUES.begin(), X_VALUES.end(), x.memory().hostData());
        std::copy(SCALE_VALUES.begin(), SCALE_VALUES.end(), scale.memory().hostData());

        std::vector<hipdnnPluginDeviceBuffer_t> buffers{
            {spec.x.uid, x.memory().deviceData()},
            {spec.scale.uid, scale.memory().deviceData()},
            {spec.y.uid, y.memory().deviceData()}};
        if(!isVirtual)
        {
            std::fill_n(invRms.memory().hostData(), 2, std::numeric_limits<float>::quiet_NaN());
            buffers.push_back({spec.invRms->uid, invRms.memory().deviceData()});
        }
        execute(p.plan(), buffers);
        ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
        y.memory().markDeviceModified();
        const auto* output = y.memory().hostData();
        EXPECT_NEAR(output[0], 0.2f, 1e-5f);
        EXPECT_NEAR(output[2], 4.2f, 1e-5f);
        EXPECT_NEAR(output[7], 4.0f, 1e-5f);

        if(!isVirtual)
        {
            invRms.memory().markDeviceModified();
            const auto* stats = invRms.memory().hostData();
            EXPECT_NEAR(stats[0], 0.2f, 1e-5f);
            EXPECT_NEAR(stats[1], 1.0f, 1e-5f);
        }
    }
}
TEST_F(TestGpuMiopenRMSNormFwdPlan, ExecuteThrowsForEpsilonOutsideFloatRange)
{
    RMSNormFwdGraphSpec spec;
    spec.epsilon.dataType = DataType::DOUBLE;
    spec.epsilon.bakedValue.reset();
    spec.epsilon.isRuntimePassByValue = true;
    const PlanUnderTest p(spec);
    for(double epsilon : {1e300, -1e300})
    {
        SCOPED_TRACE(epsilon);
        EXPECT_TRUE(throwsStatus(
            [&] {
                execute(p.plan(),
                        {{1, at(0)}, {2, at(2 * XY_BYTES)}, {4, at(XY_BYTES)}, {3, &epsilon}});
            },
            HIPDNN_PLUGIN_STATUS_BAD_PARAM));
    }
}
TEST_F(TestGpuMiopenRMSNormFwdPlan, ExecuteThrowsForNullRequiredDeviceBuffer)
{
    const PlanUnderTest p{RMSNormFwdGraphSpec{}};
    const std::vector<hipdnnPluginDeviceBuffer_t> all{
        {1, at(0)}, {2, at(2 * XY_BYTES)}, {4, at(XY_BYTES)}};
    for(size_t i = 0; i < all.size(); ++i)
    {
        auto buffers = all;
        buffers[i].ptr = nullptr;
        EXPECT_TRUE(
            throwsStatus([&] { execute(p.plan(), buffers); }, HIPDNN_PLUGIN_STATUS_BAD_PARAM))
            << "null device buffer UID " << buffers[i].uid;
    }
}
TEST_F(TestGpuMiopenRMSNormFwdPlan, ExecuteThrowsForNullInvRmsBuffer)
{
    const PlanUnderTest p{trainingSpec()};
    EXPECT_TRUE(throwsStatus(
        [&] {
            execute(p.plan(), {{1, at(0)}, {2, at(2 * XY_BYTES)}, {4, at(XY_BYTES)}, {5, nullptr}});
        },
        HIPDNN_PLUGIN_STATUS_BAD_PARAM));
}
