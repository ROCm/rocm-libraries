// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>
#include <hipdnn_data_sdk/utilities/Tensor.hpp>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/GraphWrapper.hpp>
#include <hipdnn_plugin_sdk/PluginException.hpp>
#include <hipdnn_test_sdk/utilities/FlatbufferGraphTestUtils.hpp>
#include <hipdnn_test_sdk/utilities/TestTolerances.hpp>
#include <hipdnn_test_sdk/utilities/TestUtilities.hpp>

#include "HipdnnMiopenHandle.hpp"
#include "engines/plans/MiopenLayernormFwdPlan.hpp"

namespace
{
using hipdnn_data_sdk::utilities::Tensor;
using hipdnn_flatbuffers_sdk::data_objects::DataType;
using hipdnn_flatbuffers_sdk::data_objects::LayernormAttributes;
using hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper;
using hipdnn_plugin_sdk::HipdnnPluginException;
using hipdnn_test_sdk::utilities::createLayernormFwdGraph;
using hipdnn_test_sdk::utilities::LayernormFwdGraphSpec;
using hipdnn_test_sdk::utilities::layernorm::getTolerance;
using miopen_plugin::LayernormFwdParams;
using miopen_plugin::MiopenLayernormFwdPlan;
using miopen_plugin::MiopenTensor;
using DeviceBuffers = std::vector<hipdnnPluginDeviceBuffer_t>;

constexpr std::array X{1.0f, 1.0f, 3.0f, 3.0f, 11.0f, 11.0f, -3.0f, -3.0f};
constexpr std::array SCALE{1.0f, 2.0f, 3.0f, 4.0f};
constexpr std::array BIAS{4.0f, 1.0f, -2.0f, 2.0f};
constexpr std::array Y{3.75f, 0.5f, -1.25f, 3.0f, 4.875f, 2.75f, -4.625f, -1.5f};
constexpr std::array MEAN{2.0f, 4.0f};
constexpr std::array RSTD{0.25f, 0.125f};
constexpr float SENTINEL = -999.0f;

template <size_t N>
void expectValues(const float* actual, const std::array<float, N>& expected)
{
    for(size_t i = 0; i < N; ++i)
    {
        SCOPED_TRACE(i);
        EXPECT_TRUE(std::isfinite(actual[i]));
        EXPECT_NEAR(actual[i], expected[i], getTolerance<float>());
    }
}

struct DescribedTensor
{
    miopenDataType_t type;
    std::vector<int> dims;
    std::vector<int> strides;
};

// The descriptor as MIOpen sees it.
DescribedTensor describe(const MiopenTensor& tensor)
{
    int rank = 0;
    EXPECT_EQ(miopenGetTensorDescriptorSize(tensor.tensorDescriptor(), &rank), miopenStatusSuccess);
    const auto size = static_cast<size_t>(rank);
    DescribedTensor result{miopenFloat, std::vector<int>(size), std::vector<int>(size)};
    EXPECT_EQ(
        miopenGetTensorDescriptor(
            tensor.tensorDescriptor(), &result.type, result.dims.data(), result.strides.data()),
        miopenStatusSuccess);
    return result;
}

LayernormFwdParams makeParams(const GraphWrapper& graph)
{
    return {graph.getNodeWrapper(0).attributesAs<LayernormAttributes>(), graph.getTensorMap()};
}

LayernormFwdParams makeParams(const LayernormFwdGraphSpec& spec)
{
    const auto fbb = createLayernormFwdGraph(spec);
    return makeParams(GraphWrapper(fbb.GetBufferPointer(), fbb.GetSize()));
}

class TestGpuMiopenLayernormFwdPlan : public ::testing::Test
{
protected:
    struct Tensors
    {
        Tensors()
        {
            std::copy(X.begin(), X.end(), x.memory().hostData());
            std::copy(SCALE.begin(), SCALE.end(), scale.memory().hostData());
            std::copy(BIAS.begin(), BIAS.end(), bias.memory().hostData());
            x.memory().markHostModified();
            scale.memory().markHostModified();
            bias.memory().markHostModified();
            for(auto* output : {&y, &mean, &rstd})
            {
                output->fillTensorWithValue(SENTINEL);
                (void)output->memory().deviceData();
            }
        }

        DeviceBuffers bindings(const LayernormFwdGraphSpec& spec)
        {
            DeviceBuffers buffers{{spec.x.uid, x.memory().deviceData()},
                                  {spec.scale.uid, scale.memory().deviceData()},
                                  {spec.bias.uid, bias.memory().deviceData()},
                                  {spec.y.uid, y.memory().deviceData()}};
            if(spec.mean && !spec.mean->isVirtual)
            {
                buffers.push_back({spec.mean->uid, mean.memory().deviceData()});
            }
            if(spec.invVariance && !spec.invVariance->isVirtual)
            {
                buffers.push_back({spec.invVariance->uid, rstd.memory().deviceData()});
            }
            return buffers;
        }

        void expectUnchanged()
        {
            ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
            for(auto* output : {&y, &mean, &rstd})
            {
                output->memory().markDeviceModified();
                const auto* data = output->memory().hostData();
                for(size_t i = 0; i < output->memory().count(); ++i)
                {
                    EXPECT_EQ(data[i], SENTINEL);
                }
            }
        }

        Tensor<float> x{{2, 2, 2}};
        Tensor<float> scale{{2, 2}};
        Tensor<float> bias{{2, 2}};
        Tensor<float> y{{2, 2, 2}};
        Tensor<float> mean{{2, 1, 1}};
        Tensor<float> rstd{{2, 1, 1}};
    };

    void SetUp() override
    {
        SKIP_IF_NO_DEVICES();
        _handle = std::make_unique<HipdnnMiopenHandle>();
    }

    static LayernormFwdGraphSpec graphSpec()
    {
        using hipdnn_test_sdk::utilities::LayernormTensorSpec;
        LayernormFwdGraphSpec spec;
        spec.phase = LayernormFwdGraphSpec::NormFwdPhase::TRAINING;
        spec.mean = LayernormTensorSpec{6, spec.x.dataType, {}};
        spec.invVariance = LayernormTensorSpec{7, spec.x.dataType, {}};
        spec.x.dims = {2, 2, 2};
        spec.normalizedDimCount = 2;
        spec.scale.dims = spec.bias.dims = {2, 2};
        spec.epsilon.bakedValue = 15.0;
        return spec;
    }

    static MiopenLayernormFwdPlan makePlan(const LayernormFwdGraphSpec& spec)
    {
        const auto fbb = createLayernormFwdGraph(spec);
        const GraphWrapper graph(fbb.GetBufferPointer(), fbb.GetSize());
        return {makeParams(graph), {}};
    }

    void expectRejected(const MiopenLayernormFwdPlan& plan,
                        const DeviceBuffers& buffers,
                        hipdnnPluginStatus_t status) const
    {
        try
        {
            plan.execute(*_handle, buffers.data(), static_cast<uint32_t>(buffers.size()), nullptr);
            ADD_FAILURE() << "Expected execution to reject the bindings";
        }
        catch(const HipdnnPluginException& ex)
        {
            EXPECT_EQ(ex.getStatus(), status);
        }
    }

    std::unique_ptr<HipdnnMiopenHandle> _handle;
};

TEST_F(TestGpuMiopenLayernormFwdPlan, ExecutesOptionalStatistics)
{
    for(const unsigned stats : {3u, 1u, 2u, 0u})
    {
        SCOPED_TRACE(stats);
        auto spec = graphSpec();
        spec.mean->isVirtual = (stats & 1u) == 0;
        spec.invVariance->isVirtual = (stats & 2u) == 0;
        if(stats == 0)
        {
            spec.mean.reset();
            spec.invVariance.reset();
        }
        const auto plan = makePlan(spec);
        EXPECT_EQ(plan.getWorkspaceSize(*_handle), 0u);

        Tensors tensors;
        const auto buffers = tensors.bindings(spec);
        plan.execute(*_handle, buffers.data(), static_cast<uint32_t>(buffers.size()), nullptr);
        ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
        tensors.y.memory().markDeviceModified();
        expectValues(tensors.y.memory().hostData(), Y);
        if((stats & 1u) != 0u)
        {
            tensors.mean.memory().markDeviceModified();
            expectValues(tensors.mean.memory().hostData(), MEAN);
        }
        if((stats & 2u) != 0u)
        {
            tensors.rstd.memory().markDeviceModified();
            expectValues(tensors.rstd.memory().hostData(), RSTD);
        }
    }
}

TEST_F(TestGpuMiopenLayernormFwdPlan, RejectsPresentNullStoredMean)
{
    const auto spec = graphSpec();
    const auto plan = makePlan(spec);
    Tensors tensors;
    auto buffers = tensors.bindings(spec);
    buffers[4].ptr = nullptr;
    expectRejected(plan, buffers, HIPDNN_PLUGIN_STATUS_INVALID_VALUE);
    tensors.expectUnchanged();
}

TEST_F(TestGpuMiopenLayernormFwdPlan, RejectsMissingAndPresentNullRequiredBindings)
{
    const auto spec = graphSpec();
    const auto plan = makePlan(spec);
    for(const bool presentNull : {false, true})
    {
        SCOPED_TRACE(presentNull);
        Tensors tensors;
        const auto complete = tensors.bindings(spec);
        for(size_t i = 0; i < complete.size(); ++i)
        {
            SCOPED_TRACE(complete[i].uid);
            auto buffers = complete;
            if(presentNull)
            {
                if(complete[i].uid == spec.mean->uid)
                {
                    continue; // Covered by RejectsPresentNullStoredMean.
                }
                buffers[i].ptr = nullptr;
            }
            else
            {
                buffers.erase(buffers.begin() + static_cast<std::ptrdiff_t>(i));
            }
            expectRejected(plan, buffers, HIPDNN_PLUGIN_STATUS_INVALID_VALUE);
            tensors.expectUnchanged();
        }
    }
}

TEST_F(TestGpuMiopenLayernormFwdPlan, RejectsRuntimeEpsilonOutsideFloatRange)
{
    auto spec = graphSpec();
    spec.epsilon.bakedValue.reset();
    spec.epsilon.isRuntimePassByValue = true;
    spec.epsilon.dataType = hipdnn_flatbuffers_sdk::data_objects::DataType::DOUBLE;
    const auto plan = makePlan(spec);
    Tensors tensors;
    auto buffers = tensors.bindings(spec);
    double epsilon = 1e300;
    buffers.push_back({spec.epsilon.uid, &epsilon});
    expectRejected(plan, buffers, HIPDNN_PLUGIN_STATUS_BAD_PARAM);
    tensors.expectUnchanged();
}

TEST(TestMiopenLayernormFwdParams, FlattensNormalizedSuffix)
{
    struct Row
    {
        std::vector<int64_t> dims;
        int64_t k;
        int outer;
        int inner;
    };
    for(const auto& [dims, k, outer, inner] : {Row{{8}, 1, 1, 8},
                                               Row{{4, 64}, 1, 4, 64},
                                               Row{{2, 3, 4, 4}, 3, 2, 48},
                                               Row{{2, 3, 4, 4}, 4, 1, 96},
                                               Row{{2, 2, 3, 2, 2}, 2, 12, 4}})
    {
        SCOPED_TRACE(::testing::Message() << ::testing::PrintToString(dims) << " k=" << k);
        LayernormFwdGraphSpec spec;
        spec.x.dims = dims;
        spec.normalizedDimCount = k;
        const auto params = makeParams(spec);
        EXPECT_EQ(describe(params.x()).dims, (std::vector<int>{outer, inner}));
        EXPECT_EQ(describe(params.x()).strides, (std::vector<int>{inner, 1}));
        EXPECT_EQ(describe(params.y()).dims, (std::vector<int>{outer, inner}));
        EXPECT_EQ(describe(params.scale()).dims, (std::vector<int>{inner}));
        EXPECT_EQ(describe(params.bias()).dims, (std::vector<int>{inner}));
        EXPECT_EQ(describe(params.mean()).dims, (std::vector<int>{outer}));
        EXPECT_EQ(describe(params.invVariance()).dims, (std::vector<int>{outer}));
    }
}

TEST(TestMiopenLayernormFwdParams, UsesDatatypeOfX)
{
    struct Row
    {
        DataType type;
        miopenDataType_t miopenType;
    };
    for(const auto& [type, miopenType] : {Row{DataType::FLOAT, miopenFloat},
                                          Row{DataType::HALF, miopenHalf},
                                          Row{DataType::BFLOAT16, miopenBFloat16}})
    {
        SCOPED_TRACE(static_cast<int>(type));
        LayernormFwdGraphSpec spec;
        spec.x.dataType = spec.scale.dataType = spec.bias.dataType = spec.y.dataType = type;
        const auto params = makeParams(spec);
        for(const auto* tensor : {&params.x(),
                                  &params.y(),
                                  &params.scale(),
                                  &params.bias(),
                                  &params.mean(),
                                  &params.invVariance()})
        {
            EXPECT_EQ(describe(*tensor).type, miopenType);
        }
    }
}

TEST(TestMiopenLayernormFwdParams, BindsOnlyStoredStatistics)
{
    struct Row
    {
        std::optional<int64_t> mean;
        std::optional<int64_t> invVariance;
        bool virtualStats;
    };
    for(const auto& [mean, invVariance, virtualStats] : {Row{{}, {}, false},
                                                         Row{6, 7, false},
                                                         Row{6, {}, false},
                                                         Row{{}, 7, false},
                                                         Row{{}, {}, true}})
    {
        SCOPED_TRACE(::testing::Message()
                     << "mean=" << mean.value_or(0) << " inv_variance=" << invVariance.value_or(0)
                     << " virtual=" << virtualStats);
        using hipdnn_test_sdk::utilities::LayernormTensorSpec;
        LayernormFwdGraphSpec spec;
        spec.phase = LayernormFwdGraphSpec::NormFwdPhase::TRAINING;
        if(mean || virtualStats)
        {
            spec.mean = LayernormTensorSpec{6, spec.x.dataType, {}};
        }
        if(invVariance || virtualStats)
        {
            spec.invVariance = LayernormTensorSpec{7, spec.x.dataType, {}};
        }
        if(virtualStats)
        {
            spec.mean->isVirtual = spec.invVariance->isVirtual = true;
        }
        const auto params = makeParams(spec);
        EXPECT_EQ(params.meanUid(), mean);
        EXPECT_EQ(params.invVarianceUid(), invVariance);
    }
}

TEST(TestMiopenLayernormFwdParams, KeepsEpsilonOperand)
{
    for(const auto type : {DataType::FLOAT, DataType::DOUBLE, DataType::HALF, DataType::BFLOAT16})
    {
        SCOPED_TRACE(static_cast<int>(type));
        for(const bool runtime : {false, true})
        {
            SCOPED_TRACE(runtime);
            LayernormFwdGraphSpec spec;
            spec.epsilon.dataType = type;
            spec.epsilon.bakedValue = 0.125;
            if(runtime)
            {
                spec.epsilon.bakedValue.reset();
                spec.epsilon.isRuntimePassByValue = true;
            }
            const auto params = makeParams(spec);
            EXPECT_EQ(params.epsilon().uid, spec.epsilon.uid);
            EXPECT_EQ(params.epsilon().dataType, type);
            EXPECT_EQ(params.epsilon().isRuntimeUserSupplied, runtime);
            if(!runtime)
            {
                EXPECT_EQ(hipdnn_plugin_sdk::toDouble(params.epsilon().bakedDefault), 0.125);
            }
        }
    }
}
} // namespace
