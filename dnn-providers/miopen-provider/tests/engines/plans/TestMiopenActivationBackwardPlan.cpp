// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>
#include <hipdnn_data_sdk/types/Half.hpp>
#include <hipdnn_data_sdk/utilities/Workspace.hpp>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/GraphWrapper.hpp>
#include <hipdnn_plugin_sdk/PluginException.hpp>
#include <hipdnn_test_sdk/utilities/FlatbufferGraphTestUtils.hpp>
#include <hipdnn_test_sdk/utilities/TestTolerances.hpp>
#include <hipdnn_test_sdk/utilities/TestUtilities.hpp>

#include "HipdnnMiopenHandle.hpp"
#include "MiopenApi.hpp"
#include "engines/plans/MiopenActivationBackwardPlan.hpp"

namespace
{
using hipdnn_data_sdk::types::half;
using hipdnn_data_sdk::utilities::Workspace;
using hipdnn_flatbuffers_sdk::data_objects::DataType;
using hipdnn_flatbuffers_sdk::data_objects::PointwiseAttributes;
using hipdnn_flatbuffers_sdk::data_objects::PointwiseMode;
using hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphWrapper;
using hipdnn_plugin_sdk::HipdnnPluginException;
using hipdnn_plugin_sdk::IPlan;
using hipdnn_test_sdk::utilities::createPointwiseGraph;
using hipdnn_test_sdk::utilities::PointwiseGraphSpec;
using hipdnn_test_sdk::utilities::pointwise::getTolerance;
using miopen_plugin::MiopenActivationBackwardParams;
using miopen_plugin::MiopenActivationBackwardPlan;

constexpr int64_t DY_UID = 1;
constexpr int64_t X_UID = 3;
constexpr int64_t DX_UID = 2;
constexpr unsigned char SENTINEL = 0x3F;
constexpr size_t GUARD_COUNT = 120;
constexpr size_t GUARD_SPAN = GUARD_COUNT * sizeof(float);

PointwiseGraphSpec graphSpec(PointwiseMode mode,
                             DataType type = DataType::FLOAT,
                             const std::vector<int64_t>& dims = {2, 3, 4, 5},
                             const std::vector<int64_t>& strides = {60, 20, 5, 1})
{
    return PointwiseGraphSpec::binary(mode, dims, strides, dims, strides, dims, strides, type);
}

// Provider-only raw graph: a single binding for the shared UID, not a frontend self-edge.
flatbuffers::FlatBufferBuilder inPlaceGraph(const PointwiseGraphSpec& spec, int64_t outUid)
{
    namespace data = hipdnn_flatbuffers_sdk::data_objects;
    flatbuffers::FlatBufferBuilder fbb;
    const auto& dims = spec.inputDims;
    const auto& strides = spec.inputStrides.value();
    const std::vector tensors{
        data::CreateTensorAttributesDirect(fbb, DY_UID, "dy", spec.ioDataType, &strides, &dims),
        data::CreateTensorAttributesDirect(fbb, X_UID, "x", spec.ioDataType, &strides, &dims)};
    const auto attrs = data::CreatePointwiseAttributes(fbb,
                                                       spec.mode,
                                                       flatbuffers::nullopt,
                                                       flatbuffers::nullopt,
                                                       flatbuffers::nullopt,
                                                       flatbuffers::nullopt,
                                                       DY_UID,
                                                       X_UID,
                                                       flatbuffers::nullopt,
                                                       outUid);
    const std::vector nodes{data::CreateNodeDirect(fbb,
                                                   "backward",
                                                   spec.computeDataType,
                                                   data::NodeAttributes::PointwiseAttributes,
                                                   attrs.Union())};
    fbb.Finish(data::CreateGraphDirect(
        fbb, "in-place", spec.ioDataType, spec.ioDataType, spec.computeDataType, &tensors, &nodes));
    return fbb;
}

MiopenActivationBackwardPlan makePlan(const flatbuffers::FlatBufferBuilder& fbb)
{
    const GraphWrapper graph(fbb.GetBufferPointer(), fbb.GetSize());
    return MiopenActivationBackwardPlan(MiopenActivationBackwardParams(
        graph.getNodeWrapper(0).attributesAs<PointwiseAttributes>(), graph.getTensorMap()));
}

// Deliberately not in role order: the plan must resolve UIDs, not buffer slots.
std::array<hipdnnPluginDeviceBuffer_t, 3> bindings(void* dy, void* x, void* dx)
{
    return {{{DX_UID, dx}, {X_UID, x}, {DY_UID, dy}}};
}

template <typename Buffers>
void execute(const IPlan<HipdnnMiopenHandle>& plan,
             const HipdnnMiopenHandle& handle,
             const Buffers& buffers,
             void* scratch)
{
    plan.execute(handle, buffers.data(), static_cast<uint32_t>(buffers.size()), scratch);
}

template <typename Fn>
::testing::AssertionResult throwsStatus(const Fn& fn, hipdnnPluginStatus_t expected)
{
    try
    {
        fn();
    }
    catch(const HipdnnPluginException& e)
    {
        if(e.getStatus() == expected)
        {
            return ::testing::AssertionSuccess();
        }
        return ::testing::AssertionFailure()
               << "status " << e.getStatus() << ", expected " << expected << ": " << e.what();
    }
    return ::testing::AssertionFailure()
           << "expected plugin status " << expected << ", no exception";
}

TEST(TestMiopenActivationBackwardPlan, RejectsMissingXDescriptor)
{
    const auto fbb = createPointwiseGraph(PointwiseGraphSpec::unary(PointwiseMode::RELU_BWD));
    EXPECT_TRUE(throwsStatus([&] { makePlan(fbb); }, HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR));
}

void expectSentinel(const void* ptr, size_t bytes)
{
    std::vector<unsigned char> actual(bytes);
    ASSERT_EQ(hipMemcpy(actual.data(), ptr, bytes, hipMemcpyDeviceToHost), hipSuccess);
    EXPECT_EQ(actual, std::vector<unsigned char>(bytes, SENTINEL));
}

// One allocation makes equality, overlap, and exact adjacency deliberate. The spare spans
// keep all invalid pointers/ranges inside live device storage even if a guard regresses.
class GuardBuffers
{
public:
    auto io() const
    {
        return bindings(at(GUARD_SPAN), at(3 * GUARD_SPAN), at(5 * GUARD_SPAN));
    }

    char* at(size_t offset) const
    {
        return static_cast<char*>(_memory.get()) + offset;
    }

    void* scratch() const
    {
        return at(2 * GUARD_SPAN); // touches dy and x, overlaps neither
    }

    void reset() const
    {
        ASSERT_EQ(hipMemset(_memory.get(), SENTINEL, BYTES), hipSuccess);
        ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
    }

    void expectUntouched() const
    {
        ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
        expectSentinel(_memory.get(), BYTES);
    }

private:
    static constexpr size_t BYTES = 8 * GUARD_SPAN;
    const Workspace<> _memory{BYTES};
};

template <typename T, size_t N>
void upload(void* dst, const std::array<T, N>& source)
{
    ASSERT_EQ(hipMemcpy(dst, source.data(), N * sizeof(T), hipMemcpyHostToDevice), hipSuccess);
}

template <typename T, size_t N>
void download(std::array<T, N>& dst, const void* source)
{
    ASSERT_EQ(hipMemcpy(dst.data(), source, N * sizeof(T), hipMemcpyDeviceToHost), hipSuccess);
}

template <typename T, size_t N>
void expectGradient(const PointwiseGraphSpec& spec,
                    const HipdnnMiopenHandle& handle,
                    const std::array<T, N>& dy,
                    const std::array<T, N>& x,
                    const std::array<float, N>& expected,
                    float tolerance = 0.0f)
{
    const auto plan = makePlan(createPointwiseGraph(spec));
    constexpr size_t BYTES = N * sizeof(T);
    const Workspace<> dyDev(BYTES);
    const Workspace<> xDev(BYTES);
    const Workspace<> dxDev(BYTES);
    const size_t scratchBytes = spec.mode == PointwiseMode::RELU_BWD ? 0 : BYTES;
    ASSERT_EQ(plan.getWorkspaceSize(handle), scratchBytes);
    const Workspace<> scratch(scratchBytes);
    ASSERT_NO_FATAL_FAILURE(upload(dyDev.get(), dy));
    ASSERT_NO_FATAL_FAILURE(upload(xDev.get(), x));
    ASSERT_EQ(hipMemset(dxDev.get(), SENTINEL, BYTES), hipSuccess);
    if(scratch.get() != nullptr)
    {
        ASSERT_EQ(hipMemset(scratch.get(), 0, BYTES), hipSuccess);
    }
    ASSERT_NO_THROW(
        execute(plan, handle, bindings(dyDev.get(), xDev.get(), dxDev.get()), scratch.get()));
    ASSERT_EQ(hipStreamSynchronize(nullptr), hipSuccess);
    std::array<T, N> actual{};
    ASSERT_NO_FATAL_FAILURE(download(actual, dxDev.get()));
    for(size_t i = 0; i < N; ++i)
    {
        EXPECT_NEAR(static_cast<float>(actual[i]), expected[i], tolerance)
            << "physical offset " << i;
    }
}

template <typename T, size_t N>
void boundedInputs(std::array<T, N>& dy, std::array<T, N>& x)
{
    for(size_t i = 0; i < N; ++i)
    {
        dy[i] = T{static_cast<float>(static_cast<int>(i % 11) - 5) * 0.125f};
        x[i] = T{static_cast<float>(static_cast<int>(i % 9) - 4) * 0.1875f};
    }
}

float gradient(PointwiseMode mode, float dy, float x)
{
    if(mode == PointwiseMode::SIGMOID_BWD)
    {
        const float y = 1.0f / (1.0f + std::exp(-x));
        return dy * y * (1.0f - y);
    }
    const float y = std::tanh(x);
    return dy * (1.0f - (y * y));
}

// Parameterization supplies the tier prefix; matrix cases use SCOPED_TRACE for each cell.
class TestGpuMiopenActivationBackwardPlan : public ::testing::TestWithParam<int>
{
};

TEST_P(TestGpuMiopenActivationBackwardPlan, ExecutesNativeRoles)
{
    SKIP_IF_NO_DEVICES();
    HipdnnMiopenHandle handle;
    ASSERT_NO_THROW(handle.setStream(nullptr));
    ASSERT_NO_FATAL_FAILURE(
        expectGradient(graphSpec(PointwiseMode::RELU_BWD, DataType::FLOAT, {5}, {1}),
                       handle,
                       std::array{1.f, 2.f, 3.f, 4.f, 5.f},
                       std::array{-1.f, 0.f, 1.f, -2.f, 2.f},
                       std::array{0.f, 0.f, 3.f, 0.f, 5.f}));

    const auto sigmoidSpec
        = graphSpec(PointwiseMode::SIGMOID_BWD, DataType::FLOAT, {2, 3, 4, 5}, {60, 1, 15, 3});
    std::array<float, GUARD_COUNT> dy{};
    std::array<float, GUARD_COUNT> x{};
    std::array<float, GUARD_COUNT> expected{};
    boundedInputs(dy, x);
    for(size_t i = 0; i < expected.size(); ++i)
    {
        expected[i] = gradient(sigmoidSpec.mode, dy[i], x[i]);
    }
    ASSERT_NO_FATAL_FAILURE(
        expectGradient(sigmoidSpec, handle, dy, x, expected, getTolerance<float>()));

    const auto tanhSpec = graphSpec(PointwiseMode::TANH_BWD, DataType::HALF);
    std::array<half, GUARD_COUNT> halfDy{};
    std::array<half, GUARD_COUNT> halfX{};
    boundedInputs(halfDy, halfX);
    for(size_t i = 0; i < expected.size(); ++i)
    {
        expected[i]
            = gradient(tanhSpec.mode, static_cast<float>(halfDy[i]), static_cast<float>(halfX[i]));
    }
    ASSERT_NO_FATAL_FAILURE(
        expectGradient(tanhSpec, handle, halfDy, halfX, expected, getTolerance<half>()));
}

TEST_P(TestGpuMiopenActivationBackwardPlan, RejectsInvalidBindings)
{
    SKIP_IF_NO_DEVICES();
    HipdnnMiopenHandle handle;
    ASSERT_NO_THROW(handle.setStream(nullptr));
    const auto plan = makePlan(createPointwiseGraph(graphSpec(PointwiseMode::SIGMOID_BWD)));
    const GuardBuffers mem;
    const auto valid = mem.io();
    for(size_t i = 0; i < valid.size(); ++i)
    {
        SCOPED_TRACE(valid[i].uid);
        {
            SCOPED_TRACE("absent UID");
            std::vector<hipdnnPluginDeviceBuffer_t> missing(valid.begin(), valid.end());
            missing.erase(missing.begin() + static_cast<std::ptrdiff_t>(i));
            ASSERT_NO_FATAL_FAILURE(mem.reset());
            EXPECT_TRUE(throwsStatus([&] { execute(plan, handle, missing, mem.scratch()); },
                                     HIPDNN_PLUGIN_STATUS_INVALID_VALUE));
            ASSERT_NO_FATAL_FAILURE(mem.expectUntouched());
        }
        {
            SCOPED_TRACE("present but null");
            auto null = valid;
            null[i].ptr = nullptr;
            ASSERT_NO_FATAL_FAILURE(mem.reset());
            EXPECT_TRUE(throwsStatus([&] { execute(plan, handle, null, mem.scratch()); },
                                     HIPDNN_PLUGIN_STATUS_BAD_PARAM));
            ASSERT_NO_FATAL_FAILURE(mem.expectUntouched());
        }
    }
}

TEST_P(TestGpuMiopenActivationBackwardPlan, RejectsNullWorkspace)
{
    SKIP_IF_NO_DEVICES();
    HipdnnMiopenHandle handle;
    ASSERT_NO_THROW(handle.setStream(nullptr));
    const auto plan = makePlan(createPointwiseGraph(graphSpec(PointwiseMode::SIGMOID_BWD)));
    const GuardBuffers mem;
    const auto io = mem.io();
    ASSERT_NO_FATAL_FAILURE(mem.reset());
    EXPECT_TRUE(
        throwsStatus([&] { execute(plan, handle, io, nullptr); }, HIPDNN_PLUGIN_STATUS_BAD_PARAM));
    ASSERT_NO_FATAL_FAILURE(mem.expectUntouched());
}

TEST_P(TestGpuMiopenActivationBackwardPlan, ExecutesWithWorkspaceBesideTheIo)
{
    SKIP_IF_NO_DEVICES();
    HipdnnMiopenHandle handle;
    ASSERT_NO_THROW(handle.setStream(nullptr));
    const auto plan = makePlan(createPointwiseGraph(graphSpec(PointwiseMode::SIGMOID_BWD)));
    const GuardBuffers mem;
    const auto io = mem.io();
    ASSERT_NO_FATAL_FAILURE(mem.reset());
    const auto* dy = io[2].ptr;
    const auto* x = io[1].ptr;
    auto* dx = io[0].ptr;
    std::array<float, GUARD_COUNT> hostDy{};
    std::array<float, GUARD_COUNT> hostX{};
    std::array<float, GUARD_COUNT> actual{};
    boundedInputs(hostDy, hostX);
    ASSERT_NO_FATAL_FAILURE(upload(io[2].ptr, hostDy));
    ASSERT_NO_FATAL_FAILURE(upload(io[1].ptr, hostX));
    ASSERT_NO_THROW(execute(plan, handle, io, mem.scratch()));
    ASSERT_EQ(hipStreamSynchronize(nullptr), hipSuccess);
    ASSERT_NO_FATAL_FAILURE(download(actual, dx));
    for(size_t i = 0; i < actual.size(); ++i)
    {
        EXPECT_NEAR(actual[i],
                    gradient(PointwiseMode::SIGMOID_BWD, hostDy[i], hostX[i]),
                    getTolerance<float>())
            << "physical offset " << i;
    }
    std::array<float, GUARD_COUNT> after{};
    ASSERT_NO_FATAL_FAILURE(download(after, dy));
    EXPECT_EQ(after, hostDy);
    ASSERT_NO_FATAL_FAILURE(download(after, x));
    EXPECT_EQ(after, hostX);
}

template <typename T>
void checkAliases(const HipdnnMiopenHandle& handle, const PointwiseGraphSpec& spec)
{
    const auto control = makePlan(createPointwiseGraph(spec));
    constexpr size_t BYTES = GUARD_COUNT * sizeof(T);
    const auto scratchBytes = control.getWorkspaceSize(handle);
    const Workspace<> dyDev(BYTES);
    const Workspace<> xDev(BYTES);
    const Workspace<> dxDev(BYTES);
    const Workspace<> scratch(scratchBytes);
    std::array<T, GUARD_COUNT> dy{};
    std::array<T, GUARD_COUNT> x{};
    std::array<T, GUARD_COUNT> expected{};
    boundedInputs(dy, x);
    const auto initialize = [&] {
        ASSERT_NO_FATAL_FAILURE(upload(dyDev.get(), dy));
        ASSERT_NO_FATAL_FAILURE(upload(xDev.get(), x));
        if(scratchBytes != 0)
        {
            ASSERT_EQ(hipMemset(scratch.get(), SENTINEL, scratchBytes), hipSuccess);
        }
    };
    ASSERT_NO_FATAL_FAILURE(initialize());
    ASSERT_EQ(hipMemset(dxDev.get(), SENTINEL, BYTES), hipSuccess);
    ASSERT_NO_THROW(
        execute(control, handle, bindings(dyDev.get(), xDev.get(), dxDev.get()), scratch.get()));
    ASSERT_EQ(hipStreamSynchronize(nullptr), hipSuccess);
    ASSERT_NO_FATAL_FAILURE(download(expected, dxDev.get()));

    const std::array<hipdnnPluginDeviceBuffer_t, 2> io{
        {{X_UID, xDev.get()}, {DY_UID, dyDev.get()}}};
    for(const auto& output : io)
    {
        SCOPED_TRACE(output.uid);
        const auto plan = makePlan(inPlaceGraph(spec, output.uid));
        ASSERT_NO_FATAL_FAILURE(initialize());
        ASSERT_NO_THROW(execute(plan, handle, io, scratch.get()));
        ASSERT_EQ(hipStreamSynchronize(nullptr), hipSuccess);
        std::array<T, GUARD_COUNT> actual{};
        ASSERT_NO_FATAL_FAILURE(download(actual, output.ptr));
        for(size_t i = 0; i < actual.size(); ++i)
        {
            EXPECT_EQ(static_cast<float>(actual[i]), static_cast<float>(expected[i]))
                << "physical offset " << i;
        }
    }
}

TEST_P(TestGpuMiopenActivationBackwardPlan, InPlaceMatches)
{
    SKIP_IF_NO_DEVICES();
    HipdnnMiopenHandle handle;
    ASSERT_NO_THROW(handle.setStream(nullptr));
    for(const auto mode :
        {PointwiseMode::RELU_BWD, PointwiseMode::SIGMOID_BWD, PointwiseMode::TANH_BWD})
    {
        SCOPED_TRACE(static_cast<int>(mode));
        {
            SCOPED_TRACE("FP32");
            ASSERT_NO_FATAL_FAILURE(checkAliases<float>(handle, graphSpec(mode, DataType::FLOAT)));
        }
        {
            SCOPED_TRACE("FP16");
            ASSERT_NO_FATAL_FAILURE(checkAliases<half>(handle, graphSpec(mode, DataType::HALF)));
        }
    }
}

INSTANTIATE_TEST_SUITE_P(StandardActivationBackward,
                         TestGpuMiopenActivationBackwardPlan,
                         ::testing::Values(0));
} // namespace
