// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_JITKC)

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>
#include <hipdnn_data_sdk/utilities/Tensor.hpp>
#include <hipdnn_plugin_sdk/PluginException.hpp>
#include <hipdnn_test_sdk/utilities/CpuFpReferenceConvolution.hpp>

#include "core/Handle.hpp"
#include "engines/jitkc/conv/common/ConvDeterminismTestSupport.hpp"
#include "engines/jitkc/conv/common/JitkcConvEngine.hpp"
#include "engines/jitkc/conv/common/JitkcConvEpilogueTestGraphs.hpp"
#include "engines/jitkc/conv/common/JitkcConvPlanTestSpec.hpp"
#include "engines/jitkc/conv/common/JitkcConvTestGraphs.hpp"
#include "engines/kernel_ingestor_engine/packs/IngestorPackTestSupport.hpp"

/**
 * @file TestGpuJitkcConvPlan.cpp
 * @brief A two-launch plan on the device (JitkcConvPlanTestSpec.hpp): an auxiliary launch writes
 *        w * x into a carved workspace region, the main launch reads it and writes y = w * (w * x).
 *        Checks the result, the intermediate at its carved offset, that nothing before it was
 *        written, and that a relaunch over a scrambled workspace is bit-identical.
 *
 * The JIT compile runs in jitkc-worker: without JITKC_WORKER_PATH the case skips when the
 * compile is unavailable; with it set, a failed compile fails the case.
 */
namespace
{

using namespace hip_kernel_provider;
using namespace hip_kernel_provider::kernel_ingestor_engine;
using namespace hip_kernel_provider::kernel_ingestor_engine::testing;
using namespace hip_kernel_provider::kernel_ingestor_engine::testing::jitkc_conv_test;
using namespace hip_kernel_provider::kernel_ingestor_engine::testing::jitkc_conv_plan_test;
using hipdnn_data_sdk::utilities::Tensor;
using hipdnn_test_sdk::utilities::CpuFpReferenceConvolution;

struct DeviceWorkspace
{
    explicit DeviceWorkspace(size_t bytes)
    {
        if(hipMalloc(&pointer, bytes) != hipSuccess)
        {
            pointer = nullptr;
        }
    }
    ~DeviceWorkspace()
    {
        if(pointer != nullptr)
        {
            static_cast<void>(hipFree(pointer));
        }
    }
    DeviceWorkspace(const DeviceWorkspace&) = delete;
    DeviceWorkspace& operator=(const DeviceWorkspace&) = delete;
    DeviceWorkspace(DeviceWorkspace&&) = delete;
    DeviceWorkspace& operator=(DeviceWorkspace&&) = delete;

    void* pointer = nullptr;
};

TEST(TestGpuJitkcConvPlan, AnAuxiliaryLaunchFeedsTheMainOneThroughACarvedRegion)
{
    const auto kernel = naiveForwardKernel("f32");
    if(!kernel.has_value())
    {
        GTEST_SKIP() << "the jitkc source tree is not beside this binary";
    }
    for(const bool channelsLast : {false, true})
    {
        SCOPED_TRACE(channelsLast ? "NHWC" : "NCHW");
        ConvShape shape;
        shape.n = 2;
        shape.c = 8;
        shape.k = 8;
        shape.input = {5, 7};
        shape.filter = {1, 1};
        shape.channelsLast = channelsLast;
        const auto spec = specFor(shape, ConvDirection::FORWARD);
        const GraphFixture fixture(buildGraph(spec), currentDeviceProperties());

        const auto bound = jitkc_conv::graphMatches<TwiceForward>(fixture.context());
        ASSERT_TRUE(bound.has_value());
        ASSERT_TRUE(jitkc_conv::kernelMatches<TwiceForward>(fixture.context(), *bound, *kernel));
        const jitkc_conv::DispatchHandler<TwiceForward> handler;
        const size_t workspaceBytes = handler.workspaceBytes(fixture.context(), *bound, *kernel);
        std::unique_ptr<hipdnn_plugin_sdk::ingestor::PreparedDispatch> prepared;
        try
        {
            prepared = handler.prepare(fixture.context(), *bound, *kernel);
        }
        catch(const hipdnn_plugin_sdk::HipdnnPluginException& e)
        {
            if(e.getStatus() == HIPDNN_PLUGIN_STATUS_NOT_APPLICABLE
               && std::getenv("JITKC_WORKER_PATH") == nullptr)
            {
                GTEST_SKIP() << "JIT unavailable here (set JITKC_WORKER_PATH): " << e.what();
            }
            FAIL() << "prepare: " << e.what();
        }
        ASSERT_NE(prepared, nullptr);
        ASSERT_EQ(
            dynamic_cast<const jitkc_conv::PreparedJitkcConvKernel&>(*prepared).launches().size(),
            2u);

        Tensor<float> x(spec.x.dims, spec.x.strides);
        Tensor<float> w(spec.w.dims, spec.w.strides);
        Tensor<float> y(spec.y.dims, spec.y.strides);
        x.fillTensorWithRandomValues(-1.0f, 1.0f, 1234);
        w.fillTensorWithRandomValues(-1.0f, 1.0f, 1235);
        y.fillWithSentinelValue();
        DeviceWorkspace workspace(workspaceBytes);
        ASSERT_NE(workspace.pointer, nullptr);
        constexpr int FILL = 0x3c;
        ASSERT_EQ(hipMemset(workspace.pointer, FILL, workspaceBytes), hipSuccess);
        ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);

        const std::array<hipdnnPluginDeviceBuffer_t, 3> buffers{
            hipdnnPluginDeviceBuffer_t{X_UID, x.rawDeviceData()},
            hipdnnPluginDeviceBuffer_t{W_UID, w.rawDeviceData()},
            hipdnnPluginDeviceBuffer_t{Y_UID, y.rawDeviceData()}};
        const Handle handle;
        const auto launch = [&] {
            handler.launch(handle,
                           *prepared,
                           buffers.data(),
                           static_cast<uint32_t>(buffers.size()),
                           workspace.pointer);
        };
        launch();
        ASSERT_EQ(hipStreamSynchronize(handle.getStream()), hipSuccess);

        std::vector<unsigned char> bytes(workspaceBytes);
        ASSERT_EQ(hipMemcpy(bytes.data(), workspace.pointer, workspaceBytes, hipMemcpyDeviceToHost),
                  hipSuccess);
        EXPECT_TRUE(conv_determinism_test::relaunchReproducesOutput(
            launch, handle.getStream(), y, workspace.pointer, workspaceBytes));
        y.markDeviceModified();

        // Nothing before "mid" (at 256) is written: "pad" and its alignment slack keep the fill.
        for(size_t i = 0; i < 256; ++i)
        {
            ASSERT_EQ(bytes.at(i), FILL) << "workspace byte " << i;
        }

        Tensor<float> mid(spec.y.dims, spec.y.strides);
        CpuFpReferenceConvolution::fprop(
            x, w, mid, shape.stride, shape.dilation, shape.prePadding, shape.postPadding);
        Tensor<float> expected(spec.y.dims, spec.y.strides);
        CpuFpReferenceConvolution::fprop(
            mid, w, expected, shape.stride, shape.dilation, shape.prePadding, shape.postPadding);

        const auto* midHost = static_cast<const float*>(mid.rawHostData());
        const auto* midDevice = reinterpret_cast<const float*>(bytes.data() + 256);
        const auto* actual = static_cast<const float*>(y.rawHostData());
        const auto* reference = static_cast<const float*>(expected.rawHostData());
        const size_t elements = y.elementSpace();
        int64_t mismatches = 0;
        for(size_t i = 0; i < elements; ++i)
        {
            // Reductions of 8 terms of magnitude at most 1 (first) and 8 (second), in f32.
            if(std::fabs(midDevice[i] - midHost[i]) > 1e-5f)
            {
                ++mismatches;
            }
            if(std::fabs(actual[i] - reference[i]) > 1e-4f * (1.0f + std::fabs(reference[i])))
            {
                ++mismatches;
            }
        }
        EXPECT_EQ(mismatches, 0);
    }
}

/// A two-launch engine whose UKD is the shared split reduce: the naive forward convolution (an
/// auxiliary) writes one f32 partial slab into the workspace region "partial", then the UKD's
/// own kernel, its knob vector overlaid with `blend` on, writes y = alpha * slab + beta * y,
/// alpha and beta passed as float params.
struct ReduceBlend
{
    static constexpr std::string_view ENGINE = "jitkc:conv_test_reduce_blend";
    static constexpr jitkc_conv::ConvDirection DIRECTION = jitkc_conv::ConvDirection::FORWARD;
    static constexpr double ALPHA = 2.0;
    static constexpr double BETA = 0.5;

    static std::string admits(const jitkc_conv::ConvProblem& /*problem*/,
                              const hipdnn_plugin_sdk::ingestor::MatchContext& /*context*/)
    {
        return {};
    }

    static double score(const jitkc_conv::ConvProblem& /*problem*/,
                        const hipdnn_plugin_sdk::ingestor::MatchContext& /*context*/,
                        const hipdnn_plugin_sdk::ingestor::KernelDefinition& /*kernel*/)
    {
        return 1.0;
    }

    static jitkc_conv::ConvPlan
        plan(const jitkc_conv::ConvProblem& problem,
             const hipdnn_plugin_sdk::ingestor::MatchContext& /*context*/,
             const hipdnn_plugin_sdk::ingestor::KernelDefinition& /*kernel*/)
    {
        using jitkc_conv::ConvOperand;
        jitkc_conv::ConvPlan plan;
        // The convolution writes "partial" through the end of "pad" plus an offset (a pointer
        // offset binding): ignored, it would write into "pad" and the reduce would read garbage.
        plan.workspace = {{"pad", 256}, {"partial", problem.writtenElements * 4}};
        jitkc_conv::ConvLaunch conv;
        conv.label = "conv";
        conv.auxiliary = "conv_naive_fwd";
        conv.knobs = {{"dtype", std::string("f32")}};
        conv.pointers
            = {{"x", ConvOperand::X, {}}, {"w", ConvOperand::W, {}}, {"y", {}, "pad", 256}};
        jitkc_conv::ConvLaunch reduce;
        reduce.label = "reduce";
        reduce.knobs = {{"blend", true}};
        reduce.pointers = {{"partial", {}, "partial"}, {"y", ConvOperand::Y, {}}};
        // y as [1, n, k, d, h, w] (packed: the slab the naive kernel wrote has y's layout).
        const auto& s = problem.yStrides;
        reduce.ints = {{"e0", 1},
                       {"e1", problem.n},
                       {"e2", problem.k},
                       {"e3", problem.out[0]},
                       {"e4", problem.out[1]},
                       {"e5", problem.out[2]},
                       {"slab", problem.writtenElements},
                       {"splits", 1},
                       {"y_s0", 0},
                       {"y_s1", s[0]},
                       {"y_s2", s[1]},
                       {"y_s3", s[2]},
                       {"y_s4", s[3]},
                       {"y_s5", s[4]}};
        reduce.floats = {{"alpha", ALPHA}, {"beta", BETA}};
        plan.launches = {conv, reduce};
        return plan;
    }
};

TEST(TestGpuJitkcConvPlan, TheMainLaunchTakesAnOverlaidKnobFloatParamsAndAPointerOffset)
{
#ifndef HKP_JITKC_ENGINES_DIR
    GTEST_SKIP() << "the jitkc source tree is not beside this binary";
#else
    const auto tree = (std::filesystem::path(HKP_JITKC_ENGINES_DIR) / "conv");
    const auto directory = tree / "common" / "kernels" / "conv_split_reduce";
    if(!std::filesystem::is_regular_file(directory / "conv_split_reduce.jitkcd.json"))
    {
        GTEST_SKIP() << "the jitkc source tree is not beside this binary";
    }
    hipdnn_plugin_sdk::ingestor::KernelDefinition kernel;
    kernel.name = "conv_split_reduce.blend=false";
    kernel.source.kind = hipdnn_plugin_sdk::ingestor::KernelSourceKind::JITKC;
    kernel.source.sourceFile = "conv_split_reduce.jitkcd.json";
    // The UKD's vector blends nothing: only the overlay turns blend on.
    kernel.source.knobs = {{"otype", std::string("f32")},
                           {"groups", int64_t{1}},
                           {"blend", false},
                           {"depth", int64_t{4}}};
    kernel.metadata
        = {{"dtype", std::string("f32")},
           {jitkc_conv::AUXILIARIES_FIELD,
            std::string(R"({"conv_naive_fwd":)"
                        R"("../../../naive/kernels/conv_naive_fwd/conv_naive_fwd.jitkcd.json"})")}};
    kernel.originDirectory = directory;
    kernel.treeRoot = tree;

    ConvShape shape;
    shape.prePadding = {1, 1};
    shape.postPadding = {1, 0};
    const auto spec = specFor(shape, jitkc_conv::ConvDirection::FORWARD);
    const GraphFixture fixture(buildGraph(spec), currentDeviceProperties());
    const auto bound = jitkc_conv::graphMatches<ReduceBlend>(fixture.context());
    ASSERT_TRUE(bound.has_value());
    ASSERT_TRUE(jitkc_conv::kernelMatches<ReduceBlend>(fixture.context(), *bound, kernel));
    const jitkc_conv::DispatchHandler<ReduceBlend> handler;
    const size_t workspaceBytes = handler.workspaceBytes(fixture.context(), *bound, kernel);
    std::unique_ptr<hipdnn_plugin_sdk::ingestor::PreparedDispatch> prepared;
    try
    {
        prepared = handler.prepare(fixture.context(), *bound, kernel);
    }
    catch(const hipdnn_plugin_sdk::HipdnnPluginException& e)
    {
        if(e.getStatus() == HIPDNN_PLUGIN_STATUS_NOT_APPLICABLE
           && std::getenv("JITKC_WORKER_PATH") == nullptr)
        {
            GTEST_SKIP() << "JIT unavailable here (set JITKC_WORKER_PATH): " << e.what();
        }
        FAIL() << "prepare: " << e.what();
    }
    ASSERT_NE(prepared, nullptr);

    Tensor<float> x(spec.x.dims, spec.x.strides);
    Tensor<float> w(spec.w.dims, spec.w.strides);
    Tensor<float> y(spec.y.dims, spec.y.strides);
    x.fillTensorWithRandomValues(-1.0f, 1.0f, 31);
    w.fillTensorWithRandomValues(-1.0f, 1.0f, 32);
    y.fillTensorWithRandomValues(-1.0f, 1.0f, 33);
    const std::vector<float> before(static_cast<const float*>(y.rawHostData()),
                                    static_cast<const float*>(y.rawHostData()) + y.elementSpace());
    const DeviceWorkspace workspace(workspaceBytes);
    ASSERT_NE(workspace.pointer, nullptr);

    const std::array<hipdnnPluginDeviceBuffer_t, 3> buffers{
        hipdnnPluginDeviceBuffer_t{X_UID, x.rawDeviceData()},
        hipdnnPluginDeviceBuffer_t{W_UID, w.rawDeviceData()},
        hipdnnPluginDeviceBuffer_t{Y_UID, y.rawDeviceData()}};
    const Handle handle;
    handler.launch(handle,
                   *prepared,
                   buffers.data(),
                   static_cast<uint32_t>(buffers.size()),
                   workspace.pointer);
    ASSERT_EQ(hipStreamSynchronize(handle.getStream()), hipSuccess);
    y.markDeviceModified();

    Tensor<float> conv(spec.y.dims, spec.y.strides);
    CpuFpReferenceConvolution::fprop(
        x, w, conv, shape.stride, shape.dilation, shape.prePadding, shape.postPadding);
    const auto* actual = static_cast<const float*>(y.rawHostData());
    const auto* reference = static_cast<const float*>(conv.rawHostData());
    int64_t mismatches = 0;
    for(size_t i = 0; i < y.elementSpace(); ++i)
    {
        const double expected = ReduceBlend::ALPHA * static_cast<double>(reference[i])
                                + ReduceBlend::BETA * static_cast<double>(before[i]);
        if(std::fabs(static_cast<double>(actual[i]) - expected)
           > 1e-5 * (1.0 + std::fabs(expected)))
        {
            ++mismatches;
        }
    }
    EXPECT_EQ(mismatches, 0);
#endif
}

/// A fused forward engine whose epilogue launch is not its last: the UKD's naive kernel computes
/// the fused y into the workspace region "staged" (ConvPlan::epilogueLaunches = {0}), then the shared
/// strided copy (an auxiliary) copies it out to y. Were the epilogue put on the last launch, the
/// copy kernel (no epilogue hook) would refuse the fusion request.
struct StagedEpilogue
{
    static constexpr std::string_view ENGINE = "jitkc:conv_test_staged_epilogue";
    static constexpr jitkc_conv::ConvDirection DIRECTION = jitkc_conv::ConvDirection::FORWARD;
    static constexpr bool FUSION = true;

    static std::string admits(const jitkc_conv::ConvProblem& /*problem*/,
                              const hipdnn_plugin_sdk::ingestor::MatchContext& /*context*/)
    {
        return {};
    }

    static double score(const jitkc_conv::ConvProblem& /*problem*/,
                        const hipdnn_plugin_sdk::ingestor::MatchContext& /*context*/,
                        const hipdnn_plugin_sdk::ingestor::KernelDefinition& /*kernel*/)
    {
        return 1.0;
    }

    static jitkc_conv::ConvPlan
        plan(const jitkc_conv::ConvProblem& problem,
             const hipdnn_plugin_sdk::ingestor::MatchContext& /*context*/,
             const hipdnn_plugin_sdk::ingestor::KernelDefinition& /*kernel*/)
    {
        using jitkc_conv::ConvOperand;
        jitkc_conv::ConvPlan plan;
        plan.workspace = {{"staged", problem.writtenElements * 4}};
        jitkc_conv::ConvLaunch conv;
        conv.label = "conv";
        conv.pointers = {{"x", ConvOperand::X, {}}, {"w", ConvOperand::W, {}}, {"y", {}, "staged"}};
        jitkc_conv::ConvLaunch copy;
        copy.label = "copy_out";
        copy.auxiliary = "conv_copy_strided";
        copy.knobs = {{"dtype", std::string("f32")}, {"unroll", int64_t{2}}};
        copy.pointers = {{"src", {}, "staged"}, {"dst", ConvOperand::Y, {}}};
        const auto& s = problem.yStrides;
        const std::array<int64_t, 6> extents{
            1, problem.n, problem.k, problem.out[0], problem.out[1], problem.out[2]};
        const std::array<int64_t, 6> strides{0, s[0], s[1], s[2], s[3], s[4]};
        for(size_t axis = 0; axis < 6; ++axis)
        {
            const auto a = std::to_string(axis);
            copy.ints.emplace_back("e" + a, extents.at(axis));
            copy.ints.emplace_back("s" + a, strides.at(axis));
            copy.ints.emplace_back("d" + a, strides.at(axis));
        }
        plan.launches = {conv, copy};
        plan.epilogueLaunches = {{0, 0}};
        return plan;
    }
};

TEST(TestGpuJitkcConvPlan, TheEpilogueGoesToTheLaunchThePlanNames)
{
    using namespace hip_kernel_provider::kernel_ingestor_engine::testing::jitkc_conv_epilogue_test;
    auto kernel = jitkc_conv_plan_test::naiveForwardKernel("f32");
    if(!kernel.has_value())
    {
        GTEST_SKIP() << "the jitkc source tree is not beside this binary";
    }
    kernel->metadata[jitkc_conv::AUXILIARIES_FIELD] = std::string(
        R"({"conv_copy_strided":)"
        R"("../../../common/kernels/conv_copy_strided/conv_copy_strided.jitkcd.json"})");

    ConvShape shape;
    shape.prePadding = {1, 1};
    shape.postPadding = {1, 1};
    auto fused = fusedSpecFor(shape, {bias(), relu()});
    const GraphFixture fixture(buildFusedGraph(fused), currentDeviceProperties());
    const auto bound = jitkc_conv::graphMatches<StagedEpilogue>(fixture.context());
    ASSERT_TRUE(bound.has_value());
    ASSERT_TRUE(jitkc_conv::kernelMatches<StagedEpilogue>(fixture.context(), *bound, *kernel));
    const jitkc_conv::DispatchHandler<StagedEpilogue> handler;
    const size_t workspaceBytes = handler.workspaceBytes(fixture.context(), *bound, *kernel);
    std::unique_ptr<hipdnn_plugin_sdk::ingestor::PreparedDispatch> prepared;
    try
    {
        prepared = handler.prepare(fixture.context(), *bound, *kernel);
    }
    catch(const hipdnn_plugin_sdk::HipdnnPluginException& e)
    {
        if(e.getStatus() == HIPDNN_PLUGIN_STATUS_NOT_APPLICABLE
           && std::getenv("JITKC_WORKER_PATH") == nullptr)
        {
            GTEST_SKIP() << "JIT unavailable here (set JITKC_WORKER_PATH): " << e.what();
        }
        FAIL() << "prepare: " << e.what();
    }
    ASSERT_NE(prepared, nullptr);
    const auto& launches
        = dynamic_cast<const jitkc_conv::PreparedJitkcConvKernel&>(*prepared).launches();
    ASSERT_EQ(launches.size(), 2u);
    EXPECT_TRUE(launches[0].takesEpilogue);
    EXPECT_FALSE(launches[1].takesEpilogue);

    const auto& outSpec = fused.tensors.back().tensor;
    const auto& biasSpec = entryOf(fused, operandUid(0)).tensor;
    Tensor<float> x(fused.conv.x.dims, fused.conv.x.strides);
    Tensor<float> w(fused.conv.w.dims, fused.conv.w.strides);
    Tensor<float> b(biasSpec.dims, biasSpec.strides);
    Tensor<float> y(outSpec.dims, outSpec.strides);
    x.fillTensorWithRandomValues(-1.0f, 1.0f, 41);
    w.fillTensorWithRandomValues(-1.0f, 1.0f, 42);
    b.fillTensorWithRandomValues(-1.0f, 1.0f, 43);
    y.fillWithSentinelValue();
    const DeviceWorkspace workspace(workspaceBytes);
    ASSERT_NE(workspace.pointer, nullptr);
    const std::array<hipdnnPluginDeviceBuffer_t, 4> buffers{
        hipdnnPluginDeviceBuffer_t{X_UID, x.rawDeviceData()},
        hipdnnPluginDeviceBuffer_t{W_UID, w.rawDeviceData()},
        hipdnnPluginDeviceBuffer_t{operandUid(0), b.rawDeviceData()},
        hipdnnPluginDeviceBuffer_t{fused.tensors.back().uid, y.rawDeviceData()}};
    const Handle handle;
    handler.launch(handle,
                   *prepared,
                   buffers.data(),
                   static_cast<uint32_t>(buffers.size()),
                   workspace.pointer);
    ASSERT_EQ(hipStreamSynchronize(handle.getStream()), hipSuccess);
    y.markDeviceModified();

    Tensor<float> conv(outSpec.dims, outSpec.strides);
    CpuFpReferenceConvolution::fprop(
        x, w, conv, shape.stride, shape.dilation, shape.prePadding, shape.postPadding);
    const auto* actual = static_cast<const float*>(y.rawHostData());
    const auto* reference = static_cast<const float*>(conv.rawHostData());
    const auto* biasData = static_cast<const float*>(b.rawHostData());
    // Packed NCHW: the channel of element i is (i / plane) % K.
    int64_t plane = 1;
    for(size_t axis = 2; axis < outSpec.dims.size(); ++axis)
    {
        plane *= outSpec.dims[axis];
    }
    int64_t mismatches = 0;
    for(size_t i = 0; i < y.elementSpace(); ++i)
    {
        const auto channel
            = static_cast<size_t>((static_cast<int64_t>(i) / plane) % outSpec.dims[1]);
        const double expected = std::max(
            0.0, static_cast<double>(reference[i]) + static_cast<double>(biasData[channel]));
        if(std::fabs(static_cast<double>(actual[i]) - expected) > 1e-5 * (1.0 + expected))
        {
            ++mismatches;
        }
    }
    EXPECT_EQ(mismatches, 0);
}

/// A fused forward engine that slices the batch: two launches of the UKD's naive kernel, each over
/// half the images, with x and y bound at the slice's first image, and both apply the fused
/// epilogue (ConvPlan::epilogueLaunches, the second at image N/2). The chain reads a per-element
/// residual, which must move with the slice, and a per-channel bias, which must not.
struct SlicedEpilogue
{
    static constexpr std::string_view ENGINE = "jitkc:conv_test_sliced_epilogue";
    static constexpr jitkc_conv::ConvDirection DIRECTION = jitkc_conv::ConvDirection::FORWARD;
    static constexpr bool FUSION = true;

    static std::string admits(const jitkc_conv::ConvProblem& problem,
                              const hipdnn_plugin_sdk::ingestor::MatchContext& /*context*/)
    {
        return problem.n % 2 == 0 ? std::string() : std::string("an odd batch");
    }

    static double score(const jitkc_conv::ConvProblem& /*problem*/,
                        const hipdnn_plugin_sdk::ingestor::MatchContext& /*context*/,
                        const hipdnn_plugin_sdk::ingestor::KernelDefinition& /*kernel*/)
    {
        return 1.0;
    }

    static jitkc_conv::ConvPlan
        plan(const jitkc_conv::ConvProblem& problem,
             const hipdnn_plugin_sdk::ingestor::MatchContext& /*context*/,
             const hipdnn_plugin_sdk::ingestor::KernelDefinition& /*kernel*/)
    {
        using jitkc_conv::ConvOperand;
        const int64_t half = problem.n / 2;
        constexpr int64_t F32 = 4;
        jitkc_conv::ConvPlan plan;
        for(const int64_t first : {int64_t{0}, half})
        {
            jitkc_conv::ConvLaunch slice;
            slice.label = "slice@" + std::to_string(first);
            slice.pointers = {{"x", ConvOperand::X, {}, first * problem.xStrides[0] * F32},
                              {"w", ConvOperand::W, {}},
                              {"y", ConvOperand::Y, {}, first * problem.yStrides[0] * F32}};
            slice.ints = {{"N", half}};
            plan.epilogueLaunches.emplace_back(plan.launches.size(), first);
            plan.launches.push_back(slice);
        }
        return plan;
    }
};

TEST(TestGpuJitkcConvPlan, EverySliceAppliesTheEpilogueAtItsOwnImages)
{
    using namespace hip_kernel_provider::kernel_ingestor_engine::testing::jitkc_conv_epilogue_test;
    const auto kernel = jitkc_conv_plan_test::naiveForwardKernel("f32");
    if(!kernel.has_value())
    {
        GTEST_SKIP() << "the jitkc source tree is not beside this binary";
    }
    for(const bool channelsLast : {false, true})
    {
        SCOPED_TRACE(channelsLast ? "NHWC" : "NCHW");
        ConvShape shape;
        shape.n = 4;
        shape.prePadding = {1, 1};
        shape.postPadding = {1, 1};
        shape.channelsLast = channelsLast;
        auto fused = fusedSpecFor(shape, {bias(), residual(), relu()});
        const GraphFixture fixture(buildFusedGraph(fused), currentDeviceProperties());
        const auto bound = jitkc_conv::graphMatches<SlicedEpilogue>(fixture.context());
        ASSERT_TRUE(bound.has_value());
        ASSERT_TRUE(jitkc_conv::kernelMatches<SlicedEpilogue>(fixture.context(), *bound, *kernel));
        const jitkc_conv::DispatchHandler<SlicedEpilogue> handler;
        std::unique_ptr<hipdnn_plugin_sdk::ingestor::PreparedDispatch> prepared;
        try
        {
            prepared = handler.prepare(fixture.context(), *bound, *kernel);
        }
        catch(const hipdnn_plugin_sdk::HipdnnPluginException& e)
        {
            if(e.getStatus() == HIPDNN_PLUGIN_STATUS_NOT_APPLICABLE
               && std::getenv("JITKC_WORKER_PATH") == nullptr)
            {
                GTEST_SKIP() << "JIT unavailable here (set JITKC_WORKER_PATH): " << e.what();
            }
            FAIL() << "prepare: " << e.what();
        }
        const auto& launches
            = dynamic_cast<const jitkc_conv::PreparedJitkcConvKernel&>(*prepared).launches();
        ASSERT_EQ(launches.size(), 2u);
        EXPECT_TRUE(launches[0].takesEpilogue);
        EXPECT_TRUE(launches[1].takesEpilogue);
        EXPECT_EQ(launches[1].epilogueFirstImage, 2);

        const auto& outSpec = fused.tensors.back().tensor;
        const auto& biasSpec = entryOf(fused, operandUid(0)).tensor;
        const auto& residualSpec = entryOf(fused, operandUid(1)).tensor;
        Tensor<float> x(fused.conv.x.dims, fused.conv.x.strides);
        Tensor<float> w(fused.conv.w.dims, fused.conv.w.strides);
        Tensor<float> b(biasSpec.dims, biasSpec.strides);
        Tensor<float> r(residualSpec.dims, residualSpec.strides);
        Tensor<float> y(outSpec.dims, outSpec.strides);
        x.fillTensorWithRandomValues(-1.0f, 1.0f, 51);
        w.fillTensorWithRandomValues(-1.0f, 1.0f, 52);
        b.fillTensorWithRandomValues(-1.0f, 1.0f, 53);
        r.fillTensorWithRandomValues(-1.0f, 1.0f, 54);
        y.fillWithSentinelValue();
        const std::array<hipdnnPluginDeviceBuffer_t, 5> buffers{
            hipdnnPluginDeviceBuffer_t{X_UID, x.rawDeviceData()},
            hipdnnPluginDeviceBuffer_t{W_UID, w.rawDeviceData()},
            hipdnnPluginDeviceBuffer_t{operandUid(0), b.rawDeviceData()},
            hipdnnPluginDeviceBuffer_t{operandUid(1), r.rawDeviceData()},
            hipdnnPluginDeviceBuffer_t{fused.tensors.back().uid, y.rawDeviceData()}};
        const Handle handle;
        handler.launch(
            handle, *prepared, buffers.data(), static_cast<uint32_t>(buffers.size()), nullptr);
        ASSERT_EQ(hipStreamSynchronize(handle.getStream()), hipSuccess);
        y.markDeviceModified();

        Tensor<float> conv(outSpec.dims, outSpec.strides);
        CpuFpReferenceConvolution::fprop(
            x, w, conv, shape.stride, shape.dilation, shape.prePadding, shape.postPadding);
        // Bring every host copy up to date through non-const access: getHostValue() is a const
        // read, which refuses a tensor whose device copy is newer (y after the launch).
        static_cast<void>(y.rawHostData());
        static_cast<void>(b.rawHostData());
        static_cast<void>(r.rawHostData());
        static_cast<void>(conv.rawHostData());
        int64_t mismatches = 0;
        const auto& d = outSpec.dims;
        for(int64_t n = 0; n < d[0]; ++n)
        {
            for(int64_t k = 0; k < d[1]; ++k)
            {
                for(int64_t p = 0; p < d[2]; ++p)
                {
                    for(int64_t q = 0; q < d[3]; ++q)
                    {
                        const double expected
                            = std::max(0.0,
                                       static_cast<double>(conv.getHostValue(n, k, p, q))
                                           + static_cast<double>(b.getHostValue(
                                               int64_t{0}, k, int64_t{0}, int64_t{0}))
                                           + static_cast<double>(r.getHostValue(n, k, p, q)));
                        const auto got = static_cast<double>(y.getHostValue(n, k, p, q));
                        if(std::fabs(got - expected) > 1e-5 * (1.0 + std::fabs(expected)))
                        {
                            ++mismatches;
                        }
                    }
                }
            }
        }
        EXPECT_EQ(mismatches, 0);
    }
}

} // namespace

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_JITKC
