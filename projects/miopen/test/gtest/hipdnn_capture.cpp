// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
//
// HIP graph capture-and-replay tests for the hipDNN forwarding wrapper across
// convolution and batch normalization (kept out of the HipdnnShim parity suite
// because native MIOpen does not share the wrapper's capture-guard contract and
// aborts on cold capture).

#include "hipdnn_shim_helpers.hpp"

#include <miopen/hipdnn_forwarding.h>
#include <hip/hip_runtime_api.h>

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <vector>

using namespace hipdnn_shim_test;

namespace {

using OwnedStream    = Owned<hipStream_t, hipStreamDestroy>;
using OwnedGraph     = Owned<hipGraph_t, hipGraphDestroy>;
using OwnedGraphExec = Owned<hipGraphExec_t, hipGraphExecDestroy>;

struct DeviceBuf
{
    void* ptr = nullptr;
    explicit DeviceBuf(size_t bytes)
    {
        if(bytes > 0)
            EXPECT_EQ(hipMalloc(&ptr, bytes), hipSuccess);
    }
    DeviceBuf(const DeviceBuf&)            = delete;
    DeviceBuf& operator=(const DeviceBuf&) = delete;
    ~DeviceBuf()
    {
        if(ptr != nullptr)
            static_cast<void>(hipFree(ptr));
    }
};

float MaxAbs(const std::vector<float>& values)
{
    float best = 0.0f;
    for(const float v : values)
        best = std::max(best, std::fabs(v));
    return best;
}

} // namespace

using GPU_HipdnnCapture_FP32 = ::testing::TestWithParam<int>;

TEST_P(GPU_HipdnnCapture_FP32, ColdHandleRejectedWithoutInvalidatingCapture)
{
    if(!ForwardingEnabled())
        GTEST_SKIP() << "wrapper capture guard applies only when forwarding is enabled";

    OwnedStream stream;
    ASSERT_EQ(hipStreamCreateWithFlags(&stream.handle, hipStreamNonBlocking), hipSuccess);
    Owned<miopenHandle_t, miopenDestroy> handle;
    ASSERT_EQ(miopenCreateWithStream(&handle.handle, stream.handle), miopenStatusSuccess);

    auto x = MakeInput();
    auto w = MakeWeights();
    OwnedConvDescriptor conv;
    ASSERT_NO_FATAL_FAILURE(InitConvDescriptor(conv));
    std::vector<std::size_t> out_lengths;
    ASSERT_NO_FATAL_FAILURE(OutputLengths(conv.handle, x, w, out_lengths));
    tensor<float> y{out_lengths};

    DeviceBuf x_dev(x.data.size() * sizeof(float));
    DeviceBuf w_dev(w.data.size() * sizeof(float));
    DeviceBuf y_dev(y.data.size() * sizeof(float));

    ASSERT_EQ(hipStreamBeginCapture(stream.handle, hipStreamCaptureModeGlobal), hipSuccess);
    const miopenStatus_t status = miopenConvolutionForward(handle.handle,
                                                           &kOne,
                                                           &x.desc,
                                                           x_dev.ptr,
                                                           &w.desc,
                                                           w_dev.ptr,
                                                           conv.handle,
                                                           miopenConvolutionFwdAlgoGEMM,
                                                           &kZero,
                                                           &y.desc,
                                                           y_dev.ptr,
                                                           nullptr,
                                                           0);
    OwnedGraph graph;
    const hipError_t end_err = hipStreamEndCapture(stream.handle, &graph.handle);

    EXPECT_EQ(status, miopenStatusUnsupportedOp);
    EXPECT_EQ(end_err, hipSuccess) << hipGetErrorString(end_err);
    EXPECT_NE(std::string(miopenGetErrorString(status)).find("[hipDNN-forwarded]"),
              std::string::npos);
    miopenStatus_t last_fwd = miopenStatusSuccess;
    ASSERT_EQ(miopenGetLastForwardedError(&last_fwd), miopenStatusSuccess);
    EXPECT_EQ(last_fwd, miopenStatusUnsupportedOp);
}

#ifndef _WIN32
TEST_P(GPU_HipdnnCapture_FP32, ColdHandleRejectedUnderRouteTraceLogLevel)
{
    if(!ForwardingEnabled())
        GTEST_SKIP() << "wrapper capture guard applies only when forwarding is enabled";

    const char* prev_level        = std::getenv("MIOPEN_LOG_LEVEL");
    const std::string saved_level = prev_level != nullptr ? std::string(prev_level) : std::string();
    const bool had_prev           = prev_level != nullptr;
    ASSERT_EQ(setenv("MIOPEN_LOG_LEVEL", "6", 1), 0);

    GTEST_FLAG_SET(death_test_style, "threadsafe");
    EXPECT_EXIT(
        {
            int exit_code = 0;
            {
                hipStream_t stream = nullptr;
                if(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking) != hipSuccess)
                    std::exit(10);
                miopenHandle_t handle = nullptr;
                if(miopenCreateWithStream(&handle, stream) != miopenStatusSuccess)
                    std::exit(11);

                auto x = MakeInput();
                auto w = MakeWeights();
                OwnedConvDescriptor conv;
                InitConvDescriptor(conv);
                std::vector<std::size_t> out_lengths;
                OutputLengths(conv.handle, x, w, out_lengths);
                tensor<float> y{out_lengths};
                DeviceBuf x_dev(x.data.size() * sizeof(float));
                DeviceBuf w_dev(w.data.size() * sizeof(float));
                DeviceBuf y_dev(y.data.size() * sizeof(float));

                if(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal) != hipSuccess)
                    std::exit(12);
                const miopenStatus_t status = miopenConvolutionForward(handle,
                                                                       &kOne,
                                                                       &x.desc,
                                                                       x_dev.ptr,
                                                                       &w.desc,
                                                                       w_dev.ptr,
                                                                       conv.handle,
                                                                       miopenConvolutionFwdAlgoGEMM,
                                                                       &kZero,
                                                                       &y.desc,
                                                                       y_dev.ptr,
                                                                       nullptr,
                                                                       0);
                hipGraph_t graph            = nullptr;
                const hipError_t end_err    = hipStreamEndCapture(stream, &graph);
                if(graph != nullptr)
                    static_cast<void>(hipGraphDestroy(graph));
                static_cast<void>(miopenDestroy(handle));
                static_cast<void>(hipStreamDestroy(stream));
                if(status != miopenStatusUnsupportedOp)
                    exit_code = 20;
                else if(end_err != hipSuccess)
                    exit_code = 21;
            }
            std::exit(exit_code);
        },
        ::testing::ExitedWithCode(0),
        "");

    if(had_prev)
        setenv("MIOPEN_LOG_LEVEL", saved_level.c_str(), 1);
    else
        unsetenv("MIOPEN_LOG_LEVEL");
}
#endif

TEST_P(GPU_HipdnnCapture_FP32, ColdPlanRejectedWithoutInvalidatingCapture)
{
    if(!ForwardingEnabled())
        GTEST_SKIP() << "wrapper capture guard applies only when forwarding is enabled";

    OwnedStream stream;
    ASSERT_EQ(hipStreamCreateWithFlags(&stream.handle, hipStreamNonBlocking), hipSuccess);
    Owned<miopenHandle_t, miopenDestroy> handle;
    ASSERT_EQ(miopenCreateWithStream(&handle.handle, stream.handle), miopenStatusSuccess);

    // Warm the handle on shape A.
    auto xA = MakeInput();
    auto wA = MakeWeights();
    OwnedConvDescriptor conv;
    ASSERT_NO_FATAL_FAILURE(InitConvDescriptor(conv));
    std::vector<std::size_t> outA;
    ASSERT_NO_FATAL_FAILURE(OutputLengths(conv.handle, xA, wA, outA));
    tensor<float> yA{outA};
    DeviceBuf xA_dev(xA.data.size() * sizeof(float));
    DeviceBuf wA_dev(wA.data.size() * sizeof(float));
    DeviceBuf yA_dev(yA.data.size() * sizeof(float));
    ASSERT_EQ(miopenConvolutionForward(handle.handle,
                                       &kOne,
                                       &xA.desc,
                                       xA_dev.ptr,
                                       &wA.desc,
                                       wA_dev.ptr,
                                       conv.handle,
                                       miopenConvolutionFwdAlgoGEMM,
                                       &kZero,
                                       &yA.desc,
                                       yA_dev.ptr,
                                       nullptr,
                                       0),
              miopenStatusSuccess);
    ASSERT_EQ(hipStreamSynchronize(stream.handle), hipSuccess);

    // Capture an unseen shape B with a caller workspace -> must reject without invalidating
    // capture.
    tensor<float> xB{4, 16, 16, 16};
    tensor<float> wB{32, 16, 3, 3};
    std::vector<std::size_t> outB;
    ASSERT_NO_FATAL_FAILURE(OutputLengths(conv.handle, xB, wB, outB));
    tensor<float> yB{outB};
    DeviceBuf xB_dev(xB.data.size() * sizeof(float));
    DeviceBuf wB_dev(wB.data.size() * sizeof(float));
    DeviceBuf yB_dev(yB.data.size() * sizeof(float));
    DeviceBuf wsB(1 << 20);

    ASSERT_EQ(hipStreamBeginCapture(stream.handle, hipStreamCaptureModeGlobal), hipSuccess);
    const miopenStatus_t status = miopenConvolutionForward(handle.handle,
                                                           &kOne,
                                                           &xB.desc,
                                                           xB_dev.ptr,
                                                           &wB.desc,
                                                           wB_dev.ptr,
                                                           conv.handle,
                                                           miopenConvolutionFwdAlgoGEMM,
                                                           &kZero,
                                                           &yB.desc,
                                                           yB_dev.ptr,
                                                           wsB.ptr,
                                                           1 << 20);
    OwnedGraph graph;
    const hipError_t end_err = hipStreamEndCapture(stream.handle, &graph.handle);

    EXPECT_EQ(status, miopenStatusUnsupportedOp);
    EXPECT_EQ(end_err, hipSuccess) << hipGetErrorString(end_err);
}

TEST_P(GPU_HipdnnCapture_FP32, WarmedConvSideStreamWarmupThenCaptureStreamSwitchReplaysCorrectly)
{
    if(!ForwardingEnabled())
        GTEST_SKIP() << "wrapper capture guard applies only when forwarding is enabled";

    // Mirrors PyTorch's standard torch.cuda.graph() flow: warm up on side stream,
    // synchronize, switch handle onto a new capture stream, capture, and replay twice.
    OwnedStream warmup_stream;
    OwnedStream capture_stream;
    ASSERT_EQ(hipStreamCreateWithFlags(&warmup_stream.handle, hipStreamNonBlocking), hipSuccess);
    ASSERT_EQ(hipStreamCreateWithFlags(&capture_stream.handle, hipStreamNonBlocking), hipSuccess);
    Owned<miopenHandle_t, miopenDestroy> handle;
    ASSERT_EQ(miopenCreateWithStream(&handle.handle, warmup_stream.handle), miopenStatusSuccess);

    auto x = MakeInput();
    auto w = MakeWeights();
    OwnedConvDescriptor conv;
    ASSERT_NO_FATAL_FAILURE(InitConvDescriptor(conv));
    std::vector<std::size_t> out_lengths;
    ASSERT_NO_FATAL_FAILURE(OutputLengths(conv.handle, x, w, out_lengths));
    tensor<float> y{out_lengths};

    DeviceBuf x_dev(x.data.size() * sizeof(float));
    DeviceBuf w_dev(w.data.size() * sizeof(float));
    DeviceBuf y_dev(y.data.size() * sizeof(float));
    ASSERT_EQ(
        hipMemcpy(x_dev.ptr, x.data.data(), x.data.size() * sizeof(float), hipMemcpyHostToDevice),
        hipSuccess);
    ASSERT_EQ(
        hipMemcpy(w_dev.ptr, w.data.data(), w.data.size() * sizeof(float), hipMemcpyHostToDevice),
        hipSuccess);

    // Warm up on warmup_stream.
    ASSERT_EQ(miopenConvolutionForward(handle.handle,
                                       &kOne,
                                       &x.desc,
                                       x_dev.ptr,
                                       &w.desc,
                                       w_dev.ptr,
                                       conv.handle,
                                       miopenConvolutionFwdAlgoGEMM,
                                       &kZero,
                                       &y.desc,
                                       y_dev.ptr,
                                       nullptr,
                                       0),
              miopenStatusSuccess);
    ASSERT_EQ(hipStreamSynchronize(warmup_stream.handle), hipSuccess);

    // Switch handle to capture_stream and capture.
    ASSERT_EQ(miopenSetStream(handle.handle, capture_stream.handle), miopenStatusSuccess);
    ASSERT_EQ(hipMemset(y_dev.ptr, 0, y.data.size() * sizeof(float)), hipSuccess);
    ASSERT_EQ(hipStreamBeginCapture(capture_stream.handle, hipStreamCaptureModeGlobal), hipSuccess);
    const miopenStatus_t cap_status = miopenConvolutionForward(handle.handle,
                                                               &kOne,
                                                               &x.desc,
                                                               x_dev.ptr,
                                                               &w.desc,
                                                               w_dev.ptr,
                                                               conv.handle,
                                                               miopenConvolutionFwdAlgoGEMM,
                                                               &kZero,
                                                               &y.desc,
                                                               y_dev.ptr,
                                                               nullptr,
                                                               0);
    OwnedGraph graph;
    ASSERT_EQ(hipStreamEndCapture(capture_stream.handle, &graph.handle), hipSuccess);
    ASSERT_EQ(cap_status, miopenStatusSuccess);

    OwnedGraphExec exec;
    ASSERT_EQ(hipGraphInstantiate(&exec.handle, graph.handle, nullptr, nullptr, 0), hipSuccess);

    // Replay twice with updated inputs and verify both outputs against CPU reference.
    for(int replay = 0; replay < 2; ++replay)
    {
        if(replay == 1)
        {
            x.generate(tensor_elem_gen_integer{11});
            ASSERT_EQ(
                hipMemcpy(
                    x_dev.ptr, x.data.data(), x.data.size() * sizeof(float), hipMemcpyHostToDevice),
                hipSuccess);
        }
        ASSERT_EQ(hipMemset(y_dev.ptr, 0, y.data.size() * sizeof(float)), hipSuccess);
        ASSERT_EQ(hipGraphLaunch(exec.handle, capture_stream.handle), hipSuccess);
        ASSERT_EQ(hipStreamSynchronize(capture_stream.handle), hipSuccess);
        ASSERT_EQ(
            hipMemcpy(
                y.data.data(), y_dev.ptr, y.data.size() * sizeof(float), hipMemcpyDeviceToHost),
            hipSuccess);
        CheckMatchesCpuReference(x, w, y);
    }
}

TEST_P(GPU_HipdnnCapture_FP32, InCaptureWorkspaceGrowthRejectedWithoutInvalidatingCapture)
{
    if(!ForwardingEnabled())
        GTEST_SKIP() << "wrapper capture guard applies only when forwarding is enabled";

    OwnedStream stream;
    ASSERT_EQ(hipStreamCreateWithFlags(&stream.handle, hipStreamNonBlocking), hipSuccess);
    Owned<miopenHandle_t, miopenDestroy> handle;
    ASSERT_EQ(miopenCreateWithStream(&handle.handle, stream.handle), miopenStatusSuccess);

    OwnedConvDescriptor conv;
    ASSERT_NO_FATAL_FAILURE(InitConvDescriptor(conv));

    // Warm small bwd_wrw with nullptr -> allocates small handle buffer.
    tensor<float> xS{4, 16, 16, 16};
    tensor<float> dwS{32, 16, 3, 3};
    std::vector<std::size_t> dyS_lens;
    ASSERT_NO_FATAL_FAILURE(OutputLengths(conv.handle, xS, dwS, dyS_lens));
    tensor<float> dyS{dyS_lens};
    DeviceBuf xS_dev(xS.data.size() * sizeof(float));
    DeviceBuf dyS_dev(dyS.data.size() * sizeof(float));
    DeviceBuf dwS_dev(dwS.data.size() * sizeof(float));

    ASSERT_EQ(miopenConvolutionBackwardWeights(handle.handle,
                                               &kOne,
                                               &dyS.desc,
                                               dyS_dev.ptr,
                                               &xS.desc,
                                               xS_dev.ptr,
                                               conv.handle,
                                               miopenConvolutionBwdWeightsAlgoGEMM,
                                               &kZero,
                                               &dwS.desc,
                                               dwS_dev.ptr,
                                               nullptr,
                                               0),
              miopenStatusSuccess);

    // Warm large bwd_wrw WITH caller workspace so its plan is cached/warmed, while
    // HandleState's fallback buffer stays at the smaller size.
    tensor<float> xL{16, 64, 32, 32};
    tensor<float> dwL{64, 64, 3, 3};
    std::vector<std::size_t> dyL_lens;
    ASSERT_NO_FATAL_FAILURE(OutputLengths(conv.handle, xL, dwL, dyL_lens));
    tensor<float> dyL{dyL_lens};
    DeviceBuf xL_dev(xL.data.size() * sizeof(float));
    DeviceBuf dyL_dev(dyL.data.size() * sizeof(float));
    DeviceBuf dwL_dev(dwL.data.size() * sizeof(float));

    std::size_t smallWs = 0;
    std::size_t largeWs = 0;
    ASSERT_EQ(miopenConvolutionBackwardWeightsGetWorkSpaceSize(
                  handle.handle, &dyS.desc, &xS.desc, conv.handle, &dwS.desc, &smallWs),
              miopenStatusSuccess);
    ASSERT_EQ(miopenConvolutionBackwardWeightsGetWorkSpaceSize(
                  handle.handle, &dyL.desc, &xL.desc, conv.handle, &dwL.desc, &largeWs),
              miopenStatusSuccess);
    if(largeWs <= smallWs)
        GTEST_SKIP() << "large shape workspace did not exceed small shape workspace on this device";

    DeviceBuf callerWsL(largeWs);
    ASSERT_EQ(miopenConvolutionBackwardWeights(handle.handle,
                                               &kOne,
                                               &dyL.desc,
                                               dyL_dev.ptr,
                                               &xL.desc,
                                               xL_dev.ptr,
                                               conv.handle,
                                               miopenConvolutionBwdWeightsAlgoGEMM,
                                               &kZero,
                                               &dwL.desc,
                                               dwL_dev.ptr,
                                               callerWsL.ptr,
                                               largeWs),
              miopenStatusSuccess);
    ASSERT_EQ(hipStreamSynchronize(stream.handle), hipSuccess);

    // Capturing large bwd_wrw with nullptr requires growing HandleState's buffer -> must reject
    // cleanly.
    ASSERT_EQ(hipStreamBeginCapture(stream.handle, hipStreamCaptureModeGlobal), hipSuccess);
    const miopenStatus_t status =
        miopenConvolutionBackwardWeights(handle.handle,
                                         &kOne,
                                         &dyL.desc,
                                         dyL_dev.ptr,
                                         &xL.desc,
                                         xL_dev.ptr,
                                         conv.handle,
                                         miopenConvolutionBwdWeightsAlgoGEMM,
                                         &kZero,
                                         &dwL.desc,
                                         dwL_dev.ptr,
                                         nullptr,
                                         0);
    OwnedGraph graph;
    const hipError_t end_err = hipStreamEndCapture(stream.handle, &graph.handle);
    EXPECT_EQ(status, miopenStatusUnsupportedOp);
    EXPECT_EQ(end_err, hipSuccess) << hipGetErrorString(end_err);
}

TEST_P(GPU_HipdnnCapture_FP32, TwoCapturesWithGrowthBetweenRetainsOldBufferWithoutCorruption)
{
    if(!ForwardingEnabled())
        GTEST_SKIP() << "wrapper capture guard applies only when forwarding is enabled";

    OwnedStream stream;
    ASSERT_EQ(hipStreamCreateWithFlags(&stream.handle, hipStreamNonBlocking), hipSuccess);
    Owned<miopenHandle_t, miopenDestroy> handle;
    ASSERT_EQ(miopenCreateWithStream(&handle.handle, stream.handle), miopenStatusSuccess);

    OwnedConvDescriptor conv;
    ASSERT_NO_FATAL_FAILURE(InitConvDescriptor(conv));

    tensor<float> xS{4, 16, 16, 16};
    tensor<float> dwS{32, 16, 3, 3};
    xS.generate([](auto...) { return 0.25f; });
    std::vector<std::size_t> dyS_lens;
    ASSERT_NO_FATAL_FAILURE(OutputLengths(conv.handle, xS, dwS, dyS_lens));
    tensor<float> dyS{dyS_lens};
    dyS.generate([](auto...) { return 0.5f; });

    tensor<float> xL{16, 64, 32, 32};
    tensor<float> dwL{64, 64, 3, 3};
    xL.generate([](auto...) { return 0.125f; });
    std::vector<std::size_t> dyL_lens;
    ASSERT_NO_FATAL_FAILURE(OutputLengths(conv.handle, xL, dwL, dyL_lens));
    tensor<float> dyL{dyL_lens};
    dyL.generate([](auto...) { return 0.25f; });

    std::size_t smallWs = 0;
    std::size_t largeWs = 0;
    ASSERT_EQ(miopenConvolutionBackwardWeightsGetWorkSpaceSize(
                  handle.handle, &dyS.desc, &xS.desc, conv.handle, &dwS.desc, &smallWs),
              miopenStatusSuccess);
    ASSERT_EQ(miopenConvolutionBackwardWeightsGetWorkSpaceSize(
                  handle.handle, &dyL.desc, &xL.desc, conv.handle, &dwL.desc, &largeWs),
              miopenStatusSuccess);

    DeviceBuf xS_dev(xS.data.size() * sizeof(float));
    DeviceBuf dyS_dev(dyS.data.size() * sizeof(float));
    DeviceBuf dwS_dev(dwS.data.size() * sizeof(float));
    DeviceBuf xL_dev(xL.data.size() * sizeof(float));
    DeviceBuf dyL_dev(dyL.data.size() * sizeof(float));
    DeviceBuf dwL_dev(dwL.data.size() * sizeof(float));
    ASSERT_EQ(
        hipMemcpy(
            xS_dev.ptr, xS.data.data(), xS.data.size() * sizeof(float), hipMemcpyHostToDevice),
        hipSuccess);
    ASSERT_EQ(
        hipMemcpy(
            dyS_dev.ptr, dyS.data.data(), dyS.data.size() * sizeof(float), hipMemcpyHostToDevice),
        hipSuccess);
    ASSERT_EQ(
        hipMemcpy(
            xL_dev.ptr, xL.data.data(), xL.data.size() * sizeof(float), hipMemcpyHostToDevice),
        hipSuccess);
    ASSERT_EQ(
        hipMemcpy(
            dyL_dev.ptr, dyL.data.data(), dyL.data.size() * sizeof(float), hipMemcpyHostToDevice),
        hipSuccess);

    // 1. Warm small shape with nullptr -> allocates handle buffer P1.
    ASSERT_EQ(miopenConvolutionBackwardWeights(handle.handle,
                                               &kOne,
                                               &dyS.desc,
                                               dyS_dev.ptr,
                                               &xS.desc,
                                               xS_dev.ptr,
                                               conv.handle,
                                               miopenConvolutionBwdWeightsAlgoGEMM,
                                               &kZero,
                                               &dwS.desc,
                                               dwS_dev.ptr,
                                               nullptr,
                                               0),
              miopenStatusSuccess);
    ASSERT_EQ(hipStreamSynchronize(stream.handle), hipSuccess);

    // 2. Capture Graph A (pins P1).
    ASSERT_EQ(hipStreamBeginCapture(stream.handle, hipStreamCaptureModeGlobal), hipSuccess);
    ASSERT_EQ(miopenConvolutionBackwardWeights(handle.handle,
                                               &kOne,
                                               &dyS.desc,
                                               dyS_dev.ptr,
                                               &xS.desc,
                                               xS_dev.ptr,
                                               conv.handle,
                                               miopenConvolutionBwdWeightsAlgoGEMM,
                                               &kZero,
                                               &dwS.desc,
                                               dwS_dev.ptr,
                                               nullptr,
                                               0),
              miopenStatusSuccess);
    OwnedGraph graphA;
    ASSERT_EQ(hipStreamEndCapture(stream.handle, &graphA.handle), hipSuccess);
    OwnedGraphExec execA;
    ASSERT_EQ(hipGraphInstantiate(&execA.handle, graphA.handle, nullptr, nullptr, 0), hipSuccess);

    // 3. Outside capture: run large shape -> grows buffer to P2; P1 must be retained, not freed.
    ASSERT_EQ(miopenConvolutionBackwardWeights(handle.handle,
                                               &kOne,
                                               &dyL.desc,
                                               dyL_dev.ptr,
                                               &xL.desc,
                                               xL_dev.ptr,
                                               conv.handle,
                                               miopenConvolutionBwdWeightsAlgoGEMM,
                                               &kZero,
                                               &dwL.desc,
                                               dwL_dev.ptr,
                                               nullptr,
                                               0),
              miopenStatusSuccess);
    ASSERT_EQ(hipStreamSynchronize(stream.handle), hipSuccess);

    // 4. Allocate canary buffers of size smallWs filled with 0xA5; if P1 was freed, HIP reuses it
    // here.
    const size_t canaryBytes = smallWs > 0 ? smallWs : 702464;
    std::vector<std::unique_ptr<DeviceBuf>> canaries;
    for(int i = 0; i < 8; ++i)
    {
        auto buf = std::make_unique<DeviceBuf>(canaryBytes);
        ASSERT_EQ(hipMemset(buf->ptr, 0xA5, canaryBytes), hipSuccess);
        canaries.push_back(std::move(buf));
    }
    ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);

    // 5. Capture Graph B (pins P2).
    ASSERT_EQ(hipStreamBeginCapture(stream.handle, hipStreamCaptureModeGlobal), hipSuccess);
    ASSERT_EQ(miopenConvolutionBackwardWeights(handle.handle,
                                               &kOne,
                                               &dyL.desc,
                                               dyL_dev.ptr,
                                               &xL.desc,
                                               xL_dev.ptr,
                                               conv.handle,
                                               miopenConvolutionBwdWeightsAlgoGEMM,
                                               &kZero,
                                               &dwL.desc,
                                               dwL_dev.ptr,
                                               nullptr,
                                               0),
              miopenStatusSuccess);
    OwnedGraph graphB;
    ASSERT_EQ(hipStreamEndCapture(stream.handle, &graphB.handle), hipSuccess);
    OwnedGraphExec execB;
    ASSERT_EQ(hipGraphInstantiate(&execB.handle, graphB.handle, nullptr, nullptr, 0), hipSuccess);

    // 6. Replay BOTH Graph A and Graph B and verify outputs + zero canary corruption.
    ASSERT_EQ(hipMemset(dwS_dev.ptr, 0, dwS.data.size() * sizeof(float)), hipSuccess);
    ASSERT_EQ(hipMemset(dwL_dev.ptr, 0, dwL.data.size() * sizeof(float)), hipSuccess);
    ASSERT_EQ(hipGraphLaunch(execA.handle, stream.handle), hipSuccess);
    ASSERT_EQ(hipGraphLaunch(execB.handle, stream.handle), hipSuccess);
    ASSERT_EQ(hipStreamSynchronize(stream.handle), hipSuccess);

    ASSERT_EQ(
        hipMemcpy(
            dwS.data.data(), dwS_dev.ptr, dwS.data.size() * sizeof(float), hipMemcpyDeviceToHost),
        hipSuccess);
    ASSERT_EQ(
        hipMemcpy(
            dwL.data.data(), dwL_dev.ptr, dwL.data.size() * sizeof(float), hipMemcpyDeviceToHost),
        hipSuccess);
    CheckMatchesCpuBackwardWeights(xS, dwS, dyS);
    CheckMatchesCpuBackwardWeights(xL, dwL, dyL);

    std::vector<uint8_t> canaryHost(canaryBytes);
    for(size_t i = 0; i < canaries.size(); ++i)
    {
        ASSERT_EQ(
            hipMemcpy(canaryHost.data(), canaries[i]->ptr, canaryBytes, hipMemcpyDeviceToHost),
            hipSuccess);
        for(size_t b = 0; b < canaryBytes; ++b)
        {
            ASSERT_EQ(canaryHost[b], uint8_t{0xA5})
                << "canary[" << i << "] corrupted at byte " << b << " (captured P1 was freed!)";
        }
    }
}

TEST_P(GPU_HipdnnCapture_FP32, BatchNormScratchPathsColdRejectedAndWarmedCaptureAndReplay)
{
    if(!ForwardingEnabled())
        GTEST_SKIP() << "wrapper capture guard applies only when forwarding is enabled";

    OwnedStream stream;
    ASSERT_EQ(hipStreamCreateWithFlags(&stream.handle, hipStreamNonBlocking), hipSuccess);
    Owned<miopenHandle_t, miopenDestroy> handle;
    ASSERT_EQ(miopenCreateWithStream(&handle.handle, stream.handle), miopenStatusSuccess);

    tensor<float> x{2, 8, 8, 8};
    tensor<float> y_train{2, 8, 8, 8};
    tensor<float> y_infer{2, 8, 8, 8};
    tensor<float> dy{2, 8, 8, 8};
    tensor<float> dx{2, 8, 8, 8};
    tensor<float> scale{1, 8, 1, 1};
    tensor<float> bias{1, 8, 1, 1};
    tensor<float> dscale{1, 8, 1, 1};
    tensor<float> dbias{1, 8, 1, 1};
    for(size_t i = 0; i < x.data.size(); ++i)
    {
        x.data[i]  = 0.1f * static_cast<float>(static_cast<int>(i % 19) - 9);
        dy.data[i] = 0.1f * static_cast<float>(static_cast<int>((i * 7 + 3) % 17) - 8);
    }
    for(size_t i = 0; i < scale.data.size(); ++i)
    {
        scale.data[i] = 1.0f + 0.1f * static_cast<float>(i);
        bias.data[i]  = -0.25f + 0.08f * static_cast<float>(i);
    }

    DeviceBuf x_dev(x.data.size() * sizeof(float));
    DeviceBuf y_train_dev(y_train.data.size() * sizeof(float));
    DeviceBuf y_infer_dev(y_infer.data.size() * sizeof(float));
    DeviceBuf dy_dev(dy.data.size() * sizeof(float));
    DeviceBuf dx_dev(dx.data.size() * sizeof(float));
    DeviceBuf scale_dev(scale.data.size() * sizeof(float));
    DeviceBuf bias_dev(bias.data.size() * sizeof(float));
    DeviceBuf dscale_dev(dscale.data.size() * sizeof(float));
    DeviceBuf dbias_dev(dbias.data.size() * sizeof(float));
    ASSERT_EQ(
        hipMemcpy(x_dev.ptr, x.data.data(), x.data.size() * sizeof(float), hipMemcpyHostToDevice),
        hipSuccess);
    ASSERT_EQ(
        hipMemcpy(
            dy_dev.ptr, dy.data.data(), dy.data.size() * sizeof(float), hipMemcpyHostToDevice),
        hipSuccess);
    ASSERT_EQ(hipMemcpy(scale_dev.ptr,
                        scale.data.data(),
                        scale.data.size() * sizeof(float),
                        hipMemcpyHostToDevice),
              hipSuccess);
    ASSERT_EQ(hipMemcpy(bias_dev.ptr,
                        bias.data.data(),
                        bias.data.size() * sizeof(float),
                        hipMemcpyHostToDevice),
              hipSuccess);

    float alpha = 1.0f;
    float beta  = 0.0f;

    // 1. Cold BN training without saved stats (GraphScratch path) -> rejected cleanly.
    ASSERT_EQ(hipStreamBeginCapture(stream.handle, hipStreamCaptureModeGlobal), hipSuccess);
    const miopenStatus_t cold_train = miopenBatchNormalizationForwardTraining(handle.handle,
                                                                              miopenBNSpatial,
                                                                              &alpha,
                                                                              &beta,
                                                                              &x.desc,
                                                                              x_dev.ptr,
                                                                              &y_train.desc,
                                                                              y_train_dev.ptr,
                                                                              &scale.desc,
                                                                              scale_dev.ptr,
                                                                              bias_dev.ptr,
                                                                              0.1,
                                                                              nullptr,
                                                                              nullptr,
                                                                              1e-5,
                                                                              nullptr,
                                                                              nullptr);
    OwnedGraph cold_graph;
    ASSERT_EQ(hipStreamEndCapture(stream.handle, &cold_graph.handle), hipSuccess);
    EXPECT_EQ(cold_train, miopenStatusUnsupportedOp);

    // 2. Warm BN training without saved stats, BN inference without estimates, and
    //    BN backward without saved stats at non-default epsilon (RunCachedGraphs multi-step
    //    scratch).
    ASSERT_EQ(miopenBatchNormalizationForwardTraining(handle.handle,
                                                      miopenBNSpatial,
                                                      &alpha,
                                                      &beta,
                                                      &x.desc,
                                                      x_dev.ptr,
                                                      &y_train.desc,
                                                      y_train_dev.ptr,
                                                      &scale.desc,
                                                      scale_dev.ptr,
                                                      bias_dev.ptr,
                                                      0.1,
                                                      nullptr,
                                                      nullptr,
                                                      1e-5,
                                                      nullptr,
                                                      nullptr),
              miopenStatusSuccess);
    ASSERT_EQ(miopenBatchNormalizationForwardInference(handle.handle,
                                                       miopenBNSpatial,
                                                       &alpha,
                                                       &beta,
                                                       &x.desc,
                                                       x_dev.ptr,
                                                       &y_infer.desc,
                                                       y_infer_dev.ptr,
                                                       &scale.desc,
                                                       scale_dev.ptr,
                                                       bias_dev.ptr,
                                                       nullptr,
                                                       nullptr,
                                                       1e-5),
              miopenStatusSuccess);
    ASSERT_EQ(miopenBatchNormalizationBackward(handle.handle,
                                               miopenBNSpatial,
                                               &alpha,
                                               &beta,
                                               &alpha,
                                               &beta,
                                               &x.desc,
                                               x_dev.ptr,
                                               &dy.desc,
                                               dy_dev.ptr,
                                               &dx.desc,
                                               dx_dev.ptr,
                                               &scale.desc,
                                               scale_dev.ptr,
                                               dscale_dev.ptr,
                                               dbias_dev.ptr,
                                               1e-3,
                                               nullptr,
                                               nullptr),
              miopenStatusSuccess);
    ASSERT_EQ(hipStreamSynchronize(stream.handle), hipSuccess);

    std::vector<float> ref_y_train(y_train.data.size());
    std::vector<float> ref_y_infer(y_infer.data.size());
    std::vector<float> ref_dx(dx.data.size());
    std::vector<float> ref_dscale(dscale.data.size());
    std::vector<float> ref_dbias(dbias.data.size());
    ASSERT_EQ(hipMemcpy(ref_y_train.data(),
                        y_train_dev.ptr,
                        ref_y_train.size() * sizeof(float),
                        hipMemcpyDeviceToHost),
              hipSuccess);
    ASSERT_EQ(hipMemcpy(ref_y_infer.data(),
                        y_infer_dev.ptr,
                        ref_y_infer.size() * sizeof(float),
                        hipMemcpyDeviceToHost),
              hipSuccess);
    ASSERT_EQ(
        hipMemcpy(ref_dx.data(), dx_dev.ptr, ref_dx.size() * sizeof(float), hipMemcpyDeviceToHost),
        hipSuccess);
    ASSERT_EQ(hipMemcpy(ref_dscale.data(),
                        dscale_dev.ptr,
                        ref_dscale.size() * sizeof(float),
                        hipMemcpyDeviceToHost),
              hipSuccess);
    ASSERT_EQ(hipMemcpy(ref_dbias.data(),
                        dbias_dev.ptr,
                        ref_dbias.size() * sizeof(float),
                        hipMemcpyDeviceToHost),
              hipSuccess);
    ASSERT_GT(MaxAbs(ref_y_train), 1e-2f);
    ASSERT_GT(MaxAbs(ref_y_infer), 1e-2f);
    ASSERT_GT(MaxAbs(ref_dx), 1e-2f);
    ASSERT_GT(MaxAbs(ref_dscale), 1e-2f);
    ASSERT_GT(MaxAbs(ref_dbias), 1e-2f);

    // 3. Capture all three warmed BN scratch calls into distinct output buffers and replay.
    ASSERT_EQ(hipMemset(y_train_dev.ptr, 0, y_train.data.size() * sizeof(float)), hipSuccess);
    ASSERT_EQ(hipMemset(y_infer_dev.ptr, 0, y_infer.data.size() * sizeof(float)), hipSuccess);
    ASSERT_EQ(hipMemset(dx_dev.ptr, 0, dx.data.size() * sizeof(float)), hipSuccess);
    ASSERT_EQ(hipMemset(dscale_dev.ptr, 0, dscale.data.size() * sizeof(float)), hipSuccess);
    ASSERT_EQ(hipMemset(dbias_dev.ptr, 0, dbias.data.size() * sizeof(float)), hipSuccess);
    ASSERT_EQ(hipStreamBeginCapture(stream.handle, hipStreamCaptureModeGlobal), hipSuccess);
    ASSERT_EQ(miopenBatchNormalizationForwardTraining(handle.handle,
                                                      miopenBNSpatial,
                                                      &alpha,
                                                      &beta,
                                                      &x.desc,
                                                      x_dev.ptr,
                                                      &y_train.desc,
                                                      y_train_dev.ptr,
                                                      &scale.desc,
                                                      scale_dev.ptr,
                                                      bias_dev.ptr,
                                                      0.1,
                                                      nullptr,
                                                      nullptr,
                                                      1e-5,
                                                      nullptr,
                                                      nullptr),
              miopenStatusSuccess);
    ASSERT_EQ(miopenBatchNormalizationForwardInference(handle.handle,
                                                       miopenBNSpatial,
                                                       &alpha,
                                                       &beta,
                                                       &x.desc,
                                                       x_dev.ptr,
                                                       &y_infer.desc,
                                                       y_infer_dev.ptr,
                                                       &scale.desc,
                                                       scale_dev.ptr,
                                                       bias_dev.ptr,
                                                       nullptr,
                                                       nullptr,
                                                       1e-5),
              miopenStatusSuccess);
    ASSERT_EQ(miopenBatchNormalizationBackward(handle.handle,
                                               miopenBNSpatial,
                                               &alpha,
                                               &beta,
                                               &alpha,
                                               &beta,
                                               &x.desc,
                                               x_dev.ptr,
                                               &dy.desc,
                                               dy_dev.ptr,
                                               &dx.desc,
                                               dx_dev.ptr,
                                               &scale.desc,
                                               scale_dev.ptr,
                                               dscale_dev.ptr,
                                               dbias_dev.ptr,
                                               1e-3,
                                               nullptr,
                                               nullptr),
              miopenStatusSuccess);
    OwnedGraph bn_graph;
    ASSERT_EQ(hipStreamEndCapture(stream.handle, &bn_graph.handle), hipSuccess);
    OwnedGraphExec bn_exec;
    ASSERT_EQ(hipGraphInstantiate(&bn_exec.handle, bn_graph.handle, nullptr, nullptr, 0),
              hipSuccess);
    ASSERT_EQ(hipGraphLaunch(bn_exec.handle, stream.handle), hipSuccess);
    ASSERT_EQ(hipStreamSynchronize(stream.handle), hipSuccess);

    std::vector<float> got_y_train(y_train.data.size());
    std::vector<float> got_y_infer(y_infer.data.size());
    std::vector<float> got_dx(dx.data.size());
    std::vector<float> got_dscale(dscale.data.size());
    std::vector<float> got_dbias(dbias.data.size());
    ASSERT_EQ(hipMemcpy(got_y_train.data(),
                        y_train_dev.ptr,
                        got_y_train.size() * sizeof(float),
                        hipMemcpyDeviceToHost),
              hipSuccess);
    ASSERT_EQ(hipMemcpy(got_y_infer.data(),
                        y_infer_dev.ptr,
                        got_y_infer.size() * sizeof(float),
                        hipMemcpyDeviceToHost),
              hipSuccess);
    ASSERT_EQ(
        hipMemcpy(got_dx.data(), dx_dev.ptr, got_dx.size() * sizeof(float), hipMemcpyDeviceToHost),
        hipSuccess);
    ASSERT_EQ(hipMemcpy(got_dscale.data(),
                        dscale_dev.ptr,
                        got_dscale.size() * sizeof(float),
                        hipMemcpyDeviceToHost),
              hipSuccess);
    ASSERT_EQ(hipMemcpy(got_dbias.data(),
                        dbias_dev.ptr,
                        got_dbias.size() * sizeof(float),
                        hipMemcpyDeviceToHost),
              hipSuccess);
    for(size_t i = 0; i < ref_y_train.size(); ++i)
        EXPECT_NEAR(got_y_train[i], ref_y_train[i], 1e-4f);
    for(size_t i = 0; i < ref_y_infer.size(); ++i)
        EXPECT_NEAR(got_y_infer[i], ref_y_infer[i], 1e-4f);
    for(size_t i = 0; i < ref_dx.size(); ++i)
        EXPECT_NEAR(got_dx[i], ref_dx[i], 1e-4f);
    for(size_t i = 0; i < ref_dscale.size(); ++i)
        EXPECT_NEAR(got_dscale[i], ref_dscale[i], 1e-4f);
    for(size_t i = 0; i < ref_dbias.size(); ++i)
        EXPECT_NEAR(got_dbias[i], ref_dbias[i], 1e-4f);
}

TEST_P(GPU_HipdnnCapture_FP32, NonScratchBatchNormCaptureAndReplay)
{
    if(!ForwardingEnabled())
        GTEST_SKIP() << "wrapper capture guard applies only when forwarding is enabled";

    OwnedStream stream;
    ASSERT_EQ(hipStreamCreateWithFlags(&stream.handle, hipStreamNonBlocking), hipSuccess);
    Owned<miopenHandle_t, miopenDestroy> handle;
    ASSERT_EQ(miopenCreateWithStream(&handle.handle, stream.handle), miopenStatusSuccess);

    tensor<float> x{2, 8, 8, 8};
    tensor<float> y_train{2, 8, 8, 8};
    tensor<float> y_infer{2, 8, 8, 8};
    tensor<float> dy{2, 8, 8, 8};
    tensor<float> dx{2, 8, 8, 8};
    tensor<float> scale{1, 8, 1, 1};
    tensor<float> bias{1, 8, 1, 1};
    tensor<float> running_mean{1, 8, 1, 1};
    tensor<float> running_var{1, 8, 1, 1};
    tensor<float> saved_mean{1, 8, 1, 1};
    tensor<float> saved_inv_var{1, 8, 1, 1};
    tensor<float> dscale{1, 8, 1, 1};
    tensor<float> dbias{1, 8, 1, 1};
    for(size_t i = 0; i < x.data.size(); ++i)
    {
        x.data[i]  = 0.1f * static_cast<float>(static_cast<int>(i % 19) - 9);
        dy.data[i] = 0.1f * static_cast<float>(static_cast<int>((i * 5 + 1) % 17) - 8);
    }
    for(size_t i = 0; i < scale.data.size(); ++i)
    {
        scale.data[i]        = 1.0f + 0.1f * static_cast<float>(i);
        bias.data[i]         = -0.2f + 0.07f * static_cast<float>(i);
        running_mean.data[i] = 0.05f * static_cast<float>(i);
        running_var.data[i]  = 1.0f;
    }

    DeviceBuf x_dev(x.data.size() * sizeof(float));
    DeviceBuf y_train_dev(y_train.data.size() * sizeof(float));
    DeviceBuf y_infer_dev(y_infer.data.size() * sizeof(float));
    DeviceBuf dy_dev(dy.data.size() * sizeof(float));
    DeviceBuf dx_dev(dx.data.size() * sizeof(float));
    DeviceBuf scale_dev(scale.data.size() * sizeof(float));
    DeviceBuf bias_dev(bias.data.size() * sizeof(float));
    DeviceBuf running_mean_dev(running_mean.data.size() * sizeof(float));
    DeviceBuf running_var_dev(running_var.data.size() * sizeof(float));
    DeviceBuf saved_mean_dev(saved_mean.data.size() * sizeof(float));
    DeviceBuf saved_inv_var_dev(saved_inv_var.data.size() * sizeof(float));
    DeviceBuf dscale_dev(dscale.data.size() * sizeof(float));
    DeviceBuf dbias_dev(dbias.data.size() * sizeof(float));
    ASSERT_EQ(
        hipMemcpy(x_dev.ptr, x.data.data(), x.data.size() * sizeof(float), hipMemcpyHostToDevice),
        hipSuccess);
    ASSERT_EQ(
        hipMemcpy(
            dy_dev.ptr, dy.data.data(), dy.data.size() * sizeof(float), hipMemcpyHostToDevice),
        hipSuccess);
    ASSERT_EQ(hipMemcpy(scale_dev.ptr,
                        scale.data.data(),
                        scale.data.size() * sizeof(float),
                        hipMemcpyHostToDevice),
              hipSuccess);
    ASSERT_EQ(hipMemcpy(bias_dev.ptr,
                        bias.data.data(),
                        bias.data.size() * sizeof(float),
                        hipMemcpyHostToDevice),
              hipSuccess);
    ASSERT_EQ(hipMemcpy(running_mean_dev.ptr,
                        running_mean.data.data(),
                        running_mean.data.size() * sizeof(float),
                        hipMemcpyHostToDevice),
              hipSuccess);
    ASSERT_EQ(hipMemcpy(running_var_dev.ptr,
                        running_var.data.data(),
                        running_var.data.size() * sizeof(float),
                        hipMemcpyHostToDevice),
              hipSuccess);

    float alpha = 1.0f;
    float beta  = 0.0f;

    auto run_sequence = [&]() {
        ASSERT_EQ(miopenBatchNormalizationForwardTraining(handle.handle,
                                                          miopenBNSpatial,
                                                          &alpha,
                                                          &beta,
                                                          &x.desc,
                                                          x_dev.ptr,
                                                          &y_train.desc,
                                                          y_train_dev.ptr,
                                                          &scale.desc,
                                                          scale_dev.ptr,
                                                          bias_dev.ptr,
                                                          0.1,
                                                          running_mean_dev.ptr,
                                                          running_var_dev.ptr,
                                                          1e-5,
                                                          saved_mean_dev.ptr,
                                                          saved_inv_var_dev.ptr),
                  miopenStatusSuccess);
        ASSERT_EQ(miopenBatchNormalizationForwardInference(handle.handle,
                                                           miopenBNSpatial,
                                                           &alpha,
                                                           &beta,
                                                           &x.desc,
                                                           x_dev.ptr,
                                                           &y_infer.desc,
                                                           y_infer_dev.ptr,
                                                           &scale.desc,
                                                           scale_dev.ptr,
                                                           bias_dev.ptr,
                                                           running_mean_dev.ptr,
                                                           running_var_dev.ptr,
                                                           1e-5),
                  miopenStatusSuccess);
        ASSERT_EQ(miopenBatchNormalizationBackward(handle.handle,
                                                   miopenBNSpatial,
                                                   &alpha,
                                                   &beta,
                                                   &alpha,
                                                   &beta,
                                                   &x.desc,
                                                   x_dev.ptr,
                                                   &dy.desc,
                                                   dy_dev.ptr,
                                                   &dx.desc,
                                                   dx_dev.ptr,
                                                   &scale.desc,
                                                   scale_dev.ptr,
                                                   dscale_dev.ptr,
                                                   dbias_dev.ptr,
                                                   1e-5,
                                                   saved_mean_dev.ptr,
                                                   saved_inv_var_dev.ptr),
                  miopenStatusSuccess);
    };

    ASSERT_NO_FATAL_FAILURE(run_sequence());
    ASSERT_EQ(hipStreamSynchronize(stream.handle), hipSuccess);

    std::vector<float> ref_y_train(y_train.data.size());
    std::vector<float> ref_y_infer(y_infer.data.size());
    std::vector<float> ref_dx(dx.data.size());
    std::vector<float> ref_dscale(dscale.data.size());
    std::vector<float> ref_dbias(dbias.data.size());
    ASSERT_EQ(hipMemcpy(ref_y_train.data(),
                        y_train_dev.ptr,
                        ref_y_train.size() * sizeof(float),
                        hipMemcpyDeviceToHost),
              hipSuccess);
    ASSERT_EQ(hipMemcpy(ref_y_infer.data(),
                        y_infer_dev.ptr,
                        ref_y_infer.size() * sizeof(float),
                        hipMemcpyDeviceToHost),
              hipSuccess);
    ASSERT_EQ(
        hipMemcpy(ref_dx.data(), dx_dev.ptr, ref_dx.size() * sizeof(float), hipMemcpyDeviceToHost),
        hipSuccess);
    ASSERT_EQ(hipMemcpy(ref_dscale.data(),
                        dscale_dev.ptr,
                        ref_dscale.size() * sizeof(float),
                        hipMemcpyDeviceToHost),
              hipSuccess);
    ASSERT_EQ(hipMemcpy(ref_dbias.data(),
                        dbias_dev.ptr,
                        ref_dbias.size() * sizeof(float),
                        hipMemcpyDeviceToHost),
              hipSuccess);
    ASSERT_GT(MaxAbs(ref_y_train), 1e-2f);
    ASSERT_GT(MaxAbs(ref_y_infer), 1e-2f);
    ASSERT_GT(MaxAbs(ref_dx), 1e-2f);
    ASSERT_GT(MaxAbs(ref_dscale), 1e-2f);
    ASSERT_GT(MaxAbs(ref_dbias), 1e-2f);

    // Restore running stats and zero outputs before capture + replay.
    ASSERT_EQ(hipMemcpy(running_mean_dev.ptr,
                        running_mean.data.data(),
                        running_mean.data.size() * sizeof(float),
                        hipMemcpyHostToDevice),
              hipSuccess);
    ASSERT_EQ(hipMemcpy(running_var_dev.ptr,
                        running_var.data.data(),
                        running_var.data.size() * sizeof(float),
                        hipMemcpyHostToDevice),
              hipSuccess);
    ASSERT_EQ(hipMemset(y_train_dev.ptr, 0, y_train.data.size() * sizeof(float)), hipSuccess);
    ASSERT_EQ(hipMemset(y_infer_dev.ptr, 0, y_infer.data.size() * sizeof(float)), hipSuccess);
    ASSERT_EQ(hipMemset(dx_dev.ptr, 0, dx.data.size() * sizeof(float)), hipSuccess);
    ASSERT_EQ(hipMemset(dscale_dev.ptr, 0, dscale.data.size() * sizeof(float)), hipSuccess);
    ASSERT_EQ(hipMemset(dbias_dev.ptr, 0, dbias.data.size() * sizeof(float)), hipSuccess);

    ASSERT_EQ(hipStreamBeginCapture(stream.handle, hipStreamCaptureModeGlobal), hipSuccess);
    ASSERT_NO_FATAL_FAILURE(run_sequence());
    OwnedGraph graph;
    ASSERT_EQ(hipStreamEndCapture(stream.handle, &graph.handle), hipSuccess);
    OwnedGraphExec exec;
    ASSERT_EQ(hipGraphInstantiate(&exec.handle, graph.handle, nullptr, nullptr, 0), hipSuccess);
    ASSERT_EQ(hipGraphLaunch(exec.handle, stream.handle), hipSuccess);
    ASSERT_EQ(hipStreamSynchronize(stream.handle), hipSuccess);

    std::vector<float> got_y_train(y_train.data.size());
    std::vector<float> got_y_infer(y_infer.data.size());
    std::vector<float> got_dx(dx.data.size());
    std::vector<float> got_dscale(dscale.data.size());
    std::vector<float> got_dbias(dbias.data.size());
    ASSERT_EQ(hipMemcpy(got_y_train.data(),
                        y_train_dev.ptr,
                        got_y_train.size() * sizeof(float),
                        hipMemcpyDeviceToHost),
              hipSuccess);
    ASSERT_EQ(hipMemcpy(got_y_infer.data(),
                        y_infer_dev.ptr,
                        got_y_infer.size() * sizeof(float),
                        hipMemcpyDeviceToHost),
              hipSuccess);
    ASSERT_EQ(
        hipMemcpy(got_dx.data(), dx_dev.ptr, got_dx.size() * sizeof(float), hipMemcpyDeviceToHost),
        hipSuccess);
    ASSERT_EQ(hipMemcpy(got_dscale.data(),
                        dscale_dev.ptr,
                        got_dscale.size() * sizeof(float),
                        hipMemcpyDeviceToHost),
              hipSuccess);
    ASSERT_EQ(hipMemcpy(got_dbias.data(),
                        dbias_dev.ptr,
                        got_dbias.size() * sizeof(float),
                        hipMemcpyDeviceToHost),
              hipSuccess);
    for(size_t i = 0; i < ref_y_train.size(); ++i)
        EXPECT_NEAR(got_y_train[i], ref_y_train[i], 1e-4f);
    for(size_t i = 0; i < ref_y_infer.size(); ++i)
        EXPECT_NEAR(got_y_infer[i], ref_y_infer[i], 1e-4f);
    for(size_t i = 0; i < ref_dx.size(); ++i)
        EXPECT_NEAR(got_dx[i], ref_dx[i], 1e-4f);
    for(size_t i = 0; i < ref_dscale.size(); ++i)
        EXPECT_NEAR(got_dscale[i], ref_dscale[i], 1e-4f);
    for(size_t i = 0; i < ref_dbias.size(); ++i)
        EXPECT_NEAR(got_dbias[i], ref_dbias[i], 1e-4f);
}

TEST_P(GPU_HipdnnCapture_FP32, WarmedConvBackwardDataAndFp16ConvCaptureAndReplay)
{
    if(!ForwardingEnabled())
        GTEST_SKIP() << "wrapper capture guard applies only when forwarding is enabled";

    OwnedStream stream;
    ASSERT_EQ(hipStreamCreateWithFlags(&stream.handle, hipStreamNonBlocking), hipSuccess);
    Owned<miopenHandle_t, miopenDestroy> handle;
    ASSERT_EQ(miopenCreateWithStream(&handle.handle, stream.handle), miopenStatusSuccess);

    // 1. FP32 ConvolutionBackwardData capture + replay.
    tensor<float> dx{2, 8, 8, 8};
    tensor<float> w{16, 8, 3, 3};
    w.generate(tensor_elem_gen_integer{13});
    OwnedConvDescriptor conv;
    ASSERT_NO_FATAL_FAILURE(InitConvDescriptor(conv));
    std::vector<std::size_t> dy_lengths;
    ASSERT_NO_FATAL_FAILURE(OutputLengths(conv.handle, dx, w, dy_lengths));
    tensor<float> dy{dy_lengths};
    dy.generate(tensor_elem_gen_integer{17});

    DeviceBuf dx_dev(dx.data.size() * sizeof(float));
    DeviceBuf w_dev(w.data.size() * sizeof(float));
    DeviceBuf dy_dev(dy.data.size() * sizeof(float));
    ASSERT_EQ(
        hipMemcpy(w_dev.ptr, w.data.data(), w.data.size() * sizeof(float), hipMemcpyHostToDevice),
        hipSuccess);
    ASSERT_EQ(
        hipMemcpy(
            dy_dev.ptr, dy.data.data(), dy.data.size() * sizeof(float), hipMemcpyHostToDevice),
        hipSuccess);

    ASSERT_EQ(miopenConvolutionBackwardData(handle.handle,
                                            &kOne,
                                            &dy.desc,
                                            dy_dev.ptr,
                                            &w.desc,
                                            w_dev.ptr,
                                            conv.handle,
                                            miopenConvolutionBwdDataAlgoGEMM,
                                            &kZero,
                                            &dx.desc,
                                            dx_dev.ptr,
                                            nullptr,
                                            0),
              miopenStatusSuccess);
    ASSERT_EQ(hipStreamSynchronize(stream.handle), hipSuccess);

    ASSERT_EQ(hipMemset(dx_dev.ptr, 0, dx.data.size() * sizeof(float)), hipSuccess);
    ASSERT_EQ(hipStreamBeginCapture(stream.handle, hipStreamCaptureModeGlobal), hipSuccess);
    ASSERT_EQ(miopenConvolutionBackwardData(handle.handle,
                                            &kOne,
                                            &dy.desc,
                                            dy_dev.ptr,
                                            &w.desc,
                                            w_dev.ptr,
                                            conv.handle,
                                            miopenConvolutionBwdDataAlgoGEMM,
                                            &kZero,
                                            &dx.desc,
                                            dx_dev.ptr,
                                            nullptr,
                                            0),
              miopenStatusSuccess);
    OwnedGraph bwd_graph;
    ASSERT_EQ(hipStreamEndCapture(stream.handle, &bwd_graph.handle), hipSuccess);
    OwnedGraphExec bwd_exec;
    ASSERT_EQ(hipGraphInstantiate(&bwd_exec.handle, bwd_graph.handle, nullptr, nullptr, 0),
              hipSuccess);
    ASSERT_EQ(hipGraphLaunch(bwd_exec.handle, stream.handle), hipSuccess);
    ASSERT_EQ(hipStreamSynchronize(stream.handle), hipSuccess);

    ASSERT_EQ(
        hipMemcpy(
            dx.data.data(), dx_dev.ptr, dx.data.size() * sizeof(float), hipMemcpyDeviceToHost),
        hipSuccess);
    CheckMatchesCpuBackwardData(dx, w, dy);

    // 2. FP16 ConvolutionForward capture + replay.
    tensor<half_float::half> x16{2, 8, 8, 8};
    tensor<half_float::half> w16{16, 8, 3, 3};
    for(size_t i = 0; i < x16.data.size(); ++i)
        x16.data[i] = half_float::half(0.25f * static_cast<float>(static_cast<int>(i % 7) - 3));
    for(size_t i = 0; i < w16.data.size(); ++i)
        w16.data[i] = half_float::half(0.25f * static_cast<float>(static_cast<int>(i % 5) - 2));
    std::vector<std::size_t> y16_lengths;
    ASSERT_NO_FATAL_FAILURE(OutputLengths(conv.handle, x16, w16, y16_lengths));
    tensor<half_float::half> y16{y16_lengths};

    DeviceBuf x16_dev(x16.data.size() * sizeof(half_float::half));
    DeviceBuf w16_dev(w16.data.size() * sizeof(half_float::half));
    DeviceBuf y16_dev(y16.data.size() * sizeof(half_float::half));
    ASSERT_EQ(hipMemcpy(x16_dev.ptr,
                        x16.data.data(),
                        x16.data.size() * sizeof(half_float::half),
                        hipMemcpyHostToDevice),
              hipSuccess);
    ASSERT_EQ(hipMemcpy(w16_dev.ptr,
                        w16.data.data(),
                        w16.data.size() * sizeof(half_float::half),
                        hipMemcpyHostToDevice),
              hipSuccess);

    ASSERT_EQ(miopenConvolutionForward(handle.handle,
                                       &kOne,
                                       &x16.desc,
                                       x16_dev.ptr,
                                       &w16.desc,
                                       w16_dev.ptr,
                                       conv.handle,
                                       miopenConvolutionFwdAlgoGEMM,
                                       &kZero,
                                       &y16.desc,
                                       y16_dev.ptr,
                                       nullptr,
                                       0),
              miopenStatusSuccess);
    ASSERT_EQ(hipStreamSynchronize(stream.handle), hipSuccess);

    ASSERT_EQ(hipMemset(y16_dev.ptr, 0, y16.data.size() * sizeof(half_float::half)), hipSuccess);
    ASSERT_EQ(hipStreamBeginCapture(stream.handle, hipStreamCaptureModeGlobal), hipSuccess);
    ASSERT_EQ(miopenConvolutionForward(handle.handle,
                                       &kOne,
                                       &x16.desc,
                                       x16_dev.ptr,
                                       &w16.desc,
                                       w16_dev.ptr,
                                       conv.handle,
                                       miopenConvolutionFwdAlgoGEMM,
                                       &kZero,
                                       &y16.desc,
                                       y16_dev.ptr,
                                       nullptr,
                                       0),
              miopenStatusSuccess);
    OwnedGraph fp16_graph;
    ASSERT_EQ(hipStreamEndCapture(stream.handle, &fp16_graph.handle), hipSuccess);
    OwnedGraphExec fp16_exec;
    ASSERT_EQ(hipGraphInstantiate(&fp16_exec.handle, fp16_graph.handle, nullptr, nullptr, 0),
              hipSuccess);
    ASSERT_EQ(hipGraphLaunch(fp16_exec.handle, stream.handle), hipSuccess);
    ASSERT_EQ(hipStreamSynchronize(stream.handle), hipSuccess);

    ASSERT_EQ(hipMemcpy(y16.data.data(),
                        y16_dev.ptr,
                        y16.data.size() * sizeof(half_float::half),
                        hipMemcpyDeviceToHost),
              hipSuccess);
    CheckMatchesCpuReference(x16, w16, y16);
}

TEST_P(GPU_HipdnnCapture_FP32, MultiStreamCaptureAndReplayOnSharedHandle)
{
    if(!ForwardingEnabled())
        GTEST_SKIP() << "wrapper capture guard applies only when forwarding is enabled";

    OwnedStream s1;
    OwnedStream s2;
    ASSERT_EQ(hipStreamCreateWithFlags(&s1.handle, hipStreamNonBlocking), hipSuccess);
    ASSERT_EQ(hipStreamCreateWithFlags(&s2.handle, hipStreamNonBlocking), hipSuccess);
    Owned<miopenHandle_t, miopenDestroy> handle;
    ASSERT_EQ(miopenCreateWithStream(&handle.handle, s1.handle), miopenStatusSuccess);

    OwnedConvDescriptor conv;
    ASSERT_NO_FATAL_FAILURE(InitConvDescriptor(conv));

    tensor<float> xA{2, 8, 8, 8};
    tensor<float> wA{8, 8, 3, 3};
    xA.generate(tensor_elem_gen_integer{17});
    wA.generate(tensor_elem_gen_integer{13});
    std::vector<std::size_t> outA;
    ASSERT_NO_FATAL_FAILURE(OutputLengths(conv.handle, xA, wA, outA));
    tensor<float> yA{outA};

    tensor<float> xB{2, 12, 8, 8};
    tensor<float> wB{12, 12, 3, 3};
    xB.generate(tensor_elem_gen_integer{11});
    wB.generate(tensor_elem_gen_integer{7});
    std::vector<std::size_t> outB;
    ASSERT_NO_FATAL_FAILURE(OutputLengths(conv.handle, xB, wB, outB));
    tensor<float> yB{outB};

    DeviceBuf xA_dev(xA.data.size() * sizeof(float));
    DeviceBuf wA_dev(wA.data.size() * sizeof(float));
    DeviceBuf yA_dev(yA.data.size() * sizeof(float));
    DeviceBuf xB_dev(xB.data.size() * sizeof(float));
    DeviceBuf wB_dev(wB.data.size() * sizeof(float));
    DeviceBuf yB_dev(yB.data.size() * sizeof(float));
    ASSERT_EQ(
        hipMemcpy(
            xA_dev.ptr, xA.data.data(), xA.data.size() * sizeof(float), hipMemcpyHostToDevice),
        hipSuccess);
    ASSERT_EQ(
        hipMemcpy(
            wA_dev.ptr, wA.data.data(), wA.data.size() * sizeof(float), hipMemcpyHostToDevice),
        hipSuccess);
    ASSERT_EQ(
        hipMemcpy(
            xB_dev.ptr, xB.data.data(), xB.data.size() * sizeof(float), hipMemcpyHostToDevice),
        hipSuccess);
    ASSERT_EQ(
        hipMemcpy(
            wB_dev.ptr, wB.data.data(), wB.data.size() * sizeof(float), hipMemcpyHostToDevice),
        hipSuccess);

    // Warm shape A on s1 and shape B on s2 using the same handle.
    ASSERT_EQ(miopenConvolutionForward(handle.handle,
                                       &kOne,
                                       &xA.desc,
                                       xA_dev.ptr,
                                       &wA.desc,
                                       wA_dev.ptr,
                                       conv.handle,
                                       miopenConvolutionFwdAlgoGEMM,
                                       &kZero,
                                       &yA.desc,
                                       yA_dev.ptr,
                                       nullptr,
                                       0),
              miopenStatusSuccess);
    ASSERT_EQ(miopenSetStream(handle.handle, s2.handle), miopenStatusSuccess);
    ASSERT_EQ(miopenConvolutionForward(handle.handle,
                                       &kOne,
                                       &xB.desc,
                                       xB_dev.ptr,
                                       &wB.desc,
                                       wB_dev.ptr,
                                       conv.handle,
                                       miopenConvolutionFwdAlgoGEMM,
                                       &kZero,
                                       &yB.desc,
                                       yB_dev.ptr,
                                       nullptr,
                                       0),
              miopenStatusSuccess);
    ASSERT_EQ(hipStreamSynchronize(s1.handle), hipSuccess);
    ASSERT_EQ(hipStreamSynchronize(s2.handle), hipSuccess);

    // Capture Graph A on s1 and Graph B on s2 using the same handle.
    ASSERT_EQ(miopenSetStream(handle.handle, s1.handle), miopenStatusSuccess);
    ASSERT_EQ(hipStreamBeginCapture(s1.handle, hipStreamCaptureModeGlobal), hipSuccess);
    ASSERT_EQ(miopenConvolutionForward(handle.handle,
                                       &kOne,
                                       &xA.desc,
                                       xA_dev.ptr,
                                       &wA.desc,
                                       wA_dev.ptr,
                                       conv.handle,
                                       miopenConvolutionFwdAlgoGEMM,
                                       &kZero,
                                       &yA.desc,
                                       yA_dev.ptr,
                                       nullptr,
                                       0),
              miopenStatusSuccess);
    OwnedGraph graphA;
    ASSERT_EQ(hipStreamEndCapture(s1.handle, &graphA.handle), hipSuccess);
    OwnedGraphExec execA;
    ASSERT_EQ(hipGraphInstantiate(&execA.handle, graphA.handle, nullptr, nullptr, 0), hipSuccess);

    ASSERT_EQ(miopenSetStream(handle.handle, s2.handle), miopenStatusSuccess);
    ASSERT_EQ(hipStreamBeginCapture(s2.handle, hipStreamCaptureModeGlobal), hipSuccess);
    ASSERT_EQ(miopenConvolutionForward(handle.handle,
                                       &kOne,
                                       &xB.desc,
                                       xB_dev.ptr,
                                       &wB.desc,
                                       wB_dev.ptr,
                                       conv.handle,
                                       miopenConvolutionFwdAlgoGEMM,
                                       &kZero,
                                       &yB.desc,
                                       yB_dev.ptr,
                                       nullptr,
                                       0),
              miopenStatusSuccess);
    OwnedGraph graphB;
    ASSERT_EQ(hipStreamEndCapture(s2.handle, &graphB.handle), hipSuccess);
    OwnedGraphExec execB;
    ASSERT_EQ(hipGraphInstantiate(&execB.handle, graphB.handle, nullptr, nullptr, 0), hipSuccess);

    ASSERT_EQ(hipMemset(yA_dev.ptr, 0, yA.data.size() * sizeof(float)), hipSuccess);
    ASSERT_EQ(hipMemset(yB_dev.ptr, 0, yB.data.size() * sizeof(float)), hipSuccess);
    ASSERT_EQ(hipGraphLaunch(execA.handle, s1.handle), hipSuccess);
    ASSERT_EQ(hipStreamSynchronize(s1.handle), hipSuccess);
    ASSERT_EQ(hipGraphLaunch(execB.handle, s2.handle), hipSuccess);
    ASSERT_EQ(hipStreamSynchronize(s2.handle), hipSuccess);

    ASSERT_EQ(
        hipMemcpy(
            yA.data.data(), yA_dev.ptr, yA.data.size() * sizeof(float), hipMemcpyDeviceToHost),
        hipSuccess);
    ASSERT_EQ(
        hipMemcpy(
            yB.data.data(), yB_dev.ptr, yB.data.size() * sizeof(float), hipMemcpyDeviceToHost),
        hipSuccess);
    CheckMatchesCpuReference(xA, wA, yA);
    CheckMatchesCpuReference(xB, wB, yB);
}

INSTANTIATE_TEST_SUITE_P(Standard, GPU_HipdnnCapture_FP32, ::testing::Values(0));
