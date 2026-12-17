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

struct StreamGuard
{
    hipStream_t handle = nullptr;
    ~StreamGuard()
    {
        if(handle != nullptr)
            static_cast<void>(hipStreamDestroy(handle));
    }
};

struct GraphGuard
{
    hipGraph_t handle = nullptr;
    ~GraphGuard()
    {
        if(handle != nullptr)
            static_cast<void>(hipGraphDestroy(handle));
    }
};

struct GraphExecGuard
{
    hipGraphExec_t handle = nullptr;
    ~GraphExecGuard()
    {
        if(handle != nullptr)
            static_cast<void>(hipGraphExecDestroy(handle));
    }
};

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

void CheckWrwMatchesCpu(const tensor<float>& x, const tensor<float>& dy, const tensor<float>& dw)
{
    tensor<float> ref_dw{dw.desc};
    const std::vector<int> ones{1, 1};
    cpu_convolution_backward_weight(2, x, ref_dw, dy, ones, ones, ones, 1);
    CheckWithinTolerance(ref_dw, dw, "captured bwd_wrw result");
}

} // namespace

using GPU_HipdnnCapture_FP32 = ::testing::TestWithParam<int>;

TEST_P(GPU_HipdnnCapture_FP32, ColdHandleRejectedWithoutInvalidatingCapture)
{
    if(!ForwardingEnabled())
        GTEST_SKIP() << "wrapper capture guard applies only when forwarding is enabled";

    StreamGuard stream;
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
    GraphGuard graph;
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
                std::exit(20);
            if(end_err != hipSuccess)
                std::exit(21);
            std::exit(0);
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

    StreamGuard stream;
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
    GraphGuard graph;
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
    StreamGuard warmup_stream;
    StreamGuard capture_stream;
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
    GraphGuard graph;
    ASSERT_EQ(hipStreamEndCapture(capture_stream.handle, &graph.handle), hipSuccess);
    ASSERT_EQ(cap_status, miopenStatusSuccess);

    GraphExecGuard exec;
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

    StreamGuard stream;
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
    GraphGuard graph;
    const hipError_t end_err = hipStreamEndCapture(stream.handle, &graph.handle);
    EXPECT_EQ(status, miopenStatusUnsupportedOp);
    EXPECT_EQ(end_err, hipSuccess) << hipGetErrorString(end_err);
}

TEST_P(GPU_HipdnnCapture_FP32, TwoCapturesWithGrowthBetweenRetainsOldBufferWithoutCorruption)
{
    if(!ForwardingEnabled())
        GTEST_SKIP() << "wrapper capture guard applies only when forwarding is enabled";

    StreamGuard stream;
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
    GraphGuard graphA;
    ASSERT_EQ(hipStreamEndCapture(stream.handle, &graphA.handle), hipSuccess);
    GraphExecGuard execA;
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
    GraphGuard graphB;
    ASSERT_EQ(hipStreamEndCapture(stream.handle, &graphB.handle), hipSuccess);
    GraphExecGuard execB;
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
    CheckWrwMatchesCpu(xS, dyS, dwS);
    CheckWrwMatchesCpu(xL, dyL, dwL);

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

    StreamGuard stream;
    ASSERT_EQ(hipStreamCreateWithFlags(&stream.handle, hipStreamNonBlocking), hipSuccess);
    Owned<miopenHandle_t, miopenDestroy> handle;
    ASSERT_EQ(miopenCreateWithStream(&handle.handle, stream.handle), miopenStatusSuccess);

    tensor<float> x{2, 8, 8, 8};
    tensor<float> y{2, 8, 8, 8};
    tensor<float> dy{2, 8, 8, 8};
    tensor<float> dx{2, 8, 8, 8};
    tensor<float> scale{1, 8, 1, 1};
    tensor<float> bias{1, 8, 1, 1};
    tensor<float> dscale{1, 8, 1, 1};
    tensor<float> dbias{1, 8, 1, 1};
    x.generate([](auto...) { return 0.5f; });
    dy.generate([](auto...) { return 0.25f; });
    std::fill(scale.data.begin(), scale.data.end(), 1.0f);
    std::fill(bias.data.begin(), bias.data.end(), 0.0f);

    DeviceBuf x_dev(x.data.size() * sizeof(float));
    DeviceBuf y_dev(y.data.size() * sizeof(float));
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
                                                                              &y.desc,
                                                                              y_dev.ptr,
                                                                              &scale.desc,
                                                                              scale_dev.ptr,
                                                                              bias_dev.ptr,
                                                                              0.1,
                                                                              nullptr,
                                                                              nullptr,
                                                                              1e-5,
                                                                              nullptr,
                                                                              nullptr);
    GraphGuard cold_graph;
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
                                                      &y.desc,
                                                      y_dev.ptr,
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
                                                       &y.desc,
                                                       y_dev.ptr,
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

    std::vector<float> ref_y(y.data.size());
    std::vector<float> ref_dx(dx.data.size());
    ASSERT_EQ(
        hipMemcpy(ref_y.data(), y_dev.ptr, ref_y.size() * sizeof(float), hipMemcpyDeviceToHost),
        hipSuccess);
    ASSERT_EQ(
        hipMemcpy(ref_dx.data(), dx_dev.ptr, ref_dx.size() * sizeof(float), hipMemcpyDeviceToHost),
        hipSuccess);

    // 3. Capture all three warmed BN scratch calls in one graph and replay.
    ASSERT_EQ(hipMemset(y_dev.ptr, 0, y.data.size() * sizeof(float)), hipSuccess);
    ASSERT_EQ(hipMemset(dx_dev.ptr, 0, dx.data.size() * sizeof(float)), hipSuccess);
    ASSERT_EQ(hipStreamBeginCapture(stream.handle, hipStreamCaptureModeGlobal), hipSuccess);
    ASSERT_EQ(miopenBatchNormalizationForwardTraining(handle.handle,
                                                      miopenBNSpatial,
                                                      &alpha,
                                                      &beta,
                                                      &x.desc,
                                                      x_dev.ptr,
                                                      &y.desc,
                                                      y_dev.ptr,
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
                                                       &y.desc,
                                                       y_dev.ptr,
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
    GraphGuard bn_graph;
    ASSERT_EQ(hipStreamEndCapture(stream.handle, &bn_graph.handle), hipSuccess);
    GraphExecGuard bn_exec;
    ASSERT_EQ(hipGraphInstantiate(&bn_exec.handle, bn_graph.handle, nullptr, nullptr, 0),
              hipSuccess);
    ASSERT_EQ(hipGraphLaunch(bn_exec.handle, stream.handle), hipSuccess);
    ASSERT_EQ(hipStreamSynchronize(stream.handle), hipSuccess);

    std::vector<float> got_y(y.data.size());
    std::vector<float> got_dx(dx.data.size());
    ASSERT_EQ(
        hipMemcpy(got_y.data(), y_dev.ptr, got_y.size() * sizeof(float), hipMemcpyDeviceToHost),
        hipSuccess);
    ASSERT_EQ(
        hipMemcpy(got_dx.data(), dx_dev.ptr, got_dx.size() * sizeof(float), hipMemcpyDeviceToHost),
        hipSuccess);
    for(size_t i = 0; i < ref_y.size(); ++i)
        EXPECT_NEAR(got_y[i], ref_y[i], 1e-5f);
    for(size_t i = 0; i < ref_dx.size(); ++i)
        EXPECT_NEAR(got_dx[i], ref_dx[i], 1e-5f);
}

INSTANTIATE_TEST_SUITE_P(Quick, GPU_HipdnnCapture_FP32, ::testing::Values(0));
