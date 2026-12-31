// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
//
// Process-exit, queued-work, and concurrent teardown tests for the hipDNN
// forwarding wrapper (not a HipdnnShim parity suite because death tests fork
// child processes).

#include "hipdnn_shim_helpers.hpp"

#include "../../src/private/routing.hpp"

#include <hip/hip_runtime_api.h>

#include <atomic>
#include <cstdlib>
#include <optional>
#include <string>
#include <thread>
#include <vector>

using namespace hipdnn_shim_test;

namespace {

void RunOneForwardedConv(miopenHandle_t handle)
{
    auto x = MakeInput();
    auto w = MakeWeights();
    OwnedConvDescriptor conv;
    ASSERT_NO_FATAL_FAILURE(InitConvDescriptor(conv));
    std::vector<std::size_t> out_lengths;
    ASSERT_NO_FATAL_FAILURE(OutputLengths(conv.handle, x, w, out_lengths));
    tensor<float> y{out_lengths};

    auto& handle_ref = static_cast<miopen::Handle&>(*handle);
    auto x_dev       = handle_ref.Write(x.data);
    auto w_dev       = handle_ref.Write(w.data);
    auto y_dev       = handle_ref.Write(y.data);

    std::size_t workspace_size = 0;
    ASSERT_EQ(miopenConvolutionForwardGetWorkSpaceSize(
                  handle, &w.desc, &x.desc, conv.handle, &y.desc, &workspace_size),
              miopenStatusSuccess);
    Workspace workspace{workspace_size};
    int algo_count = 0;
    miopenConvAlgoPerf_t perf{};
    ASSERT_EQ(miopenFindConvolutionForwardAlgorithm(handle,
                                                    &x.desc,
                                                    x_dev.get(),
                                                    &w.desc,
                                                    w_dev.get(),
                                                    conv.handle,
                                                    &y.desc,
                                                    y_dev.get(),
                                                    1,
                                                    &algo_count,
                                                    &perf,
                                                    workspace.ptr(),
                                                    workspace.size(),
                                                    false),
              miopenStatusSuccess);
    ASSERT_GT(algo_count, 0);

    ASSERT_EQ(miopenConvolutionForward(handle,
                                       &kOne,
                                       &x.desc,
                                       x_dev.get(),
                                       &w.desc,
                                       w_dev.get(),
                                       conv.handle,
                                       perf.fwd_algo,
                                       &kZero,
                                       &y.desc,
                                       y_dev.get(),
                                       workspace.ptr(),
                                       workspace.size()),
              miopenStatusSuccess);
}

struct HandleHolderForExit
{
    miopenHandle_t handle = nullptr;
    ~HandleHolderForExit()
    {
        if(handle != nullptr)
            static_cast<void>(miopenDestroy(handle));
    }
};

using OwnedStream = Owned<hipStream_t, hipStreamDestroy>;

// These exit-without-destroy death tests intentionally leave a live
// miopenHandle_t allocated across std::exit(0). Under ASan+LSan, LeakSanitizer
// flags the intentionally undestroyed handle at exit and overrides exit code 0
// with 1. Appending detect_leaks=0 to ASAN_OPTIONS around EXPECT_EXIT disables
// leak detection only in the forked+exec'd child while keeping ASan memory
// checks active in the child and LSan untouched in the parent.
struct ScopedDisableChildLeakDetection
{
    ScopedDisableChildLeakDetection()
    {
        if(const char* prev = std::getenv("ASAN_OPTIONS"))
            saved = prev;
        const std::string updated =
            saved && !saved->empty() ? (*saved + ":detect_leaks=0") : "detect_leaks=0";
        Set(updated.c_str());
    }
    ~ScopedDisableChildLeakDetection() { Set(saved ? saved->c_str() : nullptr); }

    ScopedDisableChildLeakDetection(const ScopedDisableChildLeakDetection&)            = delete;
    ScopedDisableChildLeakDetection& operator=(const ScopedDisableChildLeakDetection&) = delete;

    static void Set(const char* value)
    {
#ifdef _WIN32
        _putenv_s("ASAN_OPTIONS", value != nullptr ? value : "");
#else
        if(value != nullptr)
            setenv("ASAN_OPTIONS", value, 1);
        else
            unsetenv("ASAN_OPTIONS");
#endif
    }

    std::optional<std::string> saved;
};

} // namespace

using GPU_HipdnnTeardown_FP32 = ::testing::TestWithParam<int>;

TEST_P(GPU_HipdnnTeardown_FP32, ExitWithoutDestroyAfterForwardedConv)
{
    GTEST_FLAG_SET(death_test_style, "threadsafe");
    const ScopedDisableChildLeakDetection disable_lsan;
    EXPECT_EXIT(
        {
            miopenHandle_t handle = nullptr;
            if(miopenCreate(&handle) != miopenStatusSuccess)
                std::exit(10);
            RunOneForwardedConv(handle);
            if(::testing::Test::HasFatalFailure())
                std::exit(11);
            // Deliberately leave `handle` undestroyed so process exit tears down.
            std::exit(0);
        },
        ::testing::ExitedWithCode(0),
        "");
}

TEST_P(GPU_HipdnnTeardown_FP32, DestroyHandleBeforeForwardingThenExitWithLiveHandle)
{
    GTEST_FLAG_SET(death_test_style, "threadsafe");
    const ScopedDisableChildLeakDetection disable_lsan;
    EXPECT_EXIT(
        {
            miopenHandle_t unused = nullptr;
            if(miopenCreate(&unused) != miopenStatusSuccess)
                std::exit(10);
            if(miopenDestroy(unused) != miopenStatusSuccess)
                std::exit(11);

            miopenHandle_t live = nullptr;
            if(miopenCreate(&live) != miopenStatusSuccess)
                std::exit(12);
            RunOneForwardedConv(live);
            if(::testing::Test::HasFatalFailure())
                std::exit(13);
            std::exit(0);
        },
        ::testing::ExitedWithCode(0),
        "");
}

TEST_P(GPU_HipdnnTeardown_FP32, StaticDestructorDestroysHandleAtExit)
{
    GTEST_FLAG_SET(death_test_style, "threadsafe");
    EXPECT_EXIT(
        {
            // Constructed before any forwarded call so its destructor runs during exit()
            // after forwarding state was initialized.
            static HandleHolderForExit holder;
            if(miopenCreate(&holder.handle) != miopenStatusSuccess)
                std::exit(10);
            RunOneForwardedConv(holder.handle);
            if(::testing::Test::HasFatalFailure())
                std::exit(11);
            std::exit(0);
        },
        ::testing::ExitedWithCode(0),
        "");
}

TEST_P(GPU_HipdnnTeardown_FP32, DestroyHandleWhileQueuedWorkUsesFallbackWorkspace)
{
    OwnedStream stream;
    ASSERT_EQ(hipStreamCreateWithFlags(&stream.handle, hipStreamNonBlocking), hipSuccess);

    tensor<float> x{4, 16, 16, 16};
    tensor<float> dw{32, 16, 3, 3};
    x.generate([](auto...) { return 0.1f; });
    std::fill(dw.data.begin(), dw.data.end(), 0.0f);

    OwnedConvDescriptor conv;
    ASSERT_EQ(miopenCreateConvolutionDescriptor(&conv.handle), miopenStatusSuccess);
    ASSERT_EQ(miopenInitConvolutionDescriptor(conv.handle, miopenConvolution, 1, 1, 1, 1, 1, 1),
              miopenStatusSuccess);

    std::vector<std::size_t> dy_lengths;
    ASSERT_NO_FATAL_FAILURE(OutputLengths(conv.handle, x, dw, dy_lengths));
    tensor<float> dy{dy_lengths};
    dy.generate([](auto...) { return 0.2f; });

    float* x_dev  = nullptr;
    float* dy_dev = nullptr;
    float* dw_dev = nullptr;
    ASSERT_EQ(hipMalloc(&x_dev, x.data.size() * sizeof(float)), hipSuccess);
    ASSERT_EQ(hipMalloc(&dy_dev, dy.data.size() * sizeof(float)), hipSuccess);
    ASSERT_EQ(hipMalloc(&dw_dev, dw.data.size() * sizeof(float)), hipSuccess);
    ASSERT_EQ(hipMemcpy(x_dev, x.data.data(), x.data.size() * sizeof(float), hipMemcpyHostToDevice),
              hipSuccess);
    ASSERT_EQ(
        hipMemcpy(dy_dev, dy.data.data(), dy.data.size() * sizeof(float), hipMemcpyHostToDevice),
        hipSuccess);
    ASSERT_EQ(hipMemset(dw_dev, 0, dw.data.size() * sizeof(float)), hipSuccess);

    miopenHandle_t handle = nullptr;
    ASSERT_EQ(miopenCreateWithStream(&handle, stream.handle), miopenStatusSuccess);

    std::size_t workspace_size = 0;
    ASSERT_EQ(miopenConvolutionBackwardWeightsGetWorkSpaceSize(
                  handle, &dy.desc, &x.desc, conv.handle, &dw.desc, &workspace_size),
              miopenStatusSuccess);
    Workspace workspace{workspace_size};
    int algo_count = 0;
    miopenConvAlgoPerf_t perf{};
    ASSERT_EQ(miopenFindConvolutionBackwardWeightsAlgorithm(handle,
                                                            &dy.desc,
                                                            dy_dev,
                                                            &x.desc,
                                                            x_dev,
                                                            conv.handle,
                                                            &dw.desc,
                                                            dw_dev,
                                                            1,
                                                            &algo_count,
                                                            &perf,
                                                            workspace.ptr(),
                                                            workspace.size(),
                                                            false),
              miopenStatusSuccess);
    ASSERT_GT(algo_count, 0);
    ASSERT_EQ(hipMemsetAsync(dw_dev, 0, dw.data.size() * sizeof(float), stream.handle), hipSuccess);

    // On the forwarded path, pass (nullptr, 0) so the wrapper allocates and uses
    // HandleState::workspace; destroying the handle immediately without syncing must
    // synchronize lastWork before hipFree(workspace).
    const bool forwarding =
        miopen::wrapper::GetForwardingMode() == miopen::wrapper::ForwardingMode::Enabled;
    void* const run_ws     = forwarding ? nullptr : workspace.ptr();
    const size_t run_ws_sz = forwarding ? 0 : workspace.size();
    for(int i = 0; i < 4; ++i)
    {
        ASSERT_EQ(miopenConvolutionBackwardWeights(handle,
                                                   &kOne,
                                                   &dy.desc,
                                                   dy_dev,
                                                   &x.desc,
                                                   x_dev,
                                                   conv.handle,
                                                   perf.bwd_weights_algo,
                                                   &kZero,
                                                   &dw.desc,
                                                   dw_dev,
                                                   run_ws,
                                                   run_ws_sz),
                  miopenStatusSuccess);
    }
    ASSERT_EQ(miopenDestroy(handle), miopenStatusSuccess);

    ASSERT_EQ(hipStreamSynchronize(stream.handle), hipSuccess);
    ASSERT_EQ(
        hipMemcpy(dw.data.data(), dw_dev, dw.data.size() * sizeof(float), hipMemcpyDeviceToHost),
        hipSuccess);

    tensor<float> ref_dw{dw.desc};
    const std::vector<int> ones{1, 1};
    cpu_convolution_backward_weight(2, x, ref_dw, dy, ones, ones, ones, 1);
    CheckWithinTolerance(ref_dw, dw, "bwd_wrw after immediate miopenDestroy");

    static_cast<void>(hipFree(x_dev));
    static_cast<void>(hipFree(dy_dev));
    static_cast<void>(hipFree(dw_dev));
}

TEST_P(GPU_HipdnnTeardown_FP32, ConcurrentForwardCreateDestroyAndHandleReuse)
{
    constexpr int kRounds = 12;
    std::atomic<bool> failed{false};

    auto worker = [&]() {
        for(int i = 0; i < kRounds; ++i)
        {
            miopenHandle_t handle = nullptr;
            if(miopenCreate(&handle) != miopenStatusSuccess)
            {
                failed.store(true);
                return;
            }
            RunOneForwardedConv(handle);
            if(::testing::Test::HasFatalFailure())
                failed.store(true);
            if(miopenDestroy(handle) != miopenStatusSuccess)
                failed.store(true);
        }
    };

    std::thread t1(worker);
    std::thread t2(worker);
    t1.join();
    t2.join();

    EXPECT_FALSE(failed.load());
}

INSTANTIATE_TEST_SUITE_P(Standard, GPU_HipdnnTeardown_FP32, ::testing::Values(0));
