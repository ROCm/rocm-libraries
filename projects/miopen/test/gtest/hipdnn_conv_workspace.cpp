// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
//
// Forwarded-only GPU tests verifying that a non-null undersized caller workspace
// falls back safely to the handle-owned buffer across plain convolution directions
// (kept out of the HipdnnShim parity suite because native MIOpen can corrupt GPU
// memory when given a non-null undersized buffer).

#include "hipdnn_shim_helpers.hpp"

#include <hip/hip_runtime_api.h>

#include <cstdlib>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

using namespace hipdnn_shim_test;

using GPU_HipdnnConvWorkspace_FP32 = ::testing::TestWithParam<int>;

TEST_P(GPU_HipdnnConvWorkspace_FP32, ForwardNonNullUndersizedWorkspaceMatchesCpuReference)
{
    if(!ForwardingEnabled())
        GTEST_SKIP() << "forwarded-only: native MIOpen does not guard undersized workspaces";

    auto& handle_deref    = get_handle();
    miopenHandle_t handle = &handle_deref;

    // Dilated 5x5 odd-channel convolution selects GEMM with > 1 byte of workspace even on a warm
    // find-db, guaranteeing the fallback buffer is exercised.
    const ConvGeometry geometry{{2, 2}, {1, 1}, {2, 2}, 1};
    tensor<float> x{2, 5, 16, 16};
    tensor<float> w{7, 5, 5, 5};
    x.generate(tensor_elem_gen_integer{17});
    w.generate(tensor_elem_gen_integer{13});

    OwnedConvDescriptor conv;
    ASSERT_NO_FATAL_FAILURE(InitConvDescriptor(conv, miopenConvolution, geometry));
    std::vector<std::size_t> out_lengths;
    ASSERT_NO_FATAL_FAILURE(OutputLengths(conv.handle, x, w, out_lengths));
    tensor<float> y{out_lengths};

    auto x_dev = handle_deref.Write(x.data);
    auto w_dev = handle_deref.Write(w.data);
    auto y_dev = handle_deref.Write(y.data);

    size_t needed = 0;
    ASSERT_EQ(miopenConvolutionForwardGetWorkSpaceSize(
                  handle, &w.desc, &x.desc, conv.handle, &y.desc, &needed),
              miopenStatusSuccess);
    EXPECT_GT(needed, 1u);

    Workspace small_ws{1};
    ASSERT_EQ(miopenConvolutionForward(handle,
                                       &kOne,
                                       &x.desc,
                                       x_dev.get(),
                                       &w.desc,
                                       w_dev.get(),
                                       conv.handle,
                                       miopenConvolutionFwdAlgoGEMM,
                                       &kZero,
                                       &y.desc,
                                       y_dev.get(),
                                       small_ws.ptr(),
                                       small_ws.size()),
              miopenStatusSuccess);

    y.data = handle_deref.Read<float>(y_dev, y.data.size());
    CheckMatchesCpuReference(x, w, y, geometry);
}

TEST_P(GPU_HipdnnConvWorkspace_FP32, BackwardDataNonNullUndersizedWorkspaceMatchesCpuReference)
{
    if(!ForwardingEnabled())
        GTEST_SKIP() << "forwarded-only: native MIOpen does not guard undersized workspaces";

    auto& handle_deref    = get_handle();
    miopenHandle_t handle = &handle_deref;

    // Dilated 5x5 odd-channel convolution selects GEMM with > 1 byte of workspace even on a warm
    // find-db, guaranteeing the fallback buffer is exercised.
    const ConvGeometry geometry{{2, 2}, {1, 1}, {2, 2}, 1};
    tensor<float> dx{2, 5, 16, 16};
    tensor<float> w{7, 5, 5, 5};
    w.generate(tensor_elem_gen_integer{13});

    OwnedConvDescriptor conv;
    ASSERT_NO_FATAL_FAILURE(InitConvDescriptor(conv, miopenConvolution, geometry));
    std::vector<std::size_t> dy_lengths;
    ASSERT_NO_FATAL_FAILURE(OutputLengths(conv.handle, dx, w, dy_lengths));
    tensor<float> dy{dy_lengths};
    dy.generate(tensor_elem_gen_integer{17});

    auto dx_dev = handle_deref.Write(dx.data);
    auto w_dev  = handle_deref.Write(w.data);
    auto dy_dev = handle_deref.Write(dy.data);

    size_t needed = 0;
    ASSERT_EQ(miopenConvolutionBackwardDataGetWorkSpaceSize(
                  handle, &dy.desc, &w.desc, conv.handle, &dx.desc, &needed),
              miopenStatusSuccess);
    EXPECT_GT(needed, 1u);

    Workspace small_ws{1};
    ASSERT_EQ(miopenConvolutionBackwardData(handle,
                                            &kOne,
                                            &dy.desc,
                                            dy_dev.get(),
                                            &w.desc,
                                            w_dev.get(),
                                            conv.handle,
                                            miopenConvolutionBwdDataAlgoGEMM,
                                            &kZero,
                                            &dx.desc,
                                            dx_dev.get(),
                                            small_ws.ptr(),
                                            small_ws.size()),
              miopenStatusSuccess);

    dx.data = handle_deref.Read<float>(dx_dev, dx.data.size());
    CheckMatchesCpuBackwardData(dx, w, dy, geometry);
}

TEST_P(GPU_HipdnnConvWorkspace_FP32, BackwardWeightsNonNullUndersizedWorkspaceMatchesCpuReference)
{
    if(!ForwardingEnabled())
        GTEST_SKIP() << "forwarded-only: native MIOpen does not guard undersized workspaces";

    auto& handle_deref    = get_handle();
    miopenHandle_t handle = &handle_deref;

    // Shape requiring > 1 byte of workspace on gfx90a (215,040 B), forcing fallback.
    tensor<float> x{4, 16, 16, 16};
    tensor<float> dw{32, 16, 3, 3};
    x.generate(tensor_elem_gen_integer{17});

    OwnedConvDescriptor conv;
    ASSERT_NO_FATAL_FAILURE(InitConvDescriptor(conv));
    std::vector<std::size_t> dy_lengths;
    ASSERT_NO_FATAL_FAILURE(OutputLengths(conv.handle, x, dw, dy_lengths));
    tensor<float> dy{dy_lengths};
    dy.generate(tensor_elem_gen_integer{13});

    auto x_dev  = handle_deref.Write(x.data);
    auto dy_dev = handle_deref.Write(dy.data);
    auto dw_dev = handle_deref.Write(dw.data);

    size_t needed = 0;
    ASSERT_EQ(miopenConvolutionBackwardWeightsGetWorkSpaceSize(
                  handle, &dy.desc, &x.desc, conv.handle, &dw.desc, &needed),
              miopenStatusSuccess);
    EXPECT_GT(needed, 1u);

    Workspace small_ws{1};
    ASSERT_EQ(miopenConvolutionBackwardWeights(handle,
                                               &kOne,
                                               &dy.desc,
                                               dy_dev.get(),
                                               &x.desc,
                                               x_dev.get(),
                                               conv.handle,
                                               miopenConvolutionBwdWeightsAlgoGEMM,
                                               &kZero,
                                               &dw.desc,
                                               dw_dev.get(),
                                               small_ws.ptr(),
                                               small_ws.size()),
              miopenStatusSuccess);

    dw.data = handle_deref.Read<float>(dw_dev, dw.data.size());
    CheckMatchesCpuBackwardWeights(x, dw, dy);
}

#ifndef _WIN32
namespace {

[[noreturn]] void RunBnThenUndersizedConvAndExit()
{
    miopenHandle_t handle = nullptr;
    if(miopenCreate(&handle) != miopenStatusSuccess)
        std::exit(10);

    // 1. BatchNorm scratch call first: must NOT emit the conv fallback warning.
    tensor<float> bn_x{2, 8, 8, 8};
    tensor<float> bn_y{2, 8, 8, 8};
    tensor<float> bn_scale{1, 8, 1, 1};
    tensor<float> bn_bias{1, 8, 1, 1};
    std::fill(bn_x.data.begin(), bn_x.data.end(), 0.5f);
    std::fill(bn_scale.data.begin(), bn_scale.data.end(), 1.0f);
    std::fill(bn_bias.data.begin(), bn_bias.data.end(), 0.0f);
    void* bn_x_dev     = nullptr;
    void* bn_y_dev     = nullptr;
    void* bn_scale_dev = nullptr;
    void* bn_bias_dev  = nullptr;
    if(hipMalloc(&bn_x_dev, bn_x.data.size() * sizeof(float)) != hipSuccess ||
       hipMalloc(&bn_y_dev, bn_y.data.size() * sizeof(float)) != hipSuccess ||
       hipMalloc(&bn_scale_dev, bn_scale.data.size() * sizeof(float)) != hipSuccess ||
       hipMalloc(&bn_bias_dev, bn_bias.data.size() * sizeof(float)) != hipSuccess)
        std::exit(11);
    const std::string kNeedle = "[MIOpen] Warning: forwarded hipDNN call needs ";
    std::ostringstream bn_err;
    auto* prev_buf = std::cerr.rdbuf(bn_err.rdbuf());

    float alpha                    = 1.0f;
    float beta                     = 0.0f;
    const miopenStatus_t bn_status = miopenBatchNormalizationForwardTraining(handle,
                                                                             miopenBNSpatial,
                                                                             &alpha,
                                                                             &beta,
                                                                             &bn_x.desc,
                                                                             bn_x_dev,
                                                                             &bn_y.desc,
                                                                             bn_y_dev,
                                                                             &bn_scale.desc,
                                                                             bn_scale_dev,
                                                                             bn_bias_dev,
                                                                             0.1,
                                                                             nullptr,
                                                                             nullptr,
                                                                             1e-5,
                                                                             nullptr,
                                                                             nullptr);
    std::cerr.rdbuf(prev_buf);
    if(bn_status != miopenStatusSuccess)
        std::exit(12);
    if(bn_err.str().find(kNeedle) != std::string::npos)
        std::exit(20);

    // 2. Undersized conv fallback twice: must emit the warning exactly once with caller=1.
    tensor<float> x{4, 16, 16, 16};
    tensor<float> dw{32, 16, 3, 3};
    OwnedConvDescriptor conv;
    InitConvDescriptor(conv);
    std::vector<std::size_t> dy_lengths;
    OutputLengths(conv.handle, x, dw, dy_lengths);
    tensor<float> dy{dy_lengths};
    void* x_dev  = nullptr;
    void* dy_dev = nullptr;
    void* dw_dev = nullptr;
    void* ws_dev = nullptr;
    if(hipMalloc(&x_dev, x.data.size() * sizeof(float)) != hipSuccess ||
       hipMalloc(&dy_dev, dy.data.size() * sizeof(float)) != hipSuccess ||
       hipMalloc(&dw_dev, dw.data.size() * sizeof(float)) != hipSuccess ||
       hipMalloc(&ws_dev, 1) != hipSuccess)
        std::exit(13);

    std::ostringstream conv_err;
    prev_buf = std::cerr.rdbuf(conv_err.rdbuf());
    for(int iter = 0; iter < 2; ++iter)
    {
        if(miopenConvolutionBackwardWeights(handle,
                                            &kOne,
                                            &dy.desc,
                                            dy_dev,
                                            &x.desc,
                                            x_dev,
                                            conv.handle,
                                            miopenConvolutionBwdWeightsAlgoGEMM,
                                            &kZero,
                                            &dw.desc,
                                            dw_dev,
                                            ws_dev,
                                            1) != miopenStatusSuccess)
        {
            std::cerr.rdbuf(prev_buf);
            std::exit(14);
        }
    }
    std::cerr.rdbuf(prev_buf);

    const std::string conv_log = conv_err.str();
    size_t count               = 0;
    size_t pos                 = 0;
    while((pos = conv_log.find(kNeedle, pos)) != std::string::npos)
    {
        ++count;
        pos += kNeedle.size();
    }
    static_cast<void>(hipDeviceSynchronize());
    static_cast<void>(hipFree(ws_dev));
    static_cast<void>(hipFree(dw_dev));
    static_cast<void>(hipFree(dy_dev));
    static_cast<void>(hipFree(x_dev));
    static_cast<void>(hipFree(bn_bias_dev));
    static_cast<void>(hipFree(bn_scale_dev));
    static_cast<void>(hipFree(bn_y_dev));
    static_cast<void>(hipFree(bn_x_dev));
    static_cast<void>(miopenDestroy(handle));
    if(count != 1)
        std::exit(21);
    if(conv_log.find("caller provided 1 bytes") == std::string::npos)
        std::exit(22);
    std::exit(0);
}

} // namespace

TEST_P(GPU_HipdnnConvWorkspace_FP32, ConvFallbackWarnsOnceWhileBatchNormScratchSuppressesWarning)
{
    if(!ForwardingEnabled())
        GTEST_SKIP() << "forwarded-only: warning applies only when forwarding is enabled";

    GTEST_FLAG_SET(death_test_style, "threadsafe");
    EXPECT_EXIT(RunBnThenUndersizedConvAndExit(), ::testing::ExitedWithCode(0), "");
}
#endif

INSTANTIATE_TEST_SUITE_P(Standard, GPU_HipdnnConvWorkspace_FP32, ::testing::Values(0));
