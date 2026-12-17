// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
//
// Forwarded-only GPU tests verifying that a non-null undersized caller workspace
// falls back safely to the handle-owned buffer across plain convolution directions
// (kept out of the HipdnnShim parity suite because native MIOpen can corrupt GPU
// memory when given a non-null undersized buffer).

#include "hipdnn_shim_helpers.hpp"

#include <hip/hip_runtime_api.h>

#include <vector>

using namespace hipdnn_shim_test;

using GPU_HipdnnConvWorkspace_FP32 = ::testing::TestWithParam<int>;

TEST_P(GPU_HipdnnConvWorkspace_FP32, ForwardNonNullUndersizedWorkspaceMatchesCpuReference)
{
    if(!ForwardingEnabled())
        GTEST_SKIP() << "forwarded-only: native MIOpen does not guard undersized workspaces";

    auto& handle_deref    = get_handle();
    miopenHandle_t handle = &handle_deref;

    tensor<float> x{4, 16, 16, 16};
    tensor<float> w{32, 16, 3, 3};
    x.generate(tensor_elem_gen_integer{17});
    w.generate(tensor_elem_gen_integer{13});

    OwnedConvDescriptor conv;
    ASSERT_NO_FATAL_FAILURE(InitConvDescriptor(conv));
    std::vector<std::size_t> out_lengths;
    ASSERT_NO_FATAL_FAILURE(OutputLengths(conv.handle, x, w, out_lengths));
    tensor<float> y{out_lengths};

    auto x_dev = handle_deref.Write(x.data);
    auto w_dev = handle_deref.Write(w.data);
    auto y_dev = handle_deref.Write(y.data);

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
    CheckMatchesCpuReference(x, w, y);
}

TEST_P(GPU_HipdnnConvWorkspace_FP32, BackwardDataNonNullUndersizedWorkspaceMatchesCpuReference)
{
    if(!ForwardingEnabled())
        GTEST_SKIP() << "forwarded-only: native MIOpen does not guard undersized workspaces";

    auto& handle_deref    = get_handle();
    miopenHandle_t handle = &handle_deref;

    tensor<float> dx{4, 16, 16, 16};
    tensor<float> w{32, 16, 3, 3};
    w.generate(tensor_elem_gen_integer{13});

    OwnedConvDescriptor conv;
    ASSERT_NO_FATAL_FAILURE(InitConvDescriptor(conv));
    std::vector<std::size_t> dy_lengths;
    ASSERT_NO_FATAL_FAILURE(OutputLengths(conv.handle, dx, w, dy_lengths));
    tensor<float> dy{dy_lengths};
    dy.generate(tensor_elem_gen_integer{17});

    auto dx_dev = handle_deref.Write(dx.data);
    auto w_dev  = handle_deref.Write(w.data);
    auto dy_dev = handle_deref.Write(dy.data);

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
    tensor<float> ref_dx{dx.desc};
    const std::vector<int> ones{1, 1};
    cpu_convolution_backward_data(2, ref_dx, w, dy, ones, ones, ones, 1);
    CheckWithinTolerance(ref_dx, dx, "bwd_data with 1-byte non-null workspace");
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
    tensor<float> ref_dw{dw.desc};
    const std::vector<int> ones{1, 1};
    cpu_convolution_backward_weight(2, x, ref_dw, dy, ones, ones, ones, 1);
    CheckWithinTolerance(ref_dw, dw, "bwd_wrw with 1-byte non-null workspace");
}

INSTANTIATE_TEST_SUITE_P(Quick, GPU_HipdnnConvWorkspace_FP32, ::testing::Values(0));
