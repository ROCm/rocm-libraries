/* ************************************************************************
 * Copyright (C) 2018-2025 Advanced Micro Devices, Inc. All rights reserved.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell cop-
 * ies of the Software, and to permit persons to whom the Software is furnished
 * to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in all
 * copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IM-
 * PLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS
 * FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
 * COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER
 * IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNE-
 * CTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
 *
 * ************************************************************************ */

#pragma once

#include "scal_diagnostics.hpp"
#include "testing_common.hpp"

template <typename T, typename U = T>
void testing_scal_strided_batched_bad_arg(const Arguments& arg)
{
    auto rocblas_scal_strided_batched_fn    = arg.api & c_API_FORTRAN
                                                  ? rocblas_scal_strided_batched<T, U, true>
                                                  : rocblas_scal_strided_batched<T, U, false>;
    auto rocblas_scal_strided_batched_fn_64 = arg.api & c_API_FORTRAN
                                                  ? rocblas_scal_strided_batched_64<T, U, true>
                                                  : rocblas_scal_strided_batched_64<T, U, false>;

    int64_t        N           = 100;
    int64_t        incx        = 1;
    rocblas_stride stridex     = 100;
    U              h_alpha     = U(1.0);
    int64_t        batch_count = 2;

    rocblas_local_handle handle{arg};

    // Allocate device memory
    DEVICE_MEMCHECK(device_strided_batch_vector<T>, dx, (N, incx, stridex, batch_count));

    DAPI_EXPECT(rocblas_status_invalid_handle,
                rocblas_scal_strided_batched_fn,
                (nullptr, N, &h_alpha, dx, incx, stridex, batch_count));
    DAPI_EXPECT(rocblas_status_invalid_pointer,
                rocblas_scal_strided_batched_fn,
                (handle, N, nullptr, dx, incx, stridex, batch_count));
    DAPI_EXPECT(rocblas_status_invalid_pointer,
                rocblas_scal_strided_batched_fn,
                (handle, N, &h_alpha, nullptr, incx, stridex, batch_count));
}

template <typename T, typename U = T>
void testing_scal_strided_batched(const Arguments& arg)
{
    auto rocblas_scal_strided_batched_fn    = arg.api & c_API_FORTRAN
                                                  ? rocblas_scal_strided_batched<T, U, true>
                                                  : rocblas_scal_strided_batched<T, U, false>;
    auto rocblas_scal_strided_batched_fn_64 = arg.api & c_API_FORTRAN
                                                  ? rocblas_scal_strided_batched_64<T, U, true>
                                                  : rocblas_scal_strided_batched_64<T, U, false>;

    int64_t        N           = arg.N;
    int64_t        incx        = arg.incx;
    rocblas_stride stridex     = arg.stride_x;
    int64_t        batch_count = arg.batch_count;
    U              h_alpha     = arg.get_alpha<U>();

    bool    ab_striding  = arg.alpha_beta_stride;
    int64_t alpha_stride = ab_striding ? arg.stride_c : 0;

    rocblas_local_handle handle{arg};

    // argument sanity check before allocating invalid memory
    // --- do no checking for stride_x ---
    if(N <= 0 || incx <= 0 || batch_count <= 0)
    {
        CHECK_ROCBLAS_ERROR(rocblas_set_pointer_mode(handle, rocblas_pointer_mode_host));
        DAPI_CHECK(rocblas_scal_strided_batched_fn,
                   (handle, N, nullptr, nullptr, incx, stridex, batch_count));
        return;
    }

    // Naming: `h` is in CPU (host) memory(eg hx), `d` is in GPU (device) memory (eg dx).
    // Allocate host memory
    HOST_MEMCHECK(host_strided_batch_vector<T>, hx, (N, incx, stridex, batch_count));
    HOST_MEMCHECK(host_strided_batch_vector<T>, hx_gold, (N, incx, stridex, batch_count));
    HOST_MEMCHECK(host_strided_batch_vector<T>,
                  hx_orig,
                  (N, incx, stridex, batch_count)); // ROCBLAS-1467 diag
    HOST_MEMCHECK(host_vector<U>, halpha, (batch_count, alpha_stride));

    // Allocate device memory
    DEVICE_MEMCHECK(device_vector<U>, d_alpha, (batch_count, alpha_stride));

    // Assign host alpha (per-batch when alpha striding is enabled).
    rocblas_init_vector_alternating_sign(halpha, h_alpha);

    // Initialize the host vector.
    rocblas_init_vector(hx, arg, rocblas_client_alpha_sets_nan, true);

    hx_gold.copy_from(hx);
    hx_orig.copy_from(hx); // ROCBLAS-1467 diag: unscaled input

    double gpu_time_used, cpu_time_used;
    double rocblas_error_host   = 0.0;
    double rocblas_error_device = 0.0;
    if(arg.unit_check || arg.norm_check)
    {
        // Allocate device memory
        DEVICE_MEMCHECK(device_strided_batch_vector<T>, dx, (N, incx, stridex, batch_count));

        // copy data from CPU to device
        CHECK_HIP_ERROR(dx.transfer_from(hx));

        // Per-batch alpha (alpha striding) is only supported in device pointer mode.
        if(arg.pointer_mode_host && !ab_striding)
        {
            // GPU BLAS, rocblas_pointer_mode_host
            CHECK_ROCBLAS_ERROR(rocblas_set_pointer_mode(handle, rocblas_pointer_mode_host));
            handle.pre_test(arg);
            DAPI_CHECK(rocblas_scal_strided_batched_fn,
                       (handle, N, halpha, dx, incx, stridex, batch_count));
            handle.post_test(arg);

            // Transfer output from device to CPU
            CHECK_HIP_ERROR(hx.transfer_from(dx));
        }

        if(arg.pointer_mode_device)
        {
            CHECK_HIP_ERROR(dx.transfer_from(hx_gold));
            CHECK_HIP_ERROR(d_alpha.transfer_from(halpha));

            // GPU BLAS, rocblas_pointer_mode_device
            CHECK_ROCBLAS_ERROR(rocblas_set_pointer_mode(handle, rocblas_pointer_mode_device));
            handle.pre_test(arg);
            DAPI_CHECK(rocblas_scal_strided_batched_fn,
                       (handle, N, d_alpha, dx, incx, stridex, batch_count));
            handle.post_test(arg);

            if(arg.repeatability_check)
            {
                HOST_MEMCHECK(
                    host_strided_batch_vector<T>, hx_copy, (N, incx, stridex, batch_count));
                CHECK_HIP_ERROR(hx.transfer_from(dx));

                // multi-GPU support
                int device_id, device_count;
                CHECK_HIP_ERROR(limit_device_count(device_count, (int)arg.devices));

                for(int dev_id = 0; dev_id < device_count; dev_id++)
                {
                    CHECK_HIP_ERROR(hipGetDevice(&device_id));
                    if(device_id != dev_id)
                        CHECK_HIP_ERROR(hipSetDevice(dev_id));

                    //New rocblas handle for new device
                    rocblas_local_handle handle_copy{arg};

                    // Allocate device memory
                    DEVICE_MEMCHECK(
                        device_strided_batch_vector<T>, dx_copy, (N, incx, stridex, batch_count));
                    DEVICE_MEMCHECK(device_vector<U>, d_alpha_copy, (batch_count, alpha_stride));

                    CHECK_HIP_ERROR(d_alpha_copy.transfer_from(halpha));

                    CHECK_ROCBLAS_ERROR(
                        rocblas_set_pointer_mode(handle_copy, rocblas_pointer_mode_device));

                    for(int runs = 0; runs < arg.iters; runs++)
                    {
                        CHECK_HIP_ERROR(dx_copy.transfer_from(hx_gold));
                        DAPI_CHECK(rocblas_scal_strided_batched_fn,
                                   (handle, N, d_alpha_copy, dx_copy, incx, stridex, batch_count));
                        CHECK_HIP_ERROR(hx_copy.transfer_from(dx_copy));
                        unit_check_general<T>(1, N, incx, stridex, hx, hx_copy, batch_count);
                    }
                }
                return;
            }
        }

        // CPU BLAS
        cpu_time_used = get_time_us_no_sync();
        for(size_t b = 0; b < batch_count; b++)
        {
            ref_scal(N, halpha[b * alpha_stride], (T*)hx_gold[b], incx);
        }
        cpu_time_used = get_time_us_no_sync() - cpu_time_used;

        // ROCBLAS-1467 diag: accessors used by scal_diag::report
        auto diag_cpu   = [&](int64_t b) { return (const T*)hx_gold[b]; };
        auto diag_gpu   = [&](int64_t b) { return (const T*)hx[b]; };
        auto diag_orig  = [&](int64_t b) { return (const T*)hx_orig[b]; };
        auto diag_alpha = [&](int64_t b) { return halpha[b * alpha_stride]; };

        if(arg.pointer_mode_host && !ab_striding)
        {
            if(arg.unit_check)
            {
                scal_diag::report<T, U>("scal_strided_batched",
                                        "host_ptr_mode",
                                        N,
                                        incx,
                                        batch_count,
                                        diag_cpu,
                                        diag_gpu,
                                        diag_orig,
                                        diag_alpha);
                unit_check_general<T>(1, N, incx, stridex, hx_gold, hx, batch_count);
            }
            if(arg.norm_check)
            {
                rocblas_error_host
                    = norm_check_general<T>('F', 1, N, incx, stridex, hx_gold, hx, batch_count);
            }
        }

        if(arg.pointer_mode_device)
        {
            // Transfer output from device to CPU
            CHECK_HIP_ERROR(hx.transfer_from(dx));

            if(arg.unit_check)
            {
                if(scal_diag::report<T, U>("scal_strided_batched",
                                           "device_ptr_mode",
                                           N,
                                           incx,
                                           batch_count,
                                           diag_cpu,
                                           diag_gpu,
                                           diag_orig,
                                           diag_alpha))
                {
                    // ROCBLAS-1467 diag: sync and copy again to separate "kernel never
                    // wrote" from "first device->host copy was stale".
                    CHECK_HIP_ERROR(hipDeviceSynchronize());
                    HOST_MEMCHECK(
                        host_strided_batch_vector<T>, hx_recopy, (N, incx, stridex, batch_count));
                    CHECK_HIP_ERROR(hx_recopy.transfer_from(dx));
                    scal_diag::report<T, U>(
                        "scal_strided_batched",
                        "device_ptr_mode_recopy",
                        N,
                        incx,
                        batch_count,
                        diag_cpu,
                        [&](int64_t b) { return (const T*)hx_recopy[b]; },
                        diag_orig,
                        diag_alpha,
                        true);
                    rocblas_cout << "ROCBLAS-1467 scal_strided_batched device_base="
                                 << (const void*)dx[0] << " stride_x=" << stridex << std::endl;
                    scal_diag::report_readback_paths<T, U>(
                        "scal_strided_batched",
                        handle,
                        N,
                        incx,
                        batch_count,
                        [&](int64_t b) { return (T*)dx[b]; },
                        diag_cpu,
                        diag_orig,
                        diag_alpha);
                }
                unit_check_general<T>(1, N, incx, stridex, hx_gold, hx, batch_count);
            }

            if(arg.norm_check)
            {
                rocblas_error_device
                    = norm_check_general<T>('F', 1, N, incx, stridex, hx_gold, hx, batch_count);
            }
        }

    } // end of if unit/norm check

    if(arg.timing)
    {
        CHECK_ROCBLAS_ERROR(rocblas_set_pointer_mode(handle, rocblas_pointer_mode_host));

        size_t x_cached_size     = N * batch_count * sizeof(T);
        size_t flush_batch_count = calculate_flush_batch_count(
            arg.flush_batch_count, arg.flush_memory_size, x_cached_size);

        DEVICE_MEMCHECK(device_multiple_strided_batch_vector<T>,
                        dx_mult,
                        (N, incx, stridex, batch_count, flush_batch_count));

        // copy data from CPU to device
        CHECK_HIP_ERROR(dx_mult.broadcast_one_strided_batch_vector_from(hx));

        hipStream_t stream;
        CHECK_ROCBLAS_ERROR(rocblas_get_stream(handle, &stream));

        // Per-batch alpha (alpha striding) is only supported in device pointer mode.
        const U* alpha = halpha;
        if(ab_striding)
        {
            CHECK_ROCBLAS_ERROR(rocblas_set_pointer_mode(handle, rocblas_pointer_mode_device));
            CHECK_HIP_ERROR(d_alpha.transfer_from(halpha));
            alpha = d_alpha;
            handle.pre_test(arg);
        }

        auto lambda_to_benchmark = [&](int flush_index) {
            DAPI_DISPATCH(rocblas_scal_strided_batched_fn,
                          (handle, N, alpha, dx_mult[flush_index], incx, stridex, batch_count));
        };

        Benchmark<decltype(lambda_to_benchmark)> benchmark_scal_strided_batched(
            lambda_to_benchmark, stream, arg, flush_batch_count);

        benchmark_scal_strided_batched.run_timer();

        if(ab_striding)
            handle.post_test(arg);

        ArgumentModel<e_N, e_alpha, e_incx, e_stride_x, e_batch_count>{}.log_args<T>(
            rocblas_cout,
            arg,
            benchmark_scal_strided_batched.get_hot_time(),
            scal_gflop_count<T, U>(N),
            scal_gbyte_count<T>(N),
            cpu_time_used,
            rocblas_error_host,
            rocblas_error_device);
    }
}
