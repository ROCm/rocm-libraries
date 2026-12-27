/*! \file */
/* ************************************************************************
 * Copyright (C) 2019-2026 Advanced Micro Devices, Inc. All rights Reserved.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
 * THE SOFTWARE.
 *
 * ************************************************************************ */

#include "testing.hpp"

namespace
{
    // Run the generic identity permutation for one index type and compare with the host identity.
    template <typename I>
    void check_set_identity_permutation(rocsparse_local_handle& handle,
                                        int64_t                 n,
                                        rocsparse_indextype     indextype)
    {
        host_vector<I>   hp(n);
        host_vector<I>   hp_gold(n);
        device_vector<I> dp(n);

        CHECK_ROCSPARSE_ERROR(
            testing::rocsparse_set_identity_permutation(handle, n, dp, indextype));

        CHECK_HIP_ERROR(hipMemcpy(hp, dp, sizeof(I) * n, hipMemcpyDeviceToHost));

        for(int64_t i = 0; i < n; ++i)
        {
            hp_gold[i] = static_cast<I>(i);
        }

        hp_gold.unit_check(hp);
    }
}

template <typename T>
void testing_identity_bad_arg(const Arguments& arg)
{
    rocsparse_local_handle local_handle;
    rocsparse_handle       handle = local_handle;

    {
        rocsparse_int  n = 100;
        rocsparse_int* p = (rocsparse_int*)0x4;

        bad_arg_analysis(rocsparse_create_identity_permutation, handle, n, p);
    }

    // The generic entry point has to validate its arguments as the legacy one does. The
    // variable names are the argument names reported by the library.
    {
        int64_t             n            = 100;
        void*               p            = (void*)0x4;
        rocsparse_indextype indextypes[] = {rocsparse_indextype_i32, rocsparse_indextype_i64};
        for(rocsparse_indextype indextype : indextypes)
        {
            bad_arg_analysis(rocsparse_set_identity_permutation, handle, n, p, indextype);
        }
    }

    // Empty calls validate the handle before the empty quick return.
    EXPECT_ROCSPARSE_STATUS(
        rocsparse_set_identity_permutation(nullptr, 0, nullptr, rocsparse_indextype_i32),
        rocsparse_status_invalid_handle);
    EXPECT_ROCSPARSE_STATUS(
        rocsparse_set_identity_permutation(nullptr, 0, nullptr, rocsparse_indextype_i64),
        rocsparse_status_invalid_handle);
    EXPECT_ROCSPARSE_STATUS(
        rocsparse_set_identity_permutation(handle, 0, nullptr, rocsparse_indextype_i32),
        rocsparse_status_success);

    // The deprecated u16 index type is not supported, also for an empty call.
    EXPECT_ROCSPARSE_STATUS(
        rocsparse_set_identity_permutation(handle, 0, nullptr, static_cast<rocsparse_indextype>(1)),
        rocsparse_status_not_implemented);
}

template <typename T>
void testing_identity(const Arguments& arg)
{
    rocsparse_int N = arg.N;

    // Create rocsparse handle
    rocsparse_local_handle handle(arg);

    // Allocate host memory
    host_vector<rocsparse_int> hp(N);
    host_vector<rocsparse_int> hp_gold(N);

    // Allocate device memory
    device_vector<rocsparse_int> dp(N);

    if(arg.unit_check)
    {
        CHECK_ROCSPARSE_ERROR(testing::rocsparse_create_identity_permutation(handle, N, dp));

        // Copy output to host
        CHECK_HIP_ERROR(hipMemcpy(hp, dp, sizeof(rocsparse_int) * N, hipMemcpyDeviceToHost));

        // CPU identity
        for(rocsparse_int i = 0; i < N; ++i)
        {
            hp_gold[i] = i;
        }

        hp_gold.unit_check(hp);

        // The generic entry point has to produce the same identity for both index types.
        check_set_identity_permutation<int32_t>(handle, N, rocsparse_indextype_i32);
        check_set_identity_permutation<int64_t>(handle, N, rocsparse_indextype_i64);
    }

    if(arg.timing)
    {

        const double gpu_time_used = rocsparse_clients::run_benchmark(
            arg, rocsparse_create_identity_permutation, handle, N, dp);

        double gbyte_count = identity_gbyte_count<T>(N);
        double gpu_gbyte   = get_gpu_gbyte(gpu_time_used, gbyte_count);
        display_timing_info(display_key_t::N,
                            N,
                            display_key_t::bandwidth,
                            gpu_gbyte,
                            display_key_t::time_ms,
                            get_gpu_time_msec(gpu_time_used));
    }
}

#define INSTANTIATE(TYPE)                                               \
    template void testing_identity_bad_arg<TYPE>(const Arguments& arg); \
    template void testing_identity<TYPE>(const Arguments& arg)
INSTANTIATE(float);
INSTANTIATE(double);
INSTANTIATE(rocsparse_float_complex);
INSTANTIATE(rocsparse_double_complex);
void testing_identity_extra(const Arguments& arg) {}
