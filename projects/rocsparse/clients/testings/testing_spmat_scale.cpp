/* ************************************************************************
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights Reserved.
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

// Generic driver shared by every format. It takes an already-initialized host matrix \p hA,
// allocates C with the same layout, runs rocsparse_spmat_scale with host and device scalar alpha
// (and in place) and validates the result against a host reference C = alpha * A.
template <typename T, typename HostMatrix, typename DeviceMatrix>
static void testing_spmat_scale_dispatch(const Arguments& arg, HostMatrix& hA)
{
    T h_alpha = arg.get_alpha<T>();

    device_vector<T> d_alpha(1);
    CHECK_HIP_ERROR(hipMemcpy(d_alpha, &h_alpha, sizeof(T), hipMemcpyHostToDevice));

    // Create rocsparse handle
    rocsparse_local_handle handle;

    // alpha as a self-describing scalar descriptor, in host and device memory.
    rocsparse_dnvec_descr alpha_host;
    CHECK_ROCSPARSE_ERROR(rocsparse_dnvec_descr_create_scalar(handle,
                                                              &alpha_host,
                                                              rocsparse_pointer_mode_host,
                                                              get_datatype<T>(),
                                                              &h_alpha,
                                                              &h_alpha,
                                                              nullptr));
    rocsparse_dnvec_descr alpha_device;
    CHECK_ROCSPARSE_ERROR(rocsparse_dnvec_descr_create_scalar(handle,
                                                              &alpha_device,
                                                              rocsparse_pointer_mode_device,
                                                              get_datatype<T>(),
                                                              (const void*)(const T*)d_alpha,
                                                              (void*)(T*)d_alpha,
                                                              nullptr));

    // Declare device matrix A (the source).
    DeviceMatrix dA(hA);

    // Target C carries the same sparsity pattern as A (spmat_scale does not copy the pattern; it
    // only writes C's values = alpha * A's values).
    DeviceMatrix dC(dA);

    rocsparse_local_spmat mat_A(dA), mat_C(dC);

    if(arg.unit_check)
    {
        // Compute C on host: C = alpha * A (same layout as A, values scaled by alpha).
        HostMatrix   hC(hA);
        const size_t nvalues = hC.val.size();
        for(size_t i = 0; i < nvalues; ++i)
        {
            hC.val[i] = h_alpha * hA.val[i];
        }

        // Out-of-place, host scalar alpha (needed by the hipSPARSE SpGEAM use case).
        for(int32_t i = 0; i < 2; i++)
        {
            CHECK_ROCSPARSE_ERROR(rocsparse_spmat_scale(handle, alpha_host, mat_A, mat_C, nullptr));
            hC.near_check(dC);
        }

        // Out-of-place, device scalar alpha.
        for(int32_t i = 0; i < 2; i++)
        {
            CHECK_ROCSPARSE_ERROR(
                rocsparse_spmat_scale(handle, alpha_device, mat_A, mat_C, nullptr));
            hC.near_check(dC);
        }

        // In-place scaling: target == source. Use a fresh copy of A so the reference still holds.
        DeviceMatrix          dInplace(dA);
        rocsparse_local_spmat mat_inplace(dInplace);
        CHECK_ROCSPARSE_ERROR(
            rocsparse_spmat_scale(handle, alpha_host, mat_inplace, mat_inplace, nullptr));
        hC.near_check(dInplace);
    }

    if(arg.timing)
    {
        int32_t number_cold_calls = 2;
        int32_t number_hot_calls  = arg.iters;

        // Warm up
        for(int32_t iter = 0; iter < number_cold_calls; ++iter)
        {
            CHECK_ROCSPARSE_ERROR(rocsparse_spmat_scale(handle, alpha_host, mat_A, mat_C, nullptr));
        }

        double gpu_solve_time_used = get_time_us();

        // Performance run
        for(int32_t iter = 0; iter < number_hot_calls; ++iter)
        {
            CHECK_ROCSPARSE_ERROR(rocsparse_spmat_scale(handle, alpha_host, mat_A, mat_C, nullptr));
        }

        gpu_solve_time_used = (get_time_us() - gpu_solve_time_used) / number_hot_calls;

        // C = alpha * A : read A's values and write C's values.
        const double nvalues     = static_cast<double>(hA.val.size());
        double       gbyte_count = (sizeof(T) * (2.0 * nvalues)) / 1e9;

        double gpu_gbyte = get_gpu_gbyte(gpu_solve_time_used, gbyte_count);

        display_timing_info(display_key_t::M,
                            arg.M,
                            display_key_t::N,
                            arg.N,
                            display_key_t::alpha,
                            h_alpha,
                            display_key_t::bandwidth,
                            gpu_gbyte,
                            display_key_t::time_ms,
                            get_gpu_time_msec(gpu_solve_time_used));
    }

    CHECK_ROCSPARSE_ERROR(rocsparse_destroy_dnvec_descr(alpha_host));
    CHECK_ROCSPARSE_ERROR(rocsparse_destroy_dnvec_descr(alpha_device));
}

template <typename I, typename J, typename T>
void testing_spmat_scale(const Arguments& arg)
{
    rocsparse_index_base base = arg.baseA;

    const bool            to_int    = arg.timing ? false : true;
    static constexpr bool full_rank = false;

    switch(arg.formatA)
    {
    case rocsparse_format_coo:
    {
        I                                 m = arg.M, n = arg.N;
        rocsparse_matrix_factory<T, I, I> matrix_factory(arg, to_int, full_rank);
        host_coo_matrix<T, I>             hA;
        matrix_factory.init_coo(hA, m, n, base);
        testing_spmat_scale_dispatch<T, host_coo_matrix<T, I>, device_coo_matrix<T, I>>(arg, hA);
        break;
    }
    case rocsparse_format_coo_aos:
    {
        I                                 m = arg.M, n = arg.N;
        rocsparse_matrix_factory<T, I, I> matrix_factory(arg, to_int, full_rank);
        host_coo_aos_matrix<T, I>         hA;
        matrix_factory.init_coo_aos(hA, m, n, base);
        testing_spmat_scale_dispatch<T, host_coo_aos_matrix<T, I>, device_coo_aos_matrix<T, I>>(arg,
                                                                                                hA);
        break;
    }
    case rocsparse_format_csr:
    {
        J                                 m = arg.M, n = arg.N;
        rocsparse_matrix_factory<T, I, J> matrix_factory(arg, to_int, full_rank);
        host_csr_matrix<T, I, J>          hA;
        matrix_factory.init_csr(hA, m, n, base);
        testing_spmat_scale_dispatch<T, host_csr_matrix<T, I, J>, device_csr_matrix<T, I, J>>(arg,
                                                                                              hA);
        break;
    }
    case rocsparse_format_csc:
    {
        J                                 m = arg.M, n = arg.N;
        rocsparse_matrix_factory<T, I, J> matrix_factory(arg, to_int, full_rank);
        host_csc_matrix<T, I, J>          hA;
        matrix_factory.init_csc(hA, m, n, base);
        testing_spmat_scale_dispatch<T, host_csc_matrix<T, I, J>, device_csc_matrix<T, I, J>>(arg,
                                                                                              hA);
        break;
    }
    case rocsparse_format_bsr:
    {
        rocsparse_matrix_factory<T, I, J> matrix_factory(arg, to_int, full_rank);
        host_gebsr_matrix<T, I, J>        hA;
        J                                 block_dim = arg.block_dim;
        J                                 mb        = (arg.M + block_dim - 1) / block_dim;
        J                                 nb        = (arg.N + block_dim - 1) / block_dim;
        matrix_factory.init_gebsr(hA, mb, nb, block_dim, block_dim, base);
        testing_spmat_scale_dispatch<T, host_gebsr_matrix<T, I, J>, device_gebsr_matrix<T, I, J>>(
            arg, hA);
        break;
    }
    case rocsparse_format_ell:
    {
        I                                 m = arg.M, n = arg.N;
        rocsparse_matrix_factory<T, I, I> matrix_factory(arg, to_int, full_rank);
        host_ell_matrix<T, I>             hA;
        matrix_factory.init_ell(hA, m, n, base);
        testing_spmat_scale_dispatch<T, host_ell_matrix<T, I>, device_ell_matrix<T, I>>(arg, hA);
        break;
    }
    case rocsparse_format_sell:
    {
        // The SELL matrix factory requires a single index type (I == J).
        I                                 m = arg.M, n = arg.N;
        rocsparse_matrix_factory<T, I, I> matrix_factory(arg, to_int, full_rank);
        host_sell_matrix<T, I, I>         hA;
        matrix_factory.init_sell(hA, m, n, arg.sell_slice_size, base);
        testing_spmat_scale_dispatch<T, host_sell_matrix<T, I, I>, device_sell_matrix<T, I, I>>(arg,
                                                                                                hA);
        break;
    }
    case rocsparse_format_bell:
    {
        // The Blocked-ELL matrix factory requires a single index type (I == J).
        I                                 m = arg.M, n = arg.N;
        I                                 block_dim = arg.block_dim;
        rocsparse_matrix_factory<T, I, I> matrix_factory(arg, to_int, full_rank);
        host_bell_matrix<T, I>            hA;
        matrix_factory.init_bell(hA, m, n, block_dim, base);
        testing_spmat_scale_dispatch<T, host_bell_matrix<T, I>, device_bell_matrix<T, I>>(arg, hA);
        break;
    }
    }
}

void testing_spmat_scale_extra(const Arguments& arg) {}

#define INSTANTIATE(ITYPE, JTYPE, TTYPE)                                                  \
    template void testing_spmat_scale<ITYPE, JTYPE, TTYPE>(const Arguments& arg)

INSTANTIATE(int32_t, int32_t, float);
INSTANTIATE(int32_t, int32_t, double);
INSTANTIATE(int32_t, int32_t, rocsparse_float_complex);
INSTANTIATE(int32_t, int32_t, rocsparse_double_complex);
INSTANTIATE(int64_t, int32_t, float);
INSTANTIATE(int64_t, int32_t, double);
INSTANTIATE(int64_t, int32_t, rocsparse_float_complex);
INSTANTIATE(int64_t, int32_t, rocsparse_double_complex);
INSTANTIATE(int64_t, int64_t, float);
INSTANTIATE(int64_t, int64_t, double);
INSTANTIATE(int64_t, int64_t, rocsparse_float_complex);
INSTANTIATE(int64_t, int64_t, rocsparse_double_complex);
