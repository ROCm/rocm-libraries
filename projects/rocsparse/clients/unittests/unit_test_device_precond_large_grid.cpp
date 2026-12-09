/*! \file */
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

//
// csric0, csrilu0 and csrildlt0 on a matrix with so many rows that the one-wavefront-per-row
// launch needs more work-items than a dispatch can address.
//
// The kernels (library/src/precond/{csric0,csrilu0,csrildlt0}/*_kernel_*.cpp) launch
// ceil(m * wavefront_size / 256) blocks of 256 threads without clamping grid.x. A dispatch
// holds its grid as a 32-bit count of work-items, so grid.x * 256 must not exceed 2^32 - 1,
// that is grid.x <= 16,777,215. The first row count past it is
//
//     m = 4,294,967,040 / wavefront_size + 1      (67,108,861 on wave64)
//
// There the launch is rejected with "invalid configuration argument", and since the launch
// error is only looked at when ROCSPARSE_DEBUG_KERNEL_LAUNCH is set, the routines return
// success with the matrix left unfactored (ROCM-35548).
//
// All three tests use a "half-stride" matrix: with h = ceil(m / 2), the rows i < h couple to
// nothing and the row i >= h couples to the row i - h only. The factorization is therefore
// two levels deep, not a serial chain, every row stores its diagonal, and the incomplete
// factorization creates no fill, so it equals the exact one. The values are chosen so that
// the factor is exactly representable and differs from the input in every row i >= h:
//
//   csric0     lower triangle of [ 25 I  15 I ]   L = [ 5 I  0   ]
//                                [ 15 I  25 I ]       [ 3 I  4 I ]
//              (SPD, strictly diagonally dominant; 25 = 5^2, 15 / 5 = 3, 25 - 3^2 = 4^2)
//
//   csrildlt0  lower triangle of [ 4 I  2 I ]     L = [ 1   0 ]   D = [ 4 I  0   ]
//                                [ 2 I  6 I ]         [ 0.5 1 ]       [ 0    5 I ]
//              (stored as L strictly lower and D on the diagonal; 2 / 4 = 0.5,
//               6 - 0.5^2 * 4 = 5)
//
//   csrilu0    full matrix       [ 4 I  2 I ]     L = [ 1   0 ]   U = [ 4 I  2 I ]
//                                [ 2 I  5 I ]         [ 0.5 1 ]       [ 0    4 I ]
//              (stored as L strictly lower and U on and above the diagonal;
//               5 - 0.5 * 2 = 4). The rows i < h are the same in A and in U, only the
//               rows i >= h tell a factored matrix from an untouched one.
//
// The matrices are generated and checked on the device. They take 1.5 entries per row for
// csric0 and csrildlt0 and 2 for csrilu0, i.e. 1.1 GB and 1.6 GB for 67 million rows.
//
// The test at m - 1 rows is the control of each: it launches the largest grid that still
// fits and must pass before and after the fix.
//

#include "unit_test_device_precond_common.hpp"

#include <cstdint>
#include <string>
#include <vector>

using namespace precond_ut;

namespace
{
    constexpr int     block_size     = 256;
    constexpr int64_t max_grid_x     = 16777215; // (2^32 - 1) / block_size
    constexpr int64_t max_work_items = max_grid_x * block_size; // 4,294,967,040
    constexpr float   check_relative = 1.0e-5f;

    // The device must hold this many times the matrix: the buffers of the routines and the
    // analysis data of the rows come on top of it.
    constexpr size_t matrix_memory_factor = 4;

    // csric0
    constexpr float ic_a_diag   = 25.0f;
    constexpr float ic_a_off    = 15.0f;
    constexpr float ic_l_first  = 5.0f;
    constexpr float ic_l_off    = 3.0f;
    constexpr float ic_l_second = 4.0f;

    // csrildlt0
    constexpr float ldlt_a_first  = 4.0f;
    constexpr float ldlt_a_off    = 2.0f;
    constexpr float ldlt_a_second = 6.0f;
    constexpr float ldlt_d_first  = 4.0f;
    constexpr float ldlt_l_off    = 0.5f;
    constexpr float ldlt_d_second = 5.0f;

    // csrilu0
    constexpr float ilu_a_first  = 4.0f;
    constexpr float ilu_a_upper  = 2.0f;
    constexpr float ilu_a_lower  = 2.0f;
    constexpr float ilu_a_second = 5.0f;
    constexpr float ilu_u_first  = 4.0f;
    constexpr float ilu_u_upper  = 2.0f;
    constexpr float ilu_l_lower  = 0.5f;
    constexpr float ilu_u_second = 4.0f;

    __device__ inline int64_t thread_index()
    {
        return static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    }

    // Lower triangle: row i starts at i for i < h (the diagonal only) and at 2 * i - h
    // after (the entries (i, i - h) and (i, i)).
    __host__ __device__ inline int64_t lower_start(int64_t i, int64_t h)
    {
        return (i < h) ? i : 2 * i - h;
    }

    // Full matrix with u = m - h rows of the first half that couple to row i + h: row i
    // starts at 2 * i for i < u (the entries (i, i) and (i, i + h)), at u + i for the
    // other rows of the first half (the diagonal only) and at 2 * i + u - h after (the
    // entries (i, i - h) and (i, i)).
    __host__ __device__ inline int64_t full_start(int64_t i, int64_t u, int64_t h)
    {
        return (i < u) ? 2 * i : ((i < h) ? u + i : 2 * i + u - h);
    }

    // Fills the lower triangle of the half-stride matrix, base zero.
    template <typename I>
    __global__ void lower_fill(int64_t m,
                               int64_t h,
                               I*      ptr,
                               I*      ind,
                               float*  val,
                               float   first_diag,
                               float   off_diag,
                               float   second_diag)
    {
        const int64_t i = thread_index();
        if(i > m)
        {
            return;
        }

        const int64_t start = lower_start(i, h);
        ptr[i]              = static_cast<I>(start);
        if(i == m)
        {
            return;
        }

        if(i < h)
        {
            ind[start] = static_cast<I>(i);
            val[start] = first_diag;
        }
        else
        {
            ind[start]     = static_cast<I>(i - h);
            val[start]     = off_diag;
            ind[start + 1] = static_cast<I>(i);
            val[start + 1] = second_diag;
        }
    }

    // Fills the full half-stride matrix, base zero.
    template <typename I>
    __global__ void full_fill(int64_t m, int64_t h, I* ptr, I* ind, float* val)
    {
        const int64_t i = thread_index();
        if(i > m)
        {
            return;
        }

        const int64_t u     = m - h;
        const int64_t start = full_start(i, u, h);
        ptr[i]              = static_cast<I>(start);
        if(i == m)
        {
            return;
        }

        if(i < h)
        {
            ind[start] = static_cast<I>(i);
            val[start] = ilu_a_first;
            if(i < u)
            {
                ind[start + 1] = static_cast<I>(i + h);
                val[start + 1] = ilu_a_upper;
            }
        }
        else
        {
            ind[start]     = static_cast<I>(i - h);
            val[start]     = ilu_a_lower;
            ind[start + 1] = static_cast<I>(i);
            val[start + 1] = ilu_a_second;
        }
    }

    __device__ bool differs(float got, float want)
    {
        // Written so that NaN counts as a mismatch.
        return !(fabsf(got - want) <= check_relative * want);
    }

    __device__ void record(bool bad, int64_t i, unsigned long long* counters)
    {
        if(bad)
        {
            atomicAdd(counters, 1ULL);
            atomicMin(counters + 1, static_cast<unsigned long long>(i));
        }
    }

    // Counts the rows of the lower triangle whose result is not the expected one and records
    // the first of them.
    __global__ void lower_check(int64_t             m,
                                int64_t             h,
                                const float*        val,
                                float               want_first,
                                float               want_off,
                                float               want_second,
                                unsigned long long* counters)
    {
        const int64_t i = thread_index();
        if(i >= m)
        {
            return;
        }

        const int64_t start = lower_start(i, h);
        const bool    bad
            = (i < h) ? differs(val[start], want_first)
                      : (differs(val[start], want_off) || differs(val[start + 1], want_second));
        record(bad, i, counters);
    }

    // The same for the full matrix.
    __global__ void full_check(int64_t m, int64_t h, const float* val, unsigned long long* counters)
    {
        const int64_t i = thread_index();
        if(i >= m)
        {
            return;
        }

        const int64_t u     = m - h;
        const int64_t start = full_start(i, u, h);
        bool          bad;
        if(i < u)
        {
            bad = differs(val[start], ilu_u_first) || differs(val[start + 1], ilu_u_upper);
        }
        else if(i < h)
        {
            bad = differs(val[start], ilu_u_first);
        }
        else
        {
            bad = differs(val[start], ilu_l_lower) || differs(val[start + 1], ilu_u_second);
        }
        record(bad, i, counters);
    }

    int64_t blocks_for(int64_t count)
    {
        return (count + block_size - 1) / block_size;
    }

    // Empty when the device is large enough for the matrix, otherwise the reason to skip.
    std::string memory_shortage(size_t matrix_bytes)
    {
        size_t free_bytes  = 0;
        size_t total_bytes = 0;
        if(hipMemGetInfo(&free_bytes, &total_bytes) == hipSuccess
           && free_bytes >= matrix_memory_factor * matrix_bytes)
        {
            return {};
        }
        return "Insufficient device memory: need about "
               + std::to_string(matrix_memory_factor * matrix_bytes) + " bytes";
    }

    // Runs `launch` on a counter pair on the device and expects that no row differs.
    template <typename Launch>
    void expect_exact_factor(int64_t m, Launch launch)
    {
        device_vector<unsigned long long> counters{
            std::vector<unsigned long long>{0ULL, static_cast<unsigned long long>(INT64_MAX)}};
        ASSERT_TRUE(counters.ptr);
        launch(counters.ptr);
        ASSERT_EQ(hipGetLastError(), hipSuccess);
        ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);

        const std::vector<unsigned long long> result = to_host(counters);
        EXPECT_EQ(result[0], 0ULL)
            << result[0] << " of " << m << " rows do not hold the exact factor, the first is row "
            << result[1];
    }

    // Owns a CSR descriptor of the generic API.
    struct spmat_guard
    {
        rocsparse_spmat_descr mat = nullptr;

        spmat_guard() = default;

        ~spmat_guard()
        {
            if(mat)
                (void)rocsparse_destroy_spmat_descr(mat);
        }

        spmat_guard(const spmat_guard&)            = delete;
        spmat_guard& operator=(const spmat_guard&) = delete;
    };

    std::string trace_of(rocsparse_handle handle, int64_t m)
    {
        return "m " + std::to_string(m) + ", wavefront size "
               + std::to_string(handle->wavefront_size);
    }

    // csric0 on the half-stride matrix with m rows, compared with the exact factor.
    void run_csric0_half_stride(rocsparse_handle handle, int64_t m)
    {
        SCOPED_TRACE(trace_of(handle, m));

        const int64_t h   = (m + 1) / 2;
        const int64_t nnz = 2 * m - h;

        const std::string shortage
            = memory_shortage(static_cast<size_t>(m + 1) * sizeof(rocsparse_int)
                              + static_cast<size_t>(nnz) * (sizeof(rocsparse_int) + sizeof(float)));
        if(!shortage.empty())
        {
            GTEST_SKIP() << shortage;
        }

        device_vector<rocsparse_int> dptr{static_cast<size_t>(m + 1)};
        device_vector<rocsparse_int> dind{static_cast<size_t>(nnz)};
        device_vector<float>         dval{static_cast<size_t>(nnz)};
        ASSERT_TRUE(dptr.ptr && dind.ptr && dval.ptr);

        (void)hipGetLastError();
        hipLaunchKernelGGL((lower_fill<rocsparse_int>),
                           dim3(blocks_for(m + 1)),
                           dim3(block_size),
                           0,
                           0,
                           m,
                           h,
                           dptr.ptr,
                           dind.ptr,
                           dval.ptr,
                           ic_a_diag,
                           ic_a_off,
                           ic_a_diag);
        ASSERT_EQ(hipGetLastError(), hipSuccess);
        ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);

        descr_info di;
        ASSERT_TRUE(di.descr && di.info);

        size_t buffer_size = 0;
        ASSERT_EQ(rocsparse_scsric0_buffer_size(handle,
                                                static_cast<rocsparse_int>(m),
                                                static_cast<rocsparse_int>(nnz),
                                                di.descr,
                                                dval.ptr,
                                                dptr.ptr,
                                                dind.ptr,
                                                di.info,
                                                &buffer_size),
                  rocsparse_status_success);
        device_vector<char> buffer{buffer_size ? buffer_size : size_t{1}};
        ASSERT_TRUE(buffer.ptr);

        ASSERT_EQ(rocsparse_scsric0_analysis(handle,
                                             static_cast<rocsparse_int>(m),
                                             static_cast<rocsparse_int>(nnz),
                                             di.descr,
                                             dval.ptr,
                                             dptr.ptr,
                                             dind.ptr,
                                             di.info,
                                             rocsparse_analysis_policy_reuse,
                                             rocsparse_solve_policy_auto,
                                             buffer.ptr),
                  rocsparse_status_success);
        ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);

        // The launch error is read right after the call, so that it is seen whether or not
        // ROCSPARSE_DEBUG_KERNEL_LAUNCH is set.
        (void)hipGetLastError();
        const rocsparse_status status       = rocsparse_scsric0(handle,
                                                          static_cast<rocsparse_int>(m),
                                                          static_cast<rocsparse_int>(nnz),
                                                          di.descr,
                                                          dval.ptr,
                                                          dptr.ptr,
                                                          dind.ptr,
                                                          di.info,
                                                          rocsparse_solve_policy_auto,
                                                          buffer.ptr);
        const hipError_t       launch_error = hipGetLastError();
        ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);

        EXPECT_EQ(status, rocsparse_status_success);
        EXPECT_EQ(launch_error, hipSuccess) << hipGetErrorString(launch_error);

        rocsparse_int position = -2;
        EXPECT_EQ(rocsparse_csric0_zero_pivot(handle, di.info, &position),
                  rocsparse_status_success);
        EXPECT_EQ(position, -1);

        // The factor, whatever the status said.
        expect_exact_factor(m, [&](unsigned long long* counters) {
            hipLaunchKernelGGL(lower_check,
                               dim3(blocks_for(m)),
                               dim3(block_size),
                               0,
                               0,
                               m,
                               h,
                               dval.ptr,
                               ic_l_first,
                               ic_l_off,
                               ic_l_second,
                               counters);
        });
    }

    // csrilu0 on the half-stride matrix with m rows, compared with the exact factor.
    void run_csrilu0_half_stride(rocsparse_handle handle, int64_t m)
    {
        SCOPED_TRACE(trace_of(handle, m));

        const int64_t h   = (m + 1) / 2;
        const int64_t u   = m - h;
        const int64_t nnz = 3 * m - 2 * h;

        const std::string shortage
            = memory_shortage(static_cast<size_t>(m + 1) * sizeof(rocsparse_int)
                              + static_cast<size_t>(nnz) * (sizeof(rocsparse_int) + sizeof(float)));
        if(!shortage.empty())
        {
            GTEST_SKIP() << shortage;
        }

        device_vector<rocsparse_int> dptr{static_cast<size_t>(m + 1)};
        device_vector<rocsparse_int> dind{static_cast<size_t>(nnz)};
        device_vector<float>         dval{static_cast<size_t>(nnz)};
        ASSERT_TRUE(dptr.ptr && dind.ptr && dval.ptr);

        (void)hipGetLastError();
        hipLaunchKernelGGL((full_fill<rocsparse_int>),
                           dim3(blocks_for(m + 1)),
                           dim3(block_size),
                           0,
                           0,
                           m,
                           h,
                           dptr.ptr,
                           dind.ptr,
                           dval.ptr);
        ASSERT_EQ(hipGetLastError(), hipSuccess);
        ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);

        // The row pointer of the last row, a check of the layout of the generator.
        rocsparse_int last = 0;
        ASSERT_EQ(hipMemcpy(&last, dptr.ptr + m, sizeof(last), hipMemcpyDeviceToHost), hipSuccess);
        ASSERT_EQ(static_cast<int64_t>(last), nnz);
        ASSERT_EQ(full_start(m, u, h), nnz);

        descr_info di;
        ASSERT_TRUE(di.descr && di.info);

        size_t buffer_size = 0;
        ASSERT_EQ(rocsparse_scsrilu0_buffer_size(handle,
                                                 static_cast<rocsparse_int>(m),
                                                 static_cast<rocsparse_int>(nnz),
                                                 di.descr,
                                                 dval.ptr,
                                                 dptr.ptr,
                                                 dind.ptr,
                                                 di.info,
                                                 &buffer_size),
                  rocsparse_status_success);
        device_vector<char> buffer{buffer_size ? buffer_size : size_t{1}};
        ASSERT_TRUE(buffer.ptr);

        ASSERT_EQ(rocsparse_scsrilu0_analysis(handle,
                                              static_cast<rocsparse_int>(m),
                                              static_cast<rocsparse_int>(nnz),
                                              di.descr,
                                              dval.ptr,
                                              dptr.ptr,
                                              dind.ptr,
                                              di.info,
                                              rocsparse_analysis_policy_reuse,
                                              rocsparse_solve_policy_auto,
                                              buffer.ptr),
                  rocsparse_status_success);
        ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);

        // The launch error is read right after the call, so that it is seen whether or not
        // ROCSPARSE_DEBUG_KERNEL_LAUNCH is set.
        (void)hipGetLastError();
        const rocsparse_status status       = rocsparse_scsrilu0(handle,
                                                           static_cast<rocsparse_int>(m),
                                                           static_cast<rocsparse_int>(nnz),
                                                           di.descr,
                                                           dval.ptr,
                                                           dptr.ptr,
                                                           dind.ptr,
                                                           di.info,
                                                           rocsparse_solve_policy_auto,
                                                           buffer.ptr);
        const hipError_t       launch_error = hipGetLastError();
        ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);

        EXPECT_EQ(status, rocsparse_status_success);
        EXPECT_EQ(launch_error, hipSuccess) << hipGetErrorString(launch_error);

        rocsparse_int position = -2;
        EXPECT_EQ(rocsparse_csrilu0_zero_pivot(handle, di.info, &position),
                  rocsparse_status_success);
        EXPECT_EQ(position, -1);

        // The factor, whatever the status said.
        expect_exact_factor(m, [&](unsigned long long* counters) {
            hipLaunchKernelGGL(
                full_check, dim3(blocks_for(m)), dim3(block_size), 0, 0, m, h, dval.ptr, counters);
        });
    }

    // csrildlt0 (spildlt0 of the generic API) on the half-stride matrix with m rows,
    // compared with the exact factor.
    void run_csrildlt0_half_stride(rocsparse_handle handle, int64_t m)
    {
        using A = api<Kind::ildlt>;
        SCOPED_TRACE(trace_of(handle, m));

        const int64_t h   = (m + 1) / 2;
        const int64_t nnz = 2 * m - h;

        const std::string shortage
            = memory_shortage(static_cast<size_t>(m + 1) * sizeof(int32_t)
                              + static_cast<size_t>(nnz) * (sizeof(int32_t) + sizeof(float)));
        if(!shortage.empty())
        {
            GTEST_SKIP() << shortage;
        }

        device_vector<int32_t> dptr{static_cast<size_t>(m + 1)};
        device_vector<int32_t> dind{static_cast<size_t>(nnz)};
        device_vector<float>   dval{static_cast<size_t>(nnz)};
        ASSERT_TRUE(dptr.ptr && dind.ptr && dval.ptr);

        (void)hipGetLastError();
        hipLaunchKernelGGL((lower_fill<int32_t>),
                           dim3(blocks_for(m + 1)),
                           dim3(block_size),
                           0,
                           0,
                           m,
                           h,
                           dptr.ptr,
                           dind.ptr,
                           dval.ptr,
                           ldlt_a_first,
                           ldlt_a_off,
                           ldlt_a_second);
        ASSERT_EQ(hipGetLastError(), hipSuccess);
        ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);

        spmat_guard matrix;
        ASSERT_EQ(rocsparse_create_csr_descr(&matrix.mat,
                                             m,
                                             m,
                                             nnz,
                                             dptr.ptr,
                                             dind.ptr,
                                             dval.ptr,
                                             it_of<int32_t>(),
                                             it_of<int32_t>(),
                                             rocsparse_index_base_zero,
                                             dt_of<float>()),
                  rocsparse_status_success);

        descr_guard<Kind::ildlt> guard(handle);
        auto&                    descr = guard.descr;
        ASSERT_EQ(A::create(handle, &descr), rocsparse_status_success);
        const rocsparse_spildlt0_alg    alg      = rocsparse_spildlt0_alg_default;
        const rocsparse_datatype        dtype    = dt_of<float>();
        const rocsparse_analysis_policy policy   = rocsparse_analysis_policy_reuse;
        const double                    sing_tol = 1.0e-12;
        ASSERT_EQ(set_value<Kind::ildlt>(handle, descr, In::alg, &alg, sizeof(alg)),
                  rocsparse_status_success);
        ASSERT_EQ(set_value<Kind::ildlt>(handle, descr, In::dtype, &dtype, sizeof(dtype)),
                  rocsparse_status_success);
        ASSERT_EQ(set_value<Kind::ildlt>(handle, descr, In::policy, &policy, sizeof(policy)),
                  rocsparse_status_success);
        ASSERT_EQ(set_value<Kind::ildlt>(handle, descr, In::sing_tol, &sing_tol, sizeof(void*)),
                  rocsparse_status_success);

        size_t analysis_size = 0, compute_size = 0;
        ASSERT_EQ(
            A::buffer_size(
                handle, descr, matrix.mat, matrix.mat, A::stage(Stage::analysis), &analysis_size),
            rocsparse_status_success);
        device_vector<char> analysis_buffer{analysis_size ? analysis_size : size_t{1}};
        ASSERT_TRUE(analysis_buffer.ptr);
        ASSERT_EQ(A::run(handle,
                         descr,
                         matrix.mat,
                         matrix.mat,
                         A::stage(Stage::analysis),
                         analysis_size,
                         analysis_buffer.ptr),
                  rocsparse_status_success);
        ASSERT_EQ(
            A::buffer_size(
                handle, descr, matrix.mat, matrix.mat, A::stage(Stage::compute), &compute_size),
            rocsparse_status_success);
        device_vector<char> compute_buffer{compute_size ? compute_size : size_t{1}};
        ASSERT_TRUE(compute_buffer.ptr);
        ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);

        // The launch error is read right after the call, so that it is seen whether or not
        // ROCSPARSE_DEBUG_KERNEL_LAUNCH is set.
        (void)hipGetLastError();
        const rocsparse_status status       = A::run(handle,
                                               descr,
                                               matrix.mat,
                                               matrix.mat,
                                               A::stage(Stage::compute),
                                               compute_size,
                                               compute_buffer.ptr);
        const hipError_t       launch_error = hipGetLastError();
        ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);

        EXPECT_EQ(status, rocsparse_status_success);
        EXPECT_EQ(launch_error, hipSuccess) << hipGetErrorString(launch_error);

        rocsparse_singularity singularity = rocsparse_singularity_numeric_near;
        int64_t               position    = -2;
        ASSERT_EQ(A::get(handle, descr, false, &singularity, sizeof(singularity)),
                  rocsparse_status_success);
        ASSERT_EQ(A::get(handle, descr, true, &position, sizeof(position)),
                  rocsparse_status_success);
        ASSERT_EQ(hipStreamSynchronize(nullptr), hipSuccess);
        EXPECT_EQ(singularity, rocsparse_singularity_none);
        EXPECT_EQ(position, -1);

        // The factor, whatever the status said.
        expect_exact_factor(m, [&](unsigned long long* counters) {
            hipLaunchKernelGGL(lower_check,
                               dim3(blocks_for(m)),
                               dim3(block_size),
                               0,
                               0,
                               m,
                               h,
                               dval.ptr,
                               ldlt_d_first,
                               ldlt_l_off,
                               ldlt_d_second,
                               counters);
        });
    }
}

class PrecondCsric0LargeGrid : public HandleTest
{
};

class PrecondCsrilu0LargeGrid : public HandleTest
{
};

class PrecondCsrildlt0LargeGrid : public HandleTest
{
};

// grid.x * 256 = 2^32 work-items: the launch is rejected and the matrix is left unfactored.
TEST_F(PrecondCsric0LargeGrid, first_row_count_past_the_grid_limit)
{
    run_csric0_half_stride(handle, max_work_items / handle->wavefront_size + 1);
}

// grid.x = 16,777,215, the largest grid that fits.
TEST_F(PrecondCsric0LargeGrid, last_row_count_within_the_grid_limit)
{
    run_csric0_half_stride(handle, max_work_items / handle->wavefront_size);
}

TEST_F(PrecondCsrilu0LargeGrid, first_row_count_past_the_grid_limit)
{
    run_csrilu0_half_stride(handle, max_work_items / handle->wavefront_size + 1);
}

TEST_F(PrecondCsrilu0LargeGrid, last_row_count_within_the_grid_limit)
{
    run_csrilu0_half_stride(handle, max_work_items / handle->wavefront_size);
}

TEST_F(PrecondCsrildlt0LargeGrid, first_row_count_past_the_grid_limit)
{
    run_csrildlt0_half_stride(handle, max_work_items / handle->wavefront_size + 1);
}

TEST_F(PrecondCsrildlt0LargeGrid, last_row_count_within_the_grid_limit)
{
    run_csrildlt0_half_stride(handle, max_work_items / handle->wavefront_size);
}
