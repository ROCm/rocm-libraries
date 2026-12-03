/* ************************************************************************
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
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

#include "rocblas_data.hpp"
#include "rocblas_datatype2string.hpp"
#include "rocblas_test.hpp"
#include "testing_common.hpp"
#include "type_dispatch.hpp"
#include <algorithm>
#include <cctype>
#include <cstring>
#include <rocblas/internal/rocblas_block_sizes.h>
#include <string>
#include <type_traits>

#if defined(__linux__)
#include <dlfcn.h>
#endif

// Exported from librocblas but declared in no installed header. The flip that handles a
// negative incx exists only on this path, which rocblas_trsv_ex and its batched forms use;
// plain rocblas_trsv adjusts the offset instead and never reorders the caller's vector.
template <rocblas_int BLOCK, bool BATCHED, typename T, typename U, typename V>
rocblas_status rocblas_internal_trsv_inverse_template(rocblas_handle    handle,
                                                      rocblas_fill      uplo,
                                                      rocblas_operation transA,
                                                      rocblas_diagonal  diag,
                                                      rocblas_int       m,
                                                      U                 A,
                                                      rocblas_stride    offset_A,
                                                      rocblas_int       lda,
                                                      rocblas_stride    stride_A,
                                                      V                 B,
                                                      rocblas_stride    offset_B,
                                                      rocblas_int       incx,
                                                      rocblas_stride    stride_B,
                                                      rocblas_int       batch_count,
                                                      void*             x_temp,
                                                      void*             x_temparr,
                                                      void*             invA,
                                                      void*             invAarr,
                                                      U                 supplied_invA,
                                                      rocblas_int       supplied_invA_size,
                                                      rocblas_stride    offset_invA,
                                                      rocblas_stride    stride_invA);

#if defined(__linux__)
namespace
{
    // Fails the n-th kernel launch made on the arming thread, without running the kernel,
    // and reports it through the next hipExtGetLastError, which is what ROCBLAS_LAUNCH_KERNEL
    // checks. Failing only the error query would still let the kernel run, so an exit that
    // skipped the restore could go undetected whenever the kernel itself restored B.
    struct launch_fault
    {
        bool       armed    = false;
        int        launches = 0;
        int        fail_at  = 0;
        hipError_t pending  = hipSuccess;
    };

    thread_local launch_fault t_launch_fault;

    template <typename F>
    F next_hip_symbol(const char* name)
    {
        return reinterpret_cast<F>(dlsym(RTLD_NEXT, name));
    }
} // namespace

extern "C" hipError_t hipLaunchKernel(const void* function_address,
                                      dim3        numBlocks,
                                      dim3        dimBlocks,
                                      void**      args,
                                      size_t      sharedMemBytes,
                                      hipStream_t stream)
{
    using launch_fn         = hipError_t (*)(const void*, dim3, dim3, void**, size_t, hipStream_t);
    static auto real_launch = next_hip_symbol<launch_fn>("hipLaunchKernel");

    launch_fault& fault = t_launch_fault;
    if(fault.armed && ++fault.launches == fault.fail_at)
    {
        fault.pending = hipErrorLaunchFailure;
        return hipErrorLaunchFailure;
    }
    return real_launch(function_address, numBlocks, dimBlocks, args, sharedMemBytes, stream);
}

extern "C" hipError_t hipExtGetLastError()
{
    using last_error_fn         = hipError_t (*)();
    static auto real_last_error = next_hip_symbol<last_error_fn>("hipExtGetLastError");

    hipError_t real_status = real_last_error();
    if(t_launch_fault.pending != hipSuccess)
    {
        hipError_t injected    = t_launch_fault.pending;
        t_launch_fault.pending = hipSuccess;
        return injected;
    }
    return real_status;
}
#endif

namespace
{
    constexpr rocblas_int c_block = ROCBLAS_TRSV_EX_NB;

#if defined(__linux__)
    // Counts every launch on this thread while alive, failing the fail_at-th one (1-based);
    // fail_at == 0 only counts.
    class scoped_launch_fault
    {
    public:
        explicit scoped_launch_fault(int fail_at)
        {
            t_launch_fault = launch_fault{true, 0, fail_at, hipSuccess};
        }

        ~scoped_launch_fault()
        {
            t_launch_fault = launch_fault{};
        }

        int launches() const
        {
            return t_launch_fault.launches;
        }

        scoped_launch_fault(const scoped_launch_fault&)            = delete;
        scoped_launch_fault& operator=(const scoped_launch_fault&) = delete;
    };
#endif

    // Sized as rocblas_internal_trsv_inverse_template_mem sizes them for one batch.
    size_t x_temp_elements(rocblas_int m)
    {
        size_t c_temp = size_t(m / c_block) * (c_block / 2) * (c_block / 2);
        if(m % c_block)
            c_temp = std::max(c_temp, size_t(ROCBLAS_TRTRI_NB) * c_block * 2);
        size_t x_temp = (m % c_block) ? size_t(m) : size_t(c_block);
        return std::max(x_temp, c_temp);
    }

    template <typename T>
    rocblas_status call_trsv_inverse(rocblas_handle    handle,
                                     rocblas_fill      uplo,
                                     rocblas_operation transA,
                                     rocblas_diagonal  diag,
                                     rocblas_int       m,
                                     const T*          dA,
                                     rocblas_int       lda,
                                     T*                dB,
                                     rocblas_int       incx,
                                     T*                x_temp,
                                     T*                invA,
                                     const T*          supplied_invA)
    {
        return rocblas_internal_trsv_inverse_template<c_block, false, T, const T*, T*>(
            handle,
            uplo,
            transA,
            diag,
            m,
            dA,
            0,
            lda,
            0,
            dB,
            0,
            incx,
            0,
            1,
            x_temp,
            nullptr,
            invA,
            nullptr,
            supplied_invA,
            supplied_invA ? c_block * m : 0,
            0,
            0);
    }

    template <typename T>
    struct trsv_inverse_problem
    {
        rocblas_fill      uplo;
        rocblas_operation transA;
        rocblas_diagonal  diag;
        rocblas_int       m;
        rocblas_int       lda;

        explicit trsv_inverse_problem(const Arguments& arg)
            : uplo(char2rocblas_fill(arg.uplo))
            , transA(char2rocblas_operation(arg.transA))
            , diag(char2rocblas_diagonal(arg.diag))
            , m(rocblas_int(arg.N))
            , lda(rocblas_int(arg.lda))
        {
        }
    };

    template <typename T>
    void init_triangular(const Arguments& arg, const trsv_inverse_problem<T>& p, host_matrix<T>& hA)
    {
        rocblas_init_matrix(hA,
                            arg,
                            rocblas_client_never_set_nan,
                            rocblas_client_diagonally_dominant_triangular_matrix,
                            true);
        if(p.diag == rocblas_diagonal_unit)
            make_unit_diagonal(p.uplo, (T*)hA, p.lda, p.m);
    }

    template <typename T>
    void testing_trsv_inverse_solve(const Arguments& arg)
    {
        const trsv_inverse_problem<T> p(arg);
        const rocblas_int             incx = rocblas_int(arg.incx);
        ASSERT_GT(p.m, 0);
        ASSERT_GE(p.lda, p.m);
        ASSERT_NE(incx, 0);

        rocblas_local_handle handle{arg};

        HOST_MEMCHECK(host_matrix<T>, hA, (p.m, p.m, p.lda));
        HOST_MEMCHECK(host_vector<T>, hx, (p.m, incx));
        HOST_MEMCHECK(host_vector<T>, hb, (p.m, incx));
        HOST_MEMCHECK(host_vector<T>, hres, (p.m, incx));

        DEVICE_MEMCHECK(device_matrix<T>, dA, (p.m, p.m, p.lda));
        DEVICE_MEMCHECK(device_vector<T>, dB, (p.m, incx));
        DEVICE_MEMCHECK(device_vector<T>, dx_temp, (x_temp_elements(p.m)));
        DEVICE_MEMCHECK(device_vector<T>, dinvA, (size_t(c_block) * p.m));

        init_triangular(arg, p, hA);
        rocblas_init_vector(hx, arg, rocblas_client_never_set_nan, false, true);
        hb = hx;
        ref_trmv<T>(p.uplo, p.transA, p.diag, p.m, hA, p.lda, hb, incx);

        CHECK_HIP_ERROR(dA.transfer_from(hA));

        const double eps = std::numeric_limits<real_t<T>>::epsilon();

        // The first solve inverts the diagonal blocks into dinvA; the second takes them as
        // the caller-supplied inverse, which skips trtri and starts at the flip.
        for(bool supplied : {false, true})
        {
            SCOPED_TRACE(supplied ? "supplied invA" : "computed invA");
            CHECK_HIP_ERROR(dB.transfer_from(hb));

            EXPECT_ROCBLAS_STATUS((call_trsv_inverse<T>(handle,
                                                        p.uplo,
                                                        p.transA,
                                                        p.diag,
                                                        p.m,
                                                        dA,
                                                        p.lda,
                                                        dB,
                                                        incx,
                                                        dx_temp,
                                                        dinvA,
                                                        supplied ? (const T*)dinvA : nullptr)),
                                  rocblas_status_success);

            CHECK_HIP_ERROR(hres.transfer_from(dB));
            double err = rocblas_abs(vector_norm_1<T>(p.m, incx, hx, hres));
            trsm_err_res_check<T>(err, p.m, 40, eps);
        }
    }

    template <typename T>
    void testing_trsv_inverse_launch_failure(const Arguments& arg)
    {
#if !defined(__linux__)
        GTEST_SKIP() << "launch fault injection interposes HIP symbols, which needs ELF linking";
#else
        const trsv_inverse_problem<T> p(arg);
        const rocblas_int             incx = rocblas_int(arg.incx);
        ASSERT_GT(p.m, 0);
        ASSERT_GE(p.lda, p.m);
        ASSERT_LT(incx, 0) << "only a negative incx reorders the caller's vector";

        const rocblas_int abs_incx     = -incx;
        const bool        exact_blocks = p.m % c_block == 0;

        rocblas_local_handle handle{arg};

        HOST_MEMCHECK(host_matrix<T>, hA, (p.m, p.m, p.lda));
        HOST_MEMCHECK(host_vector<T>, hB, (p.m, incx));
        HOST_MEMCHECK(host_vector<T>, hB_rev, (p.m, abs_incx));
        HOST_MEMCHECK(host_vector<T>, hB_out, (p.m, incx));
        HOST_MEMCHECK(host_vector<T>, hB_rev_out, (p.m, abs_incx));

        DEVICE_MEMCHECK(device_matrix<T>, dA, (p.m, p.m, p.lda));
        DEVICE_MEMCHECK(device_vector<T>, dB, (p.m, incx));
        DEVICE_MEMCHECK(device_vector<T>, dx_temp, (x_temp_elements(p.m)));
        DEVICE_MEMCHECK(device_vector<T>, dinvA, (size_t(c_block) * p.m));

        init_triangular(arg, p, hA);
        rocblas_init_vector(hB, arg, rocblas_client_never_set_nan, false, true);

        // With incx < 0, logical element i sits at memory index (m - 1 - i) * |incx|. hB_rev
        // holds the same logical vector at the positive stride, so a positive-incx solve on
        // it runs exactly the launches that follow the flip on the negative-incx path.
        const T* b     = hB;
        T*       b_rev = hB_rev;
        for(rocblas_int i = 0; i < p.m; ++i)
            b_rev[size_t(i) * abs_incx] = b[size_t(p.m - 1 - i) * abs_incx];

        CHECK_HIP_ERROR(dA.transfer_from(hA));

        // Fills dinvA once, so every later solve takes it as supplied and the first launch
        // of the negative-incx path is the flip.
        CHECK_HIP_ERROR(dB.transfer_from(hB));
        ASSERT_EQ(call_trsv_inverse<T>(handle,
                                       p.uplo,
                                       p.transA,
                                       p.diag,
                                       p.m,
                                       dA,
                                       p.lda,
                                       dB,
                                       incx,
                                       dx_temp,
                                       dinvA,
                                       nullptr),
                  rocblas_status_success);

        const size_t x_temp_bytes = x_temp_elements(p.m) * sizeof(T);

        // Each solve starts from the same B and a zeroed scratch vector, so a run with a
        // skipped launch is reproducible across the two orientations.
        auto solve = [&](host_vector<T>& h_in,
                         rocblas_int     inc,
                         int             fail_at,
                         rocblas_status& status,
                         int*            launches) {
            CHECK_HIP_ERROR(dB.transfer_from(h_in));
            CHECK_HIP_ERROR(hipMemset((T*)dx_temp, 0, x_temp_bytes));
            CHECK_HIP_ERROR(hipDeviceSynchronize());
            {
                scoped_launch_fault fault(fail_at);
                status = call_trsv_inverse<T>(handle,
                                              p.uplo,
                                              p.transA,
                                              p.diag,
                                              p.m,
                                              dA,
                                              p.lda,
                                              dB,
                                              inc,
                                              dx_temp,
                                              dinvA,
                                              dinvA);
                if(launches)
                    *launches = fault.launches();
            }
            CHECK_HIP_ERROR(hipDeviceSynchronize());
        };

        rocblas_status status       = rocblas_status_success;
        int            neg_launches = 0;
        int            pos_launches = 0;

        solve(hB, incx, 0, status, &neg_launches);
        ASSERT_FALSE(::testing::Test::HasFatalFailure());
        ASSERT_EQ(status, rocblas_status_success);

        solve(hB_rev, abs_incx, 0, status, &pos_launches);
        ASSERT_FALSE(::testing::Test::HasFatalFailure());
        ASSERT_EQ(status, rocblas_status_success);

        ASSERT_GT(pos_launches, 0) << "the launch fault hook was never reached, so no failure "
                                      "can be injected; is librocblas bound to HIP directly?";
        // The negative-incx path adds the leading flip, and on exact blocks the trailing one.
        ASSERT_EQ(neg_launches, pos_launches + (exact_blocks ? 2 : 1));

        const T*     out     = hB_out;
        const T*     rev_out = hB_rev_out;
        const double tol     = 40 * std::numeric_limits<real_t<T>>::epsilon() * p.m;

        for(int k = 1; k <= neg_launches; ++k)
        {
            SCOPED_TRACE("failing launch " + std::to_string(k) + " of "
                         + std::to_string(neg_launches));

            rocblas_status neg_status = rocblas_status_success;
            solve(hB, incx, k, neg_status, nullptr);
            ASSERT_FALSE(::testing::Test::HasFatalFailure());
            EXPECT_NE(neg_status, rocblas_status_success);
            CHECK_HIP_ERROR(hB_out.transfer_from(dB));

            // B is still reversed once the restoring flip itself fails; nothing can undo it.
            if(exact_blocks && k == neg_launches)
                continue;

            if(k == 1)
            {
                // The flip never ran, so B must be exactly the caller's input.
                for(rocblas_int i = 0; i < p.m; ++i)
                {
                    size_t idx = size_t(i) * abs_incx;
                    ASSERT_EQ(out[idx], b[idx]) << "element " << i;
                }
                continue;
            }

            // Failing launch k - 1 of the positive-incx solve leaves B where launch k of the
            // negative-incx solve should, once that path has put B back in caller order.
            rocblas_status pos_status = rocblas_status_success;
            solve(hB_rev, abs_incx, k - 1, pos_status, nullptr);
            ASSERT_FALSE(::testing::Test::HasFatalFailure());
            EXPECT_EQ(neg_status, pos_status);
            CHECK_HIP_ERROR(hB_rev_out.transfer_from(dB));

            for(rocblas_int i = 0; i < p.m; ++i)
            {
                T      expected = rev_out[size_t(i) * abs_incx];
                T      actual   = out[size_t(p.m - 1 - i) * abs_incx];
                double scale    = std::max(1.0, double(rocblas_abs(expected)));
                ASSERT_LE(double(rocblas_abs(actual - expected)), tol * scale)
                    << "logical element " << i << " of B is not in caller order";
            }
        }
#endif
    }

    bool is_trsv_inverse_function(const char* fn)
    {
        return !strcmp(fn, "trsv_inverse_solve") || !strcmp(fn, "trsv_inverse_launch_failure");
    }

    // By default, this test does not apply to any types.
    // The unnamed second parameter is used for enable_if_t below.
    template <typename, typename = void>
    struct trsv_inverse_testing : rocblas_test_invalid
    {
    };

    template <typename T>
    struct trsv_inverse_testing<
        T,
        std::enable_if_t<std::is_same_v<T, float> || std::is_same_v<T, double>
                         || std::is_same_v<T, rocblas_float_complex>
                         || std::is_same_v<T, rocblas_double_complex>>> : rocblas_test_valid
    {
        void operator()(const Arguments& arg)
        {
            if(!strcmp(arg.function, "trsv_inverse_solve"))
                testing_trsv_inverse_solve<T>(arg);
            else if(!strcmp(arg.function, "trsv_inverse_launch_failure"))
                testing_trsv_inverse_launch_failure<T>(arg);
            else
                FAIL() << "Internal error: Test called with unknown function: " << arg.function;
        }
    };

    struct trsv_inverse : RocBLAS_Test<trsv_inverse, trsv_inverse_testing>
    {
        static bool type_filter(const Arguments& arg)
        {
            return rocblas_simple_dispatch<type_filter_functor>(arg);
        }

        static bool function_filter(const Arguments& arg)
        {
            return is_trsv_inverse_function(arg.function);
        }

        static std::string name_suffix(const Arguments& arg)
        {
            RocBLAS_TestName<trsv_inverse> name(arg.name);
            name << rocblas_datatype2string(arg.a_type) << '_' << (char)std::toupper(arg.uplo)
                 << (char)std::toupper(arg.transA) << (char)std::toupper(arg.diag) << '_' << arg.N
                 << '_' << arg.lda << '_' << arg.incx;
            return std::move(name);
        }
    };

    // RUN_TEST_ON_THREADS_STREAMS is avoided: the launch counter is per thread, and the
    // positive and negative solves must see the same sequence of launches.
    TEST_P(trsv_inverse, blas2)
    {
        CATCH_SIGNALS_AND_EXCEPTIONS_AS_FAILURES(
            rocblas_simple_dispatch<trsv_inverse_testing>(GetParam()));
    }
    INSTANTIATE_TEST_CATEGORIES(trsv_inverse);

} // namespace
