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
// rocsparse_?gemmi: C = alpha * A * B^T + beta * C with a dense A and a sparse
// B. Covers the launch configurations for every number of rows m, the quick
// returns (k == 0, alpha == 0, empty C), host / device scalars and a one-based
// B, whose index base has to be removed before a column of A is selected. The
// whole C matrix, including its leading-dimension padding, is compared with a
// host reference.
//
#include "unit_test_extra_common.hpp"

using namespace extra_ut;

namespace
{
    struct GemmiCase
    {
        int64_t m      = 7;
        int64_t n      = 6;
        int64_t k      = 5;
        cplx    alpha  = cplx(2.0, 0.0);
        cplx    beta   = cplx(-1.0, 0.0);
        bool    device = false;
        int64_t pad    = 2;
        // Store NaNs in the logical entries of the C passed to gemmi, while the reference is
        // still computed from finite values. A beta == 0 that multiplies C by zero instead of
        // overwriting it then leaves NaNs behind.
        bool nan_C = false;
        // Store NaNs in A (all entries, padding excluded) and in the values of B passed to gemmi,
        // while the reference is still computed from finite values. With alpha == 0 the product is
        // not used, so these NaNs must not reach C: 0 * NaN would be NaN.
        bool nan_A = false;
        bool nan_B = false;

        rocsparse_index_base base = rocsparse_index_base_zero;
    };

    template <typename T>
    void run_gemmi(rocsparse_handle handle, const GemmiCase& c)
    {
        SCOPED_TRACE("m=" + std::to_string(c.m) + " n=" + std::to_string(c.n)
                     + " k=" + std::to_string(c.k) + " device=" + std::to_string(c.device)
                     + " base=" + std::to_string(static_cast<int>(c.base)));
        Rng rng(static_cast<uint64_t>(c.m * 7 + c.n * 3 + c.k) + 11);
        Csr B = random_csr<T>(c.n, c.k, 4, rng); // n x k, op(B) = B^T is k x n
        if(c.base == rocsparse_index_base_one)
            add_last_entry<T>(B, rng);
        const Dense Ad = random_dense<T>(c.m, c.k, rng);
        const Dense C0 = random_dense<T>(c.m, c.n, rng);

        const int64_t lda = min_ld(Ad, rocsparse_order_column) + c.pad;
        const int64_t ldc = min_ld(C0, rocsparse_order_column) + c.pad;

        Dense Cin = C0;
        if(c.nan_C)
        {
            for(cplx& x : Cin.v)
            {
                x = cplx(std::numeric_limits<double>::quiet_NaN(),
                         std::numeric_limits<double>::quiet_NaN());
            }
        }

        Dense Ain = Ad;
        if(c.nan_A)
        {
            for(cplx& x : Ain.v)
            {
                x = cplx(std::numeric_limits<double>::quiet_NaN(),
                         std::numeric_limits<double>::quiet_NaN());
            }
        }

        std::vector<cplx> Bval = B.val;
        if(c.nan_B)
        {
            for(size_t i = 0; i < Bval.size(); ++i)
            {
                Bval[i] = (i % 2 == 0) ? cplx(std::numeric_limits<double>::quiet_NaN(),
                                              std::numeric_limits<double>::quiet_NaN())
                                       : cplx(std::numeric_limits<double>::infinity(), 0.0);
            }
        }

        // A is followed by one column of NaNs. With a one-based B, which stores the last
        // column, a column index that keeps its base selects this column instead of reading
        // past the allocation.
        std::vector<T> hA = store_dense<T>(Ain, rocsparse_order_column, lda);
        hA.insert(hA.end(), static_cast<size_t>(lda), rocsparse_ut::nan_of<T>());
        DevBuf<T>             dA  = up_raw<T>(hA);
        DevBuf<T>             dC  = up_raw<T>(store_dense<T>(Cin, rocsparse_order_column, ldc));
        const int64_t         b   = static_cast<int64_t>(c.base);
        DevBuf<rocsparse_int> ptr = up_idx<rocsparse_int>(B.ptr, b);
        DevBuf<rocsparse_int> col = up_idx<rocsparse_int>(B.col, b);
        DevBuf<T>             val = up_val<T>(Bval);
        ASSERT_TRUE(dA.ptr && dC.ptr && ptr.ptr && col.ptr && val.ptr);

        MatDescrH        descr(c.base);
        Scalar<T>        alpha(c.alpha, c.device);
        Scalar<T>        beta(c.beta, c.device);
        PointerModeGuard mode(handle, mode_of(c.device));

        ASSERT_EQ(Api<T>::gemmi(handle,
                                rocsparse_operation_none,
                                rocsparse_operation_transpose,
                                static_cast<rocsparse_int>(c.m),
                                static_cast<rocsparse_int>(c.n),
                                static_cast<rocsparse_int>(c.k),
                                static_cast<rocsparse_int>(B.nnz()),
                                alpha.typed(),
                                static_cast<const T*>(dA.ptr),
                                static_cast<rocsparse_int>(lda),
                                descr.d,
                                static_cast<const T*>(val.ptr),
                                static_cast<const rocsparse_int*>(ptr.ptr),
                                static_cast<const rocsparse_int*>(col.ptr),
                                beta.typed(),
                                dC.ptr,
                                static_cast<rocsparse_int>(ldc)),
                  rocsparse_status_success);
        ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);

        const Dense want = axpby(to_c<T>(alpha.h),
                                 matmul(Ad, apply_op(dense_of(B), rocsparse_operation_transpose)),
                                 to_c<T>(beta.h),
                                 C0);
        expect_dense_equal<T>(dC.host(), want, rocsparse_order_column, ldc, "C");
        if(!c.nan_A)
        {
            expect_dense_equal<T>(dA.host(), Ad, rocsparse_order_column, lda, "A");
        }
    }

    struct ExtraGemmi : public rocsparse_ut::HandleTest
    {
    };
}

// The thread-block size depends on m: <= 64, <= 128 and larger.
TEST_F(ExtraGemmi, rows_float)
{
    for(int64_t m : {1, 31, 64, 65, 100, 128, 129, 300})
        for(bool device : {false, true})
        {
            GemmiCase c;
            c.m      = m;
            c.n      = 9;
            c.k      = 11;
            c.device = device;
            run_gemmi<float>(handle, c);
            if(HasFatalFailure())
                return;
        }
}

// k == 0 and alpha == 0 leave C = beta * C. These paths scale the logical entries of C only,
// so the leading-dimension padding of C (GemmiCase::pad) has to stay untouched.
TEST_F(ExtraGemmi, quick_returns)
{
    for(bool device : {false, true})
    {
        GemmiCase c;
        c.device = device;
        c.k      = 0;
        run_gemmi<float>(handle, c);
        if(HasFatalFailure())
            return;
        c.k     = 4;
        c.alpha = cplx(0.0, 0.0);
        run_gemmi<float>(handle, c);
        if(HasFatalFailure())
            return;
        c.beta = cplx(0.0, 0.0);
        run_gemmi<double>(handle, c);
        if(HasFatalFailure())
            return;
    }
}

// With alpha == 0 the product A * B^T must not be read: C = beta * C even when A or the values of B
// hold NaN or Inf (0 * NaN would be NaN). Both pointer modes have to agree, the device pointer mode
// goes through the kernel instead of the host quick return. beta == 1 and beta == -1 also check
// that the kernel scales C by beta rather than adding beta * C to it, and beta == 0 that it
// overwrites the NaNs stored in C.
TEST_F(ExtraGemmi, alpha_zero_ignores_nan_A_and_B)
{
    for(bool device : {false, true})
        for(double beta : {1.0, -1.0, 0.0})
            for(int which = 0; which < 3; ++which)
            {
                GemmiCase c;
                c.device = device;
                c.alpha  = cplx(0.0, 0.0);
                c.beta   = cplx(beta, 0.0);
                c.nan_A  = (which == 0 || which == 2);
                c.nan_B  = (which == 1 || which == 2);
                c.nan_C  = (beta == 0.0);
                run_gemmi<float>(handle, c);
                if(HasFatalFailure())
                    return;
                run_gemmi<double>(handle, c);
                if(HasFatalFailure())
                    return;
                run_gemmi<rocsparse_float_complex>(handle, c);
                if(HasFatalFailure())
                    return;
            }
}

// With k == 0 and beta == 0, C is overwritten with zeros, it is not multiplied by zero: the NaNs
// stored in the logical entries of C must not survive. C is padded, so the padding has to keep
// its sentinel as well. Both pointer modes go through the same k == 0 quick return.
TEST_F(ExtraGemmi, k_zero_beta_zero_overwrites_nan_C)
{
    for(bool device : {false, true})
    {
        GemmiCase c;
        c.device = device;
        c.k      = 0;
        c.beta   = cplx(0.0, 0.0);
        c.nan_C  = true;
        run_gemmi<float>(handle, c);
        if(HasFatalFailure())
            return;
        run_gemmi<double>(handle, c);
        if(HasFatalFailure())
            return;
        run_gemmi<rocsparse_float_complex>(handle, c);
        if(HasFatalFailure())
            return;
        run_gemmi<rocsparse_double_complex>(handle, c);
        if(HasFatalFailure())
            return;
    }
}

// m == 0 or n == 0: nothing to compute.
TEST_F(ExtraGemmi, empty_C)
{
    for(bool device : {false, true})
    {
        GemmiCase c;
        c.device = device;
        c.m      = 0;
        run_gemmi<float>(handle, c);
        if(HasFatalFailure())
            return;
        c.m = 5;
        c.n = 0;
        run_gemmi<double>(handle, c);
        if(HasFatalFailure())
            return;
    }
}

// One-based B: the index base has to be removed from the column index of B,
// which selects the column of A (a kernel that keeps it shifts every product by
// one column). Every thread-block size of the wave32 launch tuning (m <= 64,
// <= 128, larger; one size on wave64) and both scalar modes.
TEST_F(ExtraGemmi, index_base_one)
{
    for(int64_t m : {5, 64, 65, 129})
        for(bool device : {false, true})
        {
            GemmiCase c;
            c.m      = m;
            c.n      = 9;
            c.k      = 11;
            c.device = device;
            c.base   = rocsparse_index_base_one;
            run_gemmi<float>(handle, c);
            if(HasFatalFailure())
                return;
            run_gemmi<rocsparse_double_complex>(handle, c);
            if(HasFatalFailure())
                return;
        }
}
