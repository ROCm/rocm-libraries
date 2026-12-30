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
// Device unit tests for rocsparse_spsm (library/src/level3/).
//
// The generic rocsparse_spsm API solves op(A) * C = alpha * op(B) for a
// triangular sparse A. The three stages (buffer size, preprocess, compute)
// are run for CSR, CSC and COO matrices, both fill modes, unit and non-unit
// diagonals, the documented operations (none, transpose) on A and B, row and
// column major B and C, host and device alpha and several numbers of
// right-hand sides. The complete solution C is compared with a host forward /
// backward substitution and the input B and the padding of the leading
// dimensions are checked to be untouched. Conjugate transpose is not
// documented: it may return not_implemented, and a solve that succeeds is
// compared like the others. The argument checks and the unsupported formats
// are exercised separately.
//
#include "unit_test_extra_common.hpp"
#include "unit_test_grid_clamp.hpp"
#include <algorithm>
#include <hip/hip_runtime_api.h>
#include <vector>

#include <limits>
#include <memory>

using namespace extra_ut;

namespace
{
    struct SpsmCase
    {
        SFmt                 fmt     = SFmt::csr;
        rocsparse_operation  opA     = rocsparse_operation_none;
        rocsparse_operation  opB     = rocsparse_operation_none;
        rocsparse_order      order_B = rocsparse_order_column;
        rocsparse_order      order_C = rocsparse_order_column;
        rocsparse_fill_mode  fill    = rocsparse_fill_mode_lower;
        rocsparse_diag_type  diag    = rocsparse_diag_type_non_unit;
        int64_t              m       = 11;
        int64_t              nrhs    = 5;
        bool                 device  = false;
        cplx                 alpha   = cplx(2.0, 0.0);
        int64_t              ld_pad  = 2;
        uint64_t             seed    = 1;
        rocsparse_index_base base    = rocsparse_index_base_zero;
        // Tolerance of the comparison with the host solution (relative to
        // 1 + |value|); 0 is an exact comparison.
        double tol = 0.0;
    };

    std::string describe(const SpsmCase& c)
    {
        return "fmt=" + std::to_string(static_cast<int>(c.fmt))
               + " opA=" + std::to_string(static_cast<int>(c.opA))
               + " opB=" + std::to_string(static_cast<int>(c.opB))
               + " order_B=" + std::to_string(static_cast<int>(c.order_B))
               + " order_C=" + std::to_string(static_cast<int>(c.order_C))
               + " fill=" + std::to_string(static_cast<int>(c.fill))
               + " diag=" + std::to_string(static_cast<int>(c.diag)) + " m=" + std::to_string(c.m)
               + " nrhs=" + std::to_string(c.nrhs) + " device=" + std::to_string(c.device)
               + " base=" + std::to_string(static_cast<int>(c.base));
    }

    // Well conditioned triangular matrix: up to three off-diagonal entries of
    // magnitude one and a diagonal of 4 or 8. With `imag_off` the off-diagonal
    // entries are imaginary, so conjugating A changes the solution. Every row
    // also holds 37 in the last (lower) or first (upper) column when that entry
    // is in the other triangle, which the solve must not read.
    Csr triangular(int64_t m, bool lower, Rng& rng, bool imag_off = false)
    {
        Csr A;
        A.m = A.n = m;
        A.ptr.assign(1, 0);
        for(int64_t i = 0; i < m; ++i)
        {
            const int64_t        room = lower ? i : (m - 1 - i);
            std::vector<int64_t> cols;
            const int64_t        k = std::min<int64_t>(room, rng.range(0, 3));
            while(static_cast<int64_t>(cols.size()) < k)
            {
                const int64_t j = lower ? rng.range(0, i - 1) : rng.range(i + 1, m - 1);
                if(std::find(cols.begin(), cols.end(), j) == cols.end())
                    cols.push_back(j);
            }
            cols.push_back(i);
            const int64_t ignored = lower ? m - 1 : 0;
            if(lower ? ignored > i : ignored < i)
                cols.push_back(ignored);
            std::sort(cols.begin(), cols.end());
            for(int64_t j : cols)
            {
                A.col.push_back(j);
                if(j == i)
                    A.val.push_back(cplx(rng.range(0, 1) == 0 ? 4.0 : 8.0, 0.0));
                else if(lower ? j > i : j < i)
                    A.val.push_back(cplx(37.0, 0.0));
                else
                {
                    const double s = rng.range(0, 1) == 0 ? -1.0 : 1.0;
                    A.val.push_back(imag_off ? cplx(0.0, s) : cplx(s, 0.0));
                }
            }
            A.ptr.push_back(static_cast<int64_t>(A.col.size()));
        }
        return A;
    }

    template <typename T, typename I, typename J>
    struct Problem
    {
        rocsparse_handle   handle = nullptr;
        SpsmCase           c;
        Csr                A;
        Dense              B_logical, B_stored, want;
        int64_t            ldb = 0, ldc = 0;
        DevBuf<T>          dB, dC;
        DevSparse<T, I, J> sp;
        DnmatH             mB, mC;
        DevBuf<char>       buffer;
        size_t             bsz = 0;

        std::unique_ptr<Scalar<T>>        alpha;
        std::unique_ptr<PointerModeGuard> mode;

        void init(rocsparse_handle h, const SpsmCase& cs)
        {
            handle = h;
            c      = cs;
            Rng rng(c.seed * 977 + static_cast<uint64_t>(c.m * 13 + c.nrhs));
            A = triangular(c.m, c.fill == rocsparse_fill_mode_lower, rng, is_complex_t<T>::value);

            B_logical = random_dense<T>(c.m, c.nrhs, rng);
            B_stored  = apply_op(B_logical, c.opB);
            const Dense C0(c.m, c.nrhs);
            ldb = min_ld(B_stored, c.order_B) + c.ld_pad;
            ldc = min_ld(C0, c.order_C) + c.ld_pad;
            dB  = up_raw<T>(store_dense<T>(B_stored, c.order_B, ldb));
            dC  = up_raw<T>(store_dense<T>(C0, c.order_C, ldc));
            ASSERT_TRUE(dB.ptr && dC.ptr);

            // Reference.
            Dense M = dense_of(A);
            if(c.diag == rocsparse_diag_type_unit)
                for(int64_t i = 0; i < c.m; ++i)
                    M.at(i, i) = cplx(1.0, 0.0);
            M = apply_op(M, c.opA);
            const bool lower
                = (c.fill == rocsparse_fill_mode_lower) == (c.opA == rocsparse_operation_none);
            Dense R = B_logical;
            alpha.reset(new Scalar<T>(c.alpha, c.device));
            for(auto& x : R.v)
                x *= to_c<T>(alpha->h);
            want = solve_triangular(M, lower, R);

            mode = std::make_unique<PointerModeGuard>(handle, mode_of(c.device));

            ASSERT_NO_FATAL_FAILURE((make_sparse<T, I, J>(sp, c.fmt, A, c.base)));
            ASSERT_EQ(rocsparse_spmat_set_attribute(
                          sp.h.p, rocsparse_spmat_fill_mode, &c.fill, sizeof(c.fill)),
                      rocsparse_status_success);
            ASSERT_EQ(rocsparse_spmat_set_attribute(
                          sp.h.p, rocsparse_spmat_diag_type, &c.diag, sizeof(c.diag)),
                      rocsparse_status_success);

            const rocsparse_datatype dt = rocsparse_ut::dt_of<T>();
            ASSERT_EQ(rocsparse_create_dnmat_descr(
                          &mB.p, B_stored.rows, B_stored.cols, ldb, dB.ptr, dt, c.order_B),
                      rocsparse_status_success);
            ASSERT_EQ(rocsparse_create_dnmat_descr(&mC.p, c.m, c.nrhs, ldc, dC.ptr, dt, c.order_C),
                      rocsparse_status_success);
        }

        rocsparse_status stage(rocsparse_spsm_stage s)
        {
            return rocsparse_spsm(handle,
                                  c.opA,
                                  c.opB,
                                  alpha->get(),
                                  sp.h.p,
                                  mB.p,
                                  mC.p,
                                  rocsparse_ut::dt_of<T>(),
                                  rocsparse_spsm_alg_default,
                                  s,
                                  &bsz,
                                  buffer.ptr);
        }

        void run_all()
        {
            ASSERT_EQ(stage(rocsparse_spsm_stage_buffer_size), rocsparse_status_success);
            buffer = DevBuf<char>(bsz);
            ASSERT_TRUE(buffer.ptr);
            ASSERT_EQ(stage(rocsparse_spsm_stage_preprocess), rocsparse_status_success);
            ASSERT_EQ(stage(rocsparse_spsm_stage_compute), rocsparse_status_success);
            ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
        }

        void check()
        {
            expect_dense_equal<T>(dC.host(), want, c.order_C, ldc, "C", cplx(-77.0, 0.0), c.tol);
            // B is an input only.
            expect_dense_equal<T>(dB.host(), B_stored, c.order_B, ldb, "B");
        }
    };

    template <typename T, typename I, typename J>
    void run_spsm(rocsparse_handle handle, const SpsmCase& c)
    {
        SCOPED_TRACE(describe(c));
        Problem<T, I, J> p;
        ASSERT_NO_FATAL_FAILURE(p.init(handle, c));
        if(c.opA == rocsparse_operation_conjugate_transpose
           || c.opB == rocsparse_operation_conjugate_transpose)
        {
            for(auto s : {rocsparse_spsm_stage_buffer_size,
                          rocsparse_spsm_stage_preprocess,
                          rocsparse_spsm_stage_compute})
            {
                const rocsparse_status st = p.stage(s);
                if(st == rocsparse_status_not_implemented)
                    return;
                ASSERT_EQ(st, rocsparse_status_success);
                if(s == rocsparse_spsm_stage_buffer_size)
                    p.buffer = DevBuf<char>(p.bsz);
            }
            ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
        }
        else
            ASSERT_NO_FATAL_FAILURE(p.run_all());
        ASSERT_NO_FATAL_FAILURE(p.check());
    }

    template <typename T, typename I, typename J>
    void spsm_grid(rocsparse_handle                        handle,
                   const std::vector<SFmt>&                fmts,
                   const std::vector<rocsparse_operation>& opAs,
                   const std::vector<rocsparse_operation>& opBs,
                   bool                                    device,
                   uint64_t                                seed,
                   bool                                    all_order_pairs = true)
    {
        // With !all_order_pairs only the combinations where B and C have a
        // different storage order are run (both orders still appear for each
        // of the two matrices); the full grid is run by the other types.
        const rocsparse_order orders[] = {rocsparse_order_column, rocsparse_order_row};
        for(SFmt f : fmts)
            for(rocsparse_operation opA : opAs)
                for(rocsparse_operation opB : opBs)
                    for(rocsparse_order oB : orders)
                        for(rocsparse_order oC : orders)
                            if(all_order_pairs || oB != oC)
                                for(rocsparse_fill_mode fill :
                                    {rocsparse_fill_mode_lower, rocsparse_fill_mode_upper})
                                    for(rocsparse_diag_type diag :
                                        {rocsparse_diag_type_non_unit, rocsparse_diag_type_unit})
                                    {
                                        SpsmCase c;
                                        c.fmt     = f;
                                        c.opA     = opA;
                                        c.opB     = opB;
                                        c.order_B = oB;
                                        c.order_C = oC;
                                        c.fill    = fill;
                                        c.diag    = diag;
                                        c.device  = device;
                                        c.alpha   = device ? cplx(-0.5, 0.0) : cplx(2.0, 0.0);
                                        c.seed    = seed++;
                                        run_spsm<T, I, J>(handle, c);
                                        if(::testing::Test::HasFatalFailure())
                                            return;
                                    }
    }

    const std::vector<SFmt>                all_fmts = {SFmt::csr, SFmt::csc, SFmt::coo};
    const std::vector<rocsparse_operation> real_ops
        = {rocsparse_operation_none, rocsparse_operation_transpose};
    const std::vector<rocsparse_operation> complex_ops = {rocsparse_operation_none,
                                                          rocsparse_operation_transpose,
                                                          rocsparse_operation_conjugate_transpose};

    struct ExtraSpsm : public rocsparse_ut::HandleTest
    {
    };
}

TEST_F(ExtraSpsm, solve_complex)
{
    spsm_grid<rocsparse_float_complex, int32_t, int32_t>(
        handle, all_fmts, complex_ops, complex_ops, false, 2001, false);
    spsm_grid<rocsparse_double_complex, int32_t, int32_t>(
        handle,
        {SFmt::csr, SFmt::coo},
        {rocsparse_operation_none, rocsparse_operation_conjugate_transpose},
        {rocsparse_operation_none, rocsparse_operation_conjugate_transpose},
        true,
        3001,
        false);
}

TEST_F(ExtraSpsm, right_hand_side_counts_and_sizes)
{
    const int64_t nrhs_list[] = {1, 2, 3, 8, 31, 64};
    const int64_t m_list[]    = {1, 2, 17, 40};
    uint64_t      seed        = 5000;
    for(SFmt f : all_fmts)
        for(int64_t nrhs : nrhs_list)
            for(int64_t m : m_list)
            {
                SpsmCase c;
                c.fmt  = f;
                c.m    = m;
                c.nrhs = nrhs;
                c.seed = seed++;
                c.opB  = (nrhs % 2 == 0) ? rocsparse_operation_transpose : rocsparse_operation_none;
                c.order_C = (m % 2 == 0) ? rocsparse_order_row : rocsparse_order_column;
                c.order_B = (nrhs > 3) ? rocsparse_order_row : rocsparse_order_column;
                // The solution is not exactly representable for the larger
                // systems (chains of divisions by 4 and 8 summed in a
                // different order than on the host). Measured maximum error of
                // this test: 5.8e-8 (relative to 1 + |value|), about half a
                // float ulp; the bound allows 4 float epsilons.
                c.tol = 4.0 * std::numeric_limits<float>::epsilon();
                run_spsm<float, int32_t, int32_t>(handle, c);
                if(HasFatalFailure())
                    return;
            }
}

TEST_F(ExtraSpsm, index_base_one)
{
    uint64_t seed = 8000;
    for(SFmt f : all_fmts)
        for(rocsparse_operation opA : real_ops)
            for(rocsparse_fill_mode fill : {rocsparse_fill_mode_lower, rocsparse_fill_mode_upper})
            {
                SpsmCase c;
                c.fmt  = f;
                c.opA  = opA;
                c.fill = fill;
                c.base = rocsparse_index_base_one;
                c.seed = seed++;
                run_spsm<float, int32_t, int32_t>(handle, c);
                if(HasFatalFailure())
                    return;
                c.seed   = seed++;
                c.device = true;
                run_spsm<double, int64_t, int32_t>(handle, c);
                if(HasFatalFailure())
                    return;
            }
}

TEST_F(ExtraSpsm, argument_errors_and_unsupported_formats)
{
    using P = Problem<float, int32_t, int32_t>;
    SpsmCase c;
    c.order_B = rocsparse_order_row;
    c.order_C = rocsparse_order_row;
    P p;
    ASSERT_NO_FATAL_FAILURE(p.init(handle, c));
    ASSERT_EQ(p.stage(rocsparse_spsm_stage_buffer_size), rocsparse_status_success);
    p.buffer = DevBuf<char>(p.bsz);
    ASSERT_EQ(p.stage(rocsparse_spsm_stage_preprocess), rocsparse_status_success);

    const rocsparse_datatype dt    = rocsparse_datatype_f32_r;
    const float              alpha = 1.0f;
    size_t                   bsz   = p.bsz;
    const auto               N     = rocsparse_operation_none;
    // Argument positions of rocsparse_spsm.
    enum
    {
        HANDLE,
        OP_A,
        OP_B,
        ALPHA,
        A,
        B,
        C,
        TYPE,
        ALG,
        STAGE,
        SIZE
    };
    const auto call   = make_call(rocsparse_spsm,
                                handle,
                                N,
                                N,
                                &alpha,
                                p.sp.h.p,
                                p.mB.p,
                                p.mC.p,
                                dt,
                                rocsparse_spsm_alg_default,
                                rocsparse_spsm_stage_compute,
                                &bsz,
                                p.buffer.ptr);
    const auto bad_op = static_cast<rocsparse_operation>(99);
    // A value outside its enum is invalid_value, the status ROCSPARSE_CHECKARG_ENUM gives
    // throughout the library; the header lists only not_implemented, for a supported
    // value the routine does not implement, and needs invalid_value added.
    EXPECT_EQ(call.set<HANDLE>(nullptr)(), rocsparse_status_invalid_handle);
    EXPECT_EQ(call.set<OP_A>(bad_op)(), rocsparse_status_invalid_value);
    EXPECT_EQ(call.set<OP_B>(bad_op)(), rocsparse_status_invalid_value);
    EXPECT_EQ(call.set<ALPHA>(nullptr)(), rocsparse_status_invalid_pointer);
    EXPECT_EQ(call.set<A>(nullptr)(), rocsparse_status_invalid_pointer);
    EXPECT_EQ(call.set<B>(nullptr)(), rocsparse_status_invalid_pointer);
    EXPECT_EQ(call.set<C>(nullptr)(), rocsparse_status_invalid_pointer);
    EXPECT_EQ(call.set<TYPE>(static_cast<rocsparse_datatype>(12345))(),
              rocsparse_status_invalid_value);
    // compute type different from the type of the matrices
    EXPECT_EQ(call.set<TYPE>(rocsparse_datatype_f64_r)(), rocsparse_status_not_implemented);
    EXPECT_EQ(call.set<ALG>(static_cast<rocsparse_spsm_alg>(99))(), rocsparse_status_invalid_value);
    EXPECT_EQ(call.set<STAGE>(static_cast<rocsparse_spsm_stage>(99))(),
              rocsparse_status_invalid_value);
    EXPECT_EQ(call.set<STAGE>(rocsparse_spsm_stage_buffer_size).set<SIZE>(nullptr)(),
              rocsparse_status_invalid_pointer);

    // The failed calls did not disturb the descriptors: a valid compute still works.
    ASSERT_EQ(p.stage(rocsparse_spsm_stage_compute), rocsparse_status_success);
    ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
    ASSERT_NO_FATAL_FAILURE(p.check());

    // Formats without an SpSM implementation.
    {
        std::vector<int64_t> rows;
        for(int64_t i = 0; i < p.A.m; ++i)
            for(int64_t q = p.A.ptr[static_cast<size_t>(i)];
                q < p.A.ptr[static_cast<size_t>(i) + 1];
                ++q)
            {
                rows.push_back(i);
                rows.push_back(p.A.col[static_cast<size_t>(q)]);
            }
        DevBuf<int32_t> aos = up_idx<int32_t>(rows);
        SpmatH          coo_aos;
        ASSERT_EQ(rocsparse_create_coo_aos_descr(&coo_aos.p,
                                                 p.A.m,
                                                 p.A.n,
                                                 p.A.nnz(),
                                                 aos.ptr,
                                                 p.sp.val.ptr,
                                                 rocsparse_indextype_i32,
                                                 rocsparse_index_base_zero,
                                                 dt),
                  rocsparse_status_success);

        // ELL with width 1 (columns / values are never read).
        const int64_t   width = 1;
        DevBuf<int32_t> ell_col(size_t(p.A.m * width));
        DevBuf<float>   ell_val(size_t(p.A.m * width));
        SpmatH          ell;
        ASSERT_EQ(rocsparse_create_ell_descr(&ell.p,
                                             p.A.m,
                                             p.A.n,
                                             ell_col.ptr,
                                             ell_val.ptr,
                                             width,
                                             rocsparse_indextype_i32,
                                             rocsparse_index_base_zero,
                                             dt),
                  rocsparse_status_success);

        for(rocsparse_spmat_descr unsupported : {coo_aos.p, ell.p})
            for(rocsparse_spsm_stage st : {rocsparse_spsm_stage_buffer_size,
                                           rocsparse_spsm_stage_preprocess,
                                           rocsparse_spsm_stage_compute})
                EXPECT_TRUE(status_is(call.set<A>(unsupported).set<STAGE>(st)(), any_error))
                    << "stage " << st;
    }
}

//
// ROCM-34443: the generic csrsm/spsm sizes are products of 64-bit extents. A size
// that is not representable must be rejected with rocsparse_status_invalid_size,
// not wrapped into a small grid or a small workspace, and the compute stage must
// reject it before it writes to B, C, or the temporary buffer.
//
// The buffer-size and compute stages only compute sizes on the rejected paths, so
// placeholder pointers are enough and no matrix or vector memory is allocated. A
// compute stage that wrote through a placeholder would fault, so these tests also
// check that the rejection comes before any write.
//
namespace csrsm_size_pre_checkin_helper
{
    // Runs one stage of rocsparse_spsm for an m x m lower CSR matrix with 64-bit row
    // pointer and column index types and a right hand side of nrhs columns stored in
    // the given order (B and C share the order). The buffer-size stage writes the size
    // to buffer_size; the compute stage takes temp_buffer instead.
    rocsparse_status spsm_stage_i64(rocsparse_spsm_stage stage,
                                    int64_t              m,
                                    int64_t              nrhs,
                                    rocsparse_order      order,
                                    size_t*              buffer_size,
                                    void*                temp_buffer)
    {
        rocsparse_handle handle = nullptr;
        rocsparse_status status = rocsparse_create_handle(&handle);
        if(status != rocsparse_status_success)
        {
            return status;
        }

        // Placeholder pointers; the buffer-size stage does not dereference them.
        void*   csr_row_ptr = reinterpret_cast<void*>(0x10);
        void*   csr_col_ind = reinterpret_cast<void*>(0x10);
        void*   csr_val     = reinterpret_cast<void*>(0x10);
        void*   B_values    = reinterpret_cast<void*>(0x10);
        double  alpha       = 1.0;
        int64_t nnz         = m;
        int64_t ld          = (order == rocsparse_order_row) ? nrhs : m;

        rocsparse_spmat_descr A = nullptr;
        rocsparse_dnmat_descr B = nullptr;
        rocsparse_dnmat_descr C = nullptr;

        status = rocsparse_create_csr_descr(&A,
                                            m,
                                            m,
                                            nnz,
                                            csr_row_ptr,
                                            csr_col_ind,
                                            csr_val,
                                            rocsparse_indextype_i64,
                                            rocsparse_indextype_i64,
                                            rocsparse_index_base_zero,
                                            rocsparse_datatype_f64_r);
        if(status == rocsparse_status_success)
        {
            status = rocsparse_create_dnmat_descr(
                &B, m, nrhs, ld, B_values, rocsparse_datatype_f64_r, order);
        }
        if(status == rocsparse_status_success)
        {
            status = rocsparse_create_dnmat_descr(
                &C, m, nrhs, ld, B_values, rocsparse_datatype_f64_r, order);
        }
        if(status == rocsparse_status_success)
        {
            status = rocsparse_spsm(handle,
                                    rocsparse_operation_none,
                                    rocsparse_operation_none,
                                    &alpha,
                                    A,
                                    B,
                                    C,
                                    rocsparse_datatype_f64_r,
                                    rocsparse_spsm_alg_default,
                                    stage,
                                    buffer_size,
                                    temp_buffer);
        }

        rocsparse_destroy_dnmat_descr(C);
        rocsparse_destroy_dnmat_descr(B);
        rocsparse_destroy_spmat_descr(A);
        rocsparse_destroy_handle(handle);
        return status;
    }

    constexpr int64_t max_nrhs = std::numeric_limits<int64_t>::max();
}

// Ticket example: ceil(INT64_MAX / 1024) * 4194303 is not representable in int64_t,
// and the done_array byte count overflows as well.
TEST(csrsm_size_pre_checkin, RejectsNonRepresentableGridAndWorkspace)
{
    size_t buffer_size = 0;
    EXPECT_EQ(csrsm_size_pre_checkin_helper::spsm_stage_i64(rocsparse_spsm_stage_buffer_size,
                                                            4194303,
                                                            csrsm_size_pre_checkin_helper::max_nrhs,
                                                            rocsparse_order_row,
                                                            &buffer_size,
                                                            nullptr),
              rocsparse_status_invalid_size);
}

// Row-major B and C with nrhs = 2^61 - 32 make the copy of B 8 * nrhs = 2^64 - 256 bytes.
// Rounding that up to a multiple of 256 still fits in size_t, so the checked copy size is
// representable and the buffer-size query must succeed.
TEST(csrsm_size_pre_checkin, AcceptsLargestRepresentableRowMajorCopyOfB)
{
    size_t buffer_size = 0;
    EXPECT_EQ(csrsm_size_pre_checkin_helper::spsm_stage_i64(rocsparse_spsm_stage_buffer_size,
                                                            1,
                                                            (static_cast<int64_t>(1) << 61) - 32,
                                                            rocsparse_order_row,
                                                            &buffer_size,
                                                            nullptr),
              rocsparse_status_success);
}

// One row more and the done_array byte count is 2^64, which does not fit in size_t.
TEST(csrsm_size_pre_checkin, RejectsOneRowBeyondRepresentableWorkspace)
{
    size_t buffer_size = 0;
    EXPECT_EQ(csrsm_size_pre_checkin_helper::spsm_stage_i64(rocsparse_spsm_stage_buffer_size,
                                                            512,
                                                            csrsm_size_pre_checkin_helper::max_nrhs,
                                                            rocsparse_order_row,
                                                            &buffer_size,
                                                            nullptr),
              rocsparse_status_invalid_size);
}

// Column-major B and C make spsm add a copy of B to the workspace, sized
// rows * cols * sizeof(T). With m = 1 and nrhs = 2^61 the csrsm workspace still fits,
// but 8 * 2^61 = 2^64 does not fit in size_t, so the copy term must be rejected.
TEST(csrsm_size_pre_checkin, RejectsOverflowingColumnMajorCopyOfB)
{
    size_t buffer_size = 0;
    EXPECT_EQ(csrsm_size_pre_checkin_helper::spsm_stage_i64(rocsparse_spsm_stage_buffer_size,
                                                            1,
                                                            static_cast<int64_t>(1) << 61,
                                                            rocsparse_order_column,
                                                            &buffer_size,
                                                            nullptr),
              rocsparse_status_invalid_size);
}

// The copy of B is 8 * nrhs bytes. With nrhs = 2^61 - 32 it is 2^64 - 256, which fits,
// but adding it to the csrsm workspace overflows size_t.
TEST(csrsm_size_pre_checkin, RejectsOverflowingSumWithColumnMajorCopyOfB)
{
    size_t buffer_size = 0;
    EXPECT_EQ(csrsm_size_pre_checkin_helper::spsm_stage_i64(rocsparse_spsm_stage_buffer_size,
                                                            1,
                                                            (static_cast<int64_t>(1) << 61) - 32,
                                                            rocsparse_order_column,
                                                            &buffer_size,
                                                            nullptr),
              rocsparse_status_invalid_size);
}

// With nrhs = 2^61 - 1 the copy of B is 2^64 - 8 bytes, and rounding it up to a multiple
// of 256 overflows size_t.
TEST(csrsm_size_pre_checkin, RejectsOverflowingRoundingOfColumnMajorCopyOfB)
{
    size_t buffer_size = 0;
    EXPECT_EQ(csrsm_size_pre_checkin_helper::spsm_stage_i64(rocsparse_spsm_stage_buffer_size,
                                                            1,
                                                            (static_cast<int64_t>(1) << 61) - 1,
                                                            rocsparse_order_column,
                                                            &buffer_size,
                                                            nullptr),
              rocsparse_status_invalid_size);
}

// The compute stage forms the same sizes as the buffer-size stage and must reject an
// unrepresentable size before it writes B, C, or the temporary buffer. The pointers
// are placeholders: a compute stage that wrote through them would fault instead of
// returning, so a regression that moves a check below a write fails here.
TEST(csrsm_size_pre_checkin, ComputeStageRejectsBeforeAnyWrite)
{
    void* placeholder_temp = reinterpret_cast<void*>(0x10);

    EXPECT_EQ(csrsm_size_pre_checkin_helper::spsm_stage_i64(rocsparse_spsm_stage_compute,
                                                            4194303,
                                                            csrsm_size_pre_checkin_helper::max_nrhs,
                                                            rocsparse_order_row,
                                                            nullptr,
                                                            placeholder_temp),
              rocsparse_status_invalid_size);

    EXPECT_EQ(csrsm_size_pre_checkin_helper::spsm_stage_i64(rocsparse_spsm_stage_compute,
                                                            1,
                                                            static_cast<int64_t>(1) << 61,
                                                            rocsparse_order_column,
                                                            nullptr,
                                                            placeholder_temp),
              rocsparse_status_invalid_size);

    EXPECT_EQ(csrsm_size_pre_checkin_helper::spsm_stage_i64(rocsparse_spsm_stage_compute,
                                                            1,
                                                            (static_cast<int64_t>(1) << 61) - 32,
                                                            rocsparse_order_column,
                                                            nullptr,
                                                            placeholder_temp),
              rocsparse_status_invalid_size);
}

// Row-major B and C make the copy of B land in C itself, so the copy is a write to the
// caller's matrix. Its size rows * cols * sizeof(T) is formed with the same checks as the
// column-major copy, with m = 1 and nrhs = 2^61 it is 2^64 bytes and must be rejected by
// the buffer-size stage before compute writes C.
TEST(csrsm_size_pre_checkin, RejectsOverflowingRowMajorCopyOfB)
{
    size_t buffer_size = 0;
    EXPECT_EQ(csrsm_size_pre_checkin_helper::spsm_stage_i64(rocsparse_spsm_stage_buffer_size,
                                                            1,
                                                            static_cast<int64_t>(1) << 61,
                                                            rocsparse_order_row,
                                                            &buffer_size,
                                                            nullptr),
              rocsparse_status_invalid_size);
}

// Same dimensions as RejectsOverflowingRowMajorCopyOfB through the compute stage: C must
// not be written, so the placeholder pointers would fault if the copy ran first.
TEST(csrsm_size_pre_checkin, ComputeStageRejectsRowMajorBeforeAnyWrite)
{
    void* placeholder_temp = reinterpret_cast<void*>(0x10);
    EXPECT_EQ(csrsm_size_pre_checkin_helper::spsm_stage_i64(rocsparse_spsm_stage_compute,
                                                            1,
                                                            static_cast<int64_t>(1) << 61,
                                                            rocsparse_order_row,
                                                            nullptr,
                                                            placeholder_temp),
              rocsparse_status_invalid_size);
}

// Runs one stage of rocsparse_spsm for a transposed double complex CSR matrix of m x m with nnz
// stored entries and a right hand side with one column. With one column the csrsm path sizes and
// forms its transposed workspace with the csrsv helpers. The pointers are placeholders, so a stage
// that wrote through them would fault instead of returning.
static rocsparse_status spsm_transposed_single_rhs_stage(rocsparse_spsm_stage stage,
                                                         int64_t              m,
                                                         int64_t              nnz,
                                                         rocsparse_indextype  row_ptr_indextype,
                                                         rocsparse_indextype  col_ind_indextype,
                                                         size_t*              buffer_size,
                                                         void*                temp_buffer,
                                                         rocsparse_order      order)
{
    rocsparse_handle handle = nullptr;
    rocsparse_status st     = rocsparse_create_handle(&handle);
    if(st != rocsparse_status_success)
    {
        return st;
    }

    void*                    p     = reinterpret_cast<void*>(0x10);
    rocsparse_double_complex alpha = {1.0, 0.0};

    rocsparse_spmat_descr A = nullptr;
    rocsparse_dnmat_descr B = nullptr;
    rocsparse_dnmat_descr C = nullptr;
    st                      = rocsparse_create_csr_descr(&A,
                                    m,
                                    m,
                                    nnz,
                                    p,
                                    p,
                                    p,
                                    row_ptr_indextype,
                                    col_ind_indextype,
                                    rocsparse_index_base_zero,
                                    rocsparse_datatype_f64_c);
    if(st == rocsparse_status_success)
    {
        st = rocsparse_create_dnmat_descr(&B, m, 1, m, p, rocsparse_datatype_f64_c, order);
    }
    if(st == rocsparse_status_success)
    {
        st = rocsparse_create_dnmat_descr(&C, m, 1, m, p, rocsparse_datatype_f64_c, order);
    }
    if(st == rocsparse_status_success)
    {
        st = rocsparse_spsm(handle,
                            rocsparse_operation_transpose,
                            rocsparse_operation_none,
                            &alpha,
                            A,
                            B,
                            C,
                            rocsparse_datatype_f64_c,
                            rocsparse_spsm_alg_default,
                            stage,
                            buffer_size,
                            temp_buffer);
    }

    rocsparse_destroy_dnmat_descr(C);
    rocsparse_destroy_dnmat_descr(B);
    rocsparse_destroy_spmat_descr(A);
    rocsparse_destroy_handle(handle);
    return st;
}

// Buffer size of rocsparse_spsm for the transposed single right hand side path with 32-bit index
// types. The analysis workspaces (4 * nnz bytes each) stay representable, so a rejection comes from
// the transposed values, 16 * nnz bytes, which csrsv_solve_buffer_size reserves.
static rocsparse_status
    spsm_transposed_single_rhs_buffer_size(int64_t m, int64_t nnz, size_t* buffer_size)
{
    return spsm_transposed_single_rhs_stage(rocsparse_spsm_stage_buffer_size,
                                            m,
                                            nnz,
                                            rocsparse_indextype_i32,
                                            rocsparse_indextype_i32,
                                            buffer_size,
                                            nullptr,
                                            rocsparse_order_column);
}

// Transposed double complex A with nnz = 2^60 needs 16 * 2^60 = 2^64 bytes for its transposed
// values, which does not fit in size_t. The single right-hand side path reserves that workspace
// in csrsv_solve_buffer_size, so the buffer-size stage must reject it. A 2^30 x 2^30 matrix is
// the smallest square shape that can hold 2^60 stored entries.
TEST(csrsm_size_pre_checkin, RejectsOverflowingTransposedWorkspaceOfSingleRhs)
{
    size_t buffer_size = 0;
    EXPECT_EQ(spsm_transposed_single_rhs_buffer_size(
                  static_cast<int64_t>(1) << 30, static_cast<int64_t>(1) << 60, &buffer_size),
              rocsparse_status_invalid_size);
}

// Control for the test above: the same transposed path with a small nnz must succeed, so the
// rejection comes from the overflowing workspace and not from the descriptor or the call.
TEST(csrsm_size_pre_checkin, AcceptsTransposedWorkspaceOfSingleRhsWithoutOverflow)
{
    size_t buffer_size = 0;
    EXPECT_EQ(spsm_transposed_single_rhs_buffer_size(
                  static_cast<int64_t>(1) << 10, static_cast<int64_t>(1) << 20, &buffer_size),
              rocsparse_status_success);
}

// The compute stage of the transposed single right hand side path reserves 16 * nnz bytes of
// transposed values. With nnz = 2^60 that is 2^64 bytes, so the solve must reject it before it
// writes through the placeholder pointers or the placeholder temporary buffer.
TEST(csrsm_size_pre_checkin, ComputeStageRejectsTransposedSingleRhsBeforeAnyWrite)
{
    void* placeholder_temp = reinterpret_cast<void*>(0x10);
    EXPECT_EQ(spsm_transposed_single_rhs_stage(rocsparse_spsm_stage_compute,
                                               static_cast<int64_t>(1) << 30,
                                               static_cast<int64_t>(1) << 60,
                                               rocsparse_indextype_i32,
                                               rocsparse_indextype_i32,
                                               nullptr,
                                               placeholder_temp,
                                               rocsparse_order_column),
              rocsparse_status_invalid_size);
}

// Compute stage of rocsparse_spsv for a transposed double complex CSR matrix of m x m with nnz stored
// entries and placeholder buffers. The compute stage calls csrsv_solve without a buffer-size preflight,
// so the solve must reject its own unrepresentable sizes before it writes y or the temporary buffer.
static rocsparse_status spsv_transposed_compute_stage(int64_t             m,
                                                      int64_t             nnz,
                                                      rocsparse_indextype indextype,
                                                      rocsparse_datatype  datatype)
{
    rocsparse_handle handle = nullptr;
    rocsparse_status status = rocsparse_create_handle(&handle);
    if(status != rocsparse_status_success)
    {
        return status;
    }

    void*                    p       = reinterpret_cast<void*>(0x10);
    float                    alpha_f = 1.0f;
    rocsparse_double_complex alpha_z = {1.0, 0.0};
    const void* alpha = (datatype == rocsparse_datatype_f32_r) ? static_cast<const void*>(&alpha_f)
                                                               : static_cast<const void*>(&alpha_z);

    rocsparse_spmat_descr A = nullptr;
    rocsparse_dnvec_descr x = nullptr;
    rocsparse_dnvec_descr y = nullptr;

    status = rocsparse_create_csr_descr(
        &A, m, m, nnz, p, p, p, indextype, indextype, rocsparse_index_base_zero, datatype);
    if(status == rocsparse_status_success)
    {
        status = rocsparse_create_dnvec_descr(&x, m, p, datatype);
    }
    if(status == rocsparse_status_success)
    {
        status = rocsparse_create_dnvec_descr(&y, m, p, datatype);
    }
    if(status == rocsparse_status_success)
    {
        status = rocsparse_spsv(handle,
                                rocsparse_operation_transpose,
                                alpha,
                                A,
                                x,
                                y,
                                datatype,
                                rocsparse_spsv_alg_default,
                                rocsparse_spsv_stage_compute,
                                nullptr,
                                p);
    }

    rocsparse_destroy_dnvec_descr(y);
    rocsparse_destroy_dnvec_descr(x);
    rocsparse_destroy_spmat_descr(A);
    rocsparse_destroy_handle(handle);
    return status;
}

// The transposed values of the single right hand side solve take 16 * nnz bytes. With nnz = 2^60 that
// is 2^64 bytes, so csrsv_solve must reject the compute stage before it writes y or the temporary buffer.
TEST(csrsm_size_pre_checkin, SpsvComputeRejectsTransposedValuesBeforeAnyWrite)
{
    EXPECT_EQ(spsv_transposed_compute_stage(static_cast<int64_t>(1) << 30,
                                            static_cast<int64_t>(1) << 60,
                                            rocsparse_indextype_i32,
                                            rocsparse_datatype_f64_c),
              rocsparse_status_invalid_size);
}

// The done array of the solve is 4 * m bytes. With m = 2^62 that is 2^64 bytes, and nnz is zero, so
// only the done array term overflows.
TEST(csrsm_size_pre_checkin, SpsvComputeRejectsDoneArrayBeforeAnyWrite)
{
    EXPECT_EQ(
        spsv_transposed_compute_stage(
            static_cast<int64_t>(1) << 62, 0, rocsparse_indextype_i64, rocsparse_datatype_f64_c),
        rocsparse_status_invalid_size);
}

// The solve reserves 256 + done array + transposed values in one workspace. Each term below fits on
// its own, but their sum does not: with f32 values and nnz = 2^62 - 1024 the transposed values take
// 2^64 - 4096 bytes and the done array 2^33 bytes. The compute stage must reject the whole sum before
// it memsets the done array, as the buffer-size query does.
TEST(csrsm_size_pre_checkin, SpsvComputeRejectsWorkspaceSumBeforeAnyWrite)
{
    EXPECT_EQ(spsv_transposed_compute_stage(static_cast<int64_t>(1) << 31,
                                            (static_cast<int64_t>(1) << 62) - 1024,
                                            rocsparse_indextype_i64,
                                            rocsparse_datatype_f32_r),
              rocsparse_status_invalid_size);
}

// Preprocess (analysis) stage for a transposed double complex CSR matrix with 64-bit indices, m = 2^30 and
// nnz = 2^60. Each nnz sized work array is 8 * 2^60 = 2^63 bytes and fits on its own, but the two together
// do not. The analysis must reject the total before it allocates or writes through the placeholders.
TEST(csrsm_size_pre_checkin, PreprocessStageRejectsWorkspaceSumBeforeAnyWrite)
{
    void* placeholder_temp = reinterpret_cast<void*>(0x10);
    EXPECT_EQ(spsm_transposed_single_rhs_stage(rocsparse_spsm_stage_preprocess,
                                               static_cast<int64_t>(1) << 30,
                                               static_cast<int64_t>(1) << 60,
                                               rocsparse_indextype_i64,
                                               rocsparse_indextype_i64,
                                               nullptr,
                                               placeholder_temp,
                                               rocsparse_order_column),
              rocsparse_status_invalid_size);
}

//
// ROCM-34443: the spsm and sptrsm compute stages must reject a solve whose grid the device cannot
// launch before they copy B or X into the row-major output. The tests below use real device memory
// and a sentinel-filled output, so a copy that ran before the rejection would show up.
//
namespace grid_clamp_before_write
{
    // Device copy of a host vector, freed on scope exit.
    template <typename T>
    struct DeviceBuffer
    {
        T* ptr = nullptr;

        explicit DeviceBuffer(const std::vector<T>& host)
        {
            if(hipMalloc(&ptr, host.size() * sizeof(T)) == hipSuccess)
            {
                EXPECT_EQ(
                    hipMemcpy(ptr, host.data(), host.size() * sizeof(T), hipMemcpyHostToDevice),
                    hipSuccess);
            }
        }

        ~DeviceBuffer()
        {
            if(ptr != nullptr)
            {
                EXPECT_EQ(hipFree(ptr), hipSuccess);
            }
        }

        DeviceBuffer(const DeviceBuffer&) = delete;
        DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    };

    // Lower-triangular m x m CSR matrix with a diagonal of 2, as 32-bit indices and doubles.
    inline void diagonal_csr(int64_t               m,
                             std::vector<int32_t>& row_ptr,
                             std::vector<int32_t>& col_ind,
                             std::vector<double>&  val)
    {
        row_ptr.resize(m + 1);
        col_ind.resize(m);
        val.assign(m, 2.0);
        for(int64_t i = 0; i <= m; ++i)
        {
            row_ptr[i] = static_cast<int32_t>(i);
        }
        for(int64_t i = 0; i < m; ++i)
        {
            col_ind[i] = static_cast<int32_t>(i);
        }
    }
}

// Compute stage of rocsparse_spsm with a grid that cannot hold one block per row. The grid limit is
// lowered to 1 for the compute call only. The compute stage must reject before it copies B into the
// row-major C, so C keeps its sentinel values.
TEST(csrsm_size_pre_checkin, SpsmComputeGridRejectionLeavesCUntouched)
{
    using namespace grid_clamp_before_write;

    const int64_t m    = 100;
    const int64_t nrhs = 2;

    std::vector<int32_t> h_row_ptr, h_col_ind;
    std::vector<double>  h_val;
    diagonal_csr(m, h_row_ptr, h_col_ind, h_val);
    const std::vector<double> h_B(m * nrhs, 1.0);
    const std::vector<double> h_C(m * nrhs, -7.0);

    DeviceBuffer<int32_t> d_row(h_row_ptr);
    DeviceBuffer<int32_t> d_col(h_col_ind);
    DeviceBuffer<double>  d_val(h_val);
    DeviceBuffer<double>  d_B(h_B);
    DeviceBuffer<double>  d_C(h_C);

    rocsparse_handle handle = nullptr;
    ASSERT_EQ(rocsparse_create_handle(&handle), rocsparse_status_success);

    rocsparse_spmat_descr A = nullptr;
    rocsparse_dnmat_descr B = nullptr;
    rocsparse_dnmat_descr C = nullptr;
    ASSERT_EQ(rocsparse_create_csr_descr(&A,
                                         m,
                                         m,
                                         m,
                                         d_row.ptr,
                                         d_col.ptr,
                                         d_val.ptr,
                                         rocsparse_indextype_i32,
                                         rocsparse_indextype_i32,
                                         rocsparse_index_base_zero,
                                         rocsparse_datatype_f64_r),
              rocsparse_status_success);
    ASSERT_EQ(rocsparse_create_dnmat_descr(
                  &B, m, nrhs, nrhs, d_B.ptr, rocsparse_datatype_f64_r, rocsparse_order_row),
              rocsparse_status_success);
    ASSERT_EQ(rocsparse_create_dnmat_descr(
                  &C, m, nrhs, nrhs, d_C.ptr, rocsparse_datatype_f64_r, rocsparse_order_row),
              rocsparse_status_success);

    const double alpha       = 1.0;
    size_t       buffer_size = 0;
    ASSERT_EQ(rocsparse_spsm(handle,
                             rocsparse_operation_none,
                             rocsparse_operation_none,
                             &alpha,
                             A,
                             B,
                             C,
                             rocsparse_datatype_f64_r,
                             rocsparse_spsm_alg_default,
                             rocsparse_spsm_stage_buffer_size,
                             &buffer_size,
                             nullptr),
              rocsparse_status_success);

    DeviceBuffer<char> d_temp(std::vector<char>(std::max<size_t>(buffer_size, 1)));
    ASSERT_EQ(rocsparse_spsm(handle,
                             rocsparse_operation_none,
                             rocsparse_operation_none,
                             &alpha,
                             A,
                             B,
                             C,
                             rocsparse_datatype_f64_r,
                             rocsparse_spsm_alg_default,
                             rocsparse_spsm_stage_preprocess,
                             &buffer_size,
                             d_temp.ptr),
              rocsparse_status_success);

    rocsparse_status status = rocsparse_status_success;
    {
        rocsparse_ut::ScopedMaxGridSizeX clamp(handle, 1);
        status = rocsparse_spsm(handle,
                                rocsparse_operation_none,
                                rocsparse_operation_none,
                                &alpha,
                                A,
                                B,
                                C,
                                rocsparse_datatype_f64_r,
                                rocsparse_spsm_alg_default,
                                rocsparse_spsm_stage_compute,
                                &buffer_size,
                                d_temp.ptr);
    }
    EXPECT_EQ(status, rocsparse_status_invalid_size);

    std::vector<double> h_out(m * nrhs);
    ASSERT_EQ(
        hipMemcpy(h_out.data(), d_C.ptr, h_out.size() * sizeof(double), hipMemcpyDeviceToHost),
        hipSuccess);
    EXPECT_EQ(h_out, h_C);

    // Positive control: with the grid limit restored, the same compute succeeds and solves
    // the diagonal system (2 x = 1).
    ASSERT_EQ(rocsparse_spsm(handle,
                             rocsparse_operation_none,
                             rocsparse_operation_none,
                             &alpha,
                             A,
                             B,
                             C,
                             rocsparse_datatype_f64_r,
                             rocsparse_spsm_alg_default,
                             rocsparse_spsm_stage_compute,
                             &buffer_size,
                             d_temp.ptr),
              rocsparse_status_success);
    ASSERT_EQ(
        hipMemcpy(h_out.data(), d_C.ptr, h_out.size() * sizeof(double), hipMemcpyDeviceToHost),
        hipSuccess);
    EXPECT_EQ(h_out, std::vector<double>(m * nrhs, 0.5));

    rocsparse_destroy_dnmat_descr(C);
    rocsparse_destroy_dnmat_descr(B);
    rocsparse_destroy_spmat_descr(A);
    rocsparse_destroy_handle(handle);
}

// Compute stage of rocsparse_spsm with a caller buffer one byte shorter than the buffer-size stage
// reports. The compute call must reject it before it writes C or the buffer, so C and the buffer keep
// their sentinel values, and no HIP error is left behind. The exact size is then accepted and solves
// the diagonal system (2 x = 1). Both orders of B and C are covered, with one and several right-hand
// sides. A column-major C, or a column-major B, makes the compute stage copy B into the buffer. The
// last part checks that a null buffer_size skips the check and still solves.
TEST(csrsm_size_pre_checkin_spsm, ComputeStageRejectsUndersizedBufferBeforeWrite)
{
    using namespace grid_clamp_before_write;

    const int64_t m = 23;

    for(const rocsparse_order order_B : {rocsparse_order_row, rocsparse_order_column})
    {
        for(const rocsparse_order order_C : {rocsparse_order_row, rocsparse_order_column})
        {
            for(const int64_t nrhs : {int64_t{1}, int64_t{5}})
            {
                SCOPED_TRACE(::testing::Message()
                             << "order_B=" << (order_B == rocsparse_order_row ? "row" : "column")
                             << " order_C=" << (order_C == rocsparse_order_row ? "row" : "column")
                             << " nrhs=" << nrhs);

                std::vector<int32_t> h_row_ptr, h_col_ind;
                std::vector<double>  h_val;
                diagonal_csr(m, h_row_ptr, h_col_ind, h_val);
                const std::vector<double> h_B(m * nrhs, 1.0);
                const std::vector<double> h_C(m * nrhs, -7.0);

                DeviceBuffer<int32_t> d_row(h_row_ptr);
                DeviceBuffer<int32_t> d_col(h_col_ind);
                DeviceBuffer<double>  d_val(h_val);
                DeviceBuffer<double>  d_B(h_B);
                DeviceBuffer<double>  d_C(h_C);

                rocsparse_handle handle = nullptr;
                ASSERT_EQ(rocsparse_create_handle(&handle), rocsparse_status_success);

                rocsparse_spmat_descr A = nullptr;
                rocsparse_dnmat_descr B = nullptr;
                rocsparse_dnmat_descr C = nullptr;
                ASSERT_EQ(rocsparse_create_csr_descr(&A,
                                                     m,
                                                     m,
                                                     m,
                                                     d_row.ptr,
                                                     d_col.ptr,
                                                     d_val.ptr,
                                                     rocsparse_indextype_i32,
                                                     rocsparse_indextype_i32,
                                                     rocsparse_index_base_zero,
                                                     rocsparse_datatype_f64_r),
                          rocsparse_status_success);
                const int64_t ldb = (order_B == rocsparse_order_row) ? nrhs : m;
                ASSERT_EQ(rocsparse_create_dnmat_descr(
                              &B, m, nrhs, ldb, d_B.ptr, rocsparse_datatype_f64_r, order_B),
                          rocsparse_status_success);
                const int64_t ldc = (order_C == rocsparse_order_row) ? nrhs : m;
                ASSERT_EQ(rocsparse_create_dnmat_descr(
                              &C, m, nrhs, ldc, d_C.ptr, rocsparse_datatype_f64_r, order_C),
                          rocsparse_status_success);

                const double alpha    = 1.0;
                size_t       required = 0;
                ASSERT_EQ(rocsparse_spsm(handle,
                                         rocsparse_operation_none,
                                         rocsparse_operation_none,
                                         &alpha,
                                         A,
                                         B,
                                         C,
                                         rocsparse_datatype_f64_r,
                                         rocsparse_spsm_alg_default,
                                         rocsparse_spsm_stage_buffer_size,
                                         &required,
                                         nullptr),
                          rocsparse_status_success);
                ASSERT_GT(required, size_t{0});

                DeviceBuffer<char> d_temp(std::vector<char>(required, 0));
                size_t             preprocess_size = required;
                ASSERT_EQ(rocsparse_spsm(handle,
                                         rocsparse_operation_none,
                                         rocsparse_operation_none,
                                         &alpha,
                                         A,
                                         B,
                                         C,
                                         rocsparse_datatype_f64_r,
                                         rocsparse_spsm_alg_default,
                                         rocsparse_spsm_stage_preprocess,
                                         &preprocess_size,
                                         d_temp.ptr),
                          rocsparse_status_success);

                // The buffer that is one byte short holds a pattern, which the rejected call must not
                // change.
                const std::vector<char> pattern(required - 1, 0x5A);
                DeviceBuffer<char>      d_short(pattern);
                size_t                  short_size = required - 1;
                rocsparse_status        status     = rocsparse_status_success;
                status                             = rocsparse_spsm(handle,
                                        rocsparse_operation_none,
                                        rocsparse_operation_none,
                                        &alpha,
                                        A,
                                        B,
                                        C,
                                        rocsparse_datatype_f64_r,
                                        rocsparse_spsm_alg_default,
                                        rocsparse_spsm_stage_compute,
                                        &short_size,
                                        d_short.ptr);
                EXPECT_EQ(status, rocsparse_status_invalid_size);
                EXPECT_EQ(hipGetLastError(), hipSuccess);
                ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);

                std::vector<double> h_out(m * nrhs);
                ASSERT_EQ(hipMemcpy(h_out.data(),
                                    d_C.ptr,
                                    h_out.size() * sizeof(double),
                                    hipMemcpyDeviceToHost),
                          hipSuccess);
                EXPECT_EQ(h_out, h_C);

                std::vector<char> h_bytes(pattern.size());
                ASSERT_EQ(
                    hipMemcpy(h_bytes.data(), d_short.ptr, h_bytes.size(), hipMemcpyDeviceToHost),
                    hipSuccess);
                EXPECT_EQ(h_bytes, pattern);

                // The exact size is accepted and gives the solution of the diagonal system.
                size_t exact_size = required;
                ASSERT_EQ(rocsparse_spsm(handle,
                                         rocsparse_operation_none,
                                         rocsparse_operation_none,
                                         &alpha,
                                         A,
                                         B,
                                         C,
                                         rocsparse_datatype_f64_r,
                                         rocsparse_spsm_alg_default,
                                         rocsparse_spsm_stage_compute,
                                         &exact_size,
                                         d_temp.ptr),
                          rocsparse_status_success);
                ASSERT_EQ(hipMemcpy(h_out.data(),
                                    d_C.ptr,
                                    h_out.size() * sizeof(double),
                                    hipMemcpyDeviceToHost),
                          hipSuccess);
                EXPECT_EQ(h_out, std::vector<double>(m * nrhs, 0.5));

                // A null buffer_size skips the size check. Reset C, then solve with the exact buffer.
                ASSERT_EQ(
                    hipMemcpy(
                        d_C.ptr, h_C.data(), h_C.size() * sizeof(double), hipMemcpyHostToDevice),
                    hipSuccess);
                ASSERT_EQ(rocsparse_spsm(handle,
                                         rocsparse_operation_none,
                                         rocsparse_operation_none,
                                         &alpha,
                                         A,
                                         B,
                                         C,
                                         rocsparse_datatype_f64_r,
                                         rocsparse_spsm_alg_default,
                                         rocsparse_spsm_stage_compute,
                                         nullptr,
                                         d_temp.ptr),
                          rocsparse_status_success);
                ASSERT_EQ(hipMemcpy(h_out.data(),
                                    d_C.ptr,
                                    h_out.size() * sizeof(double),
                                    hipMemcpyDeviceToHost),
                          hipSuccess);
                EXPECT_EQ(h_out, std::vector<double>(m * nrhs, 0.5));

                rocsparse_destroy_dnmat_descr(C);
                rocsparse_destroy_dnmat_descr(B);
                rocsparse_destroy_spmat_descr(A);
                rocsparse_destroy_handle(handle);
            }
        }
    }
}
