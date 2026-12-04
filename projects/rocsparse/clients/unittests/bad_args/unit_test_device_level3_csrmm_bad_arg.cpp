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
// Bad-argument unit tests of the CSR matrix times dense matrix product:
//
//   rocsparse_Xcsrmm
//
// for the precisions of the YAML suite. They replace the bad-argument part of
// clients/testings/testing_csrmm.cpp, which was driven by the YAML integration
// suite through bad_arg_analysis.
//
// Every case starts from one set of arguments that passes validation, corrupts
// exactly ONE argument and checks the status the library returns for it. The
// valid set uses the fake address 0x4 for every array: the library must reject
// the call during argument validation, before any array is read or any kernel
// is launched, so no device memory is needed (a dereference would crash, which
// is itself a failure of the test).
//
#include "../../include/utility.hpp"
#include "../unit_test_utils.hpp"
#include "unit_test_bad_arg_utils.hpp"

#include <vector>

namespace
{
    using bad_arg_ut::bad_arg_case;
    using bad_arg_ut::fake_pointer;

    // ----- per-precision C API overloads ------------------------------------
    template <typename T>
    rocsparse_status csrmm_api(rocsparse_handle     handle,
                               rocsparse_operation  trans_A,
                               rocsparse_operation  trans_B,
                               rocsparse_int        m,
                               rocsparse_int        n,
                               rocsparse_int        k,
                               rocsparse_int        nnz,
                               const T*             alpha,
                               rocsparse_mat_descr  descr,
                               const T*             csr_val,
                               const rocsparse_int* csr_row_ptr,
                               const rocsparse_int* csr_col_ind,
                               const T*             B,
                               rocsparse_int        ldb,
                               const T*             beta,
                               T*                   C,
                               rocsparse_int        ldc);

#define UT_CSRMM_API(T, PFX)                                               \
    template <>                                                            \
    inline rocsparse_status csrmm_api<T>(rocsparse_handle     handle,      \
                                         rocsparse_operation  trans_A,     \
                                         rocsparse_operation  trans_B,     \
                                         rocsparse_int        m,           \
                                         rocsparse_int        n,           \
                                         rocsparse_int        k,           \
                                         rocsparse_int        nnz,         \
                                         const T*             alpha,       \
                                         rocsparse_mat_descr  descr,       \
                                         const T*             csr_val,     \
                                         const rocsparse_int* csr_row_ptr, \
                                         const rocsparse_int* csr_col_ind, \
                                         const T*             B,           \
                                         rocsparse_int        ldb,         \
                                         const T*             beta,        \
                                         T*                   C,           \
                                         rocsparse_int        ldc)         \
    {                                                                      \
        return rocsparse_##PFX##csrmm(handle,                              \
                                      trans_A,                             \
                                      trans_B,                             \
                                      m,                                   \
                                      n,                                   \
                                      k,                                   \
                                      nnz,                                 \
                                      alpha,                               \
                                      descr,                               \
                                      csr_val,                             \
                                      csr_row_ptr,                         \
                                      csr_col_ind,                         \
                                      B,                                   \
                                      ldb,                                 \
                                      beta,                                \
                                      C,                                   \
                                      ldc);                                \
    }
    UT_CSRMM_API(float, s)
    UT_CSRMM_API(double, d)
    UT_CSRMM_API(rocsparse_float_complex, c)
    UT_CSRMM_API(rocsparse_double_complex, z)
#undef UT_CSRMM_API

    // The arguments of rocsparse_Xcsrmm, in API order.
    template <typename T>
    struct csrmm_args
    {
        rocsparse_handle     handle;
        rocsparse_operation  trans_A;
        rocsparse_operation  trans_B;
        rocsparse_int        m;
        rocsparse_int        n;
        rocsparse_int        k;
        rocsparse_int        nnz;
        const T*             alpha;
        rocsparse_mat_descr  descr;
        const T*             csr_val;
        const rocsparse_int* csr_row_ptr;
        const rocsparse_int* csr_col_ind;
        const T*             B;
        rocsparse_int        ldb;
        const T*             beta;
        T*                   C;
        rocsparse_int        ldc;

        rocsparse_status call() const
        {
            return csrmm_api<T>(handle,
                                trans_A,
                                trans_B,
                                m,
                                n,
                                k,
                                nnz,
                                alpha,
                                descr,
                                csr_val,
                                csr_row_ptr,
                                csr_col_ind,
                                B,
                                ldb,
                                beta,
                                C,
                                ldc);
        }
    };

    template <typename T>
    class CsrmmBadArg : public ::testing::Test
    {
    protected:
        static constexpr rocsparse_int safe_size = 100;

        // A failed creation throws, and gtest reports it as a failure of this test.
        rocsparse_local_handle    local_handle;
        rocsparse_local_mat_descr local_descr;
        T                         h_alpha = static_cast<T>(1);
        T                         h_beta  = static_cast<T>(1);

        // Arguments that pass validation, one set per phase.
        csrmm_args<T> valid_compute{};

        void SetUp() override
        {
            valid_compute.handle      = local_handle;
            valid_compute.trans_A     = rocsparse_operation_none;
            valid_compute.trans_B     = rocsparse_operation_none;
            valid_compute.m           = safe_size;
            valid_compute.n           = safe_size;
            valid_compute.k           = safe_size;
            valid_compute.nnz         = safe_size;
            valid_compute.alpha       = &h_alpha;
            valid_compute.descr       = local_descr;
            valid_compute.csr_val     = fake_pointer<const T*>();
            valid_compute.csr_row_ptr = fake_pointer<const rocsparse_int*>();
            valid_compute.csr_col_ind = fake_pointer<const rocsparse_int*>();
            valid_compute.B           = fake_pointer<const T*>();
            valid_compute.ldb         = safe_size;
            valid_compute.beta        = &h_beta;
            valid_compute.C           = fake_pointer<T*>();
            valid_compute.ldc         = safe_size;
        }

        // Every argument of rocsparse_Xcsrmm, in API order.
        static std::vector<bad_arg_case<csrmm_args<T>>> compute_cases()
        {
            using args = csrmm_args<T>;
            return {
                // clang-format off
                {"handle", 0, [](args& a) { a.handle = nullptr; }, rocsparse_status_invalid_handle},
                {"trans_A", 1, [](args& a) { a.trans_A = static_cast<rocsparse_operation>(-1); }, rocsparse_status_invalid_value},
                {"trans_B", 2, [](args& a) { a.trans_B = static_cast<rocsparse_operation>(-1); }, rocsparse_status_invalid_value},
                {"m", 3, [](args& a) { a.m = -1; }, rocsparse_status_invalid_size},
                {"n", 4, [](args& a) { a.n = -1; }, rocsparse_status_invalid_size},
                {"k", 5, [](args& a) { a.k = -1; }, rocsparse_status_invalid_size},
                {"nnz", 6, [](args& a) { a.nnz = -1; }, rocsparse_status_invalid_size},
                {"alpha", 7, [](args& a) { a.alpha = nullptr; }, rocsparse_status_invalid_pointer},
                {"descr", 8, [](args& a) { a.descr = nullptr; }, rocsparse_status_invalid_pointer},
                {"csr_val", 9, [](args& a) { a.csr_val = nullptr; }, rocsparse_status_invalid_pointer},
                {"csr_row_ptr", 10, [](args& a) { a.csr_row_ptr = nullptr; }, rocsparse_status_invalid_pointer},
                {"csr_col_ind", 11, [](args& a) { a.csr_col_ind = nullptr; }, rocsparse_status_invalid_pointer},
                {"dense_B", 12, [](args& a) { a.B = nullptr; }, rocsparse_status_invalid_pointer},
                {"ldb", 13, [](args& a) { a.ldb = -1; }, rocsparse_status_invalid_size},
                {"beta", 14, [](args& a) { a.beta = nullptr; }, rocsparse_status_invalid_pointer},
                {"dense_C", 15, [](args& a) { a.C = nullptr; }, rocsparse_status_invalid_pointer},
                {"ldc", 16, [](args& a) { a.ldc = -1; }, rocsparse_status_invalid_size},
                // clang-format on
            };
        }
    };

    TYPED_TEST_SUITE_P(CsrmmBadArg);

    // ----- invalid arguments --------------------------------------------------
    TYPED_TEST_P(CsrmmBadArg, compute_invalid_argument)
    {
        for(const auto& c : TestFixture::compute_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            csrmm_args<TypeParam> args = this->valid_compute;
            c.corrupt(args);
            // Created before the call so the library records which argument it rejects.
            bad_arg_ut::bad_arg_recorder recorder;
            const rocsparse_status       status = args.call();
            ASSERT_EQ(status, c.expected) << "returned " << rocsparse_get_status_name(status)
                                          << ", expected " << rocsparse_get_status_name(c.expected);
            ASSERT_EQ(recorder.name(), c.name) << "the library blamed a different argument";
            ASSERT_EQ(recorder.index(), c.index) << "the library reported a different position";
        }
    }

    // The routine supports general matrices only.
    TYPED_TEST_P(CsrmmBadArg, reject_unsupported_matrix_type)
    {
        const rocsparse_matrix_type types[] = {rocsparse_matrix_type_symmetric,
                                               rocsparse_matrix_type_hermitian,
                                               rocsparse_matrix_type_triangular};
        for(const rocsparse_matrix_type type : types)
        {
            SCOPED_TRACE(::testing::Message() << "matrix type " << static_cast<int>(type));
            ASSERT_EQ(rocsparse_set_mat_type(this->local_descr, type), rocsparse_status_success);
            ASSERT_EQ(this->valid_compute.call(), rocsparse_status_not_implemented);
        }
    }

    // The matrix must be stored sorted.
    TYPED_TEST_P(CsrmmBadArg, require_sorted_storage)
    {
        ASSERT_EQ(
            rocsparse_set_mat_storage_mode(this->local_descr, rocsparse_storage_mode_unsorted),
            rocsparse_status_success);
        ASSERT_EQ(this->valid_compute.call(), rocsparse_status_requires_sorted_storage);
    }

    // ldb and ldc must be at least the number of rows of B and of C.
    TYPED_TEST_P(CsrmmBadArg, reject_small_leading_dimension)
    {
        const rocsparse_int m = 3, n = 14, k = 32;
        struct ld_case
        {
            rocsparse_operation trans[2];
            rocsparse_int       min_ld[2];
        };
        const ld_case ld_cases[] = {
            {{rocsparse_operation_none, rocsparse_operation_none}, {k, m}},
            {{rocsparse_operation_none, rocsparse_operation_transpose}, {n, m}},
            {{rocsparse_operation_none, rocsparse_operation_conjugate_transpose}, {n, m}},
            {{rocsparse_operation_transpose, rocsparse_operation_none}, {m, k}},
            {{rocsparse_operation_transpose, rocsparse_operation_transpose}, {n, k}},
            {{rocsparse_operation_transpose, rocsparse_operation_conjugate_transpose}, {n, k}},
            {{rocsparse_operation_conjugate_transpose, rocsparse_operation_none}, {m, k}},
            {{rocsparse_operation_conjugate_transpose, rocsparse_operation_transpose}, {n, k}},
            {{rocsparse_operation_conjugate_transpose, rocsparse_operation_conjugate_transpose},
             {n, k}},
        };

        const char* const names[]   = {"ldb", "ldc"};
        const int         indices[] = {13, 16};

        for(const ld_case& c : ld_cases)
        {
            for(int which = 0; which < 2; ++which)
            {
                SCOPED_TRACE(::testing::Message() << "ld " << names[which] << " of operations "
                                                  << static_cast<int>(c.trans[0]) << ","
                                                  << static_cast<int>(c.trans[1]));
                auto args                  = this->valid_compute;
                args.m                     = m;
                args.n                     = n;
                args.k                     = k;
                args.trans_A               = c.trans[0];
                args.trans_B               = c.trans[1];
                args.ldb                   = c.min_ld[0];
                args.ldc                   = c.min_ld[1];
                rocsparse_int* const lds[] = {&args.ldb, &args.ldc};
                *lds[which]                = c.min_ld[which] - 1;
                bad_arg_ut::bad_arg_recorder recorder;
                const rocsparse_status       status = args.call();
                ASSERT_EQ(status, rocsparse_status_invalid_size)
                    << "returned " << rocsparse_get_status_name(status);
                ASSERT_EQ(recorder.name(), names[which]);
                ASSERT_EQ(recorder.index(), indices[which]);
            }
        }
    }

    REGISTER_TYPED_TEST_SUITE_P(CsrmmBadArg,
                                compute_invalid_argument,
                                reject_unsupported_matrix_type,
                                require_sorted_storage,
                                reject_small_leading_dimension);

    // The pre_checkin prefix is kept from when these tests lived in rocsparse-test,
    // so existing --gtest_filter=*pre_checkin* patterns still select them.
    INSTANTIATE_TYPED_TEST_SUITE_P(pre_checkin,
                                   CsrmmBadArg,
                                   bad_arg_ut::all_precisions,
                                   bad_arg_ut::precision_name);
}
