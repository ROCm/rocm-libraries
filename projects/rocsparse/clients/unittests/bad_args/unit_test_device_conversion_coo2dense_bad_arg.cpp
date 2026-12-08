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
// Bad-argument unit tests of the conversion of a COO matrix to a dense matrix:
//
//   rocsparse_Xcoo2dense
//
// for the precisions of the YAML suite. They replace the bad-argument part of
// clients/testings/testing_coo2dense.cpp, which was driven by the YAML integration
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
    rocsparse_status coo2dense_api(rocsparse_handle     handle,
                                   rocsparse_int        m,
                                   rocsparse_int        n,
                                   rocsparse_int        nnz,
                                   rocsparse_mat_descr  descr,
                                   const T*             coo_val,
                                   const rocsparse_int* coo_row_ind,
                                   const rocsparse_int* coo_col_ind,
                                   T*                   A,
                                   rocsparse_int        ld);

#define UT_COO2DENSE_API(T, PFX)                                                 \
    template <>                                                                  \
    inline rocsparse_status coo2dense_api<T>(rocsparse_handle     handle,        \
                                             rocsparse_int        m,             \
                                             rocsparse_int        n,             \
                                             rocsparse_int        nnz,           \
                                             rocsparse_mat_descr  descr,         \
                                             const T*             coo_val,       \
                                             const rocsparse_int* coo_row_ind,   \
                                             const rocsparse_int* coo_col_ind,   \
                                             T*                   A,             \
                                             rocsparse_int        ld)            \
    {                                                                            \
        return rocsparse_##PFX##coo2dense(                                       \
            handle, m, n, nnz, descr, coo_val, coo_row_ind, coo_col_ind, A, ld); \
    }
    UT_COO2DENSE_API(float, s)
    UT_COO2DENSE_API(double, d)
    UT_COO2DENSE_API(rocsparse_float_complex, c)
    UT_COO2DENSE_API(rocsparse_double_complex, z)
#undef UT_COO2DENSE_API

    // The arguments of rocsparse_Xcoo2dense, in API order.
    template <typename T>
    struct coo2dense_args
    {
        rocsparse_handle     handle;
        rocsparse_int        m;
        rocsparse_int        n;
        rocsparse_int        nnz;
        rocsparse_mat_descr  descr;
        const T*             coo_val;
        const rocsparse_int* coo_row_ind;
        const rocsparse_int* coo_col_ind;
        T*                   A;
        rocsparse_int        ld;

        rocsparse_status call() const
        {
            return coo2dense_api<T>(
                handle, m, n, nnz, descr, coo_val, coo_row_ind, coo_col_ind, A, ld);
        }
    };

    template <typename T>
    class Coo2denseBadArg : public ::testing::Test
    {
    protected:
        static constexpr rocsparse_int safe_size = 100;

        // A failed creation throws, and gtest reports it as a failure of this test.
        rocsparse_local_handle    local_handle;
        rocsparse_local_mat_descr local_descr;

        // Arguments that pass validation, one set per phase.
        coo2dense_args<T> valid_coo2dense{};

        void SetUp() override
        {
            valid_coo2dense.handle      = local_handle;
            valid_coo2dense.m           = safe_size;
            valid_coo2dense.n           = safe_size;
            valid_coo2dense.nnz         = safe_size;
            valid_coo2dense.descr       = local_descr;
            valid_coo2dense.coo_val     = fake_pointer<const T*>();
            valid_coo2dense.coo_row_ind = fake_pointer<const rocsparse_int*>();
            valid_coo2dense.coo_col_ind = fake_pointer<const rocsparse_int*>();
            valid_coo2dense.A           = fake_pointer<T*>();
            valid_coo2dense.ld          = safe_size;
        }

        // Every argument of rocsparse_Xcoo2dense, in API order.
        static std::vector<bad_arg_case<coo2dense_args<T>>> coo2dense_cases()
        {
            using args = coo2dense_args<T>;
            return {
                // clang-format off
                {"handle", 0, [](args& a) { a.handle = nullptr; }, rocsparse_status_invalid_handle},
                {"m", 1, [](args& a) { a.m = -1; }, rocsparse_status_invalid_size},
                {"n", 2, [](args& a) { a.n = -1; }, rocsparse_status_invalid_size},
                {"nnz", 3, [](args& a) { a.nnz = -1; }, rocsparse_status_invalid_size},
                {"descr", 4, [](args& a) { a.descr = nullptr; }, rocsparse_status_invalid_pointer},
                {"coo_val", 5, [](args& a) { a.coo_val = nullptr; }, rocsparse_status_invalid_pointer},
                {"coo_row_ind", 6, [](args& a) { a.coo_row_ind = nullptr; }, rocsparse_status_invalid_pointer},
                {"coo_col_ind", 7, [](args& a) { a.coo_col_ind = nullptr; }, rocsparse_status_invalid_pointer},
                {"A", 8, [](args& a) { a.A = nullptr; }, rocsparse_status_invalid_pointer},
                {"lda", 9, [](args& a) { a.ld = -1; }, rocsparse_status_invalid_size},
                {"lda", 9, [](args& a) { a.ld = a.m - 1; }, rocsparse_status_invalid_size},
                // clang-format on
            };
        }
    };

    TYPED_TEST_SUITE_P(Coo2denseBadArg);

    // ----- invalid arguments --------------------------------------------------
    TYPED_TEST_P(Coo2denseBadArg, coo2dense_invalid_argument)
    {
        for(const auto& c : TestFixture::coo2dense_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            coo2dense_args<TypeParam> args = this->valid_coo2dense;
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

    REGISTER_TYPED_TEST_SUITE_P(Coo2denseBadArg, coo2dense_invalid_argument);

    // The pre_checkin prefix is kept from when these tests lived in rocsparse-test,
    // so existing --gtest_filter=*pre_checkin* patterns still select them.
    INSTANTIATE_TYPED_TEST_SUITE_P(pre_checkin,
                                   Coo2denseBadArg,
                                   bad_arg_ut::all_precisions,
                                   bad_arg_ut::precision_name);
}
