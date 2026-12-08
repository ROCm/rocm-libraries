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
// Bad-argument unit tests of the conversion of a dense matrix to a COO matrix:
//
//   rocsparse_Xdense2coo
//
// for the precisions of the YAML suite. They replace the bad-argument part of
// clients/testings/testing_dense2coo.cpp, which was driven by the YAML integration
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
    rocsparse_status dense2coo_api(rocsparse_handle     handle,
                                   rocsparse_int        m,
                                   rocsparse_int        n,
                                   rocsparse_mat_descr  descr,
                                   const T*             A,
                                   rocsparse_int        ld,
                                   const rocsparse_int* nnz_per_rows,
                                   T*                   coo_val,
                                   rocsparse_int*       coo_row_ind,
                                   rocsparse_int*       coo_col_ind);

#define UT_DENSE2COO_API(T, PFX)                                                          \
    template <>                                                                           \
    inline rocsparse_status dense2coo_api<T>(rocsparse_handle     handle,                 \
                                             rocsparse_int        m,                      \
                                             rocsparse_int        n,                      \
                                             rocsparse_mat_descr  descr,                  \
                                             const T*             A,                      \
                                             rocsparse_int        ld,                     \
                                             const rocsparse_int* nnz_per_rows,           \
                                             T*                   coo_val,                \
                                             rocsparse_int*       coo_row_ind,            \
                                             rocsparse_int*       coo_col_ind)            \
    {                                                                                     \
        return rocsparse_##PFX##dense2coo(                                                \
            handle, m, n, descr, A, ld, nnz_per_rows, coo_val, coo_row_ind, coo_col_ind); \
    }
    UT_DENSE2COO_API(float, s)
    UT_DENSE2COO_API(double, d)
    UT_DENSE2COO_API(rocsparse_float_complex, c)
    UT_DENSE2COO_API(rocsparse_double_complex, z)
#undef UT_DENSE2COO_API

    // The arguments of rocsparse_Xdense2coo, in API order.
    template <typename T>
    struct dense2coo_args
    {
        rocsparse_handle     handle;
        rocsparse_int        m;
        rocsparse_int        n;
        rocsparse_mat_descr  descr;
        const T*             A;
        rocsparse_int        ld;
        const rocsparse_int* nnz_per_rows;
        T*                   coo_val;
        rocsparse_int*       coo_row_ind;
        rocsparse_int*       coo_col_ind;

        rocsparse_status call() const
        {
            return dense2coo_api<T>(
                handle, m, n, descr, A, ld, nnz_per_rows, coo_val, coo_row_ind, coo_col_ind);
        }
    };

    template <typename T>
    class Dense2cooBadArg : public ::testing::Test
    {
    protected:
        static constexpr rocsparse_int safe_size = 100;

        // A failed creation throws, and gtest reports it as a failure of this test.
        rocsparse_local_handle    local_handle;
        rocsparse_local_mat_descr local_descr;

        // Arguments that pass validation, one set per phase.
        dense2coo_args<T> valid_dense2coo{};

        void SetUp() override
        {
            valid_dense2coo.handle       = local_handle;
            valid_dense2coo.m            = safe_size;
            valid_dense2coo.n            = safe_size;
            valid_dense2coo.descr        = local_descr;
            valid_dense2coo.A            = fake_pointer<const T*>();
            valid_dense2coo.ld           = safe_size;
            valid_dense2coo.nnz_per_rows = fake_pointer<const rocsparse_int*>();
            valid_dense2coo.coo_val      = fake_pointer<T*>();
            valid_dense2coo.coo_row_ind  = fake_pointer<rocsparse_int*>();
            valid_dense2coo.coo_col_ind  = fake_pointer<rocsparse_int*>();
        }

        // Every argument of rocsparse_Xdense2coo, in API order.
        static std::vector<bad_arg_case<dense2coo_args<T>>> dense2coo_cases()
        {
            using args = dense2coo_args<T>;
            return {
                // clang-format off
                {"handle", 0, [](args& a) { a.handle = nullptr; }, rocsparse_status_invalid_handle},
                {"m", 1, [](args& a) { a.m = -1; }, rocsparse_status_invalid_size},
                {"n", 2, [](args& a) { a.n = -1; }, rocsparse_status_invalid_size},
                {"descr", 3, [](args& a) { a.descr = nullptr; }, rocsparse_status_invalid_pointer},
                {"A", 4, [](args& a) { a.A = nullptr; }, rocsparse_status_invalid_pointer},
                {"ld", 5, [](args& a) { a.ld = -1; }, rocsparse_status_invalid_size},
                {"ld", 5, [](args& a) { a.ld = a.m - 1; }, rocsparse_status_invalid_size},
                {"nnz_per_rows", 6, [](args& a) { a.nnz_per_rows = nullptr; }, rocsparse_status_invalid_pointer},
                {"coo_val", 7, [](args& a) { a.coo_val = nullptr; }, rocsparse_status_invalid_pointer},
                {"coo_row_ind", 8, [](args& a) { a.coo_row_ind = nullptr; }, rocsparse_status_invalid_pointer},
                {"coo_col_ind", 9, [](args& a) { a.coo_col_ind = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }
    };

    TYPED_TEST_SUITE_P(Dense2cooBadArg);

    // ----- invalid arguments --------------------------------------------------
    TYPED_TEST_P(Dense2cooBadArg, dense2coo_invalid_argument)
    {
        for(const auto& c : TestFixture::dense2coo_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            dense2coo_args<TypeParam> args = this->valid_dense2coo;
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

    // The matrix must be stored sorted.
    TYPED_TEST_P(Dense2cooBadArg, require_sorted_storage)
    {
        ASSERT_EQ(
            rocsparse_set_mat_storage_mode(this->local_descr, rocsparse_storage_mode_unsorted),
            rocsparse_status_success);
        ASSERT_EQ(this->valid_dense2coo.call(), rocsparse_status_requires_sorted_storage);
    }

    REGISTER_TYPED_TEST_SUITE_P(Dense2cooBadArg,
                                dense2coo_invalid_argument,
                                require_sorted_storage);

    // The pre_checkin prefix is kept from when these tests lived in rocsparse-test,
    // so existing --gtest_filter=*pre_checkin* patterns still select them.
    INSTANTIATE_TYPED_TEST_SUITE_P(pre_checkin,
                                   Dense2cooBadArg,
                                   bad_arg_ut::all_precisions,
                                   bad_arg_ut::precision_name);
}
