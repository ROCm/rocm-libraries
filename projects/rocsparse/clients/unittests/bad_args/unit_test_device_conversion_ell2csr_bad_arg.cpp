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
// Bad-argument unit tests of the conversion of an ELL matrix to a CSR matrix:
//
//   rocsparse_ell2csr_nnz, rocsparse_Xell2csr
//
// for the precisions of the YAML suite. They replace the bad-argument part of
// clients/testings/testing_ell2csr.cpp, which was driven by the YAML integration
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
    rocsparse_status ell2csr_api(rocsparse_handle     handle,
                                 rocsparse_int        m,
                                 rocsparse_int        n,
                                 rocsparse_mat_descr  ell_descr,
                                 rocsparse_int        ell_width,
                                 const T*             ell_val,
                                 const rocsparse_int* ell_col_ind,
                                 rocsparse_mat_descr  csr_descr,
                                 T*                   csr_val,
                                 const rocsparse_int* csr_row_ptr,
                                 rocsparse_int*       csr_col_ind);

#define UT_ELL2CSR_API(T, PFX)                                               \
    template <>                                                              \
    inline rocsparse_status ell2csr_api<T>(rocsparse_handle     handle,      \
                                           rocsparse_int        m,           \
                                           rocsparse_int        n,           \
                                           rocsparse_mat_descr  ell_descr,   \
                                           rocsparse_int        ell_width,   \
                                           const T*             ell_val,     \
                                           const rocsparse_int* ell_col_ind, \
                                           rocsparse_mat_descr  csr_descr,   \
                                           T*                   csr_val,     \
                                           const rocsparse_int* csr_row_ptr, \
                                           rocsparse_int*       csr_col_ind) \
    {                                                                        \
        return rocsparse_##PFX##ell2csr(handle,                              \
                                        m,                                   \
                                        n,                                   \
                                        ell_descr,                           \
                                        ell_width,                           \
                                        ell_val,                             \
                                        ell_col_ind,                         \
                                        csr_descr,                           \
                                        csr_val,                             \
                                        csr_row_ptr,                         \
                                        csr_col_ind);                        \
    }
    UT_ELL2CSR_API(float, s)
    UT_ELL2CSR_API(double, d)
    UT_ELL2CSR_API(rocsparse_float_complex, c)
    UT_ELL2CSR_API(rocsparse_double_complex, z)
#undef UT_ELL2CSR_API

    // The arguments of rocsparse_ell2csr_nnz, in API order.
    struct ell2csr_nnz_args
    {
        rocsparse_handle     handle;
        rocsparse_int        m;
        rocsparse_int        n;
        rocsparse_mat_descr  ell_descr;
        rocsparse_int        ell_width;
        const rocsparse_int* ell_col_ind;
        rocsparse_mat_descr  csr_descr;
        rocsparse_int*       csr_row_ptr;
        rocsparse_int*       csr_nnz;

        rocsparse_status call() const
        {
            return rocsparse_ell2csr_nnz(
                handle, m, n, ell_descr, ell_width, ell_col_ind, csr_descr, csr_row_ptr, csr_nnz);
        }
    };

    // The arguments of rocsparse_Xell2csr, in API order.
    template <typename T>
    struct ell2csr_args
    {
        rocsparse_handle     handle;
        rocsparse_int        m;
        rocsparse_int        n;
        rocsparse_mat_descr  ell_descr;
        rocsparse_int        ell_width;
        const T*             ell_val;
        const rocsparse_int* ell_col_ind;
        rocsparse_mat_descr  csr_descr;
        T*                   csr_val;
        const rocsparse_int* csr_row_ptr;
        rocsparse_int*       csr_col_ind;

        rocsparse_status call() const
        {
            return ell2csr_api<T>(handle,
                                  m,
                                  n,
                                  ell_descr,
                                  ell_width,
                                  ell_val,
                                  ell_col_ind,
                                  csr_descr,
                                  csr_val,
                                  csr_row_ptr,
                                  csr_col_ind);
        }
    };

    template <typename T>
    class Ell2csrBadArg : public ::testing::Test
    {
    protected:
        static constexpr rocsparse_int safe_size = 100;

        // A failed creation throws, and gtest reports it as a failure of this test.
        rocsparse_local_handle    local_handle;
        rocsparse_local_mat_descr local_descr;

        // Arguments that pass validation, one set per phase.
        ell2csr_nnz_args valid_ell2csr_nnz{};
        ell2csr_args<T>  valid_ell2csr{};

        void SetUp() override
        {
            valid_ell2csr_nnz.handle      = local_handle;
            valid_ell2csr_nnz.m           = safe_size;
            valid_ell2csr_nnz.n           = safe_size;
            valid_ell2csr_nnz.ell_descr   = local_descr;
            valid_ell2csr_nnz.ell_width   = safe_size;
            valid_ell2csr_nnz.ell_col_ind = fake_pointer<const rocsparse_int*>();
            valid_ell2csr_nnz.csr_descr   = local_descr;
            valid_ell2csr_nnz.csr_row_ptr = fake_pointer<rocsparse_int*>();
            valid_ell2csr_nnz.csr_nnz     = fake_pointer<rocsparse_int*>();

            valid_ell2csr.handle      = local_handle;
            valid_ell2csr.m           = safe_size;
            valid_ell2csr.n           = safe_size;
            valid_ell2csr.ell_descr   = local_descr;
            valid_ell2csr.ell_width   = safe_size;
            valid_ell2csr.ell_val     = fake_pointer<const T*>();
            valid_ell2csr.ell_col_ind = fake_pointer<const rocsparse_int*>();
            valid_ell2csr.csr_descr   = local_descr;
            valid_ell2csr.csr_val     = fake_pointer<T*>();
            valid_ell2csr.csr_row_ptr = fake_pointer<const rocsparse_int*>();
            valid_ell2csr.csr_col_ind = fake_pointer<rocsparse_int*>();
        }

        // Every argument of rocsparse_ell2csr_nnz, in API order.
        static std::vector<bad_arg_case<ell2csr_nnz_args>> ell2csr_nnz_cases()
        {
            using args = ell2csr_nnz_args;
            return {
                // clang-format off
                {"handle", 0, [](args& a) { a.handle = nullptr; }, rocsparse_status_invalid_handle},
                {"m", 1, [](args& a) { a.m = -1; }, rocsparse_status_invalid_size},
                {"n", 2, [](args& a) { a.n = -1; }, rocsparse_status_invalid_size},
                {"ell_descr", 3, [](args& a) { a.ell_descr = nullptr; }, rocsparse_status_invalid_pointer},
                {"ell_width", 4, [](args& a) { a.ell_width = -1; }, rocsparse_status_invalid_size},
                {"ell_col_ind", 5, [](args& a) { a.ell_col_ind = nullptr; }, rocsparse_status_invalid_pointer},
                {"csr_descr", 6, [](args& a) { a.csr_descr = nullptr; }, rocsparse_status_invalid_pointer},
                {"csr_row_ptr", 7, [](args& a) { a.csr_row_ptr = nullptr; }, rocsparse_status_invalid_pointer},
                {"csr_nnz", 8, [](args& a) { a.csr_nnz = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }

        // Every argument of rocsparse_Xell2csr, in API order.
        static std::vector<bad_arg_case<ell2csr_args<T>>> ell2csr_cases()
        {
            using args = ell2csr_args<T>;
            return {
                // clang-format off
                {"handle", 0, [](args& a) { a.handle = nullptr; }, rocsparse_status_invalid_handle},
                {"m", 1, [](args& a) { a.m = -1; }, rocsparse_status_invalid_size},
                {"n", 2, [](args& a) { a.n = -1; }, rocsparse_status_invalid_size},
                {"ell_descr", 3, [](args& a) { a.ell_descr = nullptr; }, rocsparse_status_invalid_pointer},
                {"ell_width", 4, [](args& a) { a.ell_width = -1; }, rocsparse_status_invalid_size},
                {"ell_val", 5, [](args& a) { a.ell_val = nullptr; }, rocsparse_status_invalid_pointer},
                {"ell_col_ind", 6, [](args& a) { a.ell_col_ind = nullptr; }, rocsparse_status_invalid_pointer},
                {"csr_descr", 7, [](args& a) { a.csr_descr = nullptr; }, rocsparse_status_invalid_pointer},
                {"csr_val", 8, [](args& a) { a.csr_val = nullptr; }, rocsparse_status_invalid_pointer},
                {"csr_row_ptr", 9, [](args& a) { a.csr_row_ptr = nullptr; }, rocsparse_status_invalid_pointer},
                {"csr_col_ind", 10, [](args& a) { a.csr_col_ind = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }
    };

    TYPED_TEST_SUITE_P(Ell2csrBadArg);

    // ----- invalid arguments --------------------------------------------------
    TYPED_TEST_P(Ell2csrBadArg, ell2csr_nnz_invalid_argument)
    {
        for(const auto& c : TestFixture::ell2csr_nnz_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            ell2csr_nnz_args args = this->valid_ell2csr_nnz;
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

    TYPED_TEST_P(Ell2csrBadArg, ell2csr_invalid_argument)
    {
        for(const auto& c : TestFixture::ell2csr_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            ell2csr_args<TypeParam> args = this->valid_ell2csr;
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
    TYPED_TEST_P(Ell2csrBadArg, require_sorted_storage)
    {
        ASSERT_EQ(
            rocsparse_set_mat_storage_mode(this->local_descr, rocsparse_storage_mode_unsorted),
            rocsparse_status_success);
        ASSERT_EQ(this->valid_ell2csr_nnz.call(), rocsparse_status_requires_sorted_storage);
        ASSERT_EQ(this->valid_ell2csr.call(), rocsparse_status_requires_sorted_storage);
    }

    REGISTER_TYPED_TEST_SUITE_P(Ell2csrBadArg,
                                ell2csr_nnz_invalid_argument,
                                ell2csr_invalid_argument,
                                require_sorted_storage);

    // The pre_checkin prefix is kept from when these tests lived in rocsparse-test,
    // so existing --gtest_filter=*pre_checkin* patterns still select them.
    INSTANTIATE_TYPED_TEST_SUITE_P(pre_checkin,
                                   Ell2csrBadArg,
                                   bad_arg_ut::all_precisions,
                                   bad_arg_ut::precision_name);
}
