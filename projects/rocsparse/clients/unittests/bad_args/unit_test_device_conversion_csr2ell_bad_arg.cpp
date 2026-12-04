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
// Bad-argument unit tests of the conversion of a CSR matrix to an ELL matrix:
//
//   rocsparse_csr2ell_width, rocsparse_Xcsr2ell
//
// for the precisions of the YAML suite. They replace the bad-argument part of
// clients/testings/testing_csr2ell.cpp, which was driven by the YAML integration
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
    rocsparse_status csr2ell_api(rocsparse_handle     handle,
                                 rocsparse_int        m,
                                 rocsparse_mat_descr  csr_descr,
                                 const T*             csr_val,
                                 const rocsparse_int* csr_row_ptr,
                                 const rocsparse_int* csr_col_ind,
                                 rocsparse_mat_descr  ell_descr,
                                 rocsparse_int        ell_width,
                                 T*                   ell_val,
                                 rocsparse_int*       ell_col_ind);

#define UT_CSR2ELL_API(T, PFX)                                               \
    template <>                                                              \
    inline rocsparse_status csr2ell_api<T>(rocsparse_handle     handle,      \
                                           rocsparse_int        m,           \
                                           rocsparse_mat_descr  csr_descr,   \
                                           const T*             csr_val,     \
                                           const rocsparse_int* csr_row_ptr, \
                                           const rocsparse_int* csr_col_ind, \
                                           rocsparse_mat_descr  ell_descr,   \
                                           rocsparse_int        ell_width,   \
                                           T*                   ell_val,     \
                                           rocsparse_int*       ell_col_ind) \
    {                                                                        \
        return rocsparse_##PFX##csr2ell(handle,                              \
                                        m,                                   \
                                        csr_descr,                           \
                                        csr_val,                             \
                                        csr_row_ptr,                         \
                                        csr_col_ind,                         \
                                        ell_descr,                           \
                                        ell_width,                           \
                                        ell_val,                             \
                                        ell_col_ind);                        \
    }
    UT_CSR2ELL_API(float, s)
    UT_CSR2ELL_API(double, d)
    UT_CSR2ELL_API(rocsparse_float_complex, c)
    UT_CSR2ELL_API(rocsparse_double_complex, z)
#undef UT_CSR2ELL_API

    // The arguments of rocsparse_csr2ell_width, in API order.
    struct csr2ell_width_args
    {
        rocsparse_handle     handle;
        rocsparse_int        m;
        rocsparse_mat_descr  csr_descr;
        const rocsparse_int* csr_row_ptr;
        rocsparse_mat_descr  ell_descr;
        rocsparse_int*       ell_width;

        rocsparse_status call() const
        {
            return rocsparse_csr2ell_width(handle, m, csr_descr, csr_row_ptr, ell_descr, ell_width);
        }
    };

    // The arguments of rocsparse_Xcsr2ell, in API order.
    template <typename T>
    struct csr2ell_args
    {
        rocsparse_handle     handle;
        rocsparse_int        m;
        rocsparse_mat_descr  csr_descr;
        const T*             csr_val;
        const rocsparse_int* csr_row_ptr;
        const rocsparse_int* csr_col_ind;
        rocsparse_mat_descr  ell_descr;
        rocsparse_int        ell_width;
        T*                   ell_val;
        rocsparse_int*       ell_col_ind;

        rocsparse_status call() const
        {
            return csr2ell_api<T>(handle,
                                  m,
                                  csr_descr,
                                  csr_val,
                                  csr_row_ptr,
                                  csr_col_ind,
                                  ell_descr,
                                  ell_width,
                                  ell_val,
                                  ell_col_ind);
        }
    };

    template <typename T>
    class Csr2ellBadArg : public ::testing::Test
    {
    protected:
        static constexpr rocsparse_int safe_size = 100;

        // A failed creation throws, and gtest reports it as a failure of this test.
        rocsparse_local_handle    local_handle;
        rocsparse_local_mat_descr local_descr;

        // Arguments that pass validation, one set per phase.
        csr2ell_width_args valid_csr2ell_width{};
        csr2ell_args<T>    valid_csr2ell{};

        void SetUp() override
        {
            valid_csr2ell_width.handle      = local_handle;
            valid_csr2ell_width.m           = safe_size;
            valid_csr2ell_width.csr_descr   = local_descr;
            valid_csr2ell_width.csr_row_ptr = fake_pointer<const rocsparse_int*>();
            valid_csr2ell_width.ell_descr   = local_descr;
            valid_csr2ell_width.ell_width   = fake_pointer<rocsparse_int*>();

            valid_csr2ell.handle      = local_handle;
            valid_csr2ell.m           = safe_size;
            valid_csr2ell.csr_descr   = local_descr;
            valid_csr2ell.csr_val     = fake_pointer<const T*>();
            valid_csr2ell.csr_row_ptr = fake_pointer<const rocsparse_int*>();
            valid_csr2ell.csr_col_ind = fake_pointer<const rocsparse_int*>();
            valid_csr2ell.ell_descr   = local_descr;
            valid_csr2ell.ell_width   = safe_size;
            valid_csr2ell.ell_val     = fake_pointer<T*>();
            valid_csr2ell.ell_col_ind = fake_pointer<rocsparse_int*>();
        }

        // Every argument of rocsparse_csr2ell_width, in API order.
        static std::vector<bad_arg_case<csr2ell_width_args>> csr2ell_width_cases()
        {
            using args = csr2ell_width_args;
            return {
                // clang-format off
                {"handle", 0, [](args& a) { a.handle = nullptr; }, rocsparse_status_invalid_handle},
                {"m", 1, [](args& a) { a.m = -1; }, rocsparse_status_invalid_size},
                {"csr_descr", 2, [](args& a) { a.csr_descr = nullptr; }, rocsparse_status_invalid_pointer},
                {"csr_row_ptr", 3, [](args& a) { a.csr_row_ptr = nullptr; }, rocsparse_status_invalid_pointer},
                {"ell_descr", 4, [](args& a) { a.ell_descr = nullptr; }, rocsparse_status_invalid_pointer},
                {"ell_width", 5, [](args& a) { a.ell_width = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }

        // Every argument of rocsparse_Xcsr2ell, in API order.
        static std::vector<bad_arg_case<csr2ell_args<T>>> csr2ell_cases()
        {
            using args = csr2ell_args<T>;
            return {
                // clang-format off
                {"handle", 0, [](args& a) { a.handle = nullptr; }, rocsparse_status_invalid_handle},
                {"m", 1, [](args& a) { a.m = -1; }, rocsparse_status_invalid_size},
                {"csr_descr", 2, [](args& a) { a.csr_descr = nullptr; }, rocsparse_status_invalid_pointer},
                {"csr_val", 3, [](args& a) { a.csr_val = nullptr; }, rocsparse_status_invalid_pointer},
                {"csr_row_ptr", 4, [](args& a) { a.csr_row_ptr = nullptr; }, rocsparse_status_invalid_pointer},
                {"csr_col_ind", 5, [](args& a) { a.csr_col_ind = nullptr; }, rocsparse_status_invalid_pointer},
                {"ell_descr", 6, [](args& a) { a.ell_descr = nullptr; }, rocsparse_status_invalid_pointer},
                {"ell_width", 7, [](args& a) { a.ell_width = -1; }, rocsparse_status_invalid_size},
                {"ell_val", 8, [](args& a) { a.ell_val = nullptr; }, rocsparse_status_invalid_pointer},
                {"ell_col_ind", 9, [](args& a) { a.ell_col_ind = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }
    };

    TYPED_TEST_SUITE_P(Csr2ellBadArg);

    // ----- invalid arguments --------------------------------------------------
    TYPED_TEST_P(Csr2ellBadArg, csr2ell_width_invalid_argument)
    {
        for(const auto& c : TestFixture::csr2ell_width_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            csr2ell_width_args args = this->valid_csr2ell_width;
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

    TYPED_TEST_P(Csr2ellBadArg, csr2ell_invalid_argument)
    {
        for(const auto& c : TestFixture::csr2ell_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            csr2ell_args<TypeParam> args = this->valid_csr2ell;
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
    TYPED_TEST_P(Csr2ellBadArg, require_sorted_storage)
    {
        ASSERT_EQ(
            rocsparse_set_mat_storage_mode(this->local_descr, rocsparse_storage_mode_unsorted),
            rocsparse_status_success);
        ASSERT_EQ(this->valid_csr2ell_width.call(), rocsparse_status_requires_sorted_storage);
        ASSERT_EQ(this->valid_csr2ell.call(), rocsparse_status_requires_sorted_storage);
    }

    REGISTER_TYPED_TEST_SUITE_P(Csr2ellBadArg,
                                csr2ell_width_invalid_argument,
                                csr2ell_invalid_argument,
                                require_sorted_storage);

    // The pre_checkin prefix is kept from when these tests lived in rocsparse-test,
    // so existing --gtest_filter=*pre_checkin* patterns still select them.
    INSTANTIATE_TYPED_TEST_SUITE_P(pre_checkin,
                                   Csr2ellBadArg,
                                   bad_arg_ut::all_precisions,
                                   bad_arg_ut::precision_name);
}
