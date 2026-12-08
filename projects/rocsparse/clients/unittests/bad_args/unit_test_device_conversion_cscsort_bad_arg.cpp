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
// Bad-argument unit tests of the sort of a CSC matrix:
//
//   rocsparse_cscsort_buffer_size, rocsparse_cscsort
//
// for the precisions of the YAML suite. They replace the bad-argument part of
// clients/testings/testing_cscsort.cpp, which was driven by the YAML integration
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
    // The arguments of rocsparse_cscsort_buffer_size, in API order.
    struct cscsort_buffer_size_args
    {
        rocsparse_handle     handle;
        rocsparse_int        m;
        rocsparse_int        n;
        rocsparse_int        nnz;
        const rocsparse_int* csc_col_ptr;
        const rocsparse_int* csc_row_ind;
        size_t*              buffer_size;

        rocsparse_status call() const
        {
            return rocsparse_cscsort_buffer_size(
                handle, m, n, nnz, csc_col_ptr, csc_row_ind, buffer_size);
        }
    };

    // The arguments of rocsparse_cscsort, in API order.
    struct cscsort_args
    {
        rocsparse_handle     handle;
        rocsparse_int        m;
        rocsparse_int        n;
        rocsparse_int        nnz;
        rocsparse_mat_descr  descr;
        const rocsparse_int* csc_col_ptr;
        rocsparse_int*       csc_row_ind;
        rocsparse_int*       perm;
        void*                temp_buffer;

        rocsparse_status call() const
        {
            return rocsparse_cscsort(
                handle, m, n, nnz, descr, csc_col_ptr, csc_row_ind, perm, temp_buffer);
        }
    };

    template <typename T>
    class CscsortBadArg : public ::testing::Test
    {
    protected:
        static constexpr rocsparse_int safe_size = 100;

        // A failed creation throws, and gtest reports it as a failure of this test.
        rocsparse_local_handle    local_handle;
        rocsparse_local_mat_descr local_descr;

        // Arguments that pass validation, one set per phase.
        cscsort_buffer_size_args valid_cscsort_buffer_size{};
        cscsort_args             valid_cscsort{};

        void SetUp() override
        {
            valid_cscsort_buffer_size.handle      = local_handle;
            valid_cscsort_buffer_size.m           = safe_size;
            valid_cscsort_buffer_size.n           = safe_size;
            valid_cscsort_buffer_size.nnz         = safe_size;
            valid_cscsort_buffer_size.csc_col_ptr = fake_pointer<const rocsparse_int*>();
            valid_cscsort_buffer_size.csc_row_ind = fake_pointer<const rocsparse_int*>();
            valid_cscsort_buffer_size.buffer_size = fake_pointer<size_t*>();

            valid_cscsort.handle      = local_handle;
            valid_cscsort.m           = safe_size;
            valid_cscsort.n           = safe_size;
            valid_cscsort.nnz         = safe_size;
            valid_cscsort.descr       = local_descr;
            valid_cscsort.csc_col_ptr = fake_pointer<const rocsparse_int*>();
            valid_cscsort.csc_row_ind = fake_pointer<rocsparse_int*>();
            valid_cscsort.perm        = fake_pointer<rocsparse_int*>();
            valid_cscsort.temp_buffer = fake_pointer();
        }

        // Every argument of rocsparse_cscsort_buffer_size, in API order.
        static std::vector<bad_arg_case<cscsort_buffer_size_args>> cscsort_buffer_size_cases()
        {
            using args = cscsort_buffer_size_args;
            return {
                // clang-format off
                {"handle", 0, [](args& a) { a.handle = nullptr; }, rocsparse_status_invalid_handle},
                {"m", 1, [](args& a) { a.m = -1; }, rocsparse_status_invalid_size},
                {"n", 2, [](args& a) { a.n = -1; }, rocsparse_status_invalid_size},
                {"nnz", 3, [](args& a) { a.nnz = -1; }, rocsparse_status_invalid_size},
                {"csc_col_ptr", 4, [](args& a) { a.csc_col_ptr = nullptr; }, rocsparse_status_invalid_pointer},
                {"csc_row_ind", 5, [](args& a) { a.csc_row_ind = nullptr; }, rocsparse_status_invalid_pointer},
                {"buffer_size", 6, [](args& a) { a.buffer_size = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }

        // Every argument of rocsparse_cscsort, in API order, except perm: optional: a null permutation is allowed, the matrix is then sorted without returning it.
        static std::vector<bad_arg_case<cscsort_args>> cscsort_cases()
        {
            using args = cscsort_args;
            return {
                // clang-format off
                {"handle", 0, [](args& a) { a.handle = nullptr; }, rocsparse_status_invalid_handle},
                {"m", 1, [](args& a) { a.m = -1; }, rocsparse_status_invalid_size},
                {"n", 2, [](args& a) { a.n = -1; }, rocsparse_status_invalid_size},
                {"nnz", 3, [](args& a) { a.nnz = -1; }, rocsparse_status_invalid_size},
                {"descr", 4, [](args& a) { a.descr = nullptr; }, rocsparse_status_invalid_pointer},
                {"csc_col_ptr", 5, [](args& a) { a.csc_col_ptr = nullptr; }, rocsparse_status_invalid_pointer},
                {"csc_row_ind", 6, [](args& a) { a.csc_row_ind = nullptr; }, rocsparse_status_invalid_pointer},
                {"temp_buffer", 8, [](args& a) { a.temp_buffer = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }
    };

    TYPED_TEST_SUITE_P(CscsortBadArg);

    // ----- invalid arguments --------------------------------------------------
    TYPED_TEST_P(CscsortBadArg, cscsort_buffer_size_invalid_argument)
    {
        for(const auto& c : TestFixture::cscsort_buffer_size_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            cscsort_buffer_size_args args = this->valid_cscsort_buffer_size;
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

    TYPED_TEST_P(CscsortBadArg, cscsort_invalid_argument)
    {
        for(const auto& c : TestFixture::cscsort_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            cscsort_args args = this->valid_cscsort;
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

    REGISTER_TYPED_TEST_SUITE_P(CscsortBadArg,
                                cscsort_buffer_size_invalid_argument,
                                cscsort_invalid_argument);

    // The pre_checkin prefix is kept from when these tests lived in rocsparse-test,
    // so existing --gtest_filter=*pre_checkin* patterns still select them.
    INSTANTIATE_TYPED_TEST_SUITE_P(pre_checkin,
                                   CscsortBadArg,
                                   bad_arg_ut::no_precisions,
                                   bad_arg_ut::no_precision_name);
}
