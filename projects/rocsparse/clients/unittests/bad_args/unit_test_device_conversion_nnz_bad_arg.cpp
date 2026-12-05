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
// Bad-argument unit tests of the count of the non zeros of a dense matrix:
//
//   rocsparse_Xnnz
//
// for the precisions of the YAML suite. They replace the bad-argument part of
// clients/testings/testing_nnz.cpp, which was driven by the YAML integration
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
    rocsparse_status nnz_api(rocsparse_handle    handle,
                             rocsparse_direction dir,
                             rocsparse_int       m,
                             rocsparse_int       n,
                             rocsparse_mat_descr descr,
                             const T*            A,
                             rocsparse_int       ld,
                             rocsparse_int*      nnz_per_row_columns,
                             rocsparse_int*      nnz_total_dev_host_ptr);

#define UT_NNZ_API(T, PFX)                                                                 \
    template <>                                                                            \
    inline rocsparse_status nnz_api<T>(rocsparse_handle    handle,                         \
                                       rocsparse_direction dir,                            \
                                       rocsparse_int       m,                              \
                                       rocsparse_int       n,                              \
                                       rocsparse_mat_descr descr,                          \
                                       const T*            A,                              \
                                       rocsparse_int       ld,                             \
                                       rocsparse_int*      nnz_per_row_columns,            \
                                       rocsparse_int*      nnz_total_dev_host_ptr)         \
    {                                                                                      \
        return rocsparse_##PFX##nnz(                                                       \
            handle, dir, m, n, descr, A, ld, nnz_per_row_columns, nnz_total_dev_host_ptr); \
    }
    UT_NNZ_API(float, s)
    UT_NNZ_API(double, d)
    UT_NNZ_API(rocsparse_float_complex, c)
    UT_NNZ_API(rocsparse_double_complex, z)
#undef UT_NNZ_API

    // The arguments of rocsparse_Xnnz, in API order.
    template <typename T>
    struct nnz_args
    {
        rocsparse_handle    handle;
        rocsparse_direction dir;
        rocsparse_int       m;
        rocsparse_int       n;
        rocsparse_mat_descr descr;
        const T*            A;
        rocsparse_int       ld;
        rocsparse_int*      nnz_per_row_columns;
        rocsparse_int*      nnz_total_dev_host_ptr;

        rocsparse_status call() const
        {
            return nnz_api<T>(
                handle, dir, m, n, descr, A, ld, nnz_per_row_columns, nnz_total_dev_host_ptr);
        }
    };

    template <typename T>
    class NnzBadArg : public ::testing::Test
    {
    protected:
        static constexpr rocsparse_int safe_size = 100;

        // A failed creation throws, and gtest reports it as a failure of this test.
        rocsparse_local_handle    local_handle;
        rocsparse_local_mat_descr local_descr;

        // Arguments that pass validation, one set per phase.
        nnz_args<T> valid_nnz{};

        void SetUp() override
        {
            valid_nnz.handle                 = local_handle;
            valid_nnz.dir                    = rocsparse_direction_row;
            valid_nnz.m                      = safe_size;
            valid_nnz.n                      = safe_size;
            valid_nnz.descr                  = local_descr;
            valid_nnz.A                      = fake_pointer<const T*>();
            valid_nnz.ld                     = safe_size;
            valid_nnz.nnz_per_row_columns    = fake_pointer<rocsparse_int*>();
            valid_nnz.nnz_total_dev_host_ptr = fake_pointer<rocsparse_int*>();
        }

        // Every argument of rocsparse_Xnnz, in API order.
        static std::vector<bad_arg_case<nnz_args<T>>> nnz_cases()
        {
            using args = nnz_args<T>;
            return {
                // clang-format off
                {"handle", 0, [](args& a) { a.handle = nullptr; }, rocsparse_status_invalid_handle},
                {"dir", 1, [](args& a) { a.dir = static_cast<rocsparse_direction>(-1); }, rocsparse_status_invalid_value},
                {"m", 2, [](args& a) { a.m = -1; }, rocsparse_status_invalid_size},
                {"n", 3, [](args& a) { a.n = -1; }, rocsparse_status_invalid_size},
                {"descr", 4, [](args& a) { a.descr = nullptr; }, rocsparse_status_invalid_pointer},
                {"A", 5, [](args& a) { a.A = nullptr; }, rocsparse_status_invalid_pointer},
                {"ld", 6, [](args& a) { a.ld = -1; }, rocsparse_status_invalid_size},
                {"ld", 6, [](args& a) { a.ld = a.m - 1; }, rocsparse_status_invalid_size},
                {"nnz_per_row_columns", 7, [](args& a) { a.nnz_per_row_columns = nullptr; }, rocsparse_status_invalid_pointer},
                {"nnz_total_dev_host_ptr", 8, [](args& a) { a.nnz_total_dev_host_ptr = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }
    };

    TYPED_TEST_SUITE_P(NnzBadArg);

    // ----- invalid arguments --------------------------------------------------
    TYPED_TEST_P(NnzBadArg, nnz_invalid_argument)
    {
        for(const auto& c : TestFixture::nnz_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            nnz_args<TypeParam> args = this->valid_nnz;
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
    TYPED_TEST_P(NnzBadArg, require_sorted_storage)
    {
        ASSERT_EQ(
            rocsparse_set_mat_storage_mode(this->local_descr, rocsparse_storage_mode_unsorted),
            rocsparse_status_success);
        ASSERT_EQ(this->valid_nnz.call(), rocsparse_status_requires_sorted_storage);
    }

    REGISTER_TYPED_TEST_SUITE_P(NnzBadArg, nnz_invalid_argument, require_sorted_storage);

    // The pre_checkin prefix is kept from when these tests lived in rocsparse-test,
    // so existing --gtest_filter=*pre_checkin* patterns still select them.
    INSTANTIATE_TYPED_TEST_SUITE_P(pre_checkin,
                                   NnzBadArg,
                                   bad_arg_ut::all_precisions,
                                   bad_arg_ut::precision_name);
}
