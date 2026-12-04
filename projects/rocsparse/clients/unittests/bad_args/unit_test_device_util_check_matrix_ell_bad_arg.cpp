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
// Bad-argument unit tests of the check of a ELL matrix:
//
//   rocsparse_Xcheck_matrix_ell_buffer_size, rocsparse_Xcheck_matrix_ell
//
// for the precisions of the YAML suite. They replace the bad-argument part of
// clients/testings/testing_check_matrix_ell.cpp, which was driven by the YAML integration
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
    rocsparse_status check_matrix_ell_buffer_size_api(rocsparse_handle       handle,
                                                      rocsparse_int          m,
                                                      rocsparse_int          n,
                                                      rocsparse_int          ell_width,
                                                      const T*               ell_val,
                                                      const rocsparse_int*   ell_col_ind,
                                                      rocsparse_index_base   idx_base,
                                                      rocsparse_matrix_type  matrix_type,
                                                      rocsparse_fill_mode    uplo,
                                                      rocsparse_storage_mode storage,
                                                      size_t*                buffer_size);

    template <typename T>
    rocsparse_status check_matrix_ell_api(rocsparse_handle       handle,
                                          rocsparse_int          m,
                                          rocsparse_int          n,
                                          rocsparse_int          ell_width,
                                          const T*               ell_val,
                                          const rocsparse_int*   ell_col_ind,
                                          rocsparse_index_base   idx_base,
                                          rocsparse_matrix_type  matrix_type,
                                          rocsparse_fill_mode    uplo,
                                          rocsparse_storage_mode storage,
                                          rocsparse_data_status* data_status,
                                          void*                  temp_buffer);

#define UT_CHECK_MATRIX_ELL_API(T, PFX)                                                             \
    template <>                                                                                     \
    inline rocsparse_status check_matrix_ell_buffer_size_api<T>(rocsparse_handle       handle,      \
                                                                rocsparse_int          m,           \
                                                                rocsparse_int          n,           \
                                                                rocsparse_int          ell_width,   \
                                                                const T*               ell_val,     \
                                                                const rocsparse_int*   ell_col_ind, \
                                                                rocsparse_index_base   idx_base,    \
                                                                rocsparse_matrix_type  matrix_type, \
                                                                rocsparse_fill_mode    uplo,        \
                                                                rocsparse_storage_mode storage,     \
                                                                size_t*                buffer_size) \
    {                                                                                               \
        return rocsparse_##PFX##check_matrix_ell_buffer_size(handle,                                \
                                                             m,                                     \
                                                             n,                                     \
                                                             ell_width,                             \
                                                             ell_val,                               \
                                                             ell_col_ind,                           \
                                                             idx_base,                              \
                                                             matrix_type,                           \
                                                             uplo,                                  \
                                                             storage,                               \
                                                             buffer_size);                          \
    }                                                                                               \
    template <>                                                                                     \
    inline rocsparse_status check_matrix_ell_api<T>(rocsparse_handle       handle,                  \
                                                    rocsparse_int          m,                       \
                                                    rocsparse_int          n,                       \
                                                    rocsparse_int          ell_width,               \
                                                    const T*               ell_val,                 \
                                                    const rocsparse_int*   ell_col_ind,             \
                                                    rocsparse_index_base   idx_base,                \
                                                    rocsparse_matrix_type  matrix_type,             \
                                                    rocsparse_fill_mode    uplo,                    \
                                                    rocsparse_storage_mode storage,                 \
                                                    rocsparse_data_status* data_status,             \
                                                    void*                  temp_buffer)             \
    {                                                                                               \
        return rocsparse_##PFX##check_matrix_ell(handle,                                            \
                                                 m,                                                 \
                                                 n,                                                 \
                                                 ell_width,                                         \
                                                 ell_val,                                           \
                                                 ell_col_ind,                                       \
                                                 idx_base,                                          \
                                                 matrix_type,                                       \
                                                 uplo,                                              \
                                                 storage,                                           \
                                                 data_status,                                       \
                                                 temp_buffer);                                      \
    }
    UT_CHECK_MATRIX_ELL_API(float, s)
    UT_CHECK_MATRIX_ELL_API(double, d)
    UT_CHECK_MATRIX_ELL_API(rocsparse_float_complex, c)
    UT_CHECK_MATRIX_ELL_API(rocsparse_double_complex, z)
#undef UT_CHECK_MATRIX_ELL_API

    // The arguments of rocsparse_Xcheck_matrix_ell_buffer_size, in API order.
    template <typename T>
    struct check_matrix_ell_buffer_size_args
    {
        rocsparse_handle       handle;
        rocsparse_int          m;
        rocsparse_int          n;
        rocsparse_int          ell_width;
        const T*               ell_val;
        const rocsparse_int*   ell_col_ind;
        rocsparse_index_base   idx_base;
        rocsparse_matrix_type  matrix_type;
        rocsparse_fill_mode    uplo;
        rocsparse_storage_mode storage;
        size_t*                buffer_size;

        rocsparse_status call() const
        {
            return check_matrix_ell_buffer_size_api<T>(handle,
                                                       m,
                                                       n,
                                                       ell_width,
                                                       ell_val,
                                                       ell_col_ind,
                                                       idx_base,
                                                       matrix_type,
                                                       uplo,
                                                       storage,
                                                       buffer_size);
        }
    };

    // The arguments of rocsparse_Xcheck_matrix_ell, in API order.
    template <typename T>
    struct check_matrix_ell_args
    {
        rocsparse_handle       handle;
        rocsparse_int          m;
        rocsparse_int          n;
        rocsparse_int          ell_width;
        const T*               ell_val;
        const rocsparse_int*   ell_col_ind;
        rocsparse_index_base   idx_base;
        rocsparse_matrix_type  matrix_type;
        rocsparse_fill_mode    uplo;
        rocsparse_storage_mode storage;
        rocsparse_data_status* data_status;
        void*                  temp_buffer;

        rocsparse_status call() const
        {
            return check_matrix_ell_api<T>(handle,
                                           m,
                                           n,
                                           ell_width,
                                           ell_val,
                                           ell_col_ind,
                                           idx_base,
                                           matrix_type,
                                           uplo,
                                           storage,
                                           data_status,
                                           temp_buffer);
        }
    };

    template <typename T>
    class CheckMatrixEllBadArg : public ::testing::Test
    {
    protected:
        static constexpr rocsparse_int safe_size = 100;

        // A failed creation throws, and gtest reports it as a failure of this test.
        rocsparse_local_handle local_handle;

        // Arguments that pass validation, one set per phase.
        check_matrix_ell_buffer_size_args<T> valid_check_matrix_ell_buffer_size{};
        check_matrix_ell_args<T>             valid_check_matrix_ell{};

        void SetUp() override
        {
            valid_check_matrix_ell_buffer_size.handle      = local_handle;
            valid_check_matrix_ell_buffer_size.m           = safe_size;
            valid_check_matrix_ell_buffer_size.n           = safe_size;
            valid_check_matrix_ell_buffer_size.ell_width   = safe_size;
            valid_check_matrix_ell_buffer_size.ell_val     = fake_pointer<const T*>();
            valid_check_matrix_ell_buffer_size.ell_col_ind = fake_pointer<const rocsparse_int*>();
            valid_check_matrix_ell_buffer_size.idx_base    = rocsparse_index_base_zero;
            valid_check_matrix_ell_buffer_size.matrix_type = rocsparse_matrix_type_general;
            valid_check_matrix_ell_buffer_size.uplo        = rocsparse_fill_mode_lower;
            valid_check_matrix_ell_buffer_size.storage     = rocsparse_storage_mode_sorted;
            valid_check_matrix_ell_buffer_size.buffer_size = fake_pointer<size_t*>();

            valid_check_matrix_ell.handle      = local_handle;
            valid_check_matrix_ell.m           = safe_size;
            valid_check_matrix_ell.n           = safe_size;
            valid_check_matrix_ell.ell_width   = safe_size;
            valid_check_matrix_ell.ell_val     = fake_pointer<const T*>();
            valid_check_matrix_ell.ell_col_ind = fake_pointer<const rocsparse_int*>();
            valid_check_matrix_ell.idx_base    = rocsparse_index_base_zero;
            valid_check_matrix_ell.matrix_type = rocsparse_matrix_type_general;
            valid_check_matrix_ell.uplo        = rocsparse_fill_mode_lower;
            valid_check_matrix_ell.storage     = rocsparse_storage_mode_sorted;
            valid_check_matrix_ell.data_status = fake_pointer<rocsparse_data_status*>();
            valid_check_matrix_ell.temp_buffer = fake_pointer();
        }

        // Every argument of rocsparse_Xcheck_matrix_ell_buffer_size, in API order.
        static std::vector<bad_arg_case<check_matrix_ell_buffer_size_args<T>>>
            check_matrix_ell_buffer_size_cases()
        {
            using args = check_matrix_ell_buffer_size_args<T>;
            return {
                // clang-format off
                {"handle", 0, [](args& a) { a.handle = nullptr; }, rocsparse_status_invalid_handle},
                {"m", 1, [](args& a) { a.m = -1; }, rocsparse_status_invalid_size},
                {"n", 2, [](args& a) { a.n = -1; }, rocsparse_status_invalid_size},
                {"ell_width", 3, [](args& a) { a.ell_width = -1; }, rocsparse_status_invalid_size},
                {"ell_val", 4, [](args& a) { a.ell_val = nullptr; }, rocsparse_status_invalid_pointer},
                {"ell_col_ind", 5, [](args& a) { a.ell_col_ind = nullptr; }, rocsparse_status_invalid_pointer},
                {"idx_base", 6, [](args& a) { a.idx_base = static_cast<rocsparse_index_base>(-1); }, rocsparse_status_invalid_value},
                {"matrix_type", 7, [](args& a) { a.matrix_type = static_cast<rocsparse_matrix_type>(-1); }, rocsparse_status_invalid_value},
                {"uplo", 8, [](args& a) { a.uplo = static_cast<rocsparse_fill_mode>(-1); }, rocsparse_status_invalid_value},
                {"storage", 9, [](args& a) { a.storage = static_cast<rocsparse_storage_mode>(-1); }, rocsparse_status_invalid_value},
                {"buffer_size", 10, [](args& a) { a.buffer_size = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }

        // Every argument of rocsparse_Xcheck_matrix_ell, in API order.
        static std::vector<bad_arg_case<check_matrix_ell_args<T>>> check_matrix_ell_cases()
        {
            using args = check_matrix_ell_args<T>;
            return {
                // clang-format off
                {"handle", 0, [](args& a) { a.handle = nullptr; }, rocsparse_status_invalid_handle},
                {"m", 1, [](args& a) { a.m = -1; }, rocsparse_status_invalid_size},
                {"n", 2, [](args& a) { a.n = -1; }, rocsparse_status_invalid_size},
                {"ell_width", 3, [](args& a) { a.ell_width = -1; }, rocsparse_status_invalid_size},
                {"ell_val", 4, [](args& a) { a.ell_val = nullptr; }, rocsparse_status_invalid_pointer},
                {"ell_col_ind", 5, [](args& a) { a.ell_col_ind = nullptr; }, rocsparse_status_invalid_pointer},
                {"idx_base", 6, [](args& a) { a.idx_base = static_cast<rocsparse_index_base>(-1); }, rocsparse_status_invalid_value},
                {"matrix_type", 7, [](args& a) { a.matrix_type = static_cast<rocsparse_matrix_type>(-1); }, rocsparse_status_invalid_value},
                {"uplo", 8, [](args& a) { a.uplo = static_cast<rocsparse_fill_mode>(-1); }, rocsparse_status_invalid_value},
                {"storage", 9, [](args& a) { a.storage = static_cast<rocsparse_storage_mode>(-1); }, rocsparse_status_invalid_value},
                {"data_status", 10, [](args& a) { a.data_status = nullptr; }, rocsparse_status_invalid_pointer},
                {"temp_buffer", 11, [](args& a) { a.temp_buffer = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }
    };

    TYPED_TEST_SUITE_P(CheckMatrixEllBadArg);

    // ----- invalid arguments --------------------------------------------------
    TYPED_TEST_P(CheckMatrixEllBadArg, check_matrix_ell_buffer_size_invalid_argument)
    {
        for(const auto& c : TestFixture::check_matrix_ell_buffer_size_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            check_matrix_ell_buffer_size_args<TypeParam> args
                = this->valid_check_matrix_ell_buffer_size;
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

    TYPED_TEST_P(CheckMatrixEllBadArg, check_matrix_ell_invalid_argument)
    {
        for(const auto& c : TestFixture::check_matrix_ell_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            check_matrix_ell_args<TypeParam> args = this->valid_check_matrix_ell;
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

    REGISTER_TYPED_TEST_SUITE_P(CheckMatrixEllBadArg,
                                check_matrix_ell_buffer_size_invalid_argument,
                                check_matrix_ell_invalid_argument);

    // The pre_checkin prefix is kept from when these tests lived in rocsparse-test,
    // so existing --gtest_filter=*pre_checkin* patterns still select them.
    INSTANTIATE_TYPED_TEST_SUITE_P(pre_checkin,
                                   CheckMatrixEllBadArg,
                                   bad_arg_ut::all_precisions,
                                   bad_arg_ut::precision_name);
}
