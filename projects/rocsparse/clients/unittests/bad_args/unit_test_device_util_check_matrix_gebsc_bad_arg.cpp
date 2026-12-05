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
// Bad-argument unit tests of the check of a GEBSC matrix:
//
//   rocsparse_Xcheck_matrix_gebsc_buffer_size, rocsparse_Xcheck_matrix_gebsc
//
// for the precisions of the YAML suite. They replace the bad-argument part of
// clients/testings/testing_check_matrix_gebsc.cpp, which was driven by the YAML integration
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
    rocsparse_status check_matrix_gebsc_buffer_size_api(rocsparse_handle       handle,
                                                        rocsparse_direction    dir,
                                                        rocsparse_int          mb,
                                                        rocsparse_int          nb,
                                                        rocsparse_int          nnzb,
                                                        rocsparse_int          row_block_dim,
                                                        rocsparse_int          col_block_dim,
                                                        const T*               bsc_val,
                                                        const rocsparse_int*   bsc_col_ptr,
                                                        const rocsparse_int*   bsc_row_ind,
                                                        rocsparse_index_base   idx_base,
                                                        rocsparse_matrix_type  matrix_type,
                                                        rocsparse_fill_mode    uplo,
                                                        rocsparse_storage_mode storage,
                                                        size_t*                buffer_size);

    template <typename T>
    rocsparse_status check_matrix_gebsc_api(rocsparse_handle       handle,
                                            rocsparse_direction    dir,
                                            rocsparse_int          mb,
                                            rocsparse_int          nb,
                                            rocsparse_int          nnzb,
                                            rocsparse_int          row_block_dim,
                                            rocsparse_int          col_block_dim,
                                            const T*               bsc_val,
                                            const rocsparse_int*   bsc_col_ptr,
                                            const rocsparse_int*   bsc_row_ind,
                                            rocsparse_index_base   idx_base,
                                            rocsparse_matrix_type  matrix_type,
                                            rocsparse_fill_mode    uplo,
                                            rocsparse_storage_mode storage,
                                            rocsparse_data_status* data_status,
                                            void*                  temp_buffer);

#define UT_CHECK_MATRIX_GEBSC_API(T, PFX)                                                   \
    template <>                                                                             \
    inline rocsparse_status check_matrix_gebsc_buffer_size_api<T>(                          \
        rocsparse_handle       handle,                                                      \
        rocsparse_direction    dir,                                                         \
        rocsparse_int          mb,                                                          \
        rocsparse_int          nb,                                                          \
        rocsparse_int          nnzb,                                                        \
        rocsparse_int          row_block_dim,                                               \
        rocsparse_int          col_block_dim,                                               \
        const T*               bsc_val,                                                     \
        const rocsparse_int*   bsc_col_ptr,                                                 \
        const rocsparse_int*   bsc_row_ind,                                                 \
        rocsparse_index_base   idx_base,                                                    \
        rocsparse_matrix_type  matrix_type,                                                 \
        rocsparse_fill_mode    uplo,                                                        \
        rocsparse_storage_mode storage,                                                     \
        size_t*                buffer_size)                                                 \
    {                                                                                       \
        return rocsparse_##PFX##check_matrix_gebsc_buffer_size(handle,                      \
                                                               dir,                         \
                                                               mb,                          \
                                                               nb,                          \
                                                               nnzb,                        \
                                                               row_block_dim,               \
                                                               col_block_dim,               \
                                                               bsc_val,                     \
                                                               bsc_col_ptr,                 \
                                                               bsc_row_ind,                 \
                                                               idx_base,                    \
                                                               matrix_type,                 \
                                                               uplo,                        \
                                                               storage,                     \
                                                               buffer_size);                \
    }                                                                                       \
    template <>                                                                             \
    inline rocsparse_status check_matrix_gebsc_api<T>(rocsparse_handle       handle,        \
                                                      rocsparse_direction    dir,           \
                                                      rocsparse_int          mb,            \
                                                      rocsparse_int          nb,            \
                                                      rocsparse_int          nnzb,          \
                                                      rocsparse_int          row_block_dim, \
                                                      rocsparse_int          col_block_dim, \
                                                      const T*               bsc_val,       \
                                                      const rocsparse_int*   bsc_col_ptr,   \
                                                      const rocsparse_int*   bsc_row_ind,   \
                                                      rocsparse_index_base   idx_base,      \
                                                      rocsparse_matrix_type  matrix_type,   \
                                                      rocsparse_fill_mode    uplo,          \
                                                      rocsparse_storage_mode storage,       \
                                                      rocsparse_data_status* data_status,   \
                                                      void*                  temp_buffer)   \
    {                                                                                       \
        return rocsparse_##PFX##check_matrix_gebsc(handle,                                  \
                                                   dir,                                     \
                                                   mb,                                      \
                                                   nb,                                      \
                                                   nnzb,                                    \
                                                   row_block_dim,                           \
                                                   col_block_dim,                           \
                                                   bsc_val,                                 \
                                                   bsc_col_ptr,                             \
                                                   bsc_row_ind,                             \
                                                   idx_base,                                \
                                                   matrix_type,                             \
                                                   uplo,                                    \
                                                   storage,                                 \
                                                   data_status,                             \
                                                   temp_buffer);                            \
    }
    UT_CHECK_MATRIX_GEBSC_API(float, s)
    UT_CHECK_MATRIX_GEBSC_API(double, d)
    UT_CHECK_MATRIX_GEBSC_API(rocsparse_float_complex, c)
    UT_CHECK_MATRIX_GEBSC_API(rocsparse_double_complex, z)
#undef UT_CHECK_MATRIX_GEBSC_API

    // The arguments of rocsparse_Xcheck_matrix_gebsc_buffer_size, in API order.
    template <typename T>
    struct check_matrix_gebsc_buffer_size_args
    {
        rocsparse_handle       handle;
        rocsparse_direction    dir;
        rocsparse_int          mb;
        rocsparse_int          nb;
        rocsparse_int          nnzb;
        rocsparse_int          row_block_dim;
        rocsparse_int          col_block_dim;
        const T*               bsc_val;
        const rocsparse_int*   bsc_col_ptr;
        const rocsparse_int*   bsc_row_ind;
        rocsparse_index_base   idx_base;
        rocsparse_matrix_type  matrix_type;
        rocsparse_fill_mode    uplo;
        rocsparse_storage_mode storage;
        size_t*                buffer_size;

        rocsparse_status call() const
        {
            return check_matrix_gebsc_buffer_size_api<T>(handle,
                                                         dir,
                                                         mb,
                                                         nb,
                                                         nnzb,
                                                         row_block_dim,
                                                         col_block_dim,
                                                         bsc_val,
                                                         bsc_col_ptr,
                                                         bsc_row_ind,
                                                         idx_base,
                                                         matrix_type,
                                                         uplo,
                                                         storage,
                                                         buffer_size);
        }
    };

    // The arguments of rocsparse_Xcheck_matrix_gebsc, in API order.
    template <typename T>
    struct check_matrix_gebsc_args
    {
        rocsparse_handle       handle;
        rocsparse_direction    dir;
        rocsparse_int          mb;
        rocsparse_int          nb;
        rocsparse_int          nnzb;
        rocsparse_int          row_block_dim;
        rocsparse_int          col_block_dim;
        const T*               bsc_val;
        const rocsparse_int*   bsc_col_ptr;
        const rocsparse_int*   bsc_row_ind;
        rocsparse_index_base   idx_base;
        rocsparse_matrix_type  matrix_type;
        rocsparse_fill_mode    uplo;
        rocsparse_storage_mode storage;
        rocsparse_data_status* data_status;
        void*                  temp_buffer;

        rocsparse_status call() const
        {
            return check_matrix_gebsc_api<T>(handle,
                                             dir,
                                             mb,
                                             nb,
                                             nnzb,
                                             row_block_dim,
                                             col_block_dim,
                                             bsc_val,
                                             bsc_col_ptr,
                                             bsc_row_ind,
                                             idx_base,
                                             matrix_type,
                                             uplo,
                                             storage,
                                             data_status,
                                             temp_buffer);
        }
    };

    template <typename T>
    class CheckMatrixGebscBadArg : public ::testing::Test
    {
    protected:
        static constexpr rocsparse_int safe_size = 100;

        // A failed creation throws, and gtest reports it as a failure of this test.
        rocsparse_local_handle local_handle;

        // Arguments that pass validation, one set per phase.
        check_matrix_gebsc_buffer_size_args<T> valid_check_matrix_gebsc_buffer_size{};
        check_matrix_gebsc_args<T>             valid_check_matrix_gebsc{};

        void SetUp() override
        {
            valid_check_matrix_gebsc_buffer_size.handle        = local_handle;
            valid_check_matrix_gebsc_buffer_size.dir           = rocsparse_direction_row;
            valid_check_matrix_gebsc_buffer_size.mb            = safe_size;
            valid_check_matrix_gebsc_buffer_size.nb            = safe_size;
            valid_check_matrix_gebsc_buffer_size.nnzb          = safe_size;
            valid_check_matrix_gebsc_buffer_size.row_block_dim = safe_size;
            valid_check_matrix_gebsc_buffer_size.col_block_dim = safe_size;
            valid_check_matrix_gebsc_buffer_size.bsc_val       = fake_pointer<const T*>();
            valid_check_matrix_gebsc_buffer_size.bsc_col_ptr = fake_pointer<const rocsparse_int*>();
            valid_check_matrix_gebsc_buffer_size.bsc_row_ind = fake_pointer<const rocsparse_int*>();
            valid_check_matrix_gebsc_buffer_size.idx_base    = rocsparse_index_base_zero;
            valid_check_matrix_gebsc_buffer_size.matrix_type = rocsparse_matrix_type_general;
            valid_check_matrix_gebsc_buffer_size.uplo        = rocsparse_fill_mode_lower;
            valid_check_matrix_gebsc_buffer_size.storage     = rocsparse_storage_mode_sorted;
            valid_check_matrix_gebsc_buffer_size.buffer_size = fake_pointer<size_t*>();

            valid_check_matrix_gebsc.handle        = local_handle;
            valid_check_matrix_gebsc.dir           = rocsparse_direction_row;
            valid_check_matrix_gebsc.mb            = safe_size;
            valid_check_matrix_gebsc.nb            = safe_size;
            valid_check_matrix_gebsc.nnzb          = safe_size;
            valid_check_matrix_gebsc.row_block_dim = safe_size;
            valid_check_matrix_gebsc.col_block_dim = safe_size;
            valid_check_matrix_gebsc.bsc_val       = fake_pointer<const T*>();
            valid_check_matrix_gebsc.bsc_col_ptr   = fake_pointer<const rocsparse_int*>();
            valid_check_matrix_gebsc.bsc_row_ind   = fake_pointer<const rocsparse_int*>();
            valid_check_matrix_gebsc.idx_base      = rocsparse_index_base_zero;
            valid_check_matrix_gebsc.matrix_type   = rocsparse_matrix_type_general;
            valid_check_matrix_gebsc.uplo          = rocsparse_fill_mode_lower;
            valid_check_matrix_gebsc.storage       = rocsparse_storage_mode_sorted;
            valid_check_matrix_gebsc.data_status   = fake_pointer<rocsparse_data_status*>();
            valid_check_matrix_gebsc.temp_buffer   = fake_pointer();
        }

        // Every argument of rocsparse_Xcheck_matrix_gebsc_buffer_size, in API order.
        static std::vector<bad_arg_case<check_matrix_gebsc_buffer_size_args<T>>>
            check_matrix_gebsc_buffer_size_cases()
        {
            using args = check_matrix_gebsc_buffer_size_args<T>;
            return {
                // clang-format off
                {"handle", 0, [](args& a) { a.handle = nullptr; }, rocsparse_status_invalid_handle},
                {"dir", 1, [](args& a) { a.dir = static_cast<rocsparse_direction>(-1); }, rocsparse_status_invalid_value},
                {"mb", 2, [](args& a) { a.mb = -1; }, rocsparse_status_invalid_size},
                {"nb", 3, [](args& a) { a.nb = -1; }, rocsparse_status_invalid_size},
                {"nnzb", 4, [](args& a) { a.nnzb = -1; }, rocsparse_status_invalid_size},
                {"row_block_dim", 5, [](args& a) { a.row_block_dim = -1; }, rocsparse_status_invalid_size},
                {"col_block_dim", 6, [](args& a) { a.col_block_dim = -1; }, rocsparse_status_invalid_size},
                {"bsc_val", 7, [](args& a) { a.bsc_val = nullptr; }, rocsparse_status_invalid_pointer},
                {"bsc_col_ptr", 8, [](args& a) { a.bsc_col_ptr = nullptr; }, rocsparse_status_invalid_pointer},
                {"bsc_row_ind", 9, [](args& a) { a.bsc_row_ind = nullptr; }, rocsparse_status_invalid_pointer},
                {"idx_base", 10, [](args& a) { a.idx_base = static_cast<rocsparse_index_base>(-1); }, rocsparse_status_invalid_value},
                {"matrix_type", 11, [](args& a) { a.matrix_type = static_cast<rocsparse_matrix_type>(-1); }, rocsparse_status_invalid_value},
                {"uplo", 12, [](args& a) { a.uplo = static_cast<rocsparse_fill_mode>(-1); }, rocsparse_status_invalid_value},
                {"storage", 13, [](args& a) { a.storage = static_cast<rocsparse_storage_mode>(-1); }, rocsparse_status_invalid_value},
                {"buffer_size", 14, [](args& a) { a.buffer_size = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }

        // Every argument of rocsparse_Xcheck_matrix_gebsc, in API order.
        static std::vector<bad_arg_case<check_matrix_gebsc_args<T>>> check_matrix_gebsc_cases()
        {
            using args = check_matrix_gebsc_args<T>;
            return {
                // clang-format off
                {"handle", 0, [](args& a) { a.handle = nullptr; }, rocsparse_status_invalid_handle},
                {"dir", 1, [](args& a) { a.dir = static_cast<rocsparse_direction>(-1); }, rocsparse_status_invalid_value},
                {"mb", 2, [](args& a) { a.mb = -1; }, rocsparse_status_invalid_size},
                {"nb", 3, [](args& a) { a.nb = -1; }, rocsparse_status_invalid_size},
                {"nnzb", 4, [](args& a) { a.nnzb = -1; }, rocsparse_status_invalid_size},
                {"row_block_dim", 5, [](args& a) { a.row_block_dim = -1; }, rocsparse_status_invalid_size},
                {"col_block_dim", 6, [](args& a) { a.col_block_dim = -1; }, rocsparse_status_invalid_size},
                {"bsc_val", 7, [](args& a) { a.bsc_val = nullptr; }, rocsparse_status_invalid_pointer},
                {"bsc_col_ptr", 8, [](args& a) { a.bsc_col_ptr = nullptr; }, rocsparse_status_invalid_pointer},
                {"bsc_row_ind", 9, [](args& a) { a.bsc_row_ind = nullptr; }, rocsparse_status_invalid_pointer},
                {"idx_base", 10, [](args& a) { a.idx_base = static_cast<rocsparse_index_base>(-1); }, rocsparse_status_invalid_value},
                {"matrix_type", 11, [](args& a) { a.matrix_type = static_cast<rocsparse_matrix_type>(-1); }, rocsparse_status_invalid_value},
                {"uplo", 12, [](args& a) { a.uplo = static_cast<rocsparse_fill_mode>(-1); }, rocsparse_status_invalid_value},
                {"storage", 13, [](args& a) { a.storage = static_cast<rocsparse_storage_mode>(-1); }, rocsparse_status_invalid_value},
                {"data_status", 14, [](args& a) { a.data_status = nullptr; }, rocsparse_status_invalid_pointer},
                {"temp_buffer", 15, [](args& a) { a.temp_buffer = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }
    };

    TYPED_TEST_SUITE_P(CheckMatrixGebscBadArg);

    // ----- invalid arguments --------------------------------------------------
    TYPED_TEST_P(CheckMatrixGebscBadArg, check_matrix_gebsc_buffer_size_invalid_argument)
    {
        for(const auto& c : TestFixture::check_matrix_gebsc_buffer_size_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            check_matrix_gebsc_buffer_size_args<TypeParam> args
                = this->valid_check_matrix_gebsc_buffer_size;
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

    TYPED_TEST_P(CheckMatrixGebscBadArg, check_matrix_gebsc_invalid_argument)
    {
        for(const auto& c : TestFixture::check_matrix_gebsc_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            check_matrix_gebsc_args<TypeParam> args = this->valid_check_matrix_gebsc;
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

    REGISTER_TYPED_TEST_SUITE_P(CheckMatrixGebscBadArg,
                                check_matrix_gebsc_buffer_size_invalid_argument,
                                check_matrix_gebsc_invalid_argument);

    // The pre_checkin prefix is kept from when these tests lived in rocsparse-test,
    // so existing --gtest_filter=*pre_checkin* patterns still select them.
    INSTANTIATE_TYPED_TEST_SUITE_P(pre_checkin,
                                   CheckMatrixGebscBadArg,
                                   bad_arg_ut::all_precisions,
                                   bad_arg_ut::precision_name);
}
