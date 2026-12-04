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
// Bad-argument unit tests of the conversion of a general BSR matrix to a general BSC matrix:
//
//   rocsparse_Xgebsr2gebsc_buffer_size, rocsparse_Xgebsr2gebsc
//
// for the precisions of the YAML suite. They replace the bad-argument part of
// clients/testings/testing_gebsr2gebsc.cpp, which was driven by the YAML integration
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
    rocsparse_status gebsr2gebsc_buffer_size_api(rocsparse_handle     handle,
                                                 rocsparse_int        mb,
                                                 rocsparse_int        nb,
                                                 rocsparse_int        nnzb,
                                                 const T*             bsr_val,
                                                 const rocsparse_int* bsr_row_ptr,
                                                 const rocsparse_int* bsr_col_ind,
                                                 rocsparse_int        row_block_dim,
                                                 rocsparse_int        col_block_dim,
                                                 size_t*              p_buffer_size);

    template <typename T>
    rocsparse_status gebsr2gebsc_api(rocsparse_handle     handle,
                                     rocsparse_int        mb,
                                     rocsparse_int        nb,
                                     rocsparse_int        nnzb,
                                     const T*             bsr_val,
                                     const rocsparse_int* bsr_row_ptr,
                                     const rocsparse_int* bsr_col_ind,
                                     rocsparse_int        row_block_dim,
                                     rocsparse_int        col_block_dim,
                                     T*                   bsc_val,
                                     rocsparse_int*       bsc_row_ind,
                                     rocsparse_int*       bsc_col_ptr,
                                     rocsparse_action     copy_values,
                                     rocsparse_index_base idx_base,
                                     void*                temp_buffer);

#define UT_GEBSR2GEBSC_API(T, PFX)                                                             \
    template <>                                                                                \
    inline rocsparse_status gebsr2gebsc_buffer_size_api<T>(rocsparse_handle     handle,        \
                                                           rocsparse_int        mb,            \
                                                           rocsparse_int        nb,            \
                                                           rocsparse_int        nnzb,          \
                                                           const T*             bsr_val,       \
                                                           const rocsparse_int* bsr_row_ptr,   \
                                                           const rocsparse_int* bsr_col_ind,   \
                                                           rocsparse_int        row_block_dim, \
                                                           rocsparse_int        col_block_dim, \
                                                           size_t*              p_buffer_size) \
    {                                                                                          \
        return rocsparse_##PFX##gebsr2gebsc_buffer_size(handle,                                \
                                                        mb,                                    \
                                                        nb,                                    \
                                                        nnzb,                                  \
                                                        bsr_val,                               \
                                                        bsr_row_ptr,                           \
                                                        bsr_col_ind,                           \
                                                        row_block_dim,                         \
                                                        col_block_dim,                         \
                                                        p_buffer_size);                        \
    }                                                                                          \
    template <>                                                                                \
    inline rocsparse_status gebsr2gebsc_api<T>(rocsparse_handle     handle,                    \
                                               rocsparse_int        mb,                        \
                                               rocsparse_int        nb,                        \
                                               rocsparse_int        nnzb,                      \
                                               const T*             bsr_val,                   \
                                               const rocsparse_int* bsr_row_ptr,               \
                                               const rocsparse_int* bsr_col_ind,               \
                                               rocsparse_int        row_block_dim,             \
                                               rocsparse_int        col_block_dim,             \
                                               T*                   bsc_val,                   \
                                               rocsparse_int*       bsc_row_ind,               \
                                               rocsparse_int*       bsc_col_ptr,               \
                                               rocsparse_action     copy_values,               \
                                               rocsparse_index_base idx_base,                  \
                                               void*                temp_buffer)               \
    {                                                                                          \
        return rocsparse_##PFX##gebsr2gebsc(handle,                                            \
                                            mb,                                                \
                                            nb,                                                \
                                            nnzb,                                              \
                                            bsr_val,                                           \
                                            bsr_row_ptr,                                       \
                                            bsr_col_ind,                                       \
                                            row_block_dim,                                     \
                                            col_block_dim,                                     \
                                            bsc_val,                                           \
                                            bsc_row_ind,                                       \
                                            bsc_col_ptr,                                       \
                                            copy_values,                                       \
                                            idx_base,                                          \
                                            temp_buffer);                                      \
    }
    UT_GEBSR2GEBSC_API(float, s)
    UT_GEBSR2GEBSC_API(double, d)
    UT_GEBSR2GEBSC_API(rocsparse_float_complex, c)
    UT_GEBSR2GEBSC_API(rocsparse_double_complex, z)
#undef UT_GEBSR2GEBSC_API

    // The arguments of rocsparse_Xgebsr2gebsc_buffer_size, in API order.
    template <typename T>
    struct gebsr2gebsc_buffer_size_args
    {
        rocsparse_handle     handle;
        rocsparse_int        mb;
        rocsparse_int        nb;
        rocsparse_int        nnzb;
        const T*             bsr_val;
        const rocsparse_int* bsr_row_ptr;
        const rocsparse_int* bsr_col_ind;
        rocsparse_int        row_block_dim;
        rocsparse_int        col_block_dim;
        size_t*              p_buffer_size;

        rocsparse_status call() const
        {
            return gebsr2gebsc_buffer_size_api<T>(handle,
                                                  mb,
                                                  nb,
                                                  nnzb,
                                                  bsr_val,
                                                  bsr_row_ptr,
                                                  bsr_col_ind,
                                                  row_block_dim,
                                                  col_block_dim,
                                                  p_buffer_size);
        }
    };

    // The arguments of rocsparse_Xgebsr2gebsc, in API order.
    template <typename T>
    struct gebsr2gebsc_args
    {
        rocsparse_handle     handle;
        rocsparse_int        mb;
        rocsparse_int        nb;
        rocsparse_int        nnzb;
        const T*             bsr_val;
        const rocsparse_int* bsr_row_ptr;
        const rocsparse_int* bsr_col_ind;
        rocsparse_int        row_block_dim;
        rocsparse_int        col_block_dim;
        T*                   bsc_val;
        rocsparse_int*       bsc_row_ind;
        rocsparse_int*       bsc_col_ptr;
        rocsparse_action     copy_values;
        rocsparse_index_base idx_base;
        void*                temp_buffer;

        rocsparse_status call() const
        {
            return gebsr2gebsc_api<T>(handle,
                                      mb,
                                      nb,
                                      nnzb,
                                      bsr_val,
                                      bsr_row_ptr,
                                      bsr_col_ind,
                                      row_block_dim,
                                      col_block_dim,
                                      bsc_val,
                                      bsc_row_ind,
                                      bsc_col_ptr,
                                      copy_values,
                                      idx_base,
                                      temp_buffer);
        }
    };

    template <typename T>
    class Gebsr2gebscBadArg : public ::testing::Test
    {
    protected:
        static constexpr rocsparse_int safe_size = 100;

        // A failed creation throws, and gtest reports it as a failure of this test.
        rocsparse_local_handle local_handle;

        // Arguments that pass validation, one set per phase.
        gebsr2gebsc_buffer_size_args<T> valid_gebsr2gebsc_buffer_size{};
        gebsr2gebsc_args<T>             valid_gebsr2gebsc{};

        void SetUp() override
        {
            valid_gebsr2gebsc_buffer_size.handle        = local_handle;
            valid_gebsr2gebsc_buffer_size.mb            = safe_size;
            valid_gebsr2gebsc_buffer_size.nb            = safe_size;
            valid_gebsr2gebsc_buffer_size.nnzb          = safe_size;
            valid_gebsr2gebsc_buffer_size.bsr_val       = fake_pointer<const T*>();
            valid_gebsr2gebsc_buffer_size.bsr_row_ptr   = fake_pointer<const rocsparse_int*>();
            valid_gebsr2gebsc_buffer_size.bsr_col_ind   = fake_pointer<const rocsparse_int*>();
            valid_gebsr2gebsc_buffer_size.row_block_dim = safe_size;
            valid_gebsr2gebsc_buffer_size.col_block_dim = safe_size;
            valid_gebsr2gebsc_buffer_size.p_buffer_size = fake_pointer<size_t*>();

            valid_gebsr2gebsc.handle        = local_handle;
            valid_gebsr2gebsc.mb            = safe_size;
            valid_gebsr2gebsc.nb            = safe_size;
            valid_gebsr2gebsc.nnzb          = safe_size;
            valid_gebsr2gebsc.bsr_val       = fake_pointer<const T*>();
            valid_gebsr2gebsc.bsr_row_ptr   = fake_pointer<const rocsparse_int*>();
            valid_gebsr2gebsc.bsr_col_ind   = fake_pointer<const rocsparse_int*>();
            valid_gebsr2gebsc.row_block_dim = safe_size;
            valid_gebsr2gebsc.col_block_dim = safe_size;
            valid_gebsr2gebsc.bsc_val       = fake_pointer<T*>();
            valid_gebsr2gebsc.bsc_row_ind   = fake_pointer<rocsparse_int*>();
            valid_gebsr2gebsc.bsc_col_ptr   = fake_pointer<rocsparse_int*>();
            valid_gebsr2gebsc.copy_values   = rocsparse_action_numeric;
            valid_gebsr2gebsc.idx_base      = rocsparse_index_base_zero;
            valid_gebsr2gebsc.temp_buffer   = fake_pointer();
        }

        // Every argument of rocsparse_Xgebsr2gebsc_buffer_size, in API order.
        static std::vector<bad_arg_case<gebsr2gebsc_buffer_size_args<T>>>
            gebsr2gebsc_buffer_size_cases()
        {
            using args = gebsr2gebsc_buffer_size_args<T>;
            return {
                // clang-format off
                {"handle", 0, [](args& a) { a.handle = nullptr; }, rocsparse_status_invalid_handle},
                {"mb", 1, [](args& a) { a.mb = -1; }, rocsparse_status_invalid_size},
                {"nb", 2, [](args& a) { a.nb = -1; }, rocsparse_status_invalid_size},
                {"nnzb", 3, [](args& a) { a.nnzb = -1; }, rocsparse_status_invalid_size},
                {"bsr_val", 4, [](args& a) { a.bsr_val = nullptr; }, rocsparse_status_invalid_pointer},
                {"bsr_row_ptr", 5, [](args& a) { a.bsr_row_ptr = nullptr; }, rocsparse_status_invalid_pointer},
                {"bsr_col_ind", 6, [](args& a) { a.bsr_col_ind = nullptr; }, rocsparse_status_invalid_pointer},
                {"row_block_dim", 7, [](args& a) { a.row_block_dim = -1; }, rocsparse_status_invalid_size},
                {"row_block_dim", 7, [](args& a) { a.row_block_dim = 0; }, rocsparse_status_invalid_size},
                {"col_block_dim", 8, [](args& a) { a.col_block_dim = -1; }, rocsparse_status_invalid_size},
                {"col_block_dim", 8, [](args& a) { a.col_block_dim = 0; }, rocsparse_status_invalid_size},
                {"p_buffer_size", 9, [](args& a) { a.p_buffer_size = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }

        // Every argument of rocsparse_Xgebsr2gebsc, in API order.
        static std::vector<bad_arg_case<gebsr2gebsc_args<T>>> gebsr2gebsc_cases()
        {
            using args = gebsr2gebsc_args<T>;
            return {
                // clang-format off
                {"handle", 0, [](args& a) { a.handle = nullptr; }, rocsparse_status_invalid_handle},
                {"mb", 1, [](args& a) { a.mb = -1; }, rocsparse_status_invalid_size},
                {"nb", 2, [](args& a) { a.nb = -1; }, rocsparse_status_invalid_size},
                {"nnzb", 3, [](args& a) { a.nnzb = -1; }, rocsparse_status_invalid_size},
                {"bsr_val", 4, [](args& a) { a.bsr_val = nullptr; }, rocsparse_status_invalid_pointer},
                {"bsr_row_ptr", 5, [](args& a) { a.bsr_row_ptr = nullptr; }, rocsparse_status_invalid_pointer},
                {"bsr_col_ind", 6, [](args& a) { a.bsr_col_ind = nullptr; }, rocsparse_status_invalid_pointer},
                {"row_block_dim", 7, [](args& a) { a.row_block_dim = -1; }, rocsparse_status_invalid_size},
                {"row_block_dim", 7, [](args& a) { a.row_block_dim = 0; }, rocsparse_status_invalid_size},
                {"col_block_dim", 8, [](args& a) { a.col_block_dim = -1; }, rocsparse_status_invalid_size},
                {"col_block_dim", 8, [](args& a) { a.col_block_dim = 0; }, rocsparse_status_invalid_size},
                {"bsc_val", 9, [](args& a) { a.bsc_val = nullptr; }, rocsparse_status_invalid_pointer},
                {"bsc_row_ind", 10, [](args& a) { a.bsc_row_ind = nullptr; }, rocsparse_status_invalid_pointer},
                {"bsc_col_ptr", 11, [](args& a) { a.bsc_col_ptr = nullptr; }, rocsparse_status_invalid_pointer},
                {"copy_values", 12, [](args& a) { a.copy_values = static_cast<rocsparse_action>(-1); }, rocsparse_status_invalid_value},
                {"idx_base", 13, [](args& a) { a.idx_base = static_cast<rocsparse_index_base>(-1); }, rocsparse_status_invalid_value},
                {"temp_buffer", 14, [](args& a) { a.temp_buffer = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }
    };

    TYPED_TEST_SUITE_P(Gebsr2gebscBadArg);

    // ----- invalid arguments --------------------------------------------------
    TYPED_TEST_P(Gebsr2gebscBadArg, gebsr2gebsc_buffer_size_invalid_argument)
    {
        for(const auto& c : TestFixture::gebsr2gebsc_buffer_size_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            gebsr2gebsc_buffer_size_args<TypeParam> args = this->valid_gebsr2gebsc_buffer_size;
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

    TYPED_TEST_P(Gebsr2gebscBadArg, gebsr2gebsc_invalid_argument)
    {
        for(const auto& c : TestFixture::gebsr2gebsc_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            gebsr2gebsc_args<TypeParam> args = this->valid_gebsr2gebsc;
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

    REGISTER_TYPED_TEST_SUITE_P(Gebsr2gebscBadArg,
                                gebsr2gebsc_buffer_size_invalid_argument,
                                gebsr2gebsc_invalid_argument);

    // The pre_checkin prefix is kept from when these tests lived in rocsparse-test,
    // so existing --gtest_filter=*pre_checkin* patterns still select them.
    INSTANTIATE_TYPED_TEST_SUITE_P(pre_checkin,
                                   Gebsr2gebscBadArg,
                                   bad_arg_ut::all_precisions,
                                   bad_arg_ut::precision_name);
}
