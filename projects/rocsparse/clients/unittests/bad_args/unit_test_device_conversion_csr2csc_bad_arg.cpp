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
// Bad-argument unit tests of the conversion of a CSR matrix to a CSC matrix:
//
//   rocsparse_csr2csc_buffer_size, rocsparse_Xcsr2csc
//
// for the precisions of the YAML suite. They replace the bad-argument part of
// clients/testings/testing_csr2csc.cpp, which was driven by the YAML integration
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
    rocsparse_status csr2csc_api(rocsparse_handle     handle,
                                 rocsparse_int        m,
                                 rocsparse_int        n,
                                 rocsparse_int        nnz,
                                 const T*             csr_val,
                                 const rocsparse_int* csr_row_ptr,
                                 const rocsparse_int* csr_col_ind,
                                 T*                   csc_val,
                                 rocsparse_int*       csc_row_ind,
                                 rocsparse_int*       csc_col_ptr,
                                 rocsparse_action     copy_values,
                                 rocsparse_index_base idx_base,
                                 void*                temp_buffer);

#define UT_CSR2CSC_API(T, PFX)                                               \
    template <>                                                              \
    inline rocsparse_status csr2csc_api<T>(rocsparse_handle     handle,      \
                                           rocsparse_int        m,           \
                                           rocsparse_int        n,           \
                                           rocsparse_int        nnz,         \
                                           const T*             csr_val,     \
                                           const rocsparse_int* csr_row_ptr, \
                                           const rocsparse_int* csr_col_ind, \
                                           T*                   csc_val,     \
                                           rocsparse_int*       csc_row_ind, \
                                           rocsparse_int*       csc_col_ptr, \
                                           rocsparse_action     copy_values, \
                                           rocsparse_index_base idx_base,    \
                                           void*                temp_buffer) \
    {                                                                        \
        return rocsparse_##PFX##csr2csc(handle,                              \
                                        m,                                   \
                                        n,                                   \
                                        nnz,                                 \
                                        csr_val,                             \
                                        csr_row_ptr,                         \
                                        csr_col_ind,                         \
                                        csc_val,                             \
                                        csc_row_ind,                         \
                                        csc_col_ptr,                         \
                                        copy_values,                         \
                                        idx_base,                            \
                                        temp_buffer);                        \
    }
    UT_CSR2CSC_API(float, s)
    UT_CSR2CSC_API(double, d)
    UT_CSR2CSC_API(rocsparse_float_complex, c)
    UT_CSR2CSC_API(rocsparse_double_complex, z)
#undef UT_CSR2CSC_API

    // The arguments of rocsparse_csr2csc_buffer_size, in API order.
    struct csr2csc_buffer_size_args
    {
        rocsparse_handle     handle;
        rocsparse_int        m;
        rocsparse_int        n;
        rocsparse_int        nnz;
        const rocsparse_int* csr_row_ptr;
        const rocsparse_int* csr_col_ind;
        rocsparse_action     copy_values;
        size_t*              buffer_size;

        rocsparse_status call() const
        {
            return rocsparse_csr2csc_buffer_size(
                handle, m, n, nnz, csr_row_ptr, csr_col_ind, copy_values, buffer_size);
        }
    };

    // The arguments of rocsparse_Xcsr2csc, in API order.
    template <typename T>
    struct csr2csc_args
    {
        rocsparse_handle     handle;
        rocsparse_int        m;
        rocsparse_int        n;
        rocsparse_int        nnz;
        const T*             csr_val;
        const rocsparse_int* csr_row_ptr;
        const rocsparse_int* csr_col_ind;
        T*                   csc_val;
        rocsparse_int*       csc_row_ind;
        rocsparse_int*       csc_col_ptr;
        rocsparse_action     copy_values;
        rocsparse_index_base idx_base;
        void*                temp_buffer;

        rocsparse_status call() const
        {
            return csr2csc_api<T>(handle,
                                  m,
                                  n,
                                  nnz,
                                  csr_val,
                                  csr_row_ptr,
                                  csr_col_ind,
                                  csc_val,
                                  csc_row_ind,
                                  csc_col_ptr,
                                  copy_values,
                                  idx_base,
                                  temp_buffer);
        }
    };

    template <typename T>
    class Csr2cscBadArg : public ::testing::Test
    {
    protected:
        static constexpr rocsparse_int safe_size = 100;

        // A failed creation throws, and gtest reports it as a failure of this test.
        rocsparse_local_handle local_handle;

        // Arguments that pass validation, one set per phase.
        csr2csc_buffer_size_args valid_csr2csc_buffer_size{};
        csr2csc_args<T>          valid_csr2csc{};

        void SetUp() override
        {
            valid_csr2csc_buffer_size.handle      = local_handle;
            valid_csr2csc_buffer_size.m           = safe_size;
            valid_csr2csc_buffer_size.n           = safe_size;
            valid_csr2csc_buffer_size.nnz         = safe_size;
            valid_csr2csc_buffer_size.csr_row_ptr = fake_pointer<const rocsparse_int*>();
            valid_csr2csc_buffer_size.csr_col_ind = fake_pointer<const rocsparse_int*>();
            valid_csr2csc_buffer_size.copy_values = rocsparse_action_numeric;
            valid_csr2csc_buffer_size.buffer_size = fake_pointer<size_t*>();

            valid_csr2csc.handle      = local_handle;
            valid_csr2csc.m           = safe_size;
            valid_csr2csc.n           = safe_size;
            valid_csr2csc.nnz         = safe_size;
            valid_csr2csc.csr_val     = fake_pointer<const T*>();
            valid_csr2csc.csr_row_ptr = fake_pointer<const rocsparse_int*>();
            valid_csr2csc.csr_col_ind = fake_pointer<const rocsparse_int*>();
            valid_csr2csc.csc_val     = fake_pointer<T*>();
            valid_csr2csc.csc_row_ind = fake_pointer<rocsparse_int*>();
            valid_csr2csc.csc_col_ptr = fake_pointer<rocsparse_int*>();
            valid_csr2csc.copy_values = rocsparse_action_numeric;
            valid_csr2csc.idx_base    = rocsparse_index_base_zero;
            valid_csr2csc.temp_buffer = fake_pointer();
        }

        // Every argument of rocsparse_csr2csc_buffer_size, in API order.
        static std::vector<bad_arg_case<csr2csc_buffer_size_args>> csr2csc_buffer_size_cases()
        {
            using args = csr2csc_buffer_size_args;
            return {
                // clang-format off
                {"handle", 0, [](args& a) { a.handle = nullptr; }, rocsparse_status_invalid_handle},
                {"m", 1, [](args& a) { a.m = -1; }, rocsparse_status_invalid_size},
                {"n", 2, [](args& a) { a.n = -1; }, rocsparse_status_invalid_size},
                {"nnz", 3, [](args& a) { a.nnz = -1; }, rocsparse_status_invalid_size},
                {"csr_row_ptr", 4, [](args& a) { a.csr_row_ptr = nullptr; }, rocsparse_status_invalid_pointer},
                {"csr_col_ind", 5, [](args& a) { a.csr_col_ind = nullptr; }, rocsparse_status_invalid_pointer},
                {"copy_values", 6, [](args& a) { a.copy_values = static_cast<rocsparse_action>(-1); }, rocsparse_status_invalid_value},
                {"buffer_size", 7, [](args& a) { a.buffer_size = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }

        // Every argument of rocsparse_Xcsr2csc, in API order.
        static std::vector<bad_arg_case<csr2csc_args<T>>> csr2csc_cases()
        {
            using args = csr2csc_args<T>;
            return {
                // clang-format off
                {"handle", 0, [](args& a) { a.handle = nullptr; }, rocsparse_status_invalid_handle},
                {"m", 1, [](args& a) { a.m = -1; }, rocsparse_status_invalid_size},
                {"n", 2, [](args& a) { a.n = -1; }, rocsparse_status_invalid_size},
                {"nnz", 3, [](args& a) { a.nnz = -1; }, rocsparse_status_invalid_size},
                {"csr_val", 4, [](args& a) { a.csr_val = nullptr; }, rocsparse_status_invalid_pointer},
                {"csr_row_ptr", 5, [](args& a) { a.csr_row_ptr = nullptr; }, rocsparse_status_invalid_pointer},
                {"csr_col_ind", 6, [](args& a) { a.csr_col_ind = nullptr; }, rocsparse_status_invalid_pointer},
                {"csc_val", 7, [](args& a) { a.csc_val = nullptr; }, rocsparse_status_invalid_pointer},
                {"csc_row_ind", 8, [](args& a) { a.csc_row_ind = nullptr; }, rocsparse_status_invalid_pointer},
                {"csc_col_ptr", 9, [](args& a) { a.csc_col_ptr = nullptr; }, rocsparse_status_invalid_pointer},
                {"copy_values", 10, [](args& a) { a.copy_values = static_cast<rocsparse_action>(-1); }, rocsparse_status_invalid_value},
                {"idx_base", 11, [](args& a) { a.idx_base = static_cast<rocsparse_index_base>(-1); }, rocsparse_status_invalid_value},
                {"temp_buffer", 12, [](args& a) { a.temp_buffer = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }
    };

    TYPED_TEST_SUITE_P(Csr2cscBadArg);

    // ----- invalid arguments --------------------------------------------------
    TYPED_TEST_P(Csr2cscBadArg, csr2csc_buffer_size_invalid_argument)
    {
        for(const auto& c : TestFixture::csr2csc_buffer_size_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            csr2csc_buffer_size_args args = this->valid_csr2csc_buffer_size;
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

    TYPED_TEST_P(Csr2cscBadArg, csr2csc_invalid_argument)
    {
        for(const auto& c : TestFixture::csr2csc_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            csr2csc_args<TypeParam> args = this->valid_csr2csc;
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

    REGISTER_TYPED_TEST_SUITE_P(Csr2cscBadArg,
                                csr2csc_buffer_size_invalid_argument,
                                csr2csc_invalid_argument);

    // The pre_checkin prefix is kept from when these tests lived in rocsparse-test,
    // so existing --gtest_filter=*pre_checkin* patterns still select them.
    INSTANTIATE_TYPED_TEST_SUITE_P(pre_checkin,
                                   Csr2cscBadArg,
                                   bad_arg_ut::all_precisions,
                                   bad_arg_ut::precision_name);
}
