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
// Bad-argument unit tests of the padding of the diagonal blocks of a BSR matrix:
//
//   rocsparse_Xbsrpad_value
//
// for the precisions of the YAML suite. They replace the bad-argument part of
// clients/testings/testing_bsrpad_value.cpp, which was driven by the YAML integration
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
    rocsparse_status bsrpad_value_api(rocsparse_handle     handle,
                                      rocsparse_int        m,
                                      rocsparse_int        mb,
                                      rocsparse_int        nnzb,
                                      rocsparse_int        block_dim,
                                      T                    value,
                                      rocsparse_mat_descr  bsr_descr,
                                      T*                   bsr_val,
                                      const rocsparse_int* bsr_row_ptr,
                                      const rocsparse_int* bsr_col_ind);

#define UT_BSRPAD_VALUE_API(T, PFX)                                                               \
    template <>                                                                                   \
    inline rocsparse_status bsrpad_value_api<T>(rocsparse_handle    handle,                       \
                                                rocsparse_int       m,                            \
                                                rocsparse_int       mb,                           \
                                                rocsparse_int       nnzb,                         \
                                                rocsparse_int       block_dim,                    \
                                                T                   value,                        \
                                                rocsparse_mat_descr bsr_descr,                    \
                                                T * bsr_val,                                      \
                                                const rocsparse_int* bsr_row_ptr,                 \
                                                const rocsparse_int* bsr_col_ind)                 \
    {                                                                                             \
        return rocsparse_##PFX##bsrpad_value(                                                     \
            handle, m, mb, nnzb, block_dim, value, bsr_descr, bsr_val, bsr_row_ptr, bsr_col_ind); \
    }
    UT_BSRPAD_VALUE_API(float, s)
    UT_BSRPAD_VALUE_API(double, d)
    UT_BSRPAD_VALUE_API(rocsparse_float_complex, c)
    UT_BSRPAD_VALUE_API(rocsparse_double_complex, z)
#undef UT_BSRPAD_VALUE_API

    // The arguments of rocsparse_Xbsrpad_value, in API order.
    template <typename T>
    struct bsrpad_value_args
    {
        rocsparse_handle     handle;
        rocsparse_int        m;
        rocsparse_int        mb;
        rocsparse_int        nnzb;
        rocsparse_int        block_dim;
        T                    value;
        rocsparse_mat_descr  bsr_descr;
        T*                   bsr_val;
        const rocsparse_int* bsr_row_ptr;
        const rocsparse_int* bsr_col_ind;

        rocsparse_status call() const
        {
            return bsrpad_value_api<T>(handle,
                                       m,
                                       mb,
                                       nnzb,
                                       block_dim,
                                       value,
                                       bsr_descr,
                                       bsr_val,
                                       bsr_row_ptr,
                                       bsr_col_ind);
        }
    };

    template <typename T>
    class BsrpadValueBadArg : public ::testing::Test
    {
    protected:
        static constexpr rocsparse_int safe_size = 100;

        // A failed creation throws, and gtest reports it as a failure of this test.
        rocsparse_local_handle    local_handle;
        rocsparse_local_mat_descr local_descr;

        // Arguments that pass validation, one set per phase.
        bsrpad_value_args<T> valid_bsrpad_value{};

        void SetUp() override
        {
            valid_bsrpad_value.handle      = local_handle;
            valid_bsrpad_value.m           = safe_size;
            valid_bsrpad_value.mb          = safe_size;
            valid_bsrpad_value.nnzb        = safe_size;
            valid_bsrpad_value.block_dim   = safe_size;
            valid_bsrpad_value.value       = static_cast<T>(0);
            valid_bsrpad_value.bsr_descr   = local_descr;
            valid_bsrpad_value.bsr_val     = fake_pointer<T*>();
            valid_bsrpad_value.bsr_row_ptr = fake_pointer<const rocsparse_int*>();
            valid_bsrpad_value.bsr_col_ind = fake_pointer<const rocsparse_int*>();
        }

        // Every argument of rocsparse_Xbsrpad_value, in API order.
        static std::vector<bad_arg_case<bsrpad_value_args<T>>> bsrpad_value_cases()
        {
            using args = bsrpad_value_args<T>;
            return {
                // clang-format off
                {"handle", 0, [](args& a) { a.handle = nullptr; }, rocsparse_status_invalid_handle},
                {"m", 1, [](args& a) { a.m = -1; }, rocsparse_status_invalid_size},
                {"mb", 2, [](args& a) { a.mb = -1; }, rocsparse_status_invalid_size},
                {"nnzb", 3, [](args& a) { a.nnzb = -1; }, rocsparse_status_invalid_size},
                {"block_dim", 4, [](args& a) { a.block_dim = -1; }, rocsparse_status_invalid_size},
                {"block_dim", 4, [](args& a) { a.block_dim = 0; }, rocsparse_status_invalid_size},
                {"bsr_descr", 6, [](args& a) { a.bsr_descr = nullptr; }, rocsparse_status_invalid_pointer},
                {"bsr_val", 7, [](args& a) { a.bsr_val = nullptr; }, rocsparse_status_invalid_pointer},
                {"bsr_row_ptr", 8, [](args& a) { a.bsr_row_ptr = nullptr; }, rocsparse_status_invalid_pointer},
                {"bsr_col_ind", 9, [](args& a) { a.bsr_col_ind = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }
    };

    TYPED_TEST_SUITE_P(BsrpadValueBadArg);

    // ----- invalid arguments --------------------------------------------------
    TYPED_TEST_P(BsrpadValueBadArg, bsrpad_value_invalid_argument)
    {
        for(const auto& c : TestFixture::bsrpad_value_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            bsrpad_value_args<TypeParam> args = this->valid_bsrpad_value;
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

    REGISTER_TYPED_TEST_SUITE_P(BsrpadValueBadArg, bsrpad_value_invalid_argument);

    // The pre_checkin prefix is kept from when these tests lived in rocsparse-test,
    // so existing --gtest_filter=*pre_checkin* patterns still select them.
    INSTANTIATE_TYPED_TEST_SUITE_P(pre_checkin,
                                   BsrpadValueBadArg,
                                   bad_arg_ut::all_precisions,
                                   bad_arg_ut::precision_name);
}
