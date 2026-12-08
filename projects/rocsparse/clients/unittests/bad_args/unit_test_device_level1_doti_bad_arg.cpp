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
// Bad-argument unit tests of the dot product of a sparse vector and a dense vector:
//
//   rocsparse_Xdoti
//
// for the precisions of the YAML suite. They replace the bad-argument part of
// clients/testings/testing_doti.cpp, which was driven by the YAML integration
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
#define UT_DOTI_API(T, PFX)                                                           \
    inline rocsparse_status doti_api(rocsparse_handle     handle,                     \
                                     rocsparse_int        nnz,                        \
                                     const T*             x_val,                      \
                                     const rocsparse_int* x_ind,                      \
                                     const T*             y,                          \
                                     T*                   result,                     \
                                     rocsparse_index_base idx_base)                   \
    {                                                                                 \
        return rocsparse_##PFX##doti(handle, nnz, x_val, x_ind, y, result, idx_base); \
    }

    UT_DOTI_API(float, s)
    UT_DOTI_API(double, d)
    UT_DOTI_API(rocsparse_float_complex, c)
    UT_DOTI_API(rocsparse_double_complex, z)
#undef UT_DOTI_API

    // The arguments of rocsparse_Xdoti, in API order.
    template <typename T>
    struct doti_args
    {
        rocsparse_handle     handle;
        rocsparse_int        nnz;
        const T*             x_val;
        const rocsparse_int* x_ind;
        const T*             y;
        T*                   result;
        rocsparse_index_base idx_base;

        rocsparse_status call() const
        {
            return doti_api(handle, nnz, x_val, x_ind, y, result, idx_base);
        }
    };

    template <typename T>
    class DotiBadArg : public ::testing::Test
    {
    protected:
        static constexpr rocsparse_int safe_size = 100;

        // A failed creation throws, and gtest reports it as a failure of this test.
        rocsparse_local_handle local_handle;
        // Host pointer mode (the default): the result is written on the host.
        T h_result{};

        // Arguments that pass validation.
        doti_args<T> valid{};

        void SetUp() override
        {
            valid.handle   = local_handle;
            valid.nnz      = safe_size;
            valid.x_val    = fake_pointer<const T*>();
            valid.x_ind    = fake_pointer<const rocsparse_int*>();
            valid.y        = fake_pointer<const T*>();
            valid.result   = &h_result;
            valid.idx_base = rocsparse_index_base_zero;
        }

        // Every argument of rocsparse_Xdoti, in API order.
        static std::vector<bad_arg_case<doti_args<T>>> cases()
        {
            using args = doti_args<T>;
            return {
                // clang-format off
                {"handle", 0, [](args& a) { a.handle = nullptr; }, rocsparse_status_invalid_handle},
                {"nnz", 1, [](args& a) { a.nnz = -1; }, rocsparse_status_invalid_size},
                {"x_val", 2, [](args& a) { a.x_val = nullptr; }, rocsparse_status_invalid_pointer},
                {"x_ind", 3, [](args& a) { a.x_ind = nullptr; }, rocsparse_status_invalid_pointer},
                {"y", 4, [](args& a) { a.y = nullptr; }, rocsparse_status_invalid_pointer},
                {"result", 5, [](args& a) { a.result = nullptr; }, rocsparse_status_invalid_pointer},
                {"idx_base", 6, [](args& a) { a.idx_base = static_cast<rocsparse_index_base>(-1); }, rocsparse_status_invalid_value},
                // clang-format on
            };
        }
    };

    TYPED_TEST_SUITE_P(DotiBadArg);

    // ----- invalid arguments --------------------------------------------------
    TYPED_TEST_P(DotiBadArg, invalid_argument)
    {
        for(const auto& c : TestFixture::cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            doti_args<TypeParam> args = this->valid;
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

    REGISTER_TYPED_TEST_SUITE_P(DotiBadArg, invalid_argument);

    // The pre_checkin prefix is kept from when these tests lived in rocsparse-test,
    // so existing --gtest_filter=*pre_checkin* patterns still select them.
    INSTANTIATE_TYPED_TEST_SUITE_P(pre_checkin,
                                   DotiBadArg,
                                   bad_arg_ut::all_precisions,
                                   bad_arg_ut::precision_name);
}
