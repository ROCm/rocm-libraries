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
// Bad-argument unit tests of the conversion of a CSC matrix to a dense matrix:
//
//   rocsparse_Xcsc2dense
//
// for the precisions of the YAML suite. They replace the bad-argument part of
// clients/testings/testing_csc2dense.cpp, which was driven by the YAML integration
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

#include <numeric>
#include <vector>

namespace
{
    using bad_arg_ut::bad_arg_case;
    using bad_arg_ut::fake_pointer;

    // ----- per-precision C API overloads ------------------------------------
    template <typename T>
    rocsparse_status csc2dense_api(rocsparse_handle     handle,
                                   rocsparse_int        m,
                                   rocsparse_int        n,
                                   rocsparse_mat_descr  descr,
                                   const T*             csc_val,
                                   const rocsparse_int* csc_col_ptr,
                                   const rocsparse_int* csc_row_ind,
                                   T*                   A,
                                   rocsparse_int        ld);

#define UT_CSC2DENSE_API(T, PFX)                                               \
    template <>                                                                \
    inline rocsparse_status csc2dense_api<T>(rocsparse_handle     handle,      \
                                             rocsparse_int        m,           \
                                             rocsparse_int        n,           \
                                             rocsparse_mat_descr  descr,       \
                                             const T*             csc_val,     \
                                             const rocsparse_int* csc_col_ptr, \
                                             const rocsparse_int* csc_row_ind, \
                                             T*                   A,           \
                                             rocsparse_int        ld)          \
    {                                                                          \
        return rocsparse_##PFX##csc2dense(                                     \
            handle, m, n, descr, csc_val, csc_col_ptr, csc_row_ind, A, ld);    \
    }
    UT_CSC2DENSE_API(float, s)
    UT_CSC2DENSE_API(double, d)
    UT_CSC2DENSE_API(rocsparse_float_complex, c)
    UT_CSC2DENSE_API(rocsparse_double_complex, z)
#undef UT_CSC2DENSE_API

    // The arguments of rocsparse_Xcsc2dense, in API order.
    template <typename T>
    struct csc2dense_args
    {
        rocsparse_handle     handle;
        rocsparse_int        m;
        rocsparse_int        n;
        rocsparse_mat_descr  descr;
        const T*             csc_val;
        const rocsparse_int* csc_col_ptr;
        const rocsparse_int* csc_row_ind;
        T*                   A;
        rocsparse_int        ld;

        rocsparse_status call() const
        {
            return csc2dense_api<T>(handle, m, n, descr, csc_val, csc_col_ptr, csc_row_ind, A, ld);
        }
    };

    template <typename T>
    class Csc2denseBadArg : public ::testing::Test
    {
    protected:
        static constexpr rocsparse_int safe_size = 100;

        // A failed creation throws, and gtest reports it as a failure of this test.
        rocsparse_local_handle    local_handle;
        rocsparse_local_mat_descr local_descr;

        // The library reads these arrays during the validation: they are real device arrays
        // (a ramp 0, 1, 2, ... for the indices and zeros for the values) instead of a fake address.
        rocsparse_int*          dev_ramp   = nullptr;
        void*                   dev_zeros  = nullptr;
        static constexpr size_t zeros_size = 1 << 20;

        // Arguments that pass validation, one set per phase.
        csc2dense_args<T> valid_csc2dense{};

        void SetUp() override
        {
            valid_csc2dense.handle      = local_handle;
            valid_csc2dense.m           = safe_size;
            valid_csc2dense.n           = safe_size;
            valid_csc2dense.descr       = local_descr;
            valid_csc2dense.csc_val     = fake_pointer<const T*>();
            valid_csc2dense.csc_col_ptr = fake_pointer<const rocsparse_int*>();
            valid_csc2dense.csc_row_ind = fake_pointer<const rocsparse_int*>();
            valid_csc2dense.A           = fake_pointer<T*>();
            valid_csc2dense.ld          = safe_size;

            {
                std::vector<rocsparse_int> ramp(4 * safe_size + 1);
                std::iota(ramp.begin(), ramp.end(), 0);
                ASSERT_EQ(hipMalloc(reinterpret_cast<void**>(&dev_ramp),
                                    sizeof(rocsparse_int) * ramp.size()),
                          hipSuccess);
                ASSERT_EQ(hipMemcpy(dev_ramp,
                                    ramp.data(),
                                    sizeof(rocsparse_int) * ramp.size(),
                                    hipMemcpyHostToDevice),
                          hipSuccess);
                ASSERT_EQ(hipMalloc(&dev_zeros, zeros_size), hipSuccess);
                ASSERT_EQ(hipMemset(dev_zeros, 0, zeros_size), hipSuccess);
            }
            valid_csc2dense.csc_col_ptr
                = static_cast<decltype(valid_csc2dense.csc_col_ptr)>(dev_ramp);
        }

        void TearDown() override
        {
            (void)hipFree(dev_ramp);
            (void)hipFree(dev_zeros);
        }

        // Every argument of rocsparse_Xcsc2dense, in API order.
        static std::vector<bad_arg_case<csc2dense_args<T>>> csc2dense_cases()
        {
            using args = csc2dense_args<T>;
            return {
                // clang-format off
                {"handle", 0, [](args& a) { a.handle = nullptr; }, rocsparse_status_invalid_handle},
                {"m", 1, [](args& a) { a.m = -1; }, rocsparse_status_invalid_size},
                {"n", 2, [](args& a) { a.n = -1; }, rocsparse_status_invalid_size},
                {"descr", 3, [](args& a) { a.descr = nullptr; }, rocsparse_status_invalid_pointer},
                {"csc_val", 4, [](args& a) { a.csc_val = nullptr; }, rocsparse_status_invalid_pointer},
                {"csc_col_ptr", 5, [](args& a) { a.csc_col_ptr = nullptr; }, rocsparse_status_invalid_pointer},
                {"csc_row_ind", 6, [](args& a) { a.csc_row_ind = nullptr; }, rocsparse_status_invalid_pointer},
                {"A", 7, [](args& a) { a.A = nullptr; }, rocsparse_status_invalid_pointer},
                {"lda", 8, [](args& a) { a.ld = -1; }, rocsparse_status_invalid_size},
                {"lda", 8, [](args& a) { a.ld = a.m - 1; }, rocsparse_status_invalid_size},
                // clang-format on
            };
        }
    };

    TYPED_TEST_SUITE_P(Csc2denseBadArg);

    // ----- invalid arguments --------------------------------------------------
    TYPED_TEST_P(Csc2denseBadArg, csc2dense_invalid_argument)
    {
        for(const auto& c : TestFixture::csc2dense_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            csc2dense_args<TypeParam> args = this->valid_csc2dense;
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

    REGISTER_TYPED_TEST_SUITE_P(Csc2denseBadArg, csc2dense_invalid_argument);

    // The pre_checkin prefix is kept from when these tests lived in rocsparse-test,
    // so existing --gtest_filter=*pre_checkin* patterns still select them.
    INSTANTIATE_TYPED_TEST_SUITE_P(pre_checkin,
                                   Csc2denseBadArg,
                                   bad_arg_ut::all_precisions,
                                   bad_arg_ut::precision_name);
}
