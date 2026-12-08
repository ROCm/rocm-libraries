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
// Bad-argument unit tests of the inversion of a permutation:
//
//   rocsparse_inverse_permutation
//
// for the precisions of the YAML suite. They replace the bad-argument part of
// clients/testings/testing_inverse_permutation.cpp, which was driven by the YAML integration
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
    // The arguments of rocsparse_inverse_permutation, in API order.
    struct inverse_permutation_args
    {
        rocsparse_handle     handle;
        rocsparse_int        n;
        const rocsparse_int* p;
        rocsparse_int*       q;
        rocsparse_index_base base;

        rocsparse_status call() const
        {
            return rocsparse_inverse_permutation(handle, n, p, q, base);
        }
    };

    template <typename T>
    class InversePermutationBadArg : public ::testing::Test
    {
    protected:
        static constexpr rocsparse_int safe_size = 100;

        // A failed creation throws, and gtest reports it as a failure of this test.
        rocsparse_local_handle local_handle;

        // Arguments that pass validation, one set per phase.
        inverse_permutation_args valid_inverse_permutation{};

        void SetUp() override
        {
            valid_inverse_permutation.handle = local_handle;
            valid_inverse_permutation.n      = safe_size;
            valid_inverse_permutation.p      = fake_pointer<const rocsparse_int*>();
            valid_inverse_permutation.q      = fake_pointer<rocsparse_int*>();
            valid_inverse_permutation.base   = rocsparse_index_base_zero;
        }

        // Every argument of rocsparse_inverse_permutation, in API order.
        static std::vector<bad_arg_case<inverse_permutation_args>> inverse_permutation_cases()
        {
            using args = inverse_permutation_args;
            return {
                // clang-format off
                {"handle", 0, [](args& a) { a.handle = nullptr; }, rocsparse_status_invalid_handle},
                {"n", 1, [](args& a) { a.n = -1; }, rocsparse_status_invalid_size},
                {"p", 2, [](args& a) { a.p = nullptr; }, rocsparse_status_invalid_pointer},
                {"q", 3, [](args& a) { a.q = nullptr; }, rocsparse_status_invalid_pointer},
                {"base", 4, [](args& a) { a.base = static_cast<rocsparse_index_base>(-1); }, rocsparse_status_invalid_value},
                // clang-format on
            };
        }
    };

    TYPED_TEST_SUITE_P(InversePermutationBadArg);

    // ----- invalid arguments --------------------------------------------------
    TYPED_TEST_P(InversePermutationBadArg, inverse_permutation_invalid_argument)
    {
        for(const auto& c : TestFixture::inverse_permutation_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            inverse_permutation_args args = this->valid_inverse_permutation;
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

    REGISTER_TYPED_TEST_SUITE_P(InversePermutationBadArg, inverse_permutation_invalid_argument);

    // The pre_checkin prefix is kept from when these tests lived in rocsparse-test,
    // so existing --gtest_filter=*pre_checkin* patterns still select them.
    INSTANTIATE_TYPED_TEST_SUITE_P(pre_checkin,
                                   InversePermutationBadArg,
                                   bad_arg_ut::no_precisions,
                                   bad_arg_ut::no_precision_name);
}
