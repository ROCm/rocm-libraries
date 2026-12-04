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
// Bad-argument unit tests of the sparse vector plus dense vector update  y := alpha * x + beta * y:
//
//   rocsparse_axpby
//
// for the index types and precisions of the YAML suite. They replace the
// bad-argument part of clients/testings/testing_axpby.cpp, which was driven by the
// YAML integration suite through bad_arg_analysis.
//
// Every case starts from one set of arguments that passes validation, corrupts
// exactly ONE argument and checks the status the library returns for it. The
// vector descriptors are real ones, built over the fake address 0x4: the library
// must reject the call during argument validation, before any array is read or
// any kernel is launched, so no device memory is needed (a dereference would
// crash, which is itself a failure of the test).
//
#include "../../include/utility.hpp"
#include "../unit_test_utils.hpp"
#include "unit_test_bad_arg_utils.hpp"

#include <vector>

namespace
{
    using bad_arg_ut::bad_arg_case;
    using bad_arg_ut::fake_pointer;

    // The arguments of rocsparse_axpby, in API order.
    struct axpby_args
    {
        rocsparse_handle            handle;
        const void*                 alpha;
        rocsparse_const_spvec_descr x;
        const void*                 beta;
        rocsparse_dnvec_descr       y;

        rocsparse_status call() const
        {
            return rocsparse_axpby(handle, alpha, x, beta, y);
        }
    };

    template <typename Types>
    class AxpbyBadArg : public ::testing::Test
    {
    protected:
        using I = typename Types::index;
        using T = typename Types::value;

        static constexpr int64_t safe_size = 100;

        // Created first, so it is destroyed after the descriptors that use it. A
        // failed creation throws, and gtest reports it as a failure of this test.
        rocsparse_local_handle local_handle;

        // Host pointer mode (the default): the scalars are read on the host.
        T h_alpha = static_cast<T>(1);
        T h_beta  = static_cast<T>(1);

        // Each descriptor is destroyed before the handle, as they are declared after it.
        rocsparse_local_spvec local_x{safe_size,
                                      safe_size,
                                      fake_pointer(),
                                      fake_pointer(),
                                      bad_arg_ut::index_type_of<I>(),
                                      rocsparse_index_base_zero,
                                      rocsparse_ut::dt_of<T>()};
        rocsparse_local_dnvec local_y{safe_size, fake_pointer(), rocsparse_ut::dt_of<T>()};

        // Arguments that pass validation.
        axpby_args valid{};

        void SetUp() override
        {
            valid.handle = local_handle;
            valid.alpha  = &h_alpha;
            valid.x      = local_x;
            valid.beta   = &h_beta;
            valid.y      = local_y;
        }

        // Every argument of rocsparse_axpby, in API order.
        static std::vector<bad_arg_case<axpby_args>> cases()
        {
            using args = axpby_args;
            return {
                // clang-format off
                {"handle", 0, [](args& a) { a.handle = nullptr; }, rocsparse_status_invalid_handle},
                {"alpha", 1, [](args& a) { a.alpha = nullptr; }, rocsparse_status_invalid_pointer},
                {"x", 2, [](args& a) { a.x = nullptr; }, rocsparse_status_invalid_pointer},
                {"beta", 3, [](args& a) { a.beta = nullptr; }, rocsparse_status_invalid_pointer},
                {"y", 4, [](args& a) { a.y = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }
    };

    TYPED_TEST_SUITE_P(AxpbyBadArg);

    // ----- invalid arguments --------------------------------------------------
    TYPED_TEST_P(AxpbyBadArg, invalid_argument)
    {
        for(const auto& c : TestFixture::cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            axpby_args args = this->valid;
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

    REGISTER_TYPED_TEST_SUITE_P(AxpbyBadArg, invalid_argument);

    // The pre_checkin prefix is kept from when these tests lived in rocsparse-test,
    // so existing --gtest_filter=*pre_checkin* patterns still select them.
    INSTANTIATE_TYPED_TEST_SUITE_P(pre_checkin,
                                   AxpbyBadArg,
                                   bad_arg_ut::all_index_value_types,
                                   bad_arg_ut::index_value_name);
}
