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
// Bad-argument unit tests of the transpose of a dense matrix with a dense matrix:
//
//   rocsparse_dnmat_transpose
//
// for the precisions of the YAML suite. They replace the bad-argument part of
// clients/testings/testing_dnmat_transpose.cpp, which was driven by the YAML integration
// suite through bad_arg_analysis.
//
// Every case starts from one set of arguments that passes validation, corrupts
// exactly ONE argument and checks the status the library returns for it. The
// descriptors are real ones, built over the fake address 0x4: the library must
// reject the call during argument validation, before any array is read or any
// kernel is launched, so no device memory is needed (a dereference would crash,
// which is itself a failure of the test).
//
#include "../../include/utility.hpp"
#include "../unit_test_utils.hpp"
#include "unit_test_bad_arg_utils.hpp"

#include <vector>

namespace
{
    using bad_arg_ut::bad_arg_case;
    using bad_arg_ut::fake_pointer;

    // Declared in no installed header.
    extern "C" rocsparse_status rocsparse_dnmat_transpose(rocsparse_handle            handle,
                                                          rocsparse_const_dnvec_descr alpha,
                                                          rocsparse_const_dnmat_descr source,
                                                          rocsparse_dnmat_descr       target,
                                                          rocsparse_error*            p_error);

    // The arguments of rocsparse_dnmat_transpose, in API order.
    struct call_args
    {
        rocsparse_handle            handle;
        rocsparse_const_dnvec_descr alpha;
        rocsparse_const_dnmat_descr source;
        rocsparse_dnmat_descr       target;
        rocsparse_error*            p_error;

        rocsparse_status call() const
        {
            return rocsparse_dnmat_transpose(handle, alpha, source, target, p_error);
        }
    };

    template <typename Types>
    class DnmatTransposeBadArg : public ::testing::Test
    {
    protected:
        using T = Types;

        static constexpr int64_t safe_size = 100;

        // Created first, so it is destroyed after the descriptors that use it. A
        // failed creation throws, and gtest reports it as a failure of this test.
        rocsparse_local_handle local_handle;

        // Each descriptor is destroyed before the handle, as they are declared after it.
        rocsparse_local_dnvec local_alpha{1, fake_pointer(), rocsparse_ut::dt_of<T>()};
        rocsparse_local_dnmat local_source{
            3, 2, 3, fake_pointer(), rocsparse_ut::dt_of<T>(), rocsparse_order_column};
        rocsparse_local_dnmat local_target{
            2, 3, 2, fake_pointer(), rocsparse_ut::dt_of<T>(), rocsparse_order_column};

        // Arguments that pass validation.
        call_args valid_call{};

        void SetUp() override
        {
            valid_call.handle  = local_handle;
            valid_call.alpha   = local_alpha;
            valid_call.source  = local_source;
            valid_call.target  = local_target;
            valid_call.p_error = nullptr;
        }

        // Every argument of rocsparse_dnmat_transpose, in API order, except alpha and p_error: alpha is optional, and so is the error descriptor.
        static std::vector<bad_arg_case<call_args>> call_cases()
        {
            using args = call_args;
            return {
                // clang-format off
                {"handle", 0, [](args& a) { a.handle = nullptr; }, rocsparse_status_invalid_handle},
                {"source", 2, [](args& a) { a.source = nullptr; }, rocsparse_status_invalid_pointer},
                {"target", 3, [](args& a) { a.target = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }
    };

    TYPED_TEST_SUITE_P(DnmatTransposeBadArg);

    // ----- invalid arguments --------------------------------------------------
    TYPED_TEST_P(DnmatTransposeBadArg, invalid_argument)
    {
        for(const auto& c : TestFixture::call_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            call_args args = this->valid_call;
            c.corrupt(args);
            // Created before the call so the library records which argument it rejects.
            bad_arg_ut::bad_arg_recorder recorder;
            const rocsparse_status       status = args.call();
            EXPECT_EQ(status, c.expected) << "returned " << rocsparse_get_status_name(status)
                                          << ", expected " << rocsparse_get_status_name(c.expected);
            EXPECT_EQ(recorder.name(), c.name) << "the library blamed a different argument";
            EXPECT_EQ(recorder.index(), c.index) << "the library reported a different position";
        }
    }

    // The descriptors must agree with each other.
    TYPED_TEST_P(DnmatTransposeBadArg, invalid_combinations)
    {
        using T                 = typename TestFixture::T;
        rocsparse_handle handle = this->local_handle;
        const int64_t    rows = 3, cols = 2;
        const int64_t    trows = 2, tcols = 3;
        auto make = [&](int64_t m, int64_t n, rocsparse_datatype ttype, rocsparse_order order) {
            return rocsparse_local_dnmat(m,
                                         n,
                                         order == rocsparse_order_column ? m : n,
                                         bad_arg_ut::fake_pointer(),
                                         ttype,
                                         order);
        };
        auto call = [&](rocsparse_const_dnvec_descr alpha,
                        rocsparse_const_dnmat_descr source,
                        rocsparse_dnmat_descr       target) {
            return rocsparse_dnmat_transpose(handle, alpha, source, target, nullptr);
        };

        for(const rocsparse_order t_order : {rocsparse_order_row, rocsparse_order_column})
            for(const rocsparse_order s_order : {rocsparse_order_row, rocsparse_order_column})
            {
                SCOPED_TRACE(::testing::Message()
                             << "source order " << static_cast<int>(s_order) << ", target order "
                             << static_cast<int>(t_order));
                rocsparse_local_dnvec local_alpha{
                    1, bad_arg_ut::fake_pointer(), rocsparse_ut::dt_of<T>()};
                // The alpha descriptor is optional.
                for(const rocsparse_const_dnvec_descr alpha :
                    {static_cast<rocsparse_const_dnvec_descr>(nullptr),
                     static_cast<rocsparse_const_dnvec_descr>(local_alpha)})
                {
                    SCOPED_TRACE(::testing::Message() << (alpha ? "with alpha" : "without alpha"));
                    const rocsparse_datatype ttype = rocsparse_ut::dt_of<T>();

                    // The descriptors of the arguments are rejected whether alpha is set or not.
                    {
                        rocsparse_local_dnmat source = make(rows, cols, ttype, s_order);
                        rocsparse_local_dnmat target = make(trows, tcols, ttype, t_order);
                        EXPECT_EQ(call(alpha, nullptr, target), rocsparse_status_invalid_pointer);
                        EXPECT_EQ(call(alpha, source, nullptr), rocsparse_status_invalid_pointer);
                        EXPECT_EQ(
                            rocsparse_dnmat_transpose(nullptr, alpha, source, target, nullptr),
                            rocsparse_status_invalid_handle);
                    }

                    // Mixed data types of the matrices.
                    {
                        rocsparse_local_dnmat source
                            = make(rows, cols, rocsparse_datatype_f32_r, s_order);
                        rocsparse_local_dnmat target
                            = make(trows, tcols, rocsparse_datatype_f64_r, t_order);
                        EXPECT_EQ(call(alpha, source, target), rocsparse_status_not_implemented);
                    }

                    // The dimensions of the target must be those of the result.
                    {
                        rocsparse_local_dnmat source     = make(rows, cols, ttype, s_order);
                        rocsparse_local_dnmat wrong_rows = make(4, 2, ttype, t_order);
                        rocsparse_local_dnmat wrong_cols = make(3, 4, ttype, t_order);
                        EXPECT_EQ(call(alpha, source, wrong_rows), rocsparse_status_invalid_value);
                        EXPECT_EQ(call(alpha, source, wrong_cols), rocsparse_status_invalid_value);
                    }

                    // Batch counts of the source and the target differ.
                    {
                        rocsparse_local_dnmat source = make(rows, cols, ttype, s_order);
                        rocsparse_local_dnmat target = make(trows, tcols, ttype, t_order);
                        ASSERT_EQ(rocsparse_dnmat_set_strided_batch(source, 1, 6),
                                  rocsparse_status_success);
                        ASSERT_EQ(rocsparse_dnmat_set_strided_batch(target, 2, 6),
                                  rocsparse_status_success);
                        EXPECT_EQ(call(alpha, source, target), rocsparse_status_invalid_value);
                    }
                }

                // A scalar of another data type than the matrices.
                {
                    rocsparse_local_dnvec falpha{
                        1, bad_arg_ut::fake_pointer(), rocsparse_datatype_f32_r};
                    rocsparse_local_dnmat source
                        = make(rows, cols, rocsparse_datatype_f64_r, s_order);
                    rocsparse_local_dnmat target
                        = make(trows, tcols, rocsparse_datatype_f64_r, t_order);
                    EXPECT_EQ(call(falpha, source, target), rocsparse_status_not_implemented);
                }

                // The batch count of alpha differs from those of the matrices.
                {
                    rocsparse_local_dnvec balpha{
                        1, bad_arg_ut::fake_pointer(), rocsparse_ut::dt_of<T>()};
                    rocsparse_local_dnmat source
                        = make(rows, cols, rocsparse_ut::dt_of<T>(), s_order);
                    rocsparse_local_dnmat target
                        = make(trows, tcols, rocsparse_ut::dt_of<T>(), t_order);
                    ASSERT_EQ(rocsparse_dnvec_set_strided_batch(balpha, 12, 6),
                              rocsparse_status_success);
                    ASSERT_EQ(rocsparse_dnmat_set_strided_batch(source, 2, 6),
                              rocsparse_status_success);
                    ASSERT_EQ(rocsparse_dnmat_set_strided_batch(target, 2, 6),
                              rocsparse_status_success);
                    EXPECT_EQ(call(balpha, source, target), rocsparse_status_invalid_value);
                }
            }
    }

    REGISTER_TYPED_TEST_SUITE_P(DnmatTransposeBadArg, invalid_argument, invalid_combinations);

    // The pre_checkin prefix lets --gtest_filter=*pre_checkin* select these tests.
    INSTANTIATE_TYPED_TEST_SUITE_P(pre_checkin,
                                   DnmatTransposeBadArg,
                                   bad_arg_ut::all_precisions,
                                   bad_arg_ut::precision_name);
}
