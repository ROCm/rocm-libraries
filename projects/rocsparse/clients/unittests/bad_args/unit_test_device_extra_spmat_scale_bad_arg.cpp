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
// Bad-argument unit tests of the scaling of a generic sparse matrix with a CSR matrix:
//
//   rocsparse_spmat_scale
//
// for the index types and precisions of the YAML suite. They replace the bad-argument part of
// clients/testings/testing_spmat_scale.cpp, which was driven by the YAML integration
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

    // The arguments of rocsparse_spmat_scale, in API order.
    struct spmat_scale_args
    {
        rocsparse_handle            handle;
        rocsparse_const_dnvec_descr alpha;
        rocsparse_const_spmat_descr source;
        rocsparse_spmat_descr       target;
        rocsparse_error*            p_error;

        rocsparse_status call() const
        {
            return rocsparse_spmat_scale(handle, alpha, source, target, p_error);
        }
    };

    template <typename Types>
    class SpmatScaleBadArg : public ::testing::Test
    {
    protected:
        using I = typename Types::index_ptr;
        using J = typename Types::index_col;
        using T = typename Types::value;

        static constexpr int64_t safe_size = 100;

        // Created first, so it is destroyed after the descriptors that use it. A
        // failed creation throws, and gtest reports it as a failure of this test.
        rocsparse_local_handle local_handle;
        T                      h_alpha = static_cast<T>(1);

        // Each descriptor is destroyed before the handle, as they are declared after it.
        rocsparse_local_spmat local_mat{safe_size,
                                        safe_size,
                                        safe_size,
                                        fake_pointer(),
                                        fake_pointer(),
                                        fake_pointer(),
                                        bad_arg_ut::index_type_of<I>(),
                                        bad_arg_ut::index_type_of<J>(),
                                        rocsparse_index_base_zero,
                                        rocsparse_ut::dt_of<T>()};
        rocsparse_local_spmat local_target{safe_size,
                                           safe_size,
                                           safe_size,
                                           fake_pointer(),
                                           fake_pointer(),
                                           fake_pointer(),
                                           bad_arg_ut::index_type_of<I>(),
                                           bad_arg_ut::index_type_of<J>(),
                                           rocsparse_index_base_zero,
                                           rocsparse_ut::dt_of<T>()};
        rocsparse_local_dnvec local_alpha{
            static_cast<int64_t>(1), &h_alpha, rocsparse_ut::dt_of<T>()};

        // Arguments that pass validation.
        spmat_scale_args valid_spmat_scale{};

        void SetUp() override
        {
            valid_spmat_scale.handle  = local_handle;
            valid_spmat_scale.alpha   = local_alpha;
            valid_spmat_scale.source  = local_mat;
            valid_spmat_scale.target  = local_target;
            valid_spmat_scale.p_error = nullptr;
        }

        // Every argument of rocsparse_spmat_scale, in API order, except p_error: the error descriptor is optional.
        static std::vector<bad_arg_case<spmat_scale_args>> spmat_scale_cases()
        {
            using args = spmat_scale_args;
            return {
                // clang-format off
                {"handle", 0, [](args& a) { a.handle = nullptr; }, rocsparse_status_invalid_handle},
                {"alpha", 1, [](args& a) { a.alpha = nullptr; }, rocsparse_status_invalid_pointer},
                {"source", 2, [](args& a) { a.source = nullptr; }, rocsparse_status_invalid_pointer},
                {"target", 3, [](args& a) { a.target = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }
    };

    TYPED_TEST_SUITE_P(SpmatScaleBadArg);

    // ----- invalid arguments --------------------------------------------------
    TYPED_TEST_P(SpmatScaleBadArg, invalid_argument)
    {
        for(const auto& c : TestFixture::spmat_scale_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            spmat_scale_args args = this->valid_spmat_scale;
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

    // The target must have the format, the sizes and the data type of the source.
    TYPED_TEST_P(SpmatScaleBadArg, reject_mismatching_target)
    {
        using T                 = typename TestFixture::T;
        using I                 = typename TestFixture::I;
        using J                 = typename TestFixture::J;
        const int64_t safe_size = TestFixture::safe_size;
        {
            // Format mismatch: the source is CSR, the target is COO.
            rocsparse_local_spmat coo{safe_size,
                                      safe_size,
                                      safe_size,
                                      fake_pointer(),
                                      fake_pointer(),
                                      fake_pointer(),
                                      bad_arg_ut::index_type_of<I>(),
                                      rocsparse_index_base_zero,
                                      rocsparse_ut::dt_of<T>()};
            auto                  args = this->valid_spmat_scale;
            args.target                = coo;
            ASSERT_EQ(args.call(), rocsparse_status_not_implemented);
        }
        {
            // Dimension mismatch: the target has a different number of rows.
            rocsparse_local_spmat rows{safe_size + 1,
                                       safe_size,
                                       safe_size,
                                       fake_pointer(),
                                       fake_pointer(),
                                       fake_pointer(),
                                       bad_arg_ut::index_type_of<I>(),
                                       bad_arg_ut::index_type_of<J>(),
                                       rocsparse_index_base_zero,
                                       rocsparse_ut::dt_of<T>()};
            auto                  args = this->valid_spmat_scale;
            args.target                = rows;
            ASSERT_EQ(args.call(), rocsparse_status_invalid_size);
        }
        {
            // Data type mismatch between the source and the target.
            rocsparse_local_spmat other{
                safe_size,
                safe_size,
                safe_size,
                fake_pointer(),
                fake_pointer(),
                fake_pointer(),
                bad_arg_ut::index_type_of<I>(),
                bad_arg_ut::index_type_of<J>(),
                rocsparse_index_base_zero,
                (rocsparse_ut::dt_of<typename TestFixture::T>() == rocsparse_datatype_f32_r
                     ? rocsparse_datatype_f64_r
                     : rocsparse_datatype_f32_r)};
            auto args   = this->valid_spmat_scale;
            args.target = other;
            ASSERT_EQ(args.call(), rocsparse_status_type_mismatch);
        }
        {
            // Data type mismatch between alpha and the matrices.
            rocsparse_local_dnvec other_alpha{
                static_cast<int64_t>(1),
                &this->h_alpha,
                (rocsparse_ut::dt_of<typename TestFixture::T>() == rocsparse_datatype_f32_r
                     ? rocsparse_datatype_f64_r
                     : rocsparse_datatype_f32_r)};
            auto args  = this->valid_spmat_scale;
            args.alpha = other_alpha;
            ASSERT_EQ(args.call(), rocsparse_status_type_mismatch);
        }
    }

    REGISTER_TYPED_TEST_SUITE_P(SpmatScaleBadArg, invalid_argument, reject_mismatching_target);

    // The pre_checkin prefix is kept from when these tests lived in rocsparse-test,
    // so existing --gtest_filter=*pre_checkin* patterns still select them.
    INSTANTIATE_TYPED_TEST_SUITE_P(pre_checkin,
                                   SpmatScaleBadArg,
                                   bad_arg_ut::all_index_pair_value_types,
                                   bad_arg_ut::index_pair_value_name);
}
