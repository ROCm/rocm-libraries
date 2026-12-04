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
// Bad-argument unit tests of the sparse triangular solve with several right hand sides (sptrsm interface) with a CSC matrix:
//
//   rocsparse_sptrsm_buffer_size, rocsparse_sptrsm, rocsparse_sptrsm_set_input
//
// for the index types and precisions of the YAML suite. They replace the bad-argument part of
// clients/testings/testing_sptrsm_csc.cpp, which was driven by the YAML integration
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

    // The arguments of rocsparse_sptrsm_buffer_size, in API order.
    struct buffer_size_args
    {
        rocsparse_handle            handle;
        rocsparse_sptrsm_descr      sptrsm_descr;
        rocsparse_const_spmat_descr A;
        rocsparse_const_dnmat_descr X;
        rocsparse_const_dnmat_descr Y;
        rocsparse_sptrsm_stage      sptrsm_stage;
        size_t*                     buffer_size_in_bytes;
        rocsparse_error*            p_error;

        rocsparse_status call() const
        {
            return rocsparse_sptrsm_buffer_size(
                handle, sptrsm_descr, A, X, Y, sptrsm_stage, buffer_size_in_bytes, p_error);
        }
    };

    // The arguments of rocsparse_sptrsm, in API order.
    struct compute_args
    {
        rocsparse_handle            handle;
        rocsparse_sptrsm_descr      sptrsm_descr;
        rocsparse_const_spmat_descr A;
        rocsparse_const_dnmat_descr X;
        rocsparse_dnmat_descr       Y;
        rocsparse_sptrsm_stage      sptrsm_stage;
        size_t                      buffer_size_in_bytes;
        void*                       buffer;
        rocsparse_error*            p_error;

        rocsparse_status call() const
        {
            return rocsparse_sptrsm(
                handle, sptrsm_descr, A, X, Y, sptrsm_stage, buffer_size_in_bytes, buffer, p_error);
        }
    };

    // The arguments of rocsparse_sptrsm_set_input, in API order.
    struct set_input_args
    {
        rocsparse_handle       handle;
        rocsparse_sptrsm_descr sptrsm_descr;
        rocsparse_sptrsm_input input;
        const void*            data;
        size_t                 data_size_in_bytes;
        rocsparse_error*       p_error;

        rocsparse_status call() const
        {
            return rocsparse_sptrsm_set_input(
                handle, sptrsm_descr, input, data, data_size_in_bytes, p_error);
        }
    };

    template <typename Types>
    class SptrsmCscBadArg : public ::testing::Test
    {
    protected:
        using I = typename Types::index_ptr;
        using J = typename Types::index_col;
        using T = typename Types::value;

        static constexpr int64_t safe_size = 100;

        // Created first, so it is destroyed after the descriptors that use it. A
        // failed creation throws, and gtest reports it as a failure of this test.
        rocsparse_local_handle local_handle;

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
                                        rocsparse_ut::dt_of<T>(),
                                        true};
        rocsparse_local_dnmat local_x{safe_size,
                                      safe_size,
                                      safe_size,
                                      fake_pointer(),
                                      rocsparse_ut::dt_of<T>(),
                                      rocsparse_order_column};
        rocsparse_local_dnmat local_y{safe_size,
                                      safe_size,
                                      safe_size,
                                      fake_pointer(),
                                      rocsparse_ut::dt_of<T>(),
                                      rocsparse_order_column};

        // Arguments that pass validation, one set per phase.
        buffer_size_args valid_buffer_size{};
        compute_args     valid_compute{};
        set_input_args   valid_set_input{};

        void SetUp() override
        {
            valid_buffer_size.handle               = local_handle;
            valid_buffer_size.sptrsm_descr         = fake_pointer<rocsparse_sptrsm_descr>();
            valid_buffer_size.A                    = local_mat;
            valid_buffer_size.X                    = local_x;
            valid_buffer_size.Y                    = local_y;
            valid_buffer_size.sptrsm_stage         = rocsparse_sptrsm_stage_analysis;
            valid_buffer_size.buffer_size_in_bytes = fake_pointer<size_t*>();
            valid_buffer_size.p_error              = nullptr;

            valid_compute.handle               = local_handle;
            valid_compute.sptrsm_descr         = fake_pointer<rocsparse_sptrsm_descr>();
            valid_compute.A                    = local_mat;
            valid_compute.X                    = local_x;
            valid_compute.Y                    = local_y;
            valid_compute.sptrsm_stage         = rocsparse_sptrsm_stage_analysis;
            valid_compute.buffer_size_in_bytes = 1;
            valid_compute.buffer               = fake_pointer();
            valid_compute.p_error              = nullptr;

            valid_set_input.handle             = local_handle;
            valid_set_input.sptrsm_descr       = fake_pointer<rocsparse_sptrsm_descr>();
            valid_set_input.input              = rocsparse_sptrsm_input_alg;
            valid_set_input.data               = fake_pointer<const void*>();
            valid_set_input.data_size_in_bytes = sizeof(rocsparse_sptrsm_alg);
            valid_set_input.p_error            = nullptr;
        }

        // Every argument of rocsparse_sptrsm_buffer_size, in API order, except p_error: the error descriptor is optional.
        static std::vector<bad_arg_case<buffer_size_args>> buffer_size_cases()
        {
            using args = buffer_size_args;
            return {
                // clang-format off
                {"handle", 0, [](args& a) { a.handle = nullptr; }, rocsparse_status_invalid_handle},
                {"sptrsm_descr", 1, [](args& a) { a.sptrsm_descr = nullptr; }, rocsparse_status_invalid_pointer},
                {"A", 2, [](args& a) { a.A = nullptr; }, rocsparse_status_invalid_pointer},
                {"X", 3, [](args& a) { a.X = nullptr; }, rocsparse_status_invalid_pointer},
                {"Y", 4, [](args& a) { a.Y = nullptr; }, rocsparse_status_invalid_pointer},
                {"sptrsm_stage", 5, [](args& a) { a.sptrsm_stage = static_cast<rocsparse_sptrsm_stage>(-1); }, rocsparse_status_invalid_value},
                {"buffer_size_in_bytes", 6, [](args& a) { a.buffer_size_in_bytes = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }

        // Every argument of rocsparse_sptrsm, in API order, except p_error: the error descriptor is optional.
        // The size of the buffer must be 0 exactly when there is no buffer.
        static std::vector<bad_arg_case<compute_args>> compute_cases()
        {
            using args = compute_args;
            return {
                // clang-format off
                {"handle", 0, [](args& a) { a.handle = nullptr; }, rocsparse_status_invalid_handle},
                {"sptrsm_descr", 1, [](args& a) { a.sptrsm_descr = nullptr; }, rocsparse_status_invalid_pointer},
                {"A", 2, [](args& a) { a.A = nullptr; }, rocsparse_status_invalid_pointer},
                {"X", 3, [](args& a) { a.X = nullptr; }, rocsparse_status_invalid_pointer},
                {"Y", 4, [](args& a) { a.Y = nullptr; }, rocsparse_status_invalid_pointer},
                {"sptrsm_stage", 5, [](args& a) { a.sptrsm_stage = static_cast<rocsparse_sptrsm_stage>(-1); }, rocsparse_status_invalid_value},
                {"buffer_size_in_bytes", 6, [](args& a) { a.buffer_size_in_bytes = 0; }, rocsparse_status_invalid_size},
                {"buffer", 7, [](args& a) { a.buffer = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }

        // Every argument of rocsparse_sptrsm_set_input, in API order, except data_size_in_bytes and p_error: the size is checked against
        // the input below, and the error descriptor is optional.
        static std::vector<bad_arg_case<set_input_args>> set_input_cases()
        {
            using args = set_input_args;
            return {
                // clang-format off
                {"handle", 0, [](args& a) { a.handle = nullptr; }, rocsparse_status_invalid_handle},
                {"sptrsm_descr", 1, [](args& a) { a.sptrsm_descr = nullptr; }, rocsparse_status_invalid_pointer},
                {"input", 2, [](args& a) { a.input = static_cast<rocsparse_sptrsm_input>(-1); }, rocsparse_status_invalid_value},
                {"data", 3, [](args& a) { a.data = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }
    };

    TYPED_TEST_SUITE_P(SptrsmCscBadArg);

    // ----- invalid arguments --------------------------------------------------
    TYPED_TEST_P(SptrsmCscBadArg, buffer_size_invalid_argument)
    {
        for(const auto& c : TestFixture::buffer_size_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            buffer_size_args args = this->valid_buffer_size;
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

    TYPED_TEST_P(SptrsmCscBadArg, compute_invalid_argument)
    {
        for(const auto& c : TestFixture::compute_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            compute_args args = this->valid_compute;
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

    TYPED_TEST_P(SptrsmCscBadArg, set_input_invalid_argument)
    {
        for(const auto& c : TestFixture::set_input_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            set_input_args args = this->valid_set_input;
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

    // Whatever the input, data_size_in_bytes must be the size of the value of that input:
    // 0 is never right.
    TYPED_TEST_P(SptrsmCscBadArg, set_input_rejects_empty_data)
    {
        rocsparse_sptrsm_descr descr;
        ASSERT_EQ(rocsparse_create_sptrsm_descr(&descr), rocsparse_status_success);
        for(const rocsparse_sptrsm_input input : {rocsparse_sptrsm_input_alg,
                                                  rocsparse_sptrsm_input_operation_A,
                                                  rocsparse_sptrsm_input_operation_X,
                                                  rocsparse_sptrsm_input_compute_datatype,
                                                  rocsparse_sptrsm_input_scalar_datatype,
                                                  rocsparse_sptrsm_input_scalar_alpha,
                                                  rocsparse_sptrsm_input_analysis_policy,
                                                  rocsparse_sptrsm_input_solve_mode,
                                                  rocsparse_sptrsm_input_diagonal_modifier})
        {
            SCOPED_TRACE(::testing::Message() << "input " << static_cast<int>(input));
            bad_arg_ut::bad_arg_recorder recorder;
            const rocsparse_status       status = rocsparse_sptrsm_set_input(
                this->local_handle, descr, input, fake_pointer(), 0, nullptr);
            EXPECT_EQ(status, rocsparse_status_invalid_size)
                << "returned " << rocsparse_get_status_name(status);
            EXPECT_EQ(recorder.name(), "data_size_in_bytes");
            EXPECT_EQ(recorder.index(), 4);
        }
        EXPECT_EQ(rocsparse_destroy_sptrsm_descr(descr), rocsparse_status_success);
    }

    REGISTER_TYPED_TEST_SUITE_P(SptrsmCscBadArg,
                                buffer_size_invalid_argument,
                                compute_invalid_argument,
                                set_input_invalid_argument,
                                set_input_rejects_empty_data);

    // The pre_checkin prefix lets --gtest_filter=*pre_checkin* select these tests.
    INSTANTIATE_TYPED_TEST_SUITE_P(pre_checkin,
                                   SptrsmCscBadArg,
                                   bad_arg_ut::all_index_pair_value_types,
                                   bad_arg_ut::index_pair_value_name);
}
