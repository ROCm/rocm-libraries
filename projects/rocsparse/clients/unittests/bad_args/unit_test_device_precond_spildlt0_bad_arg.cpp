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
// Bad-argument unit tests of the incomplete LDLT factorization with a CSR matrix:
//
//   rocsparse_spildlt0_set_input, rocsparse_spildlt0_buffer_size, rocsparse_spildlt0_get_output, rocsparse_spildlt0
//
// for the index types and precisions of the YAML suite. They replace the bad-argument part of
// clients/testings/testing_spildlt0.cpp, which was driven by the YAML integration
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

    // The arguments of rocsparse_spildlt0_set_input, in API order.
    struct set_input_args
    {
        rocsparse_handle         handle;
        rocsparse_spildlt0_descr spildlt0_descr;
        rocsparse_spildlt0_input spildlt0_input;
        const void*              input;
        size_t                   input_size_in_bytes;
        rocsparse_error*         p_error;

        rocsparse_status call() const
        {
            return rocsparse_spildlt0_set_input(
                handle, spildlt0_descr, spildlt0_input, input, input_size_in_bytes, p_error);
        }
    };

    // The arguments of rocsparse_spildlt0_buffer_size, in API order.
    struct buffer_size_args
    {
        rocsparse_handle            handle;
        rocsparse_spildlt0_descr    spildlt0_descr;
        rocsparse_const_spmat_descr A;
        rocsparse_const_spmat_descr P;
        rocsparse_spildlt0_stage    spildlt0_stage;
        size_t*                     p_buffer_size_in_bytes;
        rocsparse_error*            p_error;

        rocsparse_status call() const
        {
            return rocsparse_spildlt0_buffer_size(
                handle, spildlt0_descr, A, P, spildlt0_stage, p_buffer_size_in_bytes, p_error);
        }
    };

    // The arguments of rocsparse_spildlt0_get_output, in API order.
    struct get_output_args
    {
        rocsparse_handle          handle;
        rocsparse_spildlt0_descr  spildlt0_descr;
        rocsparse_spildlt0_output spildlt0_output;
        void*                     output;
        size_t                    output_size_in_bytes;
        rocsparse_error*          p_error;

        rocsparse_status call() const
        {
            return rocsparse_spildlt0_get_output(
                handle, spildlt0_descr, spildlt0_output, output, output_size_in_bytes, p_error);
        }
    };

    // The arguments of rocsparse_spildlt0, in API order.
    struct compute_args
    {
        rocsparse_handle            handle;
        rocsparse_spildlt0_descr    spildlt0_descr;
        rocsparse_const_spmat_descr A;
        rocsparse_spmat_descr       P;
        rocsparse_spildlt0_stage    spildlt0_stage;
        size_t                      buffer_size_in_bytes;
        void*                       buffer;
        rocsparse_error*            p_error;

        rocsparse_status call() const
        {
            return rocsparse_spildlt0(handle,
                                      spildlt0_descr,
                                      A,
                                      P,
                                      spildlt0_stage,
                                      buffer_size_in_bytes,
                                      buffer,
                                      p_error);
        }
    };

    template <typename Types>
    class Spildlt0BadArg : public ::testing::Test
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
                                        rocsparse_ut::dt_of<T>()};

        // Arguments that pass validation, one set per phase.
        set_input_args   valid_set_input{};
        buffer_size_args valid_buffer_size{};
        get_output_args  valid_get_output{};
        compute_args     valid_compute{};

        void SetUp() override
        {
            valid_set_input.handle              = local_handle;
            valid_set_input.spildlt0_descr      = fake_pointer<rocsparse_spildlt0_descr>();
            valid_set_input.spildlt0_input      = rocsparse_spildlt0_input_alg;
            valid_set_input.input               = fake_pointer<const void*>();
            valid_set_input.input_size_in_bytes = sizeof(rocsparse_spildlt0_input);
            valid_set_input.p_error             = nullptr;

            valid_buffer_size.handle                 = local_handle;
            valid_buffer_size.spildlt0_descr         = fake_pointer<rocsparse_spildlt0_descr>();
            valid_buffer_size.A                      = local_mat;
            valid_buffer_size.P                      = local_mat;
            valid_buffer_size.spildlt0_stage         = rocsparse_spildlt0_stage_analysis;
            valid_buffer_size.p_buffer_size_in_bytes = fake_pointer<size_t*>();
            valid_buffer_size.p_error                = nullptr;

            valid_get_output.handle               = local_handle;
            valid_get_output.spildlt0_descr       = fake_pointer<rocsparse_spildlt0_descr>();
            valid_get_output.spildlt0_output      = rocsparse_spildlt0_output_singularity_position;
            valid_get_output.output               = fake_pointer();
            valid_get_output.output_size_in_bytes = sizeof(int64_t);
            valid_get_output.p_error              = nullptr;

            valid_compute.handle               = local_handle;
            valid_compute.spildlt0_descr       = fake_pointer<rocsparse_spildlt0_descr>();
            valid_compute.A                    = local_mat;
            valid_compute.P                    = local_mat;
            valid_compute.spildlt0_stage       = rocsparse_spildlt0_stage_analysis;
            valid_compute.buffer_size_in_bytes = 1;
            valid_compute.buffer               = fake_pointer();
            valid_compute.p_error              = nullptr;
        }

        // Every argument of rocsparse_spildlt0_set_input, in API order, except input_size_in_bytes and p_error: the size is checked against
        // the input below, and the error descriptor is optional.
        static std::vector<bad_arg_case<set_input_args>> set_input_cases()
        {
            using args = set_input_args;
            return {
                // clang-format off
                {"handle", 0, [](args& a) { a.handle = nullptr; }, rocsparse_status_invalid_handle},
                {"spildlt0_descr", 1, [](args& a) { a.spildlt0_descr = nullptr; }, rocsparse_status_invalid_pointer},
                {"input", 2, [](args& a) { a.spildlt0_input = static_cast<rocsparse_spildlt0_input>(-1); }, rocsparse_status_invalid_value},
                {"data", 3, [](args& a) { a.input = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }

        // Every argument of rocsparse_spildlt0_buffer_size, in API order, except p_error: the error descriptor is optional.
        static std::vector<bad_arg_case<buffer_size_args>> buffer_size_cases()
        {
            using args = buffer_size_args;
            return {
                // clang-format off
                {"handle", 0, [](args& a) { a.handle = nullptr; }, rocsparse_status_invalid_handle},
                {"spildlt0_descr", 1, [](args& a) { a.spildlt0_descr = nullptr; }, rocsparse_status_invalid_pointer},
                {"A", 2, [](args& a) { a.A = nullptr; }, rocsparse_status_invalid_pointer},
                {"P", 3, [](args& a) { a.P = nullptr; }, rocsparse_status_invalid_pointer},
                {"spildlt0_stage", 4, [](args& a) { a.spildlt0_stage = static_cast<rocsparse_spildlt0_stage>(-1); }, rocsparse_status_invalid_value},
                {"p_buffer_size_in_bytes", 5, [](args& a) { a.p_buffer_size_in_bytes = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }

        // Every argument of rocsparse_spildlt0_get_output, in API order, except output_size_in_bytes and p_error: the size is checked against
        // the output, and the error descriptor is optional.
        static std::vector<bad_arg_case<get_output_args>> get_output_cases()
        {
            using args = get_output_args;
            return {
                // clang-format off
                {"handle", 0, [](args& a) { a.handle = nullptr; }, rocsparse_status_invalid_handle},
                {"spildlt0_descr", 1, [](args& a) { a.spildlt0_descr = nullptr; }, rocsparse_status_invalid_pointer},
                {"output", 2, [](args& a) { a.spildlt0_output = static_cast<rocsparse_spildlt0_output>(-1); }, rocsparse_status_invalid_value},
                {"data", 3, [](args& a) { a.output = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }

        // Every argument of rocsparse_spildlt0, in API order, except buffer_size_in_bytes and p_error: a size and an optional descriptor.
        static std::vector<bad_arg_case<compute_args>> compute_cases()
        {
            using args = compute_args;
            return {
                // clang-format off
                {"handle", 0, [](args& a) { a.handle = nullptr; }, rocsparse_status_invalid_handle},
                {"spildlt0_descr", 1, [](args& a) { a.spildlt0_descr = nullptr; }, rocsparse_status_invalid_pointer},
                {"A", 2, [](args& a) { a.A = nullptr; }, rocsparse_status_invalid_pointer},
                {"P", 3, [](args& a) { a.P = nullptr; }, rocsparse_status_invalid_pointer},
                {"spildlt0_stage", 4, [](args& a) { a.spildlt0_stage = static_cast<rocsparse_spildlt0_stage>(-1); }, rocsparse_status_invalid_value},
                {"buffer", 6, [](args& a) { a.buffer = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }
    };

    TYPED_TEST_SUITE_P(Spildlt0BadArg);

    // ----- invalid arguments --------------------------------------------------
    TYPED_TEST_P(Spildlt0BadArg, set_input_invalid_argument)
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

    TYPED_TEST_P(Spildlt0BadArg, buffer_size_invalid_argument)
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

    TYPED_TEST_P(Spildlt0BadArg, get_output_invalid_argument)
    {
        for(const auto& c : TestFixture::get_output_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            get_output_args args = this->valid_get_output;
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

    TYPED_TEST_P(Spildlt0BadArg, compute_invalid_argument)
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

    // The size of an input must be the size of its value.
    TYPED_TEST_P(Spildlt0BadArg, set_input_rejects_wrong_sizes)
    {
        rocsparse_spildlt0_descr descr;
        ASSERT_EQ(rocsparse_spildlt0_descr_create(this->local_handle, &descr, nullptr),
                  rocsparse_status_success);
        for(const rocsparse_spildlt0_input input : {rocsparse_spildlt0_input_alg,
                                                    rocsparse_spildlt0_input_analysis_policy,
                                                    rocsparse_spildlt0_input_compute_datatype,
                                                    rocsparse_spildlt0_input_boost_enable,
                                                    rocsparse_spildlt0_input_boost_tolerance,
                                                    rocsparse_spildlt0_input_boost_value,
                                                    rocsparse_spildlt0_input_singularity_tolerance,
                                                    static_cast<rocsparse_spildlt0_input>(7)})
        {
            SCOPED_TRACE(::testing::Message() << "input " << static_cast<int>(input));
            // Every input has a size: 0 is never right.
            EXPECT_EQ(rocsparse_spildlt0_set_input(
                          this->local_handle, descr, input, fake_pointer(), 0, nullptr),
                      rocsparse_status_invalid_value);
        }
        // The singularity tolerance is a double.
        EXPECT_EQ(rocsparse_spildlt0_set_input(this->local_handle,
                                               descr,
                                               rocsparse_spildlt0_input_singularity_tolerance,
                                               fake_pointer(),
                                               sizeof(float),
                                               nullptr),
                  rocsparse_status_invalid_value);
        EXPECT_EQ(rocsparse_spildlt0_descr_destroy(this->local_handle, descr, nullptr),
                  rocsparse_status_success);
    }

    REGISTER_TYPED_TEST_SUITE_P(Spildlt0BadArg,
                                set_input_invalid_argument,
                                buffer_size_invalid_argument,
                                get_output_invalid_argument,
                                compute_invalid_argument,
                                set_input_rejects_wrong_sizes);

    // The pre_checkin prefix lets --gtest_filter=*pre_checkin* select these tests.
    INSTANTIATE_TYPED_TEST_SUITE_P(pre_checkin,
                                   Spildlt0BadArg,
                                   bad_arg_ut::all_index_pair_value_types,
                                   bad_arg_ut::index_pair_value_name);
}
