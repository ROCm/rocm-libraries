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
// Bad-argument unit tests of the generic sum of two sparse matrices, with the symbolic and the numeric phases apart with a CSR matrix:
//
//   rocsparse_spgeam_buffer_size, rocsparse_spgeam, rocsparse_spgeam_buffer_size, rocsparse_spgeam, rocsparse_spgeam_buffer_size, rocsparse_spgeam, rocsparse_spgeam_buffer_size, rocsparse_spgeam
//
// for the index types and precisions of the YAML suite. They replace the bad-argument part of
// clients/testings/testing_spgeam_reuse_csr.cpp, which was driven by the YAML integration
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

    // The arguments of rocsparse_spgeam_buffer_size, in API order.
    struct buffer_size_symbolic_analysis_args
    {
        rocsparse_handle            handle;
        rocsparse_spgeam_descr      descr;
        rocsparse_const_spmat_descr mat_A;
        rocsparse_const_spmat_descr mat_B;
        rocsparse_const_spmat_descr mat_C;
        rocsparse_spgeam_stage      stage;
        size_t*                     buffer_size;
        rocsparse_error*            error;

        rocsparse_status call() const
        {
            return rocsparse_spgeam_buffer_size(
                handle, descr, mat_A, mat_B, mat_C, stage, buffer_size, error);
        }
    };

    // The arguments of rocsparse_spgeam, in API order.
    struct compute_symbolic_analysis_args
    {
        rocsparse_handle            handle;
        rocsparse_spgeam_descr      descr;
        rocsparse_const_spmat_descr mat_A;
        rocsparse_const_spmat_descr mat_B;
        rocsparse_spmat_descr       mat_C;
        rocsparse_spgeam_stage      stage;
        size_t                      buffer_size;
        void*                       temp_buffer;
        rocsparse_error*            error;

        rocsparse_status call() const
        {
            return rocsparse_spgeam(
                handle, descr, mat_A, mat_B, mat_C, stage, buffer_size, temp_buffer, error);
        }
    };

    // The arguments of rocsparse_spgeam_buffer_size, in API order.
    struct buffer_size_symbolic_compute_args
    {
        rocsparse_handle            handle;
        rocsparse_spgeam_descr      descr;
        rocsparse_const_spmat_descr mat_A;
        rocsparse_const_spmat_descr mat_B;
        rocsparse_const_spmat_descr mat_C;
        rocsparse_spgeam_stage      stage;
        size_t*                     buffer_size;
        rocsparse_error*            error;

        rocsparse_status call() const
        {
            return rocsparse_spgeam_buffer_size(
                handle, descr, mat_A, mat_B, mat_C, stage, buffer_size, error);
        }
    };

    // The arguments of rocsparse_spgeam, in API order.
    struct compute_symbolic_compute_args
    {
        rocsparse_handle            handle;
        rocsparse_spgeam_descr      descr;
        rocsparse_const_spmat_descr mat_A;
        rocsparse_const_spmat_descr mat_B;
        rocsparse_spmat_descr       mat_C;
        rocsparse_spgeam_stage      stage;
        size_t                      buffer_size;
        void*                       temp_buffer;
        rocsparse_error*            error;

        rocsparse_status call() const
        {
            return rocsparse_spgeam(
                handle, descr, mat_A, mat_B, mat_C, stage, buffer_size, temp_buffer, error);
        }
    };

    // The arguments of rocsparse_spgeam_buffer_size, in API order.
    struct buffer_size_numeric_analysis_args
    {
        rocsparse_handle            handle;
        rocsparse_spgeam_descr      descr;
        rocsparse_const_spmat_descr mat_A;
        rocsparse_const_spmat_descr mat_B;
        rocsparse_const_spmat_descr mat_C;
        rocsparse_spgeam_stage      stage;
        size_t*                     buffer_size;
        rocsparse_error*            error;

        rocsparse_status call() const
        {
            return rocsparse_spgeam_buffer_size(
                handle, descr, mat_A, mat_B, mat_C, stage, buffer_size, error);
        }
    };

    // The arguments of rocsparse_spgeam, in API order.
    struct compute_numeric_analysis_args
    {
        rocsparse_handle            handle;
        rocsparse_spgeam_descr      descr;
        rocsparse_const_spmat_descr mat_A;
        rocsparse_const_spmat_descr mat_B;
        rocsparse_spmat_descr       mat_C;
        rocsparse_spgeam_stage      stage;
        size_t                      buffer_size;
        void*                       temp_buffer;
        rocsparse_error*            error;

        rocsparse_status call() const
        {
            return rocsparse_spgeam(
                handle, descr, mat_A, mat_B, mat_C, stage, buffer_size, temp_buffer, error);
        }
    };

    // The arguments of rocsparse_spgeam_buffer_size, in API order.
    struct buffer_size_numeric_compute_args
    {
        rocsparse_handle            handle;
        rocsparse_spgeam_descr      descr;
        rocsparse_const_spmat_descr mat_A;
        rocsparse_const_spmat_descr mat_B;
        rocsparse_const_spmat_descr mat_C;
        rocsparse_spgeam_stage      stage;
        size_t*                     buffer_size;
        rocsparse_error*            error;

        rocsparse_status call() const
        {
            return rocsparse_spgeam_buffer_size(
                handle, descr, mat_A, mat_B, mat_C, stage, buffer_size, error);
        }
    };

    // The arguments of rocsparse_spgeam, in API order.
    struct compute_numeric_compute_args
    {
        rocsparse_handle            handle;
        rocsparse_spgeam_descr      descr;
        rocsparse_const_spmat_descr mat_A;
        rocsparse_const_spmat_descr mat_B;
        rocsparse_spmat_descr       mat_C;
        rocsparse_spgeam_stage      stage;
        size_t                      buffer_size;
        void*                       temp_buffer;
        rocsparse_error*            error;

        rocsparse_status call() const
        {
            return rocsparse_spgeam(
                handle, descr, mat_A, mat_B, mat_C, stage, buffer_size, temp_buffer, error);
        }
    };

    template <typename Types>
    class SpgeamReuseCsrBadArg : public ::testing::Test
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
        rocsparse_local_spmat local_B{safe_size,
                                      safe_size,
                                      safe_size,
                                      fake_pointer(),
                                      fake_pointer(),
                                      fake_pointer(),
                                      bad_arg_ut::index_type_of<I>(),
                                      bad_arg_ut::index_type_of<J>(),
                                      rocsparse_index_base_zero,
                                      rocsparse_ut::dt_of<T>()};
        rocsparse_local_spmat local_C{safe_size,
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
        buffer_size_symbolic_analysis_args valid_buffer_size_symbolic_analysis{};
        compute_symbolic_analysis_args     valid_compute_symbolic_analysis{};
        buffer_size_symbolic_compute_args  valid_buffer_size_symbolic_compute{};
        compute_symbolic_compute_args      valid_compute_symbolic_compute{};
        buffer_size_numeric_analysis_args  valid_buffer_size_numeric_analysis{};
        compute_numeric_analysis_args      valid_compute_numeric_analysis{};
        buffer_size_numeric_compute_args   valid_buffer_size_numeric_compute{};
        compute_numeric_compute_args       valid_compute_numeric_compute{};

        void SetUp() override
        {
            valid_buffer_size_symbolic_analysis.handle = local_handle;
            valid_buffer_size_symbolic_analysis.descr  = fake_pointer<rocsparse_spgeam_descr>();
            valid_buffer_size_symbolic_analysis.mat_A  = local_mat;
            valid_buffer_size_symbolic_analysis.mat_B  = local_B;
            valid_buffer_size_symbolic_analysis.mat_C  = local_C;
            valid_buffer_size_symbolic_analysis.stage  = rocsparse_spgeam_stage_symbolic_analysis;
            valid_buffer_size_symbolic_analysis.buffer_size = fake_pointer<size_t*>();
            valid_buffer_size_symbolic_analysis.error       = nullptr;

            valid_compute_symbolic_analysis.handle      = local_handle;
            valid_compute_symbolic_analysis.descr       = fake_pointer<rocsparse_spgeam_descr>();
            valid_compute_symbolic_analysis.mat_A       = local_mat;
            valid_compute_symbolic_analysis.mat_B       = local_B;
            valid_compute_symbolic_analysis.mat_C       = local_C;
            valid_compute_symbolic_analysis.stage       = rocsparse_spgeam_stage_symbolic_analysis;
            valid_compute_symbolic_analysis.buffer_size = 1;
            valid_compute_symbolic_analysis.temp_buffer = fake_pointer();
            valid_compute_symbolic_analysis.error       = nullptr;

            valid_buffer_size_symbolic_compute.handle = local_handle;
            valid_buffer_size_symbolic_compute.descr  = fake_pointer<rocsparse_spgeam_descr>();
            valid_buffer_size_symbolic_compute.mat_A  = local_mat;
            valid_buffer_size_symbolic_compute.mat_B  = local_B;
            valid_buffer_size_symbolic_compute.mat_C  = local_C;
            valid_buffer_size_symbolic_compute.stage  = rocsparse_spgeam_stage_symbolic_compute;
            valid_buffer_size_symbolic_compute.buffer_size = fake_pointer<size_t*>();
            valid_buffer_size_symbolic_compute.error       = nullptr;

            valid_compute_symbolic_compute.handle      = local_handle;
            valid_compute_symbolic_compute.descr       = fake_pointer<rocsparse_spgeam_descr>();
            valid_compute_symbolic_compute.mat_A       = local_mat;
            valid_compute_symbolic_compute.mat_B       = local_B;
            valid_compute_symbolic_compute.mat_C       = local_C;
            valid_compute_symbolic_compute.stage       = rocsparse_spgeam_stage_symbolic_compute;
            valid_compute_symbolic_compute.buffer_size = 1;
            valid_compute_symbolic_compute.temp_buffer = fake_pointer();
            valid_compute_symbolic_compute.error       = nullptr;

            valid_buffer_size_numeric_analysis.handle = local_handle;
            valid_buffer_size_numeric_analysis.descr  = fake_pointer<rocsparse_spgeam_descr>();
            valid_buffer_size_numeric_analysis.mat_A  = local_mat;
            valid_buffer_size_numeric_analysis.mat_B  = local_B;
            valid_buffer_size_numeric_analysis.mat_C  = local_C;
            valid_buffer_size_numeric_analysis.stage  = rocsparse_spgeam_stage_numeric_analysis;
            valid_buffer_size_numeric_analysis.buffer_size = fake_pointer<size_t*>();
            valid_buffer_size_numeric_analysis.error       = nullptr;

            valid_compute_numeric_analysis.handle      = local_handle;
            valid_compute_numeric_analysis.descr       = fake_pointer<rocsparse_spgeam_descr>();
            valid_compute_numeric_analysis.mat_A       = local_mat;
            valid_compute_numeric_analysis.mat_B       = local_B;
            valid_compute_numeric_analysis.mat_C       = local_C;
            valid_compute_numeric_analysis.stage       = rocsparse_spgeam_stage_numeric_analysis;
            valid_compute_numeric_analysis.buffer_size = 1;
            valid_compute_numeric_analysis.temp_buffer = fake_pointer();
            valid_compute_numeric_analysis.error       = nullptr;

            valid_buffer_size_numeric_compute.handle      = local_handle;
            valid_buffer_size_numeric_compute.descr       = fake_pointer<rocsparse_spgeam_descr>();
            valid_buffer_size_numeric_compute.mat_A       = local_mat;
            valid_buffer_size_numeric_compute.mat_B       = local_B;
            valid_buffer_size_numeric_compute.mat_C       = local_C;
            valid_buffer_size_numeric_compute.stage       = rocsparse_spgeam_stage_numeric_compute;
            valid_buffer_size_numeric_compute.buffer_size = fake_pointer<size_t*>();
            valid_buffer_size_numeric_compute.error       = nullptr;

            valid_compute_numeric_compute.handle      = local_handle;
            valid_compute_numeric_compute.descr       = fake_pointer<rocsparse_spgeam_descr>();
            valid_compute_numeric_compute.mat_A       = local_mat;
            valid_compute_numeric_compute.mat_B       = local_B;
            valid_compute_numeric_compute.mat_C       = local_C;
            valid_compute_numeric_compute.stage       = rocsparse_spgeam_stage_numeric_compute;
            valid_compute_numeric_compute.buffer_size = 1;
            valid_compute_numeric_compute.temp_buffer = fake_pointer();
            valid_compute_numeric_compute.error       = nullptr;
        }

        // Every argument of rocsparse_spgeam_buffer_size, in API order, except mat_C and error: mat_C is not needed before the compute stage, and error is an optional descriptor.
        static std::vector<bad_arg_case<buffer_size_symbolic_analysis_args>>
            buffer_size_symbolic_analysis_cases()
        {
            using args = buffer_size_symbolic_analysis_args;
            return {
                // clang-format off
                {"handle", 0, [](args& a) { a.handle = nullptr; }, rocsparse_status_invalid_handle},
                {"descr", 1, [](args& a) { a.descr = nullptr; }, rocsparse_status_invalid_pointer},
                {"mat_A", 2, [](args& a) { a.mat_A = nullptr; }, rocsparse_status_invalid_pointer},
                {"mat_B", 3, [](args& a) { a.mat_B = nullptr; }, rocsparse_status_invalid_pointer},
                {"stage", 5, [](args& a) { a.stage = static_cast<rocsparse_spgeam_stage>(-1); }, rocsparse_status_invalid_value},
                {"buffer_size", 6, [](args& a) { a.buffer_size = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }

        // Every argument of rocsparse_spgeam, in API order, except mat_C, buffer_size and error: mat_C is not needed at an analysis stage, buffer_size is a size
        // (the temp_buffer is required, and validated, only when it is larger than 0), and error is an optional descriptor.
        static std::vector<bad_arg_case<compute_symbolic_analysis_args>>
            compute_symbolic_analysis_cases()
        {
            using args = compute_symbolic_analysis_args;
            return {
                // clang-format off
                {"handle", 0, [](args& a) { a.handle = nullptr; }, rocsparse_status_invalid_handle},
                {"descr", 1, [](args& a) { a.descr = nullptr; }, rocsparse_status_invalid_pointer},
                {"mat_A", 2, [](args& a) { a.mat_A = nullptr; }, rocsparse_status_invalid_pointer},
                {"mat_B", 3, [](args& a) { a.mat_B = nullptr; }, rocsparse_status_invalid_pointer},
                {"stage", 5, [](args& a) { a.stage = static_cast<rocsparse_spgeam_stage>(-1); }, rocsparse_status_invalid_value},
                {"temp_buffer", 7, [](args& a) { a.temp_buffer = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }

        // Every argument of rocsparse_spgeam_buffer_size, in API order, except mat_C and error: mat_C is NOT VALIDATED here for this compute stage, although
        // rocsparse_spgeam validates it, and error is an optional descriptor.
        static std::vector<bad_arg_case<buffer_size_symbolic_compute_args>>
            buffer_size_symbolic_compute_cases()
        {
            using args = buffer_size_symbolic_compute_args;
            return {
                // clang-format off
                {"handle", 0, [](args& a) { a.handle = nullptr; }, rocsparse_status_invalid_handle},
                {"descr", 1, [](args& a) { a.descr = nullptr; }, rocsparse_status_invalid_pointer},
                {"mat_A", 2, [](args& a) { a.mat_A = nullptr; }, rocsparse_status_invalid_pointer},
                {"mat_B", 3, [](args& a) { a.mat_B = nullptr; }, rocsparse_status_invalid_pointer},
                {"stage", 5, [](args& a) { a.stage = static_cast<rocsparse_spgeam_stage>(-1); }, rocsparse_status_invalid_value},
                {"buffer_size", 6, [](args& a) { a.buffer_size = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }

        // Every argument of rocsparse_spgeam, in API order, except buffer_size and error: buffer_size is a size, and error is an optional descriptor.
        static std::vector<bad_arg_case<compute_symbolic_compute_args>>
            compute_symbolic_compute_cases()
        {
            using args = compute_symbolic_compute_args;
            return {
                // clang-format off
                {"handle", 0, [](args& a) { a.handle = nullptr; }, rocsparse_status_invalid_handle},
                {"descr", 1, [](args& a) { a.descr = nullptr; }, rocsparse_status_invalid_pointer},
                {"mat_A", 2, [](args& a) { a.mat_A = nullptr; }, rocsparse_status_invalid_pointer},
                {"mat_B", 3, [](args& a) { a.mat_B = nullptr; }, rocsparse_status_invalid_pointer},
                {"mat_C", 4, [](args& a) { a.mat_C = nullptr; }, rocsparse_status_invalid_pointer},
                {"stage", 5, [](args& a) { a.stage = static_cast<rocsparse_spgeam_stage>(-1); }, rocsparse_status_invalid_value},
                {"temp_buffer", 7, [](args& a) { a.temp_buffer = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }

        // Every argument of rocsparse_spgeam_buffer_size, in API order, except mat_C and error: mat_C is not needed before the compute stage, and error is an optional descriptor.
        static std::vector<bad_arg_case<buffer_size_numeric_analysis_args>>
            buffer_size_numeric_analysis_cases()
        {
            using args = buffer_size_numeric_analysis_args;
            return {
                // clang-format off
                {"handle", 0, [](args& a) { a.handle = nullptr; }, rocsparse_status_invalid_handle},
                {"descr", 1, [](args& a) { a.descr = nullptr; }, rocsparse_status_invalid_pointer},
                {"mat_A", 2, [](args& a) { a.mat_A = nullptr; }, rocsparse_status_invalid_pointer},
                {"mat_B", 3, [](args& a) { a.mat_B = nullptr; }, rocsparse_status_invalid_pointer},
                {"stage", 5, [](args& a) { a.stage = static_cast<rocsparse_spgeam_stage>(-1); }, rocsparse_status_invalid_value},
                {"buffer_size", 6, [](args& a) { a.buffer_size = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }

        // Every argument of rocsparse_spgeam, in API order, except mat_C, buffer_size and error: mat_C is not needed at an analysis stage, buffer_size is a size
        // (the temp_buffer is required, and validated, only when it is larger than 0), and error is an optional descriptor.
        static std::vector<bad_arg_case<compute_numeric_analysis_args>>
            compute_numeric_analysis_cases()
        {
            using args = compute_numeric_analysis_args;
            return {
                // clang-format off
                {"handle", 0, [](args& a) { a.handle = nullptr; }, rocsparse_status_invalid_handle},
                {"descr", 1, [](args& a) { a.descr = nullptr; }, rocsparse_status_invalid_pointer},
                {"mat_A", 2, [](args& a) { a.mat_A = nullptr; }, rocsparse_status_invalid_pointer},
                {"mat_B", 3, [](args& a) { a.mat_B = nullptr; }, rocsparse_status_invalid_pointer},
                {"stage", 5, [](args& a) { a.stage = static_cast<rocsparse_spgeam_stage>(-1); }, rocsparse_status_invalid_value},
                {"temp_buffer", 7, [](args& a) { a.temp_buffer = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }

        // Every argument of rocsparse_spgeam_buffer_size, in API order, except mat_C and error: mat_C is NOT VALIDATED here for this compute stage, although
        // rocsparse_spgeam validates it, and error is an optional descriptor.
        static std::vector<bad_arg_case<buffer_size_numeric_compute_args>>
            buffer_size_numeric_compute_cases()
        {
            using args = buffer_size_numeric_compute_args;
            return {
                // clang-format off
                {"handle", 0, [](args& a) { a.handle = nullptr; }, rocsparse_status_invalid_handle},
                {"descr", 1, [](args& a) { a.descr = nullptr; }, rocsparse_status_invalid_pointer},
                {"mat_A", 2, [](args& a) { a.mat_A = nullptr; }, rocsparse_status_invalid_pointer},
                {"mat_B", 3, [](args& a) { a.mat_B = nullptr; }, rocsparse_status_invalid_pointer},
                {"stage", 5, [](args& a) { a.stage = static_cast<rocsparse_spgeam_stage>(-1); }, rocsparse_status_invalid_value},
                {"buffer_size", 6, [](args& a) { a.buffer_size = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }

        // Every argument of rocsparse_spgeam, in API order, except buffer_size and error: buffer_size is a size, and error is an optional descriptor.
        static std::vector<bad_arg_case<compute_numeric_compute_args>>
            compute_numeric_compute_cases()
        {
            using args = compute_numeric_compute_args;
            return {
                // clang-format off
                {"handle", 0, [](args& a) { a.handle = nullptr; }, rocsparse_status_invalid_handle},
                {"descr", 1, [](args& a) { a.descr = nullptr; }, rocsparse_status_invalid_pointer},
                {"mat_A", 2, [](args& a) { a.mat_A = nullptr; }, rocsparse_status_invalid_pointer},
                {"mat_B", 3, [](args& a) { a.mat_B = nullptr; }, rocsparse_status_invalid_pointer},
                {"mat_C", 4, [](args& a) { a.mat_C = nullptr; }, rocsparse_status_invalid_pointer},
                {"stage", 5, [](args& a) { a.stage = static_cast<rocsparse_spgeam_stage>(-1); }, rocsparse_status_invalid_value},
                {"temp_buffer", 7, [](args& a) { a.temp_buffer = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }
    };

    TYPED_TEST_SUITE_P(SpgeamReuseCsrBadArg);

    // ----- invalid arguments --------------------------------------------------
    TYPED_TEST_P(SpgeamReuseCsrBadArg, buffer_size_symbolic_analysis_invalid_argument)
    {
        for(const auto& c : TestFixture::buffer_size_symbolic_analysis_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            buffer_size_symbolic_analysis_args args = this->valid_buffer_size_symbolic_analysis;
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

    TYPED_TEST_P(SpgeamReuseCsrBadArg, compute_symbolic_analysis_invalid_argument)
    {
        for(const auto& c : TestFixture::compute_symbolic_analysis_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            compute_symbolic_analysis_args args = this->valid_compute_symbolic_analysis;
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

    TYPED_TEST_P(SpgeamReuseCsrBadArg, buffer_size_symbolic_compute_invalid_argument)
    {
        for(const auto& c : TestFixture::buffer_size_symbolic_compute_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            buffer_size_symbolic_compute_args args = this->valid_buffer_size_symbolic_compute;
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

    TYPED_TEST_P(SpgeamReuseCsrBadArg, compute_symbolic_compute_invalid_argument)
    {
        for(const auto& c : TestFixture::compute_symbolic_compute_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            compute_symbolic_compute_args args = this->valid_compute_symbolic_compute;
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

    TYPED_TEST_P(SpgeamReuseCsrBadArg, buffer_size_numeric_analysis_invalid_argument)
    {
        for(const auto& c : TestFixture::buffer_size_numeric_analysis_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            buffer_size_numeric_analysis_args args = this->valid_buffer_size_numeric_analysis;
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

    TYPED_TEST_P(SpgeamReuseCsrBadArg, compute_numeric_analysis_invalid_argument)
    {
        for(const auto& c : TestFixture::compute_numeric_analysis_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            compute_numeric_analysis_args args = this->valid_compute_numeric_analysis;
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

    TYPED_TEST_P(SpgeamReuseCsrBadArg, buffer_size_numeric_compute_invalid_argument)
    {
        for(const auto& c : TestFixture::buffer_size_numeric_compute_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            buffer_size_numeric_compute_args args = this->valid_buffer_size_numeric_compute;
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

    TYPED_TEST_P(SpgeamReuseCsrBadArg, compute_numeric_compute_invalid_argument)
    {
        for(const auto& c : TestFixture::compute_numeric_compute_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            compute_numeric_compute_args args = this->valid_compute_numeric_compute;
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

    REGISTER_TYPED_TEST_SUITE_P(SpgeamReuseCsrBadArg,
                                buffer_size_symbolic_analysis_invalid_argument,
                                compute_symbolic_analysis_invalid_argument,
                                buffer_size_symbolic_compute_invalid_argument,
                                compute_symbolic_compute_invalid_argument,
                                buffer_size_numeric_analysis_invalid_argument,
                                compute_numeric_analysis_invalid_argument,
                                buffer_size_numeric_compute_invalid_argument,
                                compute_numeric_compute_invalid_argument);

    // The pre_checkin prefix is kept from when these tests lived in rocsparse-test,
    // so existing --gtest_filter=*pre_checkin* patterns still select them.
    INSTANTIATE_TYPED_TEST_SUITE_P(pre_checkin,
                                   SpgeamReuseCsrBadArg,
                                   bad_arg_ut::all_index_pair_value_types,
                                   bad_arg_ut::index_pair_value_name);
}
