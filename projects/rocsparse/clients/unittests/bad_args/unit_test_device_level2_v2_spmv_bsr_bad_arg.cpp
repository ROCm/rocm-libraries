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
// Bad-argument unit tests of the sparse matrix vector product (v2 interface) with a BSR matrix:
//
//   rocsparse_v2_spmv_buffer_size, rocsparse_v2_spmv
//
// for the index types and precisions of the YAML suite. They replace the bad-argument part of
// clients/testings/testing_v2_spmv_bsr.cpp, which was driven by the YAML integration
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

    // The arguments of rocsparse_v2_spmv_buffer_size, in API order.
    struct buffer_size_args
    {
        rocsparse_handle            handle;
        rocsparse_spmv_descr        descr;
        rocsparse_const_spmat_descr mat;
        rocsparse_const_dnvec_descr x;
        rocsparse_const_dnvec_descr y;
        rocsparse_v2_spmv_stage     stage;
        size_t*                     buffer_size_in_bytes;
        rocsparse_error*            p_error;

        rocsparse_status call() const
        {
            return rocsparse_v2_spmv_buffer_size(
                handle, descr, mat, x, y, stage, buffer_size_in_bytes, p_error);
        }
    };

    // The arguments of rocsparse_v2_spmv, in API order.
    struct compute_args
    {
        rocsparse_handle            handle;
        rocsparse_spmv_descr        descr;
        const void*                 alpha;
        rocsparse_const_spmat_descr mat;
        rocsparse_const_dnvec_descr x;
        const void*                 beta;
        rocsparse_dnvec_descr       y;
        rocsparse_v2_spmv_stage     stage;
        size_t                      buffer_size_in_bytes;
        void*                       buffer;
        rocsparse_error*            p_error;

        rocsparse_status call() const
        {
            return rocsparse_v2_spmv(handle,
                                     descr,
                                     alpha,
                                     mat,
                                     x,
                                     beta,
                                     y,
                                     stage,
                                     buffer_size_in_bytes,
                                     buffer,
                                     p_error);
        }
    };

    template <typename Types>
    class V2SpmvBsrBadArg : public ::testing::Test
    {
    protected:
        using I = typename Types::index_ptr;
        using J = typename Types::index_col;
        using T = typename Types::value;

        static constexpr int64_t safe_size = 100;

        // Created first, so it is destroyed after the descriptors that use it. A
        // failed creation throws, and gtest reports it as a failure of this test.
        rocsparse_local_handle local_handle;

        // Host pointer mode (the default): the scalars are read on the host.
        T h_alpha = static_cast<T>(1);
        T h_beta  = static_cast<T>(1);

        // Each descriptor is destroyed before the handle, as they are declared after it.
        rocsparse_local_spmat local_mat{safe_size,
                                        safe_size,
                                        safe_size,
                                        rocsparse_direction_row,
                                        safe_size,
                                        fake_pointer(),
                                        fake_pointer(),
                                        fake_pointer(),
                                        bad_arg_ut::index_type_of<I>(),
                                        bad_arg_ut::index_type_of<J>(),
                                        rocsparse_index_base_zero,
                                        rocsparse_ut::dt_of<T>(),
                                        rocsparse_format_bsr};
        rocsparse_local_dnvec local_x{safe_size, fake_pointer(), rocsparse_ut::dt_of<T>()};
        rocsparse_local_dnvec local_y{safe_size, fake_pointer(), rocsparse_ut::dt_of<T>()};

        // Arguments that pass validation, one set per phase.
        buffer_size_args valid_buffer_size{};
        compute_args     valid_compute{};

        void SetUp() override
        {
            valid_buffer_size.handle               = local_handle;
            valid_buffer_size.descr                = fake_pointer<rocsparse_spmv_descr>();
            valid_buffer_size.mat                  = local_mat;
            valid_buffer_size.x                    = local_x;
            valid_buffer_size.y                    = local_y;
            valid_buffer_size.stage                = rocsparse_v2_spmv_stage_analysis;
            valid_buffer_size.buffer_size_in_bytes = fake_pointer<size_t*>();
            valid_buffer_size.p_error              = nullptr;

            valid_compute.handle               = local_handle;
            valid_compute.descr                = fake_pointer<rocsparse_spmv_descr>();
            valid_compute.alpha                = &h_alpha;
            valid_compute.mat                  = local_mat;
            valid_compute.x                    = local_x;
            valid_compute.beta                 = &h_beta;
            valid_compute.y                    = local_y;
            valid_compute.stage                = rocsparse_v2_spmv_stage_analysis;
            valid_compute.buffer_size_in_bytes = 10;
            valid_compute.buffer               = fake_pointer();
            valid_compute.p_error              = nullptr;
        }

        // Every argument of rocsparse_v2_spmv_buffer_size, in API order, except p_error: the error descriptor is optional.
        static std::vector<bad_arg_case<buffer_size_args>> buffer_size_cases()
        {
            using args = buffer_size_args;
            return {
                // clang-format off
                {"handle", 0, [](args& a) { a.handle = nullptr; }, rocsparse_status_invalid_handle},
                {"descr", 1, [](args& a) { a.descr = nullptr; }, rocsparse_status_invalid_pointer},
                {"mat", 2, [](args& a) { a.mat = nullptr; }, rocsparse_status_invalid_pointer},
                {"x", 3, [](args& a) { a.x = nullptr; }, rocsparse_status_invalid_pointer},
                {"y", 4, [](args& a) { a.y = nullptr; }, rocsparse_status_invalid_pointer},
                {"stage", 5, [](args& a) { a.stage = static_cast<rocsparse_v2_spmv_stage>(-1); }, rocsparse_status_invalid_value},
                {"buffer_size_in_bytes", 6, [](args& a) { a.buffer_size_in_bytes = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }

        // Every argument of rocsparse_v2_spmv, in API order, except p_error: the error descriptor is optional.
        // The size of the buffer must be 0 exactly when there is no buffer.
        static std::vector<bad_arg_case<compute_args>> compute_cases()
        {
            using args = compute_args;
            return {
                // clang-format off
                {"handle", 0, [](args& a) { a.handle = nullptr; }, rocsparse_status_invalid_handle},
                {"descr", 1, [](args& a) { a.descr = nullptr; }, rocsparse_status_invalid_pointer},
                {"alpha", 2, [](args& a) { a.alpha = nullptr; }, rocsparse_status_invalid_pointer},
                {"mat", 3, [](args& a) { a.mat = nullptr; }, rocsparse_status_invalid_pointer},
                {"x", 4, [](args& a) { a.x = nullptr; }, rocsparse_status_invalid_pointer},
                {"beta", 5, [](args& a) { a.beta = nullptr; }, rocsparse_status_invalid_pointer},
                {"y", 6, [](args& a) { a.y = nullptr; }, rocsparse_status_invalid_pointer},
                {"stage", 7, [](args& a) { a.stage = static_cast<rocsparse_v2_spmv_stage>(-1); }, rocsparse_status_invalid_value},
                {"buffer_size_in_bytes", 8, [](args& a) { a.buffer_size_in_bytes = 0; }, rocsparse_status_invalid_size},
                {"buffer", 9, [](args& a) { a.buffer = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }
    };

    TYPED_TEST_SUITE_P(V2SpmvBsrBadArg);

    // ----- invalid arguments --------------------------------------------------
    TYPED_TEST_P(V2SpmvBsrBadArg, buffer_size_invalid_argument)
    {
        for(const auto& c : TestFixture::buffer_size_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            buffer_size_args args = this->valid_buffer_size;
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

    TYPED_TEST_P(V2SpmvBsrBadArg, compute_invalid_argument)
    {
        for(const auto& c : TestFixture::compute_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            compute_args args = this->valid_compute;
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

    REGISTER_TYPED_TEST_SUITE_P(V2SpmvBsrBadArg,
                                buffer_size_invalid_argument,
                                compute_invalid_argument);

    // The pre_checkin prefix is kept from when these tests lived in rocsparse-test,
    // so existing --gtest_filter=*pre_checkin* patterns still select them.
    INSTANTIATE_TYPED_TEST_SUITE_P(pre_checkin,
                                   V2SpmvBsrBadArg,
                                   bad_arg_ut::all_index_pair_value_types,
                                   bad_arg_ut::index_pair_value_name);
}
