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
// Bad-argument unit tests of the sampled dense-dense matrix product with a CSC matrix:
//
//   rocsparse_sddmm_buffer_size, rocsparse_sddmm_preprocess, rocsparse_sddmm
//
// for the index types and precisions of the YAML suite. They replace the bad-argument part of
// clients/testings/testing_sddmm.cpp, which was driven by the YAML integration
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

    // The arguments of rocsparse_sddmm_buffer_size, in API order.
    struct buffer_size_args
    {
        rocsparse_handle            handle;
        rocsparse_operation         trans_A;
        rocsparse_operation         trans_B;
        const void*                 alpha;
        rocsparse_const_dnmat_descr mat_A;
        rocsparse_const_dnmat_descr mat_B;
        const void*                 beta;
        rocsparse_spmat_descr       mat_C;
        rocsparse_datatype          compute_type;
        rocsparse_sddmm_alg         alg;
        size_t*                     buffer_size;

        rocsparse_status call() const
        {
            return rocsparse_sddmm_buffer_size(handle,
                                               trans_A,
                                               trans_B,
                                               alpha,
                                               mat_A,
                                               mat_B,
                                               beta,
                                               mat_C,
                                               compute_type,
                                               alg,
                                               buffer_size);
        }
    };

    // The arguments of rocsparse_sddmm_preprocess, in API order.
    struct preprocess_args
    {
        rocsparse_handle            handle;
        rocsparse_operation         trans_A;
        rocsparse_operation         trans_B;
        const void*                 alpha;
        rocsparse_const_dnmat_descr mat_A;
        rocsparse_const_dnmat_descr mat_B;
        const void*                 beta;
        rocsparse_spmat_descr       mat_C;
        rocsparse_datatype          compute_type;
        rocsparse_sddmm_alg         alg;
        void*                       temp_buffer;

        rocsparse_status call() const
        {
            return rocsparse_sddmm_preprocess(handle,
                                              trans_A,
                                              trans_B,
                                              alpha,
                                              mat_A,
                                              mat_B,
                                              beta,
                                              mat_C,
                                              compute_type,
                                              alg,
                                              temp_buffer);
        }
    };

    // The arguments of rocsparse_sddmm, in API order.
    struct compute_args
    {
        rocsparse_handle            handle;
        rocsparse_operation         trans_A;
        rocsparse_operation         trans_B;
        const void*                 alpha;
        rocsparse_const_dnmat_descr mat_A;
        rocsparse_const_dnmat_descr mat_B;
        const void*                 beta;
        rocsparse_spmat_descr       mat_C;
        rocsparse_datatype          compute_type;
        rocsparse_sddmm_alg         alg;
        void*                       temp_buffer;

        rocsparse_status call() const
        {
            return rocsparse_sddmm(handle,
                                   trans_A,
                                   trans_B,
                                   alpha,
                                   mat_A,
                                   mat_B,
                                   beta,
                                   mat_C,
                                   compute_type,
                                   alg,
                                   temp_buffer);
        }
    };

    template <typename Types>
    class SddmmCscBadArg : public ::testing::Test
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
                                        fake_pointer(),
                                        fake_pointer(),
                                        fake_pointer(),
                                        bad_arg_ut::index_type_of<I>(),
                                        bad_arg_ut::index_type_of<J>(),
                                        rocsparse_index_base_zero,
                                        rocsparse_ut::dt_of<T>(),
                                        true};
        rocsparse_local_dnmat local_A{safe_size,
                                      safe_size,
                                      safe_size,
                                      fake_pointer(),
                                      rocsparse_ut::dt_of<T>(),
                                      rocsparse_order_column};
        rocsparse_local_dnmat local_B{safe_size,
                                      safe_size,
                                      safe_size,
                                      fake_pointer(),
                                      rocsparse_ut::dt_of<T>(),
                                      rocsparse_order_column};

        // Arguments that pass validation, one set per phase.
        buffer_size_args valid_buffer_size{};
        preprocess_args  valid_preprocess{};
        compute_args     valid_compute{};

        void SetUp() override
        {
            valid_buffer_size.handle       = local_handle;
            valid_buffer_size.trans_A      = rocsparse_operation_none;
            valid_buffer_size.trans_B      = rocsparse_operation_none;
            valid_buffer_size.alpha        = &h_alpha;
            valid_buffer_size.mat_A        = local_A;
            valid_buffer_size.mat_B        = local_B;
            valid_buffer_size.beta         = &h_beta;
            valid_buffer_size.mat_C        = local_mat;
            valid_buffer_size.compute_type = rocsparse_ut::dt_of<T>();
            valid_buffer_size.alg          = rocsparse_sddmm_alg_default;
            valid_buffer_size.buffer_size  = fake_pointer<size_t*>();

            valid_preprocess.handle       = local_handle;
            valid_preprocess.trans_A      = rocsparse_operation_none;
            valid_preprocess.trans_B      = rocsparse_operation_none;
            valid_preprocess.alpha        = &h_alpha;
            valid_preprocess.mat_A        = local_A;
            valid_preprocess.mat_B        = local_B;
            valid_preprocess.beta         = &h_beta;
            valid_preprocess.mat_C        = local_mat;
            valid_preprocess.compute_type = rocsparse_ut::dt_of<T>();
            valid_preprocess.alg          = rocsparse_sddmm_alg_default;
            valid_preprocess.temp_buffer  = fake_pointer();

            valid_compute.handle       = local_handle;
            valid_compute.trans_A      = rocsparse_operation_none;
            valid_compute.trans_B      = rocsparse_operation_none;
            valid_compute.alpha        = &h_alpha;
            valid_compute.mat_A        = local_A;
            valid_compute.mat_B        = local_B;
            valid_compute.beta         = &h_beta;
            valid_compute.mat_C        = local_mat;
            valid_compute.compute_type = rocsparse_ut::dt_of<T>();
            valid_compute.alg          = rocsparse_sddmm_alg_default;
            valid_compute.temp_buffer  = fake_pointer();
        }

        // Every argument of rocsparse_sddmm_buffer_size, in API order.
        static std::vector<bad_arg_case<buffer_size_args>> buffer_size_cases()
        {
            using args = buffer_size_args;
            return {
                // clang-format off
                {"handle", 0, [](args& a) { a.handle = nullptr; }, rocsparse_status_invalid_handle},
                {"trans_A", 1, [](args& a) { a.trans_A = static_cast<rocsparse_operation>(-1); }, rocsparse_status_invalid_value},
                {"trans_B", 2, [](args& a) { a.trans_B = static_cast<rocsparse_operation>(-1); }, rocsparse_status_invalid_value},
                {"alpha", 3, [](args& a) { a.alpha = nullptr; }, rocsparse_status_invalid_pointer},
                {"mat_A", 4, [](args& a) { a.mat_A = nullptr; }, rocsparse_status_invalid_pointer},
                {"mat_B", 5, [](args& a) { a.mat_B = nullptr; }, rocsparse_status_invalid_pointer},
                {"beta", 6, [](args& a) { a.beta = nullptr; }, rocsparse_status_invalid_pointer},
                {"mat_C", 7, [](args& a) { a.mat_C = nullptr; }, rocsparse_status_invalid_pointer},
                {"compute_type", 8, [](args& a) { a.compute_type = static_cast<rocsparse_datatype>(-1); }, rocsparse_status_invalid_value},
                {"alg", 9, [](args& a) { a.alg = static_cast<rocsparse_sddmm_alg>(-1); }, rocsparse_status_invalid_value},
                {"buffer_size", 10, [](args& a) { a.buffer_size = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }

        // Every argument of rocsparse_sddmm_preprocess, in API order, except temp_buffer: it is not used by the preprocessing.
        static std::vector<bad_arg_case<preprocess_args>> preprocess_cases()
        {
            using args = preprocess_args;
            return {
                // clang-format off
                {"handle", 0, [](args& a) { a.handle = nullptr; }, rocsparse_status_invalid_handle},
                {"trans_A", 1, [](args& a) { a.trans_A = static_cast<rocsparse_operation>(-1); }, rocsparse_status_invalid_value},
                {"trans_B", 2, [](args& a) { a.trans_B = static_cast<rocsparse_operation>(-1); }, rocsparse_status_invalid_value},
                {"alpha", 3, [](args& a) { a.alpha = nullptr; }, rocsparse_status_invalid_pointer},
                {"mat_A", 4, [](args& a) { a.mat_A = nullptr; }, rocsparse_status_invalid_pointer},
                {"mat_B", 5, [](args& a) { a.mat_B = nullptr; }, rocsparse_status_invalid_pointer},
                {"beta", 6, [](args& a) { a.beta = nullptr; }, rocsparse_status_invalid_pointer},
                {"mat_C", 7, [](args& a) { a.mat_C = nullptr; }, rocsparse_status_invalid_pointer},
                {"compute_type", 8, [](args& a) { a.compute_type = static_cast<rocsparse_datatype>(-1); }, rocsparse_status_invalid_value},
                {"alg", 9, [](args& a) { a.alg = static_cast<rocsparse_sddmm_alg>(-1); }, rocsparse_status_invalid_value},
                // clang-format on
            };
        }

        // Every argument of rocsparse_sddmm, in API order, except temp_buffer: only the dense algorithm needs it, see dense_algorithm_requires_temp_buffer.
        static std::vector<bad_arg_case<compute_args>> compute_cases()
        {
            using args = compute_args;
            return {
                // clang-format off
                {"handle", 0, [](args& a) { a.handle = nullptr; }, rocsparse_status_invalid_handle},
                {"trans_A", 1, [](args& a) { a.trans_A = static_cast<rocsparse_operation>(-1); }, rocsparse_status_invalid_value},
                {"trans_B", 2, [](args& a) { a.trans_B = static_cast<rocsparse_operation>(-1); }, rocsparse_status_invalid_value},
                {"alpha", 3, [](args& a) { a.alpha = nullptr; }, rocsparse_status_invalid_pointer},
                {"mat_A", 4, [](args& a) { a.mat_A = nullptr; }, rocsparse_status_invalid_pointer},
                {"mat_B", 5, [](args& a) { a.mat_B = nullptr; }, rocsparse_status_invalid_pointer},
                {"beta", 6, [](args& a) { a.beta = nullptr; }, rocsparse_status_invalid_pointer},
                {"mat_C", 7, [](args& a) { a.mat_C = nullptr; }, rocsparse_status_invalid_pointer},
                {"compute_type", 8, [](args& a) { a.compute_type = static_cast<rocsparse_datatype>(-1); }, rocsparse_status_invalid_value},
                {"alg", 9, [](args& a) { a.alg = static_cast<rocsparse_sddmm_alg>(-1); }, rocsparse_status_invalid_value},
                // clang-format on
            };
        }
    };

    TYPED_TEST_SUITE_P(SddmmCscBadArg);

    // ----- invalid arguments --------------------------------------------------
    TYPED_TEST_P(SddmmCscBadArg, buffer_size_invalid_argument)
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

    TYPED_TEST_P(SddmmCscBadArg, preprocess_invalid_argument)
    {
        for(const auto& c : TestFixture::preprocess_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            preprocess_args args = this->valid_preprocess;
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

    TYPED_TEST_P(SddmmCscBadArg, compute_invalid_argument)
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

    // The routine does not support the conjugate transpose of A or B.
    TYPED_TEST_P(SddmmCscBadArg, reject_conjugate_transpose)
    {
        for(const char* member : {"trans_A", "trans_B"})
        {
            SCOPED_TRACE(member);
            const bool is_A  = (member[6] == 'A');
            const int  index = is_A ? 1 : 2;
            {
                auto args                            = this->valid_buffer_size;
                (is_A ? args.trans_A : args.trans_B) = rocsparse_operation_conjugate_transpose;
                bad_arg_ut::bad_arg_recorder recorder;
                const rocsparse_status       status = args.call();
                ASSERT_EQ(status, rocsparse_status_not_implemented)
                    << "returned " << rocsparse_get_status_name(status);
                ASSERT_EQ(recorder.name(), member);
                ASSERT_EQ(recorder.index(), index);
            }
            {
                auto args                            = this->valid_preprocess;
                (is_A ? args.trans_A : args.trans_B) = rocsparse_operation_conjugate_transpose;
                bad_arg_ut::bad_arg_recorder recorder;
                const rocsparse_status       status = args.call();
                ASSERT_EQ(status, rocsparse_status_not_implemented)
                    << "returned " << rocsparse_get_status_name(status);
                ASSERT_EQ(recorder.name(), member);
                ASSERT_EQ(recorder.index(), index);
            }
            {
                auto args                            = this->valid_compute;
                (is_A ? args.trans_A : args.trans_B) = rocsparse_operation_conjugate_transpose;
                bad_arg_ut::bad_arg_recorder recorder;
                const rocsparse_status       status = args.call();
                ASSERT_EQ(status, rocsparse_status_not_implemented)
                    << "returned " << rocsparse_get_status_name(status);
                ASSERT_EQ(recorder.name(), member);
                ASSERT_EQ(recorder.index(), index);
            }
        }
    }

    // Only the deprecated dense algorithm needs a buffer: with the default algorithm the buffer is not used.
    TYPED_TEST_P(SddmmCscBadArg, dense_algorithm_requires_temp_buffer)
    {
        auto args        = this->valid_compute;
        args.alg         = rocsparse_sddmm_alg_dense;
        args.temp_buffer = nullptr;
        bad_arg_ut::bad_arg_recorder recorder;
        const rocsparse_status       status = args.call();
        ASSERT_EQ(status, rocsparse_status_invalid_pointer)
            << "returned " << rocsparse_get_status_name(status);
        ASSERT_EQ(recorder.name(), "temp_buffer");
        ASSERT_EQ(recorder.index(), 10);
    }

    // The preprocessing does not use the buffer, whatever the algorithm, so a missing
    // buffer is accepted. It does no work, so the arguments can be fake addresses.
    TYPED_TEST_P(SddmmCscBadArg, preprocess_accepts_missing_temp_buffer)
    {
        for(const rocsparse_sddmm_alg alg :
            {rocsparse_sddmm_alg_default, rocsparse_sddmm_alg_dense})
        {
            SCOPED_TRACE(::testing::Message() << "algorithm " << static_cast<int>(alg));
            auto args                     = this->valid_preprocess;
            args.alg                      = alg;
            args.temp_buffer              = nullptr;
            const rocsparse_status status = args.call();
            ASSERT_EQ(status, rocsparse_status_success)
                << "returned " << rocsparse_get_status_name(status);
        }
    }

    // The dense algorithm only needs its buffer to hold C, so with no nonzeros in C a
    // missing buffer is accepted (see dense_algorithm_requires_temp_buffer for the other
    // side). The call returns before reaching any kernel.
    TYPED_TEST_P(SddmmCscBadArg, compute_accepts_missing_temp_buffer_without_nonzeros)
    {
        rocsparse_local_spmat empty_mat{TestFixture::safe_size,
                                        TestFixture::safe_size,
                                        0,
                                        fake_pointer(),
                                        fake_pointer(),
                                        fake_pointer(),
                                        bad_arg_ut::index_type_of<typename TestFixture::I>(),
                                        bad_arg_ut::index_type_of<typename TestFixture::J>(),
                                        rocsparse_index_base_zero,
                                        rocsparse_ut::dt_of<typename TestFixture::T>(),
                                        true};
        for(const rocsparse_sddmm_alg alg :
            {rocsparse_sddmm_alg_default, rocsparse_sddmm_alg_dense})
        {
            SCOPED_TRACE(::testing::Message() << "algorithm " << static_cast<int>(alg));
            auto args                     = this->valid_compute;
            args.mat_C                    = empty_mat;
            args.alg                      = alg;
            args.temp_buffer              = nullptr;
            const rocsparse_status status = args.call();
            ASSERT_EQ(status, rocsparse_status_success)
                << "returned " << rocsparse_get_status_name(status);
        }
    }

    REGISTER_TYPED_TEST_SUITE_P(SddmmCscBadArg,
                                buffer_size_invalid_argument,
                                preprocess_invalid_argument,
                                compute_invalid_argument,
                                reject_conjugate_transpose,
                                dense_algorithm_requires_temp_buffer,
                                preprocess_accepts_missing_temp_buffer,
                                compute_accepts_missing_temp_buffer_without_nonzeros);

    // The pre_checkin prefix is kept from when these tests lived in rocsparse-test,
    // so existing --gtest_filter=*pre_checkin* patterns still select them.
    INSTANTIATE_TYPED_TEST_SUITE_P(pre_checkin,
                                   SddmmCscBadArg,
                                   bad_arg_ut::all_index_pair_value_types,
                                   bad_arg_ut::index_pair_value_name);
}
