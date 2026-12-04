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
// Bad-argument unit tests of the generic product of two BSR matrices with a BSR matrix:
//
//   rocsparse_spgemm, rocsparse_spgemm, rocsparse_spgemm, rocsparse_spgemm
//
// for the index types and precisions of the YAML suite. They replace the bad-argument part of
// clients/testings/testing_spgemm_bsr.cpp, which was driven by the YAML integration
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

    // The arguments of rocsparse_spgemm, in API order.
    struct neither_args
    {
        rocsparse_handle            handle;
        rocsparse_operation         trans_A;
        rocsparse_operation         trans_B;
        const void*                 alpha;
        rocsparse_const_spmat_descr A;
        rocsparse_const_spmat_descr B;
        const void*                 beta;
        rocsparse_const_spmat_descr D;
        rocsparse_spmat_descr       C;
        rocsparse_datatype          compute_type;
        rocsparse_spgemm_alg        alg;
        rocsparse_spgemm_stage      stage;
        size_t*                     buffer_size;
        void*                       temp_buffer;

        rocsparse_status call() const
        {
            return rocsparse_spgemm(handle,
                                    trans_A,
                                    trans_B,
                                    alpha,
                                    A,
                                    B,
                                    beta,
                                    D,
                                    C,
                                    compute_type,
                                    alg,
                                    stage,
                                    buffer_size,
                                    temp_buffer);
        }
    };

    // The arguments of rocsparse_spgemm, in API order.
    struct product_args
    {
        rocsparse_handle            handle;
        rocsparse_operation         trans_A;
        rocsparse_operation         trans_B;
        const void*                 alpha;
        rocsparse_const_spmat_descr A;
        rocsparse_const_spmat_descr B;
        const void*                 beta;
        rocsparse_const_spmat_descr D;
        rocsparse_spmat_descr       C;
        rocsparse_datatype          compute_type;
        rocsparse_spgemm_alg        alg;
        rocsparse_spgemm_stage      stage;
        size_t*                     buffer_size;
        void*                       temp_buffer;

        rocsparse_status call() const
        {
            return rocsparse_spgemm(handle,
                                    trans_A,
                                    trans_B,
                                    alpha,
                                    A,
                                    B,
                                    beta,
                                    D,
                                    C,
                                    compute_type,
                                    alg,
                                    stage,
                                    buffer_size,
                                    temp_buffer);
        }
    };

    // The arguments of rocsparse_spgemm, in API order.
    struct addend_args
    {
        rocsparse_handle            handle;
        rocsparse_operation         trans_A;
        rocsparse_operation         trans_B;
        const void*                 alpha;
        rocsparse_const_spmat_descr A;
        rocsparse_const_spmat_descr B;
        const void*                 beta;
        rocsparse_const_spmat_descr D;
        rocsparse_spmat_descr       C;
        rocsparse_datatype          compute_type;
        rocsparse_spgemm_alg        alg;
        rocsparse_spgemm_stage      stage;
        size_t*                     buffer_size;
        void*                       temp_buffer;

        rocsparse_status call() const
        {
            return rocsparse_spgemm(handle,
                                    trans_A,
                                    trans_B,
                                    alpha,
                                    A,
                                    B,
                                    beta,
                                    D,
                                    C,
                                    compute_type,
                                    alg,
                                    stage,
                                    buffer_size,
                                    temp_buffer);
        }
    };

    // The arguments of rocsparse_spgemm, in API order.
    struct both_args
    {
        rocsparse_handle            handle;
        rocsparse_operation         trans_A;
        rocsparse_operation         trans_B;
        const void*                 alpha;
        rocsparse_const_spmat_descr A;
        rocsparse_const_spmat_descr B;
        const void*                 beta;
        rocsparse_const_spmat_descr D;
        rocsparse_spmat_descr       C;
        rocsparse_datatype          compute_type;
        rocsparse_spgemm_alg        alg;
        rocsparse_spgemm_stage      stage;
        size_t*                     buffer_size;
        void*                       temp_buffer;

        rocsparse_status call() const
        {
            return rocsparse_spgemm(handle,
                                    trans_A,
                                    trans_B,
                                    alpha,
                                    A,
                                    B,
                                    beta,
                                    D,
                                    C,
                                    compute_type,
                                    alg,
                                    stage,
                                    buffer_size,
                                    temp_buffer);
        }
    };

    template <typename Types>
    class SpgemmBsrBadArg : public ::testing::Test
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
        rocsparse_local_spmat local_B{safe_size,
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
        rocsparse_local_spmat local_C{safe_size,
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
        rocsparse_local_spmat local_D{safe_size,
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

        // Arguments that pass validation, one set per phase.
        neither_args valid_neither{};
        product_args valid_product{};
        addend_args  valid_addend{};
        both_args    valid_both{};

        void SetUp() override
        {
            valid_neither.handle       = local_handle;
            valid_neither.trans_A      = rocsparse_operation_none;
            valid_neither.trans_B      = rocsparse_operation_none;
            valid_neither.alpha        = nullptr;
            valid_neither.A            = local_mat;
            valid_neither.B            = local_B;
            valid_neither.beta         = nullptr;
            valid_neither.D            = local_D;
            valid_neither.C            = local_C;
            valid_neither.compute_type = rocsparse_ut::dt_of<T>();
            valid_neither.alg          = rocsparse_spgemm_alg_default;
            valid_neither.stage        = rocsparse_spgemm_stage_compute;
            valid_neither.buffer_size  = fake_pointer<size_t*>();
            valid_neither.temp_buffer  = fake_pointer();

            valid_product.handle       = local_handle;
            valid_product.trans_A      = rocsparse_operation_none;
            valid_product.trans_B      = rocsparse_operation_none;
            valid_product.alpha        = &h_alpha;
            valid_product.A            = local_mat;
            valid_product.B            = local_B;
            valid_product.beta         = nullptr;
            valid_product.D            = local_D;
            valid_product.C            = local_C;
            valid_product.compute_type = rocsparse_ut::dt_of<T>();
            valid_product.alg          = rocsparse_spgemm_alg_default;
            valid_product.stage        = rocsparse_spgemm_stage_compute;
            valid_product.buffer_size  = fake_pointer<size_t*>();
            valid_product.temp_buffer  = fake_pointer();

            valid_addend.handle       = local_handle;
            valid_addend.trans_A      = rocsparse_operation_none;
            valid_addend.trans_B      = rocsparse_operation_none;
            valid_addend.alpha        = nullptr;
            valid_addend.A            = local_mat;
            valid_addend.B            = local_B;
            valid_addend.beta         = &h_beta;
            valid_addend.D            = local_D;
            valid_addend.C            = local_C;
            valid_addend.compute_type = rocsparse_ut::dt_of<T>();
            valid_addend.alg          = rocsparse_spgemm_alg_default;
            valid_addend.stage        = rocsparse_spgemm_stage_compute;
            valid_addend.buffer_size  = fake_pointer<size_t*>();
            valid_addend.temp_buffer  = fake_pointer();

            valid_both.handle       = local_handle;
            valid_both.trans_A      = rocsparse_operation_none;
            valid_both.trans_B      = rocsparse_operation_none;
            valid_both.alpha        = &h_alpha;
            valid_both.A            = local_mat;
            valid_both.B            = local_B;
            valid_both.beta         = &h_beta;
            valid_both.D            = local_D;
            valid_both.C            = local_C;
            valid_both.compute_type = rocsparse_ut::dt_of<T>();
            valid_both.alg          = rocsparse_spgemm_alg_default;
            valid_both.stage        = rocsparse_spgemm_stage_compute;
            valid_both.buffer_size  = fake_pointer<size_t*>();
            valid_both.temp_buffer  = fake_pointer();
        }

        // Every argument of rocsparse_spgemm, in API order, except alpha, beta, buffer_size and temp_buffer: any of them can be missing,
        // the buffer_size and the temp_buffer depend on each other so the test below
        // runs every case with each combination of them.
        static std::vector<bad_arg_case<neither_args>> neither_cases()
        {
            using args = neither_args;
            return {
                // clang-format off
                {"handle", 0, [](args& a) { a.handle = nullptr; }, rocsparse_status_invalid_handle},
                {"trans_A", 1, [](args& a) { a.trans_A = static_cast<rocsparse_operation>(-1); }, rocsparse_status_invalid_value},
                {"trans_B", 2, [](args& a) { a.trans_B = static_cast<rocsparse_operation>(-1); }, rocsparse_status_invalid_value},
                {"A", 4, [](args& a) { a.A = nullptr; }, rocsparse_status_invalid_pointer},
                {"B", 5, [](args& a) { a.B = nullptr; }, rocsparse_status_invalid_pointer},
                {"D", 7, [](args& a) { a.D = nullptr; }, rocsparse_status_invalid_pointer},
                {"C", 8, [](args& a) { a.C = nullptr; }, rocsparse_status_invalid_pointer},
                {"compute_type", 9, [](args& a) { a.compute_type = static_cast<rocsparse_datatype>(-1); }, rocsparse_status_invalid_value},
                {"alg", 10, [](args& a) { a.alg = static_cast<rocsparse_spgemm_alg>(-1); }, rocsparse_status_invalid_value},
                {"stage", 11, [](args& a) { a.stage = static_cast<rocsparse_spgemm_stage>(-1); }, rocsparse_status_invalid_value},
                // clang-format on
            };
        }

        // Every argument of rocsparse_spgemm, in API order, except alpha, beta, buffer_size and temp_buffer: any of them can be missing,
        // the buffer_size and the temp_buffer depend on each other so the test below
        // runs every case with each combination of them.
        static std::vector<bad_arg_case<product_args>> product_cases()
        {
            using args = product_args;
            return {
                // clang-format off
                {"handle", 0, [](args& a) { a.handle = nullptr; }, rocsparse_status_invalid_handle},
                {"trans_A", 1, [](args& a) { a.trans_A = static_cast<rocsparse_operation>(-1); }, rocsparse_status_invalid_value},
                {"trans_B", 2, [](args& a) { a.trans_B = static_cast<rocsparse_operation>(-1); }, rocsparse_status_invalid_value},
                {"A", 4, [](args& a) { a.A = nullptr; }, rocsparse_status_invalid_pointer},
                {"B", 5, [](args& a) { a.B = nullptr; }, rocsparse_status_invalid_pointer},
                {"D", 7, [](args& a) { a.D = nullptr; }, rocsparse_status_invalid_pointer},
                {"C", 8, [](args& a) { a.C = nullptr; }, rocsparse_status_invalid_pointer},
                {"compute_type", 9, [](args& a) { a.compute_type = static_cast<rocsparse_datatype>(-1); }, rocsparse_status_invalid_value},
                {"alg", 10, [](args& a) { a.alg = static_cast<rocsparse_spgemm_alg>(-1); }, rocsparse_status_invalid_value},
                {"stage", 11, [](args& a) { a.stage = static_cast<rocsparse_spgemm_stage>(-1); }, rocsparse_status_invalid_value},
                // clang-format on
            };
        }

        // Every argument of rocsparse_spgemm, in API order, except alpha, beta, buffer_size and temp_buffer: any of them can be missing,
        // the buffer_size and the temp_buffer depend on each other so the test below
        // runs every case with each combination of them.
        static std::vector<bad_arg_case<addend_args>> addend_cases()
        {
            using args = addend_args;
            return {
                // clang-format off
                {"handle", 0, [](args& a) { a.handle = nullptr; }, rocsparse_status_invalid_handle},
                {"trans_A", 1, [](args& a) { a.trans_A = static_cast<rocsparse_operation>(-1); }, rocsparse_status_invalid_value},
                {"trans_B", 2, [](args& a) { a.trans_B = static_cast<rocsparse_operation>(-1); }, rocsparse_status_invalid_value},
                {"A", 4, [](args& a) { a.A = nullptr; }, rocsparse_status_invalid_pointer},
                {"B", 5, [](args& a) { a.B = nullptr; }, rocsparse_status_invalid_pointer},
                {"D", 7, [](args& a) { a.D = nullptr; }, rocsparse_status_invalid_pointer},
                {"C", 8, [](args& a) { a.C = nullptr; }, rocsparse_status_invalid_pointer},
                {"compute_type", 9, [](args& a) { a.compute_type = static_cast<rocsparse_datatype>(-1); }, rocsparse_status_invalid_value},
                {"alg", 10, [](args& a) { a.alg = static_cast<rocsparse_spgemm_alg>(-1); }, rocsparse_status_invalid_value},
                {"stage", 11, [](args& a) { a.stage = static_cast<rocsparse_spgemm_stage>(-1); }, rocsparse_status_invalid_value},
                // clang-format on
            };
        }

        // Every argument of rocsparse_spgemm, in API order, except alpha, beta, buffer_size and temp_buffer: any of them can be missing,
        // the buffer_size and the temp_buffer depend on each other so the test below
        // runs every case with each combination of them.
        static std::vector<bad_arg_case<both_args>> both_cases()
        {
            using args = both_args;
            return {
                // clang-format off
                {"handle", 0, [](args& a) { a.handle = nullptr; }, rocsparse_status_invalid_handle},
                {"trans_A", 1, [](args& a) { a.trans_A = static_cast<rocsparse_operation>(-1); }, rocsparse_status_invalid_value},
                {"trans_B", 2, [](args& a) { a.trans_B = static_cast<rocsparse_operation>(-1); }, rocsparse_status_invalid_value},
                {"A", 4, [](args& a) { a.A = nullptr; }, rocsparse_status_invalid_pointer},
                {"B", 5, [](args& a) { a.B = nullptr; }, rocsparse_status_invalid_pointer},
                {"D", 7, [](args& a) { a.D = nullptr; }, rocsparse_status_invalid_pointer},
                {"C", 8, [](args& a) { a.C = nullptr; }, rocsparse_status_invalid_pointer},
                {"compute_type", 9, [](args& a) { a.compute_type = static_cast<rocsparse_datatype>(-1); }, rocsparse_status_invalid_value},
                {"alg", 10, [](args& a) { a.alg = static_cast<rocsparse_spgemm_alg>(-1); }, rocsparse_status_invalid_value},
                {"stage", 11, [](args& a) { a.stage = static_cast<rocsparse_spgemm_stage>(-1); }, rocsparse_status_invalid_value},
                // clang-format on
            };
        }
    };

    TYPED_TEST_SUITE_P(SpgemmBsrBadArg);

    // ----- invalid arguments --------------------------------------------------
    TYPED_TEST_P(SpgemmBsrBadArg, neither_invalid_argument)
    {
        // Each case is run with every combination of a null and a non null
        // buffer_size and temp_buffer, none of which changes what the library
        // rejects first.
        for(const bool has_buffer_size : {true, false})
        {
            for(const bool has_temp_buffer : {true, false})
            {
                for(const auto& c : TestFixture::neither_cases())
                {
                    SCOPED_TRACE(::testing::Message()
                                 << "invalid argument: " << c.name
                                 << ", buffer_size: " << (has_buffer_size ? "set" : "null")
                                 << ", temp_buffer: " << (has_temp_buffer ? "set" : "null"));
                    neither_args args = this->valid_neither;
                    if(!has_buffer_size)
                        args.buffer_size = nullptr;
                    if(!has_temp_buffer)
                        args.temp_buffer = nullptr;
                    c.corrupt(args);
                    // Created before the call so the library records which argument it rejects.
                    bad_arg_ut::bad_arg_recorder recorder;
                    const rocsparse_status       status = args.call();
                    ASSERT_EQ(status, c.expected)
                        << "returned " << rocsparse_get_status_name(status) << ", expected "
                        << rocsparse_get_status_name(c.expected);
                    ASSERT_EQ(recorder.name(), c.name) << "the library blamed a different argument";
                    ASSERT_EQ(recorder.index(), c.index)
                        << "the library reported a different position";
                }
            }
        }
    }

    TYPED_TEST_P(SpgemmBsrBadArg, product_invalid_argument)
    {
        // Each case is run with every combination of a null and a non null
        // buffer_size and temp_buffer, none of which changes what the library
        // rejects first.
        for(const bool has_buffer_size : {true, false})
        {
            for(const bool has_temp_buffer : {true, false})
            {
                for(const auto& c : TestFixture::product_cases())
                {
                    SCOPED_TRACE(::testing::Message()
                                 << "invalid argument: " << c.name
                                 << ", buffer_size: " << (has_buffer_size ? "set" : "null")
                                 << ", temp_buffer: " << (has_temp_buffer ? "set" : "null"));
                    product_args args = this->valid_product;
                    if(!has_buffer_size)
                        args.buffer_size = nullptr;
                    if(!has_temp_buffer)
                        args.temp_buffer = nullptr;
                    c.corrupt(args);
                    // Created before the call so the library records which argument it rejects.
                    bad_arg_ut::bad_arg_recorder recorder;
                    const rocsparse_status       status = args.call();
                    ASSERT_EQ(status, c.expected)
                        << "returned " << rocsparse_get_status_name(status) << ", expected "
                        << rocsparse_get_status_name(c.expected);
                    ASSERT_EQ(recorder.name(), c.name) << "the library blamed a different argument";
                    ASSERT_EQ(recorder.index(), c.index)
                        << "the library reported a different position";
                }
            }
        }
    }

    TYPED_TEST_P(SpgemmBsrBadArg, addend_invalid_argument)
    {
        // Each case is run with every combination of a null and a non null
        // buffer_size and temp_buffer, none of which changes what the library
        // rejects first.
        for(const bool has_buffer_size : {true, false})
        {
            for(const bool has_temp_buffer : {true, false})
            {
                for(const auto& c : TestFixture::addend_cases())
                {
                    SCOPED_TRACE(::testing::Message()
                                 << "invalid argument: " << c.name
                                 << ", buffer_size: " << (has_buffer_size ? "set" : "null")
                                 << ", temp_buffer: " << (has_temp_buffer ? "set" : "null"));
                    addend_args args = this->valid_addend;
                    if(!has_buffer_size)
                        args.buffer_size = nullptr;
                    if(!has_temp_buffer)
                        args.temp_buffer = nullptr;
                    c.corrupt(args);
                    // Created before the call so the library records which argument it rejects.
                    bad_arg_ut::bad_arg_recorder recorder;
                    const rocsparse_status       status = args.call();
                    ASSERT_EQ(status, c.expected)
                        << "returned " << rocsparse_get_status_name(status) << ", expected "
                        << rocsparse_get_status_name(c.expected);
                    ASSERT_EQ(recorder.name(), c.name) << "the library blamed a different argument";
                    ASSERT_EQ(recorder.index(), c.index)
                        << "the library reported a different position";
                }
            }
        }
    }

    TYPED_TEST_P(SpgemmBsrBadArg, both_invalid_argument)
    {
        // Each case is run with every combination of a null and a non null
        // buffer_size and temp_buffer, none of which changes what the library
        // rejects first.
        for(const bool has_buffer_size : {true, false})
        {
            for(const bool has_temp_buffer : {true, false})
            {
                for(const auto& c : TestFixture::both_cases())
                {
                    SCOPED_TRACE(::testing::Message()
                                 << "invalid argument: " << c.name
                                 << ", buffer_size: " << (has_buffer_size ? "set" : "null")
                                 << ", temp_buffer: " << (has_temp_buffer ? "set" : "null"));
                    both_args args = this->valid_both;
                    if(!has_buffer_size)
                        args.buffer_size = nullptr;
                    if(!has_temp_buffer)
                        args.temp_buffer = nullptr;
                    c.corrupt(args);
                    // Created before the call so the library records which argument it rejects.
                    bad_arg_ut::bad_arg_recorder recorder;
                    const rocsparse_status       status = args.call();
                    ASSERT_EQ(status, c.expected)
                        << "returned " << rocsparse_get_status_name(status) << ", expected "
                        << rocsparse_get_status_name(c.expected);
                    ASSERT_EQ(recorder.name(), c.name) << "the library blamed a different argument";
                    ASSERT_EQ(recorder.index(), c.index)
                        << "the library reported a different position";
                }
            }
        }
    }

    // Only the non-transposed matrices A and B are supported.
    TYPED_TEST_P(SpgemmBsrBadArg, reject_transposed_operands)
    {
        // An operation other than none is not implemented, at every stage, and the check
        // runs before any device access.
        for(const rocsparse_operation op :
            {rocsparse_operation_transpose, rocsparse_operation_conjugate_transpose})
        {
            for(const rocsparse_spgemm_stage s : {rocsparse_spgemm_stage_buffer_size,
                                                  rocsparse_spgemm_stage_nnz,
                                                  rocsparse_spgemm_stage_compute,
                                                  rocsparse_spgemm_stage_symbolic,
                                                  rocsparse_spgemm_stage_numeric})
            {
                SCOPED_TRACE(::testing::Message() << "operation " << static_cast<int>(op)
                                                  << ", stage " << static_cast<int>(s));
                auto args    = this->valid_both;
                args.stage   = s;
                args.trans_A = op;
                ASSERT_EQ(args.call(), rocsparse_status_not_implemented);
                args         = this->valid_both;
                args.stage   = s;
                args.trans_B = op;
                ASSERT_EQ(args.call(), rocsparse_status_not_implemented);
            }
        }
    }

    // The buffer size stage needs a buffer_size to write the size to.
    TYPED_TEST_P(SpgemmBsrBadArg, buffer_size_required)
    {
        both_args args   = this->valid_both;
        args.stage       = rocsparse_spgemm_stage_buffer_size;
        args.buffer_size = nullptr;
        args.temp_buffer = nullptr;
        bad_arg_ut::bad_arg_recorder recorder;
        const rocsparse_status       status = args.call();
        ASSERT_EQ(status, rocsparse_status_invalid_pointer)
            << "returned " << rocsparse_get_status_name(status);
        ASSERT_EQ(recorder.name(), "buffer_size");
        ASSERT_EQ(recorder.index(), 12);
    }

    REGISTER_TYPED_TEST_SUITE_P(SpgemmBsrBadArg,
                                neither_invalid_argument,
                                product_invalid_argument,
                                addend_invalid_argument,
                                both_invalid_argument,
                                reject_transposed_operands,
                                buffer_size_required);

    // The pre_checkin prefix is kept from when these tests lived in rocsparse-test,
    // so existing --gtest_filter=*pre_checkin* patterns still select them.
    INSTANTIATE_TYPED_TEST_SUITE_P(pre_checkin,
                                   SpgemmBsrBadArg,
                                   bad_arg_ut::all_index_pair_value_types,
                                   bad_arg_ut::index_pair_value_name);
}
