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
// Bad-argument unit tests of the generic sparse matrix times dense matrix product
// with a BSR matrix:
//
//   rocsparse_spmm
//
// for the index types (i32/i32, i64/i32, i64/i64) and the four precisions
// (s, d, c, z) of the YAML integration suite. They replace the bad-argument part of
// clients/testings/testing_spmm_bsr.cpp, which was driven by that suite through
// select_bad_arg_analysis.
//
// Every case starts from one set of arguments that passes validation, corrupts
// exactly ONE argument and checks the status the library returns for it. The
// valid set uses the fake address 0x4 for every array, and for the two buffer
// arguments: the library must reject the call during argument validation, before
// any array is read or any kernel is launched, so no device memory is needed (a
// dereference would crash, which is itself a failure of the test).
//
#include "../../include/utility.hpp"
#include "../unit_test_utils.hpp"
#include "unit_test_bad_arg_utils.hpp"

#include <functional>
#include <string>
#include <type_traits>
#include <vector>

namespace
{
    using bad_arg_ut::fake_pointer;

    // The arguments of rocsparse_spmm, in API order.
    struct spmm_args
    {
        rocsparse_handle      handle;
        rocsparse_operation   trans_A;
        rocsparse_operation   trans_B;
        const void*           alpha;
        rocsparse_spmat_descr mat_A;
        rocsparse_dnmat_descr mat_B;
        const void*           beta;
        rocsparse_dnmat_descr mat_C;
        rocsparse_datatype    compute_type;
        rocsparse_spmm_alg    alg;
        rocsparse_spmm_stage  stage;
        size_t*               buffer_size;
        void*                 temp_buffer;

        rocsparse_status call() const
        {
            return rocsparse_spmm(handle,
                                  trans_A,
                                  trans_B,
                                  alpha,
                                  mat_A,
                                  mat_B,
                                  beta,
                                  mat_C,
                                  compute_type,
                                  alg,
                                  stage,
                                  buffer_size,
                                  temp_buffer);
        }
    };

    // One corrupted argument (`Args` is the argument struct), the status it must
    // produce, and the argument the library must blame for it.
    template <typename Args>
    struct bad_arg_case
    {
        // Name of the argument as the library spells it.
        const char*                name;
        int                        index; // 0 based
        std::function<void(Args&)> corrupt;
        rocsparse_status           expected;
    };

    // ----- the type combinations of the YAML suite ------------------------------
    template <typename I>
    rocsparse_indextype index_type_of();
    template <>
    rocsparse_indextype index_type_of<int32_t>()
    {
        return rocsparse_indextype_i32;
    }
    template <>
    rocsparse_indextype index_type_of<int64_t>()
    {
        return rocsparse_indextype_i64;
    }

    // Index types of the row pointer (I) and the column indices (J), and the
    // precision T of the values, of the dense matrices and of the computation.
    template <typename I, typename J, typename T>
    struct spmm_types
    {
        using index_ptr = I;
        using index_col = J;
        using value     = T;
    };

    // Names of the combinations in the test names: SpmmBsrBadArg/i32i32_s, ...
    struct combination_name
    {
        template <typename Types>
        static std::string GetName(int)
        {
            std::string name;
            name += std::is_same<typename Types::index_ptr, int32_t>{} ? "i32" : "i64";
            name += std::is_same<typename Types::index_col, int32_t>{} ? "i32" : "i64";
            name += "_";
            if(std::is_same<typename Types::value, float>{})
                name += "s";
            else if(std::is_same<typename Types::value, double>{})
                name += "d";
            else if(std::is_same<typename Types::value, rocsparse_float_complex>{})
                name += "c";
            else
                name += "z";
            return name;
        }
    };

    template <typename Types>
    class SpmmBsrBadArg : public ::testing::Test
    {
    protected:
        using T = typename Types::value;

        static constexpr int64_t safe_size = 100;

        // Created first, so it is destroyed after the descriptors that use it. A
        // failed creation throws, and gtest reports it as a failure of this test.
        rocsparse_local_handle local_handle;

        T h_alpha = static_cast<T>(1);
        T h_beta  = static_cast<T>(1);

        // The BSR matrix A is safe_size block rows and columns of safe_size x safe_size
        // blocks, and the dense B and C are k x n and m x n. Each descriptor is
        // destroyed before the handle, as they are declared after it.
        static constexpr int64_t m = safe_size * safe_size;
        static constexpr int64_t k = safe_size * safe_size;

        rocsparse_local_spmat local_mat_A{safe_size,
                                          safe_size,
                                          safe_size,
                                          rocsparse_direction_row,
                                          safe_size,
                                          fake_pointer(),
                                          fake_pointer(),
                                          fake_pointer(),
                                          index_type_of<typename Types::index_ptr>(),
                                          index_type_of<typename Types::index_col>(),
                                          rocsparse_index_base_zero,
                                          rocsparse_ut::dt_of<T>(),
                                          rocsparse_format_bsr};
        rocsparse_local_dnmat local_mat_B{
            k, safe_size, k, fake_pointer(), rocsparse_ut::dt_of<T>(), rocsparse_order_column};
        rocsparse_local_dnmat local_mat_C{
            m, safe_size, m, fake_pointer(), rocsparse_ut::dt_of<T>(), rocsparse_order_column};

        // Arguments that pass validation.
        spmm_args valid{};

        void SetUp() override
        {
            const rocsparse_datatype dt = rocsparse_ut::dt_of<T>();

            valid.handle       = local_handle;
            valid.trans_A      = rocsparse_operation_none;
            valid.trans_B      = rocsparse_operation_none;
            valid.alpha        = &h_alpha;
            valid.mat_A        = local_mat_A;
            valid.mat_B        = local_mat_B;
            valid.beta         = &h_beta;
            valid.mat_C        = local_mat_C;
            valid.compute_type = dt;
            valid.alg          = rocsparse_spmm_alg_default;
            valid.stage        = rocsparse_spmm_stage_compute;
            valid.buffer_size  = fake_pointer<size_t*>();
            valid.temp_buffer  = fake_pointer();
        }

        // Every argument of rocsparse_spmm, in API order, except buffer_size and
        // temp_buffer: whether they are rejected depends on the stage and on each
        // other, so the test below runs every case with each combination of them.
        static std::vector<bad_arg_case<spmm_args>> cases()
        {
            using args = spmm_args;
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
                {"alg", 9, [](args& a) { a.alg = static_cast<rocsparse_spmm_alg>(-1); }, rocsparse_status_invalid_value},
                {"stage", 10, [](args& a) { a.stage = static_cast<rocsparse_spmm_stage>(-1); }, rocsparse_status_invalid_value},
                // clang-format on
            };
        }
    };

    using combinations = ::testing::Types<spmm_types<int32_t, int32_t, float>,
                                          spmm_types<int32_t, int32_t, double>,
                                          spmm_types<int32_t, int32_t, rocsparse_float_complex>,
                                          spmm_types<int32_t, int32_t, rocsparse_double_complex>,
                                          spmm_types<int64_t, int32_t, float>,
                                          spmm_types<int64_t, int32_t, double>,
                                          spmm_types<int64_t, int32_t, rocsparse_float_complex>,
                                          spmm_types<int64_t, int32_t, rocsparse_double_complex>,
                                          spmm_types<int64_t, int64_t, float>,
                                          spmm_types<int64_t, int64_t, double>,
                                          spmm_types<int64_t, int64_t, rocsparse_float_complex>,
                                          spmm_types<int64_t, int64_t, rocsparse_double_complex>>;
    TYPED_TEST_SUITE_P(SpmmBsrBadArg);

    // ----- invalid arguments --------------------------------------------------
    TYPED_TEST_P(SpmmBsrBadArg, invalid_argument)
    {
        // Each case is run with every combination of a null and a non null
        // buffer_size and temp_buffer, none of which changes what the library
        // rejects first.
        for(const bool has_buffer_size : {true, false})
        {
            for(const bool has_temp_buffer : {true, false})
            {
                for(const auto& c : TestFixture::cases())
                {
                    SCOPED_TRACE(::testing::Message()
                                 << "invalid argument: " << c.name
                                 << ", buffer_size: " << (has_buffer_size ? "set" : "null")
                                 << ", temp_buffer: " << (has_temp_buffer ? "set" : "null"));
                    spmm_args args = this->valid;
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

    REGISTER_TYPED_TEST_SUITE_P(SpmmBsrBadArg, invalid_argument);

    // The pre_checkin prefix is kept from when these tests lived in rocsparse-test,
    // so existing --gtest_filter=*pre_checkin* patterns still select them.
    INSTANTIATE_TYPED_TEST_SUITE_P(pre_checkin, SpmmBsrBadArg, combinations, combination_name);
}
