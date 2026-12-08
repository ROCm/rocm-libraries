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
// Bad-argument unit tests of the generic sparse matrix times dense matrix product with a CSC matrix:
//
//   rocsparse_spmm
//
// for the index types and precisions of the YAML suite. They replace the bad-argument part of
// clients/testings/testing_spmm_csc.cpp, which was driven by the YAML integration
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

    template <typename Types>
    class SpmmCscBadArg : public ::testing::Test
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
        rocsparse_local_dnmat local_B{safe_size,
                                      safe_size,
                                      safe_size,
                                      fake_pointer(),
                                      rocsparse_ut::dt_of<T>(),
                                      rocsparse_order_column};
        rocsparse_local_dnmat local_C{safe_size,
                                      safe_size,
                                      safe_size,
                                      fake_pointer(),
                                      rocsparse_ut::dt_of<T>(),
                                      rocsparse_order_column};

        // Arguments that pass validation.
        spmm_args valid_spmm{};

        void SetUp() override
        {
            valid_spmm.handle       = local_handle;
            valid_spmm.trans_A      = rocsparse_operation_none;
            valid_spmm.trans_B      = rocsparse_operation_none;
            valid_spmm.alpha        = &h_alpha;
            valid_spmm.mat_A        = local_mat;
            valid_spmm.mat_B        = local_B;
            valid_spmm.beta         = &h_beta;
            valid_spmm.mat_C        = local_C;
            valid_spmm.compute_type = rocsparse_ut::dt_of<T>();
            valid_spmm.alg          = rocsparse_spmm_alg_default;
            valid_spmm.stage        = rocsparse_spmm_stage_compute;
            valid_spmm.buffer_size  = fake_pointer<size_t*>();
            valid_spmm.temp_buffer  = fake_pointer();
        }

        // Every argument of rocsparse_spmm, in API order, except buffer_size and temp_buffer: whether they are rejected depends on each other,
        // so the test below runs every case with each combination of them.
        static std::vector<bad_arg_case<spmm_args>> spmm_cases()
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

    TYPED_TEST_SUITE_P(SpmmCscBadArg);

    // ----- invalid arguments --------------------------------------------------
    TYPED_TEST_P(SpmmCscBadArg, invalid_argument)
    {
        // Each case is run with every combination of a null and a non null
        // buffer_size and temp_buffer, none of which changes what the library
        // rejects first.
        for(const bool has_buffer_size : {true, false})
        {
            for(const bool has_temp_buffer : {true, false})
            {
                for(const auto& c : TestFixture::spmm_cases())
                {
                    SCOPED_TRACE(::testing::Message()
                                 << "invalid argument: " << c.name
                                 << ", buffer_size: " << (has_buffer_size ? "set" : "null")
                                 << ", temp_buffer: " << (has_temp_buffer ? "set" : "null"));
                    spmm_args args = this->valid_spmm;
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

    REGISTER_TYPED_TEST_SUITE_P(SpmmCscBadArg, invalid_argument);

    // The pre_checkin prefix is kept from when these tests lived in rocsparse-test,
    // so existing --gtest_filter=*pre_checkin* patterns still select them.
    INSTANTIATE_TYPED_TEST_SUITE_P(pre_checkin,
                                   SpmmCscBadArg,
                                   bad_arg_ut::all_index_pair_value_types,
                                   bad_arg_ut::index_pair_value_name);
}
