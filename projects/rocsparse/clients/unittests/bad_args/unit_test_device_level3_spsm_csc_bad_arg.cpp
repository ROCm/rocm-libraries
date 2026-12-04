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
// Bad-argument unit tests of the sparse triangular solve with several right hand sides with a CSC matrix:
//
//   rocsparse_spsm
//
// for the index types and precisions of the YAML suite. They replace the bad-argument part of
// clients/testings/testing_spsm_csc.cpp, which was driven by the YAML integration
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

    // The arguments of rocsparse_spsm, in API order.
    struct spsm_args
    {
        rocsparse_handle            handle;
        rocsparse_operation         trans_A;
        rocsparse_operation         trans_B;
        const void*                 alpha;
        rocsparse_const_spmat_descr matA;
        rocsparse_const_dnmat_descr matB;
        rocsparse_dnmat_descr       matC;
        rocsparse_datatype          compute_type;
        rocsparse_spsm_alg          alg;
        rocsparse_spsm_stage        stage;
        size_t*                     buffer_size;
        void*                       temp_buffer;

        rocsparse_status call() const
        {
            return rocsparse_spsm(handle,
                                  trans_A,
                                  trans_B,
                                  alpha,
                                  matA,
                                  matB,
                                  matC,
                                  compute_type,
                                  alg,
                                  stage,
                                  buffer_size,
                                  temp_buffer);
        }
    };

    template <typename Types>
    class SpsmCscBadArg : public ::testing::Test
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
        spsm_args valid_spsm{};

        void SetUp() override
        {
            valid_spsm.handle       = local_handle;
            valid_spsm.trans_A      = rocsparse_operation_none;
            valid_spsm.trans_B      = rocsparse_operation_none;
            valid_spsm.alpha        = &h_alpha;
            valid_spsm.matA         = local_mat;
            valid_spsm.matB         = local_B;
            valid_spsm.matC         = local_C;
            valid_spsm.compute_type = rocsparse_ut::dt_of<T>();
            valid_spsm.alg          = rocsparse_spsm_alg_default;
            valid_spsm.stage        = rocsparse_spsm_stage_compute;
            valid_spsm.buffer_size  = fake_pointer<size_t*>();
            valid_spsm.temp_buffer  = fake_pointer();
        }

        // Every argument of rocsparse_spsm, in API order, except buffer_size and temp_buffer: whether they are rejected depends on each other,
        // so the test below runs every case with each combination of them.
        static std::vector<bad_arg_case<spsm_args>> spsm_cases()
        {
            using args = spsm_args;
            return {
                // clang-format off
                {"handle", 0, [](args& a) { a.handle = nullptr; }, rocsparse_status_invalid_handle},
                {"trans_A", 1, [](args& a) { a.trans_A = static_cast<rocsparse_operation>(-1); }, rocsparse_status_invalid_value},
                {"trans_B", 2, [](args& a) { a.trans_B = static_cast<rocsparse_operation>(-1); }, rocsparse_status_invalid_value},
                {"alpha", 3, [](args& a) { a.alpha = nullptr; }, rocsparse_status_invalid_pointer},
                {"matA", 4, [](args& a) { a.matA = nullptr; }, rocsparse_status_invalid_pointer},
                {"matB", 5, [](args& a) { a.matB = nullptr; }, rocsparse_status_invalid_pointer},
                {"matC", 6, [](args& a) { a.matC = nullptr; }, rocsparse_status_invalid_pointer},
                {"compute_type", 7, [](args& a) { a.compute_type = static_cast<rocsparse_datatype>(-1); }, rocsparse_status_invalid_value},
                {"alg", 8, [](args& a) { a.alg = static_cast<rocsparse_spsm_alg>(-1); }, rocsparse_status_invalid_value},
                {"stage", 9, [](args& a) { a.stage = static_cast<rocsparse_spsm_stage>(-1); }, rocsparse_status_invalid_value},
                // clang-format on
            };
        }
    };

    TYPED_TEST_SUITE_P(SpsmCscBadArg);

    // ----- invalid arguments --------------------------------------------------
    TYPED_TEST_P(SpsmCscBadArg, invalid_argument)
    {
        // Each case is run with every combination of a null and a non null
        // buffer_size and temp_buffer, none of which changes what the library
        // rejects first.
        for(const auto stage : {rocsparse_spsm_stage_buffer_size,
                                rocsparse_spsm_stage_preprocess,
                                rocsparse_spsm_stage_compute})
        {
            for(const bool has_buffer_size : {true, false})
            {
                for(const bool has_temp_buffer : {true, false})
                {
                    for(const auto& c : TestFixture::spsm_cases())
                    {
                        SCOPED_TRACE(::testing::Message()
                                     << "invalid argument: " << c.name
                                     << ", buffer_size: " << (has_buffer_size ? "set" : "null")
                                     << ", temp_buffer: " << (has_temp_buffer ? "set" : "null")
                                     << ", stage: " << static_cast<int>(stage));
                        spsm_args args = this->valid_spsm;
                        args.stage     = stage;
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
                        ASSERT_EQ(recorder.name(), c.name)
                            << "the library blamed a different argument";
                        ASSERT_EQ(recorder.index(), c.index)
                            << "the library reported a different position";
                    }
                }
            }
        }
    }

    // The buffer size query needs a buffer_size to write the size to.
    TYPED_TEST_P(SpsmCscBadArg, buffer_size_required_by_the_buffer_size_stage)
    {
        spsm_args args   = this->valid_spsm;
        args.stage       = rocsparse_spsm_stage_buffer_size;
        args.buffer_size = nullptr;
        args.temp_buffer = nullptr;
        bad_arg_ut::bad_arg_recorder recorder;
        const rocsparse_status       status = args.call();
        ASSERT_EQ(status, rocsparse_status_invalid_pointer)
            << "returned " << rocsparse_get_status_name(status);
        ASSERT_EQ(recorder.name(), "buffer_size");
        ASSERT_EQ(recorder.index(), 10);
    }

    // The routine does not support batched matrices.
    TYPED_TEST_P(SpsmCscBadArg, reject_batches)
    {
        const int64_t size = TestFixture::safe_size;
        // The library checks the batch of A, then of B, then of C: it does not support batches.
        ASSERT_EQ(rocsparse_csc_set_strided_batch(this->local_mat, 2, 0, 0),
                  rocsparse_status_success);
        {
            bad_arg_ut::bad_arg_recorder recorder;
            const rocsparse_status       status = this->valid_spsm.call();
            ASSERT_EQ(status, rocsparse_status_not_implemented)
                << "returned " << rocsparse_get_status_name(status);
            ASSERT_EQ(recorder.name(), "matA");
            ASSERT_EQ(recorder.index(), 4);
        }
        ASSERT_EQ(rocsparse_csc_set_strided_batch(this->local_mat, 1, 0, 0),
                  rocsparse_status_success);
        ASSERT_EQ(rocsparse_dnmat_set_strided_batch(this->local_B, 2, size * size),
                  rocsparse_status_success);
        {
            bad_arg_ut::bad_arg_recorder recorder;
            const rocsparse_status       status = this->valid_spsm.call();
            ASSERT_EQ(status, rocsparse_status_not_implemented)
                << "returned " << rocsparse_get_status_name(status);
            ASSERT_EQ(recorder.name(), "matB");
            ASSERT_EQ(recorder.index(), 5);
        }
        ASSERT_EQ(rocsparse_dnmat_set_strided_batch(this->local_B, 1, 0), rocsparse_status_success);
        ASSERT_EQ(rocsparse_dnmat_set_strided_batch(this->local_C, 2, size * size),
                  rocsparse_status_success);
        {
            bad_arg_ut::bad_arg_recorder recorder;
            const rocsparse_status       status = this->valid_spsm.call();
            ASSERT_EQ(status, rocsparse_status_not_implemented)
                << "returned " << rocsparse_get_status_name(status);
            ASSERT_EQ(recorder.name(), "matC");
            ASSERT_EQ(recorder.index(), 6);
        }
    }

    // The compute type must be the data type of A, B and C.
    TYPED_TEST_P(SpsmCscBadArg, reject_mismatching_compute_type)
    {
        auto args = this->valid_spsm;
        args.compute_type
            = (rocsparse_ut::dt_of<typename TestFixture::T>() == rocsparse_datatype_f32_r)
                  ? rocsparse_datatype_f64_r
                  : rocsparse_datatype_f32_r;
        bad_arg_ut::bad_arg_recorder recorder;
        const rocsparse_status       status = args.call();
        ASSERT_EQ(status, rocsparse_status_not_implemented)
            << "returned " << rocsparse_get_status_name(status);
        ASSERT_EQ(recorder.name(), "compute_type");
        ASSERT_EQ(recorder.index(), 7);
    }

    REGISTER_TYPED_TEST_SUITE_P(SpsmCscBadArg,
                                invalid_argument,
                                buffer_size_required_by_the_buffer_size_stage,
                                reject_batches,
                                reject_mismatching_compute_type);

    // The pre_checkin prefix is kept from when these tests lived in rocsparse-test,
    // so existing --gtest_filter=*pre_checkin* patterns still select them.
    INSTANTIATE_TYPED_TEST_SUITE_P(pre_checkin,
                                   SpsmCscBadArg,
                                   bad_arg_ut::all_index_pair_value_types,
                                   bad_arg_ut::index_pair_value_name);
}
