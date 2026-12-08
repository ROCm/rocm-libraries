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
// Bad-argument unit tests of the generic sparse matrix times dense matrix product with batches with a CSC matrix:
//
//   rocsparse_spmm
//
// for the index types and precisions of the YAML suite. They replace the bad-argument part of
// clients/testings/testing_spmm_batched_csc.cpp, which was driven by the YAML integration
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
    class SpmmBatchedCscBadArg : public ::testing::Test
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
    };

    TYPED_TEST_SUITE_P(SpmmBatchedCscBadArg);

    // ----- invalid arguments --------------------------------------------------
    // Batches of A, B and C that do not combine into C_i = A_i * B_i, C_i = A * B_i,
    // C_i = A_i * B or C_i = A * B are rejected, and so is a C whose batch count differs.
    TYPED_TEST_P(SpmmBatchedCscBadArg, invalid_batch_count)
    {
        struct batch_case
        {
            const char* name;
            int         batch_count_A;
            int64_t     offsets_batch_stride_A;
            int64_t     rows_values_batch_stride_A;
            int         batch_count_B;
            int64_t     batch_stride_B;
            int         batch_count_C;
            int64_t     batch_stride_C;
        };

        const int64_t m = TestFixture::safe_size, n = TestFixture::safe_size,
                      k = TestFixture::safe_size, nnz = TestFixture::safe_size;
        const batch_case cases[] = {
            {"C_i = A * B_i", 1, 0, 0, 10, k * n, 5, m * n},
            {"C_i = A_i * B", 10, k + 1, nnz, 1, 0, 5, m * n},
            {"C_i = A_i * B_i", 10, k + 1, nnz, 10, k * n, 5, m * n},
        };

        for(const batch_case& c : cases)
        {
            SCOPED_TRACE(::testing::Message() << "batches: " << c.name);
            ASSERT_EQ(rocsparse_csc_set_strided_batch(this->local_mat,
                                                      c.batch_count_A,
                                                      c.offsets_batch_stride_A,
                                                      c.rows_values_batch_stride_A),
                      rocsparse_status_success);
            ASSERT_EQ(
                rocsparse_dnmat_set_strided_batch(this->local_B, c.batch_count_B, c.batch_stride_B),
                rocsparse_status_success);
            ASSERT_EQ(
                rocsparse_dnmat_set_strided_batch(this->local_C, c.batch_count_C, c.batch_stride_C),
                rocsparse_status_success);

            // The library rejects the batches deep inside the routine, without naming an
            // argument: only the status is checked.
            const rocsparse_status status = this->valid_spmm.call();
            ASSERT_EQ(status, rocsparse_status_invalid_value)
                << "returned " << rocsparse_get_status_name(status);
        }
    }

    REGISTER_TYPED_TEST_SUITE_P(SpmmBatchedCscBadArg, invalid_batch_count);

    // The pre_checkin prefix is kept from when these tests lived in rocsparse-test,
    // so existing --gtest_filter=*pre_checkin* patterns still select them.
    INSTANTIATE_TYPED_TEST_SUITE_P(pre_checkin,
                                   SpmmBatchedCscBadArg,
                                   bad_arg_ut::all_index_pair_value_types,
                                   bad_arg_ut::index_pair_value_name);
}
