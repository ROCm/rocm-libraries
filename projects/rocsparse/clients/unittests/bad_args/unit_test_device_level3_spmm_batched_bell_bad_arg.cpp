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
// with a blocked ELL matrix and batched dense matrices:
//
//   rocsparse_spmm
//
// for the index types (i32, i64) and the four precisions (s, d, c, z) of the YAML
// integration suite. They replace the bad-argument part of
// clients/testings/testing_spmm_batched_bell.cpp.
//
// The blocked ELL format does not support batches. Every case starts from one set
// of arguments that passes validation, gives the dense matrices B and C a batch
// that the format cannot handle and checks that the library rejects it, and which
// argument it blames. The valid set uses the fake address 0x4 for every array and
// for the two buffer arguments: the library must reject the call during argument
// validation, before any array is read or any kernel is launched, so no device
// memory is needed (a dereference would crash, which is itself a failure of the
// test).
//
#include "../../include/utility.hpp"
#include "../unit_test_utils.hpp"
#include "unit_test_bad_arg_utils.hpp"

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

    // One batch configuration of the dense matrices B and C, the status it must
    // produce and the argument the library must blame for it. The matrix A has the
    // default batch of 1.
    struct batch_case
    {
        // What the batches stand for, in the notation of the integration test.
        const char* name;
        int         batch_count_B;
        int64_t     batch_stride_B;
        int         batch_count_C;
        int64_t     batch_stride_C;
        // Name of the argument as the library spells it, and its position (0 based).
        const char* blamed;
        int         index;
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

    // Index type I of the column indices, and the precision T of the values, of the
    // dense matrices and of the computation.
    template <typename I, typename T>
    struct spmm_types
    {
        using index = I;
        using value = T;
    };

    // Names of the combinations in the test names: SpmmBatchedBellBadArg/i32_s, ...
    struct combination_name
    {
        template <typename Types>
        static std::string GetName(int)
        {
            std::string name;
            name += std::is_same<typename Types::index, int32_t>{} ? "i32" : "i64";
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
    class SpmmBatchedBellBadArg : public ::testing::Test
    {
    protected:
        using T = typename Types::value;

        static constexpr int64_t safe_size = 100;

        // Created first, so it is destroyed after the descriptors that use it. A
        // failed creation throws, and gtest reports it as a failure of this test.
        rocsparse_local_handle local_handle;

        T h_alpha = static_cast<T>(1);
        T h_beta  = static_cast<T>(0);

        // The blocked ELL matrix A is m x k, with one block of safe_size x safe_size
        // and safe_size ELL columns, and the dense B and C are k x n and m x n. Each
        // descriptor is destroyed before the handle, as they are declared after it.
        static constexpr int64_t m = safe_size;
        static constexpr int64_t n = safe_size;
        static constexpr int64_t k = safe_size;

        rocsparse_local_spmat local_mat_A{m,
                                          k,
                                          rocsparse_direction_row,
                                          safe_size,
                                          safe_size,
                                          fake_pointer(),
                                          fake_pointer(),
                                          index_type_of<typename Types::index>(),
                                          rocsparse_index_base_zero,
                                          rocsparse_ut::dt_of<T>()};
        rocsparse_local_dnmat local_mat_B{
            k, n, k, fake_pointer(), rocsparse_ut::dt_of<T>(), rocsparse_order_column};
        rocsparse_local_dnmat local_mat_C{
            m, n, m, fake_pointer(), rocsparse_ut::dt_of<T>(), rocsparse_order_column};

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

        // Batches of B and C that the blocked ELL format rejects. The library checks
        // the batch of A, then of B, then of C, and blames the first one that is not 1.
        static std::vector<batch_case> batch_cases()
        {
            return {
                // clang-format off
                // C_i = A * B_i: B is batched, and C has a different batch count.
                {"C_i = A * B_i", 10, k * n, 5, m * n, "batch_count_B", 16},
                // C_i = A_i * B: B is not batched, but C is.
                {"C_i = A_i * B", 1, 0, 5, m * n, "batch_count_C", 22},
                // clang-format on
            };
        }
    };

    using combinations = ::testing::Types<spmm_types<int32_t, float>,
                                          spmm_types<int32_t, double>,
                                          spmm_types<int32_t, rocsparse_float_complex>,
                                          spmm_types<int32_t, rocsparse_double_complex>,
                                          spmm_types<int64_t, float>,
                                          spmm_types<int64_t, double>,
                                          spmm_types<int64_t, rocsparse_float_complex>,
                                          spmm_types<int64_t, rocsparse_double_complex>>;
    TYPED_TEST_SUITE_P(SpmmBatchedBellBadArg);

    // ----- invalid batches ----------------------------------------------------
    TYPED_TEST_P(SpmmBatchedBellBadArg, invalid_batch_count)
    {
        for(const auto& c : TestFixture::batch_cases())
        {
            SCOPED_TRACE(::testing::Message() << "batches: " << c.name);
            ASSERT_EQ(rocsparse_dnmat_set_strided_batch(
                          this->local_mat_B, c.batch_count_B, c.batch_stride_B),
                      rocsparse_status_success);
            ASSERT_EQ(rocsparse_dnmat_set_strided_batch(
                          this->local_mat_C, c.batch_count_C, c.batch_stride_C),
                      rocsparse_status_success);

            // Created before the call so the library records which argument it rejects.
            bad_arg_ut::bad_arg_recorder recorder;
            const rocsparse_status       status = this->valid.call();
            ASSERT_EQ(status, rocsparse_status_invalid_value)
                << "returned " << rocsparse_get_status_name(status) << ", expected "
                << rocsparse_get_status_name(rocsparse_status_invalid_value);
            ASSERT_EQ(recorder.name(), c.blamed) << "the library blamed a different argument";
            ASSERT_EQ(recorder.index(), c.index) << "the library reported a different position";
        }
    }

    REGISTER_TYPED_TEST_SUITE_P(SpmmBatchedBellBadArg, invalid_batch_count);

    // The pre_checkin prefix is kept from when these tests lived in rocsparse-test,
    // so existing --gtest_filter=*pre_checkin* patterns still select them.
    INSTANTIATE_TYPED_TEST_SUITE_P(pre_checkin,
                                   SpmmBatchedBellBadArg,
                                   combinations,
                                   combination_name);
}
