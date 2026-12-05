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
// Bad-argument unit tests of the generic sort of a sparse matrix with a CSC matrix:
//
//   rocsparse_spsort_buffer_size, rocsparse_spsort, rocsparse_spsort_set_input
//
// for the index types and precisions of the YAML suite. They replace the bad-argument part of
// clients/testings/testing_spsort_csc.cpp, which was driven by the YAML integration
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

// ROCSPARSE_WITH_SPSORT gates these routines in the library headers and sources.
#ifdef ROCSPARSE_WITH_SPSORT

namespace
{
    using bad_arg_ut::bad_arg_case;
    using bad_arg_ut::fake_pointer;

    // A device array of zeros: the library reads the arrays of a matrix it sorts.
    template <typename X>
    struct device_array
    {
        X* ptr = nullptr;
        explicit device_array(size_t n)
        {
            bad_arg_ut::hip_check(hipMalloc(reinterpret_cast<void**>(&ptr), sizeof(X) * n),
                                  "hipMalloc");
            const hipError_t status = hipMemset(ptr, 0, sizeof(X) * n);
            if(status != hipSuccess)
            {
                (void)hipFree(ptr);
            }
            bad_arg_ut::hip_check(status, "hipMemset");
        }
        ~device_array()
        {
            (void)hipFree(ptr);
        }
        device_array(const device_array&)            = delete;
        device_array& operator=(const device_array&) = delete;
        X*            get() const
        {
            return ptr;
        }
    };
    // The arguments of rocsparse_spsort_buffer_size, in API order.
    struct buffer_size_args
    {
        rocsparse_handle            handle;
        rocsparse_spsort_descr      descr;
        rocsparse_const_spmat_descr source;
        rocsparse_spmat_descr       target;
        rocsparse_spsort_stage      stage;
        size_t*                     buffer_size_in_bytes;
        rocsparse_error*            p_error;

        rocsparse_status call() const
        {
            return rocsparse_spsort_buffer_size(
                handle, descr, source, target, stage, buffer_size_in_bytes, p_error);
        }
    };

    // The arguments of rocsparse_spsort, in API order.
    struct compute_args
    {
        rocsparse_handle            handle;
        rocsparse_spsort_descr      descr;
        rocsparse_const_spmat_descr source;
        rocsparse_spmat_descr       target;
        rocsparse_spsort_stage      stage;
        size_t                      buffer_size_in_bytes;
        void*                       buffer;
        rocsparse_error*            p_error;

        rocsparse_status call() const
        {
            return rocsparse_spsort(
                handle, descr, source, target, stage, buffer_size_in_bytes, buffer, p_error);
        }
    };

    // The arguments of rocsparse_spsort_set_input, in API order.
    struct set_input_args
    {
        rocsparse_handle       handle;
        rocsparse_spsort_descr descr;
        rocsparse_spsort_input input;
        const void*            data;
        size_t                 data_size_in_bytes;
        rocsparse_error*       p_error;

        rocsparse_status call() const
        {
            return rocsparse_spsort_set_input(
                handle, descr, input, data, data_size_in_bytes, p_error);
        }
    };

    template <typename Types>
    class SpsortCscBadArg : public ::testing::Test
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
                                        rocsparse_ut::dt_of<T>(),
                                        true};

        // Arguments that pass validation, one set per phase.
        buffer_size_args valid_buffer_size{};
        compute_args     valid_compute{};
        set_input_args   valid_set_input{};

        void SetUp() override
        {
            valid_buffer_size.handle               = local_handle;
            valid_buffer_size.descr                = fake_pointer<rocsparse_spsort_descr>();
            valid_buffer_size.source               = local_mat;
            valid_buffer_size.target               = local_mat;
            valid_buffer_size.stage                = rocsparse_spsort_stage_analysis;
            valid_buffer_size.buffer_size_in_bytes = fake_pointer<size_t*>();
            valid_buffer_size.p_error              = nullptr;

            valid_compute.handle               = local_handle;
            valid_compute.descr                = fake_pointer<rocsparse_spsort_descr>();
            valid_compute.source               = local_mat;
            valid_compute.target               = local_mat;
            valid_compute.stage                = rocsparse_spsort_stage_analysis;
            valid_compute.buffer_size_in_bytes = 10;
            valid_compute.buffer               = fake_pointer();
            valid_compute.p_error              = nullptr;

            valid_set_input.handle             = local_handle;
            valid_set_input.descr              = fake_pointer<rocsparse_spsort_descr>();
            valid_set_input.input              = rocsparse_spsort_input_alg;
            valid_set_input.data               = fake_pointer<const void*>();
            valid_set_input.data_size_in_bytes = sizeof(rocsparse_spsort_alg);
            valid_set_input.p_error            = nullptr;
        }

        // Every argument of rocsparse_spsort_buffer_size, in API order, except p_error: the error descriptor is optional.
        static std::vector<bad_arg_case<buffer_size_args>> buffer_size_cases()
        {
            using args = buffer_size_args;
            return {
                // clang-format off
                {"handle", 0, [](args& a) { a.handle = nullptr; }, rocsparse_status_invalid_handle},
                {"descr", 1, [](args& a) { a.descr = nullptr; }, rocsparse_status_invalid_pointer},
                {"source", 2, [](args& a) { a.source = nullptr; }, rocsparse_status_invalid_pointer},
                {"target", 3, [](args& a) { a.target = nullptr; }, rocsparse_status_invalid_pointer},
                {"stage", 4, [](args& a) { a.stage = static_cast<rocsparse_spsort_stage>(-1); }, rocsparse_status_invalid_value},
                {"buffer_size_in_bytes", 5, [](args& a) { a.buffer_size_in_bytes = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }

        // Every argument of rocsparse_spsort, in API order, except buffer_size_in_bytes and p_error: a size and an optional descriptor.
        static std::vector<bad_arg_case<compute_args>> compute_cases()
        {
            using args = compute_args;
            return {
                // clang-format off
                {"handle", 0, [](args& a) { a.handle = nullptr; }, rocsparse_status_invalid_handle},
                {"descr", 1, [](args& a) { a.descr = nullptr; }, rocsparse_status_invalid_pointer},
                {"source", 2, [](args& a) { a.source = nullptr; }, rocsparse_status_invalid_pointer},
                {"target", 3, [](args& a) { a.target = nullptr; }, rocsparse_status_invalid_pointer},
                {"stage", 4, [](args& a) { a.stage = static_cast<rocsparse_spsort_stage>(-1); }, rocsparse_status_invalid_value},
                {"buffer", 6, [](args& a) { a.buffer = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }

        // Every argument of rocsparse_spsort_set_input, in API order, except input_size_in_bytes and p_error: the size is checked against
        // the input, and the error descriptor is optional.
        static std::vector<bad_arg_case<set_input_args>> set_input_cases()
        {
            using args = set_input_args;
            return {
                // clang-format off
                {"handle", 0, [](args& a) { a.handle = nullptr; }, rocsparse_status_invalid_handle},
                {"descr", 1, [](args& a) { a.descr = nullptr; }, rocsparse_status_invalid_pointer},
                {"input", 2, [](args& a) { a.input = static_cast<rocsparse_spsort_input>(-1); }, rocsparse_status_invalid_value},
                {"data", 3, [](args& a) { a.data = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }
    };

    TYPED_TEST_SUITE_P(SpsortCscBadArg);

    // ----- invalid arguments --------------------------------------------------
    TYPED_TEST_P(SpsortCscBadArg, buffer_size_invalid_argument)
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

    TYPED_TEST_P(SpsortCscBadArg, compute_invalid_argument)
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

    TYPED_TEST_P(SpsortCscBadArg, set_input_invalid_argument)
    {
        for(const auto& c : TestFixture::set_input_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            set_input_args args = this->valid_set_input;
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

    // The direction is ignored, the batches must combine, and only floating point types are sorted.
    TYPED_TEST_P(SpsortCscBadArg, direction_batches_and_data_types)
    {
        using I                              = typename TestFixture::I;
        using J                              = typename TestFixture::J;
        using T                              = typename TestFixture::T;
        const int64_t              safe_size = TestFixture::safe_size;
        rocsparse_handle           handle    = this->local_handle;
        const rocsparse_spsort_alg alg       = rocsparse_spsort_alg_default;
        const rocsparse_indextype  itype     = bad_arg_ut::index_type_of<I>();
        const rocsparse_indextype  jtype     = bad_arg_ut::index_type_of<J>();
        const rocsparse_datatype   ttype     = rocsparse_ut::dt_of<T>();
        device_array<I>            offsets(safe_size + 1);
        device_array<J>            indices(safe_size);
        device_array<T>            values(safe_size);
        size_t                     buffer_size = 0;

        // The direction is not needed, and is ignored if it is set.
        {
            rocsparse_local_spmat mat(safe_size,
                                      safe_size,
                                      safe_size,
                                      offsets.get(),
                                      indices.get(),
                                      values.get(),
                                      itype,
                                      jtype,
                                      rocsparse_index_base_zero,
                                      ttype,
                                      true);
            for(const int which : {0, 1, 2})
            {
                bad_arg_ut::local_spsort_descr d(handle);
                ASSERT_EQ(rocsparse_spsort_set_input(
                              handle, d, rocsparse_spsort_input_alg, &alg, sizeof(alg), nullptr),
                          rocsparse_status_success);
                if(which > 0)
                {
                    const rocsparse_direction dir
                        = which == 1 ? rocsparse_direction_row : rocsparse_direction_column;
                    ASSERT_EQ(rocsparse_spsort_set_input(handle,
                                                         d,
                                                         rocsparse_spsort_input_direction,
                                                         &dir,
                                                         sizeof(dir),
                                                         nullptr),
                              rocsparse_status_success);
                }
                ASSERT_EQ(rocsparse_spsort_buffer_size(handle,
                                                       d,
                                                       mat,
                                                       mat,
                                                       rocsparse_spsort_stage_analysis,
                                                       &buffer_size,
                                                       nullptr),
                          rocsparse_status_success);
            }
        }

        // Batches.
        bad_arg_ut::local_spsort_descr descr(handle);
        ASSERT_EQ(rocsparse_spsort_set_input(
                      handle, descr, rocsparse_spsort_input_alg, &alg, sizeof(alg), nullptr),
                  rocsparse_status_success);
        struct batch_case
        {
            int64_t count_A, offsets_A, columns_values_A, count_B, offsets_B, columns_values_B;
            rocsparse_status status;
        };
        const int64_t n = safe_size;
        // clang-format off
        const batch_case cases[] = {
            // A single source matrix with zero batch strides is sorted into every batch.
            {1, 0, 0, 2, n + 1, n, rocsparse_status_success},
            {1, 0, 0, 2, 0, n, rocsparse_status_success},
            // Different batch counts.
            {3, n + 1, 0, 2, n + 1, n, rocsparse_status_invalid_value},
            {3, 0, n, 2, n + 1, n, rocsparse_status_invalid_value},
            {2, n + 1, n, 3, n + 1, n, rocsparse_status_invalid_value},
            {2, n + 1, n, 1, 0, 0, rocsparse_status_invalid_value},
            // Batch strides that make the batches overlap.
            {2, n + 1, n - 1, 2, n + 1, n, rocsparse_status_invalid_size},
            {2, n + 1, n, 2, n + 1, n - 1, rocsparse_status_invalid_size},
            {2, n, n, 2, n + 1, n, rocsparse_status_invalid_size},
            {2, n + 1, n, 2, n, n, rocsparse_status_invalid_size},
            {1, 0, 0, 2, n + 1, 0, rocsparse_status_invalid_size},
            // Either matrix may share its offsets between batches.
            {2, n + 1, n, 2, 0, n, rocsparse_status_success},
            {2, 0, n, 2, 0, n, rocsparse_status_success},
            {2, 0, n, 2, n + 1, n, rocsparse_status_success},
        };
        // clang-format on
        for(const batch_case& c : cases)
        {
            SCOPED_TRACE(::testing::Message() << "A: " << c.count_A << ", " << c.offsets_A << ", "
                                              << c.columns_values_A << " B: " << c.count_B << ", "
                                              << c.offsets_B << ", " << c.columns_values_B);
            rocsparse_local_spmat mat_A(safe_size,
                                        safe_size,
                                        safe_size,
                                        offsets.get(),
                                        indices.get(),
                                        values.get(),
                                        itype,
                                        jtype,
                                        rocsparse_index_base_zero,
                                        ttype,
                                        true);
            rocsparse_local_spmat mat_B(safe_size,
                                        safe_size,
                                        safe_size,
                                        offsets.get(),
                                        indices.get(),
                                        values.get(),
                                        itype,
                                        jtype,
                                        rocsparse_index_base_zero,
                                        ttype,
                                        true);
            ASSERT_EQ(
                rocsparse_csc_set_strided_batch(mat_A, c.count_A, c.offsets_A, c.columns_values_A),
                rocsparse_status_success);
            ASSERT_EQ(
                rocsparse_csc_set_strided_batch(mat_B, c.count_B, c.offsets_B, c.columns_values_B),
                rocsparse_status_success);
            ASSERT_EQ(rocsparse_spsort_buffer_size(handle,
                                                   descr,
                                                   mat_A,
                                                   mat_B,
                                                   rocsparse_spsort_stage_analysis,
                                                   &buffer_size,
                                                   nullptr),
                      c.status);
            if(c.status != rocsparse_status_success)
                ASSERT_EQ(rocsparse_spsort(handle,
                                           descr,
                                           mat_A,
                                           mat_B,
                                           rocsparse_spsort_stage_analysis,
                                           0,
                                           nullptr,
                                           nullptr),
                          c.status);
        }

        // Unsupported data types.
        descr.reset();
        ASSERT_EQ(rocsparse_spsort_set_input(
                      handle, descr, rocsparse_spsort_input_alg, &alg, sizeof(alg), nullptr),
                  rocsparse_status_success);
        for(const rocsparse_datatype unsupported :
            {rocsparse_datatype_u8_r, rocsparse_datatype_i32_r, rocsparse_datatype_u32_r})
        {
            SCOPED_TRACE(::testing::Message() << "data type " << static_cast<int>(unsupported));
            rocsparse_local_spmat mat_A(safe_size,
                                        safe_size,
                                        safe_size,
                                        offsets.get(),
                                        indices.get(),
                                        values.get(),
                                        itype,
                                        jtype,
                                        rocsparse_index_base_zero,
                                        unsupported,
                                        true);
            rocsparse_local_spmat mat_B(safe_size,
                                        safe_size,
                                        safe_size,
                                        offsets.get(),
                                        indices.get(),
                                        values.get(),
                                        itype,
                                        jtype,
                                        rocsparse_index_base_zero,
                                        unsupported,
                                        true);
            ASSERT_EQ(rocsparse_spsort_buffer_size(handle,
                                                   descr,
                                                   mat_A,
                                                   mat_B,
                                                   rocsparse_spsort_stage_analysis,
                                                   &buffer_size,
                                                   nullptr),
                      rocsparse_status_invalid_value);
            ASSERT_EQ(rocsparse_spsort(handle,
                                       descr,
                                       mat_A,
                                       mat_B,
                                       rocsparse_spsort_stage_analysis,
                                       0,
                                       nullptr,
                                       nullptr),
                      rocsparse_status_invalid_value);
        }
    }

    REGISTER_TYPED_TEST_SUITE_P(SpsortCscBadArg,
                                buffer_size_invalid_argument,
                                compute_invalid_argument,
                                set_input_invalid_argument,
                                direction_batches_and_data_types);

    // The pre_checkin prefix is kept from when these tests lived in rocsparse-test,
    // so existing --gtest_filter=*pre_checkin* patterns still select them.
    INSTANTIATE_TYPED_TEST_SUITE_P(pre_checkin,
                                   SpsortCscBadArg,
                                   bad_arg_ut::all_index_pair_value_types,
                                   bad_arg_ut::index_pair_value_name);
}

#endif // ROCSPARSE_WITH_SPSORT
