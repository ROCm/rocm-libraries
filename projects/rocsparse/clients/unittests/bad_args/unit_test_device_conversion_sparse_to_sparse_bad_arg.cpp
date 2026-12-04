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
// Bad-argument unit tests of the conversion of a sparse matrix to another sparse matrix with a CSR matrix:
//
//   rocsparse_create_sparse_to_sparse_descr, rocsparse_sparse_to_sparse_permissive, rocsparse_sparse_to_sparse_buffer_size, rocsparse_sparse_to_sparse
//
// for the index types and precisions of the YAML suite. They replace the bad-argument part of
// clients/testings/testing_sparse_to_sparse.cpp, which was driven by the YAML integration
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

    // The arguments of rocsparse_create_sparse_to_sparse_descr, in API order.
    struct create_descr_args
    {
        rocsparse_sparse_to_sparse_descr* descr;
        rocsparse_const_spmat_descr       source;
        rocsparse_spmat_descr             target;
        rocsparse_sparse_to_sparse_alg    alg;

        rocsparse_status call() const
        {
            return rocsparse_create_sparse_to_sparse_descr(descr, source, target, alg);
        }
    };

    // The arguments of rocsparse_sparse_to_sparse_permissive, in API order.
    struct permissive_args
    {
        rocsparse_sparse_to_sparse_descr descr;

        rocsparse_status call() const
        {
            return rocsparse_sparse_to_sparse_permissive(descr);
        }
    };

    // The arguments of rocsparse_sparse_to_sparse_buffer_size, in API order.
    struct buffer_size_args
    {
        rocsparse_handle                 handle;
        rocsparse_sparse_to_sparse_descr descr;
        rocsparse_const_spmat_descr      source;
        rocsparse_spmat_descr            target;
        rocsparse_sparse_to_sparse_stage stage;
        size_t*                          buffer_size_in_bytes;

        rocsparse_status call() const
        {
            return rocsparse_sparse_to_sparse_buffer_size(
                handle, descr, source, target, stage, buffer_size_in_bytes);
        }
    };

    // The arguments of rocsparse_sparse_to_sparse, in API order.
    struct compute_args
    {
        rocsparse_handle                 handle;
        rocsparse_sparse_to_sparse_descr descr;
        rocsparse_const_spmat_descr      source;
        rocsparse_spmat_descr            target;
        rocsparse_sparse_to_sparse_stage stage;
        size_t                           buffer_size_in_bytes;
        void*                            buffer;

        rocsparse_status call() const
        {
            return rocsparse_sparse_to_sparse(
                handle, descr, source, target, stage, buffer_size_in_bytes, buffer);
        }
    };

    template <typename Types>
    class SparseToSparseBadArg : public ::testing::Test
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
        rocsparse_local_spmat local_target{safe_size,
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
        create_descr_args valid_create_descr{};
        permissive_args   valid_permissive{};
        buffer_size_args  valid_buffer_size{};
        compute_args      valid_compute{};

        void SetUp() override
        {
            valid_create_descr.descr  = fake_pointer<rocsparse_sparse_to_sparse_descr*>();
            valid_create_descr.source = local_mat;
            valid_create_descr.target = local_target;
            valid_create_descr.alg    = rocsparse_sparse_to_sparse_alg_default;

            valid_permissive.descr = fake_pointer<rocsparse_sparse_to_sparse_descr>();

            valid_buffer_size.handle = local_handle;
            valid_buffer_size.descr  = fake_pointer<rocsparse_sparse_to_sparse_descr>();
            valid_buffer_size.source = local_mat;
            valid_buffer_size.target = local_target;
            valid_buffer_size.stage  = rocsparse_sparse_to_sparse_stage_analysis;
            valid_buffer_size.buffer_size_in_bytes = fake_pointer<size_t*>();

            valid_compute.handle               = local_handle;
            valid_compute.descr                = fake_pointer<rocsparse_sparse_to_sparse_descr>();
            valid_compute.source               = local_mat;
            valid_compute.target               = local_target;
            valid_compute.stage                = rocsparse_sparse_to_sparse_stage_analysis;
            valid_compute.buffer_size_in_bytes = 100;
            valid_compute.buffer               = fake_pointer();
        }

        // Every argument of rocsparse_create_sparse_to_sparse_descr, in API order.
        static std::vector<bad_arg_case<create_descr_args>> create_descr_cases()
        {
            using args = create_descr_args;
            return {
                // clang-format off
                {"descr", 0, [](args& a) { a.descr = nullptr; }, rocsparse_status_invalid_pointer},
                {"source", 1, [](args& a) { a.source = nullptr; }, rocsparse_status_invalid_pointer},
                {"target", 2, [](args& a) { a.target = nullptr; }, rocsparse_status_invalid_pointer},
                {"alg", 3, [](args& a) { a.alg = static_cast<rocsparse_sparse_to_sparse_alg>(-1); }, rocsparse_status_invalid_value},
                // clang-format on
            };
        }

        // Every argument of rocsparse_sparse_to_sparse_permissive, in API order.
        static std::vector<bad_arg_case<permissive_args>> permissive_cases()
        {
            using args = permissive_args;
            return {
                // clang-format off
                {"descr", 0, [](args& a) { a.descr = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }

        // Every argument of rocsparse_sparse_to_sparse_buffer_size, in API order.
        static std::vector<bad_arg_case<buffer_size_args>> buffer_size_cases()
        {
            using args = buffer_size_args;
            return {
                // clang-format off
                {"handle", 0, [](args& a) { a.handle = nullptr; }, rocsparse_status_invalid_handle},
                {"descr", 1, [](args& a) { a.descr = nullptr; }, rocsparse_status_invalid_pointer},
                {"source", 2, [](args& a) { a.source = nullptr; }, rocsparse_status_invalid_pointer},
                {"target", 3, [](args& a) { a.target = nullptr; }, rocsparse_status_invalid_pointer},
                {"stage", 4, [](args& a) { a.stage = static_cast<rocsparse_sparse_to_sparse_stage>(-1); }, rocsparse_status_invalid_value},
                {"buffer_size_in_bytes", 5, [](args& a) { a.buffer_size_in_bytes = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }

        // Every argument of rocsparse_sparse_to_sparse, in API order, except buffer_size_in_bytes: it is a size, not an address.
        static std::vector<bad_arg_case<compute_args>> compute_cases()
        {
            using args = compute_args;
            return {
                // clang-format off
                {"handle", 0, [](args& a) { a.handle = nullptr; }, rocsparse_status_invalid_handle},
                {"descr", 1, [](args& a) { a.descr = nullptr; }, rocsparse_status_invalid_pointer},
                {"source", 2, [](args& a) { a.source = nullptr; }, rocsparse_status_invalid_pointer},
                {"target", 3, [](args& a) { a.target = nullptr; }, rocsparse_status_invalid_pointer},
                {"stage", 4, [](args& a) { a.stage = static_cast<rocsparse_sparse_to_sparse_stage>(-1); }, rocsparse_status_invalid_value},
                {"buffer", 6, [](args& a) { a.buffer = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }
    };

    TYPED_TEST_SUITE_P(SparseToSparseBadArg);

    // ----- invalid arguments --------------------------------------------------
    TYPED_TEST_P(SparseToSparseBadArg, create_descr_invalid_argument)
    {
        for(const auto& c : TestFixture::create_descr_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            create_descr_args args = this->valid_create_descr;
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

    TYPED_TEST_P(SparseToSparseBadArg, permissive_invalid_argument)
    {
        for(const auto& c : TestFixture::permissive_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            permissive_args args = this->valid_permissive;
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

    TYPED_TEST_P(SparseToSparseBadArg, buffer_size_invalid_argument)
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

    TYPED_TEST_P(SparseToSparseBadArg, compute_invalid_argument)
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

    REGISTER_TYPED_TEST_SUITE_P(SparseToSparseBadArg,
                                create_descr_invalid_argument,
                                permissive_invalid_argument,
                                buffer_size_invalid_argument,
                                compute_invalid_argument);

    // The pre_checkin prefix is kept from when these tests lived in rocsparse-test,
    // so existing --gtest_filter=*pre_checkin* patterns still select them.
    INSTANTIATE_TYPED_TEST_SUITE_P(pre_checkin,
                                   SparseToSparseBadArg,
                                   bad_arg_ut::all_index_pair_value_types,
                                   bad_arg_ut::index_pair_value_name);
}
