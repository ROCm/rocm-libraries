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
// Bad-argument unit tests of the creation and the queries of a const spvec descriptor:
//
//   rocsparse_create_const_spvec_descr, rocsparse_const_spvec_get, rocsparse_spvec_get_index_base, rocsparse_const_spvec_get_values
//
// for the index types and precisions of the YAML suite. They replace the bad-argument part of
// clients/testings/testing_const_spvec_descr.cpp, which was driven by the YAML integration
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

    // The arguments of rocsparse_create_const_spvec_descr, in API order.
    struct create_args
    {
        rocsparse_const_spvec_descr* descr;
        int64_t                      size;
        int64_t                      nnz;
        const void*                  indices;
        const void*                  values;
        rocsparse_indextype          idx_type;
        rocsparse_index_base         idx_base;
        rocsparse_datatype           data_type;

        rocsparse_status call() const
        {
            return rocsparse_create_const_spvec_descr(
                descr, size, nnz, indices, values, idx_type, idx_base, data_type);
        }
    };

    // The arguments of rocsparse_const_spvec_get, in API order.
    struct const_spvec_get_args
    {
        rocsparse_const_spvec_descr descr;
        int64_t*                    size;
        int64_t*                    nnz;
        const void**                indices;
        const void**                values;
        rocsparse_indextype*        idx_type;
        rocsparse_index_base*       idx_base;
        rocsparse_datatype*         data_type;

        rocsparse_status call() const
        {
            return rocsparse_const_spvec_get(
                descr, size, nnz, indices, values, idx_type, idx_base, data_type);
        }
    };

    // The arguments of rocsparse_spvec_get_index_base, in API order.
    struct spvec_get_index_base_args
    {
        rocsparse_const_spvec_descr descr;
        rocsparse_index_base*       idx_base;

        rocsparse_status call() const
        {
            return rocsparse_spvec_get_index_base(descr, idx_base);
        }
    };

    // The arguments of rocsparse_const_spvec_get_values, in API order.
    struct const_spvec_get_values_args
    {
        rocsparse_const_spvec_descr descr;
        const void**                values;

        rocsparse_status call() const
        {
            return rocsparse_const_spvec_get_values(descr, values);
        }
    };

    template <typename Types>
    class ConstSpvecDescrBadArg : public ::testing::Test
    {
    protected:
        using I = typename Types::index;
        using T = typename Types::value;

        static constexpr int64_t safe_size = 100;

        // Created first, so it is destroyed after the descriptors that use it. A
        // failed creation throws, and gtest reports it as a failure of this test.
        rocsparse_local_handle      local_handle;
        int64_t                     out_size{};
        int64_t                     out_nnz{};
        const void*                 out_indices{};
        const void*                 out_values{};
        rocsparse_indextype         out_idx_type{};
        rocsparse_index_base        out_idx_base{};
        rocsparse_datatype          out_data_type{};
        rocsparse_const_spvec_descr created{};
        rocsparse_const_spvec_descr d{};

        // Each descriptor is destroyed before the handle, as they are declared after it.

        // Arguments that pass validation, one set per phase.
        create_args                 valid_create{};
        const_spvec_get_args        valid_const_spvec_get{};
        spvec_get_index_base_args   valid_spvec_get_index_base{};
        const_spvec_get_values_args valid_const_spvec_get_values{};

        void SetUp() override
        {
            ASSERT_EQ(rocsparse_create_const_spvec_descr(&d,
                                                         safe_size,
                                                         safe_size,
                                                         fake_pointer(),
                                                         fake_pointer(),
                                                         bad_arg_ut::index_type_of<I>(),
                                                         rocsparse_index_base_zero,
                                                         rocsparse_ut::dt_of<T>()),
                      rocsparse_status_success);
            valid_create.descr     = &created;
            valid_create.size      = safe_size;
            valid_create.nnz       = safe_size;
            valid_create.indices   = fake_pointer();
            valid_create.values    = fake_pointer();
            valid_create.idx_type  = bad_arg_ut::index_type_of<I>();
            valid_create.idx_base  = rocsparse_index_base_zero;
            valid_create.data_type = rocsparse_ut::dt_of<T>();

            valid_const_spvec_get.descr     = d;
            valid_const_spvec_get.size      = &out_size;
            valid_const_spvec_get.nnz       = &out_nnz;
            valid_const_spvec_get.indices   = &out_indices;
            valid_const_spvec_get.values    = &out_values;
            valid_const_spvec_get.idx_type  = &out_idx_type;
            valid_const_spvec_get.idx_base  = &out_idx_base;
            valid_const_spvec_get.data_type = &out_data_type;

            valid_spvec_get_index_base.descr    = d;
            valid_spvec_get_index_base.idx_base = &out_idx_base;

            valid_const_spvec_get_values.descr  = d;
            valid_const_spvec_get_values.values = &out_values;
        }

        void TearDown() override
        {
            (void)rocsparse_destroy_spvec_descr(d);
            (void)rocsparse_destroy_spvec_descr(created);
        }

        // Checks the status of a create call that wrote to created, and destroys
        // the descriptor if the call made one.
        void check_create(const char* what, rocsparse_status status, rocsparse_status expected)
        {
            rocsparse_status destroy_status = rocsparse_status_success;
            if(status == rocsparse_status_success)
            {
                destroy_status = rocsparse_destroy_spvec_descr(created);
            }
            // The descriptor is gone: forget it, so that a failed check below does not
            // make TearDown destroy it a second time.
            created = nullptr;
            ASSERT_EQ(status, expected) << what;
            ASSERT_EQ(destroy_status, rocsparse_status_success) << what;
        }

        // Every argument of rocsparse_create_const_spvec_descr, in API order.
        static std::vector<bad_arg_case<create_args>> create_cases()
        {
            using args = create_args;
            return {
                // clang-format off
                {"descr", 0, [](args& a) { a.descr = nullptr; }, rocsparse_status_invalid_pointer},
                {"size", 1, [](args& a) { a.size = -1; }, rocsparse_status_invalid_size},
                {"nnz", 2, [](args& a) { a.nnz = -1; }, rocsparse_status_invalid_size},
                {"indices", 3, [](args& a) { a.indices = nullptr; }, rocsparse_status_invalid_pointer},
                {"values", 4, [](args& a) { a.values = nullptr; }, rocsparse_status_invalid_pointer},
                {"idx_type", 5, [](args& a) { a.idx_type = static_cast<rocsparse_indextype>(-1); }, rocsparse_status_invalid_value},
                {"idx_base", 6, [](args& a) { a.idx_base = static_cast<rocsparse_index_base>(-1); }, rocsparse_status_invalid_value},
                {"data_type", 7, [](args& a) { a.data_type = static_cast<rocsparse_datatype>(-1); }, rocsparse_status_invalid_value},
                // clang-format on
            };
        }

        // Every argument of rocsparse_const_spvec_get, in API order.
        static std::vector<bad_arg_case<const_spvec_get_args>> const_spvec_get_cases()
        {
            using args = const_spvec_get_args;
            return {
                // clang-format off
                {"descr", 0, [](args& a) { a.descr = nullptr; }, rocsparse_status_invalid_pointer},
                {"size", 1, [](args& a) { a.size = nullptr; }, rocsparse_status_invalid_pointer},
                {"nnz", 2, [](args& a) { a.nnz = nullptr; }, rocsparse_status_invalid_pointer},
                {"indices", 3, [](args& a) { a.indices = nullptr; }, rocsparse_status_invalid_pointer},
                {"values", 4, [](args& a) { a.values = nullptr; }, rocsparse_status_invalid_pointer},
                {"idx_type", 5, [](args& a) { a.idx_type = nullptr; }, rocsparse_status_invalid_pointer},
                {"idx_base", 6, [](args& a) { a.idx_base = nullptr; }, rocsparse_status_invalid_pointer},
                {"data_type", 7, [](args& a) { a.data_type = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }

        // Every argument of rocsparse_spvec_get_index_base, in API order.
        static std::vector<bad_arg_case<spvec_get_index_base_args>> spvec_get_index_base_cases()
        {
            using args = spvec_get_index_base_args;
            return {
                // clang-format off
                {"descr", 0, [](args& a) { a.descr = nullptr; }, rocsparse_status_invalid_pointer},
                {"idx_base", 1, [](args& a) { a.idx_base = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }

        // Every argument of rocsparse_const_spvec_get_values, in API order.
        static std::vector<bad_arg_case<const_spvec_get_values_args>> const_spvec_get_values_cases()
        {
            using args = const_spvec_get_values_args;
            return {
                // clang-format off
                {"descr", 0, [](args& a) { a.descr = nullptr; }, rocsparse_status_invalid_pointer},
                {"values", 1, [](args& a) { a.values = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }
    };

    TYPED_TEST_SUITE_P(ConstSpvecDescrBadArg);

    // ----- invalid arguments --------------------------------------------------
    TYPED_TEST_P(ConstSpvecDescrBadArg, create_invalid_argument)
    {
        for(const auto& c : TestFixture::create_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            create_args args = this->valid_create;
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

    TYPED_TEST_P(ConstSpvecDescrBadArg, const_spvec_get_invalid_argument)
    {
        for(const auto& c : TestFixture::const_spvec_get_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            const_spvec_get_args args = this->valid_const_spvec_get;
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

    TYPED_TEST_P(ConstSpvecDescrBadArg, spvec_get_index_base_invalid_argument)
    {
        for(const auto& c : TestFixture::spvec_get_index_base_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            spvec_get_index_base_args args = this->valid_spvec_get_index_base;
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

    TYPED_TEST_P(ConstSpvecDescrBadArg, const_spvec_get_values_invalid_argument)
    {
        for(const auto& c : TestFixture::const_spvec_get_values_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            const_spvec_get_values_args args = this->valid_const_spvec_get_values;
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

    // Sizes the library rejects and the empty descriptors it accepts.
    TYPED_TEST_P(ConstSpvecDescrBadArg, sizes_and_valid_descriptors)
    {
        using I         = typename TestFixture::I;
        using T         = typename TestFixture::T;
        const int64_t n = TestFixture::safe_size;
        void* const   p = bad_arg_ut::fake_pointer();
        (void)n;
        (void)p;
        auto& created = this->created;
        // A descriptor must be given.
        ASSERT_EQ(rocsparse_destroy_spvec_descr(nullptr), rocsparse_status_invalid_pointer);
        ASSERT_NO_FATAL_FAILURE(
            this->check_create("size < nnz",
                               rocsparse_create_const_spvec_descr(&created,
                                                                  n,
                                                                  n + 1,
                                                                  p,
                                                                  p,
                                                                  bad_arg_ut::index_type_of<I>(),
                                                                  rocsparse_index_base_zero,
                                                                  rocsparse_ut::dt_of<T>()),
                               rocsparse_status_invalid_size));
        ASSERT_NO_FATAL_FAILURE(
            this->check_create("empty",
                               rocsparse_create_const_spvec_descr(&created,
                                                                  0,
                                                                  0,
                                                                  nullptr,
                                                                  nullptr,
                                                                  bad_arg_ut::index_type_of<I>(),
                                                                  rocsparse_index_base_zero,
                                                                  rocsparse_ut::dt_of<T>()),
                               rocsparse_status_success));
        ASSERT_NO_FATAL_FAILURE(
            this->check_create("no entries",
                               rocsparse_create_const_spvec_descr(&created,
                                                                  n,
                                                                  0,
                                                                  nullptr,
                                                                  nullptr,
                                                                  bad_arg_ut::index_type_of<I>(),
                                                                  rocsparse_index_base_zero,
                                                                  rocsparse_ut::dt_of<T>()),
                               rocsparse_status_success));
    }

    REGISTER_TYPED_TEST_SUITE_P(ConstSpvecDescrBadArg,
                                create_invalid_argument,
                                const_spvec_get_invalid_argument,
                                spvec_get_index_base_invalid_argument,
                                const_spvec_get_values_invalid_argument,
                                sizes_and_valid_descriptors);

    // The pre_checkin prefix is kept from when these tests lived in rocsparse-test,
    // so existing --gtest_filter=*pre_checkin* patterns still select them.
    INSTANTIATE_TYPED_TEST_SUITE_P(pre_checkin,
                                   ConstSpvecDescrBadArg,
                                   bad_arg_ut::all_index_value_types,
                                   bad_arg_ut::index_value_name);
}
