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
// Bad-argument unit tests of the creation and the queries of a const dnmat descriptor:
//
//   rocsparse_create_const_dnmat_descr, rocsparse_const_dnmat_get, rocsparse_dnmat_get_strided_batch
//
// for the precisions of the YAML suite. They replace the bad-argument part of
// clients/testings/testing_const_dnmat_descr.cpp, which was driven by the YAML integration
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

    // The arguments of rocsparse_create_const_dnmat_descr, in API order.
    struct create_args
    {
        rocsparse_const_dnmat_descr* descr;
        int64_t                      rows;
        int64_t                      cols;
        int64_t                      ld;
        const void*                  values;
        rocsparse_datatype           data_type;
        rocsparse_order              order;

        rocsparse_status call() const
        {
            return rocsparse_create_const_dnmat_descr(
                descr, rows, cols, ld, values, data_type, order);
        }
    };

    // The arguments of rocsparse_const_dnmat_get, in API order.
    struct get_args
    {
        rocsparse_const_dnmat_descr descr;
        int64_t*                    rows;
        int64_t*                    cols;
        int64_t*                    ld;
        const void**                values;
        rocsparse_datatype*         data_type;
        rocsparse_order*            order;

        rocsparse_status call() const
        {
            return rocsparse_const_dnmat_get(descr, rows, cols, ld, values, data_type, order);
        }
    };

    // The arguments of rocsparse_dnmat_get_strided_batch, in API order.
    struct get_strided_batch_args
    {
        rocsparse_const_dnmat_descr descr;
        rocsparse_int*              batch_count;
        int64_t*                    batch_stride;

        rocsparse_status call() const
        {
            return rocsparse_dnmat_get_strided_batch(descr, batch_count, batch_stride);
        }
    };

    template <typename Types>
    class ConstDnmatDescrBadArg : public ::testing::Test
    {
    protected:
        using T = Types;

        static constexpr int64_t safe_size = 100;

        // Created first, so it is destroyed after the descriptors that use it. A
        // failed creation throws, and gtest reports it as a failure of this test.
        rocsparse_local_handle      local_handle;
        int64_t                     out_rows{};
        int64_t                     out_cols{};
        int64_t                     out_ld{};
        const void*                 out_values{};
        rocsparse_datatype          out_data_type{};
        rocsparse_order             out_order{};
        rocsparse_int               out_batch_count{};
        int64_t                     out_batch_stride{};
        rocsparse_const_dnmat_descr created{};
        rocsparse_const_dnmat_descr d{};

        // Each descriptor is destroyed before the handle, as they are declared after it.

        // Arguments that pass validation, one set per phase.
        create_args            valid_create{};
        get_args               valid_get{};
        get_strided_batch_args valid_get_strided_batch{};

        void SetUp() override
        {
            ASSERT_EQ(rocsparse_create_const_dnmat_descr(&d,
                                                         safe_size,
                                                         safe_size,
                                                         safe_size,
                                                         fake_pointer(),
                                                         rocsparse_ut::dt_of<T>(),
                                                         rocsparse_order_column),
                      rocsparse_status_success);
            valid_create.descr     = &created;
            valid_create.rows      = safe_size;
            valid_create.cols      = safe_size;
            valid_create.ld        = safe_size;
            valid_create.values    = fake_pointer();
            valid_create.data_type = rocsparse_ut::dt_of<T>();
            valid_create.order     = rocsparse_order_column;

            valid_get.descr     = d;
            valid_get.rows      = &out_rows;
            valid_get.cols      = &out_cols;
            valid_get.ld        = &out_ld;
            valid_get.values    = &out_values;
            valid_get.data_type = &out_data_type;
            valid_get.order     = &out_order;

            valid_get_strided_batch.descr        = d;
            valid_get_strided_batch.batch_count  = &out_batch_count;
            valid_get_strided_batch.batch_stride = &out_batch_stride;
        }

        void TearDown() override
        {
            (void)rocsparse_destroy_dnmat_descr(d);
            (void)rocsparse_destroy_dnmat_descr(created);
        }

        // Checks the status of a create call that wrote to created, and destroys
        // the descriptor if the call made one.
        void check_create(const char* what, rocsparse_status status, rocsparse_status expected)
        {
            rocsparse_status destroy_status = rocsparse_status_success;
            if(status == rocsparse_status_success)
            {
                destroy_status = rocsparse_destroy_dnmat_descr(created);
            }
            // The descriptor is gone: forget it, so that a failed check below does not
            // make TearDown destroy it a second time.
            created = nullptr;
            ASSERT_EQ(status, expected) << what;
            ASSERT_EQ(destroy_status, rocsparse_status_success) << what;
        }

        // Every argument of rocsparse_create_const_dnmat_descr, in API order.
        static std::vector<bad_arg_case<create_args>> create_cases()
        {
            using args = create_args;
            return {
                // clang-format off
                {"descr", 0, [](args& a) { a.descr = nullptr; }, rocsparse_status_invalid_pointer},
                {"rows", 1, [](args& a) { a.rows = -1; }, rocsparse_status_invalid_size},
                {"cols", 2, [](args& a) { a.cols = -1; }, rocsparse_status_invalid_size},
                {"ld", 3, [](args& a) { a.ld = -1; }, rocsparse_status_invalid_size},
                {"values", 4, [](args& a) { a.values = nullptr; }, rocsparse_status_invalid_pointer},
                {"data_type", 5, [](args& a) { a.data_type = static_cast<rocsparse_datatype>(-1); }, rocsparse_status_invalid_value},
                {"order", 6, [](args& a) { a.order = static_cast<rocsparse_order>(-1); }, rocsparse_status_invalid_value},
                // clang-format on
            };
        }

        // Every argument of rocsparse_const_dnmat_get, in API order.
        static std::vector<bad_arg_case<get_args>> get_cases()
        {
            using args = get_args;
            return {
                // clang-format off
                {"descr", 0, [](args& a) { a.descr = nullptr; }, rocsparse_status_invalid_pointer},
                {"rows", 1, [](args& a) { a.rows = nullptr; }, rocsparse_status_invalid_pointer},
                {"cols", 2, [](args& a) { a.cols = nullptr; }, rocsparse_status_invalid_pointer},
                {"ld", 3, [](args& a) { a.ld = nullptr; }, rocsparse_status_invalid_pointer},
                {"values", 4, [](args& a) { a.values = nullptr; }, rocsparse_status_invalid_pointer},
                {"data_type", 5, [](args& a) { a.data_type = nullptr; }, rocsparse_status_invalid_pointer},
                {"order", 6, [](args& a) { a.order = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }

        // Every argument of rocsparse_dnmat_get_strided_batch, in API order.
        static std::vector<bad_arg_case<get_strided_batch_args>> get_strided_batch_cases()
        {
            using args = get_strided_batch_args;
            return {
                // clang-format off
                {"descr", 0, [](args& a) { a.descr = nullptr; }, rocsparse_status_invalid_pointer},
                {"batch_count", 1, [](args& a) { a.batch_count = nullptr; }, rocsparse_status_invalid_pointer},
                {"batch_stride", 2, [](args& a) { a.batch_stride = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }
    };

    TYPED_TEST_SUITE_P(ConstDnmatDescrBadArg);

    // ----- invalid arguments --------------------------------------------------
    TYPED_TEST_P(ConstDnmatDescrBadArg, create_invalid_argument)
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

    TYPED_TEST_P(ConstDnmatDescrBadArg, get_invalid_argument)
    {
        for(const auto& c : TestFixture::get_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            get_args args = this->valid_get;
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

    TYPED_TEST_P(ConstDnmatDescrBadArg, get_strided_batch_invalid_argument)
    {
        for(const auto& c : TestFixture::get_strided_batch_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            get_strided_batch_args args = this->valid_get_strided_batch;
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
    TYPED_TEST_P(ConstDnmatDescrBadArg, sizes_and_valid_descriptors)
    {
        using T         = typename TestFixture::T;
        const int64_t n = TestFixture::safe_size;
        void* const   p = bad_arg_ut::fake_pointer();
        (void)n;
        (void)p;
        auto& created = this->created;
        // A descriptor must be given.
        ASSERT_EQ(rocsparse_destroy_dnmat_descr(nullptr), rocsparse_status_invalid_pointer);
        ASSERT_NO_FATAL_FAILURE(this->check_create(
            "no rows",
            rocsparse_create_const_dnmat_descr(
                &created, 0, n, n, nullptr, rocsparse_ut::dt_of<T>(), rocsparse_order_column),
            rocsparse_status_success));
        ASSERT_NO_FATAL_FAILURE(this->check_create(
            "no columns",
            rocsparse_create_const_dnmat_descr(
                &created, n, 0, n, nullptr, rocsparse_ut::dt_of<T>(), rocsparse_order_column),
            rocsparse_status_success));
    }

    REGISTER_TYPED_TEST_SUITE_P(ConstDnmatDescrBadArg,
                                create_invalid_argument,
                                get_invalid_argument,
                                get_strided_batch_invalid_argument,
                                sizes_and_valid_descriptors);

    // The pre_checkin prefix is kept from when these tests lived in rocsparse-test,
    // so existing --gtest_filter=*pre_checkin* patterns still select them.
    INSTANTIATE_TYPED_TEST_SUITE_P(pre_checkin,
                                   ConstDnmatDescrBadArg,
                                   bad_arg_ut::all_precisions,
                                   bad_arg_ut::precision_name);
}
