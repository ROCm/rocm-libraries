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
// Bad-argument unit tests of the masked BSR matrix vector product:
//
//   rocsparse_Xbsrxmv
//
// for the precisions of the YAML suite. They replace the bad-argument part of
// clients/testings/testing_bsrxmv.cpp, which was driven by the YAML integration
// suite through bad_arg_analysis.
//
// Every case starts from one set of arguments that passes validation, corrupts
// exactly ONE argument and checks the status the library returns for it. The
// valid set uses the fake address 0x4 for every array: the library must reject
// the call during argument validation, before any array is read or any kernel
// is launched, so no device memory is needed (a dereference would crash, which
// is itself a failure of the test).
//
#include "../../include/utility.hpp"
#include "../unit_test_utils.hpp"
#include "unit_test_bad_arg_utils.hpp"

#include <vector>

namespace
{
    using bad_arg_ut::bad_arg_case;
    using bad_arg_ut::fake_pointer;

    // ----- per-precision C API overloads ------------------------------------
    template <typename T>
    rocsparse_status bsrxmv_api(rocsparse_handle     handle,
                                rocsparse_direction  dir,
                                rocsparse_operation  trans,
                                rocsparse_int        size_of_mask,
                                rocsparse_int        mb,
                                rocsparse_int        nb,
                                rocsparse_int        nnzb,
                                const T*             alpha,
                                rocsparse_mat_descr  descr,
                                const T*             bsr_val,
                                const rocsparse_int* bsr_mask_ptr,
                                const rocsparse_int* bsr_row_ptr,
                                const rocsparse_int* bsr_end_ptr,
                                const rocsparse_int* bsr_col_ind,
                                rocsparse_int        block_dim,
                                const T*             x,
                                const T*             beta,
                                T*                   y);

#define UT_BSRXMV_API(T, PFX)                                                \
    template <>                                                              \
    inline rocsparse_status bsrxmv_api<T>(rocsparse_handle     handle,       \
                                          rocsparse_direction  dir,          \
                                          rocsparse_operation  trans,        \
                                          rocsparse_int        size_of_mask, \
                                          rocsparse_int        mb,           \
                                          rocsparse_int        nb,           \
                                          rocsparse_int        nnzb,         \
                                          const T*             alpha,        \
                                          rocsparse_mat_descr  descr,        \
                                          const T*             bsr_val,      \
                                          const rocsparse_int* bsr_mask_ptr, \
                                          const rocsparse_int* bsr_row_ptr,  \
                                          const rocsparse_int* bsr_end_ptr,  \
                                          const rocsparse_int* bsr_col_ind,  \
                                          rocsparse_int        block_dim,    \
                                          const T*             x,            \
                                          const T*             beta,         \
                                          T*                   y)            \
    {                                                                        \
        return rocsparse_##PFX##bsrxmv(handle,                               \
                                       dir,                                  \
                                       trans,                                \
                                       size_of_mask,                         \
                                       mb,                                   \
                                       nb,                                   \
                                       nnzb,                                 \
                                       alpha,                                \
                                       descr,                                \
                                       bsr_val,                              \
                                       bsr_mask_ptr,                         \
                                       bsr_row_ptr,                          \
                                       bsr_end_ptr,                          \
                                       bsr_col_ind,                          \
                                       block_dim,                            \
                                       x,                                    \
                                       beta,                                 \
                                       y);                                   \
    }
    UT_BSRXMV_API(float, s)
    UT_BSRXMV_API(double, d)
    UT_BSRXMV_API(rocsparse_float_complex, c)
    UT_BSRXMV_API(rocsparse_double_complex, z)
#undef UT_BSRXMV_API

    // The arguments of rocsparse_Xbsrxmv, in API order.
    template <typename T>
    struct bsrxmv_args
    {
        rocsparse_handle     handle;
        rocsparse_direction  dir;
        rocsparse_operation  trans;
        rocsparse_int        size_of_mask;
        rocsparse_int        mb;
        rocsparse_int        nb;
        rocsparse_int        nnzb;
        const T*             alpha;
        rocsparse_mat_descr  descr;
        const T*             bsr_val;
        const rocsparse_int* bsr_mask_ptr;
        const rocsparse_int* bsr_row_ptr;
        const rocsparse_int* bsr_end_ptr;
        const rocsparse_int* bsr_col_ind;
        rocsparse_int        block_dim;
        const T*             x;
        const T*             beta;
        T*                   y;

        rocsparse_status call() const
        {
            return bsrxmv_api<T>(handle,
                                 dir,
                                 trans,
                                 size_of_mask,
                                 mb,
                                 nb,
                                 nnzb,
                                 alpha,
                                 descr,
                                 bsr_val,
                                 bsr_mask_ptr,
                                 bsr_row_ptr,
                                 bsr_end_ptr,
                                 bsr_col_ind,
                                 block_dim,
                                 x,
                                 beta,
                                 y);
        }
    };

    template <typename T>
    class BsrxmvBadArg : public ::testing::Test
    {
    protected:
        static constexpr rocsparse_int safe_size = 100;

        // A failed creation throws, and gtest reports it as a failure of this test.
        rocsparse_local_handle    local_handle;
        rocsparse_local_mat_descr local_descr;
        T                         h_alpha = static_cast<T>(1);
        T                         h_beta  = static_cast<T>(1);

        // Arguments that pass validation, one set per phase.
        bsrxmv_args<T> valid_compute{};

        void SetUp() override
        {
            valid_compute.handle       = local_handle;
            valid_compute.dir          = rocsparse_direction_row;
            valid_compute.trans        = rocsparse_operation_none;
            valid_compute.size_of_mask = safe_size;
            valid_compute.mb           = safe_size;
            valid_compute.nb           = safe_size;
            valid_compute.nnzb         = safe_size;
            valid_compute.alpha        = &h_alpha;
            valid_compute.descr        = local_descr;
            valid_compute.bsr_val      = fake_pointer<const T*>();
            valid_compute.bsr_mask_ptr = fake_pointer<const rocsparse_int*>();
            valid_compute.bsr_row_ptr  = fake_pointer<const rocsparse_int*>();
            valid_compute.bsr_end_ptr  = fake_pointer<const rocsparse_int*>();
            valid_compute.bsr_col_ind  = fake_pointer<const rocsparse_int*>();
            valid_compute.block_dim    = safe_size;
            valid_compute.x            = fake_pointer<const T*>();
            valid_compute.beta         = &h_beta;
            valid_compute.y            = fake_pointer<T*>();
        }

        // Every argument of rocsparse_Xbsrxmv, in API order.
        static std::vector<bad_arg_case<bsrxmv_args<T>>> compute_cases()
        {
            using args = bsrxmv_args<T>;
            return {
                // clang-format off
                {"handle", 0, [](args& a) { a.handle = nullptr; }, rocsparse_status_invalid_handle},
                {"dir", 1, [](args& a) { a.dir = static_cast<rocsparse_direction>(-1); }, rocsparse_status_invalid_value},
                {"trans", 2, [](args& a) { a.trans = static_cast<rocsparse_operation>(-1); }, rocsparse_status_invalid_value},
                {"size_of_mask", 3, [](args& a) { a.size_of_mask = -1; }, rocsparse_status_invalid_size},
                {"mb", 4, [](args& a) { a.mb = -1; }, rocsparse_status_invalid_size},
                {"nb", 5, [](args& a) { a.nb = -1; }, rocsparse_status_invalid_size},
                {"nnzb", 6, [](args& a) { a.nnzb = -1; }, rocsparse_status_invalid_size},
                {"alpha_device_host", 7, [](args& a) { a.alpha = nullptr; }, rocsparse_status_invalid_pointer},
                {"descr", 8, [](args& a) { a.descr = nullptr; }, rocsparse_status_invalid_pointer},
                {"bsr_val", 9, [](args& a) { a.bsr_val = nullptr; }, rocsparse_status_invalid_pointer},
                {"bsr_mask_ptr", 10, [](args& a) { a.bsr_mask_ptr = nullptr; }, rocsparse_status_invalid_pointer},
                {"bsr_row_ptr", 11, [](args& a) { a.bsr_row_ptr = nullptr; }, rocsparse_status_invalid_pointer},
                {"bsr_end_ptr", 12, [](args& a) { a.bsr_end_ptr = nullptr; }, rocsparse_status_invalid_pointer},
                {"bsr_col_ind", 13, [](args& a) { a.bsr_col_ind = nullptr; }, rocsparse_status_invalid_pointer},
                {"block_dim", 14, [](args& a) { a.block_dim = -1; }, rocsparse_status_invalid_size},
                {"x", 15, [](args& a) { a.x = nullptr; }, rocsparse_status_invalid_pointer},
                {"beta_device_host", 16, [](args& a) { a.beta = nullptr; }, rocsparse_status_invalid_pointer},
                {"y", 17, [](args& a) { a.y = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }
    };

    TYPED_TEST_SUITE_P(BsrxmvBadArg);

    // ----- invalid arguments --------------------------------------------------
    TYPED_TEST_P(BsrxmvBadArg, compute_invalid_argument)
    {
        for(const auto& c : TestFixture::compute_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            bsrxmv_args<TypeParam> args = this->valid_compute;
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

    // The routine supports general matrices only.
    TYPED_TEST_P(BsrxmvBadArg, reject_unsupported_matrix_type)
    {
        const rocsparse_matrix_type types[] = {rocsparse_matrix_type_symmetric,
                                               rocsparse_matrix_type_hermitian,
                                               rocsparse_matrix_type_triangular};
        for(const rocsparse_matrix_type type : types)
        {
            SCOPED_TRACE(::testing::Message() << "matrix type " << static_cast<int>(type));
            ASSERT_EQ(rocsparse_set_mat_type(this->local_descr, type), rocsparse_status_success);
            ASSERT_EQ(this->valid_compute.call(), rocsparse_status_not_implemented);
        }
    }

    // The matrix must be stored sorted.
    TYPED_TEST_P(BsrxmvBadArg, require_sorted_storage)
    {
        ASSERT_EQ(
            rocsparse_set_mat_storage_mode(this->local_descr, rocsparse_storage_mode_unsorted),
            rocsparse_status_success);
        ASSERT_EQ(this->valid_compute.call(), rocsparse_status_requires_sorted_storage);
    }

    // Only the non transposed product is implemented.
    TYPED_TEST_P(BsrxmvBadArg, reject_unsupported_operation)
    {
        const rocsparse_operation ops[]
            = {rocsparse_operation_transpose, rocsparse_operation_conjugate_transpose};
        for(const rocsparse_operation op : ops)
        {
            SCOPED_TRACE(::testing::Message() << "operation " << static_cast<int>(op));
            {
                auto args  = this->valid_compute;
                args.trans = op;
                ASSERT_EQ(args.call(), rocsparse_status_not_implemented);
            }
        }
    }

    // A block dimension of 1 is not implemented.
    TYPED_TEST_P(BsrxmvBadArg, reject_block_dim_one)
    {
        auto args      = this->valid_compute;
        args.block_dim = 1;
        ASSERT_EQ(args.call(), rocsparse_status_not_implemented);
    }

    // block_dim must not be 0.
    TYPED_TEST_P(BsrxmvBadArg, reject_zero_block_dim)
    {
        {
            auto args      = this->valid_compute;
            args.block_dim = 0;
            bad_arg_ut::bad_arg_recorder recorder;
            const rocsparse_status       status = args.call();
            ASSERT_EQ(status, rocsparse_status_invalid_size)
                << "returned " << rocsparse_get_status_name(status);
            ASSERT_EQ(recorder.name(), "block_dim");
            ASSERT_EQ(recorder.index(), 14);
        }
    }

    REGISTER_TYPED_TEST_SUITE_P(BsrxmvBadArg,
                                compute_invalid_argument,
                                reject_unsupported_matrix_type,
                                require_sorted_storage,
                                reject_unsupported_operation,
                                reject_block_dim_one,
                                reject_zero_block_dim);

    // The pre_checkin prefix is kept from when these tests lived in rocsparse-test,
    // so existing --gtest_filter=*pre_checkin* patterns still select them.
    INSTANTIATE_TYPED_TEST_SUITE_P(pre_checkin,
                                   BsrxmvBadArg,
                                   bad_arg_ut::all_precisions,
                                   bad_arg_ut::precision_name);
}
