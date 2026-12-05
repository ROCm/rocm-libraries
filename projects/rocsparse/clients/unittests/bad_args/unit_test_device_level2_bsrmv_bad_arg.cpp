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
// Bad-argument unit tests of the BSR matrix vector product:
//
//   rocsparse_Xbsrmv_analysis, rocsparse_Xbsrmv and rocsparse_bsrmv_clear
//
// for the precisions of the YAML suite. They replace the bad-argument part of
// clients/testings/testing_bsrmv.cpp, which was driven by the YAML integration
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
    rocsparse_status bsrmv_analysis_api(rocsparse_handle     handle,
                                        rocsparse_direction  dir,
                                        rocsparse_operation  trans,
                                        rocsparse_int        mb,
                                        rocsparse_int        nb,
                                        rocsparse_int        nnzb,
                                        rocsparse_mat_descr  descr,
                                        const T*             bsr_val,
                                        const rocsparse_int* bsr_row_ptr,
                                        const rocsparse_int* bsr_col_ind,
                                        rocsparse_int        block_dim,
                                        rocsparse_mat_info   info);

    template <typename T>
    rocsparse_status bsrmv_api(rocsparse_handle     handle,
                               rocsparse_direction  dir,
                               rocsparse_operation  trans,
                               rocsparse_int        mb,
                               rocsparse_int        nb,
                               rocsparse_int        nnzb,
                               const T*             alpha,
                               rocsparse_mat_descr  descr,
                               const T*             bsr_val,
                               const rocsparse_int* bsr_row_ptr,
                               const rocsparse_int* bsr_col_ind,
                               rocsparse_int        block_dim,
                               rocsparse_mat_info   info,
                               const T*             x,
                               const T*             beta,
                               T*                   y);

#define UT_BSRMV_API(T, PFX)                                                        \
    template <>                                                                     \
    inline rocsparse_status bsrmv_analysis_api<T>(rocsparse_handle     handle,      \
                                                  rocsparse_direction  dir,         \
                                                  rocsparse_operation  trans,       \
                                                  rocsparse_int        mb,          \
                                                  rocsparse_int        nb,          \
                                                  rocsparse_int        nnzb,        \
                                                  rocsparse_mat_descr  descr,       \
                                                  const T*             bsr_val,     \
                                                  const rocsparse_int* bsr_row_ptr, \
                                                  const rocsparse_int* bsr_col_ind, \
                                                  rocsparse_int        block_dim,   \
                                                  rocsparse_mat_info   info)        \
    {                                                                               \
        return rocsparse_##PFX##bsrmv_analysis(handle,                              \
                                               dir,                                 \
                                               trans,                               \
                                               mb,                                  \
                                               nb,                                  \
                                               nnzb,                                \
                                               descr,                               \
                                               bsr_val,                             \
                                               bsr_row_ptr,                         \
                                               bsr_col_ind,                         \
                                               block_dim,                           \
                                               info);                               \
    }                                                                               \
    template <>                                                                     \
    inline rocsparse_status bsrmv_api<T>(rocsparse_handle     handle,               \
                                         rocsparse_direction  dir,                  \
                                         rocsparse_operation  trans,                \
                                         rocsparse_int        mb,                   \
                                         rocsparse_int        nb,                   \
                                         rocsparse_int        nnzb,                 \
                                         const T*             alpha,                \
                                         rocsparse_mat_descr  descr,                \
                                         const T*             bsr_val,              \
                                         const rocsparse_int* bsr_row_ptr,          \
                                         const rocsparse_int* bsr_col_ind,          \
                                         rocsparse_int        block_dim,            \
                                         rocsparse_mat_info   info,                 \
                                         const T*             x,                    \
                                         const T*             beta,                 \
                                         T*                   y)                    \
    {                                                                               \
        return rocsparse_##PFX##bsrmv(handle,                                       \
                                      dir,                                          \
                                      trans,                                        \
                                      mb,                                           \
                                      nb,                                           \
                                      nnzb,                                         \
                                      alpha,                                        \
                                      descr,                                        \
                                      bsr_val,                                      \
                                      bsr_row_ptr,                                  \
                                      bsr_col_ind,                                  \
                                      block_dim,                                    \
                                      info,                                         \
                                      x,                                            \
                                      beta,                                         \
                                      y);                                           \
    }
    UT_BSRMV_API(float, s)
    UT_BSRMV_API(double, d)
    UT_BSRMV_API(rocsparse_float_complex, c)
    UT_BSRMV_API(rocsparse_double_complex, z)
#undef UT_BSRMV_API

    // The arguments of rocsparse_Xbsrmv_analysis, in API order.
    template <typename T>
    struct bsrmv_analysis_args
    {
        rocsparse_handle     handle;
        rocsparse_direction  dir;
        rocsparse_operation  trans;
        rocsparse_int        mb;
        rocsparse_int        nb;
        rocsparse_int        nnzb;
        rocsparse_mat_descr  descr;
        const T*             bsr_val;
        const rocsparse_int* bsr_row_ptr;
        const rocsparse_int* bsr_col_ind;
        rocsparse_int        block_dim;
        rocsparse_mat_info   info;

        rocsparse_status call() const
        {
            return bsrmv_analysis_api<T>(handle,
                                         dir,
                                         trans,
                                         mb,
                                         nb,
                                         nnzb,
                                         descr,
                                         bsr_val,
                                         bsr_row_ptr,
                                         bsr_col_ind,
                                         block_dim,
                                         info);
        }
    };

    // The arguments of rocsparse_Xbsrmv, in API order.
    template <typename T>
    struct bsrmv_args
    {
        rocsparse_handle     handle;
        rocsparse_direction  dir;
        rocsparse_operation  trans;
        rocsparse_int        mb;
        rocsparse_int        nb;
        rocsparse_int        nnzb;
        const T*             alpha;
        rocsparse_mat_descr  descr;
        const T*             bsr_val;
        const rocsparse_int* bsr_row_ptr;
        const rocsparse_int* bsr_col_ind;
        rocsparse_int        block_dim;
        rocsparse_mat_info   info;
        const T*             x;
        const T*             beta;
        T*                   y;

        rocsparse_status call() const
        {
            return bsrmv_api<T>(handle,
                                dir,
                                trans,
                                mb,
                                nb,
                                nnzb,
                                alpha,
                                descr,
                                bsr_val,
                                bsr_row_ptr,
                                bsr_col_ind,
                                block_dim,
                                info,
                                x,
                                beta,
                                y);
        }
    };

    template <typename T>
    class BsrmvBadArg : public ::testing::Test
    {
    protected:
        static constexpr rocsparse_int safe_size = 100;

        // A failed creation throws, and gtest reports it as a failure of this test.
        rocsparse_local_handle    local_handle;
        rocsparse_local_mat_descr local_descr;
        rocsparse_local_mat_info  local_info;
        T                         h_alpha = static_cast<T>(1);
        T                         h_beta  = static_cast<T>(1);

        // Arguments that pass validation, one set per phase.
        bsrmv_analysis_args<T> valid_analysis{};
        bsrmv_args<T>          valid_compute{};

        void SetUp() override
        {
            valid_analysis.handle      = local_handle;
            valid_analysis.dir         = rocsparse_direction_row;
            valid_analysis.trans       = rocsparse_operation_none;
            valid_analysis.mb          = safe_size;
            valid_analysis.nb          = safe_size;
            valid_analysis.nnzb        = safe_size;
            valid_analysis.descr       = local_descr;
            valid_analysis.bsr_val     = fake_pointer<const T*>();
            valid_analysis.bsr_row_ptr = fake_pointer<const rocsparse_int*>();
            valid_analysis.bsr_col_ind = fake_pointer<const rocsparse_int*>();
            valid_analysis.block_dim   = safe_size;
            valid_analysis.info        = local_info;

            valid_compute.handle      = local_handle;
            valid_compute.dir         = rocsparse_direction_row;
            valid_compute.trans       = rocsparse_operation_none;
            valid_compute.mb          = safe_size;
            valid_compute.nb          = safe_size;
            valid_compute.nnzb        = safe_size;
            valid_compute.alpha       = &h_alpha;
            valid_compute.descr       = local_descr;
            valid_compute.bsr_val     = fake_pointer<const T*>();
            valid_compute.bsr_row_ptr = fake_pointer<const rocsparse_int*>();
            valid_compute.bsr_col_ind = fake_pointer<const rocsparse_int*>();
            valid_compute.block_dim   = safe_size;
            valid_compute.info        = local_info;
            valid_compute.x           = fake_pointer<const T*>();
            valid_compute.beta        = &h_beta;
            valid_compute.y           = fake_pointer<T*>();
        }

        // Every argument of rocsparse_Xbsrmv_analysis, in API order.
        static std::vector<bad_arg_case<bsrmv_analysis_args<T>>> analysis_cases()
        {
            using args = bsrmv_analysis_args<T>;
            return {
                // clang-format off
                {"handle", 0, [](args& a) { a.handle = nullptr; }, rocsparse_status_invalid_handle},
                {"dir", 1, [](args& a) { a.dir = static_cast<rocsparse_direction>(-1); }, rocsparse_status_invalid_value},
                {"trans", 2, [](args& a) { a.trans = static_cast<rocsparse_operation>(-1); }, rocsparse_status_invalid_value},
                {"mb", 3, [](args& a) { a.mb = -1; }, rocsparse_status_invalid_size},
                {"nb", 4, [](args& a) { a.nb = -1; }, rocsparse_status_invalid_size},
                {"nnzb", 5, [](args& a) { a.nnzb = -1; }, rocsparse_status_invalid_size},
                {"descr", 6, [](args& a) { a.descr = nullptr; }, rocsparse_status_invalid_pointer},
                {"bsr_val", 7, [](args& a) { a.bsr_val = nullptr; }, rocsparse_status_invalid_pointer},
                {"bsr_row_ptr", 8, [](args& a) { a.bsr_row_ptr = nullptr; }, rocsparse_status_invalid_pointer},
                {"bsr_col_ind", 9, [](args& a) { a.bsr_col_ind = nullptr; }, rocsparse_status_invalid_pointer},
                {"block_dim", 10, [](args& a) { a.block_dim = -1; }, rocsparse_status_invalid_size},
                {"info", 11, [](args& a) { a.info = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }

        // Every argument of rocsparse_Xbsrmv, in API order, except info: a null info is valid for the product, which then runs without an analysis.
        static std::vector<bad_arg_case<bsrmv_args<T>>> compute_cases()
        {
            using args = bsrmv_args<T>;
            return {
                // clang-format off
                {"handle", 0, [](args& a) { a.handle = nullptr; }, rocsparse_status_invalid_handle},
                {"dir", 1, [](args& a) { a.dir = static_cast<rocsparse_direction>(-1); }, rocsparse_status_invalid_value},
                {"trans", 2, [](args& a) { a.trans = static_cast<rocsparse_operation>(-1); }, rocsparse_status_invalid_value},
                {"mb", 3, [](args& a) { a.mb = -1; }, rocsparse_status_invalid_size},
                {"nb", 4, [](args& a) { a.nb = -1; }, rocsparse_status_invalid_size},
                {"nnzb", 5, [](args& a) { a.nnzb = -1; }, rocsparse_status_invalid_size},
                {"alpha_device_host", 6, [](args& a) { a.alpha = nullptr; }, rocsparse_status_invalid_pointer},
                {"descr", 7, [](args& a) { a.descr = nullptr; }, rocsparse_status_invalid_pointer},
                {"bsr_val", 8, [](args& a) { a.bsr_val = nullptr; }, rocsparse_status_invalid_pointer},
                {"bsr_row_ptr", 9, [](args& a) { a.bsr_row_ptr = nullptr; }, rocsparse_status_invalid_pointer},
                {"bsr_col_ind", 10, [](args& a) { a.bsr_col_ind = nullptr; }, rocsparse_status_invalid_pointer},
                {"block_dim", 11, [](args& a) { a.block_dim = -1; }, rocsparse_status_invalid_size},
                {"x", 13, [](args& a) { a.x = nullptr; }, rocsparse_status_invalid_pointer},
                {"beta_device_host", 14, [](args& a) { a.beta = nullptr; }, rocsparse_status_invalid_pointer},
                {"y", 15, [](args& a) { a.y = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }
    };

    TYPED_TEST_SUITE_P(BsrmvBadArg);

    // ----- invalid arguments --------------------------------------------------
    TYPED_TEST_P(BsrmvBadArg, analysis_invalid_argument)
    {
        for(const auto& c : TestFixture::analysis_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            bsrmv_analysis_args<TypeParam> args = this->valid_analysis;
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

    TYPED_TEST_P(BsrmvBadArg, compute_invalid_argument)
    {
        for(const auto& c : TestFixture::compute_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            bsrmv_args<TypeParam> args = this->valid_compute;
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

    TYPED_TEST_P(BsrmvBadArg, clear_invalid_argument)
    {
        ASSERT_EQ(rocsparse_bsrmv_clear(nullptr, this->local_info),
                  rocsparse_status_invalid_handle);
        ASSERT_EQ(rocsparse_bsrmv_clear(this->local_handle, nullptr),
                  rocsparse_status_invalid_pointer);
    }

    // The routine supports general matrices only.
    TYPED_TEST_P(BsrmvBadArg, analysis_and_compute_reject_unsupported_matrix_type)
    {
        const rocsparse_matrix_type types[] = {rocsparse_matrix_type_symmetric,
                                               rocsparse_matrix_type_hermitian,
                                               rocsparse_matrix_type_triangular};
        for(const rocsparse_matrix_type type : types)
        {
            SCOPED_TRACE(::testing::Message() << "matrix type " << static_cast<int>(type));
            ASSERT_EQ(rocsparse_set_mat_type(this->local_descr, type), rocsparse_status_success);
            ASSERT_EQ(this->valid_analysis.call(), rocsparse_status_not_implemented);
            ASSERT_EQ(this->valid_compute.call(), rocsparse_status_not_implemented);
        }
    }

    // Only the non transposed product is implemented.
    TYPED_TEST_P(BsrmvBadArg, analysis_and_compute_reject_unsupported_operation)
    {
        const rocsparse_operation ops[]
            = {rocsparse_operation_transpose, rocsparse_operation_conjugate_transpose};
        for(const rocsparse_operation op : ops)
        {
            SCOPED_TRACE(::testing::Message() << "operation " << static_cast<int>(op));
            {
                auto args  = this->valid_analysis;
                args.trans = op;
                ASSERT_EQ(args.call(), rocsparse_status_not_implemented);
            }
            {
                auto args  = this->valid_compute;
                args.trans = op;
                ASSERT_EQ(args.call(), rocsparse_status_not_implemented);
            }
        }
    }

    // block_dim must not be 0.
    TYPED_TEST_P(BsrmvBadArg, analysis_and_compute_reject_zero_block_dim)
    {
        {
            auto args      = this->valid_analysis;
            args.block_dim = 0;
            bad_arg_ut::bad_arg_recorder recorder;
            const rocsparse_status       status = args.call();
            ASSERT_EQ(status, rocsparse_status_invalid_size)
                << "returned " << rocsparse_get_status_name(status);
            ASSERT_EQ(recorder.name(), "block_dim");
            ASSERT_EQ(recorder.index(), 10);
        }
        {
            auto args      = this->valid_compute;
            args.block_dim = 0;
            bad_arg_ut::bad_arg_recorder recorder;
            const rocsparse_status       status = args.call();
            ASSERT_EQ(status, rocsparse_status_invalid_size)
                << "returned " << rocsparse_get_status_name(status);
            ASSERT_EQ(recorder.name(), "block_dim");
            ASSERT_EQ(recorder.index(), 11);
        }
    }

    REGISTER_TYPED_TEST_SUITE_P(BsrmvBadArg,
                                analysis_invalid_argument,
                                compute_invalid_argument,
                                clear_invalid_argument,
                                analysis_and_compute_reject_unsupported_matrix_type,
                                analysis_and_compute_reject_unsupported_operation,
                                analysis_and_compute_reject_zero_block_dim);

    // The pre_checkin prefix is kept from when these tests lived in rocsparse-test,
    // so existing --gtest_filter=*pre_checkin* patterns still select them.
    INSTANTIATE_TYPED_TEST_SUITE_P(pre_checkin,
                                   BsrmvBadArg,
                                   bad_arg_ut::all_precisions,
                                   bad_arg_ut::precision_name);
}
