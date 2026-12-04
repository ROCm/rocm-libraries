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
// Bad-argument unit tests of the sum of two BSR matrices:
//
//   rocsparse_bsrgeam_nnzb, rocsparse_Xbsrgeam
//
// for the precisions of the YAML suite. They replace the bad-argument part of
// clients/testings/testing_bsrgeam.cpp, which was driven by the YAML integration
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

#include <numeric>
#include <vector>

namespace
{
    using bad_arg_ut::bad_arg_case;
    using bad_arg_ut::fake_pointer;

    // ----- per-precision C API overloads ------------------------------------
    template <typename T>
    rocsparse_status bsrgeam_api(rocsparse_handle     handle,
                                 rocsparse_direction  dir,
                                 rocsparse_int        mb,
                                 rocsparse_int        nb,
                                 rocsparse_int        block_dim,
                                 const T*             alpha,
                                 rocsparse_mat_descr  descr_A,
                                 rocsparse_int        nnzb_A,
                                 const T*             bsr_val_A,
                                 const rocsparse_int* bsr_row_ptr_A,
                                 const rocsparse_int* bsr_col_ind_A,
                                 const T*             beta,
                                 rocsparse_mat_descr  descr_B,
                                 rocsparse_int        nnzb_B,
                                 const T*             bsr_val_B,
                                 const rocsparse_int* bsr_row_ptr_B,
                                 const rocsparse_int* bsr_col_ind_B,
                                 rocsparse_mat_descr  descr_C,
                                 T*                   bsr_val_C,
                                 const rocsparse_int* bsr_row_ptr_C,
                                 rocsparse_int*       bsr_col_ind_C);

#define UT_BSRGEAM_API(T, PFX)                                                 \
    template <>                                                                \
    inline rocsparse_status bsrgeam_api<T>(rocsparse_handle     handle,        \
                                           rocsparse_direction  dir,           \
                                           rocsparse_int        mb,            \
                                           rocsparse_int        nb,            \
                                           rocsparse_int        block_dim,     \
                                           const T*             alpha,         \
                                           rocsparse_mat_descr  descr_A,       \
                                           rocsparse_int        nnzb_A,        \
                                           const T*             bsr_val_A,     \
                                           const rocsparse_int* bsr_row_ptr_A, \
                                           const rocsparse_int* bsr_col_ind_A, \
                                           const T*             beta,          \
                                           rocsparse_mat_descr  descr_B,       \
                                           rocsparse_int        nnzb_B,        \
                                           const T*             bsr_val_B,     \
                                           const rocsparse_int* bsr_row_ptr_B, \
                                           const rocsparse_int* bsr_col_ind_B, \
                                           rocsparse_mat_descr  descr_C,       \
                                           T*                   bsr_val_C,     \
                                           const rocsparse_int* bsr_row_ptr_C, \
                                           rocsparse_int*       bsr_col_ind_C) \
    {                                                                          \
        return rocsparse_##PFX##bsrgeam(handle,                                \
                                        dir,                                   \
                                        mb,                                    \
                                        nb,                                    \
                                        block_dim,                             \
                                        alpha,                                 \
                                        descr_A,                               \
                                        nnzb_A,                                \
                                        bsr_val_A,                             \
                                        bsr_row_ptr_A,                         \
                                        bsr_col_ind_A,                         \
                                        beta,                                  \
                                        descr_B,                               \
                                        nnzb_B,                                \
                                        bsr_val_B,                             \
                                        bsr_row_ptr_B,                         \
                                        bsr_col_ind_B,                         \
                                        descr_C,                               \
                                        bsr_val_C,                             \
                                        bsr_row_ptr_C,                         \
                                        bsr_col_ind_C);                        \
    }
    UT_BSRGEAM_API(float, s)
    UT_BSRGEAM_API(double, d)
    UT_BSRGEAM_API(rocsparse_float_complex, c)
    UT_BSRGEAM_API(rocsparse_double_complex, z)
#undef UT_BSRGEAM_API

    // The arguments of rocsparse_bsrgeam_nnzb, in API order.
    struct bsrgeam_nnzb_args
    {
        rocsparse_handle     handle;
        rocsparse_direction  dir;
        rocsparse_int        mb;
        rocsparse_int        nb;
        rocsparse_int        block_dim;
        rocsparse_mat_descr  descr_A;
        rocsparse_int        nnzb_A;
        const rocsparse_int* bsr_row_ptr_A;
        const rocsparse_int* bsr_col_ind_A;
        rocsparse_mat_descr  descr_B;
        rocsparse_int        nnzb_B;
        const rocsparse_int* bsr_row_ptr_B;
        const rocsparse_int* bsr_col_ind_B;
        rocsparse_mat_descr  descr_C;
        rocsparse_int*       bsr_row_ptr_C;
        rocsparse_int*       nnzb_C;

        rocsparse_status call() const
        {
            return rocsparse_bsrgeam_nnzb(handle,
                                          dir,
                                          mb,
                                          nb,
                                          block_dim,
                                          descr_A,
                                          nnzb_A,
                                          bsr_row_ptr_A,
                                          bsr_col_ind_A,
                                          descr_B,
                                          nnzb_B,
                                          bsr_row_ptr_B,
                                          bsr_col_ind_B,
                                          descr_C,
                                          bsr_row_ptr_C,
                                          nnzb_C);
        }
    };

    // The arguments of rocsparse_Xbsrgeam, in API order.
    template <typename T>
    struct bsrgeam_args
    {
        rocsparse_handle     handle;
        rocsparse_direction  dir;
        rocsparse_int        mb;
        rocsparse_int        nb;
        rocsparse_int        block_dim;
        const T*             alpha;
        rocsparse_mat_descr  descr_A;
        rocsparse_int        nnzb_A;
        const T*             bsr_val_A;
        const rocsparse_int* bsr_row_ptr_A;
        const rocsparse_int* bsr_col_ind_A;
        const T*             beta;
        rocsparse_mat_descr  descr_B;
        rocsparse_int        nnzb_B;
        const T*             bsr_val_B;
        const rocsparse_int* bsr_row_ptr_B;
        const rocsparse_int* bsr_col_ind_B;
        rocsparse_mat_descr  descr_C;
        T*                   bsr_val_C;
        const rocsparse_int* bsr_row_ptr_C;
        rocsparse_int*       bsr_col_ind_C;

        rocsparse_status call() const
        {
            return bsrgeam_api<T>(handle,
                                  dir,
                                  mb,
                                  nb,
                                  block_dim,
                                  alpha,
                                  descr_A,
                                  nnzb_A,
                                  bsr_val_A,
                                  bsr_row_ptr_A,
                                  bsr_col_ind_A,
                                  beta,
                                  descr_B,
                                  nnzb_B,
                                  bsr_val_B,
                                  bsr_row_ptr_B,
                                  bsr_col_ind_B,
                                  descr_C,
                                  bsr_val_C,
                                  bsr_row_ptr_C,
                                  bsr_col_ind_C);
        }
    };

    template <typename T>
    class BsrgeamBadArg : public ::testing::Test
    {
    protected:
        static constexpr rocsparse_int safe_size = 100;

        // A failed creation throws, and gtest reports it as a failure of this test.
        rocsparse_local_handle    local_handle;
        rocsparse_local_mat_descr local_descr;
        T                         h_alpha = static_cast<T>(1);
        T                         h_beta  = static_cast<T>(1);

        // The library reads these arrays during the validation: they are real device arrays
        // (a ramp 0, 1, 2, ... for the indices and zeros for the values) instead of a fake address.
        rocsparse_int*          dev_ramp   = nullptr;
        void*                   dev_zeros  = nullptr;
        static constexpr size_t zeros_size = 1 << 20;

        // Arguments that pass validation, one set per phase.
        bsrgeam_nnzb_args valid_bsrgeam_nnzb{};
        bsrgeam_args<T>   valid_bsrgeam{};

        void SetUp() override
        {
            valid_bsrgeam_nnzb.handle        = local_handle;
            valid_bsrgeam_nnzb.dir           = rocsparse_direction_row;
            valid_bsrgeam_nnzb.mb            = safe_size;
            valid_bsrgeam_nnzb.nb            = safe_size;
            valid_bsrgeam_nnzb.block_dim     = safe_size;
            valid_bsrgeam_nnzb.descr_A       = local_descr;
            valid_bsrgeam_nnzb.nnzb_A        = safe_size;
            valid_bsrgeam_nnzb.bsr_row_ptr_A = fake_pointer<const rocsparse_int*>();
            valid_bsrgeam_nnzb.bsr_col_ind_A = fake_pointer<const rocsparse_int*>();
            valid_bsrgeam_nnzb.descr_B       = local_descr;
            valid_bsrgeam_nnzb.nnzb_B        = safe_size;
            valid_bsrgeam_nnzb.bsr_row_ptr_B = fake_pointer<const rocsparse_int*>();
            valid_bsrgeam_nnzb.bsr_col_ind_B = fake_pointer<const rocsparse_int*>();
            valid_bsrgeam_nnzb.descr_C       = local_descr;
            valid_bsrgeam_nnzb.bsr_row_ptr_C = fake_pointer<rocsparse_int*>();
            valid_bsrgeam_nnzb.nnzb_C        = fake_pointer<rocsparse_int*>();

            valid_bsrgeam.handle        = local_handle;
            valid_bsrgeam.dir           = rocsparse_direction_row;
            valid_bsrgeam.mb            = safe_size;
            valid_bsrgeam.nb            = safe_size;
            valid_bsrgeam.block_dim     = safe_size;
            valid_bsrgeam.alpha         = &h_alpha;
            valid_bsrgeam.descr_A       = local_descr;
            valid_bsrgeam.nnzb_A        = safe_size;
            valid_bsrgeam.bsr_val_A     = fake_pointer<const T*>();
            valid_bsrgeam.bsr_row_ptr_A = fake_pointer<const rocsparse_int*>();
            valid_bsrgeam.bsr_col_ind_A = fake_pointer<const rocsparse_int*>();
            valid_bsrgeam.beta          = &h_beta;
            valid_bsrgeam.descr_B       = local_descr;
            valid_bsrgeam.nnzb_B        = safe_size;
            valid_bsrgeam.bsr_val_B     = fake_pointer<const T*>();
            valid_bsrgeam.bsr_row_ptr_B = fake_pointer<const rocsparse_int*>();
            valid_bsrgeam.bsr_col_ind_B = fake_pointer<const rocsparse_int*>();
            valid_bsrgeam.descr_C       = local_descr;
            valid_bsrgeam.bsr_val_C     = fake_pointer<T*>();
            valid_bsrgeam.bsr_row_ptr_C = fake_pointer<const rocsparse_int*>();
            valid_bsrgeam.bsr_col_ind_C = fake_pointer<rocsparse_int*>();

            {
                std::vector<rocsparse_int> ramp(4 * safe_size + 1);
                std::iota(ramp.begin(), ramp.end(), 0);
                ASSERT_EQ(hipMalloc(reinterpret_cast<void**>(&dev_ramp),
                                    sizeof(rocsparse_int) * ramp.size()),
                          hipSuccess);
                ASSERT_EQ(hipMemcpy(dev_ramp,
                                    ramp.data(),
                                    sizeof(rocsparse_int) * ramp.size(),
                                    hipMemcpyHostToDevice),
                          hipSuccess);
                ASSERT_EQ(hipMalloc(&dev_zeros, zeros_size), hipSuccess);
                ASSERT_EQ(hipMemset(dev_zeros, 0, zeros_size), hipSuccess);
            }
            valid_bsrgeam_nnzb.bsr_row_ptr_C
                = static_cast<decltype(valid_bsrgeam_nnzb.bsr_row_ptr_C)>(dev_ramp);
            valid_bsrgeam.bsr_row_ptr_C
                = static_cast<decltype(valid_bsrgeam.bsr_row_ptr_C)>(dev_ramp);
        }

        void TearDown() override
        {
            (void)hipFree(dev_ramp);
            (void)hipFree(dev_zeros);
        }

        // Every argument of rocsparse_bsrgeam_nnzb, in API order.
        static std::vector<bad_arg_case<bsrgeam_nnzb_args>> bsrgeam_nnzb_cases()
        {
            using args = bsrgeam_nnzb_args;
            return {
                // clang-format off
                {"handle", 0, [](args& a) { a.handle = nullptr; }, rocsparse_status_invalid_handle},
                {"dir", 1, [](args& a) { a.dir = static_cast<rocsparse_direction>(-1); }, rocsparse_status_invalid_value},
                {"mb", 2, [](args& a) { a.mb = -1; }, rocsparse_status_invalid_size},
                {"nb", 3, [](args& a) { a.nb = -1; }, rocsparse_status_invalid_size},
                {"block_dim", 4, [](args& a) { a.block_dim = -1; }, rocsparse_status_invalid_size},
                {"block_dim", 4, [](args& a) { a.block_dim = 0; }, rocsparse_status_invalid_size},
                {"descr_A", 5, [](args& a) { a.descr_A = nullptr; }, rocsparse_status_invalid_pointer},
                {"nnzb_A", 6, [](args& a) { a.nnzb_A = -1; }, rocsparse_status_invalid_size},
                {"bsr_row_ptr_A", 7, [](args& a) { a.bsr_row_ptr_A = nullptr; }, rocsparse_status_invalid_pointer},
                {"bsr_col_ind_A", 8, [](args& a) { a.bsr_col_ind_A = nullptr; }, rocsparse_status_invalid_pointer},
                {"descr_B", 9, [](args& a) { a.descr_B = nullptr; }, rocsparse_status_invalid_pointer},
                {"nnzb_B", 10, [](args& a) { a.nnzb_B = -1; }, rocsparse_status_invalid_size},
                {"bsr_row_ptr_B", 11, [](args& a) { a.bsr_row_ptr_B = nullptr; }, rocsparse_status_invalid_pointer},
                {"bsr_col_ind_B", 12, [](args& a) { a.bsr_col_ind_B = nullptr; }, rocsparse_status_invalid_pointer},
                {"descr_C", 13, [](args& a) { a.descr_C = nullptr; }, rocsparse_status_invalid_pointer},
                {"bsr_row_ptr_C", 14, [](args& a) { a.bsr_row_ptr_C = nullptr; }, rocsparse_status_invalid_pointer},
                {"nnzb_C", 15, [](args& a) { a.nnzb_C = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }

        // Every argument of rocsparse_Xbsrgeam, in API order.
        static std::vector<bad_arg_case<bsrgeam_args<T>>> bsrgeam_cases()
        {
            using args = bsrgeam_args<T>;
            return {
                // clang-format off
                {"handle", 0, [](args& a) { a.handle = nullptr; }, rocsparse_status_invalid_handle},
                {"dir", 1, [](args& a) { a.dir = static_cast<rocsparse_direction>(-1); }, rocsparse_status_invalid_value},
                {"mb", 2, [](args& a) { a.mb = -1; }, rocsparse_status_invalid_size},
                {"nb", 3, [](args& a) { a.nb = -1; }, rocsparse_status_invalid_size},
                {"block_dim", 4, [](args& a) { a.block_dim = -1; }, rocsparse_status_invalid_size},
                {"block_dim", 4, [](args& a) { a.block_dim = 0; }, rocsparse_status_invalid_size},
                {"alpha", 5, [](args& a) { a.alpha = nullptr; }, rocsparse_status_invalid_pointer},
                {"descr_A", 6, [](args& a) { a.descr_A = nullptr; }, rocsparse_status_invalid_pointer},
                {"nnzb_A", 7, [](args& a) { a.nnzb_A = -1; }, rocsparse_status_invalid_size},
                {"bsr_val_A", 8, [](args& a) { a.bsr_val_A = nullptr; }, rocsparse_status_invalid_pointer},
                {"bsr_row_ptr_A", 9, [](args& a) { a.bsr_row_ptr_A = nullptr; }, rocsparse_status_invalid_pointer},
                {"bsr_col_ind_A", 10, [](args& a) { a.bsr_col_ind_A = nullptr; }, rocsparse_status_invalid_pointer},
                {"beta", 11, [](args& a) { a.beta = nullptr; }, rocsparse_status_invalid_pointer},
                {"descr_B", 12, [](args& a) { a.descr_B = nullptr; }, rocsparse_status_invalid_pointer},
                {"nnzb_B", 13, [](args& a) { a.nnzb_B = -1; }, rocsparse_status_invalid_size},
                {"bsr_val_B", 14, [](args& a) { a.bsr_val_B = nullptr; }, rocsparse_status_invalid_pointer},
                {"bsr_row_ptr_B", 15, [](args& a) { a.bsr_row_ptr_B = nullptr; }, rocsparse_status_invalid_pointer},
                {"bsr_col_ind_B", 16, [](args& a) { a.bsr_col_ind_B = nullptr; }, rocsparse_status_invalid_pointer},
                {"descr_C", 17, [](args& a) { a.descr_C = nullptr; }, rocsparse_status_invalid_pointer},
                {"bsr_val_C", 18, [](args& a) { a.bsr_val_C = nullptr; }, rocsparse_status_invalid_pointer},
                {"bsr_row_ptr_C", 19, [](args& a) { a.bsr_row_ptr_C = nullptr; }, rocsparse_status_invalid_pointer},
                {"bsr_col_ind_C", 20, [](args& a) { a.bsr_col_ind_C = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }
    };

    TYPED_TEST_SUITE_P(BsrgeamBadArg);

    // ----- invalid arguments --------------------------------------------------
    TYPED_TEST_P(BsrgeamBadArg, bsrgeam_nnzb_invalid_argument)
    {
        for(const auto& c : TestFixture::bsrgeam_nnzb_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            bsrgeam_nnzb_args args = this->valid_bsrgeam_nnzb;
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

    TYPED_TEST_P(BsrgeamBadArg, bsrgeam_invalid_argument)
    {
        for(const auto& c : TestFixture::bsrgeam_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            bsrgeam_args<TypeParam> args = this->valid_bsrgeam;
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
    TYPED_TEST_P(BsrgeamBadArg, reject_unsupported_matrix_type)
    {
        const rocsparse_matrix_type types[] = {rocsparse_matrix_type_symmetric,
                                               rocsparse_matrix_type_hermitian,
                                               rocsparse_matrix_type_triangular};
        for(const rocsparse_matrix_type type : types)
        {
            SCOPED_TRACE(::testing::Message() << "matrix type " << static_cast<int>(type));
            ASSERT_EQ(rocsparse_set_mat_type(this->local_descr, type), rocsparse_status_success);
            ASSERT_EQ(this->valid_bsrgeam_nnzb.call(), rocsparse_status_not_implemented);
            ASSERT_EQ(this->valid_bsrgeam.call(), rocsparse_status_not_implemented);
        }
    }

    // The matrix must be stored sorted.
    TYPED_TEST_P(BsrgeamBadArg, require_sorted_storage)
    {
        ASSERT_EQ(
            rocsparse_set_mat_storage_mode(this->local_descr, rocsparse_storage_mode_unsorted),
            rocsparse_status_success);
        ASSERT_EQ(this->valid_bsrgeam_nnzb.call(), rocsparse_status_requires_sorted_storage);
        ASSERT_EQ(this->valid_bsrgeam.call(), rocsparse_status_requires_sorted_storage);
    }

    REGISTER_TYPED_TEST_SUITE_P(BsrgeamBadArg,
                                bsrgeam_nnzb_invalid_argument,
                                bsrgeam_invalid_argument,
                                reject_unsupported_matrix_type,
                                require_sorted_storage);

    // The pre_checkin prefix is kept from when these tests lived in rocsparse-test,
    // so existing --gtest_filter=*pre_checkin* patterns still select them.
    INSTANTIATE_TYPED_TEST_SUITE_P(pre_checkin,
                                   BsrgeamBadArg,
                                   bad_arg_ut::all_precisions,
                                   bad_arg_ut::precision_name);
}
