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
// Bad-argument unit tests of the product of two BSR matrices:
//
//   rocsparse_Xbsrgemm_buffer_size, rocsparse_bsrgemm_nnzb, rocsparse_Xbsrgemm
//
// for the precisions of the YAML suite. They replace the bad-argument part of
// clients/testings/testing_bsrgemm.cpp, which was driven by the YAML integration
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
    rocsparse_status bsrgemm_buffer_size_api(rocsparse_handle     handle,
                                             rocsparse_direction  dir,
                                             rocsparse_operation  trans_A,
                                             rocsparse_operation  trans_B,
                                             rocsparse_int        mb,
                                             rocsparse_int        nb,
                                             rocsparse_int        kb,
                                             rocsparse_int        block_dim,
                                             const T*             alpha,
                                             rocsparse_mat_descr  descr_A,
                                             rocsparse_int        nnzb_A,
                                             const rocsparse_int* bsr_row_ptr_A,
                                             const rocsparse_int* bsr_col_ind_A,
                                             rocsparse_mat_descr  descr_B,
                                             rocsparse_int        nnzb_B,
                                             const rocsparse_int* bsr_row_ptr_B,
                                             const rocsparse_int* bsr_col_ind_B,
                                             const T*             beta,
                                             rocsparse_mat_descr  descr_D,
                                             rocsparse_int        nnzb_D,
                                             const rocsparse_int* bsr_row_ptr_D,
                                             const rocsparse_int* bsr_col_ind_D,
                                             rocsparse_mat_info   info_C,
                                             size_t*              buffer_size);

    template <typename T>
    rocsparse_status bsrgemm_api(rocsparse_handle     handle,
                                 rocsparse_direction  dir,
                                 rocsparse_operation  trans_A,
                                 rocsparse_operation  trans_B,
                                 rocsparse_int        mb,
                                 rocsparse_int        nb,
                                 rocsparse_int        kb,
                                 rocsparse_int        block_dim,
                                 const T*             alpha,
                                 rocsparse_mat_descr  descr_A,
                                 rocsparse_int        nnzb_A,
                                 const T*             bsr_val_A,
                                 const rocsparse_int* bsr_row_ptr_A,
                                 const rocsparse_int* bsr_col_ind_A,
                                 rocsparse_mat_descr  descr_B,
                                 rocsparse_int        nnzb_B,
                                 const T*             bsr_val_B,
                                 const rocsparse_int* bsr_row_ptr_B,
                                 const rocsparse_int* bsr_col_ind_B,
                                 const T*             beta,
                                 rocsparse_mat_descr  descr_D,
                                 rocsparse_int        nnzb_D,
                                 const T*             bsr_val_D,
                                 const rocsparse_int* bsr_row_ptr_D,
                                 const rocsparse_int* bsr_col_ind_D,
                                 rocsparse_mat_descr  descr_C,
                                 T*                   bsr_val_C,
                                 const rocsparse_int* bsr_row_ptr_C,
                                 rocsparse_int*       bsr_col_ind_C,
                                 rocsparse_mat_info   info_C,
                                 void*                temp_buffer);

#define UT_BSRGEMM_API(T, PFX)                                                             \
    template <>                                                                            \
    inline rocsparse_status bsrgemm_buffer_size_api<T>(rocsparse_handle     handle,        \
                                                       rocsparse_direction  dir,           \
                                                       rocsparse_operation  trans_A,       \
                                                       rocsparse_operation  trans_B,       \
                                                       rocsparse_int        mb,            \
                                                       rocsparse_int        nb,            \
                                                       rocsparse_int        kb,            \
                                                       rocsparse_int        block_dim,     \
                                                       const T*             alpha,         \
                                                       rocsparse_mat_descr  descr_A,       \
                                                       rocsparse_int        nnzb_A,        \
                                                       const rocsparse_int* bsr_row_ptr_A, \
                                                       const rocsparse_int* bsr_col_ind_A, \
                                                       rocsparse_mat_descr  descr_B,       \
                                                       rocsparse_int        nnzb_B,        \
                                                       const rocsparse_int* bsr_row_ptr_B, \
                                                       const rocsparse_int* bsr_col_ind_B, \
                                                       const T*             beta,          \
                                                       rocsparse_mat_descr  descr_D,       \
                                                       rocsparse_int        nnzb_D,        \
                                                       const rocsparse_int* bsr_row_ptr_D, \
                                                       const rocsparse_int* bsr_col_ind_D, \
                                                       rocsparse_mat_info   info_C,        \
                                                       size_t*              buffer_size)   \
    {                                                                                      \
        return rocsparse_##PFX##bsrgemm_buffer_size(handle,                                \
                                                    dir,                                   \
                                                    trans_A,                               \
                                                    trans_B,                               \
                                                    mb,                                    \
                                                    nb,                                    \
                                                    kb,                                    \
                                                    block_dim,                             \
                                                    alpha,                                 \
                                                    descr_A,                               \
                                                    nnzb_A,                                \
                                                    bsr_row_ptr_A,                         \
                                                    bsr_col_ind_A,                         \
                                                    descr_B,                               \
                                                    nnzb_B,                                \
                                                    bsr_row_ptr_B,                         \
                                                    bsr_col_ind_B,                         \
                                                    beta,                                  \
                                                    descr_D,                               \
                                                    nnzb_D,                                \
                                                    bsr_row_ptr_D,                         \
                                                    bsr_col_ind_D,                         \
                                                    info_C,                                \
                                                    buffer_size);                          \
    }                                                                                      \
    template <>                                                                            \
    inline rocsparse_status bsrgemm_api<T>(rocsparse_handle     handle,                    \
                                           rocsparse_direction  dir,                       \
                                           rocsparse_operation  trans_A,                   \
                                           rocsparse_operation  trans_B,                   \
                                           rocsparse_int        mb,                        \
                                           rocsparse_int        nb,                        \
                                           rocsparse_int        kb,                        \
                                           rocsparse_int        block_dim,                 \
                                           const T*             alpha,                     \
                                           rocsparse_mat_descr  descr_A,                   \
                                           rocsparse_int        nnzb_A,                    \
                                           const T*             bsr_val_A,                 \
                                           const rocsparse_int* bsr_row_ptr_A,             \
                                           const rocsparse_int* bsr_col_ind_A,             \
                                           rocsparse_mat_descr  descr_B,                   \
                                           rocsparse_int        nnzb_B,                    \
                                           const T*             bsr_val_B,                 \
                                           const rocsparse_int* bsr_row_ptr_B,             \
                                           const rocsparse_int* bsr_col_ind_B,             \
                                           const T*             beta,                      \
                                           rocsparse_mat_descr  descr_D,                   \
                                           rocsparse_int        nnzb_D,                    \
                                           const T*             bsr_val_D,                 \
                                           const rocsparse_int* bsr_row_ptr_D,             \
                                           const rocsparse_int* bsr_col_ind_D,             \
                                           rocsparse_mat_descr  descr_C,                   \
                                           T*                   bsr_val_C,                 \
                                           const rocsparse_int* bsr_row_ptr_C,             \
                                           rocsparse_int*       bsr_col_ind_C,             \
                                           rocsparse_mat_info   info_C,                    \
                                           void*                temp_buffer)               \
    {                                                                                      \
        return rocsparse_##PFX##bsrgemm(handle,                                            \
                                        dir,                                               \
                                        trans_A,                                           \
                                        trans_B,                                           \
                                        mb,                                                \
                                        nb,                                                \
                                        kb,                                                \
                                        block_dim,                                         \
                                        alpha,                                             \
                                        descr_A,                                           \
                                        nnzb_A,                                            \
                                        bsr_val_A,                                         \
                                        bsr_row_ptr_A,                                     \
                                        bsr_col_ind_A,                                     \
                                        descr_B,                                           \
                                        nnzb_B,                                            \
                                        bsr_val_B,                                         \
                                        bsr_row_ptr_B,                                     \
                                        bsr_col_ind_B,                                     \
                                        beta,                                              \
                                        descr_D,                                           \
                                        nnzb_D,                                            \
                                        bsr_val_D,                                         \
                                        bsr_row_ptr_D,                                     \
                                        bsr_col_ind_D,                                     \
                                        descr_C,                                           \
                                        bsr_val_C,                                         \
                                        bsr_row_ptr_C,                                     \
                                        bsr_col_ind_C,                                     \
                                        info_C,                                            \
                                        temp_buffer);                                      \
    }
    UT_BSRGEMM_API(float, s)
    UT_BSRGEMM_API(double, d)
    UT_BSRGEMM_API(rocsparse_float_complex, c)
    UT_BSRGEMM_API(rocsparse_double_complex, z)
#undef UT_BSRGEMM_API

    // The arguments of rocsparse_Xbsrgemm_buffer_size, in API order.
    template <typename T>
    struct bsrgemm_buffer_size_args
    {
        rocsparse_handle     handle;
        rocsparse_direction  dir;
        rocsparse_operation  trans_A;
        rocsparse_operation  trans_B;
        rocsparse_int        mb;
        rocsparse_int        nb;
        rocsparse_int        kb;
        rocsparse_int        block_dim;
        const T*             alpha;
        rocsparse_mat_descr  descr_A;
        rocsparse_int        nnzb_A;
        const rocsparse_int* bsr_row_ptr_A;
        const rocsparse_int* bsr_col_ind_A;
        rocsparse_mat_descr  descr_B;
        rocsparse_int        nnzb_B;
        const rocsparse_int* bsr_row_ptr_B;
        const rocsparse_int* bsr_col_ind_B;
        const T*             beta;
        rocsparse_mat_descr  descr_D;
        rocsparse_int        nnzb_D;
        const rocsparse_int* bsr_row_ptr_D;
        const rocsparse_int* bsr_col_ind_D;
        rocsparse_mat_info   info_C;
        size_t*              buffer_size;

        rocsparse_status call() const
        {
            return bsrgemm_buffer_size_api<T>(handle,
                                              dir,
                                              trans_A,
                                              trans_B,
                                              mb,
                                              nb,
                                              kb,
                                              block_dim,
                                              alpha,
                                              descr_A,
                                              nnzb_A,
                                              bsr_row_ptr_A,
                                              bsr_col_ind_A,
                                              descr_B,
                                              nnzb_B,
                                              bsr_row_ptr_B,
                                              bsr_col_ind_B,
                                              beta,
                                              descr_D,
                                              nnzb_D,
                                              bsr_row_ptr_D,
                                              bsr_col_ind_D,
                                              info_C,
                                              buffer_size);
        }
    };

    // The arguments of rocsparse_bsrgemm_nnzb, in API order.
    struct bsrgemm_nnzb_args
    {
        rocsparse_handle     handle;
        rocsparse_direction  dir;
        rocsparse_operation  trans_A;
        rocsparse_operation  trans_B;
        rocsparse_int        mb;
        rocsparse_int        nb;
        rocsparse_int        kb;
        rocsparse_int        block_dim;
        rocsparse_mat_descr  descr_A;
        rocsparse_int        nnzb_A;
        const rocsparse_int* bsr_row_ptr_A;
        const rocsparse_int* bsr_col_ind_A;
        rocsparse_mat_descr  descr_B;
        rocsparse_int        nnzb_B;
        const rocsparse_int* bsr_row_ptr_B;
        const rocsparse_int* bsr_col_ind_B;
        rocsparse_mat_descr  descr_D;
        rocsparse_int        nnzb_D;
        const rocsparse_int* bsr_row_ptr_D;
        const rocsparse_int* bsr_col_ind_D;
        rocsparse_mat_descr  descr_C;
        rocsparse_int*       bsr_row_ptr_C;
        rocsparse_int*       nnzb_C;
        rocsparse_mat_info   info_C;
        void*                temp_buffer;

        rocsparse_status call() const
        {
            return rocsparse_bsrgemm_nnzb(handle,
                                          dir,
                                          trans_A,
                                          trans_B,
                                          mb,
                                          nb,
                                          kb,
                                          block_dim,
                                          descr_A,
                                          nnzb_A,
                                          bsr_row_ptr_A,
                                          bsr_col_ind_A,
                                          descr_B,
                                          nnzb_B,
                                          bsr_row_ptr_B,
                                          bsr_col_ind_B,
                                          descr_D,
                                          nnzb_D,
                                          bsr_row_ptr_D,
                                          bsr_col_ind_D,
                                          descr_C,
                                          bsr_row_ptr_C,
                                          nnzb_C,
                                          info_C,
                                          temp_buffer);
        }
    };

    // The arguments of rocsparse_Xbsrgemm, in API order.
    template <typename T>
    struct bsrgemm_args
    {
        rocsparse_handle     handle;
        rocsparse_direction  dir;
        rocsparse_operation  trans_A;
        rocsparse_operation  trans_B;
        rocsparse_int        mb;
        rocsparse_int        nb;
        rocsparse_int        kb;
        rocsparse_int        block_dim;
        const T*             alpha;
        rocsparse_mat_descr  descr_A;
        rocsparse_int        nnzb_A;
        const T*             bsr_val_A;
        const rocsparse_int* bsr_row_ptr_A;
        const rocsparse_int* bsr_col_ind_A;
        rocsparse_mat_descr  descr_B;
        rocsparse_int        nnzb_B;
        const T*             bsr_val_B;
        const rocsparse_int* bsr_row_ptr_B;
        const rocsparse_int* bsr_col_ind_B;
        const T*             beta;
        rocsparse_mat_descr  descr_D;
        rocsparse_int        nnzb_D;
        const T*             bsr_val_D;
        const rocsparse_int* bsr_row_ptr_D;
        const rocsparse_int* bsr_col_ind_D;
        rocsparse_mat_descr  descr_C;
        T*                   bsr_val_C;
        const rocsparse_int* bsr_row_ptr_C;
        rocsparse_int*       bsr_col_ind_C;
        rocsparse_mat_info   info_C;
        void*                temp_buffer;

        rocsparse_status call() const
        {
            return bsrgemm_api<T>(handle,
                                  dir,
                                  trans_A,
                                  trans_B,
                                  mb,
                                  nb,
                                  kb,
                                  block_dim,
                                  alpha,
                                  descr_A,
                                  nnzb_A,
                                  bsr_val_A,
                                  bsr_row_ptr_A,
                                  bsr_col_ind_A,
                                  descr_B,
                                  nnzb_B,
                                  bsr_val_B,
                                  bsr_row_ptr_B,
                                  bsr_col_ind_B,
                                  beta,
                                  descr_D,
                                  nnzb_D,
                                  bsr_val_D,
                                  bsr_row_ptr_D,
                                  bsr_col_ind_D,
                                  descr_C,
                                  bsr_val_C,
                                  bsr_row_ptr_C,
                                  bsr_col_ind_C,
                                  info_C,
                                  temp_buffer);
        }
    };

    template <typename T>
    class BsrgemmBadArg : public ::testing::Test
    {
    protected:
        static constexpr rocsparse_int safe_size = 100;

        // A failed creation throws, and gtest reports it as a failure of this test.
        rocsparse_local_handle    local_handle;
        rocsparse_local_mat_descr local_descr;
        rocsparse_local_mat_info  local_info;
        T                         h_alpha = static_cast<T>(1);
        T                         h_beta  = static_cast<T>(1);

        // Runs the buffer size phase: the library keeps the kind of product (A * B, D or both) in the info.
        // The call must give `expected`, and blame no argument: if the priming call were rejected for
        // another reason, the later phases would not test what they claim to. With neither alpha nor
        // beta there is nothing to compute, so that call is rejected (invalid_pointer), after the info
        // was set up. Fatal: call it through ASSERT_NO_FATAL_FAILURE.
        template <typename ARGS>
        void prime(ARGS args, rocsparse_status expected)
        {
            size_t buffer_size = 0;
            args.buffer_size   = &buffer_size;
            bad_arg_ut::bad_arg_recorder recorder;
            const rocsparse_status       status = args.call();
            ASSERT_EQ(status, expected)
                << "the priming call returned " << rocsparse_get_status_name(status)
                << ", expected " << rocsparse_get_status_name(expected);
            ASSERT_EQ(recorder.name(), "") << "the priming call blamed an argument";
        }

        // The library reads these arrays during the validation: they are real device arrays
        // (a ramp 0, 1, 2, ... for the indices and zeros for the values) instead of a fake address.
        rocsparse_int*          dev_ramp   = nullptr;
        void*                   dev_zeros  = nullptr;
        static constexpr size_t zeros_size = 1 << 20;

        // Arguments that pass validation, one set per phase.
        bsrgemm_buffer_size_args<T> valid_buffer_size_neither{};
        bsrgemm_nnzb_args           valid_nnz_neither{};
        bsrgemm_args<T>             valid_compute_neither{};
        bsrgemm_buffer_size_args<T> valid_buffer_size_product{};
        bsrgemm_nnzb_args           valid_nnz_product{};
        bsrgemm_args<T>             valid_compute_product{};
        bsrgemm_buffer_size_args<T> valid_buffer_size_addend{};
        bsrgemm_nnzb_args           valid_nnz_addend{};
        bsrgemm_args<T>             valid_compute_addend{};
        bsrgemm_buffer_size_args<T> valid_buffer_size_both{};
        bsrgemm_nnzb_args           valid_nnz_both{};
        bsrgemm_args<T>             valid_compute_both{};

        void SetUp() override
        {
            valid_buffer_size_neither.handle        = local_handle;
            valid_buffer_size_neither.dir           = rocsparse_direction_row;
            valid_buffer_size_neither.trans_A       = rocsparse_operation_none;
            valid_buffer_size_neither.trans_B       = rocsparse_operation_none;
            valid_buffer_size_neither.mb            = safe_size;
            valid_buffer_size_neither.nb            = safe_size;
            valid_buffer_size_neither.kb            = safe_size;
            valid_buffer_size_neither.block_dim     = safe_size;
            valid_buffer_size_neither.alpha         = nullptr;
            valid_buffer_size_neither.descr_A       = nullptr;
            valid_buffer_size_neither.nnzb_A        = 0;
            valid_buffer_size_neither.bsr_row_ptr_A = nullptr;
            valid_buffer_size_neither.bsr_col_ind_A = nullptr;
            valid_buffer_size_neither.descr_B       = nullptr;
            valid_buffer_size_neither.nnzb_B        = 0;
            valid_buffer_size_neither.bsr_row_ptr_B = nullptr;
            valid_buffer_size_neither.bsr_col_ind_B = nullptr;
            valid_buffer_size_neither.beta          = nullptr;
            valid_buffer_size_neither.descr_D       = nullptr;
            valid_buffer_size_neither.nnzb_D        = 0;
            valid_buffer_size_neither.bsr_row_ptr_D = nullptr;
            valid_buffer_size_neither.bsr_col_ind_D = nullptr;
            valid_buffer_size_neither.info_C        = local_info;
            valid_buffer_size_neither.buffer_size   = fake_pointer<size_t*>();

            valid_nnz_neither.handle        = local_handle;
            valid_nnz_neither.dir           = rocsparse_direction_row;
            valid_nnz_neither.trans_A       = rocsparse_operation_none;
            valid_nnz_neither.trans_B       = rocsparse_operation_none;
            valid_nnz_neither.mb            = safe_size;
            valid_nnz_neither.nb            = safe_size;
            valid_nnz_neither.kb            = safe_size;
            valid_nnz_neither.block_dim     = safe_size;
            valid_nnz_neither.descr_A       = nullptr;
            valid_nnz_neither.nnzb_A        = 0;
            valid_nnz_neither.bsr_row_ptr_A = nullptr;
            valid_nnz_neither.bsr_col_ind_A = nullptr;
            valid_nnz_neither.descr_B       = nullptr;
            valid_nnz_neither.nnzb_B        = 0;
            valid_nnz_neither.bsr_row_ptr_B = nullptr;
            valid_nnz_neither.bsr_col_ind_B = nullptr;
            valid_nnz_neither.descr_D       = nullptr;
            valid_nnz_neither.nnzb_D        = 0;
            valid_nnz_neither.bsr_row_ptr_D = nullptr;
            valid_nnz_neither.bsr_col_ind_D = nullptr;
            valid_nnz_neither.descr_C       = local_descr;
            valid_nnz_neither.bsr_row_ptr_C = fake_pointer<rocsparse_int*>();
            valid_nnz_neither.nnzb_C        = fake_pointer<rocsparse_int*>();
            valid_nnz_neither.info_C        = local_info;
            valid_nnz_neither.temp_buffer   = fake_pointer();

            valid_compute_neither.handle        = local_handle;
            valid_compute_neither.dir           = rocsparse_direction_row;
            valid_compute_neither.trans_A       = rocsparse_operation_none;
            valid_compute_neither.trans_B       = rocsparse_operation_none;
            valid_compute_neither.mb            = safe_size;
            valid_compute_neither.nb            = safe_size;
            valid_compute_neither.kb            = safe_size;
            valid_compute_neither.block_dim     = safe_size;
            valid_compute_neither.alpha         = nullptr;
            valid_compute_neither.descr_A       = nullptr;
            valid_compute_neither.nnzb_A        = 0;
            valid_compute_neither.bsr_val_A     = nullptr;
            valid_compute_neither.bsr_row_ptr_A = nullptr;
            valid_compute_neither.bsr_col_ind_A = nullptr;
            valid_compute_neither.descr_B       = nullptr;
            valid_compute_neither.nnzb_B        = 0;
            valid_compute_neither.bsr_val_B     = nullptr;
            valid_compute_neither.bsr_row_ptr_B = nullptr;
            valid_compute_neither.bsr_col_ind_B = nullptr;
            valid_compute_neither.beta          = nullptr;
            valid_compute_neither.descr_D       = nullptr;
            valid_compute_neither.nnzb_D        = 0;
            valid_compute_neither.bsr_val_D     = nullptr;
            valid_compute_neither.bsr_row_ptr_D = nullptr;
            valid_compute_neither.bsr_col_ind_D = nullptr;
            valid_compute_neither.descr_C       = local_descr;
            valid_compute_neither.bsr_val_C     = fake_pointer<T*>();
            valid_compute_neither.bsr_row_ptr_C = fake_pointer<const rocsparse_int*>();
            valid_compute_neither.bsr_col_ind_C = fake_pointer<rocsparse_int*>();
            valid_compute_neither.info_C        = local_info;
            valid_compute_neither.temp_buffer   = fake_pointer();

            valid_buffer_size_product.handle        = local_handle;
            valid_buffer_size_product.dir           = rocsparse_direction_row;
            valid_buffer_size_product.trans_A       = rocsparse_operation_none;
            valid_buffer_size_product.trans_B       = rocsparse_operation_none;
            valid_buffer_size_product.mb            = safe_size;
            valid_buffer_size_product.nb            = safe_size;
            valid_buffer_size_product.kb            = safe_size;
            valid_buffer_size_product.block_dim     = safe_size;
            valid_buffer_size_product.alpha         = &h_alpha;
            valid_buffer_size_product.descr_A       = local_descr;
            valid_buffer_size_product.nnzb_A        = safe_size;
            valid_buffer_size_product.bsr_row_ptr_A = fake_pointer<const rocsparse_int*>();
            valid_buffer_size_product.bsr_col_ind_A = fake_pointer<const rocsparse_int*>();
            valid_buffer_size_product.descr_B       = local_descr;
            valid_buffer_size_product.nnzb_B        = safe_size;
            valid_buffer_size_product.bsr_row_ptr_B = fake_pointer<const rocsparse_int*>();
            valid_buffer_size_product.bsr_col_ind_B = fake_pointer<const rocsparse_int*>();
            valid_buffer_size_product.beta          = nullptr;
            valid_buffer_size_product.descr_D       = nullptr;
            valid_buffer_size_product.nnzb_D        = 0;
            valid_buffer_size_product.bsr_row_ptr_D = nullptr;
            valid_buffer_size_product.bsr_col_ind_D = nullptr;
            valid_buffer_size_product.info_C        = local_info;
            valid_buffer_size_product.buffer_size   = fake_pointer<size_t*>();

            valid_nnz_product.handle        = local_handle;
            valid_nnz_product.dir           = rocsparse_direction_row;
            valid_nnz_product.trans_A       = rocsparse_operation_none;
            valid_nnz_product.trans_B       = rocsparse_operation_none;
            valid_nnz_product.mb            = safe_size;
            valid_nnz_product.nb            = safe_size;
            valid_nnz_product.kb            = safe_size;
            valid_nnz_product.block_dim     = safe_size;
            valid_nnz_product.descr_A       = local_descr;
            valid_nnz_product.nnzb_A        = safe_size;
            valid_nnz_product.bsr_row_ptr_A = fake_pointer<const rocsparse_int*>();
            valid_nnz_product.bsr_col_ind_A = fake_pointer<const rocsparse_int*>();
            valid_nnz_product.descr_B       = local_descr;
            valid_nnz_product.nnzb_B        = safe_size;
            valid_nnz_product.bsr_row_ptr_B = fake_pointer<const rocsparse_int*>();
            valid_nnz_product.bsr_col_ind_B = fake_pointer<const rocsparse_int*>();
            valid_nnz_product.descr_D       = nullptr;
            valid_nnz_product.nnzb_D        = 0;
            valid_nnz_product.bsr_row_ptr_D = nullptr;
            valid_nnz_product.bsr_col_ind_D = nullptr;
            valid_nnz_product.descr_C       = local_descr;
            valid_nnz_product.bsr_row_ptr_C = fake_pointer<rocsparse_int*>();
            valid_nnz_product.nnzb_C        = fake_pointer<rocsparse_int*>();
            valid_nnz_product.info_C        = local_info;
            valid_nnz_product.temp_buffer   = fake_pointer();

            valid_compute_product.handle        = local_handle;
            valid_compute_product.dir           = rocsparse_direction_row;
            valid_compute_product.trans_A       = rocsparse_operation_none;
            valid_compute_product.trans_B       = rocsparse_operation_none;
            valid_compute_product.mb            = safe_size;
            valid_compute_product.nb            = safe_size;
            valid_compute_product.kb            = safe_size;
            valid_compute_product.block_dim     = safe_size;
            valid_compute_product.alpha         = &h_alpha;
            valid_compute_product.descr_A       = local_descr;
            valid_compute_product.nnzb_A        = safe_size;
            valid_compute_product.bsr_val_A     = fake_pointer<const T*>();
            valid_compute_product.bsr_row_ptr_A = fake_pointer<const rocsparse_int*>();
            valid_compute_product.bsr_col_ind_A = fake_pointer<const rocsparse_int*>();
            valid_compute_product.descr_B       = local_descr;
            valid_compute_product.nnzb_B        = safe_size;
            valid_compute_product.bsr_val_B     = fake_pointer<const T*>();
            valid_compute_product.bsr_row_ptr_B = fake_pointer<const rocsparse_int*>();
            valid_compute_product.bsr_col_ind_B = fake_pointer<const rocsparse_int*>();
            valid_compute_product.beta          = nullptr;
            valid_compute_product.descr_D       = nullptr;
            valid_compute_product.nnzb_D        = 0;
            valid_compute_product.bsr_val_D     = nullptr;
            valid_compute_product.bsr_row_ptr_D = nullptr;
            valid_compute_product.bsr_col_ind_D = nullptr;
            valid_compute_product.descr_C       = local_descr;
            valid_compute_product.bsr_val_C     = fake_pointer<T*>();
            valid_compute_product.bsr_row_ptr_C = fake_pointer<const rocsparse_int*>();
            valid_compute_product.bsr_col_ind_C = fake_pointer<rocsparse_int*>();
            valid_compute_product.info_C        = local_info;
            valid_compute_product.temp_buffer   = fake_pointer();

            valid_buffer_size_addend.handle        = local_handle;
            valid_buffer_size_addend.dir           = rocsparse_direction_row;
            valid_buffer_size_addend.trans_A       = rocsparse_operation_none;
            valid_buffer_size_addend.trans_B       = rocsparse_operation_none;
            valid_buffer_size_addend.mb            = safe_size;
            valid_buffer_size_addend.nb            = safe_size;
            valid_buffer_size_addend.kb            = safe_size;
            valid_buffer_size_addend.block_dim     = safe_size;
            valid_buffer_size_addend.alpha         = nullptr;
            valid_buffer_size_addend.descr_A       = nullptr;
            valid_buffer_size_addend.nnzb_A        = 0;
            valid_buffer_size_addend.bsr_row_ptr_A = nullptr;
            valid_buffer_size_addend.bsr_col_ind_A = nullptr;
            valid_buffer_size_addend.descr_B       = nullptr;
            valid_buffer_size_addend.nnzb_B        = 0;
            valid_buffer_size_addend.bsr_row_ptr_B = nullptr;
            valid_buffer_size_addend.bsr_col_ind_B = nullptr;
            valid_buffer_size_addend.beta          = &h_beta;
            valid_buffer_size_addend.descr_D       = local_descr;
            valid_buffer_size_addend.nnzb_D        = safe_size;
            valid_buffer_size_addend.bsr_row_ptr_D = fake_pointer<const rocsparse_int*>();
            valid_buffer_size_addend.bsr_col_ind_D = fake_pointer<const rocsparse_int*>();
            valid_buffer_size_addend.info_C        = local_info;
            valid_buffer_size_addend.buffer_size   = fake_pointer<size_t*>();

            valid_nnz_addend.handle        = local_handle;
            valid_nnz_addend.dir           = rocsparse_direction_row;
            valid_nnz_addend.trans_A       = rocsparse_operation_none;
            valid_nnz_addend.trans_B       = rocsparse_operation_none;
            valid_nnz_addend.mb            = safe_size;
            valid_nnz_addend.nb            = safe_size;
            valid_nnz_addend.kb            = safe_size;
            valid_nnz_addend.block_dim     = safe_size;
            valid_nnz_addend.descr_A       = nullptr;
            valid_nnz_addend.nnzb_A        = 0;
            valid_nnz_addend.bsr_row_ptr_A = nullptr;
            valid_nnz_addend.bsr_col_ind_A = nullptr;
            valid_nnz_addend.descr_B       = nullptr;
            valid_nnz_addend.nnzb_B        = 0;
            valid_nnz_addend.bsr_row_ptr_B = nullptr;
            valid_nnz_addend.bsr_col_ind_B = nullptr;
            valid_nnz_addend.descr_D       = local_descr;
            valid_nnz_addend.nnzb_D        = safe_size;
            valid_nnz_addend.bsr_row_ptr_D = fake_pointer<const rocsparse_int*>();
            valid_nnz_addend.bsr_col_ind_D = fake_pointer<const rocsparse_int*>();
            valid_nnz_addend.descr_C       = local_descr;
            valid_nnz_addend.bsr_row_ptr_C = fake_pointer<rocsparse_int*>();
            valid_nnz_addend.nnzb_C        = fake_pointer<rocsparse_int*>();
            valid_nnz_addend.info_C        = local_info;
            valid_nnz_addend.temp_buffer   = nullptr;

            valid_compute_addend.handle        = local_handle;
            valid_compute_addend.dir           = rocsparse_direction_row;
            valid_compute_addend.trans_A       = rocsparse_operation_none;
            valid_compute_addend.trans_B       = rocsparse_operation_none;
            valid_compute_addend.mb            = safe_size;
            valid_compute_addend.nb            = safe_size;
            valid_compute_addend.kb            = safe_size;
            valid_compute_addend.block_dim     = safe_size;
            valid_compute_addend.alpha         = nullptr;
            valid_compute_addend.descr_A       = nullptr;
            valid_compute_addend.nnzb_A        = 0;
            valid_compute_addend.bsr_val_A     = nullptr;
            valid_compute_addend.bsr_row_ptr_A = nullptr;
            valid_compute_addend.bsr_col_ind_A = nullptr;
            valid_compute_addend.descr_B       = nullptr;
            valid_compute_addend.nnzb_B        = 0;
            valid_compute_addend.bsr_val_B     = nullptr;
            valid_compute_addend.bsr_row_ptr_B = nullptr;
            valid_compute_addend.bsr_col_ind_B = nullptr;
            valid_compute_addend.beta          = &h_beta;
            valid_compute_addend.descr_D       = local_descr;
            valid_compute_addend.nnzb_D        = safe_size;
            valid_compute_addend.bsr_val_D     = fake_pointer<const T*>();
            valid_compute_addend.bsr_row_ptr_D = fake_pointer<const rocsparse_int*>();
            valid_compute_addend.bsr_col_ind_D = fake_pointer<const rocsparse_int*>();
            valid_compute_addend.descr_C       = local_descr;
            valid_compute_addend.bsr_val_C     = fake_pointer<T*>();
            valid_compute_addend.bsr_row_ptr_C = fake_pointer<const rocsparse_int*>();
            valid_compute_addend.bsr_col_ind_C = fake_pointer<rocsparse_int*>();
            valid_compute_addend.info_C        = local_info;
            valid_compute_addend.temp_buffer   = nullptr;

            valid_buffer_size_both.handle        = local_handle;
            valid_buffer_size_both.dir           = rocsparse_direction_row;
            valid_buffer_size_both.trans_A       = rocsparse_operation_none;
            valid_buffer_size_both.trans_B       = rocsparse_operation_none;
            valid_buffer_size_both.mb            = safe_size;
            valid_buffer_size_both.nb            = safe_size;
            valid_buffer_size_both.kb            = safe_size;
            valid_buffer_size_both.block_dim     = safe_size;
            valid_buffer_size_both.alpha         = &h_alpha;
            valid_buffer_size_both.descr_A       = local_descr;
            valid_buffer_size_both.nnzb_A        = safe_size;
            valid_buffer_size_both.bsr_row_ptr_A = fake_pointer<const rocsparse_int*>();
            valid_buffer_size_both.bsr_col_ind_A = fake_pointer<const rocsparse_int*>();
            valid_buffer_size_both.descr_B       = local_descr;
            valid_buffer_size_both.nnzb_B        = safe_size;
            valid_buffer_size_both.bsr_row_ptr_B = fake_pointer<const rocsparse_int*>();
            valid_buffer_size_both.bsr_col_ind_B = fake_pointer<const rocsparse_int*>();
            valid_buffer_size_both.beta          = &h_beta;
            valid_buffer_size_both.descr_D       = local_descr;
            valid_buffer_size_both.nnzb_D        = safe_size;
            valid_buffer_size_both.bsr_row_ptr_D = fake_pointer<const rocsparse_int*>();
            valid_buffer_size_both.bsr_col_ind_D = fake_pointer<const rocsparse_int*>();
            valid_buffer_size_both.info_C        = local_info;
            valid_buffer_size_both.buffer_size   = fake_pointer<size_t*>();

            valid_nnz_both.handle        = local_handle;
            valid_nnz_both.dir           = rocsparse_direction_row;
            valid_nnz_both.trans_A       = rocsparse_operation_none;
            valid_nnz_both.trans_B       = rocsparse_operation_none;
            valid_nnz_both.mb            = safe_size;
            valid_nnz_both.nb            = safe_size;
            valid_nnz_both.kb            = safe_size;
            valid_nnz_both.block_dim     = safe_size;
            valid_nnz_both.descr_A       = local_descr;
            valid_nnz_both.nnzb_A        = safe_size;
            valid_nnz_both.bsr_row_ptr_A = fake_pointer<const rocsparse_int*>();
            valid_nnz_both.bsr_col_ind_A = fake_pointer<const rocsparse_int*>();
            valid_nnz_both.descr_B       = local_descr;
            valid_nnz_both.nnzb_B        = safe_size;
            valid_nnz_both.bsr_row_ptr_B = fake_pointer<const rocsparse_int*>();
            valid_nnz_both.bsr_col_ind_B = fake_pointer<const rocsparse_int*>();
            valid_nnz_both.descr_D       = local_descr;
            valid_nnz_both.nnzb_D        = safe_size;
            valid_nnz_both.bsr_row_ptr_D = fake_pointer<const rocsparse_int*>();
            valid_nnz_both.bsr_col_ind_D = fake_pointer<const rocsparse_int*>();
            valid_nnz_both.descr_C       = local_descr;
            valid_nnz_both.bsr_row_ptr_C = fake_pointer<rocsparse_int*>();
            valid_nnz_both.nnzb_C        = fake_pointer<rocsparse_int*>();
            valid_nnz_both.info_C        = local_info;
            valid_nnz_both.temp_buffer   = fake_pointer();

            valid_compute_both.handle        = local_handle;
            valid_compute_both.dir           = rocsparse_direction_row;
            valid_compute_both.trans_A       = rocsparse_operation_none;
            valid_compute_both.trans_B       = rocsparse_operation_none;
            valid_compute_both.mb            = safe_size;
            valid_compute_both.nb            = safe_size;
            valid_compute_both.kb            = safe_size;
            valid_compute_both.block_dim     = safe_size;
            valid_compute_both.alpha         = &h_alpha;
            valid_compute_both.descr_A       = local_descr;
            valid_compute_both.nnzb_A        = safe_size;
            valid_compute_both.bsr_val_A     = fake_pointer<const T*>();
            valid_compute_both.bsr_row_ptr_A = fake_pointer<const rocsparse_int*>();
            valid_compute_both.bsr_col_ind_A = fake_pointer<const rocsparse_int*>();
            valid_compute_both.descr_B       = local_descr;
            valid_compute_both.nnzb_B        = safe_size;
            valid_compute_both.bsr_val_B     = fake_pointer<const T*>();
            valid_compute_both.bsr_row_ptr_B = fake_pointer<const rocsparse_int*>();
            valid_compute_both.bsr_col_ind_B = fake_pointer<const rocsparse_int*>();
            valid_compute_both.beta          = &h_beta;
            valid_compute_both.descr_D       = local_descr;
            valid_compute_both.nnzb_D        = safe_size;
            valid_compute_both.bsr_val_D     = fake_pointer<const T*>();
            valid_compute_both.bsr_row_ptr_D = fake_pointer<const rocsparse_int*>();
            valid_compute_both.bsr_col_ind_D = fake_pointer<const rocsparse_int*>();
            valid_compute_both.descr_C       = local_descr;
            valid_compute_both.bsr_val_C     = fake_pointer<T*>();
            valid_compute_both.bsr_row_ptr_C = fake_pointer<const rocsparse_int*>();
            valid_compute_both.bsr_col_ind_C = fake_pointer<rocsparse_int*>();
            valid_compute_both.info_C        = local_info;
            valid_compute_both.temp_buffer   = fake_pointer();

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
            valid_nnz_neither.bsr_row_ptr_C
                = static_cast<decltype(valid_nnz_neither.bsr_row_ptr_C)>(dev_ramp);
            valid_compute_neither.bsr_row_ptr_C
                = static_cast<decltype(valid_compute_neither.bsr_row_ptr_C)>(dev_ramp);
            valid_nnz_product.bsr_row_ptr_C
                = static_cast<decltype(valid_nnz_product.bsr_row_ptr_C)>(dev_ramp);
            valid_compute_product.bsr_row_ptr_C
                = static_cast<decltype(valid_compute_product.bsr_row_ptr_C)>(dev_ramp);
            valid_nnz_addend.bsr_row_ptr_C
                = static_cast<decltype(valid_nnz_addend.bsr_row_ptr_C)>(dev_ramp);
            valid_compute_addend.bsr_row_ptr_C
                = static_cast<decltype(valid_compute_addend.bsr_row_ptr_C)>(dev_ramp);
            valid_nnz_both.bsr_row_ptr_C
                = static_cast<decltype(valid_nnz_both.bsr_row_ptr_C)>(dev_ramp);
            valid_compute_both.bsr_row_ptr_C
                = static_cast<decltype(valid_compute_both.bsr_row_ptr_C)>(dev_ramp);
        }

        void TearDown() override
        {
            (void)hipFree(dev_ramp);
            (void)hipFree(dev_zeros);
        }

        // Every argument of rocsparse_Xbsrgemm_buffer_size, in API order, except the following, which are not tested for a null pointer:
        //   alpha: null in this scenario: a null alpha means A * B is not computed;
        //   descr_A, nnzb_A, bsr_row_ptr_A, bsr_col_ind_A, descr_B, nnzb_B, bsr_row_ptr_B, bsr_col_ind_B, descr_D, nnzb_D, bsr_row_ptr_D, bsr_col_ind_D: unused: with neither alpha nor beta there is nothing to compute;
        //   beta: null in this scenario: a null beta means D is not added.
        static std::vector<bad_arg_case<bsrgemm_buffer_size_args<T>>> buffer_size_neither_cases()
        {
            using args = bsrgemm_buffer_size_args<T>;
            return {
                // clang-format off
                {"handle", 0, [](args& a) { a.handle = nullptr; }, rocsparse_status_invalid_handle},
                {"dir", 1, [](args& a) { a.dir = static_cast<rocsparse_direction>(-1); }, rocsparse_status_invalid_value},
                {"trans_A", 2, [](args& a) { a.trans_A = static_cast<rocsparse_operation>(-1); }, rocsparse_status_invalid_value},
                {"trans_B", 3, [](args& a) { a.trans_B = static_cast<rocsparse_operation>(-1); }, rocsparse_status_invalid_value},
                {"mb", 4, [](args& a) { a.mb = -1; }, rocsparse_status_invalid_size},
                {"nb", 5, [](args& a) { a.nb = -1; }, rocsparse_status_invalid_size},
                {"kb", 6, [](args& a) { a.kb = -1; }, rocsparse_status_invalid_size},
                {"block_dim", 7, [](args& a) { a.block_dim = -1; }, rocsparse_status_invalid_size},
                {"info_C", 22, [](args& a) { a.info_C = nullptr; }, rocsparse_status_invalid_pointer},
                {"buffer_size", 23, [](args& a) { a.buffer_size = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }

        // Every argument of rocsparse_bsrgemm_nnzb, in API order, except descr_A, nnzb_A, bsr_row_ptr_A, bsr_col_ind_A, descr_B, nnzb_B, bsr_row_ptr_B, bsr_col_ind_B, descr_D, nnzb_D, bsr_row_ptr_D, bsr_col_ind_D, descr_C, temp_buffer: unused: with neither alpha nor beta there is nothing to compute.
        static std::vector<bad_arg_case<bsrgemm_nnzb_args>> nnz_neither_cases()
        {
            using args = bsrgemm_nnzb_args;
            return {
                // clang-format off
                {"handle", 0, [](args& a) { a.handle = nullptr; }, rocsparse_status_invalid_handle},
                {"dir", 1, [](args& a) { a.dir = static_cast<rocsparse_direction>(-1); }, rocsparse_status_invalid_value},
                {"trans_A", 2, [](args& a) { a.trans_A = static_cast<rocsparse_operation>(-1); }, rocsparse_status_invalid_value},
                {"trans_B", 3, [](args& a) { a.trans_B = static_cast<rocsparse_operation>(-1); }, rocsparse_status_invalid_value},
                {"mb", 4, [](args& a) { a.mb = -1; }, rocsparse_status_invalid_size},
                {"nb", 5, [](args& a) { a.nb = -1; }, rocsparse_status_invalid_size},
                {"kb", 6, [](args& a) { a.kb = -1; }, rocsparse_status_invalid_size},
                {"block_dim", 7, [](args& a) { a.block_dim = -1; }, rocsparse_status_invalid_size},
                {"bsr_row_ptr_C", 21, [](args& a) { a.bsr_row_ptr_C = nullptr; }, rocsparse_status_invalid_pointer},
                {"nnzb_C", 22, [](args& a) { a.nnzb_C = nullptr; }, rocsparse_status_invalid_pointer},
                {"info_C", 23, [](args& a) { a.info_C = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }

        // Every argument of rocsparse_Xbsrgemm, in API order, except the following, which are not tested for a null pointer:
        //   alpha: null in this scenario: a null alpha means A * B is not computed;
        //   descr_A, nnzb_A, bsr_val_A, bsr_row_ptr_A, bsr_col_ind_A, descr_B, nnzb_B, bsr_val_B, bsr_row_ptr_B, bsr_col_ind_B, descr_D, nnzb_D, bsr_val_D, bsr_row_ptr_D, bsr_col_ind_D, descr_C, bsr_val_C, bsr_row_ptr_C, bsr_col_ind_C: unused: with neither alpha nor beta there is nothing to compute;
        //   beta: null in this scenario: a null beta means D is not added.
        static std::vector<bad_arg_case<bsrgemm_args<T>>> compute_neither_cases()
        {
            using args = bsrgemm_args<T>;
            return {
                // clang-format off
                {"handle", 0, [](args& a) { a.handle = nullptr; }, rocsparse_status_invalid_handle},
                {"dir", 1, [](args& a) { a.dir = static_cast<rocsparse_direction>(-1); }, rocsparse_status_invalid_value},
                {"trans_A", 2, [](args& a) { a.trans_A = static_cast<rocsparse_operation>(-1); }, rocsparse_status_invalid_value},
                {"trans_B", 3, [](args& a) { a.trans_B = static_cast<rocsparse_operation>(-1); }, rocsparse_status_invalid_value},
                {"mb", 4, [](args& a) { a.mb = -1; }, rocsparse_status_invalid_size},
                {"nb", 5, [](args& a) { a.nb = -1; }, rocsparse_status_invalid_size},
                {"kb", 6, [](args& a) { a.kb = -1; }, rocsparse_status_invalid_size},
                {"block_dim", 7, [](args& a) { a.block_dim = -1; }, rocsparse_status_invalid_size},
                {"info_C", 29, [](args& a) { a.info_C = nullptr; }, rocsparse_status_invalid_pointer},
                {"temp_buffer", 30, [](args& a) { a.temp_buffer = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }

        // Every argument of rocsparse_Xbsrgemm_buffer_size, in API order, except the following, which are not tested for a null pointer:
        //   alpha: a null alpha selects the scenario without A * B, which has its own tests;
        //   beta: null in this scenario: a null beta means D is not added;
        //   descr_D, nnzb_D, bsr_row_ptr_D, bsr_col_ind_D: unused: beta is null, so D is not read.
        static std::vector<bad_arg_case<bsrgemm_buffer_size_args<T>>> buffer_size_product_cases()
        {
            using args = bsrgemm_buffer_size_args<T>;
            return {
                // clang-format off
                {"handle", 0, [](args& a) { a.handle = nullptr; }, rocsparse_status_invalid_handle},
                {"dir", 1, [](args& a) { a.dir = static_cast<rocsparse_direction>(-1); }, rocsparse_status_invalid_value},
                {"trans_A", 2, [](args& a) { a.trans_A = static_cast<rocsparse_operation>(-1); }, rocsparse_status_invalid_value},
                {"trans_B", 3, [](args& a) { a.trans_B = static_cast<rocsparse_operation>(-1); }, rocsparse_status_invalid_value},
                {"mb", 4, [](args& a) { a.mb = -1; }, rocsparse_status_invalid_size},
                {"nb", 5, [](args& a) { a.nb = -1; }, rocsparse_status_invalid_size},
                {"kb", 6, [](args& a) { a.kb = -1; }, rocsparse_status_invalid_size},
                {"block_dim", 7, [](args& a) { a.block_dim = -1; }, rocsparse_status_invalid_size},
                {"descr_A", 9, [](args& a) { a.descr_A = nullptr; }, rocsparse_status_invalid_pointer},
                {"nnzb_A", 10, [](args& a) { a.nnzb_A = -1; }, rocsparse_status_invalid_size},
                {"bsr_row_ptr_A", 11, [](args& a) { a.bsr_row_ptr_A = nullptr; }, rocsparse_status_invalid_pointer},
                {"bsr_col_ind_A", 12, [](args& a) { a.bsr_col_ind_A = nullptr; }, rocsparse_status_invalid_pointer},
                {"descr_B", 13, [](args& a) { a.descr_B = nullptr; }, rocsparse_status_invalid_pointer},
                {"nnzb_B", 14, [](args& a) { a.nnzb_B = -1; }, rocsparse_status_invalid_size},
                {"bsr_row_ptr_B", 15, [](args& a) { a.bsr_row_ptr_B = nullptr; }, rocsparse_status_invalid_pointer},
                {"bsr_col_ind_B", 16, [](args& a) { a.bsr_col_ind_B = nullptr; }, rocsparse_status_invalid_pointer},
                {"info_C", 22, [](args& a) { a.info_C = nullptr; }, rocsparse_status_invalid_pointer},
                {"buffer_size", 23, [](args& a) { a.buffer_size = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }

        // Every argument of rocsparse_bsrgemm_nnzb, in API order, except descr_D, nnzb_D, bsr_row_ptr_D, bsr_col_ind_D: unused: beta is null, so D is not read.
        static std::vector<bad_arg_case<bsrgemm_nnzb_args>> nnz_product_cases()
        {
            using args = bsrgemm_nnzb_args;
            return {
                // clang-format off
                {"handle", 0, [](args& a) { a.handle = nullptr; }, rocsparse_status_invalid_handle},
                {"dir", 1, [](args& a) { a.dir = static_cast<rocsparse_direction>(-1); }, rocsparse_status_invalid_value},
                {"trans_A", 2, [](args& a) { a.trans_A = static_cast<rocsparse_operation>(-1); }, rocsparse_status_invalid_value},
                {"trans_B", 3, [](args& a) { a.trans_B = static_cast<rocsparse_operation>(-1); }, rocsparse_status_invalid_value},
                {"mb", 4, [](args& a) { a.mb = -1; }, rocsparse_status_invalid_size},
                {"nb", 5, [](args& a) { a.nb = -1; }, rocsparse_status_invalid_size},
                {"kb", 6, [](args& a) { a.kb = -1; }, rocsparse_status_invalid_size},
                {"block_dim", 7, [](args& a) { a.block_dim = -1; }, rocsparse_status_invalid_size},
                {"descr_A", 8, [](args& a) { a.descr_A = nullptr; }, rocsparse_status_invalid_pointer},
                {"nnzb_A", 9, [](args& a) { a.nnzb_A = -1; }, rocsparse_status_invalid_size},
                {"bsr_row_ptr_A", 10, [](args& a) { a.bsr_row_ptr_A = nullptr; }, rocsparse_status_invalid_pointer},
                {"bsr_col_ind_A", 11, [](args& a) { a.bsr_col_ind_A = nullptr; }, rocsparse_status_invalid_pointer},
                {"descr_B", 12, [](args& a) { a.descr_B = nullptr; }, rocsparse_status_invalid_pointer},
                {"nnzb_B", 13, [](args& a) { a.nnzb_B = -1; }, rocsparse_status_invalid_size},
                {"bsr_row_ptr_B", 14, [](args& a) { a.bsr_row_ptr_B = nullptr; }, rocsparse_status_invalid_pointer},
                {"bsr_col_ind_B", 15, [](args& a) { a.bsr_col_ind_B = nullptr; }, rocsparse_status_invalid_pointer},
                {"descr_C", 20, [](args& a) { a.descr_C = nullptr; }, rocsparse_status_invalid_pointer},
                {"bsr_row_ptr_C", 21, [](args& a) { a.bsr_row_ptr_C = nullptr; }, rocsparse_status_invalid_pointer},
                {"nnzb_C", 22, [](args& a) { a.nnzb_C = nullptr; }, rocsparse_status_invalid_pointer},
                {"info_C", 23, [](args& a) { a.info_C = nullptr; }, rocsparse_status_invalid_pointer},
                {"temp_buffer", 24, [](args& a) { a.temp_buffer = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }

        // Every argument of rocsparse_Xbsrgemm, in API order, except the following, which are not tested for a null pointer:
        //   beta: null in this scenario: a null beta means D is not added;
        //   descr_D, nnzb_D, bsr_val_D, bsr_row_ptr_D, bsr_col_ind_D: unused: beta is null, so D is not read.
        static std::vector<bad_arg_case<bsrgemm_args<T>>> compute_product_cases()
        {
            using args = bsrgemm_args<T>;
            return {
                // clang-format off
                {"handle", 0, [](args& a) { a.handle = nullptr; }, rocsparse_status_invalid_handle},
                {"dir", 1, [](args& a) { a.dir = static_cast<rocsparse_direction>(-1); }, rocsparse_status_invalid_value},
                {"trans_A", 2, [](args& a) { a.trans_A = static_cast<rocsparse_operation>(-1); }, rocsparse_status_invalid_value},
                {"trans_B", 3, [](args& a) { a.trans_B = static_cast<rocsparse_operation>(-1); }, rocsparse_status_invalid_value},
                {"mb", 4, [](args& a) { a.mb = -1; }, rocsparse_status_invalid_size},
                {"nb", 5, [](args& a) { a.nb = -1; }, rocsparse_status_invalid_size},
                {"kb", 6, [](args& a) { a.kb = -1; }, rocsparse_status_invalid_size},
                {"block_dim", 7, [](args& a) { a.block_dim = -1; }, rocsparse_status_invalid_size},
                {"alpha", 8, [](args& a) { a.alpha = nullptr; }, rocsparse_status_invalid_pointer},
                {"descr_A", 9, [](args& a) { a.descr_A = nullptr; }, rocsparse_status_invalid_pointer},
                {"nnzb_A", 10, [](args& a) { a.nnzb_A = -1; }, rocsparse_status_invalid_size},
                {"bsr_val_A", 11, [](args& a) { a.bsr_val_A = nullptr; }, rocsparse_status_invalid_pointer},
                {"bsr_row_ptr_A", 12, [](args& a) { a.bsr_row_ptr_A = nullptr; }, rocsparse_status_invalid_pointer},
                {"bsr_col_ind_A", 13, [](args& a) { a.bsr_col_ind_A = nullptr; }, rocsparse_status_invalid_pointer},
                {"descr_B", 14, [](args& a) { a.descr_B = nullptr; }, rocsparse_status_invalid_pointer},
                {"nnzb_B", 15, [](args& a) { a.nnzb_B = -1; }, rocsparse_status_invalid_size},
                {"bsr_val_B", 16, [](args& a) { a.bsr_val_B = nullptr; }, rocsparse_status_invalid_pointer},
                {"bsr_row_ptr_B", 17, [](args& a) { a.bsr_row_ptr_B = nullptr; }, rocsparse_status_invalid_pointer},
                {"bsr_col_ind_B", 18, [](args& a) { a.bsr_col_ind_B = nullptr; }, rocsparse_status_invalid_pointer},
                {"descr_C", 25, [](args& a) { a.descr_C = nullptr; }, rocsparse_status_invalid_pointer},
                {"bsr_val_C", 26, [](args& a) { a.bsr_val_C = nullptr; }, rocsparse_status_invalid_pointer},
                {"bsr_row_ptr_C", 27, [](args& a) { a.bsr_row_ptr_C = nullptr; }, rocsparse_status_invalid_pointer},
                {"bsr_col_ind_C", 28, [](args& a) { a.bsr_col_ind_C = nullptr; }, rocsparse_status_invalid_pointer},
                {"info_C", 29, [](args& a) { a.info_C = nullptr; }, rocsparse_status_invalid_pointer},
                {"temp_buffer", 30, [](args& a) { a.temp_buffer = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }

        // Every argument of rocsparse_Xbsrgemm_buffer_size, in API order, except the following, which are not tested for a null pointer:
        //   kb, descr_A, nnzb_A, bsr_row_ptr_A, bsr_col_ind_A, descr_B, nnzb_B, bsr_row_ptr_B, bsr_col_ind_B: unused: alpha is null, so A * B is not read;
        //   alpha: null in this scenario: a null alpha means A * B is not computed;
        //   beta: a null beta selects the scenario without D, which has its own tests.
        static std::vector<bad_arg_case<bsrgemm_buffer_size_args<T>>> buffer_size_addend_cases()
        {
            using args = bsrgemm_buffer_size_args<T>;
            return {
                // clang-format off
                {"handle", 0, [](args& a) { a.handle = nullptr; }, rocsparse_status_invalid_handle},
                {"dir", 1, [](args& a) { a.dir = static_cast<rocsparse_direction>(-1); }, rocsparse_status_invalid_value},
                {"trans_A", 2, [](args& a) { a.trans_A = static_cast<rocsparse_operation>(-1); }, rocsparse_status_invalid_value},
                {"trans_B", 3, [](args& a) { a.trans_B = static_cast<rocsparse_operation>(-1); }, rocsparse_status_invalid_value},
                {"mb", 4, [](args& a) { a.mb = -1; }, rocsparse_status_invalid_size},
                {"nb", 5, [](args& a) { a.nb = -1; }, rocsparse_status_invalid_size},
                {"block_dim", 7, [](args& a) { a.block_dim = -1; }, rocsparse_status_invalid_size},
                {"descr_D", 18, [](args& a) { a.descr_D = nullptr; }, rocsparse_status_invalid_pointer},
                {"nnzb_D", 19, [](args& a) { a.nnzb_D = -1; }, rocsparse_status_invalid_size},
                {"bsr_row_ptr_D", 20, [](args& a) { a.bsr_row_ptr_D = nullptr; }, rocsparse_status_invalid_pointer},
                {"bsr_col_ind_D", 21, [](args& a) { a.bsr_col_ind_D = nullptr; }, rocsparse_status_invalid_pointer},
                {"info_C", 22, [](args& a) { a.info_C = nullptr; }, rocsparse_status_invalid_pointer},
                {"buffer_size", 23, [](args& a) { a.buffer_size = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }

        // Every argument of rocsparse_bsrgemm_nnzb, in API order, except the following, which are not tested for a null pointer:
        //   descr_A, nnzb_A, bsr_row_ptr_A, bsr_col_ind_A, descr_B, nnzb_B, bsr_row_ptr_B, bsr_col_ind_B: unused: alpha is null, so A * B is not read;
        //   temp_buffer: unused: the buffer is only needed to compute A * B, and alpha is null.
        static std::vector<bad_arg_case<bsrgemm_nnzb_args>> nnz_addend_cases()
        {
            using args = bsrgemm_nnzb_args;
            return {
                // clang-format off
                {"handle", 0, [](args& a) { a.handle = nullptr; }, rocsparse_status_invalid_handle},
                {"dir", 1, [](args& a) { a.dir = static_cast<rocsparse_direction>(-1); }, rocsparse_status_invalid_value},
                {"trans_A", 2, [](args& a) { a.trans_A = static_cast<rocsparse_operation>(-1); }, rocsparse_status_invalid_value},
                {"trans_B", 3, [](args& a) { a.trans_B = static_cast<rocsparse_operation>(-1); }, rocsparse_status_invalid_value},
                {"mb", 4, [](args& a) { a.mb = -1; }, rocsparse_status_invalid_size},
                {"nb", 5, [](args& a) { a.nb = -1; }, rocsparse_status_invalid_size},
                {"kb", 6, [](args& a) { a.kb = -1; }, rocsparse_status_invalid_size},
                {"block_dim", 7, [](args& a) { a.block_dim = -1; }, rocsparse_status_invalid_size},
                {"descr_D", 16, [](args& a) { a.descr_D = nullptr; }, rocsparse_status_invalid_pointer},
                {"nnzb_D", 17, [](args& a) { a.nnzb_D = -1; }, rocsparse_status_invalid_size},
                {"bsr_row_ptr_D", 18, [](args& a) { a.bsr_row_ptr_D = nullptr; }, rocsparse_status_invalid_pointer},
                {"bsr_col_ind_D", 19, [](args& a) { a.bsr_col_ind_D = nullptr; }, rocsparse_status_invalid_pointer},
                {"descr_C", 20, [](args& a) { a.descr_C = nullptr; }, rocsparse_status_invalid_pointer},
                {"bsr_row_ptr_C", 21, [](args& a) { a.bsr_row_ptr_C = nullptr; }, rocsparse_status_invalid_pointer},
                {"nnzb_C", 22, [](args& a) { a.nnzb_C = nullptr; }, rocsparse_status_invalid_pointer},
                {"info_C", 23, [](args& a) { a.info_C = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }

        // Every argument of rocsparse_Xbsrgemm, in API order, except the following, which are not tested for a null pointer:
        //   alpha: null in this scenario: a null alpha means A * B is not computed;
        //   descr_A, nnzb_A, bsr_val_A, bsr_row_ptr_A, bsr_col_ind_A, descr_B, nnzb_B, bsr_val_B, bsr_row_ptr_B, bsr_col_ind_B: unused: alpha is null, so A * B is not read;
        //   temp_buffer: unused: the buffer is only needed to compute A * B, and alpha is null.
        static std::vector<bad_arg_case<bsrgemm_args<T>>> compute_addend_cases()
        {
            using args = bsrgemm_args<T>;
            return {
                // clang-format off
                {"handle", 0, [](args& a) { a.handle = nullptr; }, rocsparse_status_invalid_handle},
                {"dir", 1, [](args& a) { a.dir = static_cast<rocsparse_direction>(-1); }, rocsparse_status_invalid_value},
                {"trans_A", 2, [](args& a) { a.trans_A = static_cast<rocsparse_operation>(-1); }, rocsparse_status_invalid_value},
                {"trans_B", 3, [](args& a) { a.trans_B = static_cast<rocsparse_operation>(-1); }, rocsparse_status_invalid_value},
                {"mb", 4, [](args& a) { a.mb = -1; }, rocsparse_status_invalid_size},
                {"nb", 5, [](args& a) { a.nb = -1; }, rocsparse_status_invalid_size},
                {"kb", 6, [](args& a) { a.kb = -1; }, rocsparse_status_invalid_size},
                {"block_dim", 7, [](args& a) { a.block_dim = -1; }, rocsparse_status_invalid_size},
                {"beta", 19, [](args& a) { a.beta = nullptr; }, rocsparse_status_invalid_pointer},
                {"descr_D", 20, [](args& a) { a.descr_D = nullptr; }, rocsparse_status_invalid_pointer},
                {"nnzb_D", 21, [](args& a) { a.nnzb_D = -1; }, rocsparse_status_invalid_size},
                {"bsr_val_D", 22, [](args& a) { a.bsr_val_D = nullptr; }, rocsparse_status_invalid_pointer},
                {"bsr_row_ptr_D", 23, [](args& a) { a.bsr_row_ptr_D = nullptr; }, rocsparse_status_invalid_pointer},
                {"bsr_col_ind_D", 24, [](args& a) { a.bsr_col_ind_D = nullptr; }, rocsparse_status_invalid_pointer},
                {"descr_C", 25, [](args& a) { a.descr_C = nullptr; }, rocsparse_status_invalid_pointer},
                {"bsr_val_C", 26, [](args& a) { a.bsr_val_C = nullptr; }, rocsparse_status_invalid_pointer},
                {"bsr_row_ptr_C", 27, [](args& a) { a.bsr_row_ptr_C = nullptr; }, rocsparse_status_invalid_pointer},
                {"bsr_col_ind_C", 28, [](args& a) { a.bsr_col_ind_C = nullptr; }, rocsparse_status_invalid_pointer},
                {"info_C", 29, [](args& a) { a.info_C = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }

        // Every argument of rocsparse_Xbsrgemm_buffer_size, in API order, except the following, which are not tested for a null pointer:
        //   alpha: a null alpha selects the scenario without A * B, which has its own tests;
        //   beta: a null beta selects the scenario without D, which has its own tests.
        static std::vector<bad_arg_case<bsrgemm_buffer_size_args<T>>> buffer_size_both_cases()
        {
            using args = bsrgemm_buffer_size_args<T>;
            return {
                // clang-format off
                {"handle", 0, [](args& a) { a.handle = nullptr; }, rocsparse_status_invalid_handle},
                {"dir", 1, [](args& a) { a.dir = static_cast<rocsparse_direction>(-1); }, rocsparse_status_invalid_value},
                {"trans_A", 2, [](args& a) { a.trans_A = static_cast<rocsparse_operation>(-1); }, rocsparse_status_invalid_value},
                {"trans_B", 3, [](args& a) { a.trans_B = static_cast<rocsparse_operation>(-1); }, rocsparse_status_invalid_value},
                {"mb", 4, [](args& a) { a.mb = -1; }, rocsparse_status_invalid_size},
                {"nb", 5, [](args& a) { a.nb = -1; }, rocsparse_status_invalid_size},
                {"kb", 6, [](args& a) { a.kb = -1; }, rocsparse_status_invalid_size},
                {"block_dim", 7, [](args& a) { a.block_dim = -1; }, rocsparse_status_invalid_size},
                {"descr_A", 9, [](args& a) { a.descr_A = nullptr; }, rocsparse_status_invalid_pointer},
                {"nnzb_A", 10, [](args& a) { a.nnzb_A = -1; }, rocsparse_status_invalid_size},
                {"bsr_row_ptr_A", 11, [](args& a) { a.bsr_row_ptr_A = nullptr; }, rocsparse_status_invalid_pointer},
                {"bsr_col_ind_A", 12, [](args& a) { a.bsr_col_ind_A = nullptr; }, rocsparse_status_invalid_pointer},
                {"descr_B", 13, [](args& a) { a.descr_B = nullptr; }, rocsparse_status_invalid_pointer},
                {"nnzb_B", 14, [](args& a) { a.nnzb_B = -1; }, rocsparse_status_invalid_size},
                {"bsr_row_ptr_B", 15, [](args& a) { a.bsr_row_ptr_B = nullptr; }, rocsparse_status_invalid_pointer},
                {"bsr_col_ind_B", 16, [](args& a) { a.bsr_col_ind_B = nullptr; }, rocsparse_status_invalid_pointer},
                {"descr_D", 18, [](args& a) { a.descr_D = nullptr; }, rocsparse_status_invalid_pointer},
                {"nnzb_D", 19, [](args& a) { a.nnzb_D = -1; }, rocsparse_status_invalid_size},
                {"bsr_row_ptr_D", 20, [](args& a) { a.bsr_row_ptr_D = nullptr; }, rocsparse_status_invalid_pointer},
                {"bsr_col_ind_D", 21, [](args& a) { a.bsr_col_ind_D = nullptr; }, rocsparse_status_invalid_pointer},
                {"info_C", 22, [](args& a) { a.info_C = nullptr; }, rocsparse_status_invalid_pointer},
                {"buffer_size", 23, [](args& a) { a.buffer_size = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }

        // Every argument of rocsparse_bsrgemm_nnzb, in API order.
        static std::vector<bad_arg_case<bsrgemm_nnzb_args>> nnz_both_cases()
        {
            using args = bsrgemm_nnzb_args;
            return {
                // clang-format off
                {"handle", 0, [](args& a) { a.handle = nullptr; }, rocsparse_status_invalid_handle},
                {"dir", 1, [](args& a) { a.dir = static_cast<rocsparse_direction>(-1); }, rocsparse_status_invalid_value},
                {"trans_A", 2, [](args& a) { a.trans_A = static_cast<rocsparse_operation>(-1); }, rocsparse_status_invalid_value},
                {"trans_B", 3, [](args& a) { a.trans_B = static_cast<rocsparse_operation>(-1); }, rocsparse_status_invalid_value},
                {"mb", 4, [](args& a) { a.mb = -1; }, rocsparse_status_invalid_size},
                {"nb", 5, [](args& a) { a.nb = -1; }, rocsparse_status_invalid_size},
                {"kb", 6, [](args& a) { a.kb = -1; }, rocsparse_status_invalid_size},
                {"block_dim", 7, [](args& a) { a.block_dim = -1; }, rocsparse_status_invalid_size},
                {"descr_A", 8, [](args& a) { a.descr_A = nullptr; }, rocsparse_status_invalid_pointer},
                {"nnzb_A", 9, [](args& a) { a.nnzb_A = -1; }, rocsparse_status_invalid_size},
                {"bsr_row_ptr_A", 10, [](args& a) { a.bsr_row_ptr_A = nullptr; }, rocsparse_status_invalid_pointer},
                {"bsr_col_ind_A", 11, [](args& a) { a.bsr_col_ind_A = nullptr; }, rocsparse_status_invalid_pointer},
                {"descr_B", 12, [](args& a) { a.descr_B = nullptr; }, rocsparse_status_invalid_pointer},
                {"nnzb_B", 13, [](args& a) { a.nnzb_B = -1; }, rocsparse_status_invalid_size},
                {"bsr_row_ptr_B", 14, [](args& a) { a.bsr_row_ptr_B = nullptr; }, rocsparse_status_invalid_pointer},
                {"bsr_col_ind_B", 15, [](args& a) { a.bsr_col_ind_B = nullptr; }, rocsparse_status_invalid_pointer},
                {"descr_D", 16, [](args& a) { a.descr_D = nullptr; }, rocsparse_status_invalid_pointer},
                {"nnzb_D", 17, [](args& a) { a.nnzb_D = -1; }, rocsparse_status_invalid_size},
                {"bsr_row_ptr_D", 18, [](args& a) { a.bsr_row_ptr_D = nullptr; }, rocsparse_status_invalid_pointer},
                {"bsr_col_ind_D", 19, [](args& a) { a.bsr_col_ind_D = nullptr; }, rocsparse_status_invalid_pointer},
                {"descr_C", 20, [](args& a) { a.descr_C = nullptr; }, rocsparse_status_invalid_pointer},
                {"bsr_row_ptr_C", 21, [](args& a) { a.bsr_row_ptr_C = nullptr; }, rocsparse_status_invalid_pointer},
                {"nnzb_C", 22, [](args& a) { a.nnzb_C = nullptr; }, rocsparse_status_invalid_pointer},
                {"info_C", 23, [](args& a) { a.info_C = nullptr; }, rocsparse_status_invalid_pointer},
                {"temp_buffer", 24, [](args& a) { a.temp_buffer = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }

        // Every argument of rocsparse_Xbsrgemm, in API order.
        static std::vector<bad_arg_case<bsrgemm_args<T>>> compute_both_cases()
        {
            using args = bsrgemm_args<T>;
            return {
                // clang-format off
                {"handle", 0, [](args& a) { a.handle = nullptr; }, rocsparse_status_invalid_handle},
                {"dir", 1, [](args& a) { a.dir = static_cast<rocsparse_direction>(-1); }, rocsparse_status_invalid_value},
                {"trans_A", 2, [](args& a) { a.trans_A = static_cast<rocsparse_operation>(-1); }, rocsparse_status_invalid_value},
                {"trans_B", 3, [](args& a) { a.trans_B = static_cast<rocsparse_operation>(-1); }, rocsparse_status_invalid_value},
                {"mb", 4, [](args& a) { a.mb = -1; }, rocsparse_status_invalid_size},
                {"nb", 5, [](args& a) { a.nb = -1; }, rocsparse_status_invalid_size},
                {"kb", 6, [](args& a) { a.kb = -1; }, rocsparse_status_invalid_size},
                {"block_dim", 7, [](args& a) { a.block_dim = -1; }, rocsparse_status_invalid_size},
                {"alpha", 8, [](args& a) { a.alpha = nullptr; }, rocsparse_status_invalid_pointer},
                {"descr_A", 9, [](args& a) { a.descr_A = nullptr; }, rocsparse_status_invalid_pointer},
                {"nnzb_A", 10, [](args& a) { a.nnzb_A = -1; }, rocsparse_status_invalid_size},
                {"bsr_val_A", 11, [](args& a) { a.bsr_val_A = nullptr; }, rocsparse_status_invalid_pointer},
                {"bsr_row_ptr_A", 12, [](args& a) { a.bsr_row_ptr_A = nullptr; }, rocsparse_status_invalid_pointer},
                {"bsr_col_ind_A", 13, [](args& a) { a.bsr_col_ind_A = nullptr; }, rocsparse_status_invalid_pointer},
                {"descr_B", 14, [](args& a) { a.descr_B = nullptr; }, rocsparse_status_invalid_pointer},
                {"nnzb_B", 15, [](args& a) { a.nnzb_B = -1; }, rocsparse_status_invalid_size},
                {"bsr_val_B", 16, [](args& a) { a.bsr_val_B = nullptr; }, rocsparse_status_invalid_pointer},
                {"bsr_row_ptr_B", 17, [](args& a) { a.bsr_row_ptr_B = nullptr; }, rocsparse_status_invalid_pointer},
                {"bsr_col_ind_B", 18, [](args& a) { a.bsr_col_ind_B = nullptr; }, rocsparse_status_invalid_pointer},
                {"beta", 19, [](args& a) { a.beta = nullptr; }, rocsparse_status_invalid_pointer},
                {"descr_D", 20, [](args& a) { a.descr_D = nullptr; }, rocsparse_status_invalid_pointer},
                {"nnzb_D", 21, [](args& a) { a.nnzb_D = -1; }, rocsparse_status_invalid_size},
                {"bsr_val_D", 22, [](args& a) { a.bsr_val_D = nullptr; }, rocsparse_status_invalid_pointer},
                {"bsr_row_ptr_D", 23, [](args& a) { a.bsr_row_ptr_D = nullptr; }, rocsparse_status_invalid_pointer},
                {"bsr_col_ind_D", 24, [](args& a) { a.bsr_col_ind_D = nullptr; }, rocsparse_status_invalid_pointer},
                {"descr_C", 25, [](args& a) { a.descr_C = nullptr; }, rocsparse_status_invalid_pointer},
                {"bsr_val_C", 26, [](args& a) { a.bsr_val_C = nullptr; }, rocsparse_status_invalid_pointer},
                {"bsr_row_ptr_C", 27, [](args& a) { a.bsr_row_ptr_C = nullptr; }, rocsparse_status_invalid_pointer},
                {"bsr_col_ind_C", 28, [](args& a) { a.bsr_col_ind_C = nullptr; }, rocsparse_status_invalid_pointer},
                {"info_C", 29, [](args& a) { a.info_C = nullptr; }, rocsparse_status_invalid_pointer},
                {"temp_buffer", 30, [](args& a) { a.temp_buffer = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }
    };

    TYPED_TEST_SUITE_P(BsrgemmBadArg);

    // ----- invalid arguments --------------------------------------------------
    TYPED_TEST_P(BsrgemmBadArg, buffer_size_neither_invalid_argument)
    {
        for(const auto& c : TestFixture::buffer_size_neither_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            bsrgemm_buffer_size_args<TypeParam> args = this->valid_buffer_size_neither;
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

    TYPED_TEST_P(BsrgemmBadArg, nnz_neither_invalid_argument)
    {
        // The library keeps the kind of product in the info: it comes from the buffer size phase.
        ASSERT_NO_FATAL_FAILURE(
            this->prime(this->valid_buffer_size_neither, rocsparse_status_invalid_pointer));
        for(const auto& c : TestFixture::nnz_neither_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            bsrgemm_nnzb_args args = this->valid_nnz_neither;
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

    TYPED_TEST_P(BsrgemmBadArg, compute_neither_invalid_argument)
    {
        // The library keeps the kind of product in the info: it comes from the buffer size phase.
        ASSERT_NO_FATAL_FAILURE(
            this->prime(this->valid_buffer_size_neither, rocsparse_status_invalid_pointer));
        for(const auto& c : TestFixture::compute_neither_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            bsrgemm_args<TypeParam> args = this->valid_compute_neither;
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

    TYPED_TEST_P(BsrgemmBadArg, buffer_size_product_invalid_argument)
    {
        for(const auto& c : TestFixture::buffer_size_product_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            bsrgemm_buffer_size_args<TypeParam> args = this->valid_buffer_size_product;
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

    TYPED_TEST_P(BsrgemmBadArg, nnz_product_invalid_argument)
    {
        // The library keeps the kind of product in the info: it comes from the buffer size phase.
        ASSERT_NO_FATAL_FAILURE(
            this->prime(this->valid_buffer_size_product, rocsparse_status_success));
        for(const auto& c : TestFixture::nnz_product_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            bsrgemm_nnzb_args args = this->valid_nnz_product;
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

    TYPED_TEST_P(BsrgemmBadArg, compute_product_invalid_argument)
    {
        // The library keeps the kind of product in the info: it comes from the buffer size phase.
        ASSERT_NO_FATAL_FAILURE(
            this->prime(this->valid_buffer_size_product, rocsparse_status_success));
        for(const auto& c : TestFixture::compute_product_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            bsrgemm_args<TypeParam> args = this->valid_compute_product;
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

    TYPED_TEST_P(BsrgemmBadArg, buffer_size_addend_invalid_argument)
    {
        for(const auto& c : TestFixture::buffer_size_addend_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            bsrgemm_buffer_size_args<TypeParam> args = this->valid_buffer_size_addend;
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

    TYPED_TEST_P(BsrgemmBadArg, nnz_addend_invalid_argument)
    {
        // The library keeps the kind of product in the info: it comes from the buffer size phase.
        ASSERT_NO_FATAL_FAILURE(
            this->prime(this->valid_buffer_size_addend, rocsparse_status_success));
        for(const auto& c : TestFixture::nnz_addend_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            bsrgemm_nnzb_args args = this->valid_nnz_addend;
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

    TYPED_TEST_P(BsrgemmBadArg, compute_addend_invalid_argument)
    {
        // The library keeps the kind of product in the info: it comes from the buffer size phase.
        ASSERT_NO_FATAL_FAILURE(
            this->prime(this->valid_buffer_size_addend, rocsparse_status_success));
        for(const auto& c : TestFixture::compute_addend_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            bsrgemm_args<TypeParam> args = this->valid_compute_addend;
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

    TYPED_TEST_P(BsrgemmBadArg, buffer_size_both_invalid_argument)
    {
        for(const auto& c : TestFixture::buffer_size_both_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            bsrgemm_buffer_size_args<TypeParam> args = this->valid_buffer_size_both;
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

    TYPED_TEST_P(BsrgemmBadArg, nnz_both_invalid_argument)
    {
        // The library keeps the kind of product in the info: it comes from the buffer size phase.
        ASSERT_NO_FATAL_FAILURE(
            this->prime(this->valid_buffer_size_both, rocsparse_status_success));
        for(const auto& c : TestFixture::nnz_both_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            bsrgemm_nnzb_args args = this->valid_nnz_both;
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

    TYPED_TEST_P(BsrgemmBadArg, compute_both_invalid_argument)
    {
        // The library keeps the kind of product in the info: it comes from the buffer size phase.
        ASSERT_NO_FATAL_FAILURE(
            this->prime(this->valid_buffer_size_both, rocsparse_status_success));
        for(const auto& c : TestFixture::compute_both_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            bsrgemm_args<TypeParam> args = this->valid_compute_both;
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

    // Only the non-transposed matrices A and B are supported.
    TYPED_TEST_P(BsrgemmBadArg, reject_transposed_operands)
    {
        ASSERT_NO_FATAL_FAILURE(
            this->prime(this->valid_buffer_size_both, rocsparse_status_success));
        for(const rocsparse_operation op :
            {rocsparse_operation_transpose, rocsparse_operation_conjugate_transpose})
        {
            SCOPED_TRACE(::testing::Message() << "operation " << static_cast<int>(op));
            auto a_a    = this->valid_buffer_size_both;
            a_a.trans_A = op;
            ASSERT_EQ(a_a.call(), rocsparse_status_not_implemented);
            auto a_b    = this->valid_buffer_size_both;
            a_b.trans_B = op;
            ASSERT_EQ(a_b.call(), rocsparse_status_not_implemented);
        }
        for(const rocsparse_operation op :
            {rocsparse_operation_transpose, rocsparse_operation_conjugate_transpose})
        {
            SCOPED_TRACE(::testing::Message() << "operation " << static_cast<int>(op));
            auto a_a    = this->valid_nnz_both;
            a_a.trans_A = op;
            ASSERT_EQ(a_a.call(), rocsparse_status_not_implemented);
            auto a_b    = this->valid_nnz_both;
            a_b.trans_B = op;
            ASSERT_EQ(a_b.call(), rocsparse_status_not_implemented);
        }
        for(const rocsparse_operation op :
            {rocsparse_operation_transpose, rocsparse_operation_conjugate_transpose})
        {
            SCOPED_TRACE(::testing::Message() << "operation " << static_cast<int>(op));
            auto a_a    = this->valid_compute_both;
            a_a.trans_A = op;
            ASSERT_EQ(a_a.call(), rocsparse_status_not_implemented);
            auto a_b    = this->valid_compute_both;
            a_b.trans_B = op;
            ASSERT_EQ(a_b.call(), rocsparse_status_not_implemented);
        }
    }

    REGISTER_TYPED_TEST_SUITE_P(BsrgemmBadArg,
                                buffer_size_neither_invalid_argument,
                                nnz_neither_invalid_argument,
                                compute_neither_invalid_argument,
                                buffer_size_product_invalid_argument,
                                nnz_product_invalid_argument,
                                compute_product_invalid_argument,
                                buffer_size_addend_invalid_argument,
                                nnz_addend_invalid_argument,
                                compute_addend_invalid_argument,
                                buffer_size_both_invalid_argument,
                                nnz_both_invalid_argument,
                                compute_both_invalid_argument,
                                reject_transposed_operands);

    // The pre_checkin prefix is kept from when these tests lived in rocsparse-test,
    // so existing --gtest_filter=*pre_checkin* patterns still select them.
    INSTANTIATE_TYPED_TEST_SUITE_P(pre_checkin,
                                   BsrgemmBadArg,
                                   bad_arg_ut::all_precisions,
                                   bad_arg_ut::precision_name);
}
