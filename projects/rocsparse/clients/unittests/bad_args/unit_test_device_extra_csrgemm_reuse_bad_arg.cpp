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
// Bad-argument unit tests of the product of two CSR matrices, with a symbolic and a numeric phase:
//
//   rocsparse_Xcsrgemm_buffer_size, rocsparse_csrgemm_nnz, rocsparse_csrgemm_symbolic, rocsparse_Xcsrgemm_numeric
//
// for the precisions of the YAML suite. They replace the bad-argument part of
// clients/testings/testing_csrgemm_reuse.cpp, which was driven by the YAML integration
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
    rocsparse_status csrgemm_buffer_size_api(rocsparse_handle     handle,
                                             rocsparse_operation  trans_A,
                                             rocsparse_operation  trans_B,
                                             rocsparse_int        m,
                                             rocsparse_int        n,
                                             rocsparse_int        k,
                                             const T*             alpha,
                                             rocsparse_mat_descr  descr_A,
                                             rocsparse_int        nnz_A,
                                             const rocsparse_int* csr_row_ptr_A,
                                             const rocsparse_int* csr_col_ind_A,
                                             rocsparse_mat_descr  descr_B,
                                             rocsparse_int        nnz_B,
                                             const rocsparse_int* csr_row_ptr_B,
                                             const rocsparse_int* csr_col_ind_B,
                                             const T*             beta,
                                             rocsparse_mat_descr  descr_D,
                                             rocsparse_int        nnz_D,
                                             const rocsparse_int* csr_row_ptr_D,
                                             const rocsparse_int* csr_col_ind_D,
                                             rocsparse_mat_info   info_C,
                                             size_t*              buffer_size);

    template <typename T>
    rocsparse_status csrgemm_numeric_api(rocsparse_handle     handle,
                                         rocsparse_operation  trans_A,
                                         rocsparse_operation  trans_B,
                                         rocsparse_int        m,
                                         rocsparse_int        n,
                                         rocsparse_int        k,
                                         const T*             alpha,
                                         rocsparse_mat_descr  descr_A,
                                         rocsparse_int        nnz_A,
                                         const T*             csr_val_A,
                                         const rocsparse_int* csr_row_ptr_A,
                                         const rocsparse_int* csr_col_ind_A,
                                         rocsparse_mat_descr  descr_B,
                                         rocsparse_int        nnz_B,
                                         const T*             csr_val_B,
                                         const rocsparse_int* csr_row_ptr_B,
                                         const rocsparse_int* csr_col_ind_B,
                                         const T*             beta,
                                         rocsparse_mat_descr  descr_D,
                                         rocsparse_int        nnz_D,
                                         const T*             csr_val_D,
                                         const rocsparse_int* csr_row_ptr_D,
                                         const rocsparse_int* csr_col_ind_D,
                                         rocsparse_mat_descr  descr_C,
                                         rocsparse_int        nnz_C,
                                         T*                   csr_val_C,
                                         const rocsparse_int* csr_row_ptr_C,
                                         const rocsparse_int* csr_col_ind_C,
                                         rocsparse_mat_info   info_C,
                                         void*                temp_buffer);

#define UT_CSRGEMM_REUSE_API(T, PFX)                                                       \
    template <>                                                                            \
    inline rocsparse_status csrgemm_buffer_size_api<T>(rocsparse_handle     handle,        \
                                                       rocsparse_operation  trans_A,       \
                                                       rocsparse_operation  trans_B,       \
                                                       rocsparse_int        m,             \
                                                       rocsparse_int        n,             \
                                                       rocsparse_int        k,             \
                                                       const T*             alpha,         \
                                                       rocsparse_mat_descr  descr_A,       \
                                                       rocsparse_int        nnz_A,         \
                                                       const rocsparse_int* csr_row_ptr_A, \
                                                       const rocsparse_int* csr_col_ind_A, \
                                                       rocsparse_mat_descr  descr_B,       \
                                                       rocsparse_int        nnz_B,         \
                                                       const rocsparse_int* csr_row_ptr_B, \
                                                       const rocsparse_int* csr_col_ind_B, \
                                                       const T*             beta,          \
                                                       rocsparse_mat_descr  descr_D,       \
                                                       rocsparse_int        nnz_D,         \
                                                       const rocsparse_int* csr_row_ptr_D, \
                                                       const rocsparse_int* csr_col_ind_D, \
                                                       rocsparse_mat_info   info_C,        \
                                                       size_t*              buffer_size)   \
    {                                                                                      \
        return rocsparse_##PFX##csrgemm_buffer_size(handle,                                \
                                                    trans_A,                               \
                                                    trans_B,                               \
                                                    m,                                     \
                                                    n,                                     \
                                                    k,                                     \
                                                    alpha,                                 \
                                                    descr_A,                               \
                                                    nnz_A,                                 \
                                                    csr_row_ptr_A,                         \
                                                    csr_col_ind_A,                         \
                                                    descr_B,                               \
                                                    nnz_B,                                 \
                                                    csr_row_ptr_B,                         \
                                                    csr_col_ind_B,                         \
                                                    beta,                                  \
                                                    descr_D,                               \
                                                    nnz_D,                                 \
                                                    csr_row_ptr_D,                         \
                                                    csr_col_ind_D,                         \
                                                    info_C,                                \
                                                    buffer_size);                          \
    }                                                                                      \
    template <>                                                                            \
    inline rocsparse_status csrgemm_numeric_api<T>(rocsparse_handle     handle,            \
                                                   rocsparse_operation  trans_A,           \
                                                   rocsparse_operation  trans_B,           \
                                                   rocsparse_int        m,                 \
                                                   rocsparse_int        n,                 \
                                                   rocsparse_int        k,                 \
                                                   const T*             alpha,             \
                                                   rocsparse_mat_descr  descr_A,           \
                                                   rocsparse_int        nnz_A,             \
                                                   const T*             csr_val_A,         \
                                                   const rocsparse_int* csr_row_ptr_A,     \
                                                   const rocsparse_int* csr_col_ind_A,     \
                                                   rocsparse_mat_descr  descr_B,           \
                                                   rocsparse_int        nnz_B,             \
                                                   const T*             csr_val_B,         \
                                                   const rocsparse_int* csr_row_ptr_B,     \
                                                   const rocsparse_int* csr_col_ind_B,     \
                                                   const T*             beta,              \
                                                   rocsparse_mat_descr  descr_D,           \
                                                   rocsparse_int        nnz_D,             \
                                                   const T*             csr_val_D,         \
                                                   const rocsparse_int* csr_row_ptr_D,     \
                                                   const rocsparse_int* csr_col_ind_D,     \
                                                   rocsparse_mat_descr  descr_C,           \
                                                   rocsparse_int        nnz_C,             \
                                                   T*                   csr_val_C,         \
                                                   const rocsparse_int* csr_row_ptr_C,     \
                                                   const rocsparse_int* csr_col_ind_C,     \
                                                   rocsparse_mat_info   info_C,            \
                                                   void*                temp_buffer)       \
    {                                                                                      \
        return rocsparse_##PFX##csrgemm_numeric(handle,                                    \
                                                trans_A,                                   \
                                                trans_B,                                   \
                                                m,                                         \
                                                n,                                         \
                                                k,                                         \
                                                alpha,                                     \
                                                descr_A,                                   \
                                                nnz_A,                                     \
                                                csr_val_A,                                 \
                                                csr_row_ptr_A,                             \
                                                csr_col_ind_A,                             \
                                                descr_B,                                   \
                                                nnz_B,                                     \
                                                csr_val_B,                                 \
                                                csr_row_ptr_B,                             \
                                                csr_col_ind_B,                             \
                                                beta,                                      \
                                                descr_D,                                   \
                                                nnz_D,                                     \
                                                csr_val_D,                                 \
                                                csr_row_ptr_D,                             \
                                                csr_col_ind_D,                             \
                                                descr_C,                                   \
                                                nnz_C,                                     \
                                                csr_val_C,                                 \
                                                csr_row_ptr_C,                             \
                                                csr_col_ind_C,                             \
                                                info_C,                                    \
                                                temp_buffer);                              \
    }
    UT_CSRGEMM_REUSE_API(float, s)
    UT_CSRGEMM_REUSE_API(double, d)
    UT_CSRGEMM_REUSE_API(rocsparse_float_complex, c)
    UT_CSRGEMM_REUSE_API(rocsparse_double_complex, z)
#undef UT_CSRGEMM_REUSE_API

    // The arguments of rocsparse_Xcsrgemm_buffer_size, in API order.
    template <typename T>
    struct csrgemm_buffer_size_args
    {
        rocsparse_handle     handle;
        rocsparse_operation  trans_A;
        rocsparse_operation  trans_B;
        rocsparse_int        m;
        rocsparse_int        n;
        rocsparse_int        k;
        const T*             alpha;
        rocsparse_mat_descr  descr_A;
        rocsparse_int        nnz_A;
        const rocsparse_int* csr_row_ptr_A;
        const rocsparse_int* csr_col_ind_A;
        rocsparse_mat_descr  descr_B;
        rocsparse_int        nnz_B;
        const rocsparse_int* csr_row_ptr_B;
        const rocsparse_int* csr_col_ind_B;
        const T*             beta;
        rocsparse_mat_descr  descr_D;
        rocsparse_int        nnz_D;
        const rocsparse_int* csr_row_ptr_D;
        const rocsparse_int* csr_col_ind_D;
        rocsparse_mat_info   info_C;
        size_t*              buffer_size;

        rocsparse_status call() const
        {
            return csrgemm_buffer_size_api<T>(handle,
                                              trans_A,
                                              trans_B,
                                              m,
                                              n,
                                              k,
                                              alpha,
                                              descr_A,
                                              nnz_A,
                                              csr_row_ptr_A,
                                              csr_col_ind_A,
                                              descr_B,
                                              nnz_B,
                                              csr_row_ptr_B,
                                              csr_col_ind_B,
                                              beta,
                                              descr_D,
                                              nnz_D,
                                              csr_row_ptr_D,
                                              csr_col_ind_D,
                                              info_C,
                                              buffer_size);
        }
    };

    // The arguments of rocsparse_csrgemm_nnz, in API order.
    struct csrgemm_nnz_args
    {
        rocsparse_handle     handle;
        rocsparse_operation  trans_A;
        rocsparse_operation  trans_B;
        rocsparse_int        m;
        rocsparse_int        n;
        rocsparse_int        k;
        rocsparse_mat_descr  descr_A;
        rocsparse_int        nnz_A;
        const rocsparse_int* csr_row_ptr_A;
        const rocsparse_int* csr_col_ind_A;
        rocsparse_mat_descr  descr_B;
        rocsparse_int        nnz_B;
        const rocsparse_int* csr_row_ptr_B;
        const rocsparse_int* csr_col_ind_B;
        rocsparse_mat_descr  descr_D;
        rocsparse_int        nnz_D;
        const rocsparse_int* csr_row_ptr_D;
        const rocsparse_int* csr_col_ind_D;
        rocsparse_mat_descr  descr_C;
        rocsparse_int*       csr_row_ptr_C;
        rocsparse_int*       nnz_C;
        rocsparse_mat_info   info_C;
        void*                temp_buffer;

        rocsparse_status call() const
        {
            return rocsparse_csrgemm_nnz(handle,
                                         trans_A,
                                         trans_B,
                                         m,
                                         n,
                                         k,
                                         descr_A,
                                         nnz_A,
                                         csr_row_ptr_A,
                                         csr_col_ind_A,
                                         descr_B,
                                         nnz_B,
                                         csr_row_ptr_B,
                                         csr_col_ind_B,
                                         descr_D,
                                         nnz_D,
                                         csr_row_ptr_D,
                                         csr_col_ind_D,
                                         descr_C,
                                         csr_row_ptr_C,
                                         nnz_C,
                                         info_C,
                                         temp_buffer);
        }
    };

    // The arguments of rocsparse_csrgemm_symbolic, in API order.
    struct csrgemm_symbolic_args
    {
        rocsparse_handle     handle;
        rocsparse_operation  trans_A;
        rocsparse_operation  trans_B;
        rocsparse_int        m;
        rocsparse_int        n;
        rocsparse_int        k;
        rocsparse_mat_descr  descr_A;
        rocsparse_int        nnz_A;
        const rocsparse_int* csr_row_ptr_A;
        const rocsparse_int* csr_col_ind_A;
        rocsparse_mat_descr  descr_B;
        rocsparse_int        nnz_B;
        const rocsparse_int* csr_row_ptr_B;
        const rocsparse_int* csr_col_ind_B;
        rocsparse_mat_descr  descr_D;
        rocsparse_int        nnz_D;
        const rocsparse_int* csr_row_ptr_D;
        const rocsparse_int* csr_col_ind_D;
        rocsparse_mat_descr  descr_C;
        rocsparse_int        nnz_C;
        const rocsparse_int* csr_row_ptr_C;
        rocsparse_int*       csr_col_ind_C;
        rocsparse_mat_info   info_C;
        void*                temp_buffer;

        rocsparse_status call() const
        {
            return rocsparse_csrgemm_symbolic(handle,
                                              trans_A,
                                              trans_B,
                                              m,
                                              n,
                                              k,
                                              descr_A,
                                              nnz_A,
                                              csr_row_ptr_A,
                                              csr_col_ind_A,
                                              descr_B,
                                              nnz_B,
                                              csr_row_ptr_B,
                                              csr_col_ind_B,
                                              descr_D,
                                              nnz_D,
                                              csr_row_ptr_D,
                                              csr_col_ind_D,
                                              descr_C,
                                              nnz_C,
                                              csr_row_ptr_C,
                                              csr_col_ind_C,
                                              info_C,
                                              temp_buffer);
        }
    };

    // The arguments of rocsparse_Xcsrgemm_numeric, in API order.
    template <typename T>
    struct csrgemm_numeric_args
    {
        rocsparse_handle     handle;
        rocsparse_operation  trans_A;
        rocsparse_operation  trans_B;
        rocsparse_int        m;
        rocsparse_int        n;
        rocsparse_int        k;
        const T*             alpha;
        rocsparse_mat_descr  descr_A;
        rocsparse_int        nnz_A;
        const T*             csr_val_A;
        const rocsparse_int* csr_row_ptr_A;
        const rocsparse_int* csr_col_ind_A;
        rocsparse_mat_descr  descr_B;
        rocsparse_int        nnz_B;
        const T*             csr_val_B;
        const rocsparse_int* csr_row_ptr_B;
        const rocsparse_int* csr_col_ind_B;
        const T*             beta;
        rocsparse_mat_descr  descr_D;
        rocsparse_int        nnz_D;
        const T*             csr_val_D;
        const rocsparse_int* csr_row_ptr_D;
        const rocsparse_int* csr_col_ind_D;
        rocsparse_mat_descr  descr_C;
        rocsparse_int        nnz_C;
        T*                   csr_val_C;
        const rocsparse_int* csr_row_ptr_C;
        const rocsparse_int* csr_col_ind_C;
        rocsparse_mat_info   info_C;
        void*                temp_buffer;

        rocsparse_status call() const
        {
            return csrgemm_numeric_api<T>(handle,
                                          trans_A,
                                          trans_B,
                                          m,
                                          n,
                                          k,
                                          alpha,
                                          descr_A,
                                          nnz_A,
                                          csr_val_A,
                                          csr_row_ptr_A,
                                          csr_col_ind_A,
                                          descr_B,
                                          nnz_B,
                                          csr_val_B,
                                          csr_row_ptr_B,
                                          csr_col_ind_B,
                                          beta,
                                          descr_D,
                                          nnz_D,
                                          csr_val_D,
                                          csr_row_ptr_D,
                                          csr_col_ind_D,
                                          descr_C,
                                          nnz_C,
                                          csr_val_C,
                                          csr_row_ptr_C,
                                          csr_col_ind_C,
                                          info_C,
                                          temp_buffer);
        }
    };

    template <typename T>
    class CsrgemmReuseBadArg : public ::testing::Test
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

        // Arguments that pass validation, one set per phase.
        csrgemm_buffer_size_args<T> valid_buffer_size_neither{};
        csrgemm_nnz_args            valid_nnz_neither{};
        csrgemm_symbolic_args       valid_symbolic_neither{};
        csrgemm_numeric_args<T>     valid_numeric_neither{};
        csrgemm_buffer_size_args<T> valid_buffer_size_product{};
        csrgemm_nnz_args            valid_nnz_product{};
        csrgemm_symbolic_args       valid_symbolic_product{};
        csrgemm_numeric_args<T>     valid_numeric_product{};
        csrgemm_buffer_size_args<T> valid_buffer_size_addend{};
        csrgemm_nnz_args            valid_nnz_addend{};
        csrgemm_symbolic_args       valid_symbolic_addend{};
        csrgemm_numeric_args<T>     valid_numeric_addend{};
        csrgemm_buffer_size_args<T> valid_buffer_size_both{};
        csrgemm_nnz_args            valid_nnz_both{};
        csrgemm_symbolic_args       valid_symbolic_both{};
        csrgemm_numeric_args<T>     valid_numeric_both{};

        void SetUp() override
        {
            valid_buffer_size_neither.handle        = local_handle;
            valid_buffer_size_neither.trans_A       = rocsparse_operation_none;
            valid_buffer_size_neither.trans_B       = rocsparse_operation_none;
            valid_buffer_size_neither.m             = safe_size;
            valid_buffer_size_neither.n             = safe_size;
            valid_buffer_size_neither.k             = safe_size;
            valid_buffer_size_neither.alpha         = nullptr;
            valid_buffer_size_neither.descr_A       = nullptr;
            valid_buffer_size_neither.nnz_A         = 0;
            valid_buffer_size_neither.csr_row_ptr_A = nullptr;
            valid_buffer_size_neither.csr_col_ind_A = nullptr;
            valid_buffer_size_neither.descr_B       = nullptr;
            valid_buffer_size_neither.nnz_B         = 0;
            valid_buffer_size_neither.csr_row_ptr_B = nullptr;
            valid_buffer_size_neither.csr_col_ind_B = nullptr;
            valid_buffer_size_neither.beta          = nullptr;
            valid_buffer_size_neither.descr_D       = nullptr;
            valid_buffer_size_neither.nnz_D         = 0;
            valid_buffer_size_neither.csr_row_ptr_D = nullptr;
            valid_buffer_size_neither.csr_col_ind_D = nullptr;
            valid_buffer_size_neither.info_C        = local_info;
            valid_buffer_size_neither.buffer_size   = fake_pointer<size_t*>();

            valid_nnz_neither.handle        = local_handle;
            valid_nnz_neither.trans_A       = rocsparse_operation_none;
            valid_nnz_neither.trans_B       = rocsparse_operation_none;
            valid_nnz_neither.m             = safe_size;
            valid_nnz_neither.n             = safe_size;
            valid_nnz_neither.k             = safe_size;
            valid_nnz_neither.descr_A       = nullptr;
            valid_nnz_neither.nnz_A         = 0;
            valid_nnz_neither.csr_row_ptr_A = nullptr;
            valid_nnz_neither.csr_col_ind_A = nullptr;
            valid_nnz_neither.descr_B       = nullptr;
            valid_nnz_neither.nnz_B         = 0;
            valid_nnz_neither.csr_row_ptr_B = nullptr;
            valid_nnz_neither.csr_col_ind_B = nullptr;
            valid_nnz_neither.descr_D       = nullptr;
            valid_nnz_neither.nnz_D         = 0;
            valid_nnz_neither.csr_row_ptr_D = nullptr;
            valid_nnz_neither.csr_col_ind_D = nullptr;
            valid_nnz_neither.descr_C       = local_descr;
            valid_nnz_neither.csr_row_ptr_C = fake_pointer<rocsparse_int*>();
            valid_nnz_neither.nnz_C         = fake_pointer<rocsparse_int*>();
            valid_nnz_neither.info_C        = local_info;
            valid_nnz_neither.temp_buffer   = fake_pointer();

            valid_symbolic_neither.handle        = local_handle;
            valid_symbolic_neither.trans_A       = rocsparse_operation_none;
            valid_symbolic_neither.trans_B       = rocsparse_operation_none;
            valid_symbolic_neither.m             = safe_size;
            valid_symbolic_neither.n             = safe_size;
            valid_symbolic_neither.k             = safe_size;
            valid_symbolic_neither.descr_A       = nullptr;
            valid_symbolic_neither.nnz_A         = 0;
            valid_symbolic_neither.csr_row_ptr_A = nullptr;
            valid_symbolic_neither.csr_col_ind_A = nullptr;
            valid_symbolic_neither.descr_B       = nullptr;
            valid_symbolic_neither.nnz_B         = 0;
            valid_symbolic_neither.csr_row_ptr_B = nullptr;
            valid_symbolic_neither.csr_col_ind_B = nullptr;
            valid_symbolic_neither.descr_D       = nullptr;
            valid_symbolic_neither.nnz_D         = 0;
            valid_symbolic_neither.csr_row_ptr_D = nullptr;
            valid_symbolic_neither.csr_col_ind_D = nullptr;
            valid_symbolic_neither.descr_C       = local_descr;
            valid_symbolic_neither.nnz_C         = safe_size;
            valid_symbolic_neither.csr_row_ptr_C = fake_pointer<const rocsparse_int*>();
            valid_symbolic_neither.csr_col_ind_C = fake_pointer<rocsparse_int*>();
            valid_symbolic_neither.info_C        = local_info;
            valid_symbolic_neither.temp_buffer   = fake_pointer();

            valid_numeric_neither.handle        = local_handle;
            valid_numeric_neither.trans_A       = rocsparse_operation_none;
            valid_numeric_neither.trans_B       = rocsparse_operation_none;
            valid_numeric_neither.m             = safe_size;
            valid_numeric_neither.n             = safe_size;
            valid_numeric_neither.k             = safe_size;
            valid_numeric_neither.alpha         = nullptr;
            valid_numeric_neither.descr_A       = nullptr;
            valid_numeric_neither.nnz_A         = 0;
            valid_numeric_neither.csr_val_A     = nullptr;
            valid_numeric_neither.csr_row_ptr_A = nullptr;
            valid_numeric_neither.csr_col_ind_A = nullptr;
            valid_numeric_neither.descr_B       = nullptr;
            valid_numeric_neither.nnz_B         = 0;
            valid_numeric_neither.csr_val_B     = nullptr;
            valid_numeric_neither.csr_row_ptr_B = nullptr;
            valid_numeric_neither.csr_col_ind_B = nullptr;
            valid_numeric_neither.beta          = nullptr;
            valid_numeric_neither.descr_D       = nullptr;
            valid_numeric_neither.nnz_D         = 0;
            valid_numeric_neither.csr_val_D     = nullptr;
            valid_numeric_neither.csr_row_ptr_D = nullptr;
            valid_numeric_neither.csr_col_ind_D = nullptr;
            valid_numeric_neither.descr_C       = local_descr;
            valid_numeric_neither.nnz_C         = safe_size;
            valid_numeric_neither.csr_val_C     = fake_pointer<T*>();
            valid_numeric_neither.csr_row_ptr_C = fake_pointer<const rocsparse_int*>();
            valid_numeric_neither.csr_col_ind_C = fake_pointer<const rocsparse_int*>();
            valid_numeric_neither.info_C        = local_info;
            valid_numeric_neither.temp_buffer   = fake_pointer();

            valid_buffer_size_product.handle        = local_handle;
            valid_buffer_size_product.trans_A       = rocsparse_operation_none;
            valid_buffer_size_product.trans_B       = rocsparse_operation_none;
            valid_buffer_size_product.m             = safe_size;
            valid_buffer_size_product.n             = safe_size;
            valid_buffer_size_product.k             = safe_size;
            valid_buffer_size_product.alpha         = &h_alpha;
            valid_buffer_size_product.descr_A       = local_descr;
            valid_buffer_size_product.nnz_A         = safe_size;
            valid_buffer_size_product.csr_row_ptr_A = fake_pointer<const rocsparse_int*>();
            valid_buffer_size_product.csr_col_ind_A = fake_pointer<const rocsparse_int*>();
            valid_buffer_size_product.descr_B       = local_descr;
            valid_buffer_size_product.nnz_B         = safe_size;
            valid_buffer_size_product.csr_row_ptr_B = fake_pointer<const rocsparse_int*>();
            valid_buffer_size_product.csr_col_ind_B = fake_pointer<const rocsparse_int*>();
            valid_buffer_size_product.beta          = nullptr;
            valid_buffer_size_product.descr_D       = nullptr;
            valid_buffer_size_product.nnz_D         = 0;
            valid_buffer_size_product.csr_row_ptr_D = nullptr;
            valid_buffer_size_product.csr_col_ind_D = nullptr;
            valid_buffer_size_product.info_C        = local_info;
            valid_buffer_size_product.buffer_size   = fake_pointer<size_t*>();

            valid_nnz_product.handle        = local_handle;
            valid_nnz_product.trans_A       = rocsparse_operation_none;
            valid_nnz_product.trans_B       = rocsparse_operation_none;
            valid_nnz_product.m             = safe_size;
            valid_nnz_product.n             = safe_size;
            valid_nnz_product.k             = safe_size;
            valid_nnz_product.descr_A       = local_descr;
            valid_nnz_product.nnz_A         = safe_size;
            valid_nnz_product.csr_row_ptr_A = fake_pointer<const rocsparse_int*>();
            valid_nnz_product.csr_col_ind_A = fake_pointer<const rocsparse_int*>();
            valid_nnz_product.descr_B       = local_descr;
            valid_nnz_product.nnz_B         = safe_size;
            valid_nnz_product.csr_row_ptr_B = fake_pointer<const rocsparse_int*>();
            valid_nnz_product.csr_col_ind_B = fake_pointer<const rocsparse_int*>();
            valid_nnz_product.descr_D       = nullptr;
            valid_nnz_product.nnz_D         = 0;
            valid_nnz_product.csr_row_ptr_D = nullptr;
            valid_nnz_product.csr_col_ind_D = nullptr;
            valid_nnz_product.descr_C       = local_descr;
            valid_nnz_product.csr_row_ptr_C = fake_pointer<rocsparse_int*>();
            valid_nnz_product.nnz_C         = fake_pointer<rocsparse_int*>();
            valid_nnz_product.info_C        = local_info;
            valid_nnz_product.temp_buffer   = fake_pointer();

            valid_symbolic_product.handle        = local_handle;
            valid_symbolic_product.trans_A       = rocsparse_operation_none;
            valid_symbolic_product.trans_B       = rocsparse_operation_none;
            valid_symbolic_product.m             = safe_size;
            valid_symbolic_product.n             = safe_size;
            valid_symbolic_product.k             = safe_size;
            valid_symbolic_product.descr_A       = local_descr;
            valid_symbolic_product.nnz_A         = safe_size;
            valid_symbolic_product.csr_row_ptr_A = fake_pointer<const rocsparse_int*>();
            valid_symbolic_product.csr_col_ind_A = fake_pointer<const rocsparse_int*>();
            valid_symbolic_product.descr_B       = local_descr;
            valid_symbolic_product.nnz_B         = safe_size;
            valid_symbolic_product.csr_row_ptr_B = fake_pointer<const rocsparse_int*>();
            valid_symbolic_product.csr_col_ind_B = fake_pointer<const rocsparse_int*>();
            valid_symbolic_product.descr_D       = nullptr;
            valid_symbolic_product.nnz_D         = 0;
            valid_symbolic_product.csr_row_ptr_D = nullptr;
            valid_symbolic_product.csr_col_ind_D = nullptr;
            valid_symbolic_product.descr_C       = local_descr;
            valid_symbolic_product.nnz_C         = safe_size;
            valid_symbolic_product.csr_row_ptr_C = fake_pointer<const rocsparse_int*>();
            valid_symbolic_product.csr_col_ind_C = fake_pointer<rocsparse_int*>();
            valid_symbolic_product.info_C        = local_info;
            valid_symbolic_product.temp_buffer   = fake_pointer();

            valid_numeric_product.handle        = local_handle;
            valid_numeric_product.trans_A       = rocsparse_operation_none;
            valid_numeric_product.trans_B       = rocsparse_operation_none;
            valid_numeric_product.m             = safe_size;
            valid_numeric_product.n             = safe_size;
            valid_numeric_product.k             = safe_size;
            valid_numeric_product.alpha         = &h_alpha;
            valid_numeric_product.descr_A       = local_descr;
            valid_numeric_product.nnz_A         = safe_size;
            valid_numeric_product.csr_val_A     = fake_pointer<const T*>();
            valid_numeric_product.csr_row_ptr_A = fake_pointer<const rocsparse_int*>();
            valid_numeric_product.csr_col_ind_A = fake_pointer<const rocsparse_int*>();
            valid_numeric_product.descr_B       = local_descr;
            valid_numeric_product.nnz_B         = safe_size;
            valid_numeric_product.csr_val_B     = fake_pointer<const T*>();
            valid_numeric_product.csr_row_ptr_B = fake_pointer<const rocsparse_int*>();
            valid_numeric_product.csr_col_ind_B = fake_pointer<const rocsparse_int*>();
            valid_numeric_product.beta          = nullptr;
            valid_numeric_product.descr_D       = nullptr;
            valid_numeric_product.nnz_D         = 0;
            valid_numeric_product.csr_val_D     = nullptr;
            valid_numeric_product.csr_row_ptr_D = nullptr;
            valid_numeric_product.csr_col_ind_D = nullptr;
            valid_numeric_product.descr_C       = local_descr;
            valid_numeric_product.nnz_C         = safe_size;
            valid_numeric_product.csr_val_C     = fake_pointer<T*>();
            valid_numeric_product.csr_row_ptr_C = fake_pointer<const rocsparse_int*>();
            valid_numeric_product.csr_col_ind_C = fake_pointer<const rocsparse_int*>();
            valid_numeric_product.info_C        = local_info;
            valid_numeric_product.temp_buffer   = fake_pointer();

            valid_buffer_size_addend.handle        = local_handle;
            valid_buffer_size_addend.trans_A       = rocsparse_operation_none;
            valid_buffer_size_addend.trans_B       = rocsparse_operation_none;
            valid_buffer_size_addend.m             = safe_size;
            valid_buffer_size_addend.n             = safe_size;
            valid_buffer_size_addend.k             = safe_size;
            valid_buffer_size_addend.alpha         = nullptr;
            valid_buffer_size_addend.descr_A       = nullptr;
            valid_buffer_size_addend.nnz_A         = 0;
            valid_buffer_size_addend.csr_row_ptr_A = nullptr;
            valid_buffer_size_addend.csr_col_ind_A = nullptr;
            valid_buffer_size_addend.descr_B       = nullptr;
            valid_buffer_size_addend.nnz_B         = 0;
            valid_buffer_size_addend.csr_row_ptr_B = nullptr;
            valid_buffer_size_addend.csr_col_ind_B = nullptr;
            valid_buffer_size_addend.beta          = &h_beta;
            valid_buffer_size_addend.descr_D       = local_descr;
            valid_buffer_size_addend.nnz_D         = safe_size;
            valid_buffer_size_addend.csr_row_ptr_D = fake_pointer<const rocsparse_int*>();
            valid_buffer_size_addend.csr_col_ind_D = fake_pointer<const rocsparse_int*>();
            valid_buffer_size_addend.info_C        = local_info;
            valid_buffer_size_addend.buffer_size   = fake_pointer<size_t*>();

            valid_nnz_addend.handle        = local_handle;
            valid_nnz_addend.trans_A       = rocsparse_operation_none;
            valid_nnz_addend.trans_B       = rocsparse_operation_none;
            valid_nnz_addend.m             = safe_size;
            valid_nnz_addend.n             = safe_size;
            valid_nnz_addend.k             = safe_size;
            valid_nnz_addend.descr_A       = nullptr;
            valid_nnz_addend.nnz_A         = 0;
            valid_nnz_addend.csr_row_ptr_A = nullptr;
            valid_nnz_addend.csr_col_ind_A = nullptr;
            valid_nnz_addend.descr_B       = nullptr;
            valid_nnz_addend.nnz_B         = 0;
            valid_nnz_addend.csr_row_ptr_B = nullptr;
            valid_nnz_addend.csr_col_ind_B = nullptr;
            valid_nnz_addend.descr_D       = local_descr;
            valid_nnz_addend.nnz_D         = safe_size;
            valid_nnz_addend.csr_row_ptr_D = fake_pointer<const rocsparse_int*>();
            valid_nnz_addend.csr_col_ind_D = fake_pointer<const rocsparse_int*>();
            valid_nnz_addend.descr_C       = local_descr;
            valid_nnz_addend.csr_row_ptr_C = fake_pointer<rocsparse_int*>();
            valid_nnz_addend.nnz_C         = fake_pointer<rocsparse_int*>();
            valid_nnz_addend.info_C        = local_info;
            valid_nnz_addend.temp_buffer   = nullptr;

            valid_symbolic_addend.handle        = local_handle;
            valid_symbolic_addend.trans_A       = rocsparse_operation_none;
            valid_symbolic_addend.trans_B       = rocsparse_operation_none;
            valid_symbolic_addend.m             = safe_size;
            valid_symbolic_addend.n             = safe_size;
            valid_symbolic_addend.k             = safe_size;
            valid_symbolic_addend.descr_A       = nullptr;
            valid_symbolic_addend.nnz_A         = 0;
            valid_symbolic_addend.csr_row_ptr_A = nullptr;
            valid_symbolic_addend.csr_col_ind_A = nullptr;
            valid_symbolic_addend.descr_B       = nullptr;
            valid_symbolic_addend.nnz_B         = 0;
            valid_symbolic_addend.csr_row_ptr_B = nullptr;
            valid_symbolic_addend.csr_col_ind_B = nullptr;
            valid_symbolic_addend.descr_D       = local_descr;
            valid_symbolic_addend.nnz_D         = safe_size;
            valid_symbolic_addend.csr_row_ptr_D = fake_pointer<const rocsparse_int*>();
            valid_symbolic_addend.csr_col_ind_D = fake_pointer<const rocsparse_int*>();
            valid_symbolic_addend.descr_C       = local_descr;
            valid_symbolic_addend.nnz_C         = safe_size;
            valid_symbolic_addend.csr_row_ptr_C = fake_pointer<const rocsparse_int*>();
            valid_symbolic_addend.csr_col_ind_C = fake_pointer<rocsparse_int*>();
            valid_symbolic_addend.info_C        = local_info;
            valid_symbolic_addend.temp_buffer   = nullptr;

            valid_numeric_addend.handle        = local_handle;
            valid_numeric_addend.trans_A       = rocsparse_operation_none;
            valid_numeric_addend.trans_B       = rocsparse_operation_none;
            valid_numeric_addend.m             = safe_size;
            valid_numeric_addend.n             = safe_size;
            valid_numeric_addend.k             = safe_size;
            valid_numeric_addend.alpha         = nullptr;
            valid_numeric_addend.descr_A       = nullptr;
            valid_numeric_addend.nnz_A         = 0;
            valid_numeric_addend.csr_val_A     = nullptr;
            valid_numeric_addend.csr_row_ptr_A = nullptr;
            valid_numeric_addend.csr_col_ind_A = nullptr;
            valid_numeric_addend.descr_B       = nullptr;
            valid_numeric_addend.nnz_B         = 0;
            valid_numeric_addend.csr_val_B     = nullptr;
            valid_numeric_addend.csr_row_ptr_B = nullptr;
            valid_numeric_addend.csr_col_ind_B = nullptr;
            valid_numeric_addend.beta          = &h_beta;
            valid_numeric_addend.descr_D       = local_descr;
            valid_numeric_addend.nnz_D         = safe_size;
            valid_numeric_addend.csr_val_D     = fake_pointer<const T*>();
            valid_numeric_addend.csr_row_ptr_D = fake_pointer<const rocsparse_int*>();
            valid_numeric_addend.csr_col_ind_D = fake_pointer<const rocsparse_int*>();
            valid_numeric_addend.descr_C       = local_descr;
            valid_numeric_addend.nnz_C         = safe_size;
            valid_numeric_addend.csr_val_C     = fake_pointer<T*>();
            valid_numeric_addend.csr_row_ptr_C = fake_pointer<const rocsparse_int*>();
            valid_numeric_addend.csr_col_ind_C = fake_pointer<const rocsparse_int*>();
            valid_numeric_addend.info_C        = local_info;
            valid_numeric_addend.temp_buffer   = nullptr;

            valid_buffer_size_both.handle        = local_handle;
            valid_buffer_size_both.trans_A       = rocsparse_operation_none;
            valid_buffer_size_both.trans_B       = rocsparse_operation_none;
            valid_buffer_size_both.m             = safe_size;
            valid_buffer_size_both.n             = safe_size;
            valid_buffer_size_both.k             = safe_size;
            valid_buffer_size_both.alpha         = &h_alpha;
            valid_buffer_size_both.descr_A       = local_descr;
            valid_buffer_size_both.nnz_A         = safe_size;
            valid_buffer_size_both.csr_row_ptr_A = fake_pointer<const rocsparse_int*>();
            valid_buffer_size_both.csr_col_ind_A = fake_pointer<const rocsparse_int*>();
            valid_buffer_size_both.descr_B       = local_descr;
            valid_buffer_size_both.nnz_B         = safe_size;
            valid_buffer_size_both.csr_row_ptr_B = fake_pointer<const rocsparse_int*>();
            valid_buffer_size_both.csr_col_ind_B = fake_pointer<const rocsparse_int*>();
            valid_buffer_size_both.beta          = &h_beta;
            valid_buffer_size_both.descr_D       = local_descr;
            valid_buffer_size_both.nnz_D         = safe_size;
            valid_buffer_size_both.csr_row_ptr_D = fake_pointer<const rocsparse_int*>();
            valid_buffer_size_both.csr_col_ind_D = fake_pointer<const rocsparse_int*>();
            valid_buffer_size_both.info_C        = local_info;
            valid_buffer_size_both.buffer_size   = fake_pointer<size_t*>();

            valid_nnz_both.handle        = local_handle;
            valid_nnz_both.trans_A       = rocsparse_operation_none;
            valid_nnz_both.trans_B       = rocsparse_operation_none;
            valid_nnz_both.m             = safe_size;
            valid_nnz_both.n             = safe_size;
            valid_nnz_both.k             = safe_size;
            valid_nnz_both.descr_A       = local_descr;
            valid_nnz_both.nnz_A         = safe_size;
            valid_nnz_both.csr_row_ptr_A = fake_pointer<const rocsparse_int*>();
            valid_nnz_both.csr_col_ind_A = fake_pointer<const rocsparse_int*>();
            valid_nnz_both.descr_B       = local_descr;
            valid_nnz_both.nnz_B         = safe_size;
            valid_nnz_both.csr_row_ptr_B = fake_pointer<const rocsparse_int*>();
            valid_nnz_both.csr_col_ind_B = fake_pointer<const rocsparse_int*>();
            valid_nnz_both.descr_D       = local_descr;
            valid_nnz_both.nnz_D         = safe_size;
            valid_nnz_both.csr_row_ptr_D = fake_pointer<const rocsparse_int*>();
            valid_nnz_both.csr_col_ind_D = fake_pointer<const rocsparse_int*>();
            valid_nnz_both.descr_C       = local_descr;
            valid_nnz_both.csr_row_ptr_C = fake_pointer<rocsparse_int*>();
            valid_nnz_both.nnz_C         = fake_pointer<rocsparse_int*>();
            valid_nnz_both.info_C        = local_info;
            valid_nnz_both.temp_buffer   = fake_pointer();

            valid_symbolic_both.handle        = local_handle;
            valid_symbolic_both.trans_A       = rocsparse_operation_none;
            valid_symbolic_both.trans_B       = rocsparse_operation_none;
            valid_symbolic_both.m             = safe_size;
            valid_symbolic_both.n             = safe_size;
            valid_symbolic_both.k             = safe_size;
            valid_symbolic_both.descr_A       = local_descr;
            valid_symbolic_both.nnz_A         = safe_size;
            valid_symbolic_both.csr_row_ptr_A = fake_pointer<const rocsparse_int*>();
            valid_symbolic_both.csr_col_ind_A = fake_pointer<const rocsparse_int*>();
            valid_symbolic_both.descr_B       = local_descr;
            valid_symbolic_both.nnz_B         = safe_size;
            valid_symbolic_both.csr_row_ptr_B = fake_pointer<const rocsparse_int*>();
            valid_symbolic_both.csr_col_ind_B = fake_pointer<const rocsparse_int*>();
            valid_symbolic_both.descr_D       = local_descr;
            valid_symbolic_both.nnz_D         = safe_size;
            valid_symbolic_both.csr_row_ptr_D = fake_pointer<const rocsparse_int*>();
            valid_symbolic_both.csr_col_ind_D = fake_pointer<const rocsparse_int*>();
            valid_symbolic_both.descr_C       = local_descr;
            valid_symbolic_both.nnz_C         = safe_size;
            valid_symbolic_both.csr_row_ptr_C = fake_pointer<const rocsparse_int*>();
            valid_symbolic_both.csr_col_ind_C = fake_pointer<rocsparse_int*>();
            valid_symbolic_both.info_C        = local_info;
            valid_symbolic_both.temp_buffer   = fake_pointer();

            valid_numeric_both.handle        = local_handle;
            valid_numeric_both.trans_A       = rocsparse_operation_none;
            valid_numeric_both.trans_B       = rocsparse_operation_none;
            valid_numeric_both.m             = safe_size;
            valid_numeric_both.n             = safe_size;
            valid_numeric_both.k             = safe_size;
            valid_numeric_both.alpha         = &h_alpha;
            valid_numeric_both.descr_A       = local_descr;
            valid_numeric_both.nnz_A         = safe_size;
            valid_numeric_both.csr_val_A     = fake_pointer<const T*>();
            valid_numeric_both.csr_row_ptr_A = fake_pointer<const rocsparse_int*>();
            valid_numeric_both.csr_col_ind_A = fake_pointer<const rocsparse_int*>();
            valid_numeric_both.descr_B       = local_descr;
            valid_numeric_both.nnz_B         = safe_size;
            valid_numeric_both.csr_val_B     = fake_pointer<const T*>();
            valid_numeric_both.csr_row_ptr_B = fake_pointer<const rocsparse_int*>();
            valid_numeric_both.csr_col_ind_B = fake_pointer<const rocsparse_int*>();
            valid_numeric_both.beta          = &h_beta;
            valid_numeric_both.descr_D       = local_descr;
            valid_numeric_both.nnz_D         = safe_size;
            valid_numeric_both.csr_val_D     = fake_pointer<const T*>();
            valid_numeric_both.csr_row_ptr_D = fake_pointer<const rocsparse_int*>();
            valid_numeric_both.csr_col_ind_D = fake_pointer<const rocsparse_int*>();
            valid_numeric_both.descr_C       = local_descr;
            valid_numeric_both.nnz_C         = safe_size;
            valid_numeric_both.csr_val_C     = fake_pointer<T*>();
            valid_numeric_both.csr_row_ptr_C = fake_pointer<const rocsparse_int*>();
            valid_numeric_both.csr_col_ind_C = fake_pointer<const rocsparse_int*>();
            valid_numeric_both.info_C        = local_info;
            valid_numeric_both.temp_buffer   = fake_pointer();
        }

        // Every argument of rocsparse_Xcsrgemm_buffer_size, in API order, except the following, which are not tested for a null pointer:
        //   alpha: null in this scenario: a null alpha means A * B is not computed;
        //   descr_A, nnz_A, csr_row_ptr_A, csr_col_ind_A, descr_B, nnz_B, csr_row_ptr_B, csr_col_ind_B, descr_D, nnz_D, csr_row_ptr_D, csr_col_ind_D: unused: with neither alpha nor beta there is nothing to compute;
        //   beta: null in this scenario: a null beta means D is not added.
        static std::vector<bad_arg_case<csrgemm_buffer_size_args<T>>> buffer_size_neither_cases()
        {
            using args = csrgemm_buffer_size_args<T>;
            return {
                // clang-format off
                {"handle", 0, [](args& a) { a.handle = nullptr; }, rocsparse_status_invalid_handle},
                {"trans_A", 1, [](args& a) { a.trans_A = static_cast<rocsparse_operation>(-1); }, rocsparse_status_invalid_value},
                {"trans_B", 2, [](args& a) { a.trans_B = static_cast<rocsparse_operation>(-1); }, rocsparse_status_invalid_value},
                {"m", 3, [](args& a) { a.m = -1; }, rocsparse_status_invalid_size},
                {"n", 4, [](args& a) { a.n = -1; }, rocsparse_status_invalid_size},
                {"k", 5, [](args& a) { a.k = -1; }, rocsparse_status_invalid_size},
                {"info_C", 20, [](args& a) { a.info_C = nullptr; }, rocsparse_status_invalid_pointer},
                {"buffer_size", 21, [](args& a) { a.buffer_size = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }

        // Every argument of rocsparse_csrgemm_nnz, in API order, except descr_A, nnz_A, csr_row_ptr_A, csr_col_ind_A, descr_B, nnz_B, csr_row_ptr_B, csr_col_ind_B, descr_D, nnz_D, csr_row_ptr_D, csr_col_ind_D, descr_C, temp_buffer: unused: with neither alpha nor beta there is nothing to compute.
        static std::vector<bad_arg_case<csrgemm_nnz_args>> nnz_neither_cases()
        {
            using args = csrgemm_nnz_args;
            return {
                // clang-format off
                {"handle", 0, [](args& a) { a.handle = nullptr; }, rocsparse_status_invalid_handle},
                {"trans_A", 1, [](args& a) { a.trans_A = static_cast<rocsparse_operation>(-1); }, rocsparse_status_invalid_value},
                {"trans_B", 2, [](args& a) { a.trans_B = static_cast<rocsparse_operation>(-1); }, rocsparse_status_invalid_value},
                {"m", 3, [](args& a) { a.m = -1; }, rocsparse_status_invalid_size},
                {"n", 4, [](args& a) { a.n = -1; }, rocsparse_status_invalid_size},
                {"k", 5, [](args& a) { a.k = -1; }, rocsparse_status_invalid_size},
                {"csr_row_ptr_C", 19, [](args& a) { a.csr_row_ptr_C = nullptr; }, rocsparse_status_invalid_pointer},
                {"nnz_C", 20, [](args& a) { a.nnz_C = nullptr; }, rocsparse_status_invalid_pointer},
                {"info_C", 21, [](args& a) { a.info_C = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }

        // Every argument of rocsparse_csrgemm_symbolic, in API order, except descr_A, csr_row_ptr_A, csr_col_ind_A, descr_B, csr_row_ptr_B, csr_col_ind_B, descr_D, csr_row_ptr_D, csr_col_ind_D, temp_buffer: unused: with neither alpha nor beta there is nothing to compute.
        static std::vector<bad_arg_case<csrgemm_symbolic_args>> symbolic_neither_cases()
        {
            using args = csrgemm_symbolic_args;
            return {
                // clang-format off
                {"handle", 0, [](args& a) { a.handle = nullptr; }, rocsparse_status_invalid_handle},
                {"trans_A", 1, [](args& a) { a.trans_A = static_cast<rocsparse_operation>(-1); }, rocsparse_status_invalid_value},
                {"trans_B", 2, [](args& a) { a.trans_B = static_cast<rocsparse_operation>(-1); }, rocsparse_status_invalid_value},
                {"m", 3, [](args& a) { a.m = -1; }, rocsparse_status_invalid_size},
                {"n", 4, [](args& a) { a.n = -1; }, rocsparse_status_invalid_size},
                {"k", 5, [](args& a) { a.k = -1; }, rocsparse_status_invalid_size},
                {"nnz_A", 7, [](args& a) { a.nnz_A = -1; }, rocsparse_status_invalid_size},
                {"nnz_B", 11, [](args& a) { a.nnz_B = -1; }, rocsparse_status_invalid_size},
                {"nnz_D", 15, [](args& a) { a.nnz_D = -1; }, rocsparse_status_invalid_size},
                {"descr_C", 18, [](args& a) { a.descr_C = nullptr; }, rocsparse_status_invalid_pointer},
                {"nnz_C", 19, [](args& a) { a.nnz_C = -1; }, rocsparse_status_invalid_size},
                {"csr_row_ptr_C", 20, [](args& a) { a.csr_row_ptr_C = nullptr; }, rocsparse_status_invalid_pointer},
                {"csr_col_ind_C", 21, [](args& a) { a.csr_col_ind_C = nullptr; }, rocsparse_status_invalid_pointer},
                {"info_C", 22, [](args& a) { a.info_C = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }

        // Every argument of rocsparse_Xcsrgemm_numeric, in API order, except the following, which are not tested for a null pointer:
        //   alpha: null in this scenario: a null alpha means A * B is not computed;
        //   descr_A, csr_val_A, csr_row_ptr_A, csr_col_ind_A, descr_B, csr_val_B, csr_row_ptr_B, csr_col_ind_B, descr_D, csr_val_D, csr_row_ptr_D, csr_col_ind_D, temp_buffer: unused: with neither alpha nor beta there is nothing to compute;
        //   beta: null in this scenario: a null beta means D is not added.
        static std::vector<bad_arg_case<csrgemm_numeric_args<T>>> numeric_neither_cases()
        {
            using args = csrgemm_numeric_args<T>;
            return {
                // clang-format off
                {"handle", 0, [](args& a) { a.handle = nullptr; }, rocsparse_status_invalid_handle},
                {"trans_A", 1, [](args& a) { a.trans_A = static_cast<rocsparse_operation>(-1); }, rocsparse_status_invalid_value},
                {"trans_B", 2, [](args& a) { a.trans_B = static_cast<rocsparse_operation>(-1); }, rocsparse_status_invalid_value},
                {"m", 3, [](args& a) { a.m = -1; }, rocsparse_status_invalid_size},
                {"n", 4, [](args& a) { a.n = -1; }, rocsparse_status_invalid_size},
                {"k", 5, [](args& a) { a.k = -1; }, rocsparse_status_invalid_size},
                {"nnz_A", 8, [](args& a) { a.nnz_A = -1; }, rocsparse_status_invalid_size},
                {"nnz_B", 13, [](args& a) { a.nnz_B = -1; }, rocsparse_status_invalid_size},
                {"nnz_D", 19, [](args& a) { a.nnz_D = -1; }, rocsparse_status_invalid_size},
                {"descr_C", 23, [](args& a) { a.descr_C = nullptr; }, rocsparse_status_invalid_pointer},
                {"nnz_C", 24, [](args& a) { a.nnz_C = -1; }, rocsparse_status_invalid_size},
                {"csr_val_C", 25, [](args& a) { a.csr_val_C = nullptr; }, rocsparse_status_invalid_pointer},
                {"csr_row_ptr_C", 26, [](args& a) { a.csr_row_ptr_C = nullptr; }, rocsparse_status_invalid_pointer},
                {"csr_col_ind_C", 27, [](args& a) { a.csr_col_ind_C = nullptr; }, rocsparse_status_invalid_pointer},
                {"info_C", 28, [](args& a) { a.info_C = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }

        // Every argument of rocsparse_Xcsrgemm_buffer_size, in API order, except the following, which are not tested for a null pointer:
        //   alpha: a null alpha selects the scenario without A * B, which has its own tests;
        //   beta: null in this scenario: a null beta means D is not added;
        //   descr_D, nnz_D, csr_row_ptr_D, csr_col_ind_D: unused: beta is null, so D is not read.
        static std::vector<bad_arg_case<csrgemm_buffer_size_args<T>>> buffer_size_product_cases()
        {
            using args = csrgemm_buffer_size_args<T>;
            return {
                // clang-format off
                {"handle", 0, [](args& a) { a.handle = nullptr; }, rocsparse_status_invalid_handle},
                {"trans_A", 1, [](args& a) { a.trans_A = static_cast<rocsparse_operation>(-1); }, rocsparse_status_invalid_value},
                {"trans_B", 2, [](args& a) { a.trans_B = static_cast<rocsparse_operation>(-1); }, rocsparse_status_invalid_value},
                {"m", 3, [](args& a) { a.m = -1; }, rocsparse_status_invalid_size},
                {"n", 4, [](args& a) { a.n = -1; }, rocsparse_status_invalid_size},
                {"k", 5, [](args& a) { a.k = -1; }, rocsparse_status_invalid_size},
                {"descr_A", 7, [](args& a) { a.descr_A = nullptr; }, rocsparse_status_invalid_pointer},
                {"nnz_A", 8, [](args& a) { a.nnz_A = -1; }, rocsparse_status_invalid_size},
                {"csr_row_ptr_A", 9, [](args& a) { a.csr_row_ptr_A = nullptr; }, rocsparse_status_invalid_pointer},
                {"csr_col_ind_A", 10, [](args& a) { a.csr_col_ind_A = nullptr; }, rocsparse_status_invalid_pointer},
                {"descr_B", 11, [](args& a) { a.descr_B = nullptr; }, rocsparse_status_invalid_pointer},
                {"nnz_B", 12, [](args& a) { a.nnz_B = -1; }, rocsparse_status_invalid_size},
                {"csr_row_ptr_B", 13, [](args& a) { a.csr_row_ptr_B = nullptr; }, rocsparse_status_invalid_pointer},
                {"csr_col_ind_B", 14, [](args& a) { a.csr_col_ind_B = nullptr; }, rocsparse_status_invalid_pointer},
                {"info_C", 20, [](args& a) { a.info_C = nullptr; }, rocsparse_status_invalid_pointer},
                {"buffer_size", 21, [](args& a) { a.buffer_size = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }

        // Every argument of rocsparse_csrgemm_nnz, in API order, except descr_D, nnz_D, csr_row_ptr_D, csr_col_ind_D: unused: beta is null, so D is not read.
        static std::vector<bad_arg_case<csrgemm_nnz_args>> nnz_product_cases()
        {
            using args = csrgemm_nnz_args;
            return {
                // clang-format off
                {"handle", 0, [](args& a) { a.handle = nullptr; }, rocsparse_status_invalid_handle},
                {"trans_A", 1, [](args& a) { a.trans_A = static_cast<rocsparse_operation>(-1); }, rocsparse_status_invalid_value},
                {"trans_B", 2, [](args& a) { a.trans_B = static_cast<rocsparse_operation>(-1); }, rocsparse_status_invalid_value},
                {"m", 3, [](args& a) { a.m = -1; }, rocsparse_status_invalid_size},
                {"n", 4, [](args& a) { a.n = -1; }, rocsparse_status_invalid_size},
                {"k", 5, [](args& a) { a.k = -1; }, rocsparse_status_invalid_size},
                {"descr_A", 6, [](args& a) { a.descr_A = nullptr; }, rocsparse_status_invalid_pointer},
                {"nnz_A", 7, [](args& a) { a.nnz_A = -1; }, rocsparse_status_invalid_size},
                {"csr_row_ptr_A", 8, [](args& a) { a.csr_row_ptr_A = nullptr; }, rocsparse_status_invalid_pointer},
                {"csr_col_ind_A", 9, [](args& a) { a.csr_col_ind_A = nullptr; }, rocsparse_status_invalid_pointer},
                {"descr_B", 10, [](args& a) { a.descr_B = nullptr; }, rocsparse_status_invalid_pointer},
                {"nnz_B", 11, [](args& a) { a.nnz_B = -1; }, rocsparse_status_invalid_size},
                {"csr_row_ptr_B", 12, [](args& a) { a.csr_row_ptr_B = nullptr; }, rocsparse_status_invalid_pointer},
                {"csr_col_ind_B", 13, [](args& a) { a.csr_col_ind_B = nullptr; }, rocsparse_status_invalid_pointer},
                {"descr_C", 18, [](args& a) { a.descr_C = nullptr; }, rocsparse_status_invalid_pointer},
                {"csr_row_ptr_C", 19, [](args& a) { a.csr_row_ptr_C = nullptr; }, rocsparse_status_invalid_pointer},
                {"nnz_C", 20, [](args& a) { a.nnz_C = nullptr; }, rocsparse_status_invalid_pointer},
                {"info_C", 21, [](args& a) { a.info_C = nullptr; }, rocsparse_status_invalid_pointer},
                {"temp_buffer", 22, [](args& a) { a.temp_buffer = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }

        // Every argument of rocsparse_csrgemm_symbolic, in API order, except descr_D, csr_row_ptr_D, csr_col_ind_D: unused: beta is null, so D is not read.
        static std::vector<bad_arg_case<csrgemm_symbolic_args>> symbolic_product_cases()
        {
            using args = csrgemm_symbolic_args;
            return {
                // clang-format off
                {"handle", 0, [](args& a) { a.handle = nullptr; }, rocsparse_status_invalid_handle},
                {"trans_A", 1, [](args& a) { a.trans_A = static_cast<rocsparse_operation>(-1); }, rocsparse_status_invalid_value},
                {"trans_B", 2, [](args& a) { a.trans_B = static_cast<rocsparse_operation>(-1); }, rocsparse_status_invalid_value},
                {"m", 3, [](args& a) { a.m = -1; }, rocsparse_status_invalid_size},
                {"n", 4, [](args& a) { a.n = -1; }, rocsparse_status_invalid_size},
                {"k", 5, [](args& a) { a.k = -1; }, rocsparse_status_invalid_size},
                {"descr_A", 6, [](args& a) { a.descr_A = nullptr; }, rocsparse_status_invalid_pointer},
                {"nnz_A", 7, [](args& a) { a.nnz_A = -1; }, rocsparse_status_invalid_size},
                {"csr_row_ptr_A", 8, [](args& a) { a.csr_row_ptr_A = nullptr; }, rocsparse_status_invalid_pointer},
                {"csr_col_ind_A", 9, [](args& a) { a.csr_col_ind_A = nullptr; }, rocsparse_status_invalid_pointer},
                {"descr_B", 10, [](args& a) { a.descr_B = nullptr; }, rocsparse_status_invalid_pointer},
                {"nnz_B", 11, [](args& a) { a.nnz_B = -1; }, rocsparse_status_invalid_size},
                {"csr_row_ptr_B", 12, [](args& a) { a.csr_row_ptr_B = nullptr; }, rocsparse_status_invalid_pointer},
                {"csr_col_ind_B", 13, [](args& a) { a.csr_col_ind_B = nullptr; }, rocsparse_status_invalid_pointer},
                {"nnz_D", 15, [](args& a) { a.nnz_D = -1; }, rocsparse_status_invalid_size},
                {"descr_C", 18, [](args& a) { a.descr_C = nullptr; }, rocsparse_status_invalid_pointer},
                {"nnz_C", 19, [](args& a) { a.nnz_C = -1; }, rocsparse_status_invalid_size},
                {"csr_row_ptr_C", 20, [](args& a) { a.csr_row_ptr_C = nullptr; }, rocsparse_status_invalid_pointer},
                {"csr_col_ind_C", 21, [](args& a) { a.csr_col_ind_C = nullptr; }, rocsparse_status_invalid_pointer},
                {"info_C", 22, [](args& a) { a.info_C = nullptr; }, rocsparse_status_invalid_pointer},
                {"temp_buffer", 23, [](args& a) { a.temp_buffer = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }

        // Every argument of rocsparse_Xcsrgemm_numeric, in API order, except the following, which are not tested for a null pointer:
        //   beta: null in this scenario: a null beta means D is not added;
        //   descr_D, csr_val_D, csr_row_ptr_D, csr_col_ind_D: unused: beta is null, so D is not read.
        static std::vector<bad_arg_case<csrgemm_numeric_args<T>>> numeric_product_cases()
        {
            using args = csrgemm_numeric_args<T>;
            return {
                // clang-format off
                {"handle", 0, [](args& a) { a.handle = nullptr; }, rocsparse_status_invalid_handle},
                {"trans_A", 1, [](args& a) { a.trans_A = static_cast<rocsparse_operation>(-1); }, rocsparse_status_invalid_value},
                {"trans_B", 2, [](args& a) { a.trans_B = static_cast<rocsparse_operation>(-1); }, rocsparse_status_invalid_value},
                {"m", 3, [](args& a) { a.m = -1; }, rocsparse_status_invalid_size},
                {"n", 4, [](args& a) { a.n = -1; }, rocsparse_status_invalid_size},
                {"k", 5, [](args& a) { a.k = -1; }, rocsparse_status_invalid_size},
                {"alpha", 6, [](args& a) { a.alpha = nullptr; }, rocsparse_status_invalid_pointer},
                {"descr_A", 7, [](args& a) { a.descr_A = nullptr; }, rocsparse_status_invalid_pointer},
                {"nnz_A", 8, [](args& a) { a.nnz_A = -1; }, rocsparse_status_invalid_size},
                {"csr_val_A", 9, [](args& a) { a.csr_val_A = nullptr; }, rocsparse_status_invalid_pointer},
                {"csr_row_ptr_A", 10, [](args& a) { a.csr_row_ptr_A = nullptr; }, rocsparse_status_invalid_pointer},
                {"csr_col_ind_A", 11, [](args& a) { a.csr_col_ind_A = nullptr; }, rocsparse_status_invalid_pointer},
                {"descr_B", 12, [](args& a) { a.descr_B = nullptr; }, rocsparse_status_invalid_pointer},
                {"nnz_B", 13, [](args& a) { a.nnz_B = -1; }, rocsparse_status_invalid_size},
                {"csr_val_B", 14, [](args& a) { a.csr_val_B = nullptr; }, rocsparse_status_invalid_pointer},
                {"csr_row_ptr_B", 15, [](args& a) { a.csr_row_ptr_B = nullptr; }, rocsparse_status_invalid_pointer},
                {"csr_col_ind_B", 16, [](args& a) { a.csr_col_ind_B = nullptr; }, rocsparse_status_invalid_pointer},
                {"nnz_D", 19, [](args& a) { a.nnz_D = -1; }, rocsparse_status_invalid_size},
                {"descr_C", 23, [](args& a) { a.descr_C = nullptr; }, rocsparse_status_invalid_pointer},
                {"nnz_C", 24, [](args& a) { a.nnz_C = -1; }, rocsparse_status_invalid_size},
                {"csr_val_C", 25, [](args& a) { a.csr_val_C = nullptr; }, rocsparse_status_invalid_pointer},
                {"csr_row_ptr_C", 26, [](args& a) { a.csr_row_ptr_C = nullptr; }, rocsparse_status_invalid_pointer},
                {"csr_col_ind_C", 27, [](args& a) { a.csr_col_ind_C = nullptr; }, rocsparse_status_invalid_pointer},
                {"info_C", 28, [](args& a) { a.info_C = nullptr; }, rocsparse_status_invalid_pointer},
                {"temp_buffer", 29, [](args& a) { a.temp_buffer = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }

        // Every argument of rocsparse_Xcsrgemm_buffer_size, in API order, except the following, which are not tested for a null pointer:
        //   k, descr_A, nnz_A, csr_row_ptr_A, csr_col_ind_A, descr_B, nnz_B, csr_row_ptr_B, csr_col_ind_B: unused: alpha is null, so A * B is not read;
        //   alpha: null in this scenario: a null alpha means A * B is not computed;
        //   beta: a null beta selects the scenario without D, which has its own tests.
        static std::vector<bad_arg_case<csrgemm_buffer_size_args<T>>> buffer_size_addend_cases()
        {
            using args = csrgemm_buffer_size_args<T>;
            return {
                // clang-format off
                {"handle", 0, [](args& a) { a.handle = nullptr; }, rocsparse_status_invalid_handle},
                {"trans_A", 1, [](args& a) { a.trans_A = static_cast<rocsparse_operation>(-1); }, rocsparse_status_invalid_value},
                {"trans_B", 2, [](args& a) { a.trans_B = static_cast<rocsparse_operation>(-1); }, rocsparse_status_invalid_value},
                {"m", 3, [](args& a) { a.m = -1; }, rocsparse_status_invalid_size},
                {"n", 4, [](args& a) { a.n = -1; }, rocsparse_status_invalid_size},
                {"descr_D", 16, [](args& a) { a.descr_D = nullptr; }, rocsparse_status_invalid_pointer},
                {"nnz_D", 17, [](args& a) { a.nnz_D = -1; }, rocsparse_status_invalid_size},
                {"csr_row_ptr_D", 18, [](args& a) { a.csr_row_ptr_D = nullptr; }, rocsparse_status_invalid_pointer},
                {"csr_col_ind_D", 19, [](args& a) { a.csr_col_ind_D = nullptr; }, rocsparse_status_invalid_pointer},
                {"info_C", 20, [](args& a) { a.info_C = nullptr; }, rocsparse_status_invalid_pointer},
                {"buffer_size", 21, [](args& a) { a.buffer_size = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }

        // Every argument of rocsparse_csrgemm_nnz, in API order, except the following, which are not tested for a null pointer:
        //   descr_A, nnz_A, csr_row_ptr_A, csr_col_ind_A, descr_B, nnz_B, csr_row_ptr_B, csr_col_ind_B: unused: alpha is null, so A * B is not read;
        //   temp_buffer: unused: the buffer is only needed to compute A * B, and alpha is null.
        static std::vector<bad_arg_case<csrgemm_nnz_args>> nnz_addend_cases()
        {
            using args = csrgemm_nnz_args;
            return {
                // clang-format off
                {"handle", 0, [](args& a) { a.handle = nullptr; }, rocsparse_status_invalid_handle},
                {"trans_A", 1, [](args& a) { a.trans_A = static_cast<rocsparse_operation>(-1); }, rocsparse_status_invalid_value},
                {"trans_B", 2, [](args& a) { a.trans_B = static_cast<rocsparse_operation>(-1); }, rocsparse_status_invalid_value},
                {"m", 3, [](args& a) { a.m = -1; }, rocsparse_status_invalid_size},
                {"n", 4, [](args& a) { a.n = -1; }, rocsparse_status_invalid_size},
                {"k", 5, [](args& a) { a.k = -1; }, rocsparse_status_invalid_size},
                {"descr_D", 14, [](args& a) { a.descr_D = nullptr; }, rocsparse_status_invalid_pointer},
                {"nnz_D", 15, [](args& a) { a.nnz_D = -1; }, rocsparse_status_invalid_size},
                {"csr_row_ptr_D", 16, [](args& a) { a.csr_row_ptr_D = nullptr; }, rocsparse_status_invalid_pointer},
                {"csr_col_ind_D", 17, [](args& a) { a.csr_col_ind_D = nullptr; }, rocsparse_status_invalid_pointer},
                {"descr_C", 18, [](args& a) { a.descr_C = nullptr; }, rocsparse_status_invalid_pointer},
                {"csr_row_ptr_C", 19, [](args& a) { a.csr_row_ptr_C = nullptr; }, rocsparse_status_invalid_pointer},
                {"nnz_C", 20, [](args& a) { a.nnz_C = nullptr; }, rocsparse_status_invalid_pointer},
                {"info_C", 21, [](args& a) { a.info_C = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }

        // Every argument of rocsparse_csrgemm_symbolic, in API order, except the following, which are not tested for a null pointer:
        //   descr_A, csr_row_ptr_A, csr_col_ind_A, descr_B, csr_row_ptr_B, csr_col_ind_B: unused: alpha is null, so A * B is not read;
        //   temp_buffer: unused: the buffer is only needed to compute A * B, and alpha is null.
        static std::vector<bad_arg_case<csrgemm_symbolic_args>> symbolic_addend_cases()
        {
            using args = csrgemm_symbolic_args;
            return {
                // clang-format off
                {"handle", 0, [](args& a) { a.handle = nullptr; }, rocsparse_status_invalid_handle},
                {"trans_A", 1, [](args& a) { a.trans_A = static_cast<rocsparse_operation>(-1); }, rocsparse_status_invalid_value},
                {"trans_B", 2, [](args& a) { a.trans_B = static_cast<rocsparse_operation>(-1); }, rocsparse_status_invalid_value},
                {"m", 3, [](args& a) { a.m = -1; }, rocsparse_status_invalid_size},
                {"n", 4, [](args& a) { a.n = -1; }, rocsparse_status_invalid_size},
                {"k", 5, [](args& a) { a.k = -1; }, rocsparse_status_invalid_size},
                {"nnz_A", 7, [](args& a) { a.nnz_A = -1; }, rocsparse_status_invalid_size},
                {"nnz_B", 11, [](args& a) { a.nnz_B = -1; }, rocsparse_status_invalid_size},
                {"descr_D", 14, [](args& a) { a.descr_D = nullptr; }, rocsparse_status_invalid_pointer},
                {"nnz_D", 15, [](args& a) { a.nnz_D = -1; }, rocsparse_status_invalid_size},
                {"csr_row_ptr_D", 16, [](args& a) { a.csr_row_ptr_D = nullptr; }, rocsparse_status_invalid_pointer},
                {"csr_col_ind_D", 17, [](args& a) { a.csr_col_ind_D = nullptr; }, rocsparse_status_invalid_pointer},
                {"descr_C", 18, [](args& a) { a.descr_C = nullptr; }, rocsparse_status_invalid_pointer},
                {"nnz_C", 19, [](args& a) { a.nnz_C = -1; }, rocsparse_status_invalid_size},
                {"csr_row_ptr_C", 20, [](args& a) { a.csr_row_ptr_C = nullptr; }, rocsparse_status_invalid_pointer},
                {"csr_col_ind_C", 21, [](args& a) { a.csr_col_ind_C = nullptr; }, rocsparse_status_invalid_pointer},
                {"info_C", 22, [](args& a) { a.info_C = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }

        // Every argument of rocsparse_Xcsrgemm_numeric, in API order, except the following, which are not tested for a null pointer:
        //   alpha: null in this scenario: a null alpha means A * B is not computed;
        //   descr_A, csr_val_A, csr_row_ptr_A, csr_col_ind_A, descr_B, csr_val_B, csr_row_ptr_B, csr_col_ind_B: unused: alpha is null, so A * B is not read;
        //   temp_buffer: unused: the buffer is only needed to compute A * B, and alpha is null.
        static std::vector<bad_arg_case<csrgemm_numeric_args<T>>> numeric_addend_cases()
        {
            using args = csrgemm_numeric_args<T>;
            return {
                // clang-format off
                {"handle", 0, [](args& a) { a.handle = nullptr; }, rocsparse_status_invalid_handle},
                {"trans_A", 1, [](args& a) { a.trans_A = static_cast<rocsparse_operation>(-1); }, rocsparse_status_invalid_value},
                {"trans_B", 2, [](args& a) { a.trans_B = static_cast<rocsparse_operation>(-1); }, rocsparse_status_invalid_value},
                {"m", 3, [](args& a) { a.m = -1; }, rocsparse_status_invalid_size},
                {"n", 4, [](args& a) { a.n = -1; }, rocsparse_status_invalid_size},
                {"k", 5, [](args& a) { a.k = -1; }, rocsparse_status_invalid_size},
                {"nnz_A", 8, [](args& a) { a.nnz_A = -1; }, rocsparse_status_invalid_size},
                {"nnz_B", 13, [](args& a) { a.nnz_B = -1; }, rocsparse_status_invalid_size},
                {"beta", 17, [](args& a) { a.beta = nullptr; }, rocsparse_status_invalid_pointer},
                {"descr_D", 18, [](args& a) { a.descr_D = nullptr; }, rocsparse_status_invalid_pointer},
                {"nnz_D", 19, [](args& a) { a.nnz_D = -1; }, rocsparse_status_invalid_size},
                {"csr_val_D", 20, [](args& a) { a.csr_val_D = nullptr; }, rocsparse_status_invalid_pointer},
                {"csr_row_ptr_D", 21, [](args& a) { a.csr_row_ptr_D = nullptr; }, rocsparse_status_invalid_pointer},
                {"csr_col_ind_D", 22, [](args& a) { a.csr_col_ind_D = nullptr; }, rocsparse_status_invalid_pointer},
                {"descr_C", 23, [](args& a) { a.descr_C = nullptr; }, rocsparse_status_invalid_pointer},
                {"nnz_C", 24, [](args& a) { a.nnz_C = -1; }, rocsparse_status_invalid_size},
                {"csr_val_C", 25, [](args& a) { a.csr_val_C = nullptr; }, rocsparse_status_invalid_pointer},
                {"csr_row_ptr_C", 26, [](args& a) { a.csr_row_ptr_C = nullptr; }, rocsparse_status_invalid_pointer},
                {"csr_col_ind_C", 27, [](args& a) { a.csr_col_ind_C = nullptr; }, rocsparse_status_invalid_pointer},
                {"info_C", 28, [](args& a) { a.info_C = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }

        // Every argument of rocsparse_Xcsrgemm_buffer_size, in API order, except the following, which are not tested for a null pointer:
        //   alpha: a null alpha selects the scenario without A * B, which has its own tests;
        //   beta: a null beta selects the scenario without D, which has its own tests.
        static std::vector<bad_arg_case<csrgemm_buffer_size_args<T>>> buffer_size_both_cases()
        {
            using args = csrgemm_buffer_size_args<T>;
            return {
                // clang-format off
                {"handle", 0, [](args& a) { a.handle = nullptr; }, rocsparse_status_invalid_handle},
                {"trans_A", 1, [](args& a) { a.trans_A = static_cast<rocsparse_operation>(-1); }, rocsparse_status_invalid_value},
                {"trans_B", 2, [](args& a) { a.trans_B = static_cast<rocsparse_operation>(-1); }, rocsparse_status_invalid_value},
                {"m", 3, [](args& a) { a.m = -1; }, rocsparse_status_invalid_size},
                {"n", 4, [](args& a) { a.n = -1; }, rocsparse_status_invalid_size},
                {"k", 5, [](args& a) { a.k = -1; }, rocsparse_status_invalid_size},
                {"descr_A", 7, [](args& a) { a.descr_A = nullptr; }, rocsparse_status_invalid_pointer},
                {"nnz_A", 8, [](args& a) { a.nnz_A = -1; }, rocsparse_status_invalid_size},
                {"csr_row_ptr_A", 9, [](args& a) { a.csr_row_ptr_A = nullptr; }, rocsparse_status_invalid_pointer},
                {"csr_col_ind_A", 10, [](args& a) { a.csr_col_ind_A = nullptr; }, rocsparse_status_invalid_pointer},
                {"descr_B", 11, [](args& a) { a.descr_B = nullptr; }, rocsparse_status_invalid_pointer},
                {"nnz_B", 12, [](args& a) { a.nnz_B = -1; }, rocsparse_status_invalid_size},
                {"csr_row_ptr_B", 13, [](args& a) { a.csr_row_ptr_B = nullptr; }, rocsparse_status_invalid_pointer},
                {"csr_col_ind_B", 14, [](args& a) { a.csr_col_ind_B = nullptr; }, rocsparse_status_invalid_pointer},
                {"descr_D", 16, [](args& a) { a.descr_D = nullptr; }, rocsparse_status_invalid_pointer},
                {"nnz_D", 17, [](args& a) { a.nnz_D = -1; }, rocsparse_status_invalid_size},
                {"csr_row_ptr_D", 18, [](args& a) { a.csr_row_ptr_D = nullptr; }, rocsparse_status_invalid_pointer},
                {"csr_col_ind_D", 19, [](args& a) { a.csr_col_ind_D = nullptr; }, rocsparse_status_invalid_pointer},
                {"info_C", 20, [](args& a) { a.info_C = nullptr; }, rocsparse_status_invalid_pointer},
                {"buffer_size", 21, [](args& a) { a.buffer_size = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }

        // Every argument of rocsparse_csrgemm_nnz, in API order.
        static std::vector<bad_arg_case<csrgemm_nnz_args>> nnz_both_cases()
        {
            using args = csrgemm_nnz_args;
            return {
                // clang-format off
                {"handle", 0, [](args& a) { a.handle = nullptr; }, rocsparse_status_invalid_handle},
                {"trans_A", 1, [](args& a) { a.trans_A = static_cast<rocsparse_operation>(-1); }, rocsparse_status_invalid_value},
                {"trans_B", 2, [](args& a) { a.trans_B = static_cast<rocsparse_operation>(-1); }, rocsparse_status_invalid_value},
                {"m", 3, [](args& a) { a.m = -1; }, rocsparse_status_invalid_size},
                {"n", 4, [](args& a) { a.n = -1; }, rocsparse_status_invalid_size},
                {"k", 5, [](args& a) { a.k = -1; }, rocsparse_status_invalid_size},
                {"descr_A", 6, [](args& a) { a.descr_A = nullptr; }, rocsparse_status_invalid_pointer},
                {"nnz_A", 7, [](args& a) { a.nnz_A = -1; }, rocsparse_status_invalid_size},
                {"csr_row_ptr_A", 8, [](args& a) { a.csr_row_ptr_A = nullptr; }, rocsparse_status_invalid_pointer},
                {"csr_col_ind_A", 9, [](args& a) { a.csr_col_ind_A = nullptr; }, rocsparse_status_invalid_pointer},
                {"descr_B", 10, [](args& a) { a.descr_B = nullptr; }, rocsparse_status_invalid_pointer},
                {"nnz_B", 11, [](args& a) { a.nnz_B = -1; }, rocsparse_status_invalid_size},
                {"csr_row_ptr_B", 12, [](args& a) { a.csr_row_ptr_B = nullptr; }, rocsparse_status_invalid_pointer},
                {"csr_col_ind_B", 13, [](args& a) { a.csr_col_ind_B = nullptr; }, rocsparse_status_invalid_pointer},
                {"descr_D", 14, [](args& a) { a.descr_D = nullptr; }, rocsparse_status_invalid_pointer},
                {"nnz_D", 15, [](args& a) { a.nnz_D = -1; }, rocsparse_status_invalid_size},
                {"csr_row_ptr_D", 16, [](args& a) { a.csr_row_ptr_D = nullptr; }, rocsparse_status_invalid_pointer},
                {"csr_col_ind_D", 17, [](args& a) { a.csr_col_ind_D = nullptr; }, rocsparse_status_invalid_pointer},
                {"descr_C", 18, [](args& a) { a.descr_C = nullptr; }, rocsparse_status_invalid_pointer},
                {"csr_row_ptr_C", 19, [](args& a) { a.csr_row_ptr_C = nullptr; }, rocsparse_status_invalid_pointer},
                {"nnz_C", 20, [](args& a) { a.nnz_C = nullptr; }, rocsparse_status_invalid_pointer},
                {"info_C", 21, [](args& a) { a.info_C = nullptr; }, rocsparse_status_invalid_pointer},
                {"temp_buffer", 22, [](args& a) { a.temp_buffer = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }

        // Every argument of rocsparse_csrgemm_symbolic, in API order.
        static std::vector<bad_arg_case<csrgemm_symbolic_args>> symbolic_both_cases()
        {
            using args = csrgemm_symbolic_args;
            return {
                // clang-format off
                {"handle", 0, [](args& a) { a.handle = nullptr; }, rocsparse_status_invalid_handle},
                {"trans_A", 1, [](args& a) { a.trans_A = static_cast<rocsparse_operation>(-1); }, rocsparse_status_invalid_value},
                {"trans_B", 2, [](args& a) { a.trans_B = static_cast<rocsparse_operation>(-1); }, rocsparse_status_invalid_value},
                {"m", 3, [](args& a) { a.m = -1; }, rocsparse_status_invalid_size},
                {"n", 4, [](args& a) { a.n = -1; }, rocsparse_status_invalid_size},
                {"k", 5, [](args& a) { a.k = -1; }, rocsparse_status_invalid_size},
                {"descr_A", 6, [](args& a) { a.descr_A = nullptr; }, rocsparse_status_invalid_pointer},
                {"nnz_A", 7, [](args& a) { a.nnz_A = -1; }, rocsparse_status_invalid_size},
                {"csr_row_ptr_A", 8, [](args& a) { a.csr_row_ptr_A = nullptr; }, rocsparse_status_invalid_pointer},
                {"csr_col_ind_A", 9, [](args& a) { a.csr_col_ind_A = nullptr; }, rocsparse_status_invalid_pointer},
                {"descr_B", 10, [](args& a) { a.descr_B = nullptr; }, rocsparse_status_invalid_pointer},
                {"nnz_B", 11, [](args& a) { a.nnz_B = -1; }, rocsparse_status_invalid_size},
                {"csr_row_ptr_B", 12, [](args& a) { a.csr_row_ptr_B = nullptr; }, rocsparse_status_invalid_pointer},
                {"csr_col_ind_B", 13, [](args& a) { a.csr_col_ind_B = nullptr; }, rocsparse_status_invalid_pointer},
                {"descr_D", 14, [](args& a) { a.descr_D = nullptr; }, rocsparse_status_invalid_pointer},
                {"nnz_D", 15, [](args& a) { a.nnz_D = -1; }, rocsparse_status_invalid_size},
                {"csr_row_ptr_D", 16, [](args& a) { a.csr_row_ptr_D = nullptr; }, rocsparse_status_invalid_pointer},
                {"csr_col_ind_D", 17, [](args& a) { a.csr_col_ind_D = nullptr; }, rocsparse_status_invalid_pointer},
                {"descr_C", 18, [](args& a) { a.descr_C = nullptr; }, rocsparse_status_invalid_pointer},
                {"nnz_C", 19, [](args& a) { a.nnz_C = -1; }, rocsparse_status_invalid_size},
                {"csr_row_ptr_C", 20, [](args& a) { a.csr_row_ptr_C = nullptr; }, rocsparse_status_invalid_pointer},
                {"csr_col_ind_C", 21, [](args& a) { a.csr_col_ind_C = nullptr; }, rocsparse_status_invalid_pointer},
                {"info_C", 22, [](args& a) { a.info_C = nullptr; }, rocsparse_status_invalid_pointer},
                {"temp_buffer", 23, [](args& a) { a.temp_buffer = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }

        // Every argument of rocsparse_Xcsrgemm_numeric, in API order.
        static std::vector<bad_arg_case<csrgemm_numeric_args<T>>> numeric_both_cases()
        {
            using args = csrgemm_numeric_args<T>;
            return {
                // clang-format off
                {"handle", 0, [](args& a) { a.handle = nullptr; }, rocsparse_status_invalid_handle},
                {"trans_A", 1, [](args& a) { a.trans_A = static_cast<rocsparse_operation>(-1); }, rocsparse_status_invalid_value},
                {"trans_B", 2, [](args& a) { a.trans_B = static_cast<rocsparse_operation>(-1); }, rocsparse_status_invalid_value},
                {"m", 3, [](args& a) { a.m = -1; }, rocsparse_status_invalid_size},
                {"n", 4, [](args& a) { a.n = -1; }, rocsparse_status_invalid_size},
                {"k", 5, [](args& a) { a.k = -1; }, rocsparse_status_invalid_size},
                {"alpha", 6, [](args& a) { a.alpha = nullptr; }, rocsparse_status_invalid_pointer},
                {"descr_A", 7, [](args& a) { a.descr_A = nullptr; }, rocsparse_status_invalid_pointer},
                {"nnz_A", 8, [](args& a) { a.nnz_A = -1; }, rocsparse_status_invalid_size},
                {"csr_val_A", 9, [](args& a) { a.csr_val_A = nullptr; }, rocsparse_status_invalid_pointer},
                {"csr_row_ptr_A", 10, [](args& a) { a.csr_row_ptr_A = nullptr; }, rocsparse_status_invalid_pointer},
                {"csr_col_ind_A", 11, [](args& a) { a.csr_col_ind_A = nullptr; }, rocsparse_status_invalid_pointer},
                {"descr_B", 12, [](args& a) { a.descr_B = nullptr; }, rocsparse_status_invalid_pointer},
                {"nnz_B", 13, [](args& a) { a.nnz_B = -1; }, rocsparse_status_invalid_size},
                {"csr_val_B", 14, [](args& a) { a.csr_val_B = nullptr; }, rocsparse_status_invalid_pointer},
                {"csr_row_ptr_B", 15, [](args& a) { a.csr_row_ptr_B = nullptr; }, rocsparse_status_invalid_pointer},
                {"csr_col_ind_B", 16, [](args& a) { a.csr_col_ind_B = nullptr; }, rocsparse_status_invalid_pointer},
                {"beta", 17, [](args& a) { a.beta = nullptr; }, rocsparse_status_invalid_pointer},
                {"descr_D", 18, [](args& a) { a.descr_D = nullptr; }, rocsparse_status_invalid_pointer},
                {"nnz_D", 19, [](args& a) { a.nnz_D = -1; }, rocsparse_status_invalid_size},
                {"csr_val_D", 20, [](args& a) { a.csr_val_D = nullptr; }, rocsparse_status_invalid_pointer},
                {"csr_row_ptr_D", 21, [](args& a) { a.csr_row_ptr_D = nullptr; }, rocsparse_status_invalid_pointer},
                {"csr_col_ind_D", 22, [](args& a) { a.csr_col_ind_D = nullptr; }, rocsparse_status_invalid_pointer},
                {"descr_C", 23, [](args& a) { a.descr_C = nullptr; }, rocsparse_status_invalid_pointer},
                {"nnz_C", 24, [](args& a) { a.nnz_C = -1; }, rocsparse_status_invalid_size},
                {"csr_val_C", 25, [](args& a) { a.csr_val_C = nullptr; }, rocsparse_status_invalid_pointer},
                {"csr_row_ptr_C", 26, [](args& a) { a.csr_row_ptr_C = nullptr; }, rocsparse_status_invalid_pointer},
                {"csr_col_ind_C", 27, [](args& a) { a.csr_col_ind_C = nullptr; }, rocsparse_status_invalid_pointer},
                {"info_C", 28, [](args& a) { a.info_C = nullptr; }, rocsparse_status_invalid_pointer},
                {"temp_buffer", 29, [](args& a) { a.temp_buffer = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }
    };

    TYPED_TEST_SUITE_P(CsrgemmReuseBadArg);

    // ----- invalid arguments --------------------------------------------------
    TYPED_TEST_P(CsrgemmReuseBadArg, buffer_size_neither_invalid_argument)
    {
        for(const auto& c : TestFixture::buffer_size_neither_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            csrgemm_buffer_size_args<TypeParam> args = this->valid_buffer_size_neither;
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

    TYPED_TEST_P(CsrgemmReuseBadArg, nnz_neither_invalid_argument)
    {
        // The library keeps the kind of product in the info: it comes from the buffer size phase.
        ASSERT_NO_FATAL_FAILURE(
            this->prime(this->valid_buffer_size_neither, rocsparse_status_invalid_pointer));
        for(const auto& c : TestFixture::nnz_neither_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            csrgemm_nnz_args args = this->valid_nnz_neither;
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

    TYPED_TEST_P(CsrgemmReuseBadArg, symbolic_neither_invalid_argument)
    {
        // The library keeps the kind of product in the info: it comes from the buffer size phase.
        ASSERT_NO_FATAL_FAILURE(
            this->prime(this->valid_buffer_size_neither, rocsparse_status_invalid_pointer));
        for(const auto& c : TestFixture::symbolic_neither_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            csrgemm_symbolic_args args = this->valid_symbolic_neither;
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

    TYPED_TEST_P(CsrgemmReuseBadArg, numeric_neither_invalid_argument)
    {
        // The library keeps the kind of product in the info: it comes from the buffer size phase.
        ASSERT_NO_FATAL_FAILURE(
            this->prime(this->valid_buffer_size_neither, rocsparse_status_invalid_pointer));
        for(const auto& c : TestFixture::numeric_neither_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            csrgemm_numeric_args<TypeParam> args = this->valid_numeric_neither;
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

    TYPED_TEST_P(CsrgemmReuseBadArg, buffer_size_product_invalid_argument)
    {
        for(const auto& c : TestFixture::buffer_size_product_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            csrgemm_buffer_size_args<TypeParam> args = this->valid_buffer_size_product;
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

    TYPED_TEST_P(CsrgemmReuseBadArg, nnz_product_invalid_argument)
    {
        // The library keeps the kind of product in the info: it comes from the buffer size phase.
        ASSERT_NO_FATAL_FAILURE(
            this->prime(this->valid_buffer_size_product, rocsparse_status_success));
        for(const auto& c : TestFixture::nnz_product_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            csrgemm_nnz_args args = this->valid_nnz_product;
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

    TYPED_TEST_P(CsrgemmReuseBadArg, symbolic_product_invalid_argument)
    {
        // The library keeps the kind of product in the info: it comes from the buffer size phase.
        ASSERT_NO_FATAL_FAILURE(
            this->prime(this->valid_buffer_size_product, rocsparse_status_success));
        for(const auto& c : TestFixture::symbolic_product_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            csrgemm_symbolic_args args = this->valid_symbolic_product;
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

    TYPED_TEST_P(CsrgemmReuseBadArg, numeric_product_invalid_argument)
    {
        // The library keeps the kind of product in the info: it comes from the buffer size phase.
        ASSERT_NO_FATAL_FAILURE(
            this->prime(this->valid_buffer_size_product, rocsparse_status_success));
        for(const auto& c : TestFixture::numeric_product_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            csrgemm_numeric_args<TypeParam> args = this->valid_numeric_product;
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

    TYPED_TEST_P(CsrgemmReuseBadArg, buffer_size_addend_invalid_argument)
    {
        for(const auto& c : TestFixture::buffer_size_addend_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            csrgemm_buffer_size_args<TypeParam> args = this->valid_buffer_size_addend;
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

    TYPED_TEST_P(CsrgemmReuseBadArg, nnz_addend_invalid_argument)
    {
        // The library keeps the kind of product in the info: it comes from the buffer size phase.
        ASSERT_NO_FATAL_FAILURE(
            this->prime(this->valid_buffer_size_addend, rocsparse_status_success));
        for(const auto& c : TestFixture::nnz_addend_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            csrgemm_nnz_args args = this->valid_nnz_addend;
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

    TYPED_TEST_P(CsrgemmReuseBadArg, symbolic_addend_invalid_argument)
    {
        // The library keeps the kind of product in the info: it comes from the buffer size phase.
        ASSERT_NO_FATAL_FAILURE(
            this->prime(this->valid_buffer_size_addend, rocsparse_status_success));
        for(const auto& c : TestFixture::symbolic_addend_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            csrgemm_symbolic_args args = this->valid_symbolic_addend;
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

    TYPED_TEST_P(CsrgemmReuseBadArg, numeric_addend_invalid_argument)
    {
        // The library keeps the kind of product in the info: it comes from the buffer size phase.
        ASSERT_NO_FATAL_FAILURE(
            this->prime(this->valid_buffer_size_addend, rocsparse_status_success));
        for(const auto& c : TestFixture::numeric_addend_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            csrgemm_numeric_args<TypeParam> args = this->valid_numeric_addend;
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

    TYPED_TEST_P(CsrgemmReuseBadArg, buffer_size_both_invalid_argument)
    {
        for(const auto& c : TestFixture::buffer_size_both_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            csrgemm_buffer_size_args<TypeParam> args = this->valid_buffer_size_both;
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

    TYPED_TEST_P(CsrgemmReuseBadArg, nnz_both_invalid_argument)
    {
        // The library keeps the kind of product in the info: it comes from the buffer size phase.
        ASSERT_NO_FATAL_FAILURE(
            this->prime(this->valid_buffer_size_both, rocsparse_status_success));
        for(const auto& c : TestFixture::nnz_both_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            csrgemm_nnz_args args = this->valid_nnz_both;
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

    TYPED_TEST_P(CsrgemmReuseBadArg, symbolic_both_invalid_argument)
    {
        // The library keeps the kind of product in the info: it comes from the buffer size phase.
        ASSERT_NO_FATAL_FAILURE(
            this->prime(this->valid_buffer_size_both, rocsparse_status_success));
        for(const auto& c : TestFixture::symbolic_both_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            csrgemm_symbolic_args args = this->valid_symbolic_both;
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

    TYPED_TEST_P(CsrgemmReuseBadArg, numeric_both_invalid_argument)
    {
        // The library keeps the kind of product in the info: it comes from the buffer size phase.
        ASSERT_NO_FATAL_FAILURE(
            this->prime(this->valid_buffer_size_both, rocsparse_status_success));
        for(const auto& c : TestFixture::numeric_both_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            csrgemm_numeric_args<TypeParam> args = this->valid_numeric_both;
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
    TYPED_TEST_P(CsrgemmReuseBadArg, reject_transposed_operands)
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
            auto a_a    = this->valid_symbolic_both;
            a_a.trans_A = op;
            ASSERT_EQ(a_a.call(), rocsparse_status_not_implemented);
            auto a_b    = this->valid_symbolic_both;
            a_b.trans_B = op;
            ASSERT_EQ(a_b.call(), rocsparse_status_not_implemented);
        }
        for(const rocsparse_operation op :
            {rocsparse_operation_transpose, rocsparse_operation_conjugate_transpose})
        {
            SCOPED_TRACE(::testing::Message() << "operation " << static_cast<int>(op));
            auto a_a    = this->valid_numeric_both;
            a_a.trans_A = op;
            ASSERT_EQ(a_a.call(), rocsparse_status_not_implemented);
            auto a_b    = this->valid_numeric_both;
            a_b.trans_B = op;
            ASSERT_EQ(a_b.call(), rocsparse_status_not_implemented);
        }
    }

    REGISTER_TYPED_TEST_SUITE_P(CsrgemmReuseBadArg,
                                buffer_size_neither_invalid_argument,
                                nnz_neither_invalid_argument,
                                symbolic_neither_invalid_argument,
                                numeric_neither_invalid_argument,
                                buffer_size_product_invalid_argument,
                                nnz_product_invalid_argument,
                                symbolic_product_invalid_argument,
                                numeric_product_invalid_argument,
                                buffer_size_addend_invalid_argument,
                                nnz_addend_invalid_argument,
                                symbolic_addend_invalid_argument,
                                numeric_addend_invalid_argument,
                                buffer_size_both_invalid_argument,
                                nnz_both_invalid_argument,
                                symbolic_both_invalid_argument,
                                numeric_both_invalid_argument,
                                reject_transposed_operands);

    // The pre_checkin prefix is kept from when these tests lived in rocsparse-test,
    // so existing --gtest_filter=*pre_checkin* patterns still select them.
    INSTANTIATE_TYPED_TEST_SUITE_P(pre_checkin,
                                   CsrgemmReuseBadArg,
                                   bad_arg_ut::all_precisions,
                                   bad_arg_ut::precision_name);
}
