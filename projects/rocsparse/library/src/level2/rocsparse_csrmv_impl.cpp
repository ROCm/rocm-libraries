/*! \file */
/* ************************************************************************
 * Copyright (C) 2018-2026 Advanced Micro Devices, Inc. All rights Reserved.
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

#include "internal/level2/rocsparse_csrmv.h"
#include "rocsparse_common.h"
#include "rocsparse_common.hpp"
#include "rocsparse_control.hpp"
#include "rocsparse_utility.hpp"

#include "rocsparse_csrmv.hpp"
#include "rocsparse_csrmv_adaptive.hpp"
#include "rocsparse_csrmv_lrb.hpp"

#include <memory>
#include <type_traits>

template <>
inline bool rocsparse::enum_utils::is_invalid(rocsparse::csrmv_alg value_)
{
    switch(value_)
    {
    case rocsparse::csrmv_alg_default:
    case rocsparse::csrmv_alg_rowsplit:
    case rocsparse::csrmv_alg_adaptive:
    case rocsparse::csrmv_alg_lrb:
    case rocsparse::csrmv_alg_nnzsplit:
    {
        return false;
    }
    }
    return true;
};

template <typename I, typename J>
rocsparse_status rocsparse::csrmv_select_algorithm(rocsparse_handle        handle,
                                                   rocsparse_operation     trans,
                                                   J                       m,
                                                   I                       nnz,
                                                   const I*                csr_row_ptr,
                                                   rocsparse::csrmv_alg*   alg,
                                                   csrmv_partition<I, J>** p_partition)
{
    ROCSPARSE_ROUTINE_TRACE;

    p_partition[0] = nullptr;

    if(*alg != rocsparse::csrmv_alg_default)
    {
        return rocsparse_status_success;
    }

    if(trans != rocsparse_operation_none)
    {
        *alg = rocsparse::csrmv_alg_rowsplit;
        return rocsparse_status_success;
    }

    auto built = std::make_unique<csrmv_partition<I, J>>();
    RETURN_IF_ROCSPARSE_ERROR(built->compute(handle, m, nnz, csr_row_ptr));
    *alg = built->is_poor_fit() ? rocsparse::csrmv_alg_nnzsplit : rocsparse::csrmv_alg_adaptive;
    p_partition[0] = built.release();
    return rocsparse_status_success;
}

template <typename I, typename J, typename A>
rocsparse_status rocsparse::csrmv_analysis_template(rocsparse_handle          handle,
                                                    rocsparse_operation       trans,
                                                    rocsparse::csrmv_alg      alg,
                                                    int64_t                   m_,
                                                    int64_t                   n_,
                                                    int64_t                   nnz_,
                                                    const rocsparse_mat_descr descr,
                                                    const void*               csr_val_,
                                                    const void*               csr_row_ptr_,
                                                    const void*               csr_col_ind_,
                                                    rocsparse_csrmv_info*     p_csrmv_info,
                                                    bool use_starting_block_ids)
{
    ROCSPARSE_ROUTINE_TRACE;

    p_csrmv_info[0] = nullptr;

    const J  m           = static_cast<J>(m_);
    const J  n           = static_cast<J>(n_);
    const I  nnz         = static_cast<I>(nnz_);
    const A* csr_val     = reinterpret_cast<const A*>(csr_val_);
    const I* csr_row_ptr = reinterpret_cast<const I*>(csr_row_ptr_);
    const J* csr_col_ind = reinterpret_cast<const J*>(csr_col_ind_);

    if(m == 0 || n == 0 || nnz == 0)
    {
        // No matrix analysis required as matrix never accessed
        return rocsparse_status_success;
    }

    const bool default_requested = (alg == rocsparse::csrmv_alg_default);

    // A half-precision matrix stays on adaptive. Analysis only knows the matrix
    // type, and only those matrices can have a half-precision y, where nnz-split
    // would add every partial sum with an atomic in that precision.
    if(default_requested && trans == rocsparse_operation_none
       && (std::is_same<A, _Float16>{} || std::is_same<A, rocsparse_bfloat16>{}))
    {
        alg = rocsparse::csrmv_alg_adaptive;
    }

    rocsparse::csrmv_partition<I, J>* partition[1] = {nullptr};
    RETURN_IF_ROCSPARSE_ERROR(
        rocsparse::csrmv_select_algorithm(handle, trans, m, nnz, csr_row_ptr, &alg, partition));
    std::unique_ptr<rocsparse::csrmv_partition<I, J>> partition_owner(partition[0]);

    switch(alg)
    {
    case rocsparse::csrmv_alg_adaptive:
    {
        RETURN_IF_ROCSPARSE_ERROR(
            rocsparse::csrmv_analysis_adaptive_template_dispatch(handle,
                                                                 trans,
                                                                 m,
                                                                 n,
                                                                 nnz,
                                                                 descr,
                                                                 csr_val,
                                                                 csr_row_ptr,
                                                                 csr_col_ind,
                                                                 p_csrmv_info,
                                                                 partition[0]));
        break;
    }

    case rocsparse::csrmv_alg_lrb:
    {
        RETURN_IF_ROCSPARSE_ERROR(rocsparse::csrmv_analysis_lrb_template_dispatch(
            handle, trans, m, n, nnz, descr, csr_val, csr_row_ptr, csr_col_ind, p_csrmv_info));
        break;
    }

    case rocsparse::csrmv_alg_rowsplit:
    {
        break;
    }

    case rocsparse::csrmv_alg_nnzsplit:
    {
        // The host partition already walked the row pointers. Record the longest
        // row on the descriptor nnz-split reads. Explicit nnz-split has no
        // partition and computes the longest row itself.
        rocsparse::csrmv_info_ptr csrmv_info(nullptr,
                                             rocsparse::csrmv_info_stream_deleter{handle->stream});
        if(partition[0] != nullptr)
        {
            csrmv_info.reset(new _rocsparse_csrmv_info());
            csrmv_info->max_nnz_per_row = partition[0]->max_nnz_per_row();
        }
        rocsparse_csrmv_info analysed_info = csrmv_info.get();
        RETURN_IF_ROCSPARSE_ERROR(
            rocsparse::csrmv_analysis_nnzsplit_template_dispatch(handle,
                                                                 trans,
                                                                 m,
                                                                 n,
                                                                 nnz,
                                                                 descr,
                                                                 csr_val,
                                                                 csr_row_ptr,
                                                                 csr_col_ind,
                                                                 &analysed_info,
                                                                 use_starting_block_ids));
        csrmv_info.release();
        p_csrmv_info[0] = analysed_info;
        break;
    }

    case rocsparse::csrmv_alg_default:
    {
        // LCOV_EXCL_START
        // Should never reach here as csrmv_alg_default is dispatched above
        RETURN_IF_ROCSPARSE_ERROR(rocsparse_status_internal_error);
        // LCOV_EXCL_STOP
    }
    }

    // Row-split keeps no descriptor. It has no analysis buffers, and the legacy
    // entry allows a null mat_info only for row-split, so there is nowhere to
    // store one. choose_alg resolves that operation at compute. Adaptive, LRB
    // and nnz-split each create a descriptor.
    if(p_csrmv_info[0] != nullptr)
    {
        p_csrmv_info[0]->analysed_alg = alg;
        if(default_requested && alg != rocsparse::csrmv_alg_rowsplit)
        {
            p_csrmv_info[0]->alg = alg;
        }
    }

    return rocsparse_status_success;
}

template <typename T, typename I, typename J, typename A, typename X, typename Y>
rocsparse_status rocsparse::csrmv_template(rocsparse_handle          handle,
                                           rocsparse_operation       trans,
                                           rocsparse::csrmv_alg      alg,
                                           int64_t                   m_,
                                           int64_t                   n_,
                                           int64_t                   nnz_,
                                           const void*               alpha_device_host_,
                                           const rocsparse_mat_descr descr,
                                           const void*               csr_val_,
                                           const void*               csr_row_ptr_begin_,
                                           const void*               csr_row_ptr_end_,
                                           const void*               csr_col_ind_,
                                           rocsparse_csrmv_info      csrmv_info,
                                           const void*               x_,
                                           const void*               beta_device_host_,
                                           void*                     y_,
                                           bool                      force_conj,
                                           bool                      fallback_algorithm)
{
    return rocsparse::csrmv_template<T, I, J, A, X, Y>(handle,
                                                       trans,
                                                       alg,
                                                       m_,
                                                       n_,
                                                       nnz_,
                                                       alpha_device_host_,
                                                       descr,
                                                       csr_val_,
                                                       csr_row_ptr_begin_,
                                                       csr_row_ptr_end_,
                                                       csr_col_ind_,
                                                       csrmv_info,
                                                       x_,
                                                       beta_device_host_,
                                                       y_,
                                                       0,
                                                       nullptr,
                                                       nullptr,
                                                       force_conj,
                                                       fallback_algorithm);
}

template <typename T, typename I, typename J, typename A, typename X, typename Y>
rocsparse_status rocsparse::csrmv_template(rocsparse_handle             handle,
                                           rocsparse_operation          trans,
                                           rocsparse::csrmv_alg         alg,
                                           int64_t                      m_,
                                           int64_t                      n_,
                                           int64_t                      nnz_,
                                           const void*                  alpha_device_host_,
                                           const rocsparse_mat_descr    descr,
                                           const void*                  csr_val_,
                                           const void*                  csr_row_ptr_begin_,
                                           const void*                  csr_row_ptr_end_,
                                           const void*                  csr_col_ind_,
                                           rocsparse_csrmv_info         csrmv_info,
                                           const void*                  x_,
                                           const void*                  beta_device_host_,
                                           void*                        y_,
                                           rocsparse_int                num_extra,
                                           rocsparse_const_dnvec_descr  gamma_vec,
                                           rocsparse_const_dnvec_descr* z_vecs,
                                           bool                         force_conj,
                                           bool                         fallback_algorithm)
{
    ROCSPARSE_ROUTINE_TRACE;

    const J  m                 = static_cast<J>(m_);
    const J  n                 = static_cast<J>(n_);
    const I  nnz               = static_cast<I>(nnz_);
    const T* alpha_device_host = reinterpret_cast<const T*>(alpha_device_host_);
    const T* beta_device_host  = reinterpret_cast<const T*>(beta_device_host_);
    const A* csr_val           = reinterpret_cast<const A*>(csr_val_);
    const I* csr_row_ptr_begin = reinterpret_cast<const I*>(csr_row_ptr_begin_);
    const I* csr_row_ptr_end   = reinterpret_cast<const I*>(csr_row_ptr_end_);
    const J* csr_col_ind       = reinterpret_cast<const J*>(csr_col_ind_);
    const X* x                 = reinterpret_cast<const X*>(x_);
    Y*       y                 = reinterpret_cast<Y*>(y_);

    const rocsparse_int ysize = (trans == rocsparse_operation_none) ? m : n;

    if(alg == rocsparse::csrmv_alg_default)
    {
        alg = _rocsparse_csrmv_info::choose_alg(csrmv_info, trans);
    }

    if((alg != rocsparse::csrmv_alg_rowsplit) && (csrmv_info != nullptr)
       && (csrmv_info->analysed_alg != alg))
    {
        RETURN_WITH_MESSAGE_IF_ROCSPARSE_ERROR(
            rocsparse_status_invalid_value,
            "the csrmv analysis stored in the descriptor was computed for a different algorithm");
    }

    // Another quick return.
    if(m == 0 || n == 0 || nnz == 0)
    {
        if(num_extra == 0)
        {
            // matrix never accessed however still need to update y vector
            RETURN_IF_ROCSPARSE_ERROR(rocsparse::scale_array(handle, ysize, beta_device_host, y));
        }
        else
        {
            // Extract gamma arrays and z vectors for batched operation
            using Z                      = Y;
            T*        gamma_device_array = nullptr;
            const Z** z_array            = nullptr;

            size_t buffer_size = num_extra * sizeof(T) + num_extra * sizeof(const Z*);

            bool  temp_alloc       = false;
            void* temp_storage_ptr = nullptr;
            if(handle->buffer_size >= buffer_size)
            {
                temp_storage_ptr = handle->buffer;
                temp_alloc       = false;
            }
            else
            {
                RETURN_IF_HIP_ERROR(
                    rocsparse_hipMallocAsync(&temp_storage_ptr, buffer_size, handle->stream));
                temp_alloc = true;
            }

            gamma_device_array = reinterpret_cast<T*>(temp_storage_ptr);
            z_array = reinterpret_cast<const Z**>(reinterpret_cast<char*>(temp_storage_ptr)
                                                  + num_extra * sizeof(T));

            // Fill the preallocated buffers
            RETURN_IF_ROCSPARSE_ERROR(rocsparse::csrmv_extract_gamma_and_z_arrays(
                handle, num_extra, gamma_vec, z_vecs, gamma_device_array, z_array));

            // matrix never accessed however still need to update y vector
            RETURN_IF_ROCSPARSE_ERROR(rocsparse::axpby_array_batched(
                handle, ysize, num_extra, gamma_device_array, z_array, beta_device_host, y));

            if(temp_alloc)
            {
                RETURN_IF_HIP_ERROR(rocsparse_hipFreeAsync(temp_storage_ptr, handle->stream));
            }
        }

        return rocsparse_status_success;
    }

    if(handle->pointer_mode == rocsparse_pointer_mode_host
       && *alpha_device_host == static_cast<T>(0) && *beta_device_host == static_cast<T>(1))
    {
        if(num_extra == 0)
        {
            return rocsparse_status_success;
        }
        else
        {
            bool all_gamma_zero = true;
            for(rocsparse_int i = 0; i < num_extra; ++i)
            {
                if(reinterpret_cast<const T*>(gamma_vec->const_values)[i] != static_cast<T>(0))
                {
                    all_gamma_zero = false;
                    break;
                }
            }

            if(all_gamma_zero)
            {
                return rocsparse_status_success;
            }
        }
    }

    if(fallback_algorithm)
    {
        if((alg != rocsparse::csrmv_alg_rowsplit) && (csrmv_info == nullptr))
        {
            ROCSPARSE_WARNING_MESSAGE("The csmrv routine will use the ROWSPLIT algorithm since no "
                                      "prior analysis has been executed");
            alg = rocsparse::csrmv_alg_rowsplit;
        }
        else if((alg != rocsparse::csrmv_alg_rowsplit && alg != rocsparse::csrmv_alg_nnzsplit)
                && (trans != rocsparse_operation_none))
        {
            ROCSPARSE_WARNING_MESSAGE(
                "The csmrv routine will use the ROWSPLIT algorithm since no other algorithm "
                "support transpose or conjugate transpose operation");
            alg = rocsparse::csrmv_alg_rowsplit;
        }
        else if((alg == rocsparse::csrmv_alg_lrb)
                && (descr->type == rocsparse_matrix_type_symmetric))
        {
            ROCSPARSE_WARNING_MESSAGE("The csmrv routine will use the ROWSPLIT algorithm since the "
                                      "LRB algorithm does not support symmetric matrices");
            alg = rocsparse::csrmv_alg_rowsplit;
        }
    }

    switch(alg)
    {
    case rocsparse::csrmv_alg_rowsplit:
    {
        RETURN_IF_ROCSPARSE_ERROR(rocsparse::csrmv_rowsplit_template_dispatch(handle,
                                                                              trans,
                                                                              m,
                                                                              n,
                                                                              nnz,
                                                                              alpha_device_host,
                                                                              descr,
                                                                              csr_val,
                                                                              csr_row_ptr_begin,
                                                                              csr_row_ptr_end,
                                                                              csr_col_ind,
                                                                              x,
                                                                              beta_device_host,
                                                                              y,
                                                                              num_extra,
                                                                              gamma_vec,
                                                                              z_vecs,
                                                                              force_conj));

        return rocsparse_status_success;
    }

    case rocsparse::csrmv_alg_adaptive:
    {
        //
        // Rows must be stored contiguously.
        //
        if((csr_row_ptr_begin + 1) != csr_row_ptr_end)
        {
            // LCOV_EXCL_START
            RETURN_WITH_MESSAGE_IF_ROCSPARSE_ERROR(
                rocsparse_status_internal_error, "csrmv adaptive algorithm does not support CSR4");
            // LCOV_EXCL_STOP
        }
        RETURN_IF_ROCSPARSE_ERROR(rocsparse::csrmv_adaptive_template_dispatch(handle,
                                                                              trans,
                                                                              m,
                                                                              n,
                                                                              nnz,
                                                                              alpha_device_host,
                                                                              descr,
                                                                              csr_val,
                                                                              csr_row_ptr_begin,
                                                                              csr_col_ind,
                                                                              csrmv_info,
                                                                              x,
                                                                              beta_device_host,
                                                                              y,
                                                                              num_extra,
                                                                              gamma_vec,
                                                                              z_vecs,
                                                                              force_conj));

        return rocsparse_status_success;
    }

    case rocsparse::csrmv_alg_lrb:
    {
        //
        // Rows must be stored contiguously.
        //
        if((csr_row_ptr_begin + 1) != csr_row_ptr_end)
        {
            // LCOV_EXCL_START
            RETURN_WITH_MESSAGE_IF_ROCSPARSE_ERROR(rocsparse_status_internal_error,
                                                   "csrmv lrb algorithm does not support CSR4");
            // LCOV_EXCL_STOP
        }
        RETURN_IF_ROCSPARSE_ERROR(rocsparse::csrmv_lrb_template_dispatch(handle,
                                                                         trans,
                                                                         m,
                                                                         n,
                                                                         nnz,
                                                                         alpha_device_host,
                                                                         descr,
                                                                         csr_val,
                                                                         csr_row_ptr_begin,
                                                                         csr_col_ind,
                                                                         csrmv_info,
                                                                         x,
                                                                         beta_device_host,
                                                                         y,
                                                                         num_extra,
                                                                         gamma_vec,
                                                                         z_vecs,
                                                                         force_conj));

        return rocsparse_status_success;
    }

    case rocsparse::csrmv_alg_nnzsplit:
    {
        //
        // Rows must be stored contiguously.
        //
        if((csr_row_ptr_begin + 1) != csr_row_ptr_end)
        {
            // LCOV_EXCL_START
            RETURN_WITH_MESSAGE_IF_ROCSPARSE_ERROR(
                rocsparse_status_internal_error, "csrmv nnzsplit algorithm does not support CSR4");
            // LCOV_EXCL_STOP
        }
        RETURN_IF_ROCSPARSE_ERROR(rocsparse::csrmv_nnzsplit_template_dispatch(handle,
                                                                              trans,
                                                                              m,
                                                                              n,
                                                                              nnz,
                                                                              alpha_device_host,
                                                                              descr,
                                                                              csr_val,
                                                                              csr_row_ptr_begin,
                                                                              csr_col_ind,
                                                                              csrmv_info,
                                                                              x,
                                                                              beta_device_host,
                                                                              y,
                                                                              num_extra,
                                                                              gamma_vec,
                                                                              z_vecs,
                                                                              force_conj));

        return rocsparse_status_success;
    }

    case rocsparse::csrmv_alg_default:
    {
        // LCOV_EXCL_START
        // Should never reach here as csrmv_alg_default is dispatched above
        RETURN_IF_ROCSPARSE_ERROR(rocsparse_status_internal_error);
        // LCOV_EXCL_STOP
    }
    }
}

template <typename I, typename J, typename A>
static rocsparse_status rocsparse_csrmv_analysis_impl(rocsparse_handle          handle,
                                                      rocsparse_operation       trans,
                                                      J                         m,
                                                      J                         n,
                                                      I                         nnz,
                                                      const rocsparse_mat_descr descr,
                                                      const A*                  csr_val,
                                                      const I*                  csr_row_ptr,
                                                      const J*                  csr_col_ind,
                                                      rocsparse_mat_info        info)
{
    // Check for valid handle and matrix descriptor
    ROCSPARSE_CHECKARG_HANDLE(0, handle);
    ROCSPARSE_CHECKARG_POINTER(5, descr);
    ROCSPARSE_CHECKARG_POINTER(9, info);

    // Logging
    rocsparse::log_trace(handle,
                         "rocsparse_csrmv_analysis",
                         trans,
                         m,
                         n,
                         nnz,
                         (const void*&)descr,
                         (const void*&)csr_val,
                         (const void*&)csr_row_ptr,
                         (const void*&)csr_col_ind,
                         (const void*&)info);

    ROCSPARSE_CHECKARG_ENUM(1, trans);

    // Check matrix type
    ROCSPARSE_CHECKARG(5,
                       descr,
                       (descr->type != rocsparse_matrix_type_general
                        && descr->type != rocsparse_matrix_type_triangular
                        && descr->type != rocsparse_matrix_type_symmetric),
                       rocsparse_status_not_implemented);

    ROCSPARSE_CHECKARG(5,
                       descr,
                       ((descr->type == rocsparse_matrix_type_symmetric
                         || descr->type == rocsparse_matrix_type_triangular)
                        && (m != n)),
                       rocsparse_status_invalid_size);

    // Check matrix sorting mode
    ROCSPARSE_CHECKARG(5,
                       descr,
                       (descr->storage_mode != rocsparse_storage_mode_sorted),
                       rocsparse_status_requires_sorted_storage);

    // Check sizes
    ROCSPARSE_CHECKARG_SIZE(2, m);
    ROCSPARSE_CHECKARG_SIZE(3, n);
    ROCSPARSE_CHECKARG_SIZE(4, nnz);

    // Another quick return.
    if(m == 0 || n == 0 || nnz == 0)
    {
        // No matrix analysis required as matrix never accessed
        return rocsparse_status_success;
    }

    // Check pointer arguments
    ROCSPARSE_CHECKARG_ARRAY(7, m, csr_row_ptr);

    // value arrays and column indices arrays must both be null (zero matrix) or both not null
    ROCSPARSE_CHECKARG_ARRAY(6, nnz, csr_val);
    ROCSPARSE_CHECKARG_ARRAY(8, nnz, csr_col_ind);

    rocsparse_csrmv_info csrmv_info = (info != nullptr) ? info->get_csrmv_info() : nullptr;

    if(csrmv_info != nullptr)
    {
        delete csrmv_info;
        info->set_csrmv_info(nullptr);
        csrmv_info = nullptr;
    }

    const bool choose_rowsplit = (info == nullptr);

    const rocsparse::csrmv_alg alg_to_apply
        = choose_rowsplit ? rocsparse::csrmv_alg_rowsplit : rocsparse::csrmv_alg_adaptive;

    RETURN_IF_ROCSPARSE_ERROR((rocsparse::csrmv_analysis_template<I, J, A>(handle,
                                                                           trans,
                                                                           alg_to_apply,
                                                                           m,
                                                                           n,
                                                                           nnz,
                                                                           descr,
                                                                           csr_val,
                                                                           csr_row_ptr,
                                                                           csr_col_ind,
                                                                           &csrmv_info)));

    if(info != nullptr)
    {
        info->set_csrmv_info(csrmv_info);
    }
    else if(csrmv_info != nullptr)
    {
        RETURN_IF_ROCSPARSE_ERROR(rocsparse_status_internal_error);
    }

    return rocsparse_status_success;
}

template <typename T, typename I, typename J, typename A, typename X, typename Y>
static rocsparse_status rocsparse_csrmv_impl(rocsparse_handle          handle,
                                             rocsparse_operation       trans,
                                             J                         m,
                                             J                         n,
                                             I                         nnz,
                                             const T*                  alpha_device_host,
                                             const rocsparse_mat_descr descr,
                                             const A*                  csr_val,
                                             const I*                  csr_row_ptr,
                                             const J*                  csr_col_ind,
                                             rocsparse_mat_info        info,
                                             const X*                  x,
                                             const T*                  beta_device_host,
                                             Y*                        y)
{
    // Check for valid handle and matrix descriptor
    ROCSPARSE_CHECKARG_HANDLE(0, handle);

    // Logging
    rocsparse::log_trace(handle,
                         rocsparse::replaceX<T>("rocsparse_Xcsrmv"),
                         trans,
                         m,
                         n,
                         nnz,
                         LOG_TRACE_SCALAR_VALUE(handle, alpha_device_host),
                         (const void*&)descr,
                         (const void*&)csr_val,
                         (const void*&)csr_row_ptr,
                         (const void*&)csr_col_ind,
                         (const void*&)x,
                         LOG_TRACE_SCALAR_VALUE(handle, beta_device_host),
                         (const void*&)y);

    ROCSPARSE_CHECKARG_ENUM(1, trans);
    ROCSPARSE_CHECKARG_SIZE(2, m);
    ROCSPARSE_CHECKARG_SIZE(3, n);
    ROCSPARSE_CHECKARG_SIZE(4, nnz);
    ROCSPARSE_CHECKARG_POINTER(5, alpha_device_host);
    ROCSPARSE_CHECKARG_POINTER(6, descr);
    ROCSPARSE_CHECKARG(6,
                       descr,
                       (descr->type != rocsparse_matrix_type_general
                        && descr->type != rocsparse_matrix_type_triangular
                        && descr->type != rocsparse_matrix_type_symmetric),
                       rocsparse_status_not_implemented);
    ROCSPARSE_CHECKARG(6,
                       descr,
                       (descr->type == rocsparse_matrix_type_symmetric
                        || descr->type == rocsparse_matrix_type_triangular)
                           && (m != n),
                       rocsparse_status_invalid_size);
    ROCSPARSE_CHECKARG(6,
                       descr,
                       (descr->storage_mode != rocsparse_storage_mode_sorted),
                       rocsparse_status_requires_sorted_storage);

    ROCSPARSE_CHECKARG_ARRAY(7, nnz, csr_val);
    ROCSPARSE_CHECKARG_ARRAY(8, m, csr_row_ptr);
    ROCSPARSE_CHECKARG_ARRAY(9, nnz, csr_col_ind);

    const rocsparse_int xsize = (trans == rocsparse_operation_none) ? n : m;
    const rocsparse_int ysize = (trans == rocsparse_operation_none) ? m : n;

    ROCSPARSE_CHECKARG_ARRAY(11, xsize, x);
    ROCSPARSE_CHECKARG_POINTER(12, beta_device_host);
    ROCSPARSE_CHECKARG_ARRAY(13, ysize, y);

    rocsparse_csrmv_info csrmv_info = (info != nullptr) ? info->get_csrmv_info() : nullptr;

    const bool choose_rowsplit = (info == nullptr);

    const rocsparse::csrmv_alg alg_to_apply
        = choose_rowsplit ? rocsparse::csrmv_alg_rowsplit : rocsparse::csrmv_alg_adaptive;

    static constexpr bool fallback_algorithm = true;
    static constexpr bool force_conj         = false;

    RETURN_IF_ROCSPARSE_ERROR((rocsparse::csrmv_template<T, I, J, A, X, Y>(handle,
                                                                           trans,
                                                                           alg_to_apply,
                                                                           m,
                                                                           n,
                                                                           nnz,
                                                                           alpha_device_host,
                                                                           descr,
                                                                           csr_val,
                                                                           csr_row_ptr,
                                                                           csr_row_ptr + 1,
                                                                           csr_col_ind,
                                                                           csrmv_info,
                                                                           x,
                                                                           beta_device_host,
                                                                           y,
                                                                           force_conj,
                                                                           fallback_algorithm)));
    return rocsparse_status_success;
}

#define INSTANTIATE(T, I, J)                                               \
    template rocsparse_status rocsparse::csrmv_analysis_template<I, J, T>( \
        rocsparse_handle,                                                  \
        rocsparse_operation,                                               \
        rocsparse::csrmv_alg,                                              \
        int64_t,                                                           \
        int64_t,                                                           \
        int64_t,                                                           \
        const rocsparse_mat_descr,                                         \
        const void*,                                                       \
        const void*,                                                       \
        const void*,                                                       \
        rocsparse_csrmv_info*,                                             \
        bool);                                                             \
    template rocsparse_status rocsparse::csrmv_template<T, I, J, T, T, T>( \
        rocsparse_handle,                                                  \
        rocsparse_operation,                                               \
        rocsparse::csrmv_alg,                                              \
        int64_t,                                                           \
        int64_t,                                                           \
        int64_t,                                                           \
        const void*,                                                       \
        const rocsparse_mat_descr,                                         \
        const void*,                                                       \
        const void*,                                                       \
        const void*,                                                       \
        const void*,                                                       \
        rocsparse_csrmv_info,                                              \
        const void*,                                                       \
        const void*,                                                       \
        void*,                                                             \
        bool,                                                              \
        bool);                                                             \
    template rocsparse_status rocsparse::csrmv_template<T, I, J, T, T, T>( \
        rocsparse_handle,                                                  \
        rocsparse_operation,                                               \
        rocsparse::csrmv_alg,                                              \
        int64_t,                                                           \
        int64_t,                                                           \
        int64_t,                                                           \
        const void*,                                                       \
        const rocsparse_mat_descr,                                         \
        const void*,                                                       \
        const void*,                                                       \
        const void*,                                                       \
        const void*,                                                       \
        rocsparse_csrmv_info,                                              \
        const void*,                                                       \
        const void*,                                                       \
        void*,                                                             \
        rocsparse_int,                                                     \
        rocsparse_const_dnvec_descr,                                       \
        rocsparse_const_dnvec_descr*,                                      \
        bool,                                                              \
        bool);

INSTANTIATE(float, int32_t, int32_t);
INSTANTIATE(float, int64_t, int32_t);
INSTANTIATE(float, int64_t, int64_t);
INSTANTIATE(double, int32_t, int32_t);
INSTANTIATE(double, int64_t, int32_t);
INSTANTIATE(double, int64_t, int64_t);
INSTANTIATE(rocsparse_float_complex, int32_t, int32_t);
INSTANTIATE(rocsparse_float_complex, int64_t, int32_t);
INSTANTIATE(rocsparse_float_complex, int64_t, int64_t);
INSTANTIATE(rocsparse_double_complex, int32_t, int32_t);
INSTANTIATE(rocsparse_double_complex, int64_t, int32_t);
INSTANTIATE(rocsparse_double_complex, int64_t, int64_t);
#undef INSTANTIATE

#define INSTANTIATE_MIXED_ANALYSIS(I, J, A)                                \
    template rocsparse_status rocsparse::csrmv_analysis_template<I, J, A>( \
        rocsparse_handle,                                                  \
        rocsparse_operation,                                               \
        rocsparse::csrmv_alg,                                              \
        int64_t,                                                           \
        int64_t,                                                           \
        int64_t,                                                           \
        const rocsparse_mat_descr,                                         \
        const void*,                                                       \
        const void*,                                                       \
        const void*,                                                       \
        rocsparse_csrmv_info*,                                             \
        bool)

INSTANTIATE_MIXED_ANALYSIS(int32_t, int32_t, int8_t);
INSTANTIATE_MIXED_ANALYSIS(int64_t, int32_t, int8_t);
INSTANTIATE_MIXED_ANALYSIS(int64_t, int64_t, int8_t);
INSTANTIATE_MIXED_ANALYSIS(int32_t, int32_t, _Float16);
INSTANTIATE_MIXED_ANALYSIS(int64_t, int32_t, _Float16);
INSTANTIATE_MIXED_ANALYSIS(int64_t, int64_t, _Float16);
INSTANTIATE_MIXED_ANALYSIS(int32_t, int32_t, rocsparse_bfloat16);
INSTANTIATE_MIXED_ANALYSIS(int64_t, int32_t, rocsparse_bfloat16);
INSTANTIATE_MIXED_ANALYSIS(int64_t, int64_t, rocsparse_bfloat16);
#undef INSTANTIATE_MIXED_ANALYSIS

#define INSTANTIATE_MIXED(T, I, J, A, X, Y)                                \
    template rocsparse_status rocsparse::csrmv_template<T, I, J, A, X, Y>( \
        rocsparse_handle,                                                  \
        rocsparse_operation,                                               \
        rocsparse::csrmv_alg,                                              \
        int64_t,                                                           \
        int64_t,                                                           \
        int64_t,                                                           \
        const void*,                                                       \
        const rocsparse_mat_descr,                                         \
        const void*,                                                       \
        const void*,                                                       \
        const void*,                                                       \
        const void*,                                                       \
        rocsparse_csrmv_info,                                              \
        const void*,                                                       \
        const void*,                                                       \
        void*,                                                             \
        bool,                                                              \
        bool);                                                             \
    template rocsparse_status rocsparse::csrmv_template<T, I, J, A, X, Y>( \
        rocsparse_handle,                                                  \
        rocsparse_operation,                                               \
        rocsparse::csrmv_alg,                                              \
        int64_t,                                                           \
        int64_t,                                                           \
        int64_t,                                                           \
        const void*,                                                       \
        const rocsparse_mat_descr,                                         \
        const void*,                                                       \
        const void*,                                                       \
        const void*,                                                       \
        const void*,                                                       \
        rocsparse_csrmv_info,                                              \
        const void*,                                                       \
        const void*,                                                       \
        void*,                                                             \
        rocsparse_int,                                                     \
        rocsparse_const_dnvec_descr,                                       \
        rocsparse_const_dnvec_descr*,                                      \
        bool,                                                              \
        bool);

INSTANTIATE_MIXED(int32_t, int32_t, int32_t, int8_t, int8_t, int32_t);
INSTANTIATE_MIXED(int32_t, int64_t, int32_t, int8_t, int8_t, int32_t);
INSTANTIATE_MIXED(int32_t, int64_t, int64_t, int8_t, int8_t, int32_t);
INSTANTIATE_MIXED(float, int32_t, int32_t, int8_t, int8_t, float);
INSTANTIATE_MIXED(float, int64_t, int32_t, int8_t, int8_t, float);
INSTANTIATE_MIXED(float, int64_t, int64_t, int8_t, int8_t, float);
INSTANTIATE_MIXED(float, int32_t, int32_t, _Float16, _Float16, float);
INSTANTIATE_MIXED(float, int64_t, int32_t, _Float16, _Float16, float);
INSTANTIATE_MIXED(float, int64_t, int64_t, _Float16, _Float16, float);
INSTANTIATE_MIXED(float, int32_t, int32_t, _Float16, _Float16, _Float16);
INSTANTIATE_MIXED(float, int64_t, int32_t, _Float16, _Float16, _Float16);
INSTANTIATE_MIXED(float, int64_t, int64_t, _Float16, _Float16, _Float16);
INSTANTIATE_MIXED(float, int32_t, int32_t, rocsparse_bfloat16, rocsparse_bfloat16, float);
INSTANTIATE_MIXED(float, int64_t, int32_t, rocsparse_bfloat16, rocsparse_bfloat16, float);
INSTANTIATE_MIXED(float, int64_t, int64_t, rocsparse_bfloat16, rocsparse_bfloat16, float);
INSTANTIATE_MIXED(
    float, int32_t, int32_t, rocsparse_bfloat16, rocsparse_bfloat16, rocsparse_bfloat16);
INSTANTIATE_MIXED(
    float, int64_t, int32_t, rocsparse_bfloat16, rocsparse_bfloat16, rocsparse_bfloat16);
INSTANTIATE_MIXED(
    float, int64_t, int64_t, rocsparse_bfloat16, rocsparse_bfloat16, rocsparse_bfloat16);
INSTANTIATE_MIXED(rocsparse_float_complex,
                  int32_t,
                  int32_t,
                  float,
                  rocsparse_float_complex,
                  rocsparse_float_complex);
INSTANTIATE_MIXED(rocsparse_float_complex,
                  int64_t,
                  int32_t,
                  float,
                  rocsparse_float_complex,
                  rocsparse_float_complex);
INSTANTIATE_MIXED(rocsparse_float_complex,
                  int64_t,
                  int64_t,
                  float,
                  rocsparse_float_complex,
                  rocsparse_float_complex);

INSTANTIATE_MIXED(double, int32_t, int32_t, float, double, double);
INSTANTIATE_MIXED(double, int64_t, int32_t, float, double, double);
INSTANTIATE_MIXED(double, int64_t, int64_t, float, double, double);

INSTANTIATE_MIXED(rocsparse_double_complex,
                  int32_t,
                  int32_t,
                  double,
                  rocsparse_double_complex,
                  rocsparse_double_complex);
INSTANTIATE_MIXED(rocsparse_double_complex,
                  int64_t,
                  int32_t,
                  double,
                  rocsparse_double_complex,
                  rocsparse_double_complex);
INSTANTIATE_MIXED(rocsparse_double_complex,
                  int64_t,
                  int64_t,
                  double,
                  rocsparse_double_complex,
                  rocsparse_double_complex);

INSTANTIATE_MIXED(rocsparse_double_complex,
                  int32_t,
                  int32_t,
                  rocsparse_float_complex,
                  rocsparse_double_complex,
                  rocsparse_double_complex);
INSTANTIATE_MIXED(rocsparse_double_complex,
                  int64_t,
                  int32_t,
                  rocsparse_float_complex,
                  rocsparse_double_complex,
                  rocsparse_double_complex);
INSTANTIATE_MIXED(rocsparse_double_complex,
                  int64_t,
                  int64_t,
                  rocsparse_float_complex,
                  rocsparse_double_complex,
                  rocsparse_double_complex);

#undef INSTANTIATE_MIXED

/*
 * ===========================================================================
 *    C wrapper
 * ===========================================================================
 */

//
// rocsparse_xcsrmv_analysis
//
#define C_IMPL(NAME, T)                                                                 \
    extern "C" rocsparse_status NAME(rocsparse_handle          handle,                  \
                                     rocsparse_operation       trans,                   \
                                     rocsparse_int             m,                       \
                                     rocsparse_int             n,                       \
                                     rocsparse_int             nnz,                     \
                                     const rocsparse_mat_descr descr,                   \
                                     const T*                  csr_val,                 \
                                     const rocsparse_int*      csr_row_ptr,             \
                                     const rocsparse_int*      csr_col_ind,             \
                                     rocsparse_mat_info        info)                    \
    try                                                                                 \
    {                                                                                   \
        RETURN_IF_ROCSPARSE_ERROR(rocsparse_csrmv_analysis_impl(                        \
            handle, trans, m, n, nnz, descr, csr_val, csr_row_ptr, csr_col_ind, info)); \
        return rocsparse_status_success;                                                \
    }                                                                                   \
    catch(...)                                                                          \
    {                                                                                   \
        RETURN_ROCSPARSE_EXCEPTION();                                                   \
    }

C_IMPL(rocsparse_scsrmv_analysis, float);
C_IMPL(rocsparse_dcsrmv_analysis, double);
C_IMPL(rocsparse_ccsrmv_analysis, rocsparse_float_complex);
C_IMPL(rocsparse_zcsrmv_analysis, rocsparse_double_complex);

#undef C_IMPL

//
// rocsparse_xcsrmv
//
#define C_IMPL(NAME, T)                                                     \
    extern "C" rocsparse_status NAME(rocsparse_handle          handle,      \
                                     rocsparse_operation       trans,       \
                                     rocsparse_int             m,           \
                                     rocsparse_int             n,           \
                                     rocsparse_int             nnz,         \
                                     const T*                  alpha,       \
                                     const rocsparse_mat_descr descr,       \
                                     const T*                  csr_val,     \
                                     const rocsparse_int*      csr_row_ptr, \
                                     const rocsparse_int*      csr_col_ind, \
                                     rocsparse_mat_info        info,        \
                                     const T*                  x,           \
                                     const T*                  beta,        \
                                     T*                        y)           \
    try                                                                     \
    {                                                                       \
        RETURN_IF_ROCSPARSE_ERROR(rocsparse_csrmv_impl(handle,              \
                                                       trans,               \
                                                       m,                   \
                                                       n,                   \
                                                       nnz,                 \
                                                       alpha,               \
                                                       descr,               \
                                                       csr_val,             \
                                                       csr_row_ptr,         \
                                                       csr_col_ind,         \
                                                       info,                \
                                                       x,                   \
                                                       beta,                \
                                                       y));                 \
        return rocsparse_status_success;                                    \
    }                                                                       \
    catch(...)                                                              \
    {                                                                       \
        RETURN_ROCSPARSE_EXCEPTION();                                       \
    }

C_IMPL(rocsparse_scsrmv, float);
C_IMPL(rocsparse_dcsrmv, double);
C_IMPL(rocsparse_ccsrmv, rocsparse_float_complex);
C_IMPL(rocsparse_zcsrmv, rocsparse_double_complex);
#undef C_IMPL

extern "C" rocsparse_status rocsparse_csrmv_clear(rocsparse_handle handle, rocsparse_mat_info info)
try
{
    // Check for valid handle and matrix descriptor
    ROCSPARSE_CHECKARG_HANDLE(0, handle);
    ROCSPARSE_CHECKARG_POINTER(1, info);

    // Logging
    rocsparse::log_trace(handle, "rocsparse_csrmv_clear", (const void*&)info);

    // Destroy csrmv info struct
    rocsparse_csrmv_info csrmv_info = info->get_csrmv_info();

    if(csrmv_info != nullptr)
    {
        delete csrmv_info;
        info->set_csrmv_info(nullptr);
    }

    return rocsparse_status_success;
    // LCOV_EXCL_START
}
catch(...)
{
    RETURN_ROCSPARSE_EXCEPTION();
}
// LCOV_EXCL_STOP
