/*! \file */
/* ************************************************************************
 * Copyright (C) 2020-2026 Advanced Micro Devices, Inc. All rights Reserved.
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

#include "internal/level2/rocsparse_bsrsv.h"
#include "rocsparse_bsrsv.hpp"

#include "rocsparse_common.hpp"
#include "rocsparse_control.hpp"
#include "rocsparse_grid.hpp"
#include "rocsparse_utility.hpp"

#include "../level2/rocsparse_csrsv.hpp"

namespace rocsparse
{
    // atomic_min of row + idx_base over the block rows whose diagonal block the
    // analysis did not find, which it marks with -1 in diag_ind.
    template <uint32_t BLOCKSIZE, typename I, typename J>
    ROCSPARSE_KERNEL(BLOCKSIZE)
    void bsrsv_structural_zero_pivot_kernel(int64_t m,
                                            const I* __restrict__ diag_ind,
                                            J*                   zero_pivot,
                                            rocsparse_index_base idx_base)
    {
        const int64_t step = static_cast<int64_t>(hipGridDim_x) * BLOCKSIZE;
        for(int64_t row = static_cast<int64_t>(hipBlockIdx_x) * BLOCKSIZE + hipThreadIdx_x; row < m;
            row += step)
        {
            if(diag_ind[row] == -1)
            {
                rocsparse::atomic_min(zero_pivot, static_cast<J>(row + idx_base));
            }
        }
    }

    // Sets the zero pivot of bsrsv_info, as type J, to the structural zeros of
    // trm under the diag type of descr. A unit diagonal has none.
    template <typename I, typename J>
    static rocsparse_status bsrsv_rebuild_zero_pivot_async(rocsparse_handle             handle,
                                                           const rocsparse_mat_descr    descr,
                                                           const rocsparse::trm_info_t* trm,
                                                           rocsparse_bsrsv_info         bsrsv_info)
    {
        RETURN_IF_ROCSPARSE_ERROR(bsrsv_info->drop_zero_pivot_unless_indextype_async(
            rocsparse::get_indextype<J>(), handle->stream));
        RETURN_IF_ROCSPARSE_ERROR(
            bsrsv_info->create_zero_pivot_async(rocsparse::get_indextype<J>(), handle->stream));

        RETURN_IF_ROCSPARSE_ERROR((rocsparse::bsrsv_structural_zero_pivot_async<I, J>(
            handle, descr, trm, static_cast<J*>(bsrsv_info->get_position()))));
        return rocsparse_status_success;
    }
}

template <typename I, typename J>
rocsparse_status rocsparse::bsrsv_structural_zero_pivot_async(rocsparse_handle          handle,
                                                              const rocsparse_mat_descr descr,
                                                              const trm_info_t*         trm,
                                                              J*                        zero_pivot)
{
    const int64_t m = trm->get_m();
    if(descr->diag_type == rocsparse_diag_type_non_unit && m > 0)
    {
        static constexpr uint32_t block_size = 256;
        RETURN_IF_HIPLAUNCHKERNELGGL_ERROR(
            (rocsparse::bsrsv_structural_zero_pivot_kernel<block_size, I, J>),
            dim3(rocsparse::get_grid_size_x(handle, (m - 1) / block_size + 1, block_size)),
            dim3(block_size),
            0,
            handle->stream,
            m,
            static_cast<const I*>(trm->get_diag_ind()),
            zero_pivot,
            descr->base);
    }
    return rocsparse_status_success;
}

#define ROCSPARSE_BSRSV_STRUCTURAL_ZERO_PIVOT_INST(I, J)                          \
    template rocsparse_status rocsparse::bsrsv_structural_zero_pivot_async<I, J>( \
        rocsparse_handle, const rocsparse_mat_descr, const rocsparse::trm_info_t*, J*)

ROCSPARSE_BSRSV_STRUCTURAL_ZERO_PIVOT_INST(int32_t, int32_t);
ROCSPARSE_BSRSV_STRUCTURAL_ZERO_PIVOT_INST(int64_t, int32_t);
ROCSPARSE_BSRSV_STRUCTURAL_ZERO_PIVOT_INST(int64_t, int64_t);

#undef ROCSPARSE_BSRSV_STRUCTURAL_ZERO_PIVOT_INST

template <typename T, typename I, typename J>
rocsparse_status rocsparse::bsrsv_analysis_template(rocsparse_handle          handle,
                                                    rocsparse_direction       dir,
                                                    rocsparse_operation       trans,
                                                    J                         mb,
                                                    I                         nnzb,
                                                    const rocsparse_mat_descr descr,
                                                    const T*                  bsr_val,
                                                    const I*                  bsr_row_ptr,
                                                    const J*                  bsr_col_ind,
                                                    rocsparse_int             block_dim,
                                                    rocsparse_mat_info        info,
                                                    rocsparse_bsrsv_info      bsrsv_info,
                                                    rocsparse_analysis_policy analysis,
                                                    rocsparse_solve_policy    solve,
                                                    void*                     temp_buffer)
{
    ROCSPARSE_ROUTINE_TRACE;

    // Check for valid handle and matrix descriptor
    ROCSPARSE_CHECKARG_HANDLE(0, handle);

    ROCSPARSE_CHECKARG_POINTER(5, descr);
    ROCSPARSE_CHECKARG_POINTER(10, info);

    // Logging
    rocsparse::log_trace(handle,
                         rocsparse::replaceX<T>("rocsparse_Xbsrsv_analysis"),
                         dir,
                         trans,
                         mb,
                         nnzb,
                         (const void*&)descr,
                         (const void*&)bsr_val,
                         (const void*&)bsr_row_ptr,
                         (const void*&)bsr_col_ind,
                         block_dim,
                         (const void*&)info,
                         solve,
                         analysis,
                         (const void*&)temp_buffer);

    // Check direction
    ROCSPARSE_CHECKARG_ENUM(1, dir);

    // Check operation
    ROCSPARSE_CHECKARG_ENUM(2, trans);

    // Check analysis
    ROCSPARSE_CHECKARG_ENUM(11, analysis);

    // Check solve
    ROCSPARSE_CHECKARG_ENUM(12, solve);

    // Check operation type
    ROCSPARSE_CHECKARG(
        2,
        trans,
        (trans != rocsparse_operation_none && trans != rocsparse_operation_transpose),
        rocsparse_status_not_implemented);

    // Check matrix type
    ROCSPARSE_CHECKARG(
        5, descr, (descr->type != rocsparse_matrix_type_general), rocsparse_status_not_implemented);

    // Check matrix sorting mode

    ROCSPARSE_CHECKARG(5,
                       descr,
                       (descr->storage_mode != rocsparse_storage_mode_sorted),
                       rocsparse_status_requires_sorted_storage);

    // Check sizes
    ROCSPARSE_CHECKARG_SIZE(3, mb);
    ROCSPARSE_CHECKARG_SIZE(4, nnzb);
    ROCSPARSE_CHECKARG_SIZE(9, block_dim);
    ROCSPARSE_CHECKARG(9, block_dim, (block_dim == 0), rocsparse_status_invalid_size);

    // Quick return if possible
    if(mb == 0)
    {
        return rocsparse_status_success;
    }

    // Check pointer arguments
    ROCSPARSE_CHECKARG_POINTER(7, bsr_row_ptr);
    ROCSPARSE_CHECKARG_POINTER(13, temp_buffer);

    ROCSPARSE_CHECKARG_ARRAY(6, nnzb, bsr_val);
    ROCSPARSE_CHECKARG_ARRAY(8, nnzb, bsr_col_ind);

    // Resolved only after the checks and the quick return, so that a call that
    // does no analysis does not create the bsrsv container of info.
    if(bsrsv_info == nullptr)
    {
        bsrsv_info = info->get_bsrsv_info();
    }

    // Reuse borrows the bsric0, bsrilu0 or bsrsm analysis of info only into the
    // bsrsv container of info. When the donor is cleared or info is destroyed,
    // trm_t::uncouple hands a borrowed analysis over to the containers of info
    // that alias it, but it does not know any other container, which would be
    // left with a dangling pointer. Any other bsrsv_info builds and owns its
    // analysis.
    const bool own_container = (bsrsv_info == info->find_bsrsv_info());

    if(analysis == rocsparse_analysis_policy_reuse)
    {
        auto trm = bsrsv_info->get(trans, descr->fill_mode);

        if(own_container && (descr->fill_mode == rocsparse_fill_mode_lower)
           && (trans == rocsparse_operation_none))
        {
            trm = (trm != nullptr) ? trm : info->get_bsric0_info(trans, descr->fill_mode);
            trm = (trm != nullptr) ? trm : info->get_bsrilu0_info(trans, descr->fill_mode);
            trm = (trm != nullptr) ? trm : info->get_bsrsm_info(trans, descr->fill_mode);
        }

        // Reuse only an analysis built with the same index types. A mismatched one is
        // rebuilt below, so the solve never reads a row map of another width.
        if(trm != nullptr
           && trm->has_indextypes(rocsparse::get_indextype<I>(), rocsparse::get_indextype<J>()))
        {
            // Neither the stored pivot nor a donor's can be kept: a unit-diagonal
            // solve resets the pivot to "no pivot", a solve adds the numerical
            // zeros it met, and an analysis of another width or fill mode
            // replaces the shared pivot. The structural zeros depend only on the
            // analysis and the current diag type, so they are rebuilt from those.
            RETURN_IF_ROCSPARSE_ERROR(
                (rocsparse::bsrsv_rebuild_zero_pivot_async<I, J>(handle, descr, trm, bsrsv_info)));

            // The analysis is blocking with respect to the host.
            RETURN_IF_HIP_ERROR(rocsparse_hipStreamSynchronize(handle->stream));

            bsrsv_info->set(trans, descr->fill_mode, trm);
            return rocsparse_status_success;
        }
    }

    // Reuse may have stored a raw alias of a bsric0, bsrilu0 or bsrsm analysis of
    // info in this slot, which only happens in the bsrsv container of info.
    // recreate deletes whatever the slot holds, so drop the alias first and leave
    // the analysis with the routine that created it. An analysis bsrsv_info owns
    // stays in the slot and is replaced.
    if(info->holds_bsrsv_donor(bsrsv_info->get(trans, descr->fill_mode)))
    {
        bsrsv_info->set(trans, descr->fill_mode, nullptr);
    }

    RETURN_IF_ROCSPARSE_ERROR(bsrsv_info->drop_zero_pivot_unless_indextype_async(
        rocsparse::get_indextype<J>(), handle->stream));

    RETURN_IF_ROCSPARSE_ERROR(bsrsv_info->recreate(
        handle, trans, mb, nnzb, descr, bsr_val, bsr_row_ptr, bsr_col_ind, temp_buffer));

    return rocsparse_status_success;
}

// bsrsv_analysis
#define C_IMPL(NAME, TYPE)                                                          \
    extern "C" rocsparse_status NAME(rocsparse_handle          handle,              \
                                     rocsparse_direction       dir,                 \
                                     rocsparse_operation       trans,               \
                                     rocsparse_int             mb,                  \
                                     rocsparse_int             nnzb,                \
                                     const rocsparse_mat_descr descr,               \
                                     const TYPE*               bsr_val,             \
                                     const rocsparse_int*      bsr_row_ptr,         \
                                     const rocsparse_int*      bsr_col_ind,         \
                                     rocsparse_int             block_dim,           \
                                     rocsparse_mat_info        info,                \
                                     rocsparse_analysis_policy analysis,            \
                                     rocsparse_solve_policy    solve,               \
                                     void*                     temp_buffer)         \
    try                                                                             \
    {                                                                               \
        ROCSPARSE_ROUTINE_TRACE;                                                    \
        RETURN_IF_ROCSPARSE_ERROR(rocsparse::bsrsv_analysis_template(handle,        \
                                                                     dir,           \
                                                                     trans,         \
                                                                     mb,            \
                                                                     nnzb,          \
                                                                     descr,         \
                                                                     bsr_val,       \
                                                                     bsr_row_ptr,   \
                                                                     bsr_col_ind,   \
                                                                     block_dim,     \
                                                                     info,          \
                                                                     nullptr,       \
                                                                     analysis,      \
                                                                     solve,         \
                                                                     temp_buffer)); \
        return rocsparse_status_success;                                            \
    }                                                                               \
    catch(...)                                                                      \
    {                                                                               \
        RETURN_ROCSPARSE_EXCEPTION();                                               \
    }

#define ROCSPARSE_BSRSV_ANALYSIS_INST(T, I, J)                             \
    template rocsparse_status rocsparse::bsrsv_analysis_template<T, I, J>( \
        rocsparse_handle,                                                  \
        rocsparse_direction,                                               \
        rocsparse_operation,                                               \
        J,                                                                 \
        I,                                                                 \
        const rocsparse_mat_descr,                                         \
        const T*,                                                          \
        const I*,                                                          \
        const J*,                                                          \
        rocsparse_int,                                                     \
        rocsparse_mat_info,                                                \
        rocsparse_bsrsv_info,                                              \
        rocsparse_analysis_policy,                                         \
        rocsparse_solve_policy,                                            \
        void*)

#define ROCSPARSE_BSRSV_ANALYSIS_INST_T(I, J)                     \
    ROCSPARSE_BSRSV_ANALYSIS_INST(float, I, J);                   \
    ROCSPARSE_BSRSV_ANALYSIS_INST(double, I, J);                  \
    ROCSPARSE_BSRSV_ANALYSIS_INST(rocsparse_float_complex, I, J); \
    ROCSPARSE_BSRSV_ANALYSIS_INST(rocsparse_double_complex, I, J)

ROCSPARSE_BSRSV_ANALYSIS_INST_T(int32_t, int32_t);
ROCSPARSE_BSRSV_ANALYSIS_INST_T(int64_t, int32_t);
ROCSPARSE_BSRSV_ANALYSIS_INST_T(int64_t, int64_t);

#undef ROCSPARSE_BSRSV_ANALYSIS_INST_T
#undef ROCSPARSE_BSRSV_ANALYSIS_INST

C_IMPL(rocsparse_sbsrsv_analysis, float);
C_IMPL(rocsparse_dbsrsv_analysis, double);
C_IMPL(rocsparse_cbsrsv_analysis, rocsparse_float_complex);
C_IMPL(rocsparse_zbsrsv_analysis, rocsparse_double_complex);
#undef C_IMPL
