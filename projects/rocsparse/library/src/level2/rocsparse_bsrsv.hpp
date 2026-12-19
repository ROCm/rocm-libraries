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

#pragma once

#include "rocsparse_handle.hpp"

namespace rocsparse
{
    struct trm_info_t;

    // Threads per block of every bsrsv solve launch.
    static constexpr uint32_t bsrsv_solve_block_size = 128;

    // Writes the analysis and the zero pivot into bsrsv_info, or into the bsrsv
    // container of info when bsrsv_info is null. When bsrsv_info is the bsrsv
    // container of info, reuse may borrow the bsric0, bsrilu0 or bsrsm analysis
    // held by info. Any other bsrsv_info gets an analysis of its own, because
    // only the containers of info are told when that analysis is freed.
    // bsrsv_info must be the bsrsv container of info, or a container that no
    // mat_info holds: the container of another mat_info can hold an alias of an
    // analysis of that mat_info, which this call would delete.
    template <typename T, typename I, typename J>
    rocsparse_status bsrsv_analysis_template(rocsparse_handle          handle,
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
                                             void*                     temp_buffer);

    template <typename T, typename I, typename J>
    rocsparse_status bsrsv_buffer_size_template(rocsparse_handle          handle,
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
                                                size_t*                   buffer_size);

    // atomic_min of row + base into zero_pivot over the block rows that have no
    // diagonal block in trm, when the diag type of descr is non-unit. A unit
    // diagonal has no structural zero. trm must have been built for I and J.
    template <typename I, typename J>
    rocsparse_status bsrsv_structural_zero_pivot_async(rocsparse_handle          handle,
                                                       const rocsparse_mat_descr descr,
                                                       const trm_info_t*         trm,
                                                       J*                        zero_pivot);

    template <typename T, typename I, typename J>
    rocsparse_status bsrsv_solve_core(rocsparse_handle          handle,
                                      rocsparse_direction       dir,
                                      rocsparse_operation       trans,
                                      J                         mb,
                                      I                         nnzb,
                                      const T*                  alpha,
                                      const rocsparse_mat_descr descr,
                                      const T*                  bsr_val,
                                      const I*                  bsr_row_ptr,
                                      const J*                  bsr_col_ind,
                                      rocsparse_int             block_dim,
                                      const trm_info_t*         trm_info,
                                      rocsparse_indextype       zero_pivot_indextype,
                                      J*                        zero_pivot,
                                      const T*                  x,
                                      T*                        y,
                                      rocsparse_solve_policy    policy,
                                      void*                     temp_buffer);

    template <typename T>
    rocsparse_status bsrsv_solve_template(rocsparse_handle          handle,
                                          rocsparse_direction       dir,
                                          rocsparse_operation       trans,
                                          rocsparse_int             mb,
                                          rocsparse_int             nnzb,
                                          const T*                  alpha,
                                          const rocsparse_mat_descr descr,
                                          const T*                  bsr_val,
                                          const rocsparse_int*      bsr_row_ptr,
                                          const rocsparse_int*      bsr_col_ind,
                                          rocsparse_int             block_dim,
                                          rocsparse_mat_info        info,
                                          const T*                  x,
                                          T*                        y,
                                          rocsparse_solve_policy    policy,
                                          void*                     temp_buffer);
}
