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

#include "rocsparse_common.hpp"
#include "rocsparse_control.hpp"
#include "rocsparse_csrmv.hpp"
#include "rocsparse_csrmv_lrb.hpp"
#include "rocsparse_grid.hpp"
#include "rocsparse_utility.hpp"

#include "internal/generic/rocsparse_v2_spmv.h"
#include "rocsparse_spmv_helpers.h"

#include "csrmv_device.h"

#include <algorithm>
#include <iterator>
#include <utility>

#define BLOCK_MULTIPLIER 3
#define WG_SIZE 256
// RDNA4/gfx12 launch tuning. The 256-thread workgroup used throughout LRB is a wave64-era
// default (4 wavefronts on wave64). On wave32 hardware (RDNA), 256 threads is 8 wavefronts
// per block, which coarsens occupancy for the memory-bound medium-row consumer kernels.
// Using 128-thread blocks (4 wavefronts) lets more workgroups stay resident per SIMD,
// improving latency hiding and (for the one-block-per-row path) cutting block-reduction
// width for rows that don't fill a 256-thread block.
//
// This is applied ONLY to the medium-row kernels (warp-reduce and one-block-per-row),
// selected at runtime from handle->wavefront_size so wave64 archs are unaffected.
// The short-row and long-row kernels deliberately keep WG_SIZE=256:
//  - short rows: 256 amortizes more rows per block and measured slower at 128;
//  - long rows: shrinking the block only multiplies the number of cooperating workgroups
//    per (few) very long rows, increasing cross-workgroup atomic/spin-loop sync contention.
#define WG_SIZE_WAVE32 128
#define LR_THRESHOLD 11
#define VEC_THRESHOLD 5
#define CSRMV_LRB_SHORT_ROWS_2_LDS_ELEMS 1024

namespace
{
    // The state an LRB analysis builds before it hands it to the csrmv info. If the analysis
    // fails first, the device buffers are freed on the handle stream, after any kernel that uses
    // them, without waiting for the device or throwing.
    struct lrb_analysis_buffers
    {
        explicit lrb_analysis_buffers(hipStream_t stream_)
            : stream(stream_)
        {
        }

        ~lrb_analysis_buffers()
        {
            free_async(this->wg_flags, this->stream);
            free_async(this->rows_offsets_scratch, this->stream);
            free_async(this->rows_bins, this->stream);
            free_async(this->n_rows_bins, this->stream);
        }

        lrb_analysis_buffers(const lrb_analysis_buffers&) = delete;

        lrb_analysis_buffers& operator=(const lrb_analysis_buffers&) = delete;

        void release_to(_rocsparse_lrb_info& lrb)
        {
            lrb.rows_offsets_scratch = std::exchange(this->rows_offsets_scratch, nullptr);
            lrb.rows_bins            = std::exchange(this->rows_bins, nullptr);
            lrb.n_rows_bins          = std::exchange(this->n_rows_bins, nullptr);
            lrb.wg_flags             = std::exchange(this->wg_flags, nullptr);
            lrb.size                 = this->size;
            std::copy(std::begin(this->nRowsBins), std::end(this->nRowsBins), lrb.nRowsBins);
        }

        static void free_async(void* ptr, hipStream_t stream)
        {
            if(ptr != nullptr)
            {
                WARNING_IF_HIP_ERROR(rocsparse_hipFreeAsync(ptr, stream));
            }
        }

        hipStream_t stream{};
        void*       rows_offsets_scratch{};
        void*       rows_bins{};
        void*       n_rows_bins{};
        uint32_t*   wg_flags{};
        size_t      size{};
        int64_t     nRowsBins[rocsparse::lrb_num_bins]{};
    };
}

template <typename I, typename J, typename A>
rocsparse_status rocsparse::csrmv_analysis_lrb_template_dispatch(rocsparse_handle          handle,
                                                                 rocsparse_operation       trans,
                                                                 J                         m,
                                                                 J                         n,
                                                                 I                         nnz,
                                                                 const rocsparse_mat_descr descr,
                                                                 const A*                  csr_val,
                                                                 const I*              csr_row_ptr,
                                                                 const J*              csr_col_ind,
                                                                 rocsparse_csrmv_info* p_csrmv_info)
{
    ROCSPARSE_ROUTINE_TRACE;

    // The caller gets an info only from a successful analysis.
    const auto create_csrmv_info = [&]() {
        rocsparse_csrmv_info csrmv_info = new _rocsparse_csrmv_info();

        // Store some pointers to verify correct execution
        csrmv_info->trans       = trans;
        csrmv_info->m           = m;
        csrmv_info->n           = n;
        csrmv_info->nnz         = nnz;
        csrmv_info->descr       = descr;
        csrmv_info->csr_row_ptr = csr_row_ptr;
        csrmv_info->csr_col_ind = csr_col_ind;

        csrmv_info->index_type_I = rocsparse::get_indextype<I>();
        csrmv_info->index_type_J = rocsparse::get_indextype<J>();

        return csrmv_info;
    };

    // The LRB compute kernels support only rocsparse_operation_none, so no kernel reads the bins
    // of any other operation.
    if(trans != rocsparse_operation_none)
    {
        p_csrmv_info[0] = create_csrmv_info();
        return rocsparse_status_success;
    }

    // Stream
    hipStream_t stream = handle->stream;

    lrb_analysis_buffers lrb(stream);

    RETURN_IF_HIP_ERROR(rocsparse_hipMallocAsync(&lrb.rows_offsets_scratch, sizeof(J) * m, stream));
    RETURN_IF_HIP_ERROR(rocsparse_hipMallocAsync(&lrb.rows_bins, sizeof(J) * m, stream));
    // Counters past lrb_num_bins exist only so that phase 1 stays in bounds for rows LRB rejects.
    RETURN_IF_HIP_ERROR(rocsparse_hipMallocAsync(
        &lrb.n_rows_bins, sizeof(J) * rocsparse::lrb_num_bin_counters, stream));

    RETURN_IF_HIP_ERROR(
        rocsparse_hipMemsetAsync(lrb.rows_offsets_scratch, 0, sizeof(J) * m, stream));
    RETURN_IF_HIP_ERROR(rocsparse_hipMemsetAsync(lrb.rows_bins, 0, sizeof(J) * m, stream));
    RETURN_IF_HIP_ERROR(rocsparse_hipMemsetAsync(
        lrb.n_rows_bins, 0, sizeof(J) * rocsparse::lrb_num_bin_counters, stream));

    dim3 blocks(256);
    dim3 threads(WG_SIZE);
    RETURN_IF_HIPLAUNCHKERNELGGL_ERROR(
        (rocsparse::csrmvn_preprocess_device_32_bins_3phase_phase1<WG_SIZE>),
        blocks,
        threads,
        0,
        stream,
        m,
        csr_row_ptr,
        static_cast<J*>(lrb.rows_offsets_scratch),
        static_cast<J*>(lrb.n_rows_bins));

    // Copy bin sizes to CPU for later workgroup size determination.
    // If we modify the phase-2 and phase-3 preprocessing kernels so we don't directly reuse
    // n_rows_bins as both input and output, we can make the memcpy async and parallelize it
    // with the phase-2 and phase-3 kernels. Alternatively, we could always launch a fixed grid
    // size and then do more in the (SpMV) kernels to compute intra-kernel iteration bounds.
    J temp[rocsparse::lrb_num_bin_counters];
    RETURN_IF_HIP_ERROR(rocsparse_hipMemcpyAsync(temp,
                                                 lrb.n_rows_bins,
                                                 sizeof(J) * rocsparse::lrb_num_bin_counters,
                                                 hipMemcpyDeviceToHost,
                                                 stream));
    RETURN_IF_HIP_ERROR(rocsparse_hipStreamSynchronize(stream));

    if(std::any_of(temp + rocsparse::lrb_num_bins,
                   temp + rocsparse::lrb_num_bin_counters,
                   [](J count) { return count != 0; }))
    {
        RETURN_WITH_MESSAGE_IF_ROCSPARSE_ERROR(
            rocsparse_status_not_implemented,
            "the LRB algorithm does not support a CSR row or CSC column with more than 2^31 "
            "non-zeros; use the row split algorithm instead");
    }

    for(int i = 0; i < rocsparse::lrb_num_bins; i++)
    {
        lrb.nRowsBins[i] = temp[i];
    }

    RETURN_IF_HIPLAUNCHKERNELGGL_ERROR((rocsparse::csrmvn_preprocess_device_32_bins_3phase_phase2),
                                       1,
                                       1,
                                       0,
                                       stream,
                                       static_cast<J*>(lrb.n_rows_bins));

    RETURN_IF_HIPLAUNCHKERNELGGL_ERROR(
        (rocsparse::csrmvn_preprocess_device_32_bins_3phase_phase3<WG_SIZE>),
        blocks,
        threads,
        0,
        stream,
        m,
        csr_row_ptr,
        static_cast<J*>(lrb.rows_offsets_scratch),
        static_cast<J*>(lrb.n_rows_bins),
        static_cast<J*>(lrb.rows_bins));

    // Optionally, sort bins (adds preprocessing cost, but often substantially reduces SpMV consumer-kernel time)
    /*if(true)
    {
        uint32_t startbit = 0;
        uint32_t endbit   = rocsparse::clz(m);

        bool   temp_alloc;
        void*  temp_storage_ptr   = nullptr;
        size_t temp_storage_bytes = 0;

        RETURN_IF_HIP_ERROR(rocprim::segmented_radix_sort_keys(
            nullptr,
            temp_storage_bytes,
            static_cast<J*>(csrmv_info->lrb.rows_bins),
            static_cast<J*>(csrmv_info->lrb.rows_offsets_scratch),
            m,
            (32 - 1),
            static_cast<J*>(csrmv_info->lrb.n_rows_bins),
            static_cast<J*>(csrmv_info->lrb.n_rows_bins) + 1,
            startbit,
            endbit,
            stream));

        if(handle->buffer_size >= temp_storage_bytes)
        {
            temp_storage_ptr = handle->buffer;
            temp_alloc       = false;
        }
        else
        {
            RETURN_IF_HIP_ERROR(
                rocsparse_hipMallocAsync(&temp_storage_ptr, temp_storage_bytes, stream));
            temp_alloc = true;
        }

        RETURN_IF_HIP_ERROR(rocprim::segmented_radix_sort_keys(
            temp_storage_ptr,
            temp_storage_bytes,
            static_cast<J*>(csrmv_info->lrb.rows_bins),
            static_cast<J*>(csrmv_info->lrb.rows_offsets_scratch),
            m,
            (32 - 1),
            static_cast<J*>(csrmv_info->lrb.n_rows_bins),
            static_cast<J*>(csrmv_info->lrb.n_rows_bins) + 1,
            startbit,
            endbit,
            stream));

        if(temp_alloc)
        {
            RETURN_IF_HIP_ERROR(rocsparse_hipFreeAsync(temp_storage_ptr, stream));
        }

        // Swap
        void* tmp                              = csrmv_info->lrb.rows_bins;
        csrmv_info->lrb.rows_bins            = csrmv_info->lrb.rows_offsets_scratch;
        csrmv_info->lrb.rows_offsets_scratch = tmp;
    }*/

    // Determine how many cross-workgroup global synchronization flags we'll need for Longrows
    // and allocate device storage accordingly (note that the sync approach is basically a
    // direct copy-paste from rocSPARSE CSR-Adaptive at present).
    // We should be able to reduce this to one flag per *row* (rather than one per *WG*)
    // if we do bit of Longrows refactoring.

    // Longrows synchronization flags: these will be allocated below, during the preprocessing, based
    // on Longrows bin sizes. We use a different array per kernel launch in order to permit use of >1 stream.
    // The number of cooperating workgroups for a long-row bin is nRowsBins[j] * num_wgs_per_row.
    // This product can exceed the range of a 32-bit unsigned integer, so accumulate it in 64-bit
    // to avoid wrap-around. This buffer must be sized for the *true* (unclamped) grid because the
    // kernel's grid-stride loop indexes wg_flags by the full logical workgroup id.
    int64_t max_required_grid = 0;
    for(int j = LR_THRESHOLD; j < rocsparse::lrb_num_bins; j++)
    {
        uint32_t block_size      = WG_SIZE;
        uint32_t bin_max_row_len = (1 << j);
        uint32_t num_wgs_per_row = (bin_max_row_len - 1) / (BLOCK_MULTIPLIER * block_size) + 1;
        int64_t  grid_size       = static_cast<int64_t>(lrb.nRowsBins[j]) * num_wgs_per_row;

        max_required_grid = rocsparse::max(grid_size, max_required_grid);
    }

    if(max_required_grid != 0)
    {
        lrb.size = max_required_grid;

        RETURN_IF_HIP_ERROR(
            rocsparse_hipMallocAsync(&lrb.wg_flags, sizeof(uint32_t) * lrb.size, stream));
    }

    // Preprocess blocks the host, so phase 3 must have written the bins before the caller can
    // compute on another stream.
    RETURN_IF_HIP_ERROR(rocsparse_hipStreamSynchronize(stream));

    rocsparse_csrmv_info csrmv_info = create_csrmv_info();
    lrb.release_to(csrmv_info->lrb);
    p_csrmv_info[0] = csrmv_info;

    return rocsparse_status_success;
}

namespace rocsparse
{
    template <bool GRID_STRIDE,
              typename I,
              typename J,
              typename A,
              typename X,
              typename Y,
              typename Z,
              typename T>
    ROCSPARSE_KERNEL(WG_SIZE)
    void csrmvn_lrb_short_rows_kernel(bool conj,
                                      I    nnz,
                                      J* __restrict__ rows_bins,
                                      J* __restrict__ n_rows_bins,
                                      const uint32_t bin_id,
                                      ROCSPARSE_DEVICE_HOST_SCALAR_PARAMS(T, alpha),
                                      const I* __restrict__ csr_row_ptr,
                                      const J* __restrict__ csr_col_ind,
                                      const A* __restrict__ csr_val,
                                      const X* __restrict__ x,
                                      ROCSPARSE_DEVICE_HOST_SCALAR_PARAMS(T, beta),
                                      Y* __restrict__ y,
                                      rocsparse_int        num_extra,
                                      const T*             gamma_device_array,
                                      const Z* const*      z_arrays,
                                      rocsparse_index_base idx_base,
                                      bool                 is_host_mode)
    {
        ROCSPARSE_DEVICE_HOST_SCALAR_GET(alpha);
        ROCSPARSE_DEVICE_HOST_SCALAR_GET(beta);
        if(alpha != 0 || beta != 1 || num_extra > 0)
        {
            rocsparse::csrmvn_lrb_short_rows_device<WG_SIZE, GRID_STRIDE, I, J, A, X, Y, Z, T>(
                conj,
                nnz,
                rows_bins,
                n_rows_bins,
                bin_id,
                alpha,
                csr_row_ptr,
                csr_col_ind,
                csr_val,
                x,
                beta,
                y,
                num_extra,
                gamma_device_array,
                z_arrays,
                idx_base);
        }
    }

    template <bool GRID_STRIDE,
              typename I,
              typename J,
              typename A,
              typename X,
              typename Y,
              typename Z,
              typename T>
    ROCSPARSE_KERNEL(WG_SIZE)
    void csrmvn_lrb_short_rows_2_kernel(bool conj,
                                        I    nnz,
                                        J* __restrict__ rows_bins,
                                        J* __restrict__ n_rows_bins,
                                        const uint32_t bin_id,
                                        ROCSPARSE_DEVICE_HOST_SCALAR_PARAMS(T, alpha),
                                        const I* __restrict__ csr_row_ptr,
                                        const J* __restrict__ csr_col_ind,
                                        const A* __restrict__ csr_val,
                                        const X* __restrict__ x,
                                        ROCSPARSE_DEVICE_HOST_SCALAR_PARAMS(T, beta),
                                        Y* __restrict__ y,
                                        rocsparse_int        num_extra,
                                        const T*             gamma_device_array,
                                        const Z* const*      z_arrays,
                                        rocsparse_index_base idx_base,
                                        bool                 is_host_mode)
    {
        ROCSPARSE_DEVICE_HOST_SCALAR_GET(alpha);
        ROCSPARSE_DEVICE_HOST_SCALAR_GET(beta);
        if(alpha != 0 || beta != 1 || num_extra > 0)
        {
            rocsparse::csrmvn_lrb_short_rows_2_device<WG_SIZE,
                                                      CSRMV_LRB_SHORT_ROWS_2_LDS_ELEMS,
                                                      GRID_STRIDE,
                                                      I,
                                                      J,
                                                      A,
                                                      X,
                                                      Y,
                                                      Z,
                                                      T>(conj,
                                                         nnz,
                                                         rows_bins,
                                                         n_rows_bins,
                                                         bin_id,
                                                         alpha,
                                                         csr_row_ptr,
                                                         csr_col_ind,
                                                         csr_val,
                                                         x,
                                                         beta,
                                                         y,
                                                         num_extra,
                                                         gamma_device_array,
                                                         z_arrays,
                                                         idx_base);
        }
    }

    template <uint32_t BLOCKSIZE,
              uint32_t WF_SIZE,
              bool     GRID_STRIDE,
              typename I,
              typename J,
              typename A,
              typename X,
              typename Y,
              typename Z,
              typename T>
    ROCSPARSE_KERNEL(BLOCKSIZE)
    void csrmvn_lrb_medium_rows_warp_reduce_kernel(bool    conj,
                                                   I       nnz,
                                                   int64_t count,
                                                   J* __restrict__ rows_bins,
                                                   J* __restrict__ n_rows_bins,
                                                   const uint32_t bin_id,
                                                   ROCSPARSE_DEVICE_HOST_SCALAR_PARAMS(T, alpha),
                                                   const I* __restrict__ csr_row_ptr,
                                                   const J* __restrict__ csr_col_ind,
                                                   const A* __restrict__ csr_val,
                                                   const X* __restrict__ x,
                                                   ROCSPARSE_DEVICE_HOST_SCALAR_PARAMS(T, beta),
                                                   Y* __restrict__ y,
                                                   rocsparse_int        num_extra,
                                                   const T*             gamma_device_array,
                                                   const Z* const*      z_arrays,
                                                   rocsparse_index_base idx_base,
                                                   bool                 is_host_mode)
    {
        ROCSPARSE_DEVICE_HOST_SCALAR_GET(alpha);
        ROCSPARSE_DEVICE_HOST_SCALAR_GET(beta);
        if(alpha != 0 || beta != 1 || num_extra > 0)
        {
            rocsparse::csrmvn_lrb_medium_rows_warp_reduce_device<BLOCKSIZE, WF_SIZE, GRID_STRIDE>(
                conj,
                nnz,
                count,
                rows_bins,
                n_rows_bins,
                bin_id,
                alpha,
                csr_row_ptr,
                csr_col_ind,
                csr_val,
                x,
                beta,
                y,
                num_extra,
                gamma_device_array,
                z_arrays,
                idx_base);
        }
    }

    template <uint32_t BLOCKSIZE,
              bool     GRID_STRIDE,
              typename I,
              typename J,
              typename A,
              typename X,
              typename Y,
              typename Z,
              typename T>
    ROCSPARSE_KERNEL(BLOCKSIZE)
    void csrmvn_lrb_medium_rows_kernel(bool    conj,
                                       I       nnz,
                                       int64_t count,
                                       J* __restrict__ rows_bins,
                                       J* __restrict__ n_rows_bins,
                                       const uint32_t bin_id,
                                       ROCSPARSE_DEVICE_HOST_SCALAR_PARAMS(T, alpha),
                                       const I* __restrict__ csr_row_ptr,
                                       const J* __restrict__ csr_col_ind,
                                       const A* __restrict__ csr_val,
                                       const X* __restrict__ x,
                                       ROCSPARSE_DEVICE_HOST_SCALAR_PARAMS(T, beta),
                                       Y* __restrict__ y,
                                       rocsparse_int        num_extra,
                                       const T*             gamma_device_array,
                                       const Z* const*      z_arrays,
                                       rocsparse_index_base idx_base,
                                       bool                 is_host_mode)
    {
        ROCSPARSE_DEVICE_HOST_SCALAR_GET(alpha);
        ROCSPARSE_DEVICE_HOST_SCALAR_GET(beta);
        if(alpha != 0 || beta != 1 || num_extra > 0)
        {
            rocsparse::csrmvn_lrb_medium_rows_device<BLOCKSIZE, GRID_STRIDE>(conj,
                                                                             nnz,
                                                                             count,
                                                                             rows_bins,
                                                                             n_rows_bins,
                                                                             bin_id,
                                                                             alpha,
                                                                             csr_row_ptr,
                                                                             csr_col_ind,
                                                                             csr_val,
                                                                             x,
                                                                             beta,
                                                                             y,
                                                                             num_extra,
                                                                             gamma_device_array,
                                                                             z_arrays,
                                                                             idx_base);
        }
    }

    template <bool GRID_STRIDE,
              typename I,
              typename J,
              typename A,
              typename X,
              typename Y,
              typename Z,
              typename T>
    ROCSPARSE_KERNEL(WG_SIZE)
    void csrmvn_lrb_long_rows_kernel(bool    conj,
                                     J       m,
                                     I       nnz,
                                     int64_t count,
                                     uint32_t* __restrict__ wg_flags,
                                     J* __restrict__ rows_bins,
                                     J* __restrict__ n_rows_bins,
                                     const uint32_t bin_id,
                                     ROCSPARSE_DEVICE_HOST_SCALAR_PARAMS(T, alpha),
                                     const I* __restrict__ csr_row_ptr,
                                     const J* __restrict__ csr_col_ind,
                                     const A* __restrict__ csr_val,
                                     const X* __restrict__ x,
                                     ROCSPARSE_DEVICE_HOST_SCALAR_PARAMS(T, beta),
                                     Y* __restrict__ y,
                                     rocsparse_int        num_extra,
                                     const T*             gamma_device_array,
                                     const Z* const*      z_arrays,
                                     rocsparse_index_base idx_base,
                                     bool                 is_host_mode)
    {
        ROCSPARSE_DEVICE_HOST_SCALAR_GET(alpha);
        ROCSPARSE_DEVICE_HOST_SCALAR_GET(beta);
        if(alpha != 0 || beta != 1 || num_extra > 0)
        {
            rocsparse::csrmvn_lrb_long_rows_device<WG_SIZE,
                                                   BLOCK_MULTIPLIER,
                                                   GRID_STRIDE,
                                                   I,
                                                   J,
                                                   A,
                                                   X,
                                                   Y,
                                                   Z,
                                                   T>(conj,
                                                      m,
                                                      nnz,
                                                      count,
                                                      wg_flags,
                                                      rows_bins,
                                                      n_rows_bins,
                                                      bin_id,
                                                      alpha,
                                                      csr_row_ptr,
                                                      csr_col_ind,
                                                      csr_val,
                                                      x,
                                                      beta,
                                                      y,
                                                      num_extra,
                                                      gamma_device_array,
                                                      z_arrays,
                                                      idx_base);
        }
    }
}

template <typename T, typename I, typename J, typename A, typename X, typename Y>
rocsparse_status rocsparse::csrmv_lrb_template_dispatch(rocsparse_handle          handle,
                                                        rocsparse_operation       trans,
                                                        J                         m,
                                                        J                         n,
                                                        I                         nnz,
                                                        const T*                  alpha_device_host,
                                                        const rocsparse_mat_descr descr,
                                                        const A*                  csr_val,
                                                        const I*                  csr_row_ptr,
                                                        const J*                  csr_col_ind,
                                                        rocsparse_csrmv_info      info,
                                                        const X*                  x,
                                                        const T*                  beta_device_host,
                                                        Y*                        y,
                                                        rocsparse_int             num_extra,
                                                        rocsparse_const_dnvec_descr  gamma_vec,
                                                        rocsparse_const_dnvec_descr* z_vecs,
                                                        bool                         force_conj)
{
    ROCSPARSE_ROUTINE_TRACE;

    // Extract gamma arrays and z vectors for batched operation
    using Z                      = Y;
    T*        gamma_device_array = nullptr;
    const Z** z_array            = nullptr;

    // Check if pre-extracted arrays are available in spmv descriptor
    if(num_extra > 0)
    {
        if(handle && handle->temp_spmv_descr && spmv_has_device_arrays(handle->temp_spmv_descr))
        {
            gamma_device_array = rocsparse::spmv_get_gamma_device_array<T>(handle->temp_spmv_descr);
            z_array            = rocsparse::spmv_get_z_array<Z>(handle->temp_spmv_descr);
        }
        else
        {
            // throw an error here as the extra data cannot be retrieved
            // LCOV_EXCL_START
            return rocsparse_status_invalid_value;
            // LCOV_EXCL_STOP
        }
    }

    ROCSPARSE_CHECKARG_HANDLE(0, handle);
    ROCSPARSE_CHECKARG_POINTER(6, descr);
    ROCSPARSE_CHECKARG_POINTER(10, info);

    bool conj = (trans == rocsparse_operation_conjugate_transpose || force_conj);

    // Check if info matches current matrix and options
    ROCSPARSE_CHECKARG_ENUM(1, trans);

    ROCSPARSE_CHECKARG(10, info, (info->trans != trans), rocsparse_status_invalid_value);

    ROCSPARSE_CHECKARG(
        1, trans, (trans != rocsparse_operation_none), rocsparse_status_not_implemented);

    ROCSPARSE_CHECKARG(10,
                       info,
                       (info->m != m || info->n != n || info->nnz != nnz),
                       rocsparse_status_invalid_size);
    ROCSPARSE_CHECKARG(10, info, (info->descr != descr), rocsparse_status_invalid_value);
    ROCSPARSE_CHECKARG(10,
                       info,
                       (info->csr_row_ptr != csr_row_ptr || info->csr_col_ind != csr_col_ind),
                       rocsparse_status_invalid_pointer);

    // Stream
    hipStream_t stream = handle->stream;

    if(descr->type == rocsparse_matrix_type_general
       || descr->type == rocsparse_matrix_type_triangular)
    {
        // Short rows
        for(int j = 0; j < VEC_THRESHOLD; j++)
        {
            if(info->lrb.nRowsBins[j] != 0)
            {
                uint32_t block_size = WG_SIZE;
                uint32_t lds_size   = (block_size << j) * sizeof(T);

                // Dynamic LDS allocation
                if(lds_size < CSRMV_LRB_SHORT_ROWS_2_LDS_ELEMS * sizeof(T))
                {
                    // Overflow-safe integer ceiling division (float ceil loses precision for
                    // row counts above 2^24). nRowsBins[j] is guaranteed non-zero here.
                    int64_t num_wgs
                        = (static_cast<int64_t>(info->lrb.nRowsBins[j]) - 1) / block_size + 1;

                    RETURN_IF_ROCSPARSE_ERROR(rocsparse::dispatch_grid_stride_x(
                        handle,
                        num_wgs,
                        block_size,
                        [&](auto grid_stride, uint32_t grid_size) -> rocsparse_status {
                            RETURN_IF_HIPLAUNCHKERNELGGL_ERROR(
                                (csrmvn_lrb_short_rows_kernel<decltype(grid_stride)::value>),
                                grid_size,
                                block_size,
                                lds_size,
                                stream,
                                conj,
                                nnz,
                                static_cast<J*>(info->lrb.rows_bins),
                                static_cast<J*>(info->lrb.n_rows_bins),
                                j,
                                ROCSPARSE_DEVICE_HOST_SCALAR_ARGS(handle, alpha_device_host),
                                csr_row_ptr,
                                csr_col_ind,
                                csr_val,
                                x,
                                ROCSPARSE_DEVICE_HOST_SCALAR_ARGS(handle, beta_device_host),
                                y,
                                num_extra,
                                gamma_device_array,
                                z_array,
                                descr->base,
                                handle->pointer_mode == rocsparse_pointer_mode_host);
                            return rocsparse_status_success;
                        }));
                }
                // Static LDS allocation, for when dynamic would grow too large
                else
                {
                    uint32_t rows_per_wg = CSRMV_LRB_SHORT_ROWS_2_LDS_ELEMS >> j;
                    // Overflow-safe integer ceiling division (float ceil loses precision for
                    // row counts above 2^24). nRowsBins[j] is guaranteed non-zero here.
                    int64_t num_wgs
                        = (static_cast<int64_t>(info->lrb.nRowsBins[j]) - 1) / rows_per_wg + 1;

                    RETURN_IF_ROCSPARSE_ERROR(rocsparse::dispatch_grid_stride_x(
                        handle,
                        num_wgs,
                        block_size,
                        [&](auto grid_stride, uint32_t grid_size) -> rocsparse_status {
                            RETURN_IF_HIPLAUNCHKERNELGGL_ERROR(
                                (csrmvn_lrb_short_rows_2_kernel<decltype(grid_stride)::value>),
                                grid_size,
                                block_size,
                                0,
                                stream,
                                conj,
                                nnz,
                                static_cast<J*>(info->lrb.rows_bins),
                                static_cast<J*>(info->lrb.n_rows_bins),
                                j,
                                ROCSPARSE_DEVICE_HOST_SCALAR_ARGS(handle, alpha_device_host),
                                csr_row_ptr,
                                csr_col_ind,
                                csr_val,
                                x,
                                ROCSPARSE_DEVICE_HOST_SCALAR_ARGS(handle, beta_device_host),
                                y,
                                num_extra,
                                gamma_device_array,
                                z_array,
                                descr->base,
                                handle->pointer_mode == rocsparse_pointer_mode_host);
                            return rocsparse_status_success;
                        }));
                }
            }
        }

        // Medium rows
        for(int j = VEC_THRESHOLD; j < LR_THRESHOLD; j++)
        {
            if(info->lrb.nRowsBins[j] != 0)
            {
                // Max WG size == 1024 on gfx90a.
                // min() permits using LRB-Vector for arbitrary bins (not just bins 0-10).
                uint32_t block_size = rocsparse::min(1 << j, 1024);

                if(block_size <= 256) // One warp per row
                {
                    if(handle->wavefront_size == 32)
                    {
                        // RDNA (wave32): use 128-thread blocks (4 wavefronts) instead of 256.
                        // One wavefront reduces one row, so grid is sized by wavefronts-per-block.
                        constexpr uint32_t mr_block = WG_SIZE_WAVE32;
                        int64_t num_wgs = (info->lrb.nRowsBins[j] - 1) / (mr_block / 32) + 1;
                        RETURN_IF_ROCSPARSE_ERROR(rocsparse::dispatch_grid_stride_x(
                            handle,
                            num_wgs,
                            mr_block,
                            [&](auto grid_stride, uint32_t grid_size) -> rocsparse_status {
                                RETURN_IF_HIPLAUNCHKERNELGGL_ERROR(
                                    (csrmvn_lrb_medium_rows_warp_reduce_kernel<
                                        mr_block,
                                        32,
                                        decltype(grid_stride)::value>),
                                    grid_size,
                                    mr_block,
                                    0,
                                    stream,
                                    conj,
                                    nnz,
                                    info->lrb.nRowsBins[j],
                                    static_cast<J*>(info->lrb.rows_bins),
                                    static_cast<J*>(info->lrb.n_rows_bins),
                                    j,
                                    ROCSPARSE_DEVICE_HOST_SCALAR_ARGS(handle, alpha_device_host),
                                    csr_row_ptr,
                                    csr_col_ind,
                                    csr_val,
                                    x,
                                    ROCSPARSE_DEVICE_HOST_SCALAR_ARGS(handle, beta_device_host),
                                    y,
                                    num_extra,
                                    gamma_device_array,
                                    z_array,
                                    descr->base,
                                    handle->pointer_mode == rocsparse_pointer_mode_host);
                                return rocsparse_status_success;
                            }));
                    }
                    else
                    {
                        int64_t num_wgs
                            = (info->lrb.nRowsBins[j] - 1) / (256 / handle->wavefront_size) + 1;
                        RETURN_IF_ROCSPARSE_ERROR(rocsparse::dispatch_grid_stride_x(
                            handle,
                            num_wgs,
                            256,
                            [&](auto grid_stride, uint32_t grid_size) -> rocsparse_status {
                                RETURN_IF_HIPLAUNCHKERNELGGL_ERROR(
                                    (csrmvn_lrb_medium_rows_warp_reduce_kernel<
                                        256,
                                        64,
                                        decltype(grid_stride)::value>),
                                    grid_size,
                                    256,
                                    0,
                                    stream,
                                    conj,
                                    nnz,
                                    info->lrb.nRowsBins[j],
                                    static_cast<J*>(info->lrb.rows_bins),
                                    static_cast<J*>(info->lrb.n_rows_bins),
                                    j,
                                    ROCSPARSE_DEVICE_HOST_SCALAR_ARGS(handle, alpha_device_host),
                                    csr_row_ptr,
                                    csr_col_ind,
                                    csr_val,
                                    x,
                                    ROCSPARSE_DEVICE_HOST_SCALAR_ARGS(handle, beta_device_host),
                                    y,
                                    num_extra,
                                    gamma_device_array,
                                    z_array,
                                    descr->base,
                                    handle->pointer_mode == rocsparse_pointer_mode_host);
                                return rocsparse_status_success;
                            }));
                    }
                }
                else // One block per row
                {
                    int64_t count = info->lrb.nRowsBins[j]; // One WG per row

                    if(handle->wavefront_size == 32)
                    {
                        // RDNA (wave32): 128-thread block per row (4 wavefronts) improves
                        // occupancy vs the 256-thread (8-wavefront) block for these rows.
                        RETURN_IF_ROCSPARSE_ERROR(rocsparse::dispatch_grid_stride_x(
                            handle,
                            count,
                            WG_SIZE_WAVE32,
                            [&](auto grid_stride, uint32_t grid_size) -> rocsparse_status {
                                RETURN_IF_HIPLAUNCHKERNELGGL_ERROR(
                                    (csrmvn_lrb_medium_rows_kernel<WG_SIZE_WAVE32,
                                                                   decltype(grid_stride)::value>),
                                    grid_size,
                                    WG_SIZE_WAVE32,
                                    0,
                                    stream,
                                    conj,
                                    nnz,
                                    count,
                                    static_cast<J*>(info->lrb.rows_bins),
                                    static_cast<J*>(info->lrb.n_rows_bins),
                                    j,
                                    ROCSPARSE_DEVICE_HOST_SCALAR_ARGS(handle, alpha_device_host),
                                    csr_row_ptr,
                                    csr_col_ind,
                                    csr_val,
                                    x,
                                    ROCSPARSE_DEVICE_HOST_SCALAR_ARGS(handle, beta_device_host),
                                    y,
                                    num_extra,
                                    gamma_device_array,
                                    z_array,
                                    descr->base,
                                    handle->pointer_mode == rocsparse_pointer_mode_host);
                                return rocsparse_status_success;
                            }));
                    }
                    else
                    {
                        RETURN_IF_ROCSPARSE_ERROR(rocsparse::dispatch_grid_stride_x(
                            handle,
                            count,
                            WG_SIZE,
                            [&](auto grid_stride, uint32_t grid_size) -> rocsparse_status {
                                RETURN_IF_HIPLAUNCHKERNELGGL_ERROR(
                                    (csrmvn_lrb_medium_rows_kernel<WG_SIZE,
                                                                   decltype(grid_stride)::value>),
                                    grid_size,
                                    WG_SIZE,
                                    0,
                                    stream,
                                    conj,
                                    nnz,
                                    count,
                                    static_cast<J*>(info->lrb.rows_bins),
                                    static_cast<J*>(info->lrb.n_rows_bins),
                                    j,
                                    ROCSPARSE_DEVICE_HOST_SCALAR_ARGS(handle, alpha_device_host),
                                    csr_row_ptr,
                                    csr_col_ind,
                                    csr_val,
                                    x,
                                    ROCSPARSE_DEVICE_HOST_SCALAR_ARGS(handle, beta_device_host),
                                    y,
                                    num_extra,
                                    gamma_device_array,
                                    z_array,
                                    descr->base,
                                    handle->pointer_mode == rocsparse_pointer_mode_host);
                                return rocsparse_status_success;
                            }));
                    }
                }
            }
        }

        // Long rows
        for(int j = LR_THRESHOLD; j < rocsparse::lrb_num_bins; j++)
        {
            if(info->lrb.nRowsBins[j] != 0)
            {
                RETURN_IF_HIP_ERROR(rocsparse_hipMemsetAsync(
                    info->lrb.wg_flags, 0, sizeof(uint32_t) * info->lrb.size, stream));

                uint32_t block_size      = WG_SIZE;
                uint32_t bin_max_row_len = (1 << j);
                uint32_t num_wgs_per_row
                    = (bin_max_row_len - 1) / (BLOCK_MULTIPLIER * block_size) + 1;

                // Total cooperating workgroups for this bin. Widen to 64-bit before multiplying to
                // avoid the 32-bit product wrapping (which would both undersize the launch and, via
                // wg_flags sizing, corrupt the cross-workgroup synchronization).
                int64_t count = static_cast<int64_t>(info->lrb.nRowsBins[j]) * num_wgs_per_row;

                // Clamp the launch grid, rounded down to a whole number of per-row workgroup
                // groups so that all workgroups cooperating on a row stay within one grid-stride
                // wave (required by the spin-loop hand-off). The kernel grid-strides over the full
                // logical range [0, count).
                int64_t capped = rocsparse::get_grid_size_x(handle, count, block_size);
                capped         = (capped / num_wgs_per_row) * num_wgs_per_row;
                if(capped < num_wgs_per_row)
                {
                    capped = num_wgs_per_row;
                }
                uint32_t grid_size = static_cast<uint32_t>(rocsparse::min(capped, count));

                const auto launch = [&](auto grid_stride) -> rocsparse_status {
                    RETURN_IF_HIPLAUNCHKERNELGGL_ERROR(
                        (csrmvn_lrb_long_rows_kernel<decltype(grid_stride)::value>),
                        grid_size,
                        block_size,
                        0,
                        stream,
                        conj,
                        m,
                        nnz,
                        count,
                        info->lrb.wg_flags,
                        static_cast<J*>(info->lrb.rows_bins),
                        static_cast<J*>(info->lrb.n_rows_bins),
                        j,
                        ROCSPARSE_DEVICE_HOST_SCALAR_ARGS(handle, alpha_device_host),
                        csr_row_ptr,
                        csr_col_ind,
                        csr_val,
                        x,
                        ROCSPARSE_DEVICE_HOST_SCALAR_ARGS(handle, beta_device_host),
                        y,
                        num_extra,
                        gamma_device_array,
                        z_array,
                        descr->base,
                        handle->pointer_mode == rocsparse_pointer_mode_host);
                    return rocsparse_status_success;
                };

                if(grid_size < count)
                {
                    RETURN_IF_ROCSPARSE_ERROR(launch(std::true_type{}));
                }
                else
                {
                    RETURN_IF_ROCSPARSE_ERROR(launch(std::false_type{}));
                }
            }
        }
    }
    else
    {
        // LCOV_EXCL_START
        RETURN_IF_ROCSPARSE_ERROR(rocsparse_status_not_implemented);
        // LCOV_EXCL_STOP
    }

    return rocsparse_status_success;
}

#define INSTANTIATE(ITYPE, JTYPE, ATYPE)                                       \
    template rocsparse_status rocsparse::csrmv_analysis_lrb_template_dispatch( \
        rocsparse_handle          handle,                                      \
        rocsparse_operation       trans,                                       \
        JTYPE                     m,                                           \
        JTYPE                     n,                                           \
        ITYPE                     nnz,                                         \
        const rocsparse_mat_descr descr,                                       \
        const ATYPE*              csr_val,                                     \
        const ITYPE*              csr_row_ptr,                                 \
        const JTYPE*              csr_col_ind,                                 \
        rocsparse_csrmv_info*     p_csrmv_info);

// Uniform precision
INSTANTIATE(int32_t, int32_t, float);
INSTANTIATE(int64_t, int32_t, float);
INSTANTIATE(int64_t, int64_t, float);
INSTANTIATE(int32_t, int32_t, double);
INSTANTIATE(int64_t, int32_t, double);
INSTANTIATE(int64_t, int64_t, double);
INSTANTIATE(int32_t, int32_t, rocsparse_float_complex);
INSTANTIATE(int64_t, int32_t, rocsparse_float_complex);
INSTANTIATE(int64_t, int64_t, rocsparse_float_complex);
INSTANTIATE(int32_t, int32_t, rocsparse_double_complex);
INSTANTIATE(int64_t, int32_t, rocsparse_double_complex);
INSTANTIATE(int64_t, int64_t, rocsparse_double_complex);

// Mixed precisions
INSTANTIATE(int32_t, int32_t, int8_t);
INSTANTIATE(int64_t, int32_t, int8_t);
INSTANTIATE(int64_t, int64_t, int8_t);
INSTANTIATE(int32_t, int32_t, _Float16);
INSTANTIATE(int64_t, int32_t, _Float16);
INSTANTIATE(int64_t, int64_t, _Float16);
INSTANTIATE(int32_t, int32_t, rocsparse_bfloat16);
INSTANTIATE(int64_t, int32_t, rocsparse_bfloat16);
INSTANTIATE(int64_t, int64_t, rocsparse_bfloat16);

#undef INSTANTIATE

#define INSTANTIATE(TTYPE, ITYPE, JTYPE, ATYPE, XTYPE, YTYPE)         \
    template rocsparse_status rocsparse::csrmv_lrb_template_dispatch( \
        rocsparse_handle             handle,                          \
        rocsparse_operation          trans,                           \
        JTYPE                        m,                               \
        JTYPE                        n,                               \
        ITYPE                        nnz,                             \
        const TTYPE*                 alpha_device_host,               \
        const rocsparse_mat_descr    descr,                           \
        const ATYPE*                 csr_val,                         \
        const ITYPE*                 csr_row_ptr,                     \
        const JTYPE*                 csr_col_ind,                     \
        rocsparse_csrmv_info         info,                            \
        const XTYPE*                 x,                               \
        const TTYPE*                 beta_device_host,                \
        YTYPE*                       y,                               \
        rocsparse_int                num_extra,                       \
        rocsparse_const_dnvec_descr  gamma_vec,                       \
        rocsparse_const_dnvec_descr* z_vecs,                          \
        bool                         force_conj);

// Uniform precision
INSTANTIATE(float, int32_t, int32_t, float, float, float);
INSTANTIATE(float, int64_t, int32_t, float, float, float);
INSTANTIATE(float, int64_t, int64_t, float, float, float);
INSTANTIATE(double, int32_t, int32_t, double, double, double);
INSTANTIATE(double, int64_t, int32_t, double, double, double);
INSTANTIATE(double, int64_t, int64_t, double, double, double);
INSTANTIATE(rocsparse_float_complex,
            int32_t,
            int32_t,
            rocsparse_float_complex,
            rocsparse_float_complex,
            rocsparse_float_complex);
INSTANTIATE(rocsparse_float_complex,
            int64_t,
            int32_t,
            rocsparse_float_complex,
            rocsparse_float_complex,
            rocsparse_float_complex);
INSTANTIATE(rocsparse_float_complex,
            int64_t,
            int64_t,
            rocsparse_float_complex,
            rocsparse_float_complex,
            rocsparse_float_complex);
INSTANTIATE(rocsparse_double_complex,
            int32_t,
            int32_t,
            rocsparse_double_complex,
            rocsparse_double_complex,
            rocsparse_double_complex);
INSTANTIATE(rocsparse_double_complex,
            int64_t,
            int32_t,
            rocsparse_double_complex,
            rocsparse_double_complex,
            rocsparse_double_complex);
INSTANTIATE(rocsparse_double_complex,
            int64_t,
            int64_t,
            rocsparse_double_complex,
            rocsparse_double_complex,
            rocsparse_double_complex);

// Mixed percision
INSTANTIATE(int32_t, int32_t, int32_t, int8_t, int8_t, int32_t);
INSTANTIATE(int32_t, int64_t, int32_t, int8_t, int8_t, int32_t);
INSTANTIATE(int32_t, int64_t, int64_t, int8_t, int8_t, int32_t);
INSTANTIATE(float, int32_t, int32_t, int8_t, int8_t, float);
INSTANTIATE(float, int64_t, int32_t, int8_t, int8_t, float);
INSTANTIATE(float, int64_t, int64_t, int8_t, int8_t, float);
INSTANTIATE(float, int32_t, int32_t, _Float16, _Float16, float);
INSTANTIATE(float, int64_t, int32_t, _Float16, _Float16, float);
INSTANTIATE(float, int64_t, int64_t, _Float16, _Float16, float);
INSTANTIATE(float, int32_t, int32_t, _Float16, _Float16, _Float16);
INSTANTIATE(float, int64_t, int32_t, _Float16, _Float16, _Float16);
INSTANTIATE(float, int64_t, int64_t, _Float16, _Float16, _Float16);
INSTANTIATE(float, int32_t, int32_t, rocsparse_bfloat16, rocsparse_bfloat16, float);
INSTANTIATE(float, int64_t, int32_t, rocsparse_bfloat16, rocsparse_bfloat16, float);
INSTANTIATE(float, int64_t, int64_t, rocsparse_bfloat16, rocsparse_bfloat16, float);
INSTANTIATE(float, int32_t, int32_t, rocsparse_bfloat16, rocsparse_bfloat16, rocsparse_bfloat16);
INSTANTIATE(float, int64_t, int32_t, rocsparse_bfloat16, rocsparse_bfloat16, rocsparse_bfloat16);
INSTANTIATE(float, int64_t, int64_t, rocsparse_bfloat16, rocsparse_bfloat16, rocsparse_bfloat16);
INSTANTIATE(rocsparse_float_complex,
            int32_t,
            int32_t,
            float,
            rocsparse_float_complex,
            rocsparse_float_complex);
INSTANTIATE(rocsparse_float_complex,
            int64_t,
            int32_t,
            float,
            rocsparse_float_complex,
            rocsparse_float_complex);
INSTANTIATE(rocsparse_float_complex,
            int64_t,
            int64_t,
            float,
            rocsparse_float_complex,
            rocsparse_float_complex);
INSTANTIATE(double, int32_t, int32_t, float, double, double);
INSTANTIATE(double, int64_t, int32_t, float, double, double);
INSTANTIATE(double, int64_t, int64_t, float, double, double);
INSTANTIATE(rocsparse_double_complex,
            int32_t,
            int32_t,
            double,
            rocsparse_double_complex,
            rocsparse_double_complex);
INSTANTIATE(rocsparse_double_complex,
            int64_t,
            int32_t,
            double,
            rocsparse_double_complex,
            rocsparse_double_complex);
INSTANTIATE(rocsparse_double_complex,
            int64_t,
            int64_t,
            double,
            rocsparse_double_complex,
            rocsparse_double_complex);
INSTANTIATE(rocsparse_double_complex,
            int32_t,
            int32_t,
            rocsparse_float_complex,
            rocsparse_double_complex,
            rocsparse_double_complex);
INSTANTIATE(rocsparse_double_complex,
            int64_t,
            int32_t,
            rocsparse_float_complex,
            rocsparse_double_complex,
            rocsparse_double_complex);
INSTANTIATE(rocsparse_double_complex,
            int64_t,
            int64_t,
            rocsparse_float_complex,
            rocsparse_double_complex,
            rocsparse_double_complex);

#undef INSTANTIATE
