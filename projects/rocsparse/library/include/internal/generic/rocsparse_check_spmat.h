/*! \file */
/* ************************************************************************
 * Copyright (C) 2023-2026 Advanced Micro Devices, Inc. All rights Reserved.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the Software), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED AS IS, WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
 * THE SOFTWARE.
 *
 * ************************************************************************ */

#ifndef ROCSPARSE_CHECK_SPMAT_H
#define ROCSPARSE_CHECK_SPMAT_H

#include "../../rocsparse-types.h"
#include "rocsparse/rocsparse-export.h"

#ifdef __cplusplus
extern "C" {
#endif

/*! \ingroup generic_module
*  \brief Check matrix to see if it is valid.
*
*  \details
*  \p rocsparse_check_spmat checks whether the input matrix is valid.
*
*  \p rocsparse_check_spmat requires two steps to complete. First, call \p rocsparse_check_spmat
*  with the stage parameter set to \ref rocsparse_check_spmat_stage_buffer_size, which determines the
*  size of the temporary buffer needed in the second step. Allocate this buffer and call
*  \p rocsparse_check_spmat with the stage parameter set to \ref rocsparse_check_spmat_stage_compute,
*  which checks the input matrix for errors. Any detected errors in the input matrix are reported in the
*  \p data_status (passed to the function as a host pointer).
*
*  \par Uniform Precisions:
*  <table>
*  <tr><th>A
*  <tr><td>rocsparse_datatype_f32_r
*  <tr><td>rocsparse_datatype_f64_r
*  <tr><td>rocsparse_datatype_f32_c
*  <tr><td>rocsparse_datatype_f64_c
*  </table>
*
*  \note
*  This function writes the required allocation size (in bytes) to \p buffer_size and
*  returns without performing the checking operation when \p stage is equal to
*  \ref rocsparse_check_spmat_stage_buffer_size.
*
*  \note
*  The sparse matrix formats currently supported are: \p rocsparse_format_coo, \p rocsparse_format_csr,
*  \p rocsparse_format_csc, \p rocsparse_format_ell, and \p rocsparse_format_bsr.
*
*  \note check_spmat requires two stages to complete. The first stage
*  \ref rocsparse_check_spmat_stage_buffer_size will return the size of the temporary storage buffer
*  that is required for subsequent calls to \ref rocsparse_check_spmat.
*  In the final stage \ref rocsparse_check_spmat_stage_compute, the actual computation is performed.
*
*  \note
*  The size of the temporary storage buffer depends on the \ref rocsparse_spmat_storage_mode attribute
*  of \p mat: unsorted storage can need a larger buffer than sorted storage, for example for COO and ELL
*  matrices. Set the storage mode before the buffer size stage. After changing it, repeat the buffer
*  size stage and allocate a buffer of the new size before the compute stage. The compute stage cannot
*  check the size of the buffer it is given.
*
*  \note
*  This routine does not support execution in a hipGraph context.
*
*  \note
*  This routine does not support batched computation.
*
*  @param[in]
*  handle      handle to the rocSPARSE library context queue.
*  @param[in]
*  mat         matrix descriptor.
*  @param[out]
*  data_status modified to indicate the status of the data.
*  @param[in]
*  stage       check_matrix stage for the matrix computation.
*  @param[out]
*  buffer_size number of bytes of the temporary storage buffer. When \p stage is
*              \ref rocsparse_check_spmat_stage_buffer_size, the required size is written to
*              \p buffer_size, which must not be nullptr. The
*              \ref rocsparse_check_spmat_stage_compute stage does not use \p buffer_size.
*  @param[in]
*  temp_buffer temporary storage buffer allocated by the user, of the size returned by the
*              \ref rocsparse_check_spmat_stage_buffer_size stage. Only the
*              \ref rocsparse_check_spmat_stage_compute stage uses \p temp_buffer; the buffer
*              size stage ignores it. The stage is selected by \p stage only: a compute stage
*              call with a nullptr \p temp_buffer does not query the buffer size, and returns
*              \ref rocsparse_status_invalid_pointer for CSR, CSC, ELL and BSR matrices, and for
*              COO matrices with at least one entry. \p buffer_size and \p temp_buffer cannot
*              both be nullptr in either stage. The buffer size can be 0, for example for an
*              empty matrix. The compute stage still requires a non-null \p temp_buffer for
*              CSR, CSC, ELL and BSR matrices; any valid device pointer works.
*
*  \retval     rocsparse_status_success the operation completed successfully.
*  \retval     rocsparse_status_invalid_handle the library context was not initialized.
*  \retval     rocsparse_status_invalid_pointer \p mat, \p buffer_size, \p temp_buffer, or \p data_status pointer
*              is invalid.
*  \retval     rocsparse_status_invalid_value the value of \p stage is incorrect, or \p mat is an ELL
*              matrix whose \ref rocsparse_spmat_matrix_type is not \ref rocsparse_matrix_type_general.
*  \retval     rocsparse_status_invalid_size \p mat is a COO, CSR or CSC matrix that is not square,
*              or a BSR matrix with different numbers of block rows and block columns (compute
*              stage), and its \ref rocsparse_spmat_matrix_type is not
*              \ref rocsparse_matrix_type_general.
*  \retval     rocsparse_status_not_initialized \p mat is not initialized.
*  \retval     rocsparse_status_not_implemented the format, index types, or data type of \p mat are not
*              supported, \p mat is batched, or a size of \p mat does not fit the index type that
*              holds it: the number of rows or columns (of blocks for BSR), the BSR block
*              dimension, or the ELL width does not fit the column index type (the row index
*              type for CSC), or the number of stored entries of a CSR, CSC or BSR matrix does
*              not fit its offset type. It is also returned for an ELL matrix with
*              \ref rocsparse_storage_mode_unsorted, at least one row, and an ELL width above
*              2^32 - 4096. Both stages return it.
*
*  \par Example
*  This example checks whether a matrix is upper triangular. The matrix passed to
*  \ref rocsparse_check_spmat is invalid because it contains an entry in the lower triangular
*  part of the matrix.
*  \snippet example_rocsparse_check_spmat.cpp doc example
*/
ROCSPARSE_EXPORT
rocsparse_status rocsparse_check_spmat(rocsparse_handle            handle,
                                       rocsparse_const_spmat_descr mat,
                                       rocsparse_data_status*      data_status,
                                       rocsparse_check_spmat_stage stage,
                                       size_t*                     buffer_size,
                                       void*                       temp_buffer);
#ifdef __cplusplus
}
#endif

#endif /* ROCSPARSE_CHECK_SPMAT_H */
