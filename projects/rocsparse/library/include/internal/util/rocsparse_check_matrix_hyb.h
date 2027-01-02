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

#ifndef ROCSPARSE_CHECK_MATRIX_HYB_H
#define ROCSPARSE_CHECK_MATRIX_HYB_H

#include "../../rocsparse-types.h"
#include "rocsparse/rocsparse-export.h"

#ifdef __cplusplus
extern "C" {
#endif

/*! \ingroup utility_module
*  \brief Check matrix to see if it is valid.
*
*  \details
*  \p rocsparse_check_matrix_hyb_buffer_size computes the required buffer size needed when
*  calling \ref rocsparse_check_matrix_hyb.
*
*  \note
*  This routine does not support execution in a hipGraph context.
*
*  @param[in]
*  handle      handle to the rocSPARSE library context queue.
*  @param[in]
*  hyb         matrix in HYB storage format.
*  @param[in]
*  idx_base    \ref rocsparse_index_base_zero or \ref rocsparse_index_base_one.
*  @param[in]
*  matrix_type \ref rocsparse_matrix_type_general. The other matrix types return
*              \ref rocsparse_status_invalid_value.
*  @param[in]
*  uplo        \ref rocsparse_fill_mode_lower or \ref rocsparse_fill_mode_upper.
*  @param[in]
*  storage     \ref rocsparse_storage_mode_sorted or \ref rocsparse_storage_mode_unsorted.
*  @param[out]
*  buffer_size number of bytes of the temporary storage buffer required by
*              rocsparse_check_matrix_hyb().
*              The size depends on \p storage and can be larger for
*              \ref rocsparse_storage_mode_unsorted, so query it with the storage mode
*              that is passed to the check. The size can be 0, for example for an empty
*              matrix; rocsparse_check_matrix_hyb() still requires a non-null
*              \p temp_buffer, and any valid device pointer works.
*
*  \retval rocsparse_status_success the operation completed successfully.
*  \retval rocsparse_status_invalid_handle the library context was not initialized.
*  \retval rocsparse_status_invalid_value \p idx_base, \p matrix_type, \p uplo, or \p storage is invalid.
*  \retval rocsparse_status_invalid_pointer \p hyb or \p buffer_size pointer is invalid.
*  \retval rocsparse_status_not_implemented \p storage is \ref rocsparse_storage_mode_unsorted,
*          the ELL part of \p hyb has at least one row, and its ELL width is above
*          2^32 - 4096, which needs a 64-bit \c rocsparse_int.
*/
ROCSPARSE_EXPORT
rocsparse_status rocsparse_check_matrix_hyb_buffer_size(rocsparse_handle        handle,
                                                        const rocsparse_hyb_mat hyb,
                                                        rocsparse_index_base    idx_base,
                                                        rocsparse_matrix_type   matrix_type,
                                                        rocsparse_fill_mode     uplo,
                                                        rocsparse_storage_mode  storage,
                                                        size_t*                 buffer_size);

/*! \ingroup utility_module
*  \brief Check matrix to see if it is valid.
*
*  \details
*  \p rocsparse_check_matrix_hyb checks whether the input HYB matrix is valid. It performs basic sanity checks on the input
*  matrix and tries to detect issues in the data. This includes looking for 'nan' or 'inf' values in the data arrays,
*  invalid row/column indices, whether there are duplicate indices, or whether
*  the row/column indices are not sorted when they should be. If an issue is found, it is written to the \p data_status
*  parameter.
*
*  Performing the above checks involves two steps. First, call \p rocsparse_Xcheck_matrix_hyb_buffer_size
*  to determine the required buffer size. Then allocate this buffer and pass it to \p rocsparse_Xcheck_matrix_hyb.
*  Any issues detected will be written to the \p data_status parameter, which is always a host variable regardless of the pointer mode.
*
*  The ELL and COO parts are checked separately. A coordinate that is stored once in the ELL part and once in the COO
*  part is not reported as a duplicate entry. The COO part is checked only when the ELL part has no issue, so an issue
*  in the ELL part is reported even if the COO part also has one.
*
*  \note
*  This routine does not support execution in a hipGraph context.
*
*  @param[in]
*  handle      handle to the rocSPARSE library context queue.
*  @param[in]
*  hyb         matrix in HYB storage format.
*  @param[in]
*  idx_base    \ref rocsparse_index_base_zero or \ref rocsparse_index_base_one.
*  @param[in]
*  matrix_type \ref rocsparse_matrix_type_general. The other matrix types return
*              \ref rocsparse_status_invalid_value.
*  @param[in]
*  uplo        \ref rocsparse_fill_mode_lower or \ref rocsparse_fill_mode_upper.
*  @param[in]
*  storage     \ref rocsparse_storage_mode_sorted or \ref rocsparse_storage_mode_unsorted.
*  @param[out]
*  data_status modified to indicate the status of the data.
*  @param[in]
*  temp_buffer temporary storage buffer allocated by the user, of the size returned by
*              rocsparse_check_matrix_hyb_buffer_size(). It must not be nullptr, even when
*              that size is 0; any valid device pointer works then.
*
*  \retval rocsparse_status_success the operation completed successfully.
*  \retval rocsparse_status_invalid_handle the library context was not initialized.
*  \retval rocsparse_status_invalid_value \p idx_base, \p matrix_type, \p uplo, or \p storage is invalid.
*  \retval rocsparse_status_invalid_pointer \p hyb, \p data_status, or \p temp_buffer pointer is
*          invalid.
*  \retval rocsparse_status_not_implemented \p storage is \ref rocsparse_storage_mode_unsorted,
*          the ELL part of \p hyb has at least one row, and its ELL width is above
*          2^32 - 4096, which needs a 64-bit \c rocsparse_int.
*/
ROCSPARSE_EXPORT
rocsparse_status rocsparse_check_matrix_hyb(rocsparse_handle        handle,
                                            const rocsparse_hyb_mat hyb,
                                            rocsparse_index_base    idx_base,
                                            rocsparse_matrix_type   matrix_type,
                                            rocsparse_fill_mode     uplo,
                                            rocsparse_storage_mode  storage,
                                            rocsparse_data_status*  data_status,
                                            void*                   temp_buffer);

#ifdef __cplusplus
}
#endif

#endif /* ROCSPARSE_CHECK_MATRIX_HYB_H */
