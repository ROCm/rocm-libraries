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

#ifndef ROCSPARSE_SDDMM_H
#define ROCSPARSE_SDDMM_H

#include "../../rocsparse-types.h"
#include "rocsparse/rocsparse-export.h"

#ifdef __cplusplus
extern "C" {
#endif

/*! \ingroup generic_module
*  \details
*  \p rocsparse_sddmm_buffer_size returns the size of the required buffer to execute the SDDMM operation from a given configuration.
*  This routine is used in conjunction with \ref rocsparse_sddmm_preprocess() and \ref rocsparse_sddmm().
*
*  \note
*  This routine does not support execution in a hipGraph context.
*
*  @param[in]
*  handle       handle to the rocSPARSE library context queue.
*  @param[in]
*  opA          dense matrix \f$A\f$ operation type.
*  @param[in]
*  opB          dense matrix \f$B\f$ operation type.
*  @param[in]
*  alpha        scalar \f$\alpha\f$.
*  @param[in]
*  mat_A        dense matrix \f$A\f$ descriptor.
*  @param[in]
*  mat_B        dense matrix \f$B\f$ descriptor.
*  @param[in]
*  beta         scalar \f$\beta\f$.
*  @param[inout]
*  mat_C        sparse matrix \f$C\f$ descriptor.
*  @param[in]
*  compute_type floating point precision for the SDDMM computation.
*  @param[in]
*  alg specification of the algorithm to use.
*  @param[out]
*  buffer_size  number of bytes of the temporary storage buffer.
*
*  \retval rocsparse_status_success the operation completed successfully.
*  \retval rocsparse_status_invalid_value the value of \p opA or \p opB is incorrect.
*  \retval rocsparse_status_invalid_handle the library context was not initialized.
*  \retval rocsparse_status_invalid_size the dimensions of \f$op(A)\f$ and \f$op(B)\f$ are
*          incompatible for multiplication, or the shape of their product does not match \p mat_C.
*  \retval rocsparse_status_invalid_pointer \p alpha and \p beta are invalid,
*          or the \p mat_A, \p mat_B, \p mat_C, or \p buffer_size pointer is invalid.
*  \retval rocsparse_status_not_implemented
*          \p opA == \ref rocsparse_operation_conjugate_transpose,
*          \p opB == \ref rocsparse_operation_conjugate_transpose, or the combination of
*          \p compute_type and the data and index types of \p mat_A, \p mat_B, and \p mat_C is
*          currently not supported.
*/
ROCSPARSE_EXPORT
rocsparse_status rocsparse_sddmm_buffer_size(rocsparse_handle            handle,
                                             rocsparse_operation         opA,
                                             rocsparse_operation         opB,
                                             const void*                 alpha,
                                             rocsparse_const_dnmat_descr mat_A,
                                             rocsparse_const_dnmat_descr mat_B,
                                             const void*                 beta,
                                             rocsparse_spmat_descr       mat_C,
                                             rocsparse_datatype          compute_type,
                                             rocsparse_sddmm_alg         alg,
                                             size_t*                     buffer_size);

/*! \ingroup generic_module
*  \details
*  \p rocsparse_sddmm_preprocess executes a part of the algorithm that can be calculated once in the context of multiple
*  calls of the \ref rocsparse_sddmm with the same sparsity pattern.
*
*  \note
*  This routine does not support execution in a hipGraph context.
*
*  @param[in]
*  handle       handle to the rocSPARSE library context queue.
*  @param[in]
*  opA          dense matrix \f$A\f$ operation type.
*  @param[in]
*  opB          dense matrix \f$B\f$ operation type.
*  @param[in]
*  alpha        scalar \f$\alpha\f$.
*  @param[in]
*  mat_A        dense matrix \f$A\f$ descriptor.
*  @param[in]
*  mat_B        dense matrix \f$B\f$ descriptor.
*  @param[in]
*  beta         scalar \f$\beta\f$.
*  @param[inout]
*  mat_C        sparse matrix \f$C\f$ descriptor.
*  @param[in]
*  compute_type floating point precision for the SDDMM computation.
*  @param[in]
*  alg specification of the algorithm to use.
*  @param[in]
*  temp_buffer  temporary storage buffer allocated by the user.
*  The size must be greater or equal to the size obtained with \ref rocsparse_sddmm_buffer_size.
*
*  \retval rocsparse_status_success the operation completed successfully.
*  \retval rocsparse_status_invalid_value the value of \p opA or \p opB is incorrect.
*  \retval rocsparse_status_invalid_handle the library context was not initialized.
*  \retval rocsparse_status_invalid_size the dimensions of \f$op(A)\f$ and \f$op(B)\f$ are
*          incompatible for multiplication, or the shape of their product does not match \p mat_C.
*  \retval rocsparse_status_invalid_pointer \p alpha and \p beta are invalid, or the
*          \p mat_A, \p mat_B, \p mat_C, or \p temp_buffer pointer is invalid.
*  \retval rocsparse_status_not_implemented
*          \p opA == \ref rocsparse_operation_conjugate_transpose,
*          \p opB == \ref rocsparse_operation_conjugate_transpose, or the combination of
*          \p compute_type and the data and index types of \p mat_A, \p mat_B, and \p mat_C is
*          currently not supported.
*/
ROCSPARSE_EXPORT
rocsparse_status rocsparse_sddmm_preprocess(rocsparse_handle            handle,
                                            rocsparse_operation         opA,
                                            rocsparse_operation         opB,
                                            const void*                 alpha,
                                            rocsparse_const_dnmat_descr mat_A,
                                            rocsparse_const_dnmat_descr mat_B,
                                            const void*                 beta,
                                            rocsparse_spmat_descr       mat_C,
                                            rocsparse_datatype          compute_type,
                                            rocsparse_sddmm_alg         alg,
                                            void*                       temp_buffer);

/*! \ingroup generic_module
*  \brief  Sampled Dense-Dense Matrix Multiplication.
*
*  \details
*  \p rocsparse_sddmm multiplies the scalar \f$\alpha\f$ with the dense
*  \f$m \times k\f$ matrix \f$op(A)\f$, the dense \f$k \times n\f$ matrix \f$op(B)\f$, filtered by the sparsity pattern
*  of the \f$m \times n\f$ sparse matrix \f$C\f$ and adds the result to \f$C\f$ scaled by
*  \f$\beta\f$. The final result is stored in the sparse \f$m \times n\f$ matrix \f$C\f$,
*  such that
*  \f[
*    C := \alpha ( op(A) \cdot op(B) ) \circ spy(C) + \beta C,
*  \f]
*  with
*  \f[
*    op(A) = \left\{
*    \begin{array}{ll}
*        A,   & \text{if op(A) == rocsparse_operation_none} \\
*        A^T, & \text{if op(A) == rocsparse_operation_transpose} \\
*    \end{array}
*    \right.
*  \f],
*  \f[
*    op(B) = \left\{
*    \begin{array}{ll}
*        B,   & \text{if op(B) == rocsparse_operation_none} \\
*        B^T, & \text{if op(B) == rocsparse_operation_transpose} \\
*    \end{array}
*    \right.
*  \f]
*   and
*  \f[
*    spy(C)_{ij} = \left\{
*    \begin{array}{ll}
*        1, & \text{ if (i, j) is a stored entry of C} \\
*        0, & \text{ otherwise} \\
*    \end{array}
*    \right.
*  \f]
*
*  Computing the above sampled dense-dense multiplication requires three steps to complete. First, call
*  \ref rocsparse_sddmm_buffer_size to determine the size of the required temporary storage buffer. Next,
*  allocate this buffer and call \ref rocsparse_sddmm_preprocess, which performs any analysis of the input matrices
*  that might be required. Finally, call \p rocsparse_sddmm to complete the computation. After all calls to
*  \p rocsparse_sddmm are complete, the temporary buffer can be deallocated.
*
*  \p rocsparse_sddmm supports different algorithms which can provide better performance for different matrices.
*
*  <table>
*  <tr><th>Algorithms                        <th>Deterministic  <th>Preprocessing  <th>Notes
*  <tr><td>rocsparse_sddmm_alg_default</td>  <td>Yes</td>       <td>No</td>        <td>Uses the sparsity pattern of matrix C to perform a limited set of dot products. </td>
*  <tr><td>rocsparse_sddmm_alg_dense</td>    <td>Yes</td>       <td>No</td>        <td>Explicitly converts the matrix C into a dense matrix to perform a dense matrix multiply and add. Requires rocSPARSE to be built with rocBLAS, otherwise \ref rocsparse_status_not_implemented is returned. Deprecated, will be removed in a future release. </td>
*  </table>
*
*  Currently, \p rocsparse_sddmm only supports the uniform precisions indicated in the table below. For the sparse matrix \f$C\f$, \p rocsparse_sddmm supports the index types
*  \ref rocsparse_indextype_i32 and \ref rocsparse_indextype_i64.
*
*  \par Uniform Precisions:
*  <table>
*  <tr><th>A / B / C / compute_type
*  <tr><td>rocsparse_datatype_f16_r
*  <tr><td>rocsparse_datatype_f32_r
*  <tr><td>rocsparse_datatype_f64_r
*  <tr><td>rocsparse_datatype_f32_c
*  <tr><td>rocsparse_datatype_f64_c
*  </table>
*
*  \par Mixed Precisions:
*  <table>
*  <tr><th>A / B                     <th>C                         <th>compute_type
*  <tr><td>rocsparse_datatype_f16_r  <td>rocsparse_datatype_f32_r  <td>rocsparse_datatype_f32_r
*  <tr><td>rocsparse_datatype_f16_r  <td>rocsparse_datatype_f16_r  <td>rocsparse_datatype_f32_r
*  <tr><td>rocsparse_datatype_bf16_r <td>rocsparse_datatype_f32_r  <td>rocsparse_datatype_f32_r
*  <tr><td>rocsparse_datatype_bf16_r <td>rocsparse_datatype_bf16_r <td>rocsparse_datatype_f32_r
*  </table>
*
*  \note
*  The sparse matrix formats currently supported are: \ref rocsparse_format_csr,
*  \ref rocsparse_format_csc, \ref rocsparse_format_coo, \ref rocsparse_format_coo_aos,
*  and \ref rocsparse_format_ell.
*
*  \note \p opA == \ref rocsparse_operation_conjugate_transpose is not supported.
*  \note \p opB == \ref rocsparse_operation_conjugate_transpose is not supported.
*
*  \note
*  If \f$\beta == 0\f$, the values of \f$C\f$ are not read and do not need to be initialized.
*  Only the sparsity pattern of \f$C\f$ is used.
*  If \f$\alpha == 0\f$, the values of \f$A\f$ and \f$B\f$ do not affect \f$C\f$.
*
*  \note
*  This routine supports execution in a hipGraph context only when \p alg == \ref rocsparse_sddmm_alg_default.
*
*  \note
*  Batched computation is supported for the \ref rocsparse_format_csr, \ref rocsparse_format_csc, 
*  \ref rocsparse_format_coo, \ref rocsparse_format_coo_aos and \ref rocsparse_format_ell
*  formats when \p alg == \ref rocsparse_sddmm_alg_default. The batch count is taken from the
*  sparse matrix \f$C\f$. Each of the dense matrices \f$A\f$ and \f$B\f$ must either
*  use the same batch count as \f$C\f$, or be configured with batch count 1 and
*  batch stride 0 in order to broadcast that operand across all batches of \f$C\f$.
*  Concretely, the following four configurations are accepted:
*  \f[
*    \begin{aligned}
*      &C_i = (A   \cdot B  ) \circ C_i, &&\text{(both A and B broadcast)} \\
*      &C_i = (A   \cdot B_i) \circ C_i, &&\text{(A broadcast)} \\
*      &C_i = (A_i \cdot B  ) \circ C_i, &&\text{(B broadcast)} \\
*      &C_i = (A_i \cdot B_i) \circ C_i, &&\text{(fully batched)}
*    \end{aligned}
*  \f]
*  Per-batch strides for the dense operands are configured via
*  \ref rocsparse_dnmat_set_strided_batch, while the per-batch strides for the
*  sparse output \f$C\f$ are configured with the format-specific routine:
*  \ref rocsparse_coo_set_strided_batch for \ref rocsparse_format_coo,
*  \ref rocsparse_csr_set_strided_batch for \ref rocsparse_format_csr,
*  \ref rocsparse_csc_set_strided_batch for \ref rocsparse_format_csc and 
*  \ref rocsparse_format_coo_aos, and
*  \ref rocsparse_ell_set_strided_batch for \ref rocsparse_format_ell.
*
*  For COO, \ref rocsparse_coo_set_strided_batch sets a single
*  per-batch stride that applies to all three COO buffers (row indices, column
*  indices and values); i.e. the row-index, column-index and value buffers of
*  batch \f$i\f$ are obtained from the base pointers by adding
*  \p i * \p batch_stride, and must therefore be laid out with the same stride.
*  The stride must be at least the per-batch nnz of \f$C\f$, and may be larger
*  to allow padding.
*
*  For CSR, \ref rocsparse_csr_set_strided_batch sets two independent per-batch
*  strides: \p offsets_batch_stride for the row offset buffer and
*  \p columns_values_batch_stride for the column-index and value buffers. The
*  row offset buffer of batch \f$i\f$ is obtained from the base pointer by adding
*  \p i * \p offsets_batch_stride, and the column-index and value buffers of
*  batch \f$i\f$ by adding \p i * \p columns_values_batch_stride. The offsets
*  stride must be at least \f$m + 1\f$, and the columns/values stride must be at
*  least the per-batch nnz of \f$C\f$; both may be larger to allow padding.
*
*  For CSC, \ref rocsparse_csc_set_strided_batch sets two independent per-batch
*  strides: \p offsets_batch_stride for the column offset buffer and
*  \p rows_values_batch_stride for the row-index and value buffers. The
*  column offset buffer of batch \f$i\f$ is obtained from the base pointer by adding
*  \p i * \p offsets_batch_stride, and the row-index and value buffers of
*  batch \f$i\f$ by adding \p i * \p rows_values_batch_stride. The offsets
*  stride must be at least \f$n + 1\f$, and the rows/values stride must be at
*  least the per-batch nnz of \f$C\f$; both may be larger to allow padding.
*
*  For COO AoS, \ref rocsparse_coo_set_strided_batch sets a single per-batch
*  stride \p batch_stride that is interpreted as the per-batch nnz stride of the
*  value buffer. Because the row and column indices are stored interleaved in a
*  single buffer (two index entries per nonzero), the interleaved index buffer of
*  batch \f$i\f$ is obtained from the base pointer by adding
*  \p i * (2 * \p batch_stride), while the value buffer of batch \f$i\f$ is
*  obtained by adding \p i * \p batch_stride. The stride must be at least the
*  per-batch nnz of \f$C\f$, and can be larger to allow padding.
*
*  For ELL, \ref rocsparse_ell_set_strided_batch sets a single per-batch stride
*  that applies to both ELL buffers (column indices and values); i.e. the
*  column-index and value buffers of batch \f$i\f$ are obtained from the base
*  pointers by adding \p i * \p batch_stride, and must therefore be laid out with
*  the same stride. The stride must be at least the per-batch nnz of \f$C\f$, and
*  may be larger to allow padding.
*
*  All other formats and algorithms currently return \ref rocsparse_status_not_implemented
*  when the batch count is greater than one.
*
*  @param[in]
*  handle       handle to the rocSPARSE library context queue.
*  @param[in]
*  opA          dense matrix \f$A\f$ operation type.
*  @param[in]
*  opB          dense matrix \f$B\f$ operation type.
*  @param[in]
*  alpha        scalar \f$\alpha\f$.
*  @param[in]
*  mat_A        dense matrix \f$A\f$ descriptor.
*  @param[in]
*  mat_B        dense matrix \f$B\f$ descriptor.
*  @param[in]
*  beta         scalar \f$\beta\f$.
*  @param[inout]
*  mat_C        sparse matrix \f$C\f$ descriptor.
*  @param[in]
*  compute_type floating point precision for the SDDMM computation.
*  @param[in]
*  alg specification of the algorithm to use.
*  @param[in]
*  temp_buffer  temporary storage buffer allocated by the user.
*  The size must be greater or equal to the size obtained with \ref rocsparse_sddmm_buffer_size.
*
*  \retval rocsparse_status_success the operation completed successfully.
*  \retval rocsparse_status_invalid_value the value of \p opA, \p opB, \p compute\_type, or \p alg is incorrect.
*  \retval rocsparse_status_invalid_handle the library context was not initialized.
*  \retval rocsparse_status_invalid_size the dimensions of \f$op(A)\f$ and \f$op(B)\f$ are
*          incompatible for multiplication, or the shape of their product does not match \p mat_C.
*  \retval rocsparse_status_invalid_pointer \p alpha and \p beta are invalid, or the
*          \p mat_A, \p mat_B, \p mat_C, or \p temp_buffer pointer is invalid.
*  \retval rocsparse_status_not_implemented
*          \p opA == \ref rocsparse_operation_conjugate_transpose,
*          \p opB == \ref rocsparse_operation_conjugate_transpose, or the combination of
*          \p compute_type and the data and index types of \p mat_A, \p mat_B, and \p mat_C is
*          currently not supported.
*
*  \par Example
*  This example performs a sampled dense-dense matrix product, \f$C := \alpha ( A \cdot B ) \circ spy(C) + \beta C\f$
*  where \f$\circ\f$ is the Hadamard product.
*  \snippet example_rocsparse_sddmm.cpp doc example
*/
ROCSPARSE_EXPORT
rocsparse_status rocsparse_sddmm(rocsparse_handle            handle,
                                 rocsparse_operation         opA,
                                 rocsparse_operation         opB,
                                 const void*                 alpha,
                                 rocsparse_const_dnmat_descr mat_A,
                                 rocsparse_const_dnmat_descr mat_B,
                                 const void*                 beta,
                                 rocsparse_spmat_descr       mat_C,
                                 rocsparse_datatype          compute_type,
                                 rocsparse_sddmm_alg         alg,
                                 void*                       temp_buffer);

#ifdef __cplusplus
}
#endif

#endif /* ROCSPARSE_SDDMM_H */
