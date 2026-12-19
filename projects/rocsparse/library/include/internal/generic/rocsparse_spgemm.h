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

#ifndef ROCSPARSE_SPGEMM_H
#define ROCSPARSE_SPGEMM_H

#include "../../rocsparse-types.h"
#include "rocsparse/rocsparse-export.h"

#ifdef __cplusplus
extern "C" {
#endif

/*! \ingroup generic_module
*  \brief Sparse matrix sparse matrix multiplication.
*
*  \details
*  \p rocsparse_spgemm multiplies the scalar \f$\alpha\f$ with the sparse
*  \f$m \times k\f$ matrix \f$op(A)\f$ and the sparse \f$k \times n\f$ matrix \f$op(B)\f$ and
*  adds the result to the sparse \f$m \times n\f$ matrix \f$D\f$ that is multiplied by
*  \f$\beta\f$. The final result is stored in the sparse \f$m \times n\f$ matrix \f$C\f$,
*  such that
*  \f[
*    C := \alpha \cdot op(A) \cdot op(B) + \beta \cdot D,
*  \f]
*  with
*  \f[
*    op(A) = \left\{
*    \begin{array}{ll}
*        A,   & \text{if trans_A == rocsparse_operation_none}
*    \end{array}
*    \right.
*  \f]
*  and
*  \f[
*    op(B) = \left\{
*    \begin{array}{ll}
*        B,   & \text{if trans_B == rocsparse_operation_none}
*    \end{array}
*    \right.
*  \f]
*
*  \p rocsparse_spgemm requires three stages to complete. First, pass the \ref rocsparse_spgemm_stage_buffer_size
*  stage to determine the size of the required temporary storage buffer. Next, allocate this buffer and call
*  \p rocsparse_spgemm again with the \ref rocsparse_spgemm_stage_nnz stage, which will determine the number of non-zeros
*  in \f$C\f$. This stage will also fill in the row pointer array of \f$C\f$. Now that the number of non-zeros in \f$C\f$
*  is known, allocate space for the column indices and values arrays of \f$C\f$. Finally, call
*  \p rocsparse_spgemm with the \ref rocsparse_spgemm_stage_compute stage to perform the actual computation, which fills in
*  the column indices and values arrays of \f$C\f$. After all calls to \p rocsparse_spgemm are complete, the temporary buffer
*  can be deallocated.
*
*  Alternatively, it is possible to perform sparse matrix products multiple times with matrices having the same sparsity
*  pattern with different values. In this scenario, the process begins like before. First, call \p rocsparse_spgemm
*  with stage \ref rocsparse_spgemm_stage_buffer_size to determine the required buffer size. Then allocate this buffer
*  and call \p rocsparse_spgemm with the stage \ref rocsparse_spgemm_stage_nnz to determine the number of non-zeros in \f$C\f$
*  and allocate the \f$C\f$ column indices and values arrays. Now, however, call \p rocsparse_spgemm with the
*  \ref rocsparse_spgemm_stage_symbolic stage, which will fill in the column indices array of \f$C\f$ but not the values array.
*  It is then possible to repeatedly change the values of \f$A\f$, \f$B\f$, and \f$D\f$ and call \p rocsparse_spgemm with
*  the \ref rocsparse_spgemm_stage_numeric stage, which fills the values array of \f$C\f$. The use of the extra
*  \ref rocsparse_spgemm_stage_symbolic and \ref rocsparse_spgemm_stage_numeric stages allows users to compute the sparsity pattern
*  of \f$C\f$ once, but compute the values multiple times.
*
*  \p rocsparse_spgemm supports multiple combinations of data types and compute types. The tables below indicate the currently
*  supported different data types that can be used for the sparse matrices \f$op(A)\f$, \f$op(B)\f$, \f$C\f$, and \f$D\f$,
*  and the compute type for \f$\alpha\f$ and \f$\beta\f$. The advantage of using different data types is to save on
*  memory bandwidth and storage when a user application allows, while performing the actual computation in a higher precision.
*
*  \par Uniform Precisions:
*  <table>
*  <tr><th>A / B / C / D / compute_type
*  <tr><td>rocsparse_datatype_f16_r
*  <tr><td>rocsparse_datatype_bf16_r
*  <tr><td>rocsparse_datatype_f32_r
*  <tr><td>rocsparse_datatype_f64_r
*  <tr><td>rocsparse_datatype_f32_c
*  <tr><td>rocsparse_datatype_f64_c
*  </table>
*
*  \p rocsparse_spgemm supports \ref rocsparse_indextype_i32 and \ref rocsparse_indextype_i64 index precisions for storing the row
*  pointer and column indices arrays of the sparse matrices.
*
*  In general, when multiplying two sparse matrices together, it is possible that the resulting matrix will require a
*  larger index representation to store correctly. For example, when multiplying \f$A \times B\f$ using
*  \ref rocsparse_indextype_i32 index types for the row pointer and column indices arrays, it might be the case that the row pointer
*  of the resulting \f$C\f$ matrix would require index precision \ref rocsparse_indextype_i64. This is currently not supported.
*  In this scenario, the \f$A\f$ and \f$B\f$ matrices need to be stored using the higher index precision.
*
*  \note
*  This function does not produce deterministic results.
*
*  \note SpGEMM requires three stages to complete. The first stage,
*  \ref rocsparse_spgemm_stage_buffer_size, will return the size of the temporary storage buffer
*  that is required for subsequent calls to \ref rocsparse_spgemm. The second stage,
*  \ref rocsparse_spgemm_stage_nnz, will determine the number of non-zero elements of the
*  resulting \f$C\f$ matrix. If the sparsity pattern of \f$C\f$ is already known, this
*  stage can be skipped. In the final stage, \ref rocsparse_spgemm_stage_compute, the actual
*  computation is performed.
*  \note At the buffer size stage, pass a null \p alpha pointer to compute only
*  \f$C = \beta \cdot D\f$, or a null \p beta pointer to compute only
*  \f$C = \alpha \cdot op(A) \cdot op(B)\f$. The pointers cannot both be null.
*  A pointer to a scalar whose value is zero does not exclude that term from
*  the sparsity pattern or disable the storage checks below.
*  The buffer size stage also omits the product if the inner dimension is
*  zero or either factor has no stored entries, and omits \f$D\f$ if it has
*  no stored entries. The compute and numeric stages require a non-null scalar
*  pointer for each remaining term. The nnz and symbolic stages ignore both scalars.
*  \note Currently only CSR and BSR formats are supported.
*  \note If \ref rocsparse_spgemm_stage_symbolic is selected, then only the symbolic computation is performed.
*  \note If \ref rocsparse_spgemm_stage_numeric is selected, then only the numeric computation is performed.
*  \note For the \ref rocsparse_spgemm_stage_symbolic and \ref rocsparse_spgemm_stage_numeric stages, only the
*  CSR matrix format is currently supported.
*  \note You may pass the same sparse matrix for \f$C\f$ and \f$D\f$ when the result
*  has the same sparsity pattern as \f$D\f$ and \f$D\f$ has no duplicate entries.
*  If \p beta is null or \f$D\f$ is empty at the buffer size stage, \f$D\f$ is not
*  an input. You may reuse its descriptor for a different result pattern by running
*  \ref rocsparse_spgemm_stage_nnz and providing storage for the resulting column
*  indices and values. If you skip that stage, the stored entry count and row
*  offsets of \f$C\f$ must already match the product exactly.
*  \note The buffer size stage selects the multiply-add path when \p alpha and \p beta
*  are not null, the inner dimension is nonzero, and \f$A\f$, \f$B\f$, and \f$D\f$ each
*  have at least one stored entry. For BSR, the dimension and entries are counted in
*  blocks. On this path, the result has the pattern of \f$D\f$ exactly when the
*  pattern of \f$op(A) \cdot op(B)\f$ is contained in that of \f$D\f$.
*  Separate descriptors that share storage must also have matching patterns.
*  The following checks apply even to separate descriptors:
*  - If \f$C\f$ and \f$D\f$ share their row pointer array, \ref rocsparse_spgemm_stage_nnz
*    checks the sparsity pattern. If the product's pattern is not contained in that of
*    \f$D\f$, it returns \ref rocsparse_status_invalid_value and leaves the matrix
*    unchanged. The other stages do not check the pattern.
*  - If \f$C\f$ and \f$D\f$ share their column index array, the CSR symbolic
*    stage requires a sorted \f$D\f$. The CSR and BSR compute stages also
*    require a sorted \f$D\f$ if their value arrays are separate. Otherwise,
*    sorting the shared columns would pair the values of \f$D\f$ with the
*    wrong columns.
*
*  \note If \p beta is not null and \f$D\f$ has stored entries at the buffer size
*  stage, \f$C\f$ and \f$D\f$ must use the same index base when they share either
*  the row pointer array or the column index array. Every stage checks for such
*  sharing and returns \ref rocsparse_status_invalid_value if the bases differ.
*  \note Currently, only \p trans_A == \ref rocsparse_operation_none is supported.
*  \note Currently, only \p trans_B == \ref rocsparse_operation_none is supported.
*  \note This function is non-blocking and executed asynchronously with respect to the
*        host. It can return before the actual computation has finished.
*  \note The nnz stage sizes each row's hash table from the number of intermediate
*  products plus the entries of \f$D\f$ being added, before combining equal columns.
*  The CSR compute, symbolic, and numeric stages use the output row length instead.
*  The symbolic table holds only indices, so a row that fits in shared memory in
*  symbolic may require the bitmap algorithm in numeric. The bitmap algorithm
*  requires sorted storage and allocates additional device memory during the call.
*  \ref rocsparse_status_memory_error is returned if it cannot be allocated.
*  \note In BSR compute, the multipass algorithm stops at the first block
*  column beyond each chunk. It requires sorted \f$B\f$ and, if added,
*  sorted \f$D\f$ only if the number of block columns of \f$C\f$ exceeds
*  the chunk width selected for any block row. When all block columns fit
*  in one chunk, the algorithm reads the entire row before writing it.
*
*  \note
*  This routine does not support execution in a hipGraph context.
*
*  \note
*  This routine does not support batched computation.
*
*  @param[in]
*  handle       handle to the rocSPARSE library context queue.
*  @param[in]
*  trans_A      sparse matrix \f$A\f$ operation type.
*  @param[in]
*  trans_B      sparse matrix \f$B\f$ operation type.
*  @param[in]
*  alpha        pointer to the scalar \f$\alpha\f$. Pass null at the buffer size
*               stage to omit the product.
*  @param[in]
*  A            sparse matrix \f$A\f$ descriptor.
*  @param[in]
*  B            sparse matrix \f$B\f$ descriptor.
*  @param[in]
*  beta         pointer to the scalar \f$\beta\f$. Pass null at the buffer size
*               stage to omit \f$D\f$.
*  @param[in]
*  D            sparse matrix \f$D\f$ descriptor.
*  @param[out]
*  C            sparse matrix \f$C\f$ descriptor.
*  @param[in]
*  compute_type floating point precision for the SpGEMM computation.
*  @param[in]
*  alg          SpGEMM algorithm for the SpGEMM computation.
*  @param[in]
*  stage        SpGEMM stage for the SpGEMM computation.
*  @param[out]
*  buffer_size  number of bytes of the temporary storage buffer. buffer_size is set when
*               \p temp_buffer is nullptr.
*  @param[in]
*  temp_buffer  temporary storage buffer allocated by the user. When a nullptr is passed,
*               the required allocation size (in bytes) is written to \p buffer_size and the
*               function returns without performing the SpGEMM operation.
*
*  \retval rocsparse_status_success the operation completed successfully.
*  \retval rocsparse_status_invalid_handle the library context was not initialized.
*  \retval rocsparse_status_invalid_pointer \p alpha and \p beta are both null at the
*          buffer size stage, a required scalar pointer is null at compute or numeric, or the
*          \p A, \p B, \p D, \p C, or \p buffer_size pointer is invalid.
*  \retval rocsparse_status_invalid_value in the \ref rocsparse_spgemm_stage_nnz stage
*          on the multiply-add path described above, \f$C\f$ and \f$D\f$
*          share their row pointer array and the sparsity pattern of
*          \f$op(A) \cdot op(B)\f$ is not contained in that of \f$D\f$; or, in any stage,
*          \f$D\f$ is added and \f$C\f$ and \f$D\f$ have different index bases
*          but share a row pointer or column index array.
*  \retval rocsparse_status_memory_error additional buffer for long rows could not be
*          allocated.
*  \retval rocsparse_status_requires_sorted_storage a row uses the bitmap algorithm
*          or a BSR multipass chunk narrower than the number of block columns,
*          and \f$B\f$, \f$D\f$ (if added), or
*          \f$C\f$ (numeric stage only) is unsorted; or, on the multiply-add
*          path, \f$C\f$ shares the columns of an unsorted \f$D\f$ in CSR
*          symbolic or shares its columns but not its values in CSR or BSR compute.
*          The compute, symbolic, and numeric stages return this status before
*          writing any row of \f$C\f$.
*  \retval rocsparse_status_not_implemented
*          \p trans_A != \ref rocsparse_operation_none or
*          \p trans_B != \ref rocsparse_operation_none.
*
*  \par Example
*  \snippet example_rocsparse_spgemm.cpp doc example
*/
ROCSPARSE_EXPORT
rocsparse_status rocsparse_spgemm(rocsparse_handle            handle,
                                  rocsparse_operation         trans_A,
                                  rocsparse_operation         trans_B,
                                  const void*                 alpha,
                                  rocsparse_const_spmat_descr A,
                                  rocsparse_const_spmat_descr B,
                                  const void*                 beta,
                                  rocsparse_const_spmat_descr D,
                                  rocsparse_spmat_descr       C,
                                  rocsparse_datatype          compute_type,
                                  rocsparse_spgemm_alg        alg,
                                  rocsparse_spgemm_stage      stage,
                                  size_t*                     buffer_size,
                                  void*                       temp_buffer);

#ifdef __cplusplus
}
#endif

#endif /* ROCSPARSE_SPGEMM_H */
