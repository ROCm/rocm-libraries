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

#ifndef ROCSPARSE_SPSV_H
#define ROCSPARSE_SPSV_H

#include "../../rocsparse-types.h"
#include "rocsparse/rocsparse-export.h"

#ifdef __cplusplus
extern "C" {
#endif

/*! \ingroup generic_module
*  \brief Sparse triangular system solve.
*
*  \details
*  \p rocsparse_spsv solves a triangular linear system of equations defined by a sparse \f$m \times m\f$ square matrix \f$op(A)\f$,
*  given in CSR, COO, CSC, or ELL storage format, such that
*  \f[
*    op(A) \cdot y = \alpha \cdot x,
*  \f]
*  with
*  \f[
*    op(A) = \left\{
*    \begin{array}{ll}
*        A,   & \text{if trans == rocsparse_operation_none} \\
*        A^T, & \text{if trans == rocsparse_operation_transpose} \\
*        A^H, & \text{if trans == rocsparse_operation_conjugate_transpose}
*    \end{array}
*    \right.
*  \f]
*  and where \f$y\f$ is the dense solution vector and \f$x\f$ is the dense right-hand side vector.
*
*  Performing the above operation requires three stages. First, \p rocsparse_spsv must be called with the stage
*  \ref rocsparse_spsv_stage_buffer_size, which will determine the size of the required temporary storage buffer.
*  The user then allocates this buffer and calls \p rocsparse_spsv with the stage \ref rocsparse_spsv_stage_preprocess,
*  which will perform analysis on the sparse matrix \f$op(A)\f$. Finally, complete the computation by calling
*  \p rocsparse_spsv with the stage \ref rocsparse_spsv_stage_compute. The buffer size, buffer allocation, and preprocess
*  stages only need to be called once for a given sparse matrix \f$op(A)\f$, while the computation stage can be repeatedly
*  used with different \f$x\f$ and \f$y\f$ vectors.
*
*  \p rocsparse_spsv supports the following algorithms:
*
*  <table>
*  <tr><th>Algorithm                            <th>Format  <th>Deterministic  <th>Notes
*  <tr><td>rocsparse_spsv_alg_default</td>      <td>All</td> <td>Yes</td>        <td>Algorithm 1 of the format of the matrix. </td>
*  <tr><td>rocsparse_spsv_alg_csr_alg1</td>     <td>CSR</td> <td>Yes</td>        <td>With transpose or conjugate transpose, the analysis builds the transposed structure and every solve gathers the matrix values. </td>
*  <tr><td>rocsparse_spsv_alg_csr_alg2</td>     <td>CSR</td> <td>No</td>         <td>Without transpose, same as \ref rocsparse_spsv_alg_csr_alg1. With transpose or conjugate transpose, the transposed structure is not built: once an unknown is computed, its row of the matrix updates the unknowns that depend on it, and the analysis requires a single pass over the matrix. Atomic additions are used, so the results are not bitwise reproducible. </td>
*  <tr><td>rocsparse_spsv_alg_csc_alg1</td>     <td>CSC</td> <td>Yes</td>        <td>Without transpose, the analysis builds the transposed structure and every solve gathers the matrix values. </td>
*  <tr><td>rocsparse_spsv_alg_csc_alg2</td>     <td>CSC</td> <td>No</td>         <td>With transpose or conjugate transpose, same as \ref rocsparse_spsv_alg_csc_alg1. Without transpose, the transposed structure is not built: once an unknown is computed, its column of the matrix updates the unknowns that depend on it, and the analysis requires a single pass over the matrix. Atomic additions are used, so the results are not bitwise reproducible. </td>
*  </table>
*
*  An algorithm for another format than the one of the matrix returns \ref rocsparse_status_invalid_value.
*  The algorithms other than \ref rocsparse_spsv_alg_default are declared only if rocSPARSE is built with the
*  \p BUILD_WITH_SPTRSV_CSC CMake option (ON by default).
*
*  The buffer size and the analysis depend on the algorithm. For a given matrix, the same \p alg must be passed to
*  the three stages, and the buffer must have the size returned by the \ref rocsparse_spsv_stage_buffer_size stage
*  with this algorithm.
*
*  \p rocsparse_spsv supports \ref rocsparse_indextype_i32 and \ref rocsparse_indextype_i64 index types for
*  storing the row pointer and column indices arrays of the sparse matrices. \p rocsparse_spsv supports the following
*  data types for \f$op(A)\f$, \f$x\f$, \f$y\f$ and compute types for \f$\alpha\f$:
*
*  \par Uniform Precisions:
*  <table>
*  <tr><th>A / X / Y / compute_type
*  <tr><td>rocsparse_datatype_f32_r
*  <tr><td>rocsparse_datatype_f64_r
*  <tr><td>rocsparse_datatype_f32_c
*  <tr><td>rocsparse_datatype_f64_c
*  </table>
*
*  \note
*  The sparse matrix formats currently supported are: \ref rocsparse_format_coo, \ref rocsparse_format_csr, \ref rocsparse_format_csc, and \ref rocsparse_format_ell.
*
*  \note
*  Only the \ref rocsparse_spsv_stage_buffer_size stage and the \ref rocsparse_spsv_stage_compute stage are non-blocking
*  and executed asynchronously with respect to the host. They can return before the actual computation has finished.
*  The \ref rocsparse_spsv_stage_preprocess stage is blocking with respect to the host.
*
*  \note
*  \ref rocsparse_format_ell only supports \p trans == \ref rocsparse_operation_none. Transposing an ELL matrix does not
*  preserve its width, so the transposed operations return \ref rocsparse_status_not_implemented for that format.
*
*  \note
*  Only the \ref rocsparse_spsv_stage_buffer_size stage and the \ref rocsparse_spsv_stage_compute stage
*  support execution in a hipGraph context. The \ref rocsparse_spsv_stage_preprocess stage does not support hipGraph.
*
*  \note
*  This routine does not support batched computation.
*
*  @param[in]
*  handle       handle to the rocSPARSE library context queue.
*  @param[in]
*  trans        matrix operation type.
*  @param[in]
*  alpha        scalar \f$\alpha\f$.
*  @param[in]
*  mat          matrix descriptor.
*  @param[in]
*  x            vector descriptor.
*  @param[inout]
*  y            vector descriptor.
*  @param[in]
*  compute_type floating point precision for the SpSV computation.
*  @param[in]
*  alg          SpSV algorithm for the SpSV computation.
*  @param[in]
*  stage        SpSV stage for the SpSV computation.
*  @param[out]
*  buffer_size  number of bytes of the temporary storage buffer.
*  @param[in]
*  temp_buffer  temporary storage buffer allocated by the user. When the
*               \ref rocsparse_spsv_stage_buffer_size stage is passed,
*               the required allocation size (in bytes) is written to \p buffer_size and the
*               function returns without performing the SpSV operation.
*               This buffer is non-persistent, and no data is stored in it. Therefore, this memory
*               can be freed or reused for other tasks between the analysis phase and the compute phase.
*
*  \retval      rocsparse_status_success the operation completed successfully.
*  \retval      rocsparse_status_invalid_handle the library context was not initialized.
*  \retval      rocsparse_status_invalid_pointer \p alpha, \p mat, \p x, \p y, or
*               \p buffer_size pointer is invalid, or the \ref rocsparse_spsv_stage_compute stage is
*               called without a \ref rocsparse_spsv_stage_preprocess stage with the same \p alg.
*  \retval      rocsparse_status_invalid_value \p trans, \p alg, or \p stage is invalid, or \p alg
*               does not apply to the format of \p mat.
*  \retval      rocsparse_status_not_implemented \p trans or \p compute_type is currently not
*               supported.
*
*  \par Example
*  \snippet example_rocsparse_spsv.cpp doc example
*/
ROCSPARSE_EXPORT rocsparse_status rocsparse_spsv(rocsparse_handle            handle,
                                                 rocsparse_operation         trans,
                                                 const void*                 alpha,
                                                 rocsparse_const_spmat_descr mat,
                                                 rocsparse_const_dnvec_descr x,
                                                 const rocsparse_dnvec_descr y,
                                                 rocsparse_datatype          compute_type,
                                                 rocsparse_spsv_alg          alg,
                                                 rocsparse_spsv_stage        stage,
                                                 size_t*                     buffer_size,
                                                 void*                       temp_buffer);

#ifdef __cplusplus
}
#endif

#endif /* ROCSPARSE_SPSV_H */
