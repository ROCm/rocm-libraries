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

#ifndef ROCSPARSE_SPARSE_TO_SPARSE_H
#define ROCSPARSE_SPARSE_TO_SPARSE_H

#include "../../rocsparse-types.h"
#include "rocsparse/rocsparse-export.h"

#ifdef __cplusplus
extern "C" {
#endif

/*! \ingroup generic_module
*  \details
*  \p rocsparse_sparse_to_sparse_buffer_size calculates the required buffer size in bytes for a given stage \p stage.
*
*  @param[in]
*  handle       handle to the rocSPARSE library context queue.
*  @param[in]
*  descr        descriptor of the sparse_to_sparse algorithm.
*  @param[in]
*  source       source sparse matrix descriptor.
*  @param[in]
*  target       target sparse matrix descriptor.
*  @param[in]
*  stage        stage of the sparse_to_sparse computation.
*  @param[out]
*  buffer_size_in_bytes  size in bytes of the \p buffer
*
*  \note
*  The \ref rocsparse_format_bell and \ref rocsparse_format_sell formats are not supported.
*
*  \note
*  This routine does not support batched computation.
*
*  \retval      rocsparse_status_success the operation completed successfully.
*  \retval      rocsparse_status_invalid_handle the library context was not initialized.
*  \retval      rocsparse_status_invalid_value \p stage or another required enumeration is
*               invalid.
*  \retval      rocsparse_status_invalid_pointer \p descr, \p source, \p target, or
*               \p buffer_size_in_bytes pointer is invalid.
*  \retval      rocsparse_status_invalid_size if the size in bytes of an array of the
*               intermediate CSR matrix does not fit in \p size_t, its row count plus one
*               does not fit in \c int64_t, the BSR rows, columns, or nonzero entries of
*               \p source expanded by the block dimension do not fit in \c int64_t, the
*               expanded rows or columns of a BSR \p source with 32-bit column indices
*               do not fit in \c int32_t, the block grid of a BSR \p target does not match
*               a BSR \p source with another block dimension or direction (see the BSR note of \ref rocsparse_sparse_to_sparse),
*               or \p source is batched. A batched \p target is not checked by this query;
*               \ref rocsparse_sparse_to_sparse rejects it.
*  \retval      rocsparse_status_type_mismatch \p source and \p target differ in matrix type,
*               fill mode, diagonal type, index base, or storage mode, an index value or
*               nonzero count does not fit in the index type that stores it, or the
*               intermediate CSR matrix of a BSR to BSR conversion does not fit the 32-bit
*               index types of \p source, see the BSR note of \ref rocsparse_sparse_to_sparse.
*  \retval      rocsparse_status_not_implemented the conversion is not supported for the
*               formats or data types of \p source and \p target, or a BSR to BSR conversion
*               with another block dimension or direction is refused, see the BSR note of
*               \ref rocsparse_sparse_to_sparse. A conversion that is not permissive (see
*               \ref rocsparse_sparse_to_sparse) checks the data types only in
*               \ref rocsparse_sparse_to_sparse. A permissive conversion converts
*               \p source into its intermediate CSR matrix during this query for
*               \ref rocsparse_sparse_to_sparse_stage_analysis, so this query returns
*               the status when that conversion does not support the data type of
*               \p source.
*/
ROCSPARSE_EXPORT
rocsparse_status rocsparse_sparse_to_sparse_buffer_size(rocsparse_handle                 handle,
                                                        rocsparse_sparse_to_sparse_descr descr,
                                                        rocsparse_const_spmat_descr      source,
                                                        rocsparse_spmat_descr            target,
                                                        rocsparse_sparse_to_sparse_stage stage,
                                                        size_t* buffer_size_in_bytes);

/*! \ingroup generic_module
*  \brief Sparse matrix to sparse matrix conversion.
*
*  \details
*  \p rocsparse_sparse_to_sparse performs the conversion of a sparse matrix to a sparse matrix.
*  \ref rocsparse_format_bell and \ref rocsparse_format_sell are not supported.
*  See the table below for the supported format and data type combinations.
*
*  Some conversions are not done directly. They first convert \p source into an intermediate
*  CSR matrix, and then convert that matrix into \p target. These are the permissive
*  conversions, marked Permissive in the table below. The library allocates the intermediate
*  matrix itself, outside of \p buffer, and the conversion makes an extra pass over the
*  matrix. A permissive conversion runs only after \ref rocsparse_sparse_to_sparse_permissive
*  has been called on \p descr. Otherwise it returns \ref rocsparse_status_not_implemented.
*  Some BSR to BSR conversions are also permissive, see the BSR note below.
*
*  <table>
*  <tr><th>source / target <th>CSR <th>CSC <th>COO <th>COO AoS <th>ELL <th>BSR
*  <tr><td>CSR
*      <td>\ref sparse_to_sparse_mixed_conversions "Mixed"
*      <td>\ref sparse_to_sparse_same_a "Same (a)"
*      <td>\ref sparse_to_sparse_mixed_conversions "Mixed"
*      <td>\ref sparse_to_sparse_mixed_conversions "Mixed"
*      <td>\ref sparse_to_sparse_same_b "Same (b)"
*      <td>\ref sparse_to_sparse_same_b "Same (b)"
*  <tr><td>CSC
*      <td>\ref sparse_to_sparse_same_a "Same (a)"
*      <td>\ref sparse_to_sparse_mixed_conversions "Mixed"
*      <td>\ref sparse_to_sparse_permissive_conversions "Permissive"
*      <td>\ref sparse_to_sparse_permissive_conversions "Permissive"
*      <td>\ref sparse_to_sparse_permissive_b "Permissive (b)"
*      <td>\ref sparse_to_sparse_permissive_b "Permissive (b)"
*  <tr><td>COO
*      <td>\ref sparse_to_sparse_mixed_conversions "Mixed"
*      <td>\ref sparse_to_sparse_permissive_a "Permissive (a)"
*      <td>\ref sparse_to_sparse_mixed_conversions "Mixed"
*      <td>\ref sparse_to_sparse_mixed_conversions "Mixed"
*      <td>\ref sparse_to_sparse_permissive_b "Permissive (b)"
*      <td>\ref sparse_to_sparse_permissive_b "Permissive (b)"
*  <tr><td>COO AoS
*      <td>\ref sparse_to_sparse_mixed_conversions "Mixed"
*      <td>\ref sparse_to_sparse_permissive_a "Permissive (a)"
*      <td>\ref sparse_to_sparse_mixed_conversions "Mixed"
*      <td>\ref sparse_to_sparse_mixed_conversions "Mixed"
*      <td>\ref sparse_to_sparse_permissive_b "Permissive (b)"
*      <td>\ref sparse_to_sparse_permissive_b "Permissive (b)"
*  <tr><td>ELL
*      <td>\ref sparse_to_sparse_same_c "Same (c)"
*      <td>\ref sparse_to_sparse_permissive_c "Permissive (c)"
*      <td>\ref sparse_to_sparse_permissive_conversions "Permissive"
*      <td>\ref sparse_to_sparse_permissive_conversions "Permissive"
*      <td>\ref sparse_to_sparse_mixed_conversions "Mixed"
*      <td>\ref sparse_to_sparse_permissive_c "Permissive (c)"
*  <tr><td>BSR
*      <td>\ref sparse_to_sparse_same_b "Same (b)"
*      <td>\ref sparse_to_sparse_permissive_b "Permissive (b)"
*      <td>\ref sparse_to_sparse_permissive_conversions "Permissive"
*      <td>\ref sparse_to_sparse_permissive_conversions "Permissive"
*      <td>\ref sparse_to_sparse_permissive_b "Permissive (b)"
*      <td>\ref sparse_to_sparse_mixed_conversions "Mixed"
*  </table>
*
*  Mixed conversions accept any \ref rocsparse_datatype when the source and target matrix have
*  the same data type, and the pairs of different data types listed in
*  \ref sparse_to_sparse_mixed_conversions "Mixed conversions".
*  Same (a), Same (b), and Same (c) require using the same data type for both the source and
*  target matrix, and that data type must be listed in its table. Attempting to perform a
*  conversion between a source and target matrix with different data types, or with a data
*  type that is not listed, returns \ref rocsparse_status_not_implemented. Permissive (a),
*  Permissive (b), and Permissive (c) follow the same rule with their own tables.
*  \ref sparse_to_sparse_permissive_conversions "Permissive" lists the data types it accepts.
*  \ref rocsparse_status_invalid_value is returned when the data type is not a valid
*  \ref rocsparse_datatype.
*
*  The number of nonzeros does not change these rules. A matrix with no nonzeros returns
*  \ref rocsparse_status_not_implemented for the same data types as any other matrix. The
*  only exception is a BSR to BSR conversion with another block dimension or direction and a
*  source without blocks, see the BSR note below.
*
*  These rules apply when both \p source and \p target have a value array. When the value
*  array of \p source or \p target is NULL, some conversions skip part of the data type check,
*  and can return \ref rocsparse_status_success for a data type pair that the tables do not
*  list.
*
*  Most conversions report an unsupported data type from \ref rocsparse_sparse_to_sparse in the
*  \ref rocsparse_sparse_to_sparse_stage_compute stage. These cases differ:
*  - ELL to CSR, CSR to BSR, and the permissive conversions to BSR: the
*    \ref rocsparse_sparse_to_sparse_stage_analysis stage has already written the row pointer
*    array of \p target when the compute stage returns the error.
*  - Permissive conversions: when the conversion of \p source into the intermediate CSR matrix
*    does not support the data type of \p source, \ref rocsparse_sparse_to_sparse_buffer_size
*    returns the error for the \ref rocsparse_sparse_to_sparse_stage_analysis stage.
*  - BSR to BSR conversions with another block dimension or direction: see the BSR note below.
*
*  \section sparse_to_sparse_type_rules Data type rules
*
*  \subsection sparse_to_sparse_mixed_conversions Mixed conversions
*  <table>
*  <tr><th>source                    <th>target                   <th>values
*  <tr><td>rocsparse_datatype_f32_r  <td>rocsparse_datatype_f64_r <td>exact
*  <tr><td>rocsparse_datatype_f64_r  <td>rocsparse_datatype_f32_r <td>rounded
*  <tr><td>rocsparse_datatype_f32_r  <td>rocsparse_datatype_f32_c <td>exact
*  <tr><td>rocsparse_datatype_f64_r  <td>rocsparse_datatype_f32_c <td>rounded
*  <tr><td>rocsparse_datatype_f32_r  <td>rocsparse_datatype_f64_c <td>exact
*  <tr><td>rocsparse_datatype_f64_r  <td>rocsparse_datatype_f64_c <td>exact
*  <tr><td>rocsparse_datatype_f32_c  <td>rocsparse_datatype_f64_c <td>exact
*  <tr><td>rocsparse_datatype_f64_c  <td>rocsparse_datatype_f32_c <td>rounded
*  <tr><td>rocsparse_datatype_f16_r  <td>rocsparse_datatype_f32_r <td>exact
*  <tr><td>rocsparse_datatype_f16_r  <td>rocsparse_datatype_f64_r <td>exact
*  <tr><td>rocsparse_datatype_f16_r  <td>rocsparse_datatype_f32_c <td>exact
*  <tr><td>rocsparse_datatype_f16_r  <td>rocsparse_datatype_f64_c <td>exact
*  <tr><td>rocsparse_datatype_bf16_r <td>rocsparse_datatype_f32_r <td>exact
*  <tr><td>rocsparse_datatype_bf16_r <td>rocsparse_datatype_f64_r <td>exact
*  <tr><td>rocsparse_datatype_bf16_r <td>rocsparse_datatype_f32_c <td>exact
*  <tr><td>rocsparse_datatype_bf16_r <td>rocsparse_datatype_f64_c <td>exact
*  </table>
*
*  A real value stored in a complex target gets an imaginary part of zero. Exact means that
*  every source value is representable in the target type. Rounded means that each value
*  (each real and imaginary part) is rounded to the nearest single-precision value. Values
*  that overflow single precision become infinity of the same sign, NaN stays NaN, and
*  \ref rocsparse_status_success is returned.
*
*  \subsection sparse_to_sparse_same_a Same (a)
*  <table>
*  <tr><th>data type
*  <tr><td>rocsparse_datatype_i8_r
*  <tr><td>rocsparse_datatype_u8_r
*  <tr><td>rocsparse_datatype_i32_r
*  <tr><td>rocsparse_datatype_u32_r
*  <tr><td>rocsparse_datatype_f32_r
*  <tr><td>rocsparse_datatype_f64_r
*  <tr><td>rocsparse_datatype_f32_c
*  <tr><td>rocsparse_datatype_f64_c
*  </table>
*
*  \subsection sparse_to_sparse_same_b Same (b)
*  <table>
*  <tr><th>data type
*  <tr><td>rocsparse_datatype_i32_r
*  <tr><td>rocsparse_datatype_f32_r
*  <tr><td>rocsparse_datatype_f64_r
*  <tr><td>rocsparse_datatype_f32_c
*  <tr><td>rocsparse_datatype_f64_c
*  </table>
*
*  \subsection sparse_to_sparse_same_c Same (c)
*  <table>
*  <tr><th>data type
*  <tr><td>rocsparse_datatype_f32_r
*  <tr><td>rocsparse_datatype_f64_r
*  <tr><td>rocsparse_datatype_f32_c
*  <tr><td>rocsparse_datatype_f64_c
*  </table>
*
*  \subsection sparse_to_sparse_permissive_conversions Permissive
*  These conversions are permissive. The source and target matrix can have the same data
*  type if it is listed in \ref sparse_to_sparse_same_a "Same (a)" for a CSC source,
*  \ref sparse_to_sparse_same_c "Same (c)" for an ELL source, or
*  \ref sparse_to_sparse_same_b "Same (b)" for a BSR source. They can also have one of these
*  pairs of different data types:
*  <table>
*  <tr><th>source                   <th>target                   <th>values
*  <tr><td>rocsparse_datatype_f32_r <td>rocsparse_datatype_f64_r <td>exact
*  <tr><td>rocsparse_datatype_f64_r <td>rocsparse_datatype_f32_r <td>rounded
*  <tr><td>rocsparse_datatype_f32_r <td>rocsparse_datatype_f32_c <td>exact
*  <tr><td>rocsparse_datatype_f64_r <td>rocsparse_datatype_f32_c <td>rounded
*  <tr><td>rocsparse_datatype_f32_r <td>rocsparse_datatype_f64_c <td>exact
*  <tr><td>rocsparse_datatype_f64_r <td>rocsparse_datatype_f64_c <td>exact
*  <tr><td>rocsparse_datatype_f32_c <td>rocsparse_datatype_f64_c <td>exact
*  <tr><td>rocsparse_datatype_f64_c <td>rocsparse_datatype_f32_c <td>rounded
*  </table>
*
*  The values column has the same meaning as in
*  \ref sparse_to_sparse_mixed_conversions "Mixed conversions".
*
*  \subsection sparse_to_sparse_permissive_a Permissive (a)
*  These conversions are permissive. The source and target matrix must have the same data
*  type, one of:
*  <table>
*  <tr><th>data type
*  <tr><td>rocsparse_datatype_i8_r
*  <tr><td>rocsparse_datatype_u8_r
*  <tr><td>rocsparse_datatype_i32_r
*  <tr><td>rocsparse_datatype_u32_r
*  <tr><td>rocsparse_datatype_f32_r
*  <tr><td>rocsparse_datatype_f64_r
*  <tr><td>rocsparse_datatype_f32_c
*  <tr><td>rocsparse_datatype_f64_c
*  </table>
*
*  \subsection sparse_to_sparse_permissive_b Permissive (b)
*  These conversions are permissive. The source and target matrix must have the same data
*  type, one of:
*  <table>
*  <tr><th>data type
*  <tr><td>rocsparse_datatype_i32_r
*  <tr><td>rocsparse_datatype_f32_r
*  <tr><td>rocsparse_datatype_f64_r
*  <tr><td>rocsparse_datatype_f32_c
*  <tr><td>rocsparse_datatype_f64_c
*  </table>
*
*  \subsection sparse_to_sparse_permissive_c Permissive (c)
*  These conversions are permissive. The source and target matrix must have the same data
*  type, one of:
*  <table>
*  <tr><th>data type
*  <tr><td>rocsparse_datatype_f32_r
*  <tr><td>rocsparse_datatype_f64_r
*  <tr><td>rocsparse_datatype_f32_c
*  <tr><td>rocsparse_datatype_f64_c
*  </table>
*
*  \note
*  The required allocation size (in bytes) to \p buffer_size_in_bytes must be obtained from \ref rocsparse_sparse_to_sparse_buffer_size
*  for each stage. The required buffer size can be different between stages.
*
*  \note
*  A null value array in \p target requests a symbolic conversion, which writes only the
*  index arrays of \p target, when \p source and \p target both use the COO, COO AoS, CSR,
*  or CSC format, or both use the ELL format, or both use the BSR format. The other format
*  pairs require a value array in \p target.
*
*  \note
*  This routine does not support batched computation.
*
*  \note
*  A conversion from BSR to BSR with a different block dimension, or with a different block
*  direction and blocks larger than 1 x 1, goes through an intermediate CSR matrix and requires
*  \ref rocsparse_sparse_to_sparse_permissive, unless the source has no blocks. The target block
*  row (column) count must be the source block row (column) count times the source block
*  dimension, divided by the target block dimension and rounded up; otherwise
*  \ref rocsparse_status_invalid_size is returned. Such a conversion of a source with blocks
*  returns \ref rocsparse_status_not_implemented without
*  \ref rocsparse_sparse_to_sparse_permissive, when the source and target index types or
*  value types differ, for unsorted storage, for \ref rocsparse_datatype_i8_r,
*  \ref rocsparse_datatype_u8_r, \ref rocsparse_datatype_u32_r, \ref rocsparse_datatype_f16_r
*  and \ref rocsparse_datatype_bf16_r values, and for a source block dimension larger than 256.
*  It returns \ref rocsparse_status_type_mismatch when the intermediate CSR matrix does not fit
*  the 32-bit index types of the source. These statuses are returned by
*  \ref rocsparse_sparse_to_sparse_buffer_size for the
*  \ref rocsparse_sparse_to_sparse_stage_analysis stage, except a value type mismatch when the
*  target value array is set after analysis, which the same call returns for the
*  \ref rocsparse_sparse_to_sparse_stage_compute stage.
*
*  \note
*  When the conversion goes through an intermediate CSR matrix, the source is read when
*  \ref rocsparse_sparse_to_sparse_buffer_size is called for the
*  \ref rocsparse_sparse_to_sparse_stage_analysis stage, and not read again after that call.
*  Neither the analysis stage nor the compute stage sees changes made to the source after it.
*
*  @param[in]
*  handle       handle to the rocSPARSE library context queue.
*  @param[in]
*  descr        descriptor of the sparse_to_sparse algorithm.
*  @param[in]
*  source       sparse matrix descriptor.
*  @param[in]
*  target       sparse matrix descriptor.
*  @param[in]
*  stage        stage of the sparse_to_sparse computation.
*  @param[in]
*  buffer_size_in_bytes  size in bytes of the \p buffer.
*  @param[in]
*  buffer  temporary storage buffer allocated by the user.
*
*  \retval      rocsparse_status_success the operation completed successfully.
*  \retval      rocsparse_status_invalid_handle the library context was not initialized.
*  \retval      rocsparse_status_invalid_pointer \p descr, \p source, or \p target pointer is
*               invalid, \p buffer is null while \p buffer_size_in_bytes is not zero, or,
*               when \p source and \p target use the same format, a source row, column, or
*               index array is set and the corresponding target array is null. In that
*               case nothing is written to \p target. A null target value array that
*               requests a symbolic conversion is not an error.
*  \retval      rocsparse_status_invalid_value \p stage is not a valid enumeration.
*  \retval      rocsparse_status_invalid_size a conversion to the same format has a
*               \p source and a \p target with different numbers of rows or columns.
*  \retval      rocsparse_status_type_mismatch \p source and \p target differ in matrix type,
*               fill mode, diagonal type, index base, or storage mode, or an index value
*               does not fit in the target index type.
*  \retval      rocsparse_status_not_implemented the conversion is not supported for the formats
*               or data types of \p source and \p target, or \p source or \p target is batched.
*  \par Example
*  This example converts a CSR matrix into an ELL matrix.
*  \snippet example_rocsparse_sparse_to_sparse.cpp doc example
*/
ROCSPARSE_EXPORT
rocsparse_status rocsparse_sparse_to_sparse(rocsparse_handle                 handle,
                                            rocsparse_sparse_to_sparse_descr descr,
                                            rocsparse_const_spmat_descr      source,
                                            rocsparse_spmat_descr            target,
                                            rocsparse_sparse_to_sparse_stage stage,
                                            size_t                           buffer_size_in_bytes,
                                            void*                            buffer);

#ifdef __cplusplus
}
#endif

#endif /* ROCSPARSE_SPARSE_TO_sparse_H */
