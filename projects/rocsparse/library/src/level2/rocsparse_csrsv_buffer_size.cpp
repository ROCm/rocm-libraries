/*! \file */
/* ************************************************************************
 * Copyright (C) 2025-2026 Advanced Micro Devices, Inc. All rights Reserved.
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

#include "rocsparse_checked_size.hpp"
#include "rocsparse_control.hpp"
#include "rocsparse_csrsv.hpp"
#include "rocsparse_primitives.hpp"
#include "rocsparse_utility.hpp"

rocsparse_status rocsparse::csrsv_analysis_required_buffer_size(rocsparse_handle    handle,
                                                                rocsparse_operation trans,
                                                                int64_t             m,
                                                                int64_t             nnz,
                                                                rocsparse_indextype row_type,
                                                                rocsparse_indextype col_type,
                                                                size_t&             buffer_size)
{
    // Quick return if possible
    if(m == 0)
    {
        buffer_size = 0;
        return rocsparse_status_success;
    }

    const size_t sizeof_I = rocsparse::indextype_sizeof(row_type);
    const size_t sizeof_J = rocsparse::indextype_sizeof(col_type);

    // rocsparse_int max_nnz
    buffer_size = 256;

    // rocsparse_int done_array[m]
    RETURN_IF_ROCSPARSE_ERROR(rocsparse::add_aligned_byte_count(buffer_size, m, sizeof(int32_t)));

    // rocsparse_int workspace
    RETURN_IF_ROCSPARSE_ERROR(rocsparse::add_aligned_byte_count(buffer_size, m, sizeof_J));

    // rocsparse_int workspace2
    RETURN_IF_ROCSPARSE_ERROR(rocsparse::add_aligned_byte_count(buffer_size, m, sizeof(int32_t)));

    uint32_t startbit = 0;
    uint32_t endbit   = rocsparse::clz(m);

    size_t rocprim_size = 0;

    auto calculate_rocprim_size
        = rocsparse::find_radix_sort_pairs_buffer_size(rocsparse_indextype_i32, col_type);

    RETURN_IF_ROCSPARSE_ERROR(
        (calculate_rocprim_size(handle, m, startbit, endbit, &rocprim_size, true)));

    // rocprim buffer
    RETURN_IF_ROCSPARSE_ERROR(rocsparse::add_byte_count(buffer_size, rocprim_size));

    // On transposed case, we might need more temporary storage for transposing
    if(trans == rocsparse_operation_transpose || trans == rocsparse_operation_conjugate_transpose)
    {
        size_t transpose_size;
        // Determine rocprim buffer size
        auto calculate_size = rocsparse::find_radix_sort_pairs_buffer_size(col_type, row_type);

        RETURN_IF_ROCSPARSE_ERROR(
            (calculate_size(handle, nnz, startbit, endbit, &transpose_size, true)));
        // rocPRIM does not support in-place sorting, so we need an additional buffer
        // rocsparse_int max_nnz
        RETURN_IF_ROCSPARSE_ERROR(rocsparse::add_byte_count(transpose_size, 256));
        RETURN_IF_ROCSPARSE_ERROR(
            rocsparse::add_aligned_byte_count(transpose_size, m, sizeof(int32_t)));
        RETURN_IF_ROCSPARSE_ERROR(rocsparse::add_aligned_byte_count(transpose_size, nnz, sizeof_J));
        RETURN_IF_ROCSPARSE_ERROR(rocsparse::add_aligned_byte_count(transpose_size, nnz, sizeof_I));
        buffer_size = rocsparse::max(buffer_size, transpose_size);
    }

    return rocsparse_status_success;
}

rocsparse_status rocsparse::csrsv_analysis_check_size(rocsparse_handle            handle,
                                                      rocsparse_operation         trans,
                                                      rocsparse_const_spmat_descr A)
{
    RETURN_IF_ROCSPARSE_ERROR(rocsparse::csrsv_analysis_check_size(
        handle, trans, A->rows, A->nnz, A->row_type, A->col_type));
    return rocsparse_status_success;
}

rocsparse_status rocsparse::csrsv_analysis_check_size(rocsparse_handle    handle,
                                                      rocsparse_operation trans,
                                                      int64_t             m,
                                                      int64_t             nnz,
                                                      rocsparse_indextype row_type,
                                                      rocsparse_indextype col_type)
{
    size_t buffer_size{};
    RETURN_IF_ROCSPARSE_ERROR(rocsparse::csrsv_analysis_required_buffer_size(
        handle, trans, m, nnz, row_type, col_type, buffer_size));
    return rocsparse_status_success;
}

rocsparse_status rocsparse::csrsv_analysis_buffer_size(rocsparse_handle            handle,
                                                       rocsparse_operation         trans,
                                                       rocsparse_const_spmat_descr A,
                                                       size_t*                     buffer_size)
{
    ROCSPARSE_CHECKARG(2, A, A->descr == nullptr, rocsparse_status_invalid_pointer);
    ROCSPARSE_CHECKARG(2,
                       A,
                       (A->descr->type != rocsparse_matrix_type_general
                        && A->descr->type != rocsparse_matrix_type_triangular),
                       rocsparse_status_not_implemented);
    ROCSPARSE_CHECKARG(2,
                       A,
                       (A->descr->storage_mode != rocsparse_storage_mode_sorted),
                       rocsparse_status_requires_sorted_storage);

    return rocsparse::csrsv_analysis_required_buffer_size(
        handle, trans, A->rows, A->nnz, A->row_type, A->col_type, buffer_size[0]);
}

rocsparse_status rocsparse::csrsv_solve_required_buffer_size(rocsparse_operation trans,
                                                             int64_t             m,
                                                             int64_t             batch_count,
                                                             int64_t             matrix_batch_count,
                                                             int64_t             nnz,
                                                             rocsparse_datatype  data_type,
                                                             size_t&             buffer_size)
{
    // Quick return if possible
    if(m == 0)
    {
        buffer_size = 0;
        return rocsparse_status_success;
    }

    // rocsparse_int max_nnz
    buffer_size = 256;

    // rocsparse_int done_array[m]
    int64_t done_count{};
    RETURN_IF_ROCSPARSE_ERROR(rocsparse::mul_count(m, batch_count, done_count));
    RETURN_IF_ROCSPARSE_ERROR(
        rocsparse::add_aligned_byte_count(buffer_size, done_count, sizeof(int32_t)));

    // On transposed case, we might need more temporary storage for transposing
    if(trans != rocsparse_operation_none)
    {
        const size_t sizeof_T = rocsparse::datatype_sizeof(data_type);
        int64_t      transpose_count{};
        RETURN_IF_ROCSPARSE_ERROR(rocsparse::mul_count(matrix_batch_count, nnz, transpose_count));
        RETURN_IF_ROCSPARSE_ERROR(
            rocsparse::add_aligned_byte_count(buffer_size, transpose_count, sizeof_T));
    }
    return rocsparse_status_success;
}

rocsparse_status rocsparse::csrsv_solve_buffer_size(rocsparse_handle            handle,
                                                    rocsparse_operation         op,
                                                    rocsparse_const_spmat_descr A,
                                                    rocsparse_const_dnvec_descr x,
                                                    rocsparse_const_dnvec_descr y,
                                                    size_t*                     buffer_size)
{
    ROCSPARSE_CHECKARG(2, A, A->descr == nullptr, rocsparse_status_invalid_pointer);
    ROCSPARSE_CHECKARG(2,
                       A,
                       (A->descr->type != rocsparse_matrix_type_general
                        && A->descr->type != rocsparse_matrix_type_triangular),
                       rocsparse_status_not_implemented);
    ROCSPARSE_CHECKARG(2,
                       A,
                       (A->descr->storage_mode != rocsparse_storage_mode_sorted),
                       rocsparse_status_requires_sorted_storage);

    // Quick return if possible
    if(A->rows == 0)
    {
        buffer_size[0] = 0;
        return rocsparse_status_success;
    }

    // The batch count of the right hand side, as the solve uses it.
    const int64_t batch_count = (y) ? y->batch_count : A->batch_count;
    return rocsparse::csrsv_solve_required_buffer_size(
        op, A->rows, batch_count, A->batch_count, A->nnz, A->data_type, buffer_size[0]);
}
