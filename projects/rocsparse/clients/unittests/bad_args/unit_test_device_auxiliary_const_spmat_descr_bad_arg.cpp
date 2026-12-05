/*! \file */
/* ************************************************************************
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights Reserved.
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

//
// Bad-argument unit tests of the creation and the queries of a const spmat descriptor:
//
//   rocsparse_create_const_coo_descr, rocsparse_create_const_csr_descr, rocsparse_create_const_csc_descr, rocsparse_create_const_sell_descr, rocsparse_create_const_bsr_descr, rocsparse_create_const_bell_descr, rocsparse_const_coo_get, rocsparse_const_csr_get, rocsparse_const_csc_get, rocsparse_const_sell_get, rocsparse_const_bsr_get, rocsparse_const_bell_get, rocsparse_spmat_get_size, rocsparse_spmat_get_format, rocsparse_spmat_get_index_base, rocsparse_const_spmat_get_values, rocsparse_spmat_get_strided_batch, rocsparse_spmat_get_size, rocsparse_spmat_get_format, rocsparse_spmat_get_index_base, rocsparse_const_spmat_get_values, rocsparse_spmat_get_strided_batch, rocsparse_spmat_get_size, rocsparse_spmat_get_format, rocsparse_spmat_get_index_base, rocsparse_const_spmat_get_values, rocsparse_spmat_get_strided_batch, rocsparse_spmat_get_size, rocsparse_spmat_get_format, rocsparse_spmat_get_index_base, rocsparse_const_spmat_get_values, rocsparse_spmat_get_strided_batch, rocsparse_spmat_get_size, rocsparse_spmat_get_format, rocsparse_spmat_get_index_base, rocsparse_const_spmat_get_values, rocsparse_spmat_get_strided_batch, rocsparse_spmat_get_size, rocsparse_spmat_get_format, rocsparse_spmat_get_index_base, rocsparse_const_spmat_get_values, rocsparse_spmat_get_strided_batch
//
// for the index types and precisions of the YAML suite. They replace the bad-argument part of
// clients/testings/testing_const_spmat_descr.cpp, which was driven by the YAML integration
// suite through bad_arg_analysis.
//
// Every case starts from one set of arguments that passes validation, corrupts
// exactly ONE argument and checks the status the library returns for it. The
// descriptors are real ones, built over the fake address 0x4: the library must
// reject the call during argument validation, before any array is read or any
// kernel is launched, so no device memory is needed (a dereference would crash,
// which is itself a failure of the test).
//
#include "../../include/utility.hpp"
#include "../unit_test_utils.hpp"
#include "unit_test_bad_arg_utils.hpp"

#include <vector>

namespace
{
    using bad_arg_ut::bad_arg_case;
    using bad_arg_ut::fake_pointer;

    // The arguments of rocsparse_create_const_coo_descr, in API order.
    struct create_coo_args
    {
        rocsparse_const_spmat_descr* descr;
        int64_t                      rows;
        int64_t                      cols;
        int64_t                      nnz;
        const void*                  coo_row_ind;
        const void*                  coo_col_ind;
        const void*                  coo_val;
        rocsparse_indextype          idx_type;
        rocsparse_index_base         idx_base;
        rocsparse_datatype           data_type;

        rocsparse_status call() const
        {
            return rocsparse_create_const_coo_descr(descr,
                                                    rows,
                                                    cols,
                                                    nnz,
                                                    coo_row_ind,
                                                    coo_col_ind,
                                                    coo_val,
                                                    idx_type,
                                                    idx_base,
                                                    data_type);
        }
    };

    // The arguments of rocsparse_create_const_csr_descr, in API order.
    struct create_csr_args
    {
        rocsparse_const_spmat_descr* descr;
        int64_t                      rows;
        int64_t                      cols;
        int64_t                      nnz;
        const void*                  csr_row_ptr;
        const void*                  csr_col_ind;
        const void*                  csr_val;
        rocsparse_indextype          row_ptr_type;
        rocsparse_indextype          col_ind_type;
        rocsparse_index_base         idx_base;
        rocsparse_datatype           data_type;

        rocsparse_status call() const
        {
            return rocsparse_create_const_csr_descr(descr,
                                                    rows,
                                                    cols,
                                                    nnz,
                                                    csr_row_ptr,
                                                    csr_col_ind,
                                                    csr_val,
                                                    row_ptr_type,
                                                    col_ind_type,
                                                    idx_base,
                                                    data_type);
        }
    };

    // The arguments of rocsparse_create_const_csc_descr, in API order.
    struct create_csc_args
    {
        rocsparse_const_spmat_descr* descr;
        int64_t                      rows;
        int64_t                      cols;
        int64_t                      nnz;
        const void*                  csc_col_ptr;
        const void*                  csc_row_ind;
        const void*                  csc_val;
        rocsparse_indextype          col_ptr_type;
        rocsparse_indextype          row_ind_type;
        rocsparse_index_base         idx_base;
        rocsparse_datatype           data_type;

        rocsparse_status call() const
        {
            return rocsparse_create_const_csc_descr(descr,
                                                    rows,
                                                    cols,
                                                    nnz,
                                                    csc_col_ptr,
                                                    csc_row_ind,
                                                    csc_val,
                                                    col_ptr_type,
                                                    row_ind_type,
                                                    idx_base,
                                                    data_type);
        }
    };

    // The arguments of rocsparse_create_const_sell_descr, in API order.
    struct create_sell_args
    {
        rocsparse_const_spmat_descr* descr;
        int64_t                      rows;
        int64_t                      cols;
        int64_t                      nnz;
        int64_t                      sell_slice_size;
        int64_t                      sell_colval_size;
        const void*                  sell_slice_offsets;
        const void*                  sell_col_ind;
        const void*                  sell_val;
        rocsparse_indextype          sell_slice_offsets_type;
        rocsparse_indextype          sell_col_ind_type;
        rocsparse_index_base         idx_base;
        rocsparse_datatype           data_type;

        rocsparse_status call() const
        {
            return rocsparse_create_const_sell_descr(descr,
                                                     rows,
                                                     cols,
                                                     nnz,
                                                     sell_slice_size,
                                                     sell_colval_size,
                                                     sell_slice_offsets,
                                                     sell_col_ind,
                                                     sell_val,
                                                     sell_slice_offsets_type,
                                                     sell_col_ind_type,
                                                     idx_base,
                                                     data_type);
        }
    };

    // The arguments of rocsparse_create_const_bsr_descr, in API order.
    struct create_bsr_args
    {
        rocsparse_const_spmat_descr* descr;
        int64_t                      brows;
        int64_t                      bcols;
        int64_t                      bnnz;
        rocsparse_direction          block_dir;
        int64_t                      block_dim;
        const void*                  bsr_row_ptr;
        const void*                  bsr_col_ind;
        const void*                  bsr_val;
        rocsparse_indextype          row_ptr_type;
        rocsparse_indextype          col_ind_type;
        rocsparse_index_base         idx_base;
        rocsparse_datatype           data_type;

        rocsparse_status call() const
        {
            return rocsparse_create_const_bsr_descr(descr,
                                                    brows,
                                                    bcols,
                                                    bnnz,
                                                    block_dir,
                                                    block_dim,
                                                    bsr_row_ptr,
                                                    bsr_col_ind,
                                                    bsr_val,
                                                    row_ptr_type,
                                                    col_ind_type,
                                                    idx_base,
                                                    data_type);
        }
    };

    // The arguments of rocsparse_create_const_bell_descr, in API order.
    struct create_bell_args
    {
        rocsparse_const_spmat_descr* descr;
        int64_t                      rows;
        int64_t                      cols;
        rocsparse_direction          ell_block_dir;
        int64_t                      ell_block_dim;
        int64_t                      ell_cols;
        const void*                  ell_col_ind;
        const void*                  ell_val;
        rocsparse_indextype          idx_type;
        rocsparse_index_base         idx_base;
        rocsparse_datatype           data_type;

        rocsparse_status call() const
        {
            return rocsparse_create_const_bell_descr(descr,
                                                     rows,
                                                     cols,
                                                     ell_block_dir,
                                                     ell_block_dim,
                                                     ell_cols,
                                                     ell_col_ind,
                                                     ell_val,
                                                     idx_type,
                                                     idx_base,
                                                     data_type);
        }
    };

    // The arguments of rocsparse_const_coo_get, in API order.
    struct get_coo_args
    {
        rocsparse_const_spmat_descr descr;
        int64_t*                    rows;
        int64_t*                    cols;
        int64_t*                    nnz;
        const void**                coo_row_ind;
        const void**                coo_col_ind;
        const void**                coo_val;
        rocsparse_indextype*        idx_type;
        rocsparse_index_base*       idx_base;
        rocsparse_datatype*         data_type;

        rocsparse_status call() const
        {
            return rocsparse_const_coo_get(descr,
                                           rows,
                                           cols,
                                           nnz,
                                           coo_row_ind,
                                           coo_col_ind,
                                           coo_val,
                                           idx_type,
                                           idx_base,
                                           data_type);
        }
    };

    // The arguments of rocsparse_const_csr_get, in API order.
    struct get_csr_args
    {
        rocsparse_const_spmat_descr descr;
        int64_t*                    rows;
        int64_t*                    cols;
        int64_t*                    nnz;
        const void**                csr_row_ptr;
        const void**                csr_col_ind;
        const void**                csr_val;
        rocsparse_indextype*        row_ptr_type;
        rocsparse_indextype*        col_ind_type;
        rocsparse_index_base*       idx_base;
        rocsparse_datatype*         data_type;

        rocsparse_status call() const
        {
            return rocsparse_const_csr_get(descr,
                                           rows,
                                           cols,
                                           nnz,
                                           csr_row_ptr,
                                           csr_col_ind,
                                           csr_val,
                                           row_ptr_type,
                                           col_ind_type,
                                           idx_base,
                                           data_type);
        }
    };

    // The arguments of rocsparse_const_csc_get, in API order.
    struct get_csc_args
    {
        rocsparse_const_spmat_descr descr;
        int64_t*                    rows;
        int64_t*                    cols;
        int64_t*                    nnz;
        const void**                csc_col_ptr;
        const void**                csc_row_ind;
        const void**                csc_val;
        rocsparse_indextype*        col_ptr_type;
        rocsparse_indextype*        row_ind_type;
        rocsparse_index_base*       idx_base;
        rocsparse_datatype*         data_type;

        rocsparse_status call() const
        {
            return rocsparse_const_csc_get(descr,
                                           rows,
                                           cols,
                                           nnz,
                                           csc_col_ptr,
                                           csc_row_ind,
                                           csc_val,
                                           col_ptr_type,
                                           row_ind_type,
                                           idx_base,
                                           data_type);
        }
    };

    // The arguments of rocsparse_const_sell_get, in API order.
    struct get_sell_args
    {
        rocsparse_const_spmat_descr descr;
        int64_t*                    rows;
        int64_t*                    cols;
        int64_t*                    nnz;
        int64_t*                    sell_slice_size;
        int64_t*                    sell_colval_size;
        const void**                sell_slice_offsets;
        const void**                sell_col_ind;
        const void**                sell_val;
        rocsparse_indextype*        sell_slice_offsets_type;
        rocsparse_indextype*        sell_col_ind_type;
        rocsparse_index_base*       idx_base;
        rocsparse_datatype*         data_type;

        rocsparse_status call() const
        {
            return rocsparse_const_sell_get(descr,
                                            rows,
                                            cols,
                                            nnz,
                                            sell_slice_size,
                                            sell_colval_size,
                                            sell_slice_offsets,
                                            sell_col_ind,
                                            sell_val,
                                            sell_slice_offsets_type,
                                            sell_col_ind_type,
                                            idx_base,
                                            data_type);
        }
    };

    // The arguments of rocsparse_const_bsr_get, in API order.
    struct get_bsr_args
    {
        rocsparse_const_spmat_descr descr;
        int64_t*                    brows;
        int64_t*                    bcols;
        int64_t*                    bnnz;
        rocsparse_direction*        block_dir;
        int64_t*                    block_dim;
        const void**                bsr_row_ptr;
        const void**                bsr_col_ind;
        const void**                bsr_val;
        rocsparse_indextype*        row_ptr_type;
        rocsparse_indextype*        col_ind_type;
        rocsparse_index_base*       idx_base;
        rocsparse_datatype*         data_type;

        rocsparse_status call() const
        {
            return rocsparse_const_bsr_get(descr,
                                           brows,
                                           bcols,
                                           bnnz,
                                           block_dir,
                                           block_dim,
                                           bsr_row_ptr,
                                           bsr_col_ind,
                                           bsr_val,
                                           row_ptr_type,
                                           col_ind_type,
                                           idx_base,
                                           data_type);
        }
    };

    // The arguments of rocsparse_const_bell_get, in API order.
    struct get_bell_args
    {
        rocsparse_const_spmat_descr descr;
        int64_t*                    rows;
        int64_t*                    cols;
        rocsparse_direction*        ell_block_dir;
        int64_t*                    ell_block_dim;
        int64_t*                    ell_cols;
        const void**                ell_col_ind;
        const void**                ell_val;
        rocsparse_indextype*        idx_type;
        rocsparse_index_base*       idx_base;
        rocsparse_datatype*         data_type;

        rocsparse_status call() const
        {
            return rocsparse_const_bell_get(descr,
                                            rows,
                                            cols,
                                            ell_block_dir,
                                            ell_block_dim,
                                            ell_cols,
                                            ell_col_ind,
                                            ell_val,
                                            idx_type,
                                            idx_base,
                                            data_type);
        }
    };

    // The arguments of rocsparse_spmat_get_size, in API order.
    struct spmat_get_size_coo_args
    {
        rocsparse_const_spmat_descr descr;
        int64_t*                    rows;
        int64_t*                    cols;
        int64_t*                    nnz;

        rocsparse_status call() const
        {
            return rocsparse_spmat_get_size(descr, rows, cols, nnz);
        }
    };

    // The arguments of rocsparse_spmat_get_format, in API order.
    struct spmat_get_format_coo_args
    {
        rocsparse_const_spmat_descr descr;
        rocsparse_format*           format;

        rocsparse_status call() const
        {
            return rocsparse_spmat_get_format(descr, format);
        }
    };

    // The arguments of rocsparse_spmat_get_index_base, in API order.
    struct spmat_get_index_base_coo_args
    {
        rocsparse_const_spmat_descr descr;
        rocsparse_index_base*       idx_base;

        rocsparse_status call() const
        {
            return rocsparse_spmat_get_index_base(descr, idx_base);
        }
    };

    // The arguments of rocsparse_const_spmat_get_values, in API order.
    struct spmat_get_values_coo_args
    {
        rocsparse_const_spmat_descr descr;
        const void**                values;

        rocsparse_status call() const
        {
            return rocsparse_const_spmat_get_values(descr, values);
        }
    };

    // The arguments of rocsparse_spmat_get_strided_batch, in API order.
    struct spmat_get_strided_batch_coo_args
    {
        rocsparse_const_spmat_descr descr;
        rocsparse_int*              batch_count;

        rocsparse_status call() const
        {
            return rocsparse_spmat_get_strided_batch(descr, batch_count);
        }
    };

    // The arguments of rocsparse_spmat_get_size, in API order.
    struct spmat_get_size_csr_args
    {
        rocsparse_const_spmat_descr descr;
        int64_t*                    rows;
        int64_t*                    cols;
        int64_t*                    nnz;

        rocsparse_status call() const
        {
            return rocsparse_spmat_get_size(descr, rows, cols, nnz);
        }
    };

    // The arguments of rocsparse_spmat_get_format, in API order.
    struct spmat_get_format_csr_args
    {
        rocsparse_const_spmat_descr descr;
        rocsparse_format*           format;

        rocsparse_status call() const
        {
            return rocsparse_spmat_get_format(descr, format);
        }
    };

    // The arguments of rocsparse_spmat_get_index_base, in API order.
    struct spmat_get_index_base_csr_args
    {
        rocsparse_const_spmat_descr descr;
        rocsparse_index_base*       idx_base;

        rocsparse_status call() const
        {
            return rocsparse_spmat_get_index_base(descr, idx_base);
        }
    };

    // The arguments of rocsparse_const_spmat_get_values, in API order.
    struct spmat_get_values_csr_args
    {
        rocsparse_const_spmat_descr descr;
        const void**                values;

        rocsparse_status call() const
        {
            return rocsparse_const_spmat_get_values(descr, values);
        }
    };

    // The arguments of rocsparse_spmat_get_strided_batch, in API order.
    struct spmat_get_strided_batch_csr_args
    {
        rocsparse_const_spmat_descr descr;
        rocsparse_int*              batch_count;

        rocsparse_status call() const
        {
            return rocsparse_spmat_get_strided_batch(descr, batch_count);
        }
    };

    // The arguments of rocsparse_spmat_get_size, in API order.
    struct spmat_get_size_csc_args
    {
        rocsparse_const_spmat_descr descr;
        int64_t*                    rows;
        int64_t*                    cols;
        int64_t*                    nnz;

        rocsparse_status call() const
        {
            return rocsparse_spmat_get_size(descr, rows, cols, nnz);
        }
    };

    // The arguments of rocsparse_spmat_get_format, in API order.
    struct spmat_get_format_csc_args
    {
        rocsparse_const_spmat_descr descr;
        rocsparse_format*           format;

        rocsparse_status call() const
        {
            return rocsparse_spmat_get_format(descr, format);
        }
    };

    // The arguments of rocsparse_spmat_get_index_base, in API order.
    struct spmat_get_index_base_csc_args
    {
        rocsparse_const_spmat_descr descr;
        rocsparse_index_base*       idx_base;

        rocsparse_status call() const
        {
            return rocsparse_spmat_get_index_base(descr, idx_base);
        }
    };

    // The arguments of rocsparse_const_spmat_get_values, in API order.
    struct spmat_get_values_csc_args
    {
        rocsparse_const_spmat_descr descr;
        const void**                values;

        rocsparse_status call() const
        {
            return rocsparse_const_spmat_get_values(descr, values);
        }
    };

    // The arguments of rocsparse_spmat_get_strided_batch, in API order.
    struct spmat_get_strided_batch_csc_args
    {
        rocsparse_const_spmat_descr descr;
        rocsparse_int*              batch_count;

        rocsparse_status call() const
        {
            return rocsparse_spmat_get_strided_batch(descr, batch_count);
        }
    };

    // The arguments of rocsparse_spmat_get_size, in API order.
    struct spmat_get_size_sell_args
    {
        rocsparse_const_spmat_descr descr;
        int64_t*                    rows;
        int64_t*                    cols;
        int64_t*                    nnz;

        rocsparse_status call() const
        {
            return rocsparse_spmat_get_size(descr, rows, cols, nnz);
        }
    };

    // The arguments of rocsparse_spmat_get_format, in API order.
    struct spmat_get_format_sell_args
    {
        rocsparse_const_spmat_descr descr;
        rocsparse_format*           format;

        rocsparse_status call() const
        {
            return rocsparse_spmat_get_format(descr, format);
        }
    };

    // The arguments of rocsparse_spmat_get_index_base, in API order.
    struct spmat_get_index_base_sell_args
    {
        rocsparse_const_spmat_descr descr;
        rocsparse_index_base*       idx_base;

        rocsparse_status call() const
        {
            return rocsparse_spmat_get_index_base(descr, idx_base);
        }
    };

    // The arguments of rocsparse_const_spmat_get_values, in API order.
    struct spmat_get_values_sell_args
    {
        rocsparse_const_spmat_descr descr;
        const void**                values;

        rocsparse_status call() const
        {
            return rocsparse_const_spmat_get_values(descr, values);
        }
    };

    // The arguments of rocsparse_spmat_get_strided_batch, in API order.
    struct spmat_get_strided_batch_sell_args
    {
        rocsparse_const_spmat_descr descr;
        rocsparse_int*              batch_count;

        rocsparse_status call() const
        {
            return rocsparse_spmat_get_strided_batch(descr, batch_count);
        }
    };

    // The arguments of rocsparse_spmat_get_size, in API order.
    struct spmat_get_size_bsr_args
    {
        rocsparse_const_spmat_descr descr;
        int64_t*                    rows;
        int64_t*                    cols;
        int64_t*                    nnz;

        rocsparse_status call() const
        {
            return rocsparse_spmat_get_size(descr, rows, cols, nnz);
        }
    };

    // The arguments of rocsparse_spmat_get_format, in API order.
    struct spmat_get_format_bsr_args
    {
        rocsparse_const_spmat_descr descr;
        rocsparse_format*           format;

        rocsparse_status call() const
        {
            return rocsparse_spmat_get_format(descr, format);
        }
    };

    // The arguments of rocsparse_spmat_get_index_base, in API order.
    struct spmat_get_index_base_bsr_args
    {
        rocsparse_const_spmat_descr descr;
        rocsparse_index_base*       idx_base;

        rocsparse_status call() const
        {
            return rocsparse_spmat_get_index_base(descr, idx_base);
        }
    };

    // The arguments of rocsparse_const_spmat_get_values, in API order.
    struct spmat_get_values_bsr_args
    {
        rocsparse_const_spmat_descr descr;
        const void**                values;

        rocsparse_status call() const
        {
            return rocsparse_const_spmat_get_values(descr, values);
        }
    };

    // The arguments of rocsparse_spmat_get_strided_batch, in API order.
    struct spmat_get_strided_batch_bsr_args
    {
        rocsparse_const_spmat_descr descr;
        rocsparse_int*              batch_count;

        rocsparse_status call() const
        {
            return rocsparse_spmat_get_strided_batch(descr, batch_count);
        }
    };

    // The arguments of rocsparse_spmat_get_size, in API order.
    struct spmat_get_size_bell_args
    {
        rocsparse_const_spmat_descr descr;
        int64_t*                    rows;
        int64_t*                    cols;
        int64_t*                    nnz;

        rocsparse_status call() const
        {
            return rocsparse_spmat_get_size(descr, rows, cols, nnz);
        }
    };

    // The arguments of rocsparse_spmat_get_format, in API order.
    struct spmat_get_format_bell_args
    {
        rocsparse_const_spmat_descr descr;
        rocsparse_format*           format;

        rocsparse_status call() const
        {
            return rocsparse_spmat_get_format(descr, format);
        }
    };

    // The arguments of rocsparse_spmat_get_index_base, in API order.
    struct spmat_get_index_base_bell_args
    {
        rocsparse_const_spmat_descr descr;
        rocsparse_index_base*       idx_base;

        rocsparse_status call() const
        {
            return rocsparse_spmat_get_index_base(descr, idx_base);
        }
    };

    // The arguments of rocsparse_const_spmat_get_values, in API order.
    struct spmat_get_values_bell_args
    {
        rocsparse_const_spmat_descr descr;
        const void**                values;

        rocsparse_status call() const
        {
            return rocsparse_const_spmat_get_values(descr, values);
        }
    };

    // The arguments of rocsparse_spmat_get_strided_batch, in API order.
    struct spmat_get_strided_batch_bell_args
    {
        rocsparse_const_spmat_descr descr;
        rocsparse_int*              batch_count;

        rocsparse_status call() const
        {
            return rocsparse_spmat_get_strided_batch(descr, batch_count);
        }
    };

    template <typename Types>
    class ConstSpmatDescrBadArg : public ::testing::Test
    {
    protected:
        using I = typename Types::index_ptr;
        using J = typename Types::index_col;
        using T = typename Types::value;

        static constexpr int64_t safe_size = 100;

        // Created first, so it is destroyed after the descriptors that use it. A
        // failed creation throws, and gtest reports it as a failure of this test.
        rocsparse_local_handle      local_handle;
        int64_t                     out_rows{};
        int64_t                     out_cols{};
        int64_t                     out_nnz{};
        const void*                 out_coo_row_ind{};
        const void*                 out_coo_col_ind{};
        const void*                 out_coo_val{};
        rocsparse_indextype         out_idx_type{};
        rocsparse_index_base        out_idx_base{};
        rocsparse_datatype          out_data_type{};
        const void*                 out_csr_row_ptr{};
        const void*                 out_csr_col_ind{};
        const void*                 out_csr_val{};
        rocsparse_indextype         out_row_ptr_type{};
        rocsparse_indextype         out_col_ind_type{};
        const void*                 out_csc_col_ptr{};
        const void*                 out_csc_row_ind{};
        const void*                 out_csc_val{};
        rocsparse_indextype         out_col_ptr_type{};
        rocsparse_indextype         out_row_ind_type{};
        int64_t                     out_sell_slice_size{};
        int64_t                     out_sell_colval_size{};
        const void*                 out_sell_slice_offsets{};
        const void*                 out_sell_col_ind{};
        const void*                 out_sell_val{};
        rocsparse_indextype         out_sell_slice_offsets_type{};
        rocsparse_indextype         out_sell_col_ind_type{};
        int64_t                     out_brows{};
        int64_t                     out_bcols{};
        int64_t                     out_bnnz{};
        rocsparse_direction         out_block_dir{};
        int64_t                     out_block_dim{};
        const void*                 out_bsr_row_ptr{};
        const void*                 out_bsr_col_ind{};
        const void*                 out_bsr_val{};
        rocsparse_direction         out_ell_block_dir{};
        int64_t                     out_ell_block_dim{};
        int64_t                     out_ell_cols{};
        const void*                 out_ell_col_ind{};
        const void*                 out_ell_val{};
        rocsparse_format            out_format{};
        const void*                 out_values{};
        rocsparse_int               out_batch_count{};
        rocsparse_const_spmat_descr created{};
        rocsparse_const_spmat_descr d_coo{};
        rocsparse_const_spmat_descr d_csr{};
        rocsparse_const_spmat_descr d_csc{};
        rocsparse_const_spmat_descr d_sell{};
        rocsparse_const_spmat_descr d_bsr{};
        rocsparse_const_spmat_descr d_bell{};

        // Each descriptor is destroyed before the handle, as they are declared after it.

        // Arguments that pass validation, one set per phase.
        create_coo_args                   valid_create_coo{};
        create_csr_args                   valid_create_csr{};
        create_csc_args                   valid_create_csc{};
        create_sell_args                  valid_create_sell{};
        create_bsr_args                   valid_create_bsr{};
        create_bell_args                  valid_create_bell{};
        get_coo_args                      valid_get_coo{};
        get_csr_args                      valid_get_csr{};
        get_csc_args                      valid_get_csc{};
        get_sell_args                     valid_get_sell{};
        get_bsr_args                      valid_get_bsr{};
        get_bell_args                     valid_get_bell{};
        spmat_get_size_coo_args           valid_spmat_get_size_coo{};
        spmat_get_format_coo_args         valid_spmat_get_format_coo{};
        spmat_get_index_base_coo_args     valid_spmat_get_index_base_coo{};
        spmat_get_values_coo_args         valid_spmat_get_values_coo{};
        spmat_get_strided_batch_coo_args  valid_spmat_get_strided_batch_coo{};
        spmat_get_size_csr_args           valid_spmat_get_size_csr{};
        spmat_get_format_csr_args         valid_spmat_get_format_csr{};
        spmat_get_index_base_csr_args     valid_spmat_get_index_base_csr{};
        spmat_get_values_csr_args         valid_spmat_get_values_csr{};
        spmat_get_strided_batch_csr_args  valid_spmat_get_strided_batch_csr{};
        spmat_get_size_csc_args           valid_spmat_get_size_csc{};
        spmat_get_format_csc_args         valid_spmat_get_format_csc{};
        spmat_get_index_base_csc_args     valid_spmat_get_index_base_csc{};
        spmat_get_values_csc_args         valid_spmat_get_values_csc{};
        spmat_get_strided_batch_csc_args  valid_spmat_get_strided_batch_csc{};
        spmat_get_size_sell_args          valid_spmat_get_size_sell{};
        spmat_get_format_sell_args        valid_spmat_get_format_sell{};
        spmat_get_index_base_sell_args    valid_spmat_get_index_base_sell{};
        spmat_get_values_sell_args        valid_spmat_get_values_sell{};
        spmat_get_strided_batch_sell_args valid_spmat_get_strided_batch_sell{};
        spmat_get_size_bsr_args           valid_spmat_get_size_bsr{};
        spmat_get_format_bsr_args         valid_spmat_get_format_bsr{};
        spmat_get_index_base_bsr_args     valid_spmat_get_index_base_bsr{};
        spmat_get_values_bsr_args         valid_spmat_get_values_bsr{};
        spmat_get_strided_batch_bsr_args  valid_spmat_get_strided_batch_bsr{};
        spmat_get_size_bell_args          valid_spmat_get_size_bell{};
        spmat_get_format_bell_args        valid_spmat_get_format_bell{};
        spmat_get_index_base_bell_args    valid_spmat_get_index_base_bell{};
        spmat_get_values_bell_args        valid_spmat_get_values_bell{};
        spmat_get_strided_batch_bell_args valid_spmat_get_strided_batch_bell{};

        void SetUp() override
        {
            ASSERT_EQ(rocsparse_create_const_coo_descr(&d_coo,
                                                       safe_size,
                                                       safe_size,
                                                       safe_size,
                                                       fake_pointer(),
                                                       fake_pointer(),
                                                       fake_pointer(),
                                                       bad_arg_ut::index_type_of<I>(),
                                                       rocsparse_index_base_zero,
                                                       rocsparse_ut::dt_of<T>()),
                      rocsparse_status_success);
            ASSERT_EQ(rocsparse_create_const_csr_descr(&d_csr,
                                                       safe_size,
                                                       safe_size,
                                                       safe_size,
                                                       fake_pointer(),
                                                       fake_pointer(),
                                                       fake_pointer(),
                                                       bad_arg_ut::index_type_of<I>(),
                                                       bad_arg_ut::index_type_of<J>(),
                                                       rocsparse_index_base_zero,
                                                       rocsparse_ut::dt_of<T>()),
                      rocsparse_status_success);
            ASSERT_EQ(rocsparse_create_const_csc_descr(&d_csc,
                                                       safe_size,
                                                       safe_size,
                                                       safe_size,
                                                       fake_pointer(),
                                                       fake_pointer(),
                                                       fake_pointer(),
                                                       bad_arg_ut::index_type_of<I>(),
                                                       bad_arg_ut::index_type_of<J>(),
                                                       rocsparse_index_base_zero,
                                                       rocsparse_ut::dt_of<T>()),
                      rocsparse_status_success);
            ASSERT_EQ(rocsparse_create_const_sell_descr(&d_sell,
                                                        safe_size,
                                                        safe_size,
                                                        safe_size,
                                                        safe_size,
                                                        safe_size,
                                                        fake_pointer(),
                                                        fake_pointer(),
                                                        fake_pointer(),
                                                        bad_arg_ut::index_type_of<I>(),
                                                        bad_arg_ut::index_type_of<J>(),
                                                        rocsparse_index_base_zero,
                                                        rocsparse_ut::dt_of<T>()),
                      rocsparse_status_success);
            ASSERT_EQ(rocsparse_create_const_bsr_descr(&d_bsr,
                                                       safe_size,
                                                       safe_size,
                                                       safe_size,
                                                       rocsparse_direction_row,
                                                       safe_size,
                                                       fake_pointer(),
                                                       fake_pointer(),
                                                       fake_pointer(),
                                                       bad_arg_ut::index_type_of<I>(),
                                                       bad_arg_ut::index_type_of<J>(),
                                                       rocsparse_index_base_zero,
                                                       rocsparse_ut::dt_of<T>()),
                      rocsparse_status_success);
            ASSERT_EQ(rocsparse_create_const_bell_descr(&d_bell,
                                                        safe_size,
                                                        safe_size,
                                                        rocsparse_direction_row,
                                                        safe_size,
                                                        safe_size,
                                                        fake_pointer(),
                                                        fake_pointer(),
                                                        bad_arg_ut::index_type_of<I>(),
                                                        rocsparse_index_base_zero,
                                                        rocsparse_ut::dt_of<T>()),
                      rocsparse_status_success);
            valid_create_coo.descr       = &created;
            valid_create_coo.rows        = safe_size;
            valid_create_coo.cols        = safe_size;
            valid_create_coo.nnz         = safe_size;
            valid_create_coo.coo_row_ind = fake_pointer();
            valid_create_coo.coo_col_ind = fake_pointer();
            valid_create_coo.coo_val     = fake_pointer();
            valid_create_coo.idx_type    = bad_arg_ut::index_type_of<I>();
            valid_create_coo.idx_base    = rocsparse_index_base_zero;
            valid_create_coo.data_type   = rocsparse_ut::dt_of<T>();

            valid_create_csr.descr        = &created;
            valid_create_csr.rows         = safe_size;
            valid_create_csr.cols         = safe_size;
            valid_create_csr.nnz          = safe_size;
            valid_create_csr.csr_row_ptr  = fake_pointer();
            valid_create_csr.csr_col_ind  = fake_pointer();
            valid_create_csr.csr_val      = fake_pointer();
            valid_create_csr.row_ptr_type = bad_arg_ut::index_type_of<I>();
            valid_create_csr.col_ind_type = bad_arg_ut::index_type_of<J>();
            valid_create_csr.idx_base     = rocsparse_index_base_zero;
            valid_create_csr.data_type    = rocsparse_ut::dt_of<T>();

            valid_create_csc.descr        = &created;
            valid_create_csc.rows         = safe_size;
            valid_create_csc.cols         = safe_size;
            valid_create_csc.nnz          = safe_size;
            valid_create_csc.csc_col_ptr  = fake_pointer();
            valid_create_csc.csc_row_ind  = fake_pointer();
            valid_create_csc.csc_val      = fake_pointer();
            valid_create_csc.col_ptr_type = bad_arg_ut::index_type_of<I>();
            valid_create_csc.row_ind_type = bad_arg_ut::index_type_of<J>();
            valid_create_csc.idx_base     = rocsparse_index_base_zero;
            valid_create_csc.data_type    = rocsparse_ut::dt_of<T>();

            valid_create_sell.descr                   = &created;
            valid_create_sell.rows                    = safe_size;
            valid_create_sell.cols                    = safe_size;
            valid_create_sell.nnz                     = safe_size;
            valid_create_sell.sell_slice_size         = safe_size;
            valid_create_sell.sell_colval_size        = safe_size;
            valid_create_sell.sell_slice_offsets      = fake_pointer();
            valid_create_sell.sell_col_ind            = fake_pointer();
            valid_create_sell.sell_val                = fake_pointer();
            valid_create_sell.sell_slice_offsets_type = bad_arg_ut::index_type_of<I>();
            valid_create_sell.sell_col_ind_type       = bad_arg_ut::index_type_of<J>();
            valid_create_sell.idx_base                = rocsparse_index_base_zero;
            valid_create_sell.data_type               = rocsparse_ut::dt_of<T>();

            valid_create_bsr.descr        = &created;
            valid_create_bsr.brows        = safe_size;
            valid_create_bsr.bcols        = safe_size;
            valid_create_bsr.bnnz         = safe_size;
            valid_create_bsr.block_dir    = rocsparse_direction_row;
            valid_create_bsr.block_dim    = safe_size;
            valid_create_bsr.bsr_row_ptr  = fake_pointer();
            valid_create_bsr.bsr_col_ind  = fake_pointer();
            valid_create_bsr.bsr_val      = fake_pointer();
            valid_create_bsr.row_ptr_type = bad_arg_ut::index_type_of<I>();
            valid_create_bsr.col_ind_type = bad_arg_ut::index_type_of<J>();
            valid_create_bsr.idx_base     = rocsparse_index_base_zero;
            valid_create_bsr.data_type    = rocsparse_ut::dt_of<T>();

            valid_create_bell.descr         = &created;
            valid_create_bell.rows          = safe_size;
            valid_create_bell.cols          = safe_size;
            valid_create_bell.ell_block_dir = rocsparse_direction_row;
            valid_create_bell.ell_block_dim = safe_size;
            valid_create_bell.ell_cols      = safe_size;
            valid_create_bell.ell_col_ind   = fake_pointer();
            valid_create_bell.ell_val       = fake_pointer();
            valid_create_bell.idx_type      = bad_arg_ut::index_type_of<I>();
            valid_create_bell.idx_base      = rocsparse_index_base_zero;
            valid_create_bell.data_type     = rocsparse_ut::dt_of<T>();

            valid_get_coo.descr       = d_coo;
            valid_get_coo.rows        = &out_rows;
            valid_get_coo.cols        = &out_cols;
            valid_get_coo.nnz         = &out_nnz;
            valid_get_coo.coo_row_ind = &out_coo_row_ind;
            valid_get_coo.coo_col_ind = &out_coo_col_ind;
            valid_get_coo.coo_val     = &out_coo_val;
            valid_get_coo.idx_type    = &out_idx_type;
            valid_get_coo.idx_base    = &out_idx_base;
            valid_get_coo.data_type   = &out_data_type;

            valid_get_csr.descr        = d_csr;
            valid_get_csr.rows         = &out_rows;
            valid_get_csr.cols         = &out_cols;
            valid_get_csr.nnz          = &out_nnz;
            valid_get_csr.csr_row_ptr  = &out_csr_row_ptr;
            valid_get_csr.csr_col_ind  = &out_csr_col_ind;
            valid_get_csr.csr_val      = &out_csr_val;
            valid_get_csr.row_ptr_type = &out_row_ptr_type;
            valid_get_csr.col_ind_type = &out_col_ind_type;
            valid_get_csr.idx_base     = &out_idx_base;
            valid_get_csr.data_type    = &out_data_type;

            valid_get_csc.descr        = d_csc;
            valid_get_csc.rows         = &out_rows;
            valid_get_csc.cols         = &out_cols;
            valid_get_csc.nnz          = &out_nnz;
            valid_get_csc.csc_col_ptr  = &out_csc_col_ptr;
            valid_get_csc.csc_row_ind  = &out_csc_row_ind;
            valid_get_csc.csc_val      = &out_csc_val;
            valid_get_csc.col_ptr_type = &out_col_ptr_type;
            valid_get_csc.row_ind_type = &out_row_ind_type;
            valid_get_csc.idx_base     = &out_idx_base;
            valid_get_csc.data_type    = &out_data_type;

            valid_get_sell.descr                   = d_sell;
            valid_get_sell.rows                    = &out_rows;
            valid_get_sell.cols                    = &out_cols;
            valid_get_sell.nnz                     = &out_nnz;
            valid_get_sell.sell_slice_size         = &out_sell_slice_size;
            valid_get_sell.sell_colval_size        = &out_sell_colval_size;
            valid_get_sell.sell_slice_offsets      = &out_sell_slice_offsets;
            valid_get_sell.sell_col_ind            = &out_sell_col_ind;
            valid_get_sell.sell_val                = &out_sell_val;
            valid_get_sell.sell_slice_offsets_type = &out_sell_slice_offsets_type;
            valid_get_sell.sell_col_ind_type       = &out_sell_col_ind_type;
            valid_get_sell.idx_base                = &out_idx_base;
            valid_get_sell.data_type               = &out_data_type;

            valid_get_bsr.descr        = d_bsr;
            valid_get_bsr.brows        = &out_brows;
            valid_get_bsr.bcols        = &out_bcols;
            valid_get_bsr.bnnz         = &out_bnnz;
            valid_get_bsr.block_dir    = &out_block_dir;
            valid_get_bsr.block_dim    = &out_block_dim;
            valid_get_bsr.bsr_row_ptr  = &out_bsr_row_ptr;
            valid_get_bsr.bsr_col_ind  = &out_bsr_col_ind;
            valid_get_bsr.bsr_val      = &out_bsr_val;
            valid_get_bsr.row_ptr_type = &out_row_ptr_type;
            valid_get_bsr.col_ind_type = &out_col_ind_type;
            valid_get_bsr.idx_base     = &out_idx_base;
            valid_get_bsr.data_type    = &out_data_type;

            valid_get_bell.descr         = d_bell;
            valid_get_bell.rows          = &out_rows;
            valid_get_bell.cols          = &out_cols;
            valid_get_bell.ell_block_dir = &out_ell_block_dir;
            valid_get_bell.ell_block_dim = &out_ell_block_dim;
            valid_get_bell.ell_cols      = &out_ell_cols;
            valid_get_bell.ell_col_ind   = &out_ell_col_ind;
            valid_get_bell.ell_val       = &out_ell_val;
            valid_get_bell.idx_type      = &out_idx_type;
            valid_get_bell.idx_base      = &out_idx_base;
            valid_get_bell.data_type     = &out_data_type;

            valid_spmat_get_size_coo.descr = d_coo;
            valid_spmat_get_size_coo.rows  = &out_rows;
            valid_spmat_get_size_coo.cols  = &out_cols;
            valid_spmat_get_size_coo.nnz   = &out_nnz;

            valid_spmat_get_format_coo.descr  = d_coo;
            valid_spmat_get_format_coo.format = &out_format;

            valid_spmat_get_index_base_coo.descr    = d_coo;
            valid_spmat_get_index_base_coo.idx_base = &out_idx_base;

            valid_spmat_get_values_coo.descr  = d_coo;
            valid_spmat_get_values_coo.values = &out_values;

            valid_spmat_get_strided_batch_coo.descr       = d_coo;
            valid_spmat_get_strided_batch_coo.batch_count = &out_batch_count;

            valid_spmat_get_size_csr.descr = d_csr;
            valid_spmat_get_size_csr.rows  = &out_rows;
            valid_spmat_get_size_csr.cols  = &out_cols;
            valid_spmat_get_size_csr.nnz   = &out_nnz;

            valid_spmat_get_format_csr.descr  = d_csr;
            valid_spmat_get_format_csr.format = &out_format;

            valid_spmat_get_index_base_csr.descr    = d_csr;
            valid_spmat_get_index_base_csr.idx_base = &out_idx_base;

            valid_spmat_get_values_csr.descr  = d_csr;
            valid_spmat_get_values_csr.values = &out_values;

            valid_spmat_get_strided_batch_csr.descr       = d_csr;
            valid_spmat_get_strided_batch_csr.batch_count = &out_batch_count;

            valid_spmat_get_size_csc.descr = d_csc;
            valid_spmat_get_size_csc.rows  = &out_rows;
            valid_spmat_get_size_csc.cols  = &out_cols;
            valid_spmat_get_size_csc.nnz   = &out_nnz;

            valid_spmat_get_format_csc.descr  = d_csc;
            valid_spmat_get_format_csc.format = &out_format;

            valid_spmat_get_index_base_csc.descr    = d_csc;
            valid_spmat_get_index_base_csc.idx_base = &out_idx_base;

            valid_spmat_get_values_csc.descr  = d_csc;
            valid_spmat_get_values_csc.values = &out_values;

            valid_spmat_get_strided_batch_csc.descr       = d_csc;
            valid_spmat_get_strided_batch_csc.batch_count = &out_batch_count;

            valid_spmat_get_size_sell.descr = d_sell;
            valid_spmat_get_size_sell.rows  = &out_rows;
            valid_spmat_get_size_sell.cols  = &out_cols;
            valid_spmat_get_size_sell.nnz   = &out_nnz;

            valid_spmat_get_format_sell.descr  = d_sell;
            valid_spmat_get_format_sell.format = &out_format;

            valid_spmat_get_index_base_sell.descr    = d_sell;
            valid_spmat_get_index_base_sell.idx_base = &out_idx_base;

            valid_spmat_get_values_sell.descr  = d_sell;
            valid_spmat_get_values_sell.values = &out_values;

            valid_spmat_get_strided_batch_sell.descr       = d_sell;
            valid_spmat_get_strided_batch_sell.batch_count = &out_batch_count;

            valid_spmat_get_size_bsr.descr = d_bsr;
            valid_spmat_get_size_bsr.rows  = &out_rows;
            valid_spmat_get_size_bsr.cols  = &out_cols;
            valid_spmat_get_size_bsr.nnz   = &out_nnz;

            valid_spmat_get_format_bsr.descr  = d_bsr;
            valid_spmat_get_format_bsr.format = &out_format;

            valid_spmat_get_index_base_bsr.descr    = d_bsr;
            valid_spmat_get_index_base_bsr.idx_base = &out_idx_base;

            valid_spmat_get_values_bsr.descr  = d_bsr;
            valid_spmat_get_values_bsr.values = &out_values;

            valid_spmat_get_strided_batch_bsr.descr       = d_bsr;
            valid_spmat_get_strided_batch_bsr.batch_count = &out_batch_count;

            valid_spmat_get_size_bell.descr = d_bell;
            valid_spmat_get_size_bell.rows  = &out_rows;
            valid_spmat_get_size_bell.cols  = &out_cols;
            valid_spmat_get_size_bell.nnz   = &out_nnz;

            valid_spmat_get_format_bell.descr  = d_bell;
            valid_spmat_get_format_bell.format = &out_format;

            valid_spmat_get_index_base_bell.descr    = d_bell;
            valid_spmat_get_index_base_bell.idx_base = &out_idx_base;

            valid_spmat_get_values_bell.descr  = d_bell;
            valid_spmat_get_values_bell.values = &out_values;

            valid_spmat_get_strided_batch_bell.descr       = d_bell;
            valid_spmat_get_strided_batch_bell.batch_count = &out_batch_count;
        }

        void TearDown() override
        {
            (void)rocsparse_destroy_spmat_descr(d_coo);
            (void)rocsparse_destroy_spmat_descr(d_csr);
            (void)rocsparse_destroy_spmat_descr(d_csc);
            (void)rocsparse_destroy_spmat_descr(d_sell);
            (void)rocsparse_destroy_spmat_descr(d_bsr);
            (void)rocsparse_destroy_spmat_descr(d_bell);
            (void)rocsparse_destroy_spmat_descr(created);
        }

        // Checks the status of a create call that wrote to created, and destroys
        // the descriptor if the call made one.
        void check_create(const char* what, rocsparse_status status, rocsparse_status expected)
        {
            rocsparse_status destroy_status = rocsparse_status_success;
            if(status == rocsparse_status_success)
            {
                destroy_status = rocsparse_destroy_spmat_descr(created);
            }
            // The descriptor is gone: forget it, so that a failed check below does not
            // make TearDown destroy it a second time.
            created = nullptr;
            ASSERT_EQ(status, expected) << what;
            ASSERT_EQ(destroy_status, rocsparse_status_success) << what;
        }

        // Every argument of rocsparse_create_const_coo_descr, in API order.
        static std::vector<bad_arg_case<create_coo_args>> create_coo_cases()
        {
            using args = create_coo_args;
            return {
                // clang-format off
                {"descr", 0, [](args& a) { a.descr = nullptr; }, rocsparse_status_invalid_pointer},
                {"rows", 1, [](args& a) { a.rows = -1; }, rocsparse_status_invalid_size},
                {"cols", 2, [](args& a) { a.cols = -1; }, rocsparse_status_invalid_size},
                {"nnz", 3, [](args& a) { a.nnz = -1; }, rocsparse_status_invalid_size},
                {"coo_row_ind", 4, [](args& a) { a.coo_row_ind = nullptr; }, rocsparse_status_invalid_pointer},
                {"coo_col_ind", 5, [](args& a) { a.coo_col_ind = nullptr; }, rocsparse_status_invalid_pointer},
                {"coo_val", 6, [](args& a) { a.coo_val = nullptr; }, rocsparse_status_invalid_pointer},
                {"idx_type", 7, [](args& a) { a.idx_type = static_cast<rocsparse_indextype>(-1); }, rocsparse_status_invalid_value},
                {"idx_base", 8, [](args& a) { a.idx_base = static_cast<rocsparse_index_base>(-1); }, rocsparse_status_invalid_value},
                {"data_type", 9, [](args& a) { a.data_type = static_cast<rocsparse_datatype>(-1); }, rocsparse_status_invalid_value},
                // clang-format on
            };
        }

        // Every argument of rocsparse_create_const_csr_descr, in API order.
        static std::vector<bad_arg_case<create_csr_args>> create_csr_cases()
        {
            using args = create_csr_args;
            return {
                // clang-format off
                {"descr", 0, [](args& a) { a.descr = nullptr; }, rocsparse_status_invalid_pointer},
                {"rows", 1, [](args& a) { a.rows = -1; }, rocsparse_status_invalid_size},
                {"cols", 2, [](args& a) { a.cols = -1; }, rocsparse_status_invalid_size},
                {"nnz", 3, [](args& a) { a.nnz = -1; }, rocsparse_status_invalid_size},
                {"csr_row_ptr", 4, [](args& a) { a.csr_row_ptr = nullptr; }, rocsparse_status_invalid_pointer},
                {"csr_col_ind", 5, [](args& a) { a.csr_col_ind = nullptr; }, rocsparse_status_invalid_pointer},
                {"csr_val", 6, [](args& a) { a.csr_val = nullptr; }, rocsparse_status_invalid_pointer},
                {"row_ptr_type", 7, [](args& a) { a.row_ptr_type = static_cast<rocsparse_indextype>(-1); }, rocsparse_status_invalid_value},
                {"col_ind_type", 8, [](args& a) { a.col_ind_type = static_cast<rocsparse_indextype>(-1); }, rocsparse_status_invalid_value},
                {"idx_base", 9, [](args& a) { a.idx_base = static_cast<rocsparse_index_base>(-1); }, rocsparse_status_invalid_value},
                {"data_type", 10, [](args& a) { a.data_type = static_cast<rocsparse_datatype>(-1); }, rocsparse_status_invalid_value},
                // clang-format on
            };
        }

        // Every argument of rocsparse_create_const_csc_descr, in API order.
        static std::vector<bad_arg_case<create_csc_args>> create_csc_cases()
        {
            using args = create_csc_args;
            return {
                // clang-format off
                {"descr", 0, [](args& a) { a.descr = nullptr; }, rocsparse_status_invalid_pointer},
                {"rows", 1, [](args& a) { a.rows = -1; }, rocsparse_status_invalid_size},
                {"cols", 2, [](args& a) { a.cols = -1; }, rocsparse_status_invalid_size},
                {"nnz", 3, [](args& a) { a.nnz = -1; }, rocsparse_status_invalid_size},
                {"csc_col_ptr", 4, [](args& a) { a.csc_col_ptr = nullptr; }, rocsparse_status_invalid_pointer},
                {"csc_row_ind", 5, [](args& a) { a.csc_row_ind = nullptr; }, rocsparse_status_invalid_pointer},
                {"csc_val", 6, [](args& a) { a.csc_val = nullptr; }, rocsparse_status_invalid_pointer},
                {"col_ptr_type", 7, [](args& a) { a.col_ptr_type = static_cast<rocsparse_indextype>(-1); }, rocsparse_status_invalid_value},
                {"row_ind_type", 8, [](args& a) { a.row_ind_type = static_cast<rocsparse_indextype>(-1); }, rocsparse_status_invalid_value},
                {"idx_base", 9, [](args& a) { a.idx_base = static_cast<rocsparse_index_base>(-1); }, rocsparse_status_invalid_value},
                {"data_type", 10, [](args& a) { a.data_type = static_cast<rocsparse_datatype>(-1); }, rocsparse_status_invalid_value},
                // clang-format on
            };
        }

        // Every argument of rocsparse_create_const_sell_descr, in API order.
        static std::vector<bad_arg_case<create_sell_args>> create_sell_cases()
        {
            using args = create_sell_args;
            return {
                // clang-format off
                {"descr", 0, [](args& a) { a.descr = nullptr; }, rocsparse_status_invalid_pointer},
                {"rows", 1, [](args& a) { a.rows = -1; }, rocsparse_status_invalid_size},
                {"cols", 2, [](args& a) { a.cols = -1; }, rocsparse_status_invalid_size},
                {"nnz", 3, [](args& a) { a.nnz = -1; }, rocsparse_status_invalid_size},
                {"sell_slice_size", 4, [](args& a) { a.sell_slice_size = -1; }, rocsparse_status_invalid_size},
                {"sell_colval_size", 5, [](args& a) { a.sell_colval_size = -1; }, rocsparse_status_invalid_size},
                {"sell_slice_offsets", 6, [](args& a) { a.sell_slice_offsets = nullptr; }, rocsparse_status_invalid_pointer},
                {"sell_col_ind", 7, [](args& a) { a.sell_col_ind = nullptr; }, rocsparse_status_invalid_pointer},
                {"sell_val", 8, [](args& a) { a.sell_val = nullptr; }, rocsparse_status_invalid_pointer},
                {"sell_slice_offsets_type", 9, [](args& a) { a.sell_slice_offsets_type = static_cast<rocsparse_indextype>(-1); }, rocsparse_status_invalid_value},
                {"sell_col_ind_type", 10, [](args& a) { a.sell_col_ind_type = static_cast<rocsparse_indextype>(-1); }, rocsparse_status_invalid_value},
                {"idx_base", 11, [](args& a) { a.idx_base = static_cast<rocsparse_index_base>(-1); }, rocsparse_status_invalid_value},
                {"data_type", 12, [](args& a) { a.data_type = static_cast<rocsparse_datatype>(-1); }, rocsparse_status_invalid_value},
                // clang-format on
            };
        }

        // Every argument of rocsparse_create_const_bsr_descr, in API order.
        static std::vector<bad_arg_case<create_bsr_args>> create_bsr_cases()
        {
            using args = create_bsr_args;
            return {
                // clang-format off
                {"descr", 0, [](args& a) { a.descr = nullptr; }, rocsparse_status_invalid_pointer},
                {"brows", 1, [](args& a) { a.brows = -1; }, rocsparse_status_invalid_size},
                {"bcols", 2, [](args& a) { a.bcols = -1; }, rocsparse_status_invalid_size},
                {"bnnz", 3, [](args& a) { a.bnnz = -1; }, rocsparse_status_invalid_size},
                {"block_dir", 4, [](args& a) { a.block_dir = static_cast<rocsparse_direction>(-1); }, rocsparse_status_invalid_value},
                {"block_dim", 5, [](args& a) { a.block_dim = -1; }, rocsparse_status_invalid_size},
                {"bsr_row_ptr", 6, [](args& a) { a.bsr_row_ptr = nullptr; }, rocsparse_status_invalid_pointer},
                {"bsr_col_ind", 7, [](args& a) { a.bsr_col_ind = nullptr; }, rocsparse_status_invalid_pointer},
                {"bsr_val", 8, [](args& a) { a.bsr_val = nullptr; }, rocsparse_status_invalid_pointer},
                {"row_ptr_type", 9, [](args& a) { a.row_ptr_type = static_cast<rocsparse_indextype>(-1); }, rocsparse_status_invalid_value},
                {"col_ind_type", 10, [](args& a) { a.col_ind_type = static_cast<rocsparse_indextype>(-1); }, rocsparse_status_invalid_value},
                {"idx_base", 11, [](args& a) { a.idx_base = static_cast<rocsparse_index_base>(-1); }, rocsparse_status_invalid_value},
                {"data_type", 12, [](args& a) { a.data_type = static_cast<rocsparse_datatype>(-1); }, rocsparse_status_invalid_value},
                // clang-format on
            };
        }

        // Every argument of rocsparse_create_const_bell_descr, in API order.
        static std::vector<bad_arg_case<create_bell_args>> create_bell_cases()
        {
            using args = create_bell_args;
            return {
                // clang-format off
                {"descr", 0, [](args& a) { a.descr = nullptr; }, rocsparse_status_invalid_pointer},
                {"rows", 1, [](args& a) { a.rows = -1; }, rocsparse_status_invalid_size},
                {"cols", 2, [](args& a) { a.cols = -1; }, rocsparse_status_invalid_size},
                {"ell_block_dir", 3, [](args& a) { a.ell_block_dir = static_cast<rocsparse_direction>(-1); }, rocsparse_status_invalid_value},
                {"ell_block_dim", 4, [](args& a) { a.ell_block_dim = -1; }, rocsparse_status_invalid_size},
                {"ell_cols", 5, [](args& a) { a.ell_cols = -1; }, rocsparse_status_invalid_size},
                {"ell_col_ind", 6, [](args& a) { a.ell_col_ind = nullptr; }, rocsparse_status_invalid_pointer},
                {"ell_val", 7, [](args& a) { a.ell_val = nullptr; }, rocsparse_status_invalid_pointer},
                {"idx_type", 8, [](args& a) { a.idx_type = static_cast<rocsparse_indextype>(-1); }, rocsparse_status_invalid_value},
                {"idx_base", 9, [](args& a) { a.idx_base = static_cast<rocsparse_index_base>(-1); }, rocsparse_status_invalid_value},
                {"data_type", 10, [](args& a) { a.data_type = static_cast<rocsparse_datatype>(-1); }, rocsparse_status_invalid_value},
                // clang-format on
            };
        }

        // Every argument of rocsparse_const_coo_get, in API order.
        static std::vector<bad_arg_case<get_coo_args>> get_coo_cases()
        {
            using args = get_coo_args;
            return {
                // clang-format off
                {"descr", 0, [](args& a) { a.descr = nullptr; }, rocsparse_status_invalid_pointer},
                {"rows", 1, [](args& a) { a.rows = nullptr; }, rocsparse_status_invalid_pointer},
                {"cols", 2, [](args& a) { a.cols = nullptr; }, rocsparse_status_invalid_pointer},
                {"nnz", 3, [](args& a) { a.nnz = nullptr; }, rocsparse_status_invalid_pointer},
                {"coo_row_ind", 4, [](args& a) { a.coo_row_ind = nullptr; }, rocsparse_status_invalid_pointer},
                {"coo_col_ind", 5, [](args& a) { a.coo_col_ind = nullptr; }, rocsparse_status_invalid_pointer},
                {"coo_val", 6, [](args& a) { a.coo_val = nullptr; }, rocsparse_status_invalid_pointer},
                {"idx_type", 7, [](args& a) { a.idx_type = nullptr; }, rocsparse_status_invalid_pointer},
                {"idx_base", 8, [](args& a) { a.idx_base = nullptr; }, rocsparse_status_invalid_pointer},
                {"data_type", 9, [](args& a) { a.data_type = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }

        // Every argument of rocsparse_const_csr_get, in API order.
        static std::vector<bad_arg_case<get_csr_args>> get_csr_cases()
        {
            using args = get_csr_args;
            return {
                // clang-format off
                {"descr", 0, [](args& a) { a.descr = nullptr; }, rocsparse_status_invalid_pointer},
                {"rows", 1, [](args& a) { a.rows = nullptr; }, rocsparse_status_invalid_pointer},
                {"cols", 2, [](args& a) { a.cols = nullptr; }, rocsparse_status_invalid_pointer},
                {"nnz", 3, [](args& a) { a.nnz = nullptr; }, rocsparse_status_invalid_pointer},
                {"csr_row_ptr", 4, [](args& a) { a.csr_row_ptr = nullptr; }, rocsparse_status_invalid_pointer},
                {"csr_col_ind", 5, [](args& a) { a.csr_col_ind = nullptr; }, rocsparse_status_invalid_pointer},
                {"csr_val", 6, [](args& a) { a.csr_val = nullptr; }, rocsparse_status_invalid_pointer},
                {"row_ptr_type", 7, [](args& a) { a.row_ptr_type = nullptr; }, rocsparse_status_invalid_pointer},
                {"col_ind_type", 8, [](args& a) { a.col_ind_type = nullptr; }, rocsparse_status_invalid_pointer},
                {"idx_base", 9, [](args& a) { a.idx_base = nullptr; }, rocsparse_status_invalid_pointer},
                {"data_type", 10, [](args& a) { a.data_type = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }

        // Every argument of rocsparse_const_csc_get, in API order.
        static std::vector<bad_arg_case<get_csc_args>> get_csc_cases()
        {
            using args = get_csc_args;
            return {
                // clang-format off
                {"descr", 0, [](args& a) { a.descr = nullptr; }, rocsparse_status_invalid_pointer},
                {"rows", 1, [](args& a) { a.rows = nullptr; }, rocsparse_status_invalid_pointer},
                {"cols", 2, [](args& a) { a.cols = nullptr; }, rocsparse_status_invalid_pointer},
                {"nnz", 3, [](args& a) { a.nnz = nullptr; }, rocsparse_status_invalid_pointer},
                {"csc_col_ptr", 4, [](args& a) { a.csc_col_ptr = nullptr; }, rocsparse_status_invalid_pointer},
                {"csc_row_ind", 5, [](args& a) { a.csc_row_ind = nullptr; }, rocsparse_status_invalid_pointer},
                {"csc_val", 6, [](args& a) { a.csc_val = nullptr; }, rocsparse_status_invalid_pointer},
                {"col_ptr_type", 7, [](args& a) { a.col_ptr_type = nullptr; }, rocsparse_status_invalid_pointer},
                {"row_ind_type", 8, [](args& a) { a.row_ind_type = nullptr; }, rocsparse_status_invalid_pointer},
                {"idx_base", 9, [](args& a) { a.idx_base = nullptr; }, rocsparse_status_invalid_pointer},
                {"data_type", 10, [](args& a) { a.data_type = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }

        // Every argument of rocsparse_const_sell_get, in API order.
        static std::vector<bad_arg_case<get_sell_args>> get_sell_cases()
        {
            using args = get_sell_args;
            return {
                // clang-format off
                {"descr", 0, [](args& a) { a.descr = nullptr; }, rocsparse_status_invalid_pointer},
                {"rows", 1, [](args& a) { a.rows = nullptr; }, rocsparse_status_invalid_pointer},
                {"cols", 2, [](args& a) { a.cols = nullptr; }, rocsparse_status_invalid_pointer},
                {"nnz", 3, [](args& a) { a.nnz = nullptr; }, rocsparse_status_invalid_pointer},
                {"sell_slice_size", 4, [](args& a) { a.sell_slice_size = nullptr; }, rocsparse_status_invalid_pointer},
                {"sell_colval_size", 5, [](args& a) { a.sell_colval_size = nullptr; }, rocsparse_status_invalid_pointer},
                {"sell_slice_offsets", 6, [](args& a) { a.sell_slice_offsets = nullptr; }, rocsparse_status_invalid_pointer},
                {"sell_col_ind", 7, [](args& a) { a.sell_col_ind = nullptr; }, rocsparse_status_invalid_pointer},
                {"sell_val", 8, [](args& a) { a.sell_val = nullptr; }, rocsparse_status_invalid_pointer},
                {"sell_slice_offsets_type", 9, [](args& a) { a.sell_slice_offsets_type = nullptr; }, rocsparse_status_invalid_pointer},
                {"sell_col_ind_type", 10, [](args& a) { a.sell_col_ind_type = nullptr; }, rocsparse_status_invalid_pointer},
                {"idx_base", 11, [](args& a) { a.idx_base = nullptr; }, rocsparse_status_invalid_pointer},
                {"data_type", 12, [](args& a) { a.data_type = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }

        // Every argument of rocsparse_const_bsr_get, in API order.
        static std::vector<bad_arg_case<get_bsr_args>> get_bsr_cases()
        {
            using args = get_bsr_args;
            return {
                // clang-format off
                {"descr", 0, [](args& a) { a.descr = nullptr; }, rocsparse_status_invalid_pointer},
                {"brows", 1, [](args& a) { a.brows = nullptr; }, rocsparse_status_invalid_pointer},
                {"bcols", 2, [](args& a) { a.bcols = nullptr; }, rocsparse_status_invalid_pointer},
                {"bnnz", 3, [](args& a) { a.bnnz = nullptr; }, rocsparse_status_invalid_pointer},
                {"block_dir", 4, [](args& a) { a.block_dir = nullptr; }, rocsparse_status_invalid_pointer},
                {"block_dim", 5, [](args& a) { a.block_dim = nullptr; }, rocsparse_status_invalid_pointer},
                {"bsr_row_ptr", 6, [](args& a) { a.bsr_row_ptr = nullptr; }, rocsparse_status_invalid_pointer},
                {"bsr_col_ind", 7, [](args& a) { a.bsr_col_ind = nullptr; }, rocsparse_status_invalid_pointer},
                {"bsr_val", 8, [](args& a) { a.bsr_val = nullptr; }, rocsparse_status_invalid_pointer},
                {"row_ptr_type", 9, [](args& a) { a.row_ptr_type = nullptr; }, rocsparse_status_invalid_pointer},
                {"col_ind_type", 10, [](args& a) { a.col_ind_type = nullptr; }, rocsparse_status_invalid_pointer},
                {"idx_base", 11, [](args& a) { a.idx_base = nullptr; }, rocsparse_status_invalid_pointer},
                {"data_type", 12, [](args& a) { a.data_type = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }

        // Every argument of rocsparse_const_bell_get, in API order.
        static std::vector<bad_arg_case<get_bell_args>> get_bell_cases()
        {
            using args = get_bell_args;
            return {
                // clang-format off
                {"descr", 0, [](args& a) { a.descr = nullptr; }, rocsparse_status_invalid_pointer},
                {"rows", 1, [](args& a) { a.rows = nullptr; }, rocsparse_status_invalid_pointer},
                {"cols", 2, [](args& a) { a.cols = nullptr; }, rocsparse_status_invalid_pointer},
                {"ell_block_dir", 3, [](args& a) { a.ell_block_dir = nullptr; }, rocsparse_status_invalid_pointer},
                {"ell_block_dim", 4, [](args& a) { a.ell_block_dim = nullptr; }, rocsparse_status_invalid_pointer},
                {"ell_cols", 5, [](args& a) { a.ell_cols = nullptr; }, rocsparse_status_invalid_pointer},
                {"ell_col_ind", 6, [](args& a) { a.ell_col_ind = nullptr; }, rocsparse_status_invalid_pointer},
                {"ell_val", 7, [](args& a) { a.ell_val = nullptr; }, rocsparse_status_invalid_pointer},
                {"idx_type", 8, [](args& a) { a.idx_type = nullptr; }, rocsparse_status_invalid_pointer},
                {"idx_base", 9, [](args& a) { a.idx_base = nullptr; }, rocsparse_status_invalid_pointer},
                {"data_type", 10, [](args& a) { a.data_type = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }

        // Every argument of rocsparse_spmat_get_size, in API order.
        static std::vector<bad_arg_case<spmat_get_size_coo_args>> spmat_get_size_coo_cases()
        {
            using args = spmat_get_size_coo_args;
            return {
                // clang-format off
                {"descr", 0, [](args& a) { a.descr = nullptr; }, rocsparse_status_invalid_pointer},
                {"rows", 1, [](args& a) { a.rows = nullptr; }, rocsparse_status_invalid_pointer},
                {"cols", 2, [](args& a) { a.cols = nullptr; }, rocsparse_status_invalid_pointer},
                {"nnz", 3, [](args& a) { a.nnz = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }

        // Every argument of rocsparse_spmat_get_format, in API order.
        static std::vector<bad_arg_case<spmat_get_format_coo_args>> spmat_get_format_coo_cases()
        {
            using args = spmat_get_format_coo_args;
            return {
                // clang-format off
                {"descr", 0, [](args& a) { a.descr = nullptr; }, rocsparse_status_invalid_pointer},
                {"format", 1, [](args& a) { a.format = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }

        // Every argument of rocsparse_spmat_get_index_base, in API order.
        static std::vector<bad_arg_case<spmat_get_index_base_coo_args>>
            spmat_get_index_base_coo_cases()
        {
            using args = spmat_get_index_base_coo_args;
            return {
                // clang-format off
                {"descr", 0, [](args& a) { a.descr = nullptr; }, rocsparse_status_invalid_pointer},
                {"idx_base", 1, [](args& a) { a.idx_base = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }

        // Every argument of rocsparse_const_spmat_get_values, in API order.
        static std::vector<bad_arg_case<spmat_get_values_coo_args>> spmat_get_values_coo_cases()
        {
            using args = spmat_get_values_coo_args;
            return {
                // clang-format off
                {"descr", 0, [](args& a) { a.descr = nullptr; }, rocsparse_status_invalid_pointer},
                {"values", 1, [](args& a) { a.values = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }

        // Every argument of rocsparse_spmat_get_strided_batch, in API order.
        static std::vector<bad_arg_case<spmat_get_strided_batch_coo_args>>
            spmat_get_strided_batch_coo_cases()
        {
            using args = spmat_get_strided_batch_coo_args;
            return {
                // clang-format off
                {"descr", 0, [](args& a) { a.descr = nullptr; }, rocsparse_status_invalid_pointer},
                {"batch_count", 1, [](args& a) { a.batch_count = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }

        // Every argument of rocsparse_spmat_get_size, in API order.
        static std::vector<bad_arg_case<spmat_get_size_csr_args>> spmat_get_size_csr_cases()
        {
            using args = spmat_get_size_csr_args;
            return {
                // clang-format off
                {"descr", 0, [](args& a) { a.descr = nullptr; }, rocsparse_status_invalid_pointer},
                {"rows", 1, [](args& a) { a.rows = nullptr; }, rocsparse_status_invalid_pointer},
                {"cols", 2, [](args& a) { a.cols = nullptr; }, rocsparse_status_invalid_pointer},
                {"nnz", 3, [](args& a) { a.nnz = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }

        // Every argument of rocsparse_spmat_get_format, in API order.
        static std::vector<bad_arg_case<spmat_get_format_csr_args>> spmat_get_format_csr_cases()
        {
            using args = spmat_get_format_csr_args;
            return {
                // clang-format off
                {"descr", 0, [](args& a) { a.descr = nullptr; }, rocsparse_status_invalid_pointer},
                {"format", 1, [](args& a) { a.format = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }

        // Every argument of rocsparse_spmat_get_index_base, in API order.
        static std::vector<bad_arg_case<spmat_get_index_base_csr_args>>
            spmat_get_index_base_csr_cases()
        {
            using args = spmat_get_index_base_csr_args;
            return {
                // clang-format off
                {"descr", 0, [](args& a) { a.descr = nullptr; }, rocsparse_status_invalid_pointer},
                {"idx_base", 1, [](args& a) { a.idx_base = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }

        // Every argument of rocsparse_const_spmat_get_values, in API order.
        static std::vector<bad_arg_case<spmat_get_values_csr_args>> spmat_get_values_csr_cases()
        {
            using args = spmat_get_values_csr_args;
            return {
                // clang-format off
                {"descr", 0, [](args& a) { a.descr = nullptr; }, rocsparse_status_invalid_pointer},
                {"values", 1, [](args& a) { a.values = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }

        // Every argument of rocsparse_spmat_get_strided_batch, in API order.
        static std::vector<bad_arg_case<spmat_get_strided_batch_csr_args>>
            spmat_get_strided_batch_csr_cases()
        {
            using args = spmat_get_strided_batch_csr_args;
            return {
                // clang-format off
                {"descr", 0, [](args& a) { a.descr = nullptr; }, rocsparse_status_invalid_pointer},
                {"batch_count", 1, [](args& a) { a.batch_count = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }

        // Every argument of rocsparse_spmat_get_size, in API order.
        static std::vector<bad_arg_case<spmat_get_size_csc_args>> spmat_get_size_csc_cases()
        {
            using args = spmat_get_size_csc_args;
            return {
                // clang-format off
                {"descr", 0, [](args& a) { a.descr = nullptr; }, rocsparse_status_invalid_pointer},
                {"rows", 1, [](args& a) { a.rows = nullptr; }, rocsparse_status_invalid_pointer},
                {"cols", 2, [](args& a) { a.cols = nullptr; }, rocsparse_status_invalid_pointer},
                {"nnz", 3, [](args& a) { a.nnz = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }

        // Every argument of rocsparse_spmat_get_format, in API order.
        static std::vector<bad_arg_case<spmat_get_format_csc_args>> spmat_get_format_csc_cases()
        {
            using args = spmat_get_format_csc_args;
            return {
                // clang-format off
                {"descr", 0, [](args& a) { a.descr = nullptr; }, rocsparse_status_invalid_pointer},
                {"format", 1, [](args& a) { a.format = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }

        // Every argument of rocsparse_spmat_get_index_base, in API order.
        static std::vector<bad_arg_case<spmat_get_index_base_csc_args>>
            spmat_get_index_base_csc_cases()
        {
            using args = spmat_get_index_base_csc_args;
            return {
                // clang-format off
                {"descr", 0, [](args& a) { a.descr = nullptr; }, rocsparse_status_invalid_pointer},
                {"idx_base", 1, [](args& a) { a.idx_base = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }

        // Every argument of rocsparse_const_spmat_get_values, in API order.
        static std::vector<bad_arg_case<spmat_get_values_csc_args>> spmat_get_values_csc_cases()
        {
            using args = spmat_get_values_csc_args;
            return {
                // clang-format off
                {"descr", 0, [](args& a) { a.descr = nullptr; }, rocsparse_status_invalid_pointer},
                {"values", 1, [](args& a) { a.values = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }

        // Every argument of rocsparse_spmat_get_strided_batch, in API order.
        static std::vector<bad_arg_case<spmat_get_strided_batch_csc_args>>
            spmat_get_strided_batch_csc_cases()
        {
            using args = spmat_get_strided_batch_csc_args;
            return {
                // clang-format off
                {"descr", 0, [](args& a) { a.descr = nullptr; }, rocsparse_status_invalid_pointer},
                {"batch_count", 1, [](args& a) { a.batch_count = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }

        // Every argument of rocsparse_spmat_get_size, in API order.
        static std::vector<bad_arg_case<spmat_get_size_sell_args>> spmat_get_size_sell_cases()
        {
            using args = spmat_get_size_sell_args;
            return {
                // clang-format off
                {"descr", 0, [](args& a) { a.descr = nullptr; }, rocsparse_status_invalid_pointer},
                {"rows", 1, [](args& a) { a.rows = nullptr; }, rocsparse_status_invalid_pointer},
                {"cols", 2, [](args& a) { a.cols = nullptr; }, rocsparse_status_invalid_pointer},
                {"nnz", 3, [](args& a) { a.nnz = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }

        // Every argument of rocsparse_spmat_get_format, in API order.
        static std::vector<bad_arg_case<spmat_get_format_sell_args>> spmat_get_format_sell_cases()
        {
            using args = spmat_get_format_sell_args;
            return {
                // clang-format off
                {"descr", 0, [](args& a) { a.descr = nullptr; }, rocsparse_status_invalid_pointer},
                {"format", 1, [](args& a) { a.format = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }

        // Every argument of rocsparse_spmat_get_index_base, in API order.
        static std::vector<bad_arg_case<spmat_get_index_base_sell_args>>
            spmat_get_index_base_sell_cases()
        {
            using args = spmat_get_index_base_sell_args;
            return {
                // clang-format off
                {"descr", 0, [](args& a) { a.descr = nullptr; }, rocsparse_status_invalid_pointer},
                {"idx_base", 1, [](args& a) { a.idx_base = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }

        // Every argument of rocsparse_const_spmat_get_values, in API order.
        static std::vector<bad_arg_case<spmat_get_values_sell_args>> spmat_get_values_sell_cases()
        {
            using args = spmat_get_values_sell_args;
            return {
                // clang-format off
                {"descr", 0, [](args& a) { a.descr = nullptr; }, rocsparse_status_invalid_pointer},
                {"values", 1, [](args& a) { a.values = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }

        // Every argument of rocsparse_spmat_get_strided_batch, in API order.
        static std::vector<bad_arg_case<spmat_get_strided_batch_sell_args>>
            spmat_get_strided_batch_sell_cases()
        {
            using args = spmat_get_strided_batch_sell_args;
            return {
                // clang-format off
                {"descr", 0, [](args& a) { a.descr = nullptr; }, rocsparse_status_invalid_pointer},
                {"batch_count", 1, [](args& a) { a.batch_count = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }

        // Every argument of rocsparse_spmat_get_size, in API order.
        static std::vector<bad_arg_case<spmat_get_size_bsr_args>> spmat_get_size_bsr_cases()
        {
            using args = spmat_get_size_bsr_args;
            return {
                // clang-format off
                {"descr", 0, [](args& a) { a.descr = nullptr; }, rocsparse_status_invalid_pointer},
                {"rows", 1, [](args& a) { a.rows = nullptr; }, rocsparse_status_invalid_pointer},
                {"cols", 2, [](args& a) { a.cols = nullptr; }, rocsparse_status_invalid_pointer},
                {"nnz", 3, [](args& a) { a.nnz = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }

        // Every argument of rocsparse_spmat_get_format, in API order.
        static std::vector<bad_arg_case<spmat_get_format_bsr_args>> spmat_get_format_bsr_cases()
        {
            using args = spmat_get_format_bsr_args;
            return {
                // clang-format off
                {"descr", 0, [](args& a) { a.descr = nullptr; }, rocsparse_status_invalid_pointer},
                {"format", 1, [](args& a) { a.format = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }

        // Every argument of rocsparse_spmat_get_index_base, in API order.
        static std::vector<bad_arg_case<spmat_get_index_base_bsr_args>>
            spmat_get_index_base_bsr_cases()
        {
            using args = spmat_get_index_base_bsr_args;
            return {
                // clang-format off
                {"descr", 0, [](args& a) { a.descr = nullptr; }, rocsparse_status_invalid_pointer},
                {"idx_base", 1, [](args& a) { a.idx_base = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }

        // Every argument of rocsparse_const_spmat_get_values, in API order.
        static std::vector<bad_arg_case<spmat_get_values_bsr_args>> spmat_get_values_bsr_cases()
        {
            using args = spmat_get_values_bsr_args;
            return {
                // clang-format off
                {"descr", 0, [](args& a) { a.descr = nullptr; }, rocsparse_status_invalid_pointer},
                {"values", 1, [](args& a) { a.values = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }

        // Every argument of rocsparse_spmat_get_strided_batch, in API order.
        static std::vector<bad_arg_case<spmat_get_strided_batch_bsr_args>>
            spmat_get_strided_batch_bsr_cases()
        {
            using args = spmat_get_strided_batch_bsr_args;
            return {
                // clang-format off
                {"descr", 0, [](args& a) { a.descr = nullptr; }, rocsparse_status_invalid_pointer},
                {"batch_count", 1, [](args& a) { a.batch_count = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }

        // Every argument of rocsparse_spmat_get_size, in API order.
        static std::vector<bad_arg_case<spmat_get_size_bell_args>> spmat_get_size_bell_cases()
        {
            using args = spmat_get_size_bell_args;
            return {
                // clang-format off
                {"descr", 0, [](args& a) { a.descr = nullptr; }, rocsparse_status_invalid_pointer},
                {"rows", 1, [](args& a) { a.rows = nullptr; }, rocsparse_status_invalid_pointer},
                {"cols", 2, [](args& a) { a.cols = nullptr; }, rocsparse_status_invalid_pointer},
                {"nnz", 3, [](args& a) { a.nnz = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }

        // Every argument of rocsparse_spmat_get_format, in API order.
        static std::vector<bad_arg_case<spmat_get_format_bell_args>> spmat_get_format_bell_cases()
        {
            using args = spmat_get_format_bell_args;
            return {
                // clang-format off
                {"descr", 0, [](args& a) { a.descr = nullptr; }, rocsparse_status_invalid_pointer},
                {"format", 1, [](args& a) { a.format = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }

        // Every argument of rocsparse_spmat_get_index_base, in API order.
        static std::vector<bad_arg_case<spmat_get_index_base_bell_args>>
            spmat_get_index_base_bell_cases()
        {
            using args = spmat_get_index_base_bell_args;
            return {
                // clang-format off
                {"descr", 0, [](args& a) { a.descr = nullptr; }, rocsparse_status_invalid_pointer},
                {"idx_base", 1, [](args& a) { a.idx_base = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }

        // Every argument of rocsparse_const_spmat_get_values, in API order.
        static std::vector<bad_arg_case<spmat_get_values_bell_args>> spmat_get_values_bell_cases()
        {
            using args = spmat_get_values_bell_args;
            return {
                // clang-format off
                {"descr", 0, [](args& a) { a.descr = nullptr; }, rocsparse_status_invalid_pointer},
                {"values", 1, [](args& a) { a.values = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }

        // Every argument of rocsparse_spmat_get_strided_batch, in API order.
        static std::vector<bad_arg_case<spmat_get_strided_batch_bell_args>>
            spmat_get_strided_batch_bell_cases()
        {
            using args = spmat_get_strided_batch_bell_args;
            return {
                // clang-format off
                {"descr", 0, [](args& a) { a.descr = nullptr; }, rocsparse_status_invalid_pointer},
                {"batch_count", 1, [](args& a) { a.batch_count = nullptr; }, rocsparse_status_invalid_pointer},
                // clang-format on
            };
        }
    };

    TYPED_TEST_SUITE_P(ConstSpmatDescrBadArg);

    // ----- invalid arguments --------------------------------------------------
    TYPED_TEST_P(ConstSpmatDescrBadArg, create_coo_invalid_argument)
    {
        for(const auto& c : TestFixture::create_coo_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            create_coo_args args = this->valid_create_coo;
            c.corrupt(args);
            // Created before the call so the library records which argument it rejects.
            bad_arg_ut::bad_arg_recorder recorder;
            const rocsparse_status       status = args.call();
            ASSERT_EQ(status, c.expected) << "returned " << rocsparse_get_status_name(status)
                                          << ", expected " << rocsparse_get_status_name(c.expected);
            ASSERT_EQ(recorder.name(), c.name) << "the library blamed a different argument";
            ASSERT_EQ(recorder.index(), c.index) << "the library reported a different position";
        }
    }

    TYPED_TEST_P(ConstSpmatDescrBadArg, create_csr_invalid_argument)
    {
        for(const auto& c : TestFixture::create_csr_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            create_csr_args args = this->valid_create_csr;
            c.corrupt(args);
            // Created before the call so the library records which argument it rejects.
            bad_arg_ut::bad_arg_recorder recorder;
            const rocsparse_status       status = args.call();
            ASSERT_EQ(status, c.expected) << "returned " << rocsparse_get_status_name(status)
                                          << ", expected " << rocsparse_get_status_name(c.expected);
            ASSERT_EQ(recorder.name(), c.name) << "the library blamed a different argument";
            ASSERT_EQ(recorder.index(), c.index) << "the library reported a different position";
        }
    }

    TYPED_TEST_P(ConstSpmatDescrBadArg, create_csc_invalid_argument)
    {
        for(const auto& c : TestFixture::create_csc_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            create_csc_args args = this->valid_create_csc;
            c.corrupt(args);
            // Created before the call so the library records which argument it rejects.
            bad_arg_ut::bad_arg_recorder recorder;
            const rocsparse_status       status = args.call();
            ASSERT_EQ(status, c.expected) << "returned " << rocsparse_get_status_name(status)
                                          << ", expected " << rocsparse_get_status_name(c.expected);
            ASSERT_EQ(recorder.name(), c.name) << "the library blamed a different argument";
            ASSERT_EQ(recorder.index(), c.index) << "the library reported a different position";
        }
    }

    TYPED_TEST_P(ConstSpmatDescrBadArg, create_sell_invalid_argument)
    {
        for(const auto& c : TestFixture::create_sell_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            create_sell_args args = this->valid_create_sell;
            c.corrupt(args);
            // Created before the call so the library records which argument it rejects.
            bad_arg_ut::bad_arg_recorder recorder;
            const rocsparse_status       status = args.call();
            ASSERT_EQ(status, c.expected) << "returned " << rocsparse_get_status_name(status)
                                          << ", expected " << rocsparse_get_status_name(c.expected);
            ASSERT_EQ(recorder.name(), c.name) << "the library blamed a different argument";
            ASSERT_EQ(recorder.index(), c.index) << "the library reported a different position";
        }
    }

    TYPED_TEST_P(ConstSpmatDescrBadArg, create_bsr_invalid_argument)
    {
        for(const auto& c : TestFixture::create_bsr_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            create_bsr_args args = this->valid_create_bsr;
            c.corrupt(args);
            // Created before the call so the library records which argument it rejects.
            bad_arg_ut::bad_arg_recorder recorder;
            const rocsparse_status       status = args.call();
            ASSERT_EQ(status, c.expected) << "returned " << rocsparse_get_status_name(status)
                                          << ", expected " << rocsparse_get_status_name(c.expected);
            ASSERT_EQ(recorder.name(), c.name) << "the library blamed a different argument";
            ASSERT_EQ(recorder.index(), c.index) << "the library reported a different position";
        }
    }

    TYPED_TEST_P(ConstSpmatDescrBadArg, create_bell_invalid_argument)
    {
        for(const auto& c : TestFixture::create_bell_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            create_bell_args args = this->valid_create_bell;
            c.corrupt(args);
            // Created before the call so the library records which argument it rejects.
            bad_arg_ut::bad_arg_recorder recorder;
            const rocsparse_status       status = args.call();
            ASSERT_EQ(status, c.expected) << "returned " << rocsparse_get_status_name(status)
                                          << ", expected " << rocsparse_get_status_name(c.expected);
            ASSERT_EQ(recorder.name(), c.name) << "the library blamed a different argument";
            ASSERT_EQ(recorder.index(), c.index) << "the library reported a different position";
        }
    }

    TYPED_TEST_P(ConstSpmatDescrBadArg, get_coo_invalid_argument)
    {
        for(const auto& c : TestFixture::get_coo_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            get_coo_args args = this->valid_get_coo;
            c.corrupt(args);
            // Created before the call so the library records which argument it rejects.
            bad_arg_ut::bad_arg_recorder recorder;
            const rocsparse_status       status = args.call();
            ASSERT_EQ(status, c.expected) << "returned " << rocsparse_get_status_name(status)
                                          << ", expected " << rocsparse_get_status_name(c.expected);
            ASSERT_EQ(recorder.name(), c.name) << "the library blamed a different argument";
            ASSERT_EQ(recorder.index(), c.index) << "the library reported a different position";
        }
    }

    TYPED_TEST_P(ConstSpmatDescrBadArg, get_csr_invalid_argument)
    {
        for(const auto& c : TestFixture::get_csr_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            get_csr_args args = this->valid_get_csr;
            c.corrupt(args);
            // Created before the call so the library records which argument it rejects.
            bad_arg_ut::bad_arg_recorder recorder;
            const rocsparse_status       status = args.call();
            ASSERT_EQ(status, c.expected) << "returned " << rocsparse_get_status_name(status)
                                          << ", expected " << rocsparse_get_status_name(c.expected);
            ASSERT_EQ(recorder.name(), c.name) << "the library blamed a different argument";
            ASSERT_EQ(recorder.index(), c.index) << "the library reported a different position";
        }
    }

    TYPED_TEST_P(ConstSpmatDescrBadArg, get_csc_invalid_argument)
    {
        for(const auto& c : TestFixture::get_csc_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            get_csc_args args = this->valid_get_csc;
            c.corrupt(args);
            // Created before the call so the library records which argument it rejects.
            bad_arg_ut::bad_arg_recorder recorder;
            const rocsparse_status       status = args.call();
            ASSERT_EQ(status, c.expected) << "returned " << rocsparse_get_status_name(status)
                                          << ", expected " << rocsparse_get_status_name(c.expected);
            ASSERT_EQ(recorder.name(), c.name) << "the library blamed a different argument";
            ASSERT_EQ(recorder.index(), c.index) << "the library reported a different position";
        }
    }

    TYPED_TEST_P(ConstSpmatDescrBadArg, get_sell_invalid_argument)
    {
        for(const auto& c : TestFixture::get_sell_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            get_sell_args args = this->valid_get_sell;
            c.corrupt(args);
            // Created before the call so the library records which argument it rejects.
            bad_arg_ut::bad_arg_recorder recorder;
            const rocsparse_status       status = args.call();
            ASSERT_EQ(status, c.expected) << "returned " << rocsparse_get_status_name(status)
                                          << ", expected " << rocsparse_get_status_name(c.expected);
            ASSERT_EQ(recorder.name(), c.name) << "the library blamed a different argument";
            ASSERT_EQ(recorder.index(), c.index) << "the library reported a different position";
        }
    }

    TYPED_TEST_P(ConstSpmatDescrBadArg, get_bsr_invalid_argument)
    {
        for(const auto& c : TestFixture::get_bsr_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            get_bsr_args args = this->valid_get_bsr;
            c.corrupt(args);
            // Created before the call so the library records which argument it rejects.
            bad_arg_ut::bad_arg_recorder recorder;
            const rocsparse_status       status = args.call();
            ASSERT_EQ(status, c.expected) << "returned " << rocsparse_get_status_name(status)
                                          << ", expected " << rocsparse_get_status_name(c.expected);
            ASSERT_EQ(recorder.name(), c.name) << "the library blamed a different argument";
            ASSERT_EQ(recorder.index(), c.index) << "the library reported a different position";
        }
    }

    TYPED_TEST_P(ConstSpmatDescrBadArg, get_bell_invalid_argument)
    {
        for(const auto& c : TestFixture::get_bell_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            get_bell_args args = this->valid_get_bell;
            c.corrupt(args);
            // Created before the call so the library records which argument it rejects.
            bad_arg_ut::bad_arg_recorder recorder;
            const rocsparse_status       status = args.call();
            ASSERT_EQ(status, c.expected) << "returned " << rocsparse_get_status_name(status)
                                          << ", expected " << rocsparse_get_status_name(c.expected);
            ASSERT_EQ(recorder.name(), c.name) << "the library blamed a different argument";
            ASSERT_EQ(recorder.index(), c.index) << "the library reported a different position";
        }
    }

    TYPED_TEST_P(ConstSpmatDescrBadArg, spmat_get_size_coo_invalid_argument)
    {
        for(const auto& c : TestFixture::spmat_get_size_coo_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            spmat_get_size_coo_args args = this->valid_spmat_get_size_coo;
            c.corrupt(args);
            // Created before the call so the library records which argument it rejects.
            bad_arg_ut::bad_arg_recorder recorder;
            const rocsparse_status       status = args.call();
            ASSERT_EQ(status, c.expected) << "returned " << rocsparse_get_status_name(status)
                                          << ", expected " << rocsparse_get_status_name(c.expected);
            ASSERT_EQ(recorder.name(), c.name) << "the library blamed a different argument";
            ASSERT_EQ(recorder.index(), c.index) << "the library reported a different position";
        }
    }

    TYPED_TEST_P(ConstSpmatDescrBadArg, spmat_get_format_coo_invalid_argument)
    {
        for(const auto& c : TestFixture::spmat_get_format_coo_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            spmat_get_format_coo_args args = this->valid_spmat_get_format_coo;
            c.corrupt(args);
            // Created before the call so the library records which argument it rejects.
            bad_arg_ut::bad_arg_recorder recorder;
            const rocsparse_status       status = args.call();
            ASSERT_EQ(status, c.expected) << "returned " << rocsparse_get_status_name(status)
                                          << ", expected " << rocsparse_get_status_name(c.expected);
            ASSERT_EQ(recorder.name(), c.name) << "the library blamed a different argument";
            ASSERT_EQ(recorder.index(), c.index) << "the library reported a different position";
        }
    }

    TYPED_TEST_P(ConstSpmatDescrBadArg, spmat_get_index_base_coo_invalid_argument)
    {
        for(const auto& c : TestFixture::spmat_get_index_base_coo_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            spmat_get_index_base_coo_args args = this->valid_spmat_get_index_base_coo;
            c.corrupt(args);
            // Created before the call so the library records which argument it rejects.
            bad_arg_ut::bad_arg_recorder recorder;
            const rocsparse_status       status = args.call();
            ASSERT_EQ(status, c.expected) << "returned " << rocsparse_get_status_name(status)
                                          << ", expected " << rocsparse_get_status_name(c.expected);
            ASSERT_EQ(recorder.name(), c.name) << "the library blamed a different argument";
            ASSERT_EQ(recorder.index(), c.index) << "the library reported a different position";
        }
    }

    TYPED_TEST_P(ConstSpmatDescrBadArg, spmat_get_values_coo_invalid_argument)
    {
        for(const auto& c : TestFixture::spmat_get_values_coo_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            spmat_get_values_coo_args args = this->valid_spmat_get_values_coo;
            c.corrupt(args);
            // Created before the call so the library records which argument it rejects.
            bad_arg_ut::bad_arg_recorder recorder;
            const rocsparse_status       status = args.call();
            ASSERT_EQ(status, c.expected) << "returned " << rocsparse_get_status_name(status)
                                          << ", expected " << rocsparse_get_status_name(c.expected);
            ASSERT_EQ(recorder.name(), c.name) << "the library blamed a different argument";
            ASSERT_EQ(recorder.index(), c.index) << "the library reported a different position";
        }
    }

    TYPED_TEST_P(ConstSpmatDescrBadArg, spmat_get_strided_batch_coo_invalid_argument)
    {
        for(const auto& c : TestFixture::spmat_get_strided_batch_coo_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            spmat_get_strided_batch_coo_args args = this->valid_spmat_get_strided_batch_coo;
            c.corrupt(args);
            // Created before the call so the library records which argument it rejects.
            bad_arg_ut::bad_arg_recorder recorder;
            const rocsparse_status       status = args.call();
            ASSERT_EQ(status, c.expected) << "returned " << rocsparse_get_status_name(status)
                                          << ", expected " << rocsparse_get_status_name(c.expected);
            ASSERT_EQ(recorder.name(), c.name) << "the library blamed a different argument";
            ASSERT_EQ(recorder.index(), c.index) << "the library reported a different position";
        }
    }

    TYPED_TEST_P(ConstSpmatDescrBadArg, spmat_get_size_csr_invalid_argument)
    {
        for(const auto& c : TestFixture::spmat_get_size_csr_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            spmat_get_size_csr_args args = this->valid_spmat_get_size_csr;
            c.corrupt(args);
            // Created before the call so the library records which argument it rejects.
            bad_arg_ut::bad_arg_recorder recorder;
            const rocsparse_status       status = args.call();
            ASSERT_EQ(status, c.expected) << "returned " << rocsparse_get_status_name(status)
                                          << ", expected " << rocsparse_get_status_name(c.expected);
            ASSERT_EQ(recorder.name(), c.name) << "the library blamed a different argument";
            ASSERT_EQ(recorder.index(), c.index) << "the library reported a different position";
        }
    }

    TYPED_TEST_P(ConstSpmatDescrBadArg, spmat_get_format_csr_invalid_argument)
    {
        for(const auto& c : TestFixture::spmat_get_format_csr_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            spmat_get_format_csr_args args = this->valid_spmat_get_format_csr;
            c.corrupt(args);
            // Created before the call so the library records which argument it rejects.
            bad_arg_ut::bad_arg_recorder recorder;
            const rocsparse_status       status = args.call();
            ASSERT_EQ(status, c.expected) << "returned " << rocsparse_get_status_name(status)
                                          << ", expected " << rocsparse_get_status_name(c.expected);
            ASSERT_EQ(recorder.name(), c.name) << "the library blamed a different argument";
            ASSERT_EQ(recorder.index(), c.index) << "the library reported a different position";
        }
    }

    TYPED_TEST_P(ConstSpmatDescrBadArg, spmat_get_index_base_csr_invalid_argument)
    {
        for(const auto& c : TestFixture::spmat_get_index_base_csr_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            spmat_get_index_base_csr_args args = this->valid_spmat_get_index_base_csr;
            c.corrupt(args);
            // Created before the call so the library records which argument it rejects.
            bad_arg_ut::bad_arg_recorder recorder;
            const rocsparse_status       status = args.call();
            ASSERT_EQ(status, c.expected) << "returned " << rocsparse_get_status_name(status)
                                          << ", expected " << rocsparse_get_status_name(c.expected);
            ASSERT_EQ(recorder.name(), c.name) << "the library blamed a different argument";
            ASSERT_EQ(recorder.index(), c.index) << "the library reported a different position";
        }
    }

    TYPED_TEST_P(ConstSpmatDescrBadArg, spmat_get_values_csr_invalid_argument)
    {
        for(const auto& c : TestFixture::spmat_get_values_csr_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            spmat_get_values_csr_args args = this->valid_spmat_get_values_csr;
            c.corrupt(args);
            // Created before the call so the library records which argument it rejects.
            bad_arg_ut::bad_arg_recorder recorder;
            const rocsparse_status       status = args.call();
            ASSERT_EQ(status, c.expected) << "returned " << rocsparse_get_status_name(status)
                                          << ", expected " << rocsparse_get_status_name(c.expected);
            ASSERT_EQ(recorder.name(), c.name) << "the library blamed a different argument";
            ASSERT_EQ(recorder.index(), c.index) << "the library reported a different position";
        }
    }

    TYPED_TEST_P(ConstSpmatDescrBadArg, spmat_get_strided_batch_csr_invalid_argument)
    {
        for(const auto& c : TestFixture::spmat_get_strided_batch_csr_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            spmat_get_strided_batch_csr_args args = this->valid_spmat_get_strided_batch_csr;
            c.corrupt(args);
            // Created before the call so the library records which argument it rejects.
            bad_arg_ut::bad_arg_recorder recorder;
            const rocsparse_status       status = args.call();
            ASSERT_EQ(status, c.expected) << "returned " << rocsparse_get_status_name(status)
                                          << ", expected " << rocsparse_get_status_name(c.expected);
            ASSERT_EQ(recorder.name(), c.name) << "the library blamed a different argument";
            ASSERT_EQ(recorder.index(), c.index) << "the library reported a different position";
        }
    }

    TYPED_TEST_P(ConstSpmatDescrBadArg, spmat_get_size_csc_invalid_argument)
    {
        for(const auto& c : TestFixture::spmat_get_size_csc_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            spmat_get_size_csc_args args = this->valid_spmat_get_size_csc;
            c.corrupt(args);
            // Created before the call so the library records which argument it rejects.
            bad_arg_ut::bad_arg_recorder recorder;
            const rocsparse_status       status = args.call();
            ASSERT_EQ(status, c.expected) << "returned " << rocsparse_get_status_name(status)
                                          << ", expected " << rocsparse_get_status_name(c.expected);
            ASSERT_EQ(recorder.name(), c.name) << "the library blamed a different argument";
            ASSERT_EQ(recorder.index(), c.index) << "the library reported a different position";
        }
    }

    TYPED_TEST_P(ConstSpmatDescrBadArg, spmat_get_format_csc_invalid_argument)
    {
        for(const auto& c : TestFixture::spmat_get_format_csc_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            spmat_get_format_csc_args args = this->valid_spmat_get_format_csc;
            c.corrupt(args);
            // Created before the call so the library records which argument it rejects.
            bad_arg_ut::bad_arg_recorder recorder;
            const rocsparse_status       status = args.call();
            ASSERT_EQ(status, c.expected) << "returned " << rocsparse_get_status_name(status)
                                          << ", expected " << rocsparse_get_status_name(c.expected);
            ASSERT_EQ(recorder.name(), c.name) << "the library blamed a different argument";
            ASSERT_EQ(recorder.index(), c.index) << "the library reported a different position";
        }
    }

    TYPED_TEST_P(ConstSpmatDescrBadArg, spmat_get_index_base_csc_invalid_argument)
    {
        for(const auto& c : TestFixture::spmat_get_index_base_csc_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            spmat_get_index_base_csc_args args = this->valid_spmat_get_index_base_csc;
            c.corrupt(args);
            // Created before the call so the library records which argument it rejects.
            bad_arg_ut::bad_arg_recorder recorder;
            const rocsparse_status       status = args.call();
            ASSERT_EQ(status, c.expected) << "returned " << rocsparse_get_status_name(status)
                                          << ", expected " << rocsparse_get_status_name(c.expected);
            ASSERT_EQ(recorder.name(), c.name) << "the library blamed a different argument";
            ASSERT_EQ(recorder.index(), c.index) << "the library reported a different position";
        }
    }

    TYPED_TEST_P(ConstSpmatDescrBadArg, spmat_get_values_csc_invalid_argument)
    {
        for(const auto& c : TestFixture::spmat_get_values_csc_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            spmat_get_values_csc_args args = this->valid_spmat_get_values_csc;
            c.corrupt(args);
            // Created before the call so the library records which argument it rejects.
            bad_arg_ut::bad_arg_recorder recorder;
            const rocsparse_status       status = args.call();
            ASSERT_EQ(status, c.expected) << "returned " << rocsparse_get_status_name(status)
                                          << ", expected " << rocsparse_get_status_name(c.expected);
            ASSERT_EQ(recorder.name(), c.name) << "the library blamed a different argument";
            ASSERT_EQ(recorder.index(), c.index) << "the library reported a different position";
        }
    }

    TYPED_TEST_P(ConstSpmatDescrBadArg, spmat_get_strided_batch_csc_invalid_argument)
    {
        for(const auto& c : TestFixture::spmat_get_strided_batch_csc_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            spmat_get_strided_batch_csc_args args = this->valid_spmat_get_strided_batch_csc;
            c.corrupt(args);
            // Created before the call so the library records which argument it rejects.
            bad_arg_ut::bad_arg_recorder recorder;
            const rocsparse_status       status = args.call();
            ASSERT_EQ(status, c.expected) << "returned " << rocsparse_get_status_name(status)
                                          << ", expected " << rocsparse_get_status_name(c.expected);
            ASSERT_EQ(recorder.name(), c.name) << "the library blamed a different argument";
            ASSERT_EQ(recorder.index(), c.index) << "the library reported a different position";
        }
    }

    TYPED_TEST_P(ConstSpmatDescrBadArg, spmat_get_size_sell_invalid_argument)
    {
        for(const auto& c : TestFixture::spmat_get_size_sell_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            spmat_get_size_sell_args args = this->valid_spmat_get_size_sell;
            c.corrupt(args);
            // Created before the call so the library records which argument it rejects.
            bad_arg_ut::bad_arg_recorder recorder;
            const rocsparse_status       status = args.call();
            ASSERT_EQ(status, c.expected) << "returned " << rocsparse_get_status_name(status)
                                          << ", expected " << rocsparse_get_status_name(c.expected);
            ASSERT_EQ(recorder.name(), c.name) << "the library blamed a different argument";
            ASSERT_EQ(recorder.index(), c.index) << "the library reported a different position";
        }
    }

    TYPED_TEST_P(ConstSpmatDescrBadArg, spmat_get_format_sell_invalid_argument)
    {
        for(const auto& c : TestFixture::spmat_get_format_sell_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            spmat_get_format_sell_args args = this->valid_spmat_get_format_sell;
            c.corrupt(args);
            // Created before the call so the library records which argument it rejects.
            bad_arg_ut::bad_arg_recorder recorder;
            const rocsparse_status       status = args.call();
            ASSERT_EQ(status, c.expected) << "returned " << rocsparse_get_status_name(status)
                                          << ", expected " << rocsparse_get_status_name(c.expected);
            ASSERT_EQ(recorder.name(), c.name) << "the library blamed a different argument";
            ASSERT_EQ(recorder.index(), c.index) << "the library reported a different position";
        }
    }

    TYPED_TEST_P(ConstSpmatDescrBadArg, spmat_get_index_base_sell_invalid_argument)
    {
        for(const auto& c : TestFixture::spmat_get_index_base_sell_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            spmat_get_index_base_sell_args args = this->valid_spmat_get_index_base_sell;
            c.corrupt(args);
            // Created before the call so the library records which argument it rejects.
            bad_arg_ut::bad_arg_recorder recorder;
            const rocsparse_status       status = args.call();
            ASSERT_EQ(status, c.expected) << "returned " << rocsparse_get_status_name(status)
                                          << ", expected " << rocsparse_get_status_name(c.expected);
            ASSERT_EQ(recorder.name(), c.name) << "the library blamed a different argument";
            ASSERT_EQ(recorder.index(), c.index) << "the library reported a different position";
        }
    }

    TYPED_TEST_P(ConstSpmatDescrBadArg, spmat_get_values_sell_invalid_argument)
    {
        for(const auto& c : TestFixture::spmat_get_values_sell_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            spmat_get_values_sell_args args = this->valid_spmat_get_values_sell;
            c.corrupt(args);
            // Created before the call so the library records which argument it rejects.
            bad_arg_ut::bad_arg_recorder recorder;
            const rocsparse_status       status = args.call();
            ASSERT_EQ(status, c.expected) << "returned " << rocsparse_get_status_name(status)
                                          << ", expected " << rocsparse_get_status_name(c.expected);
            ASSERT_EQ(recorder.name(), c.name) << "the library blamed a different argument";
            ASSERT_EQ(recorder.index(), c.index) << "the library reported a different position";
        }
    }

    TYPED_TEST_P(ConstSpmatDescrBadArg, spmat_get_strided_batch_sell_invalid_argument)
    {
        for(const auto& c : TestFixture::spmat_get_strided_batch_sell_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            spmat_get_strided_batch_sell_args args = this->valid_spmat_get_strided_batch_sell;
            c.corrupt(args);
            // Created before the call so the library records which argument it rejects.
            bad_arg_ut::bad_arg_recorder recorder;
            const rocsparse_status       status = args.call();
            ASSERT_EQ(status, c.expected) << "returned " << rocsparse_get_status_name(status)
                                          << ", expected " << rocsparse_get_status_name(c.expected);
            ASSERT_EQ(recorder.name(), c.name) << "the library blamed a different argument";
            ASSERT_EQ(recorder.index(), c.index) << "the library reported a different position";
        }
    }

    TYPED_TEST_P(ConstSpmatDescrBadArg, spmat_get_size_bsr_invalid_argument)
    {
        for(const auto& c : TestFixture::spmat_get_size_bsr_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            spmat_get_size_bsr_args args = this->valid_spmat_get_size_bsr;
            c.corrupt(args);
            // Created before the call so the library records which argument it rejects.
            bad_arg_ut::bad_arg_recorder recorder;
            const rocsparse_status       status = args.call();
            ASSERT_EQ(status, c.expected) << "returned " << rocsparse_get_status_name(status)
                                          << ", expected " << rocsparse_get_status_name(c.expected);
            ASSERT_EQ(recorder.name(), c.name) << "the library blamed a different argument";
            ASSERT_EQ(recorder.index(), c.index) << "the library reported a different position";
        }
    }

    TYPED_TEST_P(ConstSpmatDescrBadArg, spmat_get_format_bsr_invalid_argument)
    {
        for(const auto& c : TestFixture::spmat_get_format_bsr_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            spmat_get_format_bsr_args args = this->valid_spmat_get_format_bsr;
            c.corrupt(args);
            // Created before the call so the library records which argument it rejects.
            bad_arg_ut::bad_arg_recorder recorder;
            const rocsparse_status       status = args.call();
            ASSERT_EQ(status, c.expected) << "returned " << rocsparse_get_status_name(status)
                                          << ", expected " << rocsparse_get_status_name(c.expected);
            ASSERT_EQ(recorder.name(), c.name) << "the library blamed a different argument";
            ASSERT_EQ(recorder.index(), c.index) << "the library reported a different position";
        }
    }

    TYPED_TEST_P(ConstSpmatDescrBadArg, spmat_get_index_base_bsr_invalid_argument)
    {
        for(const auto& c : TestFixture::spmat_get_index_base_bsr_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            spmat_get_index_base_bsr_args args = this->valid_spmat_get_index_base_bsr;
            c.corrupt(args);
            // Created before the call so the library records which argument it rejects.
            bad_arg_ut::bad_arg_recorder recorder;
            const rocsparse_status       status = args.call();
            ASSERT_EQ(status, c.expected) << "returned " << rocsparse_get_status_name(status)
                                          << ", expected " << rocsparse_get_status_name(c.expected);
            ASSERT_EQ(recorder.name(), c.name) << "the library blamed a different argument";
            ASSERT_EQ(recorder.index(), c.index) << "the library reported a different position";
        }
    }

    TYPED_TEST_P(ConstSpmatDescrBadArg, spmat_get_values_bsr_invalid_argument)
    {
        for(const auto& c : TestFixture::spmat_get_values_bsr_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            spmat_get_values_bsr_args args = this->valid_spmat_get_values_bsr;
            c.corrupt(args);
            // Created before the call so the library records which argument it rejects.
            bad_arg_ut::bad_arg_recorder recorder;
            const rocsparse_status       status = args.call();
            ASSERT_EQ(status, c.expected) << "returned " << rocsparse_get_status_name(status)
                                          << ", expected " << rocsparse_get_status_name(c.expected);
            ASSERT_EQ(recorder.name(), c.name) << "the library blamed a different argument";
            ASSERT_EQ(recorder.index(), c.index) << "the library reported a different position";
        }
    }

    TYPED_TEST_P(ConstSpmatDescrBadArg, spmat_get_strided_batch_bsr_invalid_argument)
    {
        for(const auto& c : TestFixture::spmat_get_strided_batch_bsr_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            spmat_get_strided_batch_bsr_args args = this->valid_spmat_get_strided_batch_bsr;
            c.corrupt(args);
            // Created before the call so the library records which argument it rejects.
            bad_arg_ut::bad_arg_recorder recorder;
            const rocsparse_status       status = args.call();
            ASSERT_EQ(status, c.expected) << "returned " << rocsparse_get_status_name(status)
                                          << ", expected " << rocsparse_get_status_name(c.expected);
            ASSERT_EQ(recorder.name(), c.name) << "the library blamed a different argument";
            ASSERT_EQ(recorder.index(), c.index) << "the library reported a different position";
        }
    }

    TYPED_TEST_P(ConstSpmatDescrBadArg, spmat_get_size_bell_invalid_argument)
    {
        for(const auto& c : TestFixture::spmat_get_size_bell_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            spmat_get_size_bell_args args = this->valid_spmat_get_size_bell;
            c.corrupt(args);
            // Created before the call so the library records which argument it rejects.
            bad_arg_ut::bad_arg_recorder recorder;
            const rocsparse_status       status = args.call();
            ASSERT_EQ(status, c.expected) << "returned " << rocsparse_get_status_name(status)
                                          << ", expected " << rocsparse_get_status_name(c.expected);
            ASSERT_EQ(recorder.name(), c.name) << "the library blamed a different argument";
            ASSERT_EQ(recorder.index(), c.index) << "the library reported a different position";
        }
    }

    TYPED_TEST_P(ConstSpmatDescrBadArg, spmat_get_format_bell_invalid_argument)
    {
        for(const auto& c : TestFixture::spmat_get_format_bell_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            spmat_get_format_bell_args args = this->valid_spmat_get_format_bell;
            c.corrupt(args);
            // Created before the call so the library records which argument it rejects.
            bad_arg_ut::bad_arg_recorder recorder;
            const rocsparse_status       status = args.call();
            ASSERT_EQ(status, c.expected) << "returned " << rocsparse_get_status_name(status)
                                          << ", expected " << rocsparse_get_status_name(c.expected);
            ASSERT_EQ(recorder.name(), c.name) << "the library blamed a different argument";
            ASSERT_EQ(recorder.index(), c.index) << "the library reported a different position";
        }
    }

    TYPED_TEST_P(ConstSpmatDescrBadArg, spmat_get_index_base_bell_invalid_argument)
    {
        for(const auto& c : TestFixture::spmat_get_index_base_bell_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            spmat_get_index_base_bell_args args = this->valid_spmat_get_index_base_bell;
            c.corrupt(args);
            // Created before the call so the library records which argument it rejects.
            bad_arg_ut::bad_arg_recorder recorder;
            const rocsparse_status       status = args.call();
            ASSERT_EQ(status, c.expected) << "returned " << rocsparse_get_status_name(status)
                                          << ", expected " << rocsparse_get_status_name(c.expected);
            ASSERT_EQ(recorder.name(), c.name) << "the library blamed a different argument";
            ASSERT_EQ(recorder.index(), c.index) << "the library reported a different position";
        }
    }

    TYPED_TEST_P(ConstSpmatDescrBadArg, spmat_get_values_bell_invalid_argument)
    {
        for(const auto& c : TestFixture::spmat_get_values_bell_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            spmat_get_values_bell_args args = this->valid_spmat_get_values_bell;
            c.corrupt(args);
            // Created before the call so the library records which argument it rejects.
            bad_arg_ut::bad_arg_recorder recorder;
            const rocsparse_status       status = args.call();
            ASSERT_EQ(status, c.expected) << "returned " << rocsparse_get_status_name(status)
                                          << ", expected " << rocsparse_get_status_name(c.expected);
            ASSERT_EQ(recorder.name(), c.name) << "the library blamed a different argument";
            ASSERT_EQ(recorder.index(), c.index) << "the library reported a different position";
        }
    }

    TYPED_TEST_P(ConstSpmatDescrBadArg, spmat_get_strided_batch_bell_invalid_argument)
    {
        for(const auto& c : TestFixture::spmat_get_strided_batch_bell_cases())
        {
            SCOPED_TRACE(::testing::Message() << "invalid argument: " << c.name);
            spmat_get_strided_batch_bell_args args = this->valid_spmat_get_strided_batch_bell;
            c.corrupt(args);
            // Created before the call so the library records which argument it rejects.
            bad_arg_ut::bad_arg_recorder recorder;
            const rocsparse_status       status = args.call();
            ASSERT_EQ(status, c.expected) << "returned " << rocsparse_get_status_name(status)
                                          << ", expected " << rocsparse_get_status_name(c.expected);
            ASSERT_EQ(recorder.name(), c.name) << "the library blamed a different argument";
            ASSERT_EQ(recorder.index(), c.index) << "the library reported a different position";
        }
    }

    // Sizes the library rejects and the empty descriptors it accepts.
    TYPED_TEST_P(ConstSpmatDescrBadArg, sizes_and_valid_descriptors)
    {
        using I         = typename TestFixture::I;
        using J         = typename TestFixture::J;
        using T         = typename TestFixture::T;
        const int64_t n = TestFixture::safe_size;
        void* const   p = bad_arg_ut::fake_pointer();
        (void)n;
        (void)p;
        auto& created = this->created;
        // A descriptor must be given.
        ASSERT_EQ(rocsparse_destroy_spmat_descr(nullptr), rocsparse_status_invalid_pointer);
        ASSERT_NO_FATAL_FAILURE(
            this->check_create("coo: nnz > rows * cols",
                               rocsparse_create_const_coo_descr(&created,
                                                                n,
                                                                n,
                                                                n * n + 1,
                                                                p,
                                                                p,
                                                                p,
                                                                bad_arg_ut::index_type_of<I>(),
                                                                rocsparse_index_base_zero,
                                                                rocsparse_ut::dt_of<T>()),
                               rocsparse_status_invalid_size));
        ASSERT_NO_FATAL_FAILURE(
            this->check_create("csr: nnz > rows * cols",
                               rocsparse_create_const_csr_descr(&created,
                                                                n,
                                                                n,
                                                                n * n + 1,
                                                                p,
                                                                p,
                                                                p,
                                                                bad_arg_ut::index_type_of<I>(),
                                                                bad_arg_ut::index_type_of<J>(),
                                                                rocsparse_index_base_zero,
                                                                rocsparse_ut::dt_of<T>()),
                               rocsparse_status_invalid_size));
        ASSERT_NO_FATAL_FAILURE(
            this->check_create("csc: nnz > rows * cols",
                               rocsparse_create_const_csc_descr(&created,
                                                                n,
                                                                n,
                                                                n * n + 1,
                                                                p,
                                                                p,
                                                                p,
                                                                bad_arg_ut::index_type_of<I>(),
                                                                bad_arg_ut::index_type_of<J>(),
                                                                rocsparse_index_base_zero,
                                                                rocsparse_ut::dt_of<T>()),
                               rocsparse_status_invalid_size));
        ASSERT_NO_FATAL_FAILURE(
            this->check_create("bell: block_dim = 0",
                               rocsparse_create_const_bell_descr(&created,
                                                                 n,
                                                                 n,
                                                                 rocsparse_direction_row,
                                                                 0,
                                                                 n,
                                                                 p,
                                                                 p,
                                                                 bad_arg_ut::index_type_of<I>(),
                                                                 rocsparse_index_base_zero,
                                                                 rocsparse_ut::dt_of<T>()),
                               rocsparse_status_invalid_size));
        ASSERT_NO_FATAL_FAILURE(
            this->check_create("bell: ell_cols > cols",
                               rocsparse_create_const_bell_descr(&created,
                                                                 n,
                                                                 n,
                                                                 rocsparse_direction_row,
                                                                 n,
                                                                 n + 1,
                                                                 p,
                                                                 p,
                                                                 bad_arg_ut::index_type_of<I>(),
                                                                 rocsparse_index_base_zero,
                                                                 rocsparse_ut::dt_of<T>()),
                               rocsparse_status_invalid_size));
        ASSERT_NO_FATAL_FAILURE(
            this->check_create("sell: slice_size = 0",
                               rocsparse_create_const_sell_descr(&created,
                                                                 n,
                                                                 n,
                                                                 n,
                                                                 0,
                                                                 n,
                                                                 p,
                                                                 p,
                                                                 p,
                                                                 bad_arg_ut::index_type_of<I>(),
                                                                 bad_arg_ut::index_type_of<J>(),
                                                                 rocsparse_index_base_zero,
                                                                 rocsparse_ut::dt_of<T>()),
                               rocsparse_status_invalid_size));
        ASSERT_NO_FATAL_FAILURE(
            this->check_create("sell: slice_size > rows",
                               rocsparse_create_const_sell_descr(&created,
                                                                 n,
                                                                 n,
                                                                 n,
                                                                 n + 1,
                                                                 n,
                                                                 p,
                                                                 p,
                                                                 p,
                                                                 bad_arg_ut::index_type_of<I>(),
                                                                 bad_arg_ut::index_type_of<J>(),
                                                                 rocsparse_index_base_zero,
                                                                 rocsparse_ut::dt_of<T>()),
                               rocsparse_status_invalid_size));
        ASSERT_NO_FATAL_FAILURE(
            this->check_create("sell: nnz > colval_size",
                               rocsparse_create_const_sell_descr(&created,
                                                                 n,
                                                                 n,
                                                                 n + 1,
                                                                 n,
                                                                 n,
                                                                 p,
                                                                 p,
                                                                 p,
                                                                 bad_arg_ut::index_type_of<I>(),
                                                                 bad_arg_ut::index_type_of<J>(),
                                                                 rocsparse_index_base_zero,
                                                                 rocsparse_ut::dt_of<T>()),
                               rocsparse_status_invalid_size));
        ASSERT_NO_FATAL_FAILURE(
            this->check_create("bsr: bnnz > brows * bcols",
                               rocsparse_create_const_bsr_descr(&created,
                                                                n,
                                                                n,
                                                                n * n + 1,
                                                                rocsparse_direction_row,
                                                                n,
                                                                p,
                                                                p,
                                                                p,
                                                                bad_arg_ut::index_type_of<I>(),
                                                                bad_arg_ut::index_type_of<J>(),
                                                                rocsparse_index_base_zero,
                                                                rocsparse_ut::dt_of<T>()),
                               rocsparse_status_invalid_size));
        ASSERT_NO_FATAL_FAILURE(
            this->check_create("bsr: block_dim = 0",
                               rocsparse_create_const_bsr_descr(&created,
                                                                n,
                                                                n,
                                                                n,
                                                                rocsparse_direction_row,
                                                                0,
                                                                p,
                                                                p,
                                                                p,
                                                                bad_arg_ut::index_type_of<I>(),
                                                                bad_arg_ut::index_type_of<J>(),
                                                                rocsparse_index_base_zero,
                                                                rocsparse_ut::dt_of<T>()),
                               rocsparse_status_invalid_size));
        ASSERT_NO_FATAL_FAILURE(
            this->check_create("coo: no rows",
                               rocsparse_create_const_coo_descr(&created,
                                                                0,
                                                                n,
                                                                0,
                                                                nullptr,
                                                                nullptr,
                                                                nullptr,
                                                                bad_arg_ut::index_type_of<I>(),
                                                                rocsparse_index_base_zero,
                                                                rocsparse_ut::dt_of<T>()),
                               rocsparse_status_success));
        ASSERT_NO_FATAL_FAILURE(
            this->check_create("coo: no columns",
                               rocsparse_create_const_coo_descr(&created,
                                                                n,
                                                                0,
                                                                0,
                                                                nullptr,
                                                                nullptr,
                                                                nullptr,
                                                                bad_arg_ut::index_type_of<I>(),
                                                                rocsparse_index_base_zero,
                                                                rocsparse_ut::dt_of<T>()),
                               rocsparse_status_success));
        ASSERT_NO_FATAL_FAILURE(
            this->check_create("coo: no entries",
                               rocsparse_create_const_coo_descr(&created,
                                                                n,
                                                                n,
                                                                0,
                                                                nullptr,
                                                                nullptr,
                                                                nullptr,
                                                                bad_arg_ut::index_type_of<I>(),
                                                                rocsparse_index_base_zero,
                                                                rocsparse_ut::dt_of<T>()),
                               rocsparse_status_success));
        ASSERT_NO_FATAL_FAILURE(
            this->check_create("csr: no rows",
                               rocsparse_create_const_csr_descr(&created,
                                                                0,
                                                                n,
                                                                0,
                                                                nullptr,
                                                                nullptr,
                                                                nullptr,
                                                                bad_arg_ut::index_type_of<I>(),
                                                                bad_arg_ut::index_type_of<J>(),
                                                                rocsparse_index_base_zero,
                                                                rocsparse_ut::dt_of<T>()),
                               rocsparse_status_success));
        ASSERT_NO_FATAL_FAILURE(
            this->check_create("csr: no columns",
                               rocsparse_create_const_csr_descr(&created,
                                                                n,
                                                                0,
                                                                0,
                                                                p,
                                                                nullptr,
                                                                nullptr,
                                                                bad_arg_ut::index_type_of<I>(),
                                                                bad_arg_ut::index_type_of<J>(),
                                                                rocsparse_index_base_zero,
                                                                rocsparse_ut::dt_of<T>()),
                               rocsparse_status_success));
        ASSERT_NO_FATAL_FAILURE(
            this->check_create("csr: no entries",
                               rocsparse_create_const_csr_descr(&created,
                                                                n,
                                                                n,
                                                                0,
                                                                p,
                                                                nullptr,
                                                                nullptr,
                                                                bad_arg_ut::index_type_of<I>(),
                                                                bad_arg_ut::index_type_of<J>(),
                                                                rocsparse_index_base_zero,
                                                                rocsparse_ut::dt_of<T>()),
                               rocsparse_status_success));
        ASSERT_NO_FATAL_FAILURE(
            this->check_create("csc: no columns",
                               rocsparse_create_const_csc_descr(&created,
                                                                n,
                                                                0,
                                                                0,
                                                                nullptr,
                                                                nullptr,
                                                                nullptr,
                                                                bad_arg_ut::index_type_of<I>(),
                                                                bad_arg_ut::index_type_of<J>(),
                                                                rocsparse_index_base_zero,
                                                                rocsparse_ut::dt_of<T>()),
                               rocsparse_status_success));
        ASSERT_NO_FATAL_FAILURE(
            this->check_create("csc: no rows",
                               rocsparse_create_const_csc_descr(&created,
                                                                0,
                                                                n,
                                                                0,
                                                                p,
                                                                nullptr,
                                                                nullptr,
                                                                bad_arg_ut::index_type_of<I>(),
                                                                bad_arg_ut::index_type_of<J>(),
                                                                rocsparse_index_base_zero,
                                                                rocsparse_ut::dt_of<T>()),
                               rocsparse_status_success));
        ASSERT_NO_FATAL_FAILURE(
            this->check_create("csc: no entries",
                               rocsparse_create_const_csc_descr(&created,
                                                                n,
                                                                n,
                                                                0,
                                                                p,
                                                                nullptr,
                                                                nullptr,
                                                                bad_arg_ut::index_type_of<I>(),
                                                                bad_arg_ut::index_type_of<J>(),
                                                                rocsparse_index_base_zero,
                                                                rocsparse_ut::dt_of<T>()),
                               rocsparse_status_success));
        ASSERT_NO_FATAL_FAILURE(
            this->check_create("bsr: no rows",
                               rocsparse_create_const_bsr_descr(&created,
                                                                0,
                                                                n,
                                                                0,
                                                                rocsparse_direction_row,
                                                                n,
                                                                nullptr,
                                                                nullptr,
                                                                nullptr,
                                                                bad_arg_ut::index_type_of<I>(),
                                                                bad_arg_ut::index_type_of<J>(),
                                                                rocsparse_index_base_zero,
                                                                rocsparse_ut::dt_of<T>()),
                               rocsparse_status_success));
        ASSERT_NO_FATAL_FAILURE(
            this->check_create("bsr: no columns",
                               rocsparse_create_const_bsr_descr(&created,
                                                                n,
                                                                0,
                                                                0,
                                                                rocsparse_direction_row,
                                                                n,
                                                                p,
                                                                nullptr,
                                                                nullptr,
                                                                bad_arg_ut::index_type_of<I>(),
                                                                bad_arg_ut::index_type_of<J>(),
                                                                rocsparse_index_base_zero,
                                                                rocsparse_ut::dt_of<T>()),
                               rocsparse_status_success));
        ASSERT_NO_FATAL_FAILURE(
            this->check_create("bsr: no entries",
                               rocsparse_create_const_bsr_descr(&created,
                                                                n,
                                                                n,
                                                                0,
                                                                rocsparse_direction_row,
                                                                n,
                                                                p,
                                                                nullptr,
                                                                nullptr,
                                                                bad_arg_ut::index_type_of<I>(),
                                                                bad_arg_ut::index_type_of<J>(),
                                                                rocsparse_index_base_zero,
                                                                rocsparse_ut::dt_of<T>()),
                               rocsparse_status_success));
        ASSERT_NO_FATAL_FAILURE(
            this->check_create("bell: no columns",
                               rocsparse_create_const_bell_descr(&created,
                                                                 n,
                                                                 0,
                                                                 rocsparse_direction_row,
                                                                 n,
                                                                 0,
                                                                 nullptr,
                                                                 nullptr,
                                                                 bad_arg_ut::index_type_of<I>(),
                                                                 rocsparse_index_base_zero,
                                                                 rocsparse_ut::dt_of<T>()),
                               rocsparse_status_success));
        ASSERT_NO_FATAL_FAILURE(
            this->check_create("bell: no blocks",
                               rocsparse_create_const_bell_descr(&created,
                                                                 n,
                                                                 n,
                                                                 rocsparse_direction_row,
                                                                 n,
                                                                 0,
                                                                 nullptr,
                                                                 nullptr,
                                                                 bad_arg_ut::index_type_of<I>(),
                                                                 rocsparse_index_base_zero,
                                                                 rocsparse_ut::dt_of<T>()),
                               rocsparse_status_success));
    }

    REGISTER_TYPED_TEST_SUITE_P(ConstSpmatDescrBadArg,
                                create_coo_invalid_argument,
                                create_csr_invalid_argument,
                                create_csc_invalid_argument,
                                create_sell_invalid_argument,
                                create_bsr_invalid_argument,
                                create_bell_invalid_argument,
                                get_coo_invalid_argument,
                                get_csr_invalid_argument,
                                get_csc_invalid_argument,
                                get_sell_invalid_argument,
                                get_bsr_invalid_argument,
                                get_bell_invalid_argument,
                                spmat_get_size_coo_invalid_argument,
                                spmat_get_format_coo_invalid_argument,
                                spmat_get_index_base_coo_invalid_argument,
                                spmat_get_values_coo_invalid_argument,
                                spmat_get_strided_batch_coo_invalid_argument,
                                spmat_get_size_csr_invalid_argument,
                                spmat_get_format_csr_invalid_argument,
                                spmat_get_index_base_csr_invalid_argument,
                                spmat_get_values_csr_invalid_argument,
                                spmat_get_strided_batch_csr_invalid_argument,
                                spmat_get_size_csc_invalid_argument,
                                spmat_get_format_csc_invalid_argument,
                                spmat_get_index_base_csc_invalid_argument,
                                spmat_get_values_csc_invalid_argument,
                                spmat_get_strided_batch_csc_invalid_argument,
                                spmat_get_size_sell_invalid_argument,
                                spmat_get_format_sell_invalid_argument,
                                spmat_get_index_base_sell_invalid_argument,
                                spmat_get_values_sell_invalid_argument,
                                spmat_get_strided_batch_sell_invalid_argument,
                                spmat_get_size_bsr_invalid_argument,
                                spmat_get_format_bsr_invalid_argument,
                                spmat_get_index_base_bsr_invalid_argument,
                                spmat_get_values_bsr_invalid_argument,
                                spmat_get_strided_batch_bsr_invalid_argument,
                                spmat_get_size_bell_invalid_argument,
                                spmat_get_format_bell_invalid_argument,
                                spmat_get_index_base_bell_invalid_argument,
                                spmat_get_values_bell_invalid_argument,
                                spmat_get_strided_batch_bell_invalid_argument,
                                sizes_and_valid_descriptors);

    // The pre_checkin prefix is kept from when these tests lived in rocsparse-test,
    // so existing --gtest_filter=*pre_checkin* patterns still select them.
    INSTANTIATE_TYPED_TEST_SUITE_P(pre_checkin,
                                   ConstSpmatDescrBadArg,
                                   bad_arg_ut::all_index_pair_value_types,
                                   bad_arg_ut::index_pair_value_name);
}
