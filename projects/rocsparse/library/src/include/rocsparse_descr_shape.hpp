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
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
 * THE SOFTWARE.
 *
 * ************************************************************************ */

#pragma once

#include "rocsparse_dnmat_descr.hpp"
#include "rocsparse_spmat_descr.hpp"

namespace rocsparse
{
    // Number of scalar rows and columns of a matrix descriptor. A BSR descriptor counts
    // blocks. Every other format, including blocked ELL, counts scalars.
    inline int64_t num_rows(rocsparse_const_spmat_descr mat)
    {
        return (mat->format == rocsparse_format_bsr) ? mat->rows * mat->block_dim : mat->rows;
    }

    inline int64_t num_cols(rocsparse_const_spmat_descr mat)
    {
        return (mat->format == rocsparse_format_bsr) ? mat->cols * mat->block_dim : mat->cols;
    }

    inline int64_t num_rows(rocsparse_const_dnmat_descr mat)
    {
        return mat->rows;
    }

    inline int64_t num_cols(rocsparse_const_dnmat_descr mat)
    {
        return mat->cols;
    }

    // Number of scalar rows and columns of op(mat).
    template <typename DESCR>
    inline int64_t op_num_rows(rocsparse_operation op, DESCR mat)
    {
        return (op == rocsparse_operation_none) ? rocsparse::num_rows(mat)
                                                : rocsparse::num_cols(mat);
    }

    template <typename DESCR>
    inline int64_t op_num_cols(rocsparse_operation op, DESCR mat)
    {
        return (op == rocsparse_operation_none) ? rocsparse::num_cols(mat)
                                                : rocsparse::num_rows(mat);
    }

    template <typename DESCR>
    inline bool is_square(DESCR mat)
    {
        return rocsparse::num_rows(mat) == rocsparse::num_cols(mat);
    }

    // True if both matrices have the same number of scalar rows and columns.
    template <typename DESCR_A, typename DESCR_B>
    inline bool is_same_shape(DESCR_A A, DESCR_B B)
    {
        return rocsparse::num_rows(A) == rocsparse::num_rows(B)
               && rocsparse::num_cols(A) == rocsparse::num_cols(B);
    }

    // True if target has the shape of a format conversion of source. The scalar sizes of a BSR
    // target are those of the source, rounded up to whole blocks. A blocked ELL target may have
    // either the sizes of the source or the rounded ones.
    template <typename DESCR>
    inline bool is_conversion_shape(DESCR source, rocsparse_const_spmat_descr target)
    {
        const bool is_bsr = (target->format == rocsparse_format_bsr);
        if(!is_bsr && target->format != rocsparse_format_bell)
        {
            return rocsparse::is_same_shape(source, target);
        }

        const int64_t block_dim = target->block_dim;
        const auto    fits      = [=](int64_t source_size, int64_t target_size) {
            const int64_t num_blocks = (source_size + block_dim - 1) / block_dim;
            return target_size == num_blocks * block_dim || (!is_bsr && target_size == source_size);
        };
        return fits(rocsparse::num_rows(source), rocsparse::num_rows(target))
               && fits(rocsparse::num_cols(source), rocsparse::num_cols(target));
    }
}
