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

#pragma once

#include "rocsparse_singular_info_t.hpp"
#include "rocsparse_trm_data_t.hpp"

#include <memory>

struct _rocsparse_cscsv_info;

struct _rocsparse_csrsv_info : rocsparse::trm_data_t
{
protected:
    rocsparse::singular_info_t m_singularity_numeric_exact;
    // Column analysis of the CSC matrix that shares the arrays, for the non-reproducible solve
    // with transpose or conjugate transpose.
    std::shared_ptr<_rocsparse_cscsv_info> m_cscsv_info;

public:
    ~_rocsparse_csrsv_info() = default;
    void copy(const _rocsparse_csrsv_info* that, hipStream_t stream);

    rocsparse::singular_info_t* get_singularity_numeric_exact()
    {
        return &this->m_singularity_numeric_exact;
    }

    void create_singularity_numeric_exact(int64_t             batch_count,
                                          rocsparse_indextype indextype,
                                          hipStream_t         stream)
    {
        THROW_IF_ROCSPARSE_ERROR(this->m_singularity_numeric_exact.create_singular_pivot_async(
            batch_count, indextype, stream));
    }

    _rocsparse_cscsv_info* get_cscsv_info()
    {
        return this->m_cscsv_info.get();
    }

    // Creates the column analysis if it does not exist yet.
    _rocsparse_cscsv_info* create_cscsv_info();

    void set_cscsv_info(std::shared_ptr<_rocsparse_cscsv_info> value)
    {
        this->m_cscsv_info = std::move(value);
    }

    // Pivots of the analysis used by a solve with this operation, column or not.
    rocsparse::pivot_info_t*    get_symbolic_pivot(rocsparse_operation trans, bool reproducible);
    rocsparse::singular_info_t* get_exact_pivot(rocsparse_operation trans, bool reproducible);
};
typedef _rocsparse_csrsv_info* rocsparse_csrsv_info;
