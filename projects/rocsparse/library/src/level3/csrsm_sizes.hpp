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

#pragma once

#include "csrsm_device.h"
#include "rocsparse_checked_size.hpp"

#include <cstddef>
#include <cstdint>

namespace rocsparse
{
    //
    // Block size of the csrsm solve for nrhs right-hand sides (the grid formula's
    // block dimension).
    //
    inline int32_t csrsm_blockdim(int64_t nrhs)
    {
        int32_t blockdim = 512;
        while(nrhs <= blockdim && blockdim > 32)
        {
            blockdim >>= 1;
        }
        return blockdim << 1;
    }

    //
    // Rejects a solve whose grid cannot hold one block per row of an M-row matrix
    // with nrhs right-hand sides. Called by csrsm_compute and, before they copy into
    // C or Y, by the spsm and sptrsm compute stages. Defined in rocsparse_csrsm_solve.cpp.
    //
    rocsparse_status csrsm_check_grid(rocsparse_handle handle, int64_t M, int64_t nrhs);

    //
    // Overflow-checked grid and done_array sizes of the csrsm family. The generic
    // checked size helpers (mul_count, aligned_byte_count, add_byte_count, ...) are
    // in rocsparse_checked_size.hpp; the csrsm grid formula is shared with the solve.
    //

    // Number of thread blocks of the csrsm solve grid, ceil(nrhs / blockdim) * m.
    // The product is checked first, then the value is taken from
    // rocsparse::csrsm_num_blocks (csrsm_device.h) so the formula exists once.
    inline rocsparse_status
        csrsm_num_blocks_checked(int64_t m, int64_t nrhs, int64_t blockdim, int64_t& num_blocks)
    {
        if(m <= 0)
        {
            num_blocks = 0;
            return rocsparse_status_success;
        }
        // csrsm_num_blocks(1, nrhs, blockdim) is the number of RHS panels, narrays.
        // Taking it from the shared formula keeps the expression in one place.
        const int64_t narrays = rocsparse::csrsm_num_blocks(1, nrhs, blockdim);
        int64_t       product{};
        if(!rocsparse::check_mul_for_overflow(narrays, m, product))
        {
            return rocsparse_status_invalid_size;
        }
        num_blocks = product;
        return rocsparse_status_success;
    }

    // Number of int entries of the done_array, m * narrays * batch_count, where
    // narrays = ceil(nrhs / blockdim) is the number of RHS panels.
    inline rocsparse_status csrsm_done_array_count(
        int64_t m, int64_t nrhs, int64_t blockdim, int64_t batch_count, int64_t& count)
    {
        // Panel count from the shared grid formula, as in csrsm_num_blocks_checked.
        const int64_t narrays = rocsparse::csrsm_num_blocks(1, nrhs, blockdim);
        int64_t       per_batch{};
        int64_t       total{};
        if(!rocsparse::check_mul_for_overflow(m, narrays, per_batch)
           || !rocsparse::check_mul_for_overflow(per_batch, batch_count, total))
        {
            return rocsparse_status_invalid_size;
        }
        count = total;
        return rocsparse_status_success;
    }
}
