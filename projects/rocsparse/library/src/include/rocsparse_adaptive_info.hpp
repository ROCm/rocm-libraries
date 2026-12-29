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

#include <cstdint>
#include <hip/hip_runtime_api.h>

typedef struct _rocsparse_adaptive_info
{

    size_t    size{}; // num row blocks
    int64_t   first_row{};
    int64_t   last_row{};
    void*     row_blocks{};
    uint32_t* wg_flags{};
    void*     wg_ids{};

public:
    ~_rocsparse_adaptive_info();

    // Waits for the device before it frees the buffers, since no stream orders the free after
    // the kernels that read them. Does nothing when no buffer is allocated. Never throws.
    void clear();

    // Frees the buffers on stream, after the work already queued on it. A buffer whose free
    // fails stays set, and the first error is returned.
    hipError_t free_memory(hipStream_t stream);
} * rocsparse_adaptive_info;
