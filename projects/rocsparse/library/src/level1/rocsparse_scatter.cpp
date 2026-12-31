/* ************************************************************************
 * Copyright (C) 2020-2026 Advanced Micro Devices, Inc. All rights Reserved.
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

#include "internal/generic/rocsparse_scatter.h"
#include "rocsparse_control.hpp"
#include "rocsparse_handle.hpp"
#include "rocsparse_sctr.hpp"
#include "rocsparse_utility.hpp"

extern "C" rocsparse_status rocsparse_scatter(rocsparse_handle            handle,
                                              rocsparse_const_spvec_descr x,
                                              rocsparse_dnvec_descr       y)
try
{
    ROCSPARSE_ROUTINE_TRACE;

    // Check for invalid handle
    ROCSPARSE_CHECKARG_HANDLE(0, handle);

    // Logging
    rocsparse::log_trace(handle, "rocsparse_scatter", (const void*&)x, (const void*&)y);

    // Check for invalid descriptors
    ROCSPARSE_CHECKARG_POINTER(1, x);
    ROCSPARSE_CHECKARG_POINTER(2, y);

    // Check if descriptors are initialized
    ROCSPARSE_CHECKARG(1, x, x->init == false, rocsparse_status_not_initialized);
    ROCSPARSE_CHECKARG(2, y, y->init == false, rocsparse_status_not_initialized);

    // Check for matching types while we do not support mixed precision computation
    ROCSPARSE_CHECKARG(2, y, (y->data_type != x->data_type), rocsparse_status_not_implemented);

    ROCSPARSE_CHECKARG(1, x, (x->batch_count != 1), rocsparse_status_not_implemented);
    ROCSPARSE_CHECKARG(2, y, (y->batch_count != 1), rocsparse_status_not_implemented);

    // The sparse and the dense vector have the same size.
    ROCSPARSE_CHECKARG(2, y, (y->size != x->size), rocsparse_status_invalid_size);

    rocsparse_status sctr(rocsparse_handle     handle,
                          int64_t              nnz,
                          rocsparse_datatype   x_datatype,
                          const void*          x_val,
                          rocsparse_indextype  x_indextype,
                          const void*          x_ind,
                          rocsparse_datatype   y_datatype,
                          void*                y,
                          rocsparse_index_base idx_base);

    RETURN_IF_ROCSPARSE_ERROR(rocsparse::sctr(handle,
                                              x->nnz,
                                              x->data_type,
                                              x->const_val_data,
                                              x->idx_type,
                                              x->const_idx_data,
                                              y->data_type,
                                              y->values,
                                              x->idx_base));

    return rocsparse_status_success;
    // LCOV_EXCL_START
}
catch(...)
{
    RETURN_ROCSPARSE_EXCEPTION();
}
// LCOV_EXCL_STOP
