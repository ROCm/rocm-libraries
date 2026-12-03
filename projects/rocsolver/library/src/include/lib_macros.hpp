/* **************************************************************************
 * Copyright (C) 2021-2024 Advanced Micro Devices, Inc. All rights reserved.
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions
 * are met:
 *
 * 1. Redistributions of source code must retain the above copyright
 *    notice, this list of conditions and the following disclaimer.
 *
 * 2. Redistributions in binary form must reproduce the above copyright
 *    notice, this list of conditions and the following disclaimer in the
 *    documentation and/or other materials provided with the distribution.
 *
 * THIS SOFTWARE IS PROVIDED BY THE AUTHOR AND CONTRIBUTORS ``AS IS'' AND
 * ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
 * ARE DISCLAIMED.  IN NO EVENT SHALL THE AUTHOR OR CONTRIBUTORS BE LIABLE
 * FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
 * DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS
 * OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION)
 * HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT
 * LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY
 * OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF
 * SUCH DAMAGE.
 * *************************************************************************/

#pragma once

/*
 * ===========================================================================
 *    common location for macros that are used in many rocSOLVER routines
 * ===========================================================================
 */

#ifndef ROCSOLVER_KERNEL
#define ROCSOLVER_KERNEL static __global__
#endif

/* Error handling rule inside the library:
 * - Internal functions (rocsolver_*_template, rocblasCall_*, *_getMemorySize, specialized-kernel
 *   helpers, ...) report errors by throwing a rocblas_status; the try/catch in every public API
 *   function turns it back into the returned status (see exceptions.hpp). Calls to them are not
 *   wrapped.
 * - Calls that return a status from outside this layer (HIP runtime, rocBLAS and rocSPARSE API,
 *   rocSOLVER public API such as rocsolver_get_alg_mode) are always wrapped in
 *   THROW_IF_HIP_ERROR, THROW_IF_ROCBLAS_ERROR or THROW_IF_ROCSPARSE_ERROR.
 * - Argument checkers (rocsolver_*_argCheck) return their status and are checked by the caller. */
#define THROW_IF_ROCBLAS_ERROR(...)             \
    {                                           \
        rocblas_status _status = (__VA_ARGS__); \
        if(_status != rocblas_status_success)   \
            throw _status;                      \
    }
