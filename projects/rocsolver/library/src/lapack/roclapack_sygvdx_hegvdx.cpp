/* **************************************************************************
 * Copyright (C) 2024-2026 Advanced Micro Devices, Inc. All rights reserved.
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

#include "roclapack_sygvdx_hegvdx.hpp"
#include "exceptions.hpp"

ROCSOLVER_BEGIN_NAMESPACE

template <typename T, typename S, typename U>
rocblas_status rocsolver_sygvdx_hegvdx_impl(rocblas_handle handle,
                                            const rocblas_eform itype,
                                            const rocblas_evect evect,
                                            const rocblas_erange erange,
                                            const rocblas_fill uplo,
                                            const rocblas_int n,
                                            U A,
                                            const rocblas_int lda,
                                            U B,
                                            const rocblas_int ldb,
                                            const S vl,
                                            const S vu,
                                            const rocblas_int il,
                                            const rocblas_int iu,
                                            rocblas_int* nev,
                                            S* W,
                                            U Z,
                                            const rocblas_int ldz,
                                            rocblas_int* info)
try
{
    const char* name = (!rocblas_is_complex<T> ? "sygvdx" : "hegvdx");
    ROCSOLVER_ENTER_TOP(name, "--itype", itype, "--evect", evect, "--erange", erange, "--uplo",
                        uplo, "-n", n, "--lda", lda, "--ldb", ldb, "--vl", vl, "--vu", vu, "--il",
                        il, "--iu", iu, "--ldz", ldz);

    if(!handle)
        return rocblas_status_invalid_handle;

    // argument checking
    rocblas_status st = rocsolver_sygvdx_hegvdx_argCheck(
        handle, itype, evect, erange, uplo, n, A, lda, B, ldb, vl, vu, il, iu, nev, W, Z, ldz, info);
    if(st != rocblas_status_continue)
        return st;

    // working with unshifted arrays
    rocblas_stride shiftA = 0;
    rocblas_stride shiftB = 0;
    rocblas_stride shiftZ = 0;

    // normal (non-batched non-strided) execution
    rocblas_stride strideA = 0;
    rocblas_stride strideB = 0;
    rocblas_stride strideW = 0;
    rocblas_stride strideZ = 0;
    rocblas_int batch_count = 1;

    // memory workspace sizes:
    rocsolver_workspace_helper work_helper;
    rocsolver_sygvdx_hegvdx_getMemorySize<false, false, T>(
        handle, itype, evect, erange, uplo, n, A, shiftA, lda, strideA, B, shiftB, ldb, strideB, vl,
        vu, il, iu, nev, W, strideW, Z, shiftZ, ldz, strideZ, info, batch_count, &work_helper);

    if(rocblas_is_device_memory_size_query(handle))
        return rocblas_set_optimal_device_memory_size(handle, work_helper.get_total_size<T>());

    // memory workspace allocation
    rocblas_device_malloc mem(handle, work_helper.get_total_size<T>());

    if(!mem)
        return rocblas_status_memory_error;

    ROCBLAS_CHECK(work_helper.assign_buffer<T>(handle, mem[0]));

    // execution
    return rocsolver_sygvdx_hegvdx_template<false, false, T>(
        handle, itype, evect, erange, uplo, n, A, shiftA, lda, strideA, B, shiftB, ldb, strideB, vl,
        vu, il, iu, nev, W, strideW, Z, shiftZ, ldz, strideZ, info, batch_count, &work_helper);
}
catch(...)
{
    return exception2rocblas_status();
}

ROCSOLVER_END_NAMESPACE

/*
 * ===========================================================================
 *    C wrapper
 * ===========================================================================
 */

extern "C" {

rocblas_status rocsolver_ssygvdx(rocblas_handle handle,
                                 const rocblas_eform itype,
                                 const rocblas_evect evect,
                                 const rocblas_erange erange,
                                 const rocblas_fill uplo,
                                 const rocblas_int n,
                                 float* A,
                                 const rocblas_int lda,
                                 float* B,
                                 const rocblas_int ldb,
                                 const float vl,
                                 const float vu,
                                 const rocblas_int il,
                                 const rocblas_int iu,
                                 rocblas_int* nev,
                                 float* W,
                                 float* Z,
                                 const rocblas_int ldz,
                                 rocblas_int* info)
{
    return rocsolver::rocsolver_sygvdx_hegvdx_impl<float>(
        handle, itype, evect, erange, uplo, n, A, lda, B, ldb, vl, vu, il, iu, nev, W, Z, ldz, info);
}

rocblas_status rocsolver_dsygvdx(rocblas_handle handle,
                                 const rocblas_eform itype,
                                 const rocblas_evect evect,
                                 const rocblas_erange erange,
                                 const rocblas_fill uplo,
                                 const rocblas_int n,
                                 double* A,
                                 const rocblas_int lda,
                                 double* B,
                                 const rocblas_int ldb,
                                 const double vl,
                                 const double vu,
                                 const rocblas_int il,
                                 const rocblas_int iu,
                                 rocblas_int* nev,
                                 double* W,
                                 double* Z,
                                 const rocblas_int ldz,
                                 rocblas_int* info)
{
    return rocsolver::rocsolver_sygvdx_hegvdx_impl<double>(
        handle, itype, evect, erange, uplo, n, A, lda, B, ldb, vl, vu, il, iu, nev, W, Z, ldz, info);
}

rocblas_status rocsolver_chegvdx(rocblas_handle handle,
                                 const rocblas_eform itype,
                                 const rocblas_evect evect,
                                 const rocblas_erange erange,
                                 const rocblas_fill uplo,
                                 const rocblas_int n,
                                 rocblas_float_complex* A,
                                 const rocblas_int lda,
                                 rocblas_float_complex* B,
                                 const rocblas_int ldb,
                                 const float vl,
                                 const float vu,
                                 const rocblas_int il,
                                 const rocblas_int iu,
                                 rocblas_int* nev,
                                 float* W,
                                 rocblas_float_complex* Z,
                                 const rocblas_int ldz,
                                 rocblas_int* info)
{
    return rocsolver::rocsolver_sygvdx_hegvdx_impl<rocblas_float_complex>(
        handle, itype, evect, erange, uplo, n, A, lda, B, ldb, vl, vu, il, iu, nev, W, Z, ldz, info);
}

rocblas_status rocsolver_zhegvdx(rocblas_handle handle,
                                 const rocblas_eform itype,
                                 const rocblas_evect evect,
                                 const rocblas_erange erange,
                                 const rocblas_fill uplo,
                                 const rocblas_int n,
                                 rocblas_double_complex* A,
                                 const rocblas_int lda,
                                 rocblas_double_complex* B,
                                 const rocblas_int ldb,
                                 const double vl,
                                 const double vu,
                                 const rocblas_int il,
                                 const rocblas_int iu,
                                 rocblas_int* nev,
                                 double* W,
                                 rocblas_double_complex* Z,
                                 const rocblas_int ldz,
                                 rocblas_int* info)
{
    return rocsolver::rocsolver_sygvdx_hegvdx_impl<rocblas_double_complex>(
        handle, itype, evect, erange, uplo, n, A, lda, B, ldb, vl, vu, il, iu, nev, W, Z, ldz, info);
}

} // extern C
