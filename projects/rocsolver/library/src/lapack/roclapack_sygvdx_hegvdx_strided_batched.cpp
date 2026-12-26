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

#include "exceptions.hpp"
#include "roclapack_sygvdx_hegvdx.hpp"

ROCSOLVER_BEGIN_NAMESPACE

template <typename T, typename S, typename U>
rocblas_status rocsolver_sygvdx_hegvdx_strided_batched_impl(rocblas_handle handle,
                                                            const rocblas_eform itype,
                                                            const rocblas_evect evect,
                                                            const rocblas_erange erange,
                                                            const rocblas_fill uplo,
                                                            const rocblas_int n,
                                                            U A,
                                                            const rocblas_int lda,
                                                            const rocblas_stride strideA,
                                                            U B,
                                                            const rocblas_int ldb,
                                                            const rocblas_stride strideB,
                                                            const S vl,
                                                            const S vu,
                                                            const rocblas_int il,
                                                            const rocblas_int iu,
                                                            rocblas_int* nev,
                                                            S* W,
                                                            const rocblas_stride strideW,
                                                            U Z,
                                                            const rocblas_int ldz,
                                                            const rocblas_stride strideZ,
                                                            rocblas_int* info,
                                                            const rocblas_int batch_count_arg)
try
{
    const char* name = (!rocblas_is_complex<T> ? "sygvdx_strided_batched" : "hegvdx_strided_batched");
    ROCSOLVER_ENTER_TOP(name, "--itype", itype, "--evect", evect, "--erange", erange, "--uplo",
                        uplo, "-n", n, "--lda", lda, "--strideA", strideA, "--ldb", ldb, "--strideB",
                        strideB, "--vl", vl, "--vu", vu, "--il", il, "--iu", iu, "--strideW", strideW,
                        "--ldz", ldz, "--strideZ", strideZ, "--batch_count", batch_count_arg);

    if(!handle)
        return rocblas_status_invalid_handle;

    // argument checking
    rocblas_status st
        = rocsolver_sygvdx_hegvdx_argCheck(handle, itype, evect, erange, uplo, n, A, lda, B, ldb,
                                           vl, vu, il, iu, nev, W, Z, ldz, info, batch_count_arg);
    if(st != rocblas_status_continue)
        return st;

    // working with unshifted arrays
    rocblas_stride shiftA = 0;
    rocblas_stride shiftB = 0;
    rocblas_stride shiftZ = 0;

    // split batch
    rocblas_int const nsweep = ceildiv(batch_count_arg, MAX_BATCH_COUNT);
    rocblas_int const batch_count_split = (nsweep == 0) ? 0 : ceildiv(batch_count_arg, nsweep);

    // memory workspace sizes:
    rocsolver_workspace_helper work_helper;
    rocsolver_sygvdx_hegvdx_getMemorySize<false, true, T>(
        handle, itype, evect, erange, uplo, n, A, shiftA, lda, strideA, B, shiftB, ldb, strideB, vl,
        vu, il, iu, nev, W, strideW, Z, shiftZ, ldz, strideZ, info, batch_count_split, &work_helper);

    if(rocblas_is_device_memory_size_query(handle))
        return rocblas_set_optimal_device_memory_size(handle, work_helper.get_total_size<T>());

    // memory workspace allocation
    rocblas_device_malloc mem(handle, work_helper.get_total_size<T>());

    if(!mem)
        return rocblas_status_memory_error;

    ROCBLAS_CHECK(work_helper.assign_buffer<T>(handle, mem[0]));

    for(rocblas_int isweep = 0; isweep < nsweep; isweep++)
    {
        rocblas_int const bid = isweep * batch_count_split;
        rocblas_int const batch_count = std::min(batch_count_arg - bid, batch_count_split);

        auto const A_sweep = (A == nullptr) ? nullptr : A + bid * strideA;
        auto const B_sweep = (B == nullptr) ? nullptr : B + bid * strideB;
        auto const Z_sweep = (Z == nullptr) ? nullptr : Z + bid * strideZ;
        auto const W_sweep = (W == nullptr) ? nullptr : W + bid * strideW;
        auto const nev_sweep = (nev == nullptr) ? nullptr : nev + bid;
        auto const info_sweep = (info == nullptr) ? nullptr : info + bid;

        // execution
        ROCBLAS_CHECK(rocsolver_sygvdx_hegvdx_template<false, true, T>(
            handle, itype, evect, erange, uplo, n, A_sweep, shiftA, lda, strideA, B_sweep, shiftB,
            ldb, strideB, vl, vu, il, iu, nev_sweep, W_sweep, strideW, Z_sweep, shiftZ, ldz,
            strideZ, info_sweep, batch_count, &work_helper));
    }

    return rocblas_status_success;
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

rocblas_status rocsolver_ssygvdx_strided_batched(rocblas_handle handle,
                                                 const rocblas_eform itype,
                                                 const rocblas_evect evect,
                                                 const rocblas_erange erange,
                                                 const rocblas_fill uplo,
                                                 const rocblas_int n,
                                                 float* A,
                                                 const rocblas_int lda,
                                                 const rocblas_stride strideA,
                                                 float* B,
                                                 const rocblas_int ldb,
                                                 const rocblas_stride strideB,
                                                 const float vl,
                                                 const float vu,
                                                 const rocblas_int il,
                                                 const rocblas_int iu,
                                                 rocblas_int* nev,
                                                 float* W,
                                                 const rocblas_stride strideW,
                                                 float* Z,
                                                 const rocblas_int ldz,
                                                 const rocblas_stride strideZ,
                                                 rocblas_int* info,
                                                 const rocblas_int batch_count)
{
    return rocsolver::rocsolver_sygvdx_hegvdx_strided_batched_impl<float>(
        handle, itype, evect, erange, uplo, n, A, lda, strideA, B, ldb, strideB, vl, vu, il, iu,
        nev, W, strideW, Z, ldz, strideZ, info, batch_count);
}

rocblas_status rocsolver_dsygvdx_strided_batched(rocblas_handle handle,
                                                 const rocblas_eform itype,
                                                 const rocblas_evect evect,
                                                 const rocblas_erange erange,
                                                 const rocblas_fill uplo,
                                                 const rocblas_int n,
                                                 double* A,
                                                 const rocblas_int lda,
                                                 const rocblas_stride strideA,
                                                 double* B,
                                                 const rocblas_int ldb,
                                                 const rocblas_stride strideB,
                                                 const double vl,
                                                 const double vu,
                                                 const rocblas_int il,
                                                 const rocblas_int iu,
                                                 rocblas_int* nev,
                                                 double* W,
                                                 const rocblas_stride strideW,
                                                 double* Z,
                                                 const rocblas_int ldz,
                                                 const rocblas_stride strideZ,
                                                 rocblas_int* info,
                                                 const rocblas_int batch_count)
{
    return rocsolver::rocsolver_sygvdx_hegvdx_strided_batched_impl<double>(
        handle, itype, evect, erange, uplo, n, A, lda, strideA, B, ldb, strideB, vl, vu, il, iu,
        nev, W, strideW, Z, ldz, strideZ, info, batch_count);
}

rocblas_status rocsolver_chegvdx_strided_batched(rocblas_handle handle,
                                                 const rocblas_eform itype,
                                                 const rocblas_evect evect,
                                                 const rocblas_erange erange,
                                                 const rocblas_fill uplo,
                                                 const rocblas_int n,
                                                 rocblas_float_complex* A,
                                                 const rocblas_int lda,
                                                 const rocblas_stride strideA,
                                                 rocblas_float_complex* B,
                                                 const rocblas_int ldb,
                                                 const rocblas_stride strideB,
                                                 const float vl,
                                                 const float vu,
                                                 const rocblas_int il,
                                                 const rocblas_int iu,
                                                 rocblas_int* nev,
                                                 float* W,
                                                 const rocblas_stride strideW,
                                                 rocblas_float_complex* Z,
                                                 const rocblas_int ldz,
                                                 const rocblas_stride strideZ,
                                                 rocblas_int* info,
                                                 const rocblas_int batch_count)
{
    return rocsolver::rocsolver_sygvdx_hegvdx_strided_batched_impl<rocblas_float_complex>(
        handle, itype, evect, erange, uplo, n, A, lda, strideA, B, ldb, strideB, vl, vu, il, iu,
        nev, W, strideW, Z, ldz, strideZ, info, batch_count);
}

rocblas_status rocsolver_zhegvdx_strided_batched(rocblas_handle handle,
                                                 const rocblas_eform itype,
                                                 const rocblas_evect evect,
                                                 const rocblas_erange erange,
                                                 const rocblas_fill uplo,
                                                 const rocblas_int n,
                                                 rocblas_double_complex* A,
                                                 const rocblas_int lda,
                                                 const rocblas_stride strideA,
                                                 rocblas_double_complex* B,
                                                 const rocblas_int ldb,
                                                 const rocblas_stride strideB,
                                                 const double vl,
                                                 const double vu,
                                                 const rocblas_int il,
                                                 const rocblas_int iu,
                                                 rocblas_int* nev,
                                                 double* W,
                                                 const rocblas_stride strideW,
                                                 rocblas_double_complex* Z,
                                                 const rocblas_int ldz,
                                                 const rocblas_stride strideZ,
                                                 rocblas_int* info,
                                                 const rocblas_int batch_count)
{
    return rocsolver::rocsolver_sygvdx_hegvdx_strided_batched_impl<rocblas_double_complex>(
        handle, itype, evect, erange, uplo, n, A, lda, strideA, B, ldb, strideB, vl, vu, il, iu,
        nev, W, strideW, Z, ldz, strideZ, info, batch_count);
}

} // extern C
