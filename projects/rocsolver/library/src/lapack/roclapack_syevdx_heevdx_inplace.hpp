/************************************************************************
 * Derived from the BSD3-licensed
 * LAPACK routine (version 3.7.0) --
 *     Univ. of Tennessee, Univ. of California Berkeley,
 *     Univ. of Colorado Denver and NAG Ltd..
 *     December 2016
 * Copyright (C) 2021-2026 Advanced Micro Devices, Inc. All rights reserved.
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

#include "auxiliary/rocauxiliary_ormtr_unmtr.hpp"
#include "auxiliary/rocauxiliary_stedcx.hpp"
#include "rocblas.hpp"
#include "roclapack_syevx_heevx.hpp"
#include "roclapack_sytrd_hetrd.hpp"
#include "rocsolver/rocsolver.h"

ROCSOLVER_BEGIN_NAMESPACE

/** Argument checking **/
template <typename T, typename S>
rocblas_status rocsolver_syevdx_heevdx_inplace_argCheck(rocblas_handle handle,
                                                        const rocblas_evect evect,
                                                        const rocblas_erange erange,
                                                        const rocblas_fill uplo,
                                                        const rocblas_int n,
                                                        T A,
                                                        const rocblas_int lda,
                                                        const S vl,
                                                        const S vu,
                                                        const rocblas_int il,
                                                        const rocblas_int iu,
                                                        rocblas_int* h_nev,
                                                        S* W,
                                                        rocblas_int* info,
                                                        const rocblas_int batch_count = 1)
{
    // order is important for unit tests:

    // 1. invalid/non-supported values
    if(evect != rocblas_evect_original && evect != rocblas_evect_none)
        return rocblas_status_invalid_value;
    if(erange != rocblas_erange_all && erange != rocblas_erange_value
       && erange != rocblas_erange_index)
        return rocblas_status_invalid_value;
    if(uplo != rocblas_fill_lower && uplo != rocblas_fill_upper)
        return rocblas_status_invalid_value;

    // 2. invalid size
    if(n < 0 || lda < n || batch_count < 0)
        return rocblas_status_invalid_size;
    if(erange == rocblas_erange_value && vl >= vu)
        return rocblas_status_invalid_size;
    if(erange == rocblas_erange_index && (il < 1 || iu < 0))
        return rocblas_status_invalid_size;
    if(erange == rocblas_erange_index && (iu > n || (n > 0 && il > iu)))
        return rocblas_status_invalid_size;

    // skip pointer check if querying memory size
    if(rocblas_is_device_memory_size_query(handle))
        return rocblas_status_continue;

    // 3. invalid pointers
    if((n && !A) || (n && !W) || (batch_count && !h_nev) || (batch_count && !info))
        return rocblas_status_invalid_pointer;

    return rocblas_status_continue;
}

/** Helper to calculate workspace sizes **/
template <bool BATCHED, typename T, typename S>
void rocsolver_syevdx_heevdx_inplace_getMemorySize(const rocblas_evect evect,
                                                   const rocblas_fill uplo,
                                                   const rocblas_int n,
                                                   const rocblas_int batch_count,
                                                   size_t* size_scalars,
                                                   size_t* size_tmpT,
                                                   size_t* size_work1,
                                                   size_t* size_work2,
                                                   size_t* size_work3,
                                                   size_t* size_work4,
                                                   size_t* size_work5,
                                                   size_t* size_work6_ifail,
                                                   size_t* size_D,
                                                   size_t* size_E,
                                                   size_t* size_iblock,
                                                   size_t* size_isplit_map,
                                                   size_t* size_tau,
                                                   size_t* size_nev,
                                                   size_t* size_nsplit_workArr)
{
    // if quick return, set workspace to zero
    *size_scalars = 0;
    *size_tmpT = 0;
    *size_work1 = 0;
    *size_work2 = 0;
    *size_work3 = 0;
    *size_work4 = 0;
    *size_work5 = 0;
    *size_work6_ifail = 0;
    *size_D = 0;
    *size_E = 0;
    *size_iblock = 0;
    *size_isplit_map = 0;
    *size_tau = 0;
    *size_nev = 0;
    *size_nsplit_workArr = 0;
    if(n == 0 || batch_count == 0)
        return;

    size_t unused;
    size_t a1 = 0, a2 = 0, a3 = 0, a4 = 0;
    size_t b1 = 0, b2 = 0, b3 = 0, b4 = 0;
    size_t c1 = 0, c2 = 0, c3 = 0;

    // requirements for tridiagonalization (sytrd/hetrd)
    rocsolver_sytrd_hetrd_getMemorySize<BATCHED, T>(n, batch_count, size_scalars, &a1, &b1, &c1,
                                                    size_nsplit_workArr, false);
    // requirements for ormtr/unmtr
    rocsolver_ormtr_unmtr_getMemorySize<BATCHED, T>(rocblas_side_left, uplo, n, n, batch_count,
                                                    &unused, &a2, &b2, &c2, &unused);

    // size of array for temporary householder scalars
    *size_tau = sizeof(T) * n * batch_count;

    // size of arrays for temporary tridiagonal elements
    *size_D = sizeof(S) * n * batch_count;
    *size_E = sizeof(S) * n * batch_count;

    if(n < SYEVDX_MIN_DC_SIZE)
    {
        // extra requirements for computing the eigenvalues (stebz)
        rocsolver_stebz_getMemorySize<T>(n, batch_count, &a3, &b3, &c3, size_work4, size_work5,
                                         size_work6_ifail);

        if(evect == rocblas_evect_original)
        {
            // extra requirements for computing the eigenvectors (stein)
            rocsolver_stein_getMemorySize<T, S>(n, batch_count, &a4, &b4);
            *size_work6_ifail = std::max(*size_work6_ifail, sizeof(rocblas_int) * n * batch_count);

            // extra space to store A
            *size_work4 = std::max(*size_work4, sizeof(T) * n * n * batch_count);
        }

        // size of arrays for temporary submatrix indices
        *size_iblock = sizeof(rocblas_int) * n * batch_count;
        *size_isplit_map = sizeof(rocblas_int) * n * batch_count;

        // size of array for temporary split off block sizes
        *size_nsplit_workArr = std::max(*size_nsplit_workArr, sizeof(rocblas_int) * batch_count);
    }
    else
    {
        // extra requirements for computing eigenvalues and vectors (stedcx)
        rocsolver_stedcx_getMemorySize<BATCHED, T, S>(evect, n, batch_count, size_tmpT, &b3, &c3,
                                                      size_work4, size_work5, size_work6_ifail,
                                                      &unused);

        // extra space to store A
        *size_iblock = sizeof(T) * n * n * batch_count;
    }

    // get max values
    *size_work1 = std::max({a1, a2, a3, a4});
    *size_work2 = std::max({b1, b2, b3, b4});
    *size_work3 = std::max({c1, c2, c3});

    // size of array for number of eigenvalues on the device
    *size_nev = sizeof(rocblas_int) * batch_count;
}

template <bool BATCHED, bool STRIDED, typename T, typename S, typename U>
rocblas_status rocsolver_syevdx_heevdx_inplace_template(rocblas_handle handle,
                                                        const rocblas_evect evect,
                                                        const rocblas_erange erange,
                                                        const rocblas_fill uplo,
                                                        const rocblas_int n,
                                                        U A,
                                                        const rocblas_int shiftA,
                                                        const rocblas_int lda,
                                                        const rocblas_stride strideA,
                                                        const S vl,
                                                        const S vu,
                                                        const rocblas_int il,
                                                        const rocblas_int iu,
                                                        const S abstol,
                                                        rocblas_int* h_nev,
                                                        S* W,
                                                        const rocblas_stride strideW,
                                                        rocblas_int* info,
                                                        const rocblas_int batch_count,
                                                        T* scalars,
                                                        T* tmpT,
                                                        void* work1,
                                                        void* work2,
                                                        void* work3,
                                                        void* work4,
                                                        void* work5,
                                                        rocblas_int* work6_ifail,
                                                        S* D,
                                                        S* E,
                                                        rocblas_int* iblock,
                                                        rocblas_int* isplit_map,
                                                        T* tau,
                                                        rocblas_int* d_nev,
                                                        void* nsplit_workArr)
{
    ROCSOLVER_ENTER("syevdx_heevdx_inplace", "evect:", evect, "erange:", erange, "uplo:", uplo,
                    "n:", n, "shiftA:", shiftA, "lda:", lda, "vl:", vl, "vu:", vu, "il:", il,
                    "iu:", iu, "abstol:", abstol, "bc:", batch_count);

    // quick return
    if(batch_count == 0)
        return rocblas_status_success;

    hipStream_t stream;
    THROW_IF_ROCBLAS_ERROR(rocblas_get_stream(handle, &stream));

    // quick return with info = 0 and nev = 0
    if(n == 0)
    {
        rocblas_int blocksReset = (batch_count - 1) / BS1 + 1;
        dim3 gridReset(blocksReset, 1, 1);
        dim3 threads(BS1, 1, 1);
        ROCSOLVER_LAUNCH_KERNEL(reset_info, gridReset, threads, 0, stream, info, batch_count, 0);

        memset(h_nev, 0, sizeof(rocblas_int) * batch_count);
        return rocblas_status_success;
    }

    // TODO: Scale the matrix

    const rocblas_stride stride = n;

    rocblas_int blocksn = (n - 1) / BS2 + 1;
    dim3 gridA(blocksn, blocksn, batch_count);
    dim3 threadsA(BS2, BS2, 1);

    // reduce A to tridiagonal form
    rocsolver_sytrd_hetrd_template<BATCHED, T>(handle, uplo, n, A, shiftA, lda, strideA, D, stride, E,
                                               stride, tau, stride, batch_count, scalars, (T*)work1,
                                               (T*)work2, (T*)work3, (T**)nsplit_workArr, false);

    if(n < SYEVDX_MIN_DC_SIZE)
    {
        // **** do not use D&C approach ****

        const rocblas_stride strideF = n;

        // compute eigenvalues
        rocblas_eorder eorder
            = (evect == rocblas_evect_none ? rocblas_eorder_entire : rocblas_eorder_blocks);
        S abstol = 0;
        rocsolver_stebz_template<S>(handle, erange, eorder, n, vl, vu, il, iu, abstol, D, 0, stride,
                                    E, 0, stride, d_nev, (rocblas_int*)nsplit_workArr, W, strideW,
                                    iblock, stride, isplit_map, stride, info, batch_count,
                                    (rocblas_int*)work1, (S*)work2, (S*)work3, (S*)work4, (S*)work5,
                                    work6_ifail);

        if(evect != rocblas_evect_none)
        {
            // copy A to work4
            ROCSOLVER_LAUNCH_KERNEL(copy_mat<T>, gridA, threadsA, 0, stream, copymat_to_buffer, n,
                                    n, A, shiftA, lda, strideA, (T*)work4);

            // compute eigenvectors
            rocsolver_stein_template<T>(handle, n, D, 0, stride, E, 0, stride, d_nev, W, 0, strideW,
                                        iblock, stride, isplit_map, stride, A, shiftA, lda, strideA,
                                        work6_ifail, strideF, info, batch_count, (S*)work1,
                                        (rocblas_int*)work2);

            // apply unitary matrix to eigenvectors
            rocblas_int temp_nev = (erange == rocblas_erange_index ? iu - il + 1 : n);
            rocsolver_ormtr_unmtr_template<BATCHED, STRIDED>(
                handle, rocblas_side_left, uplo, rocblas_operation_none, n, temp_nev, (T*)work4, 0,
                n, n * n, tau, stride, A, shiftA, lda, strideA, batch_count, scalars, (T*)work1,
                (T*)work2, (T*)work3, (T**)nsplit_workArr);

            // sort eigenvalues and eigenvectors
            dim3 grid(1, batch_count, 1);
            dim3 threads(BS1, 1, 1);
            ROCSOLVER_LAUNCH_KERNEL(syevx_sort_eigs<T>, grid, threads, 0, stream, n, d_nev, W,
                                    strideW, A, shiftA, lda, strideA, work6_ifail, strideF, info,
                                    isplit_map);
        }
    }
    else
    {
        // **** Use D&C approach ****

        // copy A to iblock
        ROCSOLVER_LAUNCH_KERNEL(copy_mat<T>, gridA, threadsA, 0, stream, copymat_to_buffer, n, n, A,
                                shiftA, lda, strideA, (T*)iblock);

        rocsolver_stedcx_template<BATCHED, STRIDED, T>(
            handle, evect, erange, n, vl, vu, il, iu, D, stride, E, stride, d_nev, W, strideW, A,
            shiftA, lda, strideA, info, batch_count, tmpT, (S*)work2, (S*)work3, (S*)work4,
            (S*)work5, work6_ifail, (S**)nsplit_workArr);

        if(evect == rocblas_evect_original)
        {
            rocblas_int h_nev = (erange == rocblas_erange_index ? iu - il + 1 : n);
            rocsolver_ormtr_unmtr_template<BATCHED, STRIDED>(
                handle, rocblas_side_left, uplo, rocblas_operation_none, n, h_nev, (T*)iblock, 0, n,
                n * n, tau, n, A, shiftA, lda, strideA, batch_count, scalars, (T*)work1, (T*)work2,
                (T*)work3, (T**)nsplit_workArr);
        }
    }

    // copy nev from device to host
    if(h_nev)
    {
        THROW_IF_HIP_ERROR(hipMemcpyAsync(h_nev, d_nev, sizeof(rocblas_int) * batch_count,
                                          hipMemcpyDeviceToHost, stream));
        THROW_IF_HIP_ERROR(hipStreamSynchronize(stream));
    }

    return rocblas_status_success;
}

ROCSOLVER_END_NAMESPACE
