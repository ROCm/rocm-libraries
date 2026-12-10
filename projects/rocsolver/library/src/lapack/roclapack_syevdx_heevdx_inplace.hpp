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
#include "rocsolver_workspace_helper.hpp"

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

/** Helper to calculate workspace sizes
    If external_nev is true, the caller provides the device array that receives the number of
    eigenvalues (argument d_nev of the template), and no workspace is reserved for it. **/
template <bool BATCHED, bool STRIDED, typename T, typename S, typename U>
void rocsolver_syevdx_heevdx_inplace_getMemorySize(rocblas_handle handle,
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
                                                   rocsolver_workspace_helper* work_helper,
                                                   const bool external_nev = false)
{
    // quick return
    if(n == 0 || batch_count == 0)
        return;

    size_t size_scalars, size_work1, size_work2, size_work3, size_work4, size_work5, size_work6,
        size_workArr;

    const rocblas_stride stride = n;

    work_helper->set_nested_capacity(2);

    // PHASE 1: tridiagonalization (sytrd/hetrd)
    // NOTE: sytrd/hetrd has not been converted to rocsolver_workspace_helper yet. This nested
    // node is a bridge that holds the workspace arrays of the original sytrd/hetrd; replace it
    // with a direct call once sytrd/hetrd is converted.
    rocsolver_workspace_helper* sytrd_work = work_helper->add_nested("sytrd");
    rocsolver_sytrd_hetrd_getMemorySize<BATCHED, T>(n, batch_count, &size_scalars, &size_work1,
                                                    &size_work2, &size_work3, &size_workArr, false);
    if(size_scalars > 0)
        sytrd_work->add_scalars<T>();
    sytrd_work->assign_sizes({{"work", size_work1},
                              {"norms", size_work2},
                              {"tmptau_W", size_work3},
                              {"workArr", size_workArr}});

    if(n < SYEVDX_MIN_DC_SIZE)
    {
        // PHASE 2: bisection and inverse iteration (stebz, stein, ormtr/unmtr)
        // The outputs of stebz (iblock, isplit_map, nsplit) and stein (ifail) are kept in this
        // phase's exclusive arrays so that the nested functions cannot overwrite them.
        rocsolver_workspace_helper* bisect_work = work_helper->add_nested("bisection");
        bisect_work->set_nested_capacity(2);

        // requirements for computing the eigenvalues (stebz)
        // NOTE: bridge to the unconverted stebz
        rocsolver_workspace_helper* stebz_work = bisect_work->add_nested("stebz");
        rocsolver_stebz_getMemorySize<T>(n, batch_count, &size_work1, &size_work2, &size_work3,
                                         &size_work4, &size_work5, &size_work6);
        stebz_work->assign_sizes({{"work", size_work1},
                                  {"pivmin", size_work2},
                                  {"Esqr", size_work3},
                                  {"bounds", size_work4},
                                  {"inter", size_work5},
                                  {"ninter", size_work6}});

        size_t size_ifail = 0;
        if(evect != rocblas_evect_none)
        {
            // PHASE 2b: eigenvectors. The copy of A is written after stebz and read by
            // ormtr/unmtr, so it is exclusive within this phase.
            rocsolver_workspace_helper* vect_work = bisect_work->add_nested("vectors");
            vect_work->set_nested_capacity(2);

            // requirements for computing the eigenvectors (stein)
            // NOTE: bridge to the unconverted stein
            rocsolver_workspace_helper* stein_work = vect_work->add_nested("stein");
            rocsolver_stein_getMemorySize<T, S>(n, batch_count, &size_work1, &size_work2);
            stein_work->assign_sizes({{"work", size_work1}, {"iwork", size_work2}});

            // requirements for applying the unitary matrix to the eigenvectors (ormtr/unmtr)
            // NOTE: bridge to the unconverted ormtr/unmtr
            rocsolver_workspace_helper* ormtr_work = vect_work->add_nested("ormtr");
            rocsolver_ormtr_unmtr_getMemorySize<BATCHED, T>(rocblas_side_left, uplo, n, n,
                                                            batch_count, &size_scalars, &size_work1,
                                                            &size_work2, &size_work3, &size_workArr);
            if(size_scalars > 0)
                ormtr_work->add_scalars<T>();
            ormtr_work->assign_sizes({{"AbyxORwork", size_work1},
                                      {"diagORtmptr", size_work2},
                                      {"trfact", size_work3},
                                      {"workArr", size_workArr}});

            // extra space to store A
            size_t size_Acpy = sizeof(T) * n * n * batch_count;
            vect_work->assign_sizes({{"Acpy", size_Acpy}});

            // size of array for the indices of the eigenvectors that failed to converge
            size_ifail = sizeof(rocblas_int) * n * batch_count;
        }

        // size of arrays for temporary submatrix indices
        size_t size_iblock = sizeof(rocblas_int) * n * batch_count;
        size_t size_isplit_map = sizeof(rocblas_int) * n * batch_count;

        // size of array for temporary split off block sizes
        size_t size_nsplit = sizeof(rocblas_int) * batch_count;

        bisect_work->assign_sizes({{"iblock", size_iblock},
                                   {"isplit_map", size_isplit_map},
                                   {"nsplit", size_nsplit},
                                   {"ifail", size_ifail}});
    }
    else
    {
        // PHASE 2: divide and conquer (stedcx, ormtr/unmtr). The copy of A is written before
        // stedcx and read by ormtr/unmtr, so it is exclusive within this phase.
        rocsolver_workspace_helper* dc_work = work_helper->add_nested("dc");
        dc_work->set_nested_capacity(2);

        rocsolver_workspace_helper* stedcx_work = dc_work->add_nested("stedcx");
        rocsolver_stedcx_getMemorySize<BATCHED, STRIDED, T>(
            handle, evect, erange, n, vl, vu, il, iu, (S*)nullptr, stride, (S*)nullptr, stride,
            (rocblas_int*)nullptr, W, strideW, A, shiftA, lda, strideA, info, batch_count,
            stedcx_work);

        if(evect == rocblas_evect_original)
        {
            // NOTE: bridge to the unconverted ormtr/unmtr
            rocsolver_workspace_helper* ormtr_work = dc_work->add_nested("ormtr");
            rocsolver_ormtr_unmtr_getMemorySize<BATCHED, T>(rocblas_side_left, uplo, n, n,
                                                            batch_count, &size_scalars, &size_work1,
                                                            &size_work2, &size_work3, &size_workArr);
            if(size_scalars > 0)
                ormtr_work->add_scalars<T>();
            ormtr_work->assign_sizes({{"AbyxORwork", size_work1},
                                      {"diagORtmptr", size_work2},
                                      {"trfact", size_work3},
                                      {"workArr", size_workArr}});
        }

        // extra space to store A
        size_t size_Acpy = sizeof(T) * n * n * batch_count;
        dc_work->assign_sizes({{"Acpy", size_Acpy}});
    }

    // size of array for temporary householder scalars
    size_t size_tau = sizeof(T) * n * batch_count;

    // size of arrays for temporary tridiagonal elements
    size_t size_D = sizeof(S) * n * batch_count;
    size_t size_E = sizeof(S) * n * batch_count;

    // size of array for number of eigenvalues on the device
    size_t size_nev = external_nev ? 0 : sizeof(rocblas_int) * batch_count;

    // D, E, tau and nev are used through the whole computation
    work_helper->assign_sizes({{"D", size_D}, {"E", size_E}, {"tau", size_tau}, {"nev", size_nev}});
}

/** If d_nev is not null, it receives the number of eigenvalues on the device (the workspace must
    then have been sized with external_nev = true); otherwise a workspace array is used. **/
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
                                                        rocsolver_workspace_helper* work_helper,
                                                        rocblas_int* d_nev = nullptr)
{
    ROCSOLVER_ENTER("syevdx_heevdx_inplace", "evect:", evect, "erange:", erange, "uplo:", uplo,
                    "n:", n, "shiftA:", shiftA, "lda:", lda, "vl:", vl, "vu:", vu, "il:", il,
                    "iu:", iu, "abstol:", abstol, "bc:", batch_count);

    // quick return
    if(batch_count == 0)
        return rocblas_status_success;

    hipStream_t stream;
    rocblas_get_stream(handle, &stream);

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

    // prepare workspace
    S* D = work_helper->at<S>("D");
    S* E = work_helper->at<S>("E");
    T* tau = work_helper->at<T>("tau");
    if(!d_nev)
        d_nev = work_helper->at<rocblas_int>("nev");
    rocsolver_workspace_helper* sytrd_work = work_helper->get_nested("sytrd");

    // TODO: Scale the matrix

    const rocblas_stride stride = n;

    rocblas_int blocksn = (n - 1) / BS2 + 1;
    dim3 gridA(blocksn, blocksn, batch_count);
    dim3 threadsA(BS2, BS2, 1);

    // reduce A to tridiagonal form
    // (sytrd/hetrd is called through a bridge node, as it is not converted yet)
    rocsolver_sytrd_hetrd_template<BATCHED, T>(
        handle, uplo, n, A, shiftA, lda, strideA, D, stride, E, stride, tau, stride, batch_count,
        sytrd_work->get_scalars<T>(), sytrd_work->at<T>("work"), sytrd_work->at<T>("norms"),
        sytrd_work->at<T>("tmptau_W"), sytrd_work->at<T*>("workArr"), false);

    if(n < SYEVDX_MIN_DC_SIZE)
    {
        // **** do not use D&C approach ****

        rocsolver_workspace_helper* bisect_work = work_helper->get_nested("bisection");
        rocsolver_workspace_helper* stebz_work = bisect_work->get_nested("stebz");
        rocblas_int* iblock = bisect_work->at<rocblas_int>("iblock");
        rocblas_int* isplit_map = bisect_work->at<rocblas_int>("isplit_map");
        rocblas_int* nsplit = bisect_work->at<rocblas_int>("nsplit");
        rocblas_int* ifail = bisect_work->at<rocblas_int>("ifail");

        const rocblas_stride strideF = n;

        // compute eigenvalues
        rocblas_eorder eorder
            = (evect == rocblas_evect_none ? rocblas_eorder_entire : rocblas_eorder_blocks);
        // (stebz is called through a bridge node, as it is not converted yet)
        S abstol = 0;
        rocsolver_stebz_template<S>(
            handle, erange, eorder, n, vl, vu, il, iu, abstol, D, 0, stride, E, 0, stride, d_nev,
            nsplit, W, strideW, iblock, stride, isplit_map, stride, info, batch_count,
            stebz_work->at<rocblas_int>("work"), stebz_work->at<S>("pivmin"),
            stebz_work->at<S>("Esqr"), stebz_work->at<S>("bounds"), stebz_work->at<S>("inter"),
            stebz_work->at<rocblas_int>("ninter"));

        if(evect != rocblas_evect_none)
        {
            rocsolver_workspace_helper* vect_work = bisect_work->get_nested("vectors");
            rocsolver_workspace_helper* stein_work = vect_work->get_nested("stein");
            rocsolver_workspace_helper* ormtr_work = vect_work->get_nested("ormtr");
            T* Acpy = vect_work->at<T>("Acpy");

            // copy A to Acpy
            ROCSOLVER_LAUNCH_KERNEL(copy_mat<T>, gridA, threadsA, 0, stream, copymat_to_buffer, n,
                                    n, A, shiftA, lda, strideA, Acpy);

            // compute eigenvectors
            // (stein is called through a bridge node, as it is not converted yet)
            rocsolver_stein_template<T>(handle, n, D, 0, stride, E, 0, stride, d_nev, W, 0, strideW,
                                        iblock, stride, isplit_map, stride, A, shiftA, lda, strideA,
                                        ifail, strideF, info, batch_count, stein_work->at<S>("work"),
                                        stein_work->at<rocblas_int>("iwork"));

            // apply unitary matrix to eigenvectors
            // (ormtr/unmtr is called through a bridge node, as it is not converted yet)
            rocblas_int temp_nev = (erange == rocblas_erange_index ? iu - il + 1 : n);
            rocsolver_ormtr_unmtr_template<BATCHED, STRIDED>(
                handle, rocblas_side_left, uplo, rocblas_operation_none, n, temp_nev, Acpy, 0, n,
                n * n, tau, stride, A, shiftA, lda, strideA, batch_count,
                ormtr_work->get_scalars<T>(), ormtr_work->at<T>("AbyxORwork"),
                ormtr_work->at<T>("diagORtmptr"), ormtr_work->at<T>("trfact"),
                ormtr_work->at<T*>("workArr"));

            // sort eigenvalues and eigenvectors
            dim3 grid(1, batch_count, 1);
            dim3 threads(BS1, 1, 1);
            ROCSOLVER_LAUNCH_KERNEL(syevx_sort_eigs<T>, grid, threads, 0, stream, n, d_nev, W,
                                    strideW, A, shiftA, lda, strideA, ifail, strideF, info,
                                    isplit_map);
        }
    }
    else
    {
        // **** Use D&C approach ****

        rocsolver_workspace_helper* dc_work = work_helper->get_nested("dc");
        T* Acpy = dc_work->at<T>("Acpy");

        // copy A to Acpy
        ROCSOLVER_LAUNCH_KERNEL(copy_mat<T>, gridA, threadsA, 0, stream, copymat_to_buffer, n, n, A,
                                shiftA, lda, strideA, Acpy);

        rocsolver_stedcx_template<BATCHED, STRIDED, T>(
            handle, evect, erange, n, vl, vu, il, iu, D, stride, E, stride, d_nev, W, strideW, A,
            shiftA, lda, strideA, info, batch_count, dc_work->get_nested("stedcx"));

        if(evect == rocblas_evect_original)
        {
            // (ormtr/unmtr is called through a bridge node, as it is not converted yet)
            rocsolver_workspace_helper* ormtr_work = dc_work->get_nested("ormtr");
            rocblas_int h_nev = (erange == rocblas_erange_index ? iu - il + 1 : n);
            rocsolver_ormtr_unmtr_template<BATCHED, STRIDED>(
                handle, rocblas_side_left, uplo, rocblas_operation_none, n, h_nev, Acpy, 0, n,
                n * n, tau, n, A, shiftA, lda, strideA, batch_count, ormtr_work->get_scalars<T>(),
                ormtr_work->at<T>("AbyxORwork"), ormtr_work->at<T>("diagORtmptr"),
                ormtr_work->at<T>("trfact"), ormtr_work->at<T*>("workArr"));
        }
    }

    // copy nev from device to host
    if(h_nev)
    {
        HIP_CHECK(hipMemcpyAsync(h_nev, d_nev, sizeof(rocblas_int) * batch_count,
                                 hipMemcpyDeviceToHost, stream));
        HIP_CHECK(hipStreamSynchronize(stream));
    }

    return rocblas_status_success;
}

ROCSOLVER_END_NAMESPACE
