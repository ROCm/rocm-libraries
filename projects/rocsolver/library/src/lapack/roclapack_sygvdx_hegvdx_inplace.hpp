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

#include "rocblas.hpp"
#include "roclapack_potrf.hpp"
#include "roclapack_syevdx_heevdx_inplace.hpp"
#include "roclapack_sygst_hegst.hpp"
#include "roclapack_sygvx_hegvx.hpp"
#include "rocsolver/rocsolver.h"
#include "rocsolver_workspace_helper.hpp"

ROCSOLVER_BEGIN_NAMESPACE

template <typename T, typename S>
rocblas_status rocsolver_sygvdx_hegvdx_inplace_argCheck(rocblas_handle handle,
                                                        const rocblas_eform itype,
                                                        const rocblas_evect evect,
                                                        const rocblas_erange erange,
                                                        const rocblas_fill uplo,
                                                        const rocblas_int n,
                                                        T A,
                                                        const rocblas_int lda,
                                                        T B,
                                                        const rocblas_int ldb,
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
    if(itype != rocblas_eform_ax && itype != rocblas_eform_abx && itype != rocblas_eform_bax)
        return rocblas_status_invalid_value;
    if(evect != rocblas_evect_none && evect != rocblas_evect_original)
        return rocblas_status_invalid_value;
    if(erange != rocblas_erange_all && erange != rocblas_erange_value
       && erange != rocblas_erange_index)
        return rocblas_status_invalid_value;
    if(uplo != rocblas_fill_upper && uplo != rocblas_fill_lower)
        return rocblas_status_invalid_value;

    // 2. invalid size
    if(n < 0 || lda < n || ldb < n || batch_count < 0)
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
    if((n && !A) || (n && !B) || (n && !W) || (batch_count && !h_nev) || (batch_count && !info))
        return rocblas_status_invalid_pointer;

    return rocblas_status_continue;
}

template <bool BATCHED, bool STRIDED, typename T, typename S, typename U>
void rocsolver_sygvdx_hegvdx_inplace_getMemorySize(rocblas_handle handle,
                                                   const rocblas_eform itype,
                                                   const rocblas_evect evect,
                                                   const rocblas_erange erange,
                                                   const rocblas_fill uplo,
                                                   const rocblas_int n,
                                                   U A,
                                                   const rocblas_stride shiftA,
                                                   const rocblas_int lda,
                                                   const rocblas_stride strideA,
                                                   U B,
                                                   const rocblas_stride shiftB,
                                                   const rocblas_int ldb,
                                                   const rocblas_stride strideB,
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
                                                   rocsolver_workspace_helper* work_helper)
{
    // if quick return no need of workspace
    if(n == 0 || batch_count == 0)
        return;

    bool opt1, opt2, opt3 = true;
    size_t size_scalars, size_work1, size_work2, size_work3, size_work4, size_work5, size_work6;

    work_helper->set_nested_capacity(3);

    // requirements for calling POTRF
    // NOTE: potrf has not been converted to rocsolver_workspace_helper yet. This nested node is a
    // bridge that holds the workspace arrays of the original potrf; replace it with a direct call
    // once potrf is converted.
    rocsolver_workspace_helper* potrf_work = work_helper->add_nested("potrf");
    rocsolver_potrf_getMemorySize<BATCHED, STRIDED, T>(n, uplo, batch_count, &size_scalars,
                                                       &size_work1, &size_work2, &size_work3,
                                                       &size_work4, &size_work5, &size_work6, &opt1);
    if(size_scalars > 0)
        potrf_work->add_scalars<T>();
    potrf_work->assign_sizes({{"work1", size_work1},
                              {"work2", size_work2},
                              {"work3", size_work3},
                              {"work4", size_work4},
                              {"pivots", size_work5},
                              {"iinfo", size_work6}});

    // requirements for calling SYGST/HEGST
    // NOTE: bridge to the unconverted sygst/hegst
    rocsolver_workspace_helper* sygst_work = work_helper->add_nested("sygst");
    rocsolver_sygst_hegst_getMemorySize<BATCHED, STRIDED, T>(uplo, itype, n, batch_count,
                                                             &size_scalars, &size_work1, &size_work2,
                                                             &size_work3, &size_work4, &opt2);
    if(size_scalars > 0)
        sygst_work->add_scalars<T>();
    sygst_work->assign_sizes(
        {{"work1", size_work1}, {"work2", size_work2}, {"work3", size_work3}, {"work4", size_work4}});

    // requirements for calling SYEVDX/HEEVDX
    // (the device array for the number of eigenvalues is provided by this function, so external_nev is true)
    rocsolver_workspace_helper* syevdx_work = work_helper->add_nested("syevdx");
    rocsolver_syevdx_heevdx_inplace_getMemorySize<BATCHED, STRIDED, T>(
        handle, evect, erange, uplo, n, A, shiftA, lda, strideA, vl, vu, il, iu, abstol,
        (rocblas_int*)nullptr, W, strideW, info, batch_count, syevdx_work, true);

    // requirements for calling TRSM
    // (these arrays are only used after SYEVDX/HEEVDX returns, so they are shared)
    size_t size_trsm1 = 0, size_trsm2 = 0, size_trsm3 = 0, size_trsm4 = 0;
    if(evect == rocblas_evect_original)
    {
        if(itype == rocblas_eform_ax || itype == rocblas_eform_abx)
        {
            rocblas_operation trans
                = (uplo == rocblas_fill_upper ? rocblas_operation_none
                                              : rocblas_operation_conjugate_transpose);
            rocsolver_trsm_mem<BATCHED, STRIDED, T>(rocblas_side_left, trans, n, n, batch_count,
                                                    &size_trsm1, &size_trsm2, &size_trsm3,
                                                    &size_trsm4, &opt3);
        }
    }

    // the same optim_mem value is passed to POTRF, SYGST/HEGST and TRSM
    work_helper->set_trsm_optim_mem(opt1 && opt2 && opt3);

    // iinfo and nev receive the info and the number of eigenvalues from SYEVDX/HEEVDX and are read
    // afterwards, so they are exclusive
    size_t size_iinfo = sizeof(rocblas_int) * batch_count;
    size_t size_nev = sizeof(rocblas_int) * batch_count;

    work_helper->assign_sizes(
        {{"iinfo", size_iinfo}, {"nev", size_nev}},
        {{"work1", size_trsm1}, {"work2", size_trsm2}, {"work3", size_trsm3}, {"work4", size_trsm4}});
}

template <bool BATCHED, bool STRIDED, typename T, typename S, typename U>
rocblas_status rocsolver_sygvdx_hegvdx_inplace_template(rocblas_handle handle,
                                                        const rocblas_eform itype,
                                                        const rocblas_evect evect,
                                                        const rocblas_erange erange,
                                                        const rocblas_fill uplo,
                                                        const rocblas_int n,
                                                        U A,
                                                        const rocblas_stride shiftA,
                                                        const rocblas_int lda,
                                                        const rocblas_stride strideA,
                                                        U B,
                                                        const rocblas_stride shiftB,
                                                        const rocblas_int ldb,
                                                        const rocblas_stride strideB,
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
                                                        rocsolver_workspace_helper* work_helper)
{
    ROCSOLVER_ENTER("sygvdx_hegvdx_inplace", "itype:", itype, "evect:", evect, "erange:", erange,
                    "uplo:", uplo, "n:", n, "shiftA:", shiftA, "lda:", lda, "shiftB:", shiftB,
                    "ldb:", ldb, "vl:", vl, "vu:", vu, "il:", il, "iu:", iu, "abstol:", abstol,
                    "bc:", batch_count);

    // quick return
    if(batch_count == 0)
        return rocblas_status_success;

    hipStream_t stream;
    rocblas_get_stream(handle, &stream);

    rocblas_int blocksReset = (batch_count - 1) / BS1 + 1;
    dim3 gridReset(blocksReset, 1, 1);
    dim3 threads(BS1, 1, 1);

    // info=0 (starting with no errors)
    ROCSOLVER_LAUNCH_KERNEL(reset_info, gridReset, threads, 0, stream, info, batch_count, 0);

    // quick return with n = 0
    if(n == 0)
    {
        memset(h_nev, 0, sizeof(rocblas_int) * batch_count);
        return rocblas_status_success;
    }

    // prepare workspace
    const bool optim_mem = work_helper->get_trsm_optim_mem();
    rocblas_int* iinfo = work_helper->at<rocblas_int>("iinfo");
    rocblas_int* d_nev = work_helper->at<rocblas_int>("nev");
    rocsolver_workspace_helper* potrf_work = work_helper->get_nested("potrf");
    rocsolver_workspace_helper* sygst_work = work_helper->get_nested("sygst");
    rocsolver_workspace_helper* syevdx_work = work_helper->get_nested("syevdx");

    // everything must be executed with scalars on the host
    rocblas_pointer_mode_saver saver(handle, rocblas_pointer_mode_host);

    // constants for rocblas functions calls
    T one = 1;

    // perform Cholesky factorization of B
    // (potrf is called through a bridge node, as it is not converted yet)
    rocsolver_potrf_template<BATCHED, STRIDED, T, rocblas_int, rocblas_int, S>(
        handle, uplo, n, B, shiftB, ldb, strideB, info, batch_count, potrf_work->get_scalars<T>(),
        potrf_work->at<void>("work1"), potrf_work->at<void>("work2"), potrf_work->at<void>("work3"),
        potrf_work->at<void>("work4"), potrf_work->at<T>("pivots"),
        potrf_work->at<rocblas_int>("iinfo"), optim_mem);

    /** (TODO: Strictly speaking, computations should stop here if B is not positive definite.
        A should not be modified in this case as no eigenvalues or eigenvectors can be computed.
        Need to find a way to do this efficiently; for now A will be destroyed in the non
        positive-definite case) **/

    // reduce to standard eigenvalue problem and solve
    // (sygst/hegst is called through a bridge node, as it is not converted yet)
    rocsolver_sygst_hegst_template<BATCHED, STRIDED, T, S>(
        handle, itype, uplo, n, A, shiftA, lda, strideA, B, shiftB, ldb, strideB, batch_count,
        sygst_work->get_scalars<T>(), sygst_work->at<void>("work1"), sygst_work->at<void>("work2"),
        sygst_work->at<void>("work3"), sygst_work->at<void>("work4"), optim_mem);

    rocsolver_syevdx_heevdx_inplace_template<BATCHED, STRIDED, T>(
        handle, evect, erange, uplo, n, A, shiftA, lda, strideA, vl, vu, il, iu, abstol,
        (rocblas_int*)nullptr, W, strideW, iinfo, batch_count, syevdx_work, d_nev);

    // combine info from POTRF with info from SYEVDX/HEEVDX
    ROCSOLVER_LAUNCH_KERNEL(sygvx_update_info, gridReset, threads, 0, stream, info, iinfo, d_nev, n,
                            batch_count);

    /** (TODO: Similarly, if only temp_nev < n eigenvalues were returned, TRSM or TRMM below should not
            work with the entire matrix. Need to find a way to do this efficiently; for now we ignore
            nev and set temp_nev = n) **/

    // backtransform eigenvectors
    if(evect == rocblas_evect_original)
    {
        void* work1 = work_helper->at<void>("work1");
        void* work2 = work_helper->at<void>("work2");
        void* work3 = work_helper->at<void>("work3");
        void* work4 = work_helper->at<void>("work4");

        rocblas_int temp_nev = (erange == rocblas_erange_index ? iu - il + 1 : n);
        if(itype == rocblas_eform_ax || itype == rocblas_eform_abx)
        {
            if(uplo == rocblas_fill_upper)
                rocsolver_trsm_upper<BATCHED, STRIDED, T>(
                    handle, rocblas_side_left, rocblas_operation_none, rocblas_diagonal_non_unit, n,
                    temp_nev, B, shiftB, ldb, strideB, A, shiftA, lda, strideA, batch_count,
                    optim_mem, work1, work2, work3, work4);
            else
                rocsolver_trsm_lower<BATCHED, STRIDED, T>(
                    handle, rocblas_side_left, rocblas_operation_conjugate_transpose,
                    rocblas_diagonal_non_unit, n, temp_nev, B, shiftB, ldb, strideB, A, shiftA, lda,
                    strideA, batch_count, optim_mem, work1, work2, work3, work4);
        }
        else
        {
            rocblas_operation trans
                = (uplo == rocblas_fill_upper ? rocblas_operation_conjugate_transpose
                                              : rocblas_operation_none);
            rocblasCall_trmm(handle, rocblas_side_left, uplo, trans, rocblas_diagonal_non_unit, n,
                             temp_nev, &one, 0, B, shiftB, ldb, strideB, A, shiftA, lda, strideA,
                             batch_count);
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
