/************************************************************************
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

#pragma once

#include "asan_helpers.hpp"
#include "auxiliary/rocauxiliary_stebz.hpp"
#include "auxiliary/rocauxiliary_stedc.hpp"
#include "auxiliary/rocauxiliary_stein.hpp"
#include "lapack_device_functions.hpp"
#include "rocblas.hpp"
#include "rocsolver/rocsolver.h"
#include "rocsolver_workspace_helper.hpp"

ROCSOLVER_BEGIN_NAMESPACE

/*************** Main kernels *********************************************************/
/**************************************************************************************/

//--------------------------------------------------------------------------------------//
/** This kernel deals with the case n = 1 **/
template <typename S>
ROCSOLVER_KERNEL void stedcx_case1_kernel(const rocblas_erange range,
                                          const S vlow,
                                          const S vup,
                                          S* DA,
                                          const rocblas_stride strideD,
                                          rocblas_int* nev,
                                          S* WA,
                                          const rocblas_stride strideW,
                                          const rocblas_int batch_count)
{
    const int bid_start = hipBlockIdx_z;
    const int bid_inc = hipGridDim_z;

    for(auto bid = bid_start; bid < batch_count; bid += bid_inc)
    {
        // select batch instance
        S* D = DA + bid * strideD;
        S* W = WA + bid * strideW;

        // check if diagonal element is in range and return
        S d = D[0];
        if(range == rocblas_erange_value && (d <= vlow || d > vup))
        {
            nev[bid] = 0;
        }
        else
        {
            nev[bid] = 1;
            W[0] = d;
        }
    }
}

//--------------------------------------------------------------------------------------//
/** STEDCX_SELECT_KERNEL selects the results of the partial decomposition **/
template <typename T, typename S, typename U>
ROCSOLVER_KERNEL void stedcx_select_kernel(const rocblas_evect evect,
                                           const rocblas_erange range,
                                           const rocblas_int n,
                                           const S vl,
                                           const S vu,
                                           const rocblas_int il,
                                           const rocblas_int iu,
                                           S* DD,
                                           const rocblas_stride strideD,
                                           rocblas_int* nevA,
                                           S* WW,
                                           const rocblas_stride strideW,
                                           U CC,
                                           const rocblas_int shiftC,
                                           const rocblas_int ldc,
                                           const rocblas_stride strideC,
                                           T* VV,
                                           const rocblas_int ldv,
                                           const rocblas_stride strideV,
                                           const rocblas_int batch_count)
{
    const int tidx = hipThreadIdx_x;
    const int tidy = hipThreadIdx_y;
    const int bidx = hipBlockIdx_x;
    const int bidy = hipBlockIdx_y;
    const int bid_start = hipBlockIdx_z;
    const int bdimx = hipBlockDim_x;
    const int bdimy = hipBlockDim_y;
    const int gdimx = hipGridDim_x;
    const int gdimy = hipGridDim_y;
    const int bid_inc = hipGridDim_z;
    const int myrow = bidx * bdimx + tidx;
    const int mycol = bidy * bdimy + tidy;
    const int step_row = bdimx * gdimx;
    const int step_col = bdimy * gdimy;

    for(auto bid = bid_start; bid < batch_count; bid += bid_inc)
    {
        // batch instance
        S* D = DD + bid * strideD;
        S* W = WW + bid * strideW;
        T* V = VV + bid * strideV;
        rocblas_int* nev = nevA + bid;
        T* C = (CC) ? load_ptr_batch<T>(CC, bid, shiftC, strideC) : nullptr;

        // all values in positions 'in' till 'out' will be selected
        bool value = (range == rocblas_erange_value);
        bool all = (range == rocblas_erange_all);
        bool vectors = (evect != rocblas_evect_none);
        rocblas_int in = il - 1;
        rocblas_int out = iu;
        if(all)
        {
            in = 0;
            out = n;
        }
        else if(value)
        {
            in = bisearch(vl, D, n, false, false);
            out = bisearch(vu, D, n, false, false);
        }

        // select values and corresponding vectors
        for(auto j = in + mycol; j < out; j += step_col)
        {
            if(myrow == 0)
                W[j - in] = D[j];

            if(vectors)
            {
                for(auto i = myrow; i < n; i += step_row)
                    C[i + (j - in) * ldc] = V[i + j * ldv];
            }
        }

        // final number of selected values
        if(myrow == 0 && mycol == 0)
            *nev = out - in;
    }
}

/******************* Host functions ********************************************/
/*******************************************************************************/

//--------------------------------------------------------------------------------------//
/** This helper calculates required workspace size **/
template <bool BATCHED, bool STRIDED, typename T, typename S, typename U>
void rocsolver_stedcx_getMemorySize(rocblas_handle handle,
                                    const rocblas_evect evect,
                                    const rocblas_erange erange,
                                    const rocblas_int n,
                                    const S vl,
                                    const S vu,
                                    const rocblas_int il,
                                    const rocblas_int iu,
                                    S* D,
                                    const rocblas_stride strideD,
                                    S* E,
                                    const rocblas_stride strideE,
                                    rocblas_int* nev,
                                    S* W,
                                    const rocblas_stride strideW,
                                    U C,
                                    const rocblas_int shiftC,
                                    const rocblas_int ldc,
                                    const rocblas_stride strideC,
                                    rocblas_int* info,
                                    const rocblas_int batch_count,
                                    rocsolver_workspace_helper* work_helper)
{
    // if quick return no workspace needed
    if(n <= 1 || !batch_count)
        return;

    // nested: 0 = stedc
    work_helper->set_nested_capacity(1);

    // requirements for D&C solver
    // NOTE: stedc has not been converted to rocsolver_workspace_helper yet. This nested node is a
    // bridge that holds the workspace arrays of the original stedc; replace it with a direct call
    // once stedc is converted.
    rocsolver_workspace_helper* stedc_work = work_helper->add_nested();
    size_t size_work_stack, size_tempvect, size_tempgemm, size_tmpz, size_splits, size_workArr;
    rocsolver_stedc_getMemorySize<BATCHED, T, S>(rocblas_evect_tridiagonal, n, batch_count,
                                                 &size_work_stack, &size_tempvect, &size_tempgemm,
                                                 &size_tmpz, &size_splits, &size_workArr);
    // stedc workspace indices: 0 = work_stack, 1 = tempvect, 2 = tempgemm, 3 = tmpz, 4 = splits,
    //                          5 = workArr
    stedc_work->assign_sizes(
        {size_work_stack, size_tempvect, size_tempgemm, size_tmpz, size_splits, size_workArr});

    // extra requirements for partial decomposition
    // (tmpT receives the vectors from stedc and is read afterwards, so it is exclusive)
    size_t size_tmpT = sizeof(T) * (n * n) * batch_count;

    // workspace indices: 0 = tmpT (excl)
    work_helper->assign_sizes({size_tmpT});
}

//--------------------------------------------------------------------------------------//
/** Helper to check argument correctnesss **/
template <typename T, typename S>
rocblas_status rocsolver_stedcx_argCheck(rocblas_handle handle,
                                         const rocblas_evect evect,
                                         const rocblas_erange range,
                                         const rocblas_int n,
                                         const S vlow,
                                         const S vup,
                                         const rocblas_int ilow,
                                         const rocblas_int iup,
                                         S* D,
                                         S* E,
                                         rocblas_int* nev,
                                         S* W,
                                         T* C,
                                         const rocblas_int ldc,
                                         rocblas_int* info)
{
    // order is important for unit tests:

    // 1. invalid/non-supported values
    if(range != rocblas_erange_all && range != rocblas_erange_value && range != rocblas_erange_index)
        return rocblas_status_invalid_value;
    if(evect != rocblas_evect_none && evect != rocblas_evect_tridiagonal
       && evect != rocblas_evect_original)
        return rocblas_status_invalid_value;

    // 2. invalid size
    if(n < 0)
        return rocblas_status_invalid_size;
    if(evect != rocblas_evect_none && ldc < n)
        return rocblas_status_invalid_size;
    if(range == rocblas_erange_value && vlow >= vup)
        return rocblas_status_invalid_size;
    if(range == rocblas_erange_index && (iup > n || (n > 0 && ilow > iup)))
        return rocblas_status_invalid_size;
    if(range == rocblas_erange_index && (ilow < 1 || iup < 0))
        return rocblas_status_invalid_size;

    // skip pointer check if querying memory size
    if(rocblas_is_device_memory_size_query(handle))
        return rocblas_status_continue;

    // 3. invalid pointers
    if((n && (!D || !W || !C)) || (n > 1 && !E) || !info || !nev)
        return rocblas_status_invalid_pointer;

    return rocblas_status_continue;
}

//--------------------------------------------------------------------------------------//
/** STEDCX templated function **/
template <bool BATCHED, bool STRIDED, typename T, typename S, typename U>
rocblas_status rocsolver_stedcx_template(rocblas_handle handle,
                                         const rocblas_evect evect,
                                         const rocblas_erange erange,
                                         const rocblas_int n,
                                         const S vl,
                                         const S vu,
                                         const rocblas_int il,
                                         const rocblas_int iu,
                                         S* D,
                                         const rocblas_stride strideD,
                                         S* E,
                                         const rocblas_stride strideE,
                                         rocblas_int* nev,
                                         S* W,
                                         const rocblas_stride strideW,
                                         U C,
                                         const rocblas_int shiftC,
                                         const rocblas_int ldc,
                                         const rocblas_stride strideC,
                                         rocblas_int* info,
                                         const rocblas_int batch_count,
                                         rocsolver_workspace_helper* work_helper)
{
    ROCSOLVER_ENTER("stedcx", "evect:", evect, "erange:", erange, "n:", n, "vl:", vl, "vu:", vu,
                    "il:", il, "iu:", iu, "shiftC:", shiftC, "ldc:", ldc, "bc:", batch_count);

    // NOTE: only case evect = N and evect = I are implemented as this routine
    // is only for internal use by syevdx. For performance reasons, The call to
    // stedc always computes the vectors even if evect = N.

    // quick return
    if(batch_count == 0)
        return rocblas_status_success;

    hipStream_t stream;
    rocblas_get_stream(handle, &stream);

    rocblas_int blocksReset = (batch_count - 1) / BS1 + 1;
    dim3 gridReset(blocksReset, 1, 1);
    dim3 threads(BS1, 1, 1);
    rocblas_int bcblocks = std::min(65536, batch_count);

    // info = 0
    ROCSOLVER_LAUNCH_KERNEL(reset_info, gridReset, threads, 0, stream, info, batch_count, 0);

    // quick return
    if(n == 1)
    {
        if(evect != rocblas_evect_none)
        {
            /** TODO: reset_batch_info should be modified to work with any grid configuration and
                    not with batch_count hardwired to the grid dimension. **/
            ROCSOLVER_LAUNCH_KERNEL(reset_batch_info<T>, dim3(1, batch_count), dim3(1, 1), 0,
                                    stream, C, strideC, n, 1);
        }
        ROCSOLVER_LAUNCH_KERNEL(stedcx_case1_kernel, dim3(1, 1, bcblocks), dim3(1), 0, stream,
                                erange, vl, vu, D, strideD, nev, W, strideW, batch_count);
    }
    if(n <= 1)
        return rocblas_status_success;

    // prepare workspace
    // workspace indices: 0 = tmpT (excl)
    // nested: 0 = stedc (bridge to the unconverted stedc)
    // stedc workspace indices: 0 = work_stack, 1 = tempvect, 2 = tempgemm, 3 = tmpz, 4 = splits,
    //                          5 = workArr
    T* tmpT = work_helper->at<T>(0);
    rocsolver_workspace_helper* stedc_work = work_helper->get_nested(0);
    S* work_stack = stedc_work->at<S>(0);
    S* tempvect = stedc_work->at<S>(1);
    S* tempgemm = stedc_work->at<S>(2);
    S* tmpz = stedc_work->at<S>(3);
    rocblas_int* splits = stedc_work->at<rocblas_int>(4);
    S** workArr = stedc_work->at<S*>(5);

    // Compute values and vectors with divide & conquer
    constexpr bool ISBATCHED = BATCHED || STRIDED;
    rocblas_int ldt = n;
    rocblas_stride strideT = n * n;
    /** TODO: Although stedc accepts batched calls (with C as an array of pointers), in practice it
            only works for strided-batched (a simple array C). This was never caught in tests because
            syevd always calls stedc as strided-batched. For this reason, we cannot call stedc using C
            directly; we need to pass a temporary array tmpT. We need to decide if we want to fix this
            in the future. **/
    /** TODO: at the last level of the merge tree, we could skip computations of
            eigen values and vectors that are out of the desired range. Whether this could be
            exploited somehow to improve performance must be explored in the future. The new stedc
            code will allow to do this easily as values are always ordered during the merging process.
            Running the stedcx_select_kernel would not be necessary.**/
    rocsolver_stedc_template<false, ISBATCHED, T>(
        handle, rocblas_evect_tridiagonal, n, D, 0, strideD, E, 0, strideE, tmpT, 0, ldt, strideT,
        info, batch_count, work_stack, tempvect, tempgemm, tmpz, splits, workArr);

    // Discard values and vectors out of range
    rocblas_int nblocks = ceildiv(n, BS2);
    ROCSOLVER_LAUNCH_KERNEL((stedcx_select_kernel<T>), dim3(nblocks, nblocks, bcblocks),
                            dim3(BS2, BS2), 0, stream, evect, erange, n, vl, vu, il, iu, D, strideD,
                            nev, W, strideW, C, shiftC, ldc, strideC, tmpT, ldt, strideT,
                            batch_count);

    return rocblas_status_success;
}

ROCSOLVER_END_NAMESPACE
