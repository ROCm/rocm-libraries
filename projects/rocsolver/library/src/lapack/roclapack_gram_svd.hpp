/* **************************************************************************
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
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

#include "lib_device_helpers.hpp"
#include "rocblas.hpp"

ROCSOLVER_BEGIN_NAMESPACE

/** Kernels shared by GESVDJ and GESDD, which compute the SVD from the Gram matrix A^H A (or A A^H). **/

/** Power of two that brings amax = max(|re|, |im|) to [0.5, 1), clamped to a normal power of two:
    always if normalize, else only when the Gram matrix's squared Frobenius norm could overflow or
    its entries fall below the floor where the Jacobi solver stops rotating. 1 for a zero or
    non-finite A. **/
template <typename S>
__device__ S gram_svd_pick_scale(const S amax,
                                 const rocblas_int m,
                                 const rocblas_int n,
                                 const bool normalize)
{
    const S eps = S(get_epsilon<S>());
    const S hi = std::sqrt(std::sqrt(std::numeric_limits<S>::max()) / (S(8) * m * n));
    const S lo = S(2) * std::sqrt(std::sqrt(S(get_safemin<S>()) / eps) / eps);
    if(!(amax > 0) || !std::isfinite(amax) || (!normalize && amax >= lo && amax <= hi))
        return S(1);

    int e;
    std::frexp(amax, &e);
    e = std::max(std::min(e, 1 - std::numeric_limits<S>::min_exponent),
                 1 - std::numeric_limits<S>::max_exponent);
    return std::ldexp(S(1), -e);
}

// Matrices with at most this many entries take one thread each in the scale and sort kernels.
#define GRAM_SVD_TINY 64

/** Splits each matrix's max|a_ij| reduction into pr row blocks times pc column groups: about 8K
    entries per workgroup, at most 128 workgroups per matrix. **/
inline void gram_svd_parts(const rocblas_int m, const rocblas_int n, rocblas_int& pr, rocblas_int& pc)
{
    const int64_t parts = std::min<int64_t>(128, (int64_t(m) * n - 1) / (BS1 * 32) + 1);
    pr = rocblas_int(std::min<int64_t>(parts, (m - 1) / BS1 + 1));
    pc = rocblas_int(std::min<int64_t>(n, (parts - 1) / pr + 1));
}

/** Bytes for the scale factors, plus the partial maxima when the reduction is split. **/
template <typename S>
size_t gram_svd_scale_size(const rocblas_int m, const rocblas_int n, const rocblas_int batch_count)
{
    rocblas_int pr, pc;
    gram_svd_parts(m, n, pr, pc);
    const int64_t parts = int64_t(m) * n <= GRAM_SVD_TINY ? 1 : int64_t(pr) * pc;
    return sizeof(S) * batch_count * (parts > 1 ? parts + 1 : 1);
}

/** Applies f to rows [r0, r1) of columns c0, c0 + cs, ... (< n) of A. Thread t of nt keeps one row
    offset and column group, so short columns still occupy the whole workgroup. **/
template <typename T, typename F>
__device__ void gram_svd_tile(T* A,
                              const rocblas_int lda,
                              const rocblas_int r0,
                              const rocblas_int r1,
                              const rocblas_int c0,
                              const rocblas_int n,
                              const rocblas_int cs,
                              const rocblas_int t,
                              const rocblas_int nt,
                              F f)
{
    if(r1 <= r0)
        return;
    const rocblas_int rows = std::min(r1 - r0, nt);
    const rocblas_int groups = nt / rows;
    if(t / rows >= groups)
        return;
    for(int64_t j = c0 + int64_t(t / rows) * cs; j < n; j += int64_t(groups) * cs)
        for(rocblas_int i = r0 + t % rows; i < r1; i += rows)
            f(A[i + j * lda]);
}

/** This thread's max over max(|re|, |im|) of its gram_svd_tile entries; NaN if any is NaN.
    max(|re|, |im|) cannot overflow, unlike |a| for complex a. **/
template <typename T, typename S>
__device__ S gram_svd_amax(T* A,
                           const rocblas_int lda,
                           const rocblas_int r0,
                           const rocblas_int r1,
                           const rocblas_int c0,
                           const rocblas_int n,
                           const rocblas_int cs,
                           const rocblas_int t,
                           const rocblas_int nt)
{
    S amax = 0;
    gram_svd_tile(A, lda, r0, r1, c0, n, cs, t, nt, [&](const T& a) {
        const S re = std::abs(std::real(a)), im = std::abs(std::imag(a));
        const S v = (im > re || im != im) ? im : re;
        amax = (v > amax || v != v) ? v : amax;
    });
    return amax;
}

/** Workgroup-wide max of v, NaN if any v is NaN; returned to every thread. **/
template <typename S>
__device__ S gram_svd_block_max(const S v, S* sh)
{
    const rocblas_int tid = hipThreadIdx_x;
    sh[tid] = v;
    __syncthreads();
    for(rocblas_int s = BS1 / 2; s > 0; s /= 2)
    {
        if(tid < s && (sh[tid + s] > sh[tid] || sh[tid + s] != sh[tid + s]))
            sh[tid] = sh[tid + s];
        __syncthreads();
    }
    const S r = sh[0];
    __syncthreads();
    return r;
}

/** One thread per matrix: scale[b] = gram_svd_pick_scale(max |re|, |im| of A), and A *= scale[b]. **/
template <typename T, typename S, typename U>
ROCSOLVER_KERNEL void __launch_bounds__(BS1) gram_svd_scale_tiny(const rocblas_int m,
                                                                 const rocblas_int n,
                                                                 U A,
                                                                 const rocblas_int shiftA,
                                                                 const rocblas_int lda,
                                                                 const rocblas_stride strideA,
                                                                 S* scale,
                                                                 const rocblas_int batch_count,
                                                                 const bool normalize)
{
    const int64_t b = int64_t(hipBlockIdx_x) * BS1 + hipThreadIdx_x;
    if(b >= batch_count)
        return;

    T* Ap = load_ptr_batch<T>(A, rocblas_int(b), shiftA, strideA);
    const S scl
        = gram_svd_pick_scale(gram_svd_amax<T, S>(Ap, lda, 0, m, 0, n, 1, 0, 1), m, n, normalize);
    scale[b] = scl;
    if(scl != S(1))
        gram_svd_tile(Ap, lda, 0, m, 0, n, 1, 0, 1, [&](T& a) { a *= scl; });
}

/** As gram_svd_scale_tiny, with one workgroup per matrix. **/
template <typename T, typename S, typename U>
ROCSOLVER_KERNEL void __launch_bounds__(BS1) gram_svd_scale(const rocblas_int m,
                                                            const rocblas_int n,
                                                            U A,
                                                            const rocblas_int shiftA,
                                                            const rocblas_int lda,
                                                            const rocblas_stride strideA,
                                                            S* scale,
                                                            const rocblas_int batch_count,
                                                            const bool normalize)
{
    const rocblas_int tid = hipThreadIdx_x;
    __shared__ S sh[BS1];

    for(rocblas_int bid = hipBlockIdx_y; bid < batch_count; bid += hipGridDim_y)
    {
        T* Ap = load_ptr_batch<T>(A, bid, shiftA, strideA);
        const S amax = gram_svd_block_max(gram_svd_amax<T, S>(Ap, lda, 0, m, 0, n, 1, tid, BS1), sh);
        const S scl = gram_svd_pick_scale(amax, m, n, normalize);
        if(tid == 0)
            scale[bid] = scl;
        if(scl != S(1))
            gram_svd_tile(Ap, lda, 0, m, 0, n, 1, tid, BS1, [&](T& a) { a *= scl; });
    }
}

/** Split reduction, pass 1: workgroup x takes row block x % pr and column group x / pr of A, and
    writes its max |re|, |im| to part[bid * pr * pc + x]. **/
template <typename T, typename S, typename U>
ROCSOLVER_KERNEL void __launch_bounds__(BS1) gram_svd_amax_part(const rocblas_int m,
                                                                const rocblas_int n,
                                                                U A,
                                                                const rocblas_int shiftA,
                                                                const rocblas_int lda,
                                                                const rocblas_stride strideA,
                                                                const rocblas_int pr,
                                                                const rocblas_int pc,
                                                                S* part,
                                                                const rocblas_int batch_count)
{
    const rocblas_int tid = hipThreadIdx_x;
    const rocblas_int x = hipBlockIdx_x;
    const rocblas_int h = (m - 1) / pr + 1;
    const rocblas_int r0 = std::min(m, (x % pr) * h);
    const rocblas_int r1 = std::min(m, r0 + h);
    __shared__ S sh[BS1];

    for(rocblas_int bid = hipBlockIdx_y; bid < batch_count; bid += hipGridDim_y)
    {
        T* Ap = load_ptr_batch<T>(A, bid, shiftA, strideA);
        const S amax
            = gram_svd_block_max(gram_svd_amax<T, S>(Ap, lda, r0, r1, x / pr, n, pc, tid, BS1), sh);
        if(tid == 0)
            part[bid * int64_t(pr * pc) + x] = amax;
    }
}

/** Split reduction, pass 2: reduces the partial maxima to scale[bid] and scales the workgroup's tile. **/
template <typename T, typename S, typename U>
ROCSOLVER_KERNEL void __launch_bounds__(BS1) gram_svd_rescale(const rocblas_int m,
                                                              const rocblas_int n,
                                                              U A,
                                                              const rocblas_int shiftA,
                                                              const rocblas_int lda,
                                                              const rocblas_stride strideA,
                                                              const rocblas_int pr,
                                                              const rocblas_int pc,
                                                              const S* part,
                                                              S* scale,
                                                              const rocblas_int batch_count,
                                                              const bool normalize)
{
    const rocblas_int tid = hipThreadIdx_x;
    const rocblas_int x = hipBlockIdx_x;
    const rocblas_int np = pr * pc;
    const rocblas_int h = (m - 1) / pr + 1;
    const rocblas_int r0 = std::min(m, (x % pr) * h);
    const rocblas_int r1 = std::min(m, r0 + h);
    __shared__ S sh[BS1];

    for(rocblas_int bid = hipBlockIdx_y; bid < batch_count; bid += hipGridDim_y)
    {
        S v = 0;
        for(rocblas_int i = tid; i < np; i += BS1)
        {
            const S p = part[bid * int64_t(np) + i];
            v = (p > v || p != p) ? p : v;
        }
        const S scl = gram_svd_pick_scale(gram_svd_block_max(v, sh), m, n, normalize);
        if(x == 0 && tid == 0)
            scale[bid] = scl;
        if(scl != S(1))
        {
            T* Ap = load_ptr_batch<T>(A, bid, shiftA, strideA);
            gram_svd_tile(Ap, lda, r0, r1, x / pr, n, pc, tid, BS1, [&](T& a) { a *= scl; });
        }
    }
}

/** Sets scale[b] (see gram_svd_pick_scale) and scales each A by it. scale must hold
    gram_svd_scale_size bytes. **/
template <typename T, typename S, typename U>
void gram_svd_scale_launch(rocblas_handle handle,
                           const rocblas_int m,
                           const rocblas_int n,
                           U A,
                           const rocblas_int shiftA,
                           const rocblas_int lda,
                           const rocblas_stride strideA,
                           S* scale,
                           const rocblas_int batch_count,
                           const bool normalize)
{
    hipStream_t stream;
    rocblas_get_stream(handle, &stream);
    if(int64_t(m) * n <= GRAM_SVD_TINY)
    {
        ROCSOLVER_LAUNCH_KERNEL((gram_svd_scale_tiny<T>), dim3((batch_count - 1) / BS1 + 1, 1, 1),
                                dim3(BS1, 1, 1), 0, stream, m, n, A, shiftA, lda, strideA, scale,
                                batch_count, normalize);
        return;
    }

    const rocblas_int bc
        = std::min(batch_count, rocblas_internal_get_device_prop(handle)->maxGridSize[1]);
    rocblas_int pr, pc;
    gram_svd_parts(m, n, pr, pc);
    if(pr * pc == 1)
    {
        ROCSOLVER_LAUNCH_KERNEL((gram_svd_scale<T>), dim3(1, bc, 1), dim3(BS1, 1, 1), 0, stream, m,
                                n, A, shiftA, lda, strideA, scale, batch_count, normalize);
        return;
    }
    S* part = scale + batch_count;
    ROCSOLVER_LAUNCH_KERNEL((gram_svd_amax_part<T>), dim3(pr * pc, bc, 1), dim3(BS1, 1, 1), 0,
                            stream, m, n, A, shiftA, lda, strideA, pr, pc, part, batch_count);
    ROCSOLVER_LAUNCH_KERNEL((gram_svd_rescale<T>), dim3(pr * pc, bc, 1), dim3(BS1, 1, 1), 0, stream,
                            m, n, A, shiftA, lda, strideA, pr, pc, (const S*)part, scale,
                            batch_count, normalize);
}

/** Swaps column a with b of U (mu rows), and row a with b of V (nv columns) or, if v_cols, column a
    with b (nv rows). Thread t of nt takes every nt-th entry. **/
template <typename T>
__device__ void gram_svd_swap_vectors(const rocblas_int a,
                                      const rocblas_int b,
                                      T* U,
                                      const rocblas_int ldu,
                                      const rocblas_int mu,
                                      T* V,
                                      const rocblas_int ldv,
                                      const rocblas_int nv,
                                      const bool v_cols,
                                      const rocblas_int t,
                                      const rocblas_int nt)
{
    for(rocblas_int r = t; r < mu; r += nt)
        swap(U[r + a * static_cast<int64_t>(ldu)], U[r + b * static_cast<int64_t>(ldu)]);
    for(rocblas_int r = t; r < nv; r += nt)
    {
        if(v_cols)
            swap(V[r + a * static_cast<int64_t>(ldv)], V[r + b * static_cast<int64_t>(ldv)]);
        else
            swap(V[a + r * static_cast<int64_t>(ldv)], V[b + r * static_cast<int64_t>(ldv)]);
    }
}

/** Swaps, following map, the first k columns of U and rows (or columns) of V. Leaves map as the
    identity. **/
template <typename T>
__device__ void gram_svd_permute(const rocblas_int k,
                                 rocblas_int* map,
                                 T* U,
                                 const rocblas_int ldu,
                                 const rocblas_int mu,
                                 T* V,
                                 const rocblas_int ldv,
                                 const rocblas_int nv,
                                 const bool v_cols)
{
    const rocblas_int tid = hipThreadIdx_x;
    for(rocblas_int i = 0; i < k; i++)
    {
        __syncthreads();
        while(map[i] != i)
        {
            const rocblas_int a = map[i];
            const rocblas_int b = map[a];
            __syncthreads();
            if(tid == 0)
            {
                map[a] = a;
                map[i] = b;
            }
            gram_svd_swap_vectors(a, b, U, ldu, mu, V, ldv, nv, v_cols, tid, BS1);
            __syncthreads();
        }
    }
}

/** One thread per matrix: as gram_svd_sort, by insertion sort. **/
template <typename T, typename S>
ROCSOLVER_KERNEL void __launch_bounds__(BS1) gram_svd_sort_tiny(const rocblas_int k,
                                                                S* SA,
                                                                const rocblas_stride strideS,
                                                                T* UA,
                                                                const rocblas_int ldu,
                                                                const rocblas_stride strideU,
                                                                const rocblas_int mu,
                                                                T* VA,
                                                                const rocblas_int ldv,
                                                                const rocblas_stride strideV,
                                                                const rocblas_int nv,
                                                                const bool v_cols,
                                                                S* residual,
                                                                const S* scale,
                                                                const rocblas_int batch_count)
{
    const int64_t b = int64_t(hipBlockIdx_x) * BS1 + hipThreadIdx_x;
    if(b >= batch_count)
        return;

    if(residual)
        residual[b] = residual[b] / scale[b] / scale[b];
    S* Sv = SA + b * strideS;
    for(rocblas_int i = 0; i < k; i++)
        if(Sv[i] != Sv[i])
            return;

    T* U = UA ? UA + b * strideU : nullptr;
    T* V = VA ? VA + b * strideV : nullptr;
    for(rocblas_int i = 1; i < k; i++)
        for(rocblas_int j = i; j > 0 && Sv[j - 1] < Sv[j]; j--)
        {
            swap(Sv[j - 1], Sv[j]);
            gram_svd_swap_vectors(j - 1, j, U, ldu, U ? mu : 0, V, ldv, V ? nv : 0, v_cols, 0, 1);
        }
}

/** One workgroup per matrix, after the singular vectors are explicit: divides the Gram residual by
    scale^2, then sorts S descending and permutes U and V to match. Already sorted or NaN-containing
    S is left as is. **/
template <typename T, typename S>
ROCSOLVER_KERNEL void __launch_bounds__(BS1) gram_svd_sort(const rocblas_int k,
                                                           S* SA,
                                                           const rocblas_stride strideS,
                                                           rocblas_int* mapA,
                                                           T* UA,
                                                           const rocblas_int ldu,
                                                           const rocblas_stride strideU,
                                                           const rocblas_int mu,
                                                           T* VA,
                                                           const rocblas_int ldv,
                                                           const rocblas_stride strideV,
                                                           const rocblas_int nv,
                                                           const bool v_cols,
                                                           S* residual,
                                                           const S* scale,
                                                           const rocblas_int batch_count)
{
    const rocblas_int tid = hipThreadIdx_x;
    __shared__ int unsorted, has_nan;

    for(rocblas_int bid = hipBlockIdx_y; bid < batch_count; bid += hipGridDim_y)
    {
        S* Sv = SA + bid * strideS;

        if(tid == 0)
        {
            unsorted = 0;
            has_nan = 0;
            if(residual)
                residual[bid] = residual[bid] / scale[bid] / scale[bid];
        }
        __syncthreads();
        for(rocblas_int i = tid; i < k; i += BS1)
        {
            if(Sv[i] != Sv[i])
                has_nan = 1;
            if(i + 1 < k && Sv[i] < Sv[i + 1])
                unsorted = 1;
        }
        __syncthreads();
        if(unsorted && !has_nan)
        {
            rocblas_int* map = mapA + bid * static_cast<int64_t>(k);
            shell_sort_descending(k, Sv, map);
            gram_svd_permute(k, map, UA ? UA + bid * strideU : nullptr, ldu, UA ? mu : 0,
                             VA ? VA + bid * strideV : nullptr, ldv, VA ? nv : 0, v_cols);
        }
        __syncthreads();
    }
}

/** Unscales the residual (if not null) and sorts S descending with U (m x k) and V (k x n, or n x k if
    v_cols), k = min(m, n); map needs k entries per matrix. **/
template <typename T, typename S>
void gram_svd_sort_launch(rocblas_handle handle,
                          const rocblas_int m,
                          const rocblas_int n,
                          S* SA,
                          const rocblas_stride strideS,
                          rocblas_int* map,
                          T* U,
                          const rocblas_int ldu,
                          const rocblas_stride strideU,
                          T* V,
                          const rocblas_int ldv,
                          const rocblas_stride strideV,
                          const bool v_cols,
                          S* residual,
                          const S* scale,
                          const rocblas_int batch_count)
{
    hipStream_t stream;
    rocblas_get_stream(handle, &stream);
    const rocblas_int k = std::min(m, n);
    if(int64_t(m) * n <= GRAM_SVD_TINY)
    {
        ROCSOLVER_LAUNCH_KERNEL((gram_svd_sort_tiny<T>), dim3((batch_count - 1) / BS1 + 1, 1, 1),
                                dim3(BS1, 1, 1), 0, stream, k, SA, strideS, U, ldu, strideU, m, V,
                                ldv, strideV, n, v_cols, residual, scale, batch_count);
        return;
    }
    const rocblas_int bc
        = std::min(batch_count, rocblas_internal_get_device_prop(handle)->maxGridSize[1]);
    ROCSOLVER_LAUNCH_KERNEL((gram_svd_sort<T>), dim3(1, bc, 1), dim3(BS1, 1, 1), 0, stream, k, SA,
                            strideS, map, U, ldu, strideU, m, V, ldv, strideV, n, v_cols, residual,
                            scale, batch_count);
}

ROCSOLVER_END_NAMESPACE
