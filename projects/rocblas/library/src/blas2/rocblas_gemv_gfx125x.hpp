/* ************************************************************************
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell cop-
 * ies of the Software, and to permit persons to whom the Software is furnished
 * to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in all
 * copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IM-
 * PLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS
 * FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
 * COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER
 * IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNE-
 * CTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
 *
 * ************************************************************************ */

#pragma once

// GEMV kernels for gfx125x (gfx1250, gfx1251), single precision real and complex.
//
// The generic kernels size their grid by the output length (one workgroup per
// column tile, or per column for transA != none) and load 4 bytes per lane, which
// leaves gfx125x far below its memory bandwidth. These kernels instead
//   - load A with 16-byte nontemporal loads and keep several loads in flight,
//   - size the grid as a number of workgroups per CU, splitting the reduction
//     dimension across workgroups when the output alone cannot fill the device,
//   - reduce split partials deterministically in a second kernel (no atomics).
//
// gemvn: each thread owns VEC consecutive rows; CY column groups per workgroup are
//        combined through LDS; n is split across gridDim.y when needed.
// gemvt: persistent, CPW columns per wave, for short columns or many columns.
// gemvt_mc: NC columns per workgroup share every x load and the workgroup's waves
//        split m; gridDim.x splits m further when n is small.
//
// When lda is a multiple of VEC every column has the alignment phase of A, so the
// kernels peel the leading rows up to the next 16-byte boundary and stream the
// rest with aligned loads; this also covers batched pointers, which the host
// cannot inspect.

#include "handle.hpp"
#include "rocblas_level2_threshold.hpp"

static constexpr int c_gemv_gfx125x_wave = 32;

template <typename T>
struct rocblas_gemv_gfx125x_pack
{
    static constexpr int N = 16 / sizeof(T);
    T                    e[N];
};

typedef float rocblas_gemv_gfx125x_f2 __attribute__((ext_vector_type(2)));
typedef float rocblas_gemv_gfx125x_f4 __attribute__((ext_vector_type(4)));
// element aligned 16 bytes: x is not realigned, and is reused, so normal cache policy
typedef float rocblas_gemv_gfx125x_f4u __attribute__((ext_vector_type(4), aligned(4)));

template <typename T>
ROCBLAS_KERNEL_ILF rocblas_gemv_gfx125x_pack<T> rocblas_gemv_gfx125x_load_a16(const T* p)
{
    rocblas_gemv_gfx125x_f4 v
        = __builtin_nontemporal_load(reinterpret_cast<const rocblas_gemv_gfx125x_f4*>(p));
    rocblas_gemv_gfx125x_pack<T> r;
    __builtin_memcpy(&r, &v, 16);
    return r;
}

template <typename T>
ROCBLAS_KERNEL_ILF rocblas_gemv_gfx125x_pack<T> rocblas_gemv_gfx125x_load_x16(const T* p)
{
    rocblas_gemv_gfx125x_f4u     v = *reinterpret_cast<const rocblas_gemv_gfx125x_f4u*>(p);
    rocblas_gemv_gfx125x_pack<T> r;
    __builtin_memcpy(&r, &v, 16);
    return r;
}

ROCBLAS_KERNEL_ILF float rocblas_gemv_gfx125x_load_a1(const float* p)
{
    return __builtin_nontemporal_load(p);
}

ROCBLAS_KERNEL_ILF rocblas_float_complex
    rocblas_gemv_gfx125x_load_a1(const rocblas_float_complex* p)
{
    rocblas_gemv_gfx125x_f2 v
        = __builtin_nontemporal_load(reinterpret_cast<const rocblas_gemv_gfx125x_f2*>(p));
    return rocblas_float_complex(v.x, v.y);
}

// acc + op(a) * x, op = conj when CONJ
template <bool CONJ>
ROCBLAS_KERNEL_ILF float rocblas_gemv_gfx125x_mac(float acc, float a, float x)
{
    return fmaf(a, x, acc);
}

template <bool CONJ>
ROCBLAS_KERNEL_ILF rocblas_float_complex rocblas_gemv_gfx125x_mac(rocblas_float_complex acc,
                                                                  rocblas_float_complex a,
                                                                  rocblas_float_complex x)
{
    const float ay = CONJ ? -a.imag() : a.imag();
    float       re = fmaf(a.real(), x.real(), acc.real());
    re             = fmaf(-ay, x.imag(), re);
    float im       = fmaf(a.real(), x.imag(), acc.imag());
    im             = fmaf(ay, x.real(), im);
    return rocblas_float_complex(re, im);
}

ROCBLAS_KERNEL_ILF float rocblas_gemv_gfx125x_shfl_xor(float v, int mask)
{
    return __shfl_xor(v, mask, c_gemv_gfx125x_wave);
}

ROCBLAS_KERNEL_ILF rocblas_float_complex rocblas_gemv_gfx125x_shfl_xor(rocblas_float_complex v,
                                                                       int                   mask)
{
    return rocblas_float_complex(__shfl_xor(v.real(), mask, c_gemv_gfx125x_wave),
                                 __shfl_xor(v.imag(), mask, c_gemv_gfx125x_wave));
}

// x as a constant-address-space pointer: x is never written by gemv (it may not alias
// y), and a uniform load through it becomes a scalar load. Through the generic pointer
// the batch loop's stores to y keep the compiler on per-lane vector loads.
template <typename T>
ROCBLAS_KERNEL_ILF const __attribute__((address_space(4)))
T* rocblas_gemv_gfx125x_const_ptr(const T* p)
{
    return (const __attribute__((address_space(4))) T*)(p);
}

// y = alpha * s + beta * y, without reading y when beta == 0
template <typename T>
ROCBLAS_KERNEL_ILF void rocblas_gemv_gfx125x_store(T* y, int64_t i, T alpha, T beta, T s)
{
    y[i] = beta == T(0) ? T(alpha * s) : T(alpha * s + beta * y[i]);
}

/*************************************************************************************
 * gemvn
 ************************************************************************************/
template <int  NB,
          int  CY,
          int  UNROLL,
          bool V16,
          typename T,
          typename TScal,
          typename TConstPtr,
          typename TPtr>
ROCBLAS_KERNEL(NB)
rocblas_gemvn_gfx125x_kernel(rocblas_int    m,
                             rocblas_int    n,
                             TScal          alpha_device_host,
                             rocblas_stride stride_alpha,
                             TScal          beta_device_host,
                             rocblas_stride stride_beta,
                             TConstPtr      Aa,
                             rocblas_stride shifta,
                             int64_t        lda,
                             rocblas_stride strideA,
                             TConstPtr      xa,
                             rocblas_stride shiftx,
                             int64_t        incx,
                             rocblas_stride stridex,
                             TPtr           ya,
                             rocblas_stride shifty,
                             int64_t        incy,
                             rocblas_stride stridey,
                             T* __restrict__ workspace,
                             rocblas_int cps,
                             rocblas_int batch_count)
{
#if defined(__SPIRV__) || defined(__gfx1250__) || defined(__gfx1251__)
    constexpr int VEC = V16 ? rocblas_gemv_gfx125x_pack<T>::N : 1;
    constexpr int RX  = NB / CY;
    static_assert(RX % c_gemv_gfx125x_wave == 0, "column groups must be wave aligned");

    const int rx = threadIdx.x % RX;
    const int cy = threadIdx.x / RX;
    const int j0 = blockIdx.y * cps;
    const int j1 = min(n, j0 + cps);

    // slot VEC holds the peeled leading row (V16 only), so LDS keeps VEC + 1 per thread
    __shared__ T red[CY > 1 ? (CY - 1) * RX * (VEC + 1) : 1];

    for(uint32_t batch = blockIdx.z; batch < batch_count; batch += c_YZ_grid_launch_limit)
    {
        rocblas_batch_loop_barrier(batch);
        const T alpha = load_scalar(alpha_device_host, batch, stride_alpha);
        const T beta  = load_scalar(beta_device_host, batch, stride_beta);
        T*      ws = workspace ? workspace + (size_t(batch) * gridDim.y + blockIdx.y) * m : nullptr;

        if(alpha == T(0))
        {
            // split partials are not needed: the reduce applies beta alone
            if(!ws && cy == 0 && !(beta == T(1)))
            {
                T* y = load_ptr_batch(ya, batch, shifty, stridey);
                for(int v = 0; v < VEC; ++v)
                {
                    const int i = (blockIdx.x * RX + rx) * VEC + v;
                    if(i < m)
                        y[i * incy] = beta == T(0) ? T(0) : T(beta * y[i * incy]);
                }
            }
            continue;
        }

        const T* A  = load_ptr_batch(Aa, batch, shifta, strideA);
        const T* x  = load_ptr_batch(xa, batch, shiftx, stridex);
        auto     xc = rocblas_gemv_gfx125x_const_ptr(x);

        int lead = 0;
        if constexpr(V16)
        {
            const int mis = int((reinterpret_cast<uintptr_t>(A) % 16) / sizeof(T));
            lead          = mis ? min(m, VEC - mis) : 0;
        }
        const int row = lead + (blockIdx.x * RX + rx) * VEC;

        T acc[UNROLL][VEC];
        for(int u = 0; u < UNROLL; ++u)
            for(int v = 0; v < VEC; ++v)
                acc[u][v] = T(0);

        if(row + VEC <= m)
        {
            const T* a = A + row;
            int      j = j0 + cy;
            for(; j + (UNROLL - 1) * CY < j1; j += UNROLL * CY)
            {
                T xv[UNROLL];
                T av[UNROLL][VEC];
#pragma unroll
                for(int u = 0; u < UNROLL; ++u)
                {
                    // column index is wave uniform: x comes through scalar loads
                    const int jj = __builtin_amdgcn_readfirstlane(j + u * CY);
                    xv[u]        = xc[jj * incx];
                    if constexpr(V16)
                    {
                        auto p = rocblas_gemv_gfx125x_load_a16(a + jj * lda);
#pragma unroll
                        for(int v = 0; v < VEC; ++v)
                            av[u][v] = p.e[v];
                    }
                    else
                        av[u][0] = rocblas_gemv_gfx125x_load_a1(a + jj * lda);
                }
#pragma unroll
                for(int u = 0; u < UNROLL; ++u)
#pragma unroll
                    for(int v = 0; v < VEC; ++v)
                        acc[u][v] = rocblas_gemv_gfx125x_mac<false>(acc[u][v], av[u][v], xv[u]);
            }
            for(; j < j1; j += CY)
            {
                const int jj = __builtin_amdgcn_readfirstlane(j);
                const T   xj = xc[jj * incx];
                if constexpr(V16)
                {
                    auto p = rocblas_gemv_gfx125x_load_a16(a + jj * lda);
#pragma unroll
                    for(int v = 0; v < VEC; ++v)
                        acc[0][v] = rocblas_gemv_gfx125x_mac<false>(acc[0][v], p.e[v], xj);
                }
                else
                    acc[0][0] = rocblas_gemv_gfx125x_mac<false>(
                        acc[0][0], rocblas_gemv_gfx125x_load_a1(a + jj * lda), xj);
            }
        }
        else if(row < m)
        {
            for(int j = j0 + cy; j < j1; j += CY)
            {
                const T xj = x[j * incx];
                for(int v = 0; v < VEC && row + v < m; ++v)
                    acc[0][v]
                        = rocblas_gemv_gfx125x_mac<false>(acc[0][v], A[row + v + j * lda], xj);
            }
        }

        T r[VEC + 1];
        for(int v = 0; v < VEC; ++v)
        {
            r[v] = acc[0][v];
            for(int u = 1; u < UNROLL; ++u)
                r[v] = r[v] + acc[u][v];
        }
        r[VEC] = T(0);
        if(V16 && blockIdx.x == 0 && rx < lead)
            for(int j = j0 + cy; j < j1; j += CY)
                r[VEC] = rocblas_gemv_gfx125x_mac<false>(r[VEC], A[rx + j * lda], x[j * incx]);

        if constexpr(CY > 1)
        {
            if(cy > 0)
                for(int v = 0; v <= VEC; ++v)
                    red[((cy - 1) * RX + rx) * (VEC + 1) + v] = r[v];
            __syncthreads();
            if(cy == 0)
                for(int c = 1; c < CY; ++c)
                    for(int v = 0; v <= VEC; ++v)
                        r[v] = r[v] + red[((c - 1) * RX + rx) * (VEC + 1) + v];
        }

        if(cy == 0)
        {
            T* y = ws ? nullptr : load_ptr_batch(ya, batch, shifty, stridey);
            for(int v = 0; v <= VEC; ++v)
            {
                const int i = v < VEC ? row + v : rx;
                if(v < VEC ? i >= m : !(V16 && blockIdx.x == 0 && rx < lead))
                    continue;
                if(ws)
                    ws[i] = r[v];
                else
                    rocblas_gemv_gfx125x_store(y, i * incy, alpha, beta, r[v]);
            }
        }
    }
#endif
}

// Sums the split partials ws[(batch * split + s) * len + i] in a fixed order and
// applies alpha and beta: 32 outputs per workgroup, NB / 32 lanes over s.
template <int NB, typename T, typename TScal, typename TPtr>
ROCBLAS_KERNEL(NB)
rocblas_gemv_gfx125x_reduce_kernel(rocblas_int    len,
                                   rocblas_int    split,
                                   TScal          alpha_device_host,
                                   rocblas_stride stride_alpha,
                                   TScal          beta_device_host,
                                   rocblas_stride stride_beta,
                                   const T* __restrict__ workspace,
                                   TPtr           ya,
                                   rocblas_stride shifty,
                                   int64_t        incy,
                                   rocblas_stride stridey,
                                   rocblas_int    batch_count)
{
#if defined(__SPIRV__) || defined(__gfx1250__) || defined(__gfx1251__)
    constexpr int SY = NB / c_gemv_gfx125x_wave;
    const int     i  = blockIdx.x * c_gemv_gfx125x_wave + threadIdx.x % c_gemv_gfx125x_wave;
    const int     sy = threadIdx.x / c_gemv_gfx125x_wave;
    __shared__ T  red[NB];

    for(uint32_t batch = blockIdx.z; batch < batch_count; batch += c_YZ_grid_launch_limit)
    {
        rocblas_batch_loop_barrier(batch);
        const T alpha = load_scalar(alpha_device_host, batch, stride_alpha);
        const T beta  = load_scalar(beta_device_host, batch, stride_beta);
        if(alpha == T(0) && beta == T(1))
            continue;

        T s[4] = {T(0), T(0), T(0), T(0)};
        if(alpha != T(0) && i < len)
        {
            const T* ws = workspace + size_t(batch) * split * len + i;
            int      k  = sy;
            for(; k + 3 * SY < split; k += 4 * SY)
                for(int q = 0; q < 4; ++q)
                    s[q] = s[q] + ws[size_t(k + q * SY) * len];
            for(; k < split; k += SY)
                s[0] = s[0] + ws[size_t(k) * len];
        }
        red[threadIdx.x] = (s[0] + s[1]) + (s[2] + s[3]);
        __syncthreads();
        if(sy == 0 && i < len)
        {
            T t = red[threadIdx.x];
            for(int q = 1; q < SY; ++q)
                t = t + red[q * c_gemv_gfx125x_wave + threadIdx.x];
            T* y = load_ptr_batch(ya, batch, shifty, stridey);
            rocblas_gemv_gfx125x_store(y, i * incy, alpha, beta, t);
        }
    }
#endif
}

/*************************************************************************************
 * gemvt, persistent, CPW columns per wave
 ************************************************************************************/
// sum over k < len of op(a[k]) * x[k] by the G lanes of a group; a is realigned to
// 16 bytes by peeling leading elements, x is read with element-aligned 16 B loads
template <int G, int UNROLL, bool CONJ, typename T>
ROCBLAS_KERNEL_ILF T rocblas_gemvt_gfx125x_dot(const T* a, const T* x, int len, int gl)
{
    constexpr int VEC = rocblas_gemv_gfx125x_pack<T>::N;
    T             acc[UNROLL];
    for(int u = 0; u < UNROLL; ++u)
        acc[u] = T(0);
    const int mis  = int((reinterpret_cast<uintptr_t>(a) % 16) / sizeof(T));
    const int lead = mis ? min(len, VEC - mis) : 0;
    for(int k = gl; k < lead; k += G)
        acc[0] = rocblas_gemv_gfx125x_mac<CONJ>(acc[0], a[k], x[k]);
    const T*  av   = a + lead;
    const T*  xv   = x + lead;
    const int nvec = (len - lead) / VEC;
    int       i    = gl;
    for(; i + (UNROLL - 1) * G < nvec; i += UNROLL * G)
    {
        rocblas_gemv_gfx125x_pack<T> pa[UNROLL], px[UNROLL];
#pragma unroll
        for(int u = 0; u < UNROLL; ++u)
        {
            pa[u] = rocblas_gemv_gfx125x_load_a16(av + size_t(i + u * G) * VEC);
            px[u] = rocblas_gemv_gfx125x_load_x16(xv + size_t(i + u * G) * VEC);
        }
#pragma unroll
        for(int u = 0; u < UNROLL; ++u)
#pragma unroll
            for(int v = 0; v < VEC; ++v)
                acc[u] = rocblas_gemv_gfx125x_mac<CONJ>(acc[u], pa[u].e[v], px[u].e[v]);
    }
    for(; i < nvec; i += G)
    {
        auto pa = rocblas_gemv_gfx125x_load_a16(av + size_t(i) * VEC);
        auto px = rocblas_gemv_gfx125x_load_x16(xv + size_t(i) * VEC);
#pragma unroll
        for(int v = 0; v < VEC; ++v)
            acc[0] = rocblas_gemv_gfx125x_mac<CONJ>(acc[0], pa.e[v], px.e[v]);
    }
    for(int k = lead + nvec * VEC + gl; k < len; k += G)
        acc[0] = rocblas_gemv_gfx125x_mac<CONJ>(acc[0], a[k], x[k]);
    T s = acc[0];
    for(int u = 1; u < UNROLL; ++u)
        s = s + acc[u];
    return s;
}

// incx == 1
template <int  NB,
          int  CPW,
          int  UNROLL,
          bool CONJ,
          typename T,
          typename TScal,
          typename TConstPtr,
          typename TPtr>
ROCBLAS_KERNEL(NB)
rocblas_gemvt_gfx125x_kernel(rocblas_int    m,
                             rocblas_int    n,
                             TScal          alpha_device_host,
                             rocblas_stride stride_alpha,
                             TScal          beta_device_host,
                             rocblas_stride stride_beta,
                             TConstPtr      Aa,
                             rocblas_stride shifta,
                             int64_t        lda,
                             rocblas_stride strideA,
                             TConstPtr      xa,
                             rocblas_stride shiftx,
                             rocblas_stride stridex,
                             TPtr           ya,
                             rocblas_stride shifty,
                             int64_t        incy,
                             rocblas_stride stridey,
                             rocblas_int    batch_count)
{
#if defined(__SPIRV__) || defined(__gfx1250__) || defined(__gfx1251__)
    constexpr int G     = c_gemv_gfx125x_wave / CPW;
    const int     lane  = threadIdx.x % c_gemv_gfx125x_wave;
    const int     grp   = lane / G;
    const int     gl    = lane % G;
    const int     nwave = gridDim.x * (NB / c_gemv_gfx125x_wave);
    const int     w = blockIdx.x * (NB / c_gemv_gfx125x_wave) + threadIdx.x / c_gemv_gfx125x_wave;

    for(uint32_t batch = blockIdx.z; batch < batch_count; batch += c_YZ_grid_launch_limit)
    {
        const T alpha = load_scalar(alpha_device_host, batch, stride_alpha);
        const T beta  = load_scalar(beta_device_host, batch, stride_beta);
        if(alpha == T(0) && beta == T(1))
            continue;

        const T* A = alpha != T(0) ? load_ptr_batch(Aa, batch, shifta, strideA) : nullptr;
        const T* x = alpha != T(0) ? load_ptr_batch(xa, batch, shiftx, stridex) : nullptr;
        T*       y = load_ptr_batch(ya, batch, shifty, stridey);

        for(int c0 = w * CPW; c0 < n; c0 += nwave * CPW)
        {
            const int j = c0 + grp;
            T         s = T(0);
            if(j < n && alpha != T(0))
                s = rocblas_gemvt_gfx125x_dot<G, UNROLL, CONJ>(A + j * lda, x, m, gl);
#pragma unroll
            for(int o = G / 2; o > 0; o >>= 1)
                s = s + rocblas_gemv_gfx125x_shfl_xor(s, o);
            if(j < n && gl == 0)
                rocblas_gemv_gfx125x_store(y, j * incy, alpha, beta, s);
        }
    }
#endif
}

/*************************************************************************************
 * gemvt, NC columns per workgroup sharing x, optional m split (incx == 1, lda % VEC == 0)
 ************************************************************************************/
template <int  NB,
          int  NC,
          int  UNROLL,
          bool CONJ,
          typename T,
          typename TScal,
          typename TConstPtr,
          typename TPtr>
ROCBLAS_KERNEL(NB)
rocblas_gemvt_mc_gfx125x_kernel(rocblas_int    m,
                                rocblas_int    n,
                                TScal          alpha_device_host,
                                rocblas_stride stride_alpha,
                                TScal          beta_device_host,
                                rocblas_stride stride_beta,
                                TConstPtr      Aa,
                                rocblas_stride shifta,
                                int64_t        lda,
                                rocblas_stride strideA,
                                TConstPtr      xa,
                                rocblas_stride shiftx,
                                rocblas_stride stridex,
                                TPtr           ya,
                                rocblas_stride shifty,
                                int64_t        incy,
                                rocblas_stride stridey,
                                T* __restrict__ workspace,
                                rocblas_int chunk,
                                rocblas_int batch_count)
{
#if defined(__SPIRV__) || defined(__gfx1250__) || defined(__gfx1251__)
    constexpr int W    = NB / c_gemv_gfx125x_wave;
    constexpr int VEC  = rocblas_gemv_gfx125x_pack<T>::N;
    const int     lane = threadIdx.x % c_gemv_gfx125x_wave;
    const int     wv   = threadIdx.x / c_gemv_gfx125x_wave;
    const int     nby  = (n + NC - 1) / NC;
    const int     mch  = gridDim.x;
    __shared__ T  red[W][NC];

    for(uint32_t batch = blockIdx.z; batch < batch_count; batch += c_YZ_grid_launch_limit)
    {
        rocblas_batch_loop_barrier(batch);
        const T alpha = load_scalar(alpha_device_host, batch, stride_alpha);
        const T beta  = load_scalar(beta_device_host, batch, stride_beta);
        if(alpha == T(0) && (mch > 1 || beta == T(1)))
            continue; // with an m split the reduce applies beta alone

        T* y  = load_ptr_batch(ya, batch, shifty, stridey);
        T* ws = workspace + size_t(batch) * mch * n;

        const T* A    = alpha != T(0) ? load_ptr_batch(Aa, batch, shifta, strideA) : nullptr;
        const T* x    = alpha != T(0) ? load_ptr_batch(xa, batch, shiftx, stridex) : nullptr;
        int      lead = 0;
        if(A)
        {
            const int mis = int((reinterpret_cast<uintptr_t>(A) % 16) / sizeof(T));
            lead          = mis ? min(m, VEC - mis) : 0;
        }
        // chunks tile the realigned range [lead, m); sub-ranges stay VEC multiples
        const int s0  = lead + blockIdx.x * chunk;
        const int e0  = min(m, s0 + chunk);
        const int len = max(0, e0 - s0);
        const int sub = ((len + W - 1) / W + VEC - 1) / VEC * VEC;
        const int s   = s0 + wv * sub;
        const int e   = min(e0, s + sub);

        for(int jb = blockIdx.y; jb < nby; jb += gridDim.y)
        {
            const int j0 = jb * NC;
            T         acc[NC];
            for(int c = 0; c < NC; ++c)
                acc[c] = T(0);

            if(A)
            {
                const T* col[NC];
                for(int c = 0; c < NC; ++c)
                    col[c] = A + min(j0 + c, n - 1) * lda; // columns past n are discarded

                if(e > s)
                {
                    const int nvec = (e - s) / VEC;
                    int       i    = lane;
                    for(; i + (UNROLL - 1) * c_gemv_gfx125x_wave < nvec;
                        i += UNROLL * c_gemv_gfx125x_wave)
                    {
                        rocblas_gemv_gfx125x_pack<T> px[UNROLL], pa[UNROLL][NC];
#pragma unroll
                        for(int u = 0; u < UNROLL; ++u)
                        {
                            const size_t o = s + size_t(i + u * c_gemv_gfx125x_wave) * VEC;
                            px[u]          = rocblas_gemv_gfx125x_load_x16(x + o);
#pragma unroll
                            for(int c = 0; c < NC; ++c)
                                pa[u][c] = rocblas_gemv_gfx125x_load_a16(col[c] + o);
                        }
#pragma unroll
                        for(int u = 0; u < UNROLL; ++u)
#pragma unroll
                            for(int c = 0; c < NC; ++c)
#pragma unroll
                                for(int v = 0; v < VEC; ++v)
                                    acc[c] = rocblas_gemv_gfx125x_mac<CONJ>(
                                        acc[c], pa[u][c].e[v], px[u].e[v]);
                    }
                    for(; i < nvec; i += c_gemv_gfx125x_wave)
                    {
                        const size_t o  = s + size_t(i) * VEC;
                        auto         px = rocblas_gemv_gfx125x_load_x16(x + o);
#pragma unroll
                        for(int c = 0; c < NC; ++c)
                        {
                            auto pa = rocblas_gemv_gfx125x_load_a16(col[c] + o);
#pragma unroll
                            for(int v = 0; v < VEC; ++v)
                                acc[c] = rocblas_gemv_gfx125x_mac<CONJ>(acc[c], pa.e[v], px.e[v]);
                        }
                    }
                    for(int k = s + nvec * VEC + lane; k < e; k += c_gemv_gfx125x_wave)
                        for(int c = 0; c < NC; ++c)
                            acc[c] = rocblas_gemv_gfx125x_mac<CONJ>(acc[c], col[c][k], x[k]);
                }
                // peeled leading elements, once per column block
                if(blockIdx.x == 0 && wv == 0 && lane < lead)
                    for(int c = 0; c < NC; ++c)
                        acc[c] = rocblas_gemv_gfx125x_mac<CONJ>(acc[c], col[c][lane], x[lane]);
            }

            for(int c = 0; c < NC; ++c)
            {
#pragma unroll
                for(int o = c_gemv_gfx125x_wave / 2; o > 0; o >>= 1)
                    acc[c] = acc[c] + rocblas_gemv_gfx125x_shfl_xor(acc[c], o);
                if(lane == 0)
                    red[wv][c] = acc[c];
            }
            __syncthreads();
            if(threadIdx.x < NC && j0 + int(threadIdx.x) < n)
            {
                const int c = threadIdx.x;
                const int j = j0 + c;
                T         t = red[0][c];
                for(int q = 1; q < W; ++q)
                    t = t + red[q][c];
                if(mch == 1)
                    rocblas_gemv_gfx125x_store(y, j * incy, alpha, beta, t);
                else
                    ws[size_t(blockIdx.x) * n + j] = t;
            }
            __syncthreads(); // red is reused by the next column block
        }
    }
#endif
}

/*************************************************************************************
 * host side: plan and launch
 ************************************************************************************/
enum class rocblas_gemv_gfx125x_kernel_id
{
    none,
    n_cy8, // gemvn 256 threads, 8 column groups, 4 columns in flight, 16 B
    n_cy4,
    n_cy2,
    n_cy1,
    n_elem, // gemvn 256 threads, 1 column group, 16 columns in flight, element loads
    t_cpw8, // gemvt 256 threads, 8 columns per wave, 2 loads in flight
    t_cpw4, // gemvt 256 threads, 4 columns per wave, 2 loads in flight
    t_cpw4_nb512, // gemvt 512 threads, 4 columns per wave, 4 loads in flight
    t_cpw1, // gemvt 512 threads, 1 column per wave, 4 loads in flight (any lda)
    t_mc_nc1, // gemvt_mc 256 threads, 1 column per workgroup, 2 loads in flight
    t_mc_nc8, // gemvt_mc 512 threads, 8 columns per workgroup
    t_mc_tall8, // gemvt_mc 1024 threads, 8 columns per workgroup
    t_mc_tall4, // gemvt_mc 1024 threads, 4 columns per workgroup
};

struct rocblas_gemv_gfx125x_plan
{
    rocblas_gemv_gfx125x_kernel_id id     = rocblas_gemv_gfx125x_kernel_id::none;
    int                            grid_x = 1;
    int                            grid_y = 1;
    int                            split  = 1; // partial sums per output (n split or m split)
    int                            arg    = 0; // gemvn: columns per split; gemvt_mc: m chunk
    size_t                         workspace_elements = 0;
};

template <typename T>
constexpr bool rocblas_gemv_gfx125x_type
    = std::is_same_v<T, float> || std::is_same_v<T, rocblas_float_complex>;

// Grid sizing targets a number of workgroups per CU, divided among the batches
// processed by one launch (they share gridDim.z).
inline int rocblas_gemv_gfx125x_target(int cus, int wg_per_cu, int batch_count)
{
    int64_t target = int64_t(cus) * wg_per_cu / std::max(batch_count, 1);
    return int(std::max<int64_t>(target, 1));
}

// The kernel choice and grid sizing were measured on gfx1250 with the shape classes
// that follow; lda % VEC selects the 16 B or the element-load variants.
template <typename T>
rocblas_gemv_gfx125x_plan rocblas_gemv_gfx125x_make_plan(int               cus,
                                                         rocblas_operation transA,
                                                         rocblas_int       m,
                                                         rocblas_int       n,
                                                         int64_t           lda,
                                                         int64_t           incx,
                                                         rocblas_int       batch_count)
{
    using id = rocblas_gemv_gfx125x_kernel_id;
    rocblas_gemv_gfx125x_plan p;
    constexpr int             VEC = rocblas_gemv_gfx125x_pack<T>::N;
    const bool                v16 = lda % VEC == 0;

    if(transA == rocblas_operation_none)
    {
        if(std::is_same_v<T, float> && int64_t(m) * n < sgemvn_gfx125x_min_size)
            return p;

        int cy = 1, unroll = 4, rows = 256;
        if(!v16)
        {
            p.id   = id::n_elem;
            unroll = 16;
        }
        else
        {
            if(m >= gemv_gfx125x_tall_m_threshold && n <= gemv_gfx125x_tall_n_threshold)
            {
                // tall: more column groups as n grows, so each thread walks fewer columns
                while(cy < 8 && cy * 2 * 512 <= int64_t(n) * VEC)
                    cy *= 2;
            }
            else
                cy = m <= gemvn_gfx125x_cy8_m_threshold ? 8 : 1;
            p.id = cy == 8 ? id::n_cy8 : cy == 4 ? id::n_cy4 : cy == 2 ? id::n_cy2 : id::n_cy1;
            rows = (256 / cy) * VEC;
        }
        const int target     = rocblas_gemv_gfx125x_target(cus, m <= 128 ? 8 : 4, batch_count);
        p.grid_x             = (m - 1) / rows + 1;
        int64_t split        = (int64_t(target) + p.grid_x - 1) / p.grid_x;
        split                = std::min<int64_t>(split, std::max(1, n / (unroll * cy)));
        split                = std::min<int64_t>(split, c_YZ_grid_launch_limit);
        split                = std::max<int64_t>(split, 1);
        const int cps        = int((n + split - 1) / split);
        p.split              = (n + cps - 1) / cps;
        p.arg                = cps;
        p.grid_y             = p.split;
        p.workspace_elements = p.split > 1 ? size_t(p.split) * m * std::max(batch_count, 1) : 0;
        return p;
    }

    if(incx != 1)
        return p; // the gemvt kernels read x with 16 B loads

    const int64_t col_bytes = int64_t(m) * sizeof(T);
    int           wg_per_cu = 4, cpw = 1, nb = 512, nc = 0;
    if(!v16)
    {
        p.id = id::t_cpw1;
    }
    // The 256-thread gemvt kernels are persistent and fit 16 waves per SIMD, so 8
    // workgroups per CU keep the whole grid resident; a larger grid runs a second round.
    else if(col_bytes <= 128)
    {
        p.id = id::t_cpw8, cpw = 8, nb = 256, wg_per_cu = 8;
    }
    else if(col_bytes <= 512)
    {
        p.id = id::t_cpw4, cpw = 4, nb = 256, wg_per_cu = 8;
    }
    else if(col_bytes <= 16384 && n >= 65536)
    {
        if(col_bytes <= 4096)
            p.id = id::t_cpw4_nb512, cpw = 4, nb = 512, wg_per_cu = 16;
        else
            p.id = id::t_cpw4, cpw = 4, nb = 256, wg_per_cu = 8;
    }
    else if(n < 4096 && m <= 2048)
    {
        p.id = id::t_mc_nc1, nc = 1, nb = 256, wg_per_cu = 8;
    }
    else if(n <= gemv_gfx125x_tall_n_threshold && m >= gemv_gfx125x_tall_m_threshold)
    {
        if(std::is_same_v<T, rocblas_float_complex> && n <= 128)
            p.id = id::t_mc_tall4, nc = 4, nb = 1024, wg_per_cu = 4;
        else
            p.id = id::t_mc_tall8, nc = 8, nb = 1024, wg_per_cu = 16;
    }
    else
    {
        p.id = id::t_mc_nc8, nc = 8, nb = 512, wg_per_cu = n <= 8192 ? 2 : 4;
    }

    const int target = rocblas_gemv_gfx125x_target(cus, wg_per_cu, batch_count);
    if(!nc)
    {
        const int cols_per_block = cpw * nb / c_gemv_gfx125x_wave;
        p.grid_x                 = std::min(target, (n - 1) / cols_per_block + 1);
        return p;
    }

    // gemvt_mc: one m chunk per workgroup unless the column blocks cannot fill the
    // target, then split m (at least one full pass of 16 B loads per lane per chunk)
    const int unroll     = nc == 1 ? 2 : 1;
    const int nby        = (n - 1) / nc + 1;
    int       mch        = std::min((target + nby - 1) / nby, std::max(1, m / (nb * VEC * unroll)));
    mch                  = std::max(mch, 1);
    int chunk            = (m + mch - 1) / mch;
    chunk                = (chunk + VEC - 1) / VEC * VEC;
    mch                  = (m + chunk - 1) / chunk;
    p.grid_x             = mch;
    p.grid_y             = std::min(nby, mch == 1 ? target : int(c_YZ_grid_launch_limit));
    p.split              = mch;
    p.arg                = chunk;
    p.workspace_elements = mch > 1 ? size_t(mch) * n * std::max(batch_count, 1) : 0;
    return p;
}

// Workspace for the gfx125x path, an upper bound over the lda and incx the
// size query does not see.
template <typename T>
size_t rocblas_gemv_gfx125x_workspace_size(
    int cus, rocblas_operation transA, rocblas_int m, rocblas_int n, rocblas_int batch_count)
{
    if constexpr(!rocblas_gemv_gfx125x_type<T>)
        return 0;
    else
    {
        constexpr int VEC = rocblas_gemv_gfx125x_pack<T>::N;
        size_t aligned = rocblas_gemv_gfx125x_make_plan<T>(cus, transA, m, n, VEC, 1, batch_count)
                             .workspace_elements;
        size_t unaligned
            = rocblas_gemv_gfx125x_make_plan<T>(cus, transA, m, n, VEC + 1, 1, batch_count)
                  .workspace_elements;
        return sizeof(T) * std::max(aligned, unaligned);
    }
}

inline bool rocblas_gemv_is_gfx125x(rocblas_handle handle)
{
    return handle->getArch() == 1250 || handle->getArch() == 1251;
}

// Launches the gfx125x path, or returns rocblas_status_continue when it does not
// apply (types, incx for gemvt, or not enough workspace for the planned split).
template <typename Ti, typename Tex, typename To>
rocblas_status rocblas_gemv_gfx125x_launcher(rocblas_handle    handle,
                                             rocblas_operation transA,
                                             rocblas_int       m,
                                             rocblas_int       n,
                                             const Tex*        alpha,
                                             rocblas_stride    stride_alpha,
                                             const Ti*         A,
                                             rocblas_stride    shifta,
                                             int64_t           lda,
                                             rocblas_stride    strideA,
                                             const Ti*         x,
                                             rocblas_stride    shiftx,
                                             int64_t           incx,
                                             rocblas_stride    stridex,
                                             const Tex*        beta,
                                             rocblas_stride    stride_beta,
                                             To*               y,
                                             rocblas_stride    shifty,
                                             int64_t           incy,
                                             rocblas_stride    stridey,
                                             rocblas_int       batch_count,
                                             Tex*              workspace,
                                             size_t            workspace_size)
{
    using Te  = std::remove_cv_t<std::remove_pointer_t<std::remove_cv_t<Ti>>>;
    using Toe = std::remove_cv_t<std::remove_pointer_t<std::remove_cv_t<To>>>;
    if constexpr(!(rocblas_gemv_gfx125x_type<
                       Tex> && std::is_same_v<Te, Tex> && std::is_same_v<Toe, Tex>))
        return rocblas_status_continue;
    else
    {
        using T  = Tex;
        using id = rocblas_gemv_gfx125x_kernel_id;

        const int cus = handle->device_properties.multiProcessorCount;
        auto      p = rocblas_gemv_gfx125x_make_plan<T>(cus, transA, m, n, lda, incx, batch_count);
        if(p.id == id::none)
            return rocblas_status_continue;
        if(p.workspace_elements
           && (!workspace || workspace_size < p.workspace_elements * sizeof(T)))
            return rocblas_status_continue;

        if(handle->pointer_mode == rocblas_pointer_mode_host && *alpha == T(0) && *beta == T(1))
            return rocblas_status_success;

        hipStream_t stream  = handle->get_stream();
        const int   batches = handle->getBatchGridDim(int(batch_count));
        T*          ws      = p.split > 1 ? (T*)workspace : nullptr;
        const dim3  grid(p.grid_x, p.grid_y, batches);

#define GEMVN_GFX125X(NB_, CY_, U_, V16_, alpha_, beta_)                         \
    ROCBLAS_LAUNCH_KERNEL((rocblas_gemvn_gfx125x_kernel<NB_, CY_, U_, V16_, T>), \
                          grid,                                                  \
                          dim3(NB_),                                             \
                          0,                                                     \
                          stream,                                                \
                          m,                                                     \
                          n,                                                     \
                          alpha_,                                                \
                          stride_alpha,                                          \
                          beta_,                                                 \
                          stride_beta,                                           \
                          A,                                                     \
                          shifta,                                                \
                          lda,                                                   \
                          strideA,                                               \
                          x,                                                     \
                          shiftx,                                                \
                          incx,                                                  \
                          stridex,                                               \
                          y,                                                     \
                          shifty,                                                \
                          incy,                                                  \
                          stridey,                                               \
                          ws,                                                    \
                          p.arg,                                                 \
                          batch_count)

#define GEMVT_GFX125X(NB_, CPW_, U_, CONJ_, alpha_, beta_)                         \
    ROCBLAS_LAUNCH_KERNEL((rocblas_gemvt_gfx125x_kernel<NB_, CPW_, U_, CONJ_, T>), \
                          grid,                                                    \
                          dim3(NB_),                                               \
                          0,                                                       \
                          stream,                                                  \
                          m,                                                       \
                          n,                                                       \
                          alpha_,                                                  \
                          stride_alpha,                                            \
                          beta_,                                                   \
                          stride_beta,                                             \
                          A,                                                       \
                          shifta,                                                  \
                          lda,                                                     \
                          strideA,                                                 \
                          x,                                                       \
                          shiftx,                                                  \
                          stridex,                                                 \
                          y,                                                       \
                          shifty,                                                  \
                          incy,                                                    \
                          stridey,                                                 \
                          batch_count)

#define GEMVT_MC_GFX125X(NB_, NC_, U_, CONJ_, alpha_, beta_)                         \
    ROCBLAS_LAUNCH_KERNEL((rocblas_gemvt_mc_gfx125x_kernel<NB_, NC_, U_, CONJ_, T>), \
                          grid,                                                      \
                          dim3(NB_),                                                 \
                          0,                                                         \
                          stream,                                                    \
                          m,                                                         \
                          n,                                                         \
                          alpha_,                                                    \
                          stride_alpha,                                              \
                          beta_,                                                     \
                          stride_beta,                                               \
                          A,                                                         \
                          shifta,                                                    \
                          lda,                                                       \
                          strideA,                                                   \
                          x,                                                         \
                          shiftx,                                                    \
                          stridex,                                                   \
                          y,                                                         \
                          shifty,                                                    \
                          incy,                                                      \
                          stridey,                                                   \
                          ws,                                                        \
                          p.arg,                                                     \
                          batch_count)

#define GEMVT_GFX125X_CONJ(LAUNCH_, NB_, P_, U_, alpha_, beta_)         \
    do                                                                  \
    {                                                                   \
        if(transA == rocblas_operation_conjugate_transpose)             \
            LAUNCH_(NB_, P_, U_, rocblas_is_complex<T>, alpha_, beta_); \
        else                                                            \
            LAUNCH_(NB_, P_, U_, false, alpha_, beta_);                 \
    } while(0)

#define GEMV_GFX125X_DISPATCH(alpha_, beta_)                                                 \
    do                                                                                       \
    {                                                                                        \
        switch(p.id)                                                                         \
        {                                                                                    \
        case id::n_cy8:                                                                      \
            GEMVN_GFX125X(256, 8, 4, true, alpha_, beta_);                                   \
            break;                                                                           \
        case id::n_cy4:                                                                      \
            GEMVN_GFX125X(256, 4, 4, true, alpha_, beta_);                                   \
            break;                                                                           \
        case id::n_cy2:                                                                      \
            GEMVN_GFX125X(256, 2, 4, true, alpha_, beta_);                                   \
            break;                                                                           \
        case id::n_cy1:                                                                      \
            GEMVN_GFX125X(256, 1, 4, true, alpha_, beta_);                                   \
            break;                                                                           \
        case id::n_elem:                                                                     \
            GEMVN_GFX125X(256, 1, 16, false, alpha_, beta_);                                 \
            break;                                                                           \
        case id::t_cpw8:                                                                     \
            GEMVT_GFX125X_CONJ(GEMVT_GFX125X, 256, 8, 2, alpha_, beta_);                     \
            break;                                                                           \
        case id::t_cpw4:                                                                     \
            GEMVT_GFX125X_CONJ(GEMVT_GFX125X, 256, 4, 2, alpha_, beta_);                     \
            break;                                                                           \
        case id::t_cpw4_nb512:                                                               \
            GEMVT_GFX125X_CONJ(GEMVT_GFX125X, 512, 4, 4, alpha_, beta_);                     \
            break;                                                                           \
        case id::t_cpw1:                                                                     \
            GEMVT_GFX125X_CONJ(GEMVT_GFX125X, 512, 1, 4, alpha_, beta_);                     \
            break;                                                                           \
        case id::t_mc_nc1:                                                                   \
            GEMVT_GFX125X_CONJ(GEMVT_MC_GFX125X, 256, 1, 2, alpha_, beta_);                  \
            break;                                                                           \
        case id::t_mc_nc8:                                                                   \
            GEMVT_GFX125X_CONJ(GEMVT_MC_GFX125X, 512, 8, 1, alpha_, beta_);                  \
            break;                                                                           \
        case id::t_mc_tall8:                                                                 \
            GEMVT_GFX125X_CONJ(GEMVT_MC_GFX125X, 1024, 8, 1, alpha_, beta_);                 \
            break;                                                                           \
        case id::t_mc_tall4:                                                                 \
            GEMVT_GFX125X_CONJ(GEMVT_MC_GFX125X, 1024, 4, 1, alpha_, beta_);                 \
            break;                                                                           \
        default:                                                                             \
            return rocblas_status_internal_error;                                            \
        }                                                                                    \
        if(p.split > 1)                                                                      \
        {                                                                                    \
            const int len = transA == rocblas_operation_none ? m : n;                        \
            if(len >= 8192)                                                                  \
                ROCBLAS_LAUNCH_KERNEL((rocblas_gemv_gfx125x_reduce_kernel<256, T>),          \
                                      dim3((len - 1) / c_gemv_gfx125x_wave + 1, 1, batches), \
                                      dim3(256),                                             \
                                      0,                                                     \
                                      stream,                                                \
                                      len,                                                   \
                                      p.split,                                               \
                                      alpha_,                                                \
                                      stride_alpha,                                          \
                                      beta_,                                                 \
                                      stride_beta,                                           \
                                      ws,                                                    \
                                      y,                                                     \
                                      shifty,                                                \
                                      incy,                                                  \
                                      stridey,                                               \
                                      batch_count);                                          \
            else                                                                             \
                ROCBLAS_LAUNCH_KERNEL((rocblas_gemv_gfx125x_reduce_kernel<1024, T>),         \
                                      dim3((len - 1) / c_gemv_gfx125x_wave + 1, 1, batches), \
                                      dim3(1024),                                            \
                                      0,                                                     \
                                      stream,                                                \
                                      len,                                                   \
                                      p.split,                                               \
                                      alpha_,                                                \
                                      stride_alpha,                                          \
                                      beta_,                                                 \
                                      stride_beta,                                           \
                                      ws,                                                    \
                                      y,                                                     \
                                      shifty,                                                \
                                      incy,                                                  \
                                      stridey,                                               \
                                      batch_count);                                          \
        }                                                                                    \
    } while(0)

        if(handle->pointer_mode == rocblas_pointer_mode_device)
            GEMV_GFX125X_DISPATCH(alpha, beta);
        else
            GEMV_GFX125X_DISPATCH(*alpha, *beta);

#undef GEMV_GFX125X_DISPATCH
#undef GEMVT_GFX125X_CONJ
#undef GEMVT_MC_GFX125X
#undef GEMVT_GFX125X
#undef GEMVN_GFX125X

        return rocblas_status_success;
    }
}
