/* ************************************************************************
 * Copyright (C) 2016-2026 Advanced Micro Devices, Inc. All rights reserved.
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

#include "device_macros.hpp"
#include "rocblas_block_sizes.h"
#include "rocblas_dot.hpp"
#include "rocblas_level1_threshold.hpp"

#include <cassert>

template <typename T>
constexpr int rocblas_dot_one_block_threshold()
{
    int single_block_threshold = 32768;
    if(std::is_same_v<T, float>)
        single_block_threshold = 31000;
    else if(std::is_same_v<T, rocblas_float_complex>)
        single_block_threshold = 16000;
    else if(std::is_same_v<T, double>)
        single_block_threshold = 13000;
    else if(std::is_same_v<T, rocblas_double_complex>)
        single_block_threshold = 10000;
    return single_block_threshold;
}

template <bool ONE_BLOCK, typename V, typename T>
__inline__ __device__ void
    rocblas_dot_save_sum(V sum, size_t batch, V* __restrict__ workspace, T* __restrict__ out)
{
    if(threadIdx.x == 0)
    {
        if(ONE_BLOCK || gridDim.x == 1) // small N avoid second kernel
            out[batch] = T(sum);
        else
            workspace[blockIdx.x + batch * gridDim.x] = sum;
    }
}

template <bool ONE_BLOCK, int NB, int WIN, bool CONJ, typename T, typename U, typename V>
ROCBLAS_KERNEL(NB)
rocblas_dot_kernel_inc1(rocblas_int n,
                        const U __restrict__ xa,
                        rocblas_stride shiftx,
                        rocblas_stride stridex,
                        const U __restrict__ ya,
                        rocblas_stride shifty,
                        rocblas_stride stridey,
                        rocblas_int    batch_count,
                        V* __restrict__ workspace,
                        T* __restrict__ out)
{
    // Where this thread starts, restated on every pass of the sweep below: a
    // batch_count past the grid z cap takes that sweep more than once, and each pass
    // has to walk from here rather than from wherever the previous one left off.
    const int i0    = !ONE_BLOCK ? blockIdx.x * NB + threadIdx.x : threadIdx.x;
    uint32_t  batch = blockIdx.z;

    for(; batch < batch_count; batch += c_YZ_grid_launch_limit)
    {
        const auto* x = load_ptr_batch(xa, batch, shiftx, stridex);
        const auto* y = load_ptr_batch(ya, batch, shifty, stridey);

        V sum = 0;

        // sum WIN elements per thread
        int inc = !ONE_BLOCK ? NB * gridDim.x : NB;
        int i   = i0;
        for(int j = 0; j < WIN && i < n; j++, i += inc)
        {
            sum += V(y[i]) * V(CONJ ? conj(x[i]) : x[i]);
        }

        if(warpSize == WARP_32)
            sum = rocblas_dot_block_reduce<WARP_32, NB>(sum);
        else
            sum = rocblas_dot_block_reduce<WARP_64, NB>(sum);

        rocblas_dot_save_sum<ONE_BLOCK>(sum, batch, workspace, out);
    }
}

template <bool ONE_BLOCK, int NB, int WIN, bool CONJ, typename T, typename U, typename V>
ROCBLAS_KERNEL(NB)
rocblas_dot_kernel_inc1by2(rocblas_int n,
                           const U __restrict__ xa,
                           rocblas_stride shiftx,
                           rocblas_stride stridex,
                           const U __restrict__ ya,
                           rocblas_stride shifty,
                           rocblas_stride stridey,
                           rocblas_int    batch_count,
                           V* __restrict__ workspace,
                           T* __restrict__ out)
{
    // Restated per batch sweep; see rocblas_dot_kernel_inc1. This one compounded
    // the same fault, the pairing below doubling i and inc again on every sweep.
    const int i0    = !ONE_BLOCK ? blockIdx.x * NB + threadIdx.x : threadIdx.x;
    uint32_t  batch = blockIdx.z;

    for(; batch < batch_count; batch += c_YZ_grid_launch_limit)
    {

        const auto* x = load_ptr_batch(xa, batch, shiftx, stridex);
        const auto* y = load_ptr_batch(ya, batch, shifty, stridey);

        V sum = 0;

        // sum WIN elements per thread
        int inc = !ONE_BLOCK ? NB * gridDim.x : NB;
        int i   = i0;

        if constexpr(
            std::is_same_v<
                T,
                rocblas_half> || std::is_same_v<T, rocblas_bfloat16> || std::is_same_v<T, rocblas_float>)
        {
            i *= 2;
            inc *= 2;
            for(int j = 0; j < WIN && i < n - 1; j++, i += inc)
            {
#pragma unroll
                for(int k = 0; k < 2; ++k)
                {
                    sum += V(y[i + k]) * V(CONJ ? conj(x[i + k]) : x[i + k]);
                }
            }
            // If `n` is odd then the computation of last element is covered below.
            if(n % 2 && i == n - 1)
            {
                sum += V(y[i]) * V(CONJ ? conj(x[i]) : x[i]);
            }
        }
        else
        {
            for(int j = 0; j < WIN && i < n; j++, i += inc)
            {
                sum += V(y[i]) * V(CONJ ? conj(x[i]) : x[i]);
            }
        }

        if(warpSize == WARP_32)
            sum = rocblas_dot_block_reduce<WARP_32, NB>(sum);
        else
            sum = rocblas_dot_block_reduce<WARP_64, NB>(sum);

        rocblas_dot_save_sum<ONE_BLOCK>(sum, batch, workspace, out);
    }
}

template <typename API_INT,
          bool ONE_BLOCK,
          int  NB,
          int  WIN,
          bool CONJ,
          typename T,
          typename U,
          typename V = T>
ROCBLAS_KERNEL(NB)
rocblas_dot_kernel(rocblas_int n,
                   const U __restrict__ xa,
                   rocblas_stride shiftx,
                   API_INT        incx,
                   rocblas_stride stridex,
                   const U __restrict__ ya,
                   rocblas_stride shifty,
                   API_INT        incy,
                   rocblas_stride stridey,
                   rocblas_int    batch_count,
                   V* __restrict__ workspace,
                   T* __restrict__ out)
{
    // Restated per batch sweep; see rocblas_dot_kernel_inc1.
    const int i0    = !ONE_BLOCK ? blockIdx.x * NB + threadIdx.x : threadIdx.x;
    uint32_t  batch = blockIdx.z;

    for(; batch < batch_count; batch += c_YZ_grid_launch_limit)
    {

        const auto* x = load_ptr_batch(xa, batch, shiftx, stridex);
        const auto* y = load_ptr_batch(ya, batch, shifty, stridey);

        V sum = 0;

        // sum WIN elements per thread
        int inc = NB * gridDim.x;
        int i   = i0;
        for(int j = 0; j < WIN && i < n; j++, i += inc)
        {
            sum += V(y[i * int64_t(incy)])
                   * V(CONJ ? conj(x[i * int64_t(incx)]) : x[i * int64_t(incx)]);
        }
        if(warpSize == WARP_32)
            sum = rocblas_dot_block_reduce<WARP_32, NB>(sum);
        else
            sum = rocblas_dot_block_reduce<WARP_64, NB>(sum);

        rocblas_dot_save_sum<ONE_BLOCK>(sum, batch, workspace, out);
    }
}

template <typename API_INT, int NB, typename T, typename U, typename V = T>
ROCBLAS_KERNEL(NB)
rocblas_dot_kernel_gfx942_float_double(rocblas_int n,
                                       const U __restrict__ xa,
                                       rocblas_stride shiftx,
                                       API_INT        incx,
                                       rocblas_stride stridex,
                                       const U __restrict__ ya,
                                       rocblas_stride shifty,
                                       API_INT        incy,
                                       rocblas_stride stridey,
                                       V* __restrict__ workspace,
                                       T* __restrict__ out)
{
// gfx942 kernels
#if defined(__SPIRV__) || defined(__gfx942__)
    int         i = blockIdx.x * NB + threadIdx.x;
    const auto* x = load_ptr_batch(xa, blockIdx.z, shiftx, stridex);
    const auto* y = load_ptr_batch(ya, blockIdx.z, shifty, stridey);

    V sum = 0;

    //Loop unrolled for i threads
    if((i + (3 * NB * gridDim.x)) < n)
    {
        sum += V(y[i * int64_t(incy)]) * V(x[i * int64_t(incx)]);
        sum += V(y[(i + (NB * gridDim.x)) * int64_t(incy)])
               * V(x[(i + (NB * gridDim.x)) * int64_t(incx)]);
        sum += V(y[(i + (2 * NB * gridDim.x)) * int64_t(incy)])
               * V(x[(i + (2 * NB * gridDim.x)) * int64_t(incx)]);
        sum += V(y[(i + (3 * NB * gridDim.x)) * int64_t(incy)])
               * V(x[(i + (3 * NB * gridDim.x)) * int64_t(incx)]);
        i += (4 * NB * gridDim.x);
    }

    //Loop for other i threads which did not do the computation in the above-unrolled loop
    for(; i < (4 * NB * gridDim.x) && i < n; i += NB * gridDim.x)
        sum += V(y[i * int64_t(incy)]) * V(x[i * int64_t(incx)]);

    if(warpSize == WARP_32)
        sum = rocblas_dot_block_reduce<WARP_32, NB>(sum);
    else
        sum = rocblas_dot_block_reduce<WARP_64, NB>(sum);

    rocblas_dot_save_sum<false>(sum, blockIdx.z, workspace, out);
#endif
}

// 16-byte vector type for the vectorized dot kernel.
//
// The vector typedefs carry the alignment of the element type rather than the
// natural 16-byte alignment of the vector, so a 16-byte load through them is well
// defined at any element-aligned address: an arbitrary offset, an odd stride, or a
// batched-API pointer that cannot be inspected from the host. The AMDGPU backend
// still emits a single global_load_dwordx4 for them: 8- and 16-byte global loads
// only require 4-byte alignment, and HSA code objects run with unaligned access
// mode enabled, which covers the 2-byte half and bfloat16 elements. A misaligned
// access does cost extra memory transactions, so the kernels first consume up to
// VEC - 1 leading elements as scalars to realign x (and y, when both share the
// same misalignment), and only stream through unaligned loads when that is not
// possible (e.g. an 8-byte misaligned double complex, where VEC == 1).
template <typename T>
struct rocblas_dot_vec16;
template <>
struct rocblas_dot_vec16<rocblas_bfloat16>
{
    typedef uint16_t         type __attribute__((ext_vector_type(8), aligned(2)));
    typedef rocblas_bfloat16 scalar_type;
    static constexpr int     VEC     = 8;
    static constexpr bool    COMPLEX = false;
};
template <>
struct rocblas_dot_vec16<rocblas_half>
{
    typedef uint16_t      type __attribute__((ext_vector_type(8), aligned(2)));
    typedef _Float16      scalar_type;
    static constexpr int  VEC     = 8;
    static constexpr bool COMPLEX = false;
};
template <>
struct rocblas_dot_vec16<float>
{
    typedef float         type __attribute__((ext_vector_type(4), aligned(4)));
    typedef float         scalar_type;
    static constexpr int  VEC     = 4;
    static constexpr bool COMPLEX = false;
};
template <>
struct rocblas_dot_vec16<double>
{
    typedef double        type __attribute__((ext_vector_type(2), aligned(8)));
    typedef double        scalar_type;
    static constexpr int  VEC     = 2;
    static constexpr bool COMPLEX = false;
};
template <>
struct rocblas_dot_vec16<rocblas_float_complex>
{
    typedef float                 type __attribute__((ext_vector_type(4), aligned(4)));
    typedef rocblas_float_complex scalar_type;
    static constexpr int          VEC     = 2;
    static constexpr bool         COMPLEX = true;
};
template <>
struct rocblas_dot_vec16<rocblas_double_complex>
{
    typedef double                 type __attribute__((ext_vector_type(2), aligned(8)));
    typedef rocblas_double_complex scalar_type;
    static constexpr int           VEC     = 1;
    static constexpr bool          COMPLEX = true;
};

// Number of leading elements to consume as scalars so that p + lead is 16-byte
// aligned, capped at n. Returns 0 when p is already aligned, or when the
// misalignment is not a whole number of elements (only possible for 16-byte
// elements misaligned by 8), in which case the caller keeps the unaligned loads.
template <typename T>
__device__ __forceinline__ size_t rocblas_dot_vec16_lead(const T* p, size_t n)
{
    const size_t mis = reinterpret_cast<uintptr_t>(p) % 16;
    if(mis == 0 || mis % sizeof(T) != 0)
        return 0;
    const size_t lead = (16 - mis) / sizeof(T);
    return lead < n ? lead : n;
}

template <bool CONJ, typename T, typename U>
__device__ __forceinline__ T rocblas_dot_dot(const typename rocblas_dot_vec16<U>::type& x,
                                             const typename rocblas_dot_vec16<U>::type& y)
{
    auto x2 = reinterpret_cast<const typename rocblas_dot_vec16<U>::scalar_type*>(&x);
    auto y2 = reinterpret_cast<const typename rocblas_dot_vec16<U>::scalar_type*>(&y);
    T    s  = 0;
    if constexpr(CONJ && rocblas_dot_vec16<U>::COMPLEX)
    {
#pragma unroll
        for(int k = 0; k < rocblas_dot_vec16<U>::VEC; ++k)
            s += T(y2[k]) * T(conj(x2[k]));
    }
    else
    {
#pragma unroll
        for(int k = 0; k < rocblas_dot_vec16<U>::VEC; ++k)
            s += T(y2[k]) * T(x2[k]);
    }
    return s;
}

// Streaming (nontemporal) 16-byte load: dot touches each element exactly once, so
// there is no point installing the lines in cache.
//
// Templated on the element type, not the vector type: deducing the vector type
// from the pointer would canonicalize it and drop the aligned() attribute of the
// rocblas_dot_vec16 typedef, so the load would be emitted (and the compiler would
// reason) as 16-byte aligned. Spelling the parameter through the typedef keeps the
// element alignment on the load.
template <typename T>
__device__ __forceinline__ typename rocblas_dot_vec16<T>::type
           rocblas_dot_stream_load(const typename rocblas_dot_vec16<T>::type* p)
{
    return __builtin_nontemporal_load(p);
}

// Vectorized kernel for incx = incy = 1
// The generic kernel launches n / (NB*WIN) workgroups that each load 2-4 elements
// per lane and then run a full block reduction, which on gfx125x is bound by
// workgroup dispatch and reduction overhead at ~20% of HBM bandwidth. This kernel
// instead launches a fixed, CU-count-proportional number of persistent workgroups
// that stream the vectors with 16-byte nontemporal loads (float4 / double2) in a
// grid-stride loop, keeping UNROLL loads per array in flight and UNROLL independent
// accumulators per lane. It writes one partial per workgroup so the part2
// reduction is over at most a few thousand values. n is 64-bit so a single launch
// covers any length.
template <int NB, int UNROLL, bool CONJ, typename T, typename U, typename V = T>
ROCBLAS_KERNEL(NB)
rocblas_internal_dot_kernel_vectorize(int64_t n,
                                      const U __restrict__ xa,
                                      rocblas_stride offsetx,
                                      rocblas_stride stridex,
                                      const U __restrict__ ya,
                                      rocblas_stride offsety,
                                      rocblas_stride stridey,
                                      rocblas_int    batch_count,
                                      V* __restrict__ workspace,
                                      T* __restrict__ out)
{
    using type
        = std::remove_cv_t<std::remove_pointer_t<std::remove_cv_t<std::remove_pointer_t<U>>>>;
    using vec_t              = typename rocblas_dot_vec16<type>::type;
    static constexpr int VEC = rocblas_dot_vec16<type>::VEC; // elements per 16-byte load

    const size_t tid   = size_t(blockIdx.x) * NB + threadIdx.x;
    const size_t gsize = size_t(gridDim.x) * NB;

    for(uint32_t batch = blockIdx.z; batch < batch_count; batch += c_YZ_grid_launch_limit)
    {
        const auto* x0 = load_ptr_batch(xa, batch, offsetx, stridex);
        const auto* y0 = load_ptr_batch(ya, batch, offsety, stridey);

        V sum[UNROLL];
#pragma unroll
        for(int u = 0; u < UNROLL; ++u)
            sum[u] = 0;

        // Realign x by consuming up to VEC - 1 leading elements as scalars (done by the
        // first workgroup below). When y has the same misalignment as x, which is the
        // common case (same offset and stride phase), this aligns y as well; otherwise
        // y is streamed through the element-aligned vector type, which is still a
        // single 16-byte load per lane but may cost extra memory transactions.
        const size_t lead = rocblas_dot_vec16_lead(x0, size_t(n));
        const auto*  x    = x0 + lead;
        const auto*  y    = y0 + lead;
        const size_t nrem = size_t(n) - lead;

        const size_t nvec = nrem / VEC;
        const vec_t* xv   = reinterpret_cast<const vec_t*>(x);
        const vec_t* yv   = reinterpret_cast<const vec_t*>(y);

        size_t i = tid;
        // main loop: UNROLL independent 16-byte loads per array in flight
        for(; i + (UNROLL - 1) * gsize < nvec; i += UNROLL * gsize)
        {
            vec_t a[UNROLL], b[UNROLL];
#pragma unroll
            for(int u = 0; u < UNROLL; ++u)
            {
                a[u] = rocblas_dot_stream_load<type>(xv + i + u * gsize);
                b[u] = rocblas_dot_stream_load<type>(yv + i + u * gsize);
            }
#pragma unroll
            for(int u = 0; u < UNROLL; ++u)
                sum[u] += rocblas_dot_dot<CONJ, V, type>(a[u], b[u]);
        }
        // remainder: fewer than UNROLL vectors left for this lane
        for(; i < nvec; i += gsize)
        {
            vec_t a0 = rocblas_dot_stream_load<type>(xv + i);
            vec_t b0 = rocblas_dot_stream_load<type>(yv + i);
            sum[0] += rocblas_dot_dot<CONJ, V, type>(a0, b0);
        }
        // scalar tail: fewer than VEC elements, handled by the first workgroup
        const size_t tail = nrem - nvec * VEC;
        if(blockIdx.x == 0 && threadIdx.x < tail)
        {
            const size_t j = nvec * VEC + threadIdx.x;
            sum[0] += V(y[j]) * V(CONJ ? conj(x[j]) : x[j]);
        }
        // scalar head: the leading elements skipped to realign x, also by the first workgroup
        if(blockIdx.x == 0 && threadIdx.x < lead)
        {
            const size_t j = threadIdx.x;
            sum[0] += V(y0[j]) * V(CONJ ? conj(x0[j]) : x0[j]);
        }

        V total = 0;
#pragma unroll
        for(int u = 0; u < UNROLL; ++u)
            total += sum[u];
        V sum_wg = total;
        if(warpSize == WARP_32)
            sum_wg = rocblas_dot_block_reduce<WARP_32, NB>(sum_wg);
        else
            sum_wg = rocblas_dot_block_reduce<WARP_64, NB>(sum_wg);

        rocblas_dot_save_sum<false>(sum_wg, batch, workspace, out);
    }
}
template <int NB, int UNROLL, bool CONJ, typename T, typename U, typename V = T>
ROCBLAS_KERNEL(NB)
rocblas_internal_dot_kernel_vectorize2(int64_t n,
                                       const U __restrict__ xa,
                                       rocblas_stride offsetx,
                                       rocblas_stride stridex,
                                       rocblas_int    batch_count,
                                       V* __restrict__ workspace,
                                       T* __restrict__ out)
{
    using type
        = std::remove_cv_t<std::remove_pointer_t<std::remove_cv_t<std::remove_pointer_t<U>>>>;
    using vec_t              = typename rocblas_dot_vec16<type>::type;
    static constexpr int VEC = rocblas_dot_vec16<type>::VEC; // elements per 16-byte load

    const size_t tid   = size_t(blockIdx.x) * NB + threadIdx.x;
    const size_t gsize = size_t(gridDim.x) * NB;

    for(uint32_t batch = blockIdx.z; batch < batch_count; batch += c_YZ_grid_launch_limit)
    {
        const auto* x0 = load_ptr_batch(xa, batch, offsetx, stridex);

        V sum[UNROLL];
#pragma unroll
        for(int u = 0; u < UNROLL; ++u)
            sum[u] = 0;

        // Realign x by consuming up to VEC - 1 leading elements as scalars (done by
        // the first workgroup below); see rocblas_internal_dot_kernel_vectorize.
        const size_t lead = rocblas_dot_vec16_lead(x0, size_t(n));
        const auto*  x    = x0 + lead;
        const size_t nrem = size_t(n) - lead;

        const size_t nvec = nrem / VEC;
        const vec_t* xv   = reinterpret_cast<const vec_t*>(x);

        size_t i = tid;
        // main loop: UNROLL independent 16-byte loads per array in flight
        for(; i + (UNROLL - 1) * gsize < nvec; i += UNROLL * gsize)
        {
            vec_t a[UNROLL];
#pragma unroll
            for(int u = 0; u < UNROLL; ++u)
                a[u] = rocblas_dot_stream_load<type>(xv + i + u * gsize);
#pragma unroll
            for(int u = 0; u < UNROLL; ++u)
                sum[u] += rocblas_dot_dot<CONJ, V, type>(a[u], a[u]);
        }
        // remainder: fewer than UNROLL vectors left for this lane
        for(; i < nvec; i += gsize)
        {
            vec_t a0 = rocblas_dot_stream_load<type>(xv + i);
            sum[0] += rocblas_dot_dot<CONJ, V, type>(a0, a0);
        }
        // scalar tail: fewer than VEC elements, handled by the first workgroup
        const size_t tail = nrem - nvec * VEC;
        if(blockIdx.x == 0 && threadIdx.x < tail)
        {
            const size_t j = nvec * VEC + threadIdx.x;
            sum[0] += V(x[j]) * V(CONJ ? conj(x[j]) : x[j]);
        }
        // scalar head: the leading elements skipped to realign x, also by the first workgroup
        if(blockIdx.x == 0 && threadIdx.x < lead)
        {
            const size_t j = threadIdx.x;
            sum[0] += V(x0[j]) * V(CONJ ? conj(x0[j]) : x0[j]);
        }

        V total = 0;
#pragma unroll
        for(int u = 0; u < UNROLL; ++u)
            total += sum[u];
        V sum_wg = total;
        if(warpSize == WARP_32)
            sum_wg = rocblas_dot_block_reduce<WARP_32, NB>(sum_wg);
        else
            sum_wg = rocblas_dot_block_reduce<WARP_64, NB>(sum_wg);

        rocblas_dot_save_sum<false>(sum_wg, batch, workspace, out);
    }
}

// Host launch of vectorized kernel for incx = incy = 1
// launchers. Handles any n in a single kernel launch plus one small part2
// reduction. Workspace use (blocks + 1) * batch_count values of V is always a
// subset of what the callers allocate for the generic path, because
// DOT_NB * DOT_NELEM >= ROCBLAS_DOT_NB * WIN for both float and double
// (512*16 vs 512*4 for float, 512*8 vs 512*2 for double).
template <bool CONJ, typename T, typename U, typename V>
rocblas_status rocblas_internal_dot_vectorize_launch(rocblas_handle __restrict__ handle,
                                                     int64_t n,
                                                     const U __restrict__ x,
                                                     rocblas_stride offsetx,
                                                     int64_t        incx,
                                                     rocblas_stride stridex,
                                                     const U __restrict__ y,
                                                     rocblas_stride offsety,
                                                     int64_t        incy,
                                                     rocblas_stride stridey,
                                                     rocblas_int    batch_count,
                                                     T* __restrict__ results,
                                                     V* __restrict__ workspace)
{
    // Tuned on gfx125x (256 CUs) with a parameter sweep over lanes {128..1024},
    // loads in flight {1..8}, workgroups/CU {2..32}, normal vs nontemporal loads,
    // at n = 2^24, 2^26, 2^30 and two allocation footprints. 512 lanes x 2
    // workgroups per CU x 4 loads in flight is within 1-2% of the best at 2^30+
    // and 20-30% ahead of larger grids at 2^24..2^26, where the fewer, fatter
    // workgroups ramp up faster and leave fewer partials.
    using type
        = std::remove_cv_t<std::remove_pointer_t<std::remove_cv_t<std::remove_pointer_t<U>>>>;
    static constexpr int NB     = 512;
    static constexpr int UNROLL = 4;
    static constexpr int NELEM
        = UNROLL * rocblas_dot_vec16<type>::VEC; // elements per lane per iteration
    static constexpr int BLOCKS_PER_CU = 2;
    static constexpr int PART2_WIN     = 4;

    const size_t max_blocks = size_t(handle->device_properties.multiProcessorCount) * BLOCKS_PER_CU;
    const rocblas_int blocks
        = rocblas_int(std::min<size_t>((size_t(n) - 1) / (NB * NELEM) + 1, max_blocks));

    T* output = results;
    if(handle->pointer_mode == rocblas_pointer_mode_host)
    {
        size_t offset = size_t(batch_count) * blocks;
        output        = (T*)(workspace + offset);
    }

    int  batches = handle->getBatchGridDim((int)batch_count);
    dim3 grid(blocks, 1, batches);
    dim3 threads(NB);

    assert(incx == 1);
    assert(incy == 1);
    if(x == y && offsetx == offsety && stridex == stridey)
        ROCBLAS_LAUNCH_KERNEL((rocblas_internal_dot_kernel_vectorize2<NB, UNROLL, CONJ, T, U, V>),
                              grid,
                              threads,
                              0,
                              handle->get_stream(),
                              n,
                              x,
                              offsetx,
                              stridex,
                              batch_count,
                              workspace,
                              output);
    else
        ROCBLAS_LAUNCH_KERNEL((rocblas_internal_dot_kernel_vectorize<NB, UNROLL, CONJ, T, U, V>),
                              grid,
                              threads,
                              0,
                              handle->get_stream(),
                              n,
                              x,
                              offsetx,
                              stridex,
                              y,
                              offsety,
                              stridey,
                              batch_count,
                              workspace,
                              output);

    if(blocks > 1) // if single block first kernel did all work
        ROCBLAS_LAUNCH_KERNEL(
            (rocblas_reduction_kernel_part2<NB, PART2_WIN, rocblas_finalize_identity>),
            dim3(batch_count),
            threads,
            0,
            handle->get_stream(),
            blocks,
            workspace,
            output);

    if(handle->pointer_mode == rocblas_pointer_mode_host)
    {
        RETURN_IF_HIP_ERROR(hipMemcpyAsync(&results[0],
                                           output,
                                           sizeof(T) * batch_count,
                                           hipMemcpyDeviceToHost,
                                           handle->get_stream()));
        RETURN_IF_HIP_ERROR(hipStreamSynchronize(handle->get_stream()));
    }
    return rocblas_status_success;
}

template <typename API_INT,
          bool ONE_BLOCK,
          int  NB,
          int  WIN,
          bool CONJ,
          typename T,
          typename U,
          typename V = T>
ROCBLAS_KERNEL(NB)
rocblas_dot_kernel_magsq(rocblas_int n,
                         const U __restrict__ xa,
                         rocblas_stride shiftx,
                         API_INT        incx,
                         rocblas_stride stridex,
                         rocblas_int    batch_count,
                         V* __restrict__ workspace,
                         T* __restrict__ out)
{
    // Restated per batch sweep; see rocblas_dot_kernel_inc1.
    const int i0    = !ONE_BLOCK ? blockIdx.x * NB + threadIdx.x : threadIdx.x;
    uint32_t  batch = blockIdx.z;

    for(; batch < batch_count; batch += c_YZ_grid_launch_limit)
    {

        const auto* x = load_ptr_batch(xa, batch, shiftx, stridex);

        V sum = 0;

        // sum WIN elements per thread
        int inc = NB * gridDim.x;
        int i   = i0;
        for(int j = 0; j < WIN && i < n; j++, i += inc)
        {
            int64_t idx = i * int64_t(incx);
            sum += V(x[idx]) * V(CONJ ? conj(x[idx]) : x[idx]);
        }
        if(warpSize == WARP_32)
            sum = rocblas_dot_block_reduce<WARP_32, NB>(sum);
        else
            sum = rocblas_dot_block_reduce<WARP_64, NB>(sum);

        rocblas_dot_save_sum<ONE_BLOCK>(sum, batch, workspace, out);
    }
}

template <typename API_INT, int WARP, int NB_Y, bool CONJ, typename V, typename T, typename U>
ROCBLAS_KERNEL(WARP* NB_Y)
rocblas_dot_batched_4_kernel(rocblas_int n,
                             const U __restrict__ xa,
                             rocblas_stride shiftx,
                             API_INT        incx,
                             rocblas_stride stridex,
                             const U __restrict__ ya,
                             rocblas_stride shifty,
                             API_INT        incy,
                             rocblas_stride stridey,
                             rocblas_int    batch_count,
                             T* __restrict__ out)
{

    uint32_t batch = blockIdx.x * NB_Y + threadIdx.y;

    if(batch >= batch_count)
        return;

    const auto* x = load_ptr_batch(xa, batch, shiftx, stridex);
    const auto* y = load_ptr_batch(ya, batch, shifty, stridey);

    V reg_x = V(0), reg_y = V(0), sum = V(0);

    for(int tid = threadIdx.x; tid < n; tid += WARP)
    {
        reg_x = V(CONJ ? conj(x[tid * int64_t(incx)]) : x[tid * int64_t(incx)]);
        reg_y = V(y[tid * int64_t(incy)]);
        sum += reg_x * reg_y;
    }
    __syncthreads();

    sum = rocblas_wavefront_reduce<WARP>(sum); // sum over wavefront

    if(threadIdx.x == 0)
        out[batch] = T(sum);
}

// assume workspace has already been allocated, recommended for repeated calling of dot_strided_batched product
// routine
template <typename API_INT, int NB, bool CONJ, typename T, typename U, typename V>
rocblas_status rocblas_internal_dot_launcher(rocblas_handle __restrict__ handle,
                                             API_INT n,
                                             const U __restrict__ x,
                                             rocblas_stride offsetx,
                                             API_INT        incx,
                                             rocblas_stride stridex,
                                             const U __restrict__ y,
                                             rocblas_stride offsety,
                                             API_INT        incy,
                                             rocblas_stride stridey,
                                             API_INT        batch_count,
                                             T* __restrict__ results,
                                             V* __restrict__ workspace)
{

    // One or two kernels are used to finish the reduction
    // kernel 1 write partial results per thread block in workspace, number of partial results is blocks
    // kernel 2 if blocks > 1 the partial results in workspace are reduced to output

    // Quick return if possible.
    if(n <= 0 || batch_count == 0)
    {
        if(handle->is_device_memory_size_query())
            return rocblas_status_size_unchanged;
        else if(rocblas_pointer_mode_device == handle->pointer_mode && batch_count > 0)
        {
            RETURN_IF_HIP_ERROR(
                hipMemsetAsync(&results[0], 0, batch_count * sizeof(T), handle->get_stream()));
        }
        else
        {
            for(int i = 0; i < batch_count; i++)
            {
                results[i] = T(0);
            }
        }

        return rocblas_status_success;
    }

    // Identifying the precision to have an appropriate optimization
    static constexpr bool is_float  = std::is_same_v<V, float> && std::is_same_v<T, float>;
    static constexpr bool is_double = std::is_same_v<V, double> && std::is_same_v<T, double>;

    // Identifying the architecture to have an appropriate optimization
    int  arch_major = handle->getArchMajor();
    bool is_gfx942  = handle->getArch() == 942 ? true : false;
    // the gfx125x family shares the large-N dot path
    bool is_gfx125x = handle->getArch() == 1250 || handle->getArch() == 1251;

    static constexpr int WIN = rocblas_dot_WIN<T>();

    // in case of negative inc shift pointer to end of data for negative indexing tid*inc
    int64_t shiftx = incx < 0 ? offsetx - int64_t(incx) * (n - 1) : offsetx;
    int64_t shifty = incy < 0 ? offsety - int64_t(incy) * (n - 1) : offsety;

    static constexpr int single_block_threshold = rocblas_dot_one_block_threshold<T>();

    if(n <= 1024 && batch_count >= 256)
    {
        // Optimized kernel for small n and bigger batch_count
        static constexpr int NB_Y = 4;

        dim3 grid((batch_count - 1) / NB_Y + 1);

        T* output = results; // device mode output directly to results
        if(handle->pointer_mode == rocblas_pointer_mode_host)
        {
            size_t offset = size_t(batch_count);
            output        = (T*)(workspace + offset);
        }

        if(handle->getWarpSize() == WARP_32)
        {
            // threadIdx.x all work on same batch index, threadIdx.y used for batch idx selection
            dim3 threads(WARP_32, NB_Y);

            ROCBLAS_LAUNCH_KERNEL((rocblas_dot_batched_4_kernel<API_INT, WARP_32, NB_Y, CONJ, V>),
                                  grid,
                                  threads,
                                  0,
                                  handle->get_stream(),
                                  n,
                                  x,
                                  shiftx,
                                  incx,
                                  stridex,
                                  y,
                                  shifty,
                                  incy,
                                  stridey,
                                  batch_count,
                                  output);
        }
        else
        {
            // threadIdx.x all work on same batch index, threadIdx.y used for batch idx selection
            dim3 threads(WARP_64, NB_Y);

            ROCBLAS_LAUNCH_KERNEL((rocblas_dot_batched_4_kernel<API_INT, WARP_64, NB_Y, CONJ, V>),
                                  grid,
                                  threads,
                                  0,
                                  handle->get_stream(),
                                  n,
                                  x,
                                  shiftx,
                                  incx,
                                  stridex,
                                  y,
                                  shifty,
                                  incy,
                                  stridey,
                                  batch_count,
                                  output);
        }
        if(handle->pointer_mode == rocblas_pointer_mode_host)
        {
            RETURN_IF_HIP_ERROR(hipMemcpyAsync(&results[0],
                                               output,
                                               sizeof(T) * batch_count,
                                               hipMemcpyDeviceToHost,
                                               handle->get_stream()));
            RETURN_IF_HIP_ERROR(hipStreamSynchronize(handle->get_stream()));
        }
    }
    else if(n <= single_block_threshold)
    {
        // we only reduce the block count to 1 so safe to ignore extra workspace allocated in caller

        static constexpr int NB_OB  = 1024;
        static constexpr int WIN_OB = 32; // 32K max n threshold, assert guard below

        rocblas_int blocks = rocblas_reduction_kernel_block_count(n, NB_OB * WIN_OB);
        assert(blocks == 1);
        static constexpr bool ONE_BLOCK = true;

        int batches = handle->getBatchGridDim((int)batch_count);

        dim3 grid(blocks, 1, batches);
        dim3 threads(NB_OB);

        T* output = results; // device mode output directly to results
        if(handle->pointer_mode == rocblas_pointer_mode_host)
        {
            size_t offset = size_t(batch_count) * blocks;
            output        = (T*)(workspace + offset);
        }

        if(x != y || incx != incy || offsetx != offsety || stridex != stridey)
        {
            if(incx == 1 && incy == 1)
            {
                ROCBLAS_LAUNCH_KERNEL(
                    (rocblas_dot_kernel_inc1by2<ONE_BLOCK, NB_OB, WIN_OB, CONJ, T>),
                    grid,
                    threads,
                    0,
                    handle->get_stream(),
                    n,
                    x,
                    shiftx,
                    stridex,
                    y,
                    shifty,
                    stridey,
                    batch_count,
                    workspace,
                    output);
            }
            else
            {
                ROCBLAS_LAUNCH_KERNEL(
                    (rocblas_dot_kernel<API_INT, ONE_BLOCK, NB_OB, WIN_OB, CONJ, T>),
                    grid,
                    threads,
                    0,
                    handle->get_stream(),
                    n,
                    x,
                    shiftx,
                    incx,
                    stridex,
                    y,
                    shifty,
                    incy,
                    stridey,
                    batch_count,
                    workspace,
                    output);
            }
        }
        else // x dot x
        {
            ROCBLAS_LAUNCH_KERNEL(
                (rocblas_dot_kernel_magsq<API_INT, ONE_BLOCK, NB_OB, WIN_OB, CONJ, T>),
                grid,
                threads,
                0,
                handle->get_stream(),
                n,
                x,
                shiftx,
                incx,
                stridex,
                batch_count,
                workspace,
                output);
        }

        if(handle->pointer_mode == rocblas_pointer_mode_host)
        {
            RETURN_IF_HIP_ERROR(hipMemcpyAsync(&results[0],
                                               output,
                                               sizeof(T) * batch_count,
                                               hipMemcpyDeviceToHost,
                                               handle->get_stream()));
            RETURN_IF_HIP_ERROR(hipStreamSynchronize(handle->get_stream()));
        }
    }
    //optimized gfx942 kernel for very large N
    else if(is_gfx942 && (is_float || is_double) && n > sddot_gfx942_lower_threshold
            && (x != y || incx != incy || offsetx != offsety || stridex != stridey))
    {
        static constexpr bool ONE_BLOCK = false;
        static constexpr int  DOT_NB    = 1024;
        static constexpr int  DOT_NELEM = 4;
        rocblas_int           blocks = rocblas_reduction_kernel_block_count(n, DOT_NB * DOT_NELEM);
        T*                    output = results;
        if(handle->pointer_mode == rocblas_pointer_mode_host)
        {
            size_t offset = size_t(batch_count) * blocks;
            output        = (T*)(workspace + offset);
        }

        dim3 grid(blocks, 1, batch_count);
        dim3 threads(DOT_NB);

        ROCBLAS_LAUNCH_KERNEL((rocblas_dot_kernel_gfx942_float_double<API_INT, DOT_NB, T>),
                              grid,
                              threads,
                              0,
                              handle->get_stream(),
                              n,
                              x,
                              shiftx,
                              incx,
                              stridex,
                              y,
                              shifty,
                              incy,
                              stridey,
                              workspace,
                              output);

        ROCBLAS_LAUNCH_KERNEL(
            (rocblas_reduction_kernel_part2<DOT_NB, DOT_NELEM, rocblas_finalize_identity>),
            dim3(batch_count),
            threads,
            0,
            handle->get_stream(),
            blocks,
            workspace,
            output);

        if(handle->pointer_mode == rocblas_pointer_mode_host)
        {
            RETURN_IF_HIP_ERROR(hipMemcpyAsync(&results[0],
                                               output,
                                               sizeof(T) * batch_count,
                                               hipMemcpyDeviceToHost,
                                               handle->get_stream()));
            RETURN_IF_HIP_ERROR(hipStreamSynchronize(handle->get_stream()));
        }
    }
    // optimized gfx125x kernel for very large N: persistent grid-stride workgroups
    // streaming the inputs as 16-byte vectors of the input element type.
    else if(is_gfx125x && incx == 1 && incy == 1 && n > sddot_gfx1250_lower_threshold)
    {
        return rocblas_internal_dot_vectorize_launch<CONJ, T, U, V>(handle,
                                                                    int64_t(n),
                                                                    x,
                                                                    offsetx,
                                                                    int64_t(incx),
                                                                    stridex,
                                                                    y,
                                                                    offsety,
                                                                    int64_t(incy),
                                                                    stridey,
                                                                    batch_count,
                                                                    results,
                                                                    workspace);
    }
    else
    {
        static constexpr bool ONE_BLOCK = false;

        rocblas_int blocks = rocblas_reduction_kernel_block_count(n, NB * WIN);

        int batches = handle->getBatchGridDim((int)batch_count);

        dim3 grid(blocks, 1, batches);
        dim3 threads(NB);

        T* output = results;
        if(handle->pointer_mode == rocblas_pointer_mode_host)
        {
            size_t offset = size_t(batch_count) * blocks;
            output        = (T*)(workspace + offset);
        }

        if(x != y || incx != incy || offsetx != offsety || stridex != stridey)
        {
            if(incx == 1 && incy == 1)
            {
                ROCBLAS_LAUNCH_KERNEL((rocblas_dot_kernel_inc1<ONE_BLOCK, NB, WIN, CONJ, T>),
                                      grid,
                                      threads,
                                      0,
                                      handle->get_stream(),
                                      n,
                                      x,
                                      shiftx,
                                      stridex,
                                      y,
                                      shifty,
                                      stridey,
                                      batch_count,
                                      workspace,
                                      output);
            }
            else
            {
                ROCBLAS_LAUNCH_KERNEL((rocblas_dot_kernel<API_INT, ONE_BLOCK, NB, WIN, CONJ, T>),
                                      grid,
                                      threads,
                                      0,
                                      handle->get_stream(),
                                      n,
                                      x,
                                      shiftx,
                                      incx,
                                      stridex,
                                      y,
                                      shifty,
                                      incy,
                                      stridey,
                                      batch_count,
                                      workspace,
                                      output);
            }
        }
        else // x dot x
        {
            ROCBLAS_LAUNCH_KERNEL((rocblas_dot_kernel_magsq<API_INT, ONE_BLOCK, NB, WIN, CONJ, T>),
                                  grid,
                                  threads,
                                  0,
                                  handle->get_stream(),
                                  n,
                                  x,
                                  shiftx,
                                  incx,
                                  stridex,
                                  batch_count,
                                  workspace,
                                  output);
        }

        if(blocks > 1) // if single block first kernel did all work
            ROCBLAS_LAUNCH_KERNEL(
                (rocblas_reduction_kernel_part2<NB, WIN, rocblas_finalize_identity>),
                dim3(batch_count),
                threads,
                0,
                handle->get_stream(),
                blocks,
                workspace,
                output);

        if(handle->pointer_mode == rocblas_pointer_mode_host)
        {
            RETURN_IF_HIP_ERROR(hipMemcpyAsync(&results[0],
                                               output,
                                               sizeof(T) * batch_count,
                                               hipMemcpyDeviceToHost,
                                               handle->get_stream()));
            RETURN_IF_HIP_ERROR(hipStreamSynchronize(handle->get_stream()));
        }
    }
    return rocblas_status_success;
}

// for ex interface and _64 reuse
#ifdef INST_DOT_EX_LAUNCHER
#error INST_DOT_EX_LAUNCHER already defined
#endif

#define INST_DOT_EX_LAUNCHER(API_INT_, NB_, CONJ_, T_, U_, V_)           \
    template ROCBLAS_INTERNAL_EXPORT_NOINLINE rocblas_status             \
        rocblas_internal_dot_launcher<API_INT_, NB_, CONJ_, T_, U_, V_>( \
            rocblas_handle __restrict__ handle,                          \
            API_INT_ n,                                                  \
            U_ __restrict__ x,                                           \
            rocblas_stride offsetx,                                      \
            API_INT_       incx,                                         \
            rocblas_stride stridex,                                      \
            U_ __restrict__ y,                                           \
            rocblas_stride offsety,                                      \
            API_INT_       incy,                                         \
            rocblas_stride stridey,                                      \
            API_INT_       batch_count,                                  \
            T_* __restrict__ results,                                    \
            V_* __restrict__ workspace);
