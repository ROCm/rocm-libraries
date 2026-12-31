/*******************************************************************************
 *
 * MIT License
 *
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
 * THE SOFTWARE.
 *
 *******************************************************************************/

// The matrix-core atoms of the KE kernels: one 16 x 16 x K block product per wavefront, by operand
// kind (f16, bf16, f32, f64 operands; f32 accumulation, f64 for f64), chosen when the kernel is
// compiled for a target:
//  - gfx9 (wave64, MFMA): 16x16x16 f16 and bf16, 16x16x4 f32; 16x16x4 f64 from gfx90a on (its
//    result rows interleave differently from f32's); gfx908 has 16x16x8 bf16 in place of
//    16x16x16, and no f64 atom;
//  - gfx11 (wave32, WMMA): 16x16x16 f16 and bf16, every K in each lane, lanes 16-31 repeating
//    lanes 0-15;
//  - gfx12 (wave32, WMMA, not gfx125x): 16x16x16 f16 and bf16, K split over the two half-waves.
// Atom<Kind>::kAvailable is false on the other targets and kinds, where the kernels use FMAs.
//
// Each atom describes where its operands and result live: lane `l`, element `j` of the A
// fragment is A[aRow(l, j)][aK(l, j)] (row: M), of the B fragment B[bK(l, j)][bCol(l, j)]
// (column: N), and of the accumulator D[dRow(l, j)][dCol(l, j)]. A lane's fragment elements are
// consecutive along K (aK(l, j) = aK(l, 0) + j), of type Elem.

#ifndef HIPTENSOR_BACKENDS_KE_DEVICE_KE_MMA_HPP
#define HIPTENSOR_BACKENDS_KE_DEVICE_KE_MMA_HPP

#include "ke_rtc.hpp"

#include "ke_types.hpp"

namespace hiptensor
{
    namespace ke
    {
        namespace mma
        {
            // Operand kinds (the host's GettKind).
            enum Kind : int
            {
                F16  = 0,
                BF16 = 1,
                F32  = 2,
                F64  = 3,
            };

#if defined(__gfx90a__) || defined(__gfx942__) || defined(__gfx950__)
#define HIPTENSOR_KE_MFMA 1
#define HIPTENSOR_KE_MFMA_BF16 1
#define HIPTENSOR_KE_MFMA_F64 1
#elif defined(__gfx908__)
#define HIPTENSOR_KE_MFMA 1
#define HIPTENSOR_KE_MFMA_BF16_8 1
#elif defined(__GFX11__)
#define HIPTENSOR_KE_WMMA11 1
#elif defined(__GFX12__) && !defined(__gfx1250__) && !defined(__gfx1251__)
#define HIPTENSOR_KE_WMMA12 1
#endif

            template <typename T, int N>
            using vec = T __attribute__((ext_vector_type(N)));

            // No atom: the kernels take their FMA path.
            template <int K>
            struct Atom
            {
                static constexpr bool kAvailable = false;
                static constexpr int  kWave      = 64;
                static constexpr int  kK         = 1;
                using Elem                       = float;
            };

#if defined(HIPTENSOR_KE_MFMA)
            // MFMA 16x16x16 (f16, bf16): 4 K values per lane, K-block lane / 16.
            template <typename In, typename Frag>
            struct Mfma16
            {
                static constexpr bool kAvailable = true;
                static constexpr int  kWave      = 64;
                static constexpr int  kK         = 16;
                static constexpr int  kAElems    = 4;
                static constexpr int  kDElems    = 4;
                using Elem                       = In;
                using AccT                       = float;
                using AFrag                      = Frag;
                using DFrag                      = vec<float, 4>;
                __device__ static int aRow(int l, int)
                {
                    return l % 16;
                }
                __device__ static int aK(int l, int j)
                {
                    return 4 * (l / 16) + j;
                }
                __device__ static int dRow(int l, int j)
                {
                    return 4 * (l / 16) + j;
                }
                __device__ static int dCol(int l, int)
                {
                    return l % 16;
                }
            };

            template <>
            struct Atom<F16> : Mfma16<_Float16, vec<_Float16, 4>>
            {
                __device__ static auto in(float x)
                {
                    return static_cast<_Float16>(x);
                }
                __device__ static DFrag mma(AFrag a, AFrag b, DFrag c)
                {
                    return __builtin_amdgcn_mfma_f32_16x16x16f16(a, b, c, 0, 0, 0);
                }
            };

#if defined(HIPTENSOR_KE_MFMA_BF16_8)
            // MFMA 16x16x8 bf16 (gfx908, without the 16x16x16 one): 2 K values per lane,
            // K-block lane / 16.
            template <>
            struct Atom<BF16>
            {
                static constexpr bool kAvailable = true;
                static constexpr int  kWave      = 64;
                static constexpr int  kK         = 8;
                static constexpr int  kAElems    = 2;
                static constexpr int  kDElems    = 4;
                using Elem                       = short;
                using AccT                       = float;
                using AFrag                      = vec<short, 2>;
                using DFrag                      = vec<float, 4>;
                __device__ static int aRow(int l, int)
                {
                    return l % 16;
                }
                __device__ static int aK(int l, int j)
                {
                    return 2 * (l / 16) + j;
                }
                __device__ static int dRow(int l, int j)
                {
                    return 4 * (l / 16) + j;
                }
                __device__ static int dCol(int l, int)
                {
                    return l % 16;
                }
                __device__ static short in(float x)
                {
                    return static_cast<short>(floatToBf16Bits(x));
                }
                __device__ static DFrag mma(AFrag a, AFrag b, DFrag c)
                {
                    return __builtin_amdgcn_mfma_f32_16x16x8bf16(a, b, c, 0, 0, 0);
                }
            };
#endif

#if defined(HIPTENSOR_KE_MFMA_BF16)
            template <>
            struct Atom<BF16> : Mfma16<short, vec<short, 4>>
            {
                __device__ static short in(float x)
                {
                    return static_cast<short>(floatToBf16Bits(x));
                }
                __device__ static DFrag mma(AFrag a, AFrag b, DFrag c)
                {
                    return __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a, b, c, 0, 0, 0);
                }
            };
#endif

            // MFMA 16x16x4 (f32, f64): one K value per lane, K = lane / 16.
            template <typename T>
            struct Mfma4
            {
                static constexpr bool kAvailable = true;
                static constexpr int  kWave      = 64;
                static constexpr int  kK         = 4;
                static constexpr int  kAElems    = 1;
                static constexpr int  kDElems    = 4;
                using Elem                       = T;
                using AccT                       = T;
                using AFrag                      = T;
                using DFrag                      = vec<T, 4>;
                __device__ static T in(T x)
                {
                    return x;
                }
                __device__ static int aRow(int l, int)
                {
                    return l % 16;
                }
                __device__ static int aK(int l, int)
                {
                    return l / 16;
                }
                __device__ static int dRow(int l, int j)
                {
                    return 4 * (l / 16) + j;
                }
                __device__ static int dCol(int l, int)
                {
                    return l % 16;
                }
            };

            template <>
            struct Atom<F32> : Mfma4<float>
            {
                __device__ static DFrag mma(AFrag a, AFrag b, DFrag c)
                {
                    return __builtin_amdgcn_mfma_f32_16x16x4f32(a, b, c, 0, 0, 0);
                }
            };

#if defined(HIPTENSOR_KE_MFMA_F64)
            template <>
            struct Atom<F64> : Mfma4<double>
            {
                // unlike f32, the four result registers interleave the rows of the half-waves'
                // groups: register j of lane l holds row l / 16 + 4 j
                __device__ static int dRow(int l, int j)
                {
                    return l / 16 + 4 * j;
                }
                __device__ static DFrag mma(AFrag a, AFrag b, DFrag c)
                {
                    return __builtin_amdgcn_mfma_f64_16x16x4f64(a, b, c, 0, 0, 0);
                }
            };
#endif
#endif // HIPTENSOR_KE_MFMA

#if defined(HIPTENSOR_KE_WMMA11) || defined(HIPTENSOR_KE_WMMA12)
            // WMMA 16x16x16 (wave32, f32 accumulator of 8 values per lane).
            template <typename In, int N>
            struct Wmma
            {
                static constexpr bool kAvailable = true;
                static constexpr int  kWave      = 32;
                static constexpr int  kK         = 16;
                static constexpr int  kAElems    = N;
                static constexpr int  kDElems    = 8;
                using Elem                       = In;
                using AccT                       = float;
                using AFrag                      = vec<In, N>;
                using DFrag                      = vec<float, 8>;
                __device__ static int aRow(int l, int)
                {
                    return l % 16;
                }
#if defined(HIPTENSOR_KE_WMMA11)
                // every K in each lane (lanes 16-31 repeat lanes 0-15); D rows interleave the
                // half-waves
                __device__ static int aK(int, int j)
                {
                    return j;
                }
                __device__ static int dRow(int l, int j)
                {
                    return 2 * j + l / 16;
                }
#else
                // K split over the half-waves; D rows too
                __device__ static int aK(int l, int j)
                {
                    return 8 * (l / 16) + j;
                }
                __device__ static int dRow(int l, int j)
                {
                    return 8 * (l / 16) + j;
                }
#endif
                __device__ static int dCol(int l, int)
                {
                    return l % 16;
                }
            };

#if defined(HIPTENSOR_KE_WMMA11)
            template <>
            struct Atom<F16> : Wmma<_Float16, 16>
            {
                __device__ static _Float16 in(float x)
                {
                    return static_cast<_Float16>(x);
                }
                __device__ static DFrag mma(AFrag a, AFrag b, DFrag c)
                {
                    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
                }
            };
            template <>
            struct Atom<BF16> : Wmma<short, 16>
            {
                __device__ static short in(float x)
                {
                    return static_cast<short>(floatToBf16Bits(x));
                }
                __device__ static DFrag mma(AFrag a, AFrag b, DFrag c)
                {
                    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c);
                }
            };
#else
            template <>
            struct Atom<F16> : Wmma<_Float16, 8>
            {
                __device__ static _Float16 in(float x)
                {
                    return static_cast<_Float16>(x);
                }
                __device__ static DFrag mma(AFrag a, AFrag b, DFrag c)
                {
                    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
                }
            };
            template <>
            struct Atom<BF16> : Wmma<short, 8>
            {
                __device__ static short in(float x)
                {
                    return static_cast<short>(floatToBf16Bits(x));
                }
                __device__ static DFrag mma(AFrag a, AFrag b, DFrag c)
                {
                    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c);
                }
            };
#endif
#endif // WMMA
        } // namespace mma
    } // namespace ke
} // namespace hiptensor

#endif // HIPTENSOR_BACKENDS_KE_DEVICE_KE_MMA_HPP
