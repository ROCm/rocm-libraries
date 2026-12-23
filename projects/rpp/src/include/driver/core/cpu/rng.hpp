/*
MIT License

Copyright (c) 2026 Advanced Micro Devices, Inc.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
*/

/**
 * @file rng.hpp
 * @brief Philox blocks four at a time for HOST kernels, matching driver/core/rng.hpp.
 */

#ifndef RPP_DRIVER_CORE_CPU_RNG_HPP
#define RPP_DRIVER_CORE_CPU_RNG_HPP

#include "driver/core/cpu/vector_math.hpp"
#include "driver/core/rng.hpp"
#include "rpp_cpu_simd_math.hpp"

namespace rpp {

// The words of the 16 * Chains pixels from x, a multiple of 4, in pixel order: w[k] holds pixels
// x + 8k to x + 8k + 7. One chain is four blocks, one per 64-bit lane with the counter word in its
// low half; the high halves hold leftovers that _mm256_mul_epu32 ignores and the final blend
// drops. Rounds of different chains overlap, which hides the multiply latency.
template <int Chains>
inline void rng_words(RngKey key, int x, int y, int z, int c, __m256i (&w)[2 * Chains]) {
    __m256i c0[Chains], c1[Chains], c2[Chains], c3[Chains];
#pragma unroll
    for (int j = 0; j < Chains; j++) {
        c0[j] = _mm256_add_epi64(_mm256_set1_epi64x(x / 4 + 4 * j), _mm256_setr_epi64x(0, 1, 2, 3));
        c1[j] = _mm256_set1_epi64x(y);
        c2[j] = _mm256_set1_epi64x(z);
        c3[j] = _mm256_set1_epi64x(c);
    }
    const __m256i m0 = _mm256_set1_epi64x(kPhiloxM0), m1 = _mm256_set1_epi64x(kPhiloxM1);
    Rpp32u k0 = key.seed, k1 = key.image;
#pragma unroll
    for (int i = 0; i < kPhiloxRounds; i++) {
        const __m256i key0 = _mm256_set1_epi64x(k0), key1 = _mm256_set1_epi64x(k1);
#pragma unroll
        for (int j = 0; j < Chains; j++) {
            const __m256i p0 = _mm256_mul_epu32(c0[j], m0), p1 = _mm256_mul_epu32(c2[j], m1);
            c0[j] = _mm256_xor_si256(_mm256_xor_si256(_mm256_srli_epi64(p1, 32), c1[j]), key0);
            c2[j] = _mm256_xor_si256(_mm256_xor_si256(_mm256_srli_epi64(p0, 32), c3[j]), key1);
            c1[j] = p1;
            c3[j] = p0;
        }
        k0 += kPhiloxW0;
        k1 += kPhiloxW1;
    }
    // Words (0, 1) and (2, 3) of each block, then regrouped into pixel order.
#pragma unroll
    for (int j = 0; j < Chains; j++) {
        const __m256i w01 = _mm256_blend_epi32(c0[j], _mm256_slli_epi64(c1[j], 32), 0xAA);
        const __m256i w23 = _mm256_blend_epi32(c2[j], _mm256_slli_epi64(c3[j], 32), 0xAA);
        const __m256i even = _mm256_unpacklo_epi64(w01, w23), odd = _mm256_unpackhi_epi64(w01, w23);
        w[2 * j] = _mm256_permute2x128_si256(even, odd, 0x20);
        w[2 * j + 1] = _mm256_permute2x128_si256(even, odd, 0x31);
    }
}

// Uniforms of the 8 * R pixels from x, a multiple of 4: u[k] holds pixels x + 8k to x + 8k + 7.
template <int R>
inline void rng_uniforms(RngKey key, int x, int y, int z, int c, vfloat8 (&u)[R]) {
    static_assert(R % 2 == 0, "a chain covers 16 pixels");
    __m256i w[R];
    rng_words<R / 2>(key, x, y, z, c, w);
    for (int k = 0; k < R; k++)
        u[k] = {_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_srli_epi32(w[k], 8)),
                              _mm256_set1_ps(0x1p-24f))};
}

// Standard normals of the 8 * R pixels from x, matching the float4 form in driver/core/rng.hpp.
// One log and sincos over 8 word pairs covers 16 pixels.
template <int R>
inline void rng_normals(RngKey key, int x, int y, int z, int c, vfloat8 (&n)[R]) {
    static_assert(R % 2 == 0, "a chain covers 16 pixels");
    __m256i w[R];
    rng_words<R / 2>(key, x, y, z, c, w);
    const __m256 scale = _mm256_set1_ps(0x1p-24f);
    for (int k = 0; k < R; k += 2) {
        const __m256 a = _mm256_castsi256_ps(w[k]), b = _mm256_castsi256_ps(w[k + 1]);
        auto uniform = [&](__m256 v) {
            return _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_srli_epi32(_mm256_castps_si256(v), 8)),
                                 scale);
        };
        // The even words of both registers, then the odd ones.
        const __m256 u1 = uniform(_mm256_shuffle_ps(a, b, _MM_SHUFFLE(2, 0, 2, 0)));
        const __m256 u2 = uniform(_mm256_shuffle_ps(a, b, _MM_SHUFFLE(3, 1, 3, 1)));
        const __m256 radius =
            _mm256_sqrt_ps(_mm256_mul_ps(_mm256_set1_ps(-2.0f), log_ps(_mm256_add_ps(u1, scale))));
        __m256 sine, cosine;
        sincos_ps(_mm256_mul_ps(u2, _mm256_set1_ps(6.28318530718f)), &sine, &cosine);
        cosine = _mm256_mul_ps(cosine, radius);
        sine = _mm256_mul_ps(sine, radius);
        n[k] = {_mm256_unpacklo_ps(cosine, sine)};
        n[k + 1] = {_mm256_unpackhi_ps(cosine, sine)};
    }
}

// e^x for x in [-kPoissonNormalAbove, 0], by the Cephes polynomial.
inline __m256 rng_exp_ps(__m256 x) {
    const __m256 n = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(1.44269504089f)),
                                     _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    x = _mm256_fnmadd_ps(n, _mm256_set1_ps(0.693359375f), x);
    x = _mm256_fnmadd_ps(n, _mm256_set1_ps(-2.12194440e-4f), x);
    __m256 y = _mm256_set1_ps(1.9875691500e-4f);
    for (float a : {1.3981999507e-3f, 8.3334519073e-3f, 4.1665795894e-2f, 1.6666665459e-1f,
                    5.0000001201e-1f, 1.0f, 1.0f})
        y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(a));
    const __m256i exponent = _mm256_add_epi32(_mm256_cvtps_epi32(n), _mm256_set1_epi32(127));
    return _mm256_mul_ps(y, _mm256_castsi256_ps(_mm256_slli_epi32(exponent, 23)));
}

// Replaces the rates of the 8 * R pixels from x with Poisson counts, as the float4 form in
// driver/core/rng.hpp does. The registers advance together, which hides the latency of the sums.
template <int R>
inline void rng_poisson(RngKey key, int x, int y, int c, vfloat8 (&rate)[R]) {
    const __m256 limit = _mm256_set1_ps(kPoissonNormalAbove);
    __m256 small[R];
    int anySmall = 0, allSmall = 0xFF;
    for (int k = 0; k < R; k++) {
        small[k] = _mm256_cmp_ps(rate[k].v, limit, _CMP_LT_OQ);
        const int mask = _mm256_movemask_ps(small[k]);
        anySmall |= mask;
        allSmall &= mask;
    }
    __m256 count[R];
    for (int k = 0; k < R; k++) count[k] = _mm256_setzero_ps();
    if (anySmall) {
        vfloat8 u[R];
        rng_uniforms(key, x, y, 0, c, u);
        __m256 term[R], cdf[R], active[R];
        int any = 0;
        for (int k = 0; k < R; k++) {
            // Lanes above the limit are masked off, so their terms do not matter.
            term[k] =
                rng_exp_ps(_mm256_sub_ps(_mm256_setzero_ps(), _mm256_min_ps(rate[k].v, limit)));
            cdf[k] = term[k];
            active[k] = _mm256_and_ps(small[k], _mm256_cmp_ps(u[k].v, cdf[k], _CMP_GT_OQ));
            any |= _mm256_movemask_ps(active[k]);
        }
        for (int i = 1; any && i <= kPoissonMaxCount; i++) {
            const __m256 inverse = _mm256_set1_ps(1.0f / i), index = _mm256_set1_ps(i);
            any = 0;
            for (int k = 0; k < R; k++) {
                count[k] = _mm256_add_ps(count[k], _mm256_and_ps(active[k], _mm256_set1_ps(1.0f)));
                term[k] = _mm256_mul_ps(term[k], _mm256_mul_ps(rate[k].v, inverse));
                cdf[k] = _mm256_add_ps(cdf[k], term[k]);
                const __m256 more = _mm256_or_ps(
                    _mm256_cmp_ps(term[k], _mm256_set1_ps(kPoissonTailTerm), _CMP_GE_OQ),
                    _mm256_cmp_ps(index, rate[k].v, _CMP_LT_OQ));
                active[k] = _mm256_and_ps(
                    active[k], _mm256_and_ps(more, _mm256_cmp_ps(u[k].v, cdf[k], _CMP_GT_OQ)));
                any |= _mm256_movemask_ps(active[k]);
            }
        }
    }
    if (allSmall != 0xFF) {
        vfloat8 n[R];
        rng_normals(key, x, y, 0, c + kPoissonNormalStream, n);
        for (int k = 0; k < R; k++) {
            const __m256 skew = _mm256_mul_ps(_mm256_fmsub_ps(n[k].v, n[k].v, _mm256_set1_ps(1.0f)),
                                              _mm256_set1_ps(1.0f / 6.0f));
            const __m256 value =
                _mm256_add_ps(_mm256_fmadd_ps(_mm256_sqrt_ps(rate[k].v), n[k].v, rate[k].v), skew);
            const __m256 rounded = _mm256_max_ps(
                _mm256_floor_ps(_mm256_add_ps(value, _mm256_set1_ps(0.5f))), _mm256_setzero_ps());
            count[k] = _mm256_blendv_ps(rounded, count[k], small[k]);
        }
    }
    for (int k = 0; k < R; k++) rate[k] = {count[k]};
}

}  // namespace rpp

#endif  // RPP_DRIVER_CORE_CPU_RNG_HPP
