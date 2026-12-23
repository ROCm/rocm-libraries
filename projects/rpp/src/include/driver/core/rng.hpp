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
 * @brief Counter-based random numbers for HOST and HIP kernels.
 *
 * Philox4x32 (Salmon et al., SC11). There is no generator state: a value depends only on the seed,
 * the image, the position and the channel, so results do not depend on the backend, the layout,
 * the strides or the thread count. core/cpu/rng.hpp has the HOST block form.
 */

#ifndef RPP_DRIVER_CORE_RNG_HPP
#define RPP_DRIVER_CORE_RNG_HPP

#include "rppdefs.h"  // RPP_HOST_DEVICE

#if RPP_BACKEND_HIP
#include <hip/hip_runtime.h>
#endif

namespace rpp {

inline constexpr int kPhiloxRounds = 7;
inline constexpr Rpp32u kPhiloxM0 = 0xD2511F53u, kPhiloxM1 = 0xCD9E8D57u;
inline constexpr Rpp32u kPhiloxW0 = 0x9E3779B9u, kPhiloxW1 = 0xBB67AE85u;

// The key of one image's stream. A block has the counter (x >> 2, y, z, channel) and its word
// x & 3 belongs to pixel x, so four adjacent pixels share one block. Changing this mapping
// changes the output of every seeded op.
struct RngKey {
    Rpp32u seed, image;
};

struct RngBlock {
    Rpp32u w[4];
};

template <int Rounds = kPhiloxRounds>
RPP_HOST_DEVICE inline RngBlock philox4x32(RngBlock c, Rpp32u k0, Rpp32u k1) {
#pragma unroll
    for (int i = 0; i < Rounds; i++) {
        const unsigned long long p0 = static_cast<unsigned long long>(kPhiloxM0) * c.w[0];
        const unsigned long long p1 = static_cast<unsigned long long>(kPhiloxM1) * c.w[2];
        c = {{static_cast<Rpp32u>(p1 >> 32) ^ c.w[1] ^ k0, static_cast<Rpp32u>(p1),
              static_cast<Rpp32u>(p0 >> 32) ^ c.w[3] ^ k1, static_cast<Rpp32u>(p0)}};
        k0 += kPhiloxW0;
        k1 += kPhiloxW1;
    }
    return c;
}

// The top 24 bits of a word as a float in [0, 1).
RPP_HOST_DEVICE inline float rng_uniform(Rpp32u w) {
    return static_cast<float>(w >> 8) * 0x1p-24f;
}

// Poisson counts come from inverting one uniform below this rate, and from one rounded,
// skew-corrected normal from it up. The normals use their own counter stream, so they do not repeat
// the words that neighbouring pixels take as uniforms.
inline constexpr float kPoissonNormalAbove = 4.0f;
inline constexpr int kPoissonNormalStream = 16;
// The inversion stops past the rate once a term is this small, or at the largest count.
inline constexpr float kPoissonTailTerm = 1e-8f;
inline constexpr int kPoissonMaxCount = 63;

#if RPP_BACKEND_HIP
// Uniforms of the 8 pixels from x, a multiple of 4: u[k] holds pixels x + 4k to x + 4k + 3.
RPP_HOST_DEVICE inline void rng_uniforms(RngKey key, int x, int y, int z, int c, float4 (&u)[2]) {
#pragma unroll
    for (int k = 0; k < 2; k++) {
        const RngBlock b = philox4x32({{static_cast<Rpp32u>(x / 4 + k), static_cast<Rpp32u>(y),
                                        static_cast<Rpp32u>(z), static_cast<Rpp32u>(c)}},
                                      key.seed, key.image);
        u[k] = make_float4(rng_uniform(b.w[0]), rng_uniform(b.w[1]), rng_uniform(b.w[2]),
                           rng_uniform(b.w[3]));
    }
}

// Standard normals of the same 8 pixels, by Box-Muller on word pairs: pixels 2i and 2i + 1 of a
// block take the cosine and sine of words 2i (radius) and 2i + 1 (angle).
RPP_HOST_DEVICE inline void rng_normals(RngKey key, int x, int y, int z, int c, float4 (&n)[2]) {
#pragma unroll
    for (int k = 0; k < 2; k++) {
        const RngBlock b = philox4x32({{static_cast<Rpp32u>(x / 4 + k), static_cast<Rpp32u>(y),
                                        static_cast<Rpp32u>(z), static_cast<Rpp32u>(c)}},
                                      key.seed, key.image);
        float v[4];
#pragma unroll
        for (int i = 0; i < 2; i++) {
            // The radius uniform is in (0, 1], so its log is finite.
            const float radius = sqrtf(-2.0f * logf(rng_uniform(b.w[2 * i]) + 0x1p-24f));
            float sine, cosine;
            sincosf(6.28318530718f * rng_uniform(b.w[2 * i + 1]), &sine, &cosine);
            v[2 * i] = radius * cosine;
            v[2 * i + 1] = radius * sine;
        }
        n[k] = make_float4(v[0], v[1], v[2], v[3]);
    }
}

// Replaces the rates of the same 8 pixels with Poisson counts. The pixels invert in one loop, which
// shares the division and overlaps their sums.
RPP_HOST_DEVICE inline void rng_poisson(RngKey key, int x, int y, int c, float4 (&rate)[2]) {
    float r[8] = {rate[0].x, rate[0].y, rate[0].z, rate[0].w,
                  rate[1].x, rate[1].y, rate[1].z, rate[1].w};
    float low = r[0], high = r[0];
#pragma unroll
    for (int i = 1; i < 8; i++) {
        low = fminf(low, r[i]);
        high = fmaxf(high, r[i]);
    }
    float count[8] = {};
    if (low < kPoissonNormalAbove) {
        float4 u[2];
        rng_uniforms(key, x, y, 0, c, u);
        const float draw[8] = {u[0].x, u[0].y, u[0].z, u[0].w, u[1].x, u[1].y, u[1].z, u[1].w};
        float term[8], cdf[8];
        bool active[8], any = false;
#pragma unroll
        for (int i = 0; i < 8; i++) {
            term[i] = expf(-fminf(r[i], kPoissonNormalAbove));
            cdf[i] = term[i];
            active[i] = r[i] < kPoissonNormalAbove && draw[i] > cdf[i];
            any |= active[i];
        }
        for (int k = 1; any && k <= kPoissonMaxCount; k++) {
            const float inverse = 1.0f / k;
            any = false;
#pragma unroll
            for (int i = 0; i < 8; i++) {
                count[i] += active[i] ? 1.0f : 0.0f;
                term[i] *= r[i] * inverse;
                cdf[i] += term[i];
                active[i] &= (term[i] >= kPoissonTailTerm || k < r[i]) && draw[i] > cdf[i];
                any |= active[i];
            }
        }
    }
    if (high >= kPoissonNormalAbove) {
        float4 n[2];
        rng_normals(key, x, y, 0, c + kPoissonNormalStream, n);
        const float z[8] = {n[0].x, n[0].y, n[0].z, n[0].w, n[1].x, n[1].y, n[1].z, n[1].w};
#pragma unroll
        for (int i = 0; i < 8; i++)
            if (r[i] >= kPoissonNormalAbove)
                count[i] = fmaxf(
                    floorf(r[i] + sqrtf(r[i]) * z[i] + (z[i] * z[i] - 1.0f) * (1.0f / 6.0f) + 0.5f),
                    0.0f);
    }
    rate[0] = make_float4(count[0], count[1], count[2], count[3]);
    rate[1] = make_float4(count[4], count[5], count[6], count[7]);
}
#endif

}  // namespace rpp

#endif  // RPP_DRIVER_CORE_RNG_HPP
