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
 * @file noise_ops.hpp
 * @brief Seeded noise ops shared by the HOST and HIP spatial drivers.
 *
 * Every draw comes from driver/core/rng.hpp at the pixel's ROI-local position.
 */

#ifndef RPP_DRIVER_SPATIAL_NOISE_OPS_HPP
#define RPP_DRIVER_SPATIAL_NOISE_OPS_HPP

#include "driver/core/kernel_math.hpp"
#include "driver/core/pixel_traits.hpp"
#include "driver/core/rng.hpp"
#if RPP_BACKEND_HIP
#include "driver/core/hip/vector_math.hpp"
#endif

namespace rpp {

// Replaces a pixel, all channels together, with the salt or pepper value.
struct SaltAndPepper {
    static constexpr int kGroup = 16;
    RngKey key;
    float noise, salt;  // a draw below salt gives salt, else below noise gives pepper
    float saltValue, pepperValue;

    template <typename V, int C, int R>
    RPP_HOST_DEVICE void operator()(V (&v)[1][C][R], int x, int y) const {
        V u[R];
        rng_uniforms(key, x, y, 0, 0, u);
        for (int k = 0; k < R; k++) {
            const V value =
                vselect_lt(u[k], salt, Lanes<V>::splat(saltValue), Lanes<V>::splat(pepperValue));
            for (int c = 0; c < C; c++) v[0][c][k] = vselect_lt(u[k], noise, value, v[0][c][k]);
        }
    }
};

// scale is the top of the working range, which the salt and pepper values are relative to.
struct SaltAndPepperParams {
    Rpp32u seed;
    float scale;
    const float *noiseProbability, *saltProbability, *saltValue, *pepperValue;

    RPP_HOST_DEVICE SaltAndPepper operator()(int b, int, int) const {
        const float noise = noiseProbability[b];
        return {{seed, static_cast<Rpp32u>(b)},
                noise,
                noise * saltProbability[b],
                saltValue[b] * scale,
                pepperValue[b] * scale};
    }
};

// v + sqrt(v) * (N * stdDev + mean), with v in [0, 1]: darker pixels get less noise. Every channel
// of every pixel takes its own normal. scale is the top of the working range.
struct Gaussian {
    static constexpr int kGroup = 16;
    RngKey key;
    float mean, stdDev, scale;

    template <typename V, int C, int R>
    RPP_HOST_DEVICE void operator()(V (&v)[1][C][R], int x, int y) const {
        for (int c = 0; c < C; c++) {
            V n[R];
            rng_normals(key, x, y, 0, c, n);
            for (int k = 0; k < R; k++) {
                V& p = v[0][c][k];
                p = p + wsqrt(wmax(p, 0.0f) * scale) * (n[k] * stdDev + mean);
            }
        }
    }
};

struct GaussianParams {
    Rpp32u seed;
    float scale;
    const float *mean, *stdDev;

    RPP_HOST_DEVICE Gaussian operator()(int b, int, int) const {
        return {{seed, static_cast<Rpp32u>(b)}, mean[b], stdDev[b], scale};
    }
};

// The voxel form: v + N * stdDev + mean, with v in [0, 1]. z is the ROI-local slice and channel
// the channel of plane 0 of the registers, which the voxel drivers set through at().
struct GaussianAdditive {
    static constexpr int kGroup = 16;
    RngKey key;
    float mean, stdDev, scale;
    int z, channel;

    RPP_HOST_DEVICE GaussianAdditive at(int slice, int c) const {
        return {key, mean, stdDev, scale, slice, c};
    }

    template <typename V, int C, int R>
    RPP_HOST_DEVICE void operator()(V (&v)[1][C][R], int x, int y) const {
        for (int c = 0; c < C; c++) {
            V n[R];
            rng_normals(key, x, y, z, channel + c, n);
            for (int k = 0; k < R; k++) v[0][c][k] = v[0][c][k] + (n[k] * stdDev + mean) * scale;
        }
    }
};

// Voxel F32 data is not limited to [0, 1], so results are stored as they are.
template <>
struct StoresUnclamped<GaussianAdditive> : std::true_type {};

struct GaussianAdditiveParams {
    Rpp32u seed;
    float scale;
    const float *mean, *stdDev;

    RPP_HOST_DEVICE GaussianAdditive operator()(int b) const {
        return {{seed, static_cast<Rpp32u>(b)}, mean[b], stdDev[b], scale, 0, 0};
    }
};

// Poisson(v / factor) * factor with v in [0, 255]; a factor of 0 leaves the pixel as it is. Every
// channel of every pixel takes its own draw.
struct Shot {
    static constexpr int kGroup = 16;
    RngKey key;
    float factor, toPhotons, fromPhotons;  // from the working range to a rate, and back

    template <typename V, int C, int R>
    RPP_HOST_DEVICE void operator()(V (&v)[1][C][R], int x, int y) const {
        if (factor == 0.0f) return;
        for (int c = 0; c < C; c++) {
            V n[R];
            for (int k = 0; k < R; k++) n[k] = wmax(v[0][c][k], 0.0f) * toPhotons;
            rng_poisson(key, x, y, c, n);
            for (int k = 0; k < R; k++) v[0][c][k] = n[k] * fromPhotons;
        }
    }
};

struct ShotParams {
    Rpp32u seed;
    float scale;
    const float* factor;

    RPP_HOST_DEVICE Shot operator()(int b, int, int) const {
        const float f = factor[b];
        return {{seed, static_cast<Rpp32u>(b)},
                f,
                f == 0.0f ? 0.0f : 255.0f / (scale * f),
                f * scale / 255.0f};
    }
};

}  // namespace rpp

#endif  // RPP_DRIVER_SPATIAL_NOISE_OPS_HPP
