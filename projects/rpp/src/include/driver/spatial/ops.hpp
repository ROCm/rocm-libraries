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
 * @file ops.hpp
 * @brief Gaussian-gain ops shared by the HOST and HIP spatial drivers.
 *
 * Derives the Gaussian from the ROI dimensions and per-image parameters.
 * Vignette scales one source by the gain. Non-linear blend uses it to mix two sources.
 */

#ifndef RPP_DRIVER_SPATIAL_OPS_HPP
#define RPP_DRIVER_SPATIAL_OPS_HPP

#include "driver/core/kernel_math.hpp"
#if RPP_BACKEND_HIP
#include "driver/core/hip/vector_math.hpp"
#endif

namespace rpp {

// A spatial op rewrites a group of adjacent pixels held as planar registers, in the working range:
//   op(v, x, y)  with V v[N][C][R]
// v[i][c][k] holds plane c of source i for the Lanes<V>::kWidth pixels from ROI-local
// x + k * kWidth; the result goes in v[0]. V is vfloat8 on HOST and float4 on HIP. x is a multiple
// of the group size: 8 pixels on HIP, at least Op::kGroup on HOST (lanes past the row are
// discarded).
// Ops index v with static_for: a loop variable makes the compilers keep v in memory.
// The ROI centre is truncated to whole pixels.
struct CentreGaussian {
    int cx, cy;
    float k;

    template <typename V>
    RPP_HOST_DEVICE V operator()(V x, int y) const {
        const V dx = x - static_cast<float>(cx);
        const float dy = static_cast<float>(y - cy);
        return wexp((dx * dx + dy * dy) * k);
    }
};

struct Vignette {
    static constexpr int kGroup = 8;
    CentreGaussian gain;

    template <typename V, int C, int R>
    RPP_HOST_DEVICE void operator()(V (&v)[1][C][R], int x, int y) const {
        static_for<R>([&](auto k) {
            const V g = gain(Lanes<V>::x(x + k * Lanes<V>::kWidth), y);
            static_for<C>([&](auto c) { v[0][c][k] = v[0][c][k] * g; });
        });
    }
};

struct VignetteParams {
    const float* intensity;
    RPP_HOST_DEVICE Vignette operator()(int b, int w, int h) const {
        const int cx = w / 2, cy = h / 2;
        const float r = static_cast<float>(cx > cy ? cx : cy);
        // The sole pixel of a 1x1 ROI is at the centre, where the gain is one.
        return {{cx, cy, r == 0 ? 0.0f : -0.25f * intensity[b] / (r * r)}};
    }
};

struct NonLinearBlend {
    static constexpr int kGroup = 8;
    CentreGaussian gain;

    template <typename V, int C, int R>
    RPP_HOST_DEVICE void operator()(V (&v)[2][C][R], int x, int y) const {
        static_for<R>([&](auto k) {
            const V g = gain(Lanes<V>::x(x + k * Lanes<V>::kWidth), y);
            static_for<C>([&](auto c) {
                v[0][c][k] = (v[0][c][k] - v[1][c][k]) * g + v[1][c][k];
            });
        });
    }
};

struct NonLinearBlendParams {
    const float* stdDev;
    RPP_HOST_DEVICE NonLinearBlend operator()(int b, int w, int h) const {
        const float sigma = stdDev[b];
        return {{w / 2, h / 2, -0.5f / (sigma * sigma)}};
    }
};

}  // namespace rpp

#endif  // RPP_DRIVER_SPATIAL_OPS_HPP
