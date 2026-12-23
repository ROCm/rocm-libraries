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
 * @brief Gaussian gain and value operations shared by the HOST and HIP spatial drivers.
 *
 * Derives the Gaussian from the ROI dimensions and per-image parameters.
 * Vignette scales one source by the gain. Non-linear blend uses it to mix two sources.
 */

#ifndef RPP_DRIVER_SPATIAL_OPS_HPP
#define RPP_DRIVER_SPATIAL_OPS_HPP

#include "driver/core/kernel_math.hpp"

namespace rpp {

// A spatial op supplies a gain at ROI-local (x, y) and applies it to each channel.
// HOST evaluates the same expression on float tails and on eight adjacent x coordinates.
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
    CentreGaussian gain;

    template <typename V>
    RPP_HOST_DEVICE V operator()(V v, V g) const {
        return v * g;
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
    CentreGaussian gain;

    template <typename V>
    RPP_HOST_DEVICE V operator()(V a, V b, V g) const {
        return (a - b) * g + b;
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
