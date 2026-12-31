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
 * @brief Inverse coordinate maps and interpolation rules for HOST and HIP samplers.
 *
 * Maps output pixels to ROI-local source coordinates and defines how nearest-neighbour, bilinear
 * and bicubic interpolation select and weight samples.
 */

#ifndef RPP_DRIVER_SAMPLER_OPS_HPP
#define RPP_DRIVER_SAMPLER_OPS_HPP

#include <type_traits>
#include <utility>

#include "driver/core/border.hpp"
#include "driver/core/pixel_traits.hpp"
#include "driver/core/rng.hpp"

// Policies and inverse maps shared by the HOST and HIP sampler drivers. Interpolation and border
// handling are independent: an interpolation policy picks taps and weights along one axis, a border
// policy says what an index outside the ROI reads. V is float, or a vector of lanes (vfloat8) whose
// overloads are found by ADL.

namespace rpp {

// Interpolation policies: a coordinate s (texel centres at integers) reads kTaps texels from
// first(s), weighted by weights(s - first(s)). kFirst is how far the first tap lies from the texel
// s falls in.
struct NearestInterp {
    static constexpr RpptInterpolationType kType = RpptInterpolationType::NEAREST_NEIGHBOR;
    static constexpr int kTaps = 1, kFirst = 0;
    template <typename V>
    RPP_HOST_DEVICE static V first(V s) {
        return wfloor(s + 0.5f);
    }
    template <typename V>
    RPP_HOST_DEVICE static void weights(V, V (&)[1]) {}
};

struct BilinearInterp {
    static constexpr RpptInterpolationType kType = RpptInterpolationType::BILINEAR;
    static constexpr int kTaps = 2, kFirst = 0;
    template <typename V>
    RPP_HOST_DEVICE static V first(V s) {
        return wfloor(s);
    }
    template <typename V>
    RPP_HOST_DEVICE static void weights(V f, V (&w)[2]) {
        w[0] = 1.0f - f;
        w[1] = f;
    }
};

// Catmull-Rom cubic (a = -0.5).
struct CubicInterp {
    static constexpr RpptInterpolationType kType = RpptInterpolationType::BICUBIC;
    static constexpr int kTaps = 4, kFirst = -1;
    template <typename V>
    RPP_HOST_DEVICE static V first(V s) {
        return wfloor(s) - 1.0f;
    }
    template <typename V>
    RPP_HOST_DEVICE static void weights(V t, V (&w)[4]) {
        const V f = t - 1.0f, g = 1.0f - f;
        w[0] = f * g * g * -0.5f;
        w[1] = f * f * (f * 1.5f - 2.5f) + 1.0f;
        w[2] = g * g * (g * 1.5f - 2.5f) + 1.0f;
        w[3] = g * f * f * -0.5f;
    }
};

// One axis of a sample: the first tap and its weights, for a coordinate s along n texels. Clamping
// s keeps the taps of far (or NaN) coordinates within kTaps of the ROI, and does not change the
// result since every tap it moves already read the border.
template <typename Interp, BorderMode B, typename V>
struct AxisTaps {
    V first;
    V w[Interp::kTaps];
    RPP_HOST_DEVICE AxisTaps(V s, int n) {
        constexpr float kLo = -(Interp::kTaps + Interp::kFirst), kHi = -Interp::kFirst;
        s = wmin(wmax(BorderPolicy<B>::fold(s, n), kLo), static_cast<float>(n) + kHi);
        first = Interp::first(s);
        Interp::weights(s - first, w);
    }
};

// Calls fn(Interp{}) with the one of Interps that a runtime interpolation type names. An executor
// lists the policies its op supports, and only those are compiled for it.
template <typename... Interps, typename Fn>
RppStatus with_interp(RpptInterpolationType interp, const Fn& fn) {
    RppStatus status = RPP_ERROR_NOT_IMPLEMENTED;
    (void)((interp == Interps::kType && (status = fn(Interps{}), true)) || ...);
    return status;
}

// The value op of a plain sample: stored clamped to the destination's value range.
struct SampleValue {
    template <typename V>
    RPP_HOST_DEVICE V operator()(V x, int) const {
        return x;
    }
};
template <>
struct ReturnsInputUnchanged<SampleValue> : std::true_type {};

// Inverse maps. makeMap(b, roi) gives image b's map; map(x, y, sx, sy) gives the ROI-local source
// coordinate of the output pixels (x .. x + lanes - 1, y), counted from the dst origin. A map with
// kVector false is evaluated one lane at a time. A map with row(y) gives a map for row y alone,
// with what depends only on y worked out once.

template <typename Map, typename = void>
struct has_row : std::false_type {};
template <typename Map>
struct has_row<Map, std::void_t<decltype(std::declval<const Map&>().row(0))>> : std::true_type {};

template <typename Map>
RPP_HOST_DEVICE auto map_row(const Map& map, int y) {
    if constexpr (has_row<Map>::value)
        return map.row(y);
    else
        return map;
}

// 2x3 matrix about the ROI centre (half extents truncated).
struct AffineMap {
    static constexpr bool kVector = true;
    float m[6];
    float cx, cy;
    template <typename V>
    RPP_HOST_DEVICE void operator()(int x, int y, V& sx, V& sy) const {
        const V dx = Lanes<V>::x(x) - cx;
        const float dy = static_cast<float>(y) - cy;
        sx = dx * m[0] + (m[1] * dy + m[2] + cx);
        sy = dx * m[3] + (m[4] * dy + m[5] + cy);
    }
};

struct AffineMaps {
    const Rpp32f* affine;
    RPP_HOST_DEVICE AffineMap operator()(int b, RoiXywh r) const {
        const Rpp32f* m = affine + 6 * b;
        return {{m[0], m[1], m[2], m[3], m[4], m[5]},
                static_cast<float>(r.w / 2),
                static_cast<float>(r.h / 2)};
    }
};

// 3x3 matrix about the ROI centre.
struct PerspectiveMap {
    static constexpr bool kVector = true;
    float m[9];
    float cx, cy;
    template <typename V>
    RPP_HOST_DEVICE void operator()(int x, int y, V& sx, V& sy) const {
        const V dx = Lanes<V>::x(x) - cx;
        const float dy = static_cast<float>(y) - cy;
        const V w = dx * m[6] + (m[7] * dy + m[8]);
        sx = (dx * m[0] + (m[1] * dy + m[2])) / w + cx;
        sy = (dx * m[3] + (m[4] * dy + m[5])) / w + cy;
    }
};

struct PerspectiveMaps {
    const Rpp32f* perspective;
    RPP_HOST_DEVICE PerspectiveMap operator()(int b, RoiXywh r) const {
        PerspectiveMap map;
        for (int i = 0; i < 9; i++) map.m[i] = perspective[9 * b + i];
        map.cx = static_cast<float>(r.w / 2);
        map.cy = static_cast<float>(r.h / 2);
        return map;
    }
};

// Absolute source coordinates read from per-image row and column tables.
struct RemapMap {
    static constexpr bool kVector = true;
    const Rpp32f* row;
    const Rpp32f* col;
    Rpp32u hStride;
    float x0, y0;
    template <typename V>
    RPP_HOST_DEVICE void operator()(int x, int y, V& sx, V& sy) const {
        sx = Lanes<V>::load(col + y * hStride + x) - x0;
        sy = Lanes<V>::load(row + y * hStride + x) - y0;
    }
};

struct RemapMaps {
    const Rpp32f* row;
    const Rpp32f* col;
    Rpp32u nStride, hStride;
    RPP_HOST_DEVICE RemapMap operator()(int b, RoiXywh r) const {
        return {row + b * nStride, col + b * nStride, hStride, static_cast<float>(r.x0),
                static_cast<float>(r.y0)};
    }
};

// Each output pixel reads the source at its own position moved by a random offset in a window of
// kernelSize pixels. A pixel takes one uniform per axis, from streams 0 and 1.
struct JitterMap {
    static constexpr bool kVector = true;
    RngKey key;
    float size, bound;  // the window and how far it reaches back

    RPP_HOST_DEVICE void shift(int x, int y, float ux, float uy, float& sx, float& sy) const {
        sx = static_cast<float>(x) + floorf(ux * size) - bound;
        sy = static_cast<float>(y) + floorf(uy * size) - bound;
    }
    RPP_HOST_DEVICE void operator()(int x, int y, float& sx, float& sy) const {
        const Rpp32u block = static_cast<Rpp32u>(x / 4), row = static_cast<Rpp32u>(y);
        const RngBlock ux = philox4x32({{block, row, 0, 0}}, key.seed, key.image);
        const RngBlock uy = philox4x32({{block, row, 0, 1}}, key.seed, key.image);
        shift(x, y, rng_uniform(ux.w[x & 3]), rng_uniform(uy.w[x & 3]), sx, sy);
    }
    // HOST lanes. x is a multiple of 4, and the generator fills 16 pixels, of which 8 are used.
    template <typename V>
    void operator()(int x, int y, V& sx, V& sy) const {
        V ux[2], uy[2];
        rng_uniforms(key, x, y, 0, 0, ux);
        rng_uniforms(key, x, y, 0, 1, uy);
        sx = Lanes<V>::x(x) + wfloor(ux[0] * size) - bound;
        sy = wfloor(uy[0] * size) + (static_cast<float>(y) - bound);
    }
};

struct JitterMaps {
    Rpp32u seed;
    const Rpp32u* kernelSize;
    RPP_HOST_DEVICE JitterMap operator()(int b, RoiXywh) const {
        const Rpp32u size = kernelSize[b];
        return {{seed, static_cast<Rpp32u>(b)},
                static_cast<float>(size),
                static_cast<float>((size - 1) / 2)};
    }
};

// Fast inverse square root with one Newton step, as the fisheye radius has always used.
RPP_HOST_DEVICE inline float fisheye_inverse_sqrt(float x) {
    const float xHalf = 0.5f * x;
    int i;
    __builtin_memcpy(&i, &x, sizeof(i));
    i = 0x5f3759df - (i >> 1);
    __builtin_memcpy(&x, &i, sizeof(x));
    return x * (1.5f - xHalf * x * x);
}

// Radial magnification about the ROI centre; outside the unit disc samples the border.
struct FisheyeMap {
    static constexpr bool kVector = false;
    int w, h;
    RPP_HOST_DEVICE void operator()(int x, int y, float& sx, float& sy) const {
        const float nx = static_cast<float>(2.0 * x / w - 1.0);
        const float ny = static_cast<float>(2.0 * y / h - 1.0);
        const float radius = 1.0f / fisheye_inverse_sqrt(nx * nx + ny * ny);
        if (!(radius >= 0.0f && radius <= 1.0f)) {
            sx = sy = -1e6f;
            return;
        }
        const float rSrc = (radius + 1.0f - sqrtf(1.0f - radius * radius)) * 0.5f;
        const float theta = atan2f(ny, nx);
        sx = (rSrc * cosf(theta) + 1.0f) * w * 0.5f;
        sy = (rSrc * sinf(theta) + 1.0f) * h * 0.5f;
    }
};

struct FisheyeMaps {
    RPP_HOST_DEVICE FisheyeMap operator()(int, RoiXywh r) const {
        return {r.w, r.h};
    }
};

// Water for one row: the x displacement is fixed.
struct WaterRowMap {
    static constexpr bool kVector = true;
    float shiftX, amplitudeY, frequencyY, phaseY;
    template <typename V>
    RPP_HOST_DEVICE void operator()(int x, int y, V& sx, V& sy) const {
        const V fx = Lanes<V>::x(x);
        sx = fx + shiftX;
        sy = wcos(fx * frequencyY + phaseY) * amplitudeY + static_cast<float>(y);
    }
};

// Sine displacement along x driven by y, cosine along y driven by x.
struct WaterMap {
    static constexpr bool kVector = true;
    float amplitudeX, amplitudeY, frequencyX, frequencyY, phaseX, phaseY;
    RPP_HOST_DEVICE WaterRowMap row(int y) const {
        return {amplitudeX * sinf(frequencyX * y + phaseX), amplitudeY, frequencyY, phaseY};
    }
    template <typename V>
    RPP_HOST_DEVICE void operator()(int x, int y, V& sx, V& sy) const {
        row(y)(x, y, sx, sy);
    }
};

struct WaterMaps {
    const Rpp32f *amplitudeX, *amplitudeY, *frequencyX, *frequencyY, *phaseX, *phaseY;
    RPP_HOST_DEVICE WaterMap operator()(int b, RoiXywh) const {
        return {amplitudeX[b], amplitudeY[b], frequencyX[b], frequencyY[b], phaseX[b], phaseY[b]};
    }
};

}  // namespace rpp

#endif  // RPP_DRIVER_SAMPLER_OPS_HPP
