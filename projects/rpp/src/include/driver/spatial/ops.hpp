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
 * @brief Position-dependent ops shared by the HOST and HIP spatial drivers.
 *
 * Vignette scales one source by a Gaussian gain and non-linear blend uses it to mix two sources.
 * Gridmask blacks out a rotated grid of squares, fog blends a mask over the image, spatter
 * blends a colour through one and rain blends in a layer of drops.
 */

#ifndef RPP_DRIVER_SPATIAL_OPS_HPP
#define RPP_DRIVER_SPATIAL_OPS_HPP

#include <cmath>
#include <vector>

#include "driver/core/kernel_math.hpp"
#include "driver/core/pixel_traits.hpp"
#include "driver/core/rng.hpp"
#include "driver/core/roi.hpp"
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
            static_for<C>([&](auto c) { v[0][c][k] = (v[0][c][k] - v[1][c][k]) * g + v[1][c][k]; });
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

// Blacks out the pixels whose grid coordinates both fall in the first `ratio` of their tile: the
// ROI-local position rotated, then shifted, in tile units.
struct Gridmask {
    static constexpr int kGroup = 8;
    float cosine, sine;  // of the grid angle, over the tile width
    float tx, ty;        // the translation, in tiles
    float ratio;         // black square width over tile width

    template <typename V, int C, int R>
    RPP_HOST_DEVICE void operator()(V (&v)[1][C][R], int x, int y) const {
        const float rowX = -tx + y * -sine, rowY = -ty + y * cosine;
        const V zero = Lanes<V>::splat(0.0f);
        static_for<R>([&](auto k) {
            const V col = Lanes<V>::x(x + k * Lanes<V>::kWidth);
            const V gx = col * cosine + rowX, gy = col * sine + rowY;
            const V fx = gx - wfloor(gx), fy = gy - wfloor(gy);
            static_for<C>([&](auto c) {
                const V p = v[0][c][k];
                v[0][c][k] = vselect_lt(fx, ratio, vselect_lt(fy, ratio, zero, p), p);
            });
        });
    }
};

// Kept pixels are copies, so float values outside [0, 1] stay as they are.
template <>
struct StoresUnclamped<Gridmask> : std::true_type {};

// Every image takes the same grid.
struct GridmaskParams {
    Gridmask op;
    RPP_HOST_DEVICE Gridmask operator()(int, int, int) const {
        return op;
    }
};

inline GridmaskParams gridmask_params(Rpp32u tileWidth, float ratio, float angle,
                                      RpptUintVector2D translate) {
    const float inverse = 1.0f / static_cast<float>(tileWidth);
    return {{std::cos(angle) * inverse, std::sin(angle) * inverse, translate.x * inverse,
             translate.y * inverse, ratio}};
}

// A single-channel width x height mask under the image. ROI pixel (x, y) takes the mask value
// nearest to ((x + ox + 0.5) * sx, (y + oy + 0.5) * sy), clamped to the mask.
struct MaskSampler {
    const float* data;
    int width, height;
    float sx, sy;
    int ox, oy;

    // The values of the Lanes<V>::kWidth pixels from (x, y).
    template <typename V>
    RPP_HOST_DEVICE V at(int x, int y) const {
        int row = static_cast<int>((y + oy + 0.5f) * sy);
        row = row < height - 1 ? row : height - 1;
        const V col = (Lanes<V>::x(x + ox) + 0.5f) * sx;
        return load_at(data + row * width, wmin(col, width - 1.0f));
    }
};

// A random offset per image that keeps a w x h window inside spanW x spanH.
RPP_HOST_DEVICE inline void random_offset(Rpp32u seed, int b, int w, int h, int spanW, int spanH,
                                          int& ox, int& oy) {
    const RngBlock r = philox4x32({{0, 0, 0, 0}}, seed, static_cast<Rpp32u>(b));
    ox = spanW > w ? static_cast<int>(r.w[0] % static_cast<Rpp32u>(spanW - w + 1)) : 0;
    oy = spanH > h ? static_cast<int>(r.w[1] % static_cast<Rpp32u>(spanH - h + 1)) : 0;
}

// Lifts colour pixels towards grey, then blends them towards the fog's intensity mask by its alpha
// mask plus alphaOffset.
struct Fog {
    static constexpr int kGroup = 8;
    MaskSampler alpha, intensity;
    float alphaOffset, grey;
    float scale;  // from the intensity mask's 0-255 units to the working range

    template <typename V, int C, int R>
    RPP_HOST_DEVICE void operator()(V (&v)[1][C][R], int x, int y) const {
        static_for<R>([&](auto k) {
            const int px = x + k * Lanes<V>::kWidth;
            const V a = wmin(wmax(alpha.template at<V>(px, y) + alphaOffset, 0.0f), 1.0f);
            const V fog = intensity.template at<V>(px, y) * scale;
            if constexpr (C == 3) {
                const V lift =
                    (v[0][0][k] * 0.299f + v[0][1][k] * 0.587f + v[0][2][k] * 0.114f) * grey;
                static_for<C>([&](auto c) { v[0][c][k] = v[0][c][k] * (1.0f - grey) + lift; });
            }
            static_for<C>([&](auto c) { v[0][c][k] = v[0][c][k] + (fog - v[0][c][k]) * a; });
        });
    }
};

// The masks, alpha then intensity, are stretched over the whole image; each image takes them at a
// random offset of up to the image size less its ROI.
struct FogParams {
    static constexpr int kMaskW = 1920, kMaskH = 1080;
    const float* masks;
    const float* intensity;  // per image
    const float* grey;       // per image
    Rpp32u seed;
    int imageW, imageH;
    float scale;

    RPP_HOST_DEVICE Fog operator()(int b, int w, int h) const {
        int ox, oy;
        random_offset(seed, b, w, h, imageW, imageH, ox, oy);
        const float sx = static_cast<float>(kMaskW) / imageW;
        const float sy = static_cast<float>(kMaskH) / imageH;
        const MaskSampler alpha{masks, kMaskW, kMaskH, sx, sy, ox, oy};
        MaskSampler fog = alpha;
        fog.data += kMaskW * kMaskH;
        return {alpha, fog, intensity[b], grey[b], scale};
    }
};

// Blends a colour over the image: inverse scales the pixel, mask weights the colour.
struct Spatter {
    static constexpr int kGroup = 8;
    MaskSampler mask, inverse;
    float color[3];  // in the working range

    template <typename V, int C, int R>
    RPP_HOST_DEVICE void operator()(V (&v)[1][C][R], int x, int y) const {
        static_for<R>([&](auto k) {
            const int px = x + k * Lanes<V>::kWidth;
            const V m = mask.template at<V>(px, y), keep = inverse.template at<V>(px, y);
            static_for<C>([&](auto c) { v[0][c][k] = v[0][c][k] * keep + m * color[c]; });
        });
    }
};

// Each image takes the baked masks at a random offset. Its ROI must fit them.
struct SpatterParams {
    static constexpr int kMaskW = 1920, kMaskH = 1080;
    const float* mask;
    const float* inverse;
    float color[3];
    Rpp32u seed;

    RPP_HOST_DEVICE Spatter operator()(int b, int w, int h) const {
        int ox, oy;
        random_offset(seed, b, w, h, kMaskW, kMaskH, ox, oy);
        const MaskSampler m{mask, kMaskW, kMaskH, 1.0f, 1.0f, ox, oy};
        MaskSampler keep = m;
        keep.data = inverse;
        return {m, keep, {color[0], color[1], color[2]}};
    }
};

// scale takes the colour from 0-255 to the working range. A 1-channel image takes its mean.
inline SpatterParams spatter_params(const float* mask, const float* inverse, RpptRGB color,
                                    int channels, float scale, Rpp32u seed) {
    float r = color.R, g = color.G, b = color.B;
    if (channels == 1) r = g = b = (r + g + b) / 3.0f;
    return {mask, inverse, {r * scale, g * scale, b * scale}, seed};
}

// Whether the ROI of every one of the n images fits the spatter masks; roi is in host memory.
inline bool spatter_rois_fit(const RpptROI* roi, RpptRoiType roiType, int n, int width,
                             int height) {
    for (int b = 0; b < n; b++) {
        const RoiRect r = roi_rect(roi, b, roiType, width, height);
        if (r.w > SpatterParams::kMaskW || r.h > SpatterParams::kMaskH) return false;
    }
    return true;
}

// Blends a layer of drops, the size of the image and read at ROI-local positions, over the image.
struct Rain {
    static constexpr int kGroup = 8;
    MaskSampler layer;  // in the working range, 0 where no drop fell
    float alpha;

    template <typename V, int C, int R>
    RPP_HOST_DEVICE void operator()(V (&v)[1][C][R], int x, int y) const {
        static_for<R>([&](auto k) {
            const V drop = layer.template at<V>(x + k * Lanes<V>::kWidth, y);
            static_for<C>([&](auto c) { v[0][c][k] = v[0][c][k] + (drop - v[0][c][k]) * alpha; });
        });
    }
};

struct RainParams {
    const float* layer;
    int width, height;
    const float* alpha;  // per image

    RPP_HOST_DEVICE Rain operator()(int b, int, int) const {
        return {{layer, width, height, 1.0f, 1.0f, 0, 0}, alpha[b]};
    }
};

// A width x height layer with slanted drops of dropWidth x dropHeight pixels of value `value`,
// covering about percentage * 0.4% of the pixels per pixel of a drop. Drops start where the whole
// slant fits, when it can, and are clipped to the layer.
inline std::vector<float> rain_layer(int width, int height, float percentage, Rpp32u dropWidth,
                                     Rpp32u dropHeight, float slantDegrees, float value,
                                     Rpp32u seed) {
    std::vector<float> layer(static_cast<std::size_t>(width) * height, 0.0f);
    if (dropWidth == 0 || dropHeight == 0) return layer;
    const Rpp32u drops = static_cast<Rpp32u>(percentage * 0.004f * height * width);
    const float slant = std::sin(slantDegrees * 0.01745329252f) * dropHeight;
    const float step = slant / dropHeight;

    int xLow = slant < 0 ? static_cast<int>(std::ceil(wmin(-slant, static_cast<float>(width)))) : 0;
    const float xRoom = width - std::fabs(slant);
    Rpp32u xCount = xRoom >= 1.0f ? static_cast<Rpp32u>(xRoom) : 0;
    if (xCount == 0) {
        xLow = 0;
        xCount = width;
    }
    const Rpp32u yCount = dropHeight < static_cast<Rpp32u>(height) ? height - dropHeight : height;
    const int rows = dropHeight < static_cast<Rpp32u>(height) ? dropHeight : height;

    for (Rpp32u i = 0; i < drops; i++) {
        const RngBlock r = philox4x32({{i, 0, 0, 0}}, seed, 0);
        const int xStart = xLow + static_cast<int>(r.w[0] % xCount);
        const int yStart = static_cast<int>(r.w[1] % yCount);
        for (int j = 0; j < rows && yStart + j < height; j++) {
            const long long x = xStart + static_cast<long long>(std::floor(j * step));
            const long long x0 = x > 0 ? x : 0;
            const long long x1 = x + dropWidth < width ? x + dropWidth : width;
            float* row = layer.data() + static_cast<std::size_t>(yStart + j) * width;
            for (long long k = x0; k < x1; k++) row[k] = value;
        }
    }
    return layer;
}

}  // namespace rpp

#endif  // RPP_DRIVER_SPATIAL_OPS_HPP
