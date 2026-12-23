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
 * @brief Coordinates, output sizes and filters shared by the resize operators on HOST and HIP.
 *
 * Maps output pixels to source coordinates with pixel centres aligned, and defines the filters
 * that widen as an image shrinks.
 */

#ifndef RPP_DRIVER_RESAMPLE_OPS_HPP
#define RPP_DRIVER_RESAMPLE_OPS_HPP

#include "driver/core/normalize_ops.hpp"
#include "driver/sampler/ops.hpp"

#if RPP_BACKEND_HIP
#include <hip/hip_runtime.h>
#endif

// A resize treats each axis on its own: output index i of d samples a ROI of n texels at
// (i + 0.5) * n / d - 0.5. Both backends build on that, the HOST driver from a table per axis and
// the HIP drivers from a map evaluated per thread.

namespace rpp {

// The source coordinate of each output index along one axis, or of its mirror image.
struct ScaleAxis {
    float n, inv2d;
    int d;
    bool mirror;

    RPP_HOST_DEVICE static ScaleAxis make(int n, int d, bool mirror = false) {
        return {static_cast<float>(n), 1.0f / static_cast<float>(2 * d), d, mirror};
    }

    // (2i + 1) * n / 2d. The correction step makes the quotient exact wherever it is a whole
    // number, so nearest neighbour picks the right texel at ties.
    RPP_HOST_DEVICE float edge(int i) const {
        const float num = static_cast<float>(2 * (mirror ? d - 1 - i : i) + 1) * n;
        const float q = num * inv2d;
        return fmaf(fmaf(-q, static_cast<float>(2 * d), num), inv2d, q);
    }
    RPP_HOST_DEVICE float operator()(int i) const {
        return edge(i) - 0.5f;
    }
    // Source texels per output pixel.
    RPP_HOST_DEVICE float ratio() const {
        return n / static_cast<float>(d);
    }
};

// ScaleAxis for one image, in double precision for building tables.
struct ScaleAxisHost {
    int n, d;
    bool mirror = false;
    double operator()(int i) const {
        return (2.0 * (mirror ? d - 1 - i : i) + 1.0) * n / (2.0 * d) - 0.5;
    }
    double ratio() const {
        return static_cast<double>(n) / d;
    }
};

// The output size of each image: the caller's, limited to the destination tensor.
struct SizeExtent {
    const RpptImagePatch* sizes;
    int maxW, maxH;
    RPP_HOST_DEVICE int w(int b) const {
        return sizes[b].width < static_cast<Rpp32u>(maxW) ? static_cast<int>(sizes[b].width) : maxW;
    }
    RPP_HOST_DEVICE int h(int b) const {
        return sizes[b].height < static_cast<Rpp32u>(maxH) ? static_cast<int>(sizes[b].height)
                                                           : maxH;
    }
#if RPP_BACKEND_HIP
    __device__ int2 operator()(int b, int2) const {
        return {w(b), h(b)};
    }
#endif
};

inline SizeExtent size_extent(const RpptImagePatch* sizes, RpptDescPtr dstDesc) {
    return {sizes, static_cast<int>(dstDesc->w), static_cast<int>(dstDesc->h)};
}

// mean and stdDev per image and channel, as resize_mirror_normalize takes them; means are scaled by
// meanScale, the intensity_scale of the source type.
struct StandardizeParams {
    const Rpp32f* mean;
    const Rpp32f* stdDev;
    int channels;
    float meanScale;
    RPP_HOST_DEVICE NormalizeValue operator()(int b) const {
        NormalizeValue v{};
        for (int c = 0; c < channels; c++) {
            const int i = b * channels + c;
            v.scale[c] = 1.0f / stdDev[i];
            v.bias[c] = -mean[i] * meanScale * v.scale[c];
        }
        return v;
    }
};

// Two independent axes as an inverse map for the sampler.
template <typename Axis>
struct AxesMap {
    static constexpr bool kVector = false;
    Axis x, y;
    RPP_HOST_DEVICE void operator()(int i, int j, float& sx, float& sy) const {
        sx = x(i);
        sy = y(j);
    }
};

// Scales the ROI of each image to its output size, flipped left to right where mirror is set. A
// null mirror flips nothing.
struct ScaleMaps {
    SizeExtent size;
    const Rpp32u* mirror;
    RPP_HOST_DEVICE AxesMap<ScaleAxis> operator()(int b, RoiXywh r) const {
        return {ScaleAxis::make(r.w, size.w(b), mirror && mirror[b]),
                ScaleAxis::make(r.h, size.h(b))};
    }
};

// Pixelate is a bilinear resize to a few blocks, then a nearest-neighbour resize back. An output
// pixel copies one block, and a block is one bilinear sample, so both steps are one map.

// Blocks along an axis of n texels.
RPP_HOST_DEVICE inline int pixelate_blocks(int n, float percentage) {
    const int blocks = static_cast<int>(n * (100.0f - percentage) / 100.0f);
    return blocks > 1 ? blocks : 1;
}

struct PixelateAxis {
    ScaleAxis up, down;
    RPP_HOST_DEVICE static PixelateAxis make(int n, float percentage) {
        const int blocks = pixelate_blocks(n, percentage);
        return {ScaleAxis::make(blocks, n), ScaleAxis::make(n, blocks)};
    }
    RPP_HOST_DEVICE float operator()(int i) const {
        return down(static_cast<int>(up.edge(i)));
    }
};

struct PixelateMaps {
    float percentage;
    RPP_HOST_DEVICE AxesMap<PixelateAxis> operator()(int, RoiXywh r) const {
        return {PixelateAxis::make(r.w, percentage), PixelateAxis::make(r.h, percentage)};
    }
};

// Filters that average every texel an output pixel covers: the support is radius() texels each
// side of the centre, stretched by the ratio when the image shrinks. The weights of an output
// pixel are normalized by their sum.
struct ScaledFilter {
    RpptInterpolationType type;

    static bool supports(RpptInterpolationType t) {
        return t == RpptInterpolationType::LANCZOS || t == RpptInterpolationType::GAUSSIAN ||
               t == RpptInterpolationType::TRIANGULAR;
    }
    RPP_HOST_DEVICE float radius() const {
        return type == RpptInterpolationType::LANCZOS ? 3.0f : 1.0f;
    }
    RPP_HOST_DEVICE static float sinc(float x) {
        x *= 3.14159265358979f;
        return wabs(x) < 1e-5f ? 1.0f : sinf(x) / x;
    }
    RPP_HOST_DEVICE float operator()(float x) const {
        switch (type) {
            case RpptInterpolationType::LANCZOS:
                return wabs(x) >= 3.0f ? 0.0f : sinc(x) * sinc(x * (1.0f / 3.0f));
            case RpptInterpolationType::GAUSSIAN:
                return expf(-4.0f * x * x);
            default:
                return wmax(1.0f - wabs(x), 0.0f);
        }
    }
};

// The taps of a ScaledFilter along one axis. kSlack absorbs rounding, so that a texel lying exactly
// on the edge of the support is a tap on both backends.
struct FilterWindow {
    static constexpr float kSlack = 1e-3f;
    float radius, scale;
    int taps;
    RPP_HOST_DEVICE static FilterWindow make(const ScaledFilter& filter, float ratio) {
        const float stretch = wmax(ratio, 1.0f), radius = filter.radius() * stretch;
        return {radius, 1.0f / stretch, static_cast<int>(ceilf(2.0f * radius - kSlack))};
    }
    // The first tap for a source coordinate s.
    RPP_HOST_DEVICE int first(float s) const {
        return static_cast<int>(ceilf(s - radius - kSlack));
    }
};

}  // namespace rpp

#endif  // RPP_DRIVER_RESAMPLE_OPS_HPP
