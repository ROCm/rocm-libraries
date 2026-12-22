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

#ifndef RPP_TEST_INTERPOLATION_H
#define RPP_TEST_INTERPOLATION_H

#include <rpp/rpp.h>

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <vector>

#include "framework/intensity.hpp"
#include "framework/tensor_setup.hpp"

namespace rpptest {

// Source sampling (nearest / bilinear) shared by the geometric golden models.
//
// Coordinates are absolute within one image-channel plane whose element (0,0) sits at `base`. The
// valid source region is the half-open rectangle [x0,x1) x [y0,y1) (usually the ROI); what
// happens outside it is the caller's Border policy.

// ---- border handling -------------------------------------------------------

// How a sample outside the valid rectangle is resolved. Constant substitutes a fixed value; the
// other four remap the coordinate back inside, so every tap reads real source data.
//
// For valid indices a b c d (extent n = 4), the sequences either side of the rectangle are:
//
//     Constant     VVV|abcd|VVV     (V = the constant)
//     Replicate    aaa|abcd|ddd
//     Wrap         bcd|abcd|abc
//     Reflect      cba|abcd|dcb     the edge sample IS repeated across the boundary
//     Reflect101   dcb|abcd|cba     the edge sample is NOT repeated
//
// The names and semantics match OpenCV's BORDER_CONSTANT / _REPLICATE / _WRAP / _REFLECT /
// _REFLECT_101.
enum class BorderMode { Constant, Replicate, Wrap, Reflect, Reflect101 };

// The border policy for one sampling call. A bare double means Constant with that value.
struct Border {
    BorderMode mode = BorderMode::Constant;
    double value = 0.0;  // read only when mode == Constant

    constexpr Border(double constantValue = 0.0)
        : mode(BorderMode::Constant), value(constantValue) {}
    constexpr Border(BorderMode m, double constantValue = 0.0) : mode(m), value(constantValue) {}
};

// Maps a zero-based index r into [0, n) under the given mode; identity for an r already in range.
// Valid at any distance outside, since a warp can map far beyond the ROI. Not for Constant.
inline int border_index(int r, int n, BorderMode mode) {
    assert(n >= 1 && "border remapping needs a non-empty range");
    switch (mode) {
        case BorderMode::Replicate:
            return r < 0 ? 0 : (r >= n ? n - 1 : r);
        case BorderMode::Wrap:
            return ((r % n) + n) % n;
        case BorderMode::Reflect: {
            // Period 2n: the range followed by its mirror, edge texel included in both halves.
            const int period = 2 * n;
            const int p = ((r % period) + period) % period;
            return p < n ? p : (period - 1 - p);
        }
        case BorderMode::Reflect101: {
            // Period 2n-2: the mirror shares its endpoints with the range, so the edge texel
            // appears once. Degenerate at n == 1, where that period would be zero.
            if (n == 1) return 0;
            const int period = 2 * n - 2;
            const int p = ((r % period) + period) % period;
            return p < n ? p : (period - p);
        }
        case BorderMode::Constant:
            break;
    }
    assert(false && "border_index called for BorderMode::Constant");
    return r;
}

// ---- sampling --------------------------------------------------------------

template <typename T>
inline double src_texel(const T* src, const RpptDesc& d, std::size_t base, int x, int y, int x0,
                        int y0, int x1, int y1, Border border) {
    int sx = x, sy = y;
    if (x < x0 || y < y0 || x >= x1 || y >= y1) {
        if (border.mode == BorderMode::Constant) return border.value;
        // Each axis is resolved independently, as in OpenCV.
        sx = x0 + border_index(x - x0, x1 - x0, border.mode);
        sy = y0 + border_index(y - y0, y1 - y0, border.mode);
    }
    return to_double(
        src[plane_index(d, base, static_cast<std::size_t>(sy), static_cast<std::size_t>(sx))]);
}

// Samples the plane at fractional (x,y) (texel centers at integer coords) using `interp`.
// Interpolation is affine, so it runs directly on stored values with no unit conversion. Only
// NEAREST_NEIGHBOR and BILINEAR are implemented. The border policy applies per tap.
template <typename T>
inline double sample(const T* src, const RpptDesc& d, std::size_t base, double x, double y, int x0,
                     int y0, int x1, int y1, RpptInterpolationType interp, Border border) {
    switch (interp) {
        case NEAREST_NEIGHBOR: {
            const int xi = static_cast<int>(std::floor(x + 0.5));
            const int yi = static_cast<int>(std::floor(y + 0.5));
            return src_texel(src, d, base, xi, yi, x0, y0, x1, y1, border);
        }
        case BILINEAR: {
            const double fx = std::floor(x), fy = std::floor(y);
            const int xa = static_cast<int>(fx), ya = static_cast<int>(fy);
            const double dx = x - fx, dy = y - fy;
            const double v00 = src_texel(src, d, base, xa, ya, x0, y0, x1, y1, border);
            const double v01 = src_texel(src, d, base, xa + 1, ya, x0, y0, x1, y1, border);
            const double v10 = src_texel(src, d, base, xa, ya + 1, x0, y0, x1, y1, border);
            const double v11 = src_texel(src, d, base, xa + 1, ya + 1, x0, y0, x1, y1, border);
            return v00 * (1.0 - dx) * (1.0 - dy) + v01 * dx * (1.0 - dy) + v10 * (1.0 - dx) * dy +
                   v11 * dx * dy;
        }
        default:
            assert(false && "interpolation mode not implemented in the test sampler");
            return border.value;
    }
}

// ---- filtered resampling -----------------------------------------------------

// Weight of a filter at distance x from its centre, in units of the unstretched filter.
inline double filter_weight(RpptInterpolationType interp, double x) {
    const double a = std::fabs(x);
    const auto sinc = [](double t) { return t == 0.0 ? 1.0 : std::sin(M_PI * t) / (M_PI * t); };
    switch (interp) {
        case BICUBIC:  // Catmull-Rom
            if (a < 1.0) return 1.5 * a * a * a - 2.5 * a * a + 1.0;
            if (a < 2.0) return -0.5 * a * a * a + 2.5 * a * a - 4.0 * a + 2.0;
            return 0.0;
        case LANCZOS:  // three lobes
            return a < 3.0 ? sinc(a) * sinc(a / 3.0) : 0.0;
        case GAUSSIAN:
            return std::exp(-4.0 * a * a);
        case TRIANGULAR:
            return std::max(0.0, 1.0 - a);
        default:
            assert(false && "not a filter");
            return 0.0;
    }
}

// The texels one output coordinate averages along an axis, and their normalized weights.
struct FilterTaps {
    int first;
    std::vector<double> weights;
};

// The window [s - radius, s + radius) around coordinate s. scale is source texels per output pixel;
// every filter but bicubic stretches by it when shrinking.
inline FilterTaps filter_taps(RpptInterpolationType interp, double s, double scale) {
    const double support = interp == LANCZOS ? 3.0 : interp == BICUBIC ? 2.0 : 1.0;
    const double stretch = interp == BICUBIC ? 1.0 : std::max(scale, 1.0);
    const double radius = support * stretch;
    constexpr double kEps = 1e-6;  // a texel exactly on the window's edge counts as on it
    FilterTaps taps{static_cast<int>(std::ceil(s - radius - kEps)), {}};
    taps.weights.resize(static_cast<std::size_t>(std::ceil(2.0 * radius - kEps)));
    double sum = 0.0;
    for (std::size_t t = 0; t < taps.weights.size(); ++t)
        sum += taps.weights[t] = filter_weight(interp, (taps.first + double(t) - s) / stretch);
    for (double& w : taps.weights) w /= sum;
    return taps;
}

// Weighted average of the texels under the two axes' taps, edges replicated.
template <typename T>
inline double sample_filtered(const T* src, const RpptDesc& d, std::size_t base,
                              const FilterTaps& tx, const FilterTaps& ty, int x0, int y0, int x1,
                              int y1) {
    double v = 0.0;
    for (std::size_t j = 0; j < ty.weights.size(); ++j)
        for (std::size_t i = 0; i < tx.weights.size(); ++i)
            v += tx.weights[i] * ty.weights[j] *
                 src_texel(src, d, base, tx.first + static_cast<int>(i),
                           ty.first + static_cast<int>(j), x0, y0, x1, y1, BorderMode::Replicate);
    return v;
}

}  // namespace rpptest

#endif  // RPP_TEST_INTERPOLATION_H
