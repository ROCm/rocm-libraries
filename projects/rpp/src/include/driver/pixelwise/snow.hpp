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
 * @file snow.hpp
 * @brief The snow op, shared by the HOST and HIP pixelwise and pointwise drivers.
 */

#ifndef RPP_DRIVER_PIXELWISE_SNOW_HPP
#define RPP_DRIVER_PIXELWISE_SNOW_HPP

#include "driver/core/kernel_math.hpp"
#if RPP_BACKEND_HIP
#include "driver/core/hip/vector_math.hpp"
#endif

namespace rpp {

// x where d >= 0, else y.
template <typename V>
RPP_FORCE_INLINE V snow_if_ge0(V d, V x, V y) {
    return vselect_lt(d, 0.0f, y, x);
}

// Brightens pixels whose HSL lightness is at or below a threshold, leaving sky blues as they are.
// A 1-channel pixel is its own lightness.
struct Snow {
    static constexpr float kDarkLimit = 0.39215686f;  // dark mode lifts lightness up to here
    float brightness, threshold;                      // threshold is in lightness units
    bool darkMode;
    float toUnit, fromUnit;  // between the working range and [0, 1]

    template <typename V>
    RPP_FORCE_INLINE V lift_dark(V l) const {
        if (!darkMode) return l;
        return snow_if_ge0(kDarkLimit - l, l * (2.5f - l * (1.5f / kDarkLimit)), l);
    }

    template <typename V>
    RPP_FORCE_INLINE V brighten(V l) const {
        return snow_if_ge0(threshold - l, l * brightness, l);
    }

    template <typename V>
    RPP_HOST_DEVICE V operator()(V x) const {
        return brighten(lift_dark(x * toUnit)) * fromUnit;
    }

    template <typename V>
    RPP_HOST_DEVICE void operator()(V& r, V& g, V& b) const {
        const V zero = Lanes<V>::splat(0.0f), one = Lanes<V>::splat(1.0f);
        const V rf = r * toUnit, gf = g * toUnit, bf = b * toUnit;

        // RGB to HSL
        const V rgMax = snow_if_ge0(rf - gf, rf, gf), rgMin = snow_if_ge0(gf - rf, rf, gf);
        const V cmax = snow_if_ge0(rgMax - bf, rgMax, bf);
        const V cmin = snow_if_ge0(bf - rgMin, rgMin, bf);
        const V delta = cmax - cmin, sum = cmax + cmin;
        const V negDelta = 0.0f - delta;  // >= 0 for a grey pixel, whose hue and saturation are 0
        const V divisor = snow_if_ge0(negDelta, one, delta);
        V l = sum * 0.5f;
        const V satDivisor = snow_if_ge0(0.5f - l, sum, 2.0f - sum);
        const V s = snow_if_ge0(negDelta, zero, delta / snow_if_ge0(negDelta, one, satDivisor));
        const V hueR = (gf - bf) / divisor, hueG = (bf - rf) / divisor + 2.0f;
        const V hueB = (rf - gf) / divisor + 4.0f;
        V h = snow_if_ge0(rf - cmax, hueR, snow_if_ge0(gf - cmax, hueG, hueB)) * (1.0f / 6.0f);
        h = snow_if_ge0(negDelta, zero, h);
        h = snow_if_ge0(h, h, h + 1.0f);

        l = lift_dark(l);
        const V snowed = brighten(l);
        // Blue hues that are saturated and light enough are sky, and keep their lightness.
        l = snow_if_ge0(
            h - 0.514f,
            snow_if_ge0(0.63f - h,
                        snow_if_ge0(s - 0.196f, snow_if_ge0(l - 0.196f, l, snowed), snowed),
                        snowed),
            snowed);

        // HSL to RGB: the fully saturated colour of hue h, then saturation and lightness.
        constexpr float kThird = 1.0f / 3.0f, kTwoThirds = 2.0f / 3.0f;
        const auto sector = [&](V low, V mid, V high) {
            const V x = snow_if_ge0(h - kThird, snow_if_ge0(h - kTwoThirds, high, mid), low);
            return snow_if_ge0(1.0f - x, x, one);
        };
        const V red = sector((kThird - h) * 6.0f, zero, (h - kTwoThirds) * 6.0f);
        const V green = sector(h * 6.0f, (kTwoThirds - h) * 6.0f, zero);
        const V blue = sector(zero, (h - kThird) * 6.0f, (1.0f - h) * 6.0f);
        const auto toRgb = [&](V hue) {
            const V c = 2.0f * s * hue + (1.0f - s);
            return snow_if_ge0(l - 0.5f, (1.0f - l) * c + (2.0f * l - 1.0f), l * c) * fromUnit;
        };
        r = toRgb(red);
        g = toRgb(green);
        b = toRgb(blue);
    }
};

// scale is the top of the working range.
struct SnowParams {
    const float *brightness, *threshold;
    const int* darkMode;
    float scale;

    RPP_HOST_DEVICE Snow operator()(int b) const {
        return {brightness[b], fmaf(threshold[b], 0.5f, 0.333333333f), darkMode[b] == 1,
                1.0f / scale, scale};
    }
};

}  // namespace rpp

#endif  // RPP_DRIVER_PIXELWISE_SNOW_HPP
