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
 * @file cpu_axis_taps.hpp
 * @brief Tap tables for separable resampling on HOST.
 *
 * Works out which source texels each output row or column reads, and their weights, for any
 * interpolation and border policy.
 */

#ifndef RPP_DRIVER_RESAMPLE_CPU_AXIS_TAPS_HPP
#define RPP_DRIVER_RESAMPLE_CPU_AXIS_TAPS_HPP

#include <algorithm>
#include <cmath>
#include <vector>

#include "driver/resample/ops.hpp"

namespace rpp {

// The taps of every output index along one axis: output i is the sum over t in [0, taps) of
// weight(i, t) * texel(first[i] + t). Every tap lies inside the ROI, so a driver needs no border
// handling. Entries are padded to a multiple of kLanes by repeating the last output, and weights
// are stored a lane block at a time: kLanes outputs of tap 0, then of tap 1, and so on.
struct AxisTaps8 {
    static constexpr int kLanes = 8;
    int size = 0, taps = 0;
    std::vector<int> first;
    std::vector<float> weights;

    int padded() const {
        return (size + kLanes - 1) & ~(kLanes - 1);
    }
    std::size_t at(int i, int t) const {
        return static_cast<std::size_t>(i / kLanes) * kLanes * taps + t * kLanes + i % kLanes;
    }
    float weight(int i, int t) const {
        return weights[at(i, t)];
    }
    // Whether every output is one texel unchanged.
    bool picks() const {
        return taps == 1 &&
               std::all_of(weights.begin(), weights.end(), [](float w) { return w == 1.0f; });
    }
    // Whether outputs i and j read the same texels with the same weights.
    bool same(int i, int j) const {
        if (first[i] != first[j]) return false;
        for (int t = 0; t < taps; t++)
            if (weight(i, t) != weight(j, t)) return false;
        return true;
    }
};

// Builds the table for `size` outputs over n texels. taps(i, w) writes output i's k weights and
// returns its first tap, which may lie outside the ROI; border B then moves the weight of each
// outside tap to the texel it reads. Wrap is not supported: its texels are not contiguous.
template <BorderMode B, typename Taps>
AxisTaps8 build_axis(int size, int n, int k, const Taps& taps) {
    static_assert(B != BorderMode::Wrap, "a wrapped window is not contiguous");
    AxisTaps8 a;
    a.size = size;
    a.taps = std::min(k, n);
    a.first.resize(a.padded());
    a.weights.assign(static_cast<std::size_t>(a.padded()) * a.taps, 0.0f);
    std::vector<float> w(k);
    for (int i = 0; i < a.padded(); i++) {
        const int f = taps(std::min(i, size - 1), w.data());
        const int start = std::clamp(f, 0, n - a.taps);
        a.first[i] = start;
        for (int t = 0; t < k; t++) {
            const int texel = resolve_index<B>(f + t, n);
            if (texel >= 0) a.weights[a.at(i, texel - start)] += w[t];
        }
    }
    return a;
}

// The table of an interpolation policy sampling at coord(i).
template <BorderMode B, typename Interp, typename Coord>
AxisTaps8 interp_axis(Interp, int size, int n, const Coord& coord) {
    return build_axis<B>(size, n, Interp::kTaps, [&](int i, float* w) {
        // Interpolate within the texel so large coordinates keep their precision.
        const double s = coord(i), base = std::floor(s);
        const float frac = static_cast<float>(s - base), first = Interp::first(frac);
        float v[Interp::kTaps];
        v[0] = 1.0f;
        Interp::weights(frac - first, v);
        std::copy(v, v + Interp::kTaps, w);
        return static_cast<int>(base) + static_cast<int>(first);
    });
}

// The table of a filter that widens with the ratio, sampling at coord(i).
template <BorderMode B, typename Coord>
AxisTaps8 filter_axis(const ScaledFilter& filter, int size, int n, const Coord& coord) {
    const FilterWindow window = FilterWindow::make(filter, static_cast<float>(coord.ratio()));
    return build_axis<B>(size, n, window.taps, [&](int i, float* w) {
        const double s = coord(i);
        const int first = static_cast<int>(std::ceil(s - window.radius - FilterWindow::kSlack));
        float sum = 0.0f;
        for (int t = 0; t < window.taps; t++)
            sum += w[t] = filter(static_cast<float>(first + t - s) * window.scale);
        for (int t = 0; t < window.taps; t++) w[t] /= sum;
        return first;
    });
}

// The tables of one image: x per output column, y per output row.
struct ImageTaps {
    AxisTaps8 x, y;
};

// Resizes each image's ROI to its output size, flipped left to right where mirror is set, with any
// RpptInterpolationType. Edge texels repeat outside the ROI.
struct ResizeTaps {
    static constexpr BorderMode kBorder = BorderMode::Replicate;
    SizeExtent size;
    const Rpp32u* mirror;
    RpptInterpolationType interp;

    static bool supports(RpptInterpolationType t) {
        return t == NearestInterp::kType || t == BilinearInterp::kType || t == CubicInterp::kType ||
               ScaledFilter::supports(t);
    }
    ImageTaps operator()(int b, const RoiXywh& r) const {
        const ScaleAxisHost x{r.w, size.w(b), mirror && mirror[b]}, y{r.h, size.h(b)};
        ImageTaps taps;
        if (x.d <= 0 || y.d <= 0) return taps;
        if (ScaledFilter::supports(interp)) {
            taps = {filter_axis<kBorder>(ScaledFilter{interp}, x.d, x.n, x),
                    filter_axis<kBorder>(ScaledFilter{interp}, y.d, y.n, y)};
        } else {
            with_interp<NearestInterp, BilinearInterp, CubicInterp>(interp, [&](auto policy) {
                taps = {interp_axis<kBorder>(policy, x.d, x.n, x),
                        interp_axis<kBorder>(policy, y.d, y.n, y)};
                return RPP_SUCCESS;
            });
        }
        return taps;
    }
};

// Pixelates each image's ROI, keeping its size.
struct PixelateTaps {
    float percentage;
    ImageTaps operator()(int, const RoiXywh& r) const {
        return {axis(r.w), axis(r.h)};
    }

   private:
    AxisTaps8 axis(int n) const {
        const int blocks = pixelate_blocks(n, percentage);
        const ScaleAxisHost up{blocks, n}, down{n, blocks};
        return interp_axis<BorderMode::Replicate>(BilinearInterp{}, n, n, [&](int i) {
            return down(static_cast<int>(std::floor(up(i) + 0.5)));
        });
    }
};

}  // namespace rpp

#endif  // RPP_DRIVER_RESAMPLE_CPU_AXIS_TAPS_HPP
