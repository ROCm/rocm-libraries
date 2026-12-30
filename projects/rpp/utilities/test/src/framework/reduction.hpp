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

#ifndef RPP_TEST_REDUCTION_H
#define RPP_TEST_REDUCTION_H

#include <rpp/rpp.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

#include "framework/intensity.hpp"
#include "framework/tensor_setup.hpp"

// Helpers for the reduction ops (tensor_sum/min/max/mean/stddev), which emit per-image statistics
// rather than an image.
//
// Result-array layout (from the API docs): [R, G, B, total] per 3-channel image, one value per
// 1-channel image.
namespace rpptest {

inline std::size_t reduction_stride(const RpptDesc& d) {
    return d.c == 1 ? 1 : 4;
}

inline std::size_t reduction_length(const RpptDesc& d) {
    return static_cast<std::size_t>(d.n) * reduction_stride(d);
}

// Per-image ROI pixel count for a single channel (roiWidth * roiHeight).
inline std::vector<std::size_t> roi_pixel_counts(const RpptDesc& d, const RpptROI* roi,
                                                 RpptRoiType type) {
    std::vector<std::size_t> counts(d.n);
    for (Rpp32u i = 0; i < d.n; ++i) {
        const RoiBounds b = roi_bounds(roi[i], type);
        counts[i] = static_cast<std::size_t>(b.w) * b.h;
    }
    return counts;
}

// Invokes acc(n, c, value) for every source element of each image's ROI, value being the stored
// pixel as a double.
template <typename T, typename Acc>
void for_each_roi_value(const T* src, const RpptDesc& d, const RpptROI* roi, RpptRoiType type,
                        Acc acc) {
    for_each_roi_io(d, roi, type,
                    [&](Rpp32u n, Rpp32u c, Rpp32u, Rpp32u, std::size_t srcIdx, std::size_t) {
                        acc(n, c, to_double(src[srcIdx]));
                    });
}

// Bounds for the elements inside the ROI, leaving room for an outside value more extreme than any
// of them on either side.
struct RoiValueRange {
    double lo, hi;
};

inline RoiValueRange roi_value_range(DType dt) {
    switch (dt) {
        case DType::U8:
            return {1.0, 254.0};
        case DType::I8:
            return {-127.0, 126.0};
        default:
            return {0.0, 1.0};
    }
}

inline double outside_low(DType dt) {
    return dt == DType::U8 ? 0.0 : dt == DType::I8 ? -128.0 : -1.0;
}

inline double outside_high(DType dt) {
    return dt == DType::U8 ? 255.0 : dt == DType::I8 ? 127.0 : 2.0;
}

// Returns a copy of src with every element outside each image's ROI, row padding included, set to
// `outside` and the ROI elements clamped into [range.lo, range.hi]. With `outside` beyond that
// range, a min/max that reads outside the ROI, or seeds from outside it, changes its result.
template <typename T>
std::vector<T> poison_outside_roi(const std::vector<T>& src, const RpptDesc& d, const RpptROI* roi,
                                  RpptRoiType type, double outside, RoiValueRange range) {
    std::vector<T> out(src.size(), from_double<T>(outside));
    for_each_roi_io(
        d, roi, type, [&](Rpp32u, Rpp32u, Rpp32u, Rpp32u, std::size_t srcIdx, std::size_t) {
            out[srcIdx] =
                from_double<T>(std::min(std::max(to_double(src[srcIdx]), range.lo), range.hi));
        });
    return out;
}

// Varied values strictly on one side of zero (sign < 0 negative, sign > 0 positive), so a result
// slot left at 0 beats the true extreme. The range holds them.
inline RoiValueRange one_sided_range(DType dt, int sign) {
    if (dt == DType::I8) return sign < 0 ? RoiValueRange{-127.0, -1.0} : RoiValueRange{1.0, 126.0};
    return sign < 0 ? RoiValueRange{-1.0, -0.01} : RoiValueRange{0.01, 1.0};
}

template <typename T>
void make_one_sided(std::vector<T>& v, DType dt, int sign) {
    for (T& x : v) {
        const double d = std::fabs(to_double(x));
        const double m =
            dt == DType::I8 ? 1.0 + std::fmod(d, 126.0) : 0.01 + 0.98 * std::min(d, 1.0);
        x = from_double<T>(sign < 0 ? -m : m);
    }
}

// Sets every ROI element to a value that grows with the ROI row (increasing) or shrinks with it,
// across `range`, so the extreme sits in the last row. A reduction that ignores the lower rows
// returns the wrong value.
template <typename T>
void make_row_gradient(std::vector<T>& v, const RpptDesc& d, const RpptROI* roi, RpptRoiType type,
                       RoiValueRange range, bool increasing) {
    for_each_roi_io(
        d, roi, type, [&](Rpp32u n, Rpp32u, Rpp32u j, Rpp32u, std::size_t srcIdx, std::size_t) {
            const double rows = roi_bounds(roi[n], type).h;
            const double t = (j + 1) / rows;
            v[srcIdx] = from_double<T>(increasing ? range.lo + (range.hi - range.lo) * t
                                                  : range.hi - (range.hi - range.lo) * t);
        });
}

}  // namespace rpptest

#endif  // RPP_TEST_REDUCTION_H
