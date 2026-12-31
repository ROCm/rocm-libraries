/*
MIT License

Copyright (c) 2019 - 2026 Advanced Micro Devices, Inc.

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
 * @brief The types a copy map is made of, shared by the HOST and HIP copy drivers.
 *
 * A map describes each output window as rows of source spans and optional fill rectangles; a
 * value operation transforms each copied channel.
 */

#ifndef RPP_DRIVER_COPY_OPS_HPP
#define RPP_DRIVER_COPY_OPS_HPP

#include <type_traits>
#include <utility>

#include "driver/core/kernel_math.hpp"
#include "driver/core/pixel_traits.hpp"
#include "driver/core/roi.hpp"

// A map says, for each image, the size
// of the output window written at the dst origin and where each of its rows comes from: a fixed
// number of runs of source pixels, each from one image of one source tensor and optionally
// mirrored. Pixels no span covers are left as they are. A value op then maps each channel of a
// pixel in the source's working range; V is float, or a vector of lanes.

namespace rpp {

// len output pixels from column x, read from row y of image `image` of source `src`, columns sx
// to sx + len - 1, or the reverse of that when mirror is set. A span with len <= 0 is empty.
// In a per-channel row, a span with channel >= 0 covers only that channel.
struct CopySpan {
    int x, len, src, image, y, sx;
    bool mirror;
    int channel = -1;
};

// A row's spans, each in a fixed slot so the GPU keeps them in registers. Where spans overlap, the
// later one wins. A PerChannel row may hold single-channel spans; those take no mirroring, type
// change or value op.
template <int N, bool PerChannel = false>
struct CopyRow {
    static constexpr int kSpans = N;
    static constexpr bool kPerChannel = PerChannel;
    CopySpan span[N];
};

RPP_HOST_DEVICE inline int copy_min(int a, int b) {
    return a < b ? a : b;
}

// The extents copy maps read from the descriptors.
struct CopyDims {
    int srcW, srcH, dstW, dstH;
};

inline CopyDims copy_dims(const RpptDesc* src, const RpptDesc* dst) {
    return {static_cast<int>(src->w), static_cast<int>(src->h), static_cast<int>(dst->w),
            static_cast<int>(dst->h)};
}

// A rectangle of the output window, w x h from (x, y), set to values already in the destination
// type, after the copy and its value op: pixel (i, j) of it, channel c, takes
// p[j * rowStep + i * step + c], or color[c] when p is null.
template <typename D>
struct FillRect {
    int x, y, w, h;
    const D* p;
    int step, rowStep;
    D color[3];
};

// One image's window of a map. A map that also fills rectangles gives its Image
// `int fill_count() const` and `FillRect<D> fill(int k) const`; a later fill wins where fills
// overlap.
struct CopyImage {
    int width, height;
};

template <typename Image, typename = void>
struct HasFills : std::false_type {};
template <typename Image>
struct HasFills<Image, std::void_t<decltype(std::declval<Image>().fill_count())>> : std::true_type {
};

// Source rectangle [x0, x1) x [y0, y1) as a fill of a window of the given size over ROI r, clipped
// to the window; the fill is empty when none of it is shown.
template <typename D>
RPP_HOST_DEVICE FillRect<D> window_rect(const RoiRect& r, int width, int height, int x0, int y0,
                                        int x1, int y1) {
    FillRect<D> f{};
    f.x = x0 - r.x > 0 ? x0 - r.x : 0;
    f.y = y0 - r.y > 0 ? y0 - r.y : 0;
    f.w = copy_min(x1 - r.x, width) - f.x;
    f.h = copy_min(y1 - r.y, height) - f.y;
    if (f.w <= 0 || f.h <= 0) f.w = f.h = 0;
    return f;
}

// The value ops: each maps channel c of a pixel in the source's working range to what is stored.
// Integer destinations round and saturate; float destinations store the value as it is.
struct CopyValue {
    template <typename V>
    RPP_HOST_DEVICE V operator()(V x, int) const {
        return x;
    }
};

template <>
struct ReturnsInputUnchanged<CopyValue> : std::true_type {};
template <>
struct StoresUnclamped<CopyValue> : std::true_type {};

}  // namespace rpp

#endif  // RPP_DRIVER_COPY_OPS_HPP
