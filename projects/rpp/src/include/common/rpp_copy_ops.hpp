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
 * @file rpp_copy_ops.hpp
 * @brief Shared maps and value operations for image copies and fills.
 *
 * Describes each output window as rows of source spans and optional fill rectangles. Value
 * operations specify how to transform each copied channel.
 */

#ifndef RPP_COPY_OPS_HPP
#define RPP_COPY_OPS_HPP

#include <type_traits>
#include <utility>

#include "rpp_kernel_math.hpp"
#include "rpp_pixel_traits.hpp"

// Maps and value ops shared by the HOST and HIP copy drivers. A map says, for each image, the size
// of the output window written at the dst origin and where each of its rows comes from: a fixed
// number of runs of source pixels, each from one image of one source tensor and optionally
// mirrored. Pixels no span covers are left as they are. A value op then maps each channel of a
// pixel in the source's working range; V is float, or a vector of lanes.

namespace rpp {

// len output pixels from column x, read from row y of image `image` of source `src`, columns sx
// to sx + len - 1, or the reverse of that when mirror is set. A span with len <= 0 is empty.
struct CopySpan {
    int x, len, src, image, y, sx;
    bool mirror;
};

// A row's spans, each in a fixed slot so the GPU keeps them in registers. Where spans overlap, the
// later one wins.
template <int N>
struct CopyRow {
    static constexpr int kSpans = N;
    CopySpan span[N];
};

struct CopyRect {
    int x, y, w, h;
};

// ROI b of tensor, or the whole w x h image when tensor is null, in XYWH and clipped to the image.
RPP_HOST_DEVICE inline CopyRect roi_rect(const RpptROI* tensor, int b, RpptRoiType type, int w,
                                         int h) {
    if (!tensor) return {0, 0, w, h};
    const RpptROI* r = tensor + b;
    int x0 = r->xywhROI.xy.x, y0 = r->xywhROI.xy.y, x1, y1;
    if (type == RpptRoiType::LTRB) {
        x1 = r->ltrbROI.rb.x + 1;
        y1 = r->ltrbROI.rb.y + 1;
    } else {
        x1 = x0 + r->xywhROI.roiWidth;
        y1 = y0 + r->xywhROI.roiHeight;
    }
    x0 = x0 < 0 ? 0 : x0;
    y0 = y0 < 0 ? 0 : y0;
    x1 = x1 > w ? w : x1;
    y1 = y1 > h ? h : y1;
    return {x0, y0, x1 > x0 ? x1 - x0 : 0, y1 > y0 ? y1 - y0 : 0};
}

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

// The ROI of image b, mirrored per image when the flags are given: crop, flip and
// crop_mirror_normalize.
struct RoiCopyMap {
    const RpptROI* roi;
    RpptRoiType roiType;
    const Rpp32u* horizontal;  // per image, or null for never
    const Rpp32u* vertical;    // per image, or null for never
    CopyDims dims;

    struct Image : CopyImage {
        CopyRect r;
        int b;
        bool h, v;
        RPP_HOST_DEVICE CopyRow<1> row(int y) const {
            // A mirrored span narrower than the ROI still starts from the ROI's far edge.
            return {
                {{0, width, 0, b, r.y + (v ? r.h - 1 - y : y), h ? r.x + r.w - width : r.x, h}}};
        }
    };
    RPP_HOST_DEVICE Image operator()(int b) const {
        Image m;
        m.r = roi_rect(roi, b, roiType, dims.srcW, dims.srcH);
        m.width = copy_min(m.r.w, dims.dstW);
        m.height = copy_min(m.r.h, dims.dstH);
        m.b = b;
        m.h = horizontal && horizontal[b];
        m.v = vertical && vertical[b];
        return m;
    }
};

// crop_and_patch: dstRoi of the second source, with cropRoi of the first laid over it at the patch
// origin (the patch size is the crop's).
struct PatchCopyMap {
    const RpptROI* dstRoi;
    const RpptROI* cropRoi;
    const RpptROI* patchRoi;
    RpptRoiType roiType;
    CopyDims dims;

    struct Image : CopyImage {
        CopyRect base, crop;
        int px, py, b;
        // The base left of the patch, the patch, and the base right of it.
        RPP_HOST_DEVICE CopyRow<3> row(int y) const {
            const bool patched = y >= py && y < py + crop.h && px < width;
            const int x0 = patched ? px : width,
                      x1 = patched ? px + copy_min(crop.w, width - px) : width;
            return {{{0, x0, 1, b, base.y + y, base.x, false},
                     {x0, x1 - x0, 0, b, crop.y + y - py, crop.x, false},
                     {x1, width - x1, 1, b, base.y + y, base.x + x1, false}}};
        }
    };
    RPP_HOST_DEVICE Image operator()(int b) const {
        Image m;
        m.base = roi_rect(dstRoi, b, roiType, dims.srcW, dims.srcH);
        m.crop = roi_rect(cropRoi, b, roiType, dims.srcW, dims.srcH);
        const CopyRect p = roi_rect(patchRoi, b, roiType, dims.dstW, dims.dstH);
        m.px = p.x;
        m.py = p.y;
        m.width = copy_min(m.base.w, dims.dstW);
        m.height = copy_min(m.base.h, dims.dstH);
        m.b = b;
        return m;
    }
};

// ricap: a 2x2 mosaic. Region k is crop[k] of image permutation[4 * b + k]; the regions' origins
// follow from crop[0]'s size.
struct RicapCopyMap {
    CopyRect crop[4];
    const Rpp32u* permutation;
    CopyDims dims;

    struct Image : CopyImage {
        CopyRect crop[4];
        int image[4];
        RPP_HOST_DEVICE CopyRow<4> row(int y) const {
            CopyRow<4> row;
            for (int k = 0; k < 4; k++) {
                const int ox = k & 1 ? crop[0].w : 0, oy = k & 2 ? crop[0].h : 0;
                const bool in = y >= oy && y < oy + crop[k].h;
                row.span[k] = {ox,
                               in ? copy_min(crop[k].w, width - ox) : 0,
                               0,
                               image[k],
                               crop[k].y + y - oy,
                               crop[k].x,
                               false};
            }
            return row;
        }
    };
    RPP_HOST_DEVICE Image operator()(int b) const {
        Image m;
        for (int k = 0; k < 4; k++) {
            m.crop[k] = crop[k];
            m.image[k] = permutation[4 * b + k];
        }
        int w = 0, h = 0;
        for (int k = 0; k < 4; k++) {
            const int x1 = (k & 1 ? crop[0].w : 0) + crop[k].w;
            const int y1 = (k & 2 ? crop[0].h : 0) + crop[k].h;
            w = x1 > w ? x1 : w;
            h = y1 > h ? y1 : h;
        }
        m.width = copy_min(w, dims.dstW);
        m.height = copy_min(h, dims.dstH);
        return m;
    }
};

// Source rectangle [x0, x1) x [y0, y1) as a fill of a window of the given size over ROI r, clipped
// to the window; the fill is empty when none of it is shown.
template <typename D>
RPP_HOST_DEVICE FillRect<D> window_rect(const CopyRect& r, int width, int height, int x0, int y0,
                                        int x1, int y1) {
    FillRect<D> f{};
    f.x = x0 - r.x > 0 ? x0 - r.x : 0;
    f.y = y0 - r.y > 0 ? y0 - r.y : 0;
    f.w = copy_min(x1 - r.x, width) - f.x;
    f.h = copy_min(y1 - r.y, height) - f.y;
    if (f.w <= 0 || f.h <= 0) f.w = f.h = 0;
    return f;
}

// erase, cutout_dropout, coarse_dropout and grid_dropout: the ROI, with boxes in source
// coordinates (LTRB, inclusive) filled with a colour per box or with black. Box k of image b is
// boxes[b * stride + k], k < min(counts[b], stride), and its colour is
// colors[(b * stride + k) * channels + c].
template <typename D>
struct BoxFillMap {
    const RpptROI* roi;
    RpptRoiType roiType;
    const RpptRoiLtrb* boxes;
    const Rpp32u* counts;  // null for stride boxes in every image
    int stride;
    const D* colors;  // null for black
    int channels;
    CopyDims dims;

    struct Image : CopyImage {
        CopyRect r;
        int b, count, channels;
        const RpptRoiLtrb* boxes;
        const D* colors;
        RPP_HOST_DEVICE CopyRow<1> row(int y) const {
            return {{{0, width, 0, b, r.y + y, r.x, false}}};
        }
        RPP_HOST_DEVICE int fill_count() const {
            return count;
        }
        // Last box first, so the first box wins where boxes overlap.
        RPP_HOST_DEVICE FillRect<D> fill(int k) const {
            k = count - 1 - k;
            const RpptRoiLtrb box = boxes[k];
            FillRect<D> f =
                window_rect<D>(r, width, height, box.lt.x, box.lt.y, box.rb.x + 1, box.rb.y + 1);
            // A fixed trip count keeps the colour in registers on the GPU.
            for (int c = 0; c < 3; c++)
                f.color[c] =
                    colors && c < channels ? colors[k * channels + c] : zero_intensity<D>();
            return f;
        }
    };
    RPP_HOST_DEVICE Image operator()(int b) const {
        Image m;
        m.r = roi_rect(roi, b, roiType, dims.srcW, dims.srcH);
        m.width = copy_min(m.r.w, dims.dstW);
        m.height = copy_min(m.r.h, dims.dstH);
        m.b = b;
        m.count = counts ? copy_min(static_cast<int>(counts[b]), stride) : stride;
        m.channels = channels;
        m.boxes = boxes + b * stride;
        m.colors = colors ? colors + b * stride * channels : nullptr;
        return m;
    }
};

// random_erase: the ROI, with one box per image (LTRB, inclusive, source coordinates) filled from
// the caller's 255 x 255 noise buffer of `channels` interleaved values. Source pixel (x, y) of
// image b takes tile pixel (x % kTile, (y + b) % kTile), so each image reads different rows.
template <typename D>
struct TileFillMap {
    static constexpr int kTile = 255;
    const RpptROI* roi;
    RpptRoiType roiType;
    const RpptRoiLtrb* boxes;
    const D* tile;
    int channels;
    CopyDims dims;

    // One fill per piece of the shown box that reads the tile without wrapping: the box is cut
    // where the tile wraps, into nx x ny pieces.
    struct Image : CopyImage {
        CopyRect r;
        int b, channels, x0, y0, x1, y1, nx, ny;  // the shown box, in source coordinates
        const D* tile;
        RPP_HOST_DEVICE CopyRow<1> row(int y) const {
            return {{{0, width, 0, b, r.y + y, r.x, false}}};
        }
        RPP_HOST_DEVICE int fill_count() const {
            return nx * ny;
        }
        RPP_HOST_DEVICE FillRect<D> fill(int k) const {
            // Piece column i starts at the box edge or at a wrap; tile phase of y is y + b.
            const int i = k % nx, j = k / nx;
            const int px0 = i ? (x0 / kTile + i) * kTile : x0;
            const int py0 = j ? ((y0 + b) / kTile + j) * kTile - b : y0;
            const int px1 = copy_min((px0 / kTile + 1) * kTile, x1);
            const int py1 = copy_min(((py0 + b) / kTile + 1) * kTile - b, y1);
            FillRect<D> f = window_rect<D>(r, width, height, px0, py0, px1, py1);
            f.p = tile + ((py0 + b) % kTile * kTile + px0 % kTile) * channels;
            f.step = channels;
            f.rowStep = kTile * channels;
            return f;
        }
    };
    RPP_HOST_DEVICE Image operator()(int b) const {
        Image m;
        m.r = roi_rect(roi, b, roiType, dims.srcW, dims.srcH);
        m.width = copy_min(m.r.w, dims.dstW);
        m.height = copy_min(m.r.h, dims.dstH);
        m.b = b;
        m.channels = channels;
        m.tile = tile;
        const RpptRoiLtrb box = boxes[b];
        // The part of the box the window shows.
        m.x0 = box.lt.x > m.r.x ? box.lt.x : m.r.x;
        m.y0 = box.lt.y > m.r.y ? box.lt.y : m.r.y;
        m.x1 = copy_min(box.rb.x + 1, m.r.x + m.width);
        m.y1 = copy_min(box.rb.y + 1, m.r.y + m.height);
        const bool shown = m.x1 > m.x0 && m.y1 > m.y0;
        m.nx = shown ? (m.x1 - 1) / kTile - m.x0 / kTile + 1 : 0;
        m.ny = shown ? (m.y1 - 1 + b) / kTile - (m.y0 + b) / kTile + 1 : 0;
        return m;
    }
};

// The value ops: each maps channel c of a pixel in the source's working range to what is stored.
// Integer destinations round and saturate; float destinations store the value as it is.
struct CopyValue {
    template <typename V>
    RPP_HOST_DEVICE V operator()(V x, int) const {
        return x;
    }
};

// Value ops that return x unchanged; copies of these with no type or layout change move raw
// elements.
template <typename Value>
struct CopyIdentity : std::false_type {};
template <>
struct CopyIdentity<CopyValue> : std::true_type {};
template <>
struct NoClamp<CopyValue> : std::true_type {};

// crop_mirror_normalize: x * multiplier + offset, per image and channel, with the offset in 0-255
// intensity units, so the result stays in the source's units.
// Held by value so a loop storing through a byte pointer need not reload it.
struct NormalizeValue {
    float scale[3], bias[3];
    template <typename V>
    RPP_HOST_DEVICE V operator()(V x, int c) const {
        return vfma(x, scale[c], bias[c]);
    }
};
template <>
struct NoClamp<NormalizeValue> : std::true_type {};

// The NormalizeValue of image b, for tensors of `channels` entries per image; offsets are scaled
// by offsetScale, the intensity_scale of the source type.
struct NormalizeParams {
    const Rpp32f* multiplier;
    const Rpp32f* offset;
    int channels;
    float offsetScale;
    RPP_HOST_DEVICE NormalizeValue operator()(int b) const {
        NormalizeValue v{};
        for (int c = 0; c < channels; c++) {
            v.scale[c] = multiplier[b * channels + c];
            v.bias[c] = offset[b * channels + c] * offsetScale;
        }
        return v;
    }
};

}  // namespace rpp

#endif  // RPP_COPY_OPS_HPP
