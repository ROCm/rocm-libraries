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

#ifndef RPP_TEST_CROP_MIRROR_NORMALIZE_REF_H
#define RPP_TEST_CROP_MIRROR_NORMALIZE_REF_H

#include <rpp/rpp.h>

#include <cmath>
#include <cstddef>

#include "framework/config_param.hpp"
#include "framework/intensity.hpp"
#include "framework/tensor_setup.hpp"

namespace rpptest {

/*
Reference model: crop_mirror_normalize

RPP op
  rppt_crop_mirror_normalize   (Image / Geometric augmentation)

Description
  Crops each image to its ROI, optionally mirrors it left-to-right, then
  applies a per-channel affine normalize (offset = -mean/stdDev,
  multiplier = 1/stdDev).

  offset and multiplier are per image AND per channel (index n*c + c),
  although the header says size batchSize.

Expression
  The output is the roiW x roiH crop, so for 0 <= j < roiH, 0 <= i < roiW:

  dst(j, i) = f( src(y0 + j, x0 + (mirror ? roiW-1-i : i)) )
  f(v)      = v * multiplier + offset

Per-type form
  offset is in [0,255] intensity units; multiplier is a ratio. The result
  stays in the source's units: 0-255 for U8 (I8 shifted by 128), [0,1] for
  F16/F32, whose offset is scaled to match.
    U8      v * multiplier + offset
    I8      (v + 128) * multiplier + offset
    F16/F32 v * multiplier + offset / 255
  It is stored as the destination type: U8 rounds and clamps to [0,255], I8
  rounds, clamps and shifts back by 128, and F16/F32 store it unclamped, since
  a normalized result is signed. U8 sources may write F16/F32, which keep the
  0-255 units.

Notes
  The header states neither the intensity space nor the clamping.
*/

inline double crop_mirror_normalize_value(double v, DType src, double offset, double multiplier) {
    switch (src) {
        case DType::U8:
            return v * multiplier + offset;
        case DType::I8:
            return (v + 128.0) * multiplier + offset;
        default:
            return v * multiplier + offset / 255.0;
    }
}

inline double crop_mirror_normalize_store(double r, DType dst) {
    switch (dst) {
        case DType::U8:
            return clampd(std::nearbyint(r), 0.0, 255.0);
        case DType::I8:
            return clampd(std::nearbyint(r) - 128.0, -128.0, 127.0);
        default:
            return r;
    }
}

template <typename S, typename D>
void crop_mirror_normalize_reference(const S* src, const RpptDesc& sd, D* dst, const RpptDesc& dd,
                                     DType srcType, DType dstType, const RpptROI* roi,
                                     RpptRoiType roiType, const Rpp32f* offsetTensor,
                                     const Rpp32f* multiplierTensor, const Rpp32u* mirrorTensor) {
    for_each_roi_plane(
        sd, dd, roi, roiType,
        [&](Rpp32u n, const RoiBounds& b, Rpp32u c, std::size_t srcBase, std::size_t dstBase) {
            const std::size_t k = static_cast<std::size_t>(n) * sd.c + c;
            const double offset = offsetTensor[k];
            const double multiplier = multiplierTensor[k];
            const bool mirror = mirrorTensor[n] != 0;
            for (Rpp32u j = 0; j < b.h; ++j)
                for (Rpp32u i = 0; i < b.w; ++i) {
                    const Rpp32u srcCol = b.x0 + (mirror ? (b.w - 1 - i) : i);
                    const double v = to_double(src[plane_index(sd, srcBase, b.y0 + j, srcCol)]);
                    const double r = crop_mirror_normalize_value(v, srcType, offset, multiplier);
                    dst[plane_index(dd, dstBase, j, i)] =
                        from_double<D>(crop_mirror_normalize_store(r, dstType));
                }
        });
}

}  // namespace rpptest

#endif  // RPP_TEST_CROP_MIRROR_NORMALIZE_REF_H
