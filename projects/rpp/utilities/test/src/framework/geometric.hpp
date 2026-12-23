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

#ifndef RPP_TEST_GEOMETRIC_H
#define RPP_TEST_GEOMETRIC_H

#include <rpp/rpp.h>

#include <cstddef>
#include <vector>

#include "framework/config_param.hpp"
#include "framework/intensity.hpp"
#include "framework/interpolation.hpp"
#include "framework/tensor_setup.hpp"

namespace rpptest {

// Inverse-map drivers shared by the geometric golden models. The op supplies its output->source
// coordinate map; sampling, border fill and quantization live here.

// Destination region size (packed at the destination origin) per image.
struct OutSize {
    Rpp32u w, h;
};

// Output size == source ROI size, the common case.
inline std::vector<OutSize> roi_out_sizes(const RpptDesc& d, const RpptROI* roi, RpptRoiType type) {
    std::vector<OutSize> out(d.n);
    for (Rpp32u n = 0; n < d.n; ++n) {
        const RoiBounds b = roi_bounds(roi[n], type);
        out[n] = {b.w, b.h};
    }
    return out;
}

// Scaling driver for the resize family. Pixel-centre inverse map
//     scaleX = roiWidth / dstW ,  srcX = x0 + (i + 0.5) * scaleX - 0.5
// clamped into the ROI, so the edge replicates and a resize introduces no border. Nearest and
// bilinear sample at that point; the other types average the texels around it (sample_filtered).
//
// mirror (may be null) flips the destination left-to-right. store(v, n, c) turns the sampled
// value into the stored element, so resize_mirror_normalize can fold its normalize in and quantize
// once.
template <typename T, typename Store>
void resize_driver(const T* src, const RpptDesc& sd, T* dst, const RpptDesc& dd, DType dt,
                   const RpptROI* roi, RpptRoiType roiType, const RpptImagePatch* dstSizes,
                   const Rpp32u* mirror, RpptInterpolationType interp, Store store) {
    const double border = dtype_black(dt);  // clamped away below; present only for sample()'s API
    for (Rpp32u n = 0; n < sd.n; ++n) {
        const RoiBounds b = roi_bounds(roi[n], roiType);
        const int rx0 = static_cast<int>(b.x0), ry0 = static_cast<int>(b.y0);
        const int rx1 = rx0 + static_cast<int>(b.w), ry1 = ry0 + static_cast<int>(b.h);
        const Rpp32u dstW = dstSizes[n].width, dstH = dstSizes[n].height;
        const double scaleX = static_cast<double>(b.w) / dstW;
        const double scaleY = static_cast<double>(b.h) / dstH;
        const bool mir = mirror != nullptr && mirror[n] != 0;
        for (Rpp32u c = 0; c < sd.c; ++c) {
            const std::size_t srcBase = plane_base(sd, n, c);
            const std::size_t dstBase = plane_base(dd, n, c);
            for (Rpp32u j = 0; j < dstH; ++j)
                for (Rpp32u i = 0; i < dstW; ++i) {
                    const Rpp32u ii = mir ? (dstW - 1 - i) : i;
                    const double sx = rx0 + (ii + 0.5) * scaleX - 0.5;
                    const double sy = ry0 + (j + 0.5) * scaleY - 0.5;
                    const double v =
                        interp == NEAREST_NEIGHBOR || interp == BILINEAR
                            ? sample(src, sd, srcBase, clampd(sx, rx0, rx1 - 1),
                                     clampd(sy, ry0, ry1 - 1), rx0, ry0, rx1, ry1, interp, border)
                            : sample_filtered(src, sd, srcBase, filter_taps(interp, sx, scaleX),
                                              filter_taps(interp, sy, scaleY), rx0, ry0, rx1, ry1);
                    dst[plane_index(dd, dstBase, j, i)] = store(v, n, c);
                }
        }
    }
}

// Name of an interpolation type in test case names.
inline const char* interp_token(RpptInterpolationType interp) {
    switch (interp) {
        case NEAREST_NEIGHBOR:
            return "NN";
        case BILINEAR:
            return "BILINEAR";
        case BICUBIC:
            return "BICUBIC";
        case LANCZOS:
            return "LANCZOS";
        case GAUSSIAN:
            return "GAUSSIAN";
        default:
            return "TRIANGULAR";
    }
}

// Nearest neighbour keeps the stored value, floats outside [0, 1] included; interpolated values
// are rounded/clamped into the dtype.
inline double stored_sample(double v, DType dt, RpptInterpolationType interp) {
    return interp == NEAREST_NEIGHBOR ? v : quantize_stored(v, dt);
}

// The plain store: stored_sample() converted to the element type.
template <typename T>
inline auto quantizing_store(DType dt, RpptInterpolationType interp) {
    return [dt, interp](double v, Rpp32u, Rpp32u) {
        return from_double<T>(stored_sample(v, dt, interp));
    };
}

// For each output pixel of image n's destination region, invMap yields the source coordinate in
// the absolute image frame (not ROI-local); the source is sampled there and the quantized result
// written packed at the destination origin. The ROI is the valid-source rectangle; an op whose
// transform is ROI-relative (the warps) adds the ROI origin inside its own invMap.
//
// invMap signature: void(Rpp32u n, double outX, double outY, double& srcX, double& srcY)
//   outX/outY are origin-based output pixel indices; the op owns any pixel-center (+0.5)
//   convention.
// sd and dd differ only when the op converts layout.
//
// borderMode resolves samples outside the ROI (see interpolation.hpp); the default is Constant
// with the dtype's black.
template <typename T, typename InvMap>
void geometric_reference(const T* src, const RpptDesc& sd, T* dst, const RpptDesc& dd, DType dt,
                         const RpptROI* roi, RpptRoiType roiType,
                         const std::vector<OutSize>& outSize, RpptInterpolationType interp,
                         InvMap invMap, BorderMode borderMode = BorderMode::Constant) {
    const Border border{borderMode, dtype_black(dt)};
    for_each_roi_plane(
        sd, dd, roi, roiType,
        [&](Rpp32u n, const RoiBounds& b, Rpp32u, std::size_t srcBase, std::size_t dstBase) {
            const int rx0 = static_cast<int>(b.x0), ry0 = static_cast<int>(b.y0);
            const int rx1 = rx0 + static_cast<int>(b.w), ry1 = ry0 + static_cast<int>(b.h);
            const OutSize os = outSize[n];
            for (Rpp32u j = 0; j < os.h; ++j)
                for (Rpp32u i = 0; i < os.w; ++i) {
                    double sx, sy;
                    invMap(n, static_cast<double>(i), static_cast<double>(j), sx, sy);
                    const double v =
                        sample(src, sd, srcBase, sx, sy, rx0, ry0, rx1, ry1, interp, border);
                    dst[plane_index(dd, dstBase, j, i)] =
                        from_double<T>(stored_sample(v, dt, interp));
                }
        });
}

}  // namespace rpptest

#endif  // RPP_TEST_GEOMETRIC_H
