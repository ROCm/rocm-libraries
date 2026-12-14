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

#ifndef RPP_CPU_STENCIL_HPP
#define RPP_CPU_STENCIL_HPP

#include <algorithm>
#include <cmath>
#include <vector>

#include "rpp_cpu_pointwise.hpp"
#include "rpp_stencil_ops.hpp"

namespace rpp {

inline vfloat8 operator/(vfloat8 a, vfloat8 b) {
    return {_mm256_div_ps(a.v, b.v)};
}
inline vfloat8 wmin(vfloat8 a, vfloat8 b) {
    return {_mm256_min_ps(a.v, b.v)};
}
inline vfloat8 wmax(vfloat8 a, vfloat8 b) {
    return {_mm256_max_ps(a.v, b.v)};
}
inline vfloat8 wsqrt(vfloat8 x) {
    return {_mm256_sqrt_ps(x.v)};
}
inline vfloat8 wexp(vfloat8 x) {
    alignas(32) float lanes[8];
    _mm256_store_ps(lanes, x.v);
    for (float& l : lanes) l = std::exp(l);
    return {_mm256_load_ps(lanes)};
}

// The window whose top-left neighbour is p, in a plane with row pitch `pitch`: one output pixel
// (float) or eight consecutive ones (vfloat8).
template <typename V>
struct HostWindow;

template <>
struct HostWindow<float> {
    const float* p;
    std::ptrdiff_t pitch;
    float operator()(int i, int j) const {
        return p[i * pitch + j];
    }
};

template <>
struct HostWindow<vfloat8> {
    const float* p;
    std::ptrdiff_t pitch;
    vfloat8 operator()(int i, int j) const {
        return {_mm256_loadu_ps(p + i * pitch + j)};
    }
};

// Element offsets of a step along y, x and channel for a descriptor's layout.
struct PlaneSteps {
    std::ptrdiff_t h, w, c;
};

inline PlaneSteps plane_steps(RpptDescPtr d) {
    const bool pkd = d->layout == RpptLayout::NHWC;
    return {d->strides.hStride, pkd ? d->c : 1, pkd ? 1 : d->strides.cStride};
}

// Applies op over one image's ROI, channel by channel. Each channel is copied into a float plane
// in the working range, padded by k/2 on every side with the nearest ROI pixel, so the window
// never leaves the ROI. The result is written at the dst origin.
template <typename T, typename Op>
void stencil_host_image(T* src, RpptDescPtr srcDesc, T* dst, RpptDescPtr dstDesc,
                        const RpptROI& roi, int k, const Op& op, Rpp32u intraThreads) {
    using IO = HostPixelIO<T>;
    const int r = k / 2, w = roi.xywhROI.roiWidth, h = roi.xywhROI.roiHeight;
    const int pitch = w + 2 * r;
    const PlaneSteps s = plane_steps(srcDesc), d = plane_steps(dstDesc);
    const T* roiSrc = src + roi.xywhROI.xy.y * s.h + roi.xywhROI.xy.x * s.w;
    std::vector<float> plane(static_cast<std::size_t>(pitch) * (h + 2 * r));

    for (Rpp32u c = 0; c < srcDesc->c; c++) {
        for_each_row(h + 2 * r, intraThreads, [&](int py) {
            const T* in = roiSrc + c * s.c + std::clamp(py - r, 0, h - 1) * s.h;
            float* out = plane.data() + static_cast<std::ptrdiff_t>(py) * pitch;
            for (int px = 0; px < pitch; px++)
                out[px] = IO::to_float(in[std::clamp(px - r, 0, w - 1) * s.w]);
        });
        for_each_row(h, intraThreads, [&](int y) {
            const float* top = plane.data() + static_cast<std::ptrdiff_t>(y) * pitch;
            T* out = dst + c * d.c + y * d.h;
            int x = 0;
            alignas(32) float v[8];
            for (; x + 8 <= w; x += 8) {
                _mm256_store_ps(v, op(HostWindow<vfloat8>{top + x, pitch}).v);
                for (int l = 0; l < 8; l++) out[(x + l) * d.w] = IO::from_float(v[l]);
            }
            for (; x < w; x++) out[x * d.w] = IO::from_float(op(HostWindow<float>{top + x, pitch}));
        });
    }
}

// Applies makeOp(b), a KxK window op, over the ROI of every image b. src and dst layouts may
// differ.
template <typename T, typename MakeOp>
RppStatus stencil_host(T* src, RpptDescPtr srcDesc, T* dst, RpptDescPtr dstDesc, int k,
                       RpptROIPtr roiTensor, RpptRoiType roiType, Handle& handle,
                       const MakeOp& makeOp) {
    return for_each_image(handle, srcDesc, dstDesc, roiTensor, roiType,
                          [&](int b, const RpptROI& roi, Rpp32u intraThreads) {
                              stencil_host_image(src + b * srcDesc->strides.nStride, srcDesc,
                                                 dst + b * dstDesc->strides.nStride, dstDesc, roi,
                                                 k, makeOp(b), intraThreads);
                          });
}

}  // namespace rpp

#endif  // RPP_CPU_STENCIL_HPP
