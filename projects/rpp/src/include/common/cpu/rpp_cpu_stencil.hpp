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

#include <cmath>

#include "rpp_cpu_float_rows.hpp"
#include "rpp_stencil_ops.hpp"

namespace rpp {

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

// Applies op over one image's ROI. The ROI is copied into float planes in the working range, padded
// by k/2 on every side with the nearest ROI pixel, so the window never leaves the ROI. The result
// is written at the dst origin.
template <typename T, typename Op>
void stencil_host_image(T* src, RpptDescPtr srcDesc, T* dst, RpptDescPtr dstDesc, RoiXywh r, int k,
                        const Op& op, Rpp32u intraThreads) {
    if (r.w <= 0 || r.h <= 0) return;
    const int channels = static_cast<int>(srcDesc->c), half = k / 2;
    const PaddedPlanes<BorderMode::Replicate> image(src, plane_steps(srcDesc), channels, r, half,
                                                    intraThreads);
    const PlaneSteps d = plane_steps(dstDesc);
    const int rowPitch = (r.w + 7) & ~7;
    for_each_row_buffered(
        r.h, intraThreads, static_cast<std::size_t>(rowPitch) * channels, [&](int y, float* row) {
            for (int c = 0; c < channels; c++) {
                const float* top = image.at(c, -half, y - half);
                float* out = row + c * rowPitch;
                int x = 0;
                for (; x + 8 <= r.w; x += 8)
                    _mm256_storeu_ps(out + x, op(HostWindow<vfloat8>{top + x, image.pitch}).v);
                for (; x < r.w; x++) out[x] = op(HostWindow<float>{top + x, image.pitch});
            }
            store_row_planes(row, rowPitch, channels, r.w, dst + y * d.h, d);
        });
}

// Applies makeOp(b), a KxK window op, over the ROI of every image b. src and dst layouts may
// differ.
template <typename T, typename MakeOp>
RppStatus stencil_host(T* src, RpptDescPtr srcDesc, T* dst, RpptDescPtr dstDesc, int k,
                       RpptROIPtr roiTensor, RpptRoiType roiType, Handle& handle,
                       const MakeOp& makeOp) {
    return for_each_image(handle, srcDesc, dstDesc, roiTensor, roiType,
                          [&](int b, const RpptROI& roi, Rpp32u intraThreads) {
                              const RoiXywh r{roi.xywhROI.xy.x, roi.xywhROI.xy.y,
                                              roi.xywhROI.roiWidth, roi.xywhROI.roiHeight};
                              stencil_host_image(src + b * srcDesc->strides.nStride, srcDesc,
                                                 dst + b * dstDesc->strides.nStride, dstDesc, r, k,
                                                 makeOp(b), intraThreads);
                          });
}

}  // namespace rpp

#endif  // RPP_CPU_STENCIL_HPP
