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
 * @file cpu.hpp
 * @brief HOST driver for operations that share a spatial gain across channels.
 *
 * Computes gains from ROI-local coordinates for a block of adjacent pixels,
 * then applies them to one or two sources. Handles row tails one pixel at a time.
 */

#ifndef RPP_DRIVER_SPATIAL_CPU_HPP
#define RPP_DRIVER_SPATIAL_CPU_HPP

#include "driver/core/cpu/iteration.hpp"
#include "driver/core/cpu/pixel_io.hpp"
#include "driver/core/cpu/vector_math.hpp"

namespace rpp {

// One gain per ROI pixel, shared across channels. Keep a block in channel planes so the
// gain lanes always correspond to adjacent pixels, even for packed input and output.
template <int C, typename T, int N, typename Op>
void spatial_host_row(Srcs<T, N> src, PlaneSteps s, T* dst, PlaneSteps d, int width, int y,
                      const Op& op) {
    using IO = HostPixelIO<T>;
    constexpr int kPixels = C == 1 ? IO::kStep : IO::kStep3 / 3;
    constexpr int kRegs = kPixels / 8;
    const int spill = s.w == 3 ? IO::kOverread3 : 0;
    int x = 0;
    for (; (x + kPixels) * s.w + spill <= width * s.w; x += kPixels) {
        __m256 v[N][C * kRegs];
        for (int i = 0; i < N; i++) {
            T* p = src.p[i] + x * s.w;
            if constexpr (C == 1)
                IO::load(p, v[i]);
            else if (s.w == 3)
                IO::load_pkd3(p, v[i]);
            else
                IO::load_pln3(p, p + s.c, p + 2 * s.c, v[i]);
        }
        for (int k = 0; k < kRegs; k++) {
            const vfloat8 g = op.gain(Lanes<vfloat8>::x(x + 8 * k), y);
            for (int c = 0; c < C; c++) {
                const int j = c * kRegs + k;
                const vfloat8 a{v[0][j]};
                if constexpr (N == 1)
                    v[0][j] = op(a, g).v;
                else
                    v[0][j] = op(a, vfloat8{v[1][j]}, g).v;
            }
        }
        T* out = dst + x * d.w;
        if constexpr (C == 1)
            IO::store(out, v[0]);
        else if (d.w == 3)
            IO::store_pkd3(out, v[0]);
        else
            IO::store_pln3(out, out + d.c, out + 2 * d.c, v[0]);
    }
    for (; x < width; x++) {
        const float g = op.gain(static_cast<float>(x), y);
        for (int c = 0; c < C; c++) {
            const auto j = x * s.w + c * s.c;
            const float a = IO::to_float(src.p[0][j]);
            T& out = dst[x * d.w + c * d.c];
            if constexpr (N == 1)
                out = IO::from_float(op(a, g));
            else
                out = IO::from_float(op(a, IO::to_float(src.p[1][j]), g));
        }
    }
}

// makeOp(b, width, height) binds the parameters of image b to its resolved ROI.
template <typename T, int N, typename MakeOp>
RppStatus spatial_host(Srcs<T, N> src, RpptDescPtr srcDesc, T* dst, RpptDescPtr dstDesc,
                       RpptROIPtr roiTensor, RpptRoiType roiType, Handle& handle,
                       const MakeOp& makeOp) {
    const auto s = plane_steps(srcDesc), d = plane_steps(dstDesc);
    return for_each_image(
        handle, srcDesc, dstDesc, roiTensor, roiType,
        [&](int b, const RpptROI& roi, Rpp32u intraThreads) {
            const auto& r = roi.xywhROI;
            const auto op = makeOp(b, r.roiWidth, r.roiHeight);
            const auto in = src + (b * srcDesc->strides.nStride + r.xy.y * s.h + r.xy.x * s.w);
            T* out = dst + b * dstDesc->strides.nStride;
            for_each_row(r.roiHeight, intraThreads, [&](int y) {
                if (srcDesc->c == 1)
                    spatial_host_row<1>(in + y * s.h, s, out + y * d.h, d, r.roiWidth, y, op);
                else
                    spatial_host_row<3>(in + y * s.h, s, out + y * d.h, d, r.roiWidth, y, op);
            });
        });
}

}  // namespace rpp

#endif  // RPP_DRIVER_SPATIAL_CPU_HPP
