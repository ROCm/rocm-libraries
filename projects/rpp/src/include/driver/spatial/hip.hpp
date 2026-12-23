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
 * @file hip.hpp
 * @brief HIP driver for operations that share a spatial gain across channels.
 *
 * Each thread processes up to eight adjacent pixels from one or two sources.
 * Partial blocks read and write only pixels inside the ROI extent.
 */

#ifndef RPP_DRIVER_SPATIAL_HIP_HPP
#define RPP_DRIVER_SPATIAL_HIP_HPP

#include "driver/core/hip/pixel_io.hpp"
#include "driver/core/hip/schedule.hpp"

namespace rpp {

/**
 * @brief Tuning of spatial_hip for the op functor MakeOp: only the thread block shape, 16x16 by default.
 * Each thread handles 8 adjacent pixels of one row.
 *
 * To override, specialize in the operator's kernel file and derive from HipBlockShape<X, Y>.
 *
 * @tparam MakeOp The executor's op functor.
 */
template <typename MakeOp>
struct HipSpatialSchedule : HipBlockShape<> {};

// Eight ROI-local pixels per thread. Full blocks use planar registers for both layouts.
// A partial block reads and writes only the pixels inside the ROI.
template <int C, typename T, int N, typename MakeOp>
__global__ void spatial_hip_kernel(Srcs<T, N> src, HipPlaneSteps s, T* dst, HipPlaneSteps d,
                                   RoiTensor rois, MakeOp makeOp) {
    const int x = (hipBlockIdx_x * hipBlockDim_x + hipThreadIdx_x) * 8;
    const int y = hipBlockIdx_y * hipBlockDim_y + hipThreadIdx_y;
    const int b = hipBlockIdx_z;
    const int2 size = rois.size(b);
    if (x >= size.x || y >= size.y) return;
    const int2 o = rois.origin(b);
    const auto in = src + (b * s.n + (y + o.y) * s.h + (x + o.x) * s.w);
    T* out = dst + b * d.n + y * d.h + x * d.w;
    const auto op = makeOp(b, size.x, size.y);

    if (x + 8 > size.x) {
        for (int j = 0; x + j < size.x; j++) {
            const float g = op.gain(static_cast<float>(x + j), y);
            for (int c = 0; c < C; c++) {
                const uint idx = j * s.w + c * s.c;
                const float a = to_working1(in.p[0][idx]);
                T& pixel = out[j * d.w + c * d.c];
                if constexpr (N == 1)
                    pixel = from_working1<T>(op(a, g));
                else
                    pixel = from_working1<T>(op(a, to_working1(in.p[1][idx]), g));
            }
        }
        return;
    }

    d_float8 v[N][C];
    for (int i = 0; i < N; i++) {
        T* p = in.p[i];
        if (C == 3 && s.w == 3) {
            d_float24 rgb;
            rpp_hip_load24_pkd3_and_unpack_to_float24_pln3(p, &rgb);
            for (int c = 0; c < C; c++) v[i][c] = rgb.f8[c];
        } else {
            for (int c = 0; c < C; c++) rpp_hip_load8_and_unpack_to_float8(p + c * s.c, &v[i][c]);
        }
    }
    d_float8 gain;
#pragma unroll
    for (int j = 0; j < 8; j++) gain.f1[j] = op.gain(static_cast<float>(x + j), y);
    constexpr float offset = PixelTraits<T>::kOffset;
    for (int c = 0; c < C; c++) {
        for (int k = 0; k < 2; k++) {
            const float4 a = v[0][c].f4[k] + offset;
            if constexpr (N == 1)
                v[0][c].f4[k] = from_working<T>(op(a, gain.f4[k]));
            else
                v[0][c].f4[k] = from_working<T>(op(a, v[1][c].f4[k] + offset, gain.f4[k]));
        }
    }
    if (C == 3 && d.w == 3) {
        d_float24 rgb;
        for (int c = 0; c < C; c++) rgb.f8[c] = v[0][c];
        rpp_hip_pack_float24_pln3_and_store24_pkd3(out, &rgb);
    } else {
        for (int c = 0; c < C; c++) rpp_hip_pack_float8_and_store8(out + c * d.c, &v[0][c]);
    }
}

template <typename T, int N, typename MakeOp>
RppStatus spatial_hip(Srcs<T, N> src, RpptDescPtr srcDesc, T* dst, RpptDescPtr dstDesc,
                      RpptROIPtr roi, RpptRoiType roiType, Handle& handle, MakeOp makeOp) {
    using Schedule = HipSpatialSchedule<MakeOp>;
    const dim3 block = Schedule::block();
    const dim3 grid = Schedule::grid(dstDesc->w, dstDesc->h, dstDesc->n, 8);
    const auto s = hip_plane_steps(srcDesc), d = hip_plane_steps(dstDesc);
    const RoiTensor rois = roi_tensor(roi, roiType, srcDesc);
    if (srcDesc->c == 1)
        spatial_hip_kernel<1><<<grid, block, 0, handle.GetStream()>>>(src, s, dst, d, rois, makeOp);
    else
        spatial_hip_kernel<3><<<grid, block, 0, handle.GetStream()>>>(src, s, dst, d, rois, makeOp);
    HIP_CHECK_LAUNCH_RETURN();
    return RPP_SUCCESS;
}

}  // namespace rpp

#endif  // RPP_DRIVER_SPATIAL_HIP_HPP
