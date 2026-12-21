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
 * @file rpp_hip_sampler.hpp
 * @brief HIP driver for inverse-mapped image transforms.
 *
 * Each thread maps one output pixel to its source coordinates and reuses the interpolation
 * samples' border indices across channels.
 */

#ifndef RPP_HIP_SAMPLER_HPP
#define RPP_HIP_SAMPLER_HPP

#include <hip/hip_runtime.h>

#include "handle.hpp"
#include "rpp_hip_pixel_io.hpp"
#include "rpp_sampler_ops.hpp"

namespace rpp {

// Maps reading consecutive coordinate tables benefit from keeping a wave on one row.
template <typename MakeMap>
struct HipSamplerSchedule {
    static constexpr int kBlockX = 16;
    static constexpr int kBlockY = 16;
};

// One thread per output pixel of one image. The taps are resolved once and read for every
// channel; a tap the border sends to the constant reads black.
template <typename Interp, BorderMode B, typename T, typename MakeMap>
__global__ void sampler_hip_kernel(const T* __restrict__ src, HipPlaneSteps s, T* __restrict__ dst,
                                   HipPlaneSteps d, int channels, const RpptROI* roi,
                                   RpptRoiType roiType, MakeMap makeMap) {
    constexpr int K = Interp::kTaps;
    const int x = hipBlockIdx_x * hipBlockDim_x + hipThreadIdx_x;
    const int y = hipBlockIdx_y * hipBlockDim_y + hipThreadIdx_y;
    const int z = hipBlockIdx_z;
    const int2 size = roi_size(roi, z, roiType);
    if (x >= size.x || y >= size.y) return;
    const int2 o = roi_origin(roi, z);
    const RoiXywh r{o.x, o.y, size.x, size.y};
    float sx, sy;
    makeMap(z, r)(x, y, sx, sy);
    const AxisTaps<Interp, B, float> ax(sx, r.w), ay(sy, r.h);
    int ix[K], iy[K];
    for (int t = 0; t < K; t++) {
        const int cx = resolve_index<B>(static_cast<int>(ax.first) + t, r.w);
        const int cy = resolve_index<B>(static_cast<int>(ay.first) + t, r.h);
        ix[t] = cx < 0 ? -1 : (r.x0 + cx) * s.w;
        iy[t] = cy < 0 ? -1 : (r.y0 + cy) * s.h;
    }
    const T* in = src + z * s.n;
    T* out = dst + z * d.n + y * d.h + x * d.w;
    for (int c = 0; c < channels; c++) {
        const T* plane = in + c * s.c;
        const auto texel = [&](int i, int j) {
            return (ix[i] < 0 || iy[j] < 0) ? 0.0f : to_working1(plane[iy[j] + ix[i]]);
        };
        float v;
        if constexpr (K == 1) {
            v = texel(0, 0);
        } else {
            v = 0.0f;
            for (int j = 0; j < K; j++) {
                float row = 0.0f;
                for (int i = 0; i < K; i++) row += texel(i, j) * ax.w[i];
                v += row * ay.w[j];
            }
        }
        out[c * d.c] = from_working1<T>(v);
    }
}

// Samples every image b at the ROI-local source coordinates of makeMap(b, roi), with interpolation
// interp and border B; the ROI-sized result is written at the dst origin. src and dst layouts may
// differ.
template <BorderMode B = BorderMode::Constant, typename T, typename MakeMap>
RppStatus sampler_hip(T* src, RpptDescPtr srcDesc, T* dst, RpptDescPtr dstDesc,
                      RpptInterpolationType interp, RpptROIPtr roi, RpptRoiType roiType,
                      Handle& handle, MakeMap makeMap) {
    return with_interp(interp, [&](auto policy) {
        using Interp = decltype(policy);
        using Schedule = HipSamplerSchedule<MakeMap>;
        const dim3 block(Schedule::kBlockX, Schedule::kBlockY);
        const dim3 grid((dstDesc->w + block.x - 1) / block.x, (dstDesc->h + block.y - 1) / block.y,
                        dstDesc->n);
        sampler_hip_kernel<Interp, B><<<grid, block, 0, handle.GetStream()>>>(
            src, hip_plane_steps(srcDesc), dst, hip_plane_steps(dstDesc),
            static_cast<int>(srcDesc->c), roi, roiType, makeMap);
        HIP_CHECK_LAUNCH_RETURN();
        return RPP_SUCCESS;
    });
}

}  // namespace rpp

#endif  // RPP_HIP_SAMPLER_HPP
