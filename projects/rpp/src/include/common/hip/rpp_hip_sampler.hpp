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
 * Each thread maps a horizontal group of output pixels and reuses the interpolation
 * samples' border indices across channels.
 */

#ifndef RPP_HIP_SAMPLER_HPP
#define RPP_HIP_SAMPLER_HPP

#include <hip/hip_runtime.h>

#include "handle.hpp"
#include "rpp_hip_pixel_io.hpp"
#include "rpp_hip_schedule.hpp"
#include "rpp_sampler_ops.hpp"

namespace rpp {

template <typename MakeMap>
struct HipSamplerSchedule : HipBlockShape<> {
    static constexpr int kPixelsPerThread = 1;
};

// Maps with contiguous coordinate storage can overload this for a complete group.
// A partial group at the right edge always uses the scalar map.
template <int P, typename Map>
__device__ __forceinline__ void sampler_coordinates(const Map& map, int x, int y, float (&sx)[P],
                                                    float (&sy)[P]) {
#pragma unroll
    for (int i = 0; i < P; ++i) map(x + i, y, sx[i], sy[i]);
}

// Resolve each tap once for all channels. Constant-border taps read black.
template <typename Interp, BorderMode B, typename T>
__device__ __forceinline__ void sample_pixel(const T* in, HipPlaneSteps s, T* out, uint channelStep,
                                             int channels, RoiXywh r, float sx, float sy) {
    constexpr int K = Interp::kTaps;
    const AxisTaps<Interp, B, float> ax(sx, r.w), ay(sy, r.h);
    int ix[K], iy[K];
    for (int t = 0; t < K; t++) {
        const int cx = resolve_index<B>(static_cast<int>(ax.first) + t, r.w);
        const int cy = resolve_index<B>(static_cast<int>(ay.first) + t, r.h);
        ix[t] = cx < 0 ? -1 : (r.x0 + cx) * s.w;
        iy[t] = cy < 0 ? -1 : (r.y0 + cy) * s.h;
    }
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
        out[c * channelStep] = from_working1<T>(v);
    }
}

// Keep the channel count constant so the compiler can keep the group in registers.
// Fixed-size copies allow vector stores even for rows without vector alignment.
template <int C, typename Interp, BorderMode B, typename T, int P>
__device__ __forceinline__ void sample_group(const T* in, HipPlaneSteps s, T* out, HipPlaneSteps d,
                                             RoiXywh r, const float (&sx)[P],
                                             const float (&sy)[P]) {
    T values[P][C];
#pragma unroll
    for (int i = 0; i < P; ++i) sample_pixel<Interp, B>(in, s, values[i], 1, C, r, sx[i], sy[i]);
    if (d.w == C) {
        __builtin_memcpy(out, values, sizeof(values));
    } else {
        for (int c = 0; c < C; ++c) {
            T plane[P];
#pragma unroll
            for (int i = 0; i < P; ++i) plane[i] = values[i][c];
            __builtin_memcpy(out + c * d.c, plane, sizeof(plane));
        }
    }
}

template <typename Interp, BorderMode B, typename T, typename MakeMap>
__global__ void sampler_hip_kernel(const T* __restrict__ src, HipPlaneSteps s, T* __restrict__ dst,
                                   HipPlaneSteps d, int channels, const RpptROI* roi,
                                   RpptRoiType roiType, MakeMap makeMap) {
    constexpr int P = HipSamplerSchedule<MakeMap>::kPixelsPerThread;
    const int x = (hipBlockIdx_x * hipBlockDim_x + hipThreadIdx_x) * P;
    const int y = hipBlockIdx_y * hipBlockDim_y + hipThreadIdx_y;
    const int z = hipBlockIdx_z;
    const int2 size = roi_size(roi, z, roiType);
    if (x >= size.x || y >= size.y) return;
    const int2 o = roi_origin(roi, z);
    const RoiXywh r{o.x, o.y, size.x, size.y};
    const auto map = makeMap(z, r);
    const T* in = src + z * s.n;
    T* out = dst + z * d.n + y * d.h + x * d.w;
    if constexpr (P > 1) {
        if (x + P <= size.x) {
            float sx[P], sy[P];
            sampler_coordinates(map, x, y, sx, sy);
            if (channels == 1)
                sample_group<1, Interp, B>(in, s, out, d, r, sx, sy);
            else
                sample_group<3, Interp, B>(in, s, out, d, r, sx, sy);
            return;
        }
    }
    for (int i = 0; i < P && x + i < size.x; ++i) {
        float sx, sy;
        map(x + i, y, sx, sy);
        sample_pixel<Interp, B>(in, s, out + i * d.w, d.c, channels, r, sx, sy);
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
        constexpr int P = Schedule::kPixelsPerThread;
        static_assert(P == 1 || P == 2 || P == 4 || P == 8);
        const dim3 block = Schedule::block();
        const dim3 grid = Schedule::grid(dstDesc->w, dstDesc->h, dstDesc->n, P);
        sampler_hip_kernel<Interp, B><<<grid, block, 0, handle.GetStream()>>>(
            src, hip_plane_steps(srcDesc), dst, hip_plane_steps(dstDesc),
            static_cast<int>(srcDesc->c), roi, roiType, makeMap);
        HIP_CHECK_LAUNCH_RETURN();
        return RPP_SUCCESS;
    });
}

}  // namespace rpp

#endif  // RPP_HIP_SAMPLER_HPP
