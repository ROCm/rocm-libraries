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
 * @brief HIP driver for inverse-mapped image transforms.
 *
 * Each thread maps a horizontal group of output pixels and reuses the interpolation
 * samples' border indices across channels.
 */

#ifndef RPP_DRIVER_SAMPLER_HIP_HPP
#define RPP_DRIVER_SAMPLER_HIP_HPP

#include <hip/hip_runtime.h>

#include "driver/core/hip/pixel_io.hpp"
#include "driver/core/hip/schedule.hpp"
#include "driver/sampler/ops.hpp"
#include "handle.hpp"

namespace rpp {

/**
 * @brief Tuning of the HIP sampler driver (sampler_hip) for a map functor and interpolation.
 *
 * To override, specialize in the operator's kernel file (for MakeMap alone, or for MakeMap with one
 * Interp) and derive from HipBlockShape<X, Y> (16x16 by default), declaring:
 * - kPixelsPerThread: adjacent output pixels each thread samples; 1, 2, 4 or 8.
 *
 * @tparam MakeMap The executor's map functor.
 * @tparam Interp  The interpolation policy.
 */
template <typename MakeMap, typename Interp>
struct HipSamplerSchedule : HipBlockShape<> {
    /** @brief Adjacent output pixels per thread. More pixels need more registers. */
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

// The output size of image b. Warps write as many pixels as their ROI holds.
struct RoiExtent {
    __device__ int2 operator()(int, int2 roiSize) const {
        return roiSize;
    }
};

// Pixels covered by reading K packed pixels of C elements S in whole words.
template <int K, int C, typename S>
constexpr int kWordPixels =
    C == 1 ? K : ((K * C * sizeof(S) + 3) / 4 * 4 + C * sizeof(S) - 1) / (C * sizeof(S));

// Whether every texel load_adjacent reads for the sample at (sx, sy) lies inside the ROI.
template <typename Interp, BorderMode B, int C, typename S>
__device__ __forceinline__ bool taps_inside(RoiXywh r, float sx, float sy) {
    constexpr int K = Interp::kTaps;
    const int x = static_cast<int>(AxisTaps<Interp, B, float>(sx, r.w).first);
    const int y = static_cast<int>(AxisTaps<Interp, B, float>(sy, r.h).first);
    return x >= 0 && x + kWordPixels<K, C, S> <= r.w && y >= 0 && y + K <= r.h;
}

// Reads C channels of K adjacent pixels at p, packed pixels in whole words. Fixed-size copies let
// the compiler use word and vector loads whatever the alignment.
template <bool Pkd, int K, int C, typename S>
__device__ __forceinline__ void load_adjacent(const S* p, HipPlaneSteps s, S (&t)[K][C]) {
    if constexpr (Pkd) {
        constexpr int kBytes = C == 1 ? sizeof(t) : (sizeof(t) + 3) / 4 * 4;
        char words[kBytes];
        __builtin_memcpy(words, p, kBytes);
        __builtin_memcpy(t, words, sizeof(t));
    } else {
#pragma unroll
        for (int c = 0; c < C; c++) {
            S plane[K];
            __builtin_memcpy(plane, p + c * s.c, sizeof(plane));
#pragma unroll
            for (int i = 0; i < K; i++) t[i][c] = plane[i];
        }
    }
}

// Samples every channel of one pixel. Inside says that taps_inside holds, so each row of taps is
// read at once; otherwise each tap goes through the border, and constant-border taps read black.
template <bool Inside, bool Pkd, int C, typename Interp, BorderMode B, typename S, typename D,
          typename Value>
__device__ __forceinline__ void sample_pixel(const S* in, HipPlaneSteps s, D* out, uint channelStep,
                                             RoiXywh r, float sx, float sy, const Value& value) {
    constexpr int K = Interp::kTaps;
    // A single tap reads a stored value, which an identity value op keeps.
    constexpr bool kClamp =
        !StoresUnclamped<Value>::value && !(K == 1 && ReturnsInputUnchanged<Value>::value);
    const AxisTaps<Interp, B, float> ax(sx, r.w), ay(sy, r.h);
    const int firstX = static_cast<int>(ax.first), firstY = static_cast<int>(ay.first);
    float v[C];
#pragma unroll
    for (int j = 0; j < K; j++) {
        S t[K][C];
        bool read[K];
        if constexpr (Inside) {
            load_adjacent<Pkd>(in + (r.y0 + firstY + j) * s.h + (r.x0 + firstX) * s.w, s, t);
        } else {
            const int y = resolve_index<B>(firstY + j, r.h);
#pragma unroll
            for (int i = 0; i < K; i++) {
                const int x = resolve_index<B>(firstX + i, r.w);
                read[i] = x >= 0 && y >= 0;
                const S* p = in + (r.y0 + y) * s.h + (r.x0 + x) * s.w;
#pragma unroll
                for (int c = 0; c < C; c++) t[i][c] = read[i] ? p[c * s.c] : S{};
            }
        }
#pragma unroll
        for (int c = 0; c < C; c++) {
            // Sums start from their first term; adding it to zero would cost an operation each.
            float row = 0.0f;
#pragma unroll
            for (int i = 0; i < K; i++) {
                const float texel = Inside || read[i] ? to_working1(t[i][c]) : 0.0f;
                if constexpr (K == 1)
                    row = texel;
                else
                    row = i == 0 ? texel * ax.w[0] : row + texel * ax.w[i];
            }
            if constexpr (K == 1)
                v[c] = row;
            else
                v[c] = j == 0 ? row * ay.w[0] : v[c] + row * ay.w[j];
        }
    }
#pragma unroll
    for (int c = 0; c < C; c++)
        out[c * channelStep] = from_working1<D, kClamp>(value(v[c], c));
}

// Samples P adjacent output pixels and stores them together.
template <bool Pkd, int C, typename Interp, BorderMode B, typename S, typename D, int P,
          typename Value>
__device__ __forceinline__ void sample_group(const S* in, HipPlaneSteps s, D* out, HipPlaneSteps d,
                                             RoiXywh r, const float (&sx)[P], const float (&sy)[P],
                                             const Value& value) {
    D values[P][C];
    bool inside = true;
#pragma unroll
    for (int i = 0; i < P; ++i) inside &= taps_inside<Interp, B, C, S>(r, sx[i], sy[i]);
    if (inside) {
#pragma unroll
        for (int i = 0; i < P; ++i)
            sample_pixel<true, Pkd, C, Interp, B>(in, s, values[i], 1, r, sx[i], sy[i], value);
    } else {
#pragma unroll
        for (int i = 0; i < P; ++i)
            sample_pixel<false, Pkd, C, Interp, B>(in, s, values[i], 1, r, sx[i], sy[i], value);
    }
    if (d.w == C) {
        __builtin_memcpy(out, values, sizeof(values));
    } else {
#pragma unroll
        for (int c = 0; c < C; ++c) {
            D plane[P];
#pragma unroll
            for (int i = 0; i < P; ++i) plane[i] = values[i][c];
            __builtin_memcpy(out + c * d.c, plane, sizeof(plane));
        }
    }
}

// Pkd says the source stores a pixel's C channels together. It is a template parameter because a
// run-time test would put each row of taps behind its own branch and load them one after another.
template <bool Pkd, int C, typename Interp, BorderMode B, typename S, typename D, typename Extent,
          typename MakeMap, typename MakeValue>
__global__ void sampler_hip_kernel(const S* __restrict__ src, HipPlaneSteps s, D* __restrict__ dst,
                                   HipPlaneSteps d, Extent extent, RoiTensor rois, MakeMap makeMap,
                                   MakeValue makeValue) {
    constexpr int P = HipSamplerSchedule<MakeMap, Interp>::kPixelsPerThread;
    const int x = (hipBlockIdx_x * hipBlockDim_x + hipThreadIdx_x) * P;
    const int y = hipBlockIdx_y * hipBlockDim_y + hipThreadIdx_y;
    const int z = hipBlockIdx_z;
    const int2 size = rois.size(z);
    const int2 end = extent(z, size);
    if (x >= end.x || y >= end.y || size.x <= 0 || size.y <= 0) return;
    const int2 o = rois.origin(z);
    const RoiXywh r{o.x, o.y, size.x, size.y};
    const auto map = makeMap(z, r);
    const auto value = makeValue(z);
    const S* in = src + z * s.n;
    D* out = dst + z * d.n + y * d.h + x * d.w;
    if (x + P <= end.x) {
        float sx[P], sy[P];
        sampler_coordinates(map, x, y, sx, sy);
        sample_group<Pkd, C, Interp, B>(in, s, out, d, r, sx, sy, value);
        return;
    }
    for (int i = 0; x + i < end.x; ++i) {
        float sx, sy;
        map(x + i, y, sx, sy);
        sample_pixel<false, Pkd, C, Interp, B>(in, s, out + i * d.w, d.c, r, sx, sy, value);
    }
}

// Samples every image b at the ROI-local source coordinates of makeMap(b, roi), with interpolation
// Interp and border B, and passes each channel of the sample, in the source's working range,
// through makeValue(b). Writes extent(b, roiSize) pixels at the dst origin. src and dst layouts and
// types may differ.
template <BorderMode B, typename Interp, typename S, typename D, typename Extent, typename MakeMap,
          typename MakeValue>
RppStatus sampler_hip(Interp, S* src, RpptDescPtr srcDesc, D* dst, RpptDescPtr dstDesc,
                      Extent extent, RpptROIPtr roi, RpptRoiType roiType, Handle& handle,
                      MakeMap makeMap, MakeValue makeValue) {
    using Schedule = HipSamplerSchedule<MakeMap, Interp>;
    constexpr int P = Schedule::kPixelsPerThread;
    static_assert(P == 1 || P == 2 || P == 4 || P == 8);
    const dim3 block = Schedule::block();
    const dim3 grid = Schedule::grid(dstDesc->w, dstDesc->h, dstDesc->n, P);
    const HipPlaneSteps ss = hip_plane_steps(srcDesc), ds = hip_plane_steps(dstDesc);
    const RoiTensor rois = roi_tensor(roi, roiType, srcDesc);
    const auto launch = [&](auto pkd, auto channels) {
        sampler_hip_kernel<decltype(pkd)::value, decltype(channels)::value, Interp, B>
            <<<grid, block, 0, handle.GetStream()>>>(src, ss, dst, ds, extent, rois, makeMap,
                                                     makeValue);
    };
    using One = std::integral_constant<int, 1>;
    using Three = std::integral_constant<int, 3>;
    if (srcDesc->c == 1)
        launch(std::true_type{}, One{});
    else if (srcDesc->layout == RpptLayout::NHWC)
        launch(std::true_type{}, Three{});
    else
        launch(std::false_type{}, Three{});
    HIP_CHECK_LAUNCH_RETURN();
    return RPP_SUCCESS;
}

}  // namespace rpp

#endif  // RPP_DRIVER_SAMPLER_HIP_HPP
