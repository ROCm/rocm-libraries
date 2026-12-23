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
 * @file pixel_io.hpp
 * @brief ROI, stride and pixel conversion helpers for HIP kernels.
 *
 * Reads ROI dimensions and origins, maps tensor layouts to element strides,
 * and converts scalar and vector values between storage and working ranges.
 */

#ifndef RPP_DRIVER_CORE_HIP_PIXEL_IO_HPP
#define RPP_DRIVER_CORE_HIP_PIXEL_IO_HPP

#include <hip/hip_runtime.h>

#include <type_traits>

#include "driver/core/pixel_traits.hpp"
#include "driver/core/roi.hpp"
#include "handle.hpp"
#include "rpp_hip_load_store.hpp"

namespace rpp {

// The batch's ROIs as kernels read them, clipped to the image by roi_rect. A null tensor means the
// full image.
struct RoiTensor {
    const RpptROI* rois;
    RpptRoiType type;
    int w, h;

    // Image b's ROI {width, height}.
    RPP_HOST_DEVICE int2 size(int b) const {
        const RoiRect r = roi_rect(rois, b, type, w, h);
        return make_int2(r.w, r.h);
    }
    // Image b's ROI origin.
    RPP_HOST_DEVICE int2 origin(int b) const {
        const RoiRect r = roi_rect(rois, b, type, w, h);
        return make_int2(r.x, r.y);
    }
};

inline RoiTensor roi_tensor(const RpptROI* rois, RpptRoiType type, RpptDescPtr srcDesc) {
    return {rois, type, static_cast<int>(srcDesc->w), static_cast<int>(srcDesc->h)};
}

// Clamps a working-range result to T's range (unless Clamp is false) and shifts it back to T's
// storage range.
template <typename T, bool Clamp = true>
__device__ __forceinline__ float4 from_working(float4 x) {
    constexpr float kOffset = PixelTraits<T>::kOffset, kMax = PixelTraits<T>::kMax;
    if constexpr (Clamp)
        x = make_float4(fminf(fmaxf(x.x, 0.0f), kMax), fminf(fmaxf(x.y, 0.0f), kMax),
                        fminf(fmaxf(x.z, 0.0f), kMax), fminf(fmaxf(x.w, 0.0f), kMax));
    // The I8 store truncates toward zero; round here so I8 matches U8 and HOST.
    if constexpr (std::is_same_v<T, schar>)
        x = make_float4(rintf(x.x), rintf(x.y), rintf(x.z), rintf(x.w));
    return x - kOffset;
}

// One element in T's working range.
template <typename T>
__device__ __forceinline__ float to_working1(T v) {
    return static_cast<float>(v) + PixelTraits<T>::kOffset;
}

// Clamps to T's working range (floats only when Clamp is set), rounds integer types to nearest and
// shifts back to storage.
template <typename T, bool Clamp = true>
__device__ __forceinline__ T from_working1(float x) {
    if (Clamp || std::is_integral_v<T>) x = fminf(fmaxf(x, 0.0f), PixelTraits<T>::kMax);
    if constexpr (std::is_integral_v<T>)
        return static_cast<T>(rintf(x) - PixelTraits<T>::kOffset);
    else
        return static_cast<T>(x);
}

// Copies between p and the 8-pixel buffer buf the pixels below n: C interleaved channels when Pkd,
// else C planes, pStep apart in p and 8 apart in buf. The fixed trip count keeps buf in registers.
template <int C, bool Pkd, bool Load, typename T>
__device__ __forceinline__ void copy_partial8(T* p, uint pStep, int n, T* buf) {
#pragma unroll
    for (int i = 0; i < 8; i++) {
        if (i >= n) continue;
#pragma unroll
        for (int c = 0; c < C; c++) {
            T& a = p[Pkd ? i * C + c : c * pStep + i];
            T& b = buf[Pkd ? i * C + c : c * 8 + i];
            if constexpr (Load)
                b = a;
            else
                a = b;
        }
    }
}

// Runs body(full) for a thread whose row holds n more pixels from its first, with full a
// std::true_type when it holds all 8. The two cases compile separately, so full blocks pay nothing
// for the row end.
template <typename Body>
__device__ __forceinline__ void with_row_end(int n, const Body& body) {
    if (n >= 8)
        body(std::true_type{});
    else
        body(std::false_type{});
}

// Calls load(p, planeStep) to read 8 pixels. When the row holds only n of them (Full is
// false_type) it reads a copy instead, so nothing past the row is touched.
template <int C, bool Pkd, typename Full, typename T, typename Load>
__device__ __forceinline__ void load_row8(Full, T* p, uint planeStep, int n, const Load& load) {
    if constexpr (Full::value) {
        load(p, planeStep);
    } else {
        alignas(16) T buf[C * 8] = {};
        copy_partial8<C, Pkd, true>(p, planeStep, n, buf);
        load(buf, 8u);
    }
}

// The same for store(p, planeStep), which writes 8 pixels.
template <int C, bool Pkd, typename Full, typename T, typename Store>
__device__ __forceinline__ void store_row8(Full, T* p, uint planeStep, int n, const Store& store) {
    if constexpr (Full::value) {
        store(p, planeStep);
    } else {
        alignas(16) T buf[C * 8];
        store(buf, 8u);
        copy_partial8<C, Pkd, false>(p, planeStep, n, buf);
    }
}

// Element offsets of a step along n, y, x and channel for a descriptor's layout.
struct HipPlaneSteps {
    uint n, h, w, c;
};

inline HipPlaneSteps hip_plane_steps(RpptDescPtr d) {
    const bool pkd = d->layout == RpptLayout::NHWC;
    return {d->strides.nStride, d->strides.hStride, pkd ? d->c : 1, pkd ? 1 : d->strides.cStride};
}

}  // namespace rpp

#endif  // RPP_DRIVER_CORE_HIP_PIXEL_IO_HPP
