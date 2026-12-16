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
 * @file rpp_hip_pixel_io.hpp
 * @brief ROI, stride and pixel conversion helpers for HIP kernels.
 *
 * Reads ROI dimensions and origins, maps tensor layouts to element strides,
 * and converts scalar and vector values between storage and working ranges.
 */

#ifndef RPP_HIP_PIXEL_IO_HPP
#define RPP_HIP_PIXEL_IO_HPP

#include <hip/hip_runtime.h>

#include <type_traits>

#include "handle.hpp"
#include "rpp_hip_load_store.hpp"
#include "rpp_pixel_traits.hpp"

namespace rpp {

// Image n's ROI {width, height}; kernels read the origin only after the bounds check.
__device__ __forceinline__ int2 roi_size(const RpptROI* roi, int n, RpptRoiType type) {
    const RpptROI& r = roi[n];
    if (type == RpptRoiType::LTRB)
        return {r.ltrbROI.rb.x - r.ltrbROI.lt.x + 1, r.ltrbROI.rb.y - r.ltrbROI.lt.y + 1};
    return {r.xywhROI.roiWidth, r.xywhROI.roiHeight};
}

// Image n's ROI origin; ltrbROI.lt and xywhROI.xy share storage.
__device__ __forceinline__ int2 roi_origin(const RpptROI* roi, int n) {
    return {roi[n].xywhROI.xy.x, roi[n].xywhROI.xy.y};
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

// Element offsets of a step along n, y, x and channel for a descriptor's layout.
struct HipPlaneSteps {
    uint n, h, w, c;
};

inline HipPlaneSteps hip_plane_steps(RpptDescPtr d) {
    const bool pkd = d->layout == RpptLayout::NHWC;
    return {d->strides.nStride, d->strides.hStride, pkd ? d->c : 1, pkd ? 1 : d->strides.cStride};
}

}  // namespace rpp

#endif  // RPP_HIP_PIXEL_IO_HPP
