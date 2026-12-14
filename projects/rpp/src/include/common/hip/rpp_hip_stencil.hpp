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

#ifndef RPP_HIP_STENCIL_HPP
#define RPP_HIP_STENCIL_HPP

#include <hip/hip_runtime.h>

#include <type_traits>

#include "handle.hpp"
#include "rpp_hip_pointwise.hpp"
#include "rpp_stencil_ops.hpp"

namespace rpp {

template <typename T>
__device__ __forceinline__ float to_working1(T v) {
    return static_cast<float>(v) + PixelTraits<T>::kOffset;
}

// Clamps to T's working range, rounds integer types to nearest and shifts back to storage.
template <typename T>
__device__ __forceinline__ T from_working1(float x) {
    x = fminf(fmaxf(x, 0.0f), PixelTraits<T>::kMax);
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

// The window of one output pixel; neighbours are clamped to the ROI.
template <typename T>
struct HipWindow {
    const T* plane;  // the channel at the ROI origin
    uint hStride, wStride;
    int x0, y0, w, h;  // x0, y0: the top-left neighbour, before clamping
    __device__ float operator()(int i, int j) const {
        const int y = min(max(y0 + i, 0), h - 1), x = min(max(x0 + j, 0), w - 1);
        return to_working1(plane[y * hStride + x * wStride]);
    }
};

// One thread per output pixel of one image, over every channel.
template <typename T, typename MakeOp>
__global__ void stencil_hip_kernel(const T* src, HipPlaneSteps s, T* dst, HipPlaneSteps d,
                                   int channels, int k, const RpptROI* roi, RpptRoiType roiType,
                                   MakeOp makeOp) {
    const int x = hipBlockIdx_x * hipBlockDim_x + hipThreadIdx_x;
    const int y = hipBlockIdx_y * hipBlockDim_y + hipThreadIdx_y;
    const int z = hipBlockIdx_z;
    const int2 size = roi_size(roi, z, roiType);
    if (x >= size.x || y >= size.y) return;
    const int2 o = roi_origin(roi, z);
    const auto op = makeOp(z);
    const T* in = src + z * s.n + o.y * s.h + o.x * s.w;
    T* out = dst + z * d.n + y * d.h + x * d.w;
    for (int c = 0; c < channels; c++) {
        const HipWindow<T> w{in + c * s.c, s.h, s.w, x - k / 2, y - k / 2, size.x, size.y};
        out[c * d.c] = from_working1<T>(op(w));
    }
}

// A params functor giving every image the same op.
template <typename Op>
struct SameOpHip {
    Op op;
    __device__ Op operator()(int) const {
        return op;
    }
};

// Applies makeOp(b), a KxK window op, over the ROI of every image b; the result is written at
// the dst origin. src and dst layouts may differ.
template <typename T, typename MakeOp>
RppStatus stencil_hip(T* src, RpptDescPtr srcDesc, T* dst, RpptDescPtr dstDesc, int k,
                      RpptROIPtr roi, RpptRoiType roiType, Handle& handle, MakeOp makeOp) {
    const dim3 block(16, 16, 1);
    const dim3 grid((dstDesc->w + 15) / 16, (dstDesc->h + 15) / 16, dstDesc->n);
    stencil_hip_kernel<<<grid, block, 0, handle.GetStream()>>>(
        src, hip_plane_steps(srcDesc), dst, hip_plane_steps(dstDesc), static_cast<int>(srcDesc->c),
        k, roi, roiType, makeOp);
    HIP_CHECK_LAUNCH_RETURN();
    return RPP_SUCCESS;
}

}  // namespace rpp

#endif  // RPP_HIP_STENCIL_HPP
