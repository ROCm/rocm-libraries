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

// Each block computes a kTileW x kTileH tile of outputs for every channel from an input tile,
// padded by k/2, held in LDS as working-range floats with neighbours clamped to the ROI.
constexpr int kStencilTileW = 32, kStencilTileH = 8, kStencilMaxChannels = 3;

// The block's input tile origin, the image's ROI and op, all uniform across the block.
template <typename Op>
struct StencilBlock {
    int2 size, tile;
    const void* plane;
    Op op;
};

// Loads the (kTileH + k - 1) x pitch input tile of every channel into tile + c * planeSize.
template <typename T>
__device__ void load_stencil_tile(const T* img, HipPlaneSteps s, int channels, int2 size,
                                  int2 origin, int k, int pitch, float* tile, int planeSize) {
    const int rows = kStencilTileH + k - 1, n = rows * pitch;
    for (int t = hipThreadIdx_y * kStencilTileW + hipThreadIdx_x; t < n;
         t += kStencilTileW * kStencilTileH) {
        const int ty = t / pitch, tx = t - ty * pitch;
        const int y = min(max(origin.y + ty, 0), size.y - 1);
        const int x = min(max(origin.x + tx, 0), size.x - 1);
        const T* p = img + y * s.h + x * s.w;
        for (int c = 0; c < channels; c++) tile[c * planeSize + t] = to_working1(p[c * s.c]);
    }
}

// Builds makeOp(z) once per block into LDS. Returns false, for the whole block, when the tile lies
// outside the ROI.
template <typename T, typename MakeOp, typename Op>
__device__ bool begin_stencil_block(const T* src, HipPlaneSteps s, const RpptROI* roi,
                                    RpptRoiType roiType, const MakeOp& makeOp, int& z, int2& size,
                                    int2& out, const T*& img, Op& op) {
    z = hipBlockIdx_z;
    size = roi_size(roi, z, roiType);
    out = {static_cast<int>(hipBlockIdx_x) * kStencilTileW,
           static_cast<int>(hipBlockIdx_y) * kStencilTileH};
    if (out.x >= size.x || out.y >= size.y) return false;
    const int2 o = roi_origin(roi, z);
    img = src + z * s.n + o.y * s.h + o.x * s.w;
    if (hipThreadIdx_x == 0 && hipThreadIdx_y == 0) op = makeOp(z);
    return true;
}

// A separable op as a horizontal then a vertical pass over the LDS tile; k is a runtime value.
template <typename T, typename MakeOp>
__global__ void stencil_separable_hip_kernel(const T* __restrict__ src, HipPlaneSteps s,
                                             T* __restrict__ dst, HipPlaneSteps d, int channels,
                                             int k, const RpptROI* roi, RpptRoiType roiType,
                                             MakeOp makeOp) {
    using Op = std::decay_t<decltype(makeOp(0))>;
    extern __shared__ float lds[];
    __shared__ Op op;
    int z;
    int2 size, out;
    const T* img;
    if (!begin_stencil_block(src, s, roi, roiType, makeOp, z, size, out, img, op)) return;
    const int half = k / 2, rows = kStencilTileH + k - 1, pitch = kStencilTileW + k - 1;
    const int inSize = rows * pitch, hSize = rows * kStencilTileW;
    float* in = lds;
    float* h = lds + channels * inSize;
    load_stencil_tile(img, s, channels, size, int2{out.x - half, out.y - half}, k, pitch, in,
                      inSize);
    __syncthreads();
    const int tx = hipThreadIdx_x, ty = hipThreadIdx_y;
    for (int c = 0; c < channels; c++)
        for (int r = ty; r < rows; r += kStencilTileH) {
            const float* p = in + c * inSize + r * pitch + tx;
            float acc = op.first(p[0], 0);
            for (int j = 1; j < k; j++) acc = op.step(acc, p[j], j);
            h[c * hSize + r * kStencilTileW + tx] = acc;
        }
    __syncthreads();
    const int x = out.x + tx, y = out.y + ty;
    if (x >= size.x || y >= size.y) return;
    T* o = dst + z * d.n + y * d.h + x * d.w;
    for (int c = 0; c < channels; c++) {
        const float* p = h + c * hSize + ty * kStencilTileW + tx;
        float acc = op.first(p[0], 0);
        for (int i = 1; i < k; i++) acc = op.step(acc, p[i * kStencilTileW], i);
        o[c * d.c] = from_working1<T>(op.finish(acc));
    }
}

// The KxK window at p in an LDS tile of row pitch Pitch.
template <int K, int Pitch>
struct HipTileWindow {
    static constexpr int kSize = K;
    const float* p;
    __device__ float operator()(int i, int j) const {
        return p[i * Pitch + j];
    }
};

template <int K, typename T, typename MakeOp>
__global__ void stencil_window_hip_kernel(const T* __restrict__ src, HipPlaneSteps s,
                                          T* __restrict__ dst, HipPlaneSteps d, int channels,
                                          const RpptROI* roi, RpptRoiType roiType, MakeOp makeOp) {
    using Op = std::decay_t<decltype(makeOp(0))>;
    constexpr int kRows = kStencilTileH + K - 1, kPitch = kStencilTileW + K - 1;
    constexpr int kPlane = kRows * kPitch;
    __shared__ float tile[kStencilMaxChannels * kPlane];
    __shared__ Op op;
    int z;
    int2 size, out;
    const T* img;
    if (!begin_stencil_block(src, s, roi, roiType, makeOp, z, size, out, img, op)) return;
    load_stencil_tile(img, s, channels, size, int2{out.x - K / 2, out.y - K / 2}, K, kPitch, tile,
                      kPlane);
    __syncthreads();
    const int tx = hipThreadIdx_x, ty = hipThreadIdx_y, x = out.x + tx, y = out.y + ty;
    if (x >= size.x || y >= size.y) return;
    T* o = dst + z * d.n + y * d.h + x * d.w;
    for (int c = 0; c < channels; c++)
        o[c * d.c] =
            from_working1<T>(op(HipTileWindow<K, kPitch>{tile + c * kPlane + ty * kPitch + tx}));
}

// A params functor giving every image the same op.
template <typename Op>
struct SameOpHip {
    Op op;
    __host__ __device__ Op operator()(int) const {
        return op;
    }
};

// Applies makeOp(b), a KxK op, over the ROI of every image b, reading neighbours clamped to the
// ROI. The result is written at the dst origin; src and dst layouts may differ. Window ops take k
// in 3/5/7/9.
template <typename T, typename MakeOp>
RppStatus stencil_hip(T* src, RpptDescPtr srcDesc, T* dst, RpptDescPtr dstDesc, int k,
                      RpptROIPtr roi, RpptRoiType roiType, Handle& handle, MakeOp makeOp) {
    using Op = std::decay_t<decltype(makeOp(0))>;
    const int channels = static_cast<int>(srcDesc->c);
    if (channels > kStencilMaxChannels) return RPP_ERROR_NOT_IMPLEMENTED;
    const dim3 block(kStencilTileW, kStencilTileH, 1);
    const dim3 grid((dstDesc->w + kStencilTileW - 1) / kStencilTileW,
                    (dstDesc->h + kStencilTileH - 1) / kStencilTileH, dstDesc->n);
    if constexpr (is_separable<Op>::value) {
        const int rows = kStencilTileH + k - 1;
        const size_t lds =
            sizeof(float) * channels * rows * (kStencilTileW + k - 1 + kStencilTileW);
        if (lds > 60 * 1024) return RPP_ERROR_NOT_IMPLEMENTED;
        stencil_separable_hip_kernel<<<grid, block, lds, handle.GetStream()>>>(
            src, hip_plane_steps(srcDesc), dst, hip_plane_steps(dstDesc), channels, k, roi, roiType,
            makeOp);
    } else {
        if (k != 3 && k != 5 && k != 7 && k != 9) return RPP_ERROR_NOT_IMPLEMENTED;
        with_kernel_size(k, [&](auto K) {
            stencil_window_hip_kernel<K><<<grid, block, 0, handle.GetStream()>>>(
                src, hip_plane_steps(srcDesc), dst, hip_plane_steps(dstDesc), channels, roi,
                roiType, makeOp);
            return 0;
        });
    }
    HIP_CHECK_LAUNCH_RETURN();
    return RPP_SUCCESS;
}

}  // namespace rpp

#endif  // RPP_HIP_STENCIL_HPP
