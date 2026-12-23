/*
MIT License

Copyright (c) 2019 - 2026 Advanced Micro Devices, Inc.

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

#include "driver/core/hip/pixel_io.hpp"
#include "driver/core/hip/schedule.hpp"
#include "driver/core/hip/stage.hpp"
#include "driver/core/voxel.hpp"
#include "hip_tensor_executors.hpp"

namespace {

// One thread writes 8 pixels of E elements each. z indexes the rows' image, plane and depth slice.
template <typename T, int E>
__global__ void flip_voxel_hip_kernel(T* src, rpp::VoxelDesc s, T* dst, rpp::VoxelDesc d,
                                      const Rpp32u* horizontal, const Rpp32u* vertical,
                                      const Rpp32u* depth, const RpptROI3D* roi,
                                      RpptRoi3DType roiType) {
    const int x0 = (hipBlockIdx_x * hipBlockDim_x + hipThreadIdx_x) * 8;
    const int y = hipBlockIdx_y * hipBlockDim_y + hipThreadIdx_y;
    const int slice = hipBlockIdx_z;
    const int z = slice % d.d, p = slice / d.d % s.planes(), b = slice / d.d / s.planes();
    const rpp::RoiBox box = rpp::voxel_window(roi, b, roiType, s, d);
    if (z >= box.d || y >= box.h || x0 >= box.w) return;
    const int n = box.w - x0;
    const bool mirror = horizontal[b];
    const int srcZ = box.z + (depth[b] ? box.d - 1 - z : z);
    const int srcY = box.y + (vertical[b] ? box.h - 1 - y : y);

    const T* row =
        src + b * s.nStride + p * s.cStride + srcZ * s.dStride + srcY * s.hStride + box.x * E;
    T* out = dst + b * d.nStride + p * d.cStride + z * d.dStride + y * d.hStride + x0 * E;
    rpp::with_row_end(n, [&](auto full) {
        if constexpr (decltype(full)::value) {
            T e[8 * E];
            __builtin_memcpy(e, row + (mirror ? box.w - x0 - 8 : x0) * E, sizeof e);
            if (mirror)
                for (int px = 0; px < 4; px++)
                    for (int c = 0; c < E; c++) {
                        const T t = e[px * E + c];
                        e[px * E + c] = e[(7 - px) * E + c];
                        e[(7 - px) * E + c] = t;
                    }
            __builtin_memcpy(out, e, sizeof e);
        } else {
#pragma unroll
            for (int px = 0; px < 8; px++) {
                if (px >= n) continue;
                const int col = mirror ? box.w - 1 - x0 - px : x0 + px;
                for (int c = 0; c < E; c++) out[px * E + c] = row[col * E + c];
            }
        }
    });
}

}  // namespace

template <typename T>
RppStatus hip_exec_flip_voxel_tensor(T* srcPtr, RpptGenericDescPtr srcGenericDescPtr, T* dstPtr,
                                     RpptGenericDescPtr dstGenericDescPtr,
                                     const Rpp32u* horizontalTensor, const Rpp32u* verticalTensor,
                                     const Rpp32u* depthTensor, const RpptROI3D* roiGenericPtrSrc,
                                     RpptRoi3DType roiType, rpp::Handle& handle) {
    const rpp::VoxelDesc s = rpp::voxel_desc(srcGenericDescPtr);
    const rpp::VoxelDesc d = rpp::voxel_desc(dstGenericDescPtr);
    rpp::ScratchStage stage(handle);
    const Rpp32u* horizontal = stage.device(horizontalTensor, d.n);
    const Rpp32u* vertical = stage.device(verticalTensor, d.n);
    const Rpp32u* depth = stage.device(depthTensor, d.n);
    const RpptROI3D* roi = stage.device(roiGenericPtrSrc, d.n);
    RPP_RETURN_IF_ERROR(stage.status());

    using Schedule = rpp::HipBlockShape<>;
    const dim3 block = Schedule::block();
    const dim3 grid = Schedule::grid(d.w, d.h, d.n * d.planes() * d.d, 8);
    if (s.elements() == 3)
        flip_voxel_hip_kernel<T, 3><<<grid, block, 0, handle.GetStream()>>>(
            srcPtr, s, dstPtr, d, horizontal, vertical, depth, roi, roiType);
    else
        flip_voxel_hip_kernel<T, 1><<<grid, block, 0, handle.GetStream()>>>(
            srcPtr, s, dstPtr, d, horizontal, vertical, depth, roi, roiType);
    HIP_CHECK_LAUNCH_RETURN();
    return RPP_SUCCESS;
}

template RppStatus hip_exec_flip_voxel_tensor(Rpp8u*, RpptGenericDescPtr, Rpp8u*,
                                              RpptGenericDescPtr, const Rpp32u*, const Rpp32u*,
                                              const Rpp32u*, const RpptROI3D*, RpptRoi3DType,
                                              rpp::Handle&);
template RppStatus hip_exec_flip_voxel_tensor(half*, RpptGenericDescPtr, half*, RpptGenericDescPtr,
                                              const Rpp32u*, const Rpp32u*, const Rpp32u*,
                                              const RpptROI3D*, RpptRoi3DType, rpp::Handle&);
template RppStatus hip_exec_flip_voxel_tensor(Rpp32f*, RpptGenericDescPtr, Rpp32f*,
                                              RpptGenericDescPtr, const Rpp32u*, const Rpp32u*,
                                              const Rpp32u*, const RpptROI3D*, RpptRoi3DType,
                                              rpp::Handle&);
template RppStatus hip_exec_flip_voxel_tensor(Rpp8s*, RpptGenericDescPtr, Rpp8s*,
                                              RpptGenericDescPtr, const Rpp32u*, const Rpp32u*,
                                              const Rpp32u*, const RpptROI3D*, RpptRoi3DType,
                                              rpp::Handle&);
