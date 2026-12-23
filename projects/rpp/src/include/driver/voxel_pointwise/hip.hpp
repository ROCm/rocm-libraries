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

/**
 * @file hip.hpp
 * @brief HIP driver for position-independent operations on voxel tensors.
 *
 * One kernel covers the batch: z indexes the rows' image, plane and depth slice, and each thread
 * applies the op to eight consecutive elements of a row.
 */

#ifndef RPP_DRIVER_VOXEL_POINTWISE_HIP_HPP
#define RPP_DRIVER_VOXEL_POINTWISE_HIP_HPP

#include "driver/core/voxel.hpp"
#include "driver/pointwise/hip.hpp"

namespace rpp {

template <typename T, typename MakeOp>
__global__ void voxel_pointwise_hip_kernel(T* src, VoxelDesc s, T* dst, VoxelDesc d,
                                           const RpptROI3D* roi, RpptRoi3DType roiType,
                                           MakeOp makeOp) {
    const int id_x = (hipBlockIdx_x * hipBlockDim_x + hipThreadIdx_x) * 8;
    const int y = hipBlockIdx_y * hipBlockDim_y + hipThreadIdx_y;
    const int slice = hipBlockIdx_z;
    const int z = slice % d.d, p = slice / d.d % s.planes(), b = slice / d.d / s.planes();
    const RoiBox box = voxel_window(roi, b, roiType, s, d);
    if (z >= box.d || y >= box.h || id_x >= box.w * s.elements()) return;
    const int n = box.w * s.elements() - id_x;

    T* in = src + b * s.nStride + p * s.cStride + (box.z + z) * s.dStride +
            (box.y + y) * s.hStride + box.x * s.elements() + id_x;
    T* out = dst + b * d.nStride + p * d.cStride + z * d.dStride + y * d.hStride + id_x;
    with_row_end(n, [&](auto full) {
        d_float8 v;
        load_elements8(full, in, n, &v);
        apply_op8<T, T, 1>(makeOp(b), &v, &v);
        store_elements8(full, out, n, &v);
    });
}

// dst = makeOp(b)(src) over volume b's ROI box, written at the dst origin. src and dst share a
// layout and channel count. roi and anything makeOp reads must be readable on the device.
template <typename T, typename MakeOp>
RppStatus voxel_pointwise_hip(T* src, const RpptGenericDesc* srcDesc, T* dst,
                              const RpptGenericDesc* dstDesc, const RpptROI3D* roi,
                              RpptRoi3DType roiType, Handle& handle, const MakeOp& makeOp) {
    const VoxelDesc s = voxel_desc(srcDesc), d = voxel_desc(dstDesc);
    using Schedule = HipBlockShape<>;
    const dim3 grid = Schedule::grid(d.w * d.elements(), d.h, d.n * d.planes() * d.d, 8);
    voxel_pointwise_hip_kernel<T>
        <<<grid, Schedule::block(), 0, handle.GetStream()>>>(src, s, dst, d, roi, roiType, makeOp);
    HIP_CHECK_LAUNCH_RETURN();
    return RPP_SUCCESS;
}

}  // namespace rpp

#endif  // RPP_DRIVER_VOXEL_POINTWISE_HIP_HPP
