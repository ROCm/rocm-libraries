/*
MIT License

Copyright (c) 2019 - 2025 Advanced Micro Devices, Inc.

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

#ifndef RPP_HIP_ROI_CONVERSION_H
#define RPP_HIP_ROI_CONVERSION_H

#include <hip/hip_runtime.h>

// TODO: Remove [[maybe_unused]] once these helpers are used in the codebase.

// LTRB to XYWH

[[maybe_unused]] static __global__ void roi_conversion_ltrb_to_xywh(int* roiTensorPtrSrc,
                                                                    int batchSize) {
    int id_x = (hipBlockIdx_x * hipBlockDim_x + hipThreadIdx_x) * 4;
    if (id_x / 4 >= batchSize) return;

    int4* roiTensorPtrSrc_i4;
    roiTensorPtrSrc_i4 = (int4*)&roiTensorPtrSrc[id_x];

    roiTensorPtrSrc_i4->z -= (roiTensorPtrSrc_i4->x - 1);
    roiTensorPtrSrc_i4->w -= (roiTensorPtrSrc_i4->y - 1);
}

[[maybe_unused]] static RppStatus hip_exec_roi_conversion_ltrb_to_xywh(RpptROIPtr roiTensorPtrSrc,
                                                                       rpp::Handle& handle) {
    int localThreads_x = 256;
    int localThreads_y = 1;
    int localThreads_z = 1;
    int globalThreads_x = handle.GetBatchSize();
    int globalThreads_y = 1;
    int globalThreads_z = 1;

    hipLaunchKernelGGL(roi_conversion_ltrb_to_xywh,
                       dim3(ceil((float)globalThreads_x / localThreads_x),
                            ceil((float)globalThreads_y / localThreads_y),
                            ceil((float)globalThreads_z / localThreads_z)),
                       dim3(localThreads_x, localThreads_y, localThreads_z), 0, handle.GetStream(),
                       (int*)roiTensorPtrSrc, globalThreads_x);
    HIP_CHECK_LAUNCH_RETURN();

    return RPP_SUCCESS;
}

// XYWH to LTRB

[[maybe_unused]] static __global__ void roi_conversion_xywh_to_ltrb(int* roiTensorPtrSrc,
                                                                    int batchSize) {
    int id_x = (hipBlockIdx_x * hipBlockDim_x + hipThreadIdx_x) * 4;
    if (id_x / 4 >= batchSize) return;

    int4* roiTensorPtrSrc_i4;
    roiTensorPtrSrc_i4 = (int4*)&roiTensorPtrSrc[id_x];

    roiTensorPtrSrc_i4->z += (roiTensorPtrSrc_i4->x - 1);
    roiTensorPtrSrc_i4->w += (roiTensorPtrSrc_i4->y - 1);
}

[[maybe_unused]] static RppStatus hip_exec_roi_conversion_xywh_to_ltrb(RpptROIPtr roiTensorPtrSrc,
                                                                       rpp::Handle& handle) {
    int localThreads_x = 256;
    int localThreads_y = 1;
    int localThreads_z = 1;
    int globalThreads_x = handle.GetBatchSize();
    int globalThreads_y = 1;
    int globalThreads_z = 1;

    hipLaunchKernelGGL(roi_conversion_xywh_to_ltrb,
                       dim3(ceil((float)globalThreads_x / localThreads_x),
                            ceil((float)globalThreads_y / localThreads_y),
                            ceil((float)globalThreads_z / localThreads_z)),
                       dim3(localThreads_x, localThreads_y, localThreads_z), 0, handle.GetStream(),
                       (int*)roiTensorPtrSrc, globalThreads_x);
    HIP_CHECK_LAUNCH_RETURN();

    return RPP_SUCCESS;
}

// LTFRBB to XYZWHD

__device__ __forceinline__ RpptRoiXyzwhd rpp_hip_roi3d_to_xyzwhd(const RpptROI3D* roiPtr,
                                                                 RpptRoi3DType roiType) {
    if (roiType == RpptRoi3DType::XYZWHD) return roiPtr->xyzwhdROI;

    const RpptRoiLtfrbb& ltfrbb = roiPtr->ltfrbbROI;
    RpptRoiXyzwhd xyzwhd;
    xyzwhd.xyz = ltfrbb.ltf;
    xyzwhd.roiWidth = ltfrbb.rbb.x - ltfrbb.ltf.x + 1;
    xyzwhd.roiHeight = ltfrbb.rbb.y - ltfrbb.ltf.y + 1;
    xyzwhd.roiDepth = ltfrbb.rbb.z - ltfrbb.ltf.z + 1;
    return xyzwhd;
}

#endif  // RPP_HIP_ROI_CONVERSION_H
