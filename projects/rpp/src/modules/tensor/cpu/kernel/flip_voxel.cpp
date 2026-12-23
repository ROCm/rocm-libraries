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

#include <type_traits>

#include "driver/copy/cpu.hpp"
#include "host_tensor_executors.hpp"

// Each row of a box is one run of pixels, copied or mirrored; depth and vertical flips pick the
// source row.
template <typename T>
RppStatus flip_voxel_host_tensor(T* srcPtr, RpptGenericDescPtr srcGenericDescPtr, T* dstPtr,
                                 RpptGenericDescPtr dstGenericDescPtr,
                                 const Rpp32u* horizontalTensor, const Rpp32u* verticalTensor,
                                 const Rpp32u* depthTensor, const RpptROI3D* roiGenericPtrSrc,
                                 RpptRoi3DType roiType, rpp::Handle& handle) {
    const rpp::VoxelDesc s = rpp::voxel_desc(srcGenericDescPtr);
    const rpp::VoxelDesc d = rpp::voxel_desc(dstGenericDescPtr);
    auto run = [&](auto elements) {
        constexpr int kElements = decltype(elements)::value;
        return rpp::for_each_volume(
            handle, s, d, roiGenericPtrSrc, roiType,
            [&](int b, const rpp::RoiBox& box, Rpp32u intraThreads) {
                const bool horizontal = horizontalTensor[b], vertical = verticalTensor[b];
                const bool depth = depthTensor[b];
                const T* srcVolume = srcPtr + b * s.nStride;
                T* dstVolume = dstPtr + b * d.nStride;
                const int rows = s.planes() * box.d * box.h;
                rpp::for_each_row(rows, intraThreads, [&](int r) {
                    const int p = r / (box.d * box.h), z = r / box.h % box.d, y = r % box.h;
                    const int srcZ = box.z + (depth ? box.d - 1 - z : z);
                    const int srcY = box.y + (vertical ? box.h - 1 - y : y);
                    rpp::move_pixels<kElements * sizeof(T)>(
                        srcVolume + p * s.cStride + srcZ * s.dStride + srcY * s.hStride +
                            box.x * kElements,
                        dstVolume + p * d.cStride + z * d.dStride + y * d.hStride, box.w,
                        horizontal);
                });
            });
    };
    if (s.elements() == 3) return run(std::integral_constant<int, 3>{});
    return run(std::integral_constant<int, 1>{});
}

template RppStatus flip_voxel_host_tensor(Rpp8u*, RpptGenericDescPtr, Rpp8u*, RpptGenericDescPtr,
                                          const Rpp32u*, const Rpp32u*, const Rpp32u*,
                                          const RpptROI3D*, RpptRoi3DType, rpp::Handle&);
template RppStatus flip_voxel_host_tensor(Rpp16f*, RpptGenericDescPtr, Rpp16f*, RpptGenericDescPtr,
                                          const Rpp32u*, const Rpp32u*, const Rpp32u*,
                                          const RpptROI3D*, RpptRoi3DType, rpp::Handle&);
template RppStatus flip_voxel_host_tensor(Rpp32f*, RpptGenericDescPtr, Rpp32f*, RpptGenericDescPtr,
                                          const Rpp32u*, const Rpp32u*, const Rpp32u*,
                                          const RpptROI3D*, RpptRoi3DType, rpp::Handle&);
template RppStatus flip_voxel_host_tensor(Rpp8s*, RpptGenericDescPtr, Rpp8s*, RpptGenericDescPtr,
                                          const Rpp32u*, const Rpp32u*, const Rpp32u*,
                                          const RpptROI3D*, RpptRoi3DType, rpp::Handle&);
