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
 * @file cpu.hpp
 * @brief HOST driver for position-independent operations on voxel tensors.
 *
 * Runs the pointwise driver's row loop over every row of each volume's ROI box.
 */

#ifndef RPP_DRIVER_VOXEL_POINTWISE_CPU_HPP
#define RPP_DRIVER_VOXEL_POINTWISE_CPU_HPP

#include "driver/pointwise/cpu.hpp"

namespace rpp {

// dst = makeOp(b)(src) over volume b's ROI box, written at the dst origin. src and dst share a
// layout and channel count; the op sees one element at a time, whatever the channel.
template <typename T, typename MakeOp>
RppStatus voxel_pointwise_host(T* src, const RpptGenericDesc* srcDesc, T* dst,
                               const RpptGenericDesc* dstDesc, const RpptROI3D* roi,
                               RpptRoi3DType roiType, Handle& handle, const MakeOp& makeOp) {
    const VoxelDesc s = voxel_desc(srcDesc), d = voxel_desc(dstDesc);
    return for_each_volume(
        handle, s, d, roi, roiType, [&](int b, const RoiBox& box, Rpp32u intraThreads) {
            const auto op = makeOp(b);
            using Row = HostRow<T, T, std::decay_t<decltype(op)>, 1>;
            const T* srcBox =
                src + b * s.nStride + box.z * s.dStride + box.y * s.hStride + box.x * s.elements();
            T* dstBox = dst + b * d.nStride;
            const int rows = s.planes() * box.d * box.h, length = box.w * s.elements();
            for_each_row(rows, intraThreads, [&](int r) {
                const int p = r / (box.d * box.h), z = r / box.h % box.d, y = r % box.h;
                const T* in = srcBox + p * s.cStride + z * s.dStride + y * s.hStride;
                T* out = dstBox + p * d.cStride + z * d.dStride + y * d.hStride;
                Row::same(op, Srcs<T, 1>{{const_cast<T*>(in)}}, out, length);
            });
        });
}

}  // namespace rpp

#endif  // RPP_DRIVER_VOXEL_POINTWISE_CPU_HPP
