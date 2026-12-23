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
 * @file voxel.hpp
 * @brief The voxel tensor view shared by the HOST and HIP voxel kernels.
 */

#ifndef RPP_DRIVER_CORE_VOXEL_HPP
#define RPP_DRIVER_CORE_VOXEL_HPP

#include <cstddef>

#include "driver/core/roi.hpp"

namespace rpp {

// A 5D NCDHW or NDHWC tensor as planes of rows. Strides are in elements.
struct VoxelDesc {
    int n, c, d, h, w;
    bool packed;  // NDHWC
    std::size_t nStride, cStride, dStride, hStride;

    RPP_HOST_DEVICE int planes() const {
        return packed ? 1 : c;
    }
    // Elements per pixel within a row.
    RPP_HOST_DEVICE int elements() const {
        return packed ? c : 1;
    }
};

inline VoxelDesc voxel_desc(const RpptGenericDesc* desc) {
    const bool packed = desc->layout == RpptLayout::NDHWC;
    const int axis = packed ? 1 : 2;  // of depth, followed by height and width
    auto dim = [&](int i) { return static_cast<int>(desc->dims[i]); };
    return {dim(0),
            dim(packed ? 4 : 1),
            dim(axis),
            dim(axis + 1),
            dim(axis + 2),
            packed,
            desc->strides[0],
            packed ? 0 : desc->strides[1],
            desc->strides[axis],
            desc->strides[axis + 1]};
}

// ROI box b, clipped to src, with extents also clipped to dst, where it is written at the origin.
RPP_HOST_DEVICE inline RoiBox voxel_window(const RpptROI3D* roi, int b, RpptRoi3DType type,
                                           const VoxelDesc& src, const VoxelDesc& dst) {
    RoiBox r = roi_box(roi, b, type, src.w, src.h, src.d);
    r.w = r.w < dst.w ? r.w : dst.w;
    r.h = r.h < dst.h ? r.h : dst.h;
    r.d = r.d < dst.d ? r.d : dst.d;
    return r;
}

}  // namespace rpp

#endif  // RPP_DRIVER_CORE_VOXEL_HPP
