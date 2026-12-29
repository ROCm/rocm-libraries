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
 * @file iteration.hpp
 * @brief Batch and row iteration for HOST image kernels.
 *
 * Resolves each image's ROI, derives element strides from the layout and
 * distributes work across images and independent rows using OpenMP.
 */

#ifndef RPP_DRIVER_CORE_CPU_ITERATION_HPP
#define RPP_DRIVER_CORE_CPU_ITERATION_HPP

#include <omp.h>

#include <cstddef>

#include "driver/core/nd.hpp"
#include "driver/core/roi.hpp"
#include "driver/core/voxel.hpp"
#include "rpp_cpu_common.hpp"

namespace rpp {

// Element offsets of a step along y, x and channel for a descriptor's layout.
struct PlaneSteps {
    std::ptrdiff_t h, w, c;
};

inline PlaneSteps plane_steps(RpptDescPtr d) {
    const bool pkd = d->layout == RpptLayout::NHWC;
    return {d->strides.hStride, pkd ? d->c : 1, pkd ? 1 : d->strides.cStride};
}

// Calls fn(y) for every row y of an image, across intraThreads threads when that is above 1.
// Rows must be independent: per-row state comes from y, never from the previous row.
template <typename Fn>
void for_each_row(int height, Rpp32u intraThreads, const Fn& fn) {
    // A parallel region has a cost even when its if clause keeps it on one thread. Without one,
    // omp_get_thread_num() in fn is that of the caller's region.
    if (intraThreads <= 1) {
        for (int y = 0; y < height; y++) fn(y);
        return;
    }
    omp_set_dynamic(0);
#pragma omp parallel for num_threads(intraThreads)
    for (int y = 0; y < height; y++) fn(y);
}

// Calls fn(b) for every sample b of a batch of n, in parallel when there is more than one. A single
// sample skips the parallel region, whose cost shows on small images.
template <typename Fn>
void for_each_sample(Handle& handle, int n, const Fn& fn) {
    if (n == 1) {
        fn(0);
        return;
    }
    omp_set_dynamic(0);
#pragma omp parallel for num_threads(handle.GetNumThreads())
    for (int b = 0; b < n; b++) fn(b);
}

// Calls fn(b, roi, intraThreads) for every image b of the batch, in parallel across images. roi is
// image b's ROI in XYWH, clipped to the src image (all of it when roiTensor is null), resolved
// without touching the caller's buffer. Pass intraThreads to for_each_row.
template <typename Fn>
RppStatus for_each_image(Handle& handle, RpptDescPtr srcDesc, RpptDescPtr dstDesc,
                         RpptROIPtr roiTensor, RpptRoiType roiType, const Fn& fn) {
    const int w = static_cast<int>(srcDesc->w), h = static_cast<int>(srcDesc->h);
    const int n = static_cast<int>(dstDesc->n);

    for_each_sample(handle, n, [&](int b) {
        const RoiRect r = roi_rect(roiTensor, b, roiType, w, h);
        RpptROI roi;
        roi.xywhROI = {{r.x, r.y}, r.w, r.h};
        fn(b, roi, get_intra_image_threads(handle, n, roi.xywhROI.roiHeight));
    });
    return RPP_SUCCESS;
}

// The voxel form of for_each_image: calls fn(b, box, intraThreads) for every volume b of the
// batch, box being its voxel_window. Pass intraThreads to for_each_row over the volume's rows.
template <typename Fn>
RppStatus for_each_volume(Handle& handle, const VoxelDesc& src, const VoxelDesc& dst,
                          const RpptROI3D* roiTensor, RpptRoi3DType roiType, const Fn& fn) {
    const int n = dst.n;

    for_each_sample(handle, n, [&](int b) {
        const RoiBox box = voxel_window(roiTensor, b, roiType, src, dst);
        fn(b, box, get_intra_image_threads(handle, n, src.planes() * box.d * box.h));
    });
    return RPP_SUCCESS;
}

// The ND form of for_each_image: calls fn(b, window, intraThreads) for every sample b of the batch.
// Pass intraThreads to for_each_row over the window's rows.
template <int N, typename Fn>
RppStatus for_each_nd_sample(Handle& handle, const NdBatch<N>& batch, const Fn& fn) {
    const int n = batch.dst.n;

    for_each_sample(handle, n, [&](int b) {
        const NdWindow<N> window = nd_window(batch, b);
        fn(b, window, get_intra_image_threads(handle, n, window.rows()));
    });
    return RPP_SUCCESS;
}

}  // namespace rpp

#endif  // RPP_DRIVER_CORE_CPU_ITERATION_HPP
