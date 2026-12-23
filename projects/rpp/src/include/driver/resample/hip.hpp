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
 * @file hip.hpp
 * @brief HIP driver for resampling with filters that widen as the image shrinks.
 *
 * Each block filters the source rows its output tile needs along x into local memory, then along
 * y, so no intermediate image is stored.
 */

#ifndef RPP_DRIVER_RESAMPLE_HIP_HPP
#define RPP_DRIVER_RESAMPLE_HIP_HPP

#include <hip/hip_runtime.h>

#include "driver/core/hip/pixel_io.hpp"
#include "driver/core/hip/schedule.hpp"
#include "driver/core/hip/stage.hpp"
#include "driver/resample/ops.hpp"
#include "handle.hpp"

namespace rpp {

/**
 * @brief Default tuning of the two-pass HIP resample driver (resample_hip). Override it by
 * specializing HipResampleSchedule.
 *
 * Each block writes a kBlockX x kBlockY tile, one pixel per thread, keeping the filtered source rows
 * of the tile in local memory. The driver halves the tile height until those rows fit kMaxRows.
 *
 * Settings:
 * - block shape (HipBlockShape<32, 8>): the tallest tile.
 * - kMaxRows: source rows a tile can hold in local memory.
 * - kMaxTaps: widest filter window that uses local memory.
 * - kDirectTaps: windows of at most this many texels skip local memory.
 *
 * A window over kMaxTaps, or a tile too tall even at one row, also runs without local memory.
 */
struct HipResampleDefaultSchedule : HipBlockShape<32, 8> {
    /** @brief Source rows a tile can hold in local memory. */
    static constexpr int kMaxRows = 80;
    /** @brief Widest filter window, in texels, that uses local memory. */
    static constexpr int kMaxTaps = 64;
    /** @brief Windows of at most this many texels are sampled directly. */
    static constexpr int kDirectTaps = 4;
};

/**
 * @brief Schedule resample_hip uses with value functor MakeValue.
 *
 * To override, specialize in the operator's kernel file, derive from HipResampleDefaultSchedule and
 * redeclare only what changes: kMaxRows, kMaxTaps or kDirectTaps. A different block shape needs the
 * HipBlockShape members redeclared too.
 *
 * @tparam MakeValue The executor's value functor.
 */
template <typename MakeValue>
struct HipResampleSchedule : HipResampleDefaultSchedule {};

// One axis of an image: output i reads `taps` texels from first(i), clamped to the ROI.
struct FilterAxis {
    ScaleAxis coord;
    FilterWindow window;
    ScaledFilter filter;
    int n;

    __device__ static FilterAxis make(ScaledFilter filter, int n, int d, bool mirror) {
        const ScaleAxis coord = ScaleAxis::make(n, d, mirror);
        return {coord, FilterWindow::make(filter, coord.ratio()), filter, n};
    }
    __device__ int first(int i) const {
        return window.first(coord(i));
    }
    __device__ float weight(int i, int t) const {
        const float s = coord(i);
        return filter((static_cast<float>(window.first(s) + t) - s) * window.scale);
    }
    __device__ int texel(int i) const {
        return min(max(i, 0), n - 1);
    }
};

// What a thread needs of image z.
struct ResampleImage {
    int2 out, origin;
    FilterAxis x, y;
    bool empty;

    __device__ static ResampleImage make(int z, const SizeExtent& extent, const Rpp32u* mirror,
                                         ScaledFilter filter, RoiTensor rois) {
        const int2 size = rois.size(z), out = extent(z, size);
        ResampleImage image{};
        image.empty = size.x <= 0 || size.y <= 0 || out.x <= 0 || out.y <= 0;
        if (image.empty) return image;
        image.out = out;
        image.origin = rois.origin(z);
        image.x = FilterAxis::make(filter, size.x, out.x, mirror && mirror[z]);
        image.y = FilterAxis::make(filter, size.y, out.y, false);
        return image;
    }
};

template <int C, typename D, typename Value>
__device__ __forceinline__ void store_channels(D* out, HipPlaneSteps d, const float (&v)[C],
                                               const Value& value) {
#pragma unroll
    for (int c = 0; c < C; c++)
        out[c * d.c] = from_working1<D, !StoresUnclamped<Value>::value>(value(v[c], c));
}

// Tiled two-pass form. The block height is the launch's, at most Schedule::kBlockY.
template <int C, typename Schedule, typename S, typename D, typename MakeValue>
__global__ void resample_tile_kernel(const S* __restrict__ src, HipPlaneSteps s,
                                     D* __restrict__ dst, HipPlaneSteps d, ScaledFilter filter,
                                     SizeExtent extent, const Rpp32u* mirror, RoiTensor rois,
                                     MakeValue makeValue) {
    constexpr int TX = Schedule::kBlockX;
    constexpr int kRows = Schedule::kMaxRows, kTaps = Schedule::kMaxTaps;
    __shared__ float weightX[kTaps][TX];
    __shared__ float weightY[kTaps][Schedule::kBlockY];
    __shared__ float rows[kRows][TX][C];

    const int TY = hipBlockDim_y, threads = TX * TY;
    const int tx = hipThreadIdx_x, ty = hipThreadIdx_y, id = ty * TX + tx, z = hipBlockIdx_z;
    const int x0 = hipBlockIdx_x * TX, y0 = hipBlockIdx_y * TY;
    const ResampleImage image = ResampleImage::make(z, extent, mirror, filter, rois);
    if (image.empty || x0 >= image.out.x || y0 >= image.out.y) return;
    const FilterAxis &ax = image.x, &ay = image.y;
    const int x = x0 + tx, y = y0 + ty, yLast = min(y0 + TY, image.out.y) - 1;
    const int rowBase = ay.first(y0), rowCount = ay.first(yLast) + ay.window.taps - rowBase;

    for (int t = ty; t < ax.window.taps; t += TY) weightX[t][tx] = ax.weight(x, t);
    for (int i = id; i < ay.window.taps * TY; i += threads)
        weightY[i / TY][i % TY] = ay.weight(y0 + i % TY, i / TY);
    __syncthreads();

    if (x < image.out.x) {
        const S* in = src + z * s.n + image.origin.y * s.h + image.origin.x * s.w;
        const int firstX = ax.first(x);
        for (int r = ty; r < rowCount; r += TY) {
            const S* row = in + ay.texel(rowBase + r) * s.h;
            float acc[C] = {}, sum = 0.0f;
            for (int t = 0; t < ax.window.taps; t++) {
                const float w = weightX[t][tx];
                const S* p = row + ax.texel(firstX + t) * s.w;
                sum += w;
#pragma unroll
                for (int c = 0; c < C; c++) acc[c] += to_working1(p[c * s.c]) * w;
            }
            const float inv = 1.0f / sum;
#pragma unroll
            for (int c = 0; c < C; c++) rows[r][tx][c] = acc[c] * inv;
        }
    }
    __syncthreads();

    if (x >= image.out.x || y >= image.out.y) return;
    const int firstRow = ay.first(y) - rowBase;
    float acc[C] = {}, sum = 0.0f;
    for (int t = 0; t < ay.window.taps; t++) {
        const float w = weightY[t][ty];
        sum += w;
#pragma unroll
        for (int c = 0; c < C; c++) acc[c] += rows[firstRow + t][tx][c] * w;
    }
    const float inv = 1.0f / sum;
#pragma unroll
    for (int c = 0; c < C; c++) acc[c] *= inv;
    store_channels(dst + z * d.n + y * d.h + x * d.w, d, acc, makeValue(z));
}

// Direct form for windows of any size: each thread filters the whole window of one pixel.
template <int C, typename S, typename D, typename MakeValue>
__global__ void resample_direct_kernel(const S* __restrict__ src, HipPlaneSteps s,
                                       D* __restrict__ dst, HipPlaneSteps d, ScaledFilter filter,
                                       SizeExtent extent, const Rpp32u* mirror, RoiTensor rois,
                                       MakeValue makeValue) {
    const int x = hipBlockIdx_x * hipBlockDim_x + hipThreadIdx_x;
    const int y = hipBlockIdx_y * hipBlockDim_y + hipThreadIdx_y;
    const int z = hipBlockIdx_z;
    const ResampleImage image = ResampleImage::make(z, extent, mirror, filter, rois);
    if (image.empty || x >= image.out.x || y >= image.out.y) return;
    const FilterAxis &ax = image.x, &ay = image.y;
    const S* in = src + z * s.n + image.origin.y * s.h + image.origin.x * s.w;
    const int firstX = ax.first(x), firstY = ay.first(y);
    float acc[C] = {}, sum = 0.0f;
    for (int i = 0; i < ax.window.taps; i++) {
        const float wx = ax.weight(x, i);
        const S* column = in + ax.texel(firstX + i) * s.w;
        for (int j = 0; j < ay.window.taps; j++) {
            const float w = wx * ay.weight(y, j);
            const S* p = column + ay.texel(firstY + j) * s.h;
            sum += w;
#pragma unroll
            for (int c = 0; c < C; c++) acc[c] += to_working1(p[c * s.c]) * w;
        }
    }
    const float inv = 1.0f / sum;
#pragma unroll
    for (int c = 0; c < C; c++) acc[c] *= inv;
    store_channels(dst + z * d.n + y * d.h + x * d.w, d, acc, makeValue(z));
}

// The tallest block, a power of two up to maxHeight, whose source rows fit maxRows for every image
// of the batch; 0 for the direct form.
inline int resample_block_height(ScaledFilter filter, SizeExtent extent, RoiTensor rois, int batch,
                                 int maxHeight, int maxRows, int maxTaps, int directTaps) {
    float ratioY = 1.0f, ratioX = 1.0f;
    for (int b = 0; b < batch; b++) {
        const int2 size = rois.size(b);
        if (extent.w(b) > 0) ratioX = std::max(ratioX, static_cast<float>(size.x) / extent.w(b));
        if (extent.h(b) > 0) ratioY = std::max(ratioY, static_cast<float>(size.y) / extent.h(b));
    }
    const int tapsX = FilterWindow::make(filter, ratioX).taps;
    const int tapsY = FilterWindow::make(filter, ratioY).taps;
    if (tapsX > maxTaps || tapsY > maxTaps || tapsX * tapsY <= directTaps) return 0;
    int height = maxHeight;
    // One row of slack for the rounding of the first and last windows.
    while (height > 0 && tapsY + static_cast<int>(ceilf((height - 1) * ratioY)) + 1 > maxRows)
        height /= 2;
    return height;
}

// Resizes each image's ROI to extent with a ScaledFilter, flipped left to right where mirror is
// set, and passes each channel through makeValue(b). Edge texels repeat outside the ROI. The result
// is written at the dst origin; src and dst layouts and types may differ.
template <typename S, typename D, typename MakeValue>
RppStatus resample_hip(ScaledFilter filter, S* src, RpptDescPtr srcDesc, D* dst,
                       RpptDescPtr dstDesc, SizeExtent extent, const Rpp32u* mirror, RpptROIPtr roi,
                       RpptRoiType roiType, Handle& handle, MakeValue makeValue) {
    using Schedule = HipResampleSchedule<MakeValue>;
    const int batch = static_cast<int>(dstDesc->n);
    const RoiTensor rois = roi_tensor(roi, roiType, srcDesc);
    std::vector<RpptROI> hostRoi;
    std::vector<RpptImagePatch> hostSizes;
    RoiTensor hostRois = rois;
    if (roi) {
        RPP_RETURN_IF_ERROR(read_on_host(handle, roi, batch, hostRoi));
        hostRois.rois = hostRoi.data();
    }
    RPP_RETURN_IF_ERROR(read_on_host(handle, extent.sizes, batch, hostSizes));
    const int height = resample_block_height(filter, {hostSizes.data(), extent.maxW, extent.maxH},
                                             hostRois, batch, Schedule::kBlockY, Schedule::kMaxRows,
                                             Schedule::kMaxTaps, Schedule::kDirectTaps);
    const HipPlaneSteps s = hip_plane_steps(srcDesc), d = hip_plane_steps(dstDesc);
    const auto launch = [&](auto channels) {
        constexpr int C = decltype(channels)::value;
        if (height == 0) {
            const dim3 grid = Schedule::grid(dstDesc->w, dstDesc->h, batch, 1);
            resample_direct_kernel<C><<<grid, Schedule::block(), 0, handle.GetStream()>>>(
                src, s, dst, d, filter, extent, mirror, rois, makeValue);
        } else {
            constexpr int kX = Schedule::kBlockX;
            const dim3 block(kX, height);
            const dim3 grid((dstDesc->w + kX - 1) / kX, (dstDesc->h + height - 1) / height, batch);
            resample_tile_kernel<C, Schedule><<<grid, block, 0, handle.GetStream()>>>(
                src, s, dst, d, filter, extent, mirror, rois, makeValue);
        }
        HIP_CHECK_LAUNCH_RETURN();
        return RPP_SUCCESS;
    };
    if (srcDesc->c == 1) return launch(std::integral_constant<int, 1>{});
    return launch(std::integral_constant<int, 3>{});
}

}  // namespace rpp

#endif  // RPP_DRIVER_RESAMPLE_HIP_HPP
