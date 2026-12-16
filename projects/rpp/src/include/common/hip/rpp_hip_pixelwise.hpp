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
 * @file rpp_hip_pixelwise.hpp
 * @brief HIP driver for operations that use all three channels of a pixel.
 *
 * Each thread loads eight RGB pixels into channel vectors, applies the operation across
 * channels and stores the result in the destination layout.
 */

#ifndef RPP_HIP_PIXELWISE_HPP
#define RPP_HIP_PIXELWISE_HPP

#include "rpp_hip_pixel_io.hpp"

namespace rpp {

// One thread handles 8 consecutive RGB pixels of one row (id_x) of one image (id_z). Strides are
// {n, c, h}; c is unused for a packed side. A null roi means the full src extent.
template <typename T, bool SrcPkd3, bool DstPkd3, typename MakeOp>
__global__ void pixelwise_hip_kernel(T* src, uint3 srcNCH, T* dst, uint3 dstNCH, int2 full,
                                     const RpptROI* roi, RpptRoiType roiType, MakeOp makeOp) {
    const int id_x = (hipBlockIdx_x * hipBlockDim_x + hipThreadIdx_x) * 8;
    const int id_y = hipBlockIdx_y * hipBlockDim_y + hipThreadIdx_y;
    const int id_z = hipBlockIdx_z * hipBlockDim_z + hipThreadIdx_z;
    const int2 size = roi ? roi_size(roi, id_z, roiType) : full;
    if (id_y >= size.y || id_x >= size.x) return;
    const int2 o = roi ? roi_origin(roi, id_z) : make_int2(0, 0);

    const uint srcIdx =
        id_z * srcNCH.x + (id_y + o.y) * srcNCH.z + (id_x + o.x) * (SrcPkd3 ? 3 : 1);
    const uint dstIdx = id_z * dstNCH.x + id_y * dstNCH.z + id_x * (DstPkd3 ? 3 : 1);
    d_float24 v;
    if constexpr (SrcPkd3)
        rpp_hip_load24_pkd3_and_unpack_to_float24_pln3(src + srcIdx, &v);
    else
        rpp_hip_load24_pln3_and_unpack_to_float24_pln3(src + srcIdx, srcNCH.y, &v);
    const auto op = makeOp(id_z);
    constexpr float kOffset = PixelTraits<T>::kOffset;
    for (int k = 0; k < 2; k++) {
        float4 r = v.f8[0].f4[k] + kOffset, g = v.f8[1].f4[k] + kOffset,
               b = v.f8[2].f4[k] + kOffset;
        op(r, g, b);
        v.f8[0].f4[k] = from_working<T>(r);
        v.f8[1].f4[k] = from_working<T>(g);
        v.f8[2].f4[k] = from_working<T>(b);
    }
    if constexpr (DstPkd3)
        rpp_hip_pack_float24_pln3_and_store24_pkd3(dst + dstIdx, &v);
    else
        rpp_hip_pack_float24_pln3_and_store24_pln3(dst + dstIdx, dstNCH.y, &v);
}

// Applies makeOp(i)(r, g, b) to every pixel of image i's ROI (the whole image when roi is null),
// for every image of the batch; the result is written at the dst origin. 3-channel images only, any
// NCHW/NHWC pair. The op takes its three channels by reference as float4, in T's working range.
template <typename T, typename MakeOp>
RppStatus pixelwise_hip(T* src, RpptDescPtr srcDesc, T* dst, RpptDescPtr dstDesc, RpptROIPtr roi,
                        RpptRoiType roiType, Handle& handle, MakeOp makeOp) {
    auto blocks = [](Rpp32u threads, Rpp32u perBlock) {
        return (threads + perBlock - 1) / perBlock;
    };
    const dim3 block(LOCAL_THREADS_X, LOCAL_THREADS_Y, LOCAL_THREADS_Z);
    const dim3 grid(blocks((dstDesc->w + 7) / 8, LOCAL_THREADS_X),
                    blocks(dstDesc->h, LOCAL_THREADS_Y), blocks(dstDesc->n, LOCAL_THREADS_Z));
    const uint3 srcNCH =
        make_uint3(srcDesc->strides.nStride, srcDesc->strides.cStride, srcDesc->strides.hStride);
    const uint3 dstNCH =
        make_uint3(dstDesc->strides.nStride, dstDesc->strides.cStride, dstDesc->strides.hStride);
    const int2 full = make_int2(srcDesc->w, srcDesc->h);
    hipStream_t stream = handle.GetStream();
    const bool srcPkd3 = srcDesc->layout == RpptLayout::NHWC;
    const bool dstPkd3 = dstDesc->layout == RpptLayout::NHWC;

    if (srcPkd3 && dstPkd3)
        pixelwise_hip_kernel<T, true, true>
            <<<grid, block, 0, stream>>>(src, srcNCH, dst, dstNCH, full, roi, roiType, makeOp);
    else if (srcPkd3)
        pixelwise_hip_kernel<T, true, false>
            <<<grid, block, 0, stream>>>(src, srcNCH, dst, dstNCH, full, roi, roiType, makeOp);
    else if (dstPkd3)
        pixelwise_hip_kernel<T, false, true>
            <<<grid, block, 0, stream>>>(src, srcNCH, dst, dstNCH, full, roi, roiType, makeOp);
    else
        pixelwise_hip_kernel<T, false, false>
            <<<grid, block, 0, stream>>>(src, srcNCH, dst, dstNCH, full, roi, roiType, makeOp);
    HIP_CHECK_LAUNCH_RETURN();
    return RPP_SUCCESS;
}

}  // namespace rpp

#endif  // RPP_HIP_PIXELWISE_HPP
