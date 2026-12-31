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
 * @brief HIP driver for operations that use all three channels of a pixel.
 *
 * Each thread loads eight RGB pixels into channel vectors, applies the operation across
 * channels and stores the result in the destination layout.
 */

#ifndef RPP_DRIVER_PIXELWISE_HIP_HPP
#define RPP_DRIVER_PIXELWISE_HIP_HPP

#include "driver/core/hip/pixel_io.hpp"
#include "driver/core/hip/schedule.hpp"

namespace rpp {

/**
 * @brief Tuning of pixelwise_hip for the params functor MakeOp: only the thread block shape, 16x16
 * by default. Each thread handles 8 adjacent pixels of one row.
 *
 * To override, specialize in the operator's kernel file and derive from HipBlockShape<X, Y>.
 *
 * @tparam MakeOp The executor's params functor.
 */
template <typename MakeOp>
struct HipPixelwiseSchedule : HipBlockShape<> {};

// Ops that only move or replace stored values set this to be called with (T& r, T& g, T& b) on one
// pixel's elements as they are stored, so nothing is converted to float, rounded or clamped.
template <typename Op>
struct HipOpOnStoredValues : std::false_type {};

// Applies op to the first n (at most 8) pixels moved from s to d as stored elements.
template <typename T, bool SrcPkd3, bool DstPkd3, typename Full, typename Op>
__device__ __forceinline__ void apply_stored8(Full full, const Op& op, T* s, uint sC, T* d, uint dC,
                                              int n) {
    T in[24], out[24];
    load_row8<3, SrcPkd3>(full, s, sC, n, [&](T* p, uint step) {
        if constexpr (SrcPkd3)
            __builtin_memcpy(in, p, sizeof(in));
        else
            for (int c = 0; c < 3; c++) __builtin_memcpy(in + 8 * c, p + c * step, 8 * sizeof(T));
    });
    // Element c of pixel px.
    auto at = [](bool pkd3, int px, int c) { return pkd3 ? 3 * px + c : 8 * c + px; };
#pragma unroll
    for (int px = 0; px < 8; px++) {
        T r = in[at(SrcPkd3, px, 0)], g = in[at(SrcPkd3, px, 1)], b = in[at(SrcPkd3, px, 2)];
        op(r, g, b);
        out[at(DstPkd3, px, 0)] = r;
        out[at(DstPkd3, px, 1)] = g;
        out[at(DstPkd3, px, 2)] = b;
    }
    store_row8<3, DstPkd3>(full, d, dC, n, [&](T* p, uint step) {
        if constexpr (DstPkd3)
            __builtin_memcpy(p, out, sizeof(out));
        else
            for (int c = 0; c < 3; c++) __builtin_memcpy(p + c * step, out + 8 * c, 8 * sizeof(T));
    });
}

// One thread handles 8 consecutive RGB pixels of one row (id_x) of one image (id_z). Strides are
// {n, c, h}; c is unused for a packed side.
template <typename T, bool SrcPkd3, bool DstPkd3, typename MakeOp>
__global__ void pixelwise_hip_kernel(T* src, uint3 srcNCH, T* dst, uint3 dstNCH, RoiTensor rois,
                                     MakeOp makeOp) {
    const int id_x = (hipBlockIdx_x * hipBlockDim_x + hipThreadIdx_x) * 8;
    const int id_y = hipBlockIdx_y * hipBlockDim_y + hipThreadIdx_y;
    const int id_z = hipBlockIdx_z * hipBlockDim_z + hipThreadIdx_z;
    const int2 size = rois.size(id_z);
    if (id_y >= size.y || id_x >= size.x) return;
    const int n = size.x - id_x;
    const int2 o = rois.origin(id_z);

    const uint srcIdx =
        id_z * srcNCH.x + (id_y + o.y) * srcNCH.z + (id_x + o.x) * (SrcPkd3 ? 3 : 1);
    const uint dstIdx = id_z * dstNCH.x + id_y * dstNCH.z + id_x * (DstPkd3 ? 3 : 1);
    with_row_end(n, [&](auto full) {
        if constexpr (HipOpOnStoredValues<decltype(makeOp(0))>::value) {
            apply_stored8<T, SrcPkd3, DstPkd3>(full, makeOp(id_z), src + srcIdx, srcNCH.y,
                                               dst + dstIdx, dstNCH.y, n);
        } else {
            d_float24 v;
            load_row8<3, SrcPkd3>(full, src + srcIdx, srcNCH.y, n, [&](T* p, uint step) {
                if constexpr (SrcPkd3)
                    rpp_hip_load24_pkd3_and_unpack_to_float24_pln3(p, &v);
                else
                    rpp_hip_load24_pln3_and_unpack_to_float24_pln3(p, step, &v);
            });
            const auto op = makeOp(id_z);
            constexpr float kOffset = PixelTraits<T>::kOffset;
            constexpr bool kClamp = !StoresUnclamped<std::decay_t<decltype(op)>>::value;
            if constexpr (PixelwiseToOneChannel<std::decay_t<decltype(op)>>::value) {
                d_float8 one;
                for (int k = 0; k < 2; k++)
                    one.f4[k] = from_working<T, kClamp>(op(
                        v.f8[0].f4[k] + kOffset, v.f8[1].f4[k] + kOffset, v.f8[2].f4[k] + kOffset));
                store_row8<1, false>(full, dst + dstIdx, 0, n,
                                     [&](T* p, uint) { rpp_hip_pack_float8_and_store8(p, &one); });
            } else {
                for (int k = 0; k < 2; k++) {
                    float4 r = v.f8[0].f4[k] + kOffset, g = v.f8[1].f4[k] + kOffset,
                           b = v.f8[2].f4[k] + kOffset;
                    op(r, g, b);
                    v.f8[0].f4[k] = from_working<T, kClamp>(r);
                    v.f8[1].f4[k] = from_working<T, kClamp>(g);
                    v.f8[2].f4[k] = from_working<T, kClamp>(b);
                }
                store_row8<3, DstPkd3>(full, dst + dstIdx, dstNCH.y, n, [&](T* p, uint step) {
                    if constexpr (DstPkd3)
                        rpp_hip_pack_float24_pln3_and_store24_pkd3(p, &v);
                    else
                        rpp_hip_pack_float24_pln3_and_store24_pln3(p, step, &v);
                });
            }
        }
    });
}

// Applies makeOp(i)(r, g, b) to every pixel of image i's ROI (the whole image when roi is null),
// for every image of the batch; the result is written at the dst origin. 3-channel images only, any
// NCHW/NHWC pair. The op takes its three channels by reference as float4, in T's working range, or
// as stored elements when HipOpOnStoredValues is set.
template <typename T, typename MakeOp>
RppStatus pixelwise_hip(T* src, RpptDescPtr srcDesc, T* dst, RpptDescPtr dstDesc, RpptROIPtr roi,
                        RpptRoiType roiType, Handle& handle, MakeOp makeOp) {
    using Schedule = HipPixelwiseSchedule<MakeOp>;
    const dim3 block = Schedule::block();
    const dim3 grid = Schedule::grid(dstDesc->w, dstDesc->h, dstDesc->n, 8);
    const uint3 srcNCH =
        make_uint3(srcDesc->strides.nStride, srcDesc->strides.cStride, srcDesc->strides.hStride);
    const uint3 dstNCH =
        make_uint3(dstDesc->strides.nStride, dstDesc->strides.cStride, dstDesc->strides.hStride);
    const RoiTensor rois = roi_tensor(roi, roiType, srcDesc);
    hipStream_t stream = handle.GetStream();
    const bool srcPkd3 = srcDesc->layout == RpptLayout::NHWC;
    const bool dstPkd3 = dstDesc->c == 3 && dstDesc->layout == RpptLayout::NHWC;

    if (srcPkd3 && dstPkd3)
        pixelwise_hip_kernel<T, true, true>
            <<<grid, block, 0, stream>>>(src, srcNCH, dst, dstNCH, rois, makeOp);
    else if (srcPkd3)
        pixelwise_hip_kernel<T, true, false>
            <<<grid, block, 0, stream>>>(src, srcNCH, dst, dstNCH, rois, makeOp);
    else if (dstPkd3)
        pixelwise_hip_kernel<T, false, true>
            <<<grid, block, 0, stream>>>(src, srcNCH, dst, dstNCH, rois, makeOp);
    else
        pixelwise_hip_kernel<T, false, false>
            <<<grid, block, 0, stream>>>(src, srcNCH, dst, dstNCH, rois, makeOp);
    HIP_CHECK_LAUNCH_RETURN();
    return RPP_SUCCESS;
}

}  // namespace rpp

#endif  // RPP_DRIVER_PIXELWISE_HIP_HPP
