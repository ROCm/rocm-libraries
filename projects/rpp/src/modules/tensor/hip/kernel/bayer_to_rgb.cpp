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
*/

#include "tensor/op/bayer_to_rgb.hpp"

#include <hip/hip_runtime.h>

#include <vector>

#include "driver/core/border.hpp"
#include "driver/core/hip/pixel_io.hpp"
#include "driver/core/hip/schedule.hpp"
#include "driver/core/hip/stage.hpp"
#include "hip_tensor_executors.hpp"

namespace {

// Each thread demosaics 8 pixels of a row from the 3 rows of 10 samples around them.
template <typename T, bool DstPkd3>
__global__ void bayer_to_rgb_hip_kernel(const T* src, uint2 srcNH, T* dst, uint3 dstNCH,
                                        rpp::RoiTensor rois, rpp::BayerPhase phase) {
    const int id_x = (hipBlockIdx_x * hipBlockDim_x + hipThreadIdx_x) * 8;
    const int id_y = hipBlockIdx_y * hipBlockDim_y + hipThreadIdx_y;
    const int b = hipBlockIdx_z;
    const int2 size = rois.size(b);
    if (id_y >= size.y || id_x >= size.x) return;
    const int2 o = rois.origin(b);
    const T* roi = src + b * srcNH.x + o.y * srcNH.y + o.x;

    int column[10];
#pragma unroll
    for (int k = 0; k < 10; k++)
        column[k] = rpp::resolve_index<rpp::BorderMode::Reflect101>(id_x + k - 1, size.x);
    float rows[3][10];
#pragma unroll
    for (int r = 0; r < 3; r++) {
        const T* row =
            roi + rpp::resolve_index<rpp::BorderMode::Reflect101>(id_y + r - 1, size.y) * srcNH.y;
#pragma unroll
        for (int k = 0; k < 10; k++) rows[r][k] = static_cast<float>(row[column[k]]);
    }

    // Means of stored values, so I8 needs no shift until the conversion back.
    d_float24 v;
    const bool redRow = phase.red_row(id_y);
    const int own = phase.own_column(id_y);
#pragma unroll
    for (int i = 0; i < 8; i++) {
        float s[3][3], a, g, c;
#pragma unroll
        for (int r = 0; r < 3; r++)
#pragma unroll
            for (int k = 0; k < 3; k++) s[r][k] = rows[r][i + k];
        rpp::demosaic(s, [own, i](float p, float q) { return (i & 1) == own ? p : q; }, a, g, c);
        v.f8[0].f1[i] = redRow ? a : c;
        v.f8[1].f1[i] = g;
        v.f8[2].f1[i] = redRow ? c : a;
    }
#pragma unroll
    for (int c = 0; c < 3; c++)
#pragma unroll
        for (int k = 0; k < 2; k++) {
            float4 x = v.f8[c].f4[k];
            if constexpr (std::is_integral_v<T>)
                x = make_float4(rintf(x.x), rintf(x.y), rintf(x.z), rintf(x.w));
            v.f8[c].f4[k] = rpp::from_working<T>(x + rpp::PixelTraits<T>::kOffset);
        }

    T* out = dst + b * dstNCH.x + id_y * dstNCH.z + id_x * (DstPkd3 ? 3 : 1);
    const int n = size.x - id_x;
    rpp::with_row_end(n, [&](auto full) {
        rpp::store_row8<3, DstPkd3>(full, out, dstNCH.y, n, [&](T* p, uint step) {
            if constexpr (DstPkd3)
                rpp_hip_pack_float24_pln3_and_store24_pkd3(p, &v);
            else
                rpp_hip_pack_float24_pln3_and_store24_pln3(p, step, &v);
        });
    });
}

}  // namespace

template <typename T>
RppStatus hip_exec_bayer_to_rgb_tensor(T* srcPtr, RpptDescPtr srcDescPtr, T* dstPtr,
                                       RpptDescPtr dstDescPtr, RpptBayerPattern bayerPattern,
                                       RpptROIPtr roiTensorPtrSrc, RpptRoiType roiType,
                                       rpp::Handle& handle) {
    if (roiTensorPtrSrc) {
        std::vector<RpptROI> rois;
        RPP_RETURN_IF_ERROR(rpp::read_on_host(handle, roiTensorPtrSrc, srcDescPtr->n, rois));
        RPP_RETURN_IF_ERROR(rpp::bayer_check_rois(rois.data(), roiType, srcDescPtr->n,
                                                  srcDescPtr->w, srcDescPtr->h));
    } else if (srcDescPtr->w < 2 || srcDescPtr->h < 2) {
        return RPP_ERROR_INVALID_ARGUMENTS;
    }

    using Schedule = rpp::HipBlockShape<>;
    const dim3 grid = Schedule::grid(dstDescPtr->w, dstDescPtr->h, dstDescPtr->n, 8);
    const uint2 srcNH = make_uint2(srcDescPtr->strides.nStride, srcDescPtr->strides.hStride);
    const uint3 dstNCH = make_uint3(dstDescPtr->strides.nStride, dstDescPtr->strides.cStride,
                                    dstDescPtr->strides.hStride);
    const rpp::RoiTensor rois = rpp::roi_tensor(roiTensorPtrSrc, roiType, srcDescPtr);
    const rpp::BayerPhase phase = rpp::bayer_phase(bayerPattern);
    if (dstDescPtr->layout == RpptLayout::NHWC)
        bayer_to_rgb_hip_kernel<T, true><<<grid, Schedule::block(), 0, handle.GetStream()>>>(
            srcPtr, srcNH, dstPtr, dstNCH, rois, phase);
    else
        bayer_to_rgb_hip_kernel<T, false><<<grid, Schedule::block(), 0, handle.GetStream()>>>(
            srcPtr, srcNH, dstPtr, dstNCH, rois, phase);
    HIP_CHECK_LAUNCH_RETURN();
    return RPP_SUCCESS;
}

#define RPP_INSTANTIATE_BAYER(T)                                                                  \
    template RppStatus hip_exec_bayer_to_rgb_tensor<T>(T*, RpptDescPtr, T*, RpptDescPtr,          \
                                                       RpptBayerPattern, RpptROIPtr, RpptRoiType, \
                                                       rpp::Handle&);
RPP_INSTANTIATE_BAYER(Rpp8u)
RPP_INSTANTIATE_BAYER(half)
RPP_INSTANTIATE_BAYER(Rpp32f)
RPP_INSTANTIATE_BAYER(Rpp8s)
