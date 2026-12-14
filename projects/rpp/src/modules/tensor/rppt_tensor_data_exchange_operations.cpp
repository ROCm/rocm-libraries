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

#include "rppt_tensor_data_exchange_operations.h"

#include "host_tensor_executors.hpp"
#include "rpp_dispatch.hpp"
#include "rppdefs.h"
#include "rppt_validate.hpp"
#include "spec/bayer_to_rgb_spec.hpp"
#include "spec/channel_permute_spec.hpp"
#include "spec/color_to_greyscale_spec.hpp"
#include "spec/copy_spec.hpp"
#include "spec/yuv_to_rgb_spec.hpp"

#ifdef GPU_SUPPORT
#include "hip_tensor_executors.hpp"
#endif  // GPU_SUPPORT

/******************** copy ********************/

RppStatus rppt_copy(RppPtr_t srcPtr, RpptDescPtr srcDescPtr, RppPtr_t dstPtr,
                    RpptDescPtr dstDescPtr, rppHandle_t rppHandle, RppBackend executionBackend) {
    rpp::Handle& handle = rpp::deref(rppHandle);
    const rpp::DescView views[] = {rpp::view(srcDescPtr), rpp::view(dstDescPtr)};
    RPP_RETURN_IF_ERROR(rpp::validate<rpp::CopySpec>(views, handle.GetBatchSize()));
    return rpp::dispatch_dtypes<rpp::CopySpec>(views, [&](auto s, auto d) {
        auto* src = rpp::tensor_ptr(srcPtr, srcDescPtr, s);
        auto* dst = rpp::tensor_ptr(dstPtr, dstDescPtr, d);
        return rpp::dispatch_backend(
            handle, executionBackend,
            [&] { return copy_host_tensor(src, srcDescPtr, dst, dstDescPtr, handle); },
            [&] {
                return RPP_HIP_CALL(hip_exec_copy_tensor(rpp::hip_ptr(src), srcDescPtr,
                                                         rpp::hip_ptr(dst), dstDescPtr, handle));
            });
    });
}

/******************** channel_permute ********************/

RppStatus rppt_channel_permute(RppPtr_t srcPtr, RpptDescPtr srcDescPtr, RppPtr_t dstPtr,
                               RpptDescPtr dstDescPtr, Rpp32u* permutationTensor,
                               rppHandle_t rppHandle, RppBackend executionBackend) {
    rpp::Handle& handle = rpp::deref(rppHandle);
    const rpp::DescView views[] = {rpp::view(srcDescPtr), rpp::view(dstDescPtr)};
    RPP_RETURN_IF_ERROR(rpp::validate<rpp::ChannelPermuteSpec>(views, handle.GetBatchSize()));
    return rpp::dispatch_dtypes<rpp::ChannelPermuteSpec>(views, [&](auto s, auto d) {
        auto* src = rpp::tensor_ptr(srcPtr, srcDescPtr, s);
        auto* dst = rpp::tensor_ptr(dstPtr, dstDescPtr, d);
        return rpp::dispatch_backend(
            handle, executionBackend,
            [&] {
                return channel_permute_host_tensor(src, srcDescPtr, dst, dstDescPtr,
                                                   permutationTensor, handle);
            },
            [&] {
                return RPP_HIP_CALL(hip_exec_channel_permute_tensor(rpp::hip_ptr(src), srcDescPtr,
                                                                    rpp::hip_ptr(dst), dstDescPtr,
                                                                    permutationTensor, handle));
            });
    });
}

/******************** color_to_greyscale ********************/

RppStatus rppt_color_to_greyscale(RppPtr_t srcPtr, RpptDescPtr srcDescPtr, RppPtr_t dstPtr,
                                  RpptDescPtr dstDescPtr, RpptSubpixelLayout srcSubpixelLayout,
                                  rppHandle_t rppHandle, RppBackend executionBackend) {
    rpp::Handle& handle = rpp::deref(rppHandle);
    const rpp::DescView views[] = {rpp::view(srcDescPtr), rpp::view(dstDescPtr)};
    RPP_RETURN_IF_ERROR(rpp::validate<rpp::ColorToGreyscaleSpec>(views, handle.GetBatchSize()));

    Rpp32f channelWeights[3];
    if (srcSubpixelLayout == RpptSubpixelLayout::RGBtype) {
        channelWeights[0] = RGB_TO_GREY_WEIGHT_RED;
        channelWeights[1] = RGB_TO_GREY_WEIGHT_GREEN;
        channelWeights[2] = RGB_TO_GREY_WEIGHT_BLUE;
    } else if (srcSubpixelLayout == RpptSubpixelLayout::BGRtype) {
        channelWeights[0] = RGB_TO_GREY_WEIGHT_BLUE;
        channelWeights[1] = RGB_TO_GREY_WEIGHT_GREEN;
        channelWeights[2] = RGB_TO_GREY_WEIGHT_RED;
    }

    return rpp::dispatch_dtypes<rpp::ColorToGreyscaleSpec>(views, [&](auto s, auto d) {
        auto* src = rpp::tensor_ptr(srcPtr, srcDescPtr, s);
        auto* dst = rpp::tensor_ptr(dstPtr, dstDescPtr, d);
        return rpp::dispatch_backend(
            handle, executionBackend,
            [&] {
                return color_to_greyscale_host_tensor(
                    src, srcDescPtr, dst, dstDescPtr, channelWeights,
                    get_layout_params(srcDescPtr->layout, srcDescPtr->c), handle);
            },
            [&] {
                return RPP_HIP_CALL(hip_exec_color_to_greyscale_tensor(
                    rpp::hip_ptr(src), srcDescPtr, rpp::hip_ptr(dst), dstDescPtr, channelWeights,
                    handle));
            });
    });
}

/******************** yuv_to_rgb ********************/

// The NV12 ops ignore offsetInBytes: the planes start at the pointers given.
RppStatus rppt_yuv_to_rgb(RppPtr_t srcYPtr, RppPtr_t srcUVPtr, RpptDescPtr srcDescPtr,
                          RppPtr_t dstPtr, RpptDescPtr dstDescPtr, Rpp32u src_y_pitch,
                          Rpp32u src_uv_pitch, Rpp32u dst_pitch, Rpp32u width, Rpp32u height,
                          RpptColorStandard col_standard, RpptColorRange color_range,
                          rppHandle_t rppHandle, RppBackend executionBackend) {
    rpp::Handle& handle = rpp::deref(rppHandle);
    const rpp::DescView views[] = {rpp::view(srcDescPtr), rpp::view(dstDescPtr)};
    RPP_RETURN_IF_ERROR(rpp::validate<rpp::YuvToRgbSpec>(views, handle.GetBatchSize()));
    return rpp::dispatch_dtypes<rpp::YuvToRgbSpec>(views, [&](auto s, auto d) {
        using S [[maybe_unused]] = typename decltype(s)::type;
        using D [[maybe_unused]] = typename decltype(d)::type;
        return rpp::dispatch_backend(
            handle, executionBackend, [&] { return RPP_ERROR_INCOMPATIBLE_BACKEND; },
            [&] {
                return RPP_HIP_CALL(hip_exec_yuv_to_rgb(static_cast<S*>(srcYPtr), src_y_pitch,
                                                        static_cast<S*>(srcUVPtr), src_uv_pitch,
                                                        static_cast<D*>(dstPtr), dst_pitch, width,
                                                        height, col_standard, color_range, handle));
            });
    });
}

/******************** yuv_to_rgb_cubic_v ********************/

RppStatus rppt_yuv_to_rgb_cubic_v(RppPtr_t srcYPtr, RppPtr_t srcUVPtr, RpptDescPtr srcDescPtr,
                                  RppPtr_t dstPtr, RpptDescPtr dstDescPtr, Rpp32u src_y_pitch,
                                  Rpp32u src_uv_pitch, Rpp32u dst_pitch, Rpp32u width,
                                  Rpp32u height, RpptColorStandard col_standard,
                                  RpptColorRange color_range, rppHandle_t rppHandle,
                                  RppBackend executionBackend) {
    rpp::Handle& handle = rpp::deref(rppHandle);
    const rpp::DescView views[] = {rpp::view(srcDescPtr), rpp::view(dstDescPtr)};
    RPP_RETURN_IF_ERROR(
        rpp::validate<rpp::YuvToRgbVerticalSpec>(views, handle.GetBatchSize(), width, height));
    return rpp::dispatch_dtypes<rpp::YuvToRgbVerticalSpec>(views, [&](auto s, auto d) {
        using S [[maybe_unused]] = typename decltype(s)::type;
        using D [[maybe_unused]] = typename decltype(d)::type;
        return rpp::dispatch_backend(
            handle, executionBackend, [&] { return RPP_ERROR_INCOMPATIBLE_BACKEND; },
            [&] {
                return RPP_HIP_CALL(hip_exec_yuv_to_rgb_cubic_v(
                    static_cast<S*>(srcYPtr), src_y_pitch, static_cast<S*>(srcUVPtr), src_uv_pitch,
                    static_cast<D*>(dstPtr), dst_pitch, width, height, col_standard, color_range,
                    handle));
            });
    });
}

/******************** yuv_to_rgb_linear_v ********************/

RppStatus rppt_yuv_to_rgb_linear_v(RppPtr_t srcYPtr, RppPtr_t srcUVPtr, RpptDescPtr srcDescPtr,
                                   RppPtr_t dstPtr, RpptDescPtr dstDescPtr, Rpp32u src_y_pitch,
                                   Rpp32u src_uv_pitch, Rpp32u dst_pitch, Rpp32u width,
                                   Rpp32u height, RpptColorStandard col_standard,
                                   RpptColorRange color_range, rppHandle_t rppHandle,
                                   RppBackend executionBackend) {
    rpp::Handle& handle = rpp::deref(rppHandle);
    const rpp::DescView views[] = {rpp::view(srcDescPtr), rpp::view(dstDescPtr)};
    RPP_RETURN_IF_ERROR(
        rpp::validate<rpp::YuvToRgbVerticalSpec>(views, handle.GetBatchSize(), width, height));
    return rpp::dispatch_dtypes<rpp::YuvToRgbVerticalSpec>(views, [&](auto s, auto d) {
        using S [[maybe_unused]] = typename decltype(s)::type;
        using D [[maybe_unused]] = typename decltype(d)::type;
        return rpp::dispatch_backend(
            handle, executionBackend, [&] { return RPP_ERROR_INCOMPATIBLE_BACKEND; },
            [&] {
                return RPP_HIP_CALL(hip_exec_yuv_to_rgb_linear_v(
                    static_cast<S*>(srcYPtr), src_y_pitch, static_cast<S*>(srcUVPtr), src_uv_pitch,
                    static_cast<D*>(dstPtr), dst_pitch, width, height, col_standard, color_range,
                    handle));
            });
    });
}

/******************** bayer_to_rgb ********************/

RppStatus rppt_bayer_to_rgb(RppPtr_t srcPtr, RpptDescPtr srcDescPtr, RppPtr_t dstPtr,
                            RpptDescPtr dstDescPtr, RpptBayerPattern bayerPattern,
                            RpptImageBorderType borderType, RpptROIPtr roiTensorPtrSrc,
                            RpptRoiType roiType, rppHandle_t rppHandle,
                            RppBackend executionBackend) {
    rpp::Handle& handle = rpp::deref(rppHandle);
    const rpp::DescView views[] = {rpp::view(srcDescPtr), rpp::view(dstDescPtr)};
    RPP_RETURN_IF_ERROR(
        rpp::validate<rpp::BayerToRgbSpec>(views, handle.GetBatchSize(), bayerPattern, borderType));
    return rpp::dispatch_dtypes<rpp::BayerToRgbSpec>(views, [&](auto s, auto d) {
        auto* src = rpp::tensor_ptr(srcPtr, srcDescPtr, s);
        auto* dst = rpp::tensor_ptr(dstPtr, dstDescPtr, d);
        return rpp::dispatch_backend(
            handle, executionBackend,
            [&] {
                // Demosaicing needs a 2x2 neighbourhood in every ROI.
                RpptROI roiDefault =
                    rpp_make_roi_xywh_full((Rpp32s)srcDescPtr->w, (Rpp32s)srcDescPtr->h);
                for (Rpp32u i = 0; i < srcDescPtr->n; i++) {
                    RpptROI roi = roiDefault;
                    if (roiTensorPtrSrc != nullptr)
                        compute_roi_validation_host(&roiTensorPtrSrc[i], &roi, &roiDefault,
                                                    roiType);
                    if ((roi.xywhROI.roiWidth < 2) || (roi.xywhROI.roiHeight < 2))
                        return RPP_ERROR_INVALID_ARGUMENTS;
                }
                return bayer_to_rgb_host_tensor(src, srcDescPtr, dst, dstDescPtr, bayerPattern,
                                                roiTensorPtrSrc, roiType, handle);
            },
            [&] { return RPP_ERROR_NOT_IMPLEMENTED; });
    });
}
