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

#include "rppt_tensor_color_augmentations.h"

#include "host_tensor_executors.hpp"
#include "rpp_dispatch.hpp"
#include "rppdefs.h"
#include "rppt_validate.hpp"
#include "spec/blend_spec.hpp"
#include "spec/brightness_spec.hpp"
#include "spec/color_cast_spec.hpp"
#include "spec/color_jitter_spec.hpp"
#include "spec/color_temperature_spec.hpp"
#include "spec/color_twist_spec.hpp"
#include "spec/contrast_spec.hpp"
#include "spec/exposure_spec.hpp"
#include "spec/gamma_correction_spec.hpp"
#include "spec/histogram_equalize_spec.hpp"
#include "spec/hue_spec.hpp"
#include "spec/lut_spec.hpp"
#include "spec/saturation_spec.hpp"
#include "spec/tone_map_spec.hpp"

#ifdef GPU_SUPPORT
#include "hip_tensor_executors.hpp"
#endif  // GPU_SUPPORT

/******************** brightness ********************/

RppStatus rppt_brightness(RppPtr_t srcPtr, RpptDescPtr srcDescPtr, RppPtr_t dstPtr,
                          RpptDescPtr dstDescPtr, Rpp32f* alphaTensor, Rpp32f* betaTensor,
                          RpptROIPtr roiTensorPtrSrc, RpptRoiType roiType, rppHandle_t rppHandle,
                          RppBackend executionBackend) {
    rpp::Handle& handle = rpp::deref(rppHandle);
    const rpp::DescView views[] = {rpp::view(srcDescPtr), rpp::view(dstDescPtr)};
    RPP_RETURN_IF_ERROR(rpp::validate<rpp::BrightnessSpec>(views, handle.GetBatchSize()));
    return rpp::dispatch_dtypes<rpp::BrightnessSpec>(views, [&](auto s, auto d) {
        auto* src = rpp::tensor_ptr(srcPtr, srcDescPtr, s);
        auto* dst = rpp::tensor_ptr(dstPtr, dstDescPtr, d);
        return rpp::dispatch_backend(
            handle, executionBackend,
            [&] {
                return brightness_host_tensor(src, srcDescPtr, dst, dstDescPtr, alphaTensor,
                                              betaTensor, roiTensorPtrSrc, roiType, handle);
            },
            [&] {
                return RPP_HIP_CALL(hip_exec_brightness_tensor(
                    rpp::hip_ptr(src), srcDescPtr, rpp::hip_ptr(dst), dstDescPtr, alphaTensor,
                    betaTensor, roiTensorPtrSrc, roiType, handle));
            });
    });
}

/******************** gamma_correction ********************/

RppStatus rppt_gamma_correction(RppPtr_t srcPtr, RpptDescPtr srcDescPtr, RppPtr_t dstPtr,
                                RpptDescPtr dstDescPtr, Rpp32f* gammaTensor,
                                RpptROIPtr roiTensorPtrSrc, RpptRoiType roiType,
                                rppHandle_t rppHandle, RppBackend executionBackend) {
    rpp::Handle& handle = rpp::deref(rppHandle);
    const rpp::DescView views[] = {rpp::view(srcDescPtr), rpp::view(dstDescPtr)};
    RPP_RETURN_IF_ERROR(rpp::validate<rpp::GammaCorrectionSpec>(views, handle.GetBatchSize()));
    return rpp::dispatch_dtypes<rpp::GammaCorrectionSpec>(views, [&](auto s, auto d) {
        auto* src = rpp::tensor_ptr(srcPtr, srcDescPtr, s);
        auto* dst = rpp::tensor_ptr(dstPtr, dstDescPtr, d);
        return rpp::dispatch_backend(
            handle, executionBackend,
            [&] {
                return gamma_correction_host_tensor(src, srcDescPtr, dst, dstDescPtr, gammaTensor,
                                                    roiTensorPtrSrc, roiType, handle);
            },
            [&] {
                return RPP_HIP_CALL(hip_exec_gamma_correction_tensor(
                    rpp::hip_ptr(src), srcDescPtr, rpp::hip_ptr(dst), dstDescPtr, gammaTensor,
                    roiTensorPtrSrc, roiType, handle));
            });
    });
}

/******************** blend ********************/

RppStatus rppt_blend(RppPtr_t srcPtr1, RppPtr_t srcPtr2, RpptDescPtr srcDescPtr, RppPtr_t dstPtr,
                     RpptDescPtr dstDescPtr, Rpp32f* alphaTensor, RpptROIPtr roiTensorPtrSrc,
                     RpptRoiType roiType, rppHandle_t rppHandle, RppBackend executionBackend) {
    rpp::Handle& handle = rpp::deref(rppHandle);
    const rpp::DescView views[] = {rpp::view(srcDescPtr), rpp::view(dstDescPtr)};
    RPP_RETURN_IF_ERROR(rpp::validate<rpp::BlendSpec>(views, handle.GetBatchSize()));
    return rpp::dispatch_dtypes<rpp::BlendSpec>(views, [&](auto s, auto d) {
        auto* src1 = rpp::tensor_ptr(srcPtr1, srcDescPtr, s);
        auto* src2 = rpp::tensor_ptr(srcPtr2, srcDescPtr, s);
        auto* dst = rpp::tensor_ptr(dstPtr, dstDescPtr, d);
        return rpp::dispatch_backend(
            handle, executionBackend,
            [&] {
                return blend_host_tensor(src1, src2, srcDescPtr, dst, dstDescPtr, alphaTensor,
                                         roiTensorPtrSrc, roiType, handle);
            },
            [&] {
                return RPP_HIP_CALL(hip_exec_blend_tensor(
                    rpp::hip_ptr(src1), rpp::hip_ptr(src2), srcDescPtr, rpp::hip_ptr(dst),
                    dstDescPtr, alphaTensor, roiTensorPtrSrc, roiType, handle));
            });
    });
}

/******************** color_twist ********************/

RppStatus rppt_color_twist(RppPtr_t srcPtr, RpptDescPtr srcDescPtr, RppPtr_t dstPtr,
                           RpptDescPtr dstDescPtr, Rpp32f* brightnessTensor, Rpp32f* contrastTensor,
                           Rpp32f* hueTensor, Rpp32f* saturationTensor, RpptROIPtr roiTensorPtrSrc,
                           RpptRoiType roiType, rppHandle_t rppHandle,
                           RppBackend executionBackend) {
    rpp::Handle& handle = rpp::deref(rppHandle);
    const rpp::DescView views[] = {rpp::view(srcDescPtr), rpp::view(dstDescPtr)};
    RPP_RETURN_IF_ERROR(rpp::validate<rpp::ColorTwistSpec>(views, handle.GetBatchSize()));
    return rpp::dispatch_dtypes<rpp::ColorTwistSpec>(views, [&](auto s, auto d) {
        auto* src = rpp::tensor_ptr(srcPtr, srcDescPtr, s);
        auto* dst = rpp::tensor_ptr(dstPtr, dstDescPtr, d);
        return rpp::dispatch_backend(
            handle, executionBackend,
            [&] {
                return color_twist_host_tensor(src, srcDescPtr, dst, dstDescPtr, brightnessTensor,
                                               contrastTensor, hueTensor, saturationTensor,
                                               roiTensorPtrSrc, roiType, handle);
            },
            [&] {
                return RPP_HIP_CALL(hip_exec_color_twist_tensor(
                    rpp::hip_ptr(src), srcDescPtr, rpp::hip_ptr(dst), dstDescPtr, brightnessTensor,
                    contrastTensor, hueTensor, saturationTensor, roiTensorPtrSrc, roiType, handle));
            });
    });
}

/******************** hue ********************/

RppStatus rppt_hue(RppPtr_t srcPtr, RpptDescPtr srcDescPtr, RppPtr_t dstPtr, RpptDescPtr dstDescPtr,
                   Rpp32f* hueTensor, RpptROIPtr roiTensorPtrSrc, RpptRoiType roiType,
                   rppHandle_t rppHandle, RppBackend executionBackend) {
    rpp::Handle& handle = rpp::deref(rppHandle);
    const rpp::DescView views[] = {rpp::view(srcDescPtr), rpp::view(dstDescPtr)};
    RPP_RETURN_IF_ERROR(rpp::validate<rpp::HueSpec>(views, handle.GetBatchSize()));
    return rpp::dispatch_dtypes<rpp::HueSpec>(views, [&](auto s, auto d) {
        auto* src = rpp::tensor_ptr(srcPtr, srcDescPtr, s);
        auto* dst = rpp::tensor_ptr(dstPtr, dstDescPtr, d);
        return rpp::dispatch_backend(
            handle, executionBackend,
            [&] {
                return hue_host_tensor(src, srcDescPtr, dst, dstDescPtr, hueTensor, roiTensorPtrSrc,
                                       roiType, handle);
            },
            [&] {
                return RPP_HIP_CALL(hip_exec_hue_tensor(rpp::hip_ptr(src), srcDescPtr,
                                                        rpp::hip_ptr(dst), dstDescPtr, hueTensor,
                                                        roiTensorPtrSrc, roiType, handle));
            });
    });
}

/******************** saturation ********************/

RppStatus rppt_saturation(RppPtr_t srcPtr, RpptDescPtr srcDescPtr, RppPtr_t dstPtr,
                          RpptDescPtr dstDescPtr, Rpp32f* saturationTensor,
                          RpptROIPtr roiTensorPtrSrc, RpptRoiType roiType, rppHandle_t rppHandle,
                          RppBackend executionBackend) {
    rpp::Handle& handle = rpp::deref(rppHandle);
    const rpp::DescView views[] = {rpp::view(srcDescPtr), rpp::view(dstDescPtr)};
    RPP_RETURN_IF_ERROR(rpp::validate<rpp::SaturationSpec>(views, handle.GetBatchSize()));
    return rpp::dispatch_dtypes<rpp::SaturationSpec>(views, [&](auto s, auto d) {
        auto* src = rpp::tensor_ptr(srcPtr, srcDescPtr, s);
        auto* dst = rpp::tensor_ptr(dstPtr, dstDescPtr, d);
        return rpp::dispatch_backend(
            handle, executionBackend,
            [&] {
                return saturation_host_tensor(src, srcDescPtr, dst, dstDescPtr, saturationTensor,
                                              roiTensorPtrSrc, roiType, handle);
            },
            [&] {
                return RPP_HIP_CALL(hip_exec_saturation_tensor(
                    rpp::hip_ptr(src), srcDescPtr, rpp::hip_ptr(dst), dstDescPtr, saturationTensor,
                    roiTensorPtrSrc, roiType, handle));
            });
    });
}

/******************** color_jitter ********************/

RppStatus rppt_color_jitter(RppPtr_t srcPtr, RpptDescPtr srcDescPtr, RppPtr_t dstPtr,
                            RpptDescPtr dstDescPtr, Rpp32f* brightnessTensor,
                            Rpp32f* contrastTensor, Rpp32f* hueTensor, Rpp32f* saturationTensor,
                            RpptROIPtr roiTensorPtrSrc, RpptRoiType roiType, rppHandle_t rppHandle,
                            RppBackend executionBackend) {
    rpp::Handle& handle = rpp::deref(rppHandle);
    const rpp::DescView views[] = {rpp::view(srcDescPtr), rpp::view(dstDescPtr)};
    RPP_RETURN_IF_ERROR(rpp::validate<rpp::ColorJitterSpec>(views, handle.GetBatchSize()));
    return rpp::dispatch_dtypes<rpp::ColorJitterSpec>(views, [&](auto s, auto d) {
        auto* src = rpp::tensor_ptr(srcPtr, srcDescPtr, s);
        auto* dst = rpp::tensor_ptr(dstPtr, dstDescPtr, d);
        return rpp::dispatch_backend(
            handle, executionBackend,
            [&] {
                return color_jitter_host_tensor(src, srcDescPtr, dst, dstDescPtr, brightnessTensor,
                                                contrastTensor, hueTensor, saturationTensor,
                                                roiTensorPtrSrc, roiType, handle);
            },
            [&] {
                return RPP_HIP_CALL(hip_exec_color_jitter_tensor(
                    rpp::hip_ptr(src), srcDescPtr, rpp::hip_ptr(dst), dstDescPtr, brightnessTensor,
                    contrastTensor, hueTensor, saturationTensor, roiTensorPtrSrc, roiType, handle));
            });
    });
}

/******************** color_cast ********************/

RppStatus rppt_color_cast(RppPtr_t srcPtr, RpptDescPtr srcDescPtr, RppPtr_t dstPtr,
                          RpptDescPtr dstDescPtr, RpptRGB* rgbTensor, Rpp32f* alphaTensor,
                          RpptROIPtr roiTensorPtrSrc, RpptRoiType roiType, rppHandle_t rppHandle,
                          RppBackend executionBackend) {
    rpp::Handle& handle = rpp::deref(rppHandle);
    const rpp::DescView views[] = {rpp::view(srcDescPtr), rpp::view(dstDescPtr)};
    RPP_RETURN_IF_ERROR(rpp::validate<rpp::ColorCastSpec>(views, handle.GetBatchSize()));
    return rpp::dispatch_dtypes<rpp::ColorCastSpec>(views, [&](auto s, auto d) {
        auto* src = rpp::tensor_ptr(srcPtr, srcDescPtr, s);
        auto* dst = rpp::tensor_ptr(dstPtr, dstDescPtr, d);
        return rpp::dispatch_backend(
            handle, executionBackend,
            [&] {
                return color_cast_host_tensor(src, srcDescPtr, dst, dstDescPtr, rgbTensor,
                                              alphaTensor, roiTensorPtrSrc, roiType, handle);
            },
            [&] {
                return RPP_HIP_CALL(hip_exec_color_cast_tensor(
                    rpp::hip_ptr(src), srcDescPtr, rpp::hip_ptr(dst), dstDescPtr, rgbTensor,
                    alphaTensor, roiTensorPtrSrc, roiType, handle));
            });
    });
}

/******************** exposure ********************/

RppStatus rppt_exposure(RppPtr_t srcPtr, RpptDescPtr srcDescPtr, RppPtr_t dstPtr,
                        RpptDescPtr dstDescPtr, Rpp32f* exposureFactorTensor,
                        RpptROIPtr roiTensorPtrSrc, RpptRoiType roiType, rppHandle_t rppHandle,
                        RppBackend executionBackend) {
    rpp::Handle& handle = rpp::deref(rppHandle);
    const rpp::DescView views[] = {rpp::view(srcDescPtr), rpp::view(dstDescPtr)};
    RPP_RETURN_IF_ERROR(rpp::validate<rpp::ExposureSpec>(views, handle.GetBatchSize()));
    return rpp::dispatch_dtypes<rpp::ExposureSpec>(views, [&](auto s, auto d) {
        auto* src = rpp::tensor_ptr(srcPtr, srcDescPtr, s);
        auto* dst = rpp::tensor_ptr(dstPtr, dstDescPtr, d);
        return rpp::dispatch_backend(
            handle, executionBackend,
            [&] {
                return exposure_host_tensor(src, srcDescPtr, dst, dstDescPtr, exposureFactorTensor,
                                            roiTensorPtrSrc, roiType, handle);
            },
            [&] {
                return RPP_HIP_CALL(hip_exec_exposure_tensor(
                    rpp::hip_ptr(src), srcDescPtr, rpp::hip_ptr(dst), dstDescPtr,
                    exposureFactorTensor, roiTensorPtrSrc, roiType, handle));
            });
    });
}

/******************** contrast ********************/

RppStatus rppt_contrast(RppPtr_t srcPtr, RpptDescPtr srcDescPtr, RppPtr_t dstPtr,
                        RpptDescPtr dstDescPtr, Rpp32f* contrastFactorTensor,
                        Rpp32f* contrastCenterTensor, RpptROIPtr roiTensorPtrSrc,
                        RpptRoiType roiType, rppHandle_t rppHandle, RppBackend executionBackend) {
    rpp::Handle& handle = rpp::deref(rppHandle);
    const rpp::DescView views[] = {rpp::view(srcDescPtr), rpp::view(dstDescPtr)};
    RPP_RETURN_IF_ERROR(rpp::validate<rpp::ContrastSpec>(views, handle.GetBatchSize()));
    return rpp::dispatch_dtypes<rpp::ContrastSpec>(views, [&](auto s, auto d) {
        auto* src = rpp::tensor_ptr(srcPtr, srcDescPtr, s);
        auto* dst = rpp::tensor_ptr(dstPtr, dstDescPtr, d);
        return rpp::dispatch_backend(
            handle, executionBackend,
            [&] {
                return contrast_host_tensor(src, srcDescPtr, dst, dstDescPtr, contrastFactorTensor,
                                            contrastCenterTensor, roiTensorPtrSrc, roiType, handle);
            },
            [&] {
                return RPP_HIP_CALL(hip_exec_contrast_tensor(
                    rpp::hip_ptr(src), srcDescPtr, rpp::hip_ptr(dst), dstDescPtr,
                    contrastFactorTensor, contrastCenterTensor, roiTensorPtrSrc, roiType, handle));
            });
    });
}

/******************** lut ********************/

RppStatus rppt_lut(RppPtr_t srcPtr, RpptDescPtr srcDescPtr, RppPtr_t dstPtr, RpptDescPtr dstDescPtr,
                   RppPtr_t lutPtr, RpptROIPtr roiTensorPtrSrc, RpptRoiType roiType,
                   rppHandle_t rppHandle, RppBackend executionBackend) {
    rpp::Handle& handle = rpp::deref(rppHandle);
    const rpp::DescView views[] = {rpp::view(srcDescPtr), rpp::view(dstDescPtr)};
    RPP_RETURN_IF_ERROR(rpp::validate<rpp::LutSpec>(views, handle.GetBatchSize()));
    return rpp::dispatch_dtypes<rpp::LutSpec>(views, [&](auto s, auto d) {
        using D = typename decltype(d)::type;
        auto* src = rpp::tensor_ptr(srcPtr, srcDescPtr, s);
        auto* dst = rpp::tensor_ptr(dstPtr, dstDescPtr, d);
        D* lut = static_cast<D*>(lutPtr);
        return rpp::dispatch_backend(
            handle, executionBackend,
            [&] {
                return lut_host_tensor(src, srcDescPtr, dst, dstDescPtr, lut, roiTensorPtrSrc,
                                       roiType, handle);
            },
            [&] {
                return RPP_HIP_CALL(hip_exec_lut_tensor(
                    rpp::hip_ptr(src), srcDescPtr, rpp::hip_ptr(dst), dstDescPtr, rpp::hip_ptr(lut),
                    roiTensorPtrSrc, roiType, handle));
            });
    });
}

/******************** color_temperature ********************/

RppStatus rppt_color_temperature(RppPtr_t srcPtr, RpptDescPtr srcDescPtr, RppPtr_t dstPtr,
                                 RpptDescPtr dstDescPtr, Rpp32s* adjustmentValueTensor,
                                 RpptROIPtr roiTensorPtrSrc, RpptRoiType roiType,
                                 rppHandle_t rppHandle, RppBackend executionBackend) {
    rpp::Handle& handle = rpp::deref(rppHandle);
    const rpp::DescView views[] = {rpp::view(srcDescPtr), rpp::view(dstDescPtr)};
    RPP_RETURN_IF_ERROR(rpp::validate<rpp::ColorTemperatureSpec>(views, handle.GetBatchSize()));
    return rpp::dispatch_dtypes<rpp::ColorTemperatureSpec>(views, [&](auto s, auto d) {
        auto* src = rpp::tensor_ptr(srcPtr, srcDescPtr, s);
        auto* dst = rpp::tensor_ptr(dstPtr, dstDescPtr, d);
        return rpp::dispatch_backend(
            handle, executionBackend,
            [&] {
                return color_temperature_host_tensor(src, srcDescPtr, dst, dstDescPtr,
                                                     adjustmentValueTensor, roiTensorPtrSrc,
                                                     roiType, handle);
            },
            [&] {
                return RPP_HIP_CALL(hip_exec_color_temperature_tensor(
                    rpp::hip_ptr(src), srcDescPtr, rpp::hip_ptr(dst), dstDescPtr,
                    adjustmentValueTensor, roiTensorPtrSrc, roiType, handle));
            });
    });
}

/******************** histogram_equalize ********************/

RppStatus rppt_histogram_equalize(RppPtr_t srcPtr, RpptDescPtr srcDescPtr, RppPtr_t dstPtr,
                                  RpptDescPtr dstDescPtr, RpptROIPtr roiTensorPtrSrc,
                                  RpptRoiType roiType, rppHandle_t rppHandle,
                                  RppBackend executionBackend) {
    rpp::Handle& handle = rpp::deref(rppHandle);
    const rpp::DescView views[] = {rpp::view(srcDescPtr), rpp::view(dstDescPtr)};
    RPP_RETURN_IF_ERROR(rpp::validate<rpp::HistogramEqualizeSpec>(views, handle.GetBatchSize()));
    return rpp::dispatch_dtypes<rpp::HistogramEqualizeSpec>(views, [&](auto s, auto d) {
        auto* src = rpp::tensor_ptr(srcPtr, srcDescPtr, s);
        auto* dst = rpp::tensor_ptr(dstPtr, dstDescPtr, d);
        return rpp::dispatch_backend(
            handle, executionBackend,
            [&] {
                return histogram_equalize_host_tensor(
                    src, srcDescPtr, dst, dstDescPtr, roiTensorPtrSrc, roiType,
                    get_layout_params(srcDescPtr->layout, srcDescPtr->c), handle);
            },
            [&] {
                return RPP_HIP_CALL(hip_exec_histogram_equalize_tensor(
                    src, srcDescPtr, dst, dstDescPtr, roiTensorPtrSrc, roiType, handle));
            });
    });
}

/******************** tone_map ********************/

RppStatus rppt_tone_map(RppPtr_t srcPtr, RpptDescPtr srcDescPtr, RppPtr_t dstPtr,
                        RpptDescPtr dstDescPtr, Rpp32f* gammaTensor, RpptROIPtr roiTensorPtrSrc,
                        RpptRoiType roiType, rppHandle_t rppHandle, RppBackend executionBackend) {
    rpp::Handle& handle = rpp::deref(rppHandle);
    const rpp::DescView views[] = {rpp::view(srcDescPtr), rpp::view(dstDescPtr)};
    RPP_RETURN_IF_ERROR(rpp::validate<rpp::ToneMapSpec>(views, handle.GetBatchSize()));
    return rpp::dispatch_dtypes<rpp::ToneMapSpec>(views, [&](auto s, auto d) {
        auto* src = rpp::tensor_ptr(srcPtr, srcDescPtr, s);
        auto* dst = rpp::tensor_ptr(dstPtr, dstDescPtr, d);
        return rpp::dispatch_backend(
            handle, executionBackend,
            [&] {
                return tone_map_host_tensor(
                    src, srcDescPtr, dst, dstDescPtr, gammaTensor, roiTensorPtrSrc, roiType,
                    get_layout_params(srcDescPtr->layout, srcDescPtr->c), handle);
            },
            [&] { return RPP_ERROR_NOT_IMPLEMENTED; });
    });
}
