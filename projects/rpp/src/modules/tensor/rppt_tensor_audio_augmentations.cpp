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

#include "rppt_tensor_audio_augmentations.h"

#include "host_tensor_executors.hpp"
#include "rpp_dispatch.hpp"
#include "rppdefs.h"
#include "spec/audio_tensor_add_tensor_spec.hpp"
#include "spec/audio_tensor_mul_scalar_spec.hpp"
#include "spec/down_mixing_spec.hpp"
#include "spec/mel_filter_bank_spec.hpp"
#include "spec/non_silent_region_detection_spec.hpp"
#include "spec/pre_emphasis_filter_spec.hpp"
#include "spec/resample_spec.hpp"
#include "spec/spectrogram_spec.hpp"
#include "spec/to_decibels_spec.hpp"

#ifdef GPU_SUPPORT
#include "hip_tensor_executors.hpp"
#endif  // GPU_SUPPORT

// The numDims checks below are HIP-only: HOST callers (MIVisionX) do not set numDims yet.

/******************** non_silent_region_detection ********************/

RppStatus rppt_non_silent_region_detection(RppPtr_t srcPtr, RpptDescPtr srcDescPtr,
                                           Rpp32s* srcLengthTensor, Rpp32s* detectedIndexTensor,
                                           Rpp32s* detectionLengthTensor, Rpp32f cutOffDB,
                                           Rpp32s windowLength, Rpp32f referencePower,
                                           Rpp32s resetInterval, rppHandle_t rppHandle,
                                           RppBackend executionBackend) {
    rpp::Handle& handle = rpp::deref(rppHandle);
    const rpp::DescView views[] = {rpp::view(srcDescPtr)};
    RPP_RETURN_IF_ERROR(
        rpp::validate<rpp::NonSilentRegionDetectionSpec>(views, handle.GetBatchSize()));
    return rpp::dispatch_dtypes<rpp::NonSilentRegionDetectionSpec>(views, [&](auto s) {
        auto* src = rpp::tensor_ptr(srcPtr, srcDescPtr, s);
        return rpp::dispatch_backend(
            handle, executionBackend,
            [&] {
                return non_silent_region_detection_host_tensor(
                    src, srcDescPtr, srcLengthTensor, detectedIndexTensor, detectionLengthTensor,
                    cutOffDB, windowLength, referencePower, resetInterval, handle);
            },
            [&]() -> RppStatus {
                if (srcDescPtr->numDims - 1 != 1) return RPP_ERROR_INVALID_SRC_DIMS;
                return RPP_HIP_CALL(hip_exec_non_silent_region_detection_tensor(
                    src, srcDescPtr, srcLengthTensor, detectedIndexTensor, detectionLengthTensor,
                    cutOffDB, windowLength, referencePower, resetInterval, handle));
            });
    });
}

/******************** to_decibels ********************/

RppStatus rppt_to_decibels(RppPtr_t srcPtr, RpptDescPtr srcDescPtr, RppPtr_t dstPtr,
                           RpptDescPtr dstDescPtr, RpptImagePatchPtr srcDims, Rpp32f cutOffDB,
                           Rpp32f multiplier, Rpp32f referenceMagnitude, rppHandle_t rppHandle,
                           RppBackend executionBackend) {
    rpp::Handle& handle = rpp::deref(rppHandle);
    const rpp::DescView views[] = {rpp::view(srcDescPtr), rpp::view(dstDescPtr)};
    RPP_RETURN_IF_ERROR(
        rpp::validate<rpp::ToDecibelsSpec>(views, handle.GetBatchSize(), multiplier));
    return rpp::dispatch_dtypes<rpp::ToDecibelsSpec>(views, [&](auto s, auto d) {
        auto* src = rpp::tensor_ptr(srcPtr, srcDescPtr, s);
        auto* dst = rpp::tensor_ptr(dstPtr, dstDescPtr, d);
        return rpp::dispatch_backend(
            handle, executionBackend,
            [&] {
                return to_decibels_host_tensor(src, srcDescPtr, dst, dstDescPtr, srcDims, cutOffDB,
                                               multiplier, referenceMagnitude, handle);
            },
            [&]() -> RppStatus {
                Rpp32u tensorDims = srcDescPtr->numDims - 1;
                if (tensorDims != 1 && tensorDims != 2) return RPP_ERROR_INVALID_SRC_DIMS;
                return RPP_HIP_CALL(hip_exec_to_decibels_tensor(src, srcDescPtr, dst, dstDescPtr,
                                                                srcDims, cutOffDB, multiplier,
                                                                referenceMagnitude, handle));
            });
    });
}

/******************** pre_emphasis_filter ********************/

RppStatus rppt_pre_emphasis_filter(RppPtr_t srcPtr, RpptDescPtr srcDescPtr, RppPtr_t dstPtr,
                                   RpptDescPtr dstDescPtr, Rpp32s* srcLengthTensor,
                                   Rpp32f* coeffTensor, RpptAudioBorderType borderType,
                                   rppHandle_t rppHandle, RppBackend executionBackend) {
    rpp::Handle& handle = rpp::deref(rppHandle);
    const rpp::DescView views[] = {rpp::view(srcDescPtr), rpp::view(dstDescPtr)};
    RPP_RETURN_IF_ERROR(rpp::validate<rpp::PreEmphasisFilterSpec>(views, handle.GetBatchSize()));
    return rpp::dispatch_dtypes<rpp::PreEmphasisFilterSpec>(views, [&](auto s, auto d) {
        auto* src = rpp::tensor_ptr(srcPtr, srcDescPtr, s);
        auto* dst = rpp::tensor_ptr(dstPtr, dstDescPtr, d);
        return rpp::dispatch_backend(
            handle, executionBackend,
            [&] {
                return pre_emphasis_filter_host_tensor(src, srcDescPtr, dst, dstDescPtr,
                                                       srcLengthTensor, coeffTensor, borderType,
                                                       handle);
            },
            [&]() -> RppStatus {
                if (srcDescPtr->numDims != 2) return RPP_ERROR_INVALID_SRC_DIMS;
                return RPP_HIP_CALL(hip_exec_pre_emphasis_filter_tensor(
                    src, srcDescPtr, dst, dstDescPtr, coeffTensor, srcLengthTensor, borderType,
                    handle));
            });
    });
}

/******************** down_mixing ********************/

RppStatus rppt_down_mixing(RppPtr_t srcPtr, RpptDescPtr srcDescPtr, RppPtr_t dstPtr,
                           RpptDescPtr dstDescPtr, Rpp32s* srcDimsTensor, bool normalizeWeights,
                           rppHandle_t rppHandle, RppBackend executionBackend) {
    rpp::Handle& handle = rpp::deref(rppHandle);
    const rpp::DescView views[] = {rpp::view(srcDescPtr), rpp::view(dstDescPtr)};
    RPP_RETURN_IF_ERROR(rpp::validate<rpp::DownMixingSpec>(views, handle.GetBatchSize()));
    return rpp::dispatch_dtypes<rpp::DownMixingSpec>(views, [&](auto s, auto d) {
        auto* src = rpp::tensor_ptr(srcPtr, srcDescPtr, s);
        auto* dst = rpp::tensor_ptr(dstPtr, dstDescPtr, d);
        return rpp::dispatch_backend(
            handle, executionBackend,
            [&] {
                return down_mixing_host_tensor(src, srcDescPtr, dst, dstDescPtr, srcDimsTensor,
                                               normalizeWeights, handle);
            },
            [&]() -> RppStatus {
                Rpp32u tensorDims = srcDescPtr->numDims - 1;
                if (tensorDims != 1 && tensorDims != 2) return RPP_ERROR_INVALID_SRC_DIMS;
                return RPP_HIP_CALL(hip_exec_down_mixing_tensor(
                    src, srcDescPtr, dst, dstDescPtr, srcDimsTensor, normalizeWeights, handle));
            });
    });
}

/******************** spectrogram ********************/

RppStatus rppt_spectrogram(RppPtr_t srcPtr, RpptDescPtr srcDescPtr, RppPtr_t dstPtr,
                           RpptDescPtr dstDescPtr, Rpp32s* srcLengthTensor, bool centerWindows,
                           bool reflectPadding, Rpp32f* windowFunction, Rpp32s nfft, Rpp32s power,
                           Rpp32s windowLength, Rpp32s windowStep, rppHandle_t rppHandle,
                           RppBackend executionBackend) {
    rpp::Handle& handle = rpp::deref(rppHandle);
    const rpp::DescView views[] = {rpp::view(srcDescPtr), rpp::view(dstDescPtr)};
    RPP_RETURN_IF_ERROR(rpp::validate<rpp::SpectrogramSpec>(views, handle.GetBatchSize(), nfft,
                                                            power, windowLength, windowStep));
    return rpp::dispatch_dtypes<rpp::SpectrogramSpec>(views, [&](auto s, auto d) {
        auto* src = rpp::tensor_ptr(srcPtr, srcDescPtr, s);
        auto* dst = rpp::tensor_ptr(dstPtr, dstDescPtr, d);
        return rpp::dispatch_backend(
            handle, executionBackend,
            [&] {
                return spectrogram_host_tensor(src, srcDescPtr, dst, dstDescPtr, srcLengthTensor,
                                               centerWindows, reflectPadding, windowFunction, nfft,
                                               power, windowLength, windowStep, handle);
            },
            [&]() -> RppStatus {
                if (srcDescPtr->numDims - 1 != 1) return RPP_ERROR_INVALID_SRC_DIMS;
                if (dstDescPtr->numDims - 1 != 2) return RPP_ERROR_INVALID_DST_DIMS;
                return RPP_HIP_CALL(hip_exec_spectrogram_tensor(
                    src, srcDescPtr, dst, dstDescPtr, srcLengthTensor, centerWindows,
                    reflectPadding, windowFunction, nfft, power, windowLength, windowStep, handle));
            });
    });
}

/******************** mel_filter_bank ********************/

RppStatus rppt_mel_filter_bank(RppPtr_t srcPtr, RpptDescPtr srcDescPtr, RppPtr_t dstPtr,
                               RpptDescPtr dstDescPtr, Rpp32s* srcDimsTensor, Rpp32f maxFreq,
                               Rpp32f minFreq, RpptMelScaleFormula melFormula, Rpp32s numFilter,
                               Rpp32f sampleRate, bool normalize, rppHandle_t rppHandle,
                               RppBackend executionBackend) {
    rpp::Handle& handle = rpp::deref(rppHandle);
    const rpp::DescView views[] = {rpp::view(srcDescPtr), rpp::view(dstDescPtr)};
    RPP_RETURN_IF_ERROR(rpp::validate<rpp::MelFilterBankSpec>(views, handle.GetBatchSize()));
    return rpp::dispatch_dtypes<rpp::MelFilterBankSpec>(views, [&](auto s, auto d) {
        auto* src = rpp::tensor_ptr(srcPtr, srcDescPtr, s);
        auto* dst = rpp::tensor_ptr(dstPtr, dstDescPtr, d);
        return rpp::dispatch_backend(
            handle, executionBackend,
            [&] {
                return mel_filter_bank_host_tensor(src, srcDescPtr, dst, dstDescPtr, srcDimsTensor,
                                                   maxFreq, minFreq, melFormula, numFilter,
                                                   sampleRate, normalize, handle);
            },
            [&]() -> RppStatus {
                if (srcDescPtr->numDims - 1 != 2) return RPP_ERROR_INVALID_SRC_DIMS;
                if (maxFreq < 0 || maxFreq > sampleRate / 2) return RPP_ERROR_INVALID_ARGUMENTS;
                if (minFreq < 0 || minFreq > sampleRate / 2) return RPP_ERROR_INVALID_ARGUMENTS;
                return RPP_HIP_CALL(hip_exec_mel_filter_bank_tensor(
                    src, srcDescPtr, dst, dstDescPtr, srcDimsTensor, maxFreq, minFreq, melFormula,
                    numFilter, sampleRate, normalize, handle));
            });
    });
}

/******************** resample ********************/

RppStatus rppt_resample(RppPtr_t srcPtr, RpptDescPtr srcDescPtr, RppPtr_t dstPtr,
                        RpptDescPtr dstDescPtr, Rpp32f* inRateTensor, Rpp32f* outRateTensor,
                        Rpp32s* srcDimsTensor, RpptResamplingWindow& window, rppHandle_t rppHandle,
                        RppBackend executionBackend) {
    rpp::Handle& handle = rpp::deref(rppHandle);
    const rpp::DescView views[] = {rpp::view(srcDescPtr), rpp::view(dstDescPtr)};
    RPP_RETURN_IF_ERROR(rpp::validate<rpp::ResampleSpec>(views, handle.GetBatchSize()));
    return rpp::dispatch_dtypes<rpp::ResampleSpec>(views, [&](auto s, auto d) {
        auto* src = rpp::tensor_ptr(srcPtr, srcDescPtr, s);
        auto* dst = rpp::tensor_ptr(dstPtr, dstDescPtr, d);
        return rpp::dispatch_backend(
            handle, executionBackend,
            [&] {
                return resample_host_tensor(src, srcDescPtr, dst, dstDescPtr, inRateTensor,
                                            outRateTensor, srcDimsTensor, window, handle);
            },
            [&]() -> RppStatus {
                Rpp32u tensorDims = srcDescPtr->numDims - 1;
                if (tensorDims != 1 && tensorDims != 2) return RPP_ERROR_INVALID_SRC_DIMS;
                return RPP_HIP_CALL(hip_exec_resample_tensor(src, srcDescPtr, dst, dstDescPtr,
                                                             inRateTensor, outRateTensor,
                                                             srcDimsTensor, window, handle));
            });
    });
}

/******************** audio_tensor_add_tensor ********************/

RppStatus rppt_audio_tensor_add_tensor(RppPtr_t srcPtr1, RppPtr_t srcPtr2, RpptDescPtr srcDescPtr,
                                       RppPtr_t dstPtr, RpptDescPtr dstDescPtr,
                                       Rpp32s* srcLengthTensor, rppHandle_t rppHandle,
                                       RppBackend executionBackend) {
    rpp::Handle& handle = rpp::deref(rppHandle);
    const rpp::DescView views[] = {rpp::view(srcDescPtr), rpp::view(dstDescPtr)};
    RPP_RETURN_IF_ERROR(rpp::validate<rpp::AudioTensorAddTensorSpec>(views, handle.GetBatchSize()));
    return rpp::dispatch_dtypes<rpp::AudioTensorAddTensorSpec>(views, [&](auto s, auto d) {
        auto* src1 = rpp::tensor_ptr(srcPtr1, srcDescPtr, s);
        auto* src2 = rpp::tensor_ptr(srcPtr2, srcDescPtr, s);
        auto* dst = rpp::tensor_ptr(dstPtr, dstDescPtr, d);
        return rpp::dispatch_backend(
            handle, executionBackend,
            [&] {
                return audio_tensor_add_tensor_host(src1, src2, srcDescPtr, dst, dstDescPtr,
                                                    srcLengthTensor, handle);
            },
            [&] {
                return RPP_HIP_CALL(hip_exec_audio_tensor_add_tensor(
                    src1, src2, srcDescPtr, dst, dstDescPtr, srcLengthTensor, handle));
            });
    });
}

/******************** audio_tensor_mul_scalar ********************/

RppStatus rppt_audio_tensor_mul_scalar(RppPtr_t srcPtr, Rpp32f scalarValue, RpptDescPtr srcDescPtr,
                                       RppPtr_t dstPtr, RpptDescPtr dstDescPtr,
                                       Rpp32s* srcLengthTensor, rppHandle_t rppHandle,
                                       RppBackend executionBackend) {
    rpp::Handle& handle = rpp::deref(rppHandle);
    const rpp::DescView views[] = {rpp::view(srcDescPtr), rpp::view(dstDescPtr)};
    RPP_RETURN_IF_ERROR(rpp::validate<rpp::AudioTensorMulScalarSpec>(views, handle.GetBatchSize()));
    return rpp::dispatch_dtypes<rpp::AudioTensorMulScalarSpec>(views, [&](auto s, auto d) {
        auto* src = rpp::tensor_ptr(srcPtr, srcDescPtr, s);
        auto* dst = rpp::tensor_ptr(dstPtr, dstDescPtr, d);
        return rpp::dispatch_backend(
            handle, executionBackend,
            [&] {
                return audio_tensor_mul_scalar_host(src, scalarValue, srcDescPtr, dst, dstDescPtr,
                                                    srcLengthTensor, handle);
            },
            [&] {
                return RPP_HIP_CALL(hip_exec_audio_tensor_mul_scalar(
                    src, scalarValue, srcDescPtr, dst, dstDescPtr, srcLengthTensor, handle));
            });
    });
}
