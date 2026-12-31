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

#ifndef HIP_TENSOR_EXECUTORS_HPP
#define HIP_TENSOR_EXECUTORS_HPP

#include <hip/hip_runtime.h>

#include "rpp_hip_load_store.hpp"
// Needed by the spectrogram executor further down. Note that this header #defines the rocFFT
// entry points as object-like macros, which therefore leak into every TU that includes this one.
#include "rocfft_runtime.hpp"

/**************************************** ARITHMETIC OPERATIONS
 * ****************************************/

// -------------------- arithmetic_scalar --------------------

// add_scalar, subtract_scalar, multiply_scalar and fused_multiply_add_scalar: src * mul + addSign *
// add per volume. A null mulTensor means 1 and a null addTensor 0.
RppStatus hip_exec_arithmetic_scalar_tensor(Rpp32f* srcPtr, RpptGenericDescPtr srcGenericDescPtr,
                                            Rpp32f* dstPtr, RpptGenericDescPtr dstGenericDescPtr,
                                            const Rpp32f* mulTensor, const Rpp32f* addTensor,
                                            Rpp32f addSign, const RpptROI3D* roiGenericPtrSrc,
                                            RpptRoi3DType roiType, rpp::Handle& handle);

// -------------------- log_generic --------------------

template <typename T, typename U>
RppStatus hip_exec_log_generic_tensor(T* srcPtr, RpptGenericDescPtr srcGenericDescPtr, U* dstPtr,
                                      RpptGenericDescPtr dstGenericDescPtr, uint* roiTensor,
                                      rpp::Handle& handle);

// -------------------- log1p --------------------

RppStatus hip_exec_log1p_i16_f32_tensor(Rpp16s* srcPtr, RpptGenericDescPtr srcGenericDescPtr,
                                        Rpp32f* dstPtr, RpptGenericDescPtr dstGenericDescPtr,
                                        uint* roiTensor, rpp::Handle& handle);

// -------------------- magnitude --------------------

// T is Rpp8u, half, Rpp32f or Rpp8s.
template <typename T>
RppStatus hip_exec_magnitude_tensor(T* srcPtr1, T* srcPtr2, RpptDescPtr srcDescPtr, T* dstPtr,
                                    RpptDescPtr dstDescPtr, RpptROIPtr roiTensorPtrSrc,
                                    RpptRoiType roiType, rpp::Handle& handle);

// -------------------- tensor_arithmetic_operations --------------------

// D is T for add, subtract and multiply, and Rpp32f for divide.
template <typename T, typename D>
RppStatus hip_exec_tensor_arithmetic_tensor(T* srcPtr1, T* srcPtr2,
                                            RpptGenericDescPtr srcPtr1GenericDescPtr,
                                            RpptGenericDescPtr srcPtr2GenericDescPtr, D* dstPtr,
                                            RpptGenericDescPtr dstGenericDescPtr, RpptOp op,
                                            RpptBroadcastMode broadcastMode, Rpp32u* roiTensor1,
                                            Rpp32u* roiTensor2, rpp::Handle& handle);

/**************************************** AUDIO AUGMENTATIONS
 * ****************************************/

// -------------------- down_mixing --------------------

RppStatus hip_exec_down_mixing_tensor(Rpp32f* srcPtr, RpptDescPtr srcDescPtr, Rpp32f* dstPtr,
                                      RpptDescPtr dstDescPtr, Rpp32s* srcDimsTensor,
                                      bool normalizeWeights, rpp::Handle& handle);

// -------------------- mel_filter_bank --------------------

RppStatus hip_exec_mel_filter_bank_tensor(Rpp32f* srcPtr, RpptDescPtr srcDescPtr, Rpp32f* dstPtr,
                                          RpptDescPtr dstDescPtr, Rpp32s* srcDimsTensor,
                                          Rpp32f maxFreqVal, Rpp32f minFreqVal,
                                          RpptMelScaleFormula melFormula, Rpp32s numFilter,
                                          Rpp32f sampleRate, bool normalize, rpp::Handle& handle);

// -------------------- non_silent_region_detection --------------------

RppStatus hip_exec_non_silent_region_detection_tensor(
    Rpp32f* srcPtr, RpptDescPtr srcDescPtr, Rpp32s* srcLengthTensor, Rpp32s* detectedIndexTensor,
    Rpp32s* detectionLengthTensor, Rpp32f cutOffDB, Rpp32s windowLength, Rpp32f referencePower,
    Rpp32s resetInterval, rpp::Handle& handle);

// -------------------- pre_emphasis_filter --------------------

RppStatus hip_exec_pre_emphasis_filter_tensor(Rpp32f* srcPtr, RpptDescPtr srcDescPtr,
                                              Rpp32f* dstPtr, RpptDescPtr dstDescPtr,
                                              Rpp32f* coeffTensor, Rpp32s* srcLengthTensor,
                                              RpptAudioBorderType borderType, rpp::Handle& handle);

// -------------------- resample --------------------

RppStatus hip_exec_resample_tensor(Rpp32f* srcPtr, RpptDescPtr srcDescPtr, Rpp32f* dstPtr,
                                   RpptDescPtr dstDescPtr, Rpp32f* inRateTensor,
                                   Rpp32f* outRateTensor, Rpp32s* srcDimsTensor,
                                   RpptResamplingWindow& window, rpp::Handle& handle);

// -------------------- spectrogram --------------------

namespace rpp {
// Get or create the handle's cached rocFFT plan for this transform size (keyed by nfft).
// Returns RPP_ERROR_NOT_IMPLEMENTED when rocFFT could not be loaded at runtime.
//
// A rocFFT plan bakes in its batch count, so the cached plan is created for the largest
// batchCount seen so far and *planBatch reports it. It may exceed the caller's batchCount: the
// caller must size and zero its input and output scratch for *planBatch, not for batchCount, so
// that the surplus transforms read zeros. The work buffer is owned by the cache; do not free it.
//
// maxBatch caps that growth; a larger batchCount is rejected without touching the cache. Must be
// a function of nfft alone, or a cached *planBatch could exceed a later call's cap.
RppStatus get_rocfft_plan(Handle& handle, int nfft, size_t batchCount, size_t maxBatch,
                          rocfft_plan* plan, size_t* planBatch, void** workBuffer,
                          size_t* workBufferSize);
}  // namespace rpp

RppStatus hip_exec_spectrogram_tensor(Rpp32f* srcPtr, RpptDescPtr srcDescPtr, Rpp32f* dstPtr,
                                      RpptDescPtr dstDescPtr, Rpp32s* srcLengthTensor,
                                      bool centerWindows, bool reflectPadding,
                                      Rpp32f* windowFunction, Rpp32s nfft, Rpp32s power,
                                      Rpp32s windowLength, Rpp32s windowStep, rpp::Handle& handle);

// -------------------- to_decibels --------------------

RppStatus hip_exec_to_decibels_tensor(Rpp32f* srcPtr, RpptDescPtr srcDescPtr, Rpp32f* dstPtr,
                                      RpptDescPtr dstDescPtr, RpptImagePatchPtr srcDims,
                                      Rpp32f cutOffDB, Rpp32f multiplier, Rpp32f referenceMagnitude,
                                      rpp::Handle& handle);

// -------------------- audio_tensor_add_tensor --------------------

RppStatus hip_exec_audio_tensor_add_tensor(Rpp32f* srcPtr1, Rpp32f* srcPtr2, RpptDescPtr srcDescPtr,
                                           Rpp32f* dstPtr, RpptDescPtr dstDescPtr,
                                           Rpp32s* srcLengthTensor, rpp::Handle& handle);

// -------------------- audio_tensor_mul_scalar --------------------

RppStatus hip_exec_audio_tensor_mul_scalar(Rpp32f* srcPtr, Rpp32f scalarValue,
                                           RpptDescPtr srcDescPtr, Rpp32f* dstPtr,
                                           RpptDescPtr dstDescPtr, Rpp32s* srcLengthTensor,
                                           rpp::Handle& handle);

/**************************************** BITWISE OPERATIONS
 * ****************************************/

// -------------------- bitwise_and, bitwise_or, bitwise_xor --------------------

RppStatus hip_exec_bitwise_binary_tensor(Rpp8u* srcPtr1, Rpp8u* srcPtr2, RpptDescPtr srcDescPtr,
                                         Rpp8u* dstPtr, RpptDescPtr dstDescPtr, RpptBitwiseOp op,
                                         RpptROIPtr roiTensorPtrSrc, RpptRoiType roiType,
                                         rpp::Handle& handle);

// -------------------- bitwise_not --------------------

RppStatus hip_exec_bitwise_not_tensor(Rpp8u* srcPtr, RpptDescPtr srcDescPtr, Rpp8u* dstPtr,
                                      RpptDescPtr dstDescPtr, RpptROIPtr roiTensorPtrSrc,
                                      RpptRoiType roiType, rpp::Handle& handle);

// -------------------- tensor_bitwise_operations --------------------

template <typename T>
RppStatus hip_exec_tensor_bitwise_tensor(T* srcPtr1, T* srcPtr2,
                                         RpptGenericDescPtr srcPtr1GenericDescPtr,
                                         RpptGenericDescPtr srcPtr2GenericDescPtr, T* dstPtr,
                                         RpptGenericDescPtr dstGenericDescPtr, RpptBitwiseOp op,
                                         RpptBroadcastMode broadcastMode, Rpp32u* roiTensor1,
                                         Rpp32u* roiTensor2, rpp::Handle& handle);

/**************************************** COLOR AUGMENTATIONS
 * ****************************************/

// -------------------- brightness --------------------

// T is Rpp8u, half, Rpp32f or Rpp8s.
template <typename T>
RppStatus hip_exec_brightness_tensor(T* srcPtr, RpptDescPtr srcDescPtr, T* dstPtr,
                                     RpptDescPtr dstDescPtr, Rpp32f* alphaTensor,
                                     Rpp32f* betaTensor, RpptROIPtr roiTensorPtrSrc,
                                     RpptRoiType roiType, rpp::Handle& handle);

// -------------------- blend --------------------

// T is Rpp8u, half, Rpp32f or Rpp8s.
template <typename T>
RppStatus hip_exec_blend_tensor(T* srcPtr1, T* srcPtr2, RpptDescPtr srcDescPtr, T* dstPtr,
                                RpptDescPtr dstDescPtr, Rpp32f* alphaTensor,
                                RpptROIPtr roiTensorPtrSrc, RpptRoiType roiType,
                                rpp::Handle& handle);

// -------------------- color_cast --------------------

// T is Rpp8u, half, Rpp32f or Rpp8s.
template <typename T>
RppStatus hip_exec_color_cast_tensor(T* srcPtr, RpptDescPtr srcDescPtr, T* dstPtr,
                                     RpptDescPtr dstDescPtr, RpptRGB* rgbTensor,
                                     Rpp32f* alphaTensor, RpptROIPtr roiTensorPtrSrc,
                                     RpptRoiType roiType, rpp::Handle& handle);

// -------------------- color_temperature --------------------

// T is Rpp8u, half, Rpp32f or Rpp8s.
template <typename T>
RppStatus hip_exec_color_temperature_tensor(T* srcPtr, RpptDescPtr srcDescPtr, T* dstPtr,
                                            RpptDescPtr dstDescPtr, Rpp32s* adjustmentValueTensor,
                                            RpptROIPtr roiTensorPtrSrc, RpptRoiType roiType,
                                            rpp::Handle& handle);

// -------------------- hue --------------------

// T is Rpp8u, half, Rpp32f or Rpp8s.
template <typename T>
RppStatus hip_exec_hue_tensor(T* srcPtr, RpptDescPtr srcDescPtr, T* dstPtr, RpptDescPtr dstDescPtr,
                              Rpp32f* hueTensor, RpptROIPtr roiTensorPtrSrc, RpptRoiType roiType,
                              rpp::Handle& handle);

// -------------------- saturation --------------------

// T is Rpp8u, half, Rpp32f or Rpp8s.
template <typename T>
RppStatus hip_exec_saturation_tensor(T* srcPtr, RpptDescPtr srcDescPtr, T* dstPtr,
                                     RpptDescPtr dstDescPtr, Rpp32f* saturationTensor,
                                     RpptROIPtr roiTensorPtrSrc, RpptRoiType roiType,
                                     rpp::Handle& handle);

// -------------------- color_jitter --------------------

// T is Rpp8u, half, Rpp32f or Rpp8s.
template <typename T>
RppStatus hip_exec_color_jitter_tensor(T* srcPtr, RpptDescPtr srcDescPtr, T* dstPtr,
                                       RpptDescPtr dstDescPtr, Rpp32f* brightnessTensor,
                                       Rpp32f* contrastTensor, Rpp32f* hueTensor,
                                       Rpp32f* saturationTensor, RpptROIPtr roiTensorPtrSrc,
                                       RpptRoiType roiType, rpp::Handle& handle);

// -------------------- color_twist --------------------

// T is Rpp8u, half, Rpp32f or Rpp8s.
template <typename T>
RppStatus hip_exec_color_twist_tensor(T* srcPtr, RpptDescPtr srcDescPtr, T* dstPtr,
                                      RpptDescPtr dstDescPtr, Rpp32f* brightnessTensor,
                                      Rpp32f* contrastTensor, Rpp32f* hueTensor,
                                      Rpp32f* saturationTensor, RpptROIPtr roiTensorPtrSrc,
                                      RpptRoiType roiType, rpp::Handle& handle);

// -------------------- contrast --------------------

// T is Rpp8u, half, Rpp32f or Rpp8s.
template <typename T>
RppStatus hip_exec_contrast_tensor(T* srcPtr, RpptDescPtr srcDescPtr, T* dstPtr,
                                   RpptDescPtr dstDescPtr, Rpp32f* contrastFactorTensor,
                                   Rpp32f* contrastCenterTensor, RpptROIPtr roiTensorPtrSrc,
                                   RpptRoiType roiType, rpp::Handle& handle);

// -------------------- exposure --------------------

// T is Rpp8u, half, Rpp32f or Rpp8s.
template <typename T>
RppStatus hip_exec_exposure_tensor(T* srcPtr, RpptDescPtr srcDescPtr, T* dstPtr,
                                   RpptDescPtr dstDescPtr, Rpp32f* exposureFactorTensor,
                                   RpptROIPtr roiTensorPtrSrc, RpptRoiType roiType,
                                   rpp::Handle& handle);

// -------------------- gamma_correction --------------------

// T is Rpp8u, half, Rpp32f or Rpp8s.
template <typename T>
RppStatus hip_exec_gamma_correction_tensor(T* srcPtr, RpptDescPtr srcDescPtr, T* dstPtr,
                                           RpptDescPtr dstDescPtr, Rpp32f* gammaTensor,
                                           RpptROIPtr roiTensorPtrSrc, RpptRoiType roiType,
                                           rpp::Handle& handle);

// -------------------- lut --------------------

// S -> D is Rpp8u -> Rpp8u, half or Rpp32f, or Rpp8s -> Rpp8s.
template <typename S, typename D>
RppStatus hip_exec_lut_tensor(S* srcPtr, RpptDescPtr srcDescPtr, D* dstPtr, RpptDescPtr dstDescPtr,
                              D* lutPtr, RpptROIPtr roiTensorPtrSrc, RpptRoiType roiType,
                              rpp::Handle& handle);

// -------------------- histogram_equalize --------------------

RppStatus hip_exec_histogram_equalize_tensor(Rpp8u* srcPtr, RpptDescPtr srcDescPtr, Rpp8u* dstPtr,
                                             RpptDescPtr dstDescPtr, RpptROIPtr roiTensorPtrSrc,
                                             RpptRoiType roiType, rpp::Handle& handle);

/**************************************** DATA EXCHANGE OPERATIONS
 * ****************************************/

// -------------------- bayer_to_rgb --------------------

template <typename T>
RppStatus hip_exec_bayer_to_rgb_tensor(T* srcPtr, RpptDescPtr srcDescPtr, T* dstPtr,
                                       RpptDescPtr dstDescPtr, RpptBayerPattern bayerPattern,
                                       RpptROIPtr roiTensorPtrSrc, RpptRoiType roiType,
                                       rpp::Handle& handle);

// -------------------- color_to_greyscale --------------------

template <typename T>
RppStatus hip_exec_color_to_greyscale_tensor(T* srcPtr, RpptDescPtr srcDescPtr, T* dstPtr,
                                             RpptDescPtr dstDescPtr, const Rpp32f* channelWeights,
                                             rpp::Handle& handle);

// -------------------- copy --------------------

// T is Rpp8u, half, Rpp32f or Rpp8s.
template <typename T>
RppStatus hip_exec_copy_tensor(T* srcPtr, RpptDescPtr srcDescPtr, T* dstPtr, RpptDescPtr dstDescPtr,
                               rpp::Handle& handle);

// -------------------- channel_permute --------------------

// T is Rpp8u, half, Rpp32f or Rpp8s.
template <typename T>
RppStatus hip_exec_channel_permute_tensor(T* srcPtr, RpptDescPtr srcDescPtr, T* dstPtr,
                                          RpptDescPtr dstDescPtr, Rpp32u* permutationTensor,
                                          rpp::Handle& handle);

// -------------------- yuv_to_rgb (NV12 8-bit) --------------------

template <typename T>
RppStatus hip_exec_yuv_to_rgb(T* srcYPtr, Rpp32u src_y_pitch, T* srcUVPtr, Rpp32u src_uv_pitch,
                              T* dstPtr, Rpp32u dst_pitch, Rpp32u width, Rpp32u height,
                              RpptColorStandard col_standard, RpptColorRange color_range,
                              rpp::Handle& handle);

// -------------------- yuv_to_rgb_cubic_v (NV12 8-bit, cubic vertical chroma upsample)
// --------------------

template <typename T>
RppStatus hip_exec_yuv_to_rgb_cubic_v(T* srcYPtr, Rpp32u src_y_pitch, T* srcUVPtr,
                                      Rpp32u src_uv_pitch, T* dstPtr, Rpp32u dst_pitch,
                                      Rpp32u width, Rpp32u height, RpptColorStandard col_standard,
                                      RpptColorRange color_range, rpp::Handle& handle);

// -------------------- yuv_to_rgb_linear_v (NV12 8-bit, linear vertical chroma upsample)
// --------------------

template <typename T>
RppStatus hip_exec_yuv_to_rgb_linear_v(T* srcYPtr, Rpp32u src_y_pitch, T* srcUVPtr,
                                       Rpp32u src_uv_pitch, T* dstPtr, Rpp32u dst_pitch,
                                       Rpp32u width, Rpp32u height, RpptColorStandard col_standard,
                                       RpptColorRange color_range, rpp::Handle& handle);

/**************************************** EFFECTS AUGMENTATIONS
 * ****************************************/

// -------------------- erase --------------------

template <typename T>
RppStatus hip_exec_erase_tensor(T* srcPtr, RpptDescPtr srcDescPtr, T* dstPtr,
                                RpptDescPtr dstDescPtr, RpptRoiLtrb* anchorBoxInfoTensor,
                                T* colorsTensor, Rpp32u* numBoxesTensor, RpptROIPtr roiTensorPtrSrc,
                                RpptRoiType roiType, rpp::Handle& handle);

// -------------------- fog --------------------

template <typename T>
RppStatus hip_exec_fog_tensor(T* srcPtr, RpptDescPtr srcDescPtr, T* dstPtr, RpptDescPtr dstDescPtr,
                              const Rpp32f* masks, const Rpp32f* intensityFactor,
                              const Rpp32f* grayFactor, Rpp32u seed, RpptROIPtr roiTensorPtrSrc,
                              RpptRoiType roiType, rpp::Handle& handle);

// -------------------- noise_gaussian --------------------

template <typename T>
RppStatus hip_exec_gaussian_noise_tensor(T* srcPtr, RpptDescPtr srcDescPtr, T* dstPtr,
                                         RpptDescPtr dstDescPtr, Rpp32f* meanTensor,
                                         Rpp32f* stdDevTensor, Rpp32u seed,
                                         RpptROIPtr roiTensorPtrSrc, RpptRoiType roiType,
                                         rpp::Handle& handle);

template <typename T>
RppStatus hip_exec_gaussian_noise_voxel_tensor(T* srcPtr, RpptGenericDescPtr srcGenericDescPtr,
                                               T* dstPtr, RpptGenericDescPtr dstGenericDescPtr,
                                               Rpp32f* meanTensor, Rpp32f* stdDevTensor,
                                               Rpp32u seed, RpptROI3DPtr roiGenericPtrSrc,
                                               RpptRoi3DType roiType, rpp::Handle& handle);

// -------------------- glitch --------------------

template <typename T>
RppStatus hip_exec_glitch_tensor(T* srcPtr, RpptDescPtr srcDescPtr, T* dstPtr,
                                 RpptDescPtr dstDescPtr, RpptChannelOffsets* rgbOffsets,
                                 RpptROIPtr roiTensorPtrSrc, RpptRoiType roiType,
                                 rpp::Handle& handle);

// -------------------- gridmask --------------------

template <typename T>
RppStatus hip_exec_gridmask_tensor(T* srcPtr, RpptDescPtr srcDescPtr, T* dstPtr,
                                   RpptDescPtr dstDescPtr, Rpp32u tileWidth, Rpp32f gridRatio,
                                   Rpp32f gridAngle, RpptUintVector2D translateVector,
                                   RpptROIPtr roiTensorPtrSrc, RpptRoiType roiType,
                                   rpp::Handle& handle);

// -------------------- jitter --------------------

template <typename T>
RppStatus hip_exec_jitter_tensor(T* srcPtr, RpptDescPtr srcDescPtr, T* dstPtr,
                                 RpptDescPtr dstDescPtr, Rpp32u* kernelSizeTensor, Rpp32u seed,
                                 RpptROIPtr roiTensorPtrSrc, RpptRoiType roiType,
                                 rpp::Handle& handle);

// -------------------- non_linear_blend --------------------

template <typename T>
RppStatus hip_exec_non_linear_blend_tensor(T* srcPtr1, T* srcPtr2, RpptDescPtr srcDescPtr,
                                           T* dstPtr, RpptDescPtr dstDescPtr, Rpp32f* stdDevTensor,
                                           RpptROIPtr roiTensorPtrSrc, RpptRoiType roiType,
                                           rpp::Handle& handle);

// -------------------- rain --------------------

template <typename T>
RppStatus hip_exec_rain_tensor(T* srcPtr, RpptDescPtr srcDescPtr, T* dstPtr, RpptDescPtr dstDescPtr,
                               Rpp32f rainPercentage, Rpp32u rainWidth, Rpp32u rainHeight,
                               Rpp32f slantAngle, const Rpp32f* alpha, Rpp32u seed,
                               RpptROIPtr roiTensorPtrSrc, RpptRoiType roiType,
                               rpp::Handle& handle);

// -------------------- ricap --------------------

template <typename T>
RppStatus hip_exec_ricap_tensor(T* srcPtr, RpptDescPtr srcDescPtr, T* dstPtr,
                                RpptDescPtr dstDescPtr, Rpp32u* permutationTensor,
                                RpptROIPtr roiPtrInputCropRegion, RpptRoiType roiType,
                                rpp::Handle& handle);

// -------------------- noise_salt_and_pepper --------------------

template <typename T>
RppStatus hip_exec_salt_and_pepper_noise_tensor(T* srcPtr, RpptDescPtr srcDescPtr, T* dstPtr,
                                                RpptDescPtr dstDescPtr,
                                                Rpp32f* noiseProbabilityTensor,
                                                Rpp32f* saltProbabilityTensor,
                                                Rpp32f* saltValueTensor, Rpp32f* pepperValueTensor,
                                                Rpp32u seed, RpptROIPtr roiTensorPtrSrc,
                                                RpptRoiType roiType, rpp::Handle& handle);

// -------------------- noise_shot --------------------

template <typename T>
RppStatus hip_exec_shot_noise_tensor(T* srcPtr, RpptDescPtr srcDescPtr, T* dstPtr,
                                     RpptDescPtr dstDescPtr, Rpp32f* shotNoiseFactorTensor,
                                     Rpp32u seed, RpptROIPtr roiTensorPtrSrc, RpptRoiType roiType,
                                     rpp::Handle& handle);

// -------------------- spatter --------------------

template <typename T>
RppStatus hip_exec_spatter_tensor(T* srcPtr, RpptDescPtr srcDescPtr, T* dstPtr,
                                  RpptDescPtr dstDescPtr, RpptRGB spatterColor, Rpp32u seed,
                                  RpptROIPtr roiTensorPtrSrc, RpptRoiType roiType,
                                  rpp::Handle& handle);

// -------------------- vignette --------------------

template <typename T>
RppStatus hip_exec_vignette_tensor(T* srcPtr, RpptDescPtr srcDescPtr, T* dstPtr,
                                   RpptDescPtr dstDescPtr, RpptROIPtr roiTensorPtrSrc,
                                   Rpp32f* vignetteIntensityTensor, RpptRoiType roiType,
                                   rpp::Handle& handle);

// -------------------- water --------------------

template <typename T>
RppStatus hip_exec_water_tensor(T* srcPtr, RpptDescPtr srcDescPtr, T* dstPtr,
                                RpptDescPtr dstDescPtr, Rpp32f* amplitudeXTensor,
                                Rpp32f* amplitudeYTensor, Rpp32f* frequencyXTensor,
                                Rpp32f* frequencyYTensor, Rpp32f* phaseXTensor,
                                Rpp32f* phaseYTensor, RpptROIPtr roiTensorPtrSrc,
                                RpptRoiType roiType, rpp::Handle& handle);

// -------------------- pixelate --------------------

template <typename T>
RppStatus hip_exec_pixelate_tensor(T* srcPtr, RpptDescPtr srcDescPtr, T* dstPtr,
                                   RpptDescPtr dstDescPtr, Rpp32f pixelationPercentage,
                                   RpptROIPtr roiTensorPtrSrc, RpptRoiType roiType,
                                   rpp::Handle& handle);

// -------------------- posterize --------------------

// T is Rpp8u, half, Rpp32f or Rpp8s.
template <typename T>
RppStatus hip_exec_posterize_tensor(T* srcPtr, RpptDescPtr srcDescPtr, T* dstPtr,
                                    RpptDescPtr dstDescPtr, Rpp8u* posterizeLevelBits,
                                    RpptROIPtr roiTensorPtrSrc, RpptRoiType roiType,
                                    rpp::Handle& handle);

// -------------------- solarize --------------------

// T is Rpp8u, half, Rpp32f or Rpp8s.
template <typename T>
RppStatus hip_exec_solarize_tensor(T* srcPtr, RpptDescPtr srcDescPtr, T* dstPtr,
                                   RpptDescPtr dstDescPtr, Rpp32f* thresholdTensor,
                                   RpptROIPtr roiTensorPtrSrc, RpptRoiType roiType,
                                   rpp::Handle& handle);

// -------------------- snow --------------------

template <typename T>
RppStatus hip_exec_snow_tensor(T* srcPtr, RpptDescPtr srcDescPtr, T* dstPtr, RpptDescPtr dstDescPtr,
                               Rpp32f* brightnessCoefficient, Rpp32f* snowThreshold,
                               Rpp32s* darkMode, RpptROIPtr roiTensorPtrSrc, RpptRoiType roiType,
                               rpp::Handle& handle);

// -------------------- channel_dropout --------------------

template <typename T>
RppStatus hip_exec_channel_dropout_tensor(T* srcPtr, RpptDescPtr srcDescPtr, T* dstPtr,
                                          RpptDescPtr dstDescPtr, Rpp8u* dropoutTensor,
                                          RpptROIPtr roiTensorPtrSrc, RpptRoiType roiType,
                                          rpp::Handle& handle);

// -------------------- coarse_dropout --------------------

template <typename T>
RppStatus hip_exec_coarse_dropout_tensor(T* srcPtr, RpptDescPtr srcDescPtr, T* dstPtr,
                                         RpptDescPtr dstDescPtr, RpptRoiLtrb* anchorBoxInfoTensor,
                                         Rpp32u* numBoxesTensor, Rpp32u maxBoxesPerImage,
                                         RpptROIPtr roiTensorPtrSrc, RpptRoiType roiType,
                                         rpp::Handle& handle);

// -------------------- grid_dropout --------------------

template <typename T>
RppStatus hip_exec_grid_dropout_tensor(T* srcPtr, RpptDescPtr srcDescPtr, T* dstPtr,
                                       RpptDescPtr dstDescPtr, RpptRoiLtrb* anchorBoxInfoTensor,
                                       Rpp32u boxesInEachImage, Rpp32u maxHoleW, Rpp32u maxHoleH,
                                       RpptROIPtr roiTensorPtrSrc, RpptRoiType roiType,
                                       rpp::Handle& handle);

// -------------------- random_erase --------------------

template <typename T>
RppStatus hip_exec_random_erase_tensor(T* srcPtr, RpptDescPtr srcDescPtr, T* dstPtr,
                                       RpptDescPtr dstDescPtr, RpptRoiLtrb* anchorBoxInfoTensor,
                                       T* noiseBuffer, RpptROIPtr roiTensorPtrSrc,
                                       RpptRoiType roiType, rpp::Handle& handle);

/**************************************** FILTER AUGMENTATIONS
 * ****************************************/

// -------------------- box_filter --------------------

template <typename T>
RppStatus hip_exec_box_filter_tensor(T* srcPtr, RpptDescPtr srcDescPtr, T* dstPtr,
                                     RpptDescPtr dstDescPtr, Rpp32u kernelSize,
                                     RpptROIPtr roiTensorPtrSrc, RpptRoiType roiType,
                                     rpp::Handle& handle);

// -------------------- prewitt_filter --------------------

template <typename T>
RppStatus hip_exec_prewitt_filter_tensor(T* srcPtr, RpptDescPtr srcDescPtr, T* dstPtr,
                                         RpptDescPtr dstDescPtr, Rpp32u prewittType,
                                         RpptROIPtr roiTensorPtrSrc, RpptRoiType roiType,
                                         rpp::Handle& handle);

// -------------------- gaussian_filter --------------------

template <typename T>
RppStatus hip_exec_gaussian_filter_tensor(T* srcPtr, RpptDescPtr srcDescPtr, T* dstPtr,
                                          RpptDescPtr dstDescPtr, Rpp32f* stdDevTensor,
                                          Rpp32u kernelSize, RpptROIPtr roiTensorPtrSrc,
                                          RpptRoiType roiType, rpp::Handle& handle);

// -------------------- sobel_filter --------------------

template <typename T>
RppStatus hip_exec_sobel_filter_tensor(T* srcPtr, RpptDescPtr srcDescPtr, T* dstPtr,
                                       RpptDescPtr dstDescPtr, Rpp32u sobelType, Rpp32u kernelSize,
                                       RpptROIPtr roiTensorPtrSrc, RpptRoiType roiType,
                                       rpp::Handle& handle);

// -------------------- median_filter --------------------

template <typename T>
RppStatus hip_exec_median_filter_tensor(T* srcPtr, RpptDescPtr srcDescPtr, T* dstPtr,
                                        RpptDescPtr dstDescPtr, Rpp32u kernelSize,
                                        RpptROIPtr roiTensorPtrSrc, RpptRoiType roiType,
                                        rpp::Handle& handle);

// -------------------- emboss --------------------

template <typename T>
RppStatus hip_exec_emboss_tensor(T* srcPtr, RpptDescPtr srcDescPtr, T* dstPtr,
                                 RpptDescPtr dstDescPtr, Rpp32f* strength, Rpp32u kernelSize,
                                 RpptROIPtr roiTensorPtrSrc, RpptRoiType roiType,
                                 rpp::Handle& handle);

// -------------------- bilateral_filter --------------------

template <typename T>
RppStatus hip_exec_bilateral_filter_tensor(T* srcPtr, RpptDescPtr srcDescPtr, T* dstPtr,
                                           RpptDescPtr dstDescPtr, Rpp32f* stdDevSpaceTensor,
                                           Rpp32f* stdDevRangeTensor, Rpp32u kernelSize,
                                           RpptROIPtr roiTensorPtrSrc, RpptRoiType roiType,
                                           rpp::Handle& handle);

/**************************************** GEOMETRIC AUGMENTATIONS
 * ****************************************/

// -------------------- crop --------------------

template <typename T>
RppStatus hip_exec_crop_tensor(T* srcPtr, RpptDescPtr srcDescPtr, T* dstPtr, RpptDescPtr dstDescPtr,
                               RpptROIPtr roiTensorPtrSrc, RpptRoiType roiType,
                               rpp::Handle& handle);

// -------------------- crop_and_patch --------------------

template <typename T>
RppStatus hip_exec_crop_and_patch_tensor(T* srcPtr1, T* srcPtr2, RpptDescPtr srcDescPtr, T* dstPtr,
                                         RpptDescPtr dstDescPtr, RpptROIPtr roiTensorPtrSrc,
                                         RpptROIPtr cropTensorPtr, RpptROIPtr patchTensorPtr,
                                         RpptRoiType roiType, rpp::Handle& handle);

// -------------------- crop_mirror_normalize --------------------

template <typename T, typename U>
RppStatus hip_exec_crop_mirror_normalize_tensor(T* srcPtr, RpptDescPtr srcDescPtr, U* dstPtr,
                                                RpptDescPtr dstDescPtr, Rpp32f* offsetTensor,
                                                Rpp32f* multiplierTensor, Rpp32u* mirrorTensor,
                                                RpptROIPtr roiTensorPtrSrc, RpptRoiType roiType,
                                                rpp::Handle& handle);

// -------------------- flip --------------------

template <typename T>
RppStatus hip_exec_flip_tensor(T* srcPtr, RpptDescPtr srcDescPtr, T* dstPtr, RpptDescPtr dstDescPtr,
                               Rpp32u* horizontalTensor, Rpp32u* verticalTensor,
                               RpptROIPtr roiTensorPtrSrc, RpptRoiType roiType,
                               rpp::Handle& handle);

template <typename T>
RppStatus hip_exec_flip_voxel_tensor(T* srcPtr, RpptGenericDescPtr srcGenericDescPtr, T* dstPtr,
                                     RpptGenericDescPtr dstGenericDescPtr,
                                     const Rpp32u* horizontalTensor, const Rpp32u* verticalTensor,
                                     const Rpp32u* depthTensor, const RpptROI3D* roiGenericPtrSrc,
                                     RpptRoi3DType roiType, rpp::Handle& handle);

// -------------------- remap --------------------

template <typename T>
RppStatus hip_exec_remap_tensor(T* srcPtr, RpptDescPtr srcDescPtr, T* dstPtr,
                                RpptDescPtr dstDescPtr, Rpp32f* rowRemapTable,
                                Rpp32f* colRemapTable, RpptDescPtr tableDescPtr,
                                RpptInterpolationType interpolationType, RpptROIPtr roiTensorPtrSrc,
                                RpptRoiType roiType, rpp::Handle& handle);

// -------------------- resize --------------------

// mirrorTensor may be null.
template <typename T>
RppStatus hip_exec_resize_tensor(T* srcPtr, RpptDescPtr srcDescPtr, T* dstPtr,
                                 RpptDescPtr dstDescPtr, RpptImagePatchPtr dstImgSizes,
                                 Rpp32u* mirrorTensor, RpptInterpolationType interpolationType,
                                 RpptROIPtr roiTensorPtrSrc, RpptRoiType roiType,
                                 rpp::Handle& handle);

// -------------------- resize_mirror_normalize --------------------

template <typename S, typename D>
RppStatus hip_exec_resize_mirror_normalize_tensor(S* srcPtr, RpptDescPtr srcDescPtr, D* dstPtr,
                                                  RpptDescPtr dstDescPtr,
                                                  RpptImagePatchPtr dstImgSizes,
                                                  RpptInterpolationType interpolationType,
                                                  Rpp32f* meanTensor, Rpp32f* stdDevTensor,
                                                  Rpp32u* mirrorTensor, RpptROIPtr roiTensorPtrSrc,
                                                  RpptRoiType roiType, rpp::Handle& handle);

// -------------------- lens_correction --------------------

RppStatus hip_exec_lens_correction_tensor(RpptDescPtr srcDescPtr, RpptDescPtr dstDescPtr,
                                          Rpp32f* rowRemapTable, Rpp32f* colRemapTable,
                                          RpptDescPtr remapTableDescPtr, Rpp32f* cameraMatrix,
                                          Rpp32f* distanceCoeffs, RpptROIPtr roiTensorPtrSrc,
                                          RpptRoiType roiType, rpp::Handle& handle);

// -------------------- phase --------------------

// T is Rpp8u, half, Rpp32f or Rpp8s.
template <typename T>
RppStatus hip_exec_phase_tensor(T* srcPtr1, T* srcPtr2, RpptDescPtr srcDescPtr, T* dstPtr,
                                RpptDescPtr dstDescPtr, RpptROIPtr roiTensorPtrSrc,
                                RpptRoiType roiType, rpp::Handle& handle);

// -------------------- slice --------------------

template <typename T>
RppStatus hip_exec_slice_tensor(T* srcPtr, RpptGenericDescPtr srcGenericDescPtr, T* dstPtr,
                                RpptGenericDescPtr dstGenericDescPtr, Rpp32s* anchorTensor,
                                Rpp32s* shapeTensor, T* fillValue, bool enablePadding,
                                Rpp32u* roiTensor, rpp::Handle& handle);

// -------------------- transpose --------------------

template <typename T>
RppStatus hip_exec_transpose_tensor(T* srcPtr, RpptGenericDescPtr srcGenericDescPtr, T* dstPtr,
                                    RpptGenericDescPtr dstGenericDescPtr, Rpp32u* permTensor,
                                    Rpp32u* roiTensor, rpp::Handle& handle);

// -------------------- warp_affine --------------------

template <typename T>
RppStatus hip_exec_warp_affine_tensor(T* srcPtr, RpptDescPtr srcDescPtr, T* dstPtr,
                                      RpptDescPtr dstDescPtr, Rpp32f* affineTensor,
                                      RpptInterpolationType interpolationType,
                                      RpptROIPtr roiTensorPtrSrc, RpptRoiType roiType,
                                      rpp::Handle& handle);

// -------------------- warp_perspective --------------------

template <typename T>
RppStatus hip_exec_warp_perspective_tensor(T* srcPtr, RpptDescPtr srcDescPtr, T* dstPtr,
                                           RpptDescPtr dstDescPtr, Rpp32f* perspectiveTensor,
                                           RpptInterpolationType interpolationType,
                                           RpptROIPtr roiTensorPtrSrc, RpptRoiType roiType,
                                           rpp::Handle& handle);

// -------------------- fisheye --------------------

template <typename T>
RppStatus hip_exec_fisheye_tensor(T* srcPtr, RpptDescPtr srcDescPtr, T* dstPtr,
                                  RpptDescPtr dstDescPtr, RpptROIPtr roiTensorPtrSrc,
                                  RpptRoiType roiType, rpp::Handle& handle);

/**************************************** MORPHOLOGICAL OPERATIONS
 * ****************************************/

template <typename T>
RppStatus hip_exec_dilate_tensor(T* srcPtr, RpptDescPtr srcDescPtr, T* dstPtr,
                                 RpptDescPtr dstDescPtr, Rpp32u kernelSize,
                                 RpptROIPtr roiTensorPtrSrc, RpptRoiType roiType,
                                 rpp::Handle& handle);

template <typename T>
RppStatus hip_exec_erode_tensor(T* srcPtr, RpptDescPtr srcDescPtr, T* dstPtr,
                                RpptDescPtr dstDescPtr, Rpp32u kernelSize,
                                RpptROIPtr roiTensorPtrSrc, RpptRoiType roiType,
                                rpp::Handle& handle);

// -------------------- normalize --------------------

template <typename S, typename D>
RppStatus hip_exec_normalize_tensor(S* srcPtr, RpptGenericDescPtr srcGenericDescPtr, D* dstPtr,
                                    RpptGenericDescPtr dstGenericDescPtr, Rpp32u axisMask,
                                    Rpp32f* meanTensor, Rpp32f* stdDevTensor,
                                    Rpp8u computeMeanStddev, Rpp32f scale, Rpp32f shift,
                                    Rpp32u* roiTensor, rpp::Handle& handle);

// -------------------- tensor_max --------------------

template <typename T>
RppStatus hip_exec_tensor_max(T* srcPtr, RpptDescPtr srcDescPtr, T* maxArr,
                              RpptROIPtr roiTensorPtrSrc, RpptRoiType roiType, rpp::Handle& handle);

// -------------------- tensor_mean --------------------

template <typename T>
RppStatus hip_exec_tensor_mean(T* srcPtr, RpptDescPtr srcDescPtr, Rpp32f* tensorMeanArr,
                               RpptROIPtr roiTensorPtrSrc, RpptRoiType roiType,
                               rpp::Handle& handle);

// -------------------- tensor_min --------------------

template <typename T>
RppStatus hip_exec_tensor_min(T* srcPtr, RpptDescPtr srcDescPtr, T* minArr,
                              RpptROIPtr roiTensorPtrSrc, RpptRoiType roiType, rpp::Handle& handle);

// -------------------- tensor_stddev --------------------

template <typename T>
RppStatus hip_exec_tensor_stddev(T* srcPtr, RpptDescPtr srcDescPtr, Rpp32f* tensorStddevArr,
                                 Rpp32f* meanTensor, RpptROIPtr roiTensorPtrSrc,
                                 RpptRoiType roiType, rpp::Handle& handle);

// -------------------- tensor_sum --------------------

// Out is Rpp64u for U8, Rpp64s for I8 and Rpp32f for F16/F32.
template <typename T, typename Out>
RppStatus hip_exec_tensor_sum(T* srcPtr, RpptDescPtr srcDescPtr, Out* tensorSumArr,
                              RpptROIPtr roiTensorPtrSrc, RpptRoiType roiType, rpp::Handle& handle);

// -------------------- threshold --------------------

// T is Rpp8u, half, Rpp32f or Rpp8s.
template <typename T>
RppStatus hip_exec_threshold_tensor(T* srcPtr, RpptDescPtr srcDescPtr, T* dstPtr,
                                    RpptDescPtr dstDescPtr, Rpp32f* minTensor, Rpp32f* maxTensor,
                                    RpptROIPtr roiTensorPtrSrc, RpptRoiType roiType,
                                    rpp::Handle& handle);

// -------------------- concat --------------------

template <typename T>
RppStatus hip_exec_concat_tensor(T* srcPtr1, RpptGenericDescPtr srcPtr1GenericDescPtr, T* srcPtr2,
                                 RpptGenericDescPtr srcPtr2GenericDescPtr, T* dstPtr,
                                 RpptGenericDescPtr dstGenericDescPtr, Rpp32u axis,
                                 Rpp32u* srcPtr1roiTensor, Rpp32u* srcPtr2roiTensor,
                                 rpp::Handle& handle);

// -------------------- jpeg_compression distortion --------------------

template <typename T>
RppStatus hip_exec_jpeg_compression_distortion(T* srcPtr, RpptDescPtr srcDescPtr, T* dstPtr,
                                               RpptDescPtr dstDescPtr, Rpp32s* qualityTensor,
                                               RpptROIPtr roiTensorPtrSrc, RpptRoiType roiType,
                                               rpp::Handle& handle);

#endif  // HIP_TENSOR_EXECUTORS_HPP
