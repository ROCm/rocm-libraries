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

#include "rppt_tensor_effects_augmentations.h"

#include <random>
#include <type_traits>

#include "api_helpers.hpp"
#include "fog_mask.hpp"
#include "host_tensor_executors.hpp"
#include "kernel_dims.hpp"
#include "rpp_cpu_random.hpp"
#include "rpp_dispatch.hpp"
#include "rppdefs.h"
#include "rppt_validate.hpp"
#include "spec/channel_dropout_spec.hpp"
#include "spec/coarse_dropout_spec.hpp"
#include "spec/cutout_dropout_spec.hpp"
#include "spec/erase_spec.hpp"
#include "spec/fog_spec.hpp"
#include "spec/gaussian_noise_spec.hpp"
#include "spec/gaussian_noise_voxel_spec.hpp"
#include "spec/glitch_spec.hpp"
#include "spec/grid_dropout_spec.hpp"
#include "spec/gridmask_spec.hpp"
#include "spec/jitter_spec.hpp"
#include "spec/non_linear_blend_spec.hpp"
#include "spec/pixelate_spec.hpp"
#include "spec/posterize_spec.hpp"
#include "spec/rain_spec.hpp"
#include "spec/random_erase_spec.hpp"
#include "spec/ricap_spec.hpp"
#include "spec/salt_and_pepper_noise_spec.hpp"
#include "spec/shot_noise_spec.hpp"
#include "spec/snow_spec.hpp"
#include "spec/solarize_spec.hpp"
#include "spec/spatter_spec.hpp"
#include "spec/vignette_spec.hpp"
#include "spec/water_spec.hpp"

#ifdef GPU_SUPPORT
#include "hip_tensor_executors.hpp"

// Seeds a xorwow state and copies it to the start of the handle's GPU scratch buffer.
template <typename State>
static RppStatus hip_seed_xorwow_state(rpp::Handle& handle, Rpp32u seed, State*& d_state) {
    State state{};
    state.x[0] = 0x75BCD15 + seed;
    state.x[1] = 0x159A55E5 + seed;
    state.x[2] = 0x1F123BB5 + seed;
    state.x[3] = 0x5491333 + seed;
    state.x[4] = 0x583F19 + seed;
    state.counter = 0x64F0C9 + seed;
    d_state = reinterpret_cast<State*>(handle.GetInitHandle()->mem.mgpu.scratchBufferHip.floatmem);
    RPP_HIP_RETURN_IF_ERROR(hipMemcpy(d_state, &state, sizeof(State), hipMemcpyHostToDevice));
    return RPP_SUCCESS;
}
#endif  // GPU_SUPPORT

// Rejects ROIs larger than the spatter mask.
static RppStatus check_spatter_roi(const RpptROI* roi, Rpp32u n, RpptRoiType roiType) {
    if (roiType == RpptRoiType::XYWH) {
        for (Rpp32u i = 0; i < n; i++)
            if ((roi[i].xywhROI.roiWidth > SPATTER_MAX_WIDTH) ||
                (roi[i].xywhROI.roiHeight > SPATTER_MAX_HEIGHT))
                return RPP_ERROR_HIGH_SRC_DIMENSION;
    } else if (roiType == RpptRoiType::LTRB) {
        for (Rpp32u i = 0; i < n; i++)
            if ((roi[i].ltrbROI.rb.x - roi[i].ltrbROI.lt.x > SPATTER_MAX_XDIM) ||
                (roi[i].ltrbROI.rb.y - roi[i].ltrbROI.lt.y > SPATTER_MAX_YDIM))
                return RPP_ERROR_HIGH_SRC_DIMENSION;
    }
    return RPP_SUCCESS;
}

/******************** gridmask ********************/

RppStatus rppt_gridmask(RppPtr_t srcPtr, RpptDescPtr srcDescPtr, RppPtr_t dstPtr,
                        RpptDescPtr dstDescPtr, Rpp32u tileWidth, Rpp32f gridRatio,
                        Rpp32f gridAngle, RpptUintVector2D translateVector,
                        RpptROIPtr roiTensorPtrSrc, RpptRoiType roiType, rppHandle_t rppHandle,
                        RppBackend executionBackend) {
    rpp::Handle& handle = rpp::deref(rppHandle);
    const rpp::DescView views[] = {rpp::view(srcDescPtr), rpp::view(dstDescPtr)};
    RPP_RETURN_IF_ERROR(rpp::validate<rpp::GridmaskSpec>(views, handle.GetBatchSize()));
    return rpp::dispatch_dtypes<rpp::GridmaskSpec>(views, [&](auto s, auto d) {
        auto* src = rpp::tensor_ptr(srcPtr, srcDescPtr, s);
        auto* dst = rpp::tensor_ptr(dstPtr, dstDescPtr, d);
        return rpp::dispatch_backend(
            handle, executionBackend,
            [&] {
                return gridmask_host_tensor(src, srcDescPtr, dst, dstDescPtr, tileWidth, gridRatio,
                                            gridAngle, translateVector, roiTensorPtrSrc, roiType,
                                            get_layout_params(srcDescPtr->layout, srcDescPtr->c),
                                            handle);
            },
            [&] {
#ifdef GPU_SUPPORT
                using T = typename decltype(s)::type;
                const int fill = std::is_same_v<T, Rpp8s> ? -128 : 0;
                RPP_HIP_RETURN_IF_ERROR(
                    hipMemset(dst, fill, dstDescPtr->n * dstDescPtr->strides.nStride * sizeof(T)));
                return hip_exec_gridmask_tensor(rpp::hip_ptr(src), srcDescPtr, rpp::hip_ptr(dst),
                                                dstDescPtr, tileWidth, gridRatio, gridAngle,
                                                translateVector, roiTensorPtrSrc, roiType, handle);
#else
                return RPP_ERROR_INCOMPATIBLE_BACKEND;
#endif
            });
    });
}

/******************** spatter ********************/

RppStatus rppt_spatter(RppPtr_t srcPtr, RpptDescPtr srcDescPtr, RppPtr_t dstPtr,
                       RpptDescPtr dstDescPtr, RpptRGB spatterColor, RpptROIPtr roiTensorPtrSrc,
                       RpptRoiType roiType, rppHandle_t rppHandle, RppBackend executionBackend) {
    rpp::Handle& handle = rpp::deref(rppHandle);
    const rpp::DescView views[] = {rpp::view(srcDescPtr), rpp::view(dstDescPtr)};
    RPP_RETURN_IF_ERROR(rpp::validate<rpp::SpatterSpec>(views, handle.GetBatchSize()));
    return rpp::dispatch_dtypes<rpp::SpatterSpec>(views, [&](auto s, auto d) {
        auto* src = rpp::tensor_ptr(srcPtr, srcDescPtr, s);
        auto* dst = rpp::tensor_ptr(dstPtr, dstDescPtr, d);
        // The ROI tensor is host memory on HOST and device memory on HIP, so each backend
        // checks its own copy.
        return rpp::dispatch_backend(
            handle, executionBackend,
            [&] {
                RPP_RETURN_IF_ERROR(check_spatter_roi(roiTensorPtrSrc, srcDescPtr->n, roiType));
                return spatter_host_tensor(
                    src, srcDescPtr, dst, dstDescPtr, spatterColor, roiTensorPtrSrc, roiType,
                    get_layout_params(srcDescPtr->layout, srcDescPtr->c), handle);
            },
            [&] {
#ifdef GPU_SUPPORT
                RpptROI roiTensorPtrSrcHost[dstDescPtr->n];
                RPP_HIP_RETURN_IF_ERROR(hipMemcpy(roiTensorPtrSrcHost, roiTensorPtrSrc,
                                                  dstDescPtr->n * sizeof(RpptROI),
                                                  hipMemcpyDeviceToHost));
                RPP_RETURN_IF_ERROR(check_spatter_roi(roiTensorPtrSrcHost, dstDescPtr->n, roiType));

                std::random_device rd;
                std::mt19937 gen(rd());
                Rpp32u *maskLocArrHostX = nullptr, *maskLocArrHostY = nullptr;
                RPP_HIP_RETURN_IF_ERROR(
                    hipHostMalloc(&maskLocArrHostX, dstDescPtr->n * sizeof(Rpp32u)));
                RPP_HIP_RETURN_IF_ERROR(
                    hipHostMalloc(&maskLocArrHostY, dstDescPtr->n * sizeof(Rpp32u)));
                for (int i = 0; i < dstDescPtr->n; i++) {
                    std::uniform_int_distribution<> distribX(
                        0, SPATTER_MAX_WIDTH - roiTensorPtrSrcHost[i].xywhROI.roiWidth);
                    std::uniform_int_distribution<> distribY(
                        0, SPATTER_MAX_HEIGHT - roiTensorPtrSrcHost[i].xywhROI.roiHeight);
                    maskLocArrHostX[i] = distribX(gen);
                    maskLocArrHostY[i] = distribY(gen);
                }
                RppStatus status = hip_exec_spatter_tensor(
                    rpp::hip_ptr(src), srcDescPtr, rpp::hip_ptr(dst), dstDescPtr, spatterColor,
                    maskLocArrHostX, maskLocArrHostY, roiTensorPtrSrc, roiType, handle);
                RPP_HIP_RETURN_IF_ERROR(hipHostFree(maskLocArrHostX));
                RPP_HIP_RETURN_IF_ERROR(hipHostFree(maskLocArrHostY));
                return status;
#else
                return RPP_ERROR_INCOMPATIBLE_BACKEND;
#endif
            });
    });
}

/******************** salt_and_pepper_noise ********************/

RppStatus rppt_salt_and_pepper_noise(RppPtr_t srcPtr, RpptDescPtr srcDescPtr, RppPtr_t dstPtr,
                                     RpptDescPtr dstDescPtr, Rpp32f* noiseProbabilityTensor,
                                     Rpp32f* saltProbabilityTensor, Rpp32f* saltValueTensor,
                                     Rpp32f* pepperValueTensor, Rpp32u seed,
                                     RpptROIPtr roiTensorPtrSrc, RpptRoiType roiType,
                                     rppHandle_t rppHandle, RppBackend executionBackend) {
    rpp::Handle& handle = rpp::deref(rppHandle);
    const rpp::DescView views[] = {rpp::view(srcDescPtr), rpp::view(dstDescPtr)};
    RPP_RETURN_IF_ERROR(rpp::validate<rpp::SaltAndPepperNoiseSpec>(
        views, handle.GetBatchSize(), noiseProbabilityTensor, saltProbabilityTensor,
        saltValueTensor, pepperValueTensor));
    return rpp::dispatch_dtypes<rpp::SaltAndPepperNoiseSpec>(views, [&](auto s, auto d) {
        auto* src = rpp::tensor_ptr(srcPtr, srcDescPtr, s);
        auto* dst = rpp::tensor_ptr(dstPtr, dstDescPtr, d);
        return rpp::dispatch_backend(
            handle, executionBackend,
            [&] {
                RpptXorwowState xorwowInitialState[SIMD_FLOAT_VECTOR_LENGTH];
                rpp_host_rng_xorwow_f32_initialize_multiseed_stream<SIMD_FLOAT_VECTOR_LENGTH>(
                    xorwowInitialState, seed);
                return salt_and_pepper_noise_host_tensor(
                    src, srcDescPtr, dst, dstDescPtr, noiseProbabilityTensor, saltProbabilityTensor,
                    saltValueTensor, pepperValueTensor, xorwowInitialState, roiTensorPtrSrc,
                    roiType, get_layout_params(srcDescPtr->layout, srcDescPtr->c), handle);
            },
            [&] {
#ifdef GPU_SUPPORT
                RpptXorwowState* d_xorwowInitialStatePtr;
                RPP_RETURN_IF_ERROR(hip_seed_xorwow_state(handle, seed, d_xorwowInitialStatePtr));
                return hip_exec_salt_and_pepper_noise_tensor(
                    rpp::hip_ptr(src), srcDescPtr, rpp::hip_ptr(dst), dstDescPtr,
                    noiseProbabilityTensor, saltProbabilityTensor, saltValueTensor,
                    pepperValueTensor, d_xorwowInitialStatePtr, roiTensorPtrSrc, roiType, handle);
#else
                return RPP_ERROR_INCOMPATIBLE_BACKEND;
#endif
            });
    });
}

/******************** shot_noise ********************/

RppStatus rppt_shot_noise(RppPtr_t srcPtr, RpptDescPtr srcDescPtr, RppPtr_t dstPtr,
                          RpptDescPtr dstDescPtr, Rpp32f* shotNoiseFactorTensor, Rpp32u seed,
                          RpptROIPtr roiTensorPtrSrc, RpptRoiType roiType, rppHandle_t rppHandle,
                          RppBackend executionBackend) {
    rpp::Handle& handle = rpp::deref(rppHandle);
    const rpp::DescView views[] = {rpp::view(srcDescPtr), rpp::view(dstDescPtr)};
    RPP_RETURN_IF_ERROR(
        rpp::validate<rpp::ShotNoiseSpec>(views, handle.GetBatchSize(), shotNoiseFactorTensor));
    return rpp::dispatch_dtypes<rpp::ShotNoiseSpec>(views, [&](auto s, auto d) {
        auto* src = rpp::tensor_ptr(srcPtr, srcDescPtr, s);
        auto* dst = rpp::tensor_ptr(dstPtr, dstDescPtr, d);
        return rpp::dispatch_backend(
            handle, executionBackend,
            [&] {
                RpptXorwowState xorwowInitialState[SIMD_FLOAT_VECTOR_LENGTH];
                rpp_host_rng_xorwow_f32_initialize_multiseed_stream<SIMD_FLOAT_VECTOR_LENGTH>(
                    xorwowInitialState, seed);
                return shot_noise_host_tensor(
                    src, srcDescPtr, dst, dstDescPtr, shotNoiseFactorTensor, xorwowInitialState,
                    roiTensorPtrSrc, roiType, get_layout_params(srcDescPtr->layout, srcDescPtr->c),
                    handle);
            },
            [&] {
#ifdef GPU_SUPPORT
                RpptXorwowStateBoxMuller* d_xorwowInitialStatePtr;
                RPP_RETURN_IF_ERROR(hip_seed_xorwow_state(handle, seed, d_xorwowInitialStatePtr));
                return hip_exec_shot_noise_tensor(rpp::hip_ptr(src), srcDescPtr, rpp::hip_ptr(dst),
                                                  dstDescPtr, shotNoiseFactorTensor,
                                                  d_xorwowInitialStatePtr, roiTensorPtrSrc, roiType,
                                                  handle);
#else
                return RPP_ERROR_INCOMPATIBLE_BACKEND;
#endif
            });
    });
}

/******************** gaussian_noise ********************/

RppStatus rppt_gaussian_noise(RppPtr_t srcPtr, RpptDescPtr srcDescPtr, RppPtr_t dstPtr,
                              RpptDescPtr dstDescPtr, Rpp32f* meanTensor, Rpp32f* stdDevTensor,
                              Rpp32u seed, RpptROIPtr roiTensorPtrSrc, RpptRoiType roiType,
                              rppHandle_t rppHandle, RppBackend executionBackend) {
    rpp::Handle& handle = rpp::deref(rppHandle);
    const rpp::DescView views[] = {rpp::view(srcDescPtr), rpp::view(dstDescPtr)};
    RPP_RETURN_IF_ERROR(rpp::validate<rpp::GaussianNoiseSpec>(views, handle.GetBatchSize()));
    return rpp::dispatch_dtypes<rpp::GaussianNoiseSpec>(views, [&](auto s, auto d) {
        auto* src = rpp::tensor_ptr(srcPtr, srcDescPtr, s);
        auto* dst = rpp::tensor_ptr(dstPtr, dstDescPtr, d);
        return rpp::dispatch_backend(
            handle, executionBackend,
            [&] {
                RpptXorwowStateBoxMuller xorwowInitialState[SIMD_FLOAT_VECTOR_LENGTH];
                rpp_host_rng_xorwow_f32_initialize_multiseed_stream_boxmuller<
                    SIMD_FLOAT_VECTOR_LENGTH>(xorwowInitialState, seed);
                return gaussian_noise_host_tensor(
                    src, srcDescPtr, dst, dstDescPtr, meanTensor, stdDevTensor, xorwowInitialState,
                    roiTensorPtrSrc, roiType, get_layout_params(srcDescPtr->layout, srcDescPtr->c),
                    handle);
            },
            [&] {
#ifdef GPU_SUPPORT
                RpptXorwowStateBoxMuller* d_xorwowInitialStatePtr;
                RPP_RETURN_IF_ERROR(hip_seed_xorwow_state(handle, seed, d_xorwowInitialStatePtr));
                return hip_exec_gaussian_noise_tensor(
                    rpp::hip_ptr(src), srcDescPtr, rpp::hip_ptr(dst), dstDescPtr, meanTensor,
                    stdDevTensor, d_xorwowInitialStatePtr, roiTensorPtrSrc, roiType, handle);
#else
                return RPP_ERROR_INCOMPATIBLE_BACKEND;
#endif
            });
    });
}

RppStatus rppt_gaussian_noise_voxel(RppPtr_t srcPtr, RpptGenericDescPtr srcGenericDescPtr,
                                    RppPtr_t dstPtr, RpptGenericDescPtr dstGenericDescPtr,
                                    Rpp32f* meanTensor, Rpp32f* stdDevTensor, Rpp32u seed,
                                    RpptROI3DPtr roiGenericPtrSrc, RpptRoi3DType roiType,
                                    rppHandle_t rppHandle, RppBackend executionBackend) {
    rpp::Handle& handle = rpp::deref(rppHandle);
    const rpp::DescView views[] = {rpp::view(srcGenericDescPtr), rpp::view(dstGenericDescPtr)};
    RPP_RETURN_IF_ERROR(rpp::validate<rpp::GaussianNoiseVoxelSpec>(views, handle.GetBatchSize()));
    return rpp::dispatch_dtypes<rpp::GaussianNoiseVoxelSpec>(views, [&](auto s, auto d) {
        auto* src = rpp::tensor_ptr(srcPtr, srcGenericDescPtr, s);
        auto* dst = rpp::tensor_ptr(dstPtr, dstGenericDescPtr, d);
        return rpp::dispatch_backend(
            handle, executionBackend,
            [&] {
                RpptXorwowStateBoxMuller xorwowInitialState[SIMD_FLOAT_VECTOR_LENGTH];
                rpp_host_rng_xorwow_f32_initialize_multiseed_stream_boxmuller<
                    SIMD_FLOAT_VECTOR_LENGTH>(xorwowInitialState, seed);
                return gaussian_noise_voxel_host_tensor(
                    src, srcGenericDescPtr, dst, dstGenericDescPtr, meanTensor, stdDevTensor,
                    xorwowInitialState, roiGenericPtrSrc, roiType,
                    get_layout_params(srcGenericDescPtr->layout, views[0].c), handle);
            },
            [&] {
#ifdef GPU_SUPPORT
                RpptXorwowStateBoxMuller* d_xorwowInitialStatePtr;
                RPP_RETURN_IF_ERROR(hip_seed_xorwow_state(handle, seed, d_xorwowInitialStatePtr));
                return hip_exec_gaussian_noise_voxel_tensor(
                    rpp::hip_ptr(src), srcGenericDescPtr, rpp::hip_ptr(dst), dstGenericDescPtr,
                    d_xorwowInitialStatePtr, meanTensor, stdDevTensor, roiGenericPtrSrc, handle);
#else
                return RPP_ERROR_INCOMPATIBLE_BACKEND;
#endif
            });
    });
}

/******************** non_linear_blend ********************/

RppStatus rppt_non_linear_blend(RppPtr_t srcPtr1, RppPtr_t srcPtr2, RpptDescPtr srcDescPtr,
                                RppPtr_t dstPtr, RpptDescPtr dstDescPtr, Rpp32f* stdDevTensor,
                                RpptROIPtr roiTensorPtrSrc, RpptRoiType roiType,
                                rppHandle_t rppHandle, RppBackend executionBackend) {
    rpp::Handle& handle = rpp::deref(rppHandle);
    const rpp::DescView views[] = {rpp::view(srcDescPtr), rpp::view(dstDescPtr)};
    RPP_RETURN_IF_ERROR(
        rpp::validate<rpp::NonLinearBlendSpec>(views, handle.GetBatchSize(), stdDevTensor));
    return rpp::dispatch_dtypes<rpp::NonLinearBlendSpec>(views, [&](auto s, auto d) {
        auto* src1 = rpp::tensor_ptr(srcPtr1, srcDescPtr, s);
        auto* src2 = rpp::tensor_ptr(srcPtr2, srcDescPtr, s);
        auto* dst = rpp::tensor_ptr(dstPtr, dstDescPtr, d);
        return rpp::dispatch_backend(
            handle, executionBackend,
            [&] {
                return non_linear_blend_host_tensor(
                    src1, src2, srcDescPtr, dst, dstDescPtr, stdDevTensor, roiTensorPtrSrc, roiType,
                    get_layout_params(srcDescPtr->layout, srcDescPtr->c), handle);
            },
            [&] {
                return RPP_HIP_CALL(hip_exec_non_linear_blend_tensor(
                    rpp::hip_ptr(src1), rpp::hip_ptr(src2), srcDescPtr, rpp::hip_ptr(dst),
                    dstDescPtr, stdDevTensor, roiTensorPtrSrc, roiType, handle));
            });
    });
}

/******************** water ********************/

RppStatus rppt_water(RppPtr_t srcPtr, RpptDescPtr srcDescPtr, RppPtr_t dstPtr,
                     RpptDescPtr dstDescPtr, Rpp32f* amplitudeXTensor, Rpp32f* amplitudeYTensor,
                     Rpp32f* frequencyXTensor, Rpp32f* frequencyYTensor, Rpp32f* phaseXTensor,
                     Rpp32f* phaseYTensor, RpptROIPtr roiTensorPtrSrc, RpptRoiType roiType,
                     rppHandle_t rppHandle, RppBackend executionBackend) {
    rpp::Handle& handle = rpp::deref(rppHandle);
    const rpp::DescView views[] = {rpp::view(srcDescPtr), rpp::view(dstDescPtr)};
    RPP_RETURN_IF_ERROR(rpp::validate<rpp::WaterSpec>(views, handle.GetBatchSize()));
    return rpp::dispatch_dtypes<rpp::WaterSpec>(views, [&](auto s, auto d) {
        auto* src = rpp::tensor_ptr(srcPtr, srcDescPtr, s);
        auto* dst = rpp::tensor_ptr(dstPtr, dstDescPtr, d);
        return rpp::dispatch_backend(
            handle, executionBackend,
            [&] {
                return water_host_tensor(src, srcDescPtr, dst, dstDescPtr, amplitudeXTensor,
                                         amplitudeYTensor, frequencyXTensor, frequencyYTensor,
                                         phaseXTensor, phaseYTensor, roiTensorPtrSrc, roiType,
                                         handle);
            },
            [&] {
                return RPP_HIP_CALL(hip_exec_water_tensor(
                    rpp::hip_ptr(src), srcDescPtr, rpp::hip_ptr(dst), dstDescPtr, amplitudeXTensor,
                    amplitudeYTensor, frequencyXTensor, frequencyYTensor, phaseXTensor,
                    phaseYTensor, roiTensorPtrSrc, roiType, handle));
            });
    });
}

/******************** vignette ********************/

RppStatus rppt_vignette(RppPtr_t srcPtr, RpptDescPtr srcDescPtr, RppPtr_t dstPtr,
                        RpptDescPtr dstDescPtr, Rpp32f* vignetteIntensityTensor,
                        RpptROIPtr roiTensorPtrSrc, RpptRoiType roiType, rppHandle_t rppHandle,
                        RppBackend executionBackend) {
    rpp::Handle& handle = rpp::deref(rppHandle);
    const rpp::DescView views[] = {rpp::view(srcDescPtr), rpp::view(dstDescPtr)};
    RPP_RETURN_IF_ERROR(rpp::validate<rpp::VignetteSpec>(views, handle.GetBatchSize()));
    return rpp::dispatch_dtypes<rpp::VignetteSpec>(views, [&](auto s, auto d) {
        auto* src = rpp::tensor_ptr(srcPtr, srcDescPtr, s);
        auto* dst = rpp::tensor_ptr(dstPtr, dstDescPtr, d);
        return rpp::dispatch_backend(
            handle, executionBackend,
            [&] {
                return vignette_host_tensor(
                    src, srcDescPtr, dst, dstDescPtr, vignetteIntensityTensor, roiTensorPtrSrc,
                    roiType, get_layout_params(srcDescPtr->layout, srcDescPtr->c), handle);
            },
            [&] {
                return RPP_HIP_CALL(hip_exec_vignette_tensor(
                    rpp::hip_ptr(src), srcDescPtr, rpp::hip_ptr(dst), dstDescPtr, roiTensorPtrSrc,
                    vignetteIntensityTensor, roiType, handle));
            });
    });
}

/******************** erase ********************/

RppStatus rppt_erase(RppPtr_t srcPtr, RpptDescPtr srcDescPtr, RppPtr_t dstPtr,
                     RpptDescPtr dstDescPtr, RpptRoiLtrb* anchorBoxInfoTensor,
                     RppPtr_t colorsTensor, Rpp32u* numBoxesTensor, RpptROIPtr roiTensorPtrSrc,
                     RpptRoiType roiType, rppHandle_t rppHandle, RppBackend executionBackend) {
    rpp::Handle& handle = rpp::deref(rppHandle);
    const rpp::DescView views[] = {rpp::view(srcDescPtr), rpp::view(dstDescPtr)};
    RPP_RETURN_IF_ERROR(rpp::validate<rpp::EraseSpec>(views, handle.GetBatchSize()));
    return rpp::dispatch_dtypes<rpp::EraseSpec>(views, [&](auto s, auto d) {
        using T = typename decltype(s)::type;
        auto* src = rpp::tensor_ptr(srcPtr, srcDescPtr, s);
        auto* dst = rpp::tensor_ptr(dstPtr, dstDescPtr, d);
        T* colors = static_cast<T*>(colorsTensor);
        return rpp::dispatch_backend(
            handle, executionBackend,
            [&] {
                return erase_host_tensor(src, srcDescPtr, dst, dstDescPtr, anchorBoxInfoTensor,
                                         colors, numBoxesTensor, roiTensorPtrSrc, roiType,
                                         get_layout_params(srcDescPtr->layout, srcDescPtr->c),
                                         handle);
            },
            [&] {
                return RPP_HIP_CALL(
                    hip_exec_erase_tensor(rpp::hip_ptr(src), srcDescPtr, rpp::hip_ptr(dst),
                                          dstDescPtr, anchorBoxInfoTensor, rpp::hip_ptr(colors),
                                          numBoxesTensor, roiTensorPtrSrc, roiType, handle));
            });
    });
}

/******************** ricap ********************/

RppStatus rppt_ricap(RppPtr_t srcPtr, RpptDescPtr srcDescPtr, RppPtr_t dstPtr,
                     RpptDescPtr dstDescPtr, Rpp32u* permutationTensor,
                     RpptROIPtr roiPtrInputCropRegion, RpptRoiType roiType, rppHandle_t rppHandle,
                     RppBackend executionBackend) {
    rpp::Handle& handle = rpp::deref(rppHandle);
    const rpp::DescView views[] = {rpp::view(srcDescPtr), rpp::view(dstDescPtr)};
    RPP_RETURN_IF_ERROR(rpp::validate<rpp::RicapSpec>(views, handle.GetBatchSize(), srcDescPtr,
                                                      roiPtrInputCropRegion, roiType));
    return rpp::dispatch_dtypes<rpp::RicapSpec>(views, [&](auto s, auto d) {
        auto* src = rpp::tensor_ptr(srcPtr, srcDescPtr, s);
        auto* dst = rpp::tensor_ptr(dstPtr, dstDescPtr, d);
        return rpp::dispatch_backend(
            handle, executionBackend,
            [&] {
                return ricap_host_tensor(
                    src, srcDescPtr, dst, dstDescPtr, permutationTensor, roiPtrInputCropRegion,
                    roiType, get_layout_params(srcDescPtr->layout, srcDescPtr->c), handle);
            },
            [&] {
#ifdef GPU_SUPPORT
                Rpp32u* permutationHipTensor = reinterpret_cast<Rpp32u*>(
                    handle.GetInitHandle()->mem.mgpu.scratchBufferHip.floatmem);
                RPP_HIP_RETURN_IF_ERROR(hipMemcpy(permutationHipTensor, permutationTensor,
                                                  sizeof(Rpp32u) * 4 * dstDescPtr->n,
                                                  hipMemcpyHostToDevice));
                return hip_exec_ricap_tensor(rpp::hip_ptr(src), srcDescPtr, rpp::hip_ptr(dst),
                                             dstDescPtr, permutationHipTensor,
                                             roiPtrInputCropRegion, roiType, handle);
#else
                return RPP_ERROR_INCOMPATIBLE_BACKEND;
#endif
            });
    });
}

/******************** glitch ********************/

RppStatus rppt_glitch(RppPtr_t srcPtr, RpptDescPtr srcDescPtr, RppPtr_t dstPtr,
                      RpptDescPtr dstDescPtr, RpptChannelOffsets* rgbOffsets,
                      RpptROIPtr roiTensorPtrSrc, RpptRoiType roiType, rppHandle_t rppHandle,
                      RppBackend executionBackend) {
    rpp::Handle& handle = rpp::deref(rppHandle);
    const rpp::DescView views[] = {rpp::view(srcDescPtr), rpp::view(dstDescPtr)};
    RPP_RETURN_IF_ERROR(rpp::validate<rpp::GlitchSpec>(views, handle.GetBatchSize()));
    return rpp::dispatch_dtypes<rpp::GlitchSpec>(views, [&](auto s, auto d) {
        auto* src = rpp::tensor_ptr(srcPtr, srcDescPtr, s);
        auto* dst = rpp::tensor_ptr(dstPtr, dstDescPtr, d);
        return rpp::dispatch_backend(
            handle, executionBackend,
            [&] {
                return glitch_host_tensor(
                    src, srcDescPtr, dst, dstDescPtr, rgbOffsets, roiTensorPtrSrc, roiType,
                    get_layout_params(srcDescPtr->layout, srcDescPtr->c), handle);
            },
            [&] {
                return RPP_HIP_CALL(hip_exec_glitch_tensor(
                    rpp::hip_ptr(src), srcDescPtr, rpp::hip_ptr(dst), dstDescPtr, rgbOffsets,
                    roiTensorPtrSrc, roiType, handle));
            });
    });
}

/******************** jitter ********************/

RppStatus rppt_jitter(RppPtr_t srcPtr, RpptDescPtr srcDescPtr, RppPtr_t dstPtr,
                      RpptDescPtr dstDescPtr, Rpp32u* kernelSizeTensor, Rpp32u seed,
                      RpptROIPtr roiTensorPtrSrc, RpptRoiType roiType, rppHandle_t rppHandle,
                      RppBackend executionBackend) {
    rpp::Handle& handle = rpp::deref(rppHandle);
    const rpp::DescView views[] = {rpp::view(srcDescPtr), rpp::view(dstDescPtr)};
    RPP_RETURN_IF_ERROR(rpp::validate<rpp::JitterSpec>(views, handle.GetBatchSize()));
    return rpp::dispatch_dtypes<rpp::JitterSpec>(views, [&](auto s, auto d) {
        auto* src = rpp::tensor_ptr(srcPtr, srcDescPtr, s);
        auto* dst = rpp::tensor_ptr(dstPtr, dstDescPtr, d);
        return rpp::dispatch_backend(
            handle, executionBackend,
            [&] {
                RpptXorwowStateBoxMuller xorwowInitialState[SIMD_FLOAT_VECTOR_LENGTH];
                rpp_host_rng_xorwow_f32_initialize_multiseed_stream_boxmuller<
                    SIMD_FLOAT_VECTOR_LENGTH>(xorwowInitialState, seed);
                return jitter_host_tensor(src, srcDescPtr, dst, dstDescPtr, kernelSizeTensor,
                                          xorwowInitialState, roiTensorPtrSrc, roiType,
                                          get_layout_params(srcDescPtr->layout, srcDescPtr->c),
                                          handle);
            },
            [&] {
#ifdef GPU_SUPPORT
                RpptXorwowStateBoxMuller* d_xorwowInitialStatePtr;
                RPP_RETURN_IF_ERROR(hip_seed_xorwow_state(handle, seed, d_xorwowInitialStatePtr));
                return hip_exec_jitter_tensor(rpp::hip_ptr(src), srcDescPtr, rpp::hip_ptr(dst),
                                              dstDescPtr, kernelSizeTensor, d_xorwowInitialStatePtr,
                                              roiTensorPtrSrc, roiType, handle);
#else
                return RPP_ERROR_INCOMPATIBLE_BACKEND;
#endif
            });
    });
}

/******************** pixelate ********************/

// Pixelation is a two-step resize: bilinear down to (100 - pixelationPercentage)% of the ROI,
// then nearest-neighbor back up to the ROI size.
RppStatus rppt_pixelate(RppPtr_t srcPtr, RpptDescPtr srcDescPtr, RppPtr_t dstPtr,
                        RpptDescPtr dstDescPtr, RppPtr_t interDstPtr, Rpp32f pixelationPercentage,
                        RpptROIPtr roiTensorPtrSrc, RpptRoiType roiType, rppHandle_t rppHandle,
                        RppBackend executionBackend) {
    rpp::Handle& handle = rpp::deref(rppHandle);
    const rpp::DescView views[] = {rpp::view(srcDescPtr), rpp::view(dstDescPtr)};
    RPP_RETURN_IF_ERROR(
        rpp::validate<rpp::PixelateSpec>(views, handle.GetBatchSize(), pixelationPercentage));
    return rpp::dispatch_dtypes<rpp::PixelateSpec>(views, [&](auto s, auto d) {
        using T = typename decltype(s)::type;
        auto* src = rpp::tensor_ptr(srcPtr, srcDescPtr, s);
        auto* dst = rpp::tensor_ptr(dstPtr, dstDescPtr, d);
        T* inter = static_cast<T*>(interDstPtr);
        return rpp::dispatch_backend(
            handle, executionBackend,
            [&] {
                RppLayoutParams srcLayoutParams =
                    get_layout_params(srcDescPtr->layout, srcDescPtr->c);
                RpptImagePatchPtr internalDstImgSizes = reinterpret_cast<RpptImagePatch*>(
                    handle.GetInitHandle()->mem.mcpu.scratchBufferHost);
                RpptROI* internalRoiTensorPtrSrc =
                    reinterpret_cast<RpptROI*>(internalDstImgSizes + dstDescPtr->n);
                for (int i = 0; i < dstDescPtr->n; i++) {
                    internalDstImgSizes[i].width = internalRoiTensorPtrSrc[i].xywhROI.roiWidth =
                        (roiTensorPtrSrc[i].xywhROI.roiWidth * (100 - pixelationPercentage)) / 100;
                    internalDstImgSizes[i].height = internalRoiTensorPtrSrc[i].xywhROI.roiHeight =
                        (roiTensorPtrSrc[i].xywhROI.roiHeight * (100 - pixelationPercentage)) / 100;
                    internalRoiTensorPtrSrc[i].xywhROI.xy.x =
                        (roiTensorPtrSrc[i].xywhROI.xy.x * (100 - pixelationPercentage)) / 100;
                    internalRoiTensorPtrSrc[i].xywhROI.xy.y =
                        (roiTensorPtrSrc[i].xywhROI.xy.y * (100 - pixelationPercentage)) / 100;
                }
                RPP_RETURN_IF_ERROR(resize_bilinear_host_tensor(
                    src, srcDescPtr, inter, srcDescPtr, internalDstImgSizes, roiTensorPtrSrc,
                    roiType, srcLayoutParams, handle));
                for (int i = 0; i < dstDescPtr->n; i++) {
                    internalDstImgSizes[i].width = roiTensorPtrSrc[i].xywhROI.roiWidth;
                    internalDstImgSizes[i].height = roiTensorPtrSrc[i].xywhROI.roiHeight;
                }
                return resize_nn_host_tensor(inter, srcDescPtr, dst, dstDescPtr,
                                             internalDstImgSizes, internalRoiTensorPtrSrc, roiType,
                                             srcLayoutParams, handle);
            },
            [&] {
#ifdef GPU_SUPPORT
                RpptDesc interDesc = *srcDescPtr;
                RpptDescPtr interDescPtr = &interDesc;
                RpptImagePatchPtr internalDstImgSizes = reinterpret_cast<RpptImagePatch*>(
                    handle.GetInitHandle()->mem.mgpu.scratchBufferPinned.floatmem);
                RpptROI* internalRoiTensorPtrSrc =
                    reinterpret_cast<RpptROI*>(internalDstImgSizes + dstDescPtr->n);
                for (int i = 0; i < srcDescPtr->n; i++) {
                    internalRoiTensorPtrSrc[i].xywhROI.roiWidth =
                        roiTensorPtrSrc[i].xywhROI.roiWidth;
                    internalRoiTensorPtrSrc[i].xywhROI.roiHeight =
                        roiTensorPtrSrc[i].xywhROI.roiHeight;
                    internalDstImgSizes[i].width =
                        (roiTensorPtrSrc[i].xywhROI.roiWidth * (100 - pixelationPercentage)) / 100;
                    internalDstImgSizes[i].height =
                        (roiTensorPtrSrc[i].xywhROI.roiHeight * (100 - pixelationPercentage)) / 100;
                }
                interDescPtr->h = (interDescPtr->h * (100 - pixelationPercentage)) / 100;
                interDescPtr->w =
                    (((interDescPtr->w * ((100 - pixelationPercentage) / 100)) / 8) * 8) + 8;
                interDescPtr->strides.nStride = interDescPtr->w * interDescPtr->h * interDescPtr->c;
                interDescPtr->strides.cStride = (srcDescPtr->layout == RpptLayout::NCHW)
                                                    ? (interDescPtr->w * interDescPtr->h)
                                                    : 1;
                interDescPtr->strides.hStride = (srcDescPtr->layout == RpptLayout::NCHW)
                                                    ? interDescPtr->w
                                                    : (interDescPtr->c * interDescPtr->w);

                RPP_RETURN_IF_ERROR(hip_exec_resize_tensor(
                    rpp::hip_ptr(src), srcDescPtr, rpp::hip_ptr(inter), interDescPtr,
                    internalDstImgSizes, RpptInterpolationType::BILINEAR, roiTensorPtrSrc, roiType,
                    handle));
                RPP_HIP_RETURN_IF_ERROR(hipStreamSynchronize(handle.GetStream()));
                for (int i = 0; i < srcDescPtr->n; i++) {
                    internalDstImgSizes[i].width = internalRoiTensorPtrSrc[i].xywhROI.roiWidth;
                    internalDstImgSizes[i].height = internalRoiTensorPtrSrc[i].xywhROI.roiHeight;
                    internalRoiTensorPtrSrc[i].xywhROI.roiWidth =
                        (internalRoiTensorPtrSrc[i].xywhROI.roiWidth *
                         (100 - pixelationPercentage)) /
                        100;
                    internalRoiTensorPtrSrc[i].xywhROI.roiHeight =
                        (internalRoiTensorPtrSrc[i].xywhROI.roiHeight *
                         (100 - pixelationPercentage)) /
                        100;
                    internalRoiTensorPtrSrc[i].xywhROI.xy.x =
                        (internalRoiTensorPtrSrc[i].xywhROI.xy.x * (100 - pixelationPercentage)) /
                        100;
                    internalRoiTensorPtrSrc[i].xywhROI.xy.y =
                        (internalRoiTensorPtrSrc[i].xywhROI.xy.y * (100 - pixelationPercentage)) /
                        100;
                }
                RPP_RETURN_IF_ERROR(hip_exec_resize_tensor(
                    rpp::hip_ptr(inter), interDescPtr, rpp::hip_ptr(dst), dstDescPtr,
                    internalDstImgSizes, RpptInterpolationType::NEAREST_NEIGHBOR,
                    internalRoiTensorPtrSrc, roiType, handle));
                RPP_HIP_RETURN_IF_ERROR(hipStreamSynchronize(handle.GetStream()));
                return RPP_SUCCESS;
#else
                return RPP_ERROR_INCOMPATIBLE_BACKEND;
#endif
            });
    });
}

/******************** fog ********************/

RppStatus rppt_fog(RppPtr_t srcPtr, RpptDescPtr srcDescPtr, RppPtr_t dstPtr, RpptDescPtr dstDescPtr,
                   Rpp32f* intensityFactor, Rpp32f* grayFactor, RpptROIPtr roiTensorPtrSrc,
                   RpptRoiType roiType, rppHandle_t rppHandle, RppBackend executionBackend) {
    rpp::Handle& handle = rpp::deref(rppHandle);
    const rpp::DescView views[] = {rpp::view(srcDescPtr), rpp::view(dstDescPtr)};
    RPP_RETURN_IF_ERROR(rpp::validate<rpp::FogSpec>(views, handle.GetBatchSize()));
    return rpp::dispatch_dtypes<rpp::FogSpec>(views, [&](auto s, auto d) {
        auto* src = rpp::tensor_ptr(srcPtr, srcDescPtr, s);
        auto* dst = rpp::tensor_ptr(dstPtr, dstDescPtr, d);

        // Descriptors for the original fog masks and for the masks resized to the batch's
        // max size; the alpha and intensity masks are resized together as a batch of 2.
        RpptDesc fogMaskSrcDesc;
        RpptDescPtr fogMaskSrcDescPtr = &fogMaskSrcDesc;
        set_fog_mask_descriptor(fogMaskSrcDescPtr, 2, FOG_MAX_HEIGHT, FOG_MAX_WIDTH, 1);
        RpptDesc fogMaskDstDesc;
        RpptDescPtr fogMaskDstDescPtr = &fogMaskDstDesc;
        set_fog_mask_descriptor(fogMaskDstDescPtr, 2, srcDescPtr->h, srcDescPtr->w, 1);
        RpptInterpolationType interpolationType = RpptInterpolationType::NEAREST_NEIGHBOR;

        return rpp::dispatch_backend(
            handle, executionBackend,
            [&] {
                RpptImagePatchPtr internalDstImgSizes = reinterpret_cast<RpptImagePatch*>(
                    handle.GetInitHandle()->mem.mcpu.scratchBufferHost);
                RpptROI* internalRoiTensorPtrSrc =
                    reinterpret_cast<RpptROI*>(internalDstImgSizes + 2);
                for (Rpp32s i = 0; i < 2; i++) {
                    internalDstImgSizes[i] = {srcDescPtr->w, srcDescPtr->h};
                    internalRoiTensorPtrSrc[i].xywhROI = {{0, 0}, 1920, 1080};
                }
                Rpp32f* resizedFogAlphaMaskPtr =
                    reinterpret_cast<Rpp32f*>(internalRoiTensorPtrSrc + 2);
                Rpp32f* resizedFogIntensityMaskPtr =
                    resizedFogAlphaMaskPtr + (srcDescPtr->h * srcDescPtr->w);
                const size_t batchSize = handle.GetBatchSize();
                handle.SetBatchSize(2);
                const RppStatus resizeStatus =
                    rppt_resize(&fogMask_1920_1080[0], fogMaskSrcDescPtr, resizedFogAlphaMaskPtr,
                                fogMaskDstDescPtr, internalDstImgSizes, interpolationType,
                                internalRoiTensorPtrSrc, roiType, rppHandle, RPP_HOST_BACKEND);
                handle.SetBatchSize(batchSize);
                RPP_RETURN_IF_ERROR(resizeStatus);

                return fog_host_tensor(
                    src, srcDescPtr, dst, dstDescPtr, resizedFogAlphaMaskPtr,
                    resizedFogIntensityMaskPtr, intensityFactor, grayFactor, roiTensorPtrSrc,
                    roiType, get_layout_params(srcDescPtr->layout, srcDescPtr->c), handle);
            },
            [&] {
#ifdef GPU_SUPPORT
                RpptImagePatchPtr internalDstImgSizes = reinterpret_cast<RpptImagePatch*>(
                    handle.GetInitHandle()->mem.mgpu.scratchBufferPinned.floatmem);
                RpptROI* internalRoiTensorPtrSrc =
                    reinterpret_cast<RpptROI*>(internalDstImgSizes + 2);
                for (Rpp32s i = 0; i < 2; i++) {
                    internalDstImgSizes[i] = {srcDescPtr->w, srcDescPtr->h};
                    internalRoiTensorPtrSrc[i].xywhROI = {{0, 0}, 1920, 1080};
                }

                Rpp32u maskSize = FOG_MAX_HEIGHT * FOG_MAX_WIDTH;
                Rpp32u maskSizeInBytes = maskSize * sizeof(Rpp32f);
                Rpp32f* d_fogAlphaMaskPtr = reinterpret_cast<Rpp32f*>(
                    handle.GetInitHandle()->mem.mgpu.scratchBufferHip.floatmem);
                Rpp32f* d_resizedFogAlphaMaskPtr = d_fogAlphaMaskPtr + (2 * maskSize);
                Rpp32f* d_resizedFogIntensityMaskPtr =
                    d_resizedFogAlphaMaskPtr + (srcDescPtr->h * srcDescPtr->w);
                RPP_HIP_RETURN_IF_ERROR(hipMemcpyAsync(d_fogAlphaMaskPtr, &fogMask_1920_1080[0],
                                                       maskSizeInBytes * 2, hipMemcpyHostToDevice,
                                                       handle.GetStream()));
                const size_t batchSize = handle.GetBatchSize();
                handle.SetBatchSize(2);
                const RppStatus resizeStatus =
                    rppt_resize(d_fogAlphaMaskPtr, fogMaskSrcDescPtr, d_resizedFogAlphaMaskPtr,
                                fogMaskDstDescPtr, internalDstImgSizes, interpolationType,
                                internalRoiTensorPtrSrc, roiType, rppHandle, RPP_HIP_BACKEND);
                handle.SetBatchSize(batchSize);
                RPP_RETURN_IF_ERROR(resizeStatus);
                RPP_HIP_RETURN_IF_ERROR(hipStreamSynchronize(handle.GetStream()));

                Rpp32u* maskLocOffsetX = reinterpret_cast<Rpp32u*>(internalRoiTensorPtrSrc + 2);
                Rpp32u* maskLocOffsetY = maskLocOffsetX + srcDescPtr->n;
                return hip_exec_fog_tensor(
                    rpp::hip_ptr(src), srcDescPtr, rpp::hip_ptr(dst), dstDescPtr,
                    d_resizedFogAlphaMaskPtr, d_resizedFogIntensityMaskPtr, intensityFactor,
                    grayFactor, maskLocOffsetX, maskLocOffsetY, roiTensorPtrSrc, roiType, handle);
#else
                return RPP_ERROR_INCOMPATIBLE_BACKEND;
#endif
            });
    });
}

/******************** rain ********************/

RppStatus rppt_rain(RppPtr_t srcPtr, RpptDescPtr srcDescPtr, RppPtr_t dstPtr,
                    RpptDescPtr dstDescPtr, Rpp32f rainPercentage, Rpp32u rainWidth,
                    Rpp32u rainHeight, Rpp32f slantAngle, Rpp32f* alpha, RpptROIPtr roiTensorPtrSrc,
                    RpptRoiType roiType, rppHandle_t rppHandle, RppBackend executionBackend) {
    rpp::Handle& handle = rpp::deref(rppHandle);
    const rpp::DescView views[] = {rpp::view(srcDescPtr), rpp::view(dstDescPtr)};
    RPP_RETURN_IF_ERROR(rpp::validate<rpp::RainSpec>(views, handle.GetBatchSize()));
    return rpp::dispatch_dtypes<rpp::RainSpec>(views, [&](auto s, auto d) {
        auto* src = rpp::tensor_ptr(srcPtr, srcDescPtr, s);
        auto* dst = rpp::tensor_ptr(dstPtr, dstDescPtr, d);
        return rpp::dispatch_backend(
            handle, executionBackend,
            [&] {
                return rain_host_tensor(src, srcDescPtr, dst, dstDescPtr, rainPercentage, rainWidth,
                                        rainHeight, slantAngle, alpha, roiTensorPtrSrc, roiType,
                                        get_layout_params(srcDescPtr->layout, srcDescPtr->c),
                                        handle);
            },
            [&] {
                return RPP_HIP_CALL(hip_exec_rain_tensor(
                    rpp::hip_ptr(src), srcDescPtr, rpp::hip_ptr(dst), dstDescPtr, rainPercentage,
                    rainWidth, rainHeight, slantAngle, alpha, roiTensorPtrSrc, roiType, handle));
            });
    });
}

/******************** posterize ********************/

RppStatus rppt_posterize(RppPtr_t srcPtr, RpptDescPtr srcDescPtr, RppPtr_t dstPtr,
                         RpptDescPtr dstDescPtr, Rpp8u* posterizeLevelBits,
                         RpptROIPtr roiTensorPtrSrc, RpptRoiType roiType, rppHandle_t rppHandle,
                         RppBackend executionBackend) {
    rpp::Handle& handle = rpp::deref(rppHandle);
    const rpp::DescView views[] = {rpp::view(srcDescPtr), rpp::view(dstDescPtr)};
    RPP_RETURN_IF_ERROR(
        rpp::validate<rpp::PosterizeSpec>(views, handle.GetBatchSize(), posterizeLevelBits));
    return rpp::dispatch_dtypes<rpp::PosterizeSpec>(views, [&](auto s, auto d) {
        auto* src = rpp::tensor_ptr(srcPtr, srcDescPtr, s);
        auto* dst = rpp::tensor_ptr(dstPtr, dstDescPtr, d);
        return rpp::dispatch_backend(
            handle, executionBackend,
            [&] {
                return posterize_host_tensor(src, srcDescPtr, dst, dstDescPtr, posterizeLevelBits,
                                             roiTensorPtrSrc, roiType, handle);
            },
            [&] {
                return RPP_HIP_CALL(hip_exec_posterize_tensor(
                    rpp::hip_ptr(src), srcDescPtr, rpp::hip_ptr(dst), dstDescPtr,
                    posterizeLevelBits, roiTensorPtrSrc, roiType, handle));
            });
    });
}

/******************** solarize ********************/

RppStatus rppt_solarize(RppPtr_t srcPtr, RpptDescPtr srcDescPtr, RppPtr_t dstPtr,
                        RpptDescPtr dstDescPtr, Rpp32f* thresholdTensor, RpptROIPtr roiTensorPtrSrc,
                        RpptRoiType roiType, rppHandle_t rppHandle, RppBackend executionBackend) {
    rpp::Handle& handle = rpp::deref(rppHandle);
    const rpp::DescView views[] = {rpp::view(srcDescPtr), rpp::view(dstDescPtr)};
    RPP_RETURN_IF_ERROR(
        rpp::validate<rpp::SolarizeSpec>(views, handle.GetBatchSize(), thresholdTensor));
    return rpp::dispatch_dtypes<rpp::SolarizeSpec>(views, [&](auto s, auto d) {
        auto* src = rpp::tensor_ptr(srcPtr, srcDescPtr, s);
        auto* dst = rpp::tensor_ptr(dstPtr, dstDescPtr, d);
        return rpp::dispatch_backend(
            handle, executionBackend,
            [&] {
                return solarize_host_tensor(src, srcDescPtr, dst, dstDescPtr, thresholdTensor,
                                            roiTensorPtrSrc, roiType, handle);
            },
            [&] {
                return RPP_HIP_CALL(hip_exec_solarize_tensor(
                    rpp::hip_ptr(src), srcDescPtr, rpp::hip_ptr(dst), dstDescPtr, thresholdTensor,
                    roiTensorPtrSrc, roiType, handle));
            });
    });
}

/******************** snow ********************/

RppStatus rppt_snow(RppPtr_t srcPtr, RpptDescPtr srcDescPtr, RppPtr_t dstPtr,
                    RpptDescPtr dstDescPtr, Rpp32f* brightnessCoefficient, Rpp32f* snowThreshold,
                    Rpp32s* darkMode, RpptROIPtr roiTensorPtrSrc, RpptRoiType roiType,
                    rppHandle_t rppHandle, RppBackend executionBackend) {
    rpp::Handle& handle = rpp::deref(rppHandle);
    const rpp::DescView views[] = {rpp::view(srcDescPtr), rpp::view(dstDescPtr)};
    RPP_RETURN_IF_ERROR(rpp::validate<rpp::SnowSpec>(
        views, handle.GetBatchSize(), brightnessCoefficient, snowThreshold, darkMode));
    return rpp::dispatch_dtypes<rpp::SnowSpec>(views, [&](auto s, auto d) {
        auto* src = rpp::tensor_ptr(srcPtr, srcDescPtr, s);
        auto* dst = rpp::tensor_ptr(dstPtr, dstDescPtr, d);
        return rpp::dispatch_backend(
            handle, executionBackend,
            [&] {
                return snow_host_tensor(src, srcDescPtr, dst, dstDescPtr, brightnessCoefficient,
                                        snowThreshold, darkMode, roiTensorPtrSrc, roiType,
                                        get_layout_params(srcDescPtr->layout, srcDescPtr->c),
                                        handle);
            },
            [&] {
                return RPP_HIP_CALL(
                    hip_exec_snow_tensor(rpp::hip_ptr(src), srcDescPtr, rpp::hip_ptr(dst),
                                         dstDescPtr, brightnessCoefficient, snowThreshold, darkMode,
                                         roiTensorPtrSrc, roiType, handle));
            });
    });
}

/******************** channel_dropout ********************/

RppStatus rppt_channel_dropout(RppPtr_t srcPtr, RpptDescPtr srcDescPtr, RppPtr_t dstPtr,
                               RpptDescPtr dstDescPtr, Rpp8u* dropoutTensor,
                               RpptROIPtr roiTensorPtrSrc, RpptRoiType roiType,
                               rppHandle_t rppHandle, RppBackend executionBackend) {
    rpp::Handle& handle = rpp::deref(rppHandle);
    const rpp::DescView views[] = {rpp::view(srcDescPtr), rpp::view(dstDescPtr)};
    RPP_RETURN_IF_ERROR(rpp::validate<rpp::ChannelDropoutSpec>(views, handle.GetBatchSize()));
    return rpp::dispatch_dtypes<rpp::ChannelDropoutSpec>(views, [&](auto s, auto d) {
        auto* src = rpp::tensor_ptr(srcPtr, srcDescPtr, s);
        auto* dst = rpp::tensor_ptr(dstPtr, dstDescPtr, d);
        return rpp::dispatch_backend(
            handle, executionBackend,
            [&] {
                return channel_dropout_host_tensor(
                    src, srcDescPtr, dst, dstDescPtr, dropoutTensor, roiTensorPtrSrc, roiType,
                    get_layout_params(srcDescPtr->layout, srcDescPtr->c), handle);
            },
            [&] {
                return RPP_HIP_CALL(hip_exec_channel_dropout_tensor(
                    rpp::hip_ptr(src), srcDescPtr, rpp::hip_ptr(dst), dstDescPtr, dropoutTensor,
                    roiTensorPtrSrc, roiType, handle));
            });
    });
}

/******************** cutout_dropout ********************/

RppStatus rppt_cutout_dropout(RppPtr_t srcPtr, RpptDescPtr srcDescPtr, RppPtr_t dstPtr,
                              RpptDescPtr dstDescPtr, RpptRoiLtrb* anchorBoxInfoTensor,
                              RppPtr_t colorsTensor, Rpp32u* numBoxesTensor,
                              RpptROIPtr roiTensorPtrSrc, RpptRoiType roiType,
                              rppHandle_t rppHandle, RppBackend executionBackend) {
    rpp::Handle& handle = rpp::deref(rppHandle);
    const rpp::DescView views[] = {rpp::view(srcDescPtr), rpp::view(dstDescPtr)};
    RPP_RETURN_IF_ERROR(rpp::validate<rpp::CutoutDropoutSpec>(views, handle.GetBatchSize()));
    return rpp::dispatch_dtypes<rpp::CutoutDropoutSpec>(views, [&](auto s, auto d) {
        using T = typename decltype(s)::type;
        auto* src = rpp::tensor_ptr(srcPtr, srcDescPtr, s);
        auto* dst = rpp::tensor_ptr(dstPtr, dstDescPtr, d);
        T* colors = static_cast<T*>(colorsTensor);
        return rpp::dispatch_backend(
            handle, executionBackend,
            [&] {
                return erase_host_tensor(src, srcDescPtr, dst, dstDescPtr, anchorBoxInfoTensor,
                                         colors, numBoxesTensor, roiTensorPtrSrc, roiType,
                                         get_layout_params(srcDescPtr->layout, srcDescPtr->c),
                                         handle);
            },
            [&] {
                return RPP_HIP_CALL(
                    hip_exec_erase_tensor(rpp::hip_ptr(src), srcDescPtr, rpp::hip_ptr(dst),
                                          dstDescPtr, anchorBoxInfoTensor, rpp::hip_ptr(colors),
                                          numBoxesTensor, roiTensorPtrSrc, roiType, handle));
            });
    });
}

/******************** grid_dropout ********************/

RppStatus rppt_grid_dropout(RppPtr_t srcPtr, RpptDescPtr srcDescPtr, RppPtr_t dstPtr,
                            RpptDescPtr dstDescPtr, RpptRoiLtrb* anchorBoxInfoTensor,
                            Rpp32u boxesInEachImage, Rpp32u maxHoleW, Rpp32u maxHoleH,
                            RpptROIPtr roiTensorPtrSrc, RpptRoiType roiType, rppHandle_t rppHandle,
                            RppBackend executionBackend) {
    rpp::Handle& handle = rpp::deref(rppHandle);
    const rpp::DescView views[] = {rpp::view(srcDescPtr), rpp::view(dstDescPtr)};
    RPP_RETURN_IF_ERROR(rpp::validate<rpp::GridDropoutSpec>(views, handle.GetBatchSize()));
    return rpp::dispatch_dtypes<rpp::GridDropoutSpec>(views, [&](auto s, auto d) {
        auto* src = rpp::tensor_ptr(srcPtr, srcDescPtr, s);
        auto* dst = rpp::tensor_ptr(dstPtr, dstDescPtr, d);
        return rpp::dispatch_backend(
            handle, executionBackend,
            [&] {
                return grid_dropout_host_tensor(
                    src, srcDescPtr, dst, dstDescPtr, anchorBoxInfoTensor, boxesInEachImage,
                    maxHoleW, maxHoleH, roiTensorPtrSrc, roiType,
                    get_layout_params(srcDescPtr->layout, srcDescPtr->c), handle);
            },
            [&] {
                return RPP_HIP_CALL(hip_exec_grid_dropout_tensor(
                    rpp::hip_ptr(src), srcDescPtr, rpp::hip_ptr(dst), dstDescPtr,
                    anchorBoxInfoTensor, boxesInEachImage, maxHoleW, maxHoleH, roiTensorPtrSrc,
                    roiType, handle));
            });
    });
}

/******************** random_erase ********************/

RppStatus rppt_random_erase(RppPtr_t srcPtr, RpptDescPtr srcDescPtr, RppPtr_t dstPtr,
                            RpptDescPtr dstDescPtr, RpptRoiLtrb* anchorBoxInfoTensor,
                            RppPtr_t noiseBuffer, RpptROIPtr roiTensorPtrSrc, RpptRoiType roiType,
                            rppHandle_t rppHandle, RppBackend executionBackend) {
    rpp::Handle& handle = rpp::deref(rppHandle);
    const rpp::DescView views[] = {rpp::view(srcDescPtr), rpp::view(dstDescPtr)};
    RPP_RETURN_IF_ERROR(rpp::validate<rpp::RandomEraseSpec>(views, handle.GetBatchSize()));
    return rpp::dispatch_dtypes<rpp::RandomEraseSpec>(views, [&](auto s, auto d) {
        using T = typename decltype(s)::type;
        auto* src = rpp::tensor_ptr(srcPtr, srcDescPtr, s);
        auto* dst = rpp::tensor_ptr(dstPtr, dstDescPtr, d);
        T* noise = static_cast<T*>(noiseBuffer);
        return rpp::dispatch_backend(
            handle, executionBackend,
            [&] {
                return random_erase_host_tensor(
                    src, srcDescPtr, dst, dstDescPtr, anchorBoxInfoTensor, noise, roiTensorPtrSrc,
                    roiType, get_layout_params(srcDescPtr->layout, srcDescPtr->c), handle);
            },
            [&] {
                return RPP_HIP_CALL(hip_exec_random_erase_tensor(
                    rpp::hip_ptr(src), srcDescPtr, rpp::hip_ptr(dst), dstDescPtr,
                    anchorBoxInfoTensor, rpp::hip_ptr(noise), roiTensorPtrSrc, roiType, handle));
            });
    });
}

/******************** coarse_dropout ********************/

RppStatus rppt_coarse_dropout(RppPtr_t srcPtr, RpptDescPtr srcDescPtr, RppPtr_t dstPtr,
                              RpptDescPtr dstDescPtr, RpptRoiLtrb* anchorBoxInfoTensor,
                              Rpp32u* numBoxesTensor, Rpp32u maxBoxesPerImage,
                              RpptROIPtr roiTensorPtrSrc, RpptRoiType roiType,
                              rppHandle_t rppHandle, RppBackend executionBackend) {
    rpp::Handle& handle = rpp::deref(rppHandle);
    const rpp::DescView views[] = {rpp::view(srcDescPtr), rpp::view(dstDescPtr)};
    RPP_RETURN_IF_ERROR(
        rpp::validate<rpp::CoarseDropoutSpec>(views, handle.GetBatchSize(), maxBoxesPerImage));
    return rpp::dispatch_dtypes<rpp::CoarseDropoutSpec>(views, [&](auto s, auto d) {
        auto* src = rpp::tensor_ptr(srcPtr, srcDescPtr, s);
        auto* dst = rpp::tensor_ptr(dstPtr, dstDescPtr, d);
        return rpp::dispatch_backend(
            handle, executionBackend,
            [&] {
                return coarse_dropout_host_tensor(
                    src, srcDescPtr, dst, dstDescPtr, anchorBoxInfoTensor, numBoxesTensor,
                    maxBoxesPerImage, roiTensorPtrSrc, roiType,
                    get_layout_params(srcDescPtr->layout, srcDescPtr->c), handle);
            },
            [&] {
                return RPP_HIP_CALL(hip_exec_coarse_dropout_tensor(
                    rpp::hip_ptr(src), srcDescPtr, rpp::hip_ptr(dst), dstDescPtr,
                    anchorBoxInfoTensor, numBoxesTensor, maxBoxesPerImage, roiTensorPtrSrc, roiType,
                    handle));
            });
    });
}
