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

#include "rppt_tensor_geometric_augmentations.h"

#include "host_tensor_executors.hpp"
#include "rpp_dispatch.hpp"
#include "rppdefs.h"
#include "rppt_validate.hpp"
#include "spec/concat_spec.hpp"
#include "spec/crop_and_patch_spec.hpp"
#include "spec/crop_mirror_normalize_spec.hpp"
#include "spec/crop_spec.hpp"
#include "spec/fisheye_spec.hpp"
#include "spec/flip_spec.hpp"
#include "spec/flip_voxel_spec.hpp"
#include "spec/jpeg_compression_distortion_spec.hpp"
#include "spec/lens_correction_spec.hpp"
#include "spec/phase_spec.hpp"
#include "spec/remap_spec.hpp"
#include "spec/resize_crop_mirror_spec.hpp"
#include "spec/resize_mirror_normalize_spec.hpp"
#include "spec/resize_spec.hpp"
#include "spec/rotate_spec.hpp"
#include "spec/slice_spec.hpp"
#include "spec/transpose_spec.hpp"
#include "spec/warp_affine_spec.hpp"
#include "spec/warp_perspective_spec.hpp"

#ifdef GPU_SUPPORT
#include "hip_tensor_executors.hpp"
#endif  // GPU_SUPPORT

#if __APPLE__
#define sincosf __sincosf
#endif

/******************** crop ********************/

RppStatus rppt_crop(RppPtr_t srcPtr, RpptDescPtr srcDescPtr, RppPtr_t dstPtr,
                    RpptDescPtr dstDescPtr, RpptROIPtr roiTensorPtrSrc, RpptRoiType roiType,
                    rppHandle_t rppHandle, RppBackend executionBackend) {
    rpp::Handle& handle = rpp::deref(rppHandle);
    const rpp::DescView views[] = {rpp::view(srcDescPtr), rpp::view(dstDescPtr)};
    RPP_RETURN_IF_ERROR(rpp::validate<rpp::CropSpec>(views, handle.GetBatchSize()));
    return rpp::dispatch_dtypes<rpp::CropSpec>(views, [&](auto s, auto d) {
        auto* src = rpp::tensor_ptr(srcPtr, srcDescPtr, s);
        auto* dst = rpp::tensor_ptr(dstPtr, dstDescPtr, d);
        return rpp::dispatch_backend(
            handle, executionBackend,
            [&] {
                return crop_host_tensor(src, srcDescPtr, dst, dstDescPtr, roiTensorPtrSrc, roiType,
                                        get_layout_params(srcDescPtr->layout, srcDescPtr->c),
                                        handle);
            },
            [&] {
                return RPP_HIP_CALL(hip_exec_crop_tensor(rpp::hip_ptr(src), srcDescPtr,
                                                         rpp::hip_ptr(dst), dstDescPtr,
                                                         roiTensorPtrSrc, roiType, handle));
            });
    });
}

/******************** crop_and_patch ********************/

RppStatus rppt_crop_and_patch(RppPtr_t srcPtr1, RppPtr_t srcPtr2, RpptDescPtr srcDescPtr,
                              RppPtr_t dstPtr, RpptDescPtr dstDescPtr, RpptROIPtr roiTensorPtrDst,
                              RpptROIPtr cropRoi, RpptROIPtr patchRoi, RpptRoiType roiType,
                              rppHandle_t rppHandle, RppBackend executionBackend) {
    rpp::Handle& handle = rpp::deref(rppHandle);
    const rpp::DescView views[] = {rpp::view(srcDescPtr), rpp::view(dstDescPtr)};
    RPP_RETURN_IF_ERROR(rpp::validate<rpp::CropAndPatchSpec>(views, handle.GetBatchSize()));
    return rpp::dispatch_dtypes<rpp::CropAndPatchSpec>(views, [&](auto s, auto d) {
        auto* src1 = rpp::tensor_ptr(srcPtr1, srcDescPtr, s);
        auto* src2 = rpp::tensor_ptr(srcPtr2, srcDescPtr, s);
        auto* dst = rpp::tensor_ptr(dstPtr, dstDescPtr, d);
        return rpp::dispatch_backend(
            handle, executionBackend,
            [&] {
                return crop_and_patch_host_tensor(
                    src1, src2, srcDescPtr, dst, dstDescPtr, roiTensorPtrDst, cropRoi, patchRoi,
                    roiType, get_layout_params(srcDescPtr->layout, srcDescPtr->c), handle);
            },
            [&] {
                return RPP_HIP_CALL(hip_exec_crop_and_patch_tensor(
                    rpp::hip_ptr(src1), rpp::hip_ptr(src2), srcDescPtr, rpp::hip_ptr(dst),
                    dstDescPtr, roiTensorPtrDst, cropRoi, patchRoi, roiType, handle));
            });
    });
}

/******************** crop_mirror_normalize ********************/

RppStatus rppt_crop_mirror_normalize(RppPtr_t srcPtr, RpptDescPtr srcDescPtr, RppPtr_t dstPtr,
                                     RpptDescPtr dstDescPtr, Rpp32f* offsetTensor,
                                     Rpp32f* multiplierTensor, Rpp32u* mirrorTensor,
                                     RpptROIPtr roiTensorPtrSrc, RpptRoiType roiType,
                                     rppHandle_t rppHandle, RppBackend executionBackend) {
    rpp::Handle& handle = rpp::deref(rppHandle);
    const rpp::DescView views[] = {rpp::view(srcDescPtr), rpp::view(dstDescPtr)};
    RPP_RETURN_IF_ERROR(rpp::validate<rpp::CropMirrorNormalizeSpec>(views, handle.GetBatchSize()));
    return rpp::dispatch_dtypes<rpp::CropMirrorNormalizeSpec>(views, [&](auto s, auto d) {
        auto* src = rpp::tensor_ptr(srcPtr, srcDescPtr, s);
        auto* dst = rpp::tensor_ptr(dstPtr, dstDescPtr, d);
        return rpp::dispatch_backend(
            handle, executionBackend,
            [&] {
                return crop_mirror_normalize_host_tensor(
                    src, srcDescPtr, dst, dstDescPtr, offsetTensor, multiplierTensor, mirrorTensor,
                    roiTensorPtrSrc, roiType, get_layout_params(srcDescPtr->layout, srcDescPtr->c),
                    handle);
            },
            [&] {
                return RPP_HIP_CALL(hip_exec_crop_mirror_normalize_tensor(
                    rpp::hip_ptr(src), srcDescPtr, rpp::hip_ptr(dst), dstDescPtr, offsetTensor,
                    multiplierTensor, mirrorTensor, roiTensorPtrSrc, roiType, handle));
            });
    });
}

/******************** warp_affine ********************/

RppStatus rppt_warp_affine(RppPtr_t srcPtr, RpptDescPtr srcDescPtr, RppPtr_t dstPtr,
                           RpptDescPtr dstDescPtr, Rpp32f* affineTensor,
                           RpptInterpolationType interpolationType, RpptROIPtr roiTensorPtrSrc,
                           RpptRoiType roiType, rppHandle_t rppHandle,
                           RppBackend executionBackend) {
    rpp::Handle& handle = rpp::deref(rppHandle);
    const rpp::DescView views[] = {rpp::view(srcDescPtr), rpp::view(dstDescPtr)};
    RPP_RETURN_IF_ERROR(
        rpp::validate<rpp::WarpAffineSpec>(views, handle.GetBatchSize(), interpolationType));
    return rpp::dispatch_dtypes<rpp::WarpAffineSpec>(views, [&](auto s, auto d) {
        auto* src = rpp::tensor_ptr(srcPtr, srcDescPtr, s);
        auto* dst = rpp::tensor_ptr(dstPtr, dstDescPtr, d);
        return rpp::dispatch_backend(
            handle, executionBackend,
            [&] {
                RppLayoutParams layoutParams = get_layout_params(srcDescPtr->layout, srcDescPtr->c);
                if (interpolationType == RpptInterpolationType::NEAREST_NEIGHBOR)
                    return warp_affine_nn_host_tensor(src, srcDescPtr, dst, dstDescPtr,
                                                      affineTensor, roiTensorPtrSrc, roiType,
                                                      layoutParams, handle);
                return warp_affine_bilinear_host_tensor(src, srcDescPtr, dst, dstDescPtr,
                                                        affineTensor, roiTensorPtrSrc, roiType,
                                                        layoutParams, handle);
            },
            [&] {
                return RPP_HIP_CALL(hip_exec_warp_affine_tensor(
                    rpp::hip_ptr(src), srcDescPtr, rpp::hip_ptr(dst), dstDescPtr, affineTensor,
                    interpolationType, roiTensorPtrSrc, roiType, handle));
            });
    });
}

/******************** flip ********************/

RppStatus rppt_flip(RppPtr_t srcPtr, RpptDescPtr srcDescPtr, RppPtr_t dstPtr,
                    RpptDescPtr dstDescPtr, Rpp32u* horizontalTensor, Rpp32u* verticalTensor,
                    RpptROIPtr roiTensorPtrSrc, RpptRoiType roiType, rppHandle_t rppHandle,
                    RppBackend executionBackend) {
    rpp::Handle& handle = rpp::deref(rppHandle);
    const rpp::DescView views[] = {rpp::view(srcDescPtr), rpp::view(dstDescPtr)};
    RPP_RETURN_IF_ERROR(rpp::validate<rpp::FlipSpec>(views, handle.GetBatchSize()));
    return rpp::dispatch_dtypes<rpp::FlipSpec>(views, [&](auto s, auto d) {
        auto* src = rpp::tensor_ptr(srcPtr, srcDescPtr, s);
        auto* dst = rpp::tensor_ptr(dstPtr, dstDescPtr, d);
        return rpp::dispatch_backend(
            handle, executionBackend,
            [&] {
                return flip_host_tensor(src, srcDescPtr, dst, dstDescPtr, horizontalTensor,
                                        verticalTensor, roiTensorPtrSrc, roiType,
                                        get_layout_params(srcDescPtr->layout, srcDescPtr->c),
                                        handle);
            },
            [&] {
                return RPP_HIP_CALL(hip_exec_flip_tensor(
                    rpp::hip_ptr(src), srcDescPtr, rpp::hip_ptr(dst), dstDescPtr, horizontalTensor,
                    verticalTensor, roiTensorPtrSrc, roiType, handle));
            });
    });
}

/******************** resize ********************/

RppStatus rppt_resize(RppPtr_t srcPtr, RpptDescPtr srcDescPtr, RppPtr_t dstPtr,
                      RpptDescPtr dstDescPtr, RpptImagePatchPtr dstImgSizes,
                      RpptInterpolationType interpolationType, RpptROIPtr roiTensorPtrSrc,
                      RpptRoiType roiType, rppHandle_t rppHandle, RppBackend executionBackend) {
    rpp::Handle& handle = rpp::deref(rppHandle);
    const rpp::DescView views[] = {rpp::view(srcDescPtr), rpp::view(dstDescPtr)};
    RPP_RETURN_IF_ERROR(rpp::validate<rpp::ResizeSpec>(views, handle.GetBatchSize()));
    return rpp::dispatch_dtypes<rpp::ResizeSpec>(views, [&](auto s, auto d) {
        auto* src = rpp::tensor_ptr(srcPtr, srcDescPtr, s);
        auto* dst = rpp::tensor_ptr(dstPtr, dstDescPtr, d);
        return rpp::dispatch_backend(
            handle, executionBackend,
            [&] {
                RppLayoutParams srcLayoutParams =
                    get_layout_params(srcDescPtr->layout, srcDescPtr->c);
                if (interpolationType == RpptInterpolationType::NEAREST_NEIGHBOR)
                    return resize_nn_host_tensor(src, srcDescPtr, dst, dstDescPtr, dstImgSizes,
                                                 roiTensorPtrSrc, roiType, srcLayoutParams, handle);
                if (interpolationType == RpptInterpolationType::BILINEAR)
                    return resize_bilinear_host_tensor(src, srcDescPtr, dst, dstDescPtr,
                                                       dstImgSizes, roiTensorPtrSrc, roiType,
                                                       srcLayoutParams, handle);

                RpptDesc tempDesc = *srcDescPtr;
                tempDesc.h = dstDescPtr->h;
                tempDesc.strides.nStride = srcDescPtr->w * dstDescPtr->h * srcDescPtr->c;
                // The channel stride changes with the change in the height for PLN images
                if (srcDescPtr->layout == RpptLayout::NCHW)
                    tempDesc.strides.cStride = srcDescPtr->w * dstDescPtr->h;
                return resize_separable_host_tensor(
                    src, srcDescPtr, dst, dstDescPtr,
                    handle.GetInitHandle()->mem.mcpu.scratchBufferHost, &tempDesc, dstImgSizes,
                    roiTensorPtrSrc, roiType, srcLayoutParams, interpolationType, handle);
            },
            [&] {
                return RPP_HIP_CALL(hip_exec_resize_tensor(
                    rpp::hip_ptr(src), srcDescPtr, rpp::hip_ptr(dst), dstDescPtr, dstImgSizes,
                    interpolationType, roiTensorPtrSrc, roiType, handle));
            });
    });
}

/******************** resize_mirror_normalize ********************/

RppStatus rppt_resize_mirror_normalize(RppPtr_t srcPtr, RpptDescPtr srcDescPtr, RppPtr_t dstPtr,
                                       RpptDescPtr dstDescPtr, RpptImagePatchPtr dstImgSizes,
                                       RpptInterpolationType interpolationType, Rpp32f* meanTensor,
                                       Rpp32f* stdDevTensor, Rpp32u* mirrorTensor,
                                       RpptROIPtr roiTensorPtrSrc, RpptRoiType roiType,
                                       rppHandle_t rppHandle, RppBackend executionBackend) {
    rpp::Handle& handle = rpp::deref(rppHandle);
    const rpp::DescView views[] = {rpp::view(srcDescPtr), rpp::view(dstDescPtr)};
    RPP_RETURN_IF_ERROR(rpp::validate<rpp::ResizeMirrorNormalizeSpec>(views, handle.GetBatchSize(),
                                                                      interpolationType));
    return rpp::dispatch_dtypes<rpp::ResizeMirrorNormalizeSpec>(views, [&](auto s, auto d) {
        auto* src = rpp::tensor_ptr(srcPtr, srcDescPtr, s);
        auto* dst = rpp::tensor_ptr(dstPtr, dstDescPtr, d);
        return rpp::dispatch_backend(
            handle, executionBackend,
            [&] {
                return resize_mirror_normalize_host_tensor(
                    src, srcDescPtr, dst, dstDescPtr, dstImgSizes, meanTensor, stdDevTensor,
                    mirrorTensor, roiTensorPtrSrc, roiType,
                    get_layout_params(srcDescPtr->layout, srcDescPtr->c), handle);
            },
            [&] {
                return RPP_HIP_CALL(hip_exec_resize_mirror_normalize_tensor(
                    rpp::hip_ptr(src), srcDescPtr, rpp::hip_ptr(dst), dstDescPtr, dstImgSizes,
                    interpolationType, meanTensor, stdDevTensor, mirrorTensor, roiTensorPtrSrc,
                    roiType, handle));
            });
    });
}

/******************** resize_crop_mirror ********************/

RppStatus rppt_resize_crop_mirror(RppPtr_t srcPtr, RpptDescPtr srcDescPtr, RppPtr_t dstPtr,
                                  RpptDescPtr dstDescPtr, RpptImagePatchPtr dstImgSizes,
                                  RpptInterpolationType interpolationType, Rpp32u* mirrorTensor,
                                  RpptROIPtr roiTensorPtrSrc, RpptRoiType roiType,
                                  rppHandle_t rppHandle, RppBackend executionBackend) {
    rpp::Handle& handle = rpp::deref(rppHandle);
    const rpp::DescView views[] = {rpp::view(srcDescPtr), rpp::view(dstDescPtr)};
    RPP_RETURN_IF_ERROR(
        rpp::validate<rpp::ResizeCropMirrorSpec>(views, handle.GetBatchSize(), interpolationType));
    return rpp::dispatch_dtypes<rpp::ResizeCropMirrorSpec>(views, [&](auto s, auto d) {
        auto* src = rpp::tensor_ptr(srcPtr, srcDescPtr, s);
        auto* dst = rpp::tensor_ptr(dstPtr, dstDescPtr, d);
        return rpp::dispatch_backend(
            handle, executionBackend,
            [&] {
                return resize_crop_mirror_host_tensor(
                    src, srcDescPtr, dst, dstDescPtr, dstImgSizes, mirrorTensor, roiTensorPtrSrc,
                    roiType, get_layout_params(srcDescPtr->layout, srcDescPtr->c), handle);
            },
            [&] {
                return RPP_HIP_CALL(hip_exec_resize_crop_mirror_tensor(
                    rpp::hip_ptr(src), srcDescPtr, rpp::hip_ptr(dst), dstDescPtr, dstImgSizes,
                    mirrorTensor, interpolationType, roiTensorPtrSrc, roiType, handle));
            });
    });
}

/******************** rotate ********************/

// Fills one 2x3 affine matrix per image from its rotation angle in degrees.
static Rpp32f* rotate_affine_tensor(Rpp32f* affineTensor, const Rpp32f* angle, Rpp32u n) {
    for (Rpp32u idx = 0; idx < n; idx++) {
        Rpp32f angleInRad = angle[idx] * PI_OVER_180;
        Rpp32f alpha, beta;
        sincosf(angleInRad, &beta, &alpha);
        ((Rpp32f6*)affineTensor)[idx] = {alpha, -beta, 0, beta, alpha, 0};
    }
    return affineTensor;
}

RppStatus rppt_rotate(RppPtr_t srcPtr, RpptDescPtr srcDescPtr, RppPtr_t dstPtr,
                      RpptDescPtr dstDescPtr, Rpp32f* angle,
                      RpptInterpolationType interpolationType, RpptROIPtr roiTensorPtrSrc,
                      RpptRoiType roiType, rppHandle_t rppHandle, RppBackend executionBackend) {
    rpp::Handle& handle = rpp::deref(rppHandle);
    const rpp::DescView views[] = {rpp::view(srcDescPtr), rpp::view(dstDescPtr)};
    RPP_RETURN_IF_ERROR(
        rpp::validate<rpp::RotateSpec>(views, handle.GetBatchSize(), interpolationType));
    return rpp::dispatch_dtypes<rpp::RotateSpec>(views, [&](auto s, auto d) {
        auto* src = rpp::tensor_ptr(srcPtr, srcDescPtr, s);
        auto* dst = rpp::tensor_ptr(dstPtr, dstDescPtr, d);
        return rpp::dispatch_backend(
            handle, executionBackend,
            [&] {
                RppLayoutParams layoutParams = get_layout_params(srcDescPtr->layout, srcDescPtr->c);
                Rpp32f* affineTensor = rotate_affine_tensor(
                    handle.GetInitHandle()->mem.mcpu.scratchBufferHost, angle, srcDescPtr->n);
                if (interpolationType == RpptInterpolationType::NEAREST_NEIGHBOR)
                    return warp_affine_nn_host_tensor(src, srcDescPtr, dst, dstDescPtr,
                                                      affineTensor, roiTensorPtrSrc, roiType,
                                                      layoutParams, handle);
                return warp_affine_bilinear_host_tensor(src, srcDescPtr, dst, dstDescPtr,
                                                        affineTensor, roiTensorPtrSrc, roiType,
                                                        layoutParams, handle);
            },
            [&] {
                return RPP_HIP_CALL(hip_exec_warp_affine_tensor(
                    rpp::hip_ptr(src), srcDescPtr, rpp::hip_ptr(dst), dstDescPtr,
                    rotate_affine_tensor(
                        handle.GetInitHandle()->mem.mgpu.scratchBufferPinned.floatmem, angle,
                        srcDescPtr->n),
                    interpolationType, roiTensorPtrSrc, roiType, handle));
            });
    });
}

/******************** phase ********************/

RppStatus rppt_phase(RppPtr_t srcPtr1, RppPtr_t srcPtr2, RpptDescPtr srcDescPtr, RppPtr_t dstPtr,
                     RpptDescPtr dstDescPtr, RpptROIPtr roiTensorPtrSrc, RpptRoiType roiType,
                     rppHandle_t rppHandle, RppBackend executionBackend) {
    rpp::Handle& handle = rpp::deref(rppHandle);
    const rpp::DescView views[] = {rpp::view(srcDescPtr), rpp::view(dstDescPtr)};
    RPP_RETURN_IF_ERROR(rpp::validate<rpp::PhaseSpec>(views, handle.GetBatchSize()));
    return rpp::dispatch_dtypes<rpp::PhaseSpec>(views, [&](auto s, auto d) {
        auto* src1 = rpp::tensor_ptr(srcPtr1, srcDescPtr, s);
        auto* src2 = rpp::tensor_ptr(srcPtr2, srcDescPtr, s);
        auto* dst = rpp::tensor_ptr(dstPtr, dstDescPtr, d);
        return rpp::dispatch_backend(
            handle, executionBackend,
            [&] {
                return phase_host_tensor(src1, src2, srcDescPtr, dst, dstDescPtr, roiTensorPtrSrc,
                                         roiType, handle);
            },
            [&] {
                return RPP_HIP_CALL(hip_exec_phase_tensor(rpp::hip_ptr(src1), rpp::hip_ptr(src2),
                                                          srcDescPtr, rpp::hip_ptr(dst), dstDescPtr,
                                                          roiTensorPtrSrc, roiType, handle));
            });
    });
}

/******************** slice ********************/

RppStatus rppt_slice(RppPtr_t srcPtr, RpptGenericDescPtr srcGenericDescPtr, RppPtr_t dstPtr,
                     RpptGenericDescPtr dstGenericDescPtr, Rpp32s* anchorTensor,
                     Rpp32s* shapeTensor, RppPtr_t fillValue, bool enablePadding, Rpp32u* roiTensor,
                     rppHandle_t rppHandle, RppBackend executionBackend) {
    rpp::Handle& handle = rpp::deref(rppHandle);
    const rpp::DescView views[] = {rpp::view(srcGenericDescPtr), rpp::view(dstGenericDescPtr)};
    RPP_RETURN_IF_ERROR(rpp::validate<rpp::SliceSpec>(views, handle.GetBatchSize()));
    return rpp::dispatch_dtypes<rpp::SliceSpec>(views, [&](auto s, auto d) {
        using T = typename decltype(s)::type;
        auto* src = rpp::tensor_ptr(srcPtr, srcGenericDescPtr, s);
        auto* dst = rpp::tensor_ptr(dstPtr, dstGenericDescPtr, d);
        auto* fill = static_cast<T*>(fillValue);
        return rpp::dispatch_backend(
            handle, executionBackend,
            [&] {
                RppLayoutParams layoutParams;
                if (srcGenericDescPtr->layout == RpptLayout::NCDHW)
                    layoutParams =
                        get_layout_params(srcGenericDescPtr->layout, srcGenericDescPtr->dims[1]);
                else if (srcGenericDescPtr->layout == RpptLayout::NDHWC)
                    layoutParams =
                        get_layout_params(srcGenericDescPtr->layout, srcGenericDescPtr->dims[4]);
                else if (srcGenericDescPtr->layout == RpptLayout::NCHW)
                    layoutParams =
                        get_layout_params(srcGenericDescPtr->layout, srcGenericDescPtr->dims[1]);
                else if (srcGenericDescPtr->layout == RpptLayout::NHWC)
                    layoutParams =
                        get_layout_params(srcGenericDescPtr->layout, srcGenericDescPtr->dims[3]);
                return slice_host_tensor(src, srcGenericDescPtr, dst, dstGenericDescPtr,
                                         anchorTensor, shapeTensor, fill, enablePadding, roiTensor,
                                         layoutParams, handle);
            },
            [&] {
                return RPP_HIP_CALL(
                    hip_exec_slice_tensor(rpp::hip_ptr(src), srcGenericDescPtr, rpp::hip_ptr(dst),
                                          dstGenericDescPtr, anchorTensor, shapeTensor,
                                          rpp::hip_ptr(fill), enablePadding, roiTensor, handle));
            });
    });
}

/******************** flip_voxel ********************/

RppStatus rppt_flip_voxel(RppPtr_t srcPtr, RpptGenericDescPtr srcGenericDescPtr, RppPtr_t dstPtr,
                          RpptGenericDescPtr dstGenericDescPtr, Rpp32u* horizontalTensor,
                          Rpp32u* verticalTensor, Rpp32u* depthTensor,
                          RpptROI3DPtr roiGenericPtrSrc, RpptRoi3DType roiType,
                          rppHandle_t rppHandle, RppBackend executionBackend) {
    rpp::Handle& handle = rpp::deref(rppHandle);
    const rpp::DescView views[] = {rpp::view(srcGenericDescPtr), rpp::view(dstGenericDescPtr)};
    RPP_RETURN_IF_ERROR(rpp::validate<rpp::FlipVoxelSpec>(views, handle.GetBatchSize()));
    return rpp::dispatch_dtypes<rpp::FlipVoxelSpec>(views, [&](auto s, auto d) {
        auto* src = rpp::tensor_ptr(srcPtr, srcGenericDescPtr, s);
        auto* dst = rpp::tensor_ptr(dstPtr, dstGenericDescPtr, d);
        return rpp::dispatch_backend(
            handle, executionBackend,
            [&] {
                const Rpp32u channels = srcGenericDescPtr->layout == RpptLayout::NCDHW
                                            ? srcGenericDescPtr->dims[1]
                                            : srcGenericDescPtr->dims[4];
                return flip_voxel_host_tensor(
                    src, srcGenericDescPtr, dst, dstGenericDescPtr, horizontalTensor,
                    verticalTensor, depthTensor, roiGenericPtrSrc, roiType,
                    get_layout_params(srcGenericDescPtr->layout, channels), handle);
            },
            [&] {
                return RPP_HIP_CALL(hip_exec_flip_voxel_tensor(
                    rpp::hip_ptr(src), srcGenericDescPtr, rpp::hip_ptr(dst), dstGenericDescPtr,
                    roiGenericPtrSrc, horizontalTensor, verticalTensor, depthTensor, roiType,
                    handle));
            });
    });
}

/******************** remap ********************/

RppStatus rppt_remap(RppPtr_t srcPtr, RpptDescPtr srcDescPtr, RppPtr_t dstPtr,
                     RpptDescPtr dstDescPtr, Rpp32f* rowRemapTable, Rpp32f* colRemapTable,
                     RpptDescPtr tableDescPtr, RpptInterpolationType interpolationType,
                     RpptROIPtr roiTensorPtrSrc, RpptRoiType roiType, rppHandle_t rppHandle,
                     RppBackend executionBackend) {
    rpp::Handle& handle = rpp::deref(rppHandle);
    const rpp::DescView views[] = {rpp::view(srcDescPtr), rpp::view(dstDescPtr)};
    RPP_RETURN_IF_ERROR(
        rpp::validate<rpp::RemapSpec>(views, handle.GetBatchSize(), interpolationType));
    return rpp::dispatch_dtypes<rpp::RemapSpec>(views, [&](auto s, auto d) {
        auto* src = rpp::tensor_ptr(srcPtr, srcDescPtr, s);
        auto* dst = rpp::tensor_ptr(dstPtr, dstDescPtr, d);
        return rpp::dispatch_backend(
            handle, executionBackend,
            [&] {
                RppLayoutParams layoutParams = get_layout_params(srcDescPtr->layout, srcDescPtr->c);
                if (interpolationType == RpptInterpolationType::NEAREST_NEIGHBOR)
                    return remap_nn_host_tensor(src, srcDescPtr, dst, dstDescPtr, rowRemapTable,
                                                colRemapTable, tableDescPtr, roiTensorPtrSrc,
                                                roiType, layoutParams, handle);
                return remap_bilinear_host_tensor(src, srcDescPtr, dst, dstDescPtr, rowRemapTable,
                                                  colRemapTable, tableDescPtr, roiTensorPtrSrc,
                                                  roiType, layoutParams, handle);
            },
            [&] {
                return RPP_HIP_CALL(
                    hip_exec_remap_tensor(rpp::hip_ptr(src), srcDescPtr, rpp::hip_ptr(dst),
                                          dstDescPtr, rowRemapTable, colRemapTable, tableDescPtr,
                                          interpolationType, roiTensorPtrSrc, roiType, handle));
            });
    });
}

/******************** lens_correction ********************/

RppStatus rppt_lens_correction(RppPtr_t srcPtr, RpptDescPtr srcDescPtr, RppPtr_t dstPtr,
                               RpptDescPtr dstDescPtr, Rpp32f* rowRemapTable, Rpp32f* colRemapTable,
                               RpptDescPtr tableDescPtr, Rpp32f* cameraMatrixTensor,
                               Rpp32f* distortionCoeffsTensor, RpptROIPtr roiTensorPtrSrc,
                               RpptRoiType roiType, rppHandle_t rppHandle,
                               RppBackend executionBackend) {
    rpp::Handle& handle = rpp::deref(rppHandle);
    const rpp::DescView views[] = {rpp::view(srcDescPtr), rpp::view(dstDescPtr)};
    RPP_RETURN_IF_ERROR(rpp::validate<rpp::LensCorrectionSpec>(views, handle.GetBatchSize()));
    return rpp::dispatch_dtypes<rpp::LensCorrectionSpec>(views, [&](auto s, auto d) {
        auto* src = rpp::tensor_ptr(srcPtr, srcDescPtr, s);
        auto* dst = rpp::tensor_ptr(dstPtr, dstDescPtr, d);
        return rpp::dispatch_backend(
            handle, executionBackend,
            [&] {
                compute_lens_correction_remap_tables_host_tensor(
                    srcDescPtr, rowRemapTable, colRemapTable, tableDescPtr, cameraMatrixTensor,
                    distortionCoeffsTensor, roiTensorPtrSrc, handle);
                return remap_bilinear_host_tensor(
                    src, srcDescPtr, dst, dstDescPtr, rowRemapTable, colRemapTable, tableDescPtr,
                    roiTensorPtrSrc, roiType, get_layout_params(srcDescPtr->layout, srcDescPtr->c),
                    handle);
            },
            [&] {
                RppStatus status = RPP_HIP_CALL(hip_exec_lens_correction_tensor(
                    dstDescPtr, rowRemapTable, colRemapTable, tableDescPtr, cameraMatrixTensor,
                    distortionCoeffsTensor, roiTensorPtrSrc, roiType, handle));
                if (status != RPP_SUCCESS) return status;
                return RPP_HIP_CALL(hip_exec_remap_tensor(
                    rpp::hip_ptr(src), srcDescPtr, rpp::hip_ptr(dst), dstDescPtr, rowRemapTable,
                    colRemapTable, tableDescPtr, RpptInterpolationType::BILINEAR, roiTensorPtrSrc,
                    roiType, handle));
            });
    });
}

/******************** transpose ********************/

RppStatus rppt_transpose(RppPtr_t srcPtr, RpptGenericDescPtr srcGenericDescPtr, RppPtr_t dstPtr,
                         RpptGenericDescPtr dstGenericDescPtr, Rpp32u* permTensor,
                         Rpp32u* roiTensor, rppHandle_t rppHandle, RppBackend executionBackend) {
    rpp::Handle& handle = rpp::deref(rppHandle);
    const rpp::DescView views[] = {rpp::view(srcGenericDescPtr), rpp::view(dstGenericDescPtr)};
    RPP_RETURN_IF_ERROR(rpp::validate<rpp::TransposeSpec>(views, handle.GetBatchSize()));
    return rpp::dispatch_dtypes<rpp::TransposeSpec>(views, [&](auto s, auto d) {
        using T = typename decltype(s)::type;
        auto* src = rpp::tensor_ptr(srcPtr, srcGenericDescPtr, s);
        auto* dst = rpp::tensor_ptr(dstPtr, dstGenericDescPtr, d);
        return rpp::dispatch_backend(
            handle, executionBackend,
            [&] {
                if constexpr (std::is_same_v<T, Rpp32f>)
                    return transpose_host_tensor(src, srcGenericDescPtr, dst, dstGenericDescPtr,
                                                 permTensor, roiTensor, handle);
                else
                    return transpose_generic_host_tensor(src, srcGenericDescPtr, dst,
                                                         dstGenericDescPtr, permTensor, roiTensor,
                                                         handle);
            },
            [&] {
                return RPP_HIP_CALL(hip_exec_transpose_tensor(rpp::hip_ptr(src), srcGenericDescPtr,
                                                              rpp::hip_ptr(dst), dstGenericDescPtr,
                                                              permTensor, roiTensor, handle));
            });
    });
}

/******************** warp_perspective ********************/

RppStatus rppt_warp_perspective(RppPtr_t srcPtr, RpptDescPtr srcDescPtr, RppPtr_t dstPtr,
                                RpptDescPtr dstDescPtr, Rpp32f* perspectiveTensor,
                                RpptInterpolationType interpolationType, RpptROIPtr roiTensorPtrSrc,
                                RpptRoiType roiType, rppHandle_t rppHandle,
                                RppBackend executionBackend) {
    rpp::Handle& handle = rpp::deref(rppHandle);
    const rpp::DescView views[] = {rpp::view(srcDescPtr), rpp::view(dstDescPtr)};
    RPP_RETURN_IF_ERROR(
        rpp::validate<rpp::WarpPerspectiveSpec>(views, handle.GetBatchSize(), interpolationType));
    return rpp::dispatch_dtypes<rpp::WarpPerspectiveSpec>(views, [&](auto s, auto d) {
        auto* src = rpp::tensor_ptr(srcPtr, srcDescPtr, s);
        auto* dst = rpp::tensor_ptr(dstPtr, dstDescPtr, d);
        return rpp::dispatch_backend(
            handle, executionBackend,
            [&] {
                RppLayoutParams layoutParams = get_layout_params(srcDescPtr->layout, srcDescPtr->c);
                if (interpolationType == RpptInterpolationType::NEAREST_NEIGHBOR)
                    return warp_perspective_nn_host_tensor(src, srcDescPtr, dst, dstDescPtr,
                                                           perspectiveTensor, roiTensorPtrSrc,
                                                           roiType, layoutParams, handle);
                return warp_perspective_bilinear_host_tensor(src, srcDescPtr, dst, dstDescPtr,
                                                             perspectiveTensor, roiTensorPtrSrc,
                                                             roiType, layoutParams, handle);
            },
            [&] {
                return RPP_HIP_CALL(hip_exec_warp_perspective_tensor(
                    rpp::hip_ptr(src), srcDescPtr, rpp::hip_ptr(dst), dstDescPtr, perspectiveTensor,
                    interpolationType, roiTensorPtrSrc, roiType, handle));
            });
    });
}

/******************** jpeg_compression_distortion ********************/

RppStatus rppt_jpeg_compression_distortion(RppPtr_t srcPtr, RpptDescPtr srcDescPtr, RppPtr_t dstPtr,
                                           RpptDescPtr dstDescPtr, Rpp32s* qualityTensor,
                                           RpptROIPtr roiTensorPtrSrc, RpptRoiType roiType,
                                           rppHandle_t rppHandle, RppBackend executionBackend) {
    rpp::Handle& handle = rpp::deref(rppHandle);
    const rpp::DescView views[] = {rpp::view(srcDescPtr), rpp::view(dstDescPtr)};
    RPP_RETURN_IF_ERROR(
        rpp::validate<rpp::JpegCompressionDistortionSpec>(views, handle.GetBatchSize()));
    return rpp::dispatch_dtypes<rpp::JpegCompressionDistortionSpec>(views, [&](auto s, auto d) {
        auto* src = rpp::tensor_ptr(srcPtr, srcDescPtr, s);
        auto* dst = rpp::tensor_ptr(dstPtr, dstDescPtr, d);
        return rpp::dispatch_backend(
            handle, executionBackend,
            [&] {
                return jpeg_compression_distortion_host_tensor(
                    src, srcDescPtr, dst, dstDescPtr, qualityTensor, roiTensorPtrSrc, roiType,
                    get_layout_params(srcDescPtr->layout, srcDescPtr->c), handle);
            },
            [&] {
                return RPP_HIP_CALL(hip_exec_jpeg_compression_distortion(
                    rpp::hip_ptr(src), srcDescPtr, rpp::hip_ptr(dst), dstDescPtr, qualityTensor,
                    roiTensorPtrSrc, roiType, handle));
            });
    });
}

/******************** concat ********************/

RppStatus rppt_concat(RppPtr_t srcPtr1, RppPtr_t srcPtr2, RpptGenericDescPtr srcPtr1GenericDescPtr,
                      RpptGenericDescPtr srcPtr2GenericDescPtr, RppPtr_t dstPtr,
                      RpptGenericDescPtr dstGenericDescPtr, Rpp32u axisMask, Rpp32u* roiTensorSrc1,
                      Rpp32u* roiTensorSrc2, rppHandle_t rppHandle, RppBackend executionBackend) {
    rpp::Handle& handle = rpp::deref(rppHandle);
    const rpp::DescView views[] = {rpp::view(srcPtr1GenericDescPtr),
                                   rpp::view(srcPtr2GenericDescPtr), rpp::view(dstGenericDescPtr)};
    RPP_RETURN_IF_ERROR(rpp::validate<rpp::ConcatSpec>(
        views, handle.GetBatchSize(), axisMask, srcPtr1GenericDescPtr, srcPtr2GenericDescPtr));
    return rpp::dispatch_dtypes<rpp::ConcatSpec>(views, [&](auto s1, auto s2, auto d) {
        using T = typename decltype(s1)::type;
        auto* src1 = rpp::tensor_ptr(srcPtr1, srcPtr1GenericDescPtr, s1);
        auto* src2 = rpp::tensor_ptr(srcPtr2, srcPtr2GenericDescPtr, s2);
        auto* dst = rpp::tensor_ptr(dstPtr, dstGenericDescPtr, d);
        return rpp::dispatch_backend(
            handle, executionBackend,
            [&] {
                Rpp32u tensorDim = srcPtr1GenericDescPtr->numDims - 1;
                RppLayoutParams layoutParams;
                if (tensorDim == 3 && (srcPtr1GenericDescPtr->layout == RpptLayout::NHWC))
                    layoutParams = get_layout_params(srcPtr1GenericDescPtr->layout,
                                                     srcPtr1GenericDescPtr->dims[3]);
                else if (srcPtr1GenericDescPtr->layout == RpptLayout::NCDHW)
                    layoutParams = get_layout_params(srcPtr1GenericDescPtr->layout,
                                                     srcPtr1GenericDescPtr->dims[1]);
                else if (srcPtr1GenericDescPtr->layout == RpptLayout::NDHWC)
                    layoutParams = get_layout_params(srcPtr1GenericDescPtr->layout,
                                                     srcPtr1GenericDescPtr->dims[4]);
                else if (tensorDim == 2 && (srcPtr1GenericDescPtr->layout == RpptLayout::NHWC))
                    layoutParams = get_layout_params(srcPtr1GenericDescPtr->layout,
                                                     srcPtr1GenericDescPtr->dims[2]);
                if constexpr (std::is_same_v<T, Rpp8u> || std::is_same_v<T, Rpp32f>)
                    return concat_host_tensor(src1, src2, srcPtr1GenericDescPtr,
                                              srcPtr2GenericDescPtr, dst, dstGenericDescPtr,
                                              axisMask, roiTensorSrc1, roiTensorSrc2, layoutParams,
                                              handle);
                else
                    return concat_generic_host_tensor(src1, src2, srcPtr1GenericDescPtr,
                                                      srcPtr2GenericDescPtr, dst, dstGenericDescPtr,
                                                      axisMask, roiTensorSrc1, roiTensorSrc2,
                                                      layoutParams, handle);
            },
            [&] {
                return RPP_HIP_CALL(hip_exec_concat_tensor(
                    rpp::hip_ptr(src1), srcPtr1GenericDescPtr, rpp::hip_ptr(src2),
                    srcPtr2GenericDescPtr, rpp::hip_ptr(dst), dstGenericDescPtr, axisMask,
                    roiTensorSrc1, roiTensorSrc2, handle));
            });
    });
}

/******************** fisheye ********************/

RppStatus rppt_fisheye(RppPtr_t srcPtr, RpptDescPtr srcDescPtr, RppPtr_t dstPtr,
                       RpptDescPtr dstDescPtr, RpptROIPtr roiTensorPtrSrc, RpptRoiType roiType,
                       rppHandle_t rppHandle, RppBackend executionBackend) {
    rpp::Handle& handle = rpp::deref(rppHandle);
    const rpp::DescView views[] = {rpp::view(srcDescPtr), rpp::view(dstDescPtr)};
    RPP_RETURN_IF_ERROR(rpp::validate<rpp::FisheyeSpec>(views, handle.GetBatchSize()));
    return rpp::dispatch_dtypes<rpp::FisheyeSpec>(views, [&](auto s, auto d) {
        auto* src = rpp::tensor_ptr(srcPtr, srcDescPtr, s);
        auto* dst = rpp::tensor_ptr(dstPtr, dstDescPtr, d);
        return rpp::dispatch_backend(
            handle, executionBackend,
            [&] {
                return fisheye_host_tensor(
                    src, srcDescPtr, dst, dstDescPtr, roiTensorPtrSrc, roiType,
                    get_layout_params(srcDescPtr->layout, srcDescPtr->c), handle);
            },
            [&] {
                return RPP_HIP_CALL(hip_exec_fisheye_tensor(rpp::hip_ptr(src), srcDescPtr,
                                                            rpp::hip_ptr(dst), dstDescPtr,
                                                            roiTensorPtrSrc, roiType, handle));
            });
    });
}
