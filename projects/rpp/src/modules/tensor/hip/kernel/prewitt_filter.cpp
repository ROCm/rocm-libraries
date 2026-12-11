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

#include "hip_tensor_executors.hpp"

// -------------------- Set 0 - prewitt_filter device helpers --------------------

// Float tile rows are padded by 4 floats so a wave's two rows hit different LDS banks
template <typename SharedType>
constexpr int kPrewittSmemStride = SMEM_LENGTH_X + (std::is_same<SharedType, float>::value ? 4 : 0);

// Gradients of 8 consecutive pixels of one channel; prewittType 0 = X, 1 = Y, 2 = XY
template <typename T>
__device__ void prewitt_filter_row8_hip_compute(T* srcSmem, d_float8* dst_f8, int prewittType) {
    constexpr int stride = kPrewittSmemStride<T>;

    float top[10], middle[10], bottom[10];
#pragma unroll
    for (int c = 0; c < 10; c++) {
        top[c] = (float)srcSmem[c];
        middle[c] = (float)srcSmem[stride + c];
        bottom[c] = (float)srcSmem[2 * stride + c];
    }
#pragma unroll
    for (int p = 0; p < 8; p++) {
        float gx = (top[p + 2] + middle[p + 2] + bottom[p + 2]) - (top[p] + middle[p] + bottom[p]);
        float gy = (bottom[p] + bottom[p + 1] + bottom[p + 2]) - (top[p] + top[p + 1] + top[p + 2]);
        float pixel = (prewittType == 0) ? gx : (prewittType == 1) ? gy : sqrtf(gx * gx + gy * gy);
        if constexpr (std::is_same<T, schar>::value)
            pixel -= 128.0f;  // I8 gradients are in U8 range
        dst_f8->f1[p] = pixel;
    }
}

// U8/I8 round to nearest and F16/F32 clamp to [0, 1], as on HOST
template <typename T>
__device__ __forceinline__ void prewitt_filter_store1(float pixel, T* dstPtr) {
    if constexpr (std::is_same<T, Rpp8u>::value || std::is_same<T, Rpp8s>::value)
        pixel = nearbyintf(pixel);
    rpp_hip_pixel_check_and_store(pixel, dstPtr);
}

// Stores the first `count` (< 8) pixels of each channel, so nothing is written past the ROI
template <int channels, typename T>
__device__ void prewitt_filter_store_tail(T* dstPtr, d_float24* dst_f24, int count, uint wStride,
                                          uint cStride) {
#pragma unroll
    for (int p = 0; p < 7; p++) {
        if (p < count) {
#pragma unroll
            for (int c = 0; c < channels; c++)
                prewitt_filter_store1(dst_f24->f8[c].f1[p], &dstPtr[p * wStride + c * cStride]);
        }
    }
}

template <typename T>
__device__ __forceinline__ void prewitt_filter_store8(T* dstPtr, d_float8* dst_f8) {
    if constexpr (std::is_same<T, Rpp8s>::value) {
        rpp_hip_pack_float8_and_store8<RoundToNearest>(dstPtr, dst_f8);
    } else {
        if constexpr (std::is_same<T, Rpp32f>::value || std::is_same<T, half>::value)
            rpp_hip_pixel_check_0to1(dst_f8);
        rpp_hip_pack_float8_and_store8(dstPtr, dst_f8);
    }
}

template <typename T>
__device__ __forceinline__ void prewitt_filter_store24_pkd3(T* dstPtr, d_float24* dst_f24) {
    if constexpr (std::is_same<T, Rpp8s>::value) {
        rpp_hip_pack_float24_pln3_and_store24_pkd3<RoundToNearest>(dstPtr, dst_f24);
    } else {
        if constexpr (std::is_same<T, Rpp32f>::value || std::is_same<T, half>::value)
            rpp_hip_pixel_check_0to1(dst_f24);
        rpp_hip_pack_float24_pln3_and_store24_pkd3(dstPtr, dst_f24);
    }
}

template <typename T>
__device__ __forceinline__ void prewitt_filter_store24_pln3(T* dstPtr, uint cStride,
                                                            d_float24* dst_f24) {
    if constexpr (std::is_same<T, Rpp8s>::value) {
        rpp_hip_pack_float24_pln3_and_store24_pln3<RoundToNearest>(dstPtr, cStride, dst_f24);
    } else {
        if constexpr (std::is_same<T, Rpp32f>::value || std::is_same<T, half>::value)
            rpp_hip_pixel_check_0to1(dst_f24);
        rpp_hip_pack_float24_pln3_and_store24_pln3(dstPtr, cStride, dst_f24);
    }
}

// -------------------- Set 1 - PKD3->PKD3 for T = U8/F32/F16/I8 --------------------

template <typename T>
__global__ void prewitt_filter_pkd_hip_tensor(T* srcPtr, uint2 srcStridesNH, T* dstPtr,
                                              uint2 dstStridesNH, uint2 tileSize,
                                              RpptROIPtr roiTensorPtrSrc, uint2 srcDimsWH,
                                              int prewittType) {
    constexpr int padLength = 1;
    int hipThreadIdx_x8 = hipThreadIdx_x << 3;
    int id_x_o = (hipBlockIdx_x * tileSize.x * 8) + hipThreadIdx_x8;
    int id_y_o = hipBlockIdx_y * tileSize.y + hipThreadIdx_y;
    int id_z = hipBlockIdx_z;  // block-uniform (LOCAL_THREADS_Z == 1): the ROI loads once

    int id_x_i = id_x_o - padLength;
    int id_y_i = id_y_o - padLength;
    // Clip the ROI to the source image, as HOST does in compute_roi_validation_host
    int roiBeginX = max(0, roiTensorPtrSrc[id_z].xywhROI.xy.x);
    int roiBeginY = max(0, roiTensorPtrSrc[id_z].xywhROI.xy.y);
    int roiWidth = min((int)srcDimsWH.x - roiBeginX, roiTensorPtrSrc[id_z].xywhROI.roiWidth);
    int roiHeight = min((int)srcDimsWH.y - roiBeginY, roiTensorPtrSrc[id_z].xywhROI.roiHeight);
    int clampedY = roiBeginY + max(0, min(id_y_i, (roiHeight - 1)));

    using SharedType = typename FilterDispatch<T>::SharedType;
    __shared__ SharedType src_smem[SMEM_LENGTH_Y_3C][kPrewittSmemStride<SharedType>];
    SharedType* src_smem_channel[3];
    src_smem_channel[0] = &src_smem[hipThreadIdx_y][hipThreadIdx_x8];
    src_smem_channel[1] = &src_smem[hipThreadIdx_y + 16][hipThreadIdx_x8];
    src_smem_channel[2] = &src_smem[hipThreadIdx_y + 32][hipThreadIdx_x8];

    int srcIdx = (id_z * srcStridesNH.x) + ((id_y_i + roiBeginY) * srcStridesNH.y) +
                 ((id_x_i + roiBeginX) * 3);
    if ((id_x_i >= 0) && ((id_x_i + 7) < roiWidth) && (id_y_i >= 0) && (id_y_i < roiHeight))
        FilterDispatch<T>::rpp_hip_load24_pkd3_to_pln3(srcPtr + srcIdx, src_smem_channel);
    else {
        // Nearest-neighbor padding
        for (int i = 0; i < 8; i++) {
            int clampedX = roiBeginX + max(0, min(id_x_i + i, roiWidth - 1));
            int clampedIdx = (id_z * srcStridesNH.x) + (clampedY * srcStridesNH.y) + (clampedX * 3);
            src_smem_channel[0][i] = srcPtr[clampedIdx];
            src_smem_channel[1][i] = srcPtr[clampedIdx + 1];
            src_smem_channel[2][i] = srcPtr[clampedIdx + 2];
        }
    }
    __syncthreads();
    if ((id_x_o < roiWidth) && (id_y_o < roiHeight) && (hipThreadIdx_x < tileSize.x) &&
        (hipThreadIdx_y < tileSize.y)) {
        d_float24 dst_f24;
        prewitt_filter_row8_hip_compute(&src_smem[hipThreadIdx_y][hipThreadIdx_x8], &dst_f24.f8[0],
                                        prewittType);
        prewitt_filter_row8_hip_compute(&src_smem[hipThreadIdx_y + 16][hipThreadIdx_x8],
                                        &dst_f24.f8[1], prewittType);
        prewitt_filter_row8_hip_compute(&src_smem[hipThreadIdx_y + 32][hipThreadIdx_x8],
                                        &dst_f24.f8[2], prewittType);
        int dstIdx = (id_z * dstStridesNH.x) + (id_y_o * dstStridesNH.y) + (id_x_o * 3);
        if (id_x_o + 8 <= roiWidth)
            prewitt_filter_store24_pkd3(dstPtr + dstIdx, &dst_f24);
        else
            prewitt_filter_store_tail<3>(dstPtr + dstIdx, &dst_f24, roiWidth - id_x_o, 3, 1);
    }
}

// -------------------- Set 2 - PLN1->PLN1, PLN3->PLN3 for T = U8/F32/F16/I8 --------------------

template <typename T>
__global__ void prewitt_filter_pln_hip_tensor(T* srcPtr, uint3 srcStridesNCH, T* dstPtr,
                                              uint3 dstStridesNCH, int channelsDst, uint2 tileSize,
                                              RpptROIPtr roiTensorPtrSrc, uint2 srcDimsWH,
                                              int prewittType) {
    constexpr int padLength = 1;
    int hipThreadIdx_x8 = hipThreadIdx_x << 3;
    int id_x_o = (hipBlockIdx_x * tileSize.x * 8) + hipThreadIdx_x8;
    int id_y_o = hipBlockIdx_y * tileSize.y + hipThreadIdx_y;
    int id_z = hipBlockIdx_z;  // block-uniform (LOCAL_THREADS_Z == 1): the ROI loads once

    int id_x_i = id_x_o - padLength;
    int id_y_i = id_y_o - padLength;
    // Clip the ROI to the source image, as HOST does in compute_roi_validation_host
    int roiBeginX = max(0, roiTensorPtrSrc[id_z].xywhROI.xy.x);
    int roiBeginY = max(0, roiTensorPtrSrc[id_z].xywhROI.xy.y);
    int roiWidth = min((int)srcDimsWH.x - roiBeginX, roiTensorPtrSrc[id_z].xywhROI.roiWidth);
    int roiHeight = min((int)srcDimsWH.y - roiBeginY, roiTensorPtrSrc[id_z].xywhROI.roiHeight);
    int clampedY = roiBeginY + max(0, min(id_y_i, (roiHeight - 1)));
    bool isOutputThread = (id_x_o < roiWidth) && (id_y_o < roiHeight) &&
                          (hipThreadIdx_x < tileSize.x) && (hipThreadIdx_y < tileSize.y);

    using SharedType = typename FilterDispatch<T>::SharedType;
    __shared__ SharedType src_smem[SMEM_LENGTH_Y_1C][kPrewittSmemStride<SharedType>];

    int srcIdx =
        (id_z * srcStridesNCH.x) + ((id_y_i + roiBeginY) * srcStridesNCH.z) + (id_x_i + roiBeginX);
    int dstIdx = (id_z * dstStridesNCH.x) + (id_y_o * dstStridesNCH.z) + id_x_o;

    for (int c = 0; c < channelsDst; c++) {
        // The previous channel must be fully read before its tile is overwritten
        if (c > 0) __syncthreads();
        if ((id_x_i >= 0) && ((id_x_i + 7) < roiWidth) && (id_y_i >= 0) && (id_y_i < roiHeight))
            FilterDispatch<T>::rpp_hip_load8(srcPtr + srcIdx + (c * srcStridesNCH.y),
                                             &src_smem[hipThreadIdx_y][hipThreadIdx_x8]);
        else {
            // Nearest-neighbor padding
            for (int i = 0; i < 8; i++) {
                int clampedX = roiBeginX + max(0, min(id_x_i + i, roiWidth - 1));
                int clampedIdx = (id_z * srcStridesNCH.x) + (c * srcStridesNCH.y) +
                                 (clampedY * srcStridesNCH.z) + clampedX;
                src_smem[hipThreadIdx_y][hipThreadIdx_x8 + i] = srcPtr[clampedIdx];
            }
        }
        __syncthreads();
        if (isOutputThread) {
            d_float24 dst_f24;
            prewitt_filter_row8_hip_compute(&src_smem[hipThreadIdx_y][hipThreadIdx_x8],
                                            &dst_f24.f8[0], prewittType);
            int dstIdxChannel = dstIdx + (c * dstStridesNCH.y);
            if (id_x_o + 8 <= roiWidth)
                prewitt_filter_store8(dstPtr + dstIdxChannel, &dst_f24.f8[0]);
            else
                prewitt_filter_store_tail<1>(dstPtr + dstIdxChannel, &dst_f24, roiWidth - id_x_o, 1,
                                             0);
        }
    }
}

// -------------------- Set 3 - PKD3->PLN3 for T = U8/F32/F16/I8 --------------------

template <typename T>
__global__ void prewitt_filter_pkd3_pln3_hip_tensor(T* srcPtr, uint2 srcStridesNH, T* dstPtr,
                                                    uint3 dstStridesNCH, uint2 tileSize,
                                                    RpptROIPtr roiTensorPtrSrc, uint2 srcDimsWH,
                                                    int prewittType) {
    constexpr int padLength = 1;
    int hipThreadIdx_x8 = hipThreadIdx_x << 3;
    int id_x_o = (hipBlockIdx_x * tileSize.x * 8) + hipThreadIdx_x8;
    int id_y_o = hipBlockIdx_y * tileSize.y + hipThreadIdx_y;
    int id_z = hipBlockIdx_z;  // block-uniform (LOCAL_THREADS_Z == 1): the ROI loads once

    int id_x_i = id_x_o - padLength;
    int id_y_i = id_y_o - padLength;
    // Clip the ROI to the source image, as HOST does in compute_roi_validation_host
    int roiBeginX = max(0, roiTensorPtrSrc[id_z].xywhROI.xy.x);
    int roiBeginY = max(0, roiTensorPtrSrc[id_z].xywhROI.xy.y);
    int roiWidth = min((int)srcDimsWH.x - roiBeginX, roiTensorPtrSrc[id_z].xywhROI.roiWidth);
    int roiHeight = min((int)srcDimsWH.y - roiBeginY, roiTensorPtrSrc[id_z].xywhROI.roiHeight);
    int clampedY = roiBeginY + max(0, min(id_y_i, (roiHeight - 1)));

    using SharedType = typename FilterDispatch<T>::SharedType;
    __shared__ SharedType src_smem[SMEM_LENGTH_Y_3C][kPrewittSmemStride<SharedType>];
    SharedType* src_smem_channel[3];
    src_smem_channel[0] = &src_smem[hipThreadIdx_y][hipThreadIdx_x8];
    src_smem_channel[1] = &src_smem[hipThreadIdx_y + 16][hipThreadIdx_x8];
    src_smem_channel[2] = &src_smem[hipThreadIdx_y + 32][hipThreadIdx_x8];

    int srcIdx = (id_z * srcStridesNH.x) + ((id_y_i + roiBeginY) * srcStridesNH.y) +
                 ((id_x_i + roiBeginX) * 3);
    if ((id_x_i >= 0) && ((id_x_i + 7) < roiWidth) && (id_y_i >= 0) && (id_y_i < roiHeight))
        FilterDispatch<T>::rpp_hip_load24_pkd3_to_pln3(srcPtr + srcIdx, src_smem_channel);
    else {
        // Nearest-neighbor padding
        for (int i = 0; i < 8; i++) {
            int clampedX = roiBeginX + max(0, min(id_x_i + i, roiWidth - 1));
            int clampedIdx = (id_z * srcStridesNH.x) + (clampedY * srcStridesNH.y) + (clampedX * 3);
            src_smem_channel[0][i] = srcPtr[clampedIdx];
            src_smem_channel[1][i] = srcPtr[clampedIdx + 1];
            src_smem_channel[2][i] = srcPtr[clampedIdx + 2];
        }
    }
    __syncthreads();
    if ((id_x_o < roiWidth) && (id_y_o < roiHeight) && (hipThreadIdx_x < tileSize.x) &&
        (hipThreadIdx_y < tileSize.y)) {
        d_float24 dst_f24;
        prewitt_filter_row8_hip_compute(&src_smem[hipThreadIdx_y][hipThreadIdx_x8], &dst_f24.f8[0],
                                        prewittType);
        prewitt_filter_row8_hip_compute(&src_smem[hipThreadIdx_y + 16][hipThreadIdx_x8],
                                        &dst_f24.f8[1], prewittType);
        prewitt_filter_row8_hip_compute(&src_smem[hipThreadIdx_y + 32][hipThreadIdx_x8],
                                        &dst_f24.f8[2], prewittType);
        int dstIdx = (id_z * dstStridesNCH.x) + (id_y_o * dstStridesNCH.z) + id_x_o;
        if (id_x_o + 8 <= roiWidth)
            prewitt_filter_store24_pln3(dstPtr + dstIdx, dstStridesNCH.y, &dst_f24);
        else
            prewitt_filter_store_tail<3>(dstPtr + dstIdx, &dst_f24, roiWidth - id_x_o, 1,
                                         dstStridesNCH.y);
    }
}

// -------------------- Set 4 - PLN3->PKD3 for T = U8/F32/F16/I8 --------------------

template <typename T>
__global__ void prewitt_filter_pln3_pkd3_hip_tensor(T* srcPtr, uint3 srcStridesNCH, T* dstPtr,
                                                    uint2 dstStridesNH, uint2 tileSize,
                                                    RpptROIPtr roiTensorPtrSrc, uint2 srcDimsWH,
                                                    int prewittType) {
    constexpr int padLength = 1;
    int hipThreadIdx_x8 = hipThreadIdx_x << 3;
    int id_x_o = (hipBlockIdx_x * tileSize.x * 8) + hipThreadIdx_x8;
    int id_y_o = hipBlockIdx_y * tileSize.y + hipThreadIdx_y;
    int id_z = hipBlockIdx_z;  // block-uniform (LOCAL_THREADS_Z == 1): the ROI loads once

    int id_x_i = id_x_o - padLength;
    int id_y_i = id_y_o - padLength;
    // Clip the ROI to the source image, as HOST does in compute_roi_validation_host
    int roiBeginX = max(0, roiTensorPtrSrc[id_z].xywhROI.xy.x);
    int roiBeginY = max(0, roiTensorPtrSrc[id_z].xywhROI.xy.y);
    int roiWidth = min((int)srcDimsWH.x - roiBeginX, roiTensorPtrSrc[id_z].xywhROI.roiWidth);
    int roiHeight = min((int)srcDimsWH.y - roiBeginY, roiTensorPtrSrc[id_z].xywhROI.roiHeight);
    int clampedY = roiBeginY + max(0, min(id_y_i, (roiHeight - 1)));

    using SharedType = typename FilterDispatch<T>::SharedType;
    __shared__ SharedType src_smem[SMEM_LENGTH_Y_3C][kPrewittSmemStride<SharedType>];

    int srcIdx =
        (id_z * srcStridesNCH.x) + ((id_y_i + roiBeginY) * srcStridesNCH.z) + (id_x_i + roiBeginX);
    if ((id_x_i >= 0) && ((id_x_i + 7) < roiWidth) && (id_y_i >= 0) && (id_y_i < roiHeight)) {
        for (int c = 0; c < 3; c++)
            FilterDispatch<T>::rpp_hip_load8(srcPtr + srcIdx + (c * srcStridesNCH.y),
                                             &src_smem[hipThreadIdx_y + 16 * c][hipThreadIdx_x8]);
    } else {
        // Nearest-neighbor padding
        for (int i = 0; i < 8; i++) {
            int clampedX = roiBeginX + max(0, min(id_x_i + i, roiWidth - 1));
            int clampedIdx = (id_z * srcStridesNCH.x) + (clampedY * srcStridesNCH.z) + clampedX;
            for (int c = 0; c < 3; c++)
                src_smem[hipThreadIdx_y + 16 * c][hipThreadIdx_x8 + i] =
                    srcPtr[clampedIdx + (c * srcStridesNCH.y)];
        }
    }
    __syncthreads();
    if ((id_x_o < roiWidth) && (id_y_o < roiHeight) && (hipThreadIdx_x < tileSize.x) &&
        (hipThreadIdx_y < tileSize.y)) {
        d_float24 dst_f24;
        prewitt_filter_row8_hip_compute(&src_smem[hipThreadIdx_y][hipThreadIdx_x8], &dst_f24.f8[0],
                                        prewittType);
        prewitt_filter_row8_hip_compute(&src_smem[hipThreadIdx_y + 16][hipThreadIdx_x8],
                                        &dst_f24.f8[1], prewittType);
        prewitt_filter_row8_hip_compute(&src_smem[hipThreadIdx_y + 32][hipThreadIdx_x8],
                                        &dst_f24.f8[2], prewittType);
        int dstIdx = (id_z * dstStridesNH.x) + (id_y_o * dstStridesNH.y) + (id_x_o * 3);
        if (id_x_o + 8 <= roiWidth)
            prewitt_filter_store24_pkd3(dstPtr + dstIdx, &dst_f24);
        else
            prewitt_filter_store_tail<3>(dstPtr + dstIdx, &dst_f24, roiWidth - id_x_o, 3, 1);
    }
}

// -------------------- Set 5 - Kernel Executors --------------------

template <typename T>
RppStatus hip_exec_prewitt_filter_tensor(T* srcPtr, RpptDescPtr srcDescPtr, T* dstPtr,
                                         RpptDescPtr dstDescPtr, Rpp32u prewittType,
                                         RpptROIPtr roiTensorPtrSrc, RpptRoiType roiType,
                                         rpp::Handle& handle) {
    if (roiType == RpptRoiType::LTRB)
        RPP_RETURN_IF_ERROR(hip_exec_roi_conversion_ltrb_to_xywh(roiTensorPtrSrc, handle));

    uint padLength = 1;
    uint2 tileSize;
    tileSize.x = (SMEM_LENGTH_X - 2 * padLength) / 8;
    tileSize.y = SMEM_LENGTH_Y_1C - 2 * padLength;

    // Row length in pixels, so a packed row of 3 values per pixel is divided by 3
    int rowLength = (dstDescPtr->layout == RpptLayout::NHWC)
                        ? dstDescPtr->strides.hStride / dstDescPtr->c
                        : dstDescPtr->strides.hStride;
    int globalThreads_x = (rowLength + 7) >> 3;
    int globalThreads_y = dstDescPtr->h;
    int globalThreads_z = dstDescPtr->n;
    dim3 grid(ceil((float)globalThreads_x / tileSize.x), ceil((float)globalThreads_y / tileSize.y),
              ceil((float)globalThreads_z / LOCAL_THREADS_Z));
    dim3 block(LOCAL_THREADS_X, LOCAL_THREADS_Y, LOCAL_THREADS_Z);

    uint2 srcDimsWH = make_uint2(srcDescPtr->w, srcDescPtr->h);
    uint2 srcStridesNH = make_uint2(srcDescPtr->strides.nStride, srcDescPtr->strides.hStride);
    uint2 dstStridesNH = make_uint2(dstDescPtr->strides.nStride, dstDescPtr->strides.hStride);
    uint3 srcStridesNCH = make_uint3(srcDescPtr->strides.nStride, srcDescPtr->strides.cStride,
                                     srcDescPtr->strides.hStride);
    uint3 dstStridesNCH = make_uint3(dstDescPtr->strides.nStride, dstDescPtr->strides.cStride,
                                     dstDescPtr->strides.hStride);

    // A single channel is laid out the same way in NCHW and NHWC, so it always takes PLN1->PLN1
    if ((srcDescPtr->c == 1) ||
        ((srcDescPtr->layout == RpptLayout::NCHW) && (dstDescPtr->layout == RpptLayout::NCHW))) {
        hipLaunchKernelGGL(prewitt_filter_pln_hip_tensor<T>, grid, block, 0, handle.GetStream(),
                           srcPtr, srcStridesNCH, dstPtr, dstStridesNCH, (int)dstDescPtr->c,
                           tileSize, roiTensorPtrSrc, srcDimsWH, (int)prewittType);
    } else if ((srcDescPtr->layout == RpptLayout::NHWC) &&
               (dstDescPtr->layout == RpptLayout::NHWC)) {
        hipLaunchKernelGGL(prewitt_filter_pkd_hip_tensor<T>, grid, block, 0, handle.GetStream(),
                           srcPtr, srcStridesNH, dstPtr, dstStridesNH, tileSize, roiTensorPtrSrc,
                           srcDimsWH, (int)prewittType);
    } else if ((srcDescPtr->layout == RpptLayout::NHWC) &&
               (dstDescPtr->layout == RpptLayout::NCHW)) {
        hipLaunchKernelGGL(prewitt_filter_pkd3_pln3_hip_tensor<T>, grid, block, 0,
                           handle.GetStream(), srcPtr, srcStridesNH, dstPtr, dstStridesNCH,
                           tileSize, roiTensorPtrSrc, srcDimsWH, (int)prewittType);
    } else {
        hipLaunchKernelGGL(prewitt_filter_pln3_pkd3_hip_tensor<T>, grid, block, 0,
                           handle.GetStream(), srcPtr, srcStridesNCH, dstPtr, dstStridesNH,
                           tileSize, roiTensorPtrSrc, srcDimsWH, (int)prewittType);
    }
    HIP_CHECK_LAUNCH_RETURN();

    return RPP_SUCCESS;
}

template RppStatus hip_exec_prewitt_filter_tensor<Rpp8u>(Rpp8u*, RpptDescPtr, Rpp8u*, RpptDescPtr,
                                                         Rpp32u, RpptROIPtr, RpptRoiType,
                                                         rpp::Handle&);

template RppStatus hip_exec_prewitt_filter_tensor<half>(half*, RpptDescPtr, half*, RpptDescPtr,
                                                        Rpp32u, RpptROIPtr, RpptRoiType,
                                                        rpp::Handle&);

template RppStatus hip_exec_prewitt_filter_tensor<Rpp32f>(Rpp32f*, RpptDescPtr, Rpp32f*,
                                                          RpptDescPtr, Rpp32u, RpptROIPtr,
                                                          RpptRoiType, rpp::Handle&);

template RppStatus hip_exec_prewitt_filter_tensor<Rpp8s>(Rpp8s*, RpptDescPtr, Rpp8s*, RpptDescPtr,
                                                         Rpp32u, RpptROIPtr, RpptRoiType,
                                                         rpp::Handle&);
