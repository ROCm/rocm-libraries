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

static_assert((LOCAL_THREADS_X * 8 == SMEM_LENGTH_X) && (LOCAL_THREADS_Y == SMEM_LENGTH_Y_1C),
              "prewitt_filter tile load assumes a LOCAL_THREADS_X x LOCAL_THREADS_Y block");

// -------------------- Set 0 - prewitt_filter device helpers --------------------

// Gradients of 8 consecutive pixels from the tile; prewittType 0 = X, 1 = Y, 2 = XY
__device__ __forceinline__ void prewitt_row8_hip_compute(float* srcSmem, d_float8* dst_f8,
                                                         int prewittType) {
    float* top = srcSmem;
    float* middle = srcSmem + SMEM_LENGTH_X;
    float* bottom = srcSmem + 2 * SMEM_LENGTH_X;

    float colSum[10];
#pragma unroll
    for (int c = 0; c < 10; c++) colSum[c] = top[c] + middle[c] + bottom[c];

#pragma unroll
    for (int p = 0; p < 8; p++) {
        float gx = colSum[p + 2] - colSum[p];
        float gy = (bottom[p] + bottom[p + 1] + bottom[p + 2]) - (top[p] + top[p + 1] + top[p + 2]);
        dst_f8->f1[p] = (prewittType == 0)   ? gx
                        : (prewittType == 1) ? gy
                                             : sqrtf(gx * gx + gy * gy);
    }
}

// Round U8/I8 and clamp F16/F32 to [0, 1]; I8 gradients are in U8 range, so shift by -128
template <typename T>
__device__ __forceinline__ void prewitt_adjust_range(d_float8* pix_f8) {
#pragma unroll
    for (int p = 0; p < 8; p++) {
        float pixel = pix_f8->f1[p];
        if constexpr (std::is_same<T, Rpp8u>::value)
            pixel = fminf(fmaxf(nearbyintf(pixel), 0.0f), 255.0f);
        else if constexpr (std::is_same<T, Rpp8s>::value)
            pixel = fminf(fmaxf(nearbyintf(pixel) - 128.0f, -128.0f), 127.0f);
        else
            pixel = fminf(fmaxf(pixel, 0.0f), 1.0f);
        pix_f8->f1[p] = pixel;
    }
}

// -------------------- Set 1 - prewitt_filter tiled kernel --------------------

// Each thread loads and filters 8 pixels; channels go through the tile one at a time
template <typename T>
__global__ void prewitt_filter_tiled_tensor(T* srcPtr, uint4 srcStridesNCHW, uint2 srcDimsWH,
                                            T* dstPtr, uint4 dstStridesNCHW, int channels,
                                            int prewittType, uint2 tileSize,
                                            RpptROIPtr roiTensorPtrSrc) {
    constexpr int padLength = 1;
    int hipThreadIdx_x8 = hipThreadIdx_x << 3;
    int blockBeginX = hipBlockIdx_x * tileSize.x * 8;
    int blockBeginY = hipBlockIdx_y * tileSize.y;
    int id_x_o = blockBeginX + hipThreadIdx_x8;
    int id_y_o = blockBeginY + hipThreadIdx_y;
    int id_z = hipBlockIdx_z;  // block-uniform, so the ROI loads once per wave

    // Clip the ROI to the source image, as HOST does in compute_roi_validation_host
    RpptRoiXywh roi = roiTensorPtrSrc[id_z].xywhROI;
    int roiBeginX = max(0, roi.xy.x);
    int roiBeginY = max(0, roi.xy.y);
    int roiWidth = min((int)srcDimsWH.x - roiBeginX, roi.roiWidth);
    int roiHeight = min((int)srcDimsWH.y - roiBeginY, roi.roiHeight);
    if ((blockBeginX >= roiWidth) || (blockBeginY >= roiHeight)) return;

    int id_x_i = id_x_o - padLength;
    int id_y_i = id_y_o - padLength;
    int clampedY = roiBeginY + max(0, min(id_y_i, roiHeight - 1));
    bool isInterior =
        (id_x_i >= 0) && ((id_x_i + 7) < roiWidth) && (id_y_i >= 0) && (id_y_i < roiHeight);
    bool isOutputThread = (id_x_o < roiWidth) && (id_y_o < roiHeight) &&
                          (hipThreadIdx_x < tileSize.x) && (hipThreadIdx_y < tileSize.y);

    __shared__ float src_smem[SMEM_LENGTH_Y_1C][SMEM_LENGTH_X];
    float* srcSmemThread = &src_smem[hipThreadIdx_y][hipThreadIdx_x8];
    T* srcPtrRow = srcPtr + (id_z * srcStridesNCHW.x) + (clampedY * srcStridesNCHW.z);

    for (int c = 0; c < channels; c++) {
        // The previous channel must be fully read before its tile is overwritten
        if (c > 0) __syncthreads();
        T* srcPtrChannel = srcPtrRow + (c * srcStridesNCHW.y);
        if (isInterior && (srcStridesNCHW.w == 1)) {
            rpp_hip_load8_and_unpack_to_float8(srcPtrChannel + roiBeginX + id_x_i,
                                               (d_float8*)srcSmemThread);
        } else {
            // Replicate the ROI edge; packed input also takes this path
            for (int i = 0; i < 8; i++) {
                int clampedX = roiBeginX + max(0, min(id_x_i + i, roiWidth - 1));
                srcSmemThread[i] = (float)srcPtrChannel[clampedX * srcStridesNCHW.w];
            }
        }
        __syncthreads();

        if (isOutputThread) {
            d_float8 dst_f8;
            prewitt_row8_hip_compute(srcSmemThread, &dst_f8, prewittType);
            prewitt_adjust_range<T>(&dst_f8);
            T* dstPtrChannel = dstPtr + (id_z * dstStridesNCHW.x) + (c * dstStridesNCHW.y) +
                               (id_y_o * dstStridesNCHW.z) + (id_x_o * dstStridesNCHW.w);
            if (((id_x_o + 8) <= roiWidth) && (dstStridesNCHW.w == 1)) {
                rpp_hip_pack_float8_and_store8(dstPtrChannel, &dst_f8);
            } else {
                // Store the row tail per pixel so nothing is written past the ROI
                int storeCount = roiWidth - id_x_o;
#pragma unroll
                for (int p = 0; p < 8; p++) {
                    if (p < storeCount)
                        rpp_hip_pixel_check_and_store(dst_f8.f1[p],
                                                      &dstPtrChannel[p * dstStridesNCHW.w]);
                }
            }
        }
    }
}

// -------------------- Set 2 - prewitt_filter executor --------------------

template <typename T>
RppStatus hip_exec_prewitt_filter_tensor(T* srcPtr, RpptDescPtr srcDescPtr, T* dstPtr,
                                         RpptDescPtr dstDescPtr, Rpp32u prewittType,
                                         RpptROIPtr roiTensorPtrSrc, RpptRoiType roiType,
                                         rpp::Handle& handle) {
    if (roiType == RpptRoiType::LTRB)
        RPP_RETURN_IF_ERROR(hip_exec_roi_conversion_ltrb_to_xywh(roiTensorPtrSrc, handle));

    // 15 threads x 8 pixels = 120 output columns and 14 output rows per block
    constexpr uint padLength = 1;
    uint2 tileSize;
    tileSize.x = (SMEM_LENGTH_X - 2 * padLength) / 8;
    tileSize.y = SMEM_LENGTH_Y_1C - 2 * padLength;

    int globalThreads_x = (dstDescPtr->w + 7) >> 3;
    int globalThreads_y = dstDescPtr->h;
    int globalThreads_z = dstDescPtr->n;

    hipLaunchKernelGGL(
        prewitt_filter_tiled_tensor<T>,
        dim3(ceil((float)globalThreads_x / tileSize.x), ceil((float)globalThreads_y / tileSize.y),
             ceil((float)globalThreads_z / LOCAL_THREADS_Z)),
        dim3(LOCAL_THREADS_X, LOCAL_THREADS_Y, LOCAL_THREADS_Z), 0, handle.GetStream(), srcPtr,
        make_uint4(srcDescPtr->strides.nStride, srcDescPtr->strides.cStride,
                   srcDescPtr->strides.hStride, srcDescPtr->strides.wStride),
        make_uint2(srcDescPtr->w, srcDescPtr->h), dstPtr,
        make_uint4(dstDescPtr->strides.nStride, dstDescPtr->strides.cStride,
                   dstDescPtr->strides.hStride, dstDescPtr->strides.wStride),
        (int)dstDescPtr->c, (int)prewittType, tileSize, roiTensorPtrSrc);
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
