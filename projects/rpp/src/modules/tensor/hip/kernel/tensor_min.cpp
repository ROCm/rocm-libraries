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

#include "hip_tensor_executors.hpp"
#include "rpp_hip_math.hpp"

// -------------------- Set 0 - Reduction Stage 2 --------------------

template <typename T>
__global__ void tensor_min_grid_3channel_result_hip(float* srcPtr, uint xBufferLength, T* dstPtr) {
    int id_x = hipThreadIdx_x * 8;
    int id_z = hipBlockIdx_z;

    __shared__ float
        partialRMin_smem[256];  // 1024 floats of src reduced to 256 in a 256 x 1 thread block
    __shared__ float
        partialGMin_smem[256];  // 1024 floats of src reduced to 256 in a 256 x 1 thread block
    __shared__ float
        partialBMin_smem[256];  // 1024 floats of src reduced to 256 in a 256 x 1 thread block

    const uint srcBase = (id_z * xBufferLength) * 3;
    float partialRMin = srcPtr[srcBase];  // seeds: the first partial result of each channel
    float partialGMin = srcPtr[srcBase + 1];
    float partialBMin = srcPtr[srcBase + 2];

    // One pass covers 256 threads x 8 partial results; step over the rest.
    for (; id_x < xBufferLength; id_x += 256 * 8) {
        uint srcIdx = srcBase + id_x * 3;

        d_float24 src_f24;
        if ((id_x + 8 <= xBufferLength) || (xBufferLength >= 8)) {
            if (id_x + 8 > xBufferLength)
                srcIdx -= (id_x + 8 - xBufferLength) * 3;  // step back, stays inside this image
            rpp_hip_load24_pkd3_and_unpack_to_float24_pln3(srcPtr + srcIdx, &src_f24);
        } else {
            // fewer than 8 partial results: load each, repeat the first in the unused lanes
            for (int i = 0; i < 8; i++) {
                uint j = srcIdx + ((i < xBufferLength) ? i : 0) * 3;
                src_f24.f8[0].f1[i] = srcPtr[j];
                src_f24.f8[1].f1[i] = srcPtr[j + 1];
                src_f24.f8[2].f1[i] = srcPtr[j + 2];
            }
        }

        float chunkR, chunkG, chunkB;
        rpp_hip_math_min8(&src_f24.f8[0], &chunkR);
        rpp_hip_math_min8(&src_f24.f8[1], &chunkG);
        rpp_hip_math_min8(&src_f24.f8[2], &chunkB);
        partialRMin = fminf(partialRMin, chunkR);
        partialGMin = fminf(partialGMin, chunkG);
        partialBMin = fminf(partialBMin, chunkB);
    }
    partialRMin_smem[hipThreadIdx_x] = partialRMin;
    partialGMin_smem[hipThreadIdx_x] = partialGMin;
    partialBMin_smem[hipThreadIdx_x] = partialBMin;
    __syncthreads();  // syncthreads after min compute

    // Reduction of 256 floats on 256 threads per block in x dimension
    for (int threadMax = 128; threadMax >= 1; threadMax /= 2) {
        if (hipThreadIdx_x < threadMax) {
            partialRMin_smem[hipThreadIdx_x] = fminf(partialRMin_smem[hipThreadIdx_x],
                                                     partialRMin_smem[hipThreadIdx_x + threadMax]);
            partialGMin_smem[hipThreadIdx_x] = fminf(partialGMin_smem[hipThreadIdx_x],
                                                     partialGMin_smem[hipThreadIdx_x + threadMax]);
            partialBMin_smem[hipThreadIdx_x] = fminf(partialBMin_smem[hipThreadIdx_x],
                                                     partialBMin_smem[hipThreadIdx_x + threadMax]);
        }
        __syncthreads();
    }

    // Final store to dst
    if (hipThreadIdx_x == 0) {
        int dstIdx = hipBlockIdx_z * 4;
        dstPtr[dstIdx] = (T)partialRMin_smem[0];
        dstPtr[dstIdx + 1] = (T)partialGMin_smem[0];
        dstPtr[dstIdx + 2] = (T)partialBMin_smem[0];
        dstPtr[dstIdx + 3] =
            (T)(fminf(fminf(partialRMin_smem[0], partialGMin_smem[0]), partialBMin_smem[0]));
    }
}

template <typename T>
__global__ void tensor_min_grid_result_hip(float* srcPtr, uint xBufferLength, T* dstPtr) {
    int id_x = hipThreadIdx_x * 8;
    int id_z = hipBlockIdx_z;

    __shared__ float
        partialMin_smem[256];  // 1024 floats of src reduced to 256 in a 256 x 1 thread block

    const uint srcBase = id_z * xBufferLength;
    float partialMin = srcPtr[srcBase];  // seed: the first partial result

    // One pass covers 256 threads x 8 partial results; step over the rest.
    for (; id_x < xBufferLength; id_x += 256 * 8) {
        uint srcIdx = srcBase + id_x;

        d_float8 src_f8;
        if ((id_x + 8 <= xBufferLength) || (xBufferLength >= 8)) {
            if (id_x + 8 > xBufferLength)
                srcIdx -= (id_x + 8 - xBufferLength);  // step back, stays inside this image
            rpp_hip_load8_and_unpack_to_float8(srcPtr + srcIdx, &src_f8);
        } else {
            // fewer than 8 partial results: load each, repeat the first in the unused lanes
            for (int i = 0; i < 8; i++)
                src_f8.f1[i] = srcPtr[srcIdx + ((i < xBufferLength) ? i : 0)];
        }
        float chunkMin;
        rpp_hip_math_min8(&src_f8, &chunkMin);
        partialMin = fminf(partialMin, chunkMin);
    }
    partialMin_smem[hipThreadIdx_x] = partialMin;
    __syncthreads();  // syncthreads after min compute

    // Reduction of 256 floats on 256 threads per block in x dimension
    for (int threadMax = 128; threadMax >= 1; threadMax /= 2) {
        if (hipThreadIdx_x < threadMax)
            partialMin_smem[hipThreadIdx_x] =
                fminf(partialMin_smem[hipThreadIdx_x], partialMin_smem[hipThreadIdx_x + threadMax]);
        __syncthreads();
    }

    // Final store to dst
    if (hipThreadIdx_x == 0) dstPtr[hipBlockIdx_z] = (T)(partialMin_smem[0]);
}

// -------------------- Set 1 - Reduction Stage 1 --------------------

template <typename T>
__global__ void tensor_min_pkd3_hip(T* srcPtr, uint2 srcStridesNH, float* minArr,
                                    RpptROIPtr roiTensorPtrSrc) {
    int id_x = (hipBlockIdx_x * hipBlockDim_x + hipThreadIdx_x) * 8;
    int id_y = hipBlockIdx_y * hipBlockDim_y + hipThreadIdx_y;
    int id_z = hipBlockIdx_z * hipBlockDim_z + hipThreadIdx_z;

    __shared__ float partialRMin_smem[16][16];  // 16 rows of src, 128 reduced cols of src in a 16 x
                                                // 16 thread block for R channel
    __shared__ float partialGMin_smem[16][16];  // 16 rows of src, 128 reduced cols of src in a 16 x
                                                // 16 thread block for G channel
    __shared__ float partialBMin_smem[16][16];  // 16 rows of src, 128 reduced cols of src in a 16 x
                                                // 16 thread block for B channel

    float* partialRMinRowPtr_smem =
        &partialRMin_smem[hipThreadIdx_y]
                         [0];  // float pointer to beginning of each row in LDS for R Channel
    float* partialGMinRowPtr_smem =
        &partialGMin_smem[hipThreadIdx_y]
                         [0];  // float pointer to beginning of each row in LDS for G Channel
    float* partialBMinRowPtr_smem =
        &partialBMin_smem[hipThreadIdx_y]
                         [0];  // float pointer to beginning of each row in LDS for B Channel

    uint srcIdx = (id_z * srcStridesNH.x) + (roiTensorPtrSrc[id_z].xywhROI.xy.y * srcStridesNH.y) +
                  (roiTensorPtrSrc[id_z].xywhROI.xy.x * 3);
    partialRMinRowPtr_smem[hipThreadIdx_x] =
        srcPtr[srcIdx];  // initialization of LDS for R channel to start value of R channel using
                         // all 16 x 16 threads
    partialGMinRowPtr_smem[hipThreadIdx_x] =
        srcPtr[srcIdx + 1];  // initialization of LDS for G channel to start value of G channel
                             // using all 16 x 16 threads
    partialBMinRowPtr_smem[hipThreadIdx_x] =
        srcPtr[srcIdx + 2];  // initialization of LDS for B channel to start value of B channel
                             // using all 16 x 16 threads

    if ((id_y >= roiTensorPtrSrc[id_z].xywhROI.roiHeight) ||
        (id_x >= roiTensorPtrSrc[id_z].xywhROI.roiWidth)) {
        // A block wholly outside the ROI still fills its slot, with the ROI's first pixel.
        if ((hipThreadIdx_x == 0) && (hipThreadIdx_y == 0)) {
            int idx =
                ((hipBlockIdx_z * hipGridDim_y + hipBlockIdx_y) * hipGridDim_x + hipBlockIdx_x) * 3;
            minArr[idx] = partialRMinRowPtr_smem[0];
            minArr[idx + 1] = partialGMinRowPtr_smem[0];
            minArr[idx + 2] = partialBMinRowPtr_smem[0];
        }
        return;
    }

    srcIdx = (id_z * srcStridesNH.x) +
             ((id_y + roiTensorPtrSrc[id_z].xywhROI.xy.y) * srcStridesNH.y) +
             ((id_x + roiTensorPtrSrc[id_z].xywhROI.xy.x) * 3);

    int roiWidth = roiTensorPtrSrc[id_z].xywhROI.roiWidth;
    d_float24 src_f24;
    if ((id_x + 8 <= roiWidth) || (roiWidth >= 8)) {
        if (id_x + 8 > roiWidth)
            srcIdx -= (id_x + 8 - roiWidth) * 3;  // step back, stays inside the ROI row
        rpp_hip_load24_pkd3_and_unpack_to_float24_pln3(srcPtr + srcIdx, &src_f24);
    } else {
        // ROI narrower than 8 pixels: load each, repeat the first in the unused lanes
        for (int i = 0; i < 8; i++) {
            uint j = srcIdx + ((i < roiWidth) ? i : 0) * 3;
            src_f24.f8[0].f1[i] = (float)srcPtr[j];
            src_f24.f8[1].f1[i] = (float)srcPtr[j + 1];
            src_f24.f8[2].f1[i] = (float)srcPtr[j + 2];
        }
    }

    rpp_hip_math_min8(&src_f24.f8[0], &partialRMinRowPtr_smem[hipThreadIdx_x]);
    rpp_hip_math_min8(&src_f24.f8[1], &partialGMinRowPtr_smem[hipThreadIdx_x]);
    rpp_hip_math_min8(&src_f24.f8[2], &partialBMinRowPtr_smem[hipThreadIdx_x]);
    __syncthreads();

    // Reduction of 16 floats on 16 threads per block in x dimension (for every y dimension)
    for (int threadMax = 8; threadMax >= 1; threadMax /= 2) {
        if (hipThreadIdx_x < threadMax) {
            partialRMinRowPtr_smem[hipThreadIdx_x] =
                fminf(partialRMinRowPtr_smem[hipThreadIdx_x],
                      partialRMinRowPtr_smem[hipThreadIdx_x + threadMax]);
            partialGMinRowPtr_smem[hipThreadIdx_x] =
                fminf(partialGMinRowPtr_smem[hipThreadIdx_x],
                      partialGMinRowPtr_smem[hipThreadIdx_x + threadMax]);
            partialBMinRowPtr_smem[hipThreadIdx_x] =
                fminf(partialBMinRowPtr_smem[hipThreadIdx_x],
                      partialBMinRowPtr_smem[hipThreadIdx_x + threadMax]);
        }
        __syncthreads();
    }

    if (hipThreadIdx_x == 0) {
        // Reduction of 16 floats on 16 threads per block in y dimension
        for (int threadMax = 8, increment = 128; threadMax >= 1; threadMax /= 2, increment /= 2) {
            if (hipThreadIdx_y < threadMax) {
                partialRMinRowPtr_smem[0] =
                    fminf(partialRMinRowPtr_smem[0], partialRMinRowPtr_smem[increment]);
                partialGMinRowPtr_smem[0] =
                    fminf(partialGMinRowPtr_smem[0], partialGMinRowPtr_smem[increment]);
                partialBMinRowPtr_smem[0] =
                    fminf(partialBMinRowPtr_smem[0], partialBMinRowPtr_smem[increment]);
            }
            __syncthreads();
        }

        // Final store to dst
        if (hipThreadIdx_y == 0) {
            int idx =
                ((hipBlockIdx_z * hipGridDim_y + hipBlockIdx_y) * hipGridDim_x + hipBlockIdx_x) * 3;
            minArr[idx] = partialRMinRowPtr_smem[0];
            minArr[idx + 1] = partialGMinRowPtr_smem[0];
            minArr[idx + 2] = partialBMinRowPtr_smem[0];
        }
    }
}

template <typename T>
__global__ void tensor_min_pln3_hip(T* srcPtr, uint3 srcStridesNCH, float* minArr,
                                    RpptROIPtr roiTensorPtrSrc) {
    int id_x = (hipBlockIdx_x * hipBlockDim_x + hipThreadIdx_x) * 8;
    int id_y = hipBlockIdx_y * hipBlockDim_y + hipThreadIdx_y;
    int id_z = hipBlockIdx_z * hipBlockDim_z + hipThreadIdx_z;

    __shared__ float partialRMin_smem[16][16];  // 16 rows of src, 128 reduced cols of src in a 16 x
                                                // 16 thread block
    __shared__ float partialGMin_smem[16][16];  // 16 rows of src, 128 reduced cols of src in a 16 x
                                                // 16 thread block
    __shared__ float partialBMin_smem[16][16];  // 16 rows of src, 128 reduced cols of src in a 16 x
                                                // 16 thread block

    float* partialRMinRowPtr_smem =
        &partialRMin_smem[hipThreadIdx_y][0];  // float pointer to beginning of each row in LDS
    float* partialGMinRowPtr_smem =
        &partialGMin_smem[hipThreadIdx_y][0];  // float pointer to beginning of each row in LDS
    float* partialBMinRowPtr_smem =
        &partialBMin_smem[hipThreadIdx_y][0];  // float pointer to beginning of each row in LDS

    uint srcIdx = (id_z * srcStridesNCH.x) +
                  (roiTensorPtrSrc[id_z].xywhROI.xy.y * srcStridesNCH.z) +
                  roiTensorPtrSrc[id_z].xywhROI.xy.x;
    partialRMinRowPtr_smem[hipThreadIdx_x] =
        srcPtr[srcIdx];  // initialization of LDS for R channel to start value of R channel using
                         // all 16 x 16 threads
    partialGMinRowPtr_smem[hipThreadIdx_x] =
        srcPtr[srcIdx + srcStridesNCH.y];  // initialization of LDS for G channel to start value of
                                           // R channel using all 16 x 16 threads
    partialBMinRowPtr_smem[hipThreadIdx_x] =
        srcPtr[srcIdx + 2 * srcStridesNCH.y];  // initialization of LDS for B channel to start value
                                               // of R channel using all 16 x 16 threads

    if ((id_y >= roiTensorPtrSrc[id_z].xywhROI.roiHeight) ||
        (id_x >= roiTensorPtrSrc[id_z].xywhROI.roiWidth)) {
        // A block wholly outside the ROI still fills its slot, with the ROI's first pixel.
        if ((hipThreadIdx_x == 0) && (hipThreadIdx_y == 0)) {
            int idx =
                ((hipBlockIdx_z * hipGridDim_y + hipBlockIdx_y) * hipGridDim_x + hipBlockIdx_x) * 3;
            minArr[idx] = partialRMinRowPtr_smem[0];
            minArr[idx + 1] = partialGMinRowPtr_smem[0];
            minArr[idx + 2] = partialBMinRowPtr_smem[0];
        }
        return;
    }

    srcIdx = (id_z * srcStridesNCH.x) +
             ((id_y + roiTensorPtrSrc[id_z].xywhROI.xy.y) * srcStridesNCH.z) +
             (id_x + roiTensorPtrSrc[id_z].xywhROI.xy.x);

    int roiWidth = roiTensorPtrSrc[id_z].xywhROI.roiWidth;
    d_float24 src_f24;
    if ((id_x + 8 <= roiWidth) || (roiWidth >= 8)) {
        if (id_x + 8 > roiWidth)
            srcIdx -= (id_x + 8 - roiWidth);  // step back, stays inside the ROI row
        rpp_hip_load24_pln3_and_unpack_to_float24_pln3(srcPtr + srcIdx, srcStridesNCH.y, &src_f24);
    } else {
        // ROI narrower than 8 pixels: load each, repeat the first in the unused lanes
        for (int i = 0; i < 8; i++) {
            uint j = srcIdx + ((i < roiWidth) ? i : 0);
            src_f24.f8[0].f1[i] = (float)srcPtr[j];
            src_f24.f8[1].f1[i] = (float)srcPtr[j + srcStridesNCH.y];
            src_f24.f8[2].f1[i] = (float)srcPtr[j + 2 * srcStridesNCH.y];
        }
    }

    rpp_hip_math_min8(&src_f24.f8[0], &partialRMinRowPtr_smem[hipThreadIdx_x]);
    rpp_hip_math_min8(&src_f24.f8[1], &partialGMinRowPtr_smem[hipThreadIdx_x]);
    rpp_hip_math_min8(&src_f24.f8[2], &partialBMinRowPtr_smem[hipThreadIdx_x]);
    __syncthreads();  // syncthreads after min compute

    // Reduction of 16 floats on 16 threads per block in x dimension (for every y dimension)
    for (int threadMax = 8; threadMax >= 1; threadMax /= 2) {
        if (hipThreadIdx_x < threadMax) {
            partialRMinRowPtr_smem[hipThreadIdx_x] =
                fminf(partialRMinRowPtr_smem[hipThreadIdx_x],
                      partialRMinRowPtr_smem[hipThreadIdx_x + threadMax]);
            partialGMinRowPtr_smem[hipThreadIdx_x] =
                fminf(partialGMinRowPtr_smem[hipThreadIdx_x],
                      partialGMinRowPtr_smem[hipThreadIdx_x + threadMax]);
            partialBMinRowPtr_smem[hipThreadIdx_x] =
                fminf(partialBMinRowPtr_smem[hipThreadIdx_x],
                      partialBMinRowPtr_smem[hipThreadIdx_x + threadMax]);
        }
        __syncthreads();
    }

    if (hipThreadIdx_x == 0) {
        // Reduction of 16 floats on 16 threads per block in y dimension
        for (int threadMax = 8, increment = 128; threadMax >= 1; threadMax /= 2, increment /= 2) {
            if (hipThreadIdx_y < threadMax) {
                partialRMinRowPtr_smem[0] =
                    fminf(partialRMinRowPtr_smem[0], partialRMinRowPtr_smem[increment]);
                partialGMinRowPtr_smem[0] =
                    fminf(partialGMinRowPtr_smem[0], partialGMinRowPtr_smem[increment]);
                partialBMinRowPtr_smem[0] =
                    fminf(partialBMinRowPtr_smem[0], partialBMinRowPtr_smem[increment]);
            }
            __syncthreads();
        }

        // Final store to dst
        if (hipThreadIdx_y == 0) {
            int idx =
                ((hipBlockIdx_z * hipGridDim_y + hipBlockIdx_y) * hipGridDim_x + hipBlockIdx_x) * 3;
            minArr[idx] = partialRMinRowPtr_smem[0];
            minArr[idx + 1] = partialGMinRowPtr_smem[0];
            minArr[idx + 2] = partialBMinRowPtr_smem[0];
        }
    }
}

template <typename T>
__global__ void tensor_min_pln1_hip(T* srcPtr, uint2 srcStridesNH, float* minArr,
                                    RpptROIPtr roiTensorPtrSrc) {
    int id_x = (hipBlockIdx_x * hipBlockDim_x + hipThreadIdx_x) * 8;
    int id_y = hipBlockIdx_y * hipBlockDim_y + hipThreadIdx_y;
    int id_z = hipBlockIdx_z * hipBlockDim_z + hipThreadIdx_z;

    __shared__ float partialMin_smem[16][16];  // 16 rows of src, 128 reduced cols of src in a 16 x
                                               // 16 thread block

    uint srcIdx = (id_z * srcStridesNH.x) + (roiTensorPtrSrc[id_z].xywhROI.xy.y * srcStridesNH.y) +
                  roiTensorPtrSrc[id_z].xywhROI.xy.x;
    float* partialMinRowPtr_smem =
        &partialMin_smem[hipThreadIdx_y][0];  // float pointer to beginning of each row in LDS
    partialMinRowPtr_smem[hipThreadIdx_x] =
        srcPtr[srcIdx];  // initialization of LDS to start value using all 16 x 16 threads

    if ((id_y >= roiTensorPtrSrc[id_z].xywhROI.roiHeight) ||
        (id_x >= roiTensorPtrSrc[id_z].xywhROI.roiWidth)) {
        // A block wholly outside the ROI still fills its slot, with the ROI's first pixel.
        if ((hipThreadIdx_x == 0) && (hipThreadIdx_y == 0)) {
            minArr[(hipBlockIdx_z * hipGridDim_y + hipBlockIdx_y) * hipGridDim_x + hipBlockIdx_x] =
                partialMinRowPtr_smem[0];
        }
        return;
    }

    srcIdx = (id_z * srcStridesNH.x) +
             ((id_y + roiTensorPtrSrc[id_z].xywhROI.xy.y) * srcStridesNH.y) +
             (id_x + roiTensorPtrSrc[id_z].xywhROI.xy.x);

    int roiWidth = roiTensorPtrSrc[id_z].xywhROI.roiWidth;
    d_float8 src_f8;
    if ((id_x + 8 <= roiWidth) || (roiWidth >= 8)) {
        if (id_x + 8 > roiWidth)
            srcIdx -= (id_x + 8 - roiWidth);  // step back, stays inside the ROI row
        rpp_hip_load8_and_unpack_to_float8(srcPtr + srcIdx, &src_f8);
    } else {
        // ROI narrower than 8 pixels: load each, repeat the first in the unused lanes
        for (int i = 0; i < 8; i++) src_f8.f1[i] = (float)srcPtr[srcIdx + ((i < roiWidth) ? i : 0)];
    }
    rpp_hip_math_min8(&src_f8, &partialMinRowPtr_smem[hipThreadIdx_x]);
    __syncthreads();  // syncthreads after min compute

    // Reduction of 16 floats on 16 threads per block in x dimension (for every y dimension)
    for (int threadMax = 8; threadMax >= 1; threadMax /= 2) {
        if (hipThreadIdx_x < threadMax)
            partialMinRowPtr_smem[hipThreadIdx_x] =
                fminf(partialMinRowPtr_smem[hipThreadIdx_x],
                      partialMinRowPtr_smem[hipThreadIdx_x + threadMax]);
        __syncthreads();
    }

    if (hipThreadIdx_x == 0) {
        // Reduction of 16 floats on 16 threads per block in y dimension
        for (int threadMax = 8, increment = 128; threadMax >= 1; threadMax /= 2, increment /= 2) {
            if (hipThreadIdx_y < threadMax)
                partialMinRowPtr_smem[0] =
                    fminf(partialMinRowPtr_smem[0], partialMinRowPtr_smem[increment]);
            __syncthreads();
        }

        // Final store to dst
        if (hipThreadIdx_y == 0)
            minArr[(hipBlockIdx_z * hipGridDim_y + hipBlockIdx_y) * hipGridDim_x + hipBlockIdx_x] =
                partialMinRowPtr_smem[0];
    }
}

// -------------------- Set 2 - Kernel Executors --------------------

template <typename T, typename U>
RppStatus hip_exec_tensor_min(T* srcPtr, RpptDescPtr srcDescPtr, U* minArr,
                              RpptROIPtr roiTensorPtrSrc, RpptRoiType roiType,
                              rpp::Handle& handle) {
    if (roiType == RpptRoiType::LTRB)
        RPP_RETURN_IF_ERROR(hip_exec_roi_conversion_ltrb_to_xywh(roiTensorPtrSrc, handle));

    int globalThreads_x = (srcDescPtr->w + 7) >> 3;
    int globalThreads_y = srcDescPtr->h;
    int globalThreads_z = handle.GetBatchSize();
    int gridDim_x = (int)ceil((float)globalThreads_x / LOCAL_THREADS_X);
    int gridDim_y = (int)ceil((float)globalThreads_y / LOCAL_THREADS_Y);
    int gridDim_z = (int)ceil((float)globalThreads_z / LOCAL_THREADS_Z);
    float2 bitDepthMinMax_f2;
    getImageBitDepthMinMax(srcPtr, &bitDepthMinMax_f2);
    float maximum = bitDepthMinMax_f2.y;

    if (srcDescPtr->c == 1) {
        Rpp32u partialMinArrLength = gridDim_x * gridDim_y * gridDim_z;
        float* partialMinArr;
        partialMinArr = handle.GetInitHandle()->mem.mgpu.scratchBufferHip.floatmem;
        RPP_HIP_RETURN_IF_ERROR(hipMemsetAsync(
            partialMinArr, maximum, partialMinArrLength * sizeof(float), handle.GetStream()));
        hipLaunchKernelGGL(tensor_min_pln1_hip, dim3(gridDim_x, gridDim_y, gridDim_z),
                           dim3(LOCAL_THREADS_X, LOCAL_THREADS_Y, LOCAL_THREADS_Z), 0,
                           handle.GetStream(), srcPtr,
                           make_uint2(srcDescPtr->strides.nStride, srcDescPtr->strides.hStride),
                           partialMinArr, roiTensorPtrSrc);
        HIP_CHECK_LAUNCH_RETURN();
        RPP_HIP_RETURN_IF_ERROR(hipStreamSynchronize(handle.GetStream()));
        hipLaunchKernelGGL(tensor_min_grid_result_hip, dim3(1, 1, gridDim_z), dim3(256, 1, 1), 0,
                           handle.GetStream(), partialMinArr, gridDim_x * gridDim_y, minArr);
        HIP_CHECK_LAUNCH_RETURN();
    } else if ((srcDescPtr->c == 3) && (srcDescPtr->layout == RpptLayout::NCHW)) {
        Rpp32u partialMinArrLength = gridDim_x * gridDim_y * gridDim_z * 3;
        float* partialMinArr;
        partialMinArr = handle.GetInitHandle()->mem.mgpu.scratchBufferHip.floatmem;
        RPP_HIP_RETURN_IF_ERROR(hipMemsetAsync(
            partialMinArr, maximum, partialMinArrLength * sizeof(float), handle.GetStream()));
        hipLaunchKernelGGL(tensor_min_pln3_hip, dim3(gridDim_x, gridDim_y, gridDim_z),
                           dim3(LOCAL_THREADS_X, LOCAL_THREADS_Y, LOCAL_THREADS_Z), 0,
                           handle.GetStream(), srcPtr,
                           make_uint3(srcDescPtr->strides.nStride, srcDescPtr->strides.cStride,
                                      srcDescPtr->strides.hStride),
                           partialMinArr, roiTensorPtrSrc);
        HIP_CHECK_LAUNCH_RETURN();
        RPP_HIP_RETURN_IF_ERROR(hipStreamSynchronize(handle.GetStream()));
        hipLaunchKernelGGL(tensor_min_grid_3channel_result_hip, dim3(1, 1, gridDim_z),
                           dim3(256, 1, 1), 0, handle.GetStream(), partialMinArr,
                           gridDim_x * gridDim_y, minArr);
        HIP_CHECK_LAUNCH_RETURN();
    } else if ((srcDescPtr->c == 3) && (srcDescPtr->layout == RpptLayout::NHWC)) {
        Rpp32u partialMinArrLength = gridDim_x * gridDim_y * gridDim_z * 3;
        float* partialMinArr;
        partialMinArr = handle.GetInitHandle()->mem.mgpu.scratchBufferHip.floatmem;
        RPP_HIP_RETURN_IF_ERROR(hipMemsetAsync(
            partialMinArr, maximum, partialMinArrLength * sizeof(float), handle.GetStream()));
        hipLaunchKernelGGL(tensor_min_pkd3_hip, dim3(gridDim_x, gridDim_y, gridDim_z),
                           dim3(LOCAL_THREADS_X, LOCAL_THREADS_Y, LOCAL_THREADS_Z), 0,
                           handle.GetStream(), srcPtr,
                           make_uint2(srcDescPtr->strides.nStride, srcDescPtr->strides.hStride),
                           partialMinArr, roiTensorPtrSrc);
        HIP_CHECK_LAUNCH_RETURN();
        RPP_HIP_RETURN_IF_ERROR(hipStreamSynchronize(handle.GetStream()));
        hipLaunchKernelGGL(tensor_min_grid_3channel_result_hip, dim3(1, 1, gridDim_z),
                           dim3(256, 1, 1), 0, handle.GetStream(), partialMinArr,
                           gridDim_x * gridDim_y, minArr);
        HIP_CHECK_LAUNCH_RETURN();
    }

    return RPP_SUCCESS;
}

template RppStatus hip_exec_tensor_min<Rpp8u, Rpp8u>(Rpp8u*, RpptDescPtr, Rpp8u*, RpptROIPtr,
                                                     RpptRoiType, rpp::Handle&);

template RppStatus hip_exec_tensor_min<half, half>(half*, RpptDescPtr, half*, RpptROIPtr,
                                                   RpptRoiType, rpp::Handle&);

template RppStatus hip_exec_tensor_min<Rpp32f, Rpp32f>(Rpp32f*, RpptDescPtr, Rpp32f*, RpptROIPtr,
                                                       RpptRoiType, rpp::Handle&);

template RppStatus hip_exec_tensor_min<Rpp8s, Rpp8s>(Rpp8s*, RpptDescPtr, Rpp8s*, RpptROIPtr,
                                                     RpptRoiType, rpp::Handle&);
