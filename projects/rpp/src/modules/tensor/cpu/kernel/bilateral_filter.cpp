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

#include "host_tensor_executors.hpp"
#include "rpp_cpu_simd_math.hpp"

/*
bilateral_filter -- HOST kernel

Spec (the gtest golden, utilities/test/src/reference/bilateral_filter_ref.hpp, is the authority):

  For every image n, every channel c, every output pixel (j, i) of the ROI:

    r  = kernelSize / 2
    v0 = src(y0 + j, x0 + i)                                          centre pixel
    v  = src(y0 + clampY(j + dy), x0 + clampX(i + dx))                for dy, dx in [-r, r]
    w  = exp(-(dy^2 + dx^2) / (2 * stdDevSpaceTensor[n]^2))
       * exp(-(v - v0)^2    / (2 * stdDevRangeTensor[n]^2))
    dst(j, i) = sum(w * v) / sum(w)

  - Square KxK window (all K^2 taps), kernelSize in {3, 5, 7, 9}.
  - Each channel is filtered on its own: v, v0 are values of the SAME channel.
  - REPLICATE border clamped to the ROI, not the image: clampY to [0, roiHeight - 1],
    clampX to [0, roiWidth - 1]. Pixels outside the ROI are never read.
  - Source is read at the ROI offset (x0, y0); output is written from the destination origin.
  - Standard deviations are per image (index by batchCount, not [0]).
  - stdDevRangeTensor is in the stored units, so (v - v0) needs no rescaling for any dtype; the
    I8 -128 shift cancels in the difference.
  - Store: U8/I8 round to nearest then clamp ([0,255] / [-128,127]); F16/F32 clamp to [0,1].

Structure

  The range weight depends on the centre pixel, so the fixed-coefficient convolution tricks of
  gaussian_filter (permute/blend of pre-multiplied rows) do not apply. Instead every layout pair is
  reduced to one planar F32 core through explicit layout conversions:

    1. Load    src layout (NHWC / NCHW) -> per-channel planar F32 row, border-replicated by
padLength on both sides, so the core never branches on borders.
    2. Filter  planar F32 rows -> planar F32 output row. AVX2: 8 output pixels per pass, the range
               weight from fast_exp_avx, round/clamp fused before the store.
    3. Store   planar F32 output row -> dst layout (NHWC / NCHW).

  Each thread keeps a ring of the kernelSize converted rows its current output row needs, so every
  source row is converted once per thread, not kernelSize times.

  Threading follows gaussian_filter: the batch loop is parallel, and for a single image
  get_intra_image_threads() splits the ROI rows into contiguous per-thread bands instead.

  Test: rpp_tests --gtest_filter='Image_Filter/BilateralFilter*HOST_*'
*/

namespace rpp_bilateral_filter {

constexpr int MAX_KERNEL_SIZE = 9;

// Range-exponent floor for fast_exp_avx: below about -87.3 its 2^i reconstruction leaves the normal
// float range (and -inf, from the FLT_MAX-capped factor of a tiny sigma, gives NaN). exp(-87) is
// ~1.6e-38, which is zero weight for any pixel value.
constexpr Rpp32f RANGE_EXPONENT_FLOOR = -87.0f;

inline void create_bilateral_spatial_kernel_host(Rpp32f* spatialKernel, Rpp32f stdDevSpace,
                                                 int kernelSize) {
    int kernelHalfSize = kernelSize / 2;
    // double: in float, 2 * sigma^2 underflows for sigma below ~4e-20 and the factor becomes inf,
    // so the centre tap's 0 * inf gives NaN instead of a weight of 1
    Rpp64f mulFactor = 1.0 / (2.0 * (Rpp64f)stdDevSpace * stdDevSpace);

    for (int i = -kernelHalfSize; i <= kernelHalfSize; i++) {
        for (int j = -kernelHalfSize; j <= kernelHalfSize; j++) {
            spatialKernel[(i + kernelHalfSize) * kernelSize + (j + kernelHalfSize)] =
                std::exp(-(i * i + j * j) * mulFactor);
        }
    }
}

// |v - v0| of two 8-bit values is an integer in [0, 255], so the scalar path looks it up
inline void create_bilateral_range_lut_host(Rpp32f* rangeLut, Rpp64f mulFactor) {
    for (int i = 0; i < 256; i++) rangeLut[i] = std::exp(-(i * i) * mulFactor);
}

template <typename T>
constexpr bool is_8bit() {
    return std::is_same<T, Rpp8u>::value || std::is_same<T, Rpp8s>::value;
}

// Output values stay in the stored units: U8 [0,255], I8 [-128,127], F16/F32 [0,1]
template <typename T>
constexpr Rpp32f store_min() {
    return std::is_same<T, Rpp8s>::value ? -128.0f : 0.0f;
}
template <typename T>
constexpr Rpp32f store_max() {
    return std::is_same<T, Rpp8u>::value ? 255.0f : std::is_same<T, Rpp8s>::value ? 127.0f : 1.0f;
}

template <typename T>
inline Rpp32f finalize_scalar(Rpp32f value) {
    if constexpr (is_8bit<T>()) value = nearbyintf(value);
    return std::min(std::max(value, store_min<T>()), store_max<T>());
}

// -------------------- Stage 1 - src layout -> planar F32 --------------------

// Converts one ROI source row into `channels` planar F32 rows of paddedWidth elements, laid out
// channel after channel at dstRows. The image row sits at [padLength, padLength + roiWidth); the
// padLength columns either side replicate the ROI edge pixel.
template <typename T>
inline void load_row_to_f32pln(T* srcRow, RpptDescPtr srcDescPtr, Rpp32s roiWidth, Rpp32s padLength,
                               Rpp32s channels, Rpp32s paddedWidth, Rpp32f* dstRows) {
    if (srcDescPtr->layout == RpptLayout::NHWC) {
        // PKD -> PLN: deinterleave
        Rpp32u wStride = srcDescPtr->strides.wStride;
        if (channels == 3) {
            Rpp32f* dstR = dstRows + padLength;
            Rpp32f* dstG = dstR + paddedWidth;
            Rpp32f* dstB = dstG + paddedWidth;
            for (int x = 0; x < roiWidth; x++) {
                T* px = srcRow + x * wStride;
                dstR[x] = (Rpp32f)px[0];
                dstG[x] = (Rpp32f)px[1];
                dstB[x] = (Rpp32f)px[2];
            }
        } else {
            for (int c = 0; c < channels; c++) {
                Rpp32f* dst = dstRows + c * paddedWidth + padLength;
                for (int x = 0; x < roiWidth; x++) dst[x] = (Rpp32f)srcRow[x * wStride + c];
            }
        }
    } else {
        // PLN -> PLN: contiguous per-channel copy
        for (int c = 0; c < channels; c++) {
            T* src = srcRow + c * srcDescPtr->strides.cStride;
            Rpp32f* dst = dstRows + c * paddedWidth + padLength;
            for (int x = 0; x < roiWidth; x++) dst[x] = (Rpp32f)src[x];
        }
    }

    // Replicate the ROI edge into the horizontal padding
    for (int c = 0; c < channels; c++) {
        Rpp32f* row = dstRows + c * paddedWidth;
        std::fill(row, row + padLength, row[padLength]);
        std::fill(row + padLength + roiWidth, row + paddedWidth, row[padLength + roiWidth - 1]);
    }
}

// -------------------- Stage 2 - planar F32 bilateral core --------------------

// Filters one channel's output row. srcRows[k] is the padded F32 row under window row k (column 0
// is ROI column -padLength), so output pixel x reads srcRows[k][x .. x + kernelSize - 1].
// dstRow receives values already rounded (U8/I8) and clamped to the stored range.
template <int kernelSize, typename T>
inline void bilateral_filter_row_f32pln(Rpp32f** srcRows, Rpp32f* dstRow, Rpp32s roiWidth,
                                        const Rpp32f* spatialKernel, Rpp32f rangeMulFactor,
                                        const Rpp32f* rangeLut) {
    constexpr int padLength = kernelSize / 2;
    int x = 0;
#if __AVX2__
    // Vector loads reach srcRows[k][x + kernelSize - 1 + 7] < roiWidth + 2 * padLength, so no
    // overread: the padded row ends exactly where the last vector's window does
    Rpp32s alignedLength = roiWidth & ~7;
    __m256 pNegRangeMulFactor = _mm256_set1_ps(-rangeMulFactor);
    __m256 pExpFloor = _mm256_set1_ps(RANGE_EXPONENT_FLOOR);
    __m256 pMin = _mm256_set1_ps(store_min<T>());
    __m256 pMax = _mm256_set1_ps(store_max<T>());
    for (; x < alignedLength; x += 8) {
        __m256 pCentre = _mm256_loadu_ps(srcRows[padLength] + x + padLength);
        __m256 pSum = avx_p0, pWeightSum = avx_p0;
        for (int i = 0; i < kernelSize; i++) {
            Rpp32f* srcRow = srcRows[i] + x;
#pragma unroll
            for (int j = 0; j < kernelSize; j++) {
                __m256 pPixel = _mm256_loadu_ps(srcRow + j);
                __m256 pDiff = _mm256_sub_ps(pPixel, pCentre);
                __m256 pExponent = _mm256_max_ps(
                    _mm256_mul_ps(_mm256_mul_ps(pDiff, pDiff), pNegRangeMulFactor), pExpFloor);
                __m256 pWeight = _mm256_mul_ps(_mm256_set1_ps(spatialKernel[i * kernelSize + j]),
                                               fast_exp_avx(pExponent));
                pSum = _mm256_fmadd_ps(pWeight, pPixel, pSum);
                pWeightSum = _mm256_add_ps(pWeightSum, pWeight);
            }
        }
        // The centre tap's weight is exactly 1 * exp(0), so pWeightSum >= 1
        __m256 pResult = _mm256_div_ps(pSum, pWeightSum);
        if constexpr (is_8bit<T>())
            pResult = _mm256_round_ps(pResult, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        pResult = _mm256_min_ps(_mm256_max_ps(pResult, pMin), pMax);
        _mm256_storeu_ps(dstRow + x, pResult);
    }
#endif
    // Scalar tail (and the whole row without AVX2)
    for (; x < roiWidth; x++) {
        Rpp32f centre = srcRows[padLength][x + padLength];
        Rpp32f sum = 0.0f, weightSum = 0.0f;
        for (int i = 0; i < kernelSize; i++) {
            Rpp32f* srcRow = srcRows[i] + x;
            for (int j = 0; j < kernelSize; j++) {
                Rpp32f pixel = srcRow[j];
                Rpp32f diff = pixel - centre;
                Rpp32f rangeWeight;
                if constexpr (is_8bit<T>())
                    rangeWeight = rangeLut[(Rpp32s)std::abs(diff)];
                else
                    rangeWeight = std::exp(-(diff * diff) * rangeMulFactor);
                Rpp32f weight = spatialKernel[i * kernelSize + j] * rangeWeight;
                sum += weight * pixel;
                weightSum += weight;
            }
        }
        dstRow[x] = finalize_scalar<T>(sum / weightSum);
    }
}

// -------------------- Stage 3 - planar F32 -> dst layout --------------------

// srcRows holds `channels` finalized planar F32 rows of roiWidth elements, channel after channel.
// The values are already integral and in range for U8/I8, so the conversion is exact.
template <typename T>
inline void store_row_from_f32pln(Rpp32f* srcRows, T* dstRow, RpptDescPtr dstDescPtr,
                                  Rpp32s roiWidth, Rpp32s channels) {
    if (dstDescPtr->layout == RpptLayout::NHWC) {
        // PLN -> PKD: interleave
        Rpp32u wStride = dstDescPtr->strides.wStride;
        if (channels == 3) {
            Rpp32f* srcR = srcRows;
            Rpp32f* srcG = srcR + roiWidth;
            Rpp32f* srcB = srcG + roiWidth;
            for (int x = 0; x < roiWidth; x++) {
                T* px = dstRow + x * wStride;
                px[0] = (T)srcR[x];
                px[1] = (T)srcG[x];
                px[2] = (T)srcB[x];
            }
        } else {
            for (int c = 0; c < channels; c++) {
                Rpp32f* src = srcRows + c * roiWidth;
                for (int x = 0; x < roiWidth; x++) dstRow[x * wStride + c] = (T)src[x];
            }
        }
    } else {
        // PLN -> PLN: contiguous per-channel copy
        for (int c = 0; c < channels; c++) {
            Rpp32f* src = srcRows + c * roiWidth;
            T* dst = dstRow + c * dstDescPtr->strides.cStride;
            for (int x = 0; x < roiWidth; x++) dst[x] = (T)src[x];
        }
    }
}

}  // namespace rpp_bilateral_filter

using namespace rpp_bilateral_filter;

// -------------------- Per-image implementation --------------------

// Rows of the ROI are split into contiguous bands, one per thread (intraThreads > 1 only for a
// single image; for a batch the caller's loop is the parallel one and this runs on one thread).
// Within a band a ring of kernelSize planar F32 rows per channel slides down the image: ring slot
// (u mod kernelSize) holds unclamped source row u, converted from ROI row clamp(u, 0, roiHeight-1).
template <int kernelSize, typename T>
static RppStatus bilateral_filter_host_impl(T* srcPtrImage, RpptDescPtr srcDescPtr, T* dstPtrImage,
                                            RpptDescPtr dstDescPtr, const Rpp32f* spatialKernel,
                                            Rpp32f rangeMulFactor, const Rpp32f* rangeLut,
                                            RpptROI roi, Rpp32u intraThreads) {
    constexpr int padLength = kernelSize / 2;
    Rpp32s roiWidth = roi.xywhROI.roiWidth;
    Rpp32s roiHeight = roi.xywhROI.roiHeight;
    if (roiWidth <= 0 || roiHeight <= 0) return RPP_SUCCESS;

    Rpp32s channels = srcDescPtr->c;
    Rpp32s paddedWidth = roiWidth + 2 * padLength;
    Rpp32u srcHStride = srcDescPtr->strides.hStride;
    T* srcPtrRoi = srcPtrImage + (roi.xywhROI.xy.y * srcHStride) +
                   (roi.xywhROI.xy.x * srcDescPtr->strides.wStride);

#pragma omp parallel if (intraThreads > 1) num_threads(intraThreads)
    {
        Rpp32s numThreads = omp_get_num_threads();
        Rpp32s rowsPerThread = (roiHeight + numThreads - 1) / numThreads;
        Rpp32s rowBegin = omp_get_thread_num() * rowsPerThread;
        Rpp32s rowEnd = std::min(rowBegin + rowsPerThread, roiHeight);

        if (rowBegin < rowEnd) {
            // ring[kernelSize][channels][paddedWidth] followed by out[channels][roiWidth]
            std::vector<Rpp32f> buffer((size_t)channels * (kernelSize * paddedWidth + roiWidth));
            Rpp32f* ring = buffer.data();
            Rpp32f* outRows = ring + (size_t)kernelSize * channels * paddedWidth;
            auto ringSlot = [&](Rpp32s u) {
                Rpp32s slot = u % kernelSize;
                return ring +
                       (size_t)(slot < 0 ? slot + kernelSize : slot) * channels * paddedWidth;
            };
            auto loadRow = [&](Rpp32s u) {
                Rpp32s row = std::min(std::max(u, 0), roiHeight - 1);
                load_row_to_f32pln(srcPtrRoi + row * srcHStride, srcDescPtr, roiWidth, padLength,
                                   channels, paddedWidth, ringSlot(u));
            };

            // Prime the window rows above the first output row, plus the rows below it but one
            for (int u = rowBegin - padLength; u < rowBegin + padLength; u++) loadRow(u);

            for (int i = rowBegin; i < rowEnd; i++) {
                loadRow(i + padLength);  // the one new row this output row needs

                for (int c = 0; c < channels; c++) {
                    Rpp32f* srcRows[kernelSize];
                    for (int k = 0; k < kernelSize; k++)
                        srcRows[k] = ringSlot(i - padLength + k) + c * paddedWidth;
                    bilateral_filter_row_f32pln<kernelSize, T>(srcRows, outRows + c * roiWidth,
                                                               roiWidth, spatialKernel,
                                                               rangeMulFactor, rangeLut);
                }
                store_row_from_f32pln(outRows, dstPtrImage + i * dstDescPtr->strides.hStride,
                                      dstDescPtr, roiWidth, channels);
            }
        }
    }
    return RPP_SUCCESS;
}

template <typename T>
RppStatus bilateral_filter_host_tensor(T* srcPtr, RpptDescPtr srcDescPtr, T* dstPtr,
                                       RpptDescPtr dstDescPtr, Rpp32f* stdDevSpaceTensor,
                                       Rpp32f* stdDevRangeTensor, Rpp32u kernelSize,
                                       RpptROIPtr roiTensorPtrSrc, RpptRoiType roiType,
                                       RppLayoutParams layoutParams, rpp::Handle& handle) {
    RpptROI roiDefault = rpp_make_roi_xywh_full((Rpp32s)srcDescPtr->w, (Rpp32s)srcDescPtr->h);
    // A single image skips the batch-level team so its intra-image region below is not nested
    // (nested regions are inactive by default and would run on one thread)
    omp_set_dynamic(0);
#pragma omp parallel for if (dstDescPtr->n > 1) num_threads(handle.GetNumThreads())
    for (int batchCount = 0; batchCount < dstDescPtr->n; batchCount++) {
        RpptROI roi;
        RpptROIPtr roiPtrInput = &roiTensorPtrSrc[batchCount];
        compute_roi_validation_host(roiPtrInput, &roi, &roiDefault, roiType);

        T* srcPtrImage = srcPtr + batchCount * srcDescPtr->strides.nStride;
        T* dstPtrImage = dstPtr + batchCount * dstDescPtr->strides.nStride;

        // 1 for a batch (this loop is already parallel), row bands for a tall single image
        Rpp32u intraThreads = get_intra_image_threads(handle, dstDescPtr->n, roi.xywhROI.roiHeight);

        Rpp32f spatialKernel[MAX_KERNEL_SIZE * MAX_KERNEL_SIZE];
        create_bilateral_spatial_kernel_host(spatialKernel, stdDevSpaceTensor[batchCount],
                                             kernelSize);

        // Computed in double, then saturated to the largest float so the per-tap float exponent
        // sees 0 * FLT_MAX = 0 (weight 1) at diff == 0 rather than 0 * inf = NaN for a tiny sigma.
        Rpp64f rangeStdDev = stdDevRangeTensor[batchCount];
        Rpp64f rangeMulFactor64 = 1.0 / (2.0 * rangeStdDev * rangeStdDev);
        Rpp32f rangeMulFactor =
            std::min(rangeMulFactor64, (Rpp64f)std::numeric_limits<Rpp32f>::max());

        Rpp32f rangeLut[256];
        if constexpr (is_8bit<T>()) create_bilateral_range_lut_host(rangeLut, rangeMulFactor64);

        switch (kernelSize) {
            case 3:
                bilateral_filter_host_impl<3>(srcPtrImage, srcDescPtr, dstPtrImage, dstDescPtr,
                                              spatialKernel, rangeMulFactor, rangeLut, roi,
                                              intraThreads);
                break;
            case 5:
                bilateral_filter_host_impl<5>(srcPtrImage, srcDescPtr, dstPtrImage, dstDescPtr,
                                              spatialKernel, rangeMulFactor, rangeLut, roi,
                                              intraThreads);
                break;
            case 7:
                bilateral_filter_host_impl<7>(srcPtrImage, srcDescPtr, dstPtrImage, dstDescPtr,
                                              spatialKernel, rangeMulFactor, rangeLut, roi,
                                              intraThreads);
                break;
            case 9:
                bilateral_filter_host_impl<9>(srcPtrImage, srcDescPtr, dstPtrImage, dstDescPtr,
                                              spatialKernel, rangeMulFactor, rangeLut, roi,
                                              intraThreads);
                break;
            default:
                break;  // rejected by the dispatch layer
        }
    }
    return RPP_SUCCESS;
}

template RppStatus bilateral_filter_host_tensor<Rpp8u>(Rpp8u*, RpptDescPtr, Rpp8u*, RpptDescPtr,
                                                       Rpp32f*, Rpp32f*, Rpp32u, RpptROIPtr,
                                                       RpptRoiType, RppLayoutParams, rpp::Handle&);
template RppStatus bilateral_filter_host_tensor<Rpp32f>(Rpp32f*, RpptDescPtr, Rpp32f*, RpptDescPtr,
                                                        Rpp32f*, Rpp32f*, Rpp32u, RpptROIPtr,
                                                        RpptRoiType, RppLayoutParams, rpp::Handle&);
template RppStatus bilateral_filter_host_tensor<Rpp16f>(Rpp16f*, RpptDescPtr, Rpp16f*, RpptDescPtr,
                                                        Rpp32f*, Rpp32f*, Rpp32u, RpptROIPtr,
                                                        RpptRoiType, RppLayoutParams, rpp::Handle&);
template RppStatus bilateral_filter_host_tensor<Rpp8s>(Rpp8s*, RpptDescPtr, Rpp8s*, RpptDescPtr,
                                                       Rpp32f*, Rpp32f*, Rpp32u, RpptROIPtr,
                                                       RpptRoiType, RppLayoutParams, rpp::Handle&);
