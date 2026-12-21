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

#include <complex>
#include <vector>

#include "host_tensor_executors.hpp"
#include "rpp_cpu_fft.hpp"

// Compute hanning window
inline void hann_window(Rpp32f* output, Rpp32s windowSize) {
    Rpp64f a = RPP_2PI / windowSize;
    for (Rpp32s t = 0; t < windowSize; t++) {
        Rpp64f phase = a * (t + 0.5);
        output[t] = (0.5 * (1.0 - std::cos(phase)));
    }
}

// Compute number of spectrogram windows
inline Rpp32s get_num_windows(Rpp32s length, Rpp32s windowLength, Rpp32s windowStep,
                              bool centerWindows) {
    if (!centerWindows) length -= windowLength;
    return ((length / windowStep) + 1);
}

// Compute reflect start idx to pad
inline RPP_HOST_DEVICE Rpp32s get_idx_reflect(Rpp32s loc, Rpp32s minLoc, Rpp32s maxLoc) {
    if (maxLoc - minLoc < 2) return maxLoc - 1;
    for (;;) {
        if (loc < minLoc)
            loc = 2 * minLoc - loc;
        else if (loc >= maxLoc)
            loc = 2 * maxLoc - 2 - loc;
        else
            break;
    }
    return loc;
}

RppStatus spectrogram_host_tensor(Rpp32f* srcPtr, RpptDescPtr srcDescPtr, Rpp32f* dstPtr,
                                  RpptDescPtr dstDescPtr, Rpp32s* srcLengthTensor,
                                  bool centerWindows, bool reflectPadding, Rpp32f* windowFunction,
                                  Rpp32s nfft, Rpp32s power, Rpp32s windowLength, Rpp32s windowStep,
                                  rpp::Handle& handle) {
    Rpp32s windowCenterOffset = 0;
    bool vertical = (dstDescPtr->layout == RpptLayout::NFT);
    if (centerWindows) windowCenterOffset = windowLength / 2;
    if (nfft == 0) nfft = windowLength;
    const Rpp32s numBins = nfft / 2 + 1;
    const Rpp32u hStride = dstDescPtr->strides.hStride;
    const Rpp32s alignedWindowLength = windowLength & ~7;
    // Where the window sits inside the (possibly longer) transform. Loop invariant, and the
    // windowing loop below applies it so the samples land straight in their transform slot.
    const Rpp32s inWindowStart = windowLength < nfft ? (nfft - windowLength) / 2 : 0;
    const Rpp32s maxNumWindows = (vertical) ? dstDescPtr->w : dstDescPtr->h;
    const Rpp32u windowOutputStride = maxNumWindows * nfft;
    if (windowOutputStride > RPP_HOST_SCRATCH_ELEMENTS_PER_SAMPLE)
        return RPP_ERROR_OUT_OF_BOUND_SCRATCH_MEMORY_SIZE;

    // One read-only plan is shared across OpenMP threads (nfft is constant across the batch).
    RppCpuFftPlan fftPlan;
    rpp_cpu_fft_plan_init(fftPlan, nfft);
    const Rpp32s fftScratchLen = fftPlan.isPow2 ? ((nfft / 2) > 0 ? nfft / 2 : 1) : fftPlan.m;

    Rpp32f* windowFn = static_cast<Rpp32f*>(calloc(windowLength, sizeof(Rpp32f)));
    Rpp32f* scratchMem = handle.GetInitHandle()->mem.mcpu.scratchBufferHost;

    // Generate hanning window
    if (windowFunction == NULL)
        hann_window(windowFn, windowLength);
    else
        memcpy(windowFn, windowFunction, windowLength * sizeof(Rpp32f));
    // Get windows output
    omp_set_dynamic(0);
    omp_set_num_threads(handle.GetNumThreads());
#pragma omp parallel for
    for (Rpp32s batchCount = 0; batchCount < srcDescPtr->n; batchCount++) {
        Rpp32f* srcPtrTemp = srcPtr + batchCount * srcDescPtr->strides.nStride;
        Rpp32f* dstPtrTemp = dstPtr + batchCount * dstDescPtr->strides.nStride;
        Rpp32s bufferLength = srcLengthTensor[batchCount];
        Rpp32s numWindows = get_num_windows(bufferLength, windowLength, windowStep, centerWindows);
        Rpp32f* windowOutput = scratchMem + batchCount * windowOutputStride;
        std::fill_n(windowOutput, numWindows * nfft, 0);
        for (Rpp32s w = 0; w < numWindows; w++) {
            Rpp32s windowStart = w * windowStep - windowCenterOffset;
            Rpp32f* windowOutputTemp = windowOutput + (w * nfft) + inWindowStart;
            // Pad when either windowStart less than zero or length greater than input srclength
            if (windowStart < 0 || (windowStart + windowLength) > bufferLength) {
                for (Rpp32s t = 0; t < windowLength; t++) {
                    Rpp32s inIdx = windowStart + t;
                    if (reflectPadding) {
                        inIdx = get_idx_reflect(inIdx, 0, bufferLength);
                        *windowOutputTemp++ = windowFn[t] * srcPtrTemp[inIdx];
                    } else {
                        if (inIdx >= 0 && inIdx < bufferLength)
                            *windowOutputTemp++ = windowFn[t] * srcPtrTemp[inIdx];
                        else
                            *windowOutputTemp++ = 0;
                    }
                }
            } else {
                Rpp32f* srcPtrWindowTemp = srcPtrTemp + windowStart;
                Rpp32f* windowFnTemp = windowFn;
                Rpp32s t = 0;
                for (; t < alignedWindowLength; t += 8) {
                    __m256 pSrc, pWindowFn;
                    pSrc = _mm256_loadu_ps(srcPtrWindowTemp);
                    pWindowFn = _mm256_loadu_ps(windowFnTemp);
                    pSrc = _mm256_mul_ps(pSrc, pWindowFn);
                    _mm256_storeu_ps(windowOutputTemp, pSrc);
                    srcPtrWindowTemp += 8;
                    windowFnTemp += 8;
                    windowOutputTemp += 8;
                }
                for (; t < windowLength; t++)
                    *windowOutputTemp++ = (*windowFnTemp++) * (*srcPtrWindowTemp++);
            }
        }

        // Generate FFT output
        // Per-thread scratch/output buffers (the plan itself is read-only and shared).
        std::vector<RppFftComplex> fftScratch(fftScratchLen);
        std::vector<RppFftComplex> fftBins(numBins);
        // Four windows are transformed together, bin k of lane l landing at [k * 4 + l].
        const Rpp32s simdScratchLen = fftPlan.isPow2 ? fftScratchLen * 4 : 0;
        const Rpp32s simdOutLen = fftPlan.isPow2 ? numBins * 4 : 0;
        std::vector<Rpp64f> fftSimdScratchRe(simdScratchLen), fftSimdScratchIm(simdScratchLen);
        std::vector<Rpp64f> fftSimdOutRe(simdOutLen), fftSimdOutIm(simdOutLen);

        Rpp32s w = 0;
        if (fftPlan.isPow2) {
            const Rpp32s alignedNumWindows = numWindows & ~3;
            for (; w < alignedNumWindows; w += 4) {
                const Rpp32f* fftIn[4];
                for (Rpp32s l = 0; l < 4; l++) fftIn[l] = windowOutput + ((w + l) * nfft);
                rpp_simd_fft_forward_real(fftPlan, fftIn, nfft, fftSimdOutRe.data(),
                                          fftSimdOutIm.data(), fftSimdScratchRe.data(),
                                          fftSimdScratchIm.data());
                // Bins are double; the magnitude is formed in double and narrowed once on store.
                for (Rpp32s l = 0; l < 4; l++) {
                    const Rpp64f* binRe = fftSimdOutRe.data() + l;
                    const Rpp64f* binIm = fftSimdOutIm.data() + l;
                    if (vertical) {
                        Rpp32s outIdx = w + l;
                        if (power == 1)
                            for (int i = 0; i < numBins; i++, outIdx += hStride)
                                dstPtrTemp[outIdx] = static_cast<Rpp32f>(
                                    std::abs(RppFftComplex(binRe[i * 4], binIm[i * 4])));
                        else
                            for (int i = 0; i < numBins; i++, outIdx += hStride)
                                dstPtrTemp[outIdx] = static_cast<Rpp32f>(
                                    binRe[i * 4] * binRe[i * 4] + binIm[i * 4] * binIm[i * 4]);
                    } else {
                        Rpp32f* dstPtrBinTemp = dstPtrTemp + ((w + l) * hStride);
                        if (power == 1)
                            for (int i = 0; i < numBins; i++)
                                *dstPtrBinTemp++ = static_cast<Rpp32f>(
                                    std::abs(RppFftComplex(binRe[i * 4], binIm[i * 4])));
                        else
                            for (int i = 0; i < numBins; i++)
                                *dstPtrBinTemp++ = static_cast<Rpp32f>(binRe[i * 4] * binRe[i * 4] +
                                                                       binIm[i * 4] * binIm[i * 4]);
                    }
                }
            }
        }

        // Any leftover windows, and every window when nfft is not a power of two.
        for (; w < numWindows; w++) {
            Rpp32f* dstPtrBinTemp = dstPtrTemp + (w * hStride);
            rpp_cpu_fft_forward_real(fftPlan, windowOutput + (w * nfft), nfft, fftBins.data(),
                                     fftScratch.data());
            // Bins are double; the magnitude is formed in double and narrowed once on store.
            const RppFftComplex* complexFft = fftBins.data();
            Rpp32s outIdx = w;
            if (vertical) {
                if (power == 1) {
                    for (int i = 0; i < numBins; i++, outIdx += hStride)
                        dstPtrTemp[outIdx] = static_cast<Rpp32f>(std::abs(complexFft[i]));
                } else {
                    for (int i = 0; i < numBins; i++, outIdx += hStride)
                        dstPtrTemp[outIdx] = static_cast<Rpp32f>(
                            complexFft[i].real() * complexFft[i].real() +
                            complexFft[i].imag() * complexFft[i].imag());  // Magnitude computation
                }
            } else {
                if (power == 1) {
                    for (int i = 0; i < numBins; i++)
                        *dstPtrBinTemp++ = static_cast<Rpp32f>(std::abs(complexFft[i]));
                } else {
                    for (int i = 0; i < numBins; i++)
                        *dstPtrBinTemp++ = static_cast<Rpp32f>(
                            complexFft[i].real() * complexFft[i].real() +
                            complexFft[i].imag() * complexFft[i].imag());  // Magnitude computation
                }
            }
        }
    }
    if (windowFn) free(windowFn);
    return RPP_SUCCESS;
}
