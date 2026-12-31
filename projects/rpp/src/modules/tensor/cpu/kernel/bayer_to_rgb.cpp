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
*/

#include "tensor/op/bayer_to_rgb.hpp"

#include <utility>
#include <vector>

#include "driver/core/cpu/float_rows.hpp"
#include "host_tensor_executors.hpp"

namespace {

// One output row from the three padded source rows around it, into planes R, G, B of width w. own
// is the column parity of the row's own colour, written to ownPlane.
void demosaic_row(const float* const (&rows)[3], int w, int own, float* ownPlane, float* green,
                  float* oppositePlane) {
    const __m256i lane = _mm256_setr_epi32(0, 1, 0, 1, 0, 1, 0, 1);
    const __m256 mask = _mm256_castsi256_ps(_mm256_cmpeq_epi32(lane, _mm256_set1_epi32(own)));
    int x = 0;
    for (; x + 8 <= w; x += 8) {
        rpp::vfloat8 s[3][3], a, g, b;
        for (int r = 0; r < 3; r++)
            for (int k = 0; k < 3; k++) s[r][k] = {_mm256_loadu_ps(rows[r] + x + k)};
        rpp::demosaic(
            s,
            [mask](rpp::vfloat8 p, rpp::vfloat8 q) {
                return rpp::vfloat8{_mm256_blendv_ps(q.v, p.v, mask)};
            },
            a, g, b);
        _mm256_storeu_ps(ownPlane + x, a.v);
        _mm256_storeu_ps(green + x, g.v);
        _mm256_storeu_ps(oppositePlane + x, b.v);
    }
    for (; x < w; x++) {
        float s[3][3];
        for (int r = 0; r < 3; r++)
            for (int k = 0; k < 3; k++) s[r][k] = rows[r][x + k];
        rpp::demosaic(
            s, [own, x](float p, float q) { return (x & 1) == own ? p : q; }, ownPlane[x], green[x],
            oppositePlane[x]);
    }
}

}  // namespace

template <typename T>
RppStatus bayer_to_rgb_host_tensor(T* srcPtr, RpptDescPtr srcDescPtr, T* dstPtr,
                                   RpptDescPtr dstDescPtr, RpptBayerPattern bayerPattern,
                                   RpptROIPtr roiTensorPtrSrc, RpptRoiType roiType,
                                   rpp::Handle& handle) {
    RPP_RETURN_IF_ERROR(rpp::bayer_check_rois(roiTensorPtrSrc, roiType, srcDescPtr->n,
                                              srcDescPtr->w, srcDescPtr->h));
    const rpp::BayerPhase phase = rpp::bayer_phase(bayerPattern);
    const rpp::PlaneSteps srcStep = rpp::plane_steps(srcDescPtr);
    const rpp::PlaneSteps dstStep = rpp::plane_steps(dstDescPtr);

    return rpp::for_each_image(
        handle, srcDescPtr, dstDescPtr, roiTensorPtrSrc, roiType,
        [&](int n, const RpptROI& roi, Rpp32u intraThreads) {
            const rpp::RoiXywh r{roi.xywhROI.xy.x, roi.xywhROI.xy.y, roi.xywhROI.roiWidth,
                                 roi.xywhROI.roiHeight};
            const T* src = srcPtr + n * srcDescPtr->strides.nStride + r.y0 * srcStep.h + r.x0;
            T* dst = dstPtr + n * dstDescPtr->strides.nStride;
            const int pitch = r.w + 2;

            // Each band keeps a ring of the three padded rows around the one it writes.
            rpp::for_each_band(r.h, intraThreads, [&](int y0, int y1) {
                std::vector<float> buffer(3 * pitch + 3 * r.w);
                float* ring[3] = {buffer.data(), buffer.data() + pitch, buffer.data() + 2 * pitch};
                float* out = buffer.data() + 3 * pitch;
                auto load = [&](int y, float* row) {
                    rpp::load_padded_row<rpp::BorderMode::Reflect101>(src, srcStep, 1, r, 1, y, row,
                                                                      0);
                };
                load(y0 - 1, ring[0]);
                load(y0, ring[1]);
                for (int y = y0; y < y1; y++) {
                    load(y + 1, ring[2]);
                    float* red = out;
                    float* blue = out + 2 * r.w;
                    demosaic_row({ring[0], ring[1], ring[2]}, r.w, phase.own_column(y),
                                 phase.red_row(y) ? red : blue, out + r.w,
                                 phase.red_row(y) ? blue : red);
                    rpp::store_row_planes(out, r.w, 3, r.w, dst + y * dstStep.h, dstStep);
                    float* oldest = ring[0];
                    ring[0] = ring[1];
                    ring[1] = ring[2];
                    ring[2] = oldest;
                }
            });
        });
}

template RppStatus bayer_to_rgb_host_tensor<Rpp8u>(Rpp8u*, RpptDescPtr, Rpp8u*, RpptDescPtr,
                                                   RpptBayerPattern, RpptROIPtr, RpptRoiType,
                                                   rpp::Handle&);
template RppStatus bayer_to_rgb_host_tensor<Rpp32f>(Rpp32f*, RpptDescPtr, Rpp32f*, RpptDescPtr,
                                                    RpptBayerPattern, RpptROIPtr, RpptRoiType,
                                                    rpp::Handle&);
template RppStatus bayer_to_rgb_host_tensor<Rpp16f>(Rpp16f*, RpptDescPtr, Rpp16f*, RpptDescPtr,
                                                    RpptBayerPattern, RpptROIPtr, RpptRoiType,
                                                    rpp::Handle&);
template RppStatus bayer_to_rgb_host_tensor<Rpp8s>(Rpp8s*, RpptDescPtr, Rpp8s*, RpptDescPtr,
                                                   RpptBayerPattern, RpptROIPtr, RpptRoiType,
                                                   rpp::Handle&);
