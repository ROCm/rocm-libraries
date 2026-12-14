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

#ifndef RPP_CPU_SAMPLER_HPP
#define RPP_CPU_SAMPLER_HPP

#include "rpp_cpu_float_rows.hpp"
#include "rpp_sampler_ops.hpp"

namespace rpp {

// Index of the texel at (fx, fy) in a plane of row pitch `pitch`, for one lane or eight.
inline int plane_index(float fx, float fy, int pitch) {
    return static_cast<int>(fy) * pitch + static_cast<int>(fx);
}
inline __m256i plane_index(vfloat8 fx, vfloat8 fy, int pitch) {
    return _mm256_add_epi32(_mm256_mullo_epi32(_mm256_cvttps_epi32(fy.v), _mm256_set1_epi32(pitch)),
                            _mm256_cvttps_epi32(fx.v));
}
inline float tap(const float* p, int i) {
    return p[i];
}
inline vfloat8 tap(const float* p, __m256i i) {
    return {_mm256_i32gather_ps(p, i, 4)};
}

// Calls out(c, value) for every channel of image, sampled at the ROI-local (sx, sy). The padding
// covers every clamped tap, so each is a plain load.
template <typename Interp, BorderMode B, typename V, typename Out>
void sample_padded(const PaddedPlanes<B>& image, V sx, V sy, const Out& out) {
    constexpr int K = Interp::kTaps;
    const RoiXywh& r = image.r;
    const AxisTaps<Interp, B, V> ax(sx, r.w), ay(sy, r.h);
    const auto i0 =
        plane_index(ax.first + float(image.pad), ay.first + float(image.pad), image.pitch);
    for (int c = 0; c < image.channels; c++) {
        const float* p = image.data.data() + c * image.planeSize;
        if constexpr (K == 1) {
            out(c, tap(p, i0));
        } else {
            V acc;
            for (int j = 0; j < K; j++) {
                const float* pj = p + j * image.pitch;
                V row = tap(pj, i0) * ax.w[0];
                for (int i = 1; i < K; i++) row = row + tap(pj + i, i0) * ax.w[i];
                acc = j == 0 ? row * ay.w[0] : acc + row * ay.w[j];
            }
            out(c, acc);
        }
    }
}

// Eight lanes of map, one lane at a time for a scalar map.
template <typename Map>
void map_lanes(const Map& map, int x, int y, vfloat8& sx, vfloat8& sy) {
    if constexpr (Map::kVector) {
        map(x, y, sx, sy);
    } else {
        alignas(32) float ax[8], ay[8];
        for (int l = 0; l < 8; l++) map(x + l, y, ax[l], ay[l]);
        sx = {_mm256_load_ps(ax)};
        sy = {_mm256_load_ps(ay)};
    }
}

// Samples one image at map(x, y) for every pixel of its ROI-sized output at the dst origin.
template <typename Interp, BorderMode B, typename T, typename Map>
void sampler_host_image(const T* src, RpptDescPtr srcDesc, T* dst, RpptDescPtr dstDesc, RoiXywh r,
                        const Map& map, Rpp32u intraThreads) {
    if (r.w <= 0 || r.h <= 0) return;
    const int channels = static_cast<int>(srcDesc->c);
    const PaddedPlanes<B> image(src, plane_steps(srcDesc), channels, r, Interp::kPad, intraThreads);
    const PlaneSteps d = plane_steps(dstDesc);
    const int rowPitch = (r.w + 7) & ~7;
    for_each_row_buffered(
        r.h, intraThreads, static_cast<std::size_t>(rowPitch) * channels, [&](int y, float* row) {
            int x = 0;
            for (; x + 8 <= r.w; x += 8) {
                vfloat8 sx, sy;
                map_lanes(map, x, y, sx, sy);
                sample_padded<Interp>(image, sx, sy, [&](int c, vfloat8 v) {
                    _mm256_storeu_ps(row + c * rowPitch + x, v.v);
                });
            }
            for (; x < r.w; x++) {
                float sx, sy;
                map(x, y, sx, sy);
                sample_padded<Interp>(image, sx, sy,
                                      [&](int c, float v) { row[c * rowPitch + x] = v; });
            }
            store_row_planes(row, rowPitch, channels, r.w, dst + y * d.h, d);
        });
}

// Samples every image b at the ROI-local source coordinates of makeMap(b, roi), with interpolation
// interp and border B. src and dst layouts may differ.
template <BorderMode B = BorderMode::Constant, typename T, typename MakeMap>
RppStatus sampler_host(T* src, RpptDescPtr srcDesc, T* dst, RpptDescPtr dstDesc,
                       RpptInterpolationType interp, RpptROIPtr roiTensor, RpptRoiType roiType,
                       Handle& handle, const MakeMap& makeMap) {
    return with_interp(interp, [&](auto policy) {
        using Interp = decltype(policy);
        return for_each_image(handle, srcDesc, dstDesc, roiTensor, roiType,
                              [&](int b, const RpptROI& roi, Rpp32u intraThreads) {
                                  const RoiXywh r{roi.xywhROI.xy.x, roi.xywhROI.xy.y,
                                                  roi.xywhROI.roiWidth, roi.xywhROI.roiHeight};
                                  sampler_host_image<Interp, B>(
                                      src + b * srcDesc->strides.nStride, srcDesc,
                                      dst + b * dstDesc->strides.nStride, dstDesc, r, makeMap(b, r),
                                      intraThreads);
                              });
    });
}

}  // namespace rpp

#endif  // RPP_CPU_SAMPLER_HPP
