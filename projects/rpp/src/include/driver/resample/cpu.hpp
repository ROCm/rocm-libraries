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

/**
 * @file cpu.hpp
 * @brief HOST driver for separable resampling.
 *
 * Filters source rows along x into a ring of float rows, then filters those along y into each
 * output row. The taps come from tables, so the driver knows nothing of interpolation or borders.
 */

#ifndef RPP_DRIVER_RESAMPLE_CPU_HPP
#define RPP_DRIVER_RESAMPLE_CPU_HPP

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>

#include "driver/core/cpu/float_rows.hpp"
#include "driver/core/cpu/texel_gather.hpp"
#include "driver/resample/cpu_axis_taps.hpp"

namespace rpp {

/**
 * @brief Default tuning of the HOST resample driver (resample_host). Override it by specializing
 * HostResampleSchedule.
 *
 * Settings:
 * - kGatherRatio: when to gather single texels instead of converting whole source rows.
 */
struct HostResampleDefaultSchedule {
    /**
     * @brief Gather only the texels the taps read once the ROI is at least this many times wider
     * than all the taps of an output row together.
     */
    static constexpr int kGatherRatio = 3;
};

/**
 * @brief Schedule resample_host uses with tap table builder MakeTaps.
 *
 * To override, specialize in the operator's kernel file, derive from HostResampleDefaultSchedule and
 * redeclare kGatherRatio.
 *
 * @tparam MakeTaps The executor's table builder.
 */
template <typename MakeTaps>
struct HostResampleSchedule : HostResampleDefaultSchedule {};

// Eight outputs' texels at p + o[0..7], N consecutive ones each: v[t] holds texel t of each.
inline void load_taps4(const float* p, const int* o, __m256 (&v)[4]) {
    __m256 r[4];
    for (int i = 0; i < 4; i++)
        r[i] = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_loadu_ps(p + o[i])),
                                    _mm_loadu_ps(p + o[i + 4]), 1);
    const __m256 a = _mm256_unpacklo_ps(r[0], r[1]), b = _mm256_unpackhi_ps(r[0], r[1]);
    const __m256 c = _mm256_unpacklo_ps(r[2], r[3]), d = _mm256_unpackhi_ps(r[2], r[3]);
    v[0] = _mm256_shuffle_ps(a, c, 0x44);
    v[1] = _mm256_shuffle_ps(a, c, 0xEE);
    v[2] = _mm256_shuffle_ps(b, d, 0x44);
    v[3] = _mm256_shuffle_ps(b, d, 0xEE);
}
inline void load_taps2(const float* p, const int* o, __m256 (&v)[2]) {
    const auto pair = [&](int i, int j) {
        return _mm_loadh_pi(_mm_castpd_ps(_mm_load_sd(reinterpret_cast<const double*>(p + o[i]))),
                            reinterpret_cast<const __m64*>(p + o[j]));
    };
    const __m256 a = _mm256_insertf128_ps(_mm256_castps128_ps256(pair(0, 1)), pair(4, 5), 1);
    const __m256 b = _mm256_insertf128_ps(_mm256_castps128_ps256(pair(2, 3)), pair(6, 7), 1);
    v[0] = _mm256_shuffle_ps(a, b, 0x88);
    v[1] = _mm256_shuffle_ps(a, b, 0xDD);
}
inline __m256 load_taps1(const float* p, const int* o) {
    return _mm256_setr_ps(p[o[0]], p[o[1]], p[o[2]], p[o[3]], p[o[4]], p[o[5]], p[o[6]], p[o[7]]);
}

// Filters one float row along x. K > 0 fixes the tap count at compile time.
template <int K>
void filter_row_x(const AxisTaps8& x, const float* in, float* out) {
    const int taps = K > 0 ? K : x.taps, n = x.padded();
    const int* first = x.first.data();
    const float* w = x.weights.data();
    for (int i = 0; i < n; i += 8, first += 8, w += 8 * taps) {
        __m256 acc = _mm256_setzero_ps();
        int t = 0;
        for (; t + 4 <= taps; t += 4) {
            __m256 v[4];
            load_taps4(in + t, first, v);
            for (int j = 0; j < 4; j++)
                acc = _mm256_fmadd_ps(v[j], _mm256_loadu_ps(w + 8 * (t + j)), acc);
        }
        if (t + 2 <= taps) {
            __m256 v[2];
            load_taps2(in + t, first, v);
            for (int j = 0; j < 2; j++)
                acc = _mm256_fmadd_ps(v[j], _mm256_loadu_ps(w + 8 * (t + j)), acc);
            t += 2;
        }
        if (t < taps)
            acc = _mm256_fmadd_ps(load_taps1(in + t, first), _mm256_loadu_ps(w + 8 * t), acc);
        _mm256_storeu_ps(out + i, acc);
    }
}

// Combines rows[0..taps) into n floats, a multiple of 8, passing each through value for channel c.
template <int K, typename Value>
void filter_row_y(const float* const* rows, const float* w, int taps, int n, const Value& value,
                  int c, float* out) {
    if constexpr (K > 0) taps = K;
    for (int x = 0; x < n; x += 8) {
        __m256 acc = _mm256_mul_ps(_mm256_loadu_ps(rows[0] + x), _mm256_set1_ps(w[0]));
        for (int t = 1; t < taps; t++)
            acc = _mm256_fmadd_ps(_mm256_loadu_ps(rows[t] + x), _mm256_set1_ps(w[t]), acc);
        _mm256_storeu_ps(out + x, value(vfloat8{acc}, c).v);
    }
}

// Calls fn(std::integral_constant<int, K>{}) with K the tap count where that is worth unrolling,
// else 0.
template <typename Fn>
void with_taps(int taps, const Fn& fn) {
    if (taps == 1) return fn(std::integral_constant<int, 1>{});
    if (taps == 2) return fn(std::integral_constant<int, 2>{});
    if (taps == 4) return fn(std::integral_constant<int, 4>{});
    return fn(std::integral_constant<int, 0>{});
}

// Filters row `in` of a width-pixel ROI along x straight from its stored type, reading only the
// texels the taps name.
template <int C, bool Pkd3, typename S>
void gather_row_x(const AxisTaps8& x, const S* in, PlaneSteps s, int width, float* out,
                  std::ptrdiff_t pitch) {
    using G = TexelGather<S>;
    // One word holds several neighbouring taps of a planar row of narrow elements.
    constexpr int kTapsPerWord = Pkd3 || C > 1 ? 1 : 4 / sizeof(S);
    const __m256i all = _mm256_set1_epi32(-1), step = _mm256_set1_epi32(static_cast<int>(s.w));
    const __m256i lim = _mm256_set1_epi32(width * (Pkd3 ? 3 : 1) - 1 - G::kWordSlack);
    const float* w = x.weights.data();
    for (int i = 0; i < x.padded(); i += 8, w += 8 * x.taps) {
        const __m256i first =
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x.first.data() + i));
        vfloat8 acc[C];
        const auto add = [&](int t, const vfloat8(&v)[C]) {
            const vfloat8 wt{_mm256_loadu_ps(w + 8 * t)};
            for (int c = 0; c < C; c++) acc[c] = t == 0 ? v[c] * wt : acc[c] + v[c] * wt;
        };
        for (int t = 0; t < x.taps; t += kTapsPerWord) {
            const __m256i off =
                _mm256_mullo_epi32(_mm256_add_epi32(first, _mm256_set1_epi32(t)), step);
            if constexpr (kTapsPerWord > 1) {
                const __m256i word = G::words(in, off, all, lim);
                for (int j = 0; j < kTapsPerWord && t + j < x.taps; j++)
                    add(t + j, {G::lanes(_mm256_srli_epi32(word, 8 * sizeof(S) * j), all)});
            } else {
                vfloat8 v[C];
                G::template read_pixels<C, Pkd3>(in, s, off, all, lim, v);
                add(t, v);
            }
        }
        for (int c = 0; c < C; c++) _mm256_storeu_ps(out + c * pitch + i, acc[c].v);
    }
}

// Copies the bytes of a row just written, for an output row that repeats it.
template <typename D>
void repeat_row(const D* from, D* to, PlaneSteps d, int channels, int w) {
    if (d.w == 1)
        for (int c = 0; c < channels; c++) std::memcpy(to + c * d.c, from + c * d.c, w * sizeof(D));
    else
        std::memcpy(to, from, static_cast<std::size_t>(w) * channels * sizeof(D));
}

// Resamples one image. Each thread takes a band of output rows and keeps the source rows it has
// filtered along x in a ring, so a row that several output rows read is filtered once.
template <typename S, typename D, typename Value>
void resample_image(const S* roiSrc, PlaneSteps s, D* dst, PlaneSteps d, int channels, int width,
                    const ImageTaps& taps, const Value& value, bool gather, Rpp32u threads) {
    const AxisTaps8 &x = taps.x, &y = taps.y;
    // A planar float row is already what the x filter reads.
    const bool direct = std::is_same_v<S, float> && s.w == 1;
    const int pitch = x.padded(), rowPitch = gather || direct ? 0 : width;
    const std::ptrdiff_t slot = static_cast<std::ptrdiff_t>(pitch) * channels;
    const auto filter = [&](const S* row, float* converted, float* out) {
        if (direct || !gather) {
            const float* planes = converted;
            std::ptrdiff_t step = rowPitch;
            if constexpr (std::is_same_v<S, float>)
                if (direct) planes = row, step = s.c;
            if (!direct) load_row_planes(row, s, channels, width, converted, rowPitch);
            with_taps(x.taps, [&](auto K) {
                for (int c = 0; c < channels; c++)
                    filter_row_x<K>(x, planes + c * step, out + c * pitch);
            });
        } else if (is_pkd3(s, channels)) {
            gather_row_x<3, true>(x, row, s, width, out, pitch);
        } else {
            for (int c = 0; c < channels; c++)
                gather_row_x<1, false>(x, row + c * s.c, s, width, out + c * pitch, pitch);
        }
    };
    for_each_band(y.size, threads, [&](int y0, int y1) {
        std::vector<float> buffer(static_cast<std::size_t>(rowPitch) * channels +
                                  slot * (y.taps + 1));
        std::vector<int> held(y.taps, -1);  // the source row in each ring slot
        std::vector<float> w(y.taps);
        std::vector<const float*> rows(y.taps);
        float* in = buffer.data();
        float* ring = in + static_cast<std::ptrdiff_t>(rowPitch) * channels;
        float* out = ring + slot * y.taps;
        for (int j = y0; j < y1; j++) {
            D* dstRow = dst + j * d.h;
            if (j > y0 && y.same(j, j - 1)) {
                repeat_row(dstRow - d.h, dstRow, d, channels, x.size);
                continue;
            }
            for (int t = 0; t < y.taps; t++) {
                const int row = y.first[j] + t, k = row % y.taps;
                w[t] = y.weight(j, t);
                rows[t] = ring + k * slot;
                if (held[k] == row || w[t] == 0.0f) continue;
                held[k] = row;
                filter(roiSrc + row * s.h, in, ring + k * slot);
            }
            with_taps(y.taps, [&](auto K) {
                for (int c = 0; c < channels; c++) {
                    filter_row_y<K>(rows.data(), w.data(), y.taps, pitch, value, c,
                                    out + c * pitch);
                    for (auto& r : rows) r += pitch;
                }
            });
            store_row_planes<D, !StoresUnclamped<Value>::value>(out, pitch, channels, x.size,
                                                               dstRow, d);
        }
    });
}

// Copies elements first[0..n) of a row. The steps are compile-time where that helps, and __restrict
// keeps a byte store from forcing `first` to be reloaded.
template <typename T>
void pick_plane(const T* __restrict in, std::ptrdiff_t inStep, T* __restrict out,
                std::ptrdiff_t outStep, const int* __restrict first, int n) {
    if (inStep == 1 && outStep == 1)
        for (int i = 0; i < n; i++) out[i] = in[first[i]];
    else
        for (int i = 0; i < n; i++) out[i * outStep] = in[first[i] * inStep];
}

// Copies packed 3-byte pixels first[0..n) of a row, four at a time where neither the 4-byte loads
// nor the 16-byte store leaves the row. `first` is monotonic.
template <typename T>
void pick_pixels3(const T* in, T* out, const int* first, int n, int width) {
    static_assert(sizeof(T) == 1);
    const __m128i pack = _mm_setr_epi8(0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, -1, -1, -1, -1);
    const auto word = [&](int i) {
        int v;
        std::memcpy(&v, in + 3 * first[i], 4);
        return v;
    };
    for (int i = 0; i < n;) {
        if (i + 6 <= n && std::max(first[i], first[i + 3]) < width - 1) {
            const __m128i px = _mm_setr_epi32(word(i), word(i + 1), word(i + 2), word(i + 3));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(out + 3 * i), _mm_shuffle_epi8(px, pack));
            i += 4;
        } else {
            std::memcpy(out + 3 * i, in + 3 * first[i], 3);
            i++;
        }
    }
}

// Copies the one texel each output pixel reads, unconverted.
template <typename T>
void pick_image(const T* roiSrc, PlaneSteps s, T* dst, PlaneSteps d, int channels, int width,
                const ImageTaps& taps, Rpp32u threads) {
    const int n = taps.x.size;
    const int* first = taps.x.first.data();
    const bool bytes3 = sizeof(T) == 1 && is_pkd3(s, channels) && is_pkd3(d, channels);
    for_each_band(taps.y.size, threads, [&](int y0, int y1) {
        for (int j = y0; j < y1; j++) {
            const T* in = roiSrc + taps.y.first[j] * s.h;
            T* out = dst + j * d.h;
            if (j > y0 && taps.y.first[j] == taps.y.first[j - 1]) {
                repeat_row(out - d.h, out, d, channels, n);
                continue;
            }
            if (bytes3) {
                if constexpr (sizeof(T) == 1) pick_pixels3(in, out, first, n, width);
            } else {
                for (int c = 0; c < channels; c++)
                    pick_plane(in + c * s.c, s.w, out + c * d.c, d.w, first, n);
            }
        }
    });
}

// Resamples the ROI of every image b with the tables makeTaps(b, roi) and passes each channel, in
// the source's working range, through makeValue(b). The tables also give the output size. The
// result is written at the dst origin; src and dst layouts and types may differ.
template <typename S, typename D, typename MakeTaps, typename MakeValue>
RppStatus resample_host(S* src, RpptDescPtr srcDesc, D* dst, RpptDescPtr dstDesc,
                        RpptROIPtr roiTensor, RpptRoiType roiType, Handle& handle,
                        const MakeTaps& makeTaps, const MakeValue& makeValue) {
    using Schedule = HostResampleSchedule<MakeTaps>;
    const PlaneSteps s = plane_steps(srcDesc), d = plane_steps(dstDesc);
    const int channels = static_cast<int>(srcDesc->c);
    return for_each_image(
        handle, srcDesc, dstDesc, roiTensor, roiType, [&](int b, const RpptROI& roi, Rpp32u) {
            const RoiXywh r{roi.xywhROI.xy.x, roi.xywhROI.xy.y, roi.xywhROI.roiWidth,
                            roi.xywhROI.roiHeight};
            if (r.w <= 0 || r.h <= 0) return;
            const ImageTaps taps = makeTaps(b, r);
            if (taps.x.size <= 0 || taps.y.size <= 0) return;
            const Rpp32u threads = get_intra_image_threads(handle, dstDesc->n, taps.y.size);
            const S* roiSrc = src + b * srcDesc->strides.nStride + r.y0 * s.h + r.x0 * s.w;
            D* out = dst + b * dstDesc->strides.nStride;
            const auto value = makeValue(b);
            if constexpr (std::is_same_v<S, D> &&
                          ReturnsInputUnchanged<std::decay_t<decltype(value)>>::value) {
                if (taps.x.picks() && taps.y.picks())
                    return pick_image(roiSrc, s, out, d, channels, r.w, taps, threads);
            }
            const bool gather = r.w >= Schedule::kGatherRatio * taps.x.padded() * taps.x.taps;
            resample_image(roiSrc, s, out, d, channels, r.w, taps, value, gather, threads);
        });
}

}  // namespace rpp

#endif  // RPP_DRIVER_RESAMPLE_CPU_HPP
