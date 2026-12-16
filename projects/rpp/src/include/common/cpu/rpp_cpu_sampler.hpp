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
 * @file rpp_cpu_sampler.hpp
 * @brief HOST driver for inverse-mapped image transforms.
 *
 * Maps output pixels to source coordinates, resolves border indices and gathers source values
 * for interpolation across the image channels.
 */

#ifndef RPP_CPU_SAMPLER_HPP
#define RPP_CPU_SAMPLER_HPP

#include <cstdint>
#include <cstring>
#include <type_traits>

#include "rpp_cpu_float_rows.hpp"
#include "rpp_cpu_simd_math.hpp"
#include "rpp_sampler_ops.hpp"

namespace rpp {

inline vfloat8 wcos(vfloat8 x) {
    __m256 s, c;
    sincos_ps(x.v, &s, &c);
    return {c};
}

// Tap indices i along an axis of n texels, as border B resolves them into [0, n). The indices lie
// within [-kPad, n + kPad) of a folded coordinate, so two reflections reach the ROI. valid is
// all-ones where the tap reads the image; only the constant border clears it.
template <BorderMode B>
inline __m256i resolve_lanes(__m256i i, int n, __m256i& valid) {
    const __m256i nv = _mm256_set1_epi32(n), last = _mm256_set1_epi32(n - 1);
    valid = _mm256_set1_epi32(-1);
    if constexpr (B == BorderMode::Constant) {
        valid = _mm256_andnot_si256(_mm256_cmpgt_epi32(_mm256_setzero_si256(), i),
                                    _mm256_cmpgt_epi32(nv, i));
        return i;
    } else if constexpr (B != BorderMode::Replicate) {
        for (int pass = 0; pass < 2; pass++) {
            const __m256i low = _mm256_cmpgt_epi32(_mm256_setzero_si256(), i);
            const __m256i high = _mm256_cmpgt_epi32(i, last);
            __m256i lo, hi;
            if constexpr (B == BorderMode::Wrap) {
                lo = _mm256_add_epi32(i, nv);
                hi = _mm256_sub_epi32(i, nv);
            } else if constexpr (B == BorderMode::Reflect) {
                lo = _mm256_sub_epi32(_mm256_set1_epi32(-1), i);
                hi = _mm256_sub_epi32(_mm256_set1_epi32(2 * n - 1), i);
            } else {
                lo = _mm256_sub_epi32(_mm256_setzero_si256(), i);
                hi = _mm256_sub_epi32(_mm256_set1_epi32(2 * n - 2), i);
            }
            i = _mm256_blendv_epi8(_mm256_blendv_epi8(i, lo, low), hi, high);
        }
    }
    return _mm256_max_epi32(_mm256_min_epi32(i, last), _mm256_setzero_si256());
}

// Reads 8 texels of one image at element offsets off from img, as floats in the working range; a
// lane outside mask reads 0. Elements narrower than 4 bytes are gathered as 4-byte words from no
// further than lim, the last offset a word may start at, and shifted down.
template <typename T>
struct TexelGather {
    static constexpr int kSize = sizeof(T);
    static constexpr int kWordSlack = 4 / kSize - 1;  // elements a word reads past its first

    // Word lanes holding the element at off in their low bits.
    static __m256i words(const T* img, __m256i off, __m256i mask, __m256i lim) {
        const __m256i start = _mm256_min_epi32(off, lim);
        alignas(32) int o[8];
        _mm256_store_si256(reinterpret_cast<__m256i*>(o), _mm256_and_si256(start, mask));
        asm volatile("" : : "r"(o) : "memory");
        const auto word = [&](int l) {
            int w;
            std::memcpy(&w, img + o[l], 4);
            return w;
        };
        const __m256i w = _mm256_and_si256(_mm256_setr_epi32(word(0), word(1), word(2), word(3),
                                                             word(4), word(5), word(6), word(7)),
                                           mask);
        return _mm256_srlv_epi32(
            w, _mm256_slli_epi32(_mm256_sub_epi32(off, start), kSize == 1 ? 3 : 4));
    }

    // The low byte of each word lane in the working range.
    static vfloat8 byte_lanes(__m256i w, __m256i mask) {
        __m256i b = _mm256_and_si256(w, _mm256_set1_epi32(0xFF));
        if constexpr (std::is_same_v<T, Rpp8s>) b = _mm256_xor_si256(b, _mm256_set1_epi32(0x80));
        return {_mm256_and_ps(_mm256_cvtepi32_ps(b), _mm256_castsi256_ps(mask))};
    }

    // The element in the low bits of each word lane, as floats in the working range.
    static vfloat8 lanes(__m256i w, __m256i mask) {
        if constexpr (kSize == 2) {
            const __m256i h = _mm256_and_si256(w, _mm256_set1_epi32(0xFFFF));
            const __m256i p = _mm256_permute4x64_epi64(_mm256_packus_epi32(h, h), 0x08);
            return {_mm256_and_ps(_mm256_cvtph_ps(_mm256_castsi256_si128(p)),
                                  _mm256_castsi256_ps(mask))};
        } else {
            return byte_lanes(w, mask);
        }
    }

    static vfloat8 read(const T* img, __m256i off, __m256i mask, __m256i lim) {
        if constexpr (std::is_same_v<T, Rpp32f>) {
            alignas(32) int o[8];
            _mm256_store_si256(reinterpret_cast<__m256i*>(o), _mm256_and_si256(off, mask));
            asm volatile("" : : "r"(o) : "memory");
            const __m256 v = _mm256_setr_ps(img[o[0]], img[o[1]], img[o[2]], img[o[3]], img[o[4]],
                                            img[o[5]], img[o[6]], img[o[7]]);
            return {_mm256_and_ps(v, _mm256_castsi256_ps(mask))};
        } else {
            return lanes(words(img, off, mask, lim), mask);
        }
    }

    // Every channel of 8 texels at off, the offset of channel 0. A packed byte pixel comes in one
    // word.
    template <int C, bool Pkd3>
    static void read_pixels(const T* img, PlaneSteps s, __m256i off, __m256i mask, __m256i lim,
                            vfloat8 (&v)[C]) {
        if constexpr (Pkd3 && kSize == 1) {
            const __m256i w = words(img, off, mask, lim);
            v[0] = byte_lanes(w, mask);
            v[1] = byte_lanes(_mm256_srli_epi32(w, 8), mask);
            v[2] = byte_lanes(_mm256_srli_epi32(w, 16), mask);
        } else {
            for (int c = 0; c < C; c++)
                v[c] = read(img, _mm256_add_epi32(off, _mm256_set1_epi32(c * s.c)), mask, lim);
        }
    }
};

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

// The source of one image: its first element, steps, ROI and the last offset a gathered word may
// start at (negative when the image is smaller than one word).
template <typename T>
struct SamplerSource {
    const T* img;
    PlaneSteps s;
    int channels;
    RoiXywh r;
    int lim;

    // Calls out(c, value) for every channel of the sample at the ROI-local (sx, sy), one lane.
    template <typename Interp, BorderMode B, typename Out>
    void sample(float sx, float sy, const Out& out) const {
        constexpr int K = Interp::kTaps;
        const AxisTaps<Interp, B, float> ax(sx, r.w), ay(sy, r.h);
        for (int c = 0; c < channels; c++) {
            float acc = 0.0f;
            for (int j = 0; j < K; j++) {
                const int iy = resolve_index<B>(static_cast<int>(ay.first) + j, r.h);
                float row = 0.0f;
                for (int i = 0; i < K; i++) {
                    const int ix = resolve_index<B>(static_cast<int>(ax.first) + i, r.w);
                    const float t = (ix < 0 || iy < 0)
                                        ? 0.0f
                                        : HostPixelIO<T>::to_float(
                                              img[(r.y0 + iy) * s.h + (r.x0 + ix) * s.w + c * s.c]);
                    row = K == 1 ? t : row + t * ax.w[i];
                }
                acc = K == 1 ? row : acc + row * ay.w[j];
            }
            out(c, acc);
        }
    }

    // Element offset of the nearest texel to (sx, sy), and whether the border lets it be read.
    template <BorderMode B>
    bool nearest(float sx, float sy, int& off) const {
        const AxisTaps<NearestInterp, B, float> ax(sx, r.w), ay(sy, r.h);
        const int ix = resolve_index<B>(static_cast<int>(ax.first), r.w);
        const int iy = resolve_index<B>(static_cast<int>(ay.first), r.h);
        off = (r.y0 + iy) * s.h + (r.x0 + ix) * s.w;
        return ix >= 0 && iy >= 0;
    }

    // The same for eight lanes; ok is all-ones where the texel is read.
    template <BorderMode B>
    __m256i nearest(vfloat8 sx, vfloat8 sy, __m256i& ok) const {
        const AxisTaps<NearestInterp, B, vfloat8> ax(sx, r.w), ay(sy, r.h);
        __m256i vx, vy;
        const __m256i ix = resolve_lanes<B>(_mm256_cvttps_epi32(ax.first.v), r.w, vx);
        const __m256i iy = resolve_lanes<B>(_mm256_cvttps_epi32(ay.first.v), r.h, vy);
        ok = _mm256_and_si256(vx, vy);
        return _mm256_add_epi32(_mm256_mullo_epi32(_mm256_add_epi32(iy, _mm256_set1_epi32(r.y0)),
                                                   _mm256_set1_epi32(static_cast<int>(s.h))),
                                _mm256_mullo_epi32(_mm256_add_epi32(ix, _mm256_set1_epi32(r.x0)),
                                                   _mm256_set1_epi32(static_cast<int>(s.w))));
    }

    // The same for eight lanes of a C-channel image, gathered.
    template <typename Interp, BorderMode B, int C, bool Pkd3, typename Out>
    void sample(vfloat8 sx, vfloat8 sy, const Out& out) const {
        constexpr int K = Interp::kTaps;
        const AxisTaps<Interp, B, vfloat8> ax(sx, r.w), ay(sy, r.h);
        __m256i ox[K], oy[K], vx[K], vy[K];
        const __m256i fx = _mm256_cvttps_epi32(ax.first.v), fy = _mm256_cvttps_epi32(ay.first.v);
        for (int t = 0; t < K; t++) {
            const __m256i ix =
                resolve_lanes<B>(_mm256_add_epi32(fx, _mm256_set1_epi32(t)), r.w, vx[t]);
            const __m256i iy =
                resolve_lanes<B>(_mm256_add_epi32(fy, _mm256_set1_epi32(t)), r.h, vy[t]);
            ox[t] = _mm256_mullo_epi32(_mm256_add_epi32(ix, _mm256_set1_epi32(r.x0)),
                                       _mm256_set1_epi32(static_cast<int>(s.w)));
            oy[t] = _mm256_mullo_epi32(_mm256_add_epi32(iy, _mm256_set1_epi32(r.y0)),
                                       _mm256_set1_epi32(static_cast<int>(s.h)));
        }
        const __m256i lim8 = _mm256_set1_epi32(lim);
        vfloat8 acc[C], row[C], v[C];
        if constexpr (K == 2 && !Pkd3 && sizeof(T) < 4) {
            // Both x taps in one word when every lane's pair is adjacent and inside the image.
            const __m256i pair = _mm256_and_si256(
                _mm256_cmpeq_epi32(_mm256_sub_epi32(ox[1], ox[0]), _mm256_set1_epi32(1)),
                _mm256_and_si256(vx[0], vx[1]));
            if (_mm256_movemask_epi8(pair) == -1) {
                using G = TexelGather<T>;
                for (int j = 0; j < K; j++)
                    for (int c = 0; c < C; c++) {
                        const __m256i w =
                            G::words(img,
                                     _mm256_add_epi32(_mm256_add_epi32(oy[j], ox[0]),
                                                      _mm256_set1_epi32(static_cast<int>(c * s.c))),
                                     vy[j], lim8);
                        row[c] = G::lanes(w, vy[j]) * ax.w[0];
                        row[c] =
                            row[c] + G::lanes(_mm256_srli_epi32(w, 8 * sizeof(T)), vy[j]) * ax.w[1];
                        acc[c] = j == 0 ? row[c] * ay.w[0] : acc[c] + row[c] * ay.w[j];
                    }
                for (int c = 0; c < C; c++) out(c, acc[c]);
                return;
            }
        }
        for (int j = 0; j < K; j++)
            for (int i = 0; i < K; i++) {
                TexelGather<T>::template read_pixels<C, Pkd3>(
                    img, s, _mm256_add_epi32(oy[j], ox[i]), _mm256_and_si256(vx[i], vy[j]), lim8,
                    v);
                for (int c = 0; c < C; c++) {
                    if constexpr (K == 1) {
                        acc[c] = v[c];
                    } else {
                        row[c] = i == 0 ? v[c] * ax.w[0] : row[c] + v[c] * ax.w[i];
                        if (i == K - 1)
                            acc[c] = j == 0 ? row[c] * ay.w[0] : acc[c] + row[c] * ay.w[j];
                    }
                }
            }
        for (int c = 0; c < C; c++) out(c, acc[c]);
    }
};

// Stores 8 pixels of C bytes, channel c in byte c of each lane of w, at out: packed when Pkd, else
// one 8-byte run per channel, planeStep apart.
template <int C, bool Pkd>
inline void store_byte_pixels(std::uint8_t* out, std::ptrdiff_t planeStep, __m256i w) {
    if constexpr (Pkd) {
        const __m256i p = _mm256_permutevar8x32_epi32(
            _mm256_shuffle_epi8(
                w, _mm256_setr_epi8(0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, -1, -1, -1, -1, 0, 1, 2,
                                    4, 5, 6, 8, 9, 10, 12, 13, 14, -1, -1, -1, -1)),
            _mm256_setr_epi32(0, 1, 2, 4, 5, 6, 3, 7));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out), _mm256_castsi256_si128(p));
        _mm_storel_epi64(reinterpret_cast<__m128i*>(out + 16), _mm256_extracti128_si256(p, 1));
    } else {
        const __m256i p = _mm256_permutevar8x32_epi32(
            _mm256_shuffle_epi8(
                w, _mm256_setr_epi8(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15, 0, 4, 8,
                                    12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15)),
            _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
        const __m128i lo = _mm256_castsi256_si128(p);
        _mm_storel_epi64(reinterpret_cast<__m128i*>(out), lo);
        if constexpr (C == 3) {
            _mm_storel_epi64(reinterpret_cast<__m128i*>(out + planeStep),
                             _mm_unpackhi_epi64(lo, lo));
            _mm_storel_epi64(reinterpret_cast<__m128i*>(out + 2 * planeStep),
                             _mm256_extracti128_si256(p, 1));
        }
    }
}

// Nearest neighbour copies the source elements unchanged, since every type round-trips exactly
// through the working range. DstPkd: dst is packed 3-channel. Bytes are read one pixel per lane and
// stored 8 pixels at a time.
template <BorderMode B, int C, bool Pkd3, bool DstPkd, typename T, typename Map>
void nearest_host_image(const SamplerSource<T>& source, T* dst, PlaneSteps d, const Map& mapRef,
                        Rpp32u intraThreads) {
    const T fill = HostPixelIO<T>::from_float(0.0f);
    const std::ptrdiff_t sc = Pkd3 ? 1 : source.s.c, dc = DstPkd ? 1 : d.c, dw = DstPkd ? C : 1;
    // A packed byte pixel is read as one word from no later than lim and shifted down, so the
    // vector path needs the image to hold a word.
    constexpr bool kBytes = sizeof(T) == 1;
    const int vectorEnd = (kBytes && Pkd3 && source.lim < 0) ? 0 : source.r.w;
    for_each_row(source.r.h, intraThreads, [&](int y) {
        // Locals no store into dst can reach, so they stay in registers.
        const SamplerSource<T> src = source;
        const auto map = map_row(mapRef, y);
        const T* img = src.img;
        T* row = dst + y * d.h;
        const auto copy = [=](T* o, bool ok, int off) {
            for (int c = 0; c < C; c++) o[c * dc] = ok ? img[off + c * sc] : fill;
        };
        const int end = vectorEnd;
        int x = 0;
        for (; x + 8 <= end; x += 8) {
            vfloat8 sx, sy;
            map_lanes(map, x, y, sx, sy);
            __m256i ok;
            __m256i off = src.template nearest<B>(sx, sy, ok);
            alignas(32) int o8[8];
            if constexpr (kBytes) {
                const auto* bytes = reinterpret_cast<const std::uint8_t*>(img);
                __m256i shift = _mm256_setzero_si256();
                if constexpr (Pkd3) {
                    const __m256i start = _mm256_min_epi32(off, _mm256_set1_epi32(src.lim));
                    shift = _mm256_slli_epi32(_mm256_sub_epi32(off, start), 3);
                    off = start;
                }
                _mm256_store_si256(reinterpret_cast<__m256i*>(o8), _mm256_and_si256(off, ok));
                // Read back with plain loads; extracting lanes costs two uops each on Zen1.
                asm volatile("" : : "r"(o8) : "memory");
                if constexpr (!Pkd3 && !DstPkd) {
                    // Planar to planar: one 8-byte run per channel.
                    const __m128i okb =
                        _mm_packs_epi16(_mm_packs_epi32(_mm256_castsi256_si128(ok),
                                                        _mm256_extracti128_si256(ok, 1)),
                                        _mm_setzero_si128());
                    const __m128i fillb = _mm_set1_epi8(static_cast<char>(fill));
                    for (int c = 0; c < C; c++) {
                        const std::uint8_t* p = bytes + c * sc;
                        std::uint64_t v = 0;
                        for (int l = 0; l < 8; l++) v |= std::uint64_t{p[o8[l]]} << (8 * l);
                        const __m128i b = _mm_blendv_epi8(fillb, _mm_cvtsi64_si128(v), okb);
                        _mm_storel_epi64(reinterpret_cast<__m128i*>(row + x + c * dc), b);
                    }
                    continue;
                }
                const auto pixel = [&](int l) {
                    if constexpr (Pkd3) {
                        int w;
                        std::memcpy(&w, bytes + o8[l], 4);
                        return w;
                    } else {
                        int w = bytes[o8[l]];
                        for (int c = 1; c < C; c++) w |= bytes[o8[l] + c * sc] << (8 * c);
                        return w;
                    }
                };
                // Inserted rather than stored and reloaded, which would stall store forwarding.
                __m256i w = _mm256_setr_epi32(pixel(0), pixel(1), pixel(2), pixel(3), pixel(4),
                                              pixel(5), pixel(6), pixel(7));
                if constexpr (Pkd3) w = _mm256_srlv_epi32(w, shift);
                w = _mm256_blendv_epi8(_mm256_set1_epi8(static_cast<char>(fill)), w, ok);
                store_byte_pixels<C, DstPkd>(reinterpret_cast<std::uint8_t*>(row + x * dw), dc, w);
            } else {
                alignas(32) int ok8[8];
                _mm256_store_si256(reinterpret_cast<__m256i*>(o8), off);
                _mm256_store_si256(reinterpret_cast<__m256i*>(ok8), ok);
                for (int l = 0; l < 8; l++) copy(row + (x + l) * dw, ok8[l] != 0, o8[l]);
            }
        }
        for (; x < src.r.w; x++) {
            float sx, sy;
            map(x, y, sx, sy);
            int off;
            const bool ok = src.template nearest<B>(sx, sy, off);
            copy(row + x * dw, ok, off);
        }
    });
}

// Samples one image at map(x, y) for every pixel of its ROI-sized output at the dst origin.
template <typename Interp, BorderMode B, int C, bool Pkd3, typename T, typename Map>
void sampler_host_image(const SamplerSource<T>& src, T* dst, PlaneSteps d, const Map& map,
                        Rpp32u intraThreads) {
    const RoiXywh& r = src.r;
    const int rowPitch = (r.w + 7) & ~7;
    const int vectorEnd = src.lim < 0 ? 0 : r.w;
    for_each_row_buffered(r.h, intraThreads, static_cast<std::size_t>(rowPitch) * src.channels,
                          [&](int y, float* row) {
                              const auto rowMap = map_row(map, y);
                              int x = 0;
                              for (; x + 8 <= vectorEnd; x += 8) {
                                  vfloat8 sx, sy;
                                  map_lanes(rowMap, x, y, sx, sy);
                                  src.template sample<Interp, B, C, Pkd3>(
                                      sx, sy, [&](int c, vfloat8 v) {
                                          _mm256_storeu_ps(row + c * rowPitch + x, v.v);
                                      });
                              }
                              for (; x < r.w; x++) {
                                  float sx, sy;
                                  rowMap(x, y, sx, sy);
                                  src.template sample<Interp, B>(
                                      sx, sy, [&](int c, float v) { row[c * rowPitch + x] = v; });
                              }
                              store_row_planes(row, rowPitch, src.channels, r.w, dst + y * d.h, d);
                          });
}

// Samples every image b at the ROI-local source coordinates of makeMap(b, roi), with interpolation
// interp and border B. src and dst layouts may differ.
template <BorderMode B = BorderMode::Constant, typename T, typename MakeMap>
RppStatus sampler_host(T* src, RpptDescPtr srcDesc, T* dst, RpptDescPtr dstDesc,
                       RpptInterpolationType interp, RpptROIPtr roiTensor, RpptRoiType roiType,
                       Handle& handle, const MakeMap& makeMap) {
    const PlaneSteps s = plane_steps(srcDesc), d = plane_steps(dstDesc);
    const int channels = static_cast<int>(srcDesc->c);
    // The last element of an image, less the elements a gathered word reads past its first.
    const long last = (static_cast<long>(srcDesc->h) - 1) * s.h +
                      (static_cast<long>(srcDesc->w) - 1) * s.w + (channels - 1L) * s.c;
    const int lim = static_cast<int>(last - TexelGather<T>::kWordSlack);
    const auto run = [&](auto policy, auto c, auto pkd3) {
        using Interp = decltype(policy);
        return for_each_image(handle, srcDesc, dstDesc, roiTensor, roiType,
                              [&](int b, const RpptROI& roi, Rpp32u intraThreads) {
                                  const RoiXywh r{roi.xywhROI.xy.x, roi.xywhROI.xy.y,
                                                  roi.xywhROI.roiWidth, roi.xywhROI.roiHeight};
                                  if (r.w <= 0 || r.h <= 0) return;
                                  const SamplerSource<T> source{src + b * srcDesc->strides.nStride,
                                                                s, channels, r, lim};
                                  T* out = dst + b * dstDesc->strides.nStride;
                                  constexpr int C = decltype(c)::value;
                                  constexpr bool P = decltype(pkd3)::value;
                                  if constexpr (Interp::kTaps == 1) {
                                      if (C == 3 && is_pkd3(d, C))
                                          nearest_host_image<B, C, P, C == 3>(
                                              source, out, d, makeMap(b, r), intraThreads);
                                      else
                                          nearest_host_image<B, C, P, false>(
                                              source, out, d, makeMap(b, r), intraThreads);
                                  } else {
                                      sampler_host_image<Interp, B, C, P>(
                                          source, out, d, makeMap(b, r), intraThreads);
                                  }
                              });
    };
    if (channels != 1 && channels != 3) return RPP_ERROR_NOT_IMPLEMENTED;
    return with_interp(interp, [&](auto policy) {
        using One = std::integral_constant<int, 1>;
        using Three = std::integral_constant<int, 3>;
        if (channels == 1) return run(policy, One{}, std::false_type{});
        if (is_pkd3(s, channels)) return run(policy, Three{}, std::true_type{});
        return run(policy, Three{}, std::false_type{});
    });
}

}  // namespace rpp

#endif  // RPP_CPU_SAMPLER_HPP
