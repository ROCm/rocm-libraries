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
 * @brief HOST driver for neighbourhood filters.
 *
 * Keeps padded rows in a rolling buffer for each band of output rows. Evaluates a full window
 * or runs horizontal and vertical passes for separable filters.
 */

#ifndef RPP_DRIVER_STENCIL_CPU_HPP
#define RPP_DRIVER_STENCIL_CPU_HPP

#include <cstring>
#include <type_traits>
#include <vector>

#include "driver/core/cpu/float_rows.hpp"
#include "driver/stencil/ops.hpp"

namespace rpp {

// 32 bytes compared as unsigned.
struct vbyte32 {
    __m256i v;
};
inline vbyte32 wmin(vbyte32 a, vbyte32 b) {
    return {_mm256_min_epu8(a.v, b.v)};
}
inline vbyte32 wmax(vbyte32 a, vbyte32 b) {
    return {_mm256_max_epu8(a.v, b.v)};
}

/**
 * @brief Default tuning of the HOST stencil driver (stencil_host). Override it by specializing
 * HostStencilSchedule.
 *
 * Settings:
 * - kByteRows: run U8/I8 on rows of bytes instead of float rows.
 */
struct HostStencilDefaultSchedule {
    /**
     * @brief U8 and I8 run on rows of bytes, 32 pixels per step, instead of float rows. Other
     * types ignore it.
     * @note Only for ops exact on bytes in the working range (order statistics).
     */
    static constexpr bool kByteRows = false;
};

/**
 * @brief Schedule stencil_host uses for op Op on element type T.
 *
 * To override, specialize in the operator's kernel file, derive from HostStencilDefaultSchedule and
 * redeclare kByteRows.
 *
 * @tparam Op The window or separable op.
 * @tparam T  Element type of the tensor.
 */
template <typename Op, typename T>
struct HostStencilSchedule : HostStencilDefaultSchedule {};

// V lanes (float, vfloat8 or vbyte32) from row elements E at p.
template <typename V, typename E>
V load_lanes(const E* p) {
    if constexpr (std::is_same_v<V, float>)
        return static_cast<float>(*p);
    else if constexpr (std::is_same_v<V, vfloat8>)
        return {_mm256_loadu_ps(p)};
    else
        return {_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p))};
}
inline void store_lanes(float* p, float v) {
    *p = v;
}
inline void store_lanes(Rpp8u* p, float v) {
    *p = static_cast<Rpp8u>(v);
}
inline void store_lanes(float* p, vfloat8 v) {
    _mm256_storeu_ps(p, v.v);
}
inline void store_lanes(Rpp8u* p, vbyte32 v) {
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(p), v.v);
}

// Rows of float planes in the working range, each padded by `pad` with the nearest ROI pixel.
template <typename T>
struct FloatRows {
    using E = float;
    using V = vfloat8;
    static void load(const T* roiSrc, PlaneSteps s, int channels, RoiXywh r, int pad, int y,
                     float* row, std::ptrdiff_t pitch) {
        load_padded_row<BorderMode::Replicate>(roiSrc, s, channels, r, pad, y, row, pitch);
    }
    static void store(const float* row, std::ptrdiff_t pitch, int channels, int w, T* out,
                      PlaneSteps d) {
        store_row_planes(row, pitch, channels, w, out, d);
    }
};

// Rows of byte planes in unsigned order (I8 with the sign bit flipped, which is its working
// range), each padded by `pad` with the nearest ROI pixel.
template <typename T>
struct ByteRows {
    using E = Rpp8u;
    using V = vbyte32;
    static constexpr Rpp8u kFlip = std::is_same_v<T, Rpp8s> ? 0x80 : 0;
    static constexpr int kSpill = 4;  // the 96-byte PKD3 helpers touch bytes 96-99

    static void load(const T* roiSrc, PlaneSteps s, int channels, RoiXywh r, int pad, int y,
                     Rpp8u* row, std::ptrdiff_t pitch) {
        const Rpp8u* in =
            reinterpret_cast<const Rpp8u*>(roiSrc) +
            static_cast<std::ptrdiff_t>(resolve_index<BorderMode::Replicate>(y, r.h)) * s.h;
        int x = 0;
        if (is_pkd3(s, channels)) {
            for (; 3 * (x + 32) + kSpill <= 3 * r.w; x += 32) {
                __m256i p[3];
                rpp_load96_u8pkd3_to_u8pln3(const_cast<Rpp8u*>(in + 3 * x), p);
                for (int c = 0; c < 3; c++)
                    store_lanes(row + c * pitch + pad + x, flip(vbyte32{p[c]}));
            }
        } else if (s.w == 1) {
            for (int c = 0; c < channels; c++) flip_copy(row + c * pitch + pad, in + c * s.c, r.w);
            x = r.w;
        }
        for (; x < r.w; x++)
            for (int c = 0; c < channels; c++)
                row[c * pitch + pad + x] = in[x * s.w + c * s.c] ^ kFlip;
        for (int c = 0; c < channels; c++) {
            Rpp8u* rc = row + c * pitch + pad;
            for (int i = 1; i <= pad; i++) {
                rc[-i] = rc[0];
                rc[r.w - 1 + i] = rc[r.w - 1];
            }
        }
    }

    static void store(const Rpp8u* row, std::ptrdiff_t pitch, int channels, int w, T* out,
                      PlaneSteps d) {
        Rpp8u* o = reinterpret_cast<Rpp8u*>(out);
        int x = 0;
        if (is_pkd3(d, channels)) {
            for (; 3 * (x + 32) + kSpill <= 3 * w; x += 32) {
                __m256i p[3];
                for (int c = 0; c < 3; c++) p[c] = flip(load_lanes<vbyte32>(row + c * pitch + x)).v;
                rpp_store96_u8pln3_to_u8pkd3(o + 3 * x, p);
            }
        } else if (d.w == 1) {
            for (int c = 0; c < channels; c++) flip_copy(o + c * d.c, row + c * pitch, w);
            return;
        }
        for (; x < w; x++)
            for (int c = 0; c < channels; c++) o[x * d.w + c * d.c] = row[c * pitch + x] ^ kFlip;
    }

    static vbyte32 flip(vbyte32 v) {
        if constexpr (kFlip == 0) return v;
        return {_mm256_xor_si256(v.v, _mm256_set1_epi8(static_cast<char>(0x80)))};
    }
    static void flip_copy(Rpp8u* dst, const Rpp8u* src, int n) {
        if constexpr (kFlip == 0) {
            std::memcpy(dst, src, n);
        } else {
            int x = 0;
            for (; x + 32 <= n; x += 32) store_lanes(dst + x, flip(load_lanes<vbyte32>(src + x)));
            for (; x < n; x++) dst[x] = src[x] ^ kFlip;
        }
    }
};

template <typename T, typename Op>
using StencilRows = std::conditional_t<sizeof(T) == 1 && HostStencilSchedule<Op, T>::kByteRows,
                                       ByteRows<T>, FloatRows<T>>;

// A ring of rows of planes, one slot per ROI-local row y modulo the slot count; each slot holds
// `channels` planes of `pitch` elements.
template <typename E>
struct RowRing {
    E* data;
    int slots, channels, pitch;
    E* slot(int y) const {
        return data + static_cast<std::ptrdiff_t>((y % slots + slots) % slots) * channels * pitch;
    }
};

// The window at column x of K rows: one output pixel (V float) or a vector of them.
template <typename V, int K, typename E>
struct HostWindow {
    static constexpr int kSize = K;
    const E* const* rows;
    int x;
    V operator()(int i, int j) const {
        return load_lanes<V>(rows[i] + x + j);
    }
};

// Folds op over taps[t] + x for t in [0, n); N > 0 fixes n at compile time.
template <typename V, int N, typename Op, typename E>
V reduce_taps(const Op& op, const E* const* taps, int n, int x) {
    if constexpr (N > 0) n = N;
    V acc = op.first(load_lanes<V>(taps[0] + x), 0);
    for (int t = 1; t < n; t++) acc = op.step(acc, load_lanes<V>(taps[t] + x), t);
    return acc;
}

// Calls fn(x, vector) over [0, w) in steps of V's lanes, then fn(x, scalar) for the tail.
template <typename V, typename Fn>
void for_each_lane_step(int w, const Fn& fn) {
    constexpr int kLanes = sizeof(V) / (std::is_same_v<V, vbyte32> ? 1 : 4);
    int x = 0;
    for (; x + kLanes <= w; x += kLanes) fn(x, V{});
    for (; x < w; x++) fn(x, 0.0f);
}

// Runs a separable op over one image's ROI band by band: each input row, padded by k/2 with the
// nearest ROI pixel, is reduced along x into a ring of k rows, and each output row reduces k of
// those along y. N > 0 fixes k at compile time. The result is written at the dst origin.
template <int N, typename T, typename Op>
void stencil_separable_image(const T* src, PlaneSteps s, T* dst, PlaneSteps d, int channels,
                             RoiXywh r, const Op& op, Rpp32u threads) {
    using Rows = StencilRows<T, Op>;
    using E = typename Rows::E;
    const int k = op.k, half = k / 2, pitch = r.w + 2 * half, rowPitch = (r.w + 31) & ~31;
    const T* roiSrc = src + r.y0 * s.h + r.x0 * s.w;
    for_each_band(r.h, threads, [&](int y0, int y1) {
        std::vector<E> buffer(static_cast<std::size_t>(pitch + (k + 1) * rowPitch) * channels);
        std::vector<const E*> taps(k);
        E* in = buffer.data();
        const RowRing<E> ring{in + pitch * channels, k, channels, rowPitch};
        E* out = ring.data + static_cast<std::ptrdiff_t>(k) * rowPitch * channels;
        const auto load = [&](int y) {
            Rows::load(roiSrc, s, channels, r, half, y, in, pitch);
            for (int c = 0; c < channels; c++) {
                E* h = ring.slot(y) + c * rowPitch;
                for (int j = 0; j < k; j++) taps[j] = in + c * pitch + j;
                for_each_lane_step<typename Rows::V>(r.w, [&](int x, auto v) {
                    store_lanes(h + x, reduce_taps<decltype(v), N>(op, taps.data(), k, x));
                });
            }
        };
        for (int y = y0 - half; y < y0 + half; y++) load(y);
        for (int y = y0; y < y1; y++) {
            load(y + half);
            for (int c = 0; c < channels; c++) {
                for (int i = 0; i < k; i++) taps[i] = ring.slot(y - half + i) + c * rowPitch;
                E* o = out + c * rowPitch;
                for_each_lane_step<typename Rows::V>(r.w, [&](int x, auto v) {
                    store_lanes(o + x,
                                op.finish(reduce_taps<decltype(v), N>(op, taps.data(), k, x)));
                });
            }
            Rows::store(out, rowPitch, channels, r.w, dst + y * d.h, d);
        }
    });
}

// Runs a KxK window op over one image's ROI band by band, from a ring of K input rows padded by
// K/2 with the nearest ROI pixel. The result is written at the dst origin.
template <int K, typename T, typename Op>
void stencil_window_image(const T* src, PlaneSteps s, T* dst, PlaneSteps d, int channels, RoiXywh r,
                          const Op& op, Rpp32u threads) {
    using Rows = StencilRows<T, Op>;
    using E = typename Rows::E;
    constexpr int half = K / 2;
    const int pitch = r.w + 2 * half, rowPitch = (r.w + 31) & ~31;
    const T* roiSrc = src + r.y0 * s.h + r.x0 * s.w;
    for_each_band(r.h, threads, [&](int y0, int y1) {
        std::vector<E> buffer(static_cast<std::size_t>(K * pitch + rowPitch) * channels);
        const RowRing<E> ring{buffer.data(), K, channels, pitch};
        E* out = buffer.data() + static_cast<std::ptrdiff_t>(K) * pitch * channels;
        for (int y = y0 - half; y < y0 + half; y++)
            Rows::load(roiSrc, s, channels, r, half, y, ring.slot(y), pitch);
        for (int y = y0; y < y1; y++) {
            Rows::load(roiSrc, s, channels, r, half, y + half, ring.slot(y + half), pitch);
            for (int c = 0; c < channels; c++) {
                const E* rows[K];
                for (int i = 0; i < K; i++) rows[i] = ring.slot(y - half + i) + c * pitch;
                E* o = out + c * rowPitch;
                for_each_lane_step<typename Rows::V>(r.w, [&](int x, auto v) {
                    store_lanes(o + x, op(HostWindow<decltype(v), K, E>{rows, x}));
                });
            }
            Rows::store(out, rowPitch, channels, r.w, dst + y * d.h, d);
        }
    });
}

// Applies makeOp(b), a KxK op, over the ROI of every image b, reading neighbours clamped to the
// ROI. The result is written at the dst origin; src and dst layouts may differ. Window ops take k
// in 3/5/7/9.
template <typename T, typename MakeOp>
RppStatus stencil_host(T* src, RpptDescPtr srcDesc, T* dst, RpptDescPtr dstDesc, int k,
                       RpptROIPtr roiTensor, RpptRoiType roiType, Handle& handle,
                       const MakeOp& makeOp) {
    using Op = std::decay_t<decltype(makeOp(0))>;
    const PlaneSteps s = plane_steps(srcDesc), d = plane_steps(dstDesc);
    const int channels = static_cast<int>(srcDesc->c);
    const auto run = [&](auto image) {
        return for_each_image(handle, srcDesc, dstDesc, roiTensor, roiType,
                              [&](int b, const RpptROI& roi, Rpp32u threads) {
                                  const RoiXywh r{roi.xywhROI.xy.x, roi.xywhROI.xy.y,
                                                  roi.xywhROI.roiWidth, roi.xywhROI.roiHeight};
                                  if (r.w <= 0 || r.h <= 0) return;
                                  image(src + b * srcDesc->strides.nStride,
                                        dst + b * dstDesc->strides.nStride, r, makeOp(b), threads);
                              });
    };
    const bool fixed = k == 3 || k == 5 || k == 7 || k == 9;
    if constexpr (is_separable<Op>::value) {
        if (!fixed)
            return run([&](const T* in, T* out, RoiXywh r, const Op& op, Rpp32u threads) {
                stencil_separable_image<0>(in, s, out, d, channels, r, op, threads);
            });
        return with_kernel_size(k, [&](auto K) {
            return run([&](const T* in, T* out, RoiXywh r, const Op& op, Rpp32u threads) {
                stencil_separable_image<K>(in, s, out, d, channels, r, op, threads);
            });
        });
    } else {
        if (!fixed) return RPP_ERROR_NOT_IMPLEMENTED;
        return with_kernel_size(k, [&](auto K) {
            return run([&](const T* in, T* out, RoiXywh r, const Op& op, Rpp32u threads) {
                stencil_window_image<K>(in, s, out, d, channels, r, op, threads);
            });
        });
    }
}

}  // namespace rpp

#endif  // RPP_DRIVER_STENCIL_CPU_HPP
