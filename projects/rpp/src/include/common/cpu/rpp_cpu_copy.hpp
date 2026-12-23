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
SOFTWARE.
*/

/**
 * @file rpp_cpu_copy.hpp
 * @brief HOST driver for copying image spans and filling rectangles.
 *
 * Processes output rows in bands, copies or mirrors source spans, applies value and layout
 * conversions as needed, then writes any overlapping fills in order.
 */

#ifndef RPP_CPU_COPY_HPP
#define RPP_CPU_COPY_HPP

#include <array>
#include <cstring>
#include <type_traits>
#include <vector>

#include "rpp_copy_ops.hpp"
#include "rpp_cpu_float_rows.hpp"

namespace rpp {

// Shuffle mask that reverses the whole P-byte pixels of a 16-byte lane, keeping each pixel's bytes
// in order. The pixels come from the top of the lane and land at its bottom; any bytes left over
// are don't-cares.
template <int P>
constexpr std::array<char, 16> reverse_mask() {
    std::array<char, 16> m{};
    for (int j = 0; j < 16 / P * P; j++) m[j] = static_cast<char>(16 - (j / P + 1) * P + j % P);
    return m;
}

// dst pixel i = src pixel n - 1 - i, for n pixels of P bytes. Each step loads the 16 or 32 source
// bytes that end where the previous step's began, so it reads and writes only inside the span.
template <int P>
void reverse_pixels(const Rpp8u* src, Rpp8u* dst, int n) {
    static constexpr std::array<char, 16> kMask = reverse_mask<P>();
    const int bytes = n * P;
    int i = 0;
    if constexpr (16 % P == 0) {
        // Whole pixels fill both lanes: reverse within each lane, then swap the lanes.
        const __m128i lane = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kMask.data()));
        const __m256i mask = _mm256_broadcastsi128_si256(lane);
        for (; i + 32 <= bytes; i += 32) {
            __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + bytes - i - 32));
            v = _mm256_permute4x64_epi64(_mm256_shuffle_epi8(v, mask), 0x4E);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), v);
        }
    } else {
        // 16 / P whole pixels per step; the don't-care bytes above them are overwritten by the
        // next step or the tail.
        constexpr int kStep = 16 / P * P;
        const __m128i mask = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kMask.data()));
        for (; i + 16 <= bytes; i += kStep) {
            const __m128i v =
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + bytes - i - 16));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), _mm_shuffle_epi8(v, mask));
        }
    }
    for (; i < bytes; i += P) std::memcpy(dst + i, src + bytes - i - P, P);
}

// Copies len pixels of P bytes, mirrored or not.
template <int P>
void move_pixels(const void* src, void* dst, int len, bool mirror) {
    if (mirror)
        reverse_pixels<P>(static_cast<const Rpp8u*>(src), static_cast<Rpp8u*>(dst), len);
    else
        std::memcpy(dst, src, static_cast<std::size_t>(len) * P);
}

// Whether span copies from S to D with value op Value can move the elements as they are.
template <typename S, typename D, typename Value>
constexpr bool kRawCopy = std::is_same_v<S, D> && IdentityValue<Value>::value;

// Copies len pixels from src to dst through value in float registers, kPx pixels per step; src
// pixel len - 1 - x goes to dst pixel x when mirrored.
template <typename S, typename D, int C, bool SrcPkd, bool DstPkd, bool Mirror, typename Value>
void copy_pixels_float(const Value value, const S* src, PlaneSteps ss, D* dst, PlaneSteps ds,
                       int len) {
    using IS = HostPixelIO<S>;
    using ID = HostPixelIO<D>;
    constexpr int kPx = std::max(IS::kStep, ID::kStep), kRegs = kPx / 8;
    constexpr int kSM = IS::kStep / 8, kDM = ID::kStep / 8;
    // Pixels a PKD3 load reads past its step, which must stay inside the span.
    constexpr int kOver = SrcPkd ? (IS::kOverread3 + 2) / 3 : 0;
    constexpr bool kClamp = !NoClamp<Value>::value;

    // kPx pixels from s, reversed when mirrored, to d.
    auto step = [&](const S* s, PlaneSteps sStep, D* d, PlaneSteps dStep) {
        S* sp = const_cast<S*>(s);  // the load helpers take non-const pointers
        __m256 v[C][kRegs];
        constexpr int kLoads = kRegs / kSM;
        for (int j = 0; j < kLoads; j++) {
            // A mirrored step reads its loads last to first, each reversed.
            const int at = (Mirror ? kLoads - 1 - j : j) * IS::kStep;
            if constexpr (SrcPkd) {
                __m256 t[3 * kSM];
                if constexpr (Mirror)
                    IS::load_pkd3_mirror(sp + 3 * at, t);
                else
                    IS::load_pkd3(sp + 3 * at, t);
                for (int c = 0; c < C; c++)
                    for (int r = 0; r < kSM; r++) v[c][j * kSM + r] = t[c * kSM + r];
            } else {
                for (int c = 0; c < C; c++) {
                    if constexpr (Mirror)
                        IS::load_mirror(sp + c * sStep.c + at, v[c] + j * kSM);
                    else
                        IS::load(sp + c * sStep.c + at, v[c] + j * kSM);
                }
            }
        }
        if constexpr (!IdentityValue<Value>::value)
            for (int c = 0; c < C; c++)
                for (int r = 0; r < kRegs; r++) v[c][r] = value(vfloat8{v[c][r]}, c).v;
        for (int j = 0; j < kRegs / kDM; j++) {
            if constexpr (DstPkd) {
                __m256 t[3 * kDM];
                for (int c = 0; c < C; c++)
                    for (int r = 0; r < kDM; r++) t[c * kDM + r] = v[c][j * kDM + r];
                ID::template store_pkd3<kClamp>(d + 3 * j * ID::kStep, t);
            } else {
                for (int c = 0; c < C; c++)
                    ID::template store<kClamp>(d + c * dStep.c + j * ID::kStep, v[c] + j * kDM);
            }
        }
    };
    // dst pixels [x, x + n), n <= kPx, through one step on copies of their source pixels.
    auto partial = [&](int x, int n) {
        S sBuf[3 * kPx + 3 * kOver] = {};
        D dBuf[3 * kPx];
        const PlaneSteps sb{0, SrcPkd ? 3u : 1u, SrcPkd ? 1u : kPx};
        const PlaneSteps db{0, DstPkd ? 3u : 1u, DstPkd ? 1u : kPx};
        const int from = Mirror ? len - x - n : x, at = Mirror ? kPx - n : 0;
        for (int i = 0; i < n; i++)
            for (int c = 0; c < C; c++)
                sBuf[(at + i) * sb.w + c * sb.c] = src[(from + i) * ss.w + c * ss.c];
        step(sBuf, sb, dBuf, db);
        for (int i = 0; i < n; i++)
            for (int c = 0; c < C; c++) dst[(x + i) * ds.w + c * ds.c] = dBuf[i * db.w + c * db.c];
    };

    int x = 0;
    if (Mirror && kOver > 0 && len > 0) {
        x = std::min(kOver, len);
        partial(0, x);
    }
    const int end = Mirror ? len : len - kOver;
    for (; x + kPx <= end; x += kPx)
        step(src + (Mirror ? len - x - kPx : x) * ss.w, ss, dst + x * ds.w, ds);
    for (; x < len; x += kPx) partial(x, std::min(kPx, len - x));
}

// Copies span s of one row. srcRow is the source row's first pixel and dstRow the output row's.
template <typename S, typename D, typename Value>
void copy_span_host(const Value& value, const S* srcRow, PlaneSteps ss, D* dstRow, PlaneSteps ds,
                    int channels, const CopySpan& s) {
    const bool srcPkd = is_pkd3(ss, channels), dstPkd = is_pkd3(ds, channels);
    const S* src = srcRow + s.sx * ss.w;
    D* dst = dstRow + s.x * ds.w;
    if constexpr (kRawCopy<S, D, Value>) {
        if (srcPkd == dstPkd) {
            if (srcPkd) {
                move_pixels<3 * sizeof(S)>(src, dst, s.len, s.mirror);
            } else {
                for (int c = 0; c < channels; c++)
                    move_pixels<sizeof(S)>(src + c * ss.c, dst + c * ds.c, s.len, s.mirror);
            }
            return;
        }
    }
    auto run = [&](auto mirror) {
        constexpr bool M = decltype(mirror)::value;
        if (channels == 1)
            copy_pixels_float<S, D, 1, false, false, M>(value, src, ss, dst, ds, s.len);
        else if (srcPkd && dstPkd)
            copy_pixels_float<S, D, 3, true, true, M>(value, src, ss, dst, ds, s.len);
        else if (srcPkd)
            copy_pixels_float<S, D, 3, true, false, M>(value, src, ss, dst, ds, s.len);
        else if (dstPkd)
            copy_pixels_float<S, D, 3, false, true, M>(value, src, ss, dst, ds, s.len);
        else
            copy_pixels_float<S, D, 3, false, false, M>(value, src, ss, dst, ds, s.len);
    };
    if (s.mirror)
        run(std::true_type{});
    else
        run(std::false_type{});
}

// Writes row j of fill f into the output row dstRow.
template <typename D>
void fill_row_host(D* dstRow, PlaneSteps ds, int channels, const FillRect<D>& f, int j) {
    D* dst = dstRow + f.x * ds.w;
    const bool interleaved = static_cast<int>(ds.w) == channels && (channels == 1 || ds.c == 1);
    if (f.p) {
        const D* p = f.p + j * f.rowStep;
        if (interleaved && f.step == channels) {
            std::memcpy(dst, p, sizeof(D) * f.w * channels);
        } else {
            for (int c = 0; c < channels; c++)
                for (int i = 0; i < f.w; i++) dst[i * ds.w + c * ds.c] = p[i * f.step + c];
        }
    } else if (interleaved && channels == 3) {
        // Fixed-size copies of a 16-pixel pattern, which the compiler turns into vector stores.
        constexpr int kPx = 16;
        D pattern[3 * kPx];
        for (int i = 0; i < kPx; i++)
            for (int c = 0; c < 3; c++) pattern[3 * i + c] = f.color[c];
        int i = 0;
        for (; i + kPx <= f.w; i += kPx) std::memcpy(dst + 3 * i, pattern, sizeof pattern);
        std::memcpy(dst + 3 * i, pattern, sizeof(D) * 3 * (f.w - i));
    } else {
        for (int c = 0; c < channels; c++) std::fill_n(dst + c * ds.c, f.w, f.color[c]);
    }
}

// Writes the window of makeMap(b) for every image b of the batch at its dst origin, each channel
// passed through makeValue(b). Spans of a row are copied in order, so a later one overwrites an
// earlier one where they overlap; fills are then written over them in order.
template <typename S, typename D, int N, typename MakeMap, typename MakeValue>
RppStatus copy_host(Srcs<S, N> src, RpptDescPtr srcDesc, D* dst, RpptDescPtr dstDesc,
                    Handle& handle, const MakeMap& makeMap, const MakeValue& makeValue) {
    using Value = decltype(makeValue(0));
    using Image = decltype(makeMap(0));
    const PlaneSteps ss = plane_steps(srcDesc), ds = plane_steps(dstDesc);
    const int channels = static_cast<int>(srcDesc->c), n = static_cast<int>(dstDesc->n);
    const std::ptrdiff_t srcN = srcDesc->strides.nStride, dstN = dstDesc->strides.nStride;

    omp_set_dynamic(0);
#pragma omp parallel for if (n > 1) num_threads(handle.GetNumThreads())
    for (int b = 0; b < n; b++) {
        const Image m = makeMap(b);
        const Value value = makeValue(b);
        D* dstImage = dst + b * dstN;
        const Rpp32u threads = get_intra_image_threads(handle, n, m.height);
        auto copyRow = [&](int y) {
            const auto row = m.row(y);
            for (const CopySpan& s : row.span)
                if (s.len > 0)
                    copy_span_host(value, src.p[s.src] + s.image * srcN + s.y * ss.h, ss,
                                   dstImage + y * ds.h, ds, channels, s);
        };
        if constexpr (HasFills<Image>::value) {
            // The image's fills, made once; then bands of rows, each copied and then filled.
            std::vector<FillRect<D>> fills(m.fill_count());
            for (int k = 0; k < m.fill_count(); k++) fills[k] = m.fill(k);
            // Four bands a thread, so the threads get equal shares.
            const int bands = std::min<int>(m.height, 4 * threads);
            for_each_row(bands, threads, [&](int band) {
                const int y0 = band * m.height / bands, y1 = (band + 1) * m.height / bands;
                for (int y = y0; y < y1; y++) copyRow(y);
                for (const FillRect<D>& f : fills)
                    for (int y = std::max(f.y, y0); y < std::min(f.y + f.h, y1); y++)
                        fill_row_host(dstImage + y * ds.h, ds, channels, f, y - f.y);
            });
        } else {
            for_each_row(m.height, threads, copyRow);
        }
    }
    return RPP_SUCCESS;
}

}  // namespace rpp

#endif  // RPP_CPU_COPY_HPP
