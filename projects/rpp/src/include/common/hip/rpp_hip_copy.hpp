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
 * @file rpp_hip_copy.hpp
 * @brief HIP driver for copying image spans and filling rectangles.
 *
 * Maps output pixels to source spans, applies mirroring and value conversions, and overlays
 * fills before storing the result.
 */

#ifndef RPP_HIP_COPY_HPP
#define RPP_HIP_COPY_HPP

#include <hip/hip_runtime.h>

#include <type_traits>

#include "handle.hpp"
#include "rpp_copy_ops.hpp"
#include "rpp_hip_load_store.hpp"
#include "rpp_hip_pixel_io.hpp"
#include "rpp_hip_schedule.hpp"

namespace rpp {

// The fills of an image that touch one block's output tile, gathered in order by the whole block,
// so that each thread looks only at those. When more than kFills touch the tile, count is larger
// than kFills and the threads look at every fill of the image instead.
template <typename D>
struct BlockFills {
    static constexpr int kFills = 64, kWaves = 16;
    FillRect<D> list[kFills];
    int count;
    int waveKept[kWaves];
};
struct NoBlockFills {};

// Gathers the fills of m that touch output columns [tx, tx + tw) of rows [ty, ty + th) into out.
// Every thread of the block must call it.
template <typename D, typename Image>
__device__ void gather_block_fills(const Image& m, int tx, int ty, int tw, int th,
                                   BlockFills<D>& out) {
    const int threads = hipBlockDim_x * hipBlockDim_y;
    const int tid = hipThreadIdx_y * hipBlockDim_x + hipThreadIdx_x;
    const int lane = __lane_id(), wave = tid / warpSize,
              waves = (threads + warpSize - 1) / warpSize;
    const int total = m.fill_count();
    if (tid == 0) out.count = 0;
    __syncthreads();
    for (int base = 0; base < total; base += threads) {
        FillRect<D> f{};
        bool keep = false;
        if (base + tid < total) {
            f = m.fill(base + tid);
            keep = f.w > 0 && f.x < tx + tw && tx < f.x + f.w && f.y < ty + th && ty < f.y + f.h;
        }
        // A kept fill's place is the count so far, the waves before its own, and the lanes before
        // it in its wave, which keeps the fills in order.
        const unsigned long long kept = __ballot(keep);
        if (lane == 0) out.waveKept[wave] = __popcll(kept);
        __syncthreads();
        int at = out.count + __popcll(kept & ((1ull << lane) - 1));
        for (int w = 0; w < wave; w++) at += out.waveKept[w];
        if (keep && at < BlockFills<D>::kFills) out.list[at] = f;
        __syncthreads();
        if (tid == 0)
            for (int w = 0; w < waves; w++) out.count += out.waveKept[w];
        __syncthreads();
    }
}

// One thread writes 8 output pixels of row y of image b, all C channels. When one span covers all
// 8 they are moved with vector loads and stores (and reversed for a mirrored span); otherwise each
// pixel finds its own span. The image's fills are then laid over the 8 pixels in registers. Only
// pixels inside the window that a span or fill covers are stored. Copies that keep the type, value
// and pixel layout move the elements as they are; the rest go through float.
template <typename S, typename D, int C, bool SrcPkd, bool DstPkd, int N, typename MakeMap,
          typename MakeValue>
__global__ void copy_hip_kernel(Srcs<S, N> src, HipPlaneSteps ss, D* dst, HipPlaneSteps ds,
                                MakeMap makeMap, MakeValue makeValue) {
    const int x0 = (hipBlockIdx_x * hipBlockDim_x + hipThreadIdx_x) * 8;
    const int y = hipBlockIdx_y * hipBlockDim_y + hipThreadIdx_y;
    const int b = hipBlockIdx_z;
    const auto m = makeMap(b);
    using Image = std::decay_t<decltype(m)>;
    constexpr bool kFills = HasFills<Image>::value;
    __shared__ std::conditional_t<kFills, BlockFills<D>, NoBlockFills> fills;
    if constexpr (kFills)
        gather_block_fills(m, hipBlockIdx_x * hipBlockDim_x * 8, hipBlockIdx_y * hipBlockDim_y,
                           hipBlockDim_x * 8, hipBlockDim_y, fills);
    if (y >= m.height || x0 >= m.width) return;
    const auto row = m.row(y);
    constexpr int kSpans = decltype(row)::kSpans;
    D* d = dst + b * ds.n + y * ds.h + x0 * ds.w;

    // Spans are picked by value in unrolled loops; indexing row.span at run time would put the
    // row in scratch memory.
    bool whole = false;
    CopySpan s{};
#pragma unroll
    for (int i = 0; i < kSpans; i++) {
        const CopySpan& t = row.span[i];
        if (t.len > 0 && t.x <= x0 && x0 + 8 <= t.x + t.len) {
            whole = true;
            s = t;
        } else if (t.len > 0 && t.x < x0 + 8 && x0 < t.x + t.len) {
            whole = false;
        }
    }
    // The first of the 8 source pixels of a whole block, in memory order.
    auto block = [&] {
        const int col = s.mirror ? s.sx + s.len - (x0 - s.x) - 8 : s.sx + (x0 - s.x);
        return src.p[s.src] + s.image * ss.n + s.y * ss.h + col * ss.w;
    };
    // The source pixel of output column x, or null when no span covers it.
    auto pixel = [&](int x) {
        const S* p = nullptr;
#pragma unroll
        for (int i = 0; i < kSpans; i++) {
            const CopySpan& t = row.span[i];
            if (t.x <= x && x < t.x + t.len) {
                const int col = t.mirror ? t.sx + t.len - 1 - (x - t.x) : t.sx + (x - t.x);
                p = src.p[t.src] + t.image * ss.n + t.y * ss.h + col * ss.w;
            }
        }
        return p;
    };

    // Calls set(px, c, value) for each channel of each of the 8 pixels a fill covers, fills in
    // order.
    auto overlay = [&](auto&& set) {
        if constexpr (kFills) {
            const bool listed = fills.count <= BlockFills<D>::kFills;
            const int count = listed ? fills.count : m.fill_count();
            for (int k = 0; k < count; k++) {
                const FillRect<D> f = listed ? fills.list[k] : m.fill(k);
                if (y < f.y || y >= f.y + f.h || x0 + 8 <= f.x || x0 >= f.x + f.w) continue;
                const D* p = f.p ? f.p + (y - f.y) * f.rowStep : nullptr;
#pragma unroll
                for (int px = 0; px < 8; px++) {
                    const int i = x0 + px - f.x;
                    if (i < 0 || i >= f.w) continue;
                    for (int c = 0; c < C; c++) set(px, c, p ? p[i * f.step + c] : f.color[c]);
                }
            }
        }
    };

    using Value = decltype(makeValue(0));
    if constexpr (std::is_same_v<S, D> && IdentityValue<Value>::value && SrcPkd == DstPkd) {
        // Pixel px, channel c of the block is e[at(px, c)].
        auto at = [](int px, int c) { return SrcPkd ? 3 * px + c : c * 8 + px; };
        S e[C * 8];
        int covered = 0xFF;
        if (whole) {
            const S* p = block();
            if constexpr (SrcPkd) {
                __builtin_memcpy(e, p, sizeof e);
            } else {
                for (int c = 0; c < C; c++)
                    __builtin_memcpy(e + 8 * c, p + c * ss.c, 8 * sizeof(S));
            }
            if (s.mirror)
                for (int px = 0; px < 4; px++)
                    for (int c = 0; c < C; c++) {
                        const S t = e[at(px, c)];
                        e[at(px, c)] = e[at(7 - px, c)];
                        e[at(7 - px, c)] = t;
                    }
        } else {
            covered = 0;
#pragma unroll
            for (int px = 0; px < 8; px++) {
                const S* p = x0 + px < m.width ? pixel(x0 + px) : nullptr;
                if (!p) continue;
                for (int c = 0; c < C; c++) e[at(px, c)] = p[c * ss.c];
                covered |= 1 << px;
            }
        }
        overlay([&](int px, int c, D x) {
            e[at(px, c)] = x;
            covered |= 1 << px;
        });
        if (covered == 0xFF) {
            if constexpr (DstPkd) {
                __builtin_memcpy(d, e, sizeof e);
            } else {
                for (int c = 0; c < C; c++)
                    __builtin_memcpy(d + c * ds.c, e + 8 * c, 8 * sizeof(S));
            }
        } else {
#pragma unroll
            for (int px = 0; px < 8; px++)
                if (covered >> px & 1)
                    for (int c = 0; c < C; c++) d[px * ds.w + c * ds.c] = e[at(px, c)];
        }
        return;
    }

    d_float8 v[C] = {};
    int covered = 0;  // bit p is set when pixel x0 + p is written
    if (whole) {
        S* p = block();
        if constexpr (SrcPkd) {
            d_float24 f;
            rpp_hip_load24_pkd3_and_unpack_to_float24_pln3(p, &f);
            for (int c = 0; c < C; c++) v[c] = f.f8[c];
        } else {
            for (int c = 0; c < C; c++) rpp_hip_load8_and_unpack_to_float8(p + c * ss.c, &v[c]);
        }
        if (s.mirror)
            for (int c = 0; c < C; c++)
                for (int i = 0; i < 4; i++) {
                    const float t = v[c].f1[i];
                    v[c].f1[i] = v[c].f1[7 - i];
                    v[c].f1[7 - i] = t;
                }
        covered = 0xFF;
    } else {
#pragma unroll
        for (int px = 0; px < 8; px++) {
            const S* p = x0 + px < m.width ? pixel(x0 + px) : nullptr;
            if (!p) continue;
            for (int c = 0; c < C; c++) v[c].f1[px] = static_cast<float>(p[c * ss.c]);
            covered |= 1 << px;
        }
    }

    const auto value = makeValue(b);
    for (int c = 0; c < C; c++)
        for (int i = 0; i < 8; i++)
            v[c].f1[i] = static_cast<float>(from_working1<D, !NoClamp<Value>::value>(
                value(v[c].f1[i] + PixelTraits<S>::kOffset, c)));
    overlay([&](int px, int c, D x) {
        v[c].f1[px] = static_cast<float>(x);
        covered |= 1 << px;
    });

    if (covered == 0xFF) {
        if constexpr (DstPkd) {
            d_float24 f;
            for (int c = 0; c < C; c++) f.f8[c] = v[c];
            rpp_hip_pack_float24_pln3_and_store24_pkd3(d, &f);
        } else {
            for (int c = 0; c < C; c++) rpp_hip_pack_float8_and_store8(d + c * ds.c, &v[c]);
        }
    } else {
#pragma unroll
        for (int px = 0; px < 8; px++)
            if (covered >> px & 1)
                for (int c = 0; c < C; c++) d[px * ds.w + c * ds.c] = static_cast<D>(v[c].f1[px]);
    }
}

template <typename Schedule, typename S, typename D, int C, bool SrcPkd, bool DstPkd, int N,
          typename MakeMap, typename MakeValue>
RppStatus copy_hip_launch(Srcs<S, N> src, RpptDescPtr srcDesc, D* dst, RpptDescPtr dstDesc,
                          Handle& handle, const MakeMap& makeMap, const MakeValue& makeValue) {
    static_assert(Schedule::kBlockX * Schedule::kBlockY <= 32 * BlockFills<D>::kWaves,
                  "a block has more waves than BlockFills counts");
    const dim3 block = Schedule::block();
    const dim3 grid = Schedule::grid(dstDesc->w, dstDesc->h, dstDesc->n, 8);
    copy_hip_kernel<S, D, C, SrcPkd, DstPkd><<<grid, block, 0, handle.GetStream()>>>(
        src, hip_plane_steps(srcDesc), dst, hip_plane_steps(dstDesc), makeMap, makeValue);
    HIP_CHECK_LAUNCH_RETURN();
    return RPP_SUCCESS;
}

// Writes the window of makeMap(b) for every image b of the batch at its dst origin, each channel
// passed through makeValue(b). Where spans of a row overlap, the later one wins.
// Several operators share a map and value type. Pass the schedule explicitly when tuning
// one of them so the others retain their own launch geometry.
template <typename Schedule = HipBlockShape<>, typename S, typename D, int N, typename MakeMap,
          typename MakeValue>
RppStatus copy_hip(Srcs<S, N> src, RpptDescPtr srcDesc, D* dst, RpptDescPtr dstDesc, Handle& handle,
                   const MakeMap& makeMap, const MakeValue& makeValue) {
    if (srcDesc->c == 1)
        return copy_hip_launch<Schedule, S, D, 1, false, false>(src, srcDesc, dst, dstDesc, handle,
                                                                makeMap, makeValue);
    const bool srcPkd = srcDesc->layout == RpptLayout::NHWC;
    const bool dstPkd = dstDesc->layout == RpptLayout::NHWC;
    if (srcPkd && dstPkd)
        return copy_hip_launch<Schedule, S, D, 3, true, true>(src, srcDesc, dst, dstDesc, handle,
                                                              makeMap, makeValue);
    if (srcPkd)
        return copy_hip_launch<Schedule, S, D, 3, true, false>(src, srcDesc, dst, dstDesc, handle,
                                                               makeMap, makeValue);
    if (dstPkd)
        return copy_hip_launch<Schedule, S, D, 3, false, true>(src, srcDesc, dst, dstDesc, handle,
                                                               makeMap, makeValue);
    return copy_hip_launch<Schedule, S, D, 3, false, false>(src, srcDesc, dst, dstDesc, handle,
                                                            makeMap, makeValue);
}

}  // namespace rpp

#endif  // RPP_HIP_COPY_HPP
