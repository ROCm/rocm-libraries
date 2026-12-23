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
 * @file hip_fill.hpp
 * @brief Gathers and applies the fill rectangles of a HIP copy map.
 */

#ifndef RPP_DRIVER_COPY_HIP_FILL_HPP
#define RPP_DRIVER_COPY_HIP_FILL_HPP

#include <hip/hip_runtime.h>

#include "driver/copy/ops.hpp"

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

// Calls set(px, c, value) for each channel of each of the 8 pixels from (x0, y) that a fill
// covers, fills in order. Does nothing for a map without fills.
template <int C, typename Image, typename Fills, typename Set>
__device__ __forceinline__ void overlay_fills(const Image& m, const Fills& fills, int x0, int y,
                                              const Set& set) {
    if constexpr (HasFills<Image>::value) {
        const bool listed = fills.count <= Fills::kFills;
        const int count = listed ? fills.count : m.fill_count();
        for (int k = 0; k < count; k++) {
            const auto f = listed ? fills.list[k] : m.fill(k);
            if (y < f.y || y >= f.y + f.h || x0 + 8 <= f.x || x0 >= f.x + f.w) continue;
            const auto* p = f.p ? f.p + (y - f.y) * f.rowStep : nullptr;
#pragma unroll
            for (int px = 0; px < 8; px++) {
                const int i = x0 + px - f.x;
                if (i < 0 || i >= f.w) continue;
                for (int c = 0; c < C; c++) set(px, c, p ? p[i * f.step + c] : f.color[c]);
            }
        }
    }
}

}  // namespace rpp

#endif  // RPP_DRIVER_COPY_HIP_FILL_HPP
