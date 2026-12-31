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

/**
 * @file ops.hpp
 * @brief How one sample of an ND reduction maps elements to slots, shared by HOST and HIP.
 *
 * Each axis is either reduced or kept. A slot is a combination of kept-axis coordinates, numbered
 * row-major, and collects every element with those coordinates.
 */

#ifndef RPP_DRIVER_ND_REDUCE_OPS_HPP
#define RPP_DRIVER_ND_REDUCE_OPS_HPP

#include <cstddef>

#include "driver/core/nd.hpp"

namespace rpp {

// Longest repeating slot pattern a row is folded into.
constexpr int kNdMaxPeriod = 16;

// The elements of a window as rows, for a sequential walk. Element x of row r belongs to slot
// slot_row(r) + x % period: period is 1 when the row collapses into one slot, len[3] when every
// element has its own, and a short repeat (packed channels) otherwise.
struct NdRows {
    int len[kNdAxes];  // len[3] is the row length
    int period;
    int volume;                      // slots
    std::size_t origin;              // first source element within the sample
    std::size_t srcStride[kNdAxes];  // the innermost one is 1
    std::size_t dstStride[kNdAxes];
    std::size_t slotStride[kNdAxes - 1];

    RPP_HOST_DEVICE int rows() const {
        return len[0] * len[1] * len[2];
    }
    RPP_HOST_DEVICE std::size_t offset(int r, const std::size_t* stride) const {
        return (r / (len[1] * len[2])) * stride[0] + (r / len[2] % len[1]) * stride[1] +
               (r % len[2]) * stride[2];
    }
};

// The elements of a window slot by slot: slot s reads origin + kept.offset(s) +
// reduced.offset(i) for every i below count.
struct NdSpace {
    int len[kNdAxes];
    std::size_t stride[kNdAxes];

    RPP_HOST_DEVICE std::size_t offset(int i) const {
        std::size_t at = 0;
        static_for<kNdAxes>([&](auto f) {
            constexpr int a = kNdAxes - 1 - f;
            at += (i % len[a]) * stride[a];
            i /= len[a];
        });
        return at;
    }
};

struct NdSlots {
    NdSpace kept, reduced;
    std::size_t origin;
    int volume, count;  // slots, and elements per slot
};

// Bit i of axisMask reduces the i-th non-batch axis.
inline bool nd_reduced(Rpp32u axisMask, int rank, int a) {
    const int lead = kNdAxes - rank;
    return a >= lead && ((axisMask >> (a - lead)) & 1u);
}

inline NdSlots nd_slots(const NdDesc& src, const NdWindow<1>& w, Rpp32u axisMask) {
    NdSlots s{};
    s.origin = w.origin[0];
    s.volume = s.count = 1;
    for (int a = 0; a < kNdAxes; a++) {
        const bool reduced = nd_reduced(axisMask, src.rank, a);
        s.kept.len[a] = reduced ? 1 : w.len[a];
        s.reduced.len[a] = reduced ? w.len[a] : 1;
        s.kept.stride[a] = s.reduced.stride[a] = a == kNdAxes - 1 ? 1 : src.strides[a];
        s.volume *= s.kept.len[a];
        s.count *= s.reduced.len[a];
    }
    return s;
}

// dst has src's axis order, whatever its strides.
inline NdRows nd_rows(const NdDesc& src, const NdDesc& dst, const NdWindow<1>& w, Rpp32u axisMask) {
    constexpr int in = kNdAxes - 1;
    NdRows r{};
    r.origin = w.origin[0];
    r.volume = 1;
    for (int a = in; a >= 0; a--) {
        r.len[a] = w.len[a];
        r.srcStride[a] = a == in ? 1 : src.strides[a];
        r.dstStride[a] = dst.strides[a];
        if (a < in) r.slotStride[a] = 0;
        if (nd_reduced(axisMask, src.rank, a)) continue;
        if (a < in) r.slotStride[a] = r.volume;
        r.volume *= w.len[a];
    }
    r.period = nd_reduced(axisMask, src.rank, in) ? 1 : r.len[in];
    // Merge contiguous outer axes into the row while it keeps one of the three slot patterns.
    for (int a = in - 1; a >= 0; a--) {
        if (r.len[a] == 1) continue;
        const std::size_t length = r.len[in];
        const bool reduced = nd_reduced(axisMask, src.rank, a);
        if (r.srcStride[a] != length || r.dstStride[a] != length * r.dstStride[in]) break;
        if (reduced) {
            if (r.period > kNdMaxPeriod) break;
        } else {
            if (r.period != r.len[in]) break;
            r.period *= r.len[a];
        }
        r.len[in] *= r.len[a];
        r.len[a] = 1;
        r.slotStride[a] = 0;
    }
    return r;
}

// A packed-destination view of a planar 3-axis tensor (NCHW as NHWC), for a layout toggle.
inline NdDesc nd_packed_view(const NdDesc& planar) {
    NdDesc d = planar;
    for (int k = 0; k < 3; k++) {
        const int from = kNdAxes - 3 + (k + 1) % 3, to = kNdAxes - 3 + k;
        d.dims[to] = planar.dims[from];
        d.strides[to] = planar.strides[from];
    }
    return d;
}

}  // namespace rpp

#endif  // RPP_DRIVER_ND_REDUCE_OPS_HPP
