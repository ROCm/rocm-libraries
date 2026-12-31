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
 * @file ops.hpp
 * @brief What one sample of an ND copy moves, shared by HOST and HIP.
 */

#ifndef RPP_DRIVER_ND_COPY_OPS_HPP
#define RPP_DRIVER_ND_COPY_OPS_HPP

#include <cstddef>

#include "driver/core/nd.hpp"

namespace rpp {

// A box of the destination window copied from one source. Offsets and strides are in elements.
struct NdPiece {
    int at[kNdAxes];            // first element of the box in the window
    int len[kNdAxes];           // box lengths; any 0 makes it empty
    std::size_t origin;         // source element of at, from the start of its sample
    std::size_t step[kNdAxes];  // source stride along each destination axis
};

// One sample's destination window and its N pieces, piece i reading source i. Pieces do not
// overlap. Elements outside them are left alone, or set to the fill value when fill is set (N == 1
// only).
template <int N>
struct NdCopyWindow {
    int len[kNdAxes];
    std::size_t dstStride[kNdAxes];  // the innermost one is 1
    NdPiece piece[N];
    bool fill;

    RPP_HOST_DEVICE int rows() const {
        return len[0] * len[1] * len[2];
    }
};

// A window of the given destination with every length 0.
template <int N>
inline NdCopyWindow<N> nd_copy_window(const NdDesc& dst) {
    NdCopyWindow<N> w{};
    for (int a = 0; a < kNdAxes; a++) w.dstStride[a] = dst.strides[a];
    w.dstStride[kNdAxes - 1] = 1;
    return w;
}

// Merges outer axes into the innermost one while the destination and every piece store them
// contiguously and every piece spans the merged row, so whole-row cases become long copies.
template <int N>
inline void nd_copy_fold(NdCopyWindow<N>& w) {
    constexpr int in = kNdAxes - 1;
    for (int a = in - 1; a >= 0; a--) {
        const std::size_t length = w.len[in];
        const bool single = w.len[a] == 1;
        bool contiguous = w.dstStride[a] == length;
        for (const NdPiece& p : w.piece)
            contiguous = contiguous && p.at[in] == 0 && p.len[in] == w.len[in] &&
                         p.step[a] == p.step[in] * length;
        if (!single && !contiguous) break;
        if (single) {
            // An axis of length 1 drops out, unless a piece is empty along it.
            bool covered = true;
            for (const NdPiece& p : w.piece) covered = covered && p.len[a] == 1;
            if (covered) continue;
            break;
        }
        w.len[in] *= w.len[a];
        w.len[a] = 1;
        for (NdPiece& p : w.piece) {
            p.at[in] = p.at[a] * static_cast<int>(length);
            p.len[in] = p.len[a] * static_cast<int>(length);
            p.at[a] = 0;
            p.len[a] = 1;
        }
    }
}

}  // namespace rpp

#endif  // RPP_DRIVER_ND_COPY_OPS_HPP
