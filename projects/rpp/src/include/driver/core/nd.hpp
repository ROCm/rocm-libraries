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
 * @file nd.hpp
 * @brief The N-dimensional tensor view and ROI rule shared by the HOST and HIP ND kernels.
 */

#ifndef RPP_DRIVER_CORE_ND_HPP
#define RPP_DRIVER_CORE_ND_HPP

#include <cstddef>

#include "driver/core/kernel_math.hpp"
#include "driver/core/roi.hpp"

namespace rpp {

constexpr int kNdAxes = RPPT_MAX_DIMS - 1;  // per sample

// A generic tensor's per-sample axes, right-aligned: missing leading axes have length 1. Passed to
// kernels by value, so they never read the caller's descriptor. Strides are in elements, and the
// innermost one is 1.
struct NdDesc {
    int n, rank;
    int dims[kNdAxes];
    std::size_t nStride;
    std::size_t strides[kNdAxes];
};

inline NdDesc nd_desc(const RpptGenericDesc* desc) {
    NdDesc d{};
    d.n = static_cast<int>(desc->dims[0]);
    d.rank = static_cast<int>(desc->numDims) - 1;
    d.nStride = desc->strides[0];
    const int lead = kNdAxes - d.rank;
    for (int a = 0; a < kNdAxes; a++) {
        d.dims[a] = a < lead ? 1 : static_cast<int>(desc->dims[a - lead + 1]);
        d.strides[a] = a < lead ? 0 : desc->strides[a - lead + 1];
    }
    return d;
}

// N sources and the destination of an ND call. roi[i] holds begin[rank], length[rank] of source i
// for every sample, or is null for the whole tensor.
template <int N>
struct NdBatch {
    NdDesc src[N];
    NdDesc dst;
    const Rpp32u* roi[N];
    int folded = 0;  // axes before the innermost one that nd_window merges into it, see nd_fold
};

// What one sample of a batch computes: len elements per axis, written at the dst origin.
template <int N>
struct NdWindow {
    int len[kNdAxes];
    std::size_t origin[N];          // source i's first element within its sample
    std::size_t step[N][kNdAxes];   // source i's strides, 0 on the axes it is broadcast along
    bool compatible;                // every axis has equal source lengths, or one of them is 1

    RPP_HOST_DEVICE int rows() const {
        return len[0] * len[1] * len[2];
    }
    // Element offset of row r of source i, from the start of its sample.
    RPP_HOST_DEVICE std::size_t src_row(int i, int r) const {
        return origin[i] + (r / (len[1] * len[2])) * step[i][0] + (r / len[2] % len[1]) * step[i][1] +
               (r % len[2]) * step[i][2];
    }
    RPP_HOST_DEVICE std::size_t dst_row(const NdDesc& dst, int r) const {
        return (r / (len[1] * len[2])) * dst.strides[0] + (r / len[2] % len[1]) * dst.strides[1] +
               (r % len[2]) * dst.strides[2];
    }
};

// Sample b's window: each source's ROI clipped to its tensor, the lengths broadcast against each
// other and then clipped to dst.
template <int N>
RPP_HOST_DEVICE inline NdWindow<N> nd_window(const NdBatch<N>& batch, int b) {
    NdWindow<N> w{};
    w.compatible = true;
    for (int a = 0; a < kNdAxes; a++) w.len[a] = 1;
    for (int i = 0; i < N; i++) {
        const NdDesc& s = batch.src[i];
        const int lead = kNdAxes - s.rank;
        const Rpp32u* roi = batch.roi[i] ? batch.roi[i] + b * 2 * s.rank : nullptr;
        for (int a = 0; a < kNdAxes; a++) {
            int begin = 0, length = s.dims[a];
            if (roi && a >= lead) {
                const Rpp32u dim = s.dims[a], first = roi[a - lead], count = roi[s.rank + a - lead];
                begin = first < dim ? first : dim;
                length = count < dim - begin ? count : dim - begin;
            }
            w.origin[i] += begin * s.strides[a];
            w.step[i][a] = length == 1 ? 0 : s.strides[a];
            if (w.len[a] == 1)
                w.len[a] = length;
            else if (length != 1 && length != w.len[a])
                w.compatible = false;
        }
    }
    for (int a = 0; a < kNdAxes; a++)
        w.len[a] = w.len[a] < batch.dst.dims[a] ? w.len[a] : batch.dst.dims[a];
    // Constant indices: a variable one would put the window in scratch memory on HIP.
    static_for<kNdAxes - 1>([&](auto f) {
        constexpr int a = kNdAxes - 2 - f;
        if (f >= batch.folded) return;
        w.len[kNdAxes - 1] *= w.len[a];
        w.len[a] = 1;
    });
    if (batch.folded > 0) static_for<N>([&](auto i) { w.step[i][kNdAxes - 1] = 1; });
    return w;
}

// Innermost length from which nd_fold leaves the axes alone: a row then fills the vector paths, and
// the remaining axes still give rows to share between threads.
constexpr int kNdLongRow = 128;

// How many axes, going outwards from the innermost, can merge into it because every tensor stores
// them contiguously with the same lengths. Stops once the row is long. Looks at the shapes only;
// nd_rois_foldable checks the ROIs.
template <int N>
int nd_foldable_axes(const NdBatch<N>& batch) {
    const NdDesc& dst = batch.dst;
    std::size_t length = dst.dims[kNdAxes - 1];
    int folded = 0;
    for (int a = kNdAxes - 2; a >= kNdAxes - dst.rank && length < kNdLongRow; a--) {
        bool contiguous = dst.strides[a] == length;
        for (const NdDesc& s : batch.src)
            contiguous = contiguous && s.rank == dst.rank && s.strides[a] == length &&
                         s.dims[a + 1] == dst.dims[a + 1];
        if (!contiguous) break;
        length *= dst.dims[a];
        folded++;
    }
    return folded;
}

// Whether every sample's ROIs allow folding that many axes: the sources cover the axes inside the
// outermost folded one in full, and have equal lengths along that one. batch.roi must be readable
// on the host.
template <int N>
bool nd_rois_foldable(const NdBatch<N>& batch, int folded) {
    const int outer = kNdAxes - 1 - folded;
    for (int b = 0; b < batch.dst.n; b++) {
        int outerLength = 0;
        for (int i = 0; i < N; i++) {
            const NdDesc& s = batch.src[i];
            const int lead = kNdAxes - s.rank;
            const Rpp32u* roi = batch.roi[i] ? batch.roi[i] + b * 2 * s.rank : nullptr;
            for (int a = outer; a < kNdAxes; a++) {
                const Rpp32u dim = s.dims[a], first = roi ? roi[a - lead] : 0,
                             count = roi ? roi[s.rank + a - lead] : dim;
                if (a > outer) {
                    if (first != 0 || count < dim) return false;
                    continue;
                }
                const Rpp32u begin = first < dim ? first : dim;
                const int length = count < dim - begin ? count : dim - begin;
                if (i > 0 && length != outerLength) return false;
                outerLength = length;
            }
        }
    }
    return true;
}

// Merges short innermost axes, such as the channels of a packed image, into longer rows where the
// memory allows it. The result of the call is the same. batch.roi must be readable on the host.
template <int N>
void nd_fold(NdBatch<N>& batch) {
    int folded = nd_foldable_axes(batch);
    while (folded > 0 && !nd_rois_foldable(batch, folded)) folded--;
    batch.folded = folded;
}

// Checks every sample before anything is written. Without broadcast, the sources' ROI lengths must
// also match. batch.roi must be readable on the host.
template <int N>
RppStatus nd_check_rois(const NdBatch<N>& batch, bool broadcast) {
    for (int b = 0; b < batch.dst.n; b++) {
        if (!nd_window(batch, b).compatible) return RPP_ERROR_INVALID_DIM_LENGTHS;
        if (broadcast) continue;
        for (int i = 1; i < N; i++) {
            const int rank = batch.src[0].rank;
            for (int a = rank; a < 2 * rank; a++) {
                if (batch.roi[0] && batch.roi[i] &&
                    batch.roi[0][b * 2 * rank + a] != batch.roi[i][b * 2 * rank + a])
                    return RPP_ERROR_INVALID_DIM_LENGTHS;
            }
        }
    }
    return RPP_SUCCESS;
}

}  // namespace rpp

#endif  // RPP_DRIVER_CORE_ND_HPP
