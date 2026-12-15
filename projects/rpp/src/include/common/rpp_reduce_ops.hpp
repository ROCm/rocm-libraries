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

#ifndef RPP_REDUCE_OPS_HPP
#define RPP_REDUCE_OPS_HPP

#include <cmath>

#include "rpp_kernel_math.hpp"

// Per-image reductions shared by the HOST and HIP reduce drivers, over stored values (I8 in
// [-128, 127], F16/F32 in [0, 1]).
//
// An op folds each element x of channel c into its kTerms accumulators, fold(acc, x, c); every
// accumulator merges with others by kCombine. finish(acc, channels, count, out) turns one image's
// merged accumulators, acc[c * kTerms + k] in double, into its results: one per channel, then the
// overall one for three channels. count is the number of pixels per channel.
//
// fold is written once for float and a vector type whose w* and arithmetic overloads ADL finds.

namespace rpp {

enum class ReduceCombine { Sum, Min, Max };

template <ReduceCombine C, typename V>
RPP_HOST_DEVICE inline V reduce_combine(V a, V b) {
    if constexpr (C == ReduceCombine::Sum)
        return a + b;
    else if constexpr (C == ReduceCombine::Min)
        return wmin(a, b);
    else
        return wmax(a, b);
}

template <ReduceCombine C>
RPP_HOST_DEVICE constexpr float reduce_identity() {
    return C == ReduceCombine::Sum   ? 0.0f
           : C == ReduceCombine::Min ? __builtin_huge_valf()
                                     : -__builtin_huge_valf();
}

// The same op for every image.
template <typename Op>
struct SameReduce {
    Op op;
    RPP_HOST_DEVICE Op operator()(int) const {
        return op;
    }
};

// out[c] = the sum of channel c, out[3] = the sum of all three.
template <typename Out>
struct SumReduce {
    static constexpr int kTerms = 1;
    static constexpr ReduceCombine kCombine = ReduceCombine::Sum;
    template <typename V>
    RPP_HOST_DEVICE void fold(V* acc, V x, int) const {
        acc[0] = acc[0] + x;
    }
    RPP_HOST_DEVICE void finish(const double* acc, int channels, double, Out* out) const {
        double total = 0.0;
        for (int c = 0; c < channels; c++) {
            out[c] = static_cast<Out>(acc[c]);
            total += acc[c];
        }
        if (channels == 3) out[3] = static_cast<Out>(total);
    }
};

// out[c] = the mean of channel c, out[3] = the mean of all three.
struct MeanReduce : SumReduce<Rpp32f> {
    RPP_HOST_DEVICE void finish(const double* acc, int channels, double count, Rpp32f* out) const {
        double total = 0.0;
        for (int c = 0; c < channels; c++) {
            out[c] = count > 0 ? static_cast<Rpp32f>(acc[c] / count) : 0.0f;
            total += acc[c];
        }
        if (channels == 3) out[3] = count > 0 ? static_cast<Rpp32f>(total / (3 * count)) : 0.0f;
    }
};

// out[c] = the min (or max) of channel c, out[3] = that of all three. Exact for every type.
template <typename Out, ReduceCombine C>
struct ExtremumReduce {
    static_assert(C != ReduceCombine::Sum, "min or max only");
    static constexpr int kTerms = 1;
    static constexpr ReduceCombine kCombine = C;
    template <typename V>
    RPP_HOST_DEVICE void fold(V* acc, V x, int) const {
        acc[0] = reduce_combine<C>(acc[0], x);
    }
    RPP_HOST_DEVICE void finish(const double* acc, int channels, double count, Out* out) const {
        double total = reduce_identity<C>();
        for (int c = 0; c < channels; c++) {
            out[c] = static_cast<Out>(count > 0 ? static_cast<float>(acc[c]) : 0.0f);
            total = reduce_combine<C>(total, acc[c]);
        }
        if (channels == 3) out[3] = static_cast<Out>(count > 0 ? static_cast<float>(total) : 0.0f);
    }
};

template <typename Out>
using MinReduce = ExtremumReduce<Out, ReduceCombine::Min>;
template <typename Out>
using MaxReduce = ExtremumReduce<Out, ReduceCombine::Max>;

// Population standard deviation about given means: out[c] about mean[c], out[3] of all three
// channels about mean[3]. Results are multiplied by scale.
struct StddevReduce {
    float mean[4];
    float scale;
    static constexpr int kTerms = 2;  // sum of (x - mean[c]), sum of (x - mean[c])^2
    static constexpr ReduceCombine kCombine = ReduceCombine::Sum;
    template <typename V>
    RPP_HOST_DEVICE void fold(V* acc, V x, int c) const {
        const V d = x - mean[c];
        acc[0] = acc[0] + d;
        acc[1] = acc[1] + d * d;
    }
    RPP_HOST_DEVICE void finish(const double* acc, int channels, double count, Rpp32f* out) const {
        if (count <= 0) {
            for (int c = 0; c < (channels == 3 ? 4 : 1); c++) out[c] = 0.0f;
            return;
        }
        // x - mean[3] = (x - mean[c]) + (mean[c] - mean[3]), so each channel's sum of squares
        // about mean[3] follows from its two terms.
        double overall = 0.0;
        for (int c = 0; c < channels; c++) {
            out[c] = static_cast<Rpp32f>(sqrt(acc[2 * c + 1] / count) * scale);
            const double dm = static_cast<double>(mean[c]) - mean[3];
            overall += acc[2 * c + 1] + 2.0 * dm * acc[2 * c] + count * dm * dm;
        }
        if (channels == 3) out[3] = static_cast<Rpp32f>(sqrt(overall / (3 * count)) * scale);
    }
};

// Image b's StddevReduce. meanTensor holds [R, G, B, overall] per image for three channels and one
// mean per image for one, the layout tensor_mean writes.
struct StddevParams {
    const Rpp32f* meanTensor;
    int channels;
    float scale;
    RPP_HOST_DEVICE StddevReduce operator()(int b) const {
        StddevReduce op{{0.0f, 0.0f, 0.0f, 0.0f}, scale};
        if (channels == 3)
            for (int k = 0; k < 4; k++) op.mean[k] = meanTensor[4 * b + k];
        else
            op.mean[0] = meanTensor[b];
        return op;
    }
};

}  // namespace rpp

#endif  // RPP_REDUCE_OPS_HPP
