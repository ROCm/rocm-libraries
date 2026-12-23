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
 * @file ops.hpp
 * @brief Neighbourhood filter operations shared by HOST and HIP stencil drivers.
 *
 * Defines window calculations, separable passes and kernel size selection for smoothing,
 * morphology, median and gradient filters.
 */

#ifndef RPP_DRIVER_STENCIL_OPS_HPP
#define RPP_DRIVER_STENCIL_OPS_HPP

#include <cfloat>
#include <cmath>
#include <type_traits>
#include <utility>

#include "driver/core/kernel_math.hpp"

// KxK neighbourhood ops shared by the HOST and HIP stencil drivers, in the working range.
//
// A separable op (kSeparable) reduces each row of the window and then the row results, with the
// same weights on both axes: finish(step(...step(first(x0, 0), x1, 1)...)). The drivers run it as
// two passes, so k is a runtime value.
//
// A window op maps a window w, where w(i, j) for i, j in [0, W::kSize) is a neighbour, to one
// value. kSize is a compile-time size, so the loops unroll and arrays stay in registers.
//
// Values are float or a vector type whose overloads of the w* helpers are found by ADL.

namespace rpp {

constexpr int kMaxStencilSize = 9;

template <typename Op, typename = void>
struct is_separable : std::false_type {};
template <typename Op>
struct is_separable<Op, std::void_t<decltype(Op::kSeparable)>> : std::true_type {};

// Calls fn(std::integral_constant<int, K>) for k = K in 3/5/7/9.
template <typename Fn>
RPP_HOST_DEVICE auto with_kernel_size(int k, const Fn& fn) {
    switch (k) {
        case 3:
            return fn(std::integral_constant<int, 3>{});
        case 5:
            return fn(std::integral_constant<int, 5>{});
        case 7:
            return fn(std::integral_constant<int, 7>{});
        default:
            return fn(std::integral_constant<int, 9>{});
    }
}

template <typename Fn, int... I>
RPP_FORCE_INLINE void static_for(const Fn& fn, std::integer_sequence<int, I...>) {
    (fn(std::integral_constant<int, I>{}), ...);
}

// Calls fn(std::integral_constant<int, t>) for t in [0, N), unrolled.
template <int N, typename Fn>
RPP_FORCE_INLINE void static_for(const Fn& fn) {
    static_for(fn, std::make_integer_sequence<int, N>{});
}

// The mean of the window; any k.
struct BoxOp {
    static constexpr bool kSeparable = true;
    int k;
    template <typename V>
    RPP_HOST_DEVICE V first(V v, int) const {
        return v;
    }
    template <typename V>
    RPP_HOST_DEVICE V step(V acc, V v, int) const {
        return acc + v;
    }
    template <typename V>
    RPP_HOST_DEVICE V finish(V acc) const {
        return acc * (1.0f / static_cast<float>(k * k));
    }
};

// Weight g[i] * g[j] at (i, j).
struct SeparableOp {
    static constexpr bool kSeparable = true;
    int k;
    float g[kMaxStencilSize];
    template <typename V>
    RPP_HOST_DEVICE V first(V v, int i) const {
        return v * g[i];
    }
    template <typename V>
    RPP_HOST_DEVICE V step(V acc, V v, int i) const {
        return acc + v * g[i];
    }
    template <typename V>
    RPP_HOST_DEVICE V finish(V acc) const {
        return acc;
    }
};

// The minimum (Max false) or maximum of the window.
template <bool Max>
struct ExtremumOp {
    static constexpr bool kSeparable = true;
    int k;
    template <typename V>
    RPP_HOST_DEVICE V first(V v, int) const {
        return v;
    }
    template <typename V>
    RPP_HOST_DEVICE V step(V acc, V v, int) const {
        return Max ? wmax(acc, v) : wmin(acc, v);
    }
    template <typename V>
    RPP_HOST_DEVICE V finish(V acc) const {
        return acc;
    }
};

// Weight taps[i * k + j] * scale at (i, j).
struct ConvolveOp {
    int k;
    float scale;
    float taps[kMaxStencilSize * kMaxStencilSize];
    template <typename W>
    RPP_HOST_DEVICE auto operator()(const W& w) const {
        constexpr int K = W::kSize;
        auto acc = w(0, 0) * taps[0];
        static_for<K * K - 1>([&](auto u) {
            constexpr int t = u + 1;
            acc = acc + w(t / K, t % K) * taps[t];
        });
        return acc * scale;
    }
};

// Orders a, b as min, max.
template <typename V>
RPP_FORCE_INLINE void min_max(V& a, V& b) {
    const V lo = wmin(a, b);
    b = wmax(a, b);
    a = lo;
}

// A comparator network over pairs (P[0], P[1]), (P[2], P[3]), ...
template <int... P>
struct Network {
    template <typename V>
    RPP_FORCE_INLINE static void run(V* v) {
        run(v, std::make_index_sequence<sizeof...(P) / 2>{});
    }
    template <typename V, std::size_t... I>
    RPP_FORCE_INLINE static void run(V* v, std::index_sequence<I...>) {
        constexpr int p[] = {P...};
        (min_max(v[p[2 * I]], v[p[2 * I + 1]]), ...);
    }
};

// Leave the median of 9 and 25 values at index 4 and 12.
using Median3Network = Network<1, 2, 4, 5, 7, 8, 0, 1, 3, 4, 6, 7, 1, 2, 4, 5, 7, 8, 0, 3, 5, 8, 4,
                               7, 3, 6, 1, 4, 2, 5, 4, 7, 4, 2, 6, 4, 4, 2>;
using Median5Network =
    Network<1, 2, 0, 1, 1, 2, 4, 5, 3, 4, 4, 5, 0, 3, 2, 5, 2, 3, 1, 4, 1, 2, 3, 4, 7, 8, 6, 7, 7,
            8, 10, 11, 9, 10, 10, 11, 6, 9, 8, 11, 8, 9, 7, 10, 7, 8, 9, 10, 0, 6, 4, 10, 4, 6, 2,
            8, 2, 4, 6, 8, 1, 7, 5, 11, 5, 7, 3, 9, 3, 5, 7, 9, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 13,
            14, 12, 13, 13, 14, 16, 17, 15, 16, 16, 17, 12, 15, 14, 17, 14, 15, 13, 16, 13, 14, 15,
            16, 19, 20, 18, 19, 19, 20, 21, 22, 23, 24, 21, 23, 22, 24, 22, 23, 18, 21, 20, 23, 20,
            21, 19, 22, 22, 24, 19, 20, 21, 22, 23, 24, 12, 18, 16, 22, 16, 18, 14, 20, 20, 24, 14,
            16, 18, 20, 22, 24, 13, 19, 17, 23, 17, 19, 15, 21, 15, 17, 19, 21, 13, 14, 15, 16, 17,
            18, 19, 20, 21, 22, 23, 24, 0, 12, 8, 20, 8, 12, 4, 16, 16, 24, 12, 16, 2, 14, 10, 22,
            10, 14, 6, 18, 6, 10, 10, 12, 1, 13, 9, 21, 9, 13, 5, 17, 13, 17, 3, 15, 11, 23, 11, 15,
            7, 19, 7, 11, 11, 13, 11, 12>;

// Comparators (a[t], b[t]) for t in [0, count), built at compile time.
struct ComparatorList {
    int count;
    int a[1024], b[1024];
    constexpr void add(int x, int y) {
        a[count] = x;
        b[count] = y;
        count++;
    }
    // Batcher's odd-even merge sort of the n positions idx[0], ..., idx[n - 1].
    constexpr void sort(const int* idx, int n) {
        for (int p = 1; p < n; p *= 2)
            for (int k = p; k >= 1; k /= 2)
                for (int j = k % p; j + k < n; j += 2 * k)
                    for (int i = 0; i < k && i < n - j - k; i++)
                        if ((i + j) / (2 * p) == (i + j + k) / (2 * p))
                            add(idx[i + j], idx[i + j + k]);
    }
};

struct SelectionNetwork {
    ComparatorList cmp;
    int result;
};

// After sorting every column and then every row of a KxK window, position (i, j) has at least
// (i+1)(j+1)-1 values at or below it and (K-i)(K-j)-1 at or above it. Only a band of positions
// can then hold the median, and as the band is symmetric the median is the band's middle value.
constexpr SelectionNetwork make_median_network(int k) {
    SelectionNetwork s{};
    const int half = k * k / 2;
    int idx[kMaxStencilSize * kMaxStencilSize] = {};
    for (int j = 0; j < k; j++) {
        for (int i = 0; i < k; i++) idx[i] = i * k + j;
        s.cmp.sort(idx, k);
    }
    for (int i = 0; i < k; i++) {
        for (int j = 0; j < k; j++) idx[j] = i * k + j;
        s.cmp.sort(idx, k);
    }
    int n = 0;
    for (int t = 0; t < k * k; t++) {
        const int i = t / k, j = t % k;
        if ((i + 1) * (j + 1) <= half + 1 && (k - i) * (k - j) <= half + 1) idx[n++] = t;
    }
    s.cmp.sort(idx, n);
    s.result = idx[n / 2];

    // Drop the comparators that do not reach the result.
    bool live[kMaxStencilSize * kMaxStencilSize] = {};
    bool keep[1024] = {};
    live[s.result] = true;
    for (int t = s.cmp.count - 1; t >= 0; t--) {
        if (live[s.cmp.a[t]] || live[s.cmp.b[t]]) {
            keep[t] = live[s.cmp.a[t]] = live[s.cmp.b[t]] = true;
        }
    }
    int kept = 0;
    for (int t = 0; t < s.cmp.count; t++) {
        if (keep[t]) {
            s.cmp.a[kept] = s.cmp.a[t];
            s.cmp.b[kept] = s.cmp.b[t];
            kept++;
        }
    }
    s.cmp.count = kept;
    return s;
}

template <int K>
struct MedianNetwork {
    static constexpr SelectionNetwork kNetwork = make_median_network(K);
};

// The middle value of the window: hand-written networks for 3x3 and 5x5, else MedianNetwork.
struct MedianOp {
    int k;
    template <typename W>
    RPP_HOST_DEVICE auto operator()(const W& w) const {
        constexpr int K = W::kSize, N = K * K;
        decltype(w(0, 0)) v[N];
        static_for<N>([&](auto t) { v[t] = w(t / K, t % K); });
        if constexpr (K == 3) {
            Median3Network::run(v);
            return v[N / 2];
        } else if constexpr (K == 5) {
            Median5Network::run(v);
            return v[N / 2];
        } else {
            using Net = MedianNetwork<K>;
            constexpr int r = Net::kNetwork.result;
#if defined(__HIP_DEVICE_COMPILE__)
            // Unrolled, so v stays in registers.
            static_for<Net::kNetwork.cmp.count>([&](auto t) {
                constexpr int a = Net::kNetwork.cmp.a[t], b = Net::kNetwork.cmp.b[t];
                min_max(v[a], v[b]);
            });
#else
            // v outgrows the vector registers here; a loop keeps the code small.
            for (int t = 0; t < Net::kNetwork.cmp.count; t++)
                min_max(v[Net::kNetwork.cmp.a[t]], v[Net::kNetwork.cmp.b[t]]);
#endif
            return v[r];
        }
    }
};

// The two taps[k * k] gradients combined by mode: 0 -> gx, 1 -> gy, 2 -> sqrt(gx^2 + gy^2).
struct GradientOp {
    int k, mode;
    float gxTaps[kMaxStencilSize * kMaxStencilSize];
    float gyTaps[kMaxStencilSize * kMaxStencilSize];
    template <typename W>
    RPP_HOST_DEVICE auto operator()(const W& w) const {
        constexpr int K = W::kSize;
        auto gx = w(0, 0) * gxTaps[0];
        auto gy = w(0, 0) * gyTaps[0];
        static_for<K * K - 1>([&](auto u) {
            constexpr int t = u + 1;
            const auto v = w(t / K, t % K);
            gx = gx + v * gxTaps[t];
            gy = gy + v * gyTaps[t];
        });
        if (mode == 0) return gx;
        if (mode == 1) return gy;
        return wsqrt(gx * gx + gy * gy);
    }
};

// Spatial weight g[i] * g[j] times the range weight exp(-(v - centre)^2 * rangeScale), normalized.
struct BilateralOp {
    int k;
    float rangeScale;
    float g[kMaxStencilSize];
    template <typename W>
    RPP_HOST_DEVICE auto operator()(const W& w) const {
        constexpr int K = W::kSize;
        const auto centre = w(K / 2, K / 2);
        auto num = centre * 0.0f, den = centre * 0.0f;
        static_for<K * K>([&](auto t) {
            constexpr int i = t / K, j = t % K;
            const auto v = w(i, j);
            const auto d = v - centre;
            const auto wt = wexp(d * d * -rangeScale) * (g[i] * g[j]);
            num = num + wt * v;
            den = den + wt;
        });
        return num / den;
    }
};

// The ops hold their taps by value: a pointer into a HIP kernel argument pushes the argument to
// per-lane scratch.
RPP_HOST_DEVICE inline ConvolveOp make_convolve_op(int k, float scale, const float* taps) {
    ConvolveOp op{k, scale, {}};
    static_for<kMaxStencilSize * kMaxStencilSize>([&](auto t) {
        if (t < k * k) op.taps[t] = taps[t];
    });
    return op;
}

RPP_HOST_DEVICE inline GradientOp make_gradient_op(int k, int mode, const float* gx,
                                                   const float* gy) {
    GradientOp op{k, mode, {}, {}};
    static_for<kMaxStencilSize * kMaxStencilSize>([&](auto t) {
        if (t < k * k) {
            op.gxTaps[t] = gx[t];
            op.gyTaps[t] = gy[t];
        }
    });
    return op;
}

// 1 / (2 sigma^2) for BilateralOp, capped so a vanishing sigma keeps the centre weight at 1.
RPP_HOST_DEVICE inline float bilateral_range_scale(float sigma) {
    const double s = 1.0 / (2.0 * static_cast<double>(sigma) * sigma);
    return s > FLT_MAX ? FLT_MAX : static_cast<float>(s);
}

// g[i] = exp(-(i - k/2)^2 / (2 sigma^2)), normalized to sum to 1.
RPP_HOST_DEVICE inline void gaussian_weights(int k, float sigma, float* g) {
    float sum = 0.0f;
    for (int i = 0; i < k; i++) {
        const float d = static_cast<float>(i - k / 2);
        g[i] = expf(-d * d / (2.0f * sigma * sigma));
        sum += g[i];
    }
    for (int i = 0; i < k; i++) g[i] /= sum;
}

}  // namespace rpp

#endif  // RPP_DRIVER_STENCIL_OPS_HPP
