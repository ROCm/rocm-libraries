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

#ifndef RPP_STENCIL_OPS_HPP
#define RPP_STENCIL_OPS_HPP

#include <cfloat>
#include <cmath>

#include "rppdefs.h"  // RPP_HOST_DEVICE

// Window ops shared by the HOST and HIP stencil drivers. An op maps a KxK window w, where w(i, j)
// for i, j in [0, k) is a neighbour in the working range, to one working-range value. The window
// yields float, or a vector type whose overloads of the w* helpers below are found by ADL.

namespace rpp {

constexpr int kMaxStencilSize = 9;

RPP_HOST_DEVICE inline float wmin(float a, float b) {
    return a < b ? a : b;
}
RPP_HOST_DEVICE inline float wmax(float a, float b) {
    return a > b ? a : b;
}
RPP_HOST_DEVICE inline float wsqrt(float x) {
    return sqrtf(x);
}
RPP_HOST_DEVICE inline float wexp(float x) {
    return expf(x);
}

// The mean of the window; any k.
struct BoxOp {
    int k;
    template <typename W>
    RPP_HOST_DEVICE auto operator()(const W& w) const {
        auto acc = w(0, 0);
        for (int i = 0; i < k; i++)
            for (int j = i == 0 ? 1 : 0; j < k; j++) acc = acc + w(i, j);
        return acc * (1.0f / static_cast<float>(k * k));
    }
};

// Weight g[i] * g[j] at (i, j).
struct SeparableOp {
    int k;
    float g[kMaxStencilSize];
    template <typename W>
    RPP_HOST_DEVICE auto operator()(const W& w) const {
        auto acc = row(w, 0) * g[0];
        for (int i = 1; i < k; i++) acc = acc + row(w, i) * g[i];
        return acc;
    }
    template <typename W>
    RPP_HOST_DEVICE auto row(const W& w, int i) const {
        auto acc = w(i, 0) * g[0];
        for (int j = 1; j < k; j++) acc = acc + w(i, j) * g[j];
        return acc;
    }
};

// Weight taps[i * k + j] * scale at (i, j).
struct ConvolveOp {
    int k;
    float scale;
    const float* taps;
    template <typename W>
    RPP_HOST_DEVICE auto operator()(const W& w) const {
        auto acc = w(0, 0) * taps[0];
        for (int i = 0; i < k; i++)
            for (int j = i == 0 ? 1 : 0; j < k; j++) acc = acc + w(i, j) * taps[i * k + j];
        return acc * scale;
    }
};

// The minimum (Max false) or maximum of the window.
template <bool Max>
struct ExtremumOp {
    int k;
    template <typename W>
    RPP_HOST_DEVICE auto operator()(const W& w) const {
        auto acc = w(0, 0);
        for (int i = 0; i < k; i++)
            for (int j = i == 0 ? 1 : 0; j < k; j++)
                acc = Max ? wmax(acc, w(i, j)) : wmin(acc, w(i, j));
        return acc;
    }
};

// The middle value of the window, by selecting the smallest values in turn.
struct MedianOp {
    int k;
    template <typename W>
    RPP_HOST_DEVICE auto operator()(const W& w) const {
        decltype(w(0, 0)) v[kMaxStencilSize * kMaxStencilSize];
        const int n = k * k;
        for (int i = 0; i < k; i++)
            for (int j = 0; j < k; j++) v[i * k + j] = w(i, j);
        for (int i = 0; i <= n / 2; i++)
            for (int j = i + 1; j < n; j++) {
                const auto a = v[i], b = v[j];
                v[i] = wmin(a, b);
                v[j] = wmax(a, b);
            }
        return v[n / 2];
    }
};

// The two taps[k * k] gradients combined by mode: 0 -> gx, 1 -> gy, 2 -> sqrt(gx^2 + gy^2).
struct GradientOp {
    int k, mode;
    const float* gxTaps;
    const float* gyTaps;
    template <typename W>
    RPP_HOST_DEVICE auto operator()(const W& w) const {
        auto gx = w(0, 0) * gxTaps[0];
        auto gy = w(0, 0) * gyTaps[0];
        for (int i = 0; i < k; i++)
            for (int j = i == 0 ? 1 : 0; j < k; j++) {
                const auto v = w(i, j);
                gx = gx + v * gxTaps[i * k + j];
                gy = gy + v * gyTaps[i * k + j];
            }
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
        const auto centre = w(k / 2, k / 2);
        auto num = centre * 0.0f, den = centre * 0.0f;
        for (int i = 0; i < k; i++)
            for (int j = 0; j < k; j++) {
                const auto v = w(i, j);
                const auto d = v - centre;
                const auto wt = wexp(d * d * -rangeScale) * (g[i] * g[j]);
                num = num + wt * v;
                den = den + wt;
            }
        return num / den;
    }
};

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

#endif  // RPP_STENCIL_OPS_HPP
