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
 * @file border.hpp
 * @brief Border policies shared by HOST and HIP samplers.
 *
 * Resolves sample indices outside the ROI and folds periodic coordinates. An index of -1
 * selects the constant black border.
 */

#ifndef RPP_DRIVER_CORE_BORDER_HPP
#define RPP_DRIVER_CORE_BORDER_HPP

#include <type_traits>

#include "driver/core/kernel_math.hpp"

// Border handling shared by the HOST and HIP drivers: what an index outside an image's ROI reads.

namespace rpp {

// An image's ROI in XYWH.
struct RoiXywh {
    int x0, y0, w, h;
};

enum class BorderMode { Constant, Replicate, Reflect, Reflect101, Wrap };

// Border policies over an axis of n texels. index(i, n) is the texel an index outside [0, n) reads,
// or -1 for the constant (black). fold(s, n) moves a coordinate of a periodic border into one
// period without changing what it samples, so its taps land next to the ROI.
template <BorderMode B>
struct BorderPolicy;

template <>
struct BorderPolicy<BorderMode::Constant> {
    RPP_HOST_DEVICE static int index(int, int) {
        return -1;
    }
    template <typename V>
    RPP_HOST_DEVICE static V fold(V s, int) {
        return s;
    }
};

template <>
struct BorderPolicy<BorderMode::Replicate> {
    RPP_HOST_DEVICE static int index(int i, int n) {
        return i < 0 ? 0 : n - 1;
    }
    template <typename V>
    RPP_HOST_DEVICE static V fold(V s, int) {
        return s;
    }
};

template <>
struct BorderPolicy<BorderMode::Wrap> {
    RPP_HOST_DEVICE static int index(int i, int n) {
        return ((i % n) + n) % n;
    }
    template <typename V>
    RPP_HOST_DEVICE static V fold(V s, int n) {
        const float fn = static_cast<float>(n);
        return s - wfloor(s * (1.0f / fn)) * fn;
    }
};

// Mirrors about the outer edges of the end texels, which repeat.
template <>
struct BorderPolicy<BorderMode::Reflect> {
    RPP_HOST_DEVICE static int index(int i, int n) {
        const int p = ((i % (2 * n)) + 2 * n) % (2 * n);
        return p < n ? p : 2 * n - 1 - p;
    }
    template <typename V>
    RPP_HOST_DEVICE static V fold(V s, int n) {
        const float fn = static_cast<float>(n);
        V u = s + 0.5f;
        u = u - wfloor(u * (0.5f / fn)) * (2.0f * fn);
        return fn - wabs(u - fn) - 0.5f;
    }
};

// Mirrors about the centres of the end texels, which do not repeat.
template <>
struct BorderPolicy<BorderMode::Reflect101> {
    RPP_HOST_DEVICE static int index(int i, int n) {
        if (n == 1) return 0;
        const int p = ((i % (2 * n - 2)) + 2 * n - 2) % (2 * n - 2);
        return p < n ? p : 2 * n - 2 - p;
    }
    template <typename V>
    RPP_HOST_DEVICE static V fold(V s, int n) {
        if (n == 1) return s * 0.0f;
        const float m = static_cast<float>(n - 1);
        const V u = s - wfloor(s * (0.5f / m)) * (2.0f * m);
        return m - wabs(u - m);
    }
};

// Index i resolved into [0, n), or -1 where it reads the constant.
template <BorderMode B>
RPP_HOST_DEVICE inline int resolve_index(int i, int n) {
    return (i >= 0 && i < n) ? i : BorderPolicy<B>::index(i, n);
}

// Calls fn(std::integral_constant<BorderMode, B>{}) for a runtime border type.
template <typename Fn>
RppStatus with_border(RpptImageBorderType border, const Fn& fn) {
    switch (border) {
        case RpptImageBorderType::REPLICATE:
            return fn(std::integral_constant<BorderMode, BorderMode::Replicate>{});
        case RpptImageBorderType::CONSTANT:
            return fn(std::integral_constant<BorderMode, BorderMode::Constant>{});
        case RpptImageBorderType::REFLECT_NO_EDGE:
            return fn(std::integral_constant<BorderMode, BorderMode::Reflect101>{});
        default:
            return RPP_ERROR_NOT_IMPLEMENTED;
    }
}

}  // namespace rpp

#endif  // RPP_DRIVER_CORE_BORDER_HPP
