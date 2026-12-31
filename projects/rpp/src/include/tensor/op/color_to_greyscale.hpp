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
 * @file color_to_greyscale.hpp
 * @brief The weighted sum of color_to_greyscale, shared by HOST and HIP.
 */

#ifndef RPP_TENSOR_OP_COLOR_TO_GREYSCALE_HPP
#define RPP_TENSOR_OP_COLOR_TO_GREYSCALE_HPP

#include "driver/core/pixel_traits.hpp"

namespace rpp {

struct ToGreyscale {
    float r, g, b;
    template <typename V>
    RPP_HOST_DEVICE V operator()(V red, V green, V blue) const {
        return red * r + green * g + blue * b;
    }
};

template <>
struct PixelwiseToOneChannel<ToGreyscale> : std::true_type {};

struct ToGreyscaleParams {
    ToGreyscale op;
    RPP_HOST_DEVICE ToGreyscale operator()(int) const {
        return op;
    }
};

}  // namespace rpp

#endif  // RPP_TENSOR_OP_COLOR_TO_GREYSCALE_HPP
