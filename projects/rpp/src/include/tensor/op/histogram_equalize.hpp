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
 * @file histogram_equalize.hpp
 * @brief The math of histogram_equalize, shared by HOST and HIP: the gray value that is counted,
 * the table built from the counts, and the pixel ops that apply it.
 *
 * Three-channel images equalize the luma of BT.601 full-range YCbCr and keep the chroma; all three
 * are rounded to bytes, as in an 8-bit YCbCr pipeline.
 */

#ifndef RPP_TENSOR_OP_HISTOGRAM_EQUALIZE_HPP
#define RPP_TENSOR_OP_HISTOGRAM_EQUALIZE_HPP

#include "driver/core/kernel_math.hpp"
#if RPP_BACKEND_HIP
#include "driver/core/hip/vector_math.hpp"
#endif

namespace rpp {

constexpr int kHistogramBins = 256;

template <typename V>
RPP_HOST_DEVICE inline V byte_value(V x) {
    return wmin(wmax(wrint(x), 0.0f), 255.0f);
}

template <typename V>
RPP_HOST_DEVICE inline V luma_byte(V r, V g, V b) {
    return byte_value(r * 0.299f + g * 0.587f + b * 0.114f);
}

// lut[v] = round((cdf[v] - cdfMin) / (N - cdfMin) * 255), or v when a single value fills the ROI.
RPP_HOST_DEVICE inline void equalize_table(const unsigned int* hist, float* lut) {
    unsigned int total = 0, cdfMin = 0;
    for (int v = 0; v < kHistogramBins; v++) {
        total += hist[v];
        if (cdfMin == 0) cdfMin = hist[v];
    }
    const double denom = static_cast<double>(total - cdfMin);
    unsigned int cdf = 0;
    for (int v = 0; v < kHistogramBins; v++) {
        cdf += hist[v];
        const float mapped =
            denom > 0 ? static_cast<float>((static_cast<double>(cdf) - cdfMin) / denom * 255.0)
                      : static_cast<float>(v);
        lut[v] = byte_value(mapped);
    }
}

struct EqualizeGray {
    const float* lut;
    template <typename V>
    RPP_HOST_DEVICE V operator()(V x) const {
        return load_at(lut, x);
    }
};

struct EqualizeRgb {
    const float* lut;
    template <typename V>
    RPP_HOST_DEVICE void operator()(V& r, V& g, V& b) const {
        const V cb = byte_value(r * -0.168736f - g * 0.331264f + b * 0.5f + 128.0f) - 128.0f;
        const V cr = byte_value(r * 0.5f - g * 0.418688f - b * 0.081312f + 128.0f) - 128.0f;
        const V y = load_at(lut, luma_byte(r, g, b));
        r = byte_value(y + cr * 1.402f);
        g = byte_value(y - cb * 0.344136f - cr * 0.714136f);
        b = byte_value(y + cb * 1.772f);
    }
};

// Image b's op over its table in luts.
template <typename Op>
struct EqualizeParams {
    const float* luts;
    RPP_HOST_DEVICE Op operator()(int b) const {
        return {luts + b * kHistogramBins};
    }
};

}  // namespace rpp

#endif  // RPP_TENSOR_OP_HISTOGRAM_EQUALIZE_HPP
