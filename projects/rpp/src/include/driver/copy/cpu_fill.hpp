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
 * @file cpu_fill.hpp
 * @brief Writes the fill rectangles of a HOST copy map.
 */

#ifndef RPP_DRIVER_COPY_CPU_FILL_HPP
#define RPP_DRIVER_COPY_CPU_FILL_HPP

#include <algorithm>
#include <cstring>

#include "driver/copy/ops.hpp"
#include "driver/core/cpu/iteration.hpp"

namespace rpp {

// Writes row j of fill f into the output row dstRow.
template <typename D>
void fill_row_host(D* dstRow, PlaneSteps ds, int channels, const FillRect<D>& f, int j) {
    D* dst = dstRow + f.x * ds.w;
    const bool interleaved = static_cast<int>(ds.w) == channels && (channels == 1 || ds.c == 1);
    if (f.p) {
        const D* p = f.p + j * f.rowStep;
        if (interleaved && f.step == channels) {
            std::memcpy(dst, p, sizeof(D) * f.w * channels);
        } else {
            for (int c = 0; c < channels; c++)
                for (int i = 0; i < f.w; i++) dst[i * ds.w + c * ds.c] = p[i * f.step + c];
        }
    } else if (interleaved && channels == 3) {
        // Fixed-size copies of a 16-pixel pattern, which the compiler turns into vector stores.
        constexpr int kPx = 16;
        D pattern[3 * kPx];
        for (int i = 0; i < kPx; i++)
            for (int c = 0; c < 3; c++) pattern[3 * i + c] = f.color[c];
        int i = 0;
        for (; i + kPx <= f.w; i += kPx) std::memcpy(dst + 3 * i, pattern, sizeof pattern);
        std::memcpy(dst + 3 * i, pattern, sizeof(D) * 3 * (f.w - i));
    } else {
        for (int c = 0; c < channels; c++) std::fill_n(dst + c * ds.c, f.w, f.color[c]);
    }
}

}  // namespace rpp

#endif  // RPP_DRIVER_COPY_CPU_FILL_HPP
