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

#ifndef RPP_DRIVER_CORE_HIP_SCHEDULE_HPP
#define RPP_DRIVER_CORE_HIP_SCHEDULE_HPP

#include <hip/hip_runtime.h>

namespace rpp {

/**
 * @brief Thread block shape of a HIP driver's kernel. Base of the HIP schedules that launch 2D blocks.
 *
 * To change the shape, specialize the driver's schedule in the operator's kernel file and derive
 * from HipBlockShape<X, Y>.
 *
 * @tparam X Threads per row. Each handles one group of adjacent pixels or elements, whose width the
 *           driver sets.
 * @tparam Y Rows per block. X * Y must not exceed 1024.
 */
template <int X = 16, int Y = 16>
struct HipBlockShape {
    static_assert(X > 0 && Y > 0 && X * Y <= 1024, "invalid HIP block dimensions");
    static constexpr int kBlockX = X, kBlockY = Y;

    static dim3 block() {
        return dim3(X, Y);
    }

    static dim3 grid(unsigned width, unsigned height, unsigned batch, unsigned groupWidth) {
        const unsigned tile = X * groupWidth;
        return dim3((width + tile - 1) / tile, (height + Y - 1) / Y, batch);
    }
};

}  // namespace rpp

#endif  // RPP_DRIVER_CORE_HIP_SCHEDULE_HPP
