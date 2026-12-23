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

#ifndef RPP_ARITHMETIC_SCALAR_SPEC_HPP
#define RPP_ARITHMETIC_SCALAR_SPEC_HPP

#include "dispatch/op_spec.hpp"

namespace rpp {

// fused_multiply_add_scalar, add_scalar, subtract_scalar and multiply_scalar.
struct ArithmeticScalarSpec {
    static constexpr auto supported =
        configs(config(src(DTypes{F32}, Layouts{NCDHW, NDHWC}),
                       dst(kSameDType, Layouts{NCDHW, NDHWC}, kSameLayout, kSameChannels)));

    // The kernels need the exact same layout, even for one channel.
    static RppStatus check(const DescView* d) {
        return d[0].layout == d[1].layout ? RPP_SUCCESS : RPP_ERROR_LAYOUT_MISMATCH;
    }
};

}  // namespace rpp

#endif  // RPP_ARITHMETIC_SCALAR_SPEC_HPP
