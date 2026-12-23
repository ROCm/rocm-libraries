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

#ifndef RPP_TEST_ARITHMETIC_TENSOR_REF_H
#define RPP_TEST_ARITHMETIC_TENSOR_REF_H

#include <rpp/rpp.h>

#include <cmath>
#include <cstddef>
#include <limits>
#include <type_traits>

#include "framework/intensity.hpp"
#include "framework/nd_config_param.hpp"
#include "framework/tensor_setup.hpp"

namespace rpptest {

/*
Reference model: tensor arithmetic

RPP op
  rppt_tensor_add_tensor / rppt_tensor_subtract_tensor /
  rppt_tensor_multiply_tensor / rppt_tensor_divide_tensor
  (ND / Arithmetic)

Description
  Element-wise arithmetic between two N-dimensional tensors, with NumPy-style
  broadcasting: for every axis the two inputs must either have the same length
  or one must be 1, and an operand axis of extent 1 is reused across the
  corresponding output axis. Arithmetic is carried in double and quantized
  once, at the store.

Expression
  add   dst = a + b
  sub   dst = a - b
  mul   dst = a * b
  div   dst = a / b

Per-type form
  - add, sub and mul keep the source type; integer types saturate to its range.
  - div always writes F32, and a zero divisor gives 0.
  - Floating-point types are NOT clamped; these are generic ND tensors, not
    image intensities.
*/

enum class ArithmeticTensorOp { Add, Subtract, Multiply, Divide };

inline double arithmetic_tensor_scalar(double a, double b, ArithmeticTensorOp op) {
    switch (op) {
        case ArithmeticTensorOp::Add:
            return a + b;
        case ArithmeticTensorOp::Subtract:
            return a - b;
        case ArithmeticTensorOp::Multiply:
            return a * b;
        case ArithmeticTensorOp::Divide:
            return b == 0.0 ? 0.0 : a / b;
    }
    return 0.0;
}

// Rpp16f is a class type, so it takes the non-integral branch.
template <typename T>
T arithmetic_tensor_store(double v) {
    if constexpr (std::is_integral_v<T>) {
        const double lo = static_cast<double>(std::numeric_limits<T>::lowest());
        const double hi = static_cast<double>(std::numeric_limits<T>::max());
        return static_cast<T>(clampd(std::nearbyint(v), lo, hi));
    } else {
        return from_double<T>(v);
    }
}

// Writes the ROI window of dst, at its origin. roi1/roi2 are begin[rank], length[rank] per sample.
template <typename T, typename D>
void arithmetic_tensor_reference(const T* src1, const T* src2, D* dst, const RpptGenericDesc& out,
                                 const RpptGenericDesc& s1, const RpptGenericDesc& s2,
                                 const std::vector<Rpp32u>& roi1, const std::vector<Rpp32u>& roi2,
                                 ArithmeticTensorOp op) {
    NdDims window(out.numDims, 1);
    window[0] = out.dims[0];
    nd_merge_window(window, roi1);
    nd_merge_window(window, roi2);
    for_each_coord(window, [&](const NdDims& coord) {
        const double a = to_double(src1[nd_roi_offset(s1, roi1, coord)]);
        const double b = to_double(src2[nd_roi_offset(s2, roi2, coord)]);
        dst[nd_offset(out, coord)] = arithmetic_tensor_store<D>(arithmetic_tensor_scalar(a, b, op));
    });
}

}  // namespace rpptest

#endif  // RPP_TEST_ARITHMETIC_TENSOR_REF_H
