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

#ifndef RPP_TEST_BITWISE_TENSOR_REF_H
#define RPP_TEST_BITWISE_TENSOR_REF_H

#include <rpp/rpp.h>

#include <cstddef>
#include <type_traits>

#include "framework/nd_config_param.hpp"
#include "framework/tensor_setup.hpp"

namespace rpptest {

/*
Reference model: tensor bitwise

RPP op
  rppt_tensor_and_tensor / rppt_tensor_or_tensor / rppt_tensor_xor_tensor
  (ND / Bitwise)

Description
  Element-wise bitwise combination of two N-dimensional tensors' stored bit
  patterns, with NumPy-style broadcasting: an operand axis of extent 1 is
  reused across the corresponding output axis.

Expression
  and   dst = a & b
  or    dst = a | b
  xor   dst = a ^ b

Per-type form
  The operation is on bits, not intensities: for signed I8 the byte is
  combined as-is. Results are bit-exact.
*/

enum class BitwiseTensorOp { And, Or, Xor };

template <typename T>
inline T bitwise_tensor_scalar(T a, T b, BitwiseTensorOp op) {
    using Bits = typename std::make_unsigned<T>::type;
    const Bits x = static_cast<Bits>(a);
    const Bits y = static_cast<Bits>(b);
    Bits r = 0;
    switch (op) {
        case BitwiseTensorOp::And:
            r = static_cast<Bits>(x & y);
            break;
        case BitwiseTensorOp::Or:
            r = static_cast<Bits>(x | y);
            break;
        case BitwiseTensorOp::Xor:
            r = static_cast<Bits>(x ^ y);
            break;
    }
    return static_cast<T>(r);
}

// Writes the ROI window of dst, at its origin. roi1/roi2 are begin[rank], length[rank] per sample.
template <typename T>
void bitwise_tensor_reference(const T* src1, const T* src2, T* dst, const RpptGenericDesc& out,
                              const RpptGenericDesc& s1, const RpptGenericDesc& s2,
                              const std::vector<Rpp32u>& roi1, const std::vector<Rpp32u>& roi2,
                              BitwiseTensorOp op) {
    NdDims window(out.numDims, 1);
    window[0] = out.dims[0];
    nd_merge_window(window, roi1);
    nd_merge_window(window, roi2);
    for_each_coord(window, [&](const NdDims& coord) {
        dst[nd_offset(out, coord)] = bitwise_tensor_scalar<T>(
            src1[nd_roi_offset(s1, roi1, coord)], src2[nd_roi_offset(s2, roi2, coord)], op);
    });
}

}  // namespace rpptest

#endif  // RPP_TEST_BITWISE_TENSOR_REF_H
