/*
MIT License

Copyright (c) 2019 - 2025 Advanced Micro Devices, Inc.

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

#include "bitwise_binary_op.hpp"
#include "host_tensor_executors.hpp"
#include "rpp_cpu_pointwise.hpp"

namespace {

// dst = src1 & src2, src1 | src2 or src1 ^ src2 on U8 bytes.
template <RpptBitwiseOp Kind>
struct BitwiseOp {
    float operator()(float a, float b) const {
        const int x = static_cast<int>(a), y = static_cast<int>(b);
        if constexpr (Kind == RPP_TENSOR_OP_AND)
            return x & y;
        else if constexpr (Kind == RPP_TENSOR_OP_OR)
            return x | y;
        else
            return x ^ y;
    }
};

}  // namespace

template <RpptBitwiseOp Kind>
struct rpp::HostByteOp<BitwiseOp<Kind>> {
    static constexpr bool enabled = true;
    static __m256i apply(const BitwiseOp<Kind>&, __m256i a, __m256i b) {
        if constexpr (Kind == RPP_TENSOR_OP_AND)
            return _mm256_and_si256(a, b);
        else if constexpr (Kind == RPP_TENSOR_OP_OR)
            return _mm256_or_si256(a, b);
        else
            return _mm256_xor_si256(a, b);
    }
};

RppStatus bitwise_binary_host_tensor(Rpp8u* srcPtr1, Rpp8u* srcPtr2, RpptDescPtr srcDescPtr,
                                     Rpp8u* dstPtr, RpptDescPtr dstDescPtr, RpptBitwiseOp op,
                                     RpptROIPtr roiTensorPtrSrc, RpptRoiType roiType,
                                     rpp::Handle& handle) {
    auto run = [&](auto kind) {
        return rpp::pointwise_host(srcPtr1, srcPtr2, srcDescPtr, dstPtr, dstDescPtr,
                                   roiTensorPtrSrc, roiType, handle,
                                   [](Rpp32u) { return BitwiseOp<decltype(kind)::value>{}; });
    };
    switch (op) {
        case RPP_TENSOR_OP_AND:
            return run(std::integral_constant<RpptBitwiseOp, RPP_TENSOR_OP_AND>{});
        case RPP_TENSOR_OP_OR:
            return run(std::integral_constant<RpptBitwiseOp, RPP_TENSOR_OP_OR>{});
        case RPP_TENSOR_OP_XOR:
            return run(std::integral_constant<RpptBitwiseOp, RPP_TENSOR_OP_XOR>{});
    }
    return RPP_ERROR_INVALID_ARGUMENTS;
}
