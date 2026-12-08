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
#include "hip_tensor_executors.hpp"
#include "rpp_hip_pointwise.hpp"

namespace {

// dst = src1 & src2, src1 | src2 or src1 ^ src2 on U8 values.
template <RpptBitwiseOp Kind>
struct BitwiseHipOp {
    __device__ static float bits(float a, float b) {
        const uint x = static_cast<uint>(a), y = static_cast<uint>(b);
        if constexpr (Kind == RPP_TENSOR_OP_AND)
            return x & y;
        else if constexpr (Kind == RPP_TENSOR_OP_OR)
            return x | y;
        else
            return x ^ y;
    }
    __device__ float4 operator()(float4 a, float4 b) const {
        return make_float4(bits(a.x, b.x), bits(a.y, b.y), bits(a.z, b.z), bits(a.w, b.w));
    }
};

template <RpptBitwiseOp Kind>
struct BitwiseHipParams {
    __device__ BitwiseHipOp<Kind> operator()(int) const {
        return {};
    }
};

}  // namespace

RppStatus hip_exec_bitwise_binary_tensor(Rpp8u* srcPtr1, Rpp8u* srcPtr2, RpptDescPtr srcDescPtr,
                                         Rpp8u* dstPtr, RpptDescPtr dstDescPtr, RpptBitwiseOp op,
                                         RpptROIPtr roiTensorPtrSrc, RpptRoiType roiType,
                                         rpp::Handle& handle) {
    auto run = [&](auto kind) {
        return rpp::pointwise_hip(srcPtr1, srcPtr2, srcDescPtr, dstPtr, dstDescPtr, roiTensorPtrSrc,
                                  roiType, handle, BitwiseHipParams<decltype(kind)::value>{});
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
