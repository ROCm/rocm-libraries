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

#include <algorithm>

#include "driver/pixelwise/cpu.hpp"
#include "host_tensor_executors.hpp"

namespace {

// Output channel i takes source channel p[i]; out-of-range entries are clamped to 2.
struct ChannelPermuteOp {
    Rpp32u p[3];
    template <typename V>
    void operator()(V& r, V& g, V& b) const {
        const V c[3] = {r, g, b};
        r = c[p[0]];
        g = c[p[1]];
        b = c[p[2]];
    }
};

}  // namespace

namespace rpp {

// Values are moved as they are, including floats outside [0, 1].
template <>
struct StoresUnclamped<ChannelPermuteOp> : std::true_type {};

// A permutation is exact on raw bytes, so U8 and I8 skip the f32 widening.
template <>
struct HostBytePixelOp<ChannelPermuteOp> {
    static constexpr bool enabled = true;
    static void apply(const ChannelPermuteOp& op, __m256i& r, __m256i& g, __m256i& b) {
        const __m256i c[3] = {r, g, b};
        r = c[op.p[0]];
        g = c[op.p[1]];
        b = c[op.p[2]];
    }
};

}  // namespace rpp

template <typename T>
RppStatus channel_permute_host_tensor(T* srcPtr, RpptDescPtr srcDescPtr, T* dstPtr,
                                      RpptDescPtr dstDescPtr, Rpp32u* permutationTensor,
                                      rpp::Handle& handle) {
    return rpp::pixelwise_host(
        srcPtr, srcDescPtr, dstPtr, dstDescPtr, nullptr, RpptRoiType::XYWH, handle, [&](Rpp32u b) {
            const Rpp32u* p = permutationTensor + b * 3;
            return ChannelPermuteOp{{std::min(p[0], 2u), std::min(p[1], 2u), std::min(p[2], 2u)}};
        });
}

template RppStatus channel_permute_host_tensor(Rpp8u*, RpptDescPtr, Rpp8u*, RpptDescPtr, Rpp32u*,
                                               rpp::Handle&);
template RppStatus channel_permute_host_tensor(Rpp16f*, RpptDescPtr, Rpp16f*, RpptDescPtr, Rpp32u*,
                                               rpp::Handle&);
template RppStatus channel_permute_host_tensor(Rpp32f*, RpptDescPtr, Rpp32f*, RpptDescPtr, Rpp32u*,
                                               rpp::Handle&);
template RppStatus channel_permute_host_tensor(Rpp8s*, RpptDescPtr, Rpp8s*, RpptDescPtr, Rpp32u*,
                                               rpp::Handle&);
