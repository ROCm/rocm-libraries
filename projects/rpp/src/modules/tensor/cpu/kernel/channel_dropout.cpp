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

#include "driver/pixelwise/cpu.hpp"
#include "driver/pointwise/cpu.hpp"
#include "host_tensor_executors.hpp"

namespace {

// Keeps channel c where keep[c] is set and blacks it out otherwise. One-channel images use keep[0].
template <typename T>
struct ChannelDropoutOp {
    bool keep[3];
    template <typename V>
    V operator()(V x) const {
        return keep[0] ? x : V{};
    }
    template <typename V>
    void operator()(V& r, V& g, V& b) const {
        r = keep[0] ? r : V{};
        g = keep[1] ? g : V{};
        b = keep[2] ? b : V{};
    }
};

template <typename T>
__m256i keep_bytes(__m256i x, bool keep) {
    return keep ? x : _mm256_set1_epi8(static_cast<char>(rpp::zero_intensity<T>()));
}

}  // namespace

namespace rpp {

// Kept channels are copied as they are, including floats outside [0, 1].
template <typename T>
struct StoresUnclamped<ChannelDropoutOp<T>> : std::true_type {};

// Dropping a channel is exact on raw bytes, so U8 and I8 skip the f32 widening.
template <typename T>
struct HostByteOp<ChannelDropoutOp<T>> {
    static constexpr bool enabled = sizeof(T) == 1;
    static __m256i apply(const ChannelDropoutOp<T>& op, __m256i x) {
        return keep_bytes<T>(x, op.keep[0]);
    }
};
template <typename T>
struct HostBytePixelOp<ChannelDropoutOp<T>> {
    static constexpr bool enabled = sizeof(T) == 1;
    static void apply(const ChannelDropoutOp<T>& op, __m256i& r, __m256i& g, __m256i& b) {
        r = keep_bytes<T>(r, op.keep[0]);
        g = keep_bytes<T>(g, op.keep[1]);
        b = keep_bytes<T>(b, op.keep[2]);
    }
};

}  // namespace rpp

template <typename T>
RppStatus channel_dropout_host_tensor(T* srcPtr, RpptDescPtr srcDescPtr, T* dstPtr,
                                      RpptDescPtr dstDescPtr, Rpp8u* dropoutTensor,
                                      RpptROIPtr roiTensorPtrSrc, RpptRoiType roiType,
                                      rpp::Handle& handle) {
    const Rpp32u channels = srcDescPtr->c;
    auto makeOp = [&](Rpp32u b) {
        ChannelDropoutOp<T> op{};
        for (Rpp32u c = 0; c < channels; c++) op.keep[c] = dropoutTensor[b * channels + c] != 0;
        return op;
    };
    if (channels == 1)
        return rpp::pointwise_host(srcPtr, srcDescPtr, dstPtr, dstDescPtr, roiTensorPtrSrc, roiType,
                                   handle, makeOp);
    return rpp::pixelwise_host(srcPtr, srcDescPtr, dstPtr, dstDescPtr, roiTensorPtrSrc, roiType,
                               handle, makeOp);
}

template RppStatus channel_dropout_host_tensor(Rpp8u*, RpptDescPtr, Rpp8u*, RpptDescPtr, Rpp8u*,
                                               RpptROIPtr, RpptRoiType, rpp::Handle&);
template RppStatus channel_dropout_host_tensor(Rpp16f*, RpptDescPtr, Rpp16f*, RpptDescPtr, Rpp8u*,
                                               RpptROIPtr, RpptRoiType, rpp::Handle&);
template RppStatus channel_dropout_host_tensor(Rpp32f*, RpptDescPtr, Rpp32f*, RpptDescPtr, Rpp8u*,
                                               RpptROIPtr, RpptRoiType, rpp::Handle&);
template RppStatus channel_dropout_host_tensor(Rpp8s*, RpptDescPtr, Rpp8s*, RpptDescPtr, Rpp8u*,
                                               RpptROIPtr, RpptRoiType, rpp::Handle&);
