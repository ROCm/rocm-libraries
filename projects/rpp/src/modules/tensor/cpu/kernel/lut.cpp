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

#include "driver/pointwise/cpu.hpp"
#include "host_tensor_executors.hpp"

namespace {

// dst = table[src], indexed by src's working-range value (I8's is v + 128).
struct LookupOp {
    const float* table;  // 256 entries in dst's working range
    float operator()(float x) const {
        return table[static_cast<int>(x)];
    }
    rpp::vfloat8 operator()(rpp::vfloat8 x) const {
        return {_mm256_i32gather_ps(table, _mm256_cvttps_epi32(x.v), 4)};
    }
};

}  // namespace

namespace rpp {

// U8/I8 to the same type stays on bytes; table entries are written unchanged.
template <>
struct HostByteLut<LookupOp> : std::true_type {};
template <>
struct StoresUnclamped<LookupOp> : std::true_type {};

}  // namespace rpp

template <typename S, typename D>
RppStatus lut_host_tensor(S* srcPtr, RpptDescPtr srcDescPtr, D* dstPtr, RpptDescPtr dstDescPtr,
                          D* lutPtr, RpptROIPtr roiTensorPtrSrc, RpptRoiType roiType,
                          rpp::Handle& handle) {
    float table[256];
    for (int i = 0; i < 256; i++)
        table[i] = static_cast<float>(lutPtr[i]) + rpp::PixelTraits<D>::kOffset;
    return rpp::pointwise_host(srcPtr, srcDescPtr, dstPtr, dstDescPtr, roiTensorPtrSrc, roiType,
                               handle, [&](Rpp32u) { return LookupOp{table}; });
}

template RppStatus lut_host_tensor(Rpp8u*, RpptDescPtr, Rpp8u*, RpptDescPtr, Rpp8u*, RpptROIPtr,
                                   RpptRoiType, rpp::Handle&);
template RppStatus lut_host_tensor(Rpp8u*, RpptDescPtr, Rpp16f*, RpptDescPtr, Rpp16f*, RpptROIPtr,
                                   RpptRoiType, rpp::Handle&);
template RppStatus lut_host_tensor(Rpp8u*, RpptDescPtr, Rpp32f*, RpptDescPtr, Rpp32f*, RpptROIPtr,
                                   RpptRoiType, rpp::Handle&);
template RppStatus lut_host_tensor(Rpp8s*, RpptDescPtr, Rpp8s*, RpptDescPtr, Rpp8s*, RpptROIPtr,
                                   RpptRoiType, rpp::Handle&);
