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

#include "host_tensor_executors.hpp"
#include "posterize_op.hpp"
#include "rpp_cpu_pointwise.hpp"

namespace rpp {

// Posterize masks whole bytes. I8 is the U8 intensity with its top bit flipped, so flip, mask and
// flip back.
template <typename T>
struct HostByteOp<PosterizeOp, T> {
    static constexpr bool enabled = sizeof(T) == 1;
    static __m256i apply(const PosterizeOp& op, __m256i x) {
        const __m256i mask = _mm256_set1_epi8(static_cast<char>(op.mask));
        if constexpr (std::is_same_v<T, Rpp8s>) {
            const __m256i top = _mm256_set1_epi8(static_cast<char>(0x80));
            return _mm256_xor_si256(_mm256_and_si256(_mm256_xor_si256(x, top), mask), top);
        }
        return _mm256_and_si256(x, mask);
    }
};

}  // namespace rpp

template <typename T>
RppStatus posterize_host_tensor(T* srcPtr, RpptDescPtr srcDescPtr, T* dstPtr,
                                RpptDescPtr dstDescPtr, Rpp8u* posterizeLevelBits,
                                RpptROIPtr roiTensorPtrSrc, RpptRoiType roiType,
                                rpp::Handle& handle) {
    return rpp::pointwise_host(srcPtr, srcDescPtr, dstPtr, dstDescPtr, roiTensorPtrSrc, roiType,
                               handle, rpp::PosterizeParams<T>{posterizeLevelBits});
}

template RppStatus posterize_host_tensor(Rpp8u*, RpptDescPtr, Rpp8u*, RpptDescPtr, Rpp8u*,
                                         RpptROIPtr, RpptRoiType, rpp::Handle&);
template RppStatus posterize_host_tensor(Rpp16f*, RpptDescPtr, Rpp16f*, RpptDescPtr, Rpp8u*,
                                         RpptROIPtr, RpptRoiType, rpp::Handle&);
template RppStatus posterize_host_tensor(Rpp32f*, RpptDescPtr, Rpp32f*, RpptDescPtr, Rpp8u*,
                                         RpptROIPtr, RpptRoiType, rpp::Handle&);
template RppStatus posterize_host_tensor(Rpp8s*, RpptDescPtr, Rpp8s*, RpptDescPtr, Rpp8u*,
                                         RpptROIPtr, RpptRoiType, rpp::Handle&);
