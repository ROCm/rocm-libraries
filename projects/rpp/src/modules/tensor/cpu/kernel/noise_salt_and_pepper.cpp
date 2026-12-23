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

#include "driver/spatial/cpu.hpp"
#include "driver/spatial/noise_ops.hpp"
#include "host_tensor_executors.hpp"

namespace rpp {

// Raw bytes: a pixel's draw picks its own byte, salt or pepper. A uniform (w >> 8) * 2^-24 is
// below p exactly when w >> 8 is below ceil(p * 2^24).
template <>
struct HostSpatialByteOp<SaltAndPepper> {
    static constexpr bool enabled = true;

    // A 0xFF byte for every one of the 32 pixels whose draw is below threshold.
    static __m256i below(const __m256i (&w)[4], float probability) {
        const __m256i threshold =
            _mm256_set1_epi32(static_cast<int>(std::ceil(probability * 0x1p24f)));
        __m256i m[4];
        for (int k = 0; k < 4; k++)
            m[k] = _mm256_cmpgt_epi32(threshold, _mm256_srli_epi32(w[k], 8));
        const __m256i bytes =
            _mm256_packs_epi16(_mm256_packs_epi32(m[0], m[1]), _mm256_packs_epi32(m[2], m[3]));
        return _mm256_permutevar8x32_epi32(bytes, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
    }

    template <typename T, int C>
    static void apply(const SaltAndPepper& op, __m256i (&p)[C], int x, int y) {
        __m256i w[4];
        rng_words<2>(op.key, x, y, 0, 0, w);
        auto stored = [](float v) {
            return _mm256_set1_epi8(static_cast<char>(HostPixelIO<T>::from_float(v)));
        };
        const __m256i value =
            _mm256_blendv_epi8(stored(op.pepperValue), stored(op.saltValue), below(w, op.salt));
        const __m256i noisy = below(w, op.noise);
        for (int c = 0; c < C; c++) p[c] = _mm256_blendv_epi8(p[c], value, noisy);
    }
};

}  // namespace rpp

template <typename T>
RppStatus salt_and_pepper_noise_host_tensor(T* srcPtr, RpptDescPtr srcDescPtr, T* dstPtr,
                                            RpptDescPtr dstDescPtr, Rpp32f* noiseProbabilityTensor,
                                            Rpp32f* saltProbabilityTensor, Rpp32f* saltValueTensor,
                                            Rpp32f* pepperValueTensor, Rpp32u seed,
                                            RpptROIPtr roiTensorPtrSrc, RpptRoiType roiType,
                                            rpp::Handle& handle) {
    return rpp::spatial_host(
        rpp::Srcs<T, 1>{{srcPtr}}, srcDescPtr, dstPtr, dstDescPtr, roiTensorPtrSrc, roiType, handle,
        rpp::SaltAndPepperParams{seed, rpp::PixelTraits<T>::kMax, noiseProbabilityTensor,
                                 saltProbabilityTensor, saltValueTensor, pepperValueTensor});
}

template RppStatus salt_and_pepper_noise_host_tensor(Rpp8u*, RpptDescPtr, Rpp8u*, RpptDescPtr,
                                                     Rpp32f*, Rpp32f*, Rpp32f*, Rpp32f*, Rpp32u,
                                                     RpptROIPtr, RpptRoiType, rpp::Handle&);
template RppStatus salt_and_pepper_noise_host_tensor(Rpp16f*, RpptDescPtr, Rpp16f*, RpptDescPtr,
                                                     Rpp32f*, Rpp32f*, Rpp32f*, Rpp32f*, Rpp32u,
                                                     RpptROIPtr, RpptRoiType, rpp::Handle&);
template RppStatus salt_and_pepper_noise_host_tensor(Rpp32f*, RpptDescPtr, Rpp32f*, RpptDescPtr,
                                                     Rpp32f*, Rpp32f*, Rpp32f*, Rpp32f*, Rpp32u,
                                                     RpptROIPtr, RpptRoiType, rpp::Handle&);
template RppStatus salt_and_pepper_noise_host_tensor(Rpp8s*, RpptDescPtr, Rpp8s*, RpptDescPtr,
                                                     Rpp32f*, Rpp32f*, Rpp32f*, Rpp32f*, Rpp32u,
                                                     RpptROIPtr, RpptRoiType, rpp::Handle&);
