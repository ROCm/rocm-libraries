/*
MIT License

Copyright (c) 2019 - 2026 Advanced Micro Devices, Inc.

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

#include <vector>

#include "host_tensor_executors.hpp"
#include "rpp_cpu_sampler.hpp"

namespace {

// One row of WaterTableMap.
struct WaterTableRow {
    static constexpr bool kVector = true;
    float shiftX;
    const float* shiftY;
    template <typename V>
    void operator()(int x, int y, V& sx, V& sy) const {
        sx = rpp::Lanes<V>::x(x) + shiftX;
        sy = rpp::Lanes<V>::load(shiftY + x) + static_cast<float>(y);
    }
};

// WaterMap with the y displacement, which depends only on x, worked out once per image, 8 lanes at
// a time as the driver would.
struct WaterTableMap {
    static constexpr bool kVector = true;
    rpp::WaterMap water;
    std::vector<float> shiftY;
    WaterTableMap(const rpp::WaterMap& w, int width) : water(w), shiftY(width) {
        int x = 0;
        for (; x + 8 <= width; x += 8) {
            const rpp::vfloat8 fx = rpp::Lanes<rpp::vfloat8>::x(x);
            _mm256_storeu_ps(shiftY.data() + x,
                             (rpp::wcos(fx * w.frequencyY + w.phaseY) * w.amplitudeY).v);
        }
        for (; x < width; x++) shiftY[x] = rpp::wcos(x * w.frequencyY + w.phaseY) * w.amplitudeY;
    }
    WaterTableRow row(int y) const {
        return {water.row(y).shiftX, shiftY.data()};
    }
    template <typename V>
    void operator()(int x, int y, V& sx, V& sy) const {
        row(y)(x, y, sx, sy);
    }
};

struct WaterTableMaps {
    rpp::WaterMaps maps;
    WaterTableMap operator()(int b, rpp::RoiXywh r) const {
        return {maps(b, r), r.w};
    }
};

}  // namespace

template <typename T>
RppStatus water_host_tensor(T* srcPtr, RpptDescPtr srcDescPtr, T* dstPtr, RpptDescPtr dstDescPtr,
                            Rpp32f* amplitudeXTensor, Rpp32f* amplitudeYTensor,
                            Rpp32f* frequencyXTensor, Rpp32f* frequencyYTensor,
                            Rpp32f* phaseXTensor, Rpp32f* phaseYTensor, RpptROIPtr roiTensorPtrSrc,
                            RpptRoiType roiType, rpp::Handle& handle) {
    return rpp::sampler_host(srcPtr, srcDescPtr, dstPtr, dstDescPtr,
                             RpptInterpolationType::NEAREST_NEIGHBOR, roiTensorPtrSrc, roiType,
                             handle,
                             WaterTableMaps{{amplitudeXTensor, amplitudeYTensor, frequencyXTensor,
                                             frequencyYTensor, phaseXTensor, phaseYTensor}});
}

template RppStatus water_host_tensor(Rpp8u*, RpptDescPtr, Rpp8u*, RpptDescPtr, Rpp32f*, Rpp32f*,
                                     Rpp32f*, Rpp32f*, Rpp32f*, Rpp32f*, RpptROIPtr, RpptRoiType,
                                     rpp::Handle&);
template RppStatus water_host_tensor(Rpp16f*, RpptDescPtr, Rpp16f*, RpptDescPtr, Rpp32f*, Rpp32f*,
                                     Rpp32f*, Rpp32f*, Rpp32f*, Rpp32f*, RpptROIPtr, RpptRoiType,
                                     rpp::Handle&);
template RppStatus water_host_tensor(Rpp32f*, RpptDescPtr, Rpp32f*, RpptDescPtr, Rpp32f*, Rpp32f*,
                                     Rpp32f*, Rpp32f*, Rpp32f*, Rpp32f*, RpptROIPtr, RpptRoiType,
                                     rpp::Handle&);
template RppStatus water_host_tensor(Rpp8s*, RpptDescPtr, Rpp8s*, RpptDescPtr, Rpp32f*, Rpp32f*,
                                     Rpp32f*, Rpp32f*, Rpp32f*, Rpp32f*, RpptROIPtr, RpptRoiType,
                                     rpp::Handle&);
