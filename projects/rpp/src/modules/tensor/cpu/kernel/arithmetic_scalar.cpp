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

#include "driver/voxel_pointwise/cpu.hpp"
#include "host_tensor_executors.hpp"

namespace {

// dst = src * mul + add, on the stored values.
struct ScaleAddOp {
    float mul, add;
    float operator()(float x) const {
        return x * mul + add;
    }
    rpp::vfloat8 operator()(rpp::vfloat8 x) const {
        return x * mul + add;
    }
};

}  // namespace

template <>
struct rpp::StoresUnclamped<ScaleAddOp> : std::true_type {};

RppStatus arithmetic_scalar_host_tensor(Rpp32f* srcPtr, RpptGenericDescPtr srcGenericDescPtr,
                                        Rpp32f* dstPtr, RpptGenericDescPtr dstGenericDescPtr,
                                        const Rpp32f* mulTensor, const Rpp32f* addTensor,
                                        Rpp32f addSign, const RpptROI3D* roiGenericPtrSrc,
                                        RpptRoi3DType roiType, rpp::Handle& handle) {
    return rpp::voxel_pointwise_host(srcPtr, srcGenericDescPtr, dstPtr, dstGenericDescPtr,
                                     roiGenericPtrSrc, roiType, handle, [&](int b) {
                                         return ScaleAddOp{
                                             mulTensor ? mulTensor[b] : 1.0f,
                                             addTensor ? addSign * addTensor[b] : 0.0f};
                                     });
}
