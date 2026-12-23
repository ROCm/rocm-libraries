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

#include "driver/core/hip/stage.hpp"
#include "driver/voxel_pointwise/hip.hpp"
#include "hip_tensor_executors.hpp"

namespace {

// dst = src * mul + add, on the stored values.
struct ScaleAddHipOp {
    float mul, add;
    __device__ float4 operator()(float4 x) const {
        return x * mul + add;
    }
};

struct ScaleAddHipParams {
    const Rpp32f* mul;  // per volume, or null for 1
    const Rpp32f* add;  // per volume, or null for 0
    float addSign;
    __device__ ScaleAddHipOp operator()(int b) const {
        return {mul ? mul[b] : 1.0f, add ? addSign * add[b] : 0.0f};
    }
};

}  // namespace

template <>
struct rpp::StoresUnclamped<ScaleAddHipOp> : std::true_type {};

RppStatus hip_exec_arithmetic_scalar_tensor(Rpp32f* srcPtr, RpptGenericDescPtr srcGenericDescPtr,
                                            Rpp32f* dstPtr, RpptGenericDescPtr dstGenericDescPtr,
                                            const Rpp32f* mulTensor, const Rpp32f* addTensor,
                                            Rpp32f addSign, const RpptROI3D* roiGenericPtrSrc,
                                            RpptRoi3DType roiType, rpp::Handle& handle) {
    const Rpp32u n = dstGenericDescPtr->dims[0];
    rpp::ScratchStage stage(handle);
    const ScaleAddHipParams params{stage.device(mulTensor, n), stage.device(addTensor, n), addSign};
    const RpptROI3D* roi = stage.device(roiGenericPtrSrc, n);
    RPP_RETURN_IF_ERROR(stage.status());
    return rpp::voxel_pointwise_hip(srcPtr, srcGenericDescPtr, dstPtr, dstGenericDescPtr, roi,
                                    roiType, handle, params);
}
