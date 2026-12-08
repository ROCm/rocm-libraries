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

#include "hip_tensor_executors.hpp"
#include "rpp_hip_pointwise.hpp"

namespace {

// dst = table[src], indexed by src's working-range value (I8's is v + 128).
struct LookupHipOp {
    const float* table;  // 256 entries in dst's working range
    __device__ float4 operator()(float4 x) const {
        return make_float4(table[static_cast<int>(x.x)], table[static_cast<int>(x.y)],
                           table[static_cast<int>(x.z)], table[static_cast<int>(x.w)]);
    }
};

struct LookupHipParams {
    const float* table;
    __device__ LookupHipOp operator()(int) const {
        return {table};
    }
};

// Copies the caller's table (pinned host memory) into device memory once, in D's working range.
template <typename D>
__global__ void lut_fill_table_hip(const D* lut, float* table) {
    const int i = hipThreadIdx_x;
    table[i] = static_cast<float>(lut[i]) + rpp::PixelTraits<D>::kOffset;
}

}  // namespace

namespace rpp {

// Table entries are written unchanged.
template <>
struct NoClamp<LookupHipOp> : std::true_type {};

}  // namespace rpp

template <typename S, typename D>
RppStatus hip_exec_lut_tensor(S* srcPtr, RpptDescPtr srcDescPtr, D* dstPtr, RpptDescPtr dstDescPtr,
                              D* lutPtr, RpptROIPtr roiTensorPtrSrc, RpptRoiType roiType,
                              rpp::Handle& handle) {
    float* table = handle.GetInitHandle()->mem.mgpu.scratchBufferHip.floatmem;
    lut_fill_table_hip<D><<<1, 256, 0, handle.GetStream()>>>(lutPtr, table);
    HIP_CHECK_LAUNCH_RETURN();
    return rpp::pointwise_hip(srcPtr, srcDescPtr, dstPtr, dstDescPtr, roiTensorPtrSrc, roiType,
                              handle, LookupHipParams{table});
}

template RppStatus hip_exec_lut_tensor(Rpp8u*, RpptDescPtr, Rpp8u*, RpptDescPtr, Rpp8u*, RpptROIPtr,
                                       RpptRoiType, rpp::Handle&);
template RppStatus hip_exec_lut_tensor(Rpp8u*, RpptDescPtr, half*, RpptDescPtr, half*, RpptROIPtr,
                                       RpptRoiType, rpp::Handle&);
template RppStatus hip_exec_lut_tensor(Rpp8u*, RpptDescPtr, Rpp32f*, RpptDescPtr, Rpp32f*,
                                       RpptROIPtr, RpptRoiType, rpp::Handle&);
template RppStatus hip_exec_lut_tensor(Rpp8s*, RpptDescPtr, Rpp8s*, RpptDescPtr, Rpp8s*, RpptROIPtr,
                                       RpptRoiType, rpp::Handle&);
