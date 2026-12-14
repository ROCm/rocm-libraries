// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// Kernel to scale uniform random values to a specified range.
// Compiled via HipRTC with -DSOURCE_TYPE=<type> -DTARGET_TYPE=<type>.
// For same-type in-place scaling: SOURCE_TYPE == TARGET_TYPE, src == dst.

#include "GpuRefTypes.h"

using namespace gpu_ref;

template <typename T>
__forceinline__ __device__ T impl(COMPUTE_TYPE val, COMPUTE_TYPE minValue, COMPUTE_TYPE maxValue)
{
    return safeConvert<T>(minValue + val * (maxValue - minValue));
}

template <>
__forceinline__ __device__ int
    impl<int>(COMPUTE_TYPE val, COMPUTE_TYPE minValue, COMPUTE_TYPE maxValue)
{
    int range = static_cast<int>(abs(maxValue - minValue));
    int out = static_cast<int>(val - minValue) % range;
    return out + (out < 0 ? range : 0) + static_cast<int>(minValue);
}

template <>
__forceinline__ __device__ bool impl<bool>(COMPUTE_TYPE val, COMPUTE_TYPE, COMPUTE_TYPE)
{
    return val >= 0.5;
}

extern "C" __global__ void ScaleUniform(ScaleUniformArgs<COMPUTE_TYPE> args)
{
    auto* src = static_cast<const SOURCE_TYPE*>(args.src);
    auto* dst = static_cast<TARGET_TYPE*>(args.dst);

    const long long idx = static_cast<long long>(blockIdx.x) * static_cast<long long>(blockDim.x)
                          + static_cast<long long>(threadIdx.x);

    if(idx >= args.count)
    {
        return;
    }

    const auto val = static_cast<COMPUTE_TYPE>(src[idx]);
    dst[idx] = impl<TARGET_TYPE>(val, args.minValue, args.maxValue);
}
