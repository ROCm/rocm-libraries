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
    if(minValue == maxValue)
    {
        return static_cast<int>(minValue);
    }

    const long long lo = static_cast<long long>(minValue <= maxValue ? minValue : maxValue);
    const long long hi = static_cast<long long>(minValue <= maxValue ? maxValue : minValue);
    const unsigned long long range = static_cast<unsigned long long>(hi - lo) + 1ULL;
    const unsigned long long uval
        = static_cast<unsigned long long>(static_cast<unsigned int>(static_cast<int>(val)));
    return static_cast<int>(lo + static_cast<long long>(uval % range));
}

template <>
__forceinline__ __device__ bool
    impl<bool>(COMPUTE_TYPE val, COMPUTE_TYPE minValue, COMPUTE_TYPE maxValue)
{
    if(minValue == maxValue)
    {
        return static_cast<bool>(minValue);
    }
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
