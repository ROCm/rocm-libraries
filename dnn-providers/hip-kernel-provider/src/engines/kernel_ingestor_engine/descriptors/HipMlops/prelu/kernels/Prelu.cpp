// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#ifndef __HIPCC_RTC__
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#endif

namespace
{
using T = PRELU_TYPE;
constexpr long long DIMS[5] = PRELU_DIMS;
constexpr long long STRIDES[7][5] = PRELU_STRIDES;

__device__ long long offset(long long index, int operand)
{
    long long result = 0;
    for(int axis = 4; axis >= 0; --axis)
    {
        result += (index % DIMS[axis]) * STRIDES[operand][axis];
        index /= DIMS[axis];
    }
    return result;
}

__device__ float zeroValue(const T* zero)
{
#if PRELU_BAKED_ZERO
    return 0.0f;
#else
    return static_cast<float>(*zero);
#endif
}

// Preserve the storage rounding at the composed graph's virtual MUL outputs.
__device__ float product(float a, float b)
{
#pragma clang fp contract(off)
    return static_cast<float>(T(a * b));
}
} // namespace

extern "C" __global__ void
    PreluPointwise(const T* x, const T* alpha, const T* zero, const T* dy, T* y, T* dx)
{
    const float z = zeroValue(zero);
    for(long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
        i < PRELU_ELEMENTS;
        i += static_cast<long long>(gridDim.x) * blockDim.x)
    {
        const float value = static_cast<float>(x[offset(i, 0)]);
        const float slope = static_cast<float>(alpha[offset(i, 1)]);
#if PRELU_FORWARD
        y[offset(i, 4)] = T(value > z ? value : product(value, slope));
#endif
#if PRELU_BACKWARD
        const float grad = static_cast<float>(dy[offset(i, 3)]);
        dx[offset(i, 5)] = T(value > z ? grad : product(grad, slope));
#endif
    }
}

extern "C" __global__ void PreluAlphaGradient(const T* x, const T* zero, const T* dy, T* dalpha)
{
    __shared__ float sums[256];
    const float z = zeroValue(zero);
    constexpr long long ALPHAS = PRELU_SHARED ? 1 : PRELU_CHANNELS;
    constexpr long long TERMS = PRELU_ELEMENTS / ALPHAS;
    for(long long channel = blockIdx.x; channel < ALPHAS; channel += gridDim.x)
    {
        float sum = 0.0f;
        for(long long term = threadIdx.x; term < TERMS; term += blockDim.x)
        {
            const long long i
                = PRELU_SHARED ? term
                               : (term / PRELU_SPATIAL * PRELU_CHANNELS + channel) * PRELU_SPATIAL
                                     + term % PRELU_SPATIAL;
            const float value = static_cast<float>(x[offset(i, 0)]);
            const float grad = static_cast<float>(dy[offset(i, 3)]);
            sum += value > z ? 0.0f : product(grad, value);
        }
        sums[threadIdx.x] = sum;
        __syncthreads();
        for(unsigned int step = 128; step != 0; step /= 2)
        {
            if(threadIdx.x < step)
            {
                sums[threadIdx.x] += sums[threadIdx.x + step];
            }
            __syncthreads();
        }
        if(threadIdx.x == 0)
        {
            dalpha[channel * STRIDES[6][1]] = T(sums[0]);
        }
        __syncthreads();
    }
}
