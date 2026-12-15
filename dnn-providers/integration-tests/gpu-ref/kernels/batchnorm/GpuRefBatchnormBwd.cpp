// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// GPU reference Batchnorm backward kernel.
// Compiled via HipRTC with all tensor and compute types supplied as preprocessor defines.
// Each block handles one channel and reduces over its N*spatial elements. It obtains the channel
// statistics, reduces dscale and dbias, then computes dx from those reduced gradients.

#include "GpuRefTypes.h"

using namespace gpu_ref;

namespace gpu_ref::detail
{

template <typename T>
struct BatchnormAccumType
{
    using Type = T;
};

template <>
struct BatchnormAccumType<float>
{
    using Type = double;
};

template <>
struct BatchnormAccumType<double>
{
    using Type = double;
};

__forceinline__ __device__ double exactSqrt(double x)
{
    return ::sqrt(x);
}

__forceinline__ __device__ float exactSqrt(float x)
{
    return sqrtf(x);
}

__forceinline__ __device__ _Float16 exactSqrt(_Float16 x)
{
    return static_cast<_Float16>(sqrtf(static_cast<float>(x)));
}

__forceinline__ __device__ __bf16 exactSqrt(__bf16 x)
{
    return static_cast<__bf16>(sqrtf(static_cast<float>(x)));
}

} // namespace gpu_ref::detail

extern "C" __global__ void BatchnormBwdRef(BatchnormBwdArgs args)
{
    using AccumType = typename gpu_ref::detail::BatchnormAccumType<COMPUTE_TYPE>::Type;

    auto* dy = static_cast<const GRAD_OUTPUT_TYPE*>(args.dy);
    auto* input = static_cast<const INPUT_TYPE*>(args.input);
    auto* scale = static_cast<const SCALE_BIAS_TYPE*>(args.scale);
    auto* dx = static_cast<GRAD_INPUT_TYPE*>(args.dx);
    auto* dscale = static_cast<SCALE_BIAS_TYPE*>(args.dscale);
    auto* dbias = static_cast<SCALE_BIAS_TYPE*>(args.dbias);
    auto* savedMean = static_cast<const MEAN_VAR_TYPE*>(args.mean);
    auto* savedInvVariance = static_cast<const MEAN_VAR_TYPE*>(args.invVariance);

    constexpr long long localSize = static_cast<long long>(LOCAL_SIZE);
    constexpr bool isChannelLastLayout = static_cast<bool>(IS_CHANNEL_LAST_LAYOUT);
    const long long channel = static_cast<long long>(blockIdx.x);
    const long long lid = static_cast<long long>(threadIdx.x);
    const long long nhw = args.n * args.hw;
    const long long chw = args.c * args.hw;
    const AccumType invNhw = static_cast<AccumType>(1.0) / static_cast<AccumType>(nhw);

    __shared__ AccumType lclMean[localSize];
    __shared__ AccumType lclM2[localSize];
    __shared__ long long lclCount[localSize];
    __shared__ AccumType reduceA[localSize];
    __shared__ AccumType reduceB[localSize];

    AccumType channelMean;
    AccumType channelInvVariance;
    if(savedMean == nullptr || savedInvVariance == nullptr)
    {
        // Per-thread online Welford over the N*H*W elements
        AccumType threadMean = static_cast<AccumType>(0);
        AccumType threadM2 = static_cast<AccumType>(0);
        long long threadCount = 0;

        for(long long i = lid; i < nhw; i += localSize)
        {
            const long long nidx = i / args.hw;
            const long long hwidx = i - nidx * args.hw;
            const long long index = isChannelLastLayout ? nidx * chw + hwidx * args.c + channel
                                                        : nidx * chw + channel * args.hw + hwidx;
            const AccumType xValue = static_cast<AccumType>(toAccum(input[index]));
            ++threadCount;
            const AccumType delta = xValue - threadMean;
            threadMean = threadMean + delta / static_cast<AccumType>(threadCount);
            const AccumType delta2 = xValue - threadMean;
            threadM2 = threadM2 + delta * delta2;
        }

        lclMean[lid] = threadMean;
        lclM2[lid] = threadM2;
        lclCount[lid] = threadCount;
        __syncthreads();

        // Shared-memory tree reduction via Chan's parallel Welford merge
        for(long long offset = localSize >> 1; offset > 0; offset >>= 1)
        {
            if(lid < offset)
            {
                const long long countA = lclCount[lid];
                const long long countB = lclCount[lid + offset];
                if(countB > 0)
                {
                    if(countA == 0)
                    {
                        lclMean[lid] = lclMean[lid + offset];
                        lclM2[lid] = lclM2[lid + offset];
                        lclCount[lid] = countB;
                    }
                    else
                    {
                        const long long total = countA + countB;
                        const AccumType delta = lclMean[lid + offset] - lclMean[lid];
                        const AccumType countRatio
                            = static_cast<AccumType>(countB) / static_cast<AccumType>(total);
                        lclMean[lid] = lclMean[lid] + delta * countRatio;
                        lclM2[lid]
                            = lclM2[lid] + lclM2[lid + offset]
                              + delta * delta * (static_cast<AccumType>(countA) * countRatio);
                        lclCount[lid] = total;
                    }
                }
            }
            __syncthreads();
        }

        channelMean = lclMean[0];
        AccumType variance = lclM2[0] * invNhw;
        if(variance < static_cast<AccumType>(0))
        {
            variance = static_cast<AccumType>(0);
        }
        channelInvVariance
            = static_cast<AccumType>(1.0)
              / gpu_ref::detail::exactSqrt(variance + safeConvert<AccumType>(args.epsilon));
    }
    else
    {
        channelMean = static_cast<AccumType>(toAccum(savedMean[channel]));
        channelInvVariance = static_cast<AccumType>(toAccum(savedInvVariance[channel]));
    }
    __syncthreads();

    // Accumulate the per-channel scale and bias gradients in AccumType
    AccumType dotProduct = static_cast<AccumType>(0);
    AccumType sumDy = static_cast<AccumType>(0);
    for(long long i = lid; i < nhw; i += localSize)
    {
        const long long nidx = i / args.hw;
        const long long hwidx = i - nidx * args.hw;
        const long long index = isChannelLastLayout ? nidx * chw + hwidx * args.c + channel
                                                    : nidx * chw + channel * args.hw + hwidx;
        const AccumType xValue = static_cast<AccumType>(toAccum(input[index]));
        const AccumType dyValue = static_cast<AccumType>(toAccum(dy[index]));
        const AccumType xHat = (xValue - channelMean) * channelInvVariance;
        dotProduct = dotProduct + xHat * dyValue;
        sumDy = sumDy + dyValue;
    }

    reduceA[lid] = dotProduct;
    reduceB[lid] = sumDy;
    __syncthreads();
    for(long long offset = localSize >> 1; offset > 0; offset >>= 1)
    {
        if(lid < offset)
        {
            reduceA[lid] = reduceA[lid] + reduceA[lid + offset];
            reduceB[lid] = reduceB[lid] + reduceB[lid + offset];
        }
        __syncthreads();
    }

    const AccumType channelScale = static_cast<AccumType>(toAccum(scale[channel]));
    const AccumType meanDyXhat = reduceA[0] * invNhw;
    const AccumType meanDy = reduceB[0] * invNhw;
    const AccumType scalarCoefficient = channelScale * channelInvVariance;

    // Store the reduced affine gradients once per channel
    if(lid == 0)
    {
        SCALE_BIAS_TYPE* tag = nullptr;
        dscale[channel] = fromAccum(static_cast<COMPUTE_TYPE>(reduceA[0]), tag);
        dbias[channel] = fromAccum(static_cast<COMPUTE_TYPE>(reduceB[0]), tag);
    }

    // Compute the input gradient for each element from the channel reductions
    GRAD_INPUT_TYPE* tag = nullptr;
    for(long long i = lid; i < nhw; i += localSize)
    {
        const long long nidx = i / args.hw;
        const long long hwidx = i - nidx * args.hw;
        const long long index = isChannelLastLayout ? nidx * chw + hwidx * args.c + channel
                                                    : nidx * chw + channel * args.hw + hwidx;
        const AccumType xValue = static_cast<AccumType>(toAccum(input[index]));
        const AccumType dyValue = static_cast<AccumType>(toAccum(dy[index]));
        const AccumType xHat = (xValue - channelMean) * channelInvVariance;
        const AccumType dxValue = (dyValue - meanDy - xHat * meanDyXhat) * scalarCoefficient;
        dx[index] = fromAccum(static_cast<COMPUTE_TYPE>(dxValue), tag);
    }
}
