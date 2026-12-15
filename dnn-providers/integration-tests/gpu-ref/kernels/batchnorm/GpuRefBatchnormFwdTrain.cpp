// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// GPU reference Batchnorm forward training kernel.
// Compiled via HipRTC with -DINPUT_TYPE=<type> -DOUTPUT_TYPE=<type> -DSCALE_BIAS_TYPE=<type>
// -DMEAN_VAR_TYPE=<type> -DCOMPUTE_TYPE=<type> -DLOCAL_SIZE=<value> -DIS_CHANNEL_LAST_LAYOUT=<0|1>.
// Each thread block computes the mean and variance for one channel, reducing over the N*H*W
// elements in parallel across the threads.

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

extern "C" __global__ void BatchnormFwdTrainRef(BatchnormFwdTrainArgs args)
{
    using AccumType = typename gpu_ref::detail::BatchnormAccumType<COMPUTE_TYPE>::Type;

    auto* input = static_cast<const INPUT_TYPE*>(args.input);
    auto* scale = static_cast<const SCALE_BIAS_TYPE*>(args.scale);
    auto* bias = static_cast<const SCALE_BIAS_TYPE*>(args.bias);
    auto* output = static_cast<OUTPUT_TYPE*>(args.output);
    constexpr long long localSize = static_cast<long long>(LOCAL_SIZE);
    constexpr bool isChannelLastLayout = static_cast<bool>(IS_CHANNEL_LAST_LAYOUT);
    const auto chw = args.c * args.hw;
    const auto nhw = args.n * args.hw;

    __shared__ AccumType lclBias;
    __shared__ AccumType lclScale;
    __shared__ AccumType lclMean[localSize];
    __shared__ AccumType lclM2[localSize];
    __shared__ long long lclCount[localSize];

    const long long lid = threadIdx.x;
    const long long grpid = blockIdx.x;

    // Load scale and bias for the channel into shared memory
    if(lid == 0)
    {
        lclScale = static_cast<AccumType>(toAccum(scale[grpid]));
        lclBias = static_cast<AccumType>(toAccum(bias[grpid]));
    }
    __syncthreads();

    // Per-thread online Welford over the N*H*W elements
    AccumType threadMean = static_cast<AccumType>(0);
    AccumType threadM2 = static_cast<AccumType>(0);
    long long threadCount = 0;

    for(long long i = lid; i < nhw; i += localSize)
    {
        const long long nidx = i / args.hw;
        const long long hwidx = i - (nidx * args.hw);
        const long long index = isChannelLastLayout ? nidx * chw + hwidx * args.c + grpid
                                                    : nidx * chw + grpid * args.hw + hwidx;

        const AccumType xVal = static_cast<AccumType>(toAccum(input[index]));
        ++threadCount;
        const AccumType delta = xVal - threadMean;
        threadMean = threadMean + delta / static_cast<AccumType>(threadCount);
        const AccumType delta2 = xVal - threadMean;
        threadM2 = threadM2 + delta * delta2;
    }

    lclMean[lid] = threadMean;
    lclM2[lid] = threadM2;
    lclCount[lid] = threadCount;
    __syncthreads();

    // Shared-memory tree reduction via Chan's parallel Welford merge
    for(long long s = localSize >> 1; s > 0; s >>= 1)
    {
        if(lid < s)
        {
            const long long countA = lclCount[lid];
            const long long countB = lclCount[lid + s];
            if(countB > 0)
            {
                if(countA == 0)
                {
                    lclMean[lid] = lclMean[lid + s];
                    lclM2[lid] = lclM2[lid + s];
                    lclCount[lid] = countB;
                }
                else
                {
                    const long long total = countA + countB;
                    const AccumType delta = lclMean[lid + s] - lclMean[lid];
                    const AccumType countRatio
                        = static_cast<AccumType>(countB) / static_cast<AccumType>(total);
                    lclMean[lid] = lclMean[lid] + delta * countRatio;
                    lclM2[lid] = lclM2[lid] + lclM2[lid + s]
                                 + delta * delta * (static_cast<AccumType>(countA) * countRatio);
                    lclCount[lid] = total;
                }
            }
        }
        __syncthreads();
    }

    const AccumType mean = lclMean[0];
    AccumType variance = lclM2[0] / static_cast<AccumType>(nhw);
    if(variance < static_cast<AccumType>(0))
    {
        variance = static_cast<AccumType>(0);
    }

    // Compute inverse variance and load scale and bias into registers
    const AccumType invVariance
        = static_cast<AccumType>(1.0)
          / gpu_ref::detail::exactSqrt(variance + safeConvert<AccumType>(args.epsilon));
    const AccumType pvScale = lclScale;
    const AccumType pvBias = lclBias;

    // Normalize each element, apply scale and bias and write to output
    OUTPUT_TYPE* outTag = nullptr;
    for(long long i = lid; i < nhw; i += localSize)
    {
        const long long nidx = i / args.hw;
        const long long hwidx = i - (nidx * args.hw);
        const long long index = isChannelLastLayout ? nidx * chw + hwidx * args.c + grpid
                                                    : nidx * chw + grpid * args.hw + hwidx;

        const AccumType xVal = static_cast<AccumType>(toAccum(input[index]));
        const AccumType xHat = (xVal - mean) * invVariance;
        const AccumType yVal = pvScale * xHat + pvBias;
        output[index] = fromAccum(static_cast<COMPUTE_TYPE>(yVal), outTag);
    }

    if(lid == 0)
    {
        // Write save mean and save inverse variance if requested
        if(args.mean != nullptr && args.invVariance != nullptr)
        {
            MEAN_VAR_TYPE* tag = nullptr;

            auto* saveMean = static_cast<MEAN_VAR_TYPE*>(args.mean);
            saveMean[grpid] = fromAccum(static_cast<COMPUTE_TYPE>(mean), tag);

            auto* saveInvVar = static_cast<MEAN_VAR_TYPE*>(args.invVariance);
            saveInvVar[grpid] = fromAccum(static_cast<COMPUTE_TYPE>(invVariance), tag);
        }

        // Update running mean and variance if requested
        if(args.prevResultRunningMean != nullptr && args.prevResultRunningVariance != nullptr
           && args.nextResultRunningMean != nullptr && args.nextResultRunningVariance != nullptr)
        {
            auto* prevRunningMean = static_cast<const MEAN_VAR_TYPE*>(args.prevResultRunningMean);
            auto* prevRunningVariance
                = static_cast<const MEAN_VAR_TYPE*>(args.prevResultRunningVariance);
            auto* nextRunningMean = static_cast<MEAN_VAR_TYPE*>(args.nextResultRunningMean);
            auto* nextRunningVariance = static_cast<MEAN_VAR_TYPE*>(args.nextResultRunningVariance);

            const AccumType prevRunMean = static_cast<AccumType>(toAccum(prevRunningMean[grpid]));
            const AccumType prevRunVar
                = static_cast<AccumType>(toAccum(prevRunningVariance[grpid]));
            const AccumType expAvgFactor = safeConvert<AccumType>(args.momentum);

            const AccumType nextRunMean
                = (static_cast<AccumType>(1.0) - expAvgFactor) * prevRunMean + expAvgFactor * mean;

            // Bessel's correction for unbiased variance estimate
            const AccumType adjustedVariance
                = (nhw == 1)
                      ? variance
                      : variance * (static_cast<AccumType>(nhw) / static_cast<AccumType>(nhw - 1));

            const AccumType nextRunVar = (static_cast<AccumType>(1.0) - expAvgFactor) * prevRunVar
                                         + expAvgFactor * adjustedVariance;

            MEAN_VAR_TYPE* tag = nullptr;

            nextRunningMean[grpid] = fromAccum(static_cast<COMPUTE_TYPE>(nextRunMean), tag);
            nextRunningVariance[grpid] = fromAccum(static_cast<COMPUTE_TYPE>(nextRunVar), tag);
        }
    }
}
