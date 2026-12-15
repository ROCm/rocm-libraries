// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// GPU reference RMSNorm forward kernel.
// Compiled via HipRTC with -DINPUT_TYPE=<type> -DOUTPUT_TYPE=<type> -DSCALE_TYPE=<type>
// -DCOMPUTE_TYPE=<type> -DLOCAL_SIZE=<value> -DHAS_BIAS=<0|1>, and optionally -DINV_RMS_TYPE=<type>
// (the inverse RMS tensor's type; the compute type when not given).
// Each thread block handles normalization groups (leadCount) via a grid-stride loop,
// reducing over the redCount elements in parallel across threads to compute the RMS
// statistic and normalizing the input elements.

#include "GpuRefTypes.h"

using namespace gpu_ref;

#ifndef INV_RMS_TYPE
#define INV_RMS_TYPE COMPUTE_TYPE
#endif

namespace gpu_ref::detail
{

template <typename T>
struct RMSNormAccumType
{
    using Type = T;
};

template <>
struct RMSNormAccumType<float>
{
    using Type = double;
};

template <>
struct RMSNormAccumType<double>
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

__device__ inline long long
    computeOffset1(long long linearIdx, int rank, const long long* dims, const long long* strides)
{
    if(rank == 1)
    {
        return linearIdx * strides[0];
    }
    long long rem = linearIdx;
    long long offset = 0;
    for(int d = rank - 1; d >= 0; --d)
    {
        const long long dim = dims[d];
        const long long coord = rem % dim;
        rem /= dim;
        offset += coord * strides[d];
    }
    return offset;
}

} // namespace gpu_ref::detail

extern "C" __global__ void RMSNormFwdRef(RMSNormFwdArgs args)
{
    using AccumType = typename gpu_ref::detail::RMSNormAccumType<COMPUTE_TYPE>::Type;

    auto* input = static_cast<const INPUT_TYPE*>(args.input);
    auto* scale = static_cast<const SCALE_TYPE*>(args.scale);
    auto* output = static_cast<OUTPUT_TYPE*>(args.output);
    auto* rstd = static_cast<INV_RMS_TYPE*>(args.invRms);
    [[maybe_unused]] auto* bias = static_cast<const SCALE_TYPE*>(args.bias);

    constexpr long long localSize = static_cast<long long>(LOCAL_SIZE);
    const long long lid = static_cast<long long>(threadIdx.x);

    const long long* lDims = args.leadRank > 8 ? args.extLeadDims : args.leadDims;
    const long long* rDims = args.redRank > 8 ? args.extRedDims : args.redDims;
    const long long* inLStrides
        = args.leadRank > 8 ? args.extInputLeadStrides : args.inputLeadStrides;
    const long long* inRStrides = args.redRank > 8 ? args.extInputRedStrides : args.inputRedStrides;
    const long long* outLStrides
        = args.leadRank > 8 ? args.extOutputLeadStrides : args.outputLeadStrides;
    const long long* outRStrides
        = args.redRank > 8 ? args.extOutputRedStrides : args.outputRedStrides;
    const long long* scaleRStrides
        = args.redRank > 8 ? args.extScaleRedStrides : args.scaleRedStrides;
    const long long* biasRStrides = args.redRank > 8 ? args.extBiasRedStrides : args.biasRedStrides;
    const long long* invRmsLStrides
        = args.leadRank > 8 ? args.extInvRmsLeadStrides : args.invRmsLeadStrides;

    __shared__ AccumType ltmp[localSize];

    for(long long leadIdx = static_cast<long long>(blockIdx.x); leadIdx < args.leadCount;
        leadIdx += static_cast<long long>(gridDim.x))
    {
        long long inputLeadOffset = 0;
        long long outputLeadOffset = 0;
        long long invRmsOffset = 0;
        if(args.leadRank == 1)
        {
            inputLeadOffset = leadIdx * inLStrides[0];
            outputLeadOffset = leadIdx * outLStrides[0];
            if(rstd != nullptr)
            {
                invRmsOffset = leadIdx * invRmsLStrides[0];
            }
        }
        else
        {
            long long rem = leadIdx;
            for(int d = args.leadRank - 1; d >= 0; --d)
            {
                const long long dim = lDims[d];
                const long long coord = rem % dim;
                rem /= dim;
                inputLeadOffset += coord * inLStrides[d];
                outputLeadOffset += coord * outLStrides[d];
                if(rstd != nullptr)
                {
                    invRmsOffset += coord * invRmsLStrides[d];
                }
            }
        }

        AccumType pvar = static_cast<AccumType>(0.0);
        for(long long i = lid; i < args.redCount; i += localSize)
        {
            const long long inRedOffset
                = gpu_ref::detail::computeOffset1(i, args.redRank, rDims, inRStrides);
            const AccumType tmp
                = static_cast<AccumType>(toAccum(input[inputLeadOffset + inRedOffset]));
            pvar += tmp * tmp;
        }

        ltmp[lid] = pvar;
        __syncthreads();

        for(long long s = localSize >> 1; s > 0; s >>= 1)
        {
            if(lid < s)
            {
                ltmp[lid] += ltmp[lid + s];
            }
            __syncthreads();
        }

        const AccumType meanSquares = ltmp[0] / safeConvert<AccumType>(args.redCount);
        const AccumType prstd
            = static_cast<AccumType>(1.0)
              / gpu_ref::detail::exactSqrt(meanSquares + safeConvert<AccumType>(args.eps));

        if(lid == 0 && rstd != nullptr)
        {
            rstd[invRmsOffset] = safeConvert<INV_RMS_TYPE>(prstd);
        }

        for(long long i = lid; i < args.redCount; i += localSize)
        {
            long long inRedOffset = 0;
            long long outRedOffset = 0;
            long long scaleRedOffset = 0;
            long long biasRedOffset = 0;
            if(args.redRank == 1)
            {
                inRedOffset = i * inRStrides[0];
                outRedOffset = i * outRStrides[0];
                scaleRedOffset = i * scaleRStrides[0];
                if constexpr(HAS_BIAS)
                {
                    biasRedOffset = i * biasRStrides[0];
                }
            }
            else
            {
                long long rem = i;
                for(int d = args.redRank - 1; d >= 0; --d)
                {
                    const long long dim = rDims[d];
                    const long long coord = rem % dim;
                    rem /= dim;
                    inRedOffset += coord * inRStrides[d];
                    outRedOffset += coord * outRStrides[d];
                    scaleRedOffset += coord * scaleRStrides[d];
                    if constexpr(HAS_BIAS)
                    {
                        biasRedOffset += coord * biasRStrides[d];
                    }
                }
            }

            AccumType yVal = static_cast<AccumType>(toAccum(input[inputLeadOffset + inRedOffset]))
                             * prstd * static_cast<AccumType>(toAccum(scale[scaleRedOffset]));
            if constexpr(HAS_BIAS)
            {
                yVal += static_cast<AccumType>(toAccum(bias[biasRedOffset]));
            }
            output[outputLeadOffset + outRedOffset] = safeConvert<OUTPUT_TYPE>(yVal);
        }

        __syncthreads();
    }
}
