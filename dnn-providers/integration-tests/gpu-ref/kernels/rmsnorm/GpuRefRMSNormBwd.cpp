// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// GPU reference RMSNorm backward kernel.
// Compiled via HipRTC with -DGRAD_OUTPUT_TYPE=<type> -DINPUT_TYPE=<type> -DSCALE_TYPE=<type>
// -DGRAD_INPUT_TYPE=<type> -DCOMPUTE_TYPE=<type> -DLOCAL_SIZE=<value>, and optionally
// -DINV_RMS_TYPE=<type> (the inverse RMS tensor's type; the compute type when not given).
// In RMSNormBwdDataRef, each thread block handles normalization groups (leadCount) via a
// grid-stride loop, reducing over redCount elements to compute mean(dy * w * x) and
// computing gradInput. In RMSNormBwdWeightBiasRef, threads walk redCount via a grid-stride
// loop, accumulating gradScale and optional gradBias across all leadCount positions.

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

} // namespace gpu_ref::detail

extern "C" __global__ void RMSNormBwdDataRef(RMSNormBwdArgs args)
{
    using AccumType = typename gpu_ref::detail::RMSNormAccumType<COMPUTE_TYPE>::Type;

    auto* gradOutput = static_cast<const GRAD_OUTPUT_TYPE*>(args.gradOutput);
    auto* input = static_cast<const INPUT_TYPE*>(args.input);
    auto* scale = static_cast<const SCALE_TYPE*>(args.scale);
    auto* rstd = static_cast<const INV_RMS_TYPE*>(args.invRms);
    auto* gradInput = static_cast<GRAD_INPUT_TYPE*>(args.gradInput);

    constexpr long long localSize = static_cast<long long>(LOCAL_SIZE);
    const long long lid = static_cast<long long>(threadIdx.x);

    const long long* lDims = args.leadRank > 8 ? args.extLeadDims : args.leadDims;
    const long long* rDims = args.redRank > 8 ? args.extRedDims : args.redDims;
    const long long* dyLStrides
        = args.leadRank > 8 ? args.extGradOutputLeadStrides : args.gradOutputLeadStrides;
    const long long* dyRStrides
        = args.redRank > 8 ? args.extGradOutputRedStrides : args.gradOutputRedStrides;
    const long long* xLStrides
        = args.leadRank > 8 ? args.extInputLeadStrides : args.inputLeadStrides;
    const long long* xRStrides = args.redRank > 8 ? args.extInputRedStrides : args.inputRedStrides;
    const long long* dxLStrides
        = args.leadRank > 8 ? args.extGradInputLeadStrides : args.gradInputLeadStrides;
    const long long* dxRStrides
        = args.redRank > 8 ? args.extGradInputRedStrides : args.gradInputRedStrides;
    const long long* scaleRStrides
        = args.redRank > 8 ? args.extScaleRedStrides : args.scaleRedStrides;
    const long long* invRmsLStrides
        = args.leadRank > 8 ? args.extInvRmsLeadStrides : args.invRmsLeadStrides;

    __shared__ AccumType ltmp[localSize];

    for(long long leadIdx = static_cast<long long>(blockIdx.x); leadIdx < args.leadCount;
        leadIdx += static_cast<long long>(gridDim.x))
    {
        long long dyLeadOffset = 0;
        long long xLeadOffset = 0;
        long long dxLeadOffset = 0;
        long long invRmsOffset = 0;
        if(args.leadRank == 1)
        {
            dyLeadOffset = leadIdx * dyLStrides[0];
            xLeadOffset = leadIdx * xLStrides[0];
            dxLeadOffset = leadIdx * dxLStrides[0];
            invRmsOffset = leadIdx * invRmsLStrides[0];
        }
        else
        {
            long long rem = leadIdx;
            for(int d = args.leadRank - 1; d >= 0; --d)
            {
                const long long dim = lDims[d];
                const long long coord = rem % dim;
                rem /= dim;
                dyLeadOffset += coord * dyLStrides[d];
                xLeadOffset += coord * xLStrides[d];
                dxLeadOffset += coord * dxLStrides[d];
                invRmsOffset += coord * invRmsLStrides[d];
            }
        }

        AccumType sumDyXW = static_cast<AccumType>(0.0);
        for(long long i = lid; i < args.redCount; i += localSize)
        {
            long long dyRedOffset = 0;
            long long xRedOffset = 0;
            long long scaleRedOffset = 0;
            if(args.redRank == 1)
            {
                dyRedOffset = i * dyRStrides[0];
                xRedOffset = i * xRStrides[0];
                scaleRedOffset = i * scaleRStrides[0];
            }
            else
            {
                long long rem = i;
                for(int d = args.redRank - 1; d >= 0; --d)
                {
                    const long long dim = rDims[d];
                    const long long coord = rem % dim;
                    rem /= dim;
                    dyRedOffset += coord * dyRStrides[d];
                    xRedOffset += coord * xRStrides[d];
                    scaleRedOffset += coord * scaleRStrides[d];
                }
            }

            const AccumType pdy
                = static_cast<AccumType>(toAccum(gradOutput[dyLeadOffset + dyRedOffset]));
            const AccumType px = static_cast<AccumType>(toAccum(input[xLeadOffset + xRedOffset]));
            const AccumType pw = static_cast<AccumType>(toAccum(scale[scaleRedOffset]));

            sumDyXW += pdy * pw * px;
        }

        ltmp[lid] = sumDyXW;
        __syncthreads();

        for(long long s = localSize >> 1; s > 0; s >>= 1)
        {
            if(lid < s)
            {
                ltmp[lid] += ltmp[lid + s];
            }
            __syncthreads();
        }

        const AccumType meanDyXW = ltmp[0] / safeConvert<AccumType>(args.redCount);
        const AccumType prstd = static_cast<AccumType>(toAccum(rstd[invRmsOffset]));
        const AccumType prstdCube = prstd * prstd * prstd;

        for(long long i = lid; i < args.redCount; i += localSize)
        {
            long long dyRedOffset = 0;
            long long xRedOffset = 0;
            long long dxRedOffset = 0;
            long long scaleRedOffset = 0;
            if(args.redRank == 1)
            {
                dyRedOffset = i * dyRStrides[0];
                xRedOffset = i * xRStrides[0];
                dxRedOffset = i * dxRStrides[0];
                scaleRedOffset = i * scaleRStrides[0];
            }
            else
            {
                long long rem = i;
                for(int d = args.redRank - 1; d >= 0; --d)
                {
                    const long long dim = rDims[d];
                    const long long coord = rem % dim;
                    rem /= dim;
                    dyRedOffset += coord * dyRStrides[d];
                    xRedOffset += coord * xRStrides[d];
                    dxRedOffset += coord * dxRStrides[d];
                    scaleRedOffset += coord * scaleRStrides[d];
                }
            }

            const AccumType pdy
                = static_cast<AccumType>(toAccum(gradOutput[dyLeadOffset + dyRedOffset]));
            const AccumType px = static_cast<AccumType>(toAccum(input[xLeadOffset + xRedOffset]));
            const AccumType pw = static_cast<AccumType>(toAccum(scale[scaleRedOffset]));

            const AccumType dxVal = (pdy * pw * prstd) - (meanDyXW * px * prstdCube);
            gradInput[dxLeadOffset + dxRedOffset] = safeConvert<GRAD_INPUT_TYPE>(dxVal);
        }

        __syncthreads();
    }
}

extern "C" __global__ void RMSNormBwdWeightBiasRef(RMSNormBwdArgs args)
{
    using AccumType = typename gpu_ref::detail::RMSNormAccumType<COMPUTE_TYPE>::Type;

    auto* gradOutput = static_cast<const GRAD_OUTPUT_TYPE*>(args.gradOutput);
    auto* input = static_cast<const INPUT_TYPE*>(args.input);
    auto* rstd = static_cast<const INV_RMS_TYPE*>(args.invRms);
    auto* gradScale = static_cast<SCALE_TYPE*>(args.gradScale);
    auto* gradBias = static_cast<SCALE_TYPE*>(args.gradBias);

    constexpr long long localSize = static_cast<long long>(LOCAL_SIZE);
    const long long startIdx
        = static_cast<long long>(threadIdx.x) + static_cast<long long>(blockIdx.x) * localSize;
    const long long gridStride = static_cast<long long>(gridDim.x) * localSize;

    const long long* lDims = args.leadRank > 8 ? args.extLeadDims : args.leadDims;
    const long long* rDims = args.redRank > 8 ? args.extRedDims : args.redDims;
    const long long* dyLStrides
        = args.leadRank > 8 ? args.extGradOutputLeadStrides : args.gradOutputLeadStrides;
    const long long* dyRStrides
        = args.redRank > 8 ? args.extGradOutputRedStrides : args.gradOutputRedStrides;
    const long long* xLStrides
        = args.leadRank > 8 ? args.extInputLeadStrides : args.inputLeadStrides;
    const long long* xRStrides = args.redRank > 8 ? args.extInputRedStrides : args.inputRedStrides;
    const long long* dscaleRStrides
        = args.redRank > 8 ? args.extGradScaleRedStrides : args.gradScaleRedStrides;
    const long long* dbiasRStrides
        = args.redRank > 8 ? args.extGradBiasRedStrides : args.gradBiasRedStrides;
    const long long* invRmsLStrides
        = args.leadRank > 8 ? args.extInvRmsLeadStrides : args.invRmsLeadStrides;

    for(long long redIdx = startIdx; redIdx < args.redCount; redIdx += gridStride)
    {
        long long dyRedOffset = 0;
        long long xRedOffset = 0;
        long long dscaleOffset = 0;
        long long dbiasOffset = 0;
        if(args.redRank == 1)
        {
            dyRedOffset = redIdx * dyRStrides[0];
            xRedOffset = redIdx * xRStrides[0];
            dscaleOffset = redIdx * dscaleRStrides[0];
            if(gradBias != nullptr)
            {
                dbiasOffset = redIdx * dbiasRStrides[0];
            }
        }
        else
        {
            long long rem = redIdx;
            for(int d = args.redRank - 1; d >= 0; --d)
            {
                const long long dim = rDims[d];
                const long long coord = rem % dim;
                rem /= dim;
                dyRedOffset += coord * dyRStrides[d];
                xRedOffset += coord * xRStrides[d];
                dscaleOffset += coord * dscaleRStrides[d];
                if(gradBias != nullptr)
                {
                    dbiasOffset += coord * dbiasRStrides[d];
                }
            }
        }

        AccumType sumDw = static_cast<AccumType>(0.0);
        AccumType sumDb = static_cast<AccumType>(0.0);

        for(long long leadIdx = 0; leadIdx < args.leadCount; ++leadIdx)
        {
            long long dyLeadOffset = 0;
            long long xLeadOffset = 0;
            long long invRmsOffset = 0;
            if(args.leadRank == 1)
            {
                dyLeadOffset = leadIdx * dyLStrides[0];
                xLeadOffset = leadIdx * xLStrides[0];
                invRmsOffset = leadIdx * invRmsLStrides[0];
            }
            else
            {
                long long rem = leadIdx;
                for(int d = args.leadRank - 1; d >= 0; --d)
                {
                    const long long dim = lDims[d];
                    const long long coord = rem % dim;
                    rem /= dim;
                    dyLeadOffset += coord * dyLStrides[d];
                    xLeadOffset += coord * xLStrides[d];
                    invRmsOffset += coord * invRmsLStrides[d];
                }
            }

            const AccumType prstd = static_cast<AccumType>(toAccum(rstd[invRmsOffset]));
            const AccumType pdy
                = static_cast<AccumType>(toAccum(gradOutput[dyLeadOffset + dyRedOffset]));
            const AccumType px = static_cast<AccumType>(toAccum(input[xLeadOffset + xRedOffset]));

            sumDw += pdy * px * prstd;
            sumDb += pdy;
        }

        gradScale[dscaleOffset] = safeConvert<SCALE_TYPE>(sumDw);
        if(gradBias != nullptr)
        {
            gradBias[dbiasOffset] = safeConvert<SCALE_TYPE>(sumDb);
        }
    }
}
