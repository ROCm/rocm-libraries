// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

// GPU reference Layernorm backward kernels.
// Compiled via HipRTC with -DX_TYPE=<type> -DY_TYPE=<type> (the dy type) -DDX_TYPE=<type>
// -DSCALE_BIAS_TYPE=<type> -DMEAN_RSTD_TYPE=<type> -DCOMPUTE_TYPE=<type> -DLOCAL_SIZE=<value>.
// LayernormBwdRef handles batchCount normalization groups via a grid-stride loop, computing
// dx (and recomputing mean/rstd into workspace when either is omitted). LayernormBwdWeightsRef
// handles normCount normalized positions via a grid-stride loop over threads, accumulating
// dscale and dbias across all batchCount positions.

#include "GpuRefTypes.h"

using namespace gpu_ref;

namespace gpu_ref::detail
{

template <typename T>
struct LayernormAccumType
{
    using Type = T;
};

template <>
struct LayernormAccumType<float>
{
    using Type = double;
};

template <>
struct LayernormAccumType<double>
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
    if(rank == 0)
    {
        return 0;
    }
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

extern "C" __global__ void LayernormBwdRef(LayernormBwdArgs args)
{
    using AccumType = typename gpu_ref::detail::LayernormAccumType<COMPUTE_TYPE>::Type;

    auto* dy = static_cast<const Y_TYPE*>(args.dy);
    auto* x = static_cast<const X_TYPE*>(args.x);
    auto* scale = static_cast<const SCALE_BIAS_TYPE*>(args.scale);
    auto* mean = static_cast<const MEAN_RSTD_TYPE*>(args.mean);
    auto* rstd = static_cast<const MEAN_RSTD_TYPE*>(args.rstd);
    auto* dx = static_cast<DX_TYPE*>(args.dx);
    auto* workspace = static_cast<AccumType*>(args.workspace);

    constexpr long long localSize = static_cast<long long>(LOCAL_SIZE);
    const long long lid = static_cast<long long>(threadIdx.x);

    const long long* bDims = args.batchRank > 8 ? args.extBatchDims : args.batchDims;
    const long long* nDims = args.normRank > 8 ? args.extNormDims : args.normDims;
    const long long* dyBStrides = args.batchRank > 8 ? args.extDyBatchStrides : args.dyBatchStrides;
    const long long* dyNStrides = args.normRank > 8 ? args.extDyNormStrides : args.dyNormStrides;
    const long long* xBStrides = args.batchRank > 8 ? args.extXBatchStrides : args.xBatchStrides;
    const long long* xNStrides = args.normRank > 8 ? args.extXNormStrides : args.xNormStrides;
    const long long* dxBStrides = args.batchRank > 8 ? args.extDxBatchStrides : args.dxBatchStrides;
    const long long* dxNStrides = args.normRank > 8 ? args.extDxNormStrides : args.dxNormStrides;
    const long long* scaleNStrides
        = args.normRank > 8 ? args.extScaleNormStrides : args.scaleNormStrides;
    const long long* meanBStrides
        = args.batchRank > 8 ? args.extMeanBatchStrides : args.meanBatchStrides;
    const long long* rstdBStrides
        = args.batchRank > 8 ? args.extRstdBatchStrides : args.rstdBatchStrides;

    __shared__ AccumType ltmp1[localSize];
    __shared__ AccumType ltmp2[localSize];
    __shared__ long long ltmp3[localSize];

    for(long long gid = static_cast<long long>(blockIdx.x); gid < args.batchCount;
        gid += static_cast<long long>(gridDim.x))
    {
        long long dyBatchOffset = 0;
        long long xBatchOffset = 0;
        long long dxBatchOffset = 0;
        long long meanOffset = 0;
        long long rstdOffset = 0;
        if(args.batchRank > 0)
        {
            long long rem = gid;
            for(int d = args.batchRank - 1; d >= 0; --d)
            {
                const long long dim = bDims[d];
                const long long coord = rem % dim;
                rem /= dim;
                dyBatchOffset += coord * dyBStrides[d];
                xBatchOffset += coord * xBStrides[d];
                dxBatchOffset += coord * dxBStrides[d];
                if(mean != nullptr)
                {
                    meanOffset += coord * meanBStrides[d];
                }
                if(rstd != nullptr)
                {
                    rstdOffset += coord * rstdBStrides[d];
                }
            }
        }

        AccumType pmean = mean != nullptr ? static_cast<AccumType>(toAccum(mean[meanOffset]))
                                          : static_cast<AccumType>(0.0);
        AccumType prstd = rstd != nullptr ? static_cast<AccumType>(toAccum(rstd[rstdOffset]))
                                          : static_cast<AccumType>(0.0);

        if(mean == nullptr || rstd == nullptr)
        {
            AccumType tmpmean = static_cast<AccumType>(0.0);
            AccumType pm2 = static_cast<AccumType>(0.0);
            long long pcount = 0;

            for(long long i = lid; i < args.normCount; i += localSize)
            {
                const long long xNormOffset
                    = gpu_ref::detail::computeOffset1(i, args.normRank, nDims, xNStrides);
                const AccumType px = static_cast<AccumType>(toAccum(x[xBatchOffset + xNormOffset]));
                ++pcount;
                const AccumType delta = px - tmpmean;
                tmpmean += delta / safeConvert<AccumType>(pcount);
                const AccumType delta2 = px - tmpmean;
                pm2 += delta * delta2;
            }

            ltmp1[lid] = tmpmean;
            ltmp2[lid] = pm2;
            ltmp3[lid] = pcount;
            __syncthreads();

            for(long long s = localSize >> 1; s > 0; s >>= 1)
            {
                if(lid < s)
                {
                    const long long countA = ltmp3[lid];
                    const long long countB = ltmp3[lid + s];
                    if(countB > 0)
                    {
                        if(countA == 0)
                        {
                            ltmp1[lid] = ltmp1[lid + s];
                            ltmp2[lid] = ltmp2[lid + s];
                            ltmp3[lid] = countB;
                        }
                        else
                        {
                            const long long total = countA + countB;
                            const AccumType delta = ltmp1[lid + s] - ltmp1[lid];
                            const AccumType countRatio
                                = safeConvert<AccumType>(countB) / safeConvert<AccumType>(total);
                            ltmp1[lid] = ltmp1[lid] + delta * countRatio;
                            ltmp2[lid]
                                = ltmp2[lid] + ltmp2[lid + s]
                                  + delta * delta * (safeConvert<AccumType>(countA) * countRatio);
                            ltmp3[lid] = total;
                        }
                    }
                }
                __syncthreads();
            }

            tmpmean = ltmp1[0];
            AccumType pvar = ltmp2[0] / safeConvert<AccumType>(args.normCount);
            if(pvar < static_cast<AccumType>(0.0))
            {
                pvar = static_cast<AccumType>(0.0);
            }
            const AccumType tmprstd
                = static_cast<AccumType>(1.0)
                  / gpu_ref::detail::exactSqrt(pvar + safeConvert<AccumType>(args.epsilon));

            if(lid == 0)
            {
                workspace[gid] = tmpmean;
                workspace[gid + args.batchCount] = tmprstd;
            }
            __syncthreads();

            if(mean == nullptr)
            {
                pmean = tmpmean;
            }
            if(rstd == nullptr)
            {
                prstd = tmprstd;
            }
        }

        AccumType sumDyScale = static_cast<AccumType>(0.0);
        AccumType sumDyScaleXc = static_cast<AccumType>(0.0);

        for(long long i = lid; i < args.normCount; i += localSize)
        {
            long long dyNormOffset = 0;
            long long xNormOffset = 0;
            long long scaleNormOffset = 0;
            if(args.normRank == 1)
            {
                dyNormOffset = i * dyNStrides[0];
                xNormOffset = i * xNStrides[0];
                scaleNormOffset = i * scaleNStrides[0];
            }
            else
            {
                long long rem = i;
                for(int d = args.normRank - 1; d >= 0; --d)
                {
                    const long long dim = nDims[d];
                    const long long coord = rem % dim;
                    rem /= dim;
                    dyNormOffset += coord * dyNStrides[d];
                    xNormOffset += coord * xNStrides[d];
                    scaleNormOffset += coord * scaleNStrides[d];
                }
            }

            const AccumType pdyPscale
                = static_cast<AccumType>(toAccum(dy[dyBatchOffset + dyNormOffset]))
                  * static_cast<AccumType>(toAccum(scale[scaleNormOffset]));

            sumDyScale += pdyPscale;
            sumDyScaleXc
                += pdyPscale
                   * (static_cast<AccumType>(toAccum(x[xBatchOffset + xNormOffset])) - pmean);
        }

        ltmp1[lid] = sumDyScale;
        ltmp2[lid] = sumDyScaleXc;
        __syncthreads();

        for(long long s = localSize >> 1; s > 0; s >>= 1)
        {
            if(lid < s)
            {
                ltmp1[lid] += ltmp1[lid + s];
                ltmp2[lid] += ltmp2[lid + s];
            }
            __syncthreads();
        }

        sumDyScale = ltmp1[0];
        sumDyScaleXc = ltmp2[0];
        const AccumType normCountAccum = safeConvert<AccumType>(args.normCount);
        const AccumType a = (prstd * prstd * prstd * sumDyScaleXc) / normCountAccum;
        const AccumType b = (prstd * sumDyScale) / normCountAccum;

        for(long long i = lid; i < args.normCount; i += localSize)
        {
            long long dyNormOffset = 0;
            long long xNormOffset = 0;
            long long dxNormOffset = 0;
            long long scaleNormOffset = 0;
            if(args.normRank == 1)
            {
                dyNormOffset = i * dyNStrides[0];
                xNormOffset = i * xNStrides[0];
                dxNormOffset = i * dxNStrides[0];
                scaleNormOffset = i * scaleNStrides[0];
            }
            else
            {
                long long rem = i;
                for(int d = args.normRank - 1; d >= 0; --d)
                {
                    const long long dim = nDims[d];
                    const long long coord = rem % dim;
                    rem /= dim;
                    dyNormOffset += coord * dyNStrides[d];
                    xNormOffset += coord * xNStrides[d];
                    dxNormOffset += coord * dxNStrides[d];
                    scaleNormOffset += coord * scaleNStrides[d];
                }
            }

            const AccumType pdy = static_cast<AccumType>(toAccum(dy[dyBatchOffset + dyNormOffset]));
            const AccumType pscale = static_cast<AccumType>(toAccum(scale[scaleNormOffset]));
            const AccumType px = static_cast<AccumType>(toAccum(x[xBatchOffset + xNormOffset]));

            const AccumType value = prstd * pdy * pscale - a * (px - pmean) - b;
            dx[dxBatchOffset + dxNormOffset] = safeConvert<DX_TYPE>(value);
        }

        __syncthreads();
    }
}

extern "C" __global__ void LayernormBwdWeightsRef(LayernormBwdWeightsArgs args)
{
    using AccumType = typename gpu_ref::detail::LayernormAccumType<COMPUTE_TYPE>::Type;

    auto* dy = static_cast<const Y_TYPE*>(args.dy);
    auto* x = static_cast<const X_TYPE*>(args.x);
    auto* mean = static_cast<const MEAN_RSTD_TYPE*>(args.mean);
    auto* rstd = static_cast<const MEAN_RSTD_TYPE*>(args.rstd);
    auto* dscale = static_cast<SCALE_BIAS_TYPE*>(args.dscale);
    auto* dbias = static_cast<SCALE_BIAS_TYPE*>(args.dbias);
    auto* workspace = static_cast<const AccumType*>(args.workspace);

    constexpr long long localSize = static_cast<long long>(LOCAL_SIZE);
    const long long startIdx
        = static_cast<long long>(threadIdx.x) + static_cast<long long>(blockIdx.x) * localSize;
    const long long gridStride = static_cast<long long>(gridDim.x) * localSize;

    const long long* bDims = args.batchRank > 8 ? args.extBatchDims : args.batchDims;
    const long long* nDims = args.normRank > 8 ? args.extNormDims : args.normDims;
    const long long* dyBStrides = args.batchRank > 8 ? args.extDyBatchStrides : args.dyBatchStrides;
    const long long* dyNStrides = args.normRank > 8 ? args.extDyNormStrides : args.dyNormStrides;
    const long long* xBStrides = args.batchRank > 8 ? args.extXBatchStrides : args.xBatchStrides;
    const long long* xNStrides = args.normRank > 8 ? args.extXNormStrides : args.xNormStrides;
    const long long* dscaleNStrides
        = args.normRank > 8 ? args.extDscaleNormStrides : args.dscaleNormStrides;
    const long long* dbiasNStrides
        = args.normRank > 8 ? args.extDbiasNormStrides : args.dbiasNormStrides;
    const long long* meanBStrides
        = args.batchRank > 8 ? args.extMeanBatchStrides : args.meanBatchStrides;
    const long long* rstdBStrides
        = args.batchRank > 8 ? args.extRstdBatchStrides : args.rstdBatchStrides;

    for(long long normIdx = startIdx; normIdx < args.normCount; normIdx += gridStride)
    {
        long long dyNormOffset = 0;
        long long xNormOffset = 0;
        long long dscaleOffset = 0;
        long long dbiasOffset = 0;
        if(args.normRank == 1)
        {
            dyNormOffset = normIdx * dyNStrides[0];
            xNormOffset = normIdx * xNStrides[0];
            dscaleOffset = normIdx * dscaleNStrides[0];
            dbiasOffset = normIdx * dbiasNStrides[0];
        }
        else
        {
            long long rem = normIdx;
            for(int d = args.normRank - 1; d >= 0; --d)
            {
                const long long dim = nDims[d];
                const long long coord = rem % dim;
                rem /= dim;
                dyNormOffset += coord * dyNStrides[d];
                xNormOffset += coord * xNStrides[d];
                dscaleOffset += coord * dscaleNStrides[d];
                dbiasOffset += coord * dbiasNStrides[d];
            }
        }

        AccumType sumDs = static_cast<AccumType>(0.0);
        AccumType sumDb = static_cast<AccumType>(0.0);

        for(long long b = 0; b < args.batchCount; ++b)
        {
            long long dyBatchOffset = 0;
            long long xBatchOffset = 0;
            long long meanOffset = 0;
            long long rstdOffset = 0;
            if(args.batchRank == 1)
            {
                dyBatchOffset = b * dyBStrides[0];
                xBatchOffset = b * xBStrides[0];
                if(mean != nullptr)
                {
                    meanOffset = b * meanBStrides[0];
                }
                if(rstd != nullptr)
                {
                    rstdOffset = b * rstdBStrides[0];
                }
            }
            else if(args.batchRank > 1)
            {
                long long rem = b;
                for(int d = args.batchRank - 1; d >= 0; --d)
                {
                    const long long dim = bDims[d];
                    const long long coord = rem % dim;
                    rem /= dim;
                    dyBatchOffset += coord * dyBStrides[d];
                    xBatchOffset += coord * xBStrides[d];
                    if(mean != nullptr)
                    {
                        meanOffset += coord * meanBStrides[d];
                    }
                    if(rstd != nullptr)
                    {
                        rstdOffset += coord * rstdBStrides[d];
                    }
                }
            }

            const AccumType pmean = mean != nullptr
                                        ? static_cast<AccumType>(toAccum(mean[meanOffset]))
                                        : workspace[b];
            const AccumType prstd = rstd != nullptr
                                        ? static_cast<AccumType>(toAccum(rstd[rstdOffset]))
                                        : workspace[b + args.batchCount];
            const AccumType pdy = static_cast<AccumType>(toAccum(dy[dyBatchOffset + dyNormOffset]));
            const AccumType px = static_cast<AccumType>(toAccum(x[xBatchOffset + xNormOffset]));

            sumDs += prstd * pdy * (px - pmean);
            sumDb += pdy;
        }

        dscale[dscaleOffset] = safeConvert<SCALE_BIAS_TYPE>(sumDs);
        dbias[dbiasOffset] = safeConvert<SCALE_BIAS_TYPE>(sumDb);
    }
}
