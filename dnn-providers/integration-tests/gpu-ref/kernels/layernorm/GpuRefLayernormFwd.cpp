// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

// GPU reference Layernorm forward kernel.
// Compiled via HipRTC with -DX_TYPE=<type> -DY_TYPE=<type> -DSCALE_BIAS_TYPE=<type>
// -DMEAN_RSTD_TYPE=<type> -DCOMPUTE_TYPE=<type> -DLOCAL_SIZE=<value>.
// Each thread block handles normalization groups (batchCount) via a grid-stride loop,
// reducing over the normCount elements in parallel across the threads to compute the mean
// and inverse variance via Welford's algorithm and normalizing the group elements.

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

extern "C" __global__ void LayernormFwdRef(LayernormFwdArgs args)
{
    using AccumType = typename gpu_ref::detail::LayernormAccumType<COMPUTE_TYPE>::Type;

    auto* x = static_cast<const X_TYPE*>(args.x);
    auto* y = static_cast<Y_TYPE*>(args.y);
    auto* scale = static_cast<const SCALE_BIAS_TYPE*>(args.scale);
    auto* bias = static_cast<const SCALE_BIAS_TYPE*>(args.bias);
    auto* mean = static_cast<MEAN_RSTD_TYPE*>(args.mean);
    auto* rstd = static_cast<MEAN_RSTD_TYPE*>(args.rstd);

    constexpr long long localSize = static_cast<long long>(LOCAL_SIZE);
    const long long lid = static_cast<long long>(threadIdx.x);

    const long long* bDims = args.batchRank > 8 ? args.extBatchDims : args.batchDims;
    const long long* nDims = args.normRank > 8 ? args.extNormDims : args.normDims;
    const long long* xBStrides = args.batchRank > 8 ? args.extXBatchStrides : args.xBatchStrides;
    const long long* xNStrides = args.normRank > 8 ? args.extXNormStrides : args.xNormStrides;
    const long long* yBStrides = args.batchRank > 8 ? args.extYBatchStrides : args.yBatchStrides;
    const long long* yNStrides = args.normRank > 8 ? args.extYNormStrides : args.yNormStrides;
    const long long* scaleNStrides
        = args.normRank > 8 ? args.extScaleNormStrides : args.scaleNormStrides;
    const long long* biasNStrides
        = args.normRank > 8 ? args.extBiasNormStrides : args.biasNormStrides;
    const long long* meanBStrides
        = args.batchRank > 8 ? args.extMeanBatchStrides : args.meanBatchStrides;
    const long long* rstdBStrides
        = args.batchRank > 8 ? args.extRstdBatchStrides : args.rstdBatchStrides;

    __shared__ AccumType ltmpMean[localSize];
    __shared__ AccumType ltmpM2[localSize];
    __shared__ long long ltmpCount[localSize];

    for(long long gid = static_cast<long long>(blockIdx.x); gid < args.batchCount;
        gid += static_cast<long long>(gridDim.x))
    {
        long long xBatchOffset = 0;
        long long yBatchOffset = 0;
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
                xBatchOffset += coord * xBStrides[d];
                yBatchOffset += coord * yBStrides[d];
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

        // Pass 1: per-thread online Welford
        AccumType pmean = static_cast<AccumType>(0.0);
        AccumType pm2 = static_cast<AccumType>(0.0);
        long long pcount = 0;

        for(long long i = lid; i < args.normCount; i += localSize)
        {
            const long long xNormOffset
                = gpu_ref::detail::computeOffset1(i, args.normRank, nDims, xNStrides);
            const AccumType px = static_cast<AccumType>(toAccum(x[xBatchOffset + xNormOffset]));
            ++pcount;
            const AccumType delta = px - pmean;
            pmean += delta / safeConvert<AccumType>(pcount);
            const AccumType delta2 = px - pmean;
            pm2 += delta * delta2;
        }

        ltmpMean[lid] = pmean;
        ltmpM2[lid] = pm2;
        ltmpCount[lid] = pcount;
        __syncthreads();

        // Parallel Welford merge across threads
        for(long long s = localSize >> 1; s > 0; s >>= 1)
        {
            if(lid < s)
            {
                const long long countA = ltmpCount[lid];
                const long long countB = ltmpCount[lid + s];
                if(countB > 0)
                {
                    if(countA == 0)
                    {
                        ltmpMean[lid] = ltmpMean[lid + s];
                        ltmpM2[lid] = ltmpM2[lid + s];
                        ltmpCount[lid] = countB;
                    }
                    else
                    {
                        const long long total = countA + countB;
                        const AccumType delta = ltmpMean[lid + s] - ltmpMean[lid];
                        const AccumType countRatio
                            = safeConvert<AccumType>(countB) / safeConvert<AccumType>(total);
                        ltmpMean[lid] = ltmpMean[lid] + delta * countRatio;
                        ltmpM2[lid]
                            = ltmpM2[lid] + ltmpM2[lid + s]
                              + delta * delta * (safeConvert<AccumType>(countA) * countRatio);
                        ltmpCount[lid] = total;
                    }
                }
            }
            __syncthreads();
        }

        pmean = ltmpMean[0];
        AccumType pvar = ltmpM2[0] / safeConvert<AccumType>(args.normCount);
        if(pvar < static_cast<AccumType>(0.0))
        {
            pvar = static_cast<AccumType>(0.0);
        }
        const AccumType prstd
            = static_cast<AccumType>(1.0)
              / gpu_ref::detail::exactSqrt(pvar + safeConvert<AccumType>(args.epsilon));

        if(lid == 0)
        {
            if(mean != nullptr)
            {
                mean[meanOffset] = safeConvert<MEAN_RSTD_TYPE>(pmean);
            }
            if(rstd != nullptr)
            {
                rstd[rstdOffset] = safeConvert<MEAN_RSTD_TYPE>(prstd);
            }
        }

        // Pass 2: normalize and apply optional scale/bias
        for(long long i = lid; i < args.normCount; i += localSize)
        {
            long long xNormOffset = 0;
            long long yNormOffset = 0;
            long long scaleNormOffset = 0;
            long long biasNormOffset = 0;
            if(args.normRank == 1)
            {
                xNormOffset = i * xNStrides[0];
                yNormOffset = i * yNStrides[0];
                if(scale != nullptr)
                {
                    scaleNormOffset = i * scaleNStrides[0];
                }
                if(bias != nullptr)
                {
                    biasNormOffset = i * biasNStrides[0];
                }
            }
            else
            {
                long long rem = i;
                for(int d = args.normRank - 1; d >= 0; --d)
                {
                    const long long dim = nDims[d];
                    const long long coord = rem % dim;
                    rem /= dim;
                    xNormOffset += coord * xNStrides[d];
                    yNormOffset += coord * yNStrides[d];
                    if(scale != nullptr)
                    {
                        scaleNormOffset += coord * scaleNStrides[d];
                    }
                    if(bias != nullptr)
                    {
                        biasNormOffset += coord * biasNStrides[d];
                    }
                }
            }

            const AccumType pscale = scale != nullptr
                                         ? static_cast<AccumType>(toAccum(scale[scaleNormOffset]))
                                         : static_cast<AccumType>(1.0);
            const AccumType pbias = bias != nullptr
                                        ? static_cast<AccumType>(toAccum(bias[biasNormOffset]))
                                        : static_cast<AccumType>(0.0);

            const AccumType val
                = (static_cast<AccumType>(toAccum(x[xBatchOffset + xNormOffset])) - pmean) * prstd
                      * pscale
                  + pbias;
            y[yBatchOffset + yNormOffset] = safeConvert<Y_TYPE>(val);
        }

        __syncthreads();
    }
}
