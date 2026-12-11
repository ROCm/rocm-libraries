// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include "LayernormCommon.hpp"

extern "C" __global__ void LayernormFwd(const InputType* __restrict__ x,
                                        OutputType* __restrict__ y,
                                        const ScaleBiasType* __restrict__ scale,
                                        const ScaleBiasType* __restrict__ bias,
                                        MeanInvVarianceType* __restrict__ mean,
                                        MeanInvVarianceType* __restrict__ rstd,
                                        const float eps)
{
    const unsigned int lid = threadIdx.x;
    const unsigned int o = BLOCK_Y > 1 ? blockIdx.x : blockIdx.x / STRIDE;
    const unsigned int s = BLOCK_Y > 1 ? threadIdx.y : blockIdx.x % STRIDE;
    const unsigned int gid = o * STRIDE + s;

    __shared__ float ltmp1[LOCAL_SIZE * BLOCK_Y];
    __shared__ float ltmp2[LOCAL_SIZE * BLOCK_Y];
    __shared__ unsigned int ltmp3[LOCAL_SIZE * BLOCK_Y];
    const unsigned int rowBase = threadIdx.y * LOCAL_SIZE;
    float pmean;
    float prstd;
    calculateMeanRstd(
        ltmp1 + rowBase, ltmp2 + rowBase, ltmp3 + rowBase, x, eps, lid, o, s, pmean, prstd);

    if(lid == 0)
    {
        if(mean)
        {
            mean[gid] = hip_kernel_provider::cast<MeanInvVarianceType>(pmean);
        }
        if(rstd)
        {
            rstd[gid] = hip_kernel_provider::cast<MeanInvVarianceType>(prstd);
        }
    }

    if constexpr(VEC_SIZE > 1)
    {
        const auto* xv = reinterpret_cast<const Vec<InputType>*>(x + o * INNER_SIZE);
        auto* yv = reinterpret_cast<Vec<OutputType>*>(y + o * INNER_SIZE);
        const auto* sv = reinterpret_cast<const Vec<ScaleBiasType>*>(scale);
        const auto* bv = reinterpret_cast<const Vec<ScaleBiasType>*>(bias);
        for(unsigned int i = lid; i < INNER_SIZE / VEC_SIZE; i += LOCAL_SIZE)
        {
            const Vec<InputType> xc = xv[i];
            Vec<ScaleBiasType> sc;
            Vec<ScaleBiasType> bc;
            if(scale)
            {
                sc = sv[i];
            }
            if(bias)
            {
                bc = bv[i];
            }
            Vec<OutputType> yc;
            for(unsigned int k = 0; k < VEC_SIZE; ++k)
            {
                float pscale = scale ? hip_kernel_provider::cast<float>(sc.v[k]) : 1.0f;
                float pbias = bias ? hip_kernel_provider::cast<float>(bc.v[k]) : 0.0f;
                float val
                    = (hip_kernel_provider::cast<float>(xc.v[k]) - pmean) * prstd * pscale + pbias;
                yc.v[k] = hip_kernel_provider::cast<OutputType>(val);
            }
            yv[i] = yc;
        }
    }
    else
    {
        for(unsigned int i = lid; i < INNER_SIZE; i += LOCAL_SIZE)
        {
            size_t idx = o * INNER_SIZE * STRIDE + i * STRIDE + s;

            float pscale = scale ? hip_kernel_provider::cast<float>(scale[i]) : 1.0f;
            float pbias = bias ? hip_kernel_provider::cast<float>(bias[i]) : 0.0f;

            float val = (hip_kernel_provider::cast<float>(x[idx]) - pmean) * prstd * pscale + pbias;
            y[idx] = hip_kernel_provider::cast<OutputType>(val);
        }
    }
}
