// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include "VectorTypes.hpp"

constexpr unsigned int LOCAL_SIZE = HIP_PLUGIN_LAYERNORM_LOCAL_SIZE;
constexpr unsigned int INNER_SIZE = HIP_PLUGIN_LAYERNORM_INNER_SIZE;
constexpr unsigned int OUTER_SIZE = HIP_PLUGIN_LAYERNORM_OUTER_SIZE;
constexpr unsigned int STRIDE = HIP_PLUGIN_LAYERNORM_STRIDE;

// Rows reduced per block. With more than one, threadIdx.y picks the row (a stride position) and
// the block handles one outer index; each row owns LOCAL_SIZE entries of the shared arrays.
constexpr unsigned int BLOCK_Y = HIP_PLUGIN_LAYERNORM_BLOCK_Y;

// Elements per vectorized access along a contiguous row (STRIDE == 1). INNER_SIZE is a
// multiple of it, so rows start aligned and have no tail.
constexpr unsigned int VEC_SIZE = HIP_PLUGIN_LAYERNORM_VEC_SIZE;

using InputType = HIP_PLUGIN_LAYERNORM_INPUT_TYPE;
using OutputType = HIP_PLUGIN_LAYERNORM_OUTPUT_TYPE;
using ScaleBiasType = HIP_PLUGIN_LAYERNORM_SCALE_BIAS_TYPE;
using MeanInvVarianceType = HIP_PLUGIN_LAYERNORM_MEAN_INV_VARIANCE_TYPE;

template <typename T>
struct alignas(sizeof(T) * VEC_SIZE) Vec
{
    T v[VEC_SIZE];
};

__forceinline__ __device__ void calculateMeanRstd(__shared__ float ltmp1[LOCAL_SIZE],
                                                  __shared__ float ltmp2[LOCAL_SIZE],
                                                  __shared__ unsigned int ltmp3[LOCAL_SIZE],
                                                  const InputType* __restrict__ x,
                                                  const float eps,
                                                  const unsigned int lid,
                                                  const unsigned int o,
                                                  const unsigned int s,
                                                  float& pmean,
                                                  float& prstd)
{
    pmean = 0.0f;
    float pm2 = 0.0f;
    unsigned int pcount = 0;

    if constexpr(VEC_SIZE > 1)
    {
        const auto* xv = reinterpret_cast<const Vec<InputType>*>(x + o * INNER_SIZE);
        for(unsigned int i = lid; i < INNER_SIZE / VEC_SIZE; i += LOCAL_SIZE)
        {
            const Vec<InputType> chunk = xv[i];
            for(unsigned int k = 0; k < VEC_SIZE; ++k)
            {
                float px = hip_kernel_provider::cast<float>(chunk.v[k]);
                ++pcount;
                float delta = px - pmean;
                pmean += delta / static_cast<float>(pcount);
                float delta2 = px - pmean;
                pm2 += delta * delta2;
            }
        }
    }
    else
    {
        for(unsigned int i = lid; i < INNER_SIZE; i += LOCAL_SIZE)
        {
            size_t x_idx = o * INNER_SIZE * STRIDE + i * STRIDE + s;

            float px = hip_kernel_provider::cast<float>(x[x_idx]);
            ++pcount;
            float delta = px - pmean;
            pmean += delta / static_cast<float>(pcount);
            float delta2 = px - pmean;
            pm2 += delta * delta2;
        }
    }

    ltmp1[lid] = pmean;
    ltmp2[lid] = pm2;
    ltmp3[lid] = pcount;
    __syncthreads();
    for(unsigned int i = LOCAL_SIZE >> 1; i > 0; i >>= 1)
    {
        if(lid < i)
        {
            float leftmean = ltmp1[lid];
            float rightmean = ltmp1[lid + i];
            unsigned int leftcount = ltmp3[lid];
            unsigned int rightcount = ltmp3[lid + i];
            unsigned int count = leftcount + rightcount;
            float delta = rightmean - leftmean;
            ltmp1[lid] = count > 0 ? (leftcount * leftmean + rightcount * rightmean) / count : 0.0f;
            ltmp2[lid] += ltmp2[lid + i]
                          + (count > 0 ? delta * delta * leftcount * rightcount / count : 0.0f);
            ltmp3[lid] = count;
        }
        __syncthreads();
    }
    pmean = ltmp1[0];
    float pvar = ltmp2[0] / ltmp3[0];
    prstd = rsqrtf(pvar + eps);
}
