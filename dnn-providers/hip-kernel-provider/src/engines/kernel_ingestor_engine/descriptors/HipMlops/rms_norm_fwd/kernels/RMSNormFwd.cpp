// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "HipKernelActivation.hpp"
#include "VectorTypes.hpp"

constexpr unsigned int LOCAL_SIZE = HIP_PLUGIN_RMSNORM_LOCAL_SIZE;
constexpr unsigned int INNER_SIZE = HIP_PLUGIN_RMSNORM_INNER_SIZE;
constexpr unsigned int STRIDE = HIP_PLUGIN_RMSNORM_STRIDE;

// Elements per vectorized access along a contiguous row (STRIDE == 1). INNER_SIZE is a
// multiple of it, so rows start aligned and have no tail.
constexpr unsigned int VEC_SIZE = HIP_PLUGIN_RMSNORM_VEC_SIZE;

using InputType = HIP_PLUGIN_RMSNORM_INPUT_TYPE;
using OutputType = HIP_PLUGIN_RMSNORM_OUTPUT_TYPE;
using ScaleType = HIP_PLUGIN_RMSNORM_SCALE_TYPE;
using ComputeType = HIP_PLUGIN_RMSNORM_COMPUTE_TYPE;

template <typename T>
struct alignas(sizeof(T) * VEC_SIZE) Vec
{
    T v[VEC_SIZE];
};

extern "C" __global__ void RMSnormFwd(const InputType* __restrict__ x,
                                      const ScaleType* __restrict__ scale,
                                      const ScaleType* __restrict__ bias,
                                      OutputType* __restrict__ y,
                                      ComputeType* __restrict__ rstd,
                                      float eps,
                                      ComputeType alpha,
                                      ComputeType beta)
{
    // ComputeType must be float to prevent precision loss
    static_assert(hip_kernel_provider::traits::is_same<ComputeType, float>::value,
                  "ComputeType must be float for the RMSnormFwd kernel");

    const unsigned int gid = blockIdx.x;
    const unsigned int lid = threadIdx.x;
    const unsigned int o = gid / STRIDE;
    const unsigned int s = gid % STRIDE;

    float pvar = 0.0f;
    __shared__ float ltmp[LOCAL_SIZE];

    // reduce sum
    if constexpr(VEC_SIZE > 1)
    {
        const auto* xv = reinterpret_cast<const Vec<InputType>*>(x + o * INNER_SIZE);
        for(unsigned int i = lid; i < INNER_SIZE / VEC_SIZE; i += LOCAL_SIZE)
        {
            const Vec<InputType> chunk = xv[i];
            for(unsigned int k = 0; k < VEC_SIZE; ++k)
            {
                float tmp = hip_kernel_provider::cast<float>(chunk.v[k]);
                pvar += tmp * tmp;
            }
        }
    }
    else
    {
        for(unsigned int i = lid; i < INNER_SIZE; i += LOCAL_SIZE)
        {
            size_t idx = o * INNER_SIZE * STRIDE + i * STRIDE + s;
            float tmp = hip_kernel_provider::cast<float>(x[idx]);
            pvar += tmp * tmp;
        }
    }

    ltmp[lid] = pvar;
    __syncthreads();
    for(unsigned int i = LOCAL_SIZE >> 1; i > 0; i >>= 1)
    {
        if(lid < i)
        {
            ltmp[lid] += ltmp[lid + i];
        }
        __syncthreads();
    }

    pvar = ltmp[0] / INNER_SIZE;
    float prstd = rsqrtf(pvar + eps);

    if(lid == 0 && rstd)
    {
        rstd[gid] = prstd;
    }

    // forward calculation
    if constexpr(VEC_SIZE > 1)
    {
        const auto* xv = reinterpret_cast<const Vec<InputType>*>(x + o * INNER_SIZE);
        auto* yv = reinterpret_cast<Vec<OutputType>*>(y + o * INNER_SIZE);
        const auto* sv = reinterpret_cast<const Vec<ScaleType>*>(scale);
        const auto* bv = reinterpret_cast<const Vec<ScaleType>*>(bias);
        for(unsigned int i = lid; i < INNER_SIZE / VEC_SIZE; i += LOCAL_SIZE)
        {
            const Vec<InputType> xc = xv[i];
            const Vec<ScaleType> sc = sv[i];
            Vec<ScaleType> bc;
            if(bias != nullptr)
            {
                bc = bv[i];
            }
            Vec<OutputType> yc;
            for(unsigned int k = 0; k < VEC_SIZE; ++k)
            {
                float y_val = hip_kernel_provider::cast<float>(xc.v[k]) * prstd
                              * hip_kernel_provider::cast<float>(sc.v[k]);
                if(bias != nullptr)
                {
                    y_val += hip_kernel_provider::cast<float>(bc.v[k]);
                }
                y_val = hip_kernel_provider::applyActivation<float,
                                                             hip_kernel_provider::ActivationMode{
                                                                 HIP_PLUGIN_RMSNORM_NRN_OP_ID}>(
                    y_val, alpha, beta);
                yc.v[k] = hip_kernel_provider::cast<OutputType>(y_val);
            }
            yv[i] = yc;
        }
    }
    else
    {
        for(unsigned int i = lid; i < INNER_SIZE; i += LOCAL_SIZE)
        {
            size_t idx = o * INNER_SIZE * STRIDE + i * STRIDE + s;
            float y_val = hip_kernel_provider::cast<float>(x[idx]) * prstd
                          * hip_kernel_provider::cast<float>(scale[i]);
            if(bias != nullptr)
            {
                y_val += hip_kernel_provider::cast<float>(bias[i]);
            }
            y_val = hip_kernel_provider::applyActivation<float,
                                                         hip_kernel_provider::ActivationMode{
                                                             HIP_PLUGIN_RMSNORM_NRN_OP_ID}>(
                y_val, alpha, beta);
            y[idx] = hip_kernel_provider::cast<OutputType>(y_val);
        }
    }
}
