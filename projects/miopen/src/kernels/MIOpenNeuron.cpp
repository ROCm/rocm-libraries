/*******************************************************************************
 *
 * MIT License
 *
 * Copyright (c) 2025 Advanced Micro Devices, Inc.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in all
 * copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 *
 *******************************************************************************/

#define UNUSED __attribute__((__unused__))

#ifndef MIOPEN_HIP_RUNTIME_COMPILE
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#endif

#ifdef MIOPEN_NEURON_BF16
#define MIOPEN_USE_BFPMIX 1
#endif
#include "activation_functions.hpp"
#include "miopen_cstdint.hpp"

#ifdef MIOPEN_NEURON_BF16
#include "bfloat16_dev.hpp"
using NeuronScalar = float;

template <size_t N>
__device__ __forceinline__ void
ActivationFunction(ushort (&res)[N], const ushort (&data)[N], float gamma, float beta, float alpha)
{
    float input[N], output[N];
    for(size_t i = 0; i < N; ++i)
        input[i] = bfloat16_to_float(data[i]);
    ActivationFunction(output, input, gamma, beta, alpha);
    for(size_t i = 0; i < N; ++i)
        res[i] = float_to_bfloat16(output[i]);
}

template <size_t N>
__device__ __forceinline__ void ActivationFunction_Diff(ushort (&dx)[N],
                                                        const ushort (&dy)[N],
                                                        const ushort (&x)[N],
                                                        const ushort (&y)[N],
                                                        float diff_scale,
                                                        float gamma,
                                                        float beta,
                                                        float alpha)
{
    float grad[N], input[N], output[N], result[N];
    for(size_t i = 0; i < N; ++i)
    {
        grad[i]   = bfloat16_to_float(dy[i]);
        input[i]  = bfloat16_to_float(x[i]);
        output[i] = bfloat16_to_float(y[i]);
    }
    ActivationFunction_Diff(result, grad, input, output, diff_scale, gamma, beta, alpha);
    for(size_t i = 0; i < N; ++i)
        dx[i] = float_to_bfloat16(result[i]);
}
#else
using NeuronScalar = FP_TYPE;
#endif

#ifdef LITE

/**********************************************************************************************
**********************************************************************************************/

// N - batch size
// C - # of maps
// H - map height
// W - map width
// TENS_LEN = (N*C*H*W);
// RD_BLCK = (TENS_LEN%4==0) ? 4 : (TENS_LEN%3==0)? 3 : (TENS_LEN%2==0)? 2 : 1;
// READ_TYPE = (RD_BLCK==4) ? "float4" : (RD_BLCK == 3) ? "float3" : (RD_BLC==2) ? "float2" :
// "float";
// local size = (256, 1, 1)
// global size = ((TENS_LEN/RD_BLCK), 1, 1)

extern "C" __global__ void MIOpenActiveFwdLite(const FP_TYPE* bot,
                                               FP_TYPE* top,
                                               const int map_size_aligned,
                                               NeuronScalar gamma,
                                               NeuronScalar beta,
                                               NeuronScalar alpha,
                                               const int64_t bot_offset,
                                               const int64_t top_offset)
{
    const unsigned int tid   = blockIdx.x * LOCAL_SIZE + threadIdx.x;
    const unsigned int index = tid * MIOPEN_READ_UNIT;

    if(tid >= map_size_aligned)
        return;

    FP_TYPE data[MIOPEN_READ_UNIT];
    FP_TYPE response[MIOPEN_READ_UNIT];

    *((MIOPEN_READ_TYPE*)data) = *((const MIOPEN_READ_TYPE*)(bot + bot_offset + index));

    ActivationFunction(response, data, gamma, beta, alpha);

    *((MIOPEN_READ_TYPE*)(top + top_offset + index)) = *((MIOPEN_READ_TYPE*)response);
}

/**********************************************************************************************
**********************************************************************************************/

extern "C" __global__ void MIOpenActiveFwd2DLite(const FP_TYPE* bot,
                                                 FP_TYPE* top,
                                                 const int map_size_aligned,
                                                 const int height,
                                                 NeuronScalar gamma,
                                                 NeuronScalar beta,
                                                 NeuronScalar alpha,
                                                 const int64_t bot_offset,
                                                 const int64_t top_offset,
                                                 const uint bot_stride,
                                                 const uint top_stride)
{
    const unsigned int x_id = blockIdx.x * LOCAL_SIZE + threadIdx.x;
    const unsigned int y    = blockIdx.y * blockDim.y + threadIdx.y;

    if(x_id >= map_size_aligned)
        return;

    if(y >= height)
        return;

    size_t bot_index = y * bot_stride + x_id * MIOPEN_READ_UNIT;
    size_t top_index = y * top_stride + x_id * MIOPEN_READ_UNIT;

    FP_TYPE data[MIOPEN_READ_UNIT];
    FP_TYPE response[MIOPEN_READ_UNIT];

    *((MIOPEN_READ_TYPE*)data) = *((const MIOPEN_READ_TYPE*)(bot + bot_offset + bot_index));

    ActivationFunction(response, data, gamma, beta, alpha);

    *((MIOPEN_READ_TYPE*)(top + top_offset + top_index)) = *((MIOPEN_READ_TYPE*)response);
}

/**********************************************************************************************
**********************************************************************************************/

extern "C" __global__ void MIOpenActiveBwdLite(FP_TYPE* bot_diff,
                                               const FP_TYPE* top_diff,
                                               const FP_TYPE* bot,
                                               const FP_TYPE* top,
                                               const int map_size_aligned,
                                               NeuronScalar diff_scale,
                                               NeuronScalar gamma,
                                               NeuronScalar beta,
                                               NeuronScalar alpha,
                                               const int64_t bot_diff_offset,
                                               const int64_t top_diff_offset,
                                               const int64_t bot_offset,
                                               const int64_t top_offset)
{
    const unsigned int tid = blockIdx.x * LOCAL_SIZE + threadIdx.x;
    int index              = tid * MIOPEN_READ_UNIT;

    if(tid >= map_size_aligned)
        return;

    FP_TYPE bot_diff_dat[MIOPEN_READ_UNIT];
    FP_TYPE top_diff_dat[MIOPEN_READ_UNIT];
    FP_TYPE bot_dat[MIOPEN_READ_UNIT];
    FP_TYPE top_dat[MIOPEN_READ_UNIT];

    *((MIOPEN_READ_TYPE*)top_diff_dat) =
        *((const MIOPEN_READ_TYPE*)(top_diff + top_diff_offset + index));
    *((MIOPEN_READ_TYPE*)bot_dat) = *((const MIOPEN_READ_TYPE*)(bot + bot_offset + index));
    *((MIOPEN_READ_TYPE*)top_dat) = *((const MIOPEN_READ_TYPE*)(top + top_offset + index));

    ActivationFunction_Diff(
        bot_diff_dat, top_diff_dat, bot_dat, top_dat, diff_scale, gamma, beta, alpha);

    *((MIOPEN_READ_TYPE*)(bot_diff + bot_diff_offset + index)) = *((MIOPEN_READ_TYPE*)bot_diff_dat);
}

/**********************************************************************************************
**********************************************************************************************/

extern "C" __global__ void MIOpenActiveBwd2DLite(FP_TYPE* bot_diff,
                                                 const FP_TYPE* top_diff,
                                                 const FP_TYPE* bot,
                                                 const FP_TYPE* top,
                                                 const int map_size_aligned,
                                                 const int height,
                                                 NeuronScalar diff_scale,
                                                 NeuronScalar gamma,
                                                 NeuronScalar beta,
                                                 NeuronScalar alpha,
                                                 const int64_t bot_diff_offset,
                                                 const int64_t top_diff_offset,
                                                 const int64_t bot_offset,
                                                 const int64_t top_offset,
                                                 const uint32_t bot_diff_stride,
                                                 const uint32_t top_diff_stride,
                                                 const uint32_t bot_stride,
                                                 const uint32_t top_stride)
{
    const unsigned int x_id = blockIdx.x * LOCAL_SIZE + threadIdx.x;
    const unsigned int y    = blockIdx.y * blockDim.y + threadIdx.y;

    if(x_id >= map_size_aligned)
        return;

    if(y >= height)
        return;

    uint32_t bot_diff_index = y * bot_diff_stride + x_id * MIOPEN_READ_UNIT;
    uint32_t top_diff_index = y * top_diff_stride + x_id * MIOPEN_READ_UNIT;
    uint32_t bot_index      = y * bot_stride + x_id * MIOPEN_READ_UNIT;
    uint32_t top_index      = y * top_stride + x_id * MIOPEN_READ_UNIT;

    FP_TYPE bot_diff_dat[MIOPEN_READ_UNIT];
    FP_TYPE top_diff_dat[MIOPEN_READ_UNIT];
    FP_TYPE bot_dat[MIOPEN_READ_UNIT];
    FP_TYPE top_dat[MIOPEN_READ_UNIT];

    *((MIOPEN_READ_TYPE*)top_diff_dat) =
        *((const MIOPEN_READ_TYPE*)(top_diff + top_diff_offset + top_diff_index));
    *((MIOPEN_READ_TYPE*)bot_dat) = *((const MIOPEN_READ_TYPE*)(bot + bot_offset + bot_index));
    *((MIOPEN_READ_TYPE*)top_dat) = *((const MIOPEN_READ_TYPE*)(top + top_offset + top_index));

    ActivationFunction_Diff(
        bot_diff_dat, top_diff_dat, bot_dat, top_dat, diff_scale, gamma, beta, alpha);

    *((MIOPEN_READ_TYPE*)(bot_diff + bot_diff_offset + bot_diff_index)) =
        *((MIOPEN_READ_TYPE*)bot_diff_dat);
}
/**************************************************************************************************************/

#else

// A tensor is walked flat only when its strides are those of a packed NCHW tensor of its
// lengths. Every other layout (channels-last, padded, rank < 4 with synthesized strides)
// is addressed through its per-dimension strides. An empty tensor launches no work.
#define MIOPEN_NRN_USE_STRIDES(N_STRIDE, C_STRIDE, H_STRIDE, W_STRIDE, C, H, W) \
    ((C) != 0 && (H) != 0 && (W) != 0 &&                                        \
     !((W_STRIDE) == 1 && (H_STRIDE) == (W) && (C_STRIDE) == (H) * (W) &&       \
       (N_STRIDE) == (C) * (H) * (W)))

/***************************************************************************************************************/
__launch_bounds__(
    MIOPEN_NRN_GROUP_SZ0* MIOPEN_NRN_GROUP_SZ1* MIOPEN_NRN_GROUP_SZ2) extern "C" __global__
    void MIOpenNeuronFwd(const FP_TYPE* bot,
                         FP_TYPE* top,
                         const int map_size_aligned,
                         NeuronScalar gamma,
                         NeuronScalar beta,
                         NeuronScalar alpha,
                         const int64_t xOffset,
                         const int64_t yOffset)
{
    const unsigned int x = blockIdx.x * MIOPEN_NRN_GROUP_SZ0 + threadIdx.x; // channel x

    if(x >= map_size_aligned)
        return;

    FP_TYPE data[MIOPEN_READ_UNIT];
    FP_TYPE response[MIOPEN_READ_UNIT];
    auto load_element = [&](int i) -> FP_TYPE {
        if constexpr(MIOPEN_NRN_USE_STRIDES(MIOPEN_N_IN_STRIDE,
                                            MIOPEN_C_IN_STRIDE,
                                            MIOPEN_H_IN_STRIDE,
                                            MIOPEN_W_IN_STRIDE,
                                            MIOPEN_C_IN,
                                            MIOPEN_H_IN,
                                            MIOPEN_W_IN))
        {
            const int in_hw      = MIOPEN_H_IN * MIOPEN_W_IN;
            const int in_chw     = MIOPEN_C_IN * in_hw;
            const int loc        = x * MIOPEN_READ_UNIT + i;
            const int loc_in_chw = loc % in_chw;
            const int loc_in_hw  = loc_in_chw % in_hw;
            const int n_loc      = loc / in_chw;
            const int c_loc      = loc_in_chw / in_hw;
            const int h_loc      = loc_in_hw / MIOPEN_W_IN;
            const int w_loc      = loc_in_hw % MIOPEN_W_IN;

            return bot[xOffset + n_loc * MIOPEN_N_IN_STRIDE + c_loc * MIOPEN_C_IN_STRIDE +
                       h_loc * MIOPEN_H_IN_STRIDE + w_loc * MIOPEN_W_IN_STRIDE];
        }
        return bot[xOffset + x * MIOPEN_READ_UNIT + i];
    };

    if constexpr(MIOPEN_N_PIXS_OFF > 0)
    {
        if(x == map_size_aligned - 1)
        {
            int i = 0;
#pragma unroll
            for(; i < MIOPEN_N_PIXS_OFF; ++i)
            {
                data[i] = load_element(i);
            }
#pragma unroll
            for(; i < MIOPEN_READ_UNIT; ++i)
            {
                data[i] = (FP_TYPE)0.f;
            }
        }
        else
        {
#pragma unroll
            for(int i = 0; i < MIOPEN_READ_UNIT; ++i)
            {
                data[i] = load_element(i);
            }
        }
    }
    else
    {
#pragma unroll
        for(int i = 0; i < MIOPEN_READ_UNIT; ++i)
        {
            data[i] = load_element(i);
        }
    }

    ActivationFunction(response, data, gamma, beta, alpha);

    auto store_element = [&](int i, FP_TYPE value) {
        if constexpr(MIOPEN_NRN_USE_STRIDES(MIOPEN_N_OUT_STRIDE,
                                            MIOPEN_C_OUT_STRIDE,
                                            MIOPEN_H_OUT_STRIDE,
                                            MIOPEN_W_OUT_STRIDE,
                                            MIOPEN_C_OUT,
                                            MIOPEN_H_OUT,
                                            MIOPEN_W_OUT))
        {
            const int out_hw     = MIOPEN_H_OUT * MIOPEN_W_OUT;
            const int out_chw    = MIOPEN_C_OUT * MIOPEN_H_OUT * MIOPEN_W_OUT;
            const int loc        = x * MIOPEN_READ_UNIT + i;
            const int loc_in_chw = loc % out_chw;
            const int loc_in_hw  = loc_in_chw % out_hw;
            const int n_loc      = loc / out_chw;
            const int c_loc      = loc_in_chw / out_hw;
            const int h_loc      = loc_in_hw / MIOPEN_W_OUT;
            const int w_loc      = loc_in_hw % MIOPEN_W_OUT;

            top[yOffset + n_loc * MIOPEN_N_OUT_STRIDE + c_loc * MIOPEN_C_OUT_STRIDE +
                h_loc * MIOPEN_H_OUT_STRIDE + w_loc * MIOPEN_W_OUT_STRIDE] = value;
            return;
        }
        top[yOffset + x * MIOPEN_READ_UNIT + i] = value;
    };

    if constexpr(MIOPEN_N_PIXS_OFF > 0)
    {
        if(x == map_size_aligned - 1)
        {
#pragma unroll
            for(int i = 0; i < MIOPEN_N_PIXS_OFF; ++i)
            {
                store_element(i, response[i]);
            }
            return;
        }
    }

#pragma unroll
    for(int i = 0; i < MIOPEN_READ_UNIT; ++i)
    {
        store_element(i, response[i]);
    }
}

__launch_bounds__(
    MIOPEN_NRN_GROUP_SZ0* MIOPEN_NRN_GROUP_SZ1* MIOPEN_NRN_GROUP_SZ2) extern "C" __global__
    void MIOpenNeuronBwd(FP_TYPE* bot_diff,
                         const FP_TYPE* top_diff,
                         const FP_TYPE* bot_data,
                         const FP_TYPE* top_data,
                         const int map_size_aligned,
                         NeuronScalar diff_scale,
                         NeuronScalar gamma,
                         NeuronScalar beta,
                         NeuronScalar alpha,
                         const int64_t dxOffset,
                         const int64_t dyOffset,
                         const int64_t xOffset,
                         const int64_t yOffset)
{
    const unsigned int x = blockIdx.x * MIOPEN_NRN_GROUP_SZ0 + threadIdx.x;

    if(x >= map_size_aligned)
        return;

    FP_TYPE bot_diff_dat[MIOPEN_READ_UNIT];
    FP_TYPE top_diff_dat[MIOPEN_READ_UNIT];
    FP_TYPE bot_dat[MIOPEN_READ_UNIT];
    FP_TYPE top_dat[MIOPEN_READ_UNIT];

    auto load_top_diff = [&](int i) -> FP_TYPE {
        if constexpr(MIOPEN_NRN_USE_STRIDES(MIOPEN_N_DOUT_STRIDE,
                                            MIOPEN_C_DOUT_STRIDE,
                                            MIOPEN_H_DOUT_STRIDE,
                                            MIOPEN_W_DOUT_STRIDE,
                                            MIOPEN_C_DOUT,
                                            MIOPEN_H_DOUT,
                                            MIOPEN_W_DOUT))
        {
            const int dout_hw    = MIOPEN_H_DOUT * MIOPEN_W_DOUT;
            const int dout_chw   = MIOPEN_C_DOUT * dout_hw;
            const int loc        = x * MIOPEN_READ_UNIT + i;
            const int loc_in_chw = loc % dout_chw;
            const int loc_in_hw  = loc_in_chw % dout_hw;
            const int n_loc      = loc / dout_chw;
            const int c_loc      = loc_in_chw / dout_hw;
            const int h_loc      = loc_in_hw / MIOPEN_W_DOUT;
            const int w_loc      = loc_in_hw % MIOPEN_W_DOUT;

            return top_diff[dyOffset + n_loc * MIOPEN_N_DOUT_STRIDE + c_loc * MIOPEN_C_DOUT_STRIDE +
                            h_loc * MIOPEN_H_DOUT_STRIDE + w_loc * MIOPEN_W_DOUT_STRIDE];
        }
        return top_diff[dyOffset + x * MIOPEN_READ_UNIT + i];
    };

    auto load_bot_data = [&](int i) -> FP_TYPE {
        if constexpr(MIOPEN_NRN_USE_STRIDES(MIOPEN_N_IN_STRIDE,
                                            MIOPEN_C_IN_STRIDE,
                                            MIOPEN_H_IN_STRIDE,
                                            MIOPEN_W_IN_STRIDE,
                                            MIOPEN_C_IN,
                                            MIOPEN_H_IN,
                                            MIOPEN_W_IN))
        {
            const int in_hw      = MIOPEN_H_IN * MIOPEN_W_IN;
            const int in_chw     = MIOPEN_C_IN * in_hw;
            const int loc        = x * MIOPEN_READ_UNIT + i;
            const int loc_in_chw = loc % in_chw;
            const int loc_in_hw  = loc_in_chw % in_hw;
            const int n_loc      = loc / in_chw;
            const int c_loc      = loc_in_chw / in_hw;
            const int h_loc      = loc_in_hw / MIOPEN_W_IN;
            const int w_loc      = loc_in_hw % MIOPEN_W_IN;

            return bot_data[xOffset + n_loc * MIOPEN_N_IN_STRIDE + c_loc * MIOPEN_C_IN_STRIDE +
                            h_loc * MIOPEN_H_IN_STRIDE + w_loc * MIOPEN_W_IN_STRIDE];
        }
        return bot_data[xOffset + x * MIOPEN_READ_UNIT + i];
    };

    auto load_top_data = [&](int i) -> FP_TYPE {
        if constexpr(MIOPEN_NRN_USE_STRIDES(MIOPEN_N_OUT_STRIDE,
                                            MIOPEN_C_OUT_STRIDE,
                                            MIOPEN_H_OUT_STRIDE,
                                            MIOPEN_W_OUT_STRIDE,
                                            MIOPEN_C_OUT,
                                            MIOPEN_H_OUT,
                                            MIOPEN_W_OUT))
        {
            const int out_hw     = MIOPEN_H_OUT * MIOPEN_W_OUT;
            const int out_chw    = MIOPEN_C_OUT * MIOPEN_H_OUT * MIOPEN_W_OUT;
            const int loc        = x * MIOPEN_READ_UNIT + i;
            const int loc_in_chw = loc % out_chw;
            const int loc_in_hw  = loc_in_chw % out_hw;
            const int n_loc      = loc / out_chw;
            const int c_loc      = loc_in_chw / out_hw;
            const int h_loc      = loc_in_hw / MIOPEN_W_OUT;
            const int w_loc      = loc_in_hw % MIOPEN_W_OUT;

            return top_data[yOffset + n_loc * MIOPEN_N_OUT_STRIDE + c_loc * MIOPEN_C_OUT_STRIDE +
                            h_loc * MIOPEN_H_OUT_STRIDE + w_loc * MIOPEN_W_OUT_STRIDE];
        }
        return top_data[yOffset + x * MIOPEN_READ_UNIT + i];
    };

    if constexpr(MIOPEN_N_PIXS_OFF > 0)
    {
        if(x == map_size_aligned - 1)
        {
            int i = 0;
#pragma unroll
            for(; i < MIOPEN_N_PIXS_OFF; ++i)
            {
                top_diff_dat[i] = load_top_diff(i);
                bot_dat[i]      = load_bot_data(i);
                top_dat[i]      = load_top_data(i);
            }
#pragma unroll
            for(; i < MIOPEN_READ_UNIT; ++i)
            {
                top_diff_dat[i] = (FP_TYPE)0.f;
                bot_dat[i]      = (FP_TYPE)0.f;
                top_dat[i]      = (FP_TYPE)0.f;
            }
        }
        else
        {
#pragma unroll
            for(int i = 0; i < MIOPEN_READ_UNIT; ++i)
            {
                top_diff_dat[i] = load_top_diff(i);
                bot_dat[i]      = load_bot_data(i);
                top_dat[i]      = load_top_data(i);
            }
        }
    }
    else
    {
#pragma unroll
        for(int i = 0; i < MIOPEN_READ_UNIT; ++i)
        {
            top_diff_dat[i] = load_top_diff(i);
            bot_dat[i]      = load_bot_data(i);
            top_dat[i]      = load_top_data(i);
        }
    }

    ActivationFunction_Diff(
        bot_diff_dat, top_diff_dat, bot_dat, top_dat, diff_scale, gamma, beta, alpha);

    auto store_bot_diff = [&](int i, FP_TYPE value) {
        if constexpr(MIOPEN_NRN_USE_STRIDES(MIOPEN_N_DIN_STRIDE,
                                            MIOPEN_C_DIN_STRIDE,
                                            MIOPEN_H_DIN_STRIDE,
                                            MIOPEN_W_DIN_STRIDE,
                                            MIOPEN_C_DIN,
                                            MIOPEN_H_DIN,
                                            MIOPEN_W_DIN))
        {
            const int din_hw     = MIOPEN_H_DIN * MIOPEN_W_DIN;
            const int din_chw    = MIOPEN_C_DIN * din_hw;
            const int loc        = x * MIOPEN_READ_UNIT + i;
            const int loc_in_chw = loc % din_chw;
            const int loc_in_hw  = loc_in_chw % din_hw;
            const int n_loc      = loc / din_chw;
            const int c_loc      = loc_in_chw / din_hw;
            const int h_loc      = loc_in_hw / MIOPEN_W_DIN;
            const int w_loc      = loc_in_hw % MIOPEN_W_DIN;

            bot_diff[dxOffset + n_loc * MIOPEN_N_DIN_STRIDE + c_loc * MIOPEN_C_DIN_STRIDE +
                     h_loc * MIOPEN_H_DIN_STRIDE + w_loc * MIOPEN_W_DIN_STRIDE] = value;
            return;
        }
        bot_diff[dxOffset + x * MIOPEN_READ_UNIT + i] = value;
    };

    if constexpr(MIOPEN_N_PIXS_OFF > 0)
    {
        if(x == map_size_aligned - 1)
        {
#pragma unroll
            for(int i = 0; i < MIOPEN_N_PIXS_OFF; ++i)
            {
                store_bot_diff(i, bot_diff_dat[i]);
            }
            return;
        }
    }

#pragma unroll
    for(int i = 0; i < MIOPEN_READ_UNIT; ++i)
    {
        store_bot_diff(i, bot_diff_dat[i]);
    }
}

#endif // #ifdef LITE
