// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#ifndef MIOPEN_HIP_RUNTIME_COMPILE
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bf16.h>
#endif

// Each block reduces a spatial slice for one filter position and an 8 x 8 channel tile.
// Lanes traverse consecutive output positions. The same input and dy values
// contribute to eight products each, without materializing an im2col matrix.
constexpr bool ChannelsLast = CONV_CHANNELS_LAST;
constexpr int Tile          = 8;
constexpr int BlockSize     = 128;
constexpr int Wave          = 32;

extern "C" __global__ void __launch_bounds__(BlockSize)
    MIOpenConvWrW3dFmaHip(const IO_DTYPE* __restrict__ input,
                          const IO_DTYPE* __restrict__ dy,
                          float* __restrict__ partial,
                          int N,
                          int C,
                          int Di,
                          int Hi,
                          int Wi,
                          int K,
                          int Z,
                          int Y,
                          int X,
                          int Do,
                          int Ho,
                          int Wo,
                          int sd,
                          int sh,
                          int sw,
                          int pd,
                          int ph,
                          int pw,
                          int dd,
                          int dh,
                          int dw,
                          int groups)
{
    const int cg                = C / groups;
    const int kg                = K / groups;
    const int ct                = (cg + Tile - 1) / Tile;
    const int kt                = (kg + Tile - 1) / Tile;
    const int taps              = Z * Y * X;
    const int tile              = blockIdx.x;
    const int c0                = (tile % ct) * Tile;
    const int k0                = ((tile / ct) % kt) * Tile;
    const int tap               = (tile / ct / kt) % taps;
    const int group             = tile / ct / kt / taps;
    const int split             = blockIdx.y;
    const int tid               = threadIdx.x;
    const int shift_d           = (tap / X / Y) * dd - pd;
    const int shift_h           = ((tap / X) % Y) * dh - ph;
    const int shift_w           = (tap % X) * dw - pw;
    const int in_vol            = Di * Hi * Wi;
    const int out_vol           = Do * Ho * Wo;
    const int positions         = N * out_vol;
    const int x_channel_stride  = ChannelsLast ? 1 : in_vol;
    const int dy_channel_stride = ChannelsLast ? 1 : out_vol;

    float acc[Tile][Tile] = {};
    const int chunk       = (positions + gridDim.y - 1) / gridDim.y;
    const int end         = min(positions, (split + 1) * chunk);
    for(int m = split * chunk + tid; m < end; m += BlockSize)
    {
        const int n = m / out_vol;
        const int d = ((m / Wo / Ho) % Do) * sd + shift_d;
        const int h = ((m / Wo) % Ho) * sh + shift_h;
        const int w = (m % Wo) * sw + shift_w;
        if(d < 0 || d >= Di || h < 0 || h >= Hi || w < 0 || w >= Wi)
            continue;
        const int spatial = (d * Hi + h) * Wi + w;
        const int xi      = ChannelsLast ? (n * in_vol + spatial) * C + group * cg + c0
                                         : (n * C + group * cg + c0) * in_vol + spatial;
        const int yi      = ChannelsLast ? m * K + group * kg + k0
                                         : (n * K + group * kg + k0) * out_vol + m % out_vol;
        float a[Tile], b[Tile];
        for(int i = 0; i < Tile; ++i)
        {
            a[i] = c0 + i < cg ? static_cast<float>(input[xi + i * x_channel_stride]) : 0.0f;
            b[i] = k0 + i < kg ? static_cast<float>(dy[yi + i * dy_channel_stride]) : 0.0f;
        }
        for(int k = 0; k < Tile; ++k)
            for(int c = 0; c < Tile; ++c)
                acc[k][c] = __builtin_fmaf(a[c], b[k], acc[k][c]);
    }

    // First reduce within each wave, then combine its results across the block.
    __shared__ float sums[BlockSize / Wave][Tile * Tile];
    for(int k = 0; k < Tile; ++k)
        for(int c = 0; c < Tile; ++c)
        {
            float v = acc[k][c];
            for(int delta = Wave / 2; delta > 0; delta /= 2)
                v += __shfl_down(v, delta, Wave);
            if(tid % Wave == 0)
                sums[tid / Wave][k * Tile + c] = v;
        }
    __syncthreads();
    const int k = k0 + tid / Tile;
    const int c = c0 + tid % Tile;
    if(tid < Tile * Tile && k < kg && c < cg)
    {
        float v = 0;
        for(int i = 0; i < BlockSize / Wave; ++i)
            v += sums[i][tid];
        // Store partials in the output weight layout (KZYXC or KCZYX).
        const int output_channel = group * kg + k;
        const int weight         = ChannelsLast ? (output_channel * taps + tap) * cg + c
                                                : (output_channel * cg + c) * taps + tap;
        partial[split * K * cg * taps + weight] = v;
    }
}

// Fixed reduction order avoids atomics across spatial slices.
extern "C" __global__ void MIOpenConvWrW3dFmaReduce(const float* __restrict__ partial,
                                                    IO_DTYPE* __restrict__ dw,
                                                    int weights,
                                                    int splits)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if(i >= weights)
        return;
    float sum = 0;
    for(int s = 0; s < splits; ++s)
        sum += partial[s * weights + i];
    dw[i] = static_cast<IO_DTYPE>(sum);
}
