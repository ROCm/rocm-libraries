// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// Winograd F(2x2, 3x3) convolution of NCHW BF16 tensors with stride 1, for targets that have the
// gfx12 WMMA instructions.
//
// The products use BF16 operands and FP32 accumulation. The transforms are computed in FP32, since
// there are no BF16 additions. The interpolation points are 0, 1, -1 and infinity.

#ifndef MIOPEN_HIP_RUNTIME_COMPILE
#include <hip/hip_runtime.h>
#endif

#include "miopen_cstdint.hpp"

// Work items per group. 8 waves, each one computes 2 of the 16 frequencies.
#ifndef BLOCK_SIZE
#define BLOCK_SIZE 256
#endif

// Output channels per group, a multiple of 16
#ifndef OUT_CHANNELS
#define OUT_CHANNELS 64
#endif

constexpr int block_size           = BLOCK_SIZE;
constexpr int out_channels         = OUT_CHANNELS;
constexpr int wmma_size            = 16; // The matrices are 16x16.
constexpr int tiles                = wmma_size;
constexpr int in_channels          = 2 * wmma_size; // per iteration
constexpr int frequencies          = 16;
constexpr int waves                = 8;
constexpr int frequencies_per_wave = frequencies / waves;
constexpr int out_groups           = out_channels / wmma_size;

static_assert(block_size == 32 * waves);

typedef __bf16 Bf16x8 __attribute__((ext_vector_type(8)));
typedef float Fp32x8 __attribute__((ext_vector_type(8)));

struct __attribute__((packed)) UnalignedUint64
{
    uint64_t value;
};

__device__ inline float ToFp32(uint16_t x)
{
    return __uint_as_float(static_cast<uint32_t>(x) << 16);
}

// __syncthreads() also orders accesses to global memory. That invalidates the cache and waits for
// all stores, but the items of a group share only LDS.
__device__ inline void LdsBarrier()
{
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

// Rounds to nearest, ties to even. The bits are in the upper half.
__device__ inline uint32_t RoundToBf16(float value)
{
    const uint32_t x = __float_as_uint(value);
    return x + 0x7fffu + ((x >> 16) & 1u);
}

__device__ inline uint16_t ToBf16(float value)
{
    // Rounding could turn a NaN into infinity. Set the quiet bit of a NaN instead.
    const uint32_t x = __float_as_uint(value);
    return static_cast<uint16_t>((__builtin_isnan(value) ? x | 0x400000u : RoundToBf16(value)) >>
                                 16);
}

// The lower halves of NaNs have to be 0. This holds for the results of additions of BF16 values.
__device__ inline uint32_t PackBf16(float low, float high)
{
    return (RoundToBf16(low) >> 16) | (RoundToBf16(high) & 0xffff0000u);
}

// The transformed filter has the layout
// [out channel / out_channels][in channel / 16][frequency][out channel % out_channels][in channel %
// 16], with both numbers of channels padded.
extern "C" __global__
__launch_bounds__(BLOCK_SIZE) void WinogradBf16TransformFilter(const uint16_t* __restrict__ filter,
                                                               uint16_t* __restrict__ transformed,
                                                               int n_out,
                                                               int n_in,
                                                               int n_out_padded,
                                                               int n_in_padded,
                                                               int is_backward)
{
    const int index = blockIdx.x * BLOCK_SIZE + threadIdx.x;
    if(index >= n_out_padded * n_in_padded)
        return;
    const int out = index / n_in_padded;
    const int in  = index % n_in_padded;

    // Load from a valid address also for the padding. This avoids branches, so that the compiler
    // issues all loads before it waits for the first one.
    const bool is_valid = out < n_out && in < n_in;
    const int safe_out  = min(out, n_out - 1);
    const int safe_in   = min(in, n_in - 1);
    // Backward-data is a convolution with the transposed and flipped filter.
    const uint64_t pair = is_backward ? static_cast<uint64_t>(safe_in) * n_out + safe_out
                                      : static_cast<uint64_t>(safe_out) * n_in + safe_in;

    uint16_t raw[9];
#pragma unroll
    for(int i = 0; i < 9; ++i)
        raw[i] = filter[pair * 9 + i];

    float g[3][3];
#pragma unroll
    for(int i = 0; i < 9; ++i)
        g[i / 3][i % 3] = is_valid ? ToFp32(is_backward ? raw[8 - i] : raw[i]) : 0.f;

    float columns[4][3];
    for(int j = 0; j < 3; ++j)
    {
        const float even = .5f * (g[0][j] + g[2][j]);
        const float odd  = .5f * g[1][j];
        columns[0][j]    = g[0][j];
        columns[1][j]    = even + odd;
        columns[2][j]    = even - odd;
        columns[3][j]    = g[2][j];
    }

    constexpr int matrix_size = out_channels * wmma_size;
    const uint64_t matrix =
        static_cast<uint64_t>(out / out_channels) * (n_in_padded / wmma_size) + in / wmma_size;
    uint16_t* const result = transformed + matrix * frequencies * matrix_size +
                             (out % out_channels) * wmma_size + in % wmma_size;
    for(int i = 0; i < 4; ++i)
    {
        const float even                  = .5f * (columns[i][0] + columns[i][2]);
        const float odd                   = .5f * columns[i][1];
        result[(i * 4 + 0) * matrix_size] = ToBf16(columns[i][0]);
        result[(i * 4 + 1) * matrix_size] = ToBf16(even + odd);
        result[(i * 4 + 2) * matrix_size] = ToBf16(even - odd);
        result[(i * 4 + 3) * matrix_size] = ToBf16(columns[i][2]);
    }
}

// Each group computes out_channels channels of 16 tiles of 2x2 pixels.
extern "C" __global__
__launch_bounds__(BLOCK_SIZE) void WinogradBf16Conv(const uint16_t* __restrict__ input,
                                                    const uint16_t* __restrict__ filter,
                                                    uint16_t* __restrict__ output,
                                                    int batch,
                                                    int n_in,
                                                    int in_height,
                                                    int in_width,
                                                    int n_out,
                                                    int out_height,
                                                    int out_width,
                                                    int pad_h,
                                                    int pad_w,
                                                    int n_in_padded)
{
    static __shared__ union alignas(16)
    {
        uint32_t input[2][frequencies][tiles][wmma_size / 2]; // pairs of channels
        float output[frequencies][wmma_size][tiles];
    } lds;

    const int item = threadIdx.x;
    const int lane = item % 32;
    const int wave = item / 32;

    const int tiles_w     = (out_width + 1) / 2;
    const int tiles_image = (out_height + 1) / 2 * tiles_w;
    const int tiles_total = batch * tiles_image;
    const int first_tile  = blockIdx.x * tiles;
    const int first_out   = blockIdx.y * out_channels;

    // The tile and the pair of channels that this item transforms. The items of a wave read few
    // channels, so their addresses are close.
    const int tile         = first_tile + item % tiles;
    const int channel_pair = item / tiles;
    const bool is_tile     = tile < tiles_total;
    const int top          = tile % tiles_image / tiles_w * 2 - pad_h;
    const int left         = tile % tiles_image % tiles_w * 2 - pad_w;
    // Read 4 pixels inside of the image and shift the padding in.
    const int read_left      = min(max(left, 0), in_width - 4);
    const int shift          = (left - read_left) * 16;
    const int shift_left     = max(-shift, 0);
    const int shift_right    = min(max(shift, 0), 63);
    const uint32_t tile_mask = is_tile && shift < 64 ? ~0u : 0u;

    // The rows of the first channel that this item reads. The addresses are valid also for padding.
    const int64_t plane = static_cast<int64_t>(in_height) * in_width;
    const uint16_t* rows_in[4];
#pragma unroll
    for(int y = 0; y < 4; ++y)
        rows_in[y] = input +
                     (static_cast<int64_t>(min(tile, tiles_total - 1) / tiles_image) * n_in +
                      channel_pair * 2) *
                         plane +
                     static_cast<int64_t>(min(max(top + y, 0), in_height - 1)) * in_width +
                     read_left;

    // The WMMA operands are column-major for the lanes: 16 rows and 2 halves of the columns.
    const int row  = lane % 16;
    const int half = lane / 16;

    Fp32x8 sums[frequencies_per_wave][out_groups];
    for(auto& frequency : sums)
        for(auto& sum : frequency)
            sum = 0.f;

    constexpr int matrix_size = out_channels * wmma_size;
    const uint16_t* filter_block =
        filter + static_cast<uint64_t>(blockIdx.y) * n_in_padded * frequencies * out_channels +
        wave * frequencies_per_wave * matrix_size + row * wmma_size + half * 8;

    for(int first_in = 0; first_in < n_in_padded;
        first_in += in_channels, filter_block += 2 * frequencies * matrix_size)
    {
        // Issue all loads before the first use of any of them.
        uint64_t raw[2][4];
        uint32_t masks[2];
#pragma unroll
        for(int i = 0; i < 2; ++i)
        {
            const int channel = first_in + channel_pair * 2 + i;
            masks[i]          = channel < n_in ? tile_mask : 0u;
#pragma unroll
            for(int y = 0; y < 4; ++y)
            {
                const uint16_t* p = rows_in[y] + i * plane;
                p                 = channel < n_in ? p : input; // any valid address
                raw[i][y]         = reinterpret_cast<const UnalignedUint64*>(p)->value;
            }
        }
#pragma unroll
        for(int y = 0; y < 4; ++y)
            rows_in[y] += in_channels * plane;
        float columns[2][4][4];
#pragma unroll
        for(int i = 0; i < 2; ++i)
        {
            float d[4][4];
#pragma unroll
            for(int y = 0; y < 4; ++y)
            {
                const uint32_t mask =
                    static_cast<uint32_t>(top + y) < static_cast<uint32_t>(in_height) ? masks[i]
                                                                                      : 0u;
                const uint64_t pixels = (raw[i][y] << shift_left) >> shift_right;
                const uint32_t low    = static_cast<uint32_t>(pixels) & mask;
                const uint32_t high   = static_cast<uint32_t>(pixels >> 32) & mask;
                d[y][0]               = __uint_as_float(low << 16);
                d[y][1]               = __uint_as_float(low & 0xffff0000u);
                d[y][2]               = __uint_as_float(high << 16);
                d[y][3]               = __uint_as_float(high & 0xffff0000u);
            }
#pragma unroll
            for(int x = 0; x < 4; ++x)
            {
                columns[i][0][x] = d[0][x] - d[2][x];
                columns[i][1][x] = d[1][x] + d[2][x];
                columns[i][2][x] = d[2][x] - d[1][x];
                columns[i][3][x] = d[1][x] - d[3][x];
            }
        }
#pragma unroll
        for(int y = 0; y < 4; ++y)
        {
            auto& matrix  = lds.input[channel_pair / 8];
            const auto& a = columns[0][y];
            const auto& b = columns[1][y];
            const int t   = item % tiles;
            const int c   = channel_pair % 8;

            matrix[y * 4 + 0][t][c] = PackBf16(a[0] - a[2], b[0] - b[2]);
            matrix[y * 4 + 1][t][c] = PackBf16(a[1] + a[2], b[1] + b[2]);
            matrix[y * 4 + 2][t][c] = PackBf16(a[2] - a[1], b[2] - b[1]);
            matrix[y * 4 + 3][t][c] = PackBf16(a[1] - a[3], b[1] - b[3]);
        }
        LdsBarrier();
#pragma unroll
        for(int i = 0; i < 2; ++i)
#pragma unroll
            for(int f = 0; f < frequencies_per_wave; ++f)
            {
                const auto in_matrix = *reinterpret_cast<const Bf16x8*>(
                    &lds.input[i][wave * frequencies_per_wave + f][row][half * 4]);
#pragma unroll
                for(int k = 0; k < out_groups; ++k)
                {
                    const auto filter_matrix = *reinterpret_cast<const Bf16x8*>(
                        filter_block + (i * frequencies + f) * matrix_size +
                        k * wmma_size * wmma_size);
                    sums[f][k] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(
                        filter_matrix, in_matrix, sums[f][k]);
                }
            }
        LdsBarrier();
    }

#pragma unroll
    for(int k = 0; k < out_groups; ++k)
    {
#pragma unroll
        for(int f = 0; f < frequencies_per_wave; ++f)
#pragma unroll
            for(int i = 0; i < 8; ++i)
                lds.output[wave * frequencies_per_wave + f][half * 8 + i][row] = sums[f][k][i];
        LdsBarrier();

        const int channel  = first_out + k * wmma_size + item / tiles;
        const int out_tile = first_tile + item % tiles;

        float rows[2][4];
#pragma unroll
        for(int x = 0; x < 4; ++x)
        {
            float m[4];
#pragma unroll
            for(int y = 0; y < 4; ++y)
                m[y] = lds.output[y * 4 + x][item / tiles][item % tiles];
            rows[0][x] = m[0] + m[1] + m[2];
            rows[1][x] = m[1] - m[2] - m[3];
        }
        if(channel < n_out && out_tile < tiles_total)
        {
            const int out_y = out_tile % tiles_image / tiles_w * 2;
            const int out_x = out_tile % tiles_image % tiles_w * 2;
#pragma unroll
            for(int y = 0; y < 2; ++y)
            {
                if(out_y + y >= out_height)
                    continue;
                auto* const pixels =
                    output +
                    ((static_cast<uint64_t>(out_tile / tiles_image) * n_out + channel) *
                         out_height +
                     out_y + y) *
                        out_width +
                    out_x;
                pixels[0] = ToBf16(rows[y][0] + rows[y][1] + rows[y][2]);
                if(out_x + 1 < out_width)
                    pixels[1] = ToBf16(rows[y][1] - rows[y][2] - rows[y][3]);
            }
        }
        LdsBarrier();
    }
}
