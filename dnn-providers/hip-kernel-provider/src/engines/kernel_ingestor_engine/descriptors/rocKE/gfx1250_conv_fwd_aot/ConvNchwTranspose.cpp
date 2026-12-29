// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "ConvNchwTransposeContract.hpp"
#include <hip/hip_runtime.h>

using namespace hkp_conv_nchw_transpose;

namespace
{

/// WIDTH 16-bit elements moved as one global load or store.
template <int32_t WIDTH>
struct alignas(2 * WIDTH) Pack
{
    uint16_t v[WIDTH];
};

/// One block transposes one TILE x TILE tile of every matrix of the batch it walks,
/// through LDS: it loads the tile's rows with WIDTH-element vectors along cols, then
/// stores the tile's columns with WIDTH-element vectors along rows. The host launches a
/// width only where it divides rows and cols, so a vector is wholly inside the matrix or
/// wholly outside it and every vector access is aligned.
template <int32_t WIDTH>
__device__ void transposeTile(const uint16_t* __restrict__ src,
                              uint16_t* __restrict__ dst,
                              int32_t batch,
                              int32_t rows,
                              int32_t cols)
{
    // Odd word stride between LDS rows, so a column read spreads over the banks.
    __shared__ uint16_t tile[TILE][TILE + 2];
    constexpr int32_t LANES = TILE / WIDTH;
    constexpr int32_t ROWS_PER_PASS = BLOCK_THREADS / LANES;
    static_assert(TILE % WIDTH == 0 && BLOCK_THREADS % LANES == 0 && TILE % ROWS_PER_PASS == 0,
                  "ConvNchwTranspose tile shape");

    const int32_t tilesCols = (cols + TILE - 1) / TILE;
    const int32_t row0 = static_cast<int32_t>(blockIdx.x) / tilesCols * TILE;
    const int32_t col0 = static_cast<int32_t>(blockIdx.x) % tilesCols * TILE;
    const int32_t lane = static_cast<int32_t>(threadIdx.x) % LANES * WIDTH;
    const int32_t first = static_cast<int32_t>(threadIdx.x) / LANES;
    const int64_t matrix = static_cast<int64_t>(rows) * cols;

    for(int64_t b = blockIdx.z; b < batch; b += gridDim.z)
    {
        const uint16_t* in = src + b * matrix;
        uint16_t* out = dst + b * matrix;
        for(int32_t r = first; r < TILE; r += ROWS_PER_PASS)
        {
            const int32_t row = row0 + r;
            const int32_t col = col0 + lane;
            if(row < rows && col < cols)
            {
                const auto pack = *reinterpret_cast<const Pack<WIDTH>*>(
                    in + static_cast<int64_t>(row) * cols + col);
                for(int32_t i = 0; i < WIDTH; ++i)
                {
                    tile[r][lane + i] = pack.v[i];
                }
            }
        }
        __syncthreads();
        for(int32_t c = first; c < TILE; c += ROWS_PER_PASS)
        {
            const int32_t col = col0 + c;
            const int32_t row = row0 + lane;
            if(col < cols && row < rows)
            {
                Pack<WIDTH> pack;
                for(int32_t i = 0; i < WIDTH; ++i)
                {
                    pack.v[i] = tile[lane + i][c];
                }
                *reinterpret_cast<Pack<WIDTH>*>(out + static_cast<int64_t>(col) * rows + row)
                    = pack;
            }
        }
        // The next matrix reuses the tile.
        __syncthreads();
    }
}

/// NARROW_COLS: one block moves narrowSpan(cols) whole rows of each matrix of the batch it
/// walks. The rows are one contiguous run of the input, loaded with WIDTH-element vectors
/// whatever cols is; the block then stores each column's part of them, a contiguous run of
/// an output row, with WIDTH-element vectors along rows. The host launches a width that
/// divides rows, so every span and every run starts aligned to it.
template <int32_t WIDTH>
__device__ void transposeNarrowCols(const uint16_t* __restrict__ src,
                                    uint16_t* __restrict__ dst,
                                    int32_t batch,
                                    int32_t rows,
                                    int32_t cols)
{
    __shared__ uint16_t lines[NARROW_LDS_ELEMENTS];
    const int32_t span = narrowSpan(cols);
    const int32_t row0 = static_cast<int32_t>(blockIdx.x) * span;
    const int32_t count = min(span, rows - row0);
    const int32_t elements = count * cols;
    const int64_t matrix = static_cast<int64_t>(rows) * cols;

    for(int64_t b = blockIdx.z; b < batch; b += gridDim.z)
    {
        const uint16_t* in = src + b * matrix + static_cast<int64_t>(row0) * cols;
        uint16_t* out = dst + b * matrix + row0;
        for(int32_t i = static_cast<int32_t>(threadIdx.x) * WIDTH; i < elements;
            i += BLOCK_THREADS * WIDTH)
        {
            const auto pack = *reinterpret_cast<const Pack<WIDTH>*>(in + i);
            for(int32_t k = 0; k < WIDTH; ++k)
            {
                lines[i + k] = pack.v[k];
            }
        }
        __syncthreads();
        for(int32_t i = static_cast<int32_t>(threadIdx.x) * WIDTH; i < elements;
            i += BLOCK_THREADS * WIDTH)
        {
            // count is a multiple of WIDTH, so a vector never crosses into the next column.
            const int32_t col = i / count;
            const int32_t row = i - col * count;
            Pack<WIDTH> pack;
            for(int32_t k = 0; k < WIDTH; ++k)
            {
                pack.v[k] = lines[(row + k) * cols + col];
            }
            *reinterpret_cast<Pack<WIDTH>*>(out + static_cast<int64_t>(col) * rows + row) = pack;
        }
        // The next matrix reuses the lines.
        __syncthreads();
    }
}

/// NARROW_ROWS, the mirror of NARROW_COLS: one block moves narrowSpan(rows) columns of each
/// matrix, loading each row's part of them with WIDTH-element vectors along cols and
/// storing them as one contiguous run of the output. The host launches a width that
/// divides cols.
template <int32_t WIDTH>
__device__ void transposeNarrowRows(const uint16_t* __restrict__ src,
                                    uint16_t* __restrict__ dst,
                                    int32_t batch,
                                    int32_t rows,
                                    int32_t cols)
{
    __shared__ uint16_t lines[NARROW_LDS_ELEMENTS];
    const int32_t span = narrowSpan(rows);
    const int32_t col0 = static_cast<int32_t>(blockIdx.x) * span;
    const int32_t count = min(span, cols - col0);
    const int32_t elements = count * rows;
    const int64_t matrix = static_cast<int64_t>(rows) * cols;

    for(int64_t b = blockIdx.z; b < batch; b += gridDim.z)
    {
        const uint16_t* in = src + b * matrix + col0;
        uint16_t* out = dst + b * matrix + static_cast<int64_t>(col0) * rows;
        for(int32_t i = static_cast<int32_t>(threadIdx.x) * WIDTH; i < elements;
            i += BLOCK_THREADS * WIDTH)
        {
            // count is a multiple of WIDTH, so a vector never crosses into the next row.
            const int32_t row = i / count;
            const int32_t col = i - row * count;
            const auto pack = *reinterpret_cast<const Pack<WIDTH>*>(
                in + static_cast<int64_t>(row) * cols + col);
            for(int32_t k = 0; k < WIDTH; ++k)
            {
                lines[(col + k) * rows + row] = pack.v[k];
            }
        }
        __syncthreads();
        for(int32_t i = static_cast<int32_t>(threadIdx.x) * WIDTH; i < elements;
            i += BLOCK_THREADS * WIDTH)
        {
            Pack<WIDTH> pack;
            for(int32_t k = 0; k < WIDTH; ++k)
            {
                pack.v[k] = lines[i + k];
            }
            *reinterpret_cast<Pack<WIDTH>*>(out + i) = pack;
        }
        // The next matrix reuses the lines.
        __syncthreads();
    }
}

} // namespace

extern "C" __global__ void __launch_bounds__(BLOCK_THREADS)
    ConvNchwTranspose16V1(const uint16_t* __restrict__ src,
                          uint16_t* __restrict__ dst,
                          int32_t batch,
                          int32_t rows,
                          int32_t cols)
{
    transposeTile<1>(src, dst, batch, rows, cols);
}

extern "C" __global__ void __launch_bounds__(BLOCK_THREADS)
    ConvNchwTranspose16V2(const uint16_t* __restrict__ src,
                          uint16_t* __restrict__ dst,
                          int32_t batch,
                          int32_t rows,
                          int32_t cols)
{
    transposeTile<2>(src, dst, batch, rows, cols);
}

extern "C" __global__ void __launch_bounds__(BLOCK_THREADS)
    ConvNchwTranspose16V4(const uint16_t* __restrict__ src,
                          uint16_t* __restrict__ dst,
                          int32_t batch,
                          int32_t rows,
                          int32_t cols)
{
    transposeTile<4>(src, dst, batch, rows, cols);
}

extern "C" __global__ void __launch_bounds__(BLOCK_THREADS)
    ConvNchwTranspose16V8(const uint16_t* __restrict__ src,
                          uint16_t* __restrict__ dst,
                          int32_t batch,
                          int32_t rows,
                          int32_t cols)
{
    transposeTile<8>(src, dst, batch, rows, cols);
}

extern "C" __global__ void __launch_bounds__(BLOCK_THREADS)
    ConvNchwTranspose16NarrowColsV1(const uint16_t* __restrict__ src,
                                    uint16_t* __restrict__ dst,
                                    int32_t batch,
                                    int32_t rows,
                                    int32_t cols)
{
    transposeNarrowCols<1>(src, dst, batch, rows, cols);
}

extern "C" __global__ void __launch_bounds__(BLOCK_THREADS)
    ConvNchwTranspose16NarrowColsV2(const uint16_t* __restrict__ src,
                                    uint16_t* __restrict__ dst,
                                    int32_t batch,
                                    int32_t rows,
                                    int32_t cols)
{
    transposeNarrowCols<2>(src, dst, batch, rows, cols);
}

extern "C" __global__ void __launch_bounds__(BLOCK_THREADS)
    ConvNchwTranspose16NarrowColsV4(const uint16_t* __restrict__ src,
                                    uint16_t* __restrict__ dst,
                                    int32_t batch,
                                    int32_t rows,
                                    int32_t cols)
{
    transposeNarrowCols<4>(src, dst, batch, rows, cols);
}

extern "C" __global__ void __launch_bounds__(BLOCK_THREADS)
    ConvNchwTranspose16NarrowColsV8(const uint16_t* __restrict__ src,
                                    uint16_t* __restrict__ dst,
                                    int32_t batch,
                                    int32_t rows,
                                    int32_t cols)
{
    transposeNarrowCols<8>(src, dst, batch, rows, cols);
}

extern "C" __global__ void __launch_bounds__(BLOCK_THREADS)
    ConvNchwTranspose16NarrowRowsV1(const uint16_t* __restrict__ src,
                                    uint16_t* __restrict__ dst,
                                    int32_t batch,
                                    int32_t rows,
                                    int32_t cols)
{
    transposeNarrowRows<1>(src, dst, batch, rows, cols);
}

extern "C" __global__ void __launch_bounds__(BLOCK_THREADS)
    ConvNchwTranspose16NarrowRowsV2(const uint16_t* __restrict__ src,
                                    uint16_t* __restrict__ dst,
                                    int32_t batch,
                                    int32_t rows,
                                    int32_t cols)
{
    transposeNarrowRows<2>(src, dst, batch, rows, cols);
}

extern "C" __global__ void __launch_bounds__(BLOCK_THREADS)
    ConvNchwTranspose16NarrowRowsV4(const uint16_t* __restrict__ src,
                                    uint16_t* __restrict__ dst,
                                    int32_t batch,
                                    int32_t rows,
                                    int32_t cols)
{
    transposeNarrowRows<4>(src, dst, batch, rows, cols);
}

extern "C" __global__ void __launch_bounds__(BLOCK_THREADS)
    ConvNchwTranspose16NarrowRowsV8(const uint16_t* __restrict__ src,
                                    uint16_t* __restrict__ dst,
                                    int32_t batch,
                                    int32_t rows,
                                    int32_t cols)
{
    transposeNarrowRows<8>(src, dst, batch, rows, cols);
}
