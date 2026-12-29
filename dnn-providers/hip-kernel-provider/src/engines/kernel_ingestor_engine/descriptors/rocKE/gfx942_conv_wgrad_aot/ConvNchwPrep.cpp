// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "ConvNchwPrepContract.hpp"
#include <hip/hip_runtime.h>

using namespace hkp_conv_nchw_transpose;
namespace prep = hkp_conv_nchw_prep;

namespace
{

template <int32_t WIDTH>
struct alignas(2 * WIDTH) Pack
{
    uint16_t v[WIDTH];
};

/// The 16-bit elements of the one LDS buffer every task shape stages through.
/// (The tall tile is not a task shape: its LDS would cut the occupancy of every task.)
constexpr int32_t LDS_ELEMENTS = NARROW_LDS_ELEMENTS;
static_assert(TILE * (TILE + 2) <= LDS_ELEMENTS, "ConvNchwPrep LDS");

/// ConvNchwTranspose16V<WIDTH>'s tile, block x of the tile grid, walking the batch from z0
/// by zstep.
template <int32_t WIDTH>
__device__ void tileTask(const uint16_t* __restrict__ src,
                         uint16_t* __restrict__ dst,
                         int32_t batch,
                         int32_t rows,
                         int32_t cols,
                         int32_t x,
                         int32_t z0,
                         int32_t zstep,
                         uint16_t* lds)
{
    auto tile = reinterpret_cast<uint16_t(*)[TILE + 2]>(lds);
    constexpr int32_t LANES = TILE / WIDTH;
    constexpr int32_t ROWS_PER_PASS = BLOCK_THREADS / LANES;
    const int32_t tilesCols = (cols + TILE - 1) / TILE;
    const int32_t row0 = x / tilesCols * TILE;
    const int32_t col0 = x % tilesCols * TILE;
    const int32_t lane = static_cast<int32_t>(threadIdx.x) % LANES * WIDTH;
    const int32_t first = static_cast<int32_t>(threadIdx.x) / LANES;
    const int64_t matrix = static_cast<int64_t>(rows) * cols;
    for(int64_t b = z0; b < batch; b += zstep)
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
        __syncthreads();
    }
}

/// The 16-byte tile (ConvNchwTranspose16U8*, ConvNchwPrepContract.hpp): TR rows by TILE
/// columns.
template <int32_t TR>
__device__ void tileUTask(const uint16_t* __restrict__ src,
                          uint16_t* __restrict__ dst,
                          int32_t batch,
                          int32_t rows,
                          int32_t cols,
                          int32_t x,
                          int32_t z0,
                          int32_t zstep,
                          uint16_t* lds)
{
    auto tile = reinterpret_cast<uint16_t(*)[TILE + 2]>(lds);
    constexpr int32_t SLOTS = prep::SLOTS_PER_LINE;
    constexpr int32_t OUT_SLOTS = TR / 8 + 1;
    const int32_t tilesCols = (cols + TILE - 1) / TILE;
    const int32_t row0 = x / tilesCols * TR;
    const int32_t col0 = x % tilesCols * TILE;
    const int32_t nr = min(TR, rows - row0);
    const int32_t nc = min(TILE, cols - col0);
    const int64_t matrix = static_cast<int64_t>(rows) * cols;
    const bool aligned
        = ((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst)) & 15) == 0;
    for(int64_t b = z0; b < batch; b += zstep)
    {
        for(int32_t s = static_cast<int32_t>(threadIdx.x); s < TR * SLOTS; s += BLOCK_THREADS)
        {
            const int32_t r = s / SLOTS;
            const int32_t k = s - r * SLOTS;
            if(r >= nr)
            {
                continue;
            }
            // Element indices from src: the line [g, g + nc), the slot [a, a + 8).
            const int64_t g = b * matrix + static_cast<int64_t>(row0 + r) * cols + col0;
            const int64_t a = (g & ~int64_t{7}) + 8 * k;
            if(a >= g + nc)
            {
                continue;
            }
            const int32_t lo = static_cast<int32_t>(a - g);
            if(aligned)
            {
                const auto pack = *reinterpret_cast<const Pack<8>*>(src + a);
                for(int32_t i = 0; i < 8; ++i)
                {
                    const int32_t e = lo + i;
                    if(e >= 0 && e < nc)
                    {
                        tile[r][e] = pack.v[i];
                    }
                }
            }
            else
            {
                for(int32_t i = 0; i < 8; ++i)
                {
                    const int32_t e = lo + i;
                    if(e >= 0 && e < nc)
                    {
                        tile[r][e] = src[a + i];
                    }
                }
            }
        }
        __syncthreads();
        for(int32_t s = static_cast<int32_t>(threadIdx.x); s < TILE * OUT_SLOTS; s += BLOCK_THREADS)
        {
            const int32_t c = s / OUT_SLOTS;
            const int32_t k = s - c * OUT_SLOTS;
            if(c >= nc)
            {
                continue;
            }
            // Element indices from dst: the output line [h, h + nr), the slot [a, a + 8).
            const int64_t h = b * matrix + static_cast<int64_t>(col0 + c) * rows + row0;
            const int64_t a = (h & ~int64_t{7}) + 8 * k;
            if(a >= h + nr)
            {
                continue;
            }
            const int32_t lo = static_cast<int32_t>(a - h);
            if(aligned && lo >= 0 && lo + 8 <= nr)
            {
                Pack<8> pack;
                for(int32_t i = 0; i < 8; ++i)
                {
                    pack.v[i] = tile[lo + i][c];
                }
                *reinterpret_cast<Pack<8>*>(dst + a) = pack;
            }
            else
            {
                for(int32_t i = 0; i < 8; ++i)
                {
                    const int32_t e = lo + i;
                    if(e >= 0 && e < nr)
                    {
                        dst[a + i] = tile[e][c];
                    }
                }
            }
        }
        __syncthreads();
    }
}

/// The tile path of FLIP_SWAP / PAD_TRANSPOSE pays off from this many elements of a filter, from
/// this many padded channels and from this many pixels per channel of an input (a 64 x 64 tile
/// with few channels or few pixels is mostly idle); the smaller tasks keep the element-wise loop.
constexpr int64_t TILE_MIN_ELEMENTS = 65536;
constexpr int32_t TILE_MIN_PADDED = 32;
constexpr int32_t TILE_MIN_COLS = 24;

/// What tileMapTask moves: PAD (a 16-bit input zero-padded along its channels, then transposed:
/// src [batch][srcRows][cols] into dst [batch][cols][rows], the rows from srcRows up zero),
/// FLIP_KCYX / FLIP_KYXC (a filter, K = rows, its C * taps = cols columns; the output line of
/// column m is the flipped, channel-swapped one of Kind::FLIP_SWAP).
enum class MapMode : int32_t
{
    PAD = 0,
    FLIP_KCYX = 1,
    FLIP_KYXC = 2,
};

/// The output line of source column @p col of a flip: dst[(c * taps + t) * K + k].
template <MapMode MODE>
__device__ int32_t mappedLine(int32_t col, int32_t cols, int32_t taps)
{
    if constexpr(MODE == MapMode::PAD)
    {
        return col;
    }
    else if constexpr(MODE == MapMode::FLIP_KCYX)
    {
        // col = c * taps + (taps - 1 - t)
        const int32_t c = col / taps;
        return c * taps + (taps - 1 - (col - c * taps));
    }
    else
    {
        // col = (taps - 1 - t) * channels + c, channels = cols / taps
        const int32_t channels = cols / taps;
        const int32_t tt = col / channels;
        return (col - tt * channels) * taps + (taps - 1 - tt);
    }
}

/// The 16-byte tile of tileUTask for the tasks of one range of @p blocks workgroups (this one
/// is @p local): the tiles of the whole (batch, rows, cols) problem, grid-strided. The input
/// matrix has srcRows (<= rows) rows of cols elements, the rest of the output's lines is zero.
/// A 16-byte access stays inside its tensor (srcTotal elements of src); a slot that sticks out
/// of it, or any slot on pointers that are not 16-byte aligned, is moved element by element.
/// Forced inline: a call would make the compiler append the hidden kernel arguments (see ConvNchwPrep).
template <MapMode MODE>
__device__ __attribute__((always_inline)) void tileMapTask(const uint16_t* __restrict__ src,
                            uint16_t* __restrict__ dst,
                            int32_t batch,
                            int32_t srcRows,
                            int32_t rows,
                            int32_t cols,
                            int32_t taps,
                            int32_t local,
                            int32_t blocks,
                            uint16_t* lds)
{
    constexpr int32_t TR = TILE;
    auto tile = reinterpret_cast<uint16_t(*)[TILE + 2]>(lds);
    constexpr int32_t SLOTS = prep::SLOTS_PER_LINE;
    constexpr int32_t OUT_SLOTS = TR / 8 + 1;
    const int32_t tilesRows = (rows + TR - 1) / TR;
    const int32_t tilesCols = (cols + TILE - 1) / TILE;
    const int64_t perImage = static_cast<int64_t>(tilesRows) * tilesCols;
    const int64_t srcMatrix = static_cast<int64_t>(srcRows) * cols;
    const int64_t dstMatrix = static_cast<int64_t>(rows) * cols;
    const int64_t srcTotal = srcMatrix * batch;
    const bool aligned
        = ((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst)) & 15) == 0;
    for(int64_t t = local; t < perImage * batch; t += blocks)
    {
        const int64_t b = t / perImage;
        const int32_t rest = static_cast<int32_t>(t - b * perImage);
        const int32_t row0 = rest / tilesCols * TR;
        const int32_t col0 = rest % tilesCols * TILE;
        const int32_t nr = min(TR, rows - row0);
        const int32_t nc = min(TILE, cols - col0);
        for(int32_t s = static_cast<int32_t>(threadIdx.x); s < TR * SLOTS; s += BLOCK_THREADS)
        {
            const int32_t r = s / SLOTS;
            const int32_t k = s - r * SLOTS;
            if(r >= nr)
            {
                continue;
            }
            // Element indices from src: the line [g, g + nc), the slot [a, a + 8).
            const bool real = row0 + r < srcRows;
            const int64_t g = b * srcMatrix + static_cast<int64_t>(row0 + r) * cols + col0;
            const int64_t a = (g & ~int64_t{7}) + 8 * k;
            if(a >= g + nc)
            {
                continue;
            }
            const int32_t lo = static_cast<int32_t>(a - g);
            if(!real)
            {
                for(int32_t i = 0; i < 8; ++i)
                {
                    const int32_t e = lo + i;
                    if(e >= 0 && e < nc)
                    {
                        tile[r][e] = 0;
                    }
                }
            }
            else if(aligned && a + 8 <= srcTotal)
            {
                const auto pack = *reinterpret_cast<const Pack<8>*>(src + a);
                for(int32_t i = 0; i < 8; ++i)
                {
                    const int32_t e = lo + i;
                    if(e >= 0 && e < nc)
                    {
                        tile[r][e] = pack.v[i];
                    }
                }
            }
            else
            {
                for(int32_t i = 0; i < 8; ++i)
                {
                    const int32_t e = lo + i;
                    if(e >= 0 && e < nc)
                    {
                        tile[r][e] = src[a + i];
                    }
                }
            }
        }
        __syncthreads();
        for(int32_t s = static_cast<int32_t>(threadIdx.x); s < TILE * OUT_SLOTS; s += BLOCK_THREADS)
        {
            const int32_t c = s / OUT_SLOTS;
            const int32_t k = s - c * OUT_SLOTS;
            if(c >= nc)
            {
                continue;
            }
            // Element indices from dst: the output line [h, h + nr), the slot [a, a + 8).
            const int32_t line = mappedLine<MODE>(col0 + c, cols, taps);
            const int64_t h = b * dstMatrix + static_cast<int64_t>(line) * rows + row0;
            const int64_t a = (h & ~int64_t{7}) + 8 * k;
            if(a >= h + nr)
            {
                continue;
            }
            const int32_t lo = static_cast<int32_t>(a - h);
            if(aligned && lo >= 0 && lo + 8 <= nr)
            {
                Pack<8> pack;
                for(int32_t i = 0; i < 8; ++i)
                {
                    pack.v[i] = tile[lo + i][c];
                }
                *reinterpret_cast<Pack<8>*>(dst + a) = pack;
            }
            else
            {
                for(int32_t i = 0; i < 8; ++i)
                {
                    const int32_t e = lo + i;
                    if(e >= 0 && e < nr)
                    {
                        dst[a + i] = tile[e][c];
                    }
                }
            }
        }
        __syncthreads();
    }
}

/// ConvNchwTranspose16NarrowColsV<WIDTH>, block x of its grid.
template <int32_t WIDTH>
__device__ void narrowColsTask(const uint16_t* __restrict__ src,
                               uint16_t* __restrict__ dst,
                               int32_t batch,
                               int32_t rows,
                               int32_t cols,
                               int32_t x,
                               int32_t z0,
                               int32_t zstep,
                               uint16_t* lines)
{
    const int32_t span = narrowSpan(cols);
    const int32_t row0 = x * span;
    const int32_t count = min(span, rows - row0);
    const int32_t elements = count * cols;
    const int64_t matrix = static_cast<int64_t>(rows) * cols;
    for(int64_t b = z0; b < batch; b += zstep)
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
            const int32_t col = i / count;
            const int32_t row = i - col * count;
            Pack<WIDTH> pack;
            for(int32_t k = 0; k < WIDTH; ++k)
            {
                pack.v[k] = lines[(row + k) * cols + col];
            }
            *reinterpret_cast<Pack<WIDTH>*>(out + static_cast<int64_t>(col) * rows + row) = pack;
        }
        __syncthreads();
    }
}

/// ConvNchwTranspose16NarrowRowsV<WIDTH>, block x of its grid.
template <int32_t WIDTH>
__device__ void narrowRowsTask(const uint16_t* __restrict__ src,
                               uint16_t* __restrict__ dst,
                               int32_t batch,
                               int32_t rows,
                               int32_t cols,
                               int32_t x,
                               int32_t z0,
                               int32_t zstep,
                               uint16_t* lines)
{
    const int32_t span = narrowSpan(rows);
    const int32_t col0 = x * span;
    const int32_t count = min(span, cols - col0);
    const int32_t elements = count * rows;
    const int64_t matrix = static_cast<int64_t>(rows) * cols;
    for(int64_t b = z0; b < batch; b += zstep)
    {
        const uint16_t* in = src + b * matrix + col0;
        uint16_t* out = dst + b * matrix + static_cast<int64_t>(col0) * rows;
        for(int32_t i = static_cast<int32_t>(threadIdx.x) * WIDTH; i < elements;
            i += BLOCK_THREADS * WIDTH)
        {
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
        __syncthreads();
    }
}

/// One transpose task's workgroup: the variant's shape and width (prep::taskVariant).
__device__ void transposeTask(const prep::Task& task, int32_t local, uint16_t* lds)
{
    const auto* src = static_cast<const uint16_t*>(task.src);
    auto* dst = static_cast<uint16_t*>(task.dst);
    const int32_t x = local % task.blocksX;
    const int32_t z = local / task.blocksX;
    const int32_t b = task.batch;
    const int32_t r = task.rows;
    const int32_t c = task.cols;
    const int32_t zs = task.zcount;
    switch(task.variant)
    {
    case prep::taskVariant(Shape::TILE, 1):
        tileTask<1>(src, dst, b, r, c, x, z, zs, lds);
        break;
    case prep::taskVariant(Shape::TILE, 2):
        tileTask<2>(src, dst, b, r, c, x, z, zs, lds);
        break;
    case prep::taskVariant(Shape::TILE, 4):
        tileTask<4>(src, dst, b, r, c, x, z, zs, lds);
        break;
    case prep::taskVariant(Shape::TILE, 8):
        tileTask<8>(src, dst, b, r, c, x, z, zs, lds);
        break;
    case prep::taskVariant(Shape::NARROW_COLS, 1):
        narrowColsTask<1>(src, dst, b, r, c, x, z, zs, lds);
        break;
    case prep::taskVariant(Shape::NARROW_COLS, 2):
        narrowColsTask<2>(src, dst, b, r, c, x, z, zs, lds);
        break;
    case prep::taskVariant(Shape::NARROW_COLS, 4):
        narrowColsTask<4>(src, dst, b, r, c, x, z, zs, lds);
        break;
    case prep::taskVariant(Shape::NARROW_COLS, 8):
        narrowColsTask<8>(src, dst, b, r, c, x, z, zs, lds);
        break;
    case prep::taskVariant(Shape::NARROW_ROWS, 1):
        narrowRowsTask<1>(src, dst, b, r, c, x, z, zs, lds);
        break;
    case prep::taskVariant(Shape::NARROW_ROWS, 2):
        narrowRowsTask<2>(src, dst, b, r, c, x, z, zs, lds);
        break;
    case prep::taskVariant(Shape::NARROW_ROWS, 4):
        narrowRowsTask<4>(src, dst, b, r, c, x, z, zs, lds);
        break;
    case prep::taskVariant(Shape::NARROW_ROWS, 8):
        narrowRowsTask<8>(src, dst, b, r, c, x, z, zs, lds);
        break;
    case prep::taskVariant(prep::SHAPE_TILE_U, 8):
        tileUTask<TILE>(src, dst, b, r, c, x, z, zs, lds);
        break;
    default:
        break;
    }
}

} // namespace

extern "C" __global__ void __launch_bounds__(BLOCK_THREADS)
    ConvNchwTranspose16U8(const uint16_t* __restrict__ src,
                          uint16_t* __restrict__ dst,
                          int32_t batch,
                          int32_t rows,
                          int32_t cols)
{
    __shared__ uint16_t lds[TILE * (TILE + 2)];
    // gridDim.z is min(batch, MAX_GRID_Z), as for every shape of the family.
    tileUTask<TILE>(src,
                    dst,
                    batch,
                    rows,
                    cols,
                    static_cast<int32_t>(blockIdx.x),
                    static_cast<int32_t>(blockIdx.z),
                    min(batch, MAX_GRID_Z),
                    lds);
}

extern "C" __global__ void __launch_bounds__(BLOCK_THREADS)
    ConvNchwTranspose16U8Tall(const uint16_t* __restrict__ src,
                              uint16_t* __restrict__ dst,
                              int32_t batch,
                              int32_t rows,
                              int32_t cols)
{
    __shared__ uint16_t lds[prep::TALL_ROWS * (TILE + 2)];
    tileUTask<prep::TALL_ROWS>(src,
                               dst,
                               batch,
                               rows,
                               cols,
                               static_cast<int32_t>(blockIdx.x),
                               static_cast<int32_t>(blockIdx.z),
                               min(batch, MAX_GRID_Z),
                               lds);
}

// The block size is the contract's constant and the task ranges come from the argument
// block, so the kernel reads no implicit argument. That is what keeps the launch valid:
// Args is 4032 bytes passed by value, and the hidden arguments blockDim, gridDim, printf
// or an assert would make the compiler append would push the kernarg segment past 4 KiB.
// No code in this file may read them (test_conv_nchw_prep_copies.py checks).
extern "C" __global__ void __launch_bounds__(prep::BLOCK_THREADS) ConvNchwPrep(prep::Args args)
{
    __shared__ uint16_t lds[LDS_ELEMENTS];
    const int32_t block = static_cast<int32_t>(blockIdx.x);
    // The workgroup's task, read with constant indices only (no copy of the argument
    // block to private memory).
    int32_t begin = 0;
    int32_t previous = 0;
    bool found = false;
    prep::Task task{};
#pragma unroll
    for(int32_t t = 0; t < prep::MAX_TASKS; ++t)
    {
        if(!found && block < args.tasks[t].blockEnd)
        {
            task = args.tasks[t];
            begin = previous;
            found = true;
        }
        previous = args.tasks[t].blockEnd;
    }
    if(!found)
    {
        return;
    }
    const int32_t local = block - begin;
    const int32_t blocks = task.blockEnd - begin;
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    switch(static_cast<prep::Kind>(task.kind))
    {
    case prep::Kind::TRANSPOSE:
        transposeTask(task, local, lds);
        break;
    case prep::Kind::ZERO:
    {
        static_assert(sizeof(uint4) == prep::ZERO_UNIT_BYTES, "ConvNchwPrep zero unit");
        auto* dst = static_cast<uint4*>(task.dst);
        const int64_t units = task.rows;
        if((reinterpret_cast<uintptr_t>(task.dst) & (prep::ZERO_UNIT_BYTES - 1)) != 0)
        {
            auto* bytes = static_cast<uint8_t*>(task.dst);
            for(int64_t i = static_cast<int64_t>(local) * prep::BLOCK_THREADS + tid;
                i < units * prep::ZERO_UNIT_BYTES + task.cols;
                i += static_cast<int64_t>(blocks) * prep::BLOCK_THREADS)
            {
                bytes[i] = 0;
            }
            break;
        }
        for(int64_t i = static_cast<int64_t>(local) * prep::BLOCK_THREADS + tid; i < units;
            i += static_cast<int64_t>(blocks) * prep::BLOCK_THREADS)
        {
            dst[i] = make_uint4(0, 0, 0, 0);
        }
        if(local == 0 && tid < task.cols)
        {
            static_cast<uint8_t*>(task.dst)[units * prep::ZERO_UNIT_BYTES + tid] = 0;
        }
        break;
    }
    case prep::Kind::FLIP_SWAP:
    {
        const auto* src = static_cast<const uint16_t*>(task.src);
        auto* dst = static_cast<uint16_t*>(task.dst);
        const int64_t k = task.batch;
        const int64_t c = task.rows;
        const int64_t taps = task.cols;
        const int64_t total = k * c * taps;
        if(total >= TILE_MIN_ELEMENTS)
        {
            // K = batch, C = rows, taps = cols; the K rows from blocksX up (blocksX > 0) are zero.
            const int32_t srcRows = task.blocksX > 0 ? task.blocksX : task.batch;
            if(task.variant == 0)
            {
                tileMapTask<MapMode::FLIP_KCYX>(src,
                                                dst,
                                                1,
                                                srcRows,
                                                task.batch,
                                                task.rows * task.cols,
                                                task.cols,
                                                local,
                                                blocks,
                                                lds);
            }
            else
            {
                tileMapTask<MapMode::FLIP_KYXC>(src,
                                                dst,
                                                1,
                                                srcRows,
                                                task.batch,
                                                task.rows * task.cols,
                                                task.cols,
                                                local,
                                                blocks,
                                                lds);
            }
            break;
        }
        for(int64_t i = static_cast<int64_t>(local) * prep::BLOCK_THREADS + tid; i < total;
            i += static_cast<int64_t>(blocks) * prep::BLOCK_THREADS)
        {
            const int64_t ki = i % k;
            const int64_t rest = i / k;
            const int64_t ci = rest / taps;
            const int64_t tap = rest % taps;
            if(task.blocksX > 0 && ki >= task.blocksX)
            {
                dst[i] = 0;
                continue;
            }
            dst[i] = task.variant == 0 ? src[(ki * c + ci) * taps + (taps - 1 - tap)]
                                       : src[(ki * taps + (taps - 1 - tap)) * c + ci];
        }
        break;
    }
    case prep::Kind::PAD_TRANSPOSE:
    {
        const auto* src = static_cast<const uint16_t*>(task.src);
        auto* dst = static_cast<uint16_t*>(task.dst);
        const int32_t real = task.rows;
        const int32_t cols = task.cols;
        const int32_t padded = task.variant;
        if(padded >= TILE_MIN_PADDED && cols >= TILE_MIN_COLS)
        {
            // src [batch][rows][cols] into dst [batch][cols][variant], the channels from rows up zero.
            tileMapTask<MapMode::PAD>(src, dst, task.batch, real, padded, cols, 1, local, blocks, lds);
            break;
        }
        const int32_t total = task.batch * cols * padded;
        for(int32_t i = local * prep::BLOCK_THREADS + tid; i < total;
            i += blocks * prep::BLOCK_THREADS)
        {
            const int32_t channel = i % padded;
            const int32_t rest = i / padded;
            const int32_t pixel = rest % cols;
            const int32_t image = rest / cols;
            dst[i] = channel < real ? src[(image * real + channel) * cols + pixel]
                                    : static_cast<uint16_t>(0);
        }
        break;
    }
    case prep::Kind::TABLE:
    {
        auto* dst = static_cast<int32_t*>(task.dst);
        for(int32_t i = local * prep::BLOCK_THREADS + tid; i < task.rows;
            i += blocks * prep::BLOCK_THREADS)
        {
            dst[i] = args.words[i];
        }
        break;
    }
    default:
        break;
    }
}
