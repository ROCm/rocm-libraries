// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include <cstddef>
#include <stdexcept>
#include <string>

namespace hipdnn_gpu_ref::detail
{

// The most threads one launch may use: `limit` rounded down to whole blocks. Throws when
// that is zero.
inline std::size_t maxThreadsPerLaunch(std::size_t limit, std::size_t blockSize)
{
    const std::size_t threads = blockSize == 0 ? 0 : (limit / blockSize) * blockSize;
    if(threads == 0)
    {
        throw std::invalid_argument("a launch limit of " + std::to_string(limit)
                                    + " threads holds no block of " + std::to_string(blockSize));
    }
    return threads;
}

// Calls `callable(first, pieceCount)` for contiguous pieces of [0, count) in order. A piece
// holds at most `maxThreads` elements and is never empty. When `maxThreads` is a multiple of
// the block size, every piece but the last is a whole number of blocks.
template <class Callable>
void forEachLaunchPiece(std::size_t count, std::size_t maxThreads, Callable&& callable)
{
    if(maxThreads == 0)
    {
        throw std::invalid_argument("a launch piece must hold at least one element");
    }
    for(std::size_t first = 0; first < count;)
    {
        const std::size_t piece = count - first < maxThreads ? count - first : maxThreads;
        callable(first, piece);
        first += piece;
    }
}

} // namespace hipdnn_gpu_ref::detail
