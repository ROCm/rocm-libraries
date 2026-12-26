#pragma once

#include "config.hpp"
#include "mathutil.h"

#include <algorithm>
#include <cstdint>

namespace hipconv::cdna5::direct_wgrad
{

// Position of this thread block in the problem: the filter tile it accumulates (group tile_g,
// filter rows from tile_r, filters from tile_k, channels from tile_c) and the batch slice it
// reduces over (tile_size_n images from tile_n, and the row_split-th of row_splits segments of
// each image's output rows, the col_split-th of col_splits segments of its Q windows). It plays
// the role of the direct kernel's TileOrigin.
struct TileOrigin
{
    int tile_n, tile_size_n, tile_g, tile_r, tile_k, tile_c;
    int row_split, row_splits;
    int col_split, col_splits;
    // The slice's index among the launch's grid z, which names its partial dW in the workspace
    // (DwWrite::partials): (batch split × col_splits + col_split) × row_splits + row_split.
    unsigned batch_split;
};

// The part of `rows` output rows that segment `split` of `splits` reduces: whole chunks of `chunk`
// rows, divided as evenly as the chunks allow, so that segment lengths differ by at most one chunk.
// A segment past the last row is empty. The last chunk of the last segment can be short.
struct RowSegment
{
    int begin, count;
};
constexpr RowSegment row_segment(int rows, int chunk, int splits, int split)
{
    const int64_t chunks = divup(rows, chunk);
    const int64_t c0     = chunks * split / splits;
    const int64_t c1     = chunks * (split + 1) / splits;
    const int begin      = static_cast<int>(std::min<int64_t>(rows, c0 * chunk));
    const int end        = static_cast<int>(std::min<int64_t>(rows, c1 * chunk));
    return {begin, end - begin};
}

// The tile of the thread block (bx, by, bz) of a launch of cfg with `splits` batch splits, the
// inverse of the grid of Config::blocks_c, Config::grid_y and the batch splits: grid x takes the C
// tiles, grid y the K tiles, then the filter-row blocks, then the groups, and grid z the batch
// splits, each of ceil(batch_size / splits) consecutive images. A launch can have more batch
// splits than slices with images (active_splits); a split past the last image gets
// tile_size_n = 0.
//
// With row_splits or col_splits > 1, grid z is the batch splits times the column splits times the
// row splits, with the row split varying fastest: `splits` is the grid's z extent, and its batch
// splits number splits / (row_splits × col_splits). Config::split_plan has the launch's splits.
constexpr TileOrigin decode_tile(const Config& cfg,
                                 int bx,
                                 int by,
                                 int bz,
                                 int splits,
                                 int batch_size,
                                 int k_per_group,
                                 int row_splits = 1,
                                 int col_splits = 1)
{
    const int slice_splits = row_splits * col_splits;
    const int batch_splits = splits / slice_splits;
    const int batch_split  = bz / slice_splits;
    const int blocks_k     = divup(k_per_group, cfg.tile_size_k);
    // Each row block writes a disjoint R slice; only the batch splits reduce.
    const int row_blocks       = cfg.kh / cfg.tile_size_r;
    const int base_tile_size_n = 1 + (batch_size - 1) / batch_splits;
    TileOrigin origin{};
    origin.tile_r      = by / blocks_k % row_blocks * cfg.tile_size_r;
    origin.tile_g      = by / (blocks_k * row_blocks);
    origin.tile_k      = by % blocks_k * cfg.tile_size_k;
    origin.tile_c      = bx * cfg.tile_size_c;
    origin.tile_n      = batch_split * base_tile_size_n;
    origin.tile_size_n = std::max(0, std::min(base_tile_size_n, batch_size - origin.tile_n));
    origin.row_split   = bz % row_splits;
    origin.row_splits  = row_splits;
    origin.col_split   = bz / row_splits % col_splits;
    origin.col_splits  = col_splits;
    origin.batch_split = static_cast<unsigned>(bz);
    return origin;
}

} // namespace hipconv::cdna5::direct_wgrad
