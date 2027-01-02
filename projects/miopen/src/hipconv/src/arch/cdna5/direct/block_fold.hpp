#pragma once

#include "mathutil.h"

#include <algorithm>

namespace hipconv::cdna5::direct
{

// The output tile a thread block works on, as decoded by fold_block_index().
struct FoldedBlock
{
    int block_k;   // filter tile, in [0, blocks_k)
    int block_nhw; // linear (n, h, w) output tile, in [0, blocks_nhw)
    int tile_g;    // group
    int fold_k;    // number of neighbouring blocks that share block_nhw (see below)
};

// Map the linear workgroup index idx to the output tile (block_k, block_nhw, tile_g) it computes.
//
// Every group owns blocks_nhwk = blocks_nhw * blocks_k consecutive indices, so
//
//     tile_g = idx / blocks_nhwk,    i = idx % blocks_nhwk.
//
// Within a group, the local index i is not decoded row-major. Instead the k axis is cut into
// threshold_k = floor(blocks_k / fold_k) * fold_k leading tiles, which form full folds of fold_k
// filter tiles, and remainder_k = blocks_k - threshold_k trailing tiles. Writing
// threshold = threshold_k * blocks_nhw, the local index is decoded as follows.
//
//   Folded region, i < threshold:
//
//     The filter tiles [0, threshold_k) are split into threshold_k / fold_k folds; fold f
//     consists of the filter tiles [f * fold_k, (f + 1) * fold_k). The local index is the
//     mixed-radix number with digits (f, block_nhw, j), most significant first:
//
//       i = f * (fold_k * blocks_nhw) + block_nhw * fold_k + j,
//
//       0 <= f         < threshold_k / fold_k   (the fold),
//       0 <= block_nhw < blocks_nhw,
//       0 <= j         < fold_k                 (position of the filter tile within the fold),
//
//     so that f = i / (fold_k * blocks_nhw), block_nhw = (i / fold_k) % blocks_nhw,
//     j = i % fold_k, and block_k = f * fold_k + j.
//
//     That is, fold_k consecutive indices share block_nhw and step through the fold_k filter
//     tiles of fold f; the next fold_k indices move on to the next block_nhw, and once all
//     blocks_nhw tiles are covered the decoding continues with fold f + 1.
//
//   Remainder region, i >= threshold:
//
//     The remaining filter tiles [threshold_k, blocks_k) form a single fold of size remainder_k,
//     and i - threshold is the mixed-radix number with digits (block_nhw, j):
//
//       i - threshold = block_nhw * remainder_k + j,
//
//       0 <= block_nhw < blocks_nhw,
//       0 <= j         < remainder_k,
//
//     so that block_k = threshold_k + j.
//
//     The same pattern with folds of remainder_k filter tiles.
//
// Example: blocks_nhw = 3, blocks_k = 6, fold_k = 4 gives threshold_k = 4, remainder_k = 2 and
// the local indices decode to (block_k, block_nhw) as
//
//     i       :  0 1 2 3 | 4 5 6 7 | 8 9 10 11 | 12 13 | 14 15 | 16 17
//     block_k :  0 1 2 3 | 0 1 2 3 | 0 1  2  3 |  4  5 |  4  5 |  4  5
//     block_nhw: 0 0 0 0 | 1 1 1 1 | 2 2  2  2 |  0  0 |  1  1 |  2  2
//
// The returned fold_k is the size of the fold idx falls into: fold_k in the folded region and
// remainder_k in the remainder region.
//
// Purpose: the kernel launches workgroups in clusters and multicasts tiles loaded from global
// memory to the other workgroups of the cluster. Within one fold, the fold_k neighbouring
// workgroups read the same input tile (same block_nhw), and workgroups fold_k apart read the same
// weight tile (same block_k), which is what set_block() relies on when it builds the multicast
// masks from the cluster workgroup id.
//
// The decoding is a bijection from [0, groups * blocks_nhwk) onto
// [0, blocks_k) x [0, blocks_nhw) x [0, groups), so every output tile is computed exactly once.
// Indices at or beyond groups * blocks_nhwk (a clustered grid is padded to a multiple of the
// cluster size) decode to tile_g >= groups, which the kernel treats as out of bounds.
//
// Requires fold_k >= 1, blocks_nhw >= 1, blocks_k >= 1 and idx >= 0.
constexpr FoldedBlock fold_block_index(int idx, int blocks_nhw, int blocks_k, int fold_k)
{
    const int blocks_nhwk = blocks_nhw * blocks_k;
    const int threshold_k = blocks_k / fold_k * fold_k;
    const int remainder_k = blocks_k - threshold_k;
    const int threshold   = threshold_k * blocks_nhw;

    const int tile_g = idx / blocks_nhwk;
    idx -= tile_g * blocks_nhwk;
    if(idx < threshold)
    {
        return {idx % fold_k + idx / (fold_k * blocks_nhw) * fold_k,
                idx / fold_k % blocks_nhw,
                tile_g,
                fold_k};
    }
    // idx >= threshold implies remainder_k > 0, as threshold == blocks_nhwk otherwise.
    idx -= threshold;
    return {threshold_k + idx % remainder_k, idx / remainder_k, tile_g, remainder_k};
}

// TDM multicast masks of one workgroup: bit i is set if the workgroup with cluster id i receives
// the tile. A mask of 0 disables multicast.
struct MulticastMasks
{
    int in;  // workgroups that load the same input tile (same tile_g and block_nhw)
    int wei; // workgroups that load the same weight tile (same tile_g and block_k)
};

// Whether the TDM multicast of a tensor pays off, given the number of bytes in one row of its
// innermost (channel) dimension, per group. On rows that are not a multiple of 128 B the multicast
// is slower than plain loads (c = 2016 bf16: 11.5 ms against 8.6 ms), likely from the multicast
// timeout; see docs/algorithms/details/direct/cdna5/direct-multicast.md.
constexpr int multicast_row_alignment = 128;

constexpr bool multicast_rows_aligned(long long row_bytes)
{
    return row_bytes % multicast_row_alignment == 0;
}

namespace detail
{
// Split the members of mask into chunks of at most max_members, in the order of their bit
// position, and return the chunk that contains self. All members of mask compute the same chunk,
// so the resulting masks agree across the workgroups they name. Returns 0 if self would be alone.
// mask has one bit per workgroup of the cluster, so only bits [0, cluster_size) may be set.
template <int cluster_size>
constexpr int chunk_containing(int mask, int self, int max_members)
{
    int rank = 0;
    for(int i = 0; i < self; ++i)
        rank += (mask >> i) & 1;
    const int chunk = rank / max_members;

    int out   = 0;
    int count = 0;
    for(int i = 0; i < cluster_size; ++i)
    {
        if(((mask >> i) & 1) == 0)
            continue;
        if(count / max_members == chunk)
            out |= 1 << i;
        ++count;
    }
    return out == (1 << self) ? 0 : out;
}

// chunk_containing for a mask known to have at most max_members_bound members, which skips the
// chunking when that bound is within max_members.
template <int cluster_size>
constexpr int chunk_containing(int mask, int self, int max_members, int max_members_bound)
{
    if(max_members_bound <= max_members)
        return mask == (1 << self) ? 0 : mask;
    return chunk_containing<cluster_size>(mask, self, max_members);
}

// General path of make_multicast_masks: decode the tile of every workgroup of the cluster.
// active has bit i set if the workgroup with cluster id i is active.
template <int cluster_size, int max_members>
constexpr MulticastMasks general_multicast_masks(int idx,
                                                 int blocks_nhw,
                                                 int blocks_k,
                                                 int fold_k,
                                                 const FoldedBlock& self,
                                                 int active)
{
    const int self_id = idx % cluster_size;
    const int base    = idx - self_id;

    int in_mask  = 0;
    int wei_mask = 0;
    for(int i = 0; i < cluster_size; ++i)
    {
        const FoldedBlock b = fold_block_index(base + i, blocks_nhw, blocks_k, fold_k);
        if(b.tile_g != self.tile_g || ((active >> i) & 1) == 0)
            continue;
        if(b.block_nhw == self.block_nhw)
            in_mask |= 1 << i;
        if(b.block_k == self.block_k)
            wei_mask |= 1 << i;
    }
    return {chunk_containing<cluster_size>(in_mask, self_id, max_members),
            chunk_containing<cluster_size>(wei_mask, self_id, max_members)};
}

// Fast path of make_multicast_masks for a cluster that lies within a single fold of one group,
// starting at the beginning of a run of F workgroups, where F = self.fold_k is the size of the fold
// (fold_k in the folded region, remainder_k in the remainder region). Then the cluster is an
// F x Y grid, Y = cluster_size / F, with cluster id = y * F + x:
//
//   block_k   = first filter tile of the fold + x   (the same for each column x)
//   block_nhw = block_nhw of row 0 + y             (distinct for each row y)
//
// so the input tile is shared by the row and the weight tile by the column. This gives the same
// masks as general_multicast_masks, without decoding the cluster: whether the cluster is aligned
// follows from self's own tile, as x must equal self's position j in its fold and the Y rows
// must fit into [0, blocks_nhw). The row shares block_nhw, so it is active as a whole, and only
// the Y rows of the column need their bit of active. If uniform_active is set, every in-bounds
// workgroup is active, which all workgroups of an aligned cluster are, so active is not read and
// the masks take no division at all.
//
// Returns false, leaving out untouched, if the cluster is not aligned like this.
// active is as for general_multicast_masks; it is only read if uniform_active is not set.
template <int cluster_size, int max_members>
constexpr bool aligned_multicast_masks(int idx,
                                       int blocks_nhw,
                                       int blocks_k,
                                       int fold_k,
                                       const FoldedBlock& self,
                                       int active,
                                       bool uniform_active,
                                       MulticastMasks& out)
{
    static_assert(is_power_of_two(cluster_size));

    // F divides cluster_size, a power of two, iff it is a power of two no larger than it.
    const int F = self.fold_k;
    if(!is_power_of_two(static_cast<unsigned>(F)) || F > cluster_size)
        return false;
    const int log2_F  = count_trailing_zeros(static_cast<unsigned>(F));
    const int self_id = idx & (cluster_size - 1);
    const int x       = self_id & (F - 1);
    const int y       = self_id >> log2_F;
    const int Y       = cluster_size >> log2_F;

    // Position of self within its fold. The remainder region is a single fold of
    // remainder_k = F < fold_k filter tiles, the last ones of the group; the folded region has
    // folds of F = fold_k tiles, starting at multiples of F.
    const int j = F == fold_k ? self.block_k & (F - 1) : self.block_k - (blocks_k - F);
    // The first workgroup of the cluster sits y rows and x columns before self, so it starts a run
    // iff x == j, and then the cluster covers the rows [row0, row0 + Y) of self's fold.
    const int row0 = self.block_nhw - y;
    if(x != j || row0 < 0 || row0 + Y > blocks_nhw)
        return false;

    // Members of the chunk of at most max_members that self falls into, when the members are
    // the consecutive ranks [0, n) and self has rank rank.
    const auto chunk = [](int rank, int n, int& first, int& count) {
        first = rank / max_members * max_members;
        count = std::min(max_members, n - first);
    };

    int first, count;
    chunk(x, F, first, count);
    const int in_mask = ((1 << count) - 1) << (y * F + first);

    int wei_mask;
    if(uniform_active)
    {
        chunk(y, Y, first, count);
        wei_mask = 0;
        for(int t = 0; t < max_members; ++t)
            if(t < count)
                wei_mask |= 1 << ((first + t) * F + x);
    }
    else
    {
        wei_mask = 0;
        // Row row of the column is the workgroup with cluster id row * F + x.
        for(int row = 0; row < Y; ++row)
            if(row == y || ((active >> (row * F + x)) & 1) != 0)
                wei_mask |= 1 << (row * F + x);
        wei_mask = chunk_containing<cluster_size>(wei_mask, self_id, max_members, Y);
    }

    const int self_bit = 1 << self_id;
    out                = {in_mask == self_bit ? 0 : in_mask, wei_mask == self_bit ? 0 : wei_mask};
    return true;
}
} // namespace detail

// Compute the TDM multicast masks of workgroup idx, for a 1-D launch with clusters of
// cluster_size consecutive workgroups and the block decoding of fold_block_index().
//
// Rather than assuming where folds sit within a cluster, this decodes the tile of every
// workgroup in the cluster and groups workgroups by what they actually load. It therefore works
// for any fold_k (including non powers of two), for clusters that straddle a group, a fold of k
// tiles or the remainder region, and for the padding at the end of the grid.
//
// is_active(const FoldedBlock&) must return whether that workgroup issues its TDM loads; inactive
// workgroups (out of bounds, or skipped because their window is all zeros) are never put into a
// mask, as they would not take part in the multicast. Each mask has at most max_members members.
// The masks of an inactive workgroup itself are unspecified: it issues no loads, so it never uses
// them, and it is cheaper not to test for it.
//
// Clusters that lie within a single fold of one group, aligned to the runs of the fold's
// workgroups, take a fast path that computes the masks from self's own tile and the cluster's
// grid layout (see detail::aligned_multicast_masks) instead of decoding the cluster_size tiles.
// This is every cluster when the fold size F (fold_k if blocks_k is a multiple of fold_k, or
// blocks_k if it is smaller) divides cluster_size and F * blocks_nhw is a multiple of
// cluster_size. Otherwise only the clusters at the edges of a group, a fold or the
// grid decode their cluster. The fast path needs a power-of-two cluster_size and assumes that
// is_active is the same for workgroups with the same tile_g and block_nhw and in-range block_k, as
// it is for the kernel.
//
// uniform_active promises that is_active holds for every in-bounds tile, as it does when no
// window of the launch is all zeros. It is the same for the whole launch, so the caller can work
// it out once on the host; the fast path then does not call is_active at all.
template <int cluster_size, int max_members, typename IsActive>
constexpr MulticastMasks make_multicast_masks(int idx,
                                              int blocks_nhw,
                                              int blocks_k,
                                              int fold_k,
                                              IsActive&& is_active,
                                              bool uniform_active = false)
{
    static_assert(0 < cluster_size && cluster_size <= 16);
    static_assert(max_members >= 1);

    const FoldedBlock self = fold_block_index(idx, blocks_nhw, blocks_k, fold_k);
    const int self_id      = idx % cluster_size;
    const int base         = idx - self_id;

    // With uniform_active, an aligned cluster does not read active (see aligned_multicast_masks).
    MulticastMasks out = {0, 0};
    if(uniform_active && detail::aligned_multicast_masks<cluster_size, max_members>(
                             idx, blocks_nhw, blocks_k, fold_k, self, 0, true, out))
        return out;

    // Bit i of active: whether the workgroup with cluster id i is active. is_active is inlined
    // into this one loop, as each copy of it decodes a tile.
    int active = 0;
#pragma nounroll
    for(int i = 0; i < cluster_size; ++i)
        if(is_active(fold_block_index(base + i, blocks_nhw, blocks_k, fold_k)))
            active |= 1 << i;

    if(!uniform_active && detail::aligned_multicast_masks<cluster_size, max_members>(
                              idx, blocks_nhw, blocks_k, fold_k, self, active, false, out))
        return out;
    return detail::general_multicast_masks<cluster_size, max_members>(
        idx, blocks_nhw, blocks_k, fold_k, self, active);
}

} // namespace hipconv::cdna5::direct
