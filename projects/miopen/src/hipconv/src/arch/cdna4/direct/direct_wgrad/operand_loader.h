#pragma once

// LDS-to-register operand loads for the direct_wgrad compute phase.
//
// Both operands take the channel axis as their non-reduction dimension, so both are read with
// ds_read_b64_tr_b16. bunnies::load_tile drives the lane and round mapping; this file supplies
// the coordinate-to-LDS-offset functor. The swizzle those offsets apply is derived in
// docs/algorithms/details/direct/direct-wgrad-cdna4-lds-swizzle.md.

#include "bunnies.hpp"
#include "bunnies_cdna4.hpp"
#include "config.h"
#include "lds_layout.h"
#include "types.h"

#include "hipconv/conv_params.hpp"

namespace hipconv::cdna4::direct_wgrad
{

template <hipconv::DataType DT>
constexpr bunnies::fpfmt operand_fmt =
    DT == hipconv::DataType::tf32   ? bunnies::fpfmt::e8m10_e8m7x2split
    : DT == hipconv::DataType::bf16 ? bunnies::fpfmt::e8m7
                                    : bunnies::fpfmt::e5m10;

// S contributes the A operand, C × Q; delta the B operand, Q × K.
template <hipconv::DataType DT>
using mat_s = arch::matrix<operand_fmt<DT>, MFMA_M, MFMA_K, bunnies::use::A>;
template <hipconv::DataType DT>
using mat_delta = arch::matrix<operand_fmt<DT>, MFMA_K, MFMA_N, bunnies::use::B>;
using mat_wgrad = arch::matrix<bunnies::fpfmt::e8m23, MFMA_M, MFMA_N, bunnies::use::Acc>;

// The type one LDS element holds: the operand's own, or the bf16 plane tf32 splits into.
//
// A tf32 operand reaches LDS as a (big, small) bf16 pair because ds_read_b64_tr_b16 is the only
// transposing read cdna4 has and it is 16-bit. See the row loader.
template <hipconv::DataType DT>
using LdsType = typename bunnies::plane_t<0, mat_s<DT>>::base_storage_t;

// One wave's operand and accumulator tiles.
template <Config cfg, hipconv::DataType DT>
using rt_s = bunnies::reg_tile<mat_s<DT>, cfg.wave_c16, 1>;
template <Config cfg, hipconv::DataType DT>
using rt_delta = bunnies::reg_tile<mat_delta<DT>, 1, cfg.wave_k16>;
template <Config cfg>
using rt_wgrad = bunnies::reg_tile<mat_wgrad, cfg.wave_c16, cfg.wave_k16>;

// Load this wave's C × Q(32) slice of the S row held in `row_lds`.
//
// q_shift is the filter-column offset of the read window: the compute phase reads the same row
// at shifts 0..kw-1, which is why the S tile carries a kw-1 column halo. c_base is the wave's
// channel origin within the workgroup's C block.
//
// Column and shift pass separately because under the batch unfold the column selects the packed
// image and the shift then moves within it, possibly into its halo; a pre-added shift would read
// as the next image's column. `SRowLayout::ladder_pays` picks between this form and
// `load_s_ladder`.
//
// A split operand reads both planes, which is the same read twice at a constant distance: the
// two planes share one layout and one swizzle, so the small plane's address is the big one's
// plus plane_stride, and that rides in the ds_read's own offset field.
//
// Tile is rt_s, or a tile of another MFMA shape whose column blocks tile a step's Q(32).
template <Config cfg, hipconv::DataType DT, typename Layout, typename Tile>
__device__ void load_s(Tile& tile, LdsType<DT>* row_lds, int q_shift, int c_base)
{
    using mat = typename Tile::matrix;
    // row is the lane's channel within the row block, 4-aligned so the group divide is exact;
    // col is the Q index within the column block.
    const auto offset = [=](int mb, int nb, int row, int col) {
        return Layout::elem_offset_shifted(
            nb * mat::cols + col, q_shift, (c_base + mb * mat::rows + row) / 4);
    };

    static_assert(Layout::planes == bunnies::num_planes<rt_s<cfg, DT>>,
                  "the row stages the planes the operand reads");
    bunnies::load_tile<arch::ds_read_b64_tr_b16>(tile, row_lds, offset, Layout::plane_stride);
}

// Load the kw shifted S tiles at once, as one ladder over the row.
//
// A shift whose rotation matches the unshifted read's is that read's address plus a constant, so
// the tiles share one address register and the constant rides in the instruction's offset field.
// The ladder section of docs/algorithms/details/direct/direct-wgrad-cdna4-lds-swizzle.md derives
// which displacements fold and why `RowLayout::ladder_pays` gates the form.
//
// This drives the load itself where `load_s` goes through `bunnies::load_tile`. The fold needs the
// round-0 coordinate hoisted out of the round loop and the displacement known as a constant, and a
// map-driven loader can supply neither without being handed the schedule -- which is the loader's
// business, not the layout's. There being one ladder in the tree, it costs less to write the two
// loops here than to carry a primitive that has to be told them.
//
// Going through `load_tile` per shift instead costs an address register per read: the swizzle is
// not linear in the column, so the compiler cannot recover that two reads sit a fixed distance
// apart, and a wide ladder on a deep ring spills.
//
// The shift is the outermost loop, and that is not cosmetic. Which reads share an address is a
// matter of common subexpressions and does not depend on the order, but the schedule does, and
// issuing a block's whole ladder before moving to the next block measured 1.27× slower on a config
// with nothing to gain from the fold in the first place.
//
// A split operand runs the whole ladder once per plane, each plane's base plane_stride past the
// previous one's. The fold is a property of the swizzle, which all planes share, so every pass
// folds exactly as the first does.
template <Config cfg, hipconv::DataType DT, typename Layout>
__device__ void load_s_ladder(rt_s<cfg, DT> (&tiles)[cfg.kw], LdsType<DT>* row_lds, int c_base)
{
    using Inst = arch::ds_read_b64_tr_b16;
    using Tile = rt_s<cfg, DT>;
    // One plane at a time: plane 0's matrix, which every plane of a split operand shares; on the
    // 16-bit path it is the whole operand. A split plane is read exactly as a bf16 operand would
    // be -- same lane map, same round count, same storage vector -- so the split format never
    // reaches the load side.
    using Plane = bunnies::plane_t<0, mat_s<DT>>;
    using ld_t  = typename Inst::type;
    static_assert(Layout::planes == bunnies::num_planes<Tile>,
                  "the row stages the planes the operand reads");

    constexpr int bpi        = bunnies::bits_per_item(Plane::fmt);
    constexpr int per_round  = Inst::bits_per_load / bpi;
    constexpr int num_rounds = Plane::num_items / per_round;

    // Hoisted, so every displacement that folds is this address plus an immediate. row is the
    // lane's channel within the 16-row block and col the Q index, as in load_s.
    const auto coord0 = Plane::map(Inst::map(bunnies::lane_id(), 0, bpi));

    const auto ladder = [&]<int P>(LdsType<DT>* base) {
        bunnies::static_unroll<cfg.kw>([&](auto shift) {
            constexpr int s = decltype(shift)::value;
#pragma unroll
            for(int mb = 0; mb < Tile::row_blocks; ++mb)
                bunnies::static_unroll<num_rounds>([&](auto rnd) {
                    constexpr int r     = decltype(rnd)::value;
                    constexpr int d     = r * Layout::cols_per_round + s;
                    constexpr int fixed = Layout::displacement(d);

                    const int c4 = (c_base + mb * MFMA_M + coord0[0]) / 4;
                    int offset;
                    if constexpr(fixed != Layout::no_displacement)
                        offset = Layout::elem_offset_shifted(coord0[1], 0, c4) + fixed;
                    else
                        offset = Layout::elem_offset_shifted(coord0[1], d, c4);
                    Inst::load(
                        base + offset,
                        reinterpret_cast<ld_t*>(&bunnies::plane<P>(tiles[s].block(mb, 0)).data) +
                            r);
                });
        });
    };

    bunnies::static_unroll<bunnies::num_planes<Tile>>([&](auto p) {
        constexpr int P = decltype(p)::value;
        ladder.template operator()<P>(row_lds + P * Layout::plane_stride);
    });
}

// Load this wave's Q(32) × K slice of the delta row held in `row_lds`.
//
// Delta is read at a single column offset, so there is no shift argument. k_base is the wave's
// channel origin within the workgroup's K block.
//
// Tile is rt_delta, or a tile of another MFMA shape whose row blocks tile a step's Q(32).
template <Config cfg, hipconv::DataType DT, typename Layout, typename Tile>
__device__ void load_delta(Tile& tile, LdsType<DT>* row_lds, int k_base)
{
    using mat = typename Tile::matrix;
    // Mirror of load_s: row is the Q index and col the 4-aligned channel.
    const auto offset = [=](int mb, int nb, int row, int col) {
        return Layout::elem_offset(mb * mat::rows + row, (k_base + nb * mat::cols + col) / 4);
    };

    static_assert(Layout::planes == bunnies::num_planes<rt_delta<cfg, DT>>,
                  "the row stages the planes the operand reads");
    bunnies::load_tile<arch::ds_read_b64_tr_b16>(tile, row_lds, offset, Layout::plane_stride);
}

} // namespace hipconv::cdna4::direct_wgrad
