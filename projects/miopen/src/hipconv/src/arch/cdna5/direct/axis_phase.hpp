#pragma once

#include "mathutil.h"

#include <algorithm>
#include <limits>

namespace hipconv::cdna5::direct
{

// Dilation: a dilated stride-1 axis splits into d phases, each an undilated stride-1 convolution
// of a strided view of the input with a strided view of the output, with its own padding. See
// docs/algorithms/details/direct/cdna5/direct-dilation.md, and docs/convolution-identities.md for
// the derivation.

// The subgrid operator S_{m,beta} of convolution-identities.md ("Subgrids") on one axis: the
// positions step * j + offset, j >= 0, of an axis of extent E, which are the elements j of the
// subgrid. Its size is ceil((E - offset) / step), 0 if offset >= E. The tile, tap and phase helpers
// below and the kernel's views take their subgrids from it.
struct Subgrid
{
    int step;   // m >= 1
    int offset; // beta, in [0, m)
    int size;   // ceil((E - beta) / m)

    // The position in the axis of element j of the subgrid.
    constexpr int position(int j) const { return step * j + offset; }
};

// The subgrid of step and offset of an axis of extent extent. no_overflow_uniform returns 0 for
// extent <= offset and does not overflow for a step near INT_MAX.
constexpr Subgrid subgrid(int step, int offset, int extent)
{
    return {step, offset, divup<DivupPolicy::no_overflow_uniform>(extent - offset, step)};
}

// The subgrid inner of the subgrid outer: element j of the result is element inner.position(j) of
// outer, at the position outer.position(inner.position(j)) of the axis, so it has the step
// outer.step * inner.step and the offset outer.position(inner.offset). inner lies within outer,
// which is why the result has inner's size and outer.size is not read.
constexpr Subgrid compose(const Subgrid& outer, const Subgrid& inner)
{
    return {outer.step * inner.step, outer.position(inner.offset), inner.size};
}

// A piece of one spatial axis ("Pieces" in convolution-identities.md): a phase with a tap class,
// an undilated stride-1 convolution of an input subgrid with a subgrid of the filter taps into an
// output subgrid. A phase of a dilated fprop (9) has all taps, a tap class of a strided fprop (11)
// all outputs, and a subgrid of dx of a strided dgrad (8) the output subgrid and the taps of its
// tap class; the dgrad runs as the convolution of dy with the flipped taps.
struct AxisPiece
{
    Subgrid out;  // the outputs, p = out.step p' + out.offset
    Subgrid in;   // the inputs it reads, h = in.step h' + in.offset
    Subgrid taps; // the filter taps, r = taps.step r' + taps.offset
    int pad;      // the padding of the piece
};

// A spatial axis of a convolution at stride 1: P = out_size outputs, H = in_size inputs, k = taps
// filter taps and the padding pad. Dilation splits it into phases (dilated_fprop_piece), and the
// stride into tap classes (strided_fprop_piece).
struct Axis
{
    int in_size;
    int out_size;
    int pad;
    int taps;
};

// The input of the piece whose outputs or taps are the residue class x of the step m: a phase phi
// of the dilation d (m = d, x = phi) or a tap class theta of the stride s (m = s, x = theta). The
// piece reads the inputs h = m h' + beta, beta = (x - pad) mod m, of H_beta = ceil((H - beta) / m),
// with the padding pad' = ceil((pad - x) / m) (see "Pieces" in convolution-identities.md).
// H_beta has the form ceil(y / m). For y > 0 that is (y - 1) / m + 1, which, unlike divup(y, m),
// does not overflow for m near INT_MAX; for y <= 0 it is 0. pad' also equals
// (pad - x + beta) / m, whose numerator can overflow.
struct PieceInput
{
    Subgrid in;
    int pad;
};
constexpr PieceInput piece_input(int m, int x, int in_size, int pad)
{
    const int beta = mod(x - pad, m);
    return {subgrid(m, beta, in_size), ceil_div(pad - x, m)};
}

// The piece of phase phi of a dilated fprop (9), the axis ax at dilation d, with all taps: the
// outputs p = d p' + phi, P_phi = ceil((P - phi) / d) of them. A dilated dgrad has no piece
// function of its own: it runs as a fprop of dy with the flipped filter (see kernel_shape), so it
// takes its phases from here.
constexpr AxisPiece dilated_fprop_piece(int phi, int d, const Axis& ax)
{
    const Subgrid taps = {1, 0, ax.taps};
    if(d == 1)
        return {{1, 0, ax.out_size}, {1, 0, ax.in_size}, taps, ax.pad};
    const PieceInput input = piece_input(d, phi, ax.in_size, ax.pad);
    return {subgrid(d, phi, ax.out_size), input.in, taps, input.pad};
}

// Does the tile of tile_size outputs of the piece pc, starting at output tile, read a nonzero input
// window? Here p is an index in the piece (p' in the notation of AxisPiece), not an output of the
// axis. With k = pc.taps.size taps, output p reads the inputs p - pad ... p - pad + k - 1, of which
// those in [0, in.size) exist, so the window is nonzero for p in [max(0, pad - (k - 1)),
// min(in.size + pad, out.size)), and the tile has such a p if it overlaps that range.
constexpr bool tile_window_nonzero(const AxisPiece& pc, int tile_size, int tile)
{
    const int lo = std::max(0, pc.pad - (pc.taps.size - 1));
    const int hi = std::min(pc.in.size + pc.pad, pc.out.size);
    return pc.in.size > 0 && tile + tile_size - 1 >= lo && tile < hi;
}

// Does pred hold for every phase of an axis that has outputs? pred may depend on the out.size,
// in.size and pad of a phase only (all phases have the same taps). Each of the three is constant on
// runs of phi that start at four values, so pred runs on the first phase of each run, and not on
// all d phases (see docs/algorithms/details/direct/cdna5/direct-dilation.md, "Phases of the 2D
// problem and the order of their tiles").
template <class Pred>
constexpr bool all_phases_satisfy(int d, const Axis& ax, Pred pred)
{
    if(d == 1)
        return ax.out_size == 0 || pred(dilated_fprop_piece(0, d, ax));
    const int e     = ax.out_size % d;
    const int e_pad = mod(ax.pad, d);
    const int e_in  = ax.in_size % d;
    // beta = phi - e_pad for phi >= e_pad and beta = phi - e_pad + d below, so beta < e_in up to
    // phi = e_pad + e_in if that is below d, and for phi < e_pad + e_in - d otherwise.
    const int e_beta        = e_in < d - e_pad ? e_pad + e_in : e_in - (d - e_pad);
    const int run_starts[4] = {0, e, e_pad, e_beta};
    for(const int phi : run_starts)
        if(phi < ax.out_size && !pred(dilated_fprop_piece(phi, d, ax)))
            return false;
    return true;
}

// Thread blocks of an axis: the sum over the phases phi of ceil(P_phi / T) tiles of T = tile_size
// outputs. Of the P = out_size outputs of the axis, phase phi has P_phi = ceil((P - phi) / d) (see
// dilated_fprop_piece). With P = q d + e and 0 <= e < d, P_phi = q + 1 for phi < e and q for phi >=
// e, so the sum is e ceil((q + 1) / T) + (d - e) ceil(q / T). Each term is at most the outputs of
// its phases, so the sum and its products are at most P and do not overflow.
constexpr int axis_blocks(int d, int out_size, int tile_size)
{
    if(d == 1)
        return divup<DivupPolicy::no_overflow_uniform>(out_size, tile_size);
    const int q = out_size / d;
    const int e = out_size % d;
    return e * divup(q + 1, tile_size) + (d - e) * divup(q, tile_size);
}

// The number of tiles of an axis whose window reads some input, and the number of inputs those
// windows read, summed over the tiles of every phase (see axis_blocks). A tile at output t of a
// phase reads tile_size + k - 1 inputs of the phase's subgrid from t - pad'.
struct AxisWork
{
    int64_t live_tiles = 0;
    int64_t inputs     = 0;
};
constexpr AxisWork axis_work(int d, const Axis& ax, int tile_size)
{
    AxisWork work;
    for(int phi = 0; phi < minimum(d, ax.out_size); ++phi)
    {
        const AxisPiece pc = dilated_fprop_piece(phi, d, ax);
        // 64-bit: t + tile_size and the window's end pass INT_MAX for an extent near it.
        for(int64_t t = 0; t < pc.out.size; t += tile_size)
        {
            const int64_t n =
                overlap<int64_t>(t - pc.pad, int64_t{tile_size} + ax.taps - 1, pc.in.size);
            work.inputs += n;
            work.live_tiles += n > 0;
        }
    }
    return work;
}

// The largest padding of any phase of an axis with padding pad and dilation d: pad' =
// ceil((pad - phi) / d) falls as phi grows, so it is that of phase 0.
constexpr int axis_max_pad(int d, int pad)
{
    return ceil_div(pad, d);
}

// The input of an axis decimated by a common factor g of its stride and dilation: the subgrid of
// step g from off, of size ceil((H - off) / g), with the padding pad' = ceil(pad / g) ("Common
// factors of stride and dilation" in convolution-identities.md). Output p and tap r read
// h = s p + d r - pad = g (s/g p + d/g r - pad') + off, off = g pad' - pad, so the axis is that of
// the subgrid at stride s/g and dilation d/g. See "Stride dividing the dilation" in
// direct-dilation.md and "Dilation dividing the stride" in direct-stride.md.
struct DecimatedAxis
{
    Subgrid grid; // the inputs read: step g from off = g pad' - pad
    int pad;      // pad' = ceil(pad / g)
};
constexpr DecimatedAxis decimate_axis(int g, int in_size, int pad)
{
    const int off = mod(-pad, g); // g ceil(pad / g) - pad, without forming g ceil(pad / g)
    return {subgrid(g, off, in_size), ceil_div(pad, g)};
}

// The phase of block block of an axis, and the index p' within that phase of the first output of
// the block's tile. The blocks are the tiles of phase 0, then those of phase 1, and so on (see
// axis_blocks). The first e phases have long_blocks = ceil((q + 1) / T) tiles each, so a block
// below e long_blocks is tile block % long_blocks of phase block / long_blocks. The others have
// short_blocks = ceil(q / T) each; the block, less e long_blocks, is tile
// (block - e long_blocks) % short_blocks of phase e + (block - e long_blocks) / short_blocks.
// Requires block < axis_blocks(d, out_size, tile_size); fold_block_index decodes the blocks that
// pad a clustered grid to tile_g >= groups.
struct AxisTile
{
    AxisPiece phase;
    int tile; // first p' of the tile: output p = d p' + phi
};
constexpr AxisTile decode_axis_tile(int block, int d, const Axis& ax, int tile_size)
{
    if(d == 1)
        return {dilated_fprop_piece(0, 1, ax), block * tile_size};
    const int q            = ax.out_size / d;
    const int e            = ax.out_size % d;
    const int long_blocks  = divup(q + 1, tile_size); // per phase phi < e
    const int short_blocks = divup(q, tile_size);     // per phase phi >= e
    const int split        = e * long_blocks;
    int phi;
    if(block < split)
    {
        phi = block / long_blocks;
        block -= phi * long_blocks;
    }
    else
    {
        block -= split;
        const int i = block / short_blocks;
        phi         = e + i;
        block -= i * short_blocks;
    }
    return {dilated_fprop_piece(phi, d, ax), block * tile_size};
}

// Tiles of T = tile_size outputs of the subgrid g.
constexpr int subgrid_tiles(const Subgrid& g, int tile_size)
{
    return divup<DivupPolicy::no_overflow_uniform>(g.size, tile_size);
}

// One thread block of a launch whose blocks are ordered by subgrid.
struct SubgridBlock
{
    int gamma_h, gamma_w; // the subgrid of each axis
    int block_n;          // the batch block
    int tile_h, tile_w; // first h', w' of the tile: output h = sh h' + gamma_h, w = sw w' + gamma_w
};

// Block `block` of a launch over blocks_n batch blocks and the tiles of the sh x sw subgrids of the
// (h, w) outputs, ordered with the subgrid (gamma_h, gamma_w) slowest, then the batch block, then
// h, then w; tiles_h[gamma] and tiles_w[gamma] are the tiles of each subgrid, at most N per axis.
// Consecutive blocks are of the same subgrid, and so of the same tap counts, except where a subgrid
// ends (see "Strided dgrad" in direct-stride.md). The blocks of all subgrids number blocks_n *
// axis_blocks(sh, ho, th) * axis_blocks(sw, wo, tw). A block past the last tile, which a launch
// padded to whole clusters has, decodes to a block of the last subgrid past its batch. The loops
// over the subgrids are unrolled, so that tiles_h and tiles_w can be arrays in registers.
template <int N>
constexpr SubgridBlock decode_subgrid_block_n(int block,
                                              int blocks_n,
                                              int sh,
                                              const int* tiles_h,
                                              int th,
                                              int sw,
                                              const int* tiles_w,
                                              int tw)
{
    int gamma_h = 0, gamma_w = 0, n_h = 1, n_w = 1;
    bool found = false;
#pragma unroll
    for(int i = 0; i < N; ++i)
#pragma unroll
        for(int j = 0; j < N; ++j)
            if(i < sh && j < sw && !found)
            {
                gamma_h         = i;
                gamma_w         = j;
                n_h             = tiles_h[i];
                n_w             = tiles_w[j];
                const int count = blocks_n * n_h * n_w;
                if(block < count || (i == sh - 1 && j == sw - 1))
                    found = true;
                else
                    block -= count;
            }
    n_h              = std::max(n_h, 1);
    n_w              = std::max(n_w, 1);
    const int tile_w = block % n_w;
    block /= n_w;
    const int tile_h = block % n_h;
    return {gamma_h, gamma_w, block / n_h, tile_h * th, tile_w * tw};
}

// decode_subgrid_block_n for the subgrids of outputs ho x wo, with their tiles worked out here: at
// most 8 subgrids per axis. The kernel calls decode_subgrid_block_n with tiles it reads from its
// arguments.
constexpr SubgridBlock
decode_subgrid_block(int block, int blocks_n, int sh, int ho, int th, int sw, int wo, int tw)
{
    int tiles_h[8] = {};
    int tiles_w[8] = {};
    for(int gamma = 0; gamma < sh; ++gamma)
        tiles_h[gamma] = subgrid_tiles(subgrid(sh, gamma, ho), th);
    for(int gamma = 0; gamma < sw; ++gamma)
        tiles_w[gamma] = subgrid_tiles(subgrid(sw, gamma, wo), tw);
    return decode_subgrid_block_n<8>(block, blocks_n, sh, tiles_h, th, sw, tiles_w, tw);
}

// Stride: along each axis a strided fprop splits the taps into s tap classes (the taps
// r = theta mod s), each an undilated stride-1 convolution of an input subgrid into all outputs,
// and a strided dgrad writes the s subgrids of dx (the outputs h = gamma mod s), each an undilated
// stride-1 dgrad with the taps of one tap class. See
// docs/algorithms/details/direct/cdna5/direct-stride.md
// ("Stride" and "Strided dgrad"), and docs/convolution-identities.md for the derivation.

// Tap class theta of the axis ax at stride s, as the piece of a fprop (11): the taps
// r = s r' + theta, the subgrid of the filter taps, and all outputs. The tap class that writes a
// dgrad subgrid has the same taps (strided_dgrad_box).
constexpr AxisPiece strided_fprop_piece(int theta, int s, const Axis& ax)
{
    const PieceInput input = piece_input(s, theta, ax.in_size, ax.pad);
    return {{1, 0, ax.out_size}, input.in, subgrid(s, theta, ax.taps), input.pad};
}

// The tap class of a strided fprop (strided_fprop_piece) that a subgrid of a strided dgrad (8)
// takes its taps from. The subgrid gamma of dx is the input subgrid of the fprop, so it has the
// offset beta = (theta - pad) mod s = gamma, which piece_input derives from the class theta; here
// the class is derived from gamma, the inverse. From theta - pad = s kappa + gamma and
// pad' = -kappa follow
//   theta = (gamma + pad) % s,   pad' = (gamma + pad) / s,
// where pad' is the padding of the class in the fprop. Neither is computed from gamma + pad, which
// overflows for pad near INT_MAX: for pad >= 0, pad = s (pad / s) + pad % s, so
//   gamma + pad = s (pad / s) + t,  t = gamma + pad % s,
// and with t >= 0, (gamma + pad) % s = t % s and (gamma + pad) / s = pad / s + t / s. For
// 0 <= gamma < s, t <= 2 s - 2, which does not overflow for the small s of a strided config, and
// t / s <= 1. Requires 0 <= gamma < s and pad >= 0 (the padding of the forward convolution).
struct DgradTapClass
{
    int theta; // the tap class
    int pad;   // pad' of the class in the fprop
};
constexpr DgradTapClass dgrad_tap_class(int gamma, int s, int pad)
{
    const int t = gamma + pad % s;
    return {t % s, pad / s + t / s};
}

// Boxes: a tap class of more than max_taps taps is run as boxes of at most max_taps consecutive
// taps of the class each, which a thread block sums into the same accumulator one after the other.
// A box is an undilated stride-1 convolution like the tap class (see "Boxes" in direct-stride.md).
constexpr int box_count(int taps, int max_taps)
{
    return divup(taps, max_taps);
}

// The view of box j of a tap class, whose first `skipped` = j*max_taps taps are in the earlier
// boxes: the class's input subgrid with the padding of the box. The taps r' = skipped + u of the
// class read h' = p + u - (pad' - skipped) of the subgrid, so the padding falls by skipped. A
// negative padding starts the view -pad rows of the subgrid later (in.offset, where the subgrid
// steps s rows of the tensor) and makes it 0. The taps are not changed.
constexpr AxisPiece box_view(AxisPiece pc, int skipped)
{
    const int pad_j = pc.pad - skipped;
    if(pad_j >= 0)
    {
        pc.pad = pad_j;
    }
    else
    {
        // An empty view keeps its offset, which no load reads: step * -pad_j overflows for a step
        // near INT_MAX.
        pc.in.size = std::max(0, pc.in.size + pad_j);
        if(pc.in.size > 0)
            pc.in.offset += pc.in.step * -pad_j;
        pc.pad = 0;
    }
    return pc;
}

// Box j of tap class theta of the axis ax: the piece of the tap class with the taps
// r' = j*max_taps + u of the class, u < min(max_taps, ...), that is the filter taps
// theta + s*(j*max_taps + u). They read h = s*(p + u - (pad' - j*max_taps)) + beta (see
// box_view). An axis of dilation d that divides the stride is first decimated by d
// (decimate_axis), which leaves stride s/d, undilated.
constexpr AxisPiece strided_fprop_box(int theta, int s, const Axis& ax, int j, int max_taps)
{
    const int skipped = j * max_taps;
    AxisPiece pc      = box_view(strided_fprop_piece(theta, s, ax), skipped);
    pc.taps           = {s, theta + s * skipped, std::min(max_taps, pc.taps.size - skipped)};
    return pc;
}

// Box j of the subgrid gamma of a strided dgrad ("Strided dgrad" in direct-stride.md), a piece of
// the outputs h = s*h' + gamma of dx: an undilated stride-1 dgrad of all of dy, with the taps of
// tap class theta from theta at step s. The subgrid takes the flipped taps i = 0 ... taps - 1, the
// box those from i = j*max_taps, n of them. The kernel flips the taps of the box, so taps.offset is
// the lowest filter tap of the box, theta + s*(taps - j*max_taps - n), and the flipped index u of
// the box is the filter tap taps.offset + s*(n - 1 - u). The padding falls by j*max_taps, as for
// strided_fprop_box. A negative padding starts the dy view later (in.offset) and makes the padding
// 0. Requires 0 <= gamma < s and pad >= 0 (the padding of the forward convolution).
constexpr AxisPiece
strided_dgrad_box(int gamma, int s, int k, int dy_size, int dx_size, int pad, int j, int max_taps)
{
    const auto [theta, pad_fprop] = dgrad_tap_class(gamma, s, pad);
    const int taps                = subgrid(s, theta, k).size;
    const int skipped             = j * max_taps;
    const int n                   = std::min(max_taps, taps - skipped);
    int pad_j                     = taps - 1 - pad_fprop - skipped;
    int in_off                    = 0;
    if(pad_j < 0)
    {
        in_off = -pad_j;
        pad_j  = 0;
    }
    return {subgrid(s, gamma, dx_size),
            subgrid(1, in_off, dy_size),
            {s, theta + s * (taps - skipped - n), n},
            pad_j};
}

// The subgrid gamma of a strided dgrad: its box 0 with no limit on the taps.
constexpr AxisPiece strided_dgrad_piece(int gamma, int s, int k, int dy_size, int dx_size, int pad)
{
    return strided_dgrad_box(
        gamma, s, k, dy_size, dx_size, pad, 0, std::numeric_limits<int>::max());
}

} // namespace hipconv::cdna5::direct
