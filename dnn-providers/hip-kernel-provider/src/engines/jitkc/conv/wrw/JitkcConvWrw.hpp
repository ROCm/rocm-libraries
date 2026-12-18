// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_JITKC)

#include <cstdint>
#include <optional>
#include <string>

#include <hipdnn_plugin_sdk/ingestor/KernelDefinition.hpp>

#include "engines/jitkc/conv/common/JitkcConvPlan.hpp"
#include "engines/jitkc/conv/common/JitkcConvProblem.hpp"

/**
 * @file JitkcConvWrw.hpp
 * @brief jitkc:conv_wrw, the backward-weights engine ported from the hip kernel provider's CONV_WRW
 *        (K3; src/engines/jitkc/conv/wrw/kernels/conv_wrw): what it adds to the shared jitkc convolution engine.
 *
 * Two launches share the workspace: the conv_wrw kernel writes f32 partials, split over grid z,
 * into the region "partials" ([split][g][tap][k][c], taps reflected for true convolution); then
 * one of the engine's reduces (conv_wrw_reduce_tile, or conv_wrw_reduce_deep: four interleaved
 * split groups, then the groups in order, the original's association) adds them and writes dw in
 * its dtype and layout, rounding once. The split count is the original's planner (splitsWanted), a pure function of the problem,
 * the device's dispatch units and the UKD's tile. The accuracy floor (loop 10) writes f64 partials instead, which
 * conv_wrw_reduce_accurate adds in split order in f64 before rounding once.
 *
 * jitkc:conv_wrw_tf32, the TF32-class sibling (UKDs with `math` "bf16x3"; numerical note tensor_core), runs the
 * same plan on three bf16 copies of x and dy: a first launch, conv_tf32_split, writes x as [hi | hi' | lo] and dy
 * as [hi | lo | hi'] (images outermost) into the regions "xs" and "ys", and the main kernel reduces over the 3N
 * images; partials and reduces as above, dw f32.
 */
namespace hip_kernel_provider::kernel_ingestor_engine::jitkc_conv
{

/// The most workspace the partials may take; the planner takes fewer splits to fit (the original's).
inline constexpr int64_t WRW_MAX_WORKSPACE_BYTES = int64_t{1} << 30;

/// The most splits (grid z) a launch may have.
inline constexpr int64_t WRW_MAX_SPLITS = 65535;

/// The planner's target blocks per dispatch unit for the generic loop (the original's bpu 2).
inline constexpr int64_t WRW_GENERIC_BLOCKS_PER_UNIT = 2;

/// The planner's target blocks per dispatch unit for the small-C rows (loop 6) on tiles of at most
/// two 64-lane waves (the original's bpu 4, its autotuned choice there).
inline constexpr int64_t WRW_SMALLC_SMALL_TILE_BLOCKS_PER_UNIT = 4;

/// The planner's target blocks per dispatch unit for the row ring (loop 1), every tile size.
inline constexpr int64_t WRW_RING_BLOCKS_PER_UNIT = 2;
/// The TF32-class sibling's row ring on 8-wave matrix-core CDNA tiles (gfx942 / gfx950): one block a unit, the only
/// value the original's three-bf16 catalog ships there (4-wave tiles keep the ring rule of 2).
inline constexpr int64_t WRW_TF32_RING_BLOCKS_PER_UNIT = 1;
/// Ring splits keep at least this many steps per row a split start replays (taps - 1); shorter
/// splits at WRW_RING_BLOCKS_PER_UNIT fall back to one block a unit.
inline constexpr int64_t WRW_RING_MIN_STEPS_PER_REPLAY = 8;

/// The planner's target blocks per dispatch unit for the flat ping-pong (loop 8, flat 2).
inline constexpr int64_t WRW_FLAT_PP_BLOCKS_PER_UNIT = 1;

/// The kernel's loops (its `loop` knob, the original's CONV_K3_LOOP).
inline constexpr int64_t WRW_LOOP_ROWS = 0;
inline constexpr int64_t WRW_LOOP_RING = 1;
inline constexpr int64_t WRW_LOOP_RING_FMA = 3;
inline constexpr int64_t WRW_LOOP_ROWS_FMA = 4;
inline constexpr int64_t WRW_LOOP_ROWS_SMALLC = 6;
inline constexpr int64_t WRW_LOOP_ROWS_PACKED = 7;
inline constexpr int64_t WRW_LOOP_GENERIC = 8;
/// Small K (gfx1250): a thread an input channel, every output channel, over loop 8's flattened steps.
inline constexpr int64_t WRW_LOOP_SMALL_K = 9;
/// The fp32 accuracy floor (gfx1250): f64 products, partials and reduce, over loop 8's flattened steps.
inline constexpr int64_t WRW_LOOP_ACCURATE = 10;
/// Tap-tiled GEMM (gfx1250): (tap, input channel) columns, one grid row a group.
inline constexpr int64_t WRW_LOOP_TAP_TILED = 12;
/// The direct loop (gfx950, 16-bit, packed channels-last): a persistent grid over (channel tile,
/// row-segment strip) units, rows by DMA into a ring of LDS slots.
inline constexpr int64_t WRW_LOOP_DIRECT = 5;

/// The direct loop's walk over (channel tile, item) units (the original's directPlanFor): items are
/// an image plane's 32-column strips over `segs` row segments of `segRows` input rows; `walk` 0
/// (cells: a tile's `splits` pieces of `per` items, workgroups striding over them) or 1 (a stream:
/// workgroup w takes units [w per, w per + per), tile-major; `splits` the most pieces any tile has);
/// `grid` workgroups.
struct WrwDirectPlan
{
    int64_t segs = 1;
    int64_t segRows = 0;
    int64_t walk = 0;
    int64_t items = 0;
    int64_t per = 1;
    int64_t splits = 1;
    int64_t grid = 1;
};

/**
 * @brief The direct loop's walk (the original's directPlanFor): cells when the tiles fill at most
 *        half the units, else a stream; then, of 1 to 64 row segments (each of 4 rows or more), the
 *        one with the least modelled time: the busiest workgroup's rows (segment rows plus the ring's
 *        filter rows plus one) at a tile's MACs a row (6.25 TFLOP/s a unit), plus the partials of
 *        its splits written and read (4 TB/s).
 */
WrwDirectPlan wrwDirectPlan(int64_t tiles,
                            int64_t planes,
                            int64_t rows,
                            int64_t colBlocks,
                            int64_t filterRows,
                            int64_t partialBytes,
                            int64_t dispatchUnits,
                            int64_t tileMacs);

/// The TF32-class sibling's three-bf16 split patterns (conv_tf32_split): x [hi | hi' | lo], dy [hi | lo | hi'],
/// so the 3N images multiply x hi dy hi + x hi' dy lo + x lo dy hi' (hi' = hi with infinities zeroed).
inline constexpr int64_t WRW_TF32_X_PATTERN = 24;
inline constexpr int64_t WRW_TF32_DY_PATTERN = 36;

/// Whether @p kernel is a UKD of the TF32-class sibling (its `math` metadata "bf16x3").
bool wrwIsTf32(const hipdnn_plugin_sdk::ingestor::KernelDefinition& kernel);

/// A row ring's tracks (loop 1 at height stride 1): `len` steps a track for the height classes
/// rho < `longClasses`, len - 1 for the others.
struct WrwRingTrack
{
    int64_t len = 0;
    int64_t longClasses = 0;
};

/**
 * @brief A height class's track: its dy rows plus R - 1 steps, every x row a filter row of one of
 *        them reads (padding rows too: they multiply as zeros, as the reference's zero-padded
 *        products). Classes of dilation dh differ by one row at most; when the classes outrun the
 *        output rows, every class takes the uniform ceil(ho / dh) + R - 1.
 */
WrwRingTrack wrwRingTrack(int64_t ho, int64_t dh, int64_t filterRows);

/// The reduction work of a UKD's tile on a problem, and its split.
struct WrwPlanShape
{
    int64_t steps = 0; ///< reduction steps (positions in chunks of the tile's bq)
    int64_t blocksXY = 0; ///< blocks of one split: (k tiles x c tiles) x (groups x tap groups)
    int64_t partialElems = 0; ///< partials of one split: G x taps x K/G x C/G
    int64_t partialBytes = 4; ///< bytes a partial: 4 (f32), 8 (f64: the accuracy floor, loop 10)
    int64_t splits = 0;
    int64_t stepsPerSplit = 0;
    int64_t trackLen
        = 0; ///< loop 1: the kernel's tlen (0 for loop 8); loop 5: the most pieces of a tile
    int64_t trackLong
        = 0; ///< loop 1: the kernel's tlong (0 for loop 8); loop 5: the walk (0 cells, 1 stream)
    int64_t segs
        = 0; ///< loop 7: columns of a packed row, wo + (s - 1) dw / sw; loop 5: row segments a plane
    int64_t segRows = 0; ///< loop 7: output rows a step, bq / segs; loop 5: input rows a segment
};

/**
 * @brief The splits for a grid of @p blocksXY blocks a split (the original's splitsWanted): enough
 *        to give each of @p dispatchUnits units @p blocksPerUnit blocks, at most steps / 4 and
 *        WRW_MAX_SPLITS, and as many as keep the partials (@p partialBytes each) within
 *        WRW_MAX_WORKSPACE_BYTES; at least 1. Of that count down to half of it (64 counts at most),
 *        the one whose grid best fills its last round of blocks over the units (the most splits on
 *        a tie).
 */
int64_t wrwSplitsWanted(int64_t blocksXY,
                        int64_t blocksPerUnit,
                        int64_t steps,
                        int64_t partialElems,
                        int64_t dispatchUnits,
                        int64_t partialBytes = 4);

/// The tile reduce (conv_wrw_reduce_tile): its LDS (tileK x tileC x taps floats), its split limit
/// (more splits: the split reduce's four split groups in four threads read faster), its channel
/// and output-channel limits and the blocks a dispatch unit it aims for (the original's).
inline constexpr int64_t WRW_REDUCE_TILE_FLOATS = 4096;
inline constexpr int64_t WRW_REDUCE_TILE_MAX_SPLITS = 8;
inline constexpr int64_t WRW_REDUCE_TILE_MAX_CHANNELS = 128;
inline constexpr int64_t WRW_REDUCE_TILE_MIN_CHANNELS = 16;
inline constexpr int64_t WRW_REDUCE_TILE_MAX_K = 4;
inline constexpr int64_t WRW_REDUCE_TILE_BLOCKS_PER_UNIT = 2;

/// The deep reduce (conv_wrw_reduce_deep): at least this many splits, the split reduce's grid
/// (64 quads a block) at most 1 / WRW_REDUCE_DEEP_UNIT_SHARE of the dispatch units, and the most
/// quads a block (the original's).
inline constexpr int64_t WRW_REDUCE_DEEP_MIN_SPLITS = 32;
inline constexpr int64_t WRW_REDUCE_DEEP_UNIT_SHARE = 3;
inline constexpr int64_t WRW_REDUCE_DEEP_MAX_QUADS = 64;

/// The deep reduce's quads a block: the largest (64) that still gives every unit two blocks, down
/// to 16 (the original's deepReduceQuads).
int64_t wrwDeepReduceQuads(int64_t quads, int64_t dispatchUnits);

/// A tile reduce's tiling: tileK output channels by tileC input channels of a group a block.
struct WrwReduceTile
{
    int64_t tileK = 0;
    int64_t tileC = 0;
    int64_t tilesK = 0;
    int64_t tilesC = 0;
    int64_t blocks = 0; ///< 0: no tiling fits
};

/**
 * @brief The tile reduce's tiling (the original's reduceTileFor): whole quads of input channels a
 *        tile with every tap within the LDS, narrowed (down to 16 channels) until the blocks give
 *        every unit two, then as many output channels a tile (up to 4) as keep them so.
 */
WrwReduceTile
    wrwReduceTileFor(int64_t groups, int64_t kg, int64_t cg, int64_t taps, int64_t dispatchUnits);

/// The most positions the one-row pointwise view (wrwLaunchProblem) puts in a row.
inline constexpr int64_t WRW_POINTWISE_ROW_LIMIT = int64_t{2147483647} / 4;

/**
 * @brief The problem the UKD @p kernel's main launch runs, as the original's wrwLaunchFor views
 *        it: for every loop but the generic one (8), a pointwise problem (filter 1, stride 1 and
 *        no padding on every axis, input extents the output's, more than one row a plane) on
 *        packed channels-first x and dy reads each image plane (D x H x W positions) as one
 *        contiguous run, so it is one row of that many positions: D = H = 1, W = Q = the plane,
 *        the depth and height strides the plane, dilation 1. Position chunks then run across row
 *        ends instead of leaving the rest of a short row's chunk idle (and every step an edge
 *        step). The view reads the caller's tensors in place (no copy); the plan stays a pure
 *        function of the problem. A width-folded UKD (wrwFoldFor) runs the fold's view instead.
 *        Every other problem, and a malformed UKD, as it is. A TF32-class
 *        UKD's main launch runs on three bf16 copies of x and dy: the view's batch is 3 N.
 */
ConvProblem wrwLaunchProblem(const ConvProblem& problem,
                             const hipdnn_plugin_sdk::ingestor::KernelDefinition& kernel);

/// The width fold of a problem (the original's widthFoldOf): the problem as a unit-width-stride one.
struct WrwFold
{
    /// The folded problem the main launch runs: s C input channels, width stride 1, filter width fw, width padding
    /// pre, input width U, cross-correlation (true convolution is reflected by the fold reduce). Channels-first x
    /// is the staged copy (packed N (s C) D H U); channels-last x is read in place (width stride s C).
    ConvProblem view;
    /// Channels-first: conv_wrw_fold_x stages x into the workspace region "folded_x" first.
    bool staged = false;
    int64_t s = 0; ///< the fold: the graph's width stride
    int64_t shift = 0; ///< staged: the width padding's phase (the padding mod s); 0 in place
    int64_t fw = 0; ///< the folded filter width
    int64_t pre = 0; ///< the folded width padding
    int64_t pad = 0; ///< the graph's width padding less the shift (the fold reduce's tap offset)
    int64_t stagedBytes = 0; ///< staged: bytes of the folded x (N s C D H U elements)
};

/**
 * @brief The width fold of @p problem (the original's widthFoldOf), or nullopt where it does not apply.
 *
 * A width stride s > 1 dividing the filter width S, at unit width dilation, one group, x and dy both packed
 * channels-first or both packed channels-last (channels-last: the input width a multiple of s). Position u s + j
 * of channel c is folded channel j C + c at position u.
 * - Channels-first x is staged shifted by the padding's phase r = p mod s (p the width padding): S / s folded taps
 *   at padding (p - r) / s over ceil((W + r) / s) positions, rounded up to whole 16-byte vectors (zeros no dy
 *   position reads).
 * - Channels-last x is read in place (its width stride becomes s C): ceil((S - p) / s) + ceil(p / s) folded taps at
 *   padding ceil(p / s), the taps reaching outside the filter dropped by the fold reduce.
 * Folded tap tau of folded channel j C + c is dw tap (tau - pre) s + j + p - r of channel c.
 */
std::optional<WrwFold> wrwFoldOf(const ConvProblem& problem);

/// The UKD @p kernel runs @p problem width-folded: a row loop (0-7) of unit width stride (`sw` 1) on a graph of
/// width stride > 1 that wrwFoldOf folds, not the TF32-class sibling (its operands are the split copies).
std::optional<WrwFold> wrwFoldFor(const ConvProblem& problem,
                                  const hipdnn_plugin_sdk::ingestor::KernelDefinition& kernel);

/// The fold staging's thread blocks (conv_wrw_fold_x: 256 threads, one 16-byte run of one phase a thread).
inline constexpr int64_t WRW_FOLD_STAGE_THREADS = 256;

/// The shape of the UKD @p kernel's launch on @p problem (its tile, taps and flat metadata), or
/// nullopt for a malformed UKD or a product past 64 bits. Planned on wrwLaunchProblem's view.
std::optional<WrwPlanShape>
    wrwPlanShape(const ConvProblem& problem,
                 const hipdnn_plugin_sdk::ingestor::KernelDefinition& kernel,
                 int64_t dispatchUnits);

/// The engine's plan: the "partials" region and the two launches ("main", "reduce"; the accuracy
/// floor's reduce is conv_wrw_reduce_accurate over f64 partials). Empty launches when wrwPlanShape
/// has none. A width-folded UKD (wrwFoldFor): channels-first x staged first ("fold_x" into "folded_x"), the main
/// launch on the folded problem writing partials at every split count, and conv_wrw_reduce_fold writing dw.
ConvPlan wrwPlan(const ConvProblem& problem,
                 const hipdnn_plugin_sdk::ingestor::KernelDefinition& kernel,
                 int64_t dispatchUnits);

} // namespace hip_kernel_provider::kernel_ingestor_engine::jitkc_conv

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_JITKC
