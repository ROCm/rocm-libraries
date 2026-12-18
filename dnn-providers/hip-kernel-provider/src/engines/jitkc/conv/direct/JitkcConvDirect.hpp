// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_JITKC)

#include <array>
#include <cstdint>
#include <optional>
#include <string>

#include <hipdnn_plugin_sdk/ingestor/KernelDefinition.hpp>

#include "engines/jitkc/conv/common/JitkcConvPlan.hpp"
#include "engines/jitkc/conv/common/JitkcConvProblem.hpp"

/**
 * @file JitkcConvDirect.hpp
 * @brief The planner of jitkc:conv_direct_{fwd,bwd}{,_tf32} (src/engines/jitkc/conv/direct/kernels/conv_direct): which graphs
 *        the stride-1 direct kernels serve, how a catalog config runs one (tile, split, XCD runs, the
 *        K2_LARGE build), and the launches and workspace that takes. A port of the hip kernel provider's
 *        ConvDirectNative.cpp planner (conv branch 59049d015af), kept apart from the engine specs so host
 *        tests can check it without a device.
 */
namespace hip_kernel_provider::kernel_ingestor_engine::jitkc_conv
{

/// A conv_direct UKD's knob vector, as its metadata carries it.
struct DirectConfig
{
    std::string kind; ///< mma | fma | rows | zring
    std::string atom; ///< mfma16 mfma32 mfma16x32 mfma32x16 mfma16_908 mfma32_908 wmma fma
    std::string dtype; ///< the graph's element type (f32 f16 bf16)
    std::string xt; ///< operand type: dtype, or bf16 for three-bf16
    int math = 0;
    int kd = 0, r = 0, s = 0;
    int bm = 0, bn = 0, bc = 0, wm = 0, wn = 0, vec = 0;
    int ring = 0, bl = 0, split = 0, xpf = 0, run = 0, cf = 0;
    int tm = 0, tn = 0, nt = 0, threads = 0, pipe = 0;
    /// rows: waves WP x WQ x WK, each PW output rows x 16 columns x 16 FN channels; ping-pong, staged
    /// epilogue, batch unfold, line tiles, dilation, blocks per dispatch unit.
    int pw = 0, fn = 0, wp = 0, wq = 0, wk = 0, pp = 0, epi = 0, un = 0, line = 0, dil = 1, bpu = 1;

    bool fma() const
    {
        return kind == "fma";
    }
    bool rows() const
    {
        return kind == "rows";
    }
    bool zring() const
    {
        return kind == "zring";
    }
    /// Output pixels and channels a block computes.
    int pixels() const;
    int columns() const;
    /// The atom's reduction step; the weight format granule (ka) is it, or bc with bl 1.
    int atomStep() const;
    int formatGranule() const;
};

/// The config a UKD describes, or nullopt for metadata that is not a conv_direct knob vector.
std::optional<DirectConfig>
    directConfigOf(const hipdnn_plugin_sdk::ingestor::KernelDefinition& kernel);

/// The filter extents (depth, height, width) the halo-tile and FMA kernels are instantiated for.
inline constexpr std::array<std::array<int64_t, 3>, 7> DIRECT_FILTERS{{
    {1, 3, 3},
    {1, 5, 5},
    {1, 7, 7},
    {1, 1, 7},
    {1, 7, 1},
    {3, 3, 3},
    {5, 5, 5},
}};

/// z-ring weights come formatted in blocks of this many bytes of channels (ka = 32 16-bit channels).
inline constexpr int ZRING_BLOCK_BYTES = 64;
/// A z-ring plan needs at least this many (tile, output plane) units per dispatch unit (where the ring's reuse
/// pays).
inline constexpr int64_t ZRING_MIN_PLANES = 6;

/// The filter widths (1 x S) the rows line tiles serve on one-row images.
inline constexpr std::array<int64_t, 4> DIRECT_LINE_FILTERS{{3, 5, 7, 11}};

/// A one-row image (1-D, or 2-D of one row) under a 1 x S filter: the line tiles' shape.
bool directOneRow(const ConvProblem& problem);

/// The dilation of the axes the filter spans (1 when undilated), or 0 when they differ.
int64_t directDilation(const ConvProblem& problem);

/// Empty when the direct kernels serve @p problem, else why not: forward or backward data; groups 1,
/// stride 1; one dilation of the axes the filter spans (1 in 3-D; the config fixes it); spatial rank 2
/// or 3 (or a one-row image); a filter of DIRECT_FILTERS (or of DIRECT_LINE_FILTERS on a one-row image).
/// Any padding and convolution mode; any activation layout (staged to channels-last when it is not).
std::string directAdmits(const ConvProblem& problem);

/// The convolution in the kernels' forward form: backward data convolves dy (K channels, the output
/// extents) into dx with the filter rotated and padded by (F - 1) - p.
struct DirectForm
{
    int64_t n = 0, c = 0, k = 0;
    int64_t di = 0, hi = 0, wi = 0;
    int64_t dout = 0, ho = 0, wo = 0;
    int64_t pd = 0, ph = 0, pw = 0;
};
DirectForm directFormOf(const ConvProblem& problem);

/// A block tile: th x tw output pixels of ds planes (run tiles: th virtual rows a plane, tw the strip
/// width, ds tiles a full strip, tilesW tiles an image).
struct DirectTile
{
    int64_t th = 0, tw = 0, ds = 0, tilesW = 0, tilesH = 0, tilesD = 0;
    int64_t blocks = 0;
};

/// tileFor: th x tw (tw a multiple of the FMA run) minimizing padded pixel slots plus halo loads within the
/// config's halo bound; depth split until 4 (ring) or 8 blocks per dispatch unit.
std::optional<DirectTile> directTileFor(const DirectForm& a,
                                        const DirectConfig& config,
                                        int64_t columnBlocks,
                                        int64_t dispatchUnits);

/// runTileFor: run tiles over 16-column strips; declines strips whose stage outgrows the config's.
std::optional<DirectTile>
    directRunTileFor(const DirectForm& a, const DirectConfig& config, int64_t columnBlocks);

/// Everything planFor decides, for the launches and for tests.
struct DirectPlan
{
    DirectTile tile;
    int64_t kpad = 0, cpad = 0, chunks = 0, splits = 1, cps = 0;
    int xcds = 0, xcdRun = 0;
    /// rows: the launch grid (at most bpu blocks per dispatch unit); the blocks walk the tiles. zring: one
    /// block per dispatch unit.
    int64_t rowsGrid = 1;
    bool large = false;
    /// zring: an output plane is not whole tiles, so the build with edge tiles runs (tile.tilesD narrow tiles).
    bool edges = false;
    bool stageIn = false, stageOut = false;
};

/// The plan @p config runs @p problem with on a device of @p dispatchUnits units and @p xcds XCDs, or
/// nullopt (the reason in @p why) where the config cannot: its filter, dilation, channel vector, halo bound,
/// launch limits, or a window of 2 GiB or more.
std::optional<DirectPlan> directPlanFor(const ConvProblem& problem,
                                        const DirectConfig& config,
                                        int64_t dispatchUnits,
                                        int xcds,
                                        std::string* why = nullptr);

/// The launches and workspace of @p plan: [stage-in] format [three-bf16 split] main [stage-out].
ConvPlan directLaunches(const ConvProblem& problem,
                        const DirectConfig& config,
                        const DirectPlan& plan,
                        const hipdnn_plugin_sdk::ingestor::KernelDefinition& kernel);

} // namespace hip_kernel_provider::kernel_ingestor_engine::jitkc_conv

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_JITKC
