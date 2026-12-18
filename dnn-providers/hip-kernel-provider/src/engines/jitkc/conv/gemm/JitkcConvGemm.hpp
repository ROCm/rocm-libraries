// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_JITKC)

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

#include <hipdnn_plugin_sdk/ingestor/KernelDefinition.hpp>
#include <hipdnn_plugin_sdk/ingestor/MatchContext.hpp>

#include "engines/jitkc/conv/common/JitkcConvPlan.hpp"
#include "engines/jitkc/conv/common/JitkcConvProblem.hpp"

/**
 * @file JitkcConvGemm.hpp
 * @brief The explicit-GEMM convolution engines (jitkc:conv_gemm_{fwd,bwd}): 1x1, stride 1,
 *        unpadded, ungrouped convolutions as one GEMM over packed activations
 *        (src/engines/jitkc/conv/gemm/kernels/conv_gemm, DESIGN.md beside this file), and their
 *        TF32-class siblings jitkc:conv_gemm_{fwd,bwd}_tf32 (bf16x3) and _xf32 (xf32, gfx942).
 *
 * The engine's gates are the graph facts the descriptor cannot see (filter extents, padding,
 * stride, groups, the activations' and the filter's layouts); the descriptor's applicability
 * restates the ones its params carry and adds the kernel's own limits (vector widths, windows).
 * The planner sets the per-problem knobs (layout, the vector widths, the split count) on the
 * UKD's tile.
 */
namespace hip_kernel_provider::kernel_ingestor_engine::jitkc_conv
{

/// How both activations of a conv_gemm problem are laid out (the kernel's knob `layout`).
enum class GemmLayout
{
    /// Packed channels-last (NDHWC): GEMM rows are positions.
    CHANNELS_LAST,
    /// Packed channels-first (NCDHW): GEMM rows are channels, columns positions across images.
    CHANNELS_FIRST,
};

/// The layout x and y share when both are packed channels-last ("cl", preferred when both hold)
/// or both packed channels-first ("cf"); nullopt otherwise. Extent-1 axes may carry any stride.
std::optional<GemmLayout> gemmLayoutOf(const ConvProblem& problem);

/// Empty when the conv_gemm engines serve @p problem, else why not: groups 1, a 1x1 filter,
/// stride 1, no padding, x and y both packed channels-last or both packed channels-first, the
/// filter packed K x C, and N x D x H x W positions within 31 bits.
std::string gemmAdmits(const ConvProblem& problem);

/// The tile knobs of a conv_gemm UKD (its metadata); a knob it lacks takes its default.
struct GemmConfig
{
    std::string dtype;
    /// The TF32-class siblings' form: "bf16x3" (operands split by conv_tf32_split, a bf16 tile over
    /// the tripled reduction) or "xf32" (the f32 tile on the xf32 MFMA); empty for the exact engines.
    std::string math;
    /// bf16x3's operands: "bf16" (conv_tf32_split's parts) or "f32" (the graph's tensors, split in
    /// registers at the kernel's LDS store); the planner serves the one gemmSplitsInRegisters names.
    std::string operands = "bf16";
    std::string atom = "mma";
    int64_t bm = 128;
    int64_t bn = 128;
    int64_t bk = 32;
    int64_t wm = 2;
    int64_t wn = 2;
    int64_t stages = 2;
    /// 1: a split-K UKD (served only where the planner splits).
    int64_t split = 0;
    /// 1: the chunked twin (split-independent sums; the Stream-K tail can split it).
    int64_t chunk = 0;
};

/// True where bf16x3 splits its operands in registers (knob operands f32) rather than in the
/// conv_tf32_split pass: gfx11 and gfx12 (not gfx1250). There the pass's extra traffic (about 12
/// bytes an element of the read activation) costs more than the split's VALU work in the kernel.
bool gemmSplitsInRegisters(std::string_view arch);

/// The UKD's knob vector; nullopt when it is not a conv_gemm one.
std::optional<GemmConfig> gemmConfigOf(const hipdnn_plugin_sdk::ingestor::KernelDefinition& kernel);

/// The widest load (in elements: 1, 2, 4 or 8, at most 16 bytes) whose width divides @p extent.
int64_t gemmVectorFor(int64_t extent, int64_t elementBytes);

/// The split count for @p config on @p problem: more than 1 only for a grid that under-fills the
/// device (gfx9 and gfx1250: under 2 tiles a unit and at least 2 k-steps a split; WGP-reporting
/// RDNA: under 1 tile a unit and 64 k-steps a split), at most 16, every split with work, the
/// partials within 1 GiB and the partial windows within 32-bit offsets.
int64_t gemmSplitsFor(const ConvProblem& problem,
                      const GemmConfig& config,
                      const hipdnn_plugin_sdk::ingestor::DeviceProperties& device);

/// The tile order of a plan's conv_gemm launches (kernel params xcds and group; DESIGN.md "Raster").
struct GemmRaster
{
    /// XCDs the main stage deals its tiles over, each a contiguous run of the raster (1: no remap).
    int64_t xcds = 1;
    /// Row tiles a raster group walks column by column.
    int64_t group = 8;
};

/// The raster for @p config on @p problem on @p device with @p splits splits: xcds the device's
/// XCD count (device_units::xcdCount) for an unsplit plan, else 1 (a split grid's flat workgroup
/// order is not the tile order); group the side of the block of tiles one L2 runs at once, about
/// one a compute unit: round(sqrt(units an L2 x bn / bm)) (the fewest A and B panel bytes for that
/// many tiles), clamped to 1 .. the row tiles. A device that reports no units keeps group 8.
GemmRaster gemmRasterFor(const ConvProblem& problem,
                         const GemmConfig& config,
                         const hipdnn_plugin_sdk::ingestor::DeviceProperties& device,
                         int64_t splits);

/// The Stream-K tail of a plan (DESIGN.md "Stream-K tail"): fixed by the problem and the UKD, never
/// by a device.
struct GemmStreamK
{
    /// Output tiles of the grouped raster, chunks a tile (the kernel's: chunk =
    /// align_up(max(ceil_div(kper, 8), 4), 2) k-tiles), bytes of one f32 partial tile.
    int64_t tiles = 0;
    int64_t nchunks = 0;
    int64_t tileBytes = 0;
    /// Reduce workgroups a tail tile (4 elements a thread, wm x wn waves of 64).
    int64_t reduceGroups = 0;
    /// The workspace region: a 256-byte header, then for a tail of at most slots / c tiles cut into
    /// c >= 2 pieces, nchunks - nchunks / c + 1 partial tiles each (the largest over c), slots the
    /// target's largest CU count times the workgroups a CU the tile's LDS allows.
    int64_t regionBytes = 0;
};

/// The Stream-K tail for @p config on @p problem on target @p arch: set for the chunked twins (chunk 1)
/// of unsplit two-stage f32 MMA tiles on gfx90a, gfx942 and gfx950 with at least two chunks; whether the tile is chunked
/// (fused) is the compiled kernel's note, read by the schedule.
std::optional<GemmStreamK>
    gemmStreamKOf(const ConvProblem& problem, const GemmConfig& config, const std::string& arch);

/// The schedule of launches {main, unit, reduce} on @p device: Stream-K on when the main kernel is
/// chunked (note conv_gemm.stream_k) and the last round holds at most half the slots (slots = CUs
/// x the main launch's workgroups a CU): each tail tile is cut into c = min(nchunks, slots / tail)
/// >= 2 pieces; main runs the full rounds' tiles, unit a tail x c grid and reduce tail x
/// reduceGroups. Off: main as prepared, unit and reduce skipped. Either way the same bits.
RuntimeSchedule gemmStreamKSchedule(const GemmStreamK& streamK, const RuntimeDevice& device);

/// The engines' plan for the UKD @p kernel: the conv_gemm launch with the problem's knobs (and,
/// split, the fixed-order reduce from the partials), or an empty plan (the UKD is declined) with
/// the reason in @p why. bf16x3 UKDs: conv_tf32_split on the read activation and the filter
/// first, then the same launches on the parts with the reduction channels tripled.
ConvPlan gemmPlan(const ConvProblem& problem,
                  const hipdnn_plugin_sdk::ingestor::MatchContext& context,
                  const hipdnn_plugin_sdk::ingestor::KernelDefinition& kernel,
                  std::string* why = nullptr);

/// The out-of-the-box rank of a UKD on @p problem: matrix-core tiles before fma, then tiles that
/// fill the device with the least padding waste, larger tiles first on ties.
double gemmScore(const ConvProblem& problem,
                 const hipdnn_plugin_sdk::ingestor::MatchContext& context,
                 const hipdnn_plugin_sdk::ingestor::KernelDefinition& kernel);

} // namespace hip_kernel_provider::kernel_ingestor_engine::jitkc_conv

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_JITKC
