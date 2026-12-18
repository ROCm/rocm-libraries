// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_JITKC)

#include <cstdint>
#include <string>
#include <vector>

#include <hipdnn_plugin_sdk/ingestor/KernelDefinition.hpp>
#include <hipdnn_plugin_sdk/ingestor/MatchContext.hpp>

#include "engines/jitkc/conv/common/JitkcConvPlan.hpp"
#include "engines/jitkc/conv/common/JitkcConvProblem.hpp"

/**
 * @file JitkcConvGroup.hpp
 * @brief jitkc:conv_group_{fwd,bwd,wrw} and their _tf32 siblings (src/engines/jitkc/conv/group/kernels): the
 *        grouped convolution on block-diagonal 16x16 matrix-core tiles, a port of the hip kernel
 *        provider's CONV_GROUP_FWD / _BWD (+ _TF32). The plan stages activations that are not
 *        packed channels-last (unless the config reads packed channels-first in place, cf), expands
 *        the filter per stride phase (conv_group_expand), splits operands into three bf16 parts
 *        (TF32: conv_tf32_split), runs the gather per phase (phase-fused: per depth phase) and
 *        stages the output back. The pieces here are free functions so the host tests reach them.
 */
namespace hip_kernel_provider::kernel_ingestor_engine::jitkc_conv
{

/// One axis of a backward-data stride phase: dx[st j + p] = sum over the compact taps
/// q < ceil(F / st) of dy[j + dmin + q] w[p + pad - st (dmin + q)] (taps past the filter zero).
struct GroupPhaseAxis
{
    int64_t out = 0; ///< dx positions the phase writes
    int64_t pad = 0; ///< the gather's leading padding (-dmin)
    int64_t tapBase = 0; ///< filter tap of compact tap 0
};

GroupPhaseAxis
    groupPhaseAxis(int64_t in, int64_t pad, int64_t filter, int64_t stride, int64_t phase);

/// A stride phase of backward data (forward: the one phase, offsets 0).
struct GroupPhase
{
    int64_t pt = 0, pr = 0, pc = 0;
    GroupPhaseAxis d, h, w;
};

/// The phases with outputs, depth, then rows, then columns.
std::vector<GroupPhase> groupPhases(const ConvProblem& problem);

/// Backward data: the live compact taps of @p count phases from @p first (a phase-fused launch: the
/// four row/column phases), one bit a tap, bit q x taps + (td x RC + tr) x SC + ts for phase q
/// (taps = TC RC SC, each ceil(F / stride)). A compact tap is live when it reaches the filter; the
/// others hold zeros, and the kernels skip them.
int64_t groupLiveTaps(const ConvProblem& problem,
                      const std::vector<GroupPhase>& phases,
                      size_t first,
                      size_t count);

/// The kernel parameter `LIVE` (i32) for a live-tap mask of at most 32 bits: the mask's bit pattern
/// as a signed 32-bit value (a 3-D phase-fused launch sets bit 31). The kernel only tests single bits
/// ((LIVE >> b) & 1, b < 32), which read the same either way.
int64_t groupLiveTapsParam(int64_t mask);

/// Empty when the graph is a grouped convolution the conv_group kernels serve, else why not:
/// groups >= 2 with C == K; small groups (2 to 16 channels dividing 16, C a multiple of 16) or wide
/// (17 to 64 channels, a multiple of 8); unit dilation; equal row and column strides; backward
/// data strides <= 2 on every axis; a 3x3 or 3x3x3 / 1x3x3 filter.
std::string groupAdmits(const ConvProblem& problem);

/// The plan of a conv_group UKD (@p tf32: a three-bf16 config) for @p problem, or an empty plan
/// (no launch: the UKD declines) when its baked filter, stride, layout form (cf) or phase fusion
/// (pf) do not fit the graph.
ConvPlan groupPlan(const ConvProblem& problem,
                   const hipdnn_plugin_sdk::ingestor::KernelDefinition& kernel,
                   bool tf32);

/// The out-of-the-box order: row streaming, then halo, wide and FMA configs (the original's
/// catalog priorities); autotune ranks the rest.
double groupScore(const hipdnn_plugin_sdk::ingestor::KernelDefinition& kernel);

/// Workgroups a dispatch unit the backward-weights split planner aims for. The original's bpu is a
/// catalog knob (4, 8 or 16 a tile, one compiled kernel) that autotune picks; here it is one plan
/// value, the original's most frequent winner (4 on gfx942 and gfx1201 2-D layers), which halves the
/// splits and the partial traffic of 8.
inline constexpr int64_t WRW_BLOCKS_PER_UNIT = 4;

/// The reduce's largest split group count (the original's K4_WRW_REDUCE_GROUPS).
inline constexpr int64_t WRW_REDUCE_GROUPS_MAX = 16;

/// Partials past this many bytes are not planned (the original's cap).
inline constexpr int64_t WRW_PARTIAL_BYTES_CAP = int64_t{1} << 30;

/// Empty when the backward-weights graph is one conv_group_wrw serves, else why not: groups >= 2
/// with C == K; small groups (2 to 16 channels dividing 16, C a multiple of 16) or wide (17 to 32,
/// a multiple of 8); unit dilation; equal row and column strides; a 3x3 or 3x3x3 / 1x3x3 filter; x
/// and dy both packed channels-last or both packed channels-first.
std::string groupWrwAdmits(const ConvProblem& problem);

/// Splits of the dy tiles for @p blocks workgroups a split on a device of @p units dispatch units
/// (K3's planner: the device filled about WRW_BLOCKS_PER_UNIT deep in whole rounds, at least four
/// tiles a split, the partials within WRW_PARTIAL_BYTES_CAP).
int64_t groupWrwSplits(int64_t blocks, int64_t tiles, int64_t partialElements, int64_t units);

/// The split groups of the partials' reduce (the original's k4WrwReduceGroups): @p splits rounded
/// up to a power of two, at most WRW_REDUCE_GROUPS_MAX. Group j sums splits j, j + G, ... in order
/// and the groups add in group order, so the result is bitwise the original's at equal splits.
int64_t groupWrwReduceGroups(int64_t splits);

/// The plan of a conv_group_wrw UKD for @p problem on a device of @p units dispatch units, or an
/// empty plan when the UKD's stride or layout form (cf) does not fit the graph.
ConvPlan groupWrwPlan(const ConvProblem& problem,
                      const hipdnn_plugin_sdk::ingestor::KernelDefinition& kernel,
                      int64_t units);

/// conv_tf32_split's part patterns for the backward-weights TF32 sibling: x as [hi | hi' | lo], dy
/// as [hi | lo | hi'], so the three part products are hi hi + hi' lo + lo hi'.
inline constexpr int64_t GROUP_WRW_TF32_X_PATTERN = 24;
inline constexpr int64_t GROUP_WRW_TF32_DY_PATTERN = 36;

/// Empty when the backward-weights graph is one conv_group_wrw_tf32 serves, else why not: an fp32
/// graph, wide groups (17 to 32 channels; the three-bf16 siblings serve wide groups only), three
/// times its images within 32 bits, and everything groupWrwAdmits asks.
std::string groupWrwTf32Admits(const ConvProblem& problem);

/// The plan of a conv_group_wrw_tf32 UKD: conv_tf32_split writes x and dy as three bf16 parts,
/// image-outermost, into the workspace; then groupWrwPlan's launches on those parts as three times
/// the graph's images (the reduction over the images sums the three part products), dw f32. Empty
/// when groupWrwPlan declines the UKD or a workspace size passes 64 bits.
ConvPlan groupWrwTf32Plan(const ConvProblem& problem,
                          const hipdnn_plugin_sdk::ingestor::KernelDefinition& kernel,
                          int64_t units);

} // namespace hip_kernel_provider::kernel_ingestor_engine::jitkc_conv

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_JITKC
