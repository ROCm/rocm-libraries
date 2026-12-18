// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_JITKC)

#include <cstdint>

#include "engines/jitkc/conv/common/JitkcConvPlan.hpp"

namespace hip_kernel_provider::kernel_ingestor_engine::jitkc_conv
{

/// The widest row of the shared split reduce (common/kernels/conv_split_reduce) at groups 1: its
/// 256 lanes, 4 elements each.
inline constexpr int64_t SPLIT_REDUCE_ROW = int64_t{256} * 4;

/// The row width of a packed run of @p elements as the split reduce walks it at groups 1: the
/// widest 4 x 2^k (at most SPLIT_REDUCE_ROW) dividing the run, so every lane of a row takes 4
/// elements and no lane idles. 0 where 4 does not divide the run, or where its rows would pass
/// 32 bits.
int64_t splitReduceRunWidth(int64_t elements);

/// Full-lane rows for a conv_split_reduce launch whose ints (e0..e5, slab, splits, y_s0..y_s5)
/// and knobs are set. The reduce walks rows of e5 elements, and lanes per row round up to a power
/// of two, so rows of an output's channels leave lanes idle (384 channels: a quarter). Where the
/// output is one packed run indexed like the partials (y's strides are the packed strides of
/// e0..e5; extent-1 axes may carry any), the launch is groups 1 and no fused epilogue reads its
/// coordinates (@p fusedEpilogue false), the launch is rewritten to walk that run in rows of
/// splitReduceRunWidth: e0..e3 1, e4 the rows, e5 and y_s4 the width, y_s5 1. Each element's
/// splits still add in the same order (the association depends only on the split count and the
/// groups knob), so the sums are bitwise unchanged; pointers, slab and splits are untouched.
/// Returns whether the launch now walks full-lane rows; otherwise it is unchanged.
bool splitReduceFullLaneRows(ConvLaunch& reduce, bool fusedEpilogue);

} // namespace hip_kernel_provider::kernel_ingestor_engine::jitkc_conv

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_JITKC
