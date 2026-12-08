// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_FLYDSL)

#include <cstdint>

namespace hip_kernel_provider::kernel_ingestor_engine::testing
{

/// The small-Sq gate of the split engine's gfx11 head-dim-16 rows, restated from the engine's
/// constants (FlydslSdpaBwdSplitNative.cpp SMALL_SQ_MAX_DQ and SMALL_SQ_MAX_DKDV): a row with the
/// head-dim tile SMALL_TILE and the query tile SMALL_BLOCK (dQ's `block_m`, dK/dV's `block_q`)
/// serves a graph only up to the query length SMALL_SQ_MAX.
inline constexpr int64_t SMALL_SQ_MAX = 128;
inline constexpr int64_t SMALL_TILE = 16;
inline constexpr int64_t SMALL_BLOCK = 16;

} // namespace hip_kernel_provider::kernel_ingestor_engine::testing

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_FLYDSL
