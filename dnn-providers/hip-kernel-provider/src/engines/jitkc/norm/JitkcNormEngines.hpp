// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_JITKC)

#include "engines/jitkc/adapter/JitkcFamilyPack.hpp"

/**
 * @file JitkcNormEngines.hpp
 * @brief The norm family's engine descriptions. Each engine's host file defines its own;
 *        JitkcNormPack.cpp folds them into the family's pack in the order listed there.
 */
namespace hip_kernel_provider::kernel_ingestor_engine
{

/// jitkc:rmsnorm (rmsnorm/JitkcRmsNorm.cpp).
JitkcEngineDescription jitkcRmsNormEngine();

} // namespace hip_kernel_provider::kernel_ingestor_engine

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_JITKC
