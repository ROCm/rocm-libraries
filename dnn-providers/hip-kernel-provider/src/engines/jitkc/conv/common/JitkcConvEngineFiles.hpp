// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_JITKC)

#include <vector>

#include "engines/jitkc/conv/common/JitkcConvRegistry.hpp"

/**
 * @file JitkcConvEngineFiles.hpp
 * @brief Declares enginesOf<Stem>() for every `src/engines/jitkc/conv/<family>/JitkcConv<Stem>.cpp` of this
 *        build, from the generated JitkcConvEngines.inc (one `HKP_JITKC_CONV_ENGINE_FILE(<Stem>)`
 *        line per file). Each engine file includes it and defines its own function; the registry
 *        calls them all. Only the provider's own sources see the generated include directory.
 */
namespace hip_kernel_provider::kernel_ingestor_engine::jitkc_conv
{

// NOLINTBEGIN(bugprone-macro-parentheses)
#define HKP_JITKC_CONV_ENGINE_FILE(stem) std::vector<EngineEntry> enginesOf##stem();
#include "JitkcConvEngines.inc"
#undef HKP_JITKC_CONV_ENGINE_FILE
// NOLINTEND(bugprone-macro-parentheses)

} // namespace hip_kernel_provider::kernel_ingestor_engine::jitkc_conv

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_JITKC
