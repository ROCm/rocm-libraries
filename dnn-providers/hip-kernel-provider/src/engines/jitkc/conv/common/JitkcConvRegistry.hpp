// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_JITKC)

#include <array>
#include <string_view>
#include <vector>

#include <hipdnn_plugin_sdk/ingestor/SymbolScope.hpp>

#include "core/Handle.hpp"
#include "engines/jitkc/conv/common/JitkcConvProblem.hpp"
#include "engines/kernel_ingestor_engine/IngestorPacks.hpp"

/**
 * @file JitkcConvRegistry.hpp
 * @brief Every jitkc convolution engine of this build, registered as one pack (`jitkc:conv`).
 *
 * Adding an engine edits no shared file:
 *   - its native half is one file, `src/engines/jitkc/conv/<family>/JitkcConv<Stem>.cpp`, holding the engine
 *     specs (JitkcConvEngine.hpp) and, inside namespace jitkc_conv, the definition of
 *     `std::vector<EngineEntry> enginesOf<Stem>()` (declared by JitkcConvEngineFiles.hpp), which
 *     returns `{engineEntry<Spec>(), ...}`;
 *   - CMake globs those files and generates `JitkcConvEngines.inc` (one
 *     `HKP_JITKC_CONV_ENGINE_FILE(<Stem>)` line per file) in the build tree; the registry
 *     includes it;
 *   - its descriptors ship through its `hkp_engine.cmake` beside the kernel
 *     (cmake/HkpJitkcAot.cmake);
 *   - its order against the other engines is data on its spec (ORDER_AFTER, COVERAGE_FLOOR),
 *     turned into rules here.
 */
namespace hip_kernel_provider::kernel_ingestor_engine::jitkc_conv
{

/// One jitkc convolution engine as the registry sees it.
struct EngineEntry
{
    /// The engine name its UED declares ("jitkc:conv_naive_fwd").
    std::string_view engine;
    ConvDirection direction = ConvDirection::FORWARD;
    /// A coverage floor ranks after every other registered engine of its direction.
    bool coverageFloor = false;
    /// Engines outside the registry this engine ranks after, wherever both serve a graph.
    std::vector<std::string_view> orderAfter;
    /// Registers the engine's native symbols (graph and kernel match, score, dispatch).
    void (*registerSymbols)(hipdnn_plugin_sdk::ingestor::SymbolScope<Handle>& scope) = nullptr;
};

/// The provider's forward convolution engines outside this registry. A jitkc forward engine
/// ranks after them until measurements justify otherwise (ORDER_AFTER).
inline constexpr std::array<std::string_view, 1> OTHER_FORWARD_CONV_ENGINES{
    "hipkernel:Gfx950ConvFwdAot"};

/// The provider's backward data convolution engines outside this registry.
inline constexpr std::array<std::string_view, 2> OTHER_BACKWARD_DATA_CONV_ENGINES{
    "hipkernel:Gfx950ConvDgradAot", "hipkernel:Gfx1250ConvDgradAot"};

/// The provider's backward weights convolution engines outside this registry: none.
inline constexpr std::array<std::string_view, 0> OTHER_BACKWARD_WEIGHTS_CONV_ENGINES{};

/// Every registered engine: the generated files in path order, each file's engines in the order
/// it lists them.
const std::vector<EngineEntry>& engines();

/// The order rules the engines' specs state, in this order: every non-floor engine before each
/// coverage floor of its direction; then each engine's ORDER_AFTER (engine order, then list
/// order); then the measured orders between registered engines of different families (some
/// with a graph condition: the depthwise backward-weights engines by layout). An ORDER_AFTER list
/// should name a whole OTHER_*_CONV_ENGINES array, which is in the order the provider's own rules
/// already keep.
const std::vector<EngineOrderRule>& engineOrderRules();

/// Registers every engine's symbols. Each engine commits on its own: one that fails to register
/// is logged and left out, and the others stay registered. @p scope is left empty.
void registerEngines(hipdnn_plugin_sdk::ingestor::SymbolScope<Handle>& scope);

/// Drops the jitkc object caches the engines load through. Tests only.
void resetModuleCaches();

} // namespace hip_kernel_provider::kernel_ingestor_engine::jitkc_conv

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_JITKC
