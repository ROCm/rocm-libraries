// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_JITKC)

#include <string_view>
#include <vector>

#include "engines/kernel_ingestor_engine/IngestorPacks.hpp"

/**
 * @file JitkcEnginePacks.hpp
 * @brief The jitkc engines' packs, registered by their own files (docs/jitkc-engines.md).
 *
 * Each pack is declared by hkp_jitkc_pack(PACK <Pack> SOURCES ...) in an engine's
 * hkp_engine.cmake (cmake/HkpJitkcAot.cmake), and one of its sources defines, inside this
 * namespace and on a line of its own,
 *
 *     JitkcEnginePack jitkcEnginePack<Pack>()
 *
 * CMake generates JitkcEnginePacks.inc in the build tree, one
 * `HKP_JITKC_ENGINE_PACK(<Pack>, "<label>")` line per pack in label order; jitkcEnginePacks()
 * reads it. The label is derived from the pack name (jitkc:<pack lower-cased>, or test:<name>
 * for a test-only pack Test<Name>) and reaches the pack's sources as HKP_JITKC_PACK_LABEL; a
 * family pack builds itself with jitkcFamilyPack() (JitkcFamilyPack.hpp). Nothing is checked
 * in, so adding an engine edits no shared file. jitkc ships no engine: a build with no
 * hkp_engine.cmake has no pack here.
 */
namespace hip_kernel_provider::kernel_ingestor_engine
{

/// One pack of jitkc engines as the provider sees it. Every string_view names static storage
/// (a literal).
struct JitkcEnginePack
{
    /// The pack's row in ingestorPacks(): label, symbol registration and module-cache reset
    /// (resetJitkcPrebuiltCaches() for a pack that loads through the jitkc adapter).
    IngestorPack pack;
    /// Every dispatch symbol the pack registers, one per engine; the dispatch-handler census
    /// (TestKernelIngestorEngine) probes each.
    std::vector<std::string_view> dispatchSymbols;
    /// The order rules the pack's engines state (EngineOrderRule): a jitkc engine ranks after
    /// every shipped engine it overlaps until measurements justify otherwise.
    std::vector<EngineOrderRule> orderRules;
};

#define HKP_JITKC_ENGINE_PACK(pack, label) JitkcEnginePack jitkcEnginePack##pack();
#include "JitkcEnginePacks.inc"
#undef HKP_JITKC_ENGINE_PACK

/// Every jitkc pack of this build, in label order.
const std::vector<JitkcEnginePack>& jitkcEnginePacks();

} // namespace hip_kernel_provider::kernel_ingestor_engine

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_JITKC
