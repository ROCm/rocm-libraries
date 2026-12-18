// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_JITKC)

#include <algorithm>
#include <exception>
#include <initializer_list>
#include <string_view>
#include <vector>

#include <hipdnn_plugin_sdk/PluginLogging.hpp>
#include <hipdnn_plugin_sdk/ingestor/SymbolScope.hpp>

#include "core/Handle.hpp"
#include "engines/kernel_ingestor_engine/IngestorPacks.hpp"
#include "engines/kernel_ingestor_engine/JitkcEnginePacks.hpp"

/**
 * @file JitkcFamilyPack.hpp
 * @brief One JitkcEnginePack built from a family's per-engine descriptions
 *        (docs/jitkc-engines.md, "Shared family code").
 *
 * A family pack's source defines its pack function as
 *
 *     JitkcEnginePack jitkcEnginePackNorm()
 *     {
 *         return jitkcFamilyPack<&jitkcRmsNormEngine, &jitkcLayerNormEngine>(HKP_JITKC_PACK_LABEL);
 *     }
 *
 * where each engine's file defines a `JitkcEngineDescription (*)()` and HKP_JITKC_PACK_LABEL is
 * the label hkp_jitkc_pack() derives for the pack.
 *
 * Failure semantics: each engine registers into a SymbolScope of its own, in the listed order.
 * An engine whose description or registration throws is rolled back alone and logged; its
 * siblings stay registered, and the pack's registerSymbols never throws. The failed engine's
 * descriptors then name unregistered symbols, so it serves nothing, the same as a failed pack.
 * A symbol therefore belongs to one engine: two engines registering one symbol make the second
 * fail.
 */
namespace hip_kernel_provider::kernel_ingestor_engine
{

/// One engine of a family pack. Every string_view names static storage (a literal).
struct JitkcEngineDescription
{
    /// The engine's name (`jitkc:<name>`), for the failure log.
    std::string_view engine;
    /// Registers the symbols this engine's descriptors name; may throw.
    void (*registerSymbols)(hipdnn_plugin_sdk::ingestor::SymbolScope<Handle>& scope);
    /// Drops its cached kpack modules (resetJitkcPrebuiltCaches for an engine that loads through
    /// the jitkc adapter), or null.
    void (*resetModuleCache)();
    /// Its dispatch symbols.
    std::vector<std::string_view> dispatchSymbols;
    /// Its order rules (EngineOrderRule).
    std::vector<EngineOrderRule> orderRules;
};

using JitkcEngineDescriber = JitkcEngineDescription (*)();

namespace detail
{

inline void registerJitkcFamilyEngine(JitkcEngineDescriber describe)
{
    std::string_view engine = "(description failed)";
    try
    {
        const JitkcEngineDescription description = describe();
        engine = description.engine;
        hipdnn_plugin_sdk::ingestor::SymbolScope<Handle> scope;
        description.registerSymbols(scope);
        scope.commit();
    }
    catch(const std::exception& error)
    {
        HIPDNN_PLUGIN_LOG_ERROR("ingestor: jitkc engine '"
                                << engine
                                << "' failed to register its native symbols and is excluded; "
                                   "the rest of its family pack stays: "
                                << error.what());
    }
}

/// Each engine commits its own scope, so the pack's scope stays empty: it has nothing to undo.
template <JitkcEngineDescriber... Engines>
void registerJitkcFamilySymbols(hipdnn_plugin_sdk::ingestor::SymbolScope<Handle>& /*scope*/)
{
    (registerJitkcFamilyEngine(Engines), ...);
}

/// Calls each distinct non-null reset once (engines usually share resetJitkcPrebuiltCaches).
template <JitkcEngineDescriber... Engines>
void resetJitkcFamilyModuleCaches()
{
    std::vector<void (*)()> called;
    for(const JitkcEngineDescriber describe : {Engines...})
    {
        const auto reset = describe().resetModuleCache;
        if(reset != nullptr && std::find(called.begin(), called.end(), reset) == called.end())
        {
            called.push_back(reset);
            reset();
        }
    }
}

} // namespace detail

/// The pack of the engines @p Engines, labelled @p label (pass HKP_JITKC_PACK_LABEL): their
/// dispatch symbols and order rules concatenated in the listed order, a registerSymbols that
/// registers every engine in that order (see the file comment for failure semantics), and a
/// resetModuleCache that runs every engine's reset, null when no engine has one.
template <JitkcEngineDescriber... Engines>
JitkcEnginePack jitkcFamilyPack(std::string_view label)
{
    static_assert(sizeof...(Engines) > 0, "a family pack has at least one engine");
    JitkcEnginePack pack;
    bool anyReset = false;
    for(const JitkcEngineDescriber describe : {Engines...})
    {
        const JitkcEngineDescription description = describe();
        pack.dispatchSymbols.insert(pack.dispatchSymbols.end(),
                                    description.dispatchSymbols.begin(),
                                    description.dispatchSymbols.end());
        pack.orderRules.insert(
            pack.orderRules.end(), description.orderRules.begin(), description.orderRules.end());
        anyReset = anyReset || description.resetModuleCache != nullptr;
    }
    pack.pack
        = IngestorPack{label,
                       &detail::registerJitkcFamilySymbols<Engines...>,
                       anyReset ? &detail::resetJitkcFamilyModuleCaches<Engines...> : nullptr};
    return pack;
}

} // namespace hip_kernel_provider::kernel_ingestor_engine

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_JITKC
