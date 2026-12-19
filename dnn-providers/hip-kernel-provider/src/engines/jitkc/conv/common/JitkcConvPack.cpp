// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_JITKC)

#include <exception>
#include <string>
#include <string_view>
#include <vector>

#include <hipdnn_plugin_sdk/PluginLogging.hpp>
#include <hipdnn_plugin_sdk/ingestor/SymbolScope.hpp>

#include "core/Handle.hpp"
#include "engines/jitkc/conv/common/JitkcConvEngineFiles.hpp"
#include "engines/jitkc/conv/common/JitkcConvRegistry.hpp"
#include "engines/kernel_ingestor_engine/JitkcEnginePacks.hpp"
#include "engines/kernel_ingestor_engine/JitkcFamilyPack.hpp"

/**
 * @file JitkcConvPack.cpp
 * @brief The `jitkc:conv` pack (hkp_engine.cmake in the family directory): every jitkc convolution
 *        engine, folded with jitkcFamilyPack() (docs/jitkc-engines.md, "Shared family code").
 *
 * One description per engine file (`<family>/JitkcConv<Stem>.cpp`, listed by the generated
 * JitkcConvEngines.inc): its engines' symbol registration, the shared module-cache reset and their
 * dispatch symbols. Within a file each engine registers into a scope of its own, so an engine whose
 * registration throws is logged and left out alone and its siblings stay. The family's order rules
 * (jitkc_conv::engineOrderRules(): coverage floors, each spec's ORDER_AFTER, the measured
 * cross-family orders) span files, so the last description carries them all, in that order, and
 * registers nothing.
 */
namespace hip_kernel_provider::kernel_ingestor_engine
{

namespace
{

using EngineFile = std::vector<jitkc_conv::EngineEntry> (*)();

/// The file's engines' dispatch symbols (`<engine name, ':' as '.'>.dispatch`, the names
/// registerEngine() gives them), kept for the process: the pack's string_views name them.
template <EngineFile File>
const std::vector<std::string>& dispatchSymbolsOf()
{
    static const std::vector<std::string> s_symbols = [] {
        std::vector<std::string> symbols;
        for(const auto& entry : File())
        {
            std::string symbol(entry.engine);
            for(auto& c : symbol)
            {
                c = c == ':' ? '.' : c;
            }
            symbols.push_back(symbol + ".dispatch");
        }
        return symbols;
    }();
    return s_symbols;
}

/// Registers each of the file's engines into a scope of its own; @p scope is left empty.
template <EngineFile File>
void registerFile(hipdnn_plugin_sdk::ingestor::SymbolScope<Handle>& /*scope*/)
{
    for(const auto& entry : File())
    {
        hipdnn_plugin_sdk::ingestor::SymbolScope<Handle> own;
        try
        {
            entry.registerSymbols(own);
            own.commit();
        }
        catch(const std::exception& error)
        {
            HIPDNN_PLUGIN_LOG_ERROR("ingestor: engine '"
                                    << entry.engine
                                    << "' failed to register its native symbols and is excluded: "
                                    << error.what());
        }
    }
}

template <EngineFile File>
JitkcEngineDescription describeFile()
{
    static const std::vector<jitkc_conv::EngineEntry> s_engines = File();
    JitkcEngineDescription description{s_engines.empty() ? std::string_view("jitkc:conv")
                                                         : s_engines.front().engine,
                                       &registerFile<File>,
                                       &jitkc_conv::resetModuleCaches,
                                       {},
                                       {}};
    for(const auto& symbol : dispatchSymbolsOf<File>())
    {
        description.dispatchSymbols.emplace_back(symbol);
    }
    return description;
}

void registerNothing(hipdnn_plugin_sdk::ingestor::SymbolScope<Handle>& /*scope*/) {}

JitkcEngineDescription describeOrderRules()
{
    return JitkcEngineDescription{
        "jitkc:conv", &registerNothing, nullptr, {}, jitkc_conv::engineOrderRules()};
}

} // namespace

// NOLINTBEGIN(bugprone-macro-parentheses)
#define HKP_JITKC_CONV_ENGINE_FILE(stem) &describeFile<&jitkc_conv::enginesOf##stem>,
JitkcEnginePack jitkcEnginePackConv()
{
    return jitkcFamilyPack<
#include "JitkcConvEngines.inc"
        &describeOrderRules>(HKP_JITKC_PACK_LABEL);
}
#undef HKP_JITKC_CONV_ENGINE_FILE
// NOLINTEND(bugprone-macro-parentheses)

} // namespace hip_kernel_provider::kernel_ingestor_engine

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_JITKC
