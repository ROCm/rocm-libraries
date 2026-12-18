// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_JITKC)

#include "engines/jitkc/conv/common/JitkcConvRegistry.hpp"

#include <exception>
#include <optional>
#include <string_view>
#include <utility>

#include <hipdnn_plugin_sdk/PluginLogging.hpp>

#include "engines/jitkc/conv/common/JitkcConvEngineFiles.hpp"
#include "engines/jitkc/conv/depthwise/JitkcConvDepthwise.hpp"
#include "engines/kernel_ingestor_engine/JitkcKernelCode.hpp"

/**
 * @file JitkcConvRegistry.cpp
 * @brief The `jitkc:conv` pack: the engines of the generated JitkcConvEngines.inc (one line
 *        per `src/engines/jitkc/conv/<family>/JitkcConv<Stem>.cpp`, written by CMake in the build tree).
 */
namespace hip_kernel_provider::kernel_ingestor_engine::jitkc_conv
{

namespace
{

using hipdnn_flatbuffers_sdk::flatbuffer_utilities::IGraph;

/// The layout of a depthwise backward-weights graph (groups = C, K a multiple of C, packed), else
/// nullopt.
std::optional<DepthwiseLayout> depthwiseWrwLayout(const IGraph& graph)
{
    static const hipdnn_plugin_sdk::ingestor::DeviceProperties s_noDevice{};
    const hipdnn_plugin_sdk::ingestor::MatchContext context{
        graph, hipdnn_plugin_sdk::ingestor::NO_DEVICE, s_noDevice};
    const auto problem = parseConvProblem(context, ConvDirection::BACKWARD_WEIGHTS);
    if(!problem.has_value() || problem->c < 1 || problem->groups != problem->c
       || problem->k % problem->c != 0)
    {
        return std::nullopt;
    }
    return depthwiseLayoutOf(*problem);
}

bool channelsFirstDepthwiseWrw(const IGraph& graph)
{
    return depthwiseWrwLayout(graph) == DepthwiseLayout::CHANNELS_FIRST;
}

bool channelsLastDepthwiseWrw(const IGraph& graph)
{
    return depthwiseWrwLayout(graph) == DepthwiseLayout::CHANNELS_LAST;
}

/// Measured orders between registered engines of different families (applied after the specs'
/// rules). Depthwise backward weights (gfx942, internal real-model corpus, every hipDNN wrw engine
/// autotuned): on channels-first graphs the group VALU engine wins every graph it admits and the
/// depthwise VALU engine the rest; on channels-last graphs the depthwise VALU engine wins (the
/// group VALU engine wins 2 of 53); conv_wrw wins none and declines channels-last depthwise. Either
/// fixed order of the two VALU engines makes one layout's default pick 2 to 5 times slower, so
/// their order follows the layout. The depthwise VALU engine admits only depthwise graphs, so its
/// rule against conv_wrw needs no condition; the group VALU engine admits every grouped graph, so
/// its rules hold for depthwise only.
const std::vector<EngineOrderRule>& measuredOrderRules()
{
    static const std::vector<EngineOrderRule> s_rules{
        {"jitkc:conv_depthwise_valu_wrw", "jitkc:conv_wrw"},
        {"jitkc:conv_group_valu_wrw", "jitkc:conv_wrw", channelsFirstDepthwiseWrw},
        {"jitkc:conv_group_valu_wrw", "jitkc:conv_depthwise_valu_wrw", channelsFirstDepthwiseWrw},
        {"jitkc:conv_depthwise_valu_wrw", "jitkc:conv_group_valu_wrw", channelsLastDepthwiseWrw},
    };
    return s_rules;
}

} // namespace

const std::vector<EngineEntry>& engines()
{
    static const std::vector<EngineEntry> s_engines = [] {
        std::vector<EngineEntry> all;
        const auto append = [&all](std::vector<EngineEntry> file) {
            for(auto& entry : file)
            {
                all.push_back(std::move(entry));
            }
        };
// NOLINTBEGIN(bugprone-macro-parentheses)
#define HKP_JITKC_CONV_ENGINE_FILE(stem) append(enginesOf##stem());
#include "JitkcConvEngines.inc"
#undef HKP_JITKC_CONV_ENGINE_FILE
        // NOLINTEND(bugprone-macro-parentheses)
        return all;
    }();
    return s_engines;
}

const std::vector<EngineOrderRule>& engineOrderRules()
{
    static const std::vector<EngineOrderRule> s_rules = [] {
        // Floors first: a rule only moves its preferred engine ahead, so the ORDER_AFTER rules
        // after them cannot undo a floor rule, and the floor rules cannot move a registered
        // engine ahead of an engine its ORDER_AFTER names.
        std::vector<EngineOrderRule> rules;
        for(const auto& floor : engines())
        {
            if(!floor.coverageFloor)
            {
                continue;
            }
            for(const auto& entry : engines())
            {
                if(!entry.coverageFloor && entry.direction == floor.direction)
                {
                    rules.push_back(EngineOrderRule{entry.engine, floor.engine});
                }
            }
        }
        for(const auto& entry : engines())
        {
            for(const auto other : entry.orderAfter)
            {
                rules.push_back(EngineOrderRule{other, entry.engine});
            }
        }
        // A measured order between two registered engines, when both are in this build.
        const auto registered = [](std::string_view name) {
            for(const auto& entry : engines())
            {
                if(entry.engine == name)
                {
                    return true;
                }
            }
            return false;
        };
        for(const auto& rule : measuredOrderRules())
        {
            if(registered(rule.preferred) && registered(rule.other))
            {
                rules.push_back(rule);
            }
        }
        return rules;
    }();
    return s_rules;
}

void registerEngines(hipdnn_plugin_sdk::ingestor::SymbolScope<Handle>& /*scope*/)
{
    for(const auto& entry : engines())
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

void resetModuleCaches()
{
    resetJitkcPrebuiltCaches();
}

} // namespace hip_kernel_provider::kernel_ingestor_engine::jitkc_conv

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_JITKC
