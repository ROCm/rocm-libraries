// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_JITKC)

#include "engines/jitkc/conv/common/JitkcConvPlan.hpp"

#include <algorithm>
#include <limits>
#include <optional>
#include <set>
#include <variant>

#include <hipdnn_plugin_sdk/ArchMatch.hpp>
#include <hipdnn_plugin_sdk/PluginException.hpp>
#include <nlohmann/json.hpp>

namespace hip_kernel_provider::kernel_ingestor_engine::jitkc_conv
{

ConvPlan singleLaunchPlan()
{
    ConvPlan plan;
    plan.launches.push_back(ConvLaunch{"main", {}, {}, {}, {}, {}});
    return plan;
}

std::optional<int64_t> WorkspaceLayout::offsetOf(const std::string& region) const
{
    for(const auto& [name, offset] : offsets)
    {
        if(name == region)
        {
            return offset;
        }
    }
    return std::nullopt;
}

std::optional<WorkspaceLayout> carveWorkspace(const std::vector<WorkspaceRegion>& regions,
                                              std::string* why)
{
    const auto fail = [why](std::string reason) -> std::optional<WorkspaceLayout> {
        if(why != nullptr)
        {
            *why = std::move(reason);
        }
        return std::nullopt;
    };
    constexpr int64_t MAX = std::numeric_limits<int64_t>::max();
    WorkspaceLayout layout;
    std::set<std::string> names;
    int64_t end = 0;
    for(const auto& region : regions)
    {
        if(region.name.empty())
        {
            return fail("a workspace region has no name");
        }
        if(!names.insert(region.name).second)
        {
            return fail("workspace region '" + region.name + "' is named twice");
        }
        if(region.bytes < 0)
        {
            return fail("workspace region '" + region.name + "' has a negative size");
        }
        // end is a multiple of the alignment, so the region starts there.
        layout.offsets.emplace_back(region.name, end);
        if(region.bytes > MAX - end - (WORKSPACE_ALIGNMENT - 1))
        {
            return fail("the workspace overflows int64 at region '" + region.name + "'");
        }
        const int64_t stop = end + region.bytes;
        end = (stop + WORKSPACE_ALIGNMENT - 1) / WORKSPACE_ALIGNMENT * WORKSPACE_ALIGNMENT;
    }
    layout.totalBytes = end;
    return layout;
}

int64_t workspaceCapBytes(const hipdnn_plugin_sdk::ingestor::DeviceProperties& device)
{
    const auto reported = device.totalGlobalMem;
    const int64_t memory
        = reported > 0 && reported <= static_cast<std::size_t>(std::numeric_limits<int64_t>::max())
              ? static_cast<int64_t>(reported)
              : FALLBACK_DEVICE_MEMORY_BYTES;
    return memory / 4;
}

std::vector<EpilogueLaunch> epilogueLaunchesOf(const ConvPlan& plan)
{
    if(!plan.epilogueLaunches.empty())
    {
        return plan.epilogueLaunches;
    }
    if(plan.epilogueLaunch.has_value())
    {
        return {EpilogueLaunch{*plan.epilogueLaunch, 0}};
    }
    return {EpilogueLaunch{plan.launches.empty() ? 0 : plan.launches.size() - 1, 0}};
}

size_t epilogueLaunchIndex(const ConvPlan& plan)
{
    return epilogueLaunchesOf(plan).front().launch;
}

std::array<std::optional<int64_t>, 3> launchGridOf(const ConvPlan& plan, size_t index)
{
    for(const auto& set : plan.launchGrids)
    {
        if(set.launch == index)
        {
            return set.grid;
        }
    }
    return {};
}

std::vector<LaunchEpilogue> launchEpilogues(const ConvPlan& plan,
                                            const ConvEpilogue& epilogue,
                                            const EpilogueHook& engineHook)
{
    std::vector<LaunchEpilogue> out(plan.launches.size());
    for(const auto& at : epilogueLaunchesOf(plan))
    {
        if(at.launch >= out.size())
        {
            continue;
        }
        auto& part = out[at.launch];
        part.hook = at.hook.value_or(engineHook);
        part.fusion = fusionRequest(epilogue, part.hook);
        part.applies = !part.fusion.empty();
        part.firstImage = part.applies ? at.firstImage : 0;
    }
    return out;
}

std::string overReportedLds(const hipdnn_plugin_sdk::ingestor::DeviceProperties& device,
                            int64_t staticLds,
                            int64_t dynamicLds)
{
    if(hipdnn_plugin_sdk::stripArchFeatures(device.gcnArchName) != "gfx1250"
       || device.sharedMemPerBlock == 0)
    {
        return {};
    }
    const int64_t need = staticLds + dynamicLds;
    if(need <= static_cast<int64_t>(device.sharedMemPerBlock))
    {
        return {};
    }
    return "the launch needs " + std::to_string(need)
           + " bytes of LDS a workgroup; the device reports "
           + std::to_string(device.sharedMemPerBlock);
}

int64_t resourceWorkgroupsPerUnit(const nlohmann::json& metadata,
                                  int64_t threads,
                                  const std::string& arch)
{
    // gfx90a / gfx942 / gfx950: 4 SIMDs a CU, 512 unified VGPRs a lane (granule 8), at most 8
    // waves a SIMD; LDS a CU: 64 KiB (gfx950: 160 KiB).
    int64_t ldsPerUnit = 0;
    if(arch == "gfx90a" || arch == "gfx942")
    {
        ldsPerUnit = int64_t{64} << 10;
    }
    else if(arch == "gfx950")
    {
        ldsPerUnit = int64_t{160} << 10;
    }
    if(ldsPerUnit == 0 || !metadata.is_object() || !metadata.contains("resources") || threads < 1)
    {
        return 0;
    }
    const auto& resources = metadata["resources"];
    const int64_t vgpr = resources.value("vgpr", int64_t{0});
    const int64_t lds = resources.value("lds_bytes", int64_t{0});
    const int64_t wave = resources.value("wavefront_size", int64_t{64});
    if(vgpr < 1 || wave < 1)
    {
        return 0;
    }
    constexpr int64_t SIMDS = 4;
    constexpr int64_t VGPRS = 512;
    constexpr int64_t GRANULE = 8;
    constexpr int64_t MAX_WAVES = 8;
    const int64_t allocated = (vgpr + GRANULE - 1) / GRANULE * GRANULE;
    const int64_t wavesPerSimd = std::min(MAX_WAVES, VGPRS / allocated);
    const int64_t wavesPerGroup = (threads + wave - 1) / wave;
    const int64_t byRegisters = wavesPerSimd * SIMDS / wavesPerGroup;
    const int64_t byLds = lds > 0 ? ldsPerUnit / lds : byRegisters;
    return std::max(int64_t{0}, std::min(byRegisters, byLds));
}

std::string checkPlan(const ConvPlan& plan, int64_t capBytes)
{
    if(plan.launches.empty())
    {
        return "the plan has no launch";
    }
    if(plan.epilogueLaunch.has_value())
    {
        if(!plan.epilogueLaunches.empty())
        {
            return "the plan sets both epilogueLaunch and epilogueLaunches";
        }
        if(*plan.epilogueLaunch >= plan.launches.size())
        {
            return "the plan's epilogue launch " + std::to_string(*plan.epilogueLaunch)
                   + " is past its " + std::to_string(plan.launches.size()) + " launches";
        }
    }
    std::vector<bool> named(plan.launches.size(), false);
    for(const auto& epilogue : plan.epilogueLaunches)
    {
        if(epilogue.launch >= plan.launches.size())
        {
            return "the plan's epilogue launch " + std::to_string(epilogue.launch) + " is past its "
                   + std::to_string(plan.launches.size()) + " launches";
        }
        if(named[epilogue.launch])
        {
            return "the plan names epilogue launch " + std::to_string(epilogue.launch) + " twice";
        }
        if(epilogue.firstImage < 0)
        {
            return "the plan's epilogue launch " + std::to_string(epilogue.launch)
                   + " starts at a negative image";
        }
        if(epilogue.hook.has_value())
        {
            const auto& hook = *epilogue.hook;
            const bool wellFormed = !hook.name.empty()
                                    && std::none_of(hook.coords.begin(),
                                                    hook.coords.end(),
                                                    [](const std::string& c) { return c.empty(); });
            if(!wellFormed || (hook.strideType != "i32" && hook.strideType != "i64"))
            {
                return "the plan's epilogue launch " + std::to_string(epilogue.launch)
                       + " names a hook without a name, with an unnamed coordinate or with a "
                         "stride type other than i32 or i64";
            }
        }
        named[epilogue.launch] = true;
    }
    std::vector<bool> gridded(plan.launches.size(), false);
    for(const auto& set : plan.launchGrids)
    {
        if(set.launch >= plan.launches.size())
        {
            return "the plan sets the grid of launch " + std::to_string(set.launch) + ", past its "
                   + std::to_string(plan.launches.size()) + " launches";
        }
        if(gridded[set.launch])
        {
            return "the plan sets the grid of launch " + std::to_string(set.launch) + " twice";
        }
        gridded[set.launch] = true;
        for(size_t axis = 0; axis < set.grid.size(); ++axis)
        {
            const auto& count = set.grid[axis];
            if(count.has_value() && (*count < 1 || *count > int64_t{0xffffffff}))
            {
                return "the plan sets a grid of " + std::to_string(*count)
                       + " workgroups along axis " + std::to_string(axis) + " of launch "
                       + std::to_string(set.launch) + " (1 to 2^32 - 1)";
            }
        }
    }
    std::string why;
    const auto layout = carveWorkspace(plan.workspace, &why);
    if(!layout.has_value())
    {
        return why;
    }
    if(layout->totalBytes > capBytes)
    {
        return "the plan needs " + std::to_string(layout->totalBytes)
               + " workspace bytes, over the cap of " + std::to_string(capBytes);
    }
    for(const auto& launch : plan.launches)
    {
        for(const auto& binding : launch.pointers)
        {
            if(binding.param.empty())
            {
                return "launch '" + launch.label + "' binds a pointer without a param name";
            }
            if(!binding.region.empty() && !layout->offsetOf(binding.region).has_value())
            {
                return "launch '" + launch.label + "' binds '" + binding.param
                       + "' to workspace region '" + binding.region + "', which the plan lacks";
            }
        }
    }
    return {};
}

namespace
{

/// A knob value from JSON (a shipped object's artifact knobs).
std::optional<hipdnn_plugin_sdk::ingestor::MetadataValue> metadataValue(const nlohmann::json& v)
{
    if(v.is_boolean())
    {
        return v.get<bool>();
    }
    if(v.is_number_integer())
    {
        return v.get<int64_t>();
    }
    if(v.is_number_float())
    {
        return v.get<double>();
    }
    if(v.is_string())
    {
        return v.get<std::string>();
    }
    return std::nullopt;
}

/// The UKD's own kernel with its knob vector overlaid by @p launch's knobs (launchDefinition).
hipdnn_plugin_sdk::ingestor::KernelDefinition
    overlaidDefinition(const hipdnn_plugin_sdk::ingestor::KernelDefinition& main,
                       const ConvLaunch& launch)
{
    using hipdnn_plugin_sdk::ingestor::KernelSourceKind;
    const auto fail = [&main](const std::string& why) {
        return hipdnn_plugin_sdk::HipdnnPluginException(
            HIPDNN_PLUGIN_STATUS_INVALID_VALUE,
            main.name + ": cannot overlay launch knobs: " + why);
    };
    const auto stringField = [&main](const char* name) -> const std::string* {
        const auto it = main.metadata.find(name);
        return it == main.metadata.end() ? nullptr : std::get_if<std::string>(&it->second);
    };
    hipdnn_plugin_sdk::ingestor::MetadataValues base;
    std::string descriptor;
    if(main.sources.empty() && main.source.kind == KernelSourceKind::JITKC)
    {
        descriptor = main.source.sourceFile;
        if(!main.source.knobs.empty())
        {
            base = main.source.knobs;
        }
        else
        {
            for(const auto& [name, value] : main.metadata)
            {
                if(name.rfind("jitkc_", 0) != 0)
                {
                    base.emplace(name, value);
                }
            }
        }
    }
    else if(main.sources.empty() && main.source.kind == KernelSourceKind::KPACK
            && stringField("jitkc_descriptor") != nullptr
            && stringField("jitkc_artifact") != nullptr)
    {
        descriptor = *stringField("jitkc_descriptor");
        const auto artifact = nlohmann::json::parse(*stringField("jitkc_artifact"), nullptr, false);
        if(!artifact.is_object() || !artifact.contains("knobs") || !artifact["knobs"].is_object())
        {
            throw fail("its jitkc_artifact carries no knob vector");
        }
        for(auto it = artifact["knobs"].begin(); it != artifact["knobs"].end(); ++it)
        {
            const auto value = metadataValue(it.value());
            if(!value.has_value())
            {
                throw fail("knob '" + it.key() + "' of its jitkc_artifact is not a scalar");
            }
            base.emplace(it.key(), *value);
        }
    }
    else
    {
        throw fail("it is not a single-launch jitkc kernel");
    }
    if(descriptor.empty())
    {
        throw fail("it names no jitkc descriptor");
    }
    for(const auto& [name, value] : launch.knobs)
    {
        base[name] = value;
    }
    hipdnn_plugin_sdk::ingestor::KernelDefinition overlaid;
    overlaid.kernelId = main.kernelId;
    overlaid.packId = main.packId;
    overlaid.dispatchId = main.dispatchId;
    overlaid.arch = main.arch;
    overlaid.originDirectory = main.originDirectory;
    overlaid.treeRoot = main.treeRoot;
    overlaid.name = main.name + "+" + launch.label;
    overlaid.source.kind = KernelSourceKind::JITKC;
    overlaid.source.sourceFile = descriptor;
    overlaid.source.knobs = base;
    for(const auto& [name, value] : main.metadata)
    {
        if(name != "jitkc_artifact" && name != "jitkc_descriptor")
        {
            overlaid.metadata.emplace(name, value);
        }
    }
    return overlaid;
}

} // namespace

hipdnn_plugin_sdk::ingestor::KernelDefinition
    launchDefinition(const hipdnn_plugin_sdk::ingestor::KernelDefinition& main,
                     const ConvLaunch& launch)
{
    if(launch.auxiliary.empty())
    {
        return launch.knobs.empty() ? main : overlaidDefinition(main, launch);
    }
    const auto field = main.metadata.find(AUXILIARIES_FIELD);
    const auto* text
        = field == main.metadata.end() ? nullptr : std::get_if<std::string>(&field->second);
    const auto paths
        = text == nullptr ? nlohmann::json() : nlohmann::json::parse(*text, nullptr, false);
    if(!paths.is_object() || !paths.contains(launch.auxiliary)
       || !paths.at(launch.auxiliary).is_string())
    {
        throw hipdnn_plugin_sdk::HipdnnPluginException(HIPDNN_PLUGIN_STATUS_INVALID_VALUE,
                                                       main.name + " names no auxiliary kernel '"
                                                           + launch.auxiliary + "' in "
                                                           + AUXILIARIES_FIELD);
    }
    hipdnn_plugin_sdk::ingestor::KernelDefinition aux;
    aux.kernelId = main.kernelId;
    aux.packId = main.packId;
    aux.dispatchId = main.dispatchId;
    aux.arch = main.arch;
    aux.originDirectory = main.originDirectory;
    aux.treeRoot = main.treeRoot;
    aux.name = main.name + "+" + launch.label;
    aux.source.kind = hipdnn_plugin_sdk::ingestor::KernelSourceKind::JITKC;
    aux.source.sourceFile = paths.at(launch.auxiliary).get<std::string>();
    aux.source.knobs = launch.knobs;
    aux.metadata = launch.knobs;
    return aux;
}

} // namespace hip_kernel_provider::kernel_ingestor_engine::jitkc_conv

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_JITKC
