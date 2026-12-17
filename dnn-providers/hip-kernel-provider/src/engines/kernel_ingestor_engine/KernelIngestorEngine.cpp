// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include "engines/kernel_ingestor_engine/KernelIngestorEngine.hpp"

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <algorithm>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include <hipdnn_data_sdk/utilities/EngineNames.hpp>
#include <hipdnn_data_sdk/utilities/PlatformUtils.hpp>
#include <hipdnn_plugin_sdk/BehaviorNote.h>
#include <hipdnn_plugin_sdk/PluginLogging.hpp>
#include <hipdnn_plugin_sdk/heuristics/FeatureSemantics.hpp>
#include <hipdnn_plugin_sdk/ingestor/DescriptorLoader.hpp>
#include <hipdnn_plugin_sdk/ingestor/MakeEngine.hpp>
#include <hipdnn_plugin_sdk/ingestor/NativeRegistry.hpp>
#include <hipdnn_plugin_sdk/ingestor/SymbolScope.hpp>

#include "engines/kernel_ingestor_engine/HandleDeviceResolver.hpp"
#include "engines/kernel_ingestor_engine/IngestorPacks.hpp"
#include "engines/kernel_ingestor_engine/SlottedDispatchSerialization.hpp"
#include "engines/kernel_ingestor_engine/serialization/SerializableSourceKind.hpp"

namespace hip_kernel_provider::kernel_ingestor_engine
{

namespace
{

/// descriptorSearchDirectory() given the already-read HIPDNN_DESCRIPTOR_DIR, so one
/// discovery reads (and warns about) the environment once.
std::filesystem::path providerDescriptorTree(std::filesystem::path replacement)
{
    // 1. HIPDNN_DESCRIPTOR_DIR. The SDK reader already drops a value that is not a real
    //    directory (stale build paths are common), so empty means fall through.
    if(!replacement.empty())
    {
        return replacement;
    }

    // 2. Where this plugin was actually loaded from.
    //    Measuring from the loaded module is correct wherever it lands. Keyed on a
    //    function's own address rather than a symbol name, since a name lookup can resolve
    //    to a different module when every provider exports the same plugin entry points.
    try
    {
        const auto candidate = hipdnn_data_sdk::utilities::getLoadedLibraryDirectoryForAddress(
                                   reinterpret_cast<const void*>(&descriptorSearchDirectory))
                               / HIPKERNELPROVIDER_DESCRIPTOR_SUBDIR;
        std::error_code notFound;
        if(std::filesystem::is_directory(candidate, notFound))
        {
            return candidate;
        }
    }
    catch(const std::runtime_error& error)
    {
        // No module to measure from -- this TU linked straight into an executable, as in
        // the static test binaries. Not fatal, step 3 still answers; logged because on a
        // real install it would mean the relocatable path had silently stopped working.
        HIPDNN_PLUGIN_LOG_INFO("ingestor: no module-relative descriptor directory ("
                               << error.what() << "); using the configure-time path");
    }

    // 3. The configure-time prefix. Right for an install that never moved.
    return HIPKERNELPROVIDER_DESCRIPTOR_INSTALL_DIR;
}

} // namespace

std::filesystem::path descriptorSearchDirectory()
{
    return providerDescriptorTree(
        hipdnn_plugin_sdk::ingestor::environmentDescriptorRoots().replacement);
}

std::vector<std::filesystem::path> descriptorSearchDirectories()
{
    auto environment = hipdnn_plugin_sdk::ingestor::environmentDescriptorRoots();

    std::vector<std::filesystem::path> roots;
    roots.reserve(1 + environment.additional.size());
    roots.push_back(providerDescriptorTree(std::move(environment.replacement)));

    // Additive, where HIPDNN_DESCRIPTOR_DIR above replaces: this is where descriptors are
    // dropped in beside a shipped install rather than instead of it.
    for(auto& additional : environment.additional)
    {
        roots.push_back(std::move(additional));
    }

    return roots;
}

namespace
{

/// One SymbolScope per pack; a throwing pack rolls back and is skipped so its duplicate
/// symbol can't unregister the others. Runs under call_once, not static init, so the throw
/// is catchable instead of terminating the process during dlopen().
void registerNativeIngestorSymbolsOnce()
{
    for(const auto& pack : ingestorPacks())
    {
        hipdnn_plugin_sdk::ingestor::SymbolScope<Handle> scope;
        try
        {
            pack.registerSymbols(scope);
            scope.commit();
        }
        catch(const std::exception& error)
        {
            HIPDNN_PLUGIN_LOG_ERROR("ingestor: pack '"
                                    << pack.label
                                    << "' failed to register its native symbols and is excluded: "
                                    << error.what());
        }
    }
}

} // namespace

const HandleDeviceResolver& deviceResolver()
{
    static const HandleDeviceResolver s_deviceResolver;
    return s_deviceResolver;
}

void registerNativeIngestorSymbols()
{
    static std::once_flag s_registered;
    std::call_once(s_registered, registerNativeIngestorSymbolsOnce);
}

const hipdnn_plugin_sdk::ingestor::DescriptorCatalog& descriptorCatalog()
{
    // Memoized: descriptor engines and opaque engines' declared L1 models read the same
    // trees; one parse keeps them from disagreeing.
    static const hipdnn_plugin_sdk::ingestor::DescriptorCatalog s_catalog
        = hipdnn_plugin_sdk::ingestor::loadDescriptorCatalog(descriptorSearchDirectories());

    return s_catalog;
}

namespace
{

using SharedState = hipdnn_plugin_sdk::ingestor::KernelIngestorSharedState<Handle>;

/// The immutable state validation built for the set that has @p engineId. Carries the id
/// itself, so a lookup never relies on a position in another vector.
struct SharedStateSlot
{
    hipdnn_plugin_sdk::ingestor::DescriptorId engineId;
    std::shared_ptr<const SharedState> state;
};

/// What one validation of descriptorCatalog() produced.
struct Scan
{
    std::vector<hipdnn_plugin_sdk::ingestor::DescriptorSet> sets;
    std::vector<SharedStateSlot> slots;
};

/// Validates descriptorCatalog(), splitting each validated set from the shared state
/// validation built for it. Discovery and rediscoverSharedStatesForTesting() both scan
/// through here.
Scan scanDescriptorSets()
{
    // Register before scanning: validation checks each descriptor's symbol against the
    // registry, so an unregistered pack drops its descriptors here instead of throwing at
    // first use.
    registerNativeIngestorSymbols();
    auto validated
        = hipdnn_plugin_sdk::ingestor::loadValidatedDescriptorSets<Handle>(descriptorCatalog());

    Scan scan;
    scan.sets.reserve(validated.size());
    scan.slots.reserve(validated.size());
    for(auto& entry : validated)
    {
        // Only the immutable state is kept; the manager validation wrapped around it is
        // dropped here, so no engine inherits caches another code path could have touched.
        scan.slots.push_back({entry.set.engine.id, entry.stateManager->sharedState()});
        scan.sets.push_back(std::move(entry.set));
    }
    return scan;
}

/// What discovery produced: the sets, and the shared state validation built for each.
struct Discovery
{
    Discovery()
    {
        auto scan = scanDescriptorSets();
        sets = std::move(scan.sets);
        slots = std::move(scan.slots);
    }

    std::vector<hipdnn_plugin_sdk::ingestor::DescriptorSet> sets;
    /// Guarded by slotsMutex: rediscoverSharedStatesForTesting() replaces it.
    std::vector<SharedStateSlot> slots;
    std::mutex slotsMutex;
};

Discovery& discovery()
{
    // Memoized: Container's static engine-id enumeration and its constructor both call
    // this and must agree on what shipped. Also what makes the descriptor tree load once
    // per process rather than once per Container.
    static Discovery s_discovery;
    return s_discovery;
}

} // namespace

const std::vector<hipdnn_plugin_sdk::ingestor::DescriptorSet>& discoverDescriptorSets()
{
    return discovery().sets;
}

std::shared_ptr<const SharedState>
    discoveredSharedState(const hipdnn_plugin_sdk::ingestor::DescriptorId& engineId)
{
    auto& found = discovery();
    const std::lock_guard<std::mutex> guard(found.slotsMutex);
    for(const auto& slot : found.slots)
    {
        if(slot.engineId == engineId)
        {
            return slot.state;
        }
    }
    return nullptr;
}

void rediscoverSharedStatesForTesting()
{
    auto& found = discovery();
    auto rescan = scanDescriptorSets();
    // A rescan that finds different engines than discovery retained would hand a state
    // built from other descriptors to an engine of a retained set.
    const auto sameEngine
        = [](const auto& lhs, const auto& rhs) { return lhs.engine.id == rhs.engine.id; };
    if(!std::equal(rescan.sets.begin(),
                   rescan.sets.end(),
                   found.sets.begin(),
                   found.sets.end(),
                   sameEngine))
    {
        throw std::logic_error("ingestor: rediscovery found different descriptor sets than "
                               "discovery retained; the shared states are unchanged");
    }
    const std::lock_guard<std::mutex> guard(found.slotsMutex);
    found.slots = std::move(rescan.slots);
}

namespace
{

/// The packs of an unslotted engine, and the packs of every slot of a slotted one.
std::vector<const std::vector<hipdnn_plugin_sdk::ingestor::KernelDescriptorPack>*>
    packGroups(const hipdnn_plugin_sdk::ingestor::DescriptorSet& set)
{
    std::vector<const std::vector<hipdnn_plugin_sdk::ingestor::KernelDescriptorPack>*> groups;
    groups.push_back(&set.packs);
    for(const auto& slot : set.slots)
    {
        groups.push_back(&slot.packs);
    }
    return groups;
}

} // namespace

bool supportsExecutionPlanSerialization(const hipdnn_plugin_sdk::ingestor::DescriptorSet& set)
{
    namespace sdk = hipdnn_plugin_sdk::ingestor;
    registerNativeIngestorSymbols();

    const auto isSerializable = [](const sdk::KernelSource& source) {
        return serialization::isSerializableSourceKind(source.kind);
    };
    const auto supportsPacks = [&](const auto& packs, const std::string_view* graphAwareSlot) {
        bool hasKernel = false;
        for(const auto& pack : packs)
        {
            if(pack.kernels.empty())
            {
                continue;
            }
            const auto dispatch = std::find_if(
                set.dispatches.begin(), set.dispatches.end(), [&pack](const auto& candidate) {
                    return candidate.id == pack.dispatchId;
                });
            const auto* handler
                = dispatch == set.dispatches.end()
                      ? nullptr
                      : sdk::DispatchRegistry<Handle>::tryResolve(dispatch->dispatchSymbol);
            if(graphAwareSlot != nullptr)
            {
                const auto* slotHandler
                    = dynamic_cast<const ISlottedDispatchSerialization*>(handler);
                if(slotHandler == nullptr || slotHandler->savedSlotName() != *graphAwareSlot)
                {
                    return false;
                }
            }
            else if(handler == nullptr || !handler->supportsSaving())
            {
                return false;
            }

            for(const auto& kernel : pack.kernels)
            {
                if(!sdk::allLaunchSources(kernel, isSerializable)
                   || (graphAwareSlot == nullptr && !kernel.sources.empty()
                       && !handler->supportsSavingAllLaunches()))
                {
                    return false;
                }
                hasKernel = true;
            }
        }
        return hasKernel;
    };

    if(set.slots.empty())
    {
        return supportsPacks(set.packs, nullptr);
    }

    // Any slotted engine whose declared slots all use ISlottedDispatchSerialization handlers
    // matching their slot names is eligible for kind 3 serialization. Otherwise every slot must
    // support the generic multi-kernel format (kind 2).
    if(std::all_of(set.slots.begin(), set.slots.end(), [&](const auto& slot) {
           if(slot.name.empty())
           {
               return false;
           }
           const std::string_view name = slot.name;
           return supportsPacks(slot.packs, &name);
       }))
    {
        return true;
    }
    return std::all_of(set.slots.begin(), set.slots.end(), [&](const auto& slot) {
        return supportsPacks(slot.packs, nullptr);
    });
}

namespace
{

bool usesGraphAwareSlotSerialization(const hipdnn_plugin_sdk::ingestor::DescriptorSet& set)
{
    namespace sdk = hipdnn_plugin_sdk::ingestor;
    if(set.slots.empty())
    {
        return false;
    }
    registerNativeIngestorSymbols();
    const auto isSerializable = [](const sdk::KernelSource& source) {
        return serialization::isSerializableSourceKind(source.kind);
    };
    return std::all_of(set.slots.begin(), set.slots.end(), [&](const auto& slot) {
        if(slot.name.empty())
        {
            return false;
        }
        bool hasKernel = false;
        for(const auto& pack : slot.packs)
        {
            if(pack.kernels.empty())
            {
                continue;
            }
            const auto dispatch = std::find_if(
                set.dispatches.begin(), set.dispatches.end(), [&pack](const auto& candidate) {
                    return candidate.id == pack.dispatchId;
                });
            const auto* handler
                = dispatch == set.dispatches.end()
                      ? nullptr
                      : sdk::DispatchRegistry<Handle>::tryResolve(dispatch->dispatchSymbol);
            const auto* slotHandler = dynamic_cast<const ISlottedDispatchSerialization*>(handler);
            if(slotHandler == nullptr || slotHandler->savedSlotName() != slot.name)
            {
                return false;
            }
            for(const auto& kernel : pack.kernels)
            {
                if(!sdk::allLaunchSources(kernel, isSerializable))
                {
                    return false;
                }
                hasKernel = true;
            }
        }
        return hasKernel;
    });
}

} // namespace

hipdnn_plugin_sdk::ingestor::EngineDescriptor
    engineWithComputedBehaviorNotes(const hipdnn_plugin_sdk::ingestor::DescriptorSet& set)
{
    constexpr auto SERIALIZATION_NOTE
        = static_cast<int32_t>(HIPDNN_BEHAVIOR_NOTE_SUPPORTS_EXECUTION_PLAN_SERIALIZATION);

    auto engine = set.engine;
    auto& notes = engine.behaviorNotes;
    if(supportsExecutionPlanSerialization(set)
       && std::find(notes.begin(), notes.end(), SERIALIZATION_NOTE) == notes.end())
    {
        notes.push_back(SERIALIZATION_NOTE);
    }
    engine.retainGraphForSlotSerialization = usesGraphAwareSlotSerialization(set);
    return engine;
}

hipdnn_plugin_sdk::ingestor::DescriptorSet
    withComputedBehaviorNotes(hipdnn_plugin_sdk::ingestor::DescriptorSet set)
{
    set.engine = engineWithComputedBehaviorNotes(set);
    return set;
}

std::optional<EngineRevisions>
    engineRevisions(const hipdnn_plugin_sdk::ingestor::DescriptorSet& set)
{
    namespace ingestor = hipdnn_plugin_sdk::ingestor;

    if(!ingestor::engineContentIdentified(set))
    {
        return std::nullopt;
    }

    // engineCodegenRevision digests each launch's sha256, which only a kpack entry records.
    const auto isRecordedCodeObject = [](const ingestor::KernelSource& source) {
        return source.kind == ingestor::KernelSourceKind::KPACK && !source.sha256.empty();
    };
    for(const auto* packs : packGroups(set))
    {
        for(const auto& pack : *packs)
        {
            for(const auto& kernel : pack.kernels)
            {
                if(!ingestor::allLaunchSources(kernel, isRecordedCodeObject))
                {
                    return std::nullopt;
                }
            }
        }
    }

    bool usesPublishedFeatures = false;
    std::vector<std::string> awaitingIds;
    const auto inspectRanker = [&](const ingestor::HeuristicDescriptor& descriptor) {
        if(!descriptor.featuresSignature.empty())
        {
            usesPublishedFeatures = true;
        }
        if(!descriptor.modelArtifactPath.empty())
        {
            const auto resolved = std::filesystem::path(descriptor.modelArtifactPath).is_absolute()
                                      ? std::filesystem::path(descriptor.modelArtifactPath)
                                      : descriptor.baseDir / descriptor.modelArtifactPath;
            std::error_code error;
            if(!std::filesystem::exists(resolved, error) || error)
            {
                awaitingIds.push_back(ingestor::toString(descriptor.id));
            }
        }
    };
    const auto inspectScope = [&](const auto& byMetric, const auto& fallback) {
        for(const auto& [metric, byArch] : byMetric)
        {
            for(const auto& [arch, descriptor] : byArch)
            {
                inspectRanker(descriptor);
            }
        }
        if(fallback)
        {
            inspectRanker(*fallback);
        }
    };
    inspectScope(set.heuristicsByMetric, set.heuristic);
    for(const auto& slot : set.slots)
    {
        inspectScope(slot.heuristicsByMetric, slot.heuristic);
    }
    std::sort(awaitingIds.begin(), awaitingIds.end());
    awaitingIds.erase(std::unique(awaitingIds.begin(), awaitingIds.end()), awaitingIds.end());

    try
    {
        auto selector = ingestor::engineSelectorRevision(set);
        if(usesPublishedFeatures)
        {
            selector += ";fsr="
                        + std::to_string(hipdnn_plugin_sdk::heuristics::FEATURE_SEMANTICS_REVISION);
        }
        if(!awaitingIds.empty())
        {
            std::string joined;
            for(const auto& id : awaitingIds)
            {
                joined.append(id).push_back(',');
            }
            selector += ";awaiting=" + hipdnn_data_sdk::utilities::sha256Hex(joined);
        }
        return EngineRevisions{std::move(selector), ingestor::engineCodegenRevision(set)};
    }
    catch(const std::exception& error)
    {
        // A descriptor value with no selector code; makeEngine refuses the same set.
        HIPDNN_PLUGIN_LOG_ERROR("ingestor: engine '" << set.engine.name
                                                     << "' reports no revisions: " << error.what());
        return std::nullopt;
    }
}

} // namespace hip_kernel_provider::kernel_ingestor_engine

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
