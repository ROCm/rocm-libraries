// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include "engines/kernel_ingestor_engine/KernelIngestorEngine.hpp"

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#include <hipdnn_data_sdk/utilities/EngineNames.hpp>
#include <hipdnn_data_sdk/utilities/PlatformUtils.hpp>
#include <hipdnn_plugin_sdk/BehaviorNote.h>
#include <hipdnn_plugin_sdk/PluginLogging.hpp>
#include <hipdnn_plugin_sdk/ingestor/DescriptorLoader.hpp>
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

bool supportsExecutionPlanSerialization(const hipdnn_plugin_sdk::ingestor::DescriptorSet& set)
{
    namespace sdk = hipdnn_plugin_sdk::ingestor;
    if(!set.slots.empty())
    {
        const bool split
            = set.engine.name == "hipkernel:flydsl_sdpa_bwd_split" && set.slots.size() == 3;
        const bool decode = set.engine.name == "hipkernel:flydsl_sdpa_bwd_decode"
                            && set.slots.size() == 1
                            && set.slots.front().name == SDPA_BWD_DECODE_SLOT;
        const bool direct = set.engine.name == "hipkernel:flydsl_sdpa_bwd_direct"
                            && set.slots.size() == 2 && set.slots[0].name == "dkdv"
                            && set.slots[1].name == "dq";
        if(!split && !decode && !direct)
        {
            return false;
        }
        registerNativeIngestorSymbols();
        for(const auto& slot : set.slots)
        {
            bool hasSlotKernel = false;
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
                const auto* slotHandler
                    = dynamic_cast<const ISlottedDispatchSerialization*>(handler);
                if(slotHandler == nullptr || slotHandler->savedSlotName() != slot.name)
                {
                    return false;
                }
                for(const auto& kernel : pack.kernels)
                {
                    if(kernel.sources.empty()
                           ? !serialization::isSerializableSourceKind(kernel.source.kind)
                           : std::any_of(kernel.sources.begin(),
                                         kernel.sources.end(),
                                         [](const auto& launch) {
                                             return !serialization::isSerializableSourceKind(
                                                 launch.second.kind);
                                         }))
                    {
                        return false;
                    }
                }
                hasSlotKernel = true;
            }
            if(!hasSlotKernel)
            {
                return false;
            }
        }
        return true;
    }

    bool hasKernel = false;
    for(const auto& pack : set.packs)
    {
        for(const auto& kernel : pack.kernels)
        {
            // As captureIngestorPlan(): a multi-launch kernel cannot be saved.
            const auto* source = hipdnn_plugin_sdk::ingestor::singleLaunchSource(kernel);
            if(source == nullptr || !serialization::isSerializableSourceKind(source->kind))
            {
                return false;
            }
            hasKernel = true;
        }
    }
    if(!hasKernel)
    {
        return false;
    }

    registerNativeIngestorSymbols();
    for(const auto& pack : set.packs)
    {
        const auto dispatch = std::find_if(
            set.dispatches.begin(), set.dispatches.end(), [&pack](const auto& candidate) {
                return candidate.id == pack.dispatchId;
            });
        if(dispatch == set.dispatches.end())
        {
            return false;
        }
        const auto* handler = hipdnn_plugin_sdk::ingestor::DispatchRegistry<Handle>::tryResolve(
            dispatch->dispatchSymbol);
        if(handler == nullptr || !handler->supportsSaving())
        {
            return false;
        }
    }
    return true;
}

hipdnn_plugin_sdk::ingestor::EngineDescriptor
    engineWithComputedBehaviorNotes(const hipdnn_plugin_sdk::ingestor::DescriptorSet& set)
{
    constexpr auto SERIALIZATION_NOTE
        = static_cast<int32_t>(HIPDNN_BEHAVIOR_NOTE_SUPPORTS_EXECUTION_PLAN_SERIALIZATION);

    auto engine = set.engine;
    if(engine.name == "hipkernel:flydsl_sdpa_gfx1250")
    {
        engine.advertiseWorkspaceLimit
            = std::any_of(set.packs.begin(), set.packs.end(), [](const auto& pack) {
                  return std::any_of(
                      pack.kernels.begin(), pack.kernels.end(), [](const auto& kernel) {
                          const auto direct = kernel.metadata.find("direct_odd");
                          const auto* flag = direct == kernel.metadata.end()
                                                 ? nullptr
                                                 : std::get_if<int64_t>(&direct->second);
                          if(flag != nullptr && *flag == 1)
                          {
                              return true;
                          }
#ifdef HIPDNN_GFX1250_MATERIALIZED_SDPA
                          const auto* source
                              = hipdnn_plugin_sdk::ingestor::singleLaunchSource(kernel);
                          return source != nullptr && source->symbol == "hkp_fp32_sdpa_workspace";
#else
                          return false;
#endif
                      });
              });
    }
#ifdef HIPDNN_ENGINE_AOTRITON_BWD
    if(engine.name == "hipkernel:aotriton_sdpa_bwd_gfx1250_decode"
       || engine.name == "hipkernel:aotriton_sdpa_bwd_gfx1250_d59"
       || engine.name == "hipkernel:aotriton_sdpa_bwd_gfx1250")
    {
        engine.advertiseWorkspaceLimit = true;
    }
#endif
    if((engine.name == "hipkernel:flydsl_sdpa_bwd_split"
        || engine.name == "hipkernel:flydsl_sdpa_bwd_selective"
        || engine.name == "hipkernel:flydsl_sdpa_bwd_decode")
       && std::any_of(set.slots.begin(), set.slots.end(), [](const auto& slot) {
              return std::any_of(slot.packs.begin(), slot.packs.end(), [](const auto& pack) {
                  return std::any_of(pack.kernels.begin(), pack.kernels.end(), [](const auto& k) {
                      return k.sources.count("producer") != 0 && k.sources.count("merge") != 0;
                  });
              });
          }))
    {
        engine.advertiseWorkspaceLimit = true;
    }
    auto& notes = engine.behaviorNotes;
    if(supportsExecutionPlanSerialization(set)
       && std::find(notes.begin(), notes.end(), SERIALIZATION_NOTE) == notes.end())
    {
        notes.push_back(SERIALIZATION_NOTE);
    }
    return engine;
}

hipdnn_plugin_sdk::ingestor::DescriptorSet
    withComputedBehaviorNotes(hipdnn_plugin_sdk::ingestor::DescriptorSet set)
{
    set.engine = engineWithComputedBehaviorNotes(set);
    return set;
}

} // namespace hip_kernel_provider::kernel_ingestor_engine

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
