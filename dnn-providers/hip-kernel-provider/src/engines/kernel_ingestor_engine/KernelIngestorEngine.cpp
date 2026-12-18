// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include "engines/kernel_ingestor_engine/KernelIngestorEngine.hpp"

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <hipdnn_data_sdk/utilities/EngineNames.hpp>
#include <hipdnn_data_sdk/utilities/PlatformUtils.hpp>
#include <hipdnn_plugin_sdk/BehaviorNote.h>
#include <hipdnn_plugin_sdk/PluginLogging.hpp>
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

/// The resolver setDeviceResolverForTesting() substituted, or null.
std::atomic<const hipdnn_plugin_sdk::ingestor::IDeviceResolver<Handle>*>&
    substitutedDeviceResolver()
{
    static std::atomic<const hipdnn_plugin_sdk::ingestor::IDeviceResolver<Handle>*> s_substituted{
        nullptr};
    return s_substituted;
}

} // namespace

const hipdnn_plugin_sdk::ingestor::IDeviceResolver<Handle>& deviceResolver()
{
    static const HandleDeviceResolver s_deviceResolver;
    if(const auto* substituted = substitutedDeviceResolver().load(std::memory_order_acquire))
    {
        return *substituted;
    }
    return s_deviceResolver;
}

void setDeviceResolverForTesting(
    const hipdnn_plugin_sdk::ingestor::IDeviceResolver<Handle>* resolver)
{
    substitutedDeviceResolver().store(resolver, std::memory_order_release);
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
    // Memoized: the census, the pack suites and rediscoverSharedStatesForTesting() must agree
    // on what shipped, and the descriptor tree loads eagerly once per process.
    static Discovery s_discovery;
    return s_discovery;
}

/// What lazyRuntime() hands out; rediscoverSharedStatesForTesting() and
/// resetLazyRuntimeForTesting() replace it.
struct LazyRuntimeHolder
{
    std::mutex mutex;
    std::shared_ptr<LazyRuntime> runtime;
};

LazyRuntimeHolder& lazyRuntimeHolder()
{
    static LazyRuntimeHolder s_holder;
    return s_holder;
}

/// A runtime over descriptorSearchDirectories(), the native symbols registered first: without
/// them the UED stage's `graph_match` pre-flight drops every native-`graph_match` engine.
std::shared_ptr<LazyRuntime> makeLazyRuntime()
{
    registerNativeIngestorSymbols();
    return std::make_shared<LazyRuntime>(descriptorSearchDirectories());
}

/// Throws when @p fresh advertises other engines than @p current, the runtime the holder has
/// (null before the first lazyRuntime()). The Container's engine table was built from the
/// current runtime's records, so a fresh runtime advertising other engines would leave a
/// table entry without a record.
void requireTheSameRecords(const LazyRuntime* current, const LazyRuntime& fresh)
{
    if(current == nullptr)
    {
        return;
    }
    const auto sameRecord
        = [](const auto& lhs, const auto& rhs) { return lhs.engineId == rhs.engineId; };
    const auto& before = current->catalog().records();
    const auto& after = fresh.catalog().records();
    if(!std::equal(after.begin(), after.end(), before.begin(), before.end(), sameRecord))
    {
        throw std::logic_error("ingestor: rediscovery found different engine records than "
                               "the lazy runtime holds; the shared states are unchanged");
    }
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

LazyRuntime::LazyRuntime(std::vector<std::filesystem::path> roots)
    : _catalog(std::move(roots))
{
    const auto& records = _catalog.records();
    _slots.reserve(records.size());
    _slotByEngineId.reserve(records.size());
    for(std::size_t index = 0; index < records.size(); ++index)
    {
        _slots.push_back(std::make_unique<Slot>());
        _slotByEngineId.emplace(records[index].engineId, index);
    }
}

const LazyRuntime::Catalog& LazyRuntime::catalog() const
{
    return _catalog;
}

LazyRuntime::Slot* LazyRuntime::slotOf(int64_t engineId) const
{
    const auto found = _slotByEngineId.find(engineId);
    return found == _slotByEngineId.end() ? nullptr : _slots[found->second].get();
}

std::shared_ptr<const LazyRuntime::Ready> LazyRuntime::complete(int64_t engineId,
                                                                CompletionTrigger trigger)
{
    auto* slot = slotOf(engineId);
    if(slot == nullptr)
    {
        return nullptr;
    }
    std::call_once(slot->once, [this, slot, engineId, trigger] {
        // The catalog catches and logs every failure of its own; it returns null for them. Its
        // decline log can throw only on allocation failure, so complete() throws only then.
        const auto completed = _catalog.complete(engineId);
        if(completed == nullptr)
        {
            return;
        }
        try
        {
            // The completed record is shared, packs included, as the eager path builds its
            // engines from: the engine's selector and codegen revisions are digests over the
            // packs, and an L1 model binds only when its trained_against revision equals the
            // engine's. Only the UED is copied, to carry the computed behavior notes.
            auto ready = std::make_shared<Ready>();
            ready->engine = engineWithComputedBehaviorNotes(completed->set);
            ready->state = completed->state;
            ready->files = completed->files;
            ready->kernels = completed->kernels;
            ready->trigger = trigger;
            ready->completed = completed;
            slot->ready = std::move(ready);
        }
        catch(const std::exception& error)
        {
            declineConstruction(engineId, error.what());
        }
        catch(...)
        {
            declineConstruction(engineId, "an exception of unknown type");
        }
    });
    if(slot->constructionDeclined.load(std::memory_order_acquire))
    {
        return nullptr;
    }
    return slot->ready;
}

std::unique_ptr<LazyRuntime::Engine> LazyRuntime::buildEngine(int64_t engineId,
                                                              CompletionTrigger trigger)
{
    const auto ready = complete(engineId, trigger);
    if(ready == nullptr)
    {
        return nullptr;
    }
    EngineBuilder builder;
    {
        const std::lock_guard<std::mutex> guard(_builderMutex);
        builder = _builder;
    }
    std::unique_ptr<Engine> engine;
    std::string cause;
    try
    {
        engine = builder
                     ? builder(*ready)
                     : hipdnn_plugin_sdk::ingestor::makeEngine<Handle, Settings, Context>(
                           ready->engine, ready->completed->set, ready->state, deviceResolver());
    }
    catch(const std::exception& error)
    {
        cause = error.what();
    }
    catch(...)
    {
        cause = "an exception of unknown type";
    }
    auto* slot = slotOf(engineId);
    if(engine == nullptr)
    {
        const std::string reason = cause.empty() ? "no engine object was built" : cause;
        // Once an engine object was built for this id, a later build failure affects only the
        // requesting Container; the engine has already served and stays available.
        if(slot->completionReported.load(std::memory_order_acquire))
        {
            try
            {
                HIPDNN_PLUGIN_LOG_WARN("ingestor: engine '"
                                       << ready->engine.name
                                       << "' failed to build an engine object: " << reason
                                       << "; this Container gets no engine object; the engine "
                                          "stays available");
            }
            catch(...) // NOLINT(bugprone-empty-catch)
            {
            }
            return nullptr;
        }
        declineConstruction(engineId, reason);
        return nullptr;
    }
    if(!slot->completionReported.exchange(true, std::memory_order_acq_rel))
    {
        // The engine is built; a logging failure must neither discard it nor throw.
        try
        {
            HIPDNN_PLUGIN_LOG_INFO(
                "ingestor: engine '"
                << ready->engine.name << "' completed ("
                << (ready->trigger == CompletionTrigger::GRAPH ? "graph" : "by-id")
                << "): " << ready->files << " file(s), " << ready->kernels << " kernel(s)");
        }
        catch(...) // NOLINT(bugprone-empty-catch)
        {
        }
    }
    return engine;
}

void LazyRuntime::declineConstruction(int64_t engineId, const std::string& cause)
{
    auto* slot = slotOf(engineId);
    if(slot == nullptr || slot->constructionDeclined.exchange(true, std::memory_order_acq_rel))
    {
        return;
    }
    // The decline is already recorded; logging must not throw out of complete() or
    // buildEngine().
    try
    {
        const auto& name = _catalog.records()[_slotByEngineId.at(engineId)].name;
        HIPDNN_PLUGIN_LOG_ERROR("ingestor: engine '"
                                << name
                                << "' declined at completion: its engine failed to construct: "
                                << cause
                                << "; it declines every request until the plugin library is "
                                   "loaded again");
    }
    catch(...) // NOLINT(bugprone-empty-catch)
    {
    }
}

bool LazyRuntime::constructionDeclined(int64_t engineId) const
{
    const auto* slot = slotOf(engineId);
    return slot != nullptr && slot->constructionDeclined.load(std::memory_order_acquire);
}

void LazyRuntime::setEngineBuilderForTesting(EngineBuilder builder)
{
    const std::lock_guard<std::mutex> guard(_builderMutex);
    _builder = std::move(builder);
}

std::shared_ptr<LazyRuntime> lazyRuntime()
{
    auto& holder = lazyRuntimeHolder();
    const std::lock_guard<std::mutex> guard(holder.mutex);
    if(holder.runtime == nullptr)
    {
        holder.runtime = makeLazyRuntime();
    }
    return holder.runtime;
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

    auto runtime = makeLazyRuntime();
    auto& holder = lazyRuntimeHolder();
    const std::lock_guard<std::mutex> runtimeGuard(holder.mutex);
    requireTheSameRecords(holder.runtime.get(), *runtime);

    const std::lock_guard<std::mutex> guard(found.slotsMutex);
    found.slots = std::move(rescan.slots);
    holder.runtime = std::move(runtime);
}

void resetLazyRuntimeForTesting()
{
    auto runtime = makeLazyRuntime();
    auto& holder = lazyRuntimeHolder();
    const std::lock_guard<std::mutex> guard(holder.mutex);
    requireTheSameRecords(holder.runtime.get(), *runtime);
    holder.runtime = std::move(runtime);
}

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

} // namespace hip_kernel_provider::kernel_ingestor_engine

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
