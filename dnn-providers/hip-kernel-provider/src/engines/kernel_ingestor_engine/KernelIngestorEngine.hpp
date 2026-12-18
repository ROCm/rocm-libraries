// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include <hipdnn_plugin_sdk/ingestor/DescriptorLoader.hpp>
#include <hipdnn_plugin_sdk/ingestor/Descriptors.hpp>
#include <hipdnn_plugin_sdk/ingestor/IDeviceResolver.hpp>
#include <hipdnn_plugin_sdk/ingestor/KernelIngestorStateManager.hpp>
#include <hipdnn_plugin_sdk/ingestor/LazyDescriptorCatalog.hpp>
#include <hipdnn_plugin_sdk/interfaces/IEngine.hpp>

#include "core/Context.hpp"
#include "core/Handle.hpp"
#include "core/Settings.hpp"
#include "engines/kernel_ingestor_engine/HandleDeviceResolver.hpp"

namespace hip_kernel_provider::kernel_ingestor_engine
{

/// Registers every ingestor pack's native matchers, scorers, and dispatch handlers,
/// once for the process. A pack that fails to register is logged and excluded.
void registerNativeIngestorSymbols();

/// The provider's own descriptor tree, from the first of three sources that answers:
/// HIPDNN_DESCRIPTOR_DIR if it names a real directory, else the copy sitting beside this
/// module (resolved through dladdr, so a relocated or DESTDIR install finds its own
/// files), else the configure-time install prefix. Only the last is compiled in -- a baked
/// build-tree path would ship inside the plugin and shadow the installed files. Declared
/// here so tests resolve exactly what the provider resolves.
std::filesystem::path descriptorSearchDirectory();

/// Every directory discoverDescriptorSets() reads, in order: the tree above, then
/// HIPDNN_DESCRIPTOR_RUNTIME_DIR when it names one, then each HIPDNN_DESCRIPTOR_PATH entry.
/// Those are additive rather than an override -- they can add descriptors beside the
/// shipped ones, but a file redefining a shipped id is refused and the shipped definition
/// stands. Each call re-reads the environment and warns again about each unusable value, so
/// a library load resolves the list once: lazyRuntime() holds it (its catalog's roots()), and
/// the Container hands that list to the ASM SDPA engine for its L1 models.
std::vector<std::filesystem::path> descriptorSearchDirectories();

/// Every descriptor file under those directories, parsed once. Shared with opaque engines
/// resolving their declared UHD id so the tree is walked only once.
const hipdnn_plugin_sdk::ingestor::DescriptorCatalog& descriptorCatalog();

/// Every descriptor set this provider serves, loaded eagerly. Registers symbols first so
/// validation can check each descriptor's symbol exists -- a set returns only if buildable. A
/// malformed descriptor costs its pack, never the provider. Memoized, so two scans can't
/// disagree. The eager entry point of the census and the pack suites; the Container serves its
/// engines from lazyRuntime() instead and never calls this.
const std::vector<hipdnn_plugin_sdk::ingestor::DescriptorSet>& discoverDescriptorSets();

/// The eager reference state, used only by tests and the census: the
/// immutable kernel-ingestor state discovery built while validating the
/// discoverDescriptorSets() entry whose engine id is @p engineId, or null when no set has
/// that id. The Container never serves it; the state an engine is served with is the one
/// LazyRuntime::complete() returns. Built once per process from the descriptor tree and
/// shared, never copied: every engine constructed over it wraps it in a state manager of its
/// own (own catalog and winner caches), so constructing an engine costs no per-kernel work.
/// Callers holding the pointer keep the state alive across a
/// rediscoverSharedStatesForTesting(). Thread-safe.
///
/// Process-wide, not per engine: every engine built over the state shares one UHD resolver
/// (UhdKernelHeuristic), which caches each model's load outcome per (metric, arch). A refused
/// model is not read again while its artifact keeps the modification time and size it had
/// when it was read; once the artifact changes (e.g. a model read while still being written,
/// then finished or replaced) the next lookup loads it again, so recovery needs no restart. An
/// artifact that did not exist yet is retried on every lookup. A model that loaded is kept for
/// the process lifetime: replacing a working artifact takes effect after a restart or
/// rediscoverSharedStatesForTesting() (test-only). The same holds for the state a lazy
/// completion builds (LazyRuntime::complete()).
std::shared_ptr<const hipdnn_plugin_sdk::ingestor::KernelIngestorSharedState<Handle>>
    discoveredSharedState(const hipdnn_plugin_sdk::ingestor::DescriptorId& engineId);

/// What asked for a completion: a graph that passed the engine's operation gate, or one of the
/// five by-id calls (RFC 0028 § 4.3). Named in the completion INFO line.
enum class CompletionTrigger
{
    GRAPH,
    BY_ID,
};

/**
 * @brief The lazy runtime of one plugin-library load (RFC 0028 § 3, § 4.4): the lazy descriptor
 * catalog, and for each advertised engine the once-latch that completes it.
 *
 * An ordinary object, so a fresh runtime has completed and declined nothing. The catalog's own
 * per-engine latch builds the shared state and logs a decline; the latch here adds the
 * provider's computed behavior notes, once per engine for every Container of the load. A
 * failure to add them declines the engine, recorded here and logged once at ERROR, and so does
 * a failure to build an engine object over a completed state while no engine object has been
 * built for that engine. Once one has, a later build failure fails only that build, with one
 * WARN, and the engine stays available. An engine is reported completed only once an engine
 * object is built.
 */
class LazyRuntime
{
public:
    using Catalog = hipdnn_plugin_sdk::ingestor::LazyDescriptorCatalog<Handle>;
    using Engine = hipdnn_plugin_sdk::IEngine<Handle, Settings, Context>;

    /// What an engine object is built from once its engine completed: the catalog's completed
    /// record, shared and not copied (its set keeps the packs, as the eager path passes them,
    /// so the selector and codegen revisions match it), and the UED with the provider's
    /// computed behavior notes, which the engine object reports.
    struct Ready
    {
        std::shared_ptr<const hipdnn_plugin_sdk::ingestor::CompletedEngine<Handle>> completed;
        hipdnn_plugin_sdk::ingestor::EngineDescriptor engine;
        std::shared_ptr<const hipdnn_plugin_sdk::ingestor::KernelIngestorSharedState<Handle>> state;
        size_t files = 0; ///< descriptor files the completion read, the UED included
        size_t kernels = 0; ///< kernels across the set's packs
        CompletionTrigger trigger = CompletionTrigger::GRAPH; ///< what completed it
    };

    /// Builds an engine object over @p ready; throws, or returns null, to fail the build (see
    /// buildEngine() for when that declines the engine).
    using EngineBuilder = std::function<std::unique_ptr<Engine>(const Ready& ready)>;

    /// Runs the UED stage over @p roots, reading no other descriptor. Register the native
    /// symbols first: the UED stage's `graph_match` pre-flight reads them.
    explicit LazyRuntime(std::vector<std::filesystem::path> roots);

    LazyRuntime(const LazyRuntime&) = delete;
    LazyRuntime& operator=(const LazyRuntime&) = delete;
    LazyRuntime(LazyRuntime&&) = delete;
    LazyRuntime& operator=(LazyRuntime&&) = delete;
    ~LazyRuntime() = default;

    const Catalog& catalog() const;

    /// Completes @p engineId on the first call of this runtime, recording @p trigger. Null
    /// when the catalog declined the engine (the catalog logged its cause), constructionDeclined()
    /// holds for it, or no record has the id. Logs nothing of its own except one ERROR when
    /// adding the computed behavior notes fails, which declines the engine. Never throws, except
    /// on allocation failure. Thread-safe.
    std::shared_ptr<const Ready> complete(int64_t engineId, CompletionTrigger trigger);

    /// complete(), then one engine object over the completed state, for one proxy engine.
    /// The first engine object built for @p engineId logs
    /// `ingestor: engine '<name>' completed (graph|by-id): N file(s), M kernel(s)` at INFO,
    /// naming the trigger of the completion. A builder failure (a throw or a null engine object)
    /// before any engine object for @p engineId was built declines the engine for the rest of
    /// the runtime's life and logs one ERROR naming the cause, and no completion line. A builder
    /// failure after one was built fails only that call, with one WARN naming the cause; the
    /// engine stays available and the next call builds again. Null when the engine declined or
    /// the build failed. Never throws, except on allocation failure. Thread-safe.
    std::unique_ptr<Engine> buildEngine(int64_t engineId, CompletionTrigger trigger);

    /// Whether this runtime declined @p engineId: adding its computed behavior notes in
    /// complete() threw, or a builder failure in buildEngine() came before any engine object for
    /// it was built. A catalog decline and a builder failure after an engine object was built do
    /// not set it.
    bool constructionDeclined(int64_t engineId) const;

    /// Test-only. Builds engine objects with @p builder instead of makeEngine from the next
    /// buildEngine() on; null restores makeEngine.
    void setEngineBuilderForTesting(EngineBuilder builder);

private:
    struct Slot
    {
        std::once_flag once;
        std::shared_ptr<const Ready> ready;
        std::atomic<bool> constructionDeclined{false};
        std::atomic<bool> completionReported{false};
    };

    Slot* slotOf(int64_t engineId) const;

    /// Records a construction failure of @p engineId and logs it the first time.
    void declineConstruction(int64_t engineId, const std::string& cause);

    Catalog _catalog;
    std::vector<std::unique_ptr<Slot>> _slots;
    std::unordered_map<int64_t, std::size_t> _slotByEngineId;
    mutable std::mutex _builderMutex;
    EngineBuilder _builder; ///< Guarded by _builderMutex; empty means makeEngine.
};

/// The lazy runtime the Container serves descriptor-backed engines from. Built on first use:
/// registers the native symbols, then runs the UED stage over descriptorSearchDirectories(),
/// resolved here once for the load (catalog().roots()).
/// Replaced only by rediscoverSharedStatesForTesting() and resetLazyRuntimeForTesting(); a
/// holder keeps the runtime it got.
/// Thread-safe.
std::shared_ptr<LazyRuntime> lazyRuntime();

/// Test-only. Re-validates descriptorCatalog() through the same path discovery takes and
/// replaces every discoveredSharedState() with the state that pass built, and replaces
/// lazyRuntime() with a fresh runtime over the same directories, so the lazy completion memo,
/// the descriptor index and every decline start over. The next Container serves the new
/// states; engines already constructed, and Containers holding the earlier runtime, keep
/// what they hold. Thread-safe against concurrent lookups.
/// @throws std::logic_error the eager pass does not reproduce discoverDescriptorSets() in
///         order, or the fresh runtime advertises other engines than the current one; nothing
///         is replaced.
void rediscoverSharedStatesForTesting();

/// Test-only. Replaces lazyRuntime() with a fresh runtime over the same directories, as
/// rediscoverSharedStatesForTesting() does, without re-validating descriptorCatalog(): only
/// the UED stage runs, and every discoveredSharedState() is kept. For cases that observe the
/// lazy runtime alone, so they read no descriptor beyond the UEDs to start over.
/// @throws std::logic_error the fresh runtime advertises other engines than the current one;
///         nothing is replaced.
void resetLazyRuntimeForTesting();

/// The device resolver every descriptor-backed engine in this provider shares: a
/// process-lifetime HandleDeviceResolver (a device-property cache with no engine-specific
/// state), or the resolver setDeviceResolverForTesting() substituted. An engine keeps the
/// resolver it was built with.
const hipdnn_plugin_sdk::ingestor::IDeviceResolver<Handle>& deviceResolver();

/// Test-only. Makes deviceResolver() return @p resolver, or the HandleDeviceResolver again
/// when @p resolver is null. Engines built before the call keep the resolver they hold, so
/// @p resolver must outlive every engine built while it is substituted.
void setDeviceResolverForTesting(
    const hipdnn_plugin_sdk::ingestor::IDeviceResolver<Handle>* resolver);

/// True when @p set has at least one kernel and every plan its engine can build saves: every
/// launch of every kernel of every pack, and of every slot's packs, has a source kind that
/// `serialization::isSerializableSourceKind` accepts, and every pack's dispatch resolves to a
/// handler whose supportsSaving() returns true. A pack with a multi-launch kernel (`sources`)
/// also needs a handler whose supportsSavingAllLaunches() returns true.
bool supportsExecutionPlanSerialization(const hipdnn_plugin_sdk::ingestor::DescriptorSet& set);

/// Returns @p set's engine with the behavior notes this provider computes. Adds
/// `HIPDNN_BEHAVIOR_NOTE_SUPPORTS_EXECUTION_PLAN_SERIALIZATION` when
/// supportsExecutionPlanSerialization() is true and the note is absent.
hipdnn_plugin_sdk::ingestor::EngineDescriptor
    engineWithComputedBehaviorNotes(const hipdnn_plugin_sdk::ingestor::DescriptorSet& set);

/// Returns @p set with its engine replaced by engineWithComputedBehaviorNotes().
hipdnn_plugin_sdk::ingestor::DescriptorSet
    withComputedBehaviorNotes(hipdnn_plugin_sdk::ingestor::DescriptorSet set);

} // namespace hip_kernel_provider::kernel_ingestor_engine

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
