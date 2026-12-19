// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <hipdnn_plugin_sdk/ingestor/DescriptorLoader.hpp>
#include <hipdnn_plugin_sdk/ingestor/Descriptors.hpp>
#include <hipdnn_plugin_sdk/ingestor/KernelIngestorStateManager.hpp>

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
/// stands. Reads the environment once, so each unusable value is warned about once.
std::vector<std::filesystem::path> descriptorSearchDirectories();

/// Every descriptor file under those directories, parsed once. Shared with opaque engines
/// resolving their declared UHD id so the tree is walked only once.
const hipdnn_plugin_sdk::ingestor::DescriptorCatalog& descriptorCatalog();

/// Every descriptor set this provider serves. Registers symbols first so validation can
/// check each descriptor's symbol exists -- a set returns only if buildable, which lets
/// Container::copyEngineIds advertise ids before any engine is constructed. A malformed
/// descriptor costs its pack, never the provider. Memoized, so two scans can't disagree.
const std::vector<hipdnn_plugin_sdk::ingestor::DescriptorSet>& discoverDescriptorSets();

/// The immutable kernel-ingestor state discovery built while validating the
/// discoverDescriptorSets() entry whose engine id is @p engineId, or null when no set has
/// that id. Built once per process from the descriptor tree and shared, never copied: every
/// engine constructed for that set -- one per Container, so one per hipDNN handle -- wraps
/// it in a state manager of its own (own catalog and winner caches), so constructing a
/// Container costs no per-kernel work. Callers holding the pointer keep the state alive
/// across a rediscoverSharedStatesForTesting(). Thread-safe.
///
/// Process-wide, not per-Container: every Container built for the same engine id shares
/// one process-wide UHD resolver (UhdKernelHeuristic), which caches each model's load
/// outcome per (metric, arch). A refused model is not read again while its artifact keeps
/// the modification time and size it had when it was read; once the artifact changes (e.g.
/// a model read while still being written, then finished or replaced) the next lookup, from
/// any Container, loads it again, so recovery needs no restart. An artifact that did not
/// exist yet is retried on every lookup. A model that loaded is kept for the process
/// lifetime: replacing a working artifact takes effect after a restart or
/// rediscoverSharedStatesForTesting() (test-only).
std::shared_ptr<const hipdnn_plugin_sdk::ingestor::KernelIngestorSharedState<Handle>>
    discoveredSharedState(const hipdnn_plugin_sdk::ingestor::DescriptorId& engineId);

/// Test-only. Re-validates descriptorCatalog() through the same path discovery takes and
/// replaces every discoveredSharedState() with the state that pass built; the next
/// Container serves the new states, while engines already constructed keep the ones they
/// hold. Thread-safe against concurrent lookups.
/// @throws std::logic_error the pass does not reproduce discoverDescriptorSets() in order;
///         the states are left unchanged.
void rediscoverSharedStatesForTesting();

/// The device resolver every descriptor-backed engine in this provider shares.
/// Process-lifetime: a device-property cache with no engine-specific state.
const HandleDeviceResolver& deviceResolver();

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

/// The revisions an engine reports to hipDNN through hipdnnEnginePluginGetEngineRevisions,
/// which keys the engine's cached results on them (RFC 0026 §7.1, §7.4).
struct EngineRevisions
{
    std::string selector; ///< Moves when which kernel the engine picks can change.
    std::string codegen; ///< Moves when the code it runs for the same pick can change.
};

/// engineSelectorRevision() and engineCodegenRevision() of @p set, or nullopt when they do
/// not cover the code the engine runs, so hipDNN falls back to the plugin's build ID:
/// - some launch, of a pack or of a slot's pack, is not a kpack code object recorded by its
///   sha256. An embedded_source kernel is compiled when its plan is built, by whichever
///   runtime compiler is installed, from source compiled into this plugin; neither digest
///   sees that source or that compiler, so a revision would survive a change to either.
/// - the digests cannot be computed (logged). Never throws.
std::optional<EngineRevisions>
    engineRevisions(const hipdnn_plugin_sdk::ingestor::DescriptorSet& set);

} // namespace hip_kernel_provider::kernel_ingestor_engine

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
