// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <algorithm>
#include <cstddef>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <variant>
#include <vector>

#include <hipdnn_data_sdk/utilities/LineStore.hpp>
#include <hipdnn_flatbuffers_sdk/flatbuffer_utilities/GraphContentKey.hpp>
#include <hipdnn_plugin_sdk/PluginException.hpp>
#include <hipdnn_plugin_sdk/PluginLogging.hpp>
#include <hipdnn_plugin_sdk/ingestor/Catalog.hpp>
#include <hipdnn_plugin_sdk/ingestor/CompiledCriteria.hpp>
#include <hipdnn_plugin_sdk/ingestor/CompiledGraphPattern.hpp>
#include <hipdnn_plugin_sdk/ingestor/CompiledLaunch.hpp>
#include <hipdnn_plugin_sdk/ingestor/Descriptors.hpp>
#include <hipdnn_plugin_sdk/ingestor/DeviceProperties.hpp>
#include <hipdnn_plugin_sdk/ingestor/GraphPatternMatcher.hpp>
#include <hipdnn_plugin_sdk/ingestor/IKernelDispatchHandler.hpp>
#include <hipdnn_plugin_sdk/ingestor/IKernelHeuristic.hpp>
#include <hipdnn_plugin_sdk/ingestor/KernelDefinition.hpp>
#include <hipdnn_plugin_sdk/ingestor/LruCache.hpp>
#include <hipdnn_plugin_sdk/ingestor/MatchContext.hpp>
#include <hipdnn_plugin_sdk/ingestor/NativeHooks.hpp>
#include <hipdnn_plugin_sdk/ingestor/WinnerCache.hpp>
#include <hipdnn_plugin_sdk/ingestor/WinnerCacheFile.hpp>

namespace hipdnn_plugin_sdk::ingestor
{

/// What a plan needs to size and launch one selected kernel; holds its own copy of the
/// definition so it does not pin the state manager's internals.
template <typename THandle>
struct KernelDispatcher
{
    KernelDefinition kernel;
    const IKernelDispatchHandler<THandle>* handler = nullptr;
};

/// A UMD plus the native functions its matchSymbol resolved to at construction. The
/// functions stay null for a declarative UMD, whose compiled criteria the descriptor holds.
struct ResolvedMatcher
{
    MatchDescriptor descriptor;
    GraphCriterionFn graphFn = nullptr;
    KernelMatcherFn kernelFn = nullptr;
    /// A kernel-scoped matcher's optional KernelPrepareFn, registered under its symbol.
    KernelPrepareFn prepareFn = nullptr;
};

/// A kernel-scoped matcher's CandidateFilterFn, resolved once with the matcher, and the
/// packs whose admitted kernels it refines as one set: every pack listing the matcher.
struct ResolvedCandidateFilter
{
    DescriptorId matcherId;
    std::string description;
    CandidateFilterFn filter = nullptr;
    std::unordered_set<DescriptorId, DescriptorIdHash> listingPacks;
};

/// A UDD plus the handler its dispatchSymbol resolved to at construction.
template <typename THandle>
struct ResolvedDispatch
{
    DispatchDescriptor descriptor;
    const IKernelDispatchHandler<THandle>* handler = nullptr;
};

/// The graph-level half of a catalog build, run up to and including graph_match: what
/// the per-variant half needs to finish it. Packs before a slot's `firstPack` were declined at
/// the arch gate and logged as such.
struct CatalogGraphStage
{
    /// Per slot, in slot order (one entry for an unslotted engine): the first pack whose arch
    /// supports the device; the slot's pack count when none does.
    std::vector<size_t> firstPack;
    /// graph_match's tokens; nullopt when it declined or never ran (no pack of any slot
    /// supports the device).
    std::optional<BoundTokens> bound;
    /// Kernels the per-variant half will examine: over every slot, every kernel in a pack from
    /// that slot's `firstPack` on whose own arch and whose pack's arch both support the device.
    /// Graph-scoped criteria may still decline some of those packs.
    size_t predictedVariants = 0;
    /// Why a slotted engine declines the graph before any variant is examined: graph_match
    /// declined, or the `shared_workspace` token is invalid. Empty otherwise, and always empty
    /// for an unslotted engine.
    std::string declineReason;
    /// The validated `shared_workspace` token value in bytes; 0 without a token.
    size_t sharedWorkspaceBytes = 0;
};

/// A completed metadata tuple reduced to its values, in the tuple's own (name-sorted)
/// order. completeMetadata() has already proven every tuple of an engine carries exactly
/// the KMD's field names, so for comparing two of them the names are redundant, and
/// leaving them out keeps hashing and comparing a key to the values alone.
using MetadataTupleValues = std::vector<MetadataValue>;

struct MetadataTupleValuesHash
{
    size_t operator()(const MetadataTupleValues& values) const
    {
        size_t seed = values.size();
        const auto combine = [&seed](size_t hash) {
            seed ^= hash + 0x9e3779b97f4a7c15ULL + (seed << 6) + (seed >> 2);
        };
        for(const auto& value : values)
        {
            combine(value.index());
            std::visit(
                [&combine](const auto& held) {
                    using Held = std::decay_t<decltype(held)>;
                    if constexpr(std::is_same_v<Held, std::vector<int64_t>>)
                    {
                        combine(held.size());
                        for(const auto element : held)
                        {
                            combine(std::hash<int64_t>{}(element));
                        }
                    }
                    else
                    {
                        combine(std::hash<Held>{}(held));
                    }
                },
                value);
        }
        return seed;
    }
};

/// One slot's selection state as a slotted state manager is constructed with it (RFC 0021 §3):
/// the per-slot counterpart of the schema, packs and ranker an unslotted engine passes directly.
struct KernelSlotInput
{
    /// The slot's name, unique within the engine.
    std::string name;
    MetadataSchema schema;
    /// The packs whose `slot` names this one; may be empty (the engine then declines).
    std::vector<KernelDescriptorPack> packs;
    std::shared_ptr<IKernelHeuristic> heuristic;
};

/// Whether an engine accepts one graph on one device, and why not (RFC 0021 §3 rule 2).
struct SlotProgramVerdict
{
    bool applicable = false;
    /// Why the engine declined; empty when it is applicable. For an invalid shared-workspace
    /// token or offset it names the token.
    std::string declineReason;
    /// The validated `shared_workspace` token value in bytes; 0 without a token.
    size_t sharedWorkspaceBytes = 0;
};

/// The alignment, in bytes, of the shared region of a slotted engine's workspace (RFC 0021 §6).
inline constexpr size_t SHARED_WORKSPACE_ALIGNMENT = 256;

/// The bytes the shared region occupies: @p sharedBytes rounded up to
/// SHARED_WORKSPACE_ALIGNMENT, which is the offset at which scratch begins.
constexpr size_t alignSharedWorkspace(size_t sharedBytes)
{
    return (sharedBytes + SHARED_WORKSPACE_ALIGNMENT - 1) / SHARED_WORKSPACE_ALIGNMENT
           * SHARED_WORKSPACE_ALIGNMENT;
}

/// The bound token a slotted engine's graph match publishes with the scratch offset: the
/// shared size rounded up to SHARED_WORKSPACE_ALIGNMENT.
inline constexpr const char* SCRATCH_OFFSET_TOKEN = "ws.scratch_offset";

/// An engine's GraphMatch as KernelIngestorSharedState holds it, with the native arm's symbol
/// replaced by the function it names:
///  - std::monostate: no `graph_match`.
///  - GraphMatchFn: the `native` arm, resolved through GraphMatchRegistry.
///  - CompiledGraphPattern: the declarative `nodes` arm. Never null.
/// Introduced in hipdnn_plugin_sdk 1.2.0.
using ResolvedGraphMatch
    = std::variant<std::monostate, GraphMatchFn, std::shared_ptr<const CompiledGraphPattern>>;

/// The part of an engine's kernel-ingestor state that never changes once built: its
/// schema, resolved matchers and dispatches, packs, every kernel's precomputed
/// definition, heuristic, and graph_match. Building it is O(kernels) -- every kernel's
/// metadata is completed and its tuple checked for uniqueness -- so it is built once
/// per descriptor set and shared, through `std::shared_ptr<const ...>`, by every
/// KernelIngestorStateManager serving that set. Each manager keeps its own mutable
/// caches beside it.
///
/// Thread safety: immutable after construction and read only through const members,
/// so any number of managers on any number of threads may share one instance.
template <typename THandle>
class KernelIngestorStateManager;

template <typename THandle>
class KernelIngestorSharedState
{
    friend class KernelIngestorStateManager<THandle>;

    /// How many kernels a pack holds under one resolved arch list.
    struct ArchKernelCount
    {
        std::vector<std::string> arch;
        size_t kernels = 0;
    };

    /// One slot's selection state; an unslotted engine has exactly one, unnamed.
    struct SlotState
    {
        std::string name;
        MetadataSchema schema;
        std::vector<KernelDescriptorPack> packs;
        /// One entry per pack, parallel to `packs`: its kernels' context-independent
        /// definitions, completed once at construction and never mutated after, so the
        /// pointers every Catalog holds into it stay valid for this manager's lifetime.
        std::vector<std::vector<KernelDefinition>> definitions;
        /// Per non-integer metadata field, its value set in index order, so the field is
        /// addressable by an int64 knob. Fixed at construction.
        std::map<std::string, std::vector<MetadataValue>> ordinalDomains;
        std::shared_ptr<IKernelHeuristic> heuristic;
        /// Parallel to `packs`: each pack's kernels counted by distinct arch list, so
        /// predicting a catalog build's work tests each list once rather than each kernel.
        std::vector<std::vector<ArchKernelCount>> kernelsByArch;
    };

public:
    /// An unslotted engine: one implicit slot.
    /// @throws std::invalid_argument bad pack reference, or two kernels sharing a metadata tuple
    ///         that compete at the same arch tier on a device.
    /// @throws std::runtime_error a native UMD or the engine's graph_match names a symbol
    ///         this build does not ship.
    ///
    /// Matcher, dispatch, and graph_match symbols resolve here, eagerly, so a missing
    /// one excludes this engine at construction instead of throwing later from
    /// isApplicable(). Declarative criteria arrive already compiled.
    /// @param describedBy Names the engine in the graph_match resolution failure, which
    ///        is the only one of the three that has no descriptor of its own to name:
    ///        the symbol lives on the UED, so without this the diagnostic would carry
    ///        the symbol string alone.
    ///
    /// Carries only the `native` arm of `graph_match`. An empty symbol means none. Pass a
    /// GraphMatch (see engineGraphMatch()) to serve a `nodes` pattern.
    KernelIngestorSharedState(MetadataSchema schema,
                              std::vector<MatchDescriptor> matchers,
                              std::vector<DispatchDescriptor> dispatches,
                              std::vector<KernelDescriptorPack> packs,
                              std::shared_ptr<IKernelHeuristic> heuristic,
                              const std::string& graphMatchSymbol,
                              const std::string& describedBy = {})
        : KernelIngestorSharedState(
              false,
              implicitSlot(std::move(schema), std::move(packs), std::move(heuristic)),
              {},
              std::move(matchers),
              std::move(dispatches),
              detail::graphMatchFromNativeSymbol(graphMatchSymbol),
              describedBy)
    {
    }

    /// A slotted engine: @p slots in launch order. As the unslotted constructor, except that a
    /// pack breaking a per-slot uniqueness rule (a metadata tuple repeated within a slot, a
    /// kernel id repeated on overlapping arches within a slot) is dropped with an ERROR instead
    /// of thrown (RFC 0021 §8). A kernel id shared by two slots is the loader's to refuse.
    /// @param matchers, dispatches Shared by every slot's packs.
    /// @param sharedWorkspaceToken The bound token holding the shared region's size (RFC 0021
    ///        §6); empty when the engine declares none.
    /// @throws std::invalid_argument as the unslotted constructor, and a slot list that is
    ///         empty or repeats a name.
    ///
    /// Carries only the `native` arm of `graph_match`. An empty symbol means none. Pass a
    /// GraphMatch (see engineGraphMatch()) to serve a `nodes` pattern.
    KernelIngestorSharedState(std::vector<KernelSlotInput> slots,
                              std::vector<MatchDescriptor> matchers,
                              std::vector<DispatchDescriptor> dispatches,
                              const std::string& graphMatchSymbol,
                              std::string sharedWorkspaceToken = {},
                              const std::string& describedBy = {})
        : KernelIngestorSharedState(true,
                                    slotStates(std::move(slots)),
                                    std::move(sharedWorkspaceToken),
                                    std::move(matchers),
                                    std::move(dispatches),
                                    detail::graphMatchFromNativeSymbol(graphMatchSymbol),
                                    describedBy)
    {
    }

    /// An unslotted engine whose graph_match may be either arm: std::monostate for none, a
    /// NativeGraphMatch resolved here through GraphMatchRegistry, or a compiled `nodes`
    /// pattern. engineGraphMatch() builds the right one from an EngineDescriptor.
    /// Otherwise as the unslotted constructor that takes a symbol.
    /// @throws std::invalid_argument as that constructor, or a null compiled graph pattern.
    /// @param describedBy Names the engine when a native symbol fails to resolve or the
    ///        pattern is null.
    ///
    /// @p graphMatch is deduced, so a braced `{}` cannot reach this constructor: it selects
    /// the symbol constructor, where it means no graph_match.
    /// Introduced in hipdnn_plugin_sdk 1.2.0.
    template <typename TGraphMatch, typename = decltype(GraphMatch(std::declval<TGraphMatch>()))>
    KernelIngestorSharedState(MetadataSchema schema,
                              std::vector<MatchDescriptor> matchers,
                              std::vector<DispatchDescriptor> dispatches,
                              std::vector<KernelDescriptorPack> packs,
                              std::shared_ptr<IKernelHeuristic> heuristic,
                              TGraphMatch graphMatch,
                              const std::string& describedBy = {})
        : KernelIngestorSharedState(
              false,
              implicitSlot(std::move(schema), std::move(packs), std::move(heuristic)),
              {},
              std::move(matchers),
              std::move(dispatches),
              GraphMatch(std::move(graphMatch)),
              describedBy)
    {
    }

    /// A slotted engine whose graph_match may be either arm, as the unslotted GraphMatch
    /// constructor. Otherwise as the slotted constructor that takes a symbol.
    /// Introduced in hipdnn_plugin_sdk 1.2.0.
    template <typename TGraphMatch, typename = decltype(GraphMatch(std::declval<TGraphMatch>()))>
    KernelIngestorSharedState(std::vector<KernelSlotInput> slots,
                              std::vector<MatchDescriptor> matchers,
                              std::vector<DispatchDescriptor> dispatches,
                              TGraphMatch graphMatch,
                              std::string sharedWorkspaceToken = {},
                              const std::string& describedBy = {})
        : KernelIngestorSharedState(true,
                                    slotStates(std::move(slots)),
                                    std::move(sharedWorkspaceToken),
                                    std::move(matchers),
                                    std::move(dispatches),
                                    GraphMatch(std::move(graphMatch)),
                                    describedBy)
    {
    }

    KernelIngestorSharedState(const KernelIngestorSharedState&) = delete;
    KernelIngestorSharedState& operator=(const KernelIngestorSharedState&) = delete;
    KernelIngestorSharedState(KernelIngestorSharedState&&) = delete;
    KernelIngestorSharedState& operator=(KernelIngestorSharedState&&) = delete;
    ~KernelIngestorSharedState() = default;

    bool isSlotted() const
    {
        return _slotted;
    }

    const std::vector<SlotState>& slots() const
    {
        return _slots;
    }

    const std::string& sharedWorkspaceToken() const
    {
        return _sharedWorkspaceToken;
    }

    const std::unordered_map<DescriptorId, ResolvedMatcher, DescriptorIdHash>& matchers() const
    {
        return _matchers;
    }

    const std::unordered_map<DescriptorId, ResolvedDispatch<THandle>, DescriptorIdHash>&
        dispatches() const
    {
        return _dispatches;
    }

    /// The native function this engine's graph_match symbol resolved to; nullptr when the
    /// engine declares no graph_match or serves a `nodes` pattern (see graphMatch()).
    GraphMatchFn graphMatchFn() const
    {
        const auto* native = std::get_if<GraphMatchFn>(&_graphMatch);
        return native != nullptr ? *native : nullptr;
    }

    /// The engine's graph_match, either arm, with a native symbol resolved to its function.
    /// Introduced in hipdnn_plugin_sdk 1.2.0.
    const ResolvedGraphMatch& graphMatch() const
    {
        return _graphMatch;
    }

    /// True when any UMD is declarative, so a catalog build resolves `$device.*` for it.
    /// Introduced in hipdnn_plugin_sdk 1.2.0.
    bool readsCriteria() const
    {
        return _readsCriteria;
    }

    /// Every kernel-scoped matcher whose symbol also names a CandidateFilterFn, in the
    /// order the packs first list them.
    const std::vector<ResolvedCandidateFilter>& candidateFilters() const
    {
        return _candidateFilters;
    }

private:
    static ResolvedGraphMatch resolveGraphMatch(GraphMatch graphMatch,
                                                const std::string& describedBy)
    {
        if(const auto* native = std::get_if<NativeGraphMatch>(&graphMatch))
        {
            return GraphMatchRegistry::resolve(native->symbol, describedBy);
        }
        if(auto* pattern = std::get_if<std::shared_ptr<const CompiledGraphPattern>>(&graphMatch))
        {
            if(*pattern == nullptr)
            {
                throw std::invalid_argument("null compiled graph pattern for "
                                            + (describedBy.empty() ? "an engine" : describedBy));
            }
            return std::move(*pattern);
        }
        return std::monostate{};
    }

    /// @p matchers and @p dispatches resolve here, eagerly, for the unslotted and slotted
    /// constructors alike.
    KernelIngestorSharedState(bool slotted,
                              std::vector<SlotState> slots,
                              std::string sharedWorkspaceToken,
                              std::vector<MatchDescriptor> matchers,
                              std::vector<DispatchDescriptor> dispatches,
                              GraphMatch graphMatch,
                              const std::string& describedBy)
        : _slotted(slotted)
        , _slots(std::move(slots))
        , _sharedWorkspaceToken(std::move(sharedWorkspaceToken))
        , _graphMatch(resolveGraphMatch(std::move(graphMatch), describedBy))
    {
        if(_slots.empty())
        {
            throw std::invalid_argument("kernel ingestor requires at least one slot");
        }
        std::unordered_set<std::string> slotNames;
        for(const auto& slot : _slots)
        {
            if(slot.heuristic == nullptr)
            {
                throw std::invalid_argument("kernel ingestor requires a heuristic");
            }
            if(_slotted && (slot.name.empty() || !slotNames.insert(slot.name).second))
            {
                throw std::invalid_argument("slot name '" + slot.name
                                            + "' is empty or declared twice");
            }
        }

        for(auto& matcher : matchers)
        {
            const auto id = matcher.id;
            const auto description = describeDescriptor("matcher", matcher.name, matcher.id);
            ResolvedMatcher resolved{std::move(matcher), nullptr, nullptr, nullptr};
            if(resolved.descriptor.criteria != nullptr)
            {
                _readsCriteria = true;
            }
            else if(resolved.descriptor.scope == MatchScope::GRAPH)
            {
                resolved.graphFn
                    = GraphCriterionRegistry::resolve(resolved.descriptor.matchSymbol, description);
            }
            else
            {
                resolved.kernelFn
                    = KernelMatcherRegistry::resolve(resolved.descriptor.matchSymbol, description);
                resolved.prepareFn
                    = KernelPrepareRegistry::tryResolve(resolved.descriptor.matchSymbol);
            }

            if(const auto [it, inserted] = _matchers.emplace(id, std::move(resolved)); !inserted)
            {
                throw std::invalid_argument("duplicate match descriptor id '" + toString(id)
                                            + "' collides with '" + it->second.descriptor.name
                                            + "'");
            }
        }
        for(auto& dispatch : dispatches)
        {
            const auto id = dispatch.id;
            ResolvedDispatch<THandle> resolved{std::move(dispatch), nullptr};
            resolved.handler = DispatchRegistry<THandle>::resolve(
                resolved.descriptor.dispatchSymbol,
                describeDescriptor("dispatch", resolved.descriptor.name, id));

            if(const auto [it, inserted] = _dispatches.emplace(id, std::move(resolved)); !inserted)
            {
                throw std::invalid_argument("duplicate dispatch descriptor id '" + toString(id)
                                            + "' collides with '" + it->second.descriptor.name
                                            + "'");
            }
        }

        for(auto& slot : _slots)
        {
            indexSlot(slot);
        }
        prepareDefinitions();
        resolveCandidateFilters();
    }

    static std::vector<SlotState> implicitSlot(MetadataSchema schema,
                                               std::vector<KernelDescriptorPack> packs,
                                               std::shared_ptr<IKernelHeuristic> heuristic)
    {
        std::vector<SlotState> slots;
        slots.push_back(
            SlotState{{}, std::move(schema), std::move(packs), {}, {}, std::move(heuristic), {}});
        return slots;
    }

    static std::vector<SlotState> slotStates(std::vector<KernelSlotInput> inputs)
    {
        std::vector<SlotState> slots;
        slots.reserve(inputs.size());
        for(auto& input : inputs)
        {
            slots.push_back(SlotState{std::move(input.name),
                                      std::move(input.schema),
                                      std::move(input.packs),
                                      {},
                                      {},
                                      std::move(input.heuristic),
                                      {}});
        }
        return slots;
    }

    void indexSlot(SlotState& slot) const
    {
        // Two kernels may share a tuple when no single device sees both at the same arch
        // tier (per-arch shards, or a more specific kernel that buildCatalog shadows
        // per device). Uniqueness is per competing-arch group, keyed by the tuple's values
        // in a hash map rather than scanned, which would be quadratic.
        size_t kernelCount = 0;
        for(const auto& pack : slot.packs)
        {
            kernelCount += pack.kernels.size();
        }
        std::unordered_map<MetadataTupleValues,
                           std::vector<std::vector<std::string>>,
                           MetadataTupleValuesHash>
            archesClaimingTuple;
        archesClaimingTuple.reserve(kernelCount);
        // Rankings and enumeration name a candidate by kernel id, so an id is unique per
        // overlapping-arch group too.
        std::unordered_map<DescriptorId, std::vector<std::vector<std::string>>, DescriptorIdHash>
            archesClaimingId;
        archesClaimingId.reserve(kernelCount);
        // Records @p arch unless @p conflicts finds a claimant it collides with: any shared
        // device for an id, the same arch tier on a shared device for a tuple.
        const auto claim = [](std::vector<std::vector<std::string>>& claimants,
                              const std::vector<std::string>& arch,
                              const auto& conflicts) {
            const bool taken = std::any_of(
                claimants.begin(), claimants.end(), [&arch, &conflicts](const auto& claimed) {
                    return conflicts(claimed, arch);
                });
            if(!taken)
            {
                claimants.push_back(arch);
            }
            return !taken;
        };

        slot.definitions.reserve(slot.packs.size());
        slot.kernelsByArch.reserve(slot.packs.size());
        for(const auto& pack : slot.packs)
        {
            for(const auto& matcherId : pack.matcherIds)
            {
                if(_matchers.find(matcherId) == _matchers.end())
                {
                    throw std::invalid_argument("pack '" + toString(pack.id)
                                                + "' names unknown matcher '" + toString(matcherId)
                                                + "'");
                }
            }
            if(_dispatches.find(pack.dispatchId) == _dispatches.end())
            {
                throw std::invalid_argument("pack '" + toString(pack.id)
                                            + "' names unknown dispatch descriptor '"
                                            + toString(pack.dispatchId) + "'");
            }

            std::vector<KernelDefinition> packDefinitions;
            packDefinitions.reserve(pack.kernels.size());
            const auto& packDispatch = _dispatches.find(pack.dispatchId)->second;
            // What this pack's native handler launches, read once per pack. The empty set is
            // a single-launch handler, which reads `kernel_source`.
            const std::set<std::string> handlerLaunches = packDispatch.handler->launchNames();
            // Null for a native UDD. A declarative one is attached to every kernel it keeps.
            const auto& packLaunch = packDispatch.descriptor.launch;
            // What this pack has claimed so far, so a slotted engine can release it when a
            // later kernel of the pack is refused. Left empty for an unslotted engine, which
            // throws instead.
            std::vector<DescriptorId> claimedIds;
            std::vector<MetadataTupleValues> claimedTuples;
            std::string refusal;
            // A violation throws for an unslotted engine; a slotted engine records it and
            // drops the pack.
            const auto refuse = [this, &refusal](std::string message) {
                if(!_slotted)
                {
                    throw std::invalid_argument(message);
                }
                refusal = std::move(message);
            };
            // RFC 0021 §6: a slot's kernel finds its scratch past the shared region through the
            // offset tokens, which only a native handler reads. A declarative launch passes the
            // workspace base, so its kernels would write over the shared region.
            if(_slotted && packLaunch != nullptr)
            {
                refuse(describeDescriptor("dispatch", packDispatch.descriptor.name, pack.dispatchId)
                       + " is a declarative launch, which a slotted engine cannot use: its "
                         "workspace arguments are not offset past the shared region");
            }

            for(const auto& kernel : pack.kernels)
            {
                if(!refusal.empty())
                {
                    break;
                }
                const auto isAdaptable = [](const KernelSource& source) {
                    return source.kind == KernelSourceKind::EMBEDDED_SOURCE
                           || source.kind == KernelSourceKind::KPACK;
                };
                // A multi-launch kernel keeps no `source`: every launch entry answers for
                // itself, and one this build cannot adapt costs the whole kernel.
                if(!allLaunchSources(kernel, isAdaptable))
                {
                    // Dropped, not thrown: an unadaptable kernel costs only itself, so its
                    // pack keeps serving whichever siblings this build can dispatch.
                    HIPDNN_PLUGIN_LOG_ERROR(
                        "ingestor: " << describeDescriptor("kernel", kernel.name, kernel.id)
                                     << " declares a source kind this build has no adapter for;"
                                        " only EMBEDDED_SOURCE and KPACK are implemented,"
                                        " dropping it");
                    continue;
                }

                // RFC 0017 §8.6: an accepted kernel is always launchable. A handler launches
                // exactly the launches it declares, so a kernel carrying any other set --
                // fewer, more, or the same number under other names -- is dropped here,
                // before applicability, rather than failing at plan build. It claims no
                // metadata tuple, so it cannot hide a sibling that can launch.
                const std::set<std::string> kernelLaunches = launchNamesOf(kernel.sources);
                if(kernelLaunches != handlerLaunches)
                {
                    const auto spell = [](const std::set<std::string>& names) {
                        if(names.empty())
                        {
                            return std::string("{} (one launch, 'kernel_source')");
                        }
                        std::string text = "{";
                        for(const auto& name : names)
                        {
                            text += (text.size() > 1 ? ", " : "") + name;
                        }
                        return text + "}";
                    };
                    HIPDNN_PLUGIN_LOG_ERROR(
                        "ingestor: " << describeDescriptor("kernel", kernel.name, kernel.id)
                                     << " carries the launches " << spell(kernelLaunches)
                                     << ", but the dispatch handler of "
                                     << describeDescriptor("pack", pack.name, pack.id)
                                     << " launches " << spell(handlerLaunches)
                                     << "; a variant with a different launch set belongs in its"
                                        " own pack, dropping it");
                    continue;
                }

                // A declarative launch runs precompiled code only: its formulas carry no
                // compile options, so source compiled at plan-build time has nothing to read.
                // And it marshals the arguments its args_signature lists, so a kernel whose
                // packaged signature disagrees in count, kind or size could never launch. A
                // packaged signature that records argument names must also carry the
                // authored names in order, or the launch would pass operands to the wrong
                // parameters; clang records none for an `extern "C"` kernel, and those
                // arguments match on kind and size alone. An empty packaged signature is a
                // kernel that takes no arguments.
                if(packLaunch != nullptr)
                {
                    if(kernel.source.kind == KernelSourceKind::EMBEDDED_SOURCE)
                    {
                        HIPDNN_PLUGIN_LOG_ERROR(
                            "ingestor: " << describeDescriptor("kernel", kernel.name, kernel.id)
                                         << " is EMBEDDED_SOURCE, but "
                                         << describeDescriptor("pack", pack.name, pack.id)
                                         << " launches it through a declarative UDD, which runs"
                                            " precompiled kernels only; dropping it");
                        continue;
                    }
                    const auto& packaged = kernel.source.signature;
                    const auto& declared = packLaunch->signature();
                    const bool agrees
                        = std::equal(packaged.begin(),
                                     packaged.end(),
                                     declared.begin(),
                                     declared.end(),
                                     [](const KernelArgument& lhs, const KernelArgument& rhs) {
                                         return lhs.kind == rhs.kind && lhs.size == rhs.size
                                                && (lhs.name.empty() || lhs.name == rhs.name);
                                     });
                    if(!agrees)
                    {
                        HIPDNN_PLUGIN_LOG_ERROR(
                            "ingestor: "
                            << describeDescriptor("kernel", kernel.name, kernel.id)
                            << " takes the arguments " << describeKernelSignature(packaged)
                            << ", but the declarative UDD of "
                            << describeDescriptor("pack", pack.name, pack.id) << " passes "
                            << describeKernelSignature(declared) << "; dropping it");
                        continue;
                    }
                }

                auto key = completeMetadata(slot.schema, kernel);
                // A kernel that declared no arch of its own runs wherever its pack does;
                // one that declared a narrower list claims only that. Claiming by the
                // kernel rather than the pack is what lets two kernels of ONE pack share a
                // tuple under disjoint arch -- one implementation per capability -- while
                // still catching two that compete at the same arch tier on a device.
                // Kernels at different tiers do not collide: the better tier wins.
                std::vector<std::string> kernelArch = kernel.arch.empty() ? pack.arch : kernel.arch;
                MetadataTupleValues tuple;
                tuple.reserve(key.size());
                for(const auto& entry : key)
                {
                    tuple.push_back(entry.second);
                }
                // try_emplace, not operator[], only because misc-const-correctness
                // misreads the operator[] form here and demands a const map.
                if(!claim(archesClaimingId.try_emplace(kernel.id).first->second,
                          kernelArch,
                          archOverlaps))
                {
                    refuse("kernel '" + toString(kernel.id)
                           + "' is declared twice on an arch both declarations reach; a kernel id "
                           + "names one candidate and must be unique per device");
                    break;
                }
                if(_slotted)
                {
                    claimedIds.push_back(kernel.id);
                }
                MetadataTupleValues claimedTuple;
                if(_slotted)
                {
                    claimedTuple = tuple;
                }
                if(!claim(archesClaimingTuple.try_emplace(std::move(tuple)).first->second,
                          kernelArch,
                          archesCompete))
                {
                    refuse("kernel '" + toString(kernel.id)
                           + "' duplicates the metadata tuple of another kernel under schema '"
                           + slot.schema.name
                           + "' at the same arch tier on a device both reach; a better tier "
                           + "shadows a worse one, so equal tiers cannot be told apart");
                    break;
                }
                if(_slotted)
                {
                    claimedTuples.push_back(std::move(claimedTuple));
                }

                packDefinitions.push_back(KernelDefinition{kernel.id,
                                                           pack.id,
                                                           pack.dispatchId,
                                                           kernel.source,
                                                           std::move(key),
                                                           kernel.priority,
                                                           std::move(kernelArch),
                                                           kernel.originDirectory,
                                                           kernel.name,
                                                           kernel.treeRoot,
                                                           kernel.sources,
                                                           // prepareDefinitions() fills these
                                                           // in once every slot is indexed.
                                                           nullptr,
                                                           nullptr,
                                                           packLaunch});
            }

            if(!refusal.empty())
            {
                // Newest claim first: a key claimed twice by this pack holds both entries, and
                // the later one is last.
                for(auto it = claimedIds.rbegin(); it != claimedIds.rend(); ++it)
                {
                    archesClaimingId.at(*it).pop_back();
                }
                for(auto it = claimedTuples.rbegin(); it != claimedTuples.rend(); ++it)
                {
                    archesClaimingTuple.at(*it).pop_back();
                }
                packDefinitions.clear();
                HIPDNN_PLUGIN_LOG_ERROR("ingestor: slot '" << slot.name << "' drops pack "
                                                           << toString(pack.id) << ": " << refusal);
            }
            // Pushed even when every kernel was dropped: `definitions` is indexed by pack
            // position, so skipping one entry would bind every later pack's definitions to
            // the wrong pack and run the last index out of range.
            slot.definitions.push_back(std::move(packDefinitions));

            std::vector<ArchKernelCount> counts;
            for(const auto& definition : slot.definitions.back())
            {
                const auto group
                    = std::find_if(counts.begin(), counts.end(), [&definition](const auto& count) {
                          return count.arch == definition.arch;
                      });
                if(group == counts.end())
                {
                    counts.push_back({definition.arch, 1});
                }
                else
                {
                    ++group->kernels;
                }
            }
            slot.kernelsByArch.push_back(std::move(counts));
        }

        buildOrdinalDomains(slot);
    }

    /// The value set of every non-integer metadata field of @p slot, in the order that numbers
    /// it (RFC 0019 §13.2: a knob is an int64, so non-`INT` fields are addressed by index).
    ///
    /// Spans every pack of the slot, not one device's catalog, so an index means the same
    /// kernel on every graph. Ordered by `std::variant`'s `<`; `uhd_gen/addressing.py` must
    /// derive the same indices.

    static void buildOrdinalDomains(SlotState& slot)
    {
        for(const auto& field : slot.schema.fields)
        {
            if(field.type == MetadataType::INT)
            {
                continue;
            }

            std::set<MetadataValue> observed;
            for(const auto& packDefinitions : slot.definitions)
            {
                for(const auto& definition : packDefinitions)
                {
                    const auto it = definition.metadata.find(field.name);
                    if(it != definition.metadata.end())
                    {
                        observed.insert(it->second);
                    }
                }
            }
            if(!observed.empty())
            {
                slot.ordinalDomains.emplace(
                    field.name, std::vector<MetadataValue>(observed.begin(), observed.end()));
            }
        }
    }

    /// A kernel's metadata values with @p schema's defaults filled in; the completed
    /// tuple, not the descriptor id, is the catalog key.

    static MetadataValues completeMetadata(const MetadataSchema& schema,
                                           const KernelDescriptor& kernel)
    {
        MetadataValues complete;

        for(const auto& field : schema.fields)
        {
            const auto it = kernel.metadata.find(field.name);

            if(it == kernel.metadata.end())
            {
                if(!field.defaultValue.has_value())
                {
                    throw std::invalid_argument("kernel '" + toString(kernel.id)
                                                + "' omits metadata field '" + field.name
                                                + "', which declares no default");
                }
                complete.emplace(field.name, *field.defaultValue);
                continue;
            }

            if(metadataTypeOf(it->second) != field.type)
            {
                throw std::invalid_argument("kernel '" + toString(kernel.id)
                                            + "' supplies metadata field '" + field.name
                                            + "' with a value of the wrong type");
            }
            complete.emplace(field.name, it->second);
        }

        for(const auto& [name, value] : kernel.metadata)
        {
            if(complete.find(name) == complete.end())
            {
                throw std::invalid_argument("kernel '" + toString(kernel.id)
                                            + "' supplies metadata field '" + name
                                            + "', which its engine's metadata schema does "
                                              "not declare");
            }
        }

        return complete;
    }

    /// Pack pruning and matchers both read the device, so nothing can be answered without one.
    /// Checked once here rather than in every provider's matchers, where an omission is
    /// invisible.

    /// Runs each pack's KernelPrepareFn, if one of its kernel-scoped matchers registers
    /// one, over every definition of the pack, once. A pack may have at most one: its
    /// kernels carry a single payload.
    /// @throws std::invalid_argument a pack lists two matchers with different preparers.
    void prepareDefinitions()
    {
        for(auto& slot : _slots)
        {
            for(size_t packIndex = 0; packIndex < slot.packs.size(); ++packIndex)
            {
                const auto& pack = slot.packs[packIndex];
                KernelPrepareFn prepare = nullptr;
                for(const auto& matcherId : pack.matcherIds)
                {
                    const auto candidate = _matchers.at(matcherId).prepareFn;
                    if(candidate == nullptr || candidate == prepare)
                    {
                        continue;
                    }
                    if(prepare != nullptr)
                    {
                        throw std::invalid_argument("pack '" + toString(pack.id)
                                                    + "' lists two kernel-scoped matchers with "
                                                      "different kernel preparers; a kernel "
                                                      "carries one prepared payload");
                    }
                    prepare = candidate;
                }
                if(prepare == nullptr)
                {
                    continue;
                }
                for(auto& definition : slot.definitions[packIndex])
                {
                    definition.prepared = prepare(definition);
                    definition.preparedBy = prepare;
                }
            }
        }
    }

    /// Every kernel-scoped matcher of every slot whose symbol also names a
    /// CandidateFilterFn, resolved once, like the matchers: the registry is immutable
    /// once the provider loaded, and absence means no refinement.
    void resolveCandidateFilters()
    {
        std::unordered_set<DescriptorId, DescriptorIdHash> visited;
        for(const auto& slot : _slots)
        {
            for(const auto& pack : slot.packs)
            {
                for(const auto& matcherId : pack.matcherIds)
                {
                    const auto& matcher = _matchers.at(matcherId);
                    // A declarative matcher names no symbol a filter could be registered under.
                    if(matcher.descriptor.scope != MatchScope::KERNEL
                       || matcher.descriptor.criteria != nullptr
                       || !visited.insert(matcherId).second)
                    {
                        continue;
                    }
                    const auto filter
                        = CandidateFilterRegistry::tryResolve(matcher.descriptor.matchSymbol);
                    if(filter == nullptr)
                    {
                        continue;
                    }
                    ResolvedCandidateFilter resolved{matcherId,
                                                     describeDescriptor("matcher",
                                                                        matcher.descriptor.name,
                                                                        matcher.descriptor.id),
                                                     filter,
                                                     {}};
                    for(const auto& otherSlot : _slots)
                    {
                        for(const auto& other : otherSlot.packs)
                        {
                            if(std::find(
                                   other.matcherIds.begin(), other.matcherIds.end(), matcherId)
                               != other.matcherIds.end())
                            {
                                resolved.listingPacks.insert(other.id);
                            }
                        }
                    }
                    _candidateFilters.push_back(std::move(resolved));
                }
            }
        }
    }

    bool _slotted;
    /// In launch order; exactly one, unnamed, for an unslotted engine.
    std::vector<SlotState> _slots;
    /// The bound token holding the shared workspace size; empty when none is declared.
    std::string _sharedWorkspaceToken;
    std::unordered_map<DescriptorId, ResolvedMatcher, DescriptorIdHash> _matchers;
    std::unordered_map<DescriptorId, ResolvedDispatch<THandle>, DescriptorIdHash> _dispatches;
    ResolvedGraphMatch _graphMatch;
    /// Every kernel-scoped matcher whose symbol also names a CandidateFilterFn, in the
    /// order the packs first list them. Resolved at construction, like the matchers: the
    /// registry is immutable once the provider loaded, and absence means no refinement.
    std::vector<ResolvedCandidateFilter> _candidateFilters;
    /// True when any UMD is declarative, so a catalog build resolves `$device.*` for it.
    bool _readsCriteria = false;
};

template <typename THandle>
class KernelIngestorStateManager
{
public:
    /// How many (graph, device) catalogs to retain; eviction costs a rematch, never a
    /// wrong answer.
    static constexpr size_t DEFAULT_CATALOG_CACHE_CAPACITY = 256;

    /// How many benchmarked rankings to retain in memory (RFC 0019 §9.2). An evicted record is
    /// re-read from the on-disk shard, so eviction costs at most one redundant sweep.
    static constexpr size_t DEFAULT_WINNER_CACHE_CAPACITY = 4096;

    /// An unslotted engine: one implicit slot.
    /// @throws std::invalid_argument bad pack reference, or two kernels sharing a metadata tuple
    ///         that compete at the same arch tier on a device.
    /// @throws std::runtime_error a native UMD or the engine's graph_match names a symbol
    ///         this build does not ship.
    ///
    /// Matcher, dispatch, and graph_match symbols resolve here, eagerly, so a missing
    /// one excludes this engine at construction instead of throwing later from
    /// isApplicable(). Declarative criteria arrive already compiled.
    /// @param describedBy Names the engine in the graph_match resolution failure, which
    ///        is the only one of the three that has no descriptor of its own to name:
    ///        the symbol lives on the UED, so without this the diagnostic would carry
    ///        the symbol string alone.
    /// @param engine The engine's identity; composes the on-disk winner-cache shard path and
    ///        the version half of every `CatalogKey`. An empty name disables the disk cache.
    ///
    /// Carries only the `native` arm of `graph_match`. An empty symbol means none. Pass a
    /// GraphMatch (see engineGraphMatch()) to serve a `nodes` pattern.
    KernelIngestorStateManager(MetadataSchema schema,
                               std::vector<MatchDescriptor> matchers,
                               std::vector<DispatchDescriptor> dispatches,
                               std::vector<KernelDescriptorPack> packs,
                               std::shared_ptr<IKernelHeuristic> heuristic,
                               const std::string& graphMatchSymbol,
                               const std::string& describedBy = {},
                               size_t catalogCacheCapacity = DEFAULT_CATALOG_CACHE_CAPACITY,
                               EngineIdentity engine = {},
                               size_t winnerCacheCapacity = DEFAULT_WINNER_CACHE_CAPACITY)
        : KernelIngestorStateManager(
              std::make_shared<const KernelIngestorSharedState<THandle>>(std::move(schema),
                                                                         std::move(matchers),
                                                                         std::move(dispatches),
                                                                         std::move(packs),
                                                                         std::move(heuristic),
                                                                         graphMatchSymbol,
                                                                         describedBy),
              catalogCacheCapacity,
              std::move(engine),
              winnerCacheCapacity)
    {
    }

    /// A slotted engine: @p slots in launch order. As the unslotted constructor, except that a
    /// pack breaking a per-slot uniqueness rule (a metadata tuple repeated within a slot, a
    /// kernel id repeated on overlapping arches within a slot) is dropped with an ERROR instead
    /// of thrown (RFC 0021 §8). A kernel id shared by two slots is the loader's to refuse.
    /// @param matchers, dispatches Shared by every slot's packs.
    /// @param sharedWorkspaceToken The bound token holding the shared region's size (RFC 0021
    ///        §6); empty when the engine declares none.
    /// @throws std::invalid_argument as the unslotted constructor, and a slot list that is
    ///         empty or repeats a name.
    ///
    /// Carries only the `native` arm of `graph_match`. An empty symbol means none. Pass a
    /// GraphMatch (see engineGraphMatch()) to serve a `nodes` pattern.
    KernelIngestorStateManager(std::vector<KernelSlotInput> slots,
                               std::vector<MatchDescriptor> matchers,
                               std::vector<DispatchDescriptor> dispatches,
                               const std::string& graphMatchSymbol,
                               std::string sharedWorkspaceToken = {},
                               const std::string& describedBy = {},
                               size_t catalogCacheCapacity = DEFAULT_CATALOG_CACHE_CAPACITY,
                               EngineIdentity engine = {},
                               size_t winnerCacheCapacity = DEFAULT_WINNER_CACHE_CAPACITY)
        : KernelIngestorStateManager(std::make_shared<const KernelIngestorSharedState<THandle>>(
                                         std::move(slots),
                                         std::move(matchers),
                                         std::move(dispatches),
                                         graphMatchSymbol,
                                         std::move(sharedWorkspaceToken),
                                         describedBy),
                                     catalogCacheCapacity,
                                     std::move(engine),
                                     winnerCacheCapacity)
    {
    }

    /// An unslotted engine whose graph_match may be either arm: std::monostate for none, a
    /// NativeGraphMatch resolved here through GraphMatchRegistry, or a compiled `nodes`
    /// pattern. engineGraphMatch() builds the right one from an EngineDescriptor.
    /// Otherwise as the unslotted constructor that takes a symbol.
    /// @throws std::invalid_argument as that constructor, or a null compiled graph pattern.
    ///
    /// @p graphMatch is deduced, so a braced `{}` cannot reach this constructor: it selects
    /// the symbol constructor, where it means no graph_match.
    /// Introduced in hipdnn_plugin_sdk 1.2.0.
    template <typename TGraphMatch, typename = decltype(GraphMatch(std::declval<TGraphMatch>()))>
    KernelIngestorStateManager(MetadataSchema schema,
                               std::vector<MatchDescriptor> matchers,
                               std::vector<DispatchDescriptor> dispatches,
                               std::vector<KernelDescriptorPack> packs,
                               std::shared_ptr<IKernelHeuristic> heuristic,
                               TGraphMatch graphMatch,
                               const std::string& describedBy = {},
                               size_t catalogCacheCapacity = DEFAULT_CATALOG_CACHE_CAPACITY,
                               EngineIdentity engine = {},
                               size_t winnerCacheCapacity = DEFAULT_WINNER_CACHE_CAPACITY)
        : KernelIngestorStateManager(std::make_shared<const KernelIngestorSharedState<THandle>>(
                                         std::move(schema),
                                         std::move(matchers),
                                         std::move(dispatches),
                                         std::move(packs),
                                         std::move(heuristic),
                                         GraphMatch(std::move(graphMatch)),
                                         describedBy),
                                     catalogCacheCapacity,
                                     std::move(engine),
                                     winnerCacheCapacity)
    {
    }

    /// A slotted engine whose graph_match may be either arm, as the unslotted GraphMatch
    /// constructor. Otherwise as the slotted constructor that takes a symbol.
    /// Introduced in hipdnn_plugin_sdk 1.2.0.
    template <typename TGraphMatch, typename = decltype(GraphMatch(std::declval<TGraphMatch>()))>
    KernelIngestorStateManager(std::vector<KernelSlotInput> slots,
                               std::vector<MatchDescriptor> matchers,
                               std::vector<DispatchDescriptor> dispatches,
                               TGraphMatch graphMatch,
                               std::string sharedWorkspaceToken = {},
                               const std::string& describedBy = {},
                               size_t catalogCacheCapacity = DEFAULT_CATALOG_CACHE_CAPACITY,
                               EngineIdentity engine = {},
                               size_t winnerCacheCapacity = DEFAULT_WINNER_CACHE_CAPACITY)
        : KernelIngestorStateManager(std::make_shared<const KernelIngestorSharedState<THandle>>(
                                         std::move(slots),
                                         std::move(matchers),
                                         std::move(dispatches),
                                         GraphMatch(std::move(graphMatch)),
                                         std::move(sharedWorkspaceToken),
                                         describedBy),
                                     catalogCacheCapacity,
                                     std::move(engine),
                                     winnerCacheCapacity)
    {
    }

    /// A manager over @p state, which another manager may already be serving: nothing is
    /// resolved, completed or validated again, so this is O(1) in the number of kernels. The
    /// caches (catalog, calibrated rankings, verdicts, winner records, program records, shard
    /// latches) are this manager's own.
    /// @param engine As above; an empty name disables the on-disk winner cache.
    /// @throws std::invalid_argument @p state is null.
    explicit KernelIngestorStateManager(
        std::shared_ptr<const KernelIngestorSharedState<THandle>> state,
        size_t catalogCacheCapacity = DEFAULT_CATALOG_CACHE_CAPACITY,
        EngineIdentity engine = {},
        size_t winnerCacheCapacity = DEFAULT_WINNER_CACHE_CAPACITY)
        : _state(requireState(std::move(state)))
        , _slotted(_state->isSlotted())
        , _slots(_state->slots())
        , _sharedWorkspaceToken(_state->sharedWorkspaceToken())
        , _matchers(_state->matchers())
        , _dispatches(_state->dispatches())
        , _graphMatch(_state->graphMatch())
        , _catalogCache(catalogCacheCapacity)
        // Same key and capacity as _catalogCache: both answer for (graph, device, engine
        // version). Kept outside `Catalog` because no matcher, scorer or formula reads it.
        , _calibratedCache(catalogCacheCapacity)
        , _verdictCache(catalogCacheCapacity)
        , _engine(std::move(engine))
        , _logPrefix("ingestor: engine '" + _engine.name + "' ")
        , _winnerCache(winnerCacheCapacity)
        , _programCache(winnerCacheCapacity)
        , _slotCatalogIds(catalogCacheCapacity)
    {
    }

    /// Not relocatable: the members below alias into *_state, and the engine's plan
    /// builder holds a reference to this manager.
    KernelIngestorStateManager(const KernelIngestorStateManager&) = delete;
    KernelIngestorStateManager& operator=(const KernelIngestorStateManager&) = delete;
    KernelIngestorStateManager(KernelIngestorStateManager&&) = delete;
    KernelIngestorStateManager& operator=(KernelIngestorStateManager&&) = delete;
    ~KernelIngestorStateManager() = default;

    /// The immutable state this manager serves, for building another manager over it.
    const std::shared_ptr<const KernelIngestorSharedState<THandle>>& sharedState() const
    {
        return _state;
    }

    static std::shared_ptr<const KernelIngestorSharedState<THandle>>
        requireState(std::shared_ptr<const KernelIngestorSharedState<THandle>> state)
    {
        if(state == nullptr)
        {
            throw std::invalid_argument("kernel ingestor state manager requires a shared state");
        }
        return state;
    }

    /// Whether the engine declares slots (RFC 0021); an unslotted engine has one implicit slot.
    bool isSlotted() const
    {
        return _slotted;
    }

    /// How many slots select kernels: one for an unslotted engine.
    size_t slotCount() const
    {
        return _slots.size();
    }

    /// The slot's name; empty for an unslotted engine's implicit slot.
    const std::string& slotName(size_t slot) const
    {
        return slotAt(slot).name;
    }

    /// The index of the slot named @p name; nullopt when none has that name.
    std::optional<size_t> slotIndex(const std::string& name) const
    {
        const auto found
            = std::find_if(_slots.begin(), _slots.end(), [&name](const SlotState& slot) {
                  return slot.name == name;
              });
        return found == _slots.end()
                   ? std::nullopt
                   : std::optional<size_t>(static_cast<size_t>(found - _slots.begin()));
    }

    /// The metadata schema slot @p slot's kernels declare.
    const MetadataSchema& slotSchema(size_t slot) const
    {
        return slotAt(slot).schema;
    }

    /// The `shared_workspace` token; empty when the engine declares none.
    const std::string& sharedWorkspaceToken() const
    {
        return _sharedWorkspaceToken;
    }

    /// The unslotted engine's schema.
    /// @throws std::logic_error on a slotted engine; use slotSchema().
    const MetadataSchema& metadataSchema() const
    {
        requireUnslotted("metadataSchema");
        return _slots.front().schema;
    }

    /// Graph bindings only: the L1 path never constructs or ranks a kernel catalog.
    std::optional<BoundTokens> graphBindings(const MatchContext& context) const
    {
        return evaluateGraphMatch(context);
    }

    /// Calibrated model scores for exact configuration prediction, never cached timings.
    ///
    /// @param full Every kernel the matchers admitted, before any knob pin; also carries the
    ///        bound tokens the scorer reads.
    /// @param filtered What survived the knob pin and workspace limit, in @p full's order.
    /// @param modelId Set to the id of the model that produced the scores.
    ///
    /// Always ranks @p full and restricts the result to @p filtered (RFC 0019 §5 step 8,
    /// §9.2), so a pinned and an unpinned request cannot disagree on the winner.
    std::vector<ScoredKernel>
        calibratedRanking(const Catalog& full,
                          const std::vector<const KernelDefinition*>& filtered,
                          const MatchContext& context,
                          std::string& modelId) const
    {
        requireUnslotted("calibratedRanking");
        const auto key = cacheKey(context);
        if(key.has_value())
        {
            if(auto cached = _calibratedCache.get(*key); cached.has_value())
            {
                modelId = std::move(cached->modelId);
                return restrictRanking(cached->ranking, filtered);
            }
        }

        const auto ranking = _slots.front().heuristic->calibratedRanking(full, context, modelId);

        if(key.has_value() && !ranking.empty())
        {
            // Not memoized when empty: empty means "cannot calibrate", and caching it would
            // make a miss and a hit indistinguishable.
            _calibratedCache.put(*key, CalibratedRanking{ranking, modelId});
        }
        return restrictRanking(ranking, filtered);
    }

    /// The model calibratedRanking() would use for @p metric on @p arch, from bindings alone.
    /// Empty for a slotted engine: a slot ranker predicts no time (RFC 0021 §7).
    std::string calibratedModelId(const std::string& metric, const std::string& arch) const
    {
        return _slotted ? std::string{} : _slots.front().heuristic->calibratedModelId(metric, arch);
    }

    /// Whether the engine accepts the graph and device @p context names, and why not. For an
    /// unslotted engine that is whether its catalog is non-empty; for a slotted engine, whether
    /// every slot's is and the shared-workspace token is valid (RFC 0021 §3 rule 2, §6). A
    /// slotted engine's graph match runs once per catalog build, however many slots ask.
    SlotProgramVerdict slotProgramVerdict(const MatchContext& context) const
    {
        if(!_slotted)
        {
            SlotProgramVerdict verdict;
            verdict.applicable = !catalogFor(_slots.front(), 0, context).entries.empty();
            if(!verdict.applicable)
            {
                verdict.declineReason = "no kernel applies to the graph";
            }
            return verdict;
        }
        if(!deviceResolved(context))
        {
            return {false, "no device resolved or the device reports no gcnArchName", 0};
        }
        const auto key = cacheKey(context);
        if(key.has_value())
        {
            if(auto cached = _verdictCache.get(*key); cached.has_value())
            {
                HIPDNN_PLUGIN_LOG_TRACE(_logPrefix << "catalog cache hit for device "
                                                   << context.deviceId);
                if(!cached->applicable)
                {
                    logCachedDecline(context, cached->declineReason);
                }
                return std::move(*cached);
            }
        }
        auto built = buildSlotted(context);
        auto verdict = built.verdict;
        storeSlotted(context, key, std::move(built));
        return verdict;
    }

    /// Whether the engine accepts the graph and device @p context names; slotProgramVerdict()
    /// carries the reason when it does not.
    bool isApplicable(const MatchContext& context) const
    {
        return slotProgramVerdict(context).applicable;
    }

    std::vector<const KernelDefinition*> unsortedDefinitions(const MatchContext& context) const
    {
        requireUnslotted("unsortedDefinitions");
        return catalogFor(_slots.front(), 0, context).entries;
    }

    /// The unranked catalog and the state matching bound, from one lookup.
    Catalog unsortedCatalog(const MatchContext& context) const
    {
        requireUnslotted("unsortedCatalog");
        return catalogFor(_slots.front(), 0, context);
    }

    /// Slot @p slot's unranked catalog. Every slot's catalog is empty when graph_match declines
    /// the graph or the `shared_workspace` token is invalid. A slot with no applicable kernel
    /// leaves the other slots' catalogs populated, so an empty or non-empty catalog does not say
    /// whether the engine applies: slotProgramVerdict() is the authority.
    Catalog unsortedCatalog(size_t slot, const MatchContext& context) const
    {
        return catalogFor(slotAt(slot), slot, context);
    }

    /// nullopt when the graph supplies no usable content key (no or unverifiable
    /// `bytes()`); such a graph is rematched on every call. Device comes from the
    /// context, not a separate argument, so one device's catalog never caches under
    /// another's key. The engine version comes from this manager. The ranking metric is
    /// part of the key because both orders depend on it (RFC 0019 §11.4); the registry's
    /// own name is stored because the key outlives the request. @p slot names the slot a
    /// catalog belongs to; empty for an unslotted engine and for a slotted engine's
    /// engine-wide entries, its verdict.
    std::optional<CatalogKey> cacheKey(const MatchContext& context,
                                       std::string_view slot = {}) const
    {
        hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphContentKey graph{context.graph};
        const auto* metric = hipdnn_data_sdk::utilities::findRankingMetric(context.rankingMetric);
        if(!graph.isUsable() || metric == nullptr)
        {
            return std::nullopt;
        }

        const auto& flatGraph = context.graph.getGraph();
        std::vector<int64_t> tensorUids;
        if(const auto* tensors = flatGraph.tensors(); tensors != nullptr)
        {
            tensorUids.reserve(tensors->size());
            for(const auto* tensor : *tensors)
            {
                tensorUids.push_back(tensor->uid());
            }
        }
        return CatalogKey{std::move(graph),
                          CatalogGraphFields::of(flatGraph),
                          std::move(tensorUids),
                          context.deviceId,
                          _engine.version,
                          metric->name,
                          std::string(slot)};
    }

    // The staged entry points below answer what `isApplicable(context)` answers, in pieces a
    // caller can spread across threads. Each expects a context that already passed catalogFor's
    // device guard, and @p key built by cacheKey() from it, with no slot.

    /// The cached verdict for @p key, read in place without copying the catalog; nullopt on a
    /// miss. A slotted engine's verdict cache holds the engine's verdict, an unslotted engine's
    /// catalog cache its catalog.
    std::optional<bool> cachedVerdict(const MatchContext& context, const CatalogKey& key) const
    {
        std::string declineReason;
        const auto verdict = _slotted
                                 ? _verdictCache.visit(key,
                                                       [&](const SlotProgramVerdict& cached) {
                                                           declineReason = cached.declineReason;
                                                           return cached.applicable;
                                                       })
                                 : _catalogCache.visit(key, [](const Catalog& catalog) {
                                       return !catalog.entries.empty();
                                   });
        if(verdict.has_value())
        {
            HIPDNN_PLUGIN_LOG_TRACE(_logPrefix << "catalog cache hit for device "
                                               << context.deviceId);
            if(!*verdict)
            {
                logCachedDecline(context, declineReason);
            }
        }
        return verdict;
    }

    /// States that a cached entry reused for @p context is a decline, with the decline reason
    /// @p reason when the cached entry carries one. The engine's own decline line was logged
    /// when the entry was built, so this is what attributes a later call's decline.
    void logCachedDecline(const MatchContext& context, const std::string& reason = {}) const
    {
        HIPDNN_PLUGIN_LOG_INFO(_logPrefix << "reuses its cached decline for device "
                                          << context.deviceId
                                          << (reason.empty() ? "" : ": " + reason));
    }

    /// The graph-level half of a miss: the arch gate of every slot's packs, graph_match and, for
    /// a slotted engine, the `shared_workspace` token check, each run once. nullopt when that
    /// alone settles the engine as declining -- no pack of any slot supports the device,
    /// graph_match declined, or the token is invalid -- which is then cached exactly as
    /// isApplicable() would cache it; otherwise what finishCatalog needs.
    std::optional<CatalogGraphStage> beginCatalog(const MatchContext& context,
                                                  const CatalogKey& key) const
    {
        CatalogGraphStage stage = matchGraph(context);
        if(!anyPackSupportsDevice(stage))
        {
            finishCatalog(context, key, std::move(stage));
            return std::nullopt;
        }
        if(!stage.bound.has_value() || !stage.declineReason.empty())
        {
            if(_slotted)
            {
                finishCatalog(context, key, std::move(stage));
            }
            else
            {
                _catalogCache.putIfAbsent(key, Catalog{});
            }
            return std::nullopt;
        }
        return stage;
    }

    /// The per-variant half of a miss: completes @p stage's catalogs, caches them as catalogFor
    /// would, and returns whether the engine applies. Makes no HIP calls.
    bool finishCatalog(const MatchContext& context,
                       const CatalogKey& key,
                       CatalogGraphStage stage) const
    {
        if(_slotted)
        {
            auto built = finishSlotted(context, std::move(stage));
            const bool applicable = built.verdict.applicable;
            storeSlotted(context, key, std::move(built));
            return applicable;
        }

        Catalog catalog = matchVariants(context, std::move(stage));
        const bool applicable = !catalog.entries.empty();
        // putIfAbsent, as in catalogFor: a racing writer may already hold a sorted one.
        _catalogCache.putIfAbsent(key, std::move(catalog));
        return applicable;
    }

    /// Whether the engine applies to a graph that yields no usable key; matched in full and
    /// never cached, as catalogFor does for such a graph.
    bool applicableUncached(const MatchContext& context) const
    {
        if(_slotted)
        {
            auto built = buildSlotted(context);
            const bool applicable = built.verdict.applicable;
            storeSlotted(context, std::nullopt, std::move(built));
            return applicable;
        }
        return !catalogFor(0, context, std::nullopt).entries.empty();
    }

    /// Matching only, in descriptor-ID order, independent of heuristic/winner state, so a
    /// page walk keeps its order when another caller benchmarks the catalog. Ids are unique
    /// within one device's catalog (validateAndIndexPacks).
    Catalog enumerableCatalog(const MatchContext& context) const
    {
        requireUnslotted("enumerableCatalog");
        return enumerableCatalogOf(0, context);
    }

    /// Slot @p slot's catalog in descriptor-ID order, as enumerableCatalog() for one slot.
    Catalog enumerableCatalog(size_t slot, const MatchContext& context) const
    {
        static_cast<void>(slotAt(slot));
        return enumerableCatalogOf(slot, context);
    }

    /// Every kernel that applies to the graph and device @p context names, best first.
    std::vector<const KernelDefinition*> sortedDefinitions(const MatchContext& context) const
    {
        return sortedCatalog(context).entries;
    }

    /// The ordered catalog and the state matching bound, from one lookup.
    ///
    /// A benchmarked record covering the whole catalog supplies a measured order and
    /// `rank()` is never called; otherwise the heuristic orders it.
    Catalog sortedCatalog(const MatchContext& context) const
    {
        requireUnslotted("sortedCatalog");
        return sortedCatalogOf(0, context);
    }

    /// Slot @p slot's catalog ordered by that slot's ranker, or by declared order without one.
    /// A benchmarked slot record, when one covers the catalog, reorders it (see sortedCatalogOf).
    Catalog sortedCatalog(size_t slot, const MatchContext& context) const
    {
        static_cast<void>(slotAt(slot));
        return sortedCatalogOf(slot, context);
    }

    /// The catalog in measured order, with `measuredRecord` set, when a benchmarked record
    /// covers all of it; otherwise the catalog as cached. Never calls `rank()`.
    ///
    /// Shared by plan build and configuration prediction so they agree that measurement
    /// outranks estimate (RFC 0019 §5 step 9). An adopted record is cached with its order, so
    /// later callers do not depend on the winner cache still holding it.
    Catalog measuredCatalog(const MatchContext& context) const
    {
        requireUnslotted("measuredCatalog");
        return measuredCatalogOf(0, context);
    }

    /// Records @p record under @p key. Whether an existing on-disk ranking for @p key is
    /// kept or replaced depends on @p cause -- see the full rule below.
    ///
    /// Write-back: if this manager has an engine name, the record is also appended to
    /// the on-disk shard. Unlike the in-memory-only read-through path below, this holds
    /// the shard's own file lock across the whole read-then-append sequence as one
    /// critical section -- `_winnerCacheMutex` alone cannot serialize against a second
    /// process sharing the file. @p cause selects the write-back rule and is required,
    /// not defaulted: an existing on-disk entry for the key is adopted as-is and nothing
    /// is written on a fresh miss; on a coverage-triggered re-benchmark, the new ranking
    /// is always appended and supersedes the old one under the reader's last-line-wins
    /// merge, even if the ranking happens to be unchanged. Any disk failure degrades to
    /// in-memory-only, keeping the measurement just taken, logged once per manager.
    void
        recordWinner(const WinnerKey& key, const WinnerRecord& record, WinnerWriteCause cause) const
    {
        // A slot record belongs to a slotted engine, and only slotted engines write v3, so an
        // unslotted engine's shard bytes cannot change.
        if(_slotted == key.slot.empty())
        {
            throw std::logic_error(
                _slotted ? "KernelIngestorStateManager::recordWinner needs a slot on a slotted "
                           "engine; use recordSlotted for a program"
                         : "KernelIngestorStateManager::recordWinner takes no slot on an "
                           "unslotted engine");
        }
        if(_slotted && !slotIndex(key.slot).has_value())
        {
            throw std::invalid_argument("recordWinner: unknown slot '" + key.slot + "'");
        }

        if(record.empty())
        {
            // An all-unusable sweep has nothing to record; an empty record would read
            // as a covered hit for the empty candidate set.
            return;
        }

        if(!key.graph.isUsable())
        {
            // Unkeyable graphs never match on lookup (GraphContentKey::operator==), so
            // storing here would leak memory on an unreachable entry.
            HIPDNN_PLUGIN_LOG_INFO("ingestor: a benchmarked ranking could not be cached "
                                   "because its graph yields no key");
            return;
        }

        WinnerRecord adopted = writeBackToShard(key, record, cause);

        // LRU (RFC 0019 §9.2): a graph executed repeatedly keeps its ranking.
        _winnerCache.put(key, std::move(adopted));
    }

    /// The ranking recorded for @p key (a slot record when `key.slot` is set), or nullopt, as a
    /// copy. A lookup refreshes @p key's recency.
    ///
    /// Read-through: an in-memory miss loads @p key's on-disk shard once per shard (a
    /// per-shard flag guarded by `_winnerCacheMutex`); it never holds a file lock.
    std::optional<WinnerRecord> winnerFor(const WinnerKey& key) const
    {
        if(auto found = _winnerCache.get(key); found.has_value())
        {
            return found;
        }

        loadShardIfAbsent(key.device.properties().gcnArchName);

        return _winnerCache.get(key);
    }

    /// The program record for @p baseKey (whose `slot` MUST be empty), or nullopt.
    ///
    /// Validated at read time, never trusted as stored. A record is returned only if, for every
    /// slot in launch order, it names a kernel that is in that slot's catalog as this manager
    /// last saw it for the graph and device, that slot's record covers every kernel of that
    /// catalog, and the named kernel is that record's winner (first entry). A rewritten slot
    /// record with a different winner, a catalog that gained a kernel the record does not
    /// cover, or a catalog this manager has not seen all yield nullopt. Always nullopt on an
    /// unslotted engine.
    std::optional<ProgramRecord> programFor(const WinnerKey& baseKey) const
    {
        if(!_slotted || !baseKey.slot.empty() || !baseKey.graph.isUsable())
        {
            return std::nullopt;
        }

        loadShardIfAbsent(baseKey.device.properties().gcnArchName);
        auto program = _programCache.get(baseKey);
        if(!program.has_value() || program->picks.size() != _slots.size())
        {
            return std::nullopt;
        }

        for(size_t i = 0; i < _slots.size(); ++i)
        {
            const auto& pick = program->picks[i];
            if(pick.slot != _slots[i].name)
            {
                return std::nullopt;
            }
            WinnerKey slotKey = baseKey;
            slotKey.slot = pick.slot;
            const auto kernels = _slotCatalogIds.get(slotKey);
            const auto record = winnerFor(slotKey);
            if(!kernels.has_value() || !record.has_value() || record->empty()
               || record->front().kernelId != pick.kernelId
               || std::find(kernels->begin(), kernels->end(), pick.kernelId) == kernels->end())
            {
                return std::nullopt;
            }
            const bool covered = std::all_of(
                kernels->begin(), kernels->end(), [&record](const DescriptorId& kernel) {
                    return std::any_of(
                        record->begin(), record->end(), [&kernel](const RankedEntry& entry) {
                            return entry.kernelId == kernel;
                        });
                });
            if(!covered)
            {
                return std::nullopt;
            }
        }
        return program;
    }

    /// Records slotted benchmark results as ONE locked append: each @p slotRecords entry (slot
    /// name, per-slot ranking) is written under @p baseKey (whose `slot` MUST be empty) with its
    /// slot set, and @p program, if present, as the program line. Either part may be absent; an
    /// empty ranking is skipped as in `recordWinner`. @p slotCause and @p programCause have
    /// `recordWinner`'s cause semantics.
    ///
    /// A program line is written only if, once this call's slot records are in, every slot's
    /// record has the program's pick as its winner; otherwise it is dropped (logged), the slot
    /// records are still written, and the in-memory program becomes the shard's last program
    /// line for the key, if any (validated at read time). Slot lines precede the program line, so
    /// a failed append never leaves a program line without its slot records.
    /// @throws std::logic_error on an unslotted engine.
    /// @throws std::invalid_argument @p baseKey names a slot, a record names an unknown slot,
    ///         or @p program does not name every slot once, in launch order.
    void recordSlotted(const WinnerKey& baseKey,
                       const std::vector<std::pair<std::string, WinnerRecord>>& slotRecords,
                       const std::optional<ProgramRecord>& program,
                       WinnerWriteCause slotCause,
                       WinnerWriteCause programCause) const
    {
        requireSlotted("recordSlotted");
        if(!baseKey.slot.empty())
        {
            throw std::invalid_argument("recordSlotted: the base key must not name a slot");
        }
        for(const auto& entry : slotRecords)
        {
            if(!slotIndex(entry.first).has_value())
            {
                throw std::invalid_argument("recordSlotted: unknown slot '" + entry.first + "'");
            }
        }
        if(program.has_value())
        {
            const bool inLaunchOrder
                = program->picks.size() == _slots.size()
                  && std::equal(program->picks.begin(),
                                program->picks.end(),
                                _slots.begin(),
                                [](const ProgramPick& pick, const SlotState& slot) {
                                    return pick.slot == slot.name;
                                });
            if(!inLaunchOrder)
            {
                throw std::invalid_argument(
                    "recordSlotted: the program must name every slot once, in launch order");
            }
        }

        if(!baseKey.graph.isUsable())
        {
            // As recordWinner: an unkeyable graph's record could never be looked up.
            HIPDNN_PLUGIN_LOG_INFO("ingestor: a benchmarked slotted ranking could not be cached "
                                   "because its graph yields no key");
            return;
        }

        auto plan = writeSlottedToShard(baseKey, slotRecords, program, slotCause, programCause);
        for(auto& [slot, record] : plan.slotRecords)
        {
            WinnerKey key = baseKey;
            key.slot = slot;
            _winnerCache.put(key, std::move(record));
        }
        if(plan.program.has_value())
        {
            _programCache.put(baseKey, std::move(*plan.program));
        }
    }

    /// How many rankings are held: slot and whole-graph records, each capped at the winner-cache
    /// capacity, plus program records, capped at the same capacity separately.
    size_t winnerCacheSize() const
    {
        return _winnerCache.size() + _programCache.size();
    }

    /// Is it worth building a WinnerKey for @p gcnArchName? True if the in-memory caches
    /// hold anything, or this arch's shard has not been attempted yet. Probes the
    /// stripped arch, matching how `loadShardIfAbsent()` latches.
    bool mightHaveWinnerFor(const std::string& gcnArchName) const
    {
        const std::lock_guard<std::mutex> guard(_winnerCacheMutex);
        // size(), not empty(): LruCache exposes no empty().
        return _winnerCache.size() != 0 || _programCache.size() != 0
               || _loadedWinnerShards.find(std::string(stripArchFeatures(gcnArchName)))
                      == _loadedWinnerShards.end();
    }

    /// The handler that sizes and launches @p kernel; looked up in place, without
    /// copying the definition.
    /// @throws std::runtime_error if the kernel's dispatch descriptor is unknown.
    const IKernelDispatchHandler<THandle>* dispatchHandlerFor(const KernelDefinition& kernel) const
    {
        const auto it = _dispatches.find(kernel.dispatchId);
        if(it == _dispatches.end())
        {
            throw std::runtime_error("kernel '" + toString(kernel.kernelId)
                                     + "' names unknown dispatch descriptor '"
                                     + toString(kernel.dispatchId) + "'");
        }
        return it->second.handler;
    }

    /// Resolves how to size and launch @p kernel, copying the definition for a plan to
    /// own.
    /// @throws std::runtime_error if the kernel's dispatch descriptor is unknown.
    KernelDispatcher<THandle> getDispatchDetails(const KernelDefinition& kernel) const
    {
        const auto* handler = dispatchHandlerFor(kernel);
        return {kernel, handler};
    }

    /// The distinct values @p field takes across @p kernels, in ranked-first order.
    static std::vector<MetadataValue>
        knobValues(const std::vector<const KernelDefinition*>& kernels, const std::string& field)
    {
        std::vector<MetadataValue> values;
        for(const KernelDefinition* kernel : kernels)
        {
            const auto value = kernel->tryGetMetadata(field);
            if(!value.has_value())
            {
                continue;
            }
            if(std::find(values.begin(), values.end(), *value) == values.end())
            {
                values.push_back(*value);
            }
        }
        return values;
    }

    /// The integer that addresses @p value for metadata field @p field, or nullopt when the
    /// value is not one this engine's kernels carry.
    ///
    /// An `INT` field addresses itself; other types use their index in the field's ordinal
    /// domain (see buildOrdinalDomains). No fallback index: it would address a wrong kernel.
    std::optional<int64_t> knobOrdinal(const std::string& field, const MetadataValue& value) const
    {
        requireUnslotted("knobOrdinal");
        return knobOrdinal(0, field, value);
    }

    /// As knobOrdinal(field, value), over slot @p slot's ordinal domains.
    std::optional<int64_t>
        knobOrdinal(size_t slot, const std::string& field, const MetadataValue& value) const
    {
        if(const auto* intValue = std::get_if<int64_t>(&value))
        {
            return *intValue;
        }

        const auto& ordinalDomains = slotAt(slot).ordinalDomains;
        const auto domain = ordinalDomains.find(field);
        if(domain == ordinalDomains.end())
        {
            return std::nullopt;
        }
        const auto position = std::find(domain->second.begin(), domain->second.end(), value);
        if(position == domain->second.end())
        {
            return std::nullopt;
        }
        return static_cast<int64_t>(std::distance(domain->second.begin(), position));
    }

    /// Does @p kernel's value for @p field carry the pinned ordinal? A kernel lacking the field
    /// does not match.
    bool knobMatches(const KernelDefinition& kernel, const std::string& field, int64_t pinned) const
    {
        requireUnslotted("knobMatches");
        return knobMatches(0, kernel, field, pinned);
    }

    /// As knobMatches(kernel, field, pinned), over slot @p slot's ordinal domains.
    bool knobMatches(size_t slot,
                     const KernelDefinition& kernel,
                     const std::string& field,
                     int64_t pinned) const
    {
        const auto value = kernel.tryGetMetadata(field);
        if(!value.has_value())
        {
            return false;
        }
        const auto ordinal = knobOrdinal(slot, field, *value);
        return ordinal.has_value() && *ordinal == pinned;
    }

    /// Is @p field addressed by an ordinal rather than by its own value? True exactly for a
    /// non-integer field some kernel carries.
    bool isOrdinalKnob(const std::string& field) const
    {
        requireUnslotted("isOrdinalKnob");
        return isOrdinalKnob(0, field);
    }

    /// As isOrdinalKnob(field), over slot @p slot's ordinal domains.
    bool isOrdinalKnob(size_t slot, const std::string& field) const
    {
        const auto& ordinalDomains = slotAt(slot).ordinalDomains;
        return ordinalDomains.find(field) != ordinalDomains.end();
    }

private:
    using SlotState = typename KernelIngestorSharedState<THandle>::SlotState;

    const SlotState& slotAt(size_t slot) const
    {
        if(slot >= _slots.size())
        {
            throw std::out_of_range("slot index " + std::to_string(slot) + " is out of range for "
                                    + std::to_string(_slots.size()) + " slot(s)");
        }
        return _slots[slot];
    }

    /// The slot-less accessors answer for one catalog, which only an unslotted engine has.
    void requireUnslotted(const char* accessor) const
    {
        if(_slotted)
        {
            throw std::logic_error(std::string("KernelIngestorStateManager::") + accessor
                                   + " needs a slot: this engine is slotted");
        }
    }

    /// Orders @p catalog by the record for @p context's graph and device and attaches that
    /// record, when the record fully covers @p catalog; false, leaving @p catalog untouched,
    /// otherwise. @p slot names the slot record to adopt; empty for the whole-graph record of
    /// an unslotted engine.
    ///
    /// @p catalogKey is the catalog key built from @p context. Its graph content is the
    /// winner key's too, so reusing it spares a second verified copy and hash of the graph.
    /// A graph with no key has no bytes to key a record on, and such graphs never match
    /// each other either.

    bool adoptCoveringRecord(Catalog& catalog,
                             const MatchContext& context,
                             const std::optional<CatalogKey>& catalogKey,
                             std::string_view slot = {}) const
    {
        const auto& entries = catalog.entries;
        // Cheap rejection first: mightHaveWinnerFor() accounts for an on-disk shard this
        // process has not read yet, unlike a bare winnerCacheSize() check.
        if(entries.empty() || !catalogKey.has_value()
           || !mightHaveWinnerFor(context.deviceProperties.gcnArchName))
        {
            return false;
        }

        const WinnerKey key{
            catalogKey->graph, DeviceKey{context.deviceProperties}, std::string(slot)};

        auto record = winnerFor(key);
        if(!record.has_value())
        {
            return false;
        }

        auto ordered = orderIfFullyCovered(*record, entries);
        if(!ordered.has_value())
        {
            return false;
        }
        HIPDNN_PLUGIN_LOG_INFO("ingestor: ordered " << ordered->size()
                                                    << " catalog entries from a benchmarked "
                                                       "record; heuristic ranking skipped");
        catalog.entries = std::move(*ordered);
        catalog.measuredRecord = std::make_shared<const WinnerRecord>(std::move(*record));
        catalog.isSorted = true;
        return true;
    }

    /// Remembers which kernels @p slot's @p catalog holds for @p context's graph and device,
    /// so programFor() can compare a program record with the catalogs it is asked about without
    /// a MatchContext. A catalog is a function of (graph, device) for the life of the manager.
    /// @p key is the catalog key built from @p context, when there is one; its graph content
    /// is the record key's too.
    void noteSlotCatalog(const SlotState& slot,
                         const MatchContext& context,
                         const std::optional<CatalogKey>& key,
                         const Catalog& catalog) const
    {
        auto recordKey = slotCatalogKey(context, key);
        if(!recordKey.has_value())
        {
            return;
        }
        recordKey->slot = slot.name;
        putSlotCatalogIds(*recordKey, catalog);
    }

    /// The key every slot's catalog ids are remembered under, before the slot is set; nullopt
    /// when the device is unresolved or the graph carries no usable content key.
    std::optional<WinnerKey> slotCatalogKey(const MatchContext& context,
                                            const std::optional<CatalogKey>& key) const
    {
        if(!deviceResolved(context))
        {
            return std::nullopt;
        }
        WinnerKey recordKey{
            key.has_value()
                ? key->graph
                : hipdnn_flatbuffers_sdk::flatbuffer_utilities::GraphContentKey{context.graph},
            DeviceKey{context.deviceProperties}};
        if(!recordKey.graph.isUsable())
        {
            return std::nullopt;
        }
        return recordKey;
    }

    void putSlotCatalogIds(const WinnerKey& recordKey, const Catalog& catalog) const
    {
        // A catalog is a function of (graph, device) for the life of the manager, so an entry
        // already held is current; no id list is built to replace it.
        if(_slotCatalogIds.visit(recordKey, [](const auto&) { return true; }).has_value())
        {
            return;
        }
        std::vector<DescriptorId> ids;
        ids.reserve(catalog.entries.size());
        for(const KernelDefinition* entry : catalog.entries)
        {
            ids.push_back(entry->kernelId);
        }
        _slotCatalogIds.put(recordKey, std::move(ids));
    }

    void requireSlotted(const char* accessor) const
    {
        if(!_slotted)
        {
            throw std::logic_error(std::string("KernelIngestorStateManager::") + accessor
                                   + " needs a slotted engine");
        }
    }

    /// One memoized full-catalog calibrated ranking, with the id of the model that produced it.
    struct CalibratedRanking
    {
        std::vector<ScoredKernel> ranking;
        std::string modelId;
    };

    /// @p ranking in its own order, keeping only entries naming a kernel in @p candidates.
    /// Dropping rows without reordering is what makes filtering and ranking commute
    /// (RFC 0019 §5 step 8).
    static std::vector<ScoredKernel>
        restrictRanking(const std::vector<ScoredKernel>& ranking,
                        const std::vector<const KernelDefinition*>& candidates)
    {
        std::vector<ScoredKernel> restricted;
        restricted.reserve(std::min(ranking.size(), candidates.size()));
        for(const auto& scored : ranking)
        {
            const bool survived = std::any_of(
                candidates.begin(), candidates.end(), [&scored](const KernelDefinition* kernel) {
                    return kernel->kernelId == scored.kernelId;
                });
            if(survived)
            {
                restricted.push_back(scored);
            }
        }
        return restricted;
    }

    /// Indexes every pack of @p slot: validates its references and builds the KernelDefinition
    /// for each of its kernels. Every field of a definition is context-independent, so this is
    /// the only place they are ever computed: catalogs reference them per query rather
    /// than completing each kernel's metadata again on every graph.
    ///
    /// Uniqueness is per slot. A pack that breaks it is dropped whole, with an ERROR, in a
    /// slotted engine (RFC 0021 §8) and throws in an unslotted one.

    static bool deviceResolved(const MatchContext& context)
    {
        return context.deviceId != NO_DEVICE && !context.deviceProperties.gcnArchName.empty();
    }

    /// Slot @p slotIndex's catalog for @p context, cached. A slotted engine builds every slot's
    /// catalog on a miss, with one graph match, and caches them together.
    Catalog catalogFor(const SlotState& slot, size_t slotIndex, const MatchContext& context) const
    {
        // Pack pruning and matchers both read the device, so nothing below can be
        // answered without one.
        if(!deviceResolved(context))
        {
            const auto* reason = context.deviceId == NO_DEVICE
                                     ? "no device resolved"
                                     : "resolved device reports no gcnArchName";
            HIPDNN_PLUGIN_LOG_INFO(_logPrefix << reason << "; no kernel applies");
            return Catalog{};
        }

        return catalogFor(slotIndex, context, cacheKey(context, slot.name));
    }

    /// The lookup-or-build half of catalogFor, for a caller that already passed its device
    /// guard and built @p key, naming slot @p slotIndex's name, from the same @p context.
    Catalog catalogFor(size_t slotIndex,
                       const MatchContext& context,
                       const std::optional<CatalogKey>& key) const
    {
        if(key.has_value())
        {
            if(auto cached = _catalogCache.get(*key); cached.has_value())
            {
                HIPDNN_PLUGIN_LOG_TRACE(_logPrefix << "catalog cache hit for device "
                                                   << context.deviceId);
                if(!_slotted && cached->entries.empty())
                {
                    logCachedDecline(context);
                }
                // get() already returned a copy; moving out of that local avoids a
                // second one on the hot path.
                return std::move(*cached);
            }
        }
        else
        {
            HIPDNN_PLUGIN_LOG_TRACE(
                "ingestor: graph supplies no content key, so its catalog cannot be cached");
        }

        if(_slotted)
        {
            auto built = buildSlotted(context);
            auto catalog = built.catalogs[slotIndex];
            storeSlotted(context, key, std::move(built));
            return catalog;
        }

        Catalog catalog = buildCatalog(context);
        if(key.has_value())
        {
            // putIfAbsent: another thread may already have installed a sorted catalog
            // here; overwriting with this unsorted one would discard that ranking.
            _catalogCache.putIfAbsent(*key, catalog);
        }

        return catalog;
    }

    Catalog enumerableCatalogOf(size_t slot, const MatchContext& context) const
    {
        auto catalog = catalogFor(_slots[slot], slot, context);
        if(_slotted)
        {
            noteSlotCatalog(_slots[slot], context, std::nullopt, catalog);
        }
        std::sort(catalog.entries.begin(),
                  catalog.entries.end(),
                  [](const KernelDefinition* lhs, const KernelDefinition* rhs) {
                      return lhs->kernelId < rhs->kernelId;
                  });
        return catalog;
    }

    /// Slot @p slotIndex's catalog with its record adopted when one covers it: the slot's own
    /// record for a slotted engine, the whole-graph record for an unslotted one. A benchmarked
    /// record outranks the slot's ranker, and may postdate a cached ranker order (a heuristic
    /// order is provisional, since a sweep can postdate it), so it is looked up even when the
    /// cached catalog is already sorted. An unresolved device's empty catalog is never covered.
    Catalog measuredCatalogOf(size_t slotIndex, const MatchContext& context) const
    {
        const auto& slot = _slots[slotIndex];
        // Same guard as sortedCatalogOf: an unresolved device must not cache under a key a
        // later, resolved call for this device reuses.
        if(!deviceResolved(context))
        {
            return catalogFor(slot, slotIndex, context);
        }
        return measuredCatalogFor(slotIndex, context, cacheKey(context, slot.name));
    }

    /// measuredCatalogOf() for a caller that already built @p key, naming the slot, from
    /// @p context.
    Catalog measuredCatalogFor(size_t slotIndex,
                               const MatchContext& context,
                               const std::optional<CatalogKey>& key) const
    {
        const auto& slot = _slots[slotIndex];
        Catalog catalog = catalogFor(slotIndex, context, key);
        if(_slotted)
        {
            noteSlotCatalog(slot, context, key, catalog);
        }
        if(catalog.measuredRecord == nullptr
           && adoptCoveringRecord(catalog, context, key, slot.name))
        {
            if(key.has_value())
            {
                // put, not putIfAbsent: a measured order replaces a provisional one.
                _catalogCache.put(*key, catalog);
            }
        }
        return catalog;
    }

    Catalog sortedCatalogOf(size_t slotIndex, const MatchContext& context) const
    {
        const auto& slot = _slots[slotIndex];
        // Mirrors catalogFor's own reject guard: cacheKey() below reads graph content
        // and device ordinal, not arch, so without this an unresolved-arch context would
        // cache an empty catalog under the SAME key a later, resolved call for this
        // device reuses -- permanently hiding that device's real catalog.
        if(!deviceResolved(context))
        {
            return catalogFor(slot, slotIndex, context);
        }

        // A benchmarked record (whole-graph, or the slot's own) outranks the ranker.
        const auto key = cacheKey(context, slot.name);
        Catalog catalog = measuredCatalogFor(slotIndex, context, key);
        if(catalog.isSorted)
        {
            return catalog;
        }

        catalog.entries = slot.heuristic->rank(catalog, context);
        catalog.isSorted = true;
        if(key.has_value())
        {
            // put, not putIfAbsent: sorted is strictly better than whatever is cached.
            _catalogCache.put(*key, catalog);
        }
        return catalog;
    }
    /// One graph-scoped criterion's verdict for one (graph, device); memoized per
    /// matcher so a pack's matchers are evaluated only once each.
    struct GraphMatcherVerdict
    {
        bool passed = false;
    };
    using GraphMatcherMemo
        = std::unordered_map<DescriptorId, GraphMatcherVerdict, DescriptorIdHash>;

    /// The engine's binding for @p context, or nullopt when its graph_match declines.
    /// An engine declaring no graph_match binds nothing and never declines.
    std::optional<BoundTokens> evaluateGraphMatch(const MatchContext& context) const
    {
        if(const auto* native = std::get_if<GraphMatchFn>(&_graphMatch))
        {
            return (*native)(context);
        }
        if(const auto* pattern
           = std::get_if<std::shared_ptr<const CompiledGraphPattern>>(&_graphMatch))
        {
            return matchGraphPattern(**pattern, context);
        }
        return BoundTokens{};
    }

    struct SlottedBuild
    {
        std::vector<Catalog> catalogs;
        SlotProgramVerdict verdict;
    };

    /// Builds every slot's catalog from one graph match, then decides the engine's verdict. A
    /// graph_match decline or an invalid shared-workspace token empties every catalog. A slot
    /// with no applicable kernel only sets the decline reason and leaves the other slots'
    /// catalogs populated, so the verdict, not a catalog, says whether the engine applies.
    SlottedBuild buildSlotted(const MatchContext& context) const
    {
        return finishSlotted(context, matchGraph(context));
    }

    /// The per-variant half of buildSlotted(), from @p stage: every slot's catalogs and the
    /// verdict. Reads and writes no winner or ranker state, so it may run on a worker thread.
    SlottedBuild finishSlotted(const MatchContext& context, CatalogGraphStage stage) const
    {
        SlottedBuild built;
        built.catalogs.resize(_slots.size());
        auto& verdict = built.verdict;
        verdict.declineReason = std::move(stage.declineReason);
        const BoundTokens noTokens;
        const BoundTokens& bound = stage.bound.has_value() ? *stage.bound : noTokens;

        if(verdict.declineReason.empty())
        {
            GraphMatcherMemo graphVerdicts;
            for(size_t i = 0; i < _slots.size(); ++i)
            {
                built.catalogs[i]
                    = matchVariants(_slots[i], stage.firstPack[i], context, bound, graphVerdicts);
            }
            for(size_t i = 0; i < _slots.size(); ++i)
            {
                if(built.catalogs[i].entries.empty())
                {
                    verdict.declineReason
                        = "slot '" + _slots[i].name + "' has no applicable kernel";
                    HIPDNN_PLUGIN_LOG_INFO(_logPrefix << "declined the graph on device "
                                                      << context.deviceId << ": "
                                                      << verdict.declineReason);
                    break;
                }
            }
        }
        verdict.applicable = verdict.declineReason.empty();
        verdict.sharedWorkspaceBytes = verdict.applicable ? stage.sharedWorkspaceBytes : 0;

        if(stage.bound.has_value())
        {
            // The slots share one binding; the last takes it, the others copy.
            for(size_t i = 0; i + 1 < built.catalogs.size(); ++i)
            {
                built.catalogs[i].bound = *stage.bound;
            }
            built.catalogs.back().bound = std::move(*stage.bound);
        }
        return built;
    }

    /// Caches @p built: each slot's catalog and the engine's verdict, under @p key (any slot's;
    /// nullopt for a graph with no key, which caches nothing), and remembers each slot's kernel
    /// ids for programFor().
    void storeSlotted(const MatchContext& context,
                      std::optional<CatalogKey> key,
                      SlottedBuild built) const
    {
        if(auto recordKey = slotCatalogKey(context, key); recordKey.has_value())
        {
            for(size_t i = 0; i < _slots.size(); ++i)
            {
                recordKey->slot = _slots[i].name;
                putSlotCatalogIds(*recordKey, built.catalogs[i]);
            }
        }
        if(!key.has_value())
        {
            return;
        }
        for(size_t i = 0; i < _slots.size(); ++i)
        {
            key->slot = _slots[i].name;
            // putIfAbsent, as for an unslotted catalog: a ranked catalog may already be there.
            _catalogCache.putIfAbsent(*key, std::move(built.catalogs[i]));
        }
        key->slot.clear();
        _verdictCache.putIfAbsent(*key, std::move(built.verdict));
    }

    /// Why the shared region @p bound describes is unusable, or empty when it is usable: the
    /// `shared_workspace` token must be a non-negative integer, `ws.scratch_offset` must be
    /// published as that size rounded up to the engine contract's alignment, and every
    /// `ws.<name>.offset` token must be a non-negative integer. @p sharedBytes receives the
    /// token's value when it is. The messages name the token and are stable.
    std::string checkSharedWorkspace(const BoundTokens& bound, size_t& sharedBytes) const
    {
        const auto declared = "shared_workspace token '" + _sharedWorkspaceToken + "'";
        const auto sharedIt = bound.find(_sharedWorkspaceToken);
        if(sharedIt == bound.end())
        {
            return declared + " was not published by the graph match";
        }
        const auto* size = std::get_if<int64_t>(&sharedIt->second);
        if(size == nullptr)
        {
            return declared + " is not an integer";
        }
        if(*size < 0)
        {
            return declared + " is negative (" + std::to_string(*size) + ")";
        }
        const auto aligned = alignSharedWorkspace(static_cast<size_t>(*size));

        const auto scratchIt = bound.find(SCRATCH_OFFSET_TOKEN);
        if(scratchIt == bound.end())
        {
            return std::string(SCRATCH_OFFSET_TOKEN) + " was not published by the graph match";
        }
        const auto* scratchOffset = std::get_if<int64_t>(&scratchIt->second);
        if(scratchOffset == nullptr)
        {
            return std::string(SCRATCH_OFFSET_TOKEN) + " is not an integer";
        }
        if(*scratchOffset < 0 || static_cast<size_t>(*scratchOffset) != aligned)
        {
            return std::string(SCRATCH_OFFSET_TOKEN) + " (" + std::to_string(*scratchOffset)
                   + ") does not equal " + declared + " value " + std::to_string(*size)
                   + " rounded up to " + std::to_string(SHARED_WORKSPACE_ALIGNMENT) + " bytes ("
                   + std::to_string(aligned) + ")";
        }

        // The first offender by name, so the message does not depend on hash order.
        const std::string* badOffset = nullptr;
        for(const auto& [name, value] : bound)
        {
            constexpr std::string_view SUFFIX = ".offset";
            const bool isOffsetToken
                = detail::isWorkspaceToken(name) && name.front() != '$'
                  && name.size() > detail::WORKSPACE_TOKEN_ROOT.size() + SUFFIX.size()
                  && name.compare(name.size() - SUFFIX.size(), SUFFIX.size(), SUFFIX) == 0;
            if(!isOffsetToken)
            {
                continue;
            }
            const auto* offset = std::get_if<int64_t>(&value);
            if((offset == nullptr || *offset < 0) && (badOffset == nullptr || name < *badOffset))
            {
                badOffset = &name;
            }
        }
        if(badOffset != nullptr)
        {
            return "offset token '" + *badOffset + "' is not a non-negative integer";
        }

        sharedBytes = static_cast<size_t>(*size);
        return {};
    }

    /// The arch gate of one slot's @p packIndex-th pack, logging a decline.
    bool packSupportsDevice(const SlotState& slot,
                            size_t packIndex,
                            const MatchContext& context) const
    {
        const auto& pack = slot.packs[packIndex];
        if(archSupports(pack.arch, context.deviceProperties.gcnArchName))
        {
            return true;
        }
        HIPDNN_PLUGIN_LOG_INFO(_logPrefix << "pack " << toString(pack.id)
                                          << " does not support device arch '"
                                          << context.deviceProperties.gcnArchName << "'");
        return false;
    }

    /// Whether some pack of some slot clears the arch gate, which is what graph_match waits for.
    bool anyPackSupportsDevice(const CatalogGraphStage& stage) const
    {
        for(size_t i = 0; i < _slots.size(); ++i)
        {
            if(stage.firstPack[i] < _slots[i].packs.size())
            {
                return true;
            }
        }
        return false;
    }

    /// An unslotted engine's whole catalog: graph_match once and every pack's UMDs, graph-scoped
    /// criteria (memoized across packs) then kernel-scoped ones. The two stages it composes are
    /// one pass over the packs, split where graph_match has run.
    Catalog buildCatalog(const MatchContext& context) const
    {
        CatalogGraphStage stage = matchGraph(context);
        if(anyPackSupportsDevice(stage) && !stage.bound.has_value())
        {
            return Catalog{};
        }
        return matchVariants(context, std::move(stage));
    }

    /// The pack-level arch gate of every slot up to its first pack that clears it, then
    /// graph_match, run lazily there so an engine no pack of which supports the device never
    /// runs it, and for a slotted engine the `shared_workspace` token check. Runs once for the
    /// whole engine, however many slots it has.
    CatalogGraphStage matchGraph(const MatchContext& context) const
    {
        CatalogGraphStage stage;
        stage.firstPack.reserve(_slots.size());
        for(const auto& slot : _slots)
        {
            size_t first = 0;
            while(first < slot.packs.size() && !packSupportsDevice(slot, first, context))
            {
                ++first;
            }
            stage.firstPack.push_back(first);
        }
        if(!anyPackSupportsDevice(stage))
        {
            return stage;
        }

        stage.bound = evaluateGraphMatch(context);
        if(!stage.bound.has_value())
        {
            HIPDNN_PLUGIN_LOG_INFO(_logPrefix << "declined graph_match for device "
                                              << context.deviceId);
            if(_slotted)
            {
                stage.declineReason = "graph_match declined the graph";
            }
            return stage;
        }
        if(_slotted && !_sharedWorkspaceToken.empty())
        {
            stage.declineReason = checkSharedWorkspace(*stage.bound, stage.sharedWorkspaceBytes);
            if(!stage.declineReason.empty())
            {
                HIPDNN_PLUGIN_LOG_ERROR(_logPrefix << "declined the graph on device "
                                                   << context.deviceId << ": "
                                                   << stage.declineReason);
                return stage;
            }
        }

        const auto& deviceArch = context.deviceProperties.gcnArchName;
        for(size_t i = 0; i < _slots.size(); ++i)
        {
            const auto& slot = _slots[i];
            for(size_t packIndex = stage.firstPack[i]; packIndex < slot.packs.size(); ++packIndex)
            {
                if(packIndex != stage.firstPack[i]
                   && !archSupports(slot.packs[packIndex].arch, deviceArch))
                {
                    continue;
                }
                for(const auto& group : slot.kernelsByArch[packIndex])
                {
                    if(archSupports(group.arch, deviceArch))
                    {
                        stage.predictedVariants += group.kernels;
                    }
                }
            }
        }
        return stage;
    }

    /// An unslotted engine's rest of the pass matchGraph began, from @p stage. With no pack
    /// supporting the device this only reports the empty catalog.
    Catalog matchVariants(const MatchContext& context, CatalogGraphStage stage) const
    {
        const BoundTokens noTokens;
        GraphMatcherMemo graphVerdicts;
        Catalog catalog = matchVariants(_slots.front(),
                                        stage.firstPack.front(),
                                        context,
                                        stage.bound.has_value() ? *stage.bound : noTokens,
                                        graphVerdicts);
        if(stage.bound.has_value())
        {
            catalog.bound = std::move(*stage.bound);
        }
        return catalog;
    }

    /// One slot's share of the pass matchGraph began: from @p firstPack on, every pack's
    /// graph-scoped criteria (memoized in @p graphVerdicts, which the slots of one build
    /// share) and its kernels' arch and kernel-scoped matchers. The catalog's `bound` is left
    /// to the caller.
    Catalog matchVariants(const SlotState& slot,
                          size_t firstPack,
                          const MatchContext& context,
                          const BoundTokens& bound,
                          GraphMatcherMemo& graphVerdicts) const
    {
        Catalog catalog;
        // The `$device.*` values criteria read, resolved once per slot's catalog build and
        // only for an engine that has criteria to read them.
        std::optional<CriteriaDevice> criteriaDevice;
        if(_state->readsCriteria())
        {
            criteriaDevice.emplace(context.deviceProperties);
        }
        const MatcherInputs inputs{context, bound, criteriaDevice};

        for(size_t packIndex = firstPack; packIndex < slot.packs.size(); ++packIndex)
        {
            const auto& pack = slot.packs[packIndex];

            // matchGraph already cleared the first pack.
            if(packIndex != firstPack && !packSupportsDevice(slot, packIndex, context))
            {
                continue;
            }

            if(!graphLevelMatchersPass(pack, inputs, graphVerdicts))
            {
                HIPDNN_PLUGIN_LOG_INFO(_logPrefix << "pack " << toString(pack.id)
                                                  << " declined at a graph-scoped matcher");
                continue;
            }

            size_t admitted = 0;
            for(const auto& precomputed : slot.definitions[packIndex])
            {
                // The pack gate above answered for the pack's own list; a kernel that
                // narrowed itself still has to be asked. Restating it for an unrestricted
                // kernel is one empty-list test, and the alternative -- trusting the pack
                // gate for some kernels and not others -- is the kind of conditional that
                // stops being true the next time this loop changes.
                if(!archSupports(precomputed.arch, context.deviceProperties.gcnArchName))
                {
                    HIPDNN_PLUGIN_LOG_INFO(_logPrefix << "kernel " << toString(precomputed.kernelId)
                                                      << " does not support device arch '"
                                                      << context.deviceProperties.gcnArchName
                                                      << "'");
                    continue;
                }

                // Referenced, not rebuilt or copied: every field was settled at
                // construction, and `definitions` never changes after it.
                if(kernelLevelMatchersPass(pack, inputs, precomputed)
                   && declarativeLaunchResolves(inputs, precomputed))
                {
                    catalog.entries.push_back(&precomputed);
                    ++admitted;
                }
            }

            if(admitted == 0)
            {
                HIPDNN_PLUGIN_LOG_INFO(_logPrefix << "pack " << toString(pack.id)
                                                  << " admitted no kernel of "
                                                  << pack.kernels.size()
                                                  << " at the arch gate, a kernel-scoped matcher"
                                                     " or its declarative launch");
                continue;
            }

            HIPDNN_PLUGIN_LOG_INFO(_logPrefix << "pack " << toString(pack.id) << " admitted "
                                              << admitted << " of " << pack.kernels.size()
                                              << " kernel(s) after kernel-scoped matching");
        }

        shadowByArchTier(catalog, context);
        applyCandidateFilters(context, bound, catalog);

        HIPDNN_PLUGIN_LOG_INFO(
            _logPrefix << (_slotted ? "slot '" + slot.name + "' catalog" : "catalog")
                       << " for device " << context.deviceId << " holds " << catalog.entries.size()
                       << " kernel(s) from " << slot.packs.size() << " pack(s)");
        return catalog;
    }

    /// Per metadata tuple, keeps only the entries with the best arch tier for the device.
    /// Runs after matcher admission, so a declined kernel never hides a lower-tier one.
    void shadowByArchTier(Catalog& catalog, const MatchContext& context) const
    {
        auto& entries = catalog.entries;
        if(entries.size() < 2)
        {
            return;
        }

        struct ByMetadata
        {
            bool operator()(const MetadataValues* lhs, const MetadataValues* rhs) const
            {
                return *lhs < *rhs;
            }
        };
        constexpr int SHADOWED = -1;
        std::vector<int> tiers;
        tiers.reserve(entries.size());
        std::map<const MetadataValues*, size_t, ByMetadata> winners;
        for(size_t i = 0; i < entries.size(); ++i)
        {
            tiers.push_back(
                static_cast<int>(archTier(entries[i]->arch, context.deviceProperties.gcnArchName)
                                     .value_or(ArchTier::UNRESTRICTED)));
            const auto [it, inserted] = winners.try_emplace(&entries[i]->metadata, i);
            if(!inserted && tiers[i] < tiers[it->second])
            {
                it->second = i;
            }
        }

        bool anyShadowed = false;
        for(size_t i = 0; i < entries.size(); ++i)
        {
            const size_t winner = winners.at(&entries[i]->metadata);
            if(tiers[i] != tiers[winner])
            {
                tiers[i] = SHADOWED;
                anyShadowed = true;
                HIPDNN_PLUGIN_LOG_INFO(_logPrefix << "kernel " << toString(entries[i]->kernelId)
                                                  << " is shadowed by kernel "
                                                  << toString(entries[winner]->kernelId)
                                                  << " at a better arch tier on device "
                                                  << context.deviceProperties.gcnArchName);
            }
        }
        if(!anyShadowed)
        {
            return;
        }

        // Compacted in place, in order: the survivors keep their relative position.
        size_t kept = 0;
        for(size_t i = 0; i < entries.size(); ++i)
        {
            if(tiers[i] != SHADOWED)
            {
                entries[kept++] = entries[i];
            }
        }
        entries.resize(kept);
    }

    /// Each kernel-scoped matcher whose symbol also names a CandidateFilterFn narrows, as
    /// one set, every kernel admitted from the packs listing it. Runs once a slot's packs
    /// have all been matched (after shadowByArchTier), so a set sharded across packs is
    /// refined whole; what stays keeps its order. The filters and their packs were resolved
    /// when the shared state was built.
    void applyCandidateFilters(const MatchContext& context,
                               const BoundTokens& bound,
                               Catalog& catalog) const
    {
        if(catalog.entries.empty())
        {
            return;
        }
        std::vector<bool> keep(catalog.entries.size(), true);
        for(const auto& resolved : _state->candidateFilters())
        {
            std::vector<size_t> indices;
            std::vector<const KernelDefinition*> candidates;
            for(size_t i = 0; i < catalog.entries.size(); ++i)
            {
                if(keep[i] && resolved.listingPacks.count(catalog.entries[i]->packId) != 0)
                {
                    indices.push_back(i);
                    candidates.push_back(catalog.entries[i]);
                }
            }
            if(candidates.empty())
            {
                continue;
            }

            const auto kept = resolved.filter(context, bound, candidates);
            if(kept.size() != candidates.size())
            {
                throw std::runtime_error("the candidate filter of " + resolved.description
                                         + " returned " + std::to_string(kept.size())
                                         + " flag(s) for " + std::to_string(candidates.size())
                                         + " kernel(s)");
            }
            size_t survivors = 0;
            for(size_t i = 0; i < kept.size(); ++i)
            {
                if(kept[i])
                {
                    ++survivors;
                }
                else
                {
                    keep[indices[i]] = false;
                }
            }
            HIPDNN_PLUGIN_LOG_INFO(_logPrefix << "the candidate filter of " << resolved.description
                                              << " kept " << survivors << " of "
                                              << candidates.size() << " kernel(s)");
        }

        if(std::all_of(keep.begin(), keep.end(), [](bool k) { return k; }))
        {
            return;
        }
        size_t kept = 0;
        auto& entries = catalog.entries;
        for(size_t i = 0; i < entries.size(); ++i)
        {
            if(keep[i])
            {
                entries[kept++] = entries[i];
            }
        }
        entries.resize(kept);
    }

    /// What every matcher of one catalog build reads besides the candidate kernel.
    struct MatcherInputs
    {
        const MatchContext& context;
        const BoundTokens& bound;
        /// Set whenever the engine has a declarative UMD.
        const std::optional<CriteriaDevice>& criteriaDevice;
    };

    /// @p kernel is null for a graph-scoped matcher.
    static bool matcherPasses(const ResolvedMatcher& matcher,
                              const MatcherInputs& inputs,
                              const KernelDefinition* kernel)
    {
        if(const auto& criteria = matcher.descriptor.criteria)
        {
            return criteria->passes(CriteriaSymbols(inputs.bound, *inputs.criteriaDevice, kernel));
        }
        return kernel == nullptr ? matcher.graphFn(inputs.context, inputs.bound)
                                 : matcher.kernelFn(inputs.context, inputs.bound, *kernel);
    }

    bool graphLevelMatchersPass(const KernelDescriptorPack& pack,
                                const MatcherInputs& inputs,
                                GraphMatcherMemo& graphVerdicts) const
    {
        for(const auto& matcherId : pack.matcherIds)
        {
            const auto& matcher = _matchers.at(matcherId);
            if(matcher.descriptor.scope != MatchScope::GRAPH)
            {
                continue;
            }

            auto memo = graphVerdicts.find(matcherId);
            if(memo == graphVerdicts.end())
            {
                GraphMatcherVerdict verdict;
                verdict.passed = matcherPasses(matcher, inputs, nullptr);
                memo = graphVerdicts.emplace(matcherId, std::move(verdict)).first;
            }

            if(!memo->second.passed)
            {
                return false;
            }
        }
        return true;
    }

    bool kernelLevelMatchersPass(const KernelDescriptorPack& pack,
                                 const MatcherInputs& inputs,
                                 const KernelDefinition& kernel) const
    {
        for(const auto& matcherId : pack.matcherIds)
        {
            const auto& matcher = _matchers.at(matcherId);
            if(matcher.descriptor.scope != MatchScope::KERNEL)
            {
                continue;
            }
            if(!matcherPasses(matcher, inputs, &kernel))
            {
                return false;
            }
        }
        return true;
    }

    /// False when @p kernel's declarative launch does not resolve for this graph and device:
    /// a formula breaks its rule, a pointer's tensor has no uid, or the launch passes a
    /// limit of the device or of the kernel's code object (CompiledLaunch::resolve() throws
    /// BAD_PARAM). RFC 0017 §8.6 allows no failure after the engine accepted a graph, so the
    /// kernel declines here, as a matcher would, rather than at plan build. A kernel without
    /// a declarative launch passes. Any other failure propagates.
    bool declarativeLaunchResolves(const MatcherInputs& inputs,
                                   const KernelDefinition& kernel) const
    {
        if(kernel.launch == nullptr)
        {
            return true;
        }
        try
        {
            static_cast<void>(kernel.launch->resolve(inputs.context, inputs.bound, kernel));
            return true;
        }
        catch(const HipdnnPluginException& error)
        {
            if(error.getStatus() != HIPDNN_PLUGIN_STATUS_BAD_PARAM)
            {
                throw;
            }
            HIPDNN_PLUGIN_LOG_INFO(_logPrefix << "kernel " << toString(kernel.kernelId)
                                              << " declined: its declarative launch does not "
                                                 "resolve for this graph: "
                                              << error.getMessage());
            return false;
        }
    }

    /// Opens the shard of @p gcnArchName, or logs the failure once and returns empty.
    /// @p deterministicDecline is set when the shard's version does not match: no retry changes
    /// that for the life of the process.
    std::optional<hipdnn_data_sdk::utilities::LineStoreShard>
        openShardLogged(const std::string& gcnArchName, bool& deterministicDecline) const
    {
        using hipdnn_data_sdk::utilities::LineStoreStatus;
        auto [shard, status] = openWinnerCacheShard(_engine, gcnArchName);
        deterministicDecline = status == LineStoreStatus::VERSION_MISMATCH;
        if(status == LineStoreStatus::OK && shard.has_value())
        {
            return std::move(shard);
        }
        logShardFailureOnce(deterministicDecline ? WinnerShardFailureKind::VERSION_MISMATCH
                                                 : WinnerShardFailureKind::OPEN,
                            gcnArchName);
        return std::nullopt;
    }

    /// Loads the on-disk shard covering @p gcnArchName into `_winnerCache` once, tracked
    /// by `_loadedWinnerShards`. File I/O runs with `_winnerCacheMutex` UNHELD, so a slow
    /// disk read never blocks an unrelated call.
    ///
    /// The latch is keyed on the shard's own arch component, not the raw `gcnArchName`:
    /// `stripArchFeatures()` maps several raw arch strings onto one shard, so keying it
    /// raw would decode the same file once per variant.
    ///
    /// Only a shard that was actually read -- or one deterministically declined, which a
    /// version mismatch is for the life of the process -- is latched. A transient open or
    /// read failure is left unlatched so a later lookup retries, rather than disabling
    /// this arch's cache for the manager's lifetime over one blip.
    void loadShardIfAbsent(const std::string& gcnArchName) const
    {
        const std::string shardArch(stripArchFeatures(gcnArchName));

        if(_engine.name.empty() || !_engine.contentIdentified)
        {
            // Without a name there is no shard path, and without content identity no shard
            // tied to the model; latch so later lookups stay in-memory only.
            const std::lock_guard<std::mutex> guard(_winnerCacheMutex);
            _loadedWinnerShards.insert(shardArch);
            return;
        }

        {
            const std::lock_guard<std::mutex> guard(_winnerCacheMutex);
            if(_loadedWinnerShards.find(shardArch) != _loadedWinnerShards.end())
            {
                return;
            }
        }

        std::vector<DecodedWinnerLine> decoded;
        bool attemptSettled = false;
        if(auto shard = openShardLogged(gcnArchName, attemptSettled))
        {
            auto [records, readStatus]
                = hipdnn_data_sdk::utilities::readAllLines(*shard, &decodeWinnerLine);
            if(readStatus == hipdnn_data_sdk::utilities::LineStoreStatus::OK)
            {
                attemptSettled = true;
                decoded = std::move(records);
            }
            else
            {
                logShardFailureOnce(WinnerShardFailureKind::READ, gcnArchName);
            }
        }

        // Latch and merge under one hold, so a concurrent lookup never sees the shard as
        // loaded before its records are merged. `_winnerCache` never takes this mutex.
        const std::lock_guard<std::mutex> guard(_winnerCacheMutex);
        if(!attemptSettled)
        {
            return;
        }
        if(!_loadedWinnerShards.insert(shardArch).second)
        {
            // Another thread's read-through raced this one and already merged.
            return;
        }

        // mergeAbsent() applies last-line-wins and keeps in-memory keys (newer than the file)
        // as one atomic step, so eviction during the merge cannot resurrect a stale ranking.
        // A line of the other engine kind is skipped: an unslotted engine reads whole-graph
        // records only, a slotted one slot records and program lines.
        std::vector<std::pair<WinnerKey, WinnerRecord>> newestFirst;
        std::vector<std::pair<WinnerKey, ProgramRecord>> newestFirstPrograms;
        newestFirst.reserve(decoded.size());
        for(auto it = decoded.rbegin(); it != decoded.rend(); ++it)
        {
            if(!it->key.graph.isUsable())
            {
                // A key whose graph carries no content is not even equal to itself
                // (GraphContentKey::operator==), so it can never be looked up -- and as
                // a non-reflexive key it would violate the cache's KeyEqual requirements.
                continue;
            }
            if(it->program.has_value())
            {
                if(_slotted)
                {
                    newestFirstPrograms.emplace_back(std::move(it->key), std::move(*it->program));
                }
            }
            else if(_slotted == !it->key.slot.empty())
            {
                newestFirst.emplace_back(std::move(it->key), std::move(it->record));
            }
        }
        _winnerCache.mergeAbsent(std::move(newestFirst));
        _programCache.mergeAbsent(std::move(newestFirstPrograms));
    }

    /// A winner-cache shard held under its exclusive lock, with every line it held.
    template <typename TLine>
    struct LockedShard
    {
        hipdnn_data_sdk::utilities::LineStoreShard shard;
        std::vector<TLine> lines;
    };

    /// Opens, locks and reads the on-disk shard of @p gcnArchName, decoding each line with
    /// @p decode. Empty when the engine has no disk cache or any step fails, after logging the
    /// failure once; the caller then keeps its in-memory result. On success the lock is held:
    /// the caller releases it with `unlockLineStore(shard)` once it has appended.
    template <typename TDecode,
              typename TLine = typename std::invoke_result_t<TDecode, std::string_view>::value_type>
    std::optional<LockedShard<TLine>> lockShard(const std::string& gcnArchName,
                                                TDecode decode) const
    {
        if(_engine.name.empty() || !_engine.contentIdentified)
        {
            return std::nullopt;
        }

        bool deterministicDecline = false;
        auto shard = openShardLogged(gcnArchName, deterministicDecline);
        if(!shard.has_value())
        {
            return std::nullopt;
        }

        if(hipdnn_data_sdk::utilities::lockLineStore(*shard)
           != hipdnn_data_sdk::utilities::LineStoreStatus::OK)
        {
            logShardFailureOnce(WinnerShardFailureKind::LOCK, gcnArchName);
            return std::nullopt;
        }

        auto [lines, readStatus] = hipdnn_data_sdk::utilities::readAllLines(*shard, decode);
        if(readStatus != hipdnn_data_sdk::utilities::LineStoreStatus::OK)
        {
            hipdnn_data_sdk::utilities::unlockLineStore(*shard);
            logShardFailureOnce(WinnerShardFailureKind::READ, gcnArchName);
            return std::nullopt;
        }
        return LockedShard<TLine>{std::move(*shard), std::move(lines)};
    }

    /// Write-back: re-reads @p key's shard under its LineStore lock, then applies
    /// @p cause's rule, as one critical section under the shard's own lock (mirrors
    /// `LineStoreLockHelper.cpp`). A fresh miss adopts any existing on-disk record for
    /// @p key as-is and appends nothing; a coverage-triggered re-benchmark always appends
    /// @p record, superseding the old entry under the reader's last-line-wins merge. The
    /// file lock is used rather than `_winnerCacheMutex`, because the racing writer may
    /// be another process.
    ///
    /// A record is never immutable: a shard may hold several lines for one key, and the
    /// reader resolves them last-line-wins (see `loadShardIfAbsent()`), so appending a
    /// newer ranking is how a record is replaced. Without that, a catalog that gains a
    /// kernel could never satisfy the coverage gate again, and every later run would
    /// re-benchmark and discard the result forever.
    ///
    /// @return The on-disk record for @p key, if one already exists AND @p cause is a fresh
    ///     miss -- adopted as-is, so nothing is written; otherwise @p record itself, both
    ///     when it was appended and on every disk failure, since write-back is
    ///     best-effort and the caller's own measurement is the right value to keep in
    ///     memory.
    WinnerRecord
        writeBackToShard(const WinnerKey& key, WinnerRecord record, WinnerWriteCause cause) const
    {
        const auto& gcnArchName = key.device.properties().gcnArchName;
        auto locked = lockShard(gcnArchName, &decodeWinnerRecordLine);
        if(!locked.has_value())
        {
            return record;
        }

        // Last-line-wins, mirroring the reader's merge order: compare against the LAST
        // line for this key, not the first. Once a shard can hold a superseded line, the
        // first match is stale and comparing against it would wrongly adopt it.
        const WinnerRecord* onDiskWinner = nullptr;
        for(const auto& [existingKey, existingRecord] : locked->lines)
        {
            if(existingKey == key)
            {
                onDiskWinner = &existingRecord;
            }
        }

        if(onDiskWinner != nullptr && cause == WinnerWriteCause::FRESH_MISS)
        {
            // Presence, not equality. Two writers racing the same fresh key measure the same
            // candidates and rank them the same way up to noise, so comparing rankings let both
            // append and the shard kept two lines for one graph. A re-benchmark forced by a record
            // that no longer covers the candidate set is the only writer that supersedes.
            hipdnn_data_sdk::utilities::unlockLineStore(locked->shard);
            return *onDiskWinner;
        }

        const auto appendStatus = hipdnn_data_sdk::utilities::appendLine(
            locked->shard, encodeWinnerRecordLine(key, record));
        hipdnn_data_sdk::utilities::unlockLineStore(locked->shard);
        if(appendStatus != hipdnn_data_sdk::utilities::LineStoreStatus::OK)
        {
            logShardFailureOnce(WinnerShardFailureKind::APPEND, gcnArchName);
        }
        return record;
    }

    /// What one `recordSlotted` call settles while holding the shard lock.
    struct SlottedWritePlan
    {
        /// The slot rankings to keep in memory: each one appended, or the on-disk record a fresh
        /// miss adopted.
        std::vector<std::pair<std::string, WinnerRecord>> slotRecords;
        /// The program record to keep in memory: the one given, or on a mismatch the one already
        /// on disk; empty when neither exists or the given one was dropped with none on disk.
        std::optional<ProgramRecord> program;
        /// Encoded lines to append, in order: every slot record, then the program line.
        std::vector<std::string> lines;
    };

    /// What @p slotRecords and @p program contribute, from the lines @p onDisk holds (nullptr
    /// when no shard is usable: the in-memory slot rankings stand in). The rules are
    /// `recordSlotted`'s; last-line-wins over @p onDisk, as in the reader.
    SlottedWritePlan
        planSlottedWrite(const WinnerKey& baseKey,
                         const std::vector<std::pair<std::string, WinnerRecord>>& slotRecords,
                         const std::optional<ProgramRecord>& program,
                         WinnerWriteCause slotCause,
                         WinnerWriteCause programCause,
                         const std::vector<DecodedWinnerLine>* onDisk) const
    {
        std::unordered_map<std::string, const WinnerRecord*> diskSlots;
        const ProgramRecord* diskProgram = nullptr;
        if(onDisk != nullptr)
        {
            for(const auto& line : *onDisk)
            {
                if(line.key.device != baseKey.device || line.key.graph != baseKey.graph)
                {
                    continue;
                }
                if(line.program.has_value())
                {
                    diskProgram = &*line.program;
                }
                else if(!line.key.slot.empty())
                {
                    diskSlots[line.key.slot] = &line.record;
                }
            }
        }

        SlottedWritePlan plan;
        plan.slotRecords.reserve(slotRecords.size());
        plan.lines.reserve(slotRecords.size() + 1);
        for(const auto& [slot, record] : slotRecords)
        {
            if(record.empty())
            {
                // As recordWinner: an all-unusable sweep has nothing to record.
                continue;
            }
            const auto existing = diskSlots.find(slot);
            if(existing != diskSlots.end() && slotCause == WinnerWriteCause::FRESH_MISS)
            {
                plan.slotRecords.emplace_back(slot, *existing->second);
                continue;
            }
            WinnerKey key = baseKey;
            key.slot = slot;
            plan.lines.push_back(encodeWinnerRecordLine(key, record));
            plan.slotRecords.emplace_back(slot, record);
        }

        if(!program.has_value())
        {
            return plan;
        }

        for(const auto& pick : program->picks)
        {
            WinnerRecord inMemory;
            const WinnerRecord* winner = nullptr;
            const auto planned
                = std::find_if(plan.slotRecords.begin(),
                               plan.slotRecords.end(),
                               [&pick](const auto& entry) { return entry.first == pick.slot; });
            if(planned != plan.slotRecords.end())
            {
                winner = &planned->second;
            }
            else if(onDisk != nullptr)
            {
                const auto existing = diskSlots.find(pick.slot);
                winner = existing != diskSlots.end() ? existing->second : nullptr;
            }
            else
            {
                WinnerKey key = baseKey;
                key.slot = pick.slot;
                if(auto cached = _winnerCache.get(key); cached.has_value())
                {
                    inMemory = std::move(*cached);
                    winner = &inMemory;
                }
            }
            if(winner == nullptr || winner->empty() || winner->front().kernelId != pick.kernelId)
            {
                HIPDNN_PLUGIN_LOG_WARN("ingestor: a program record was not written because slot '"
                                       << pick.slot << "' has no record whose winner is kernel '"
                                       << toString(pick.kernelId) << "'");
                // A racing writer may have landed a program line that agrees with the slot
                // records adopted from disk: keep it in memory, where it is validated at read
                // time, so this process does not serve the engine without a program.
                if(diskProgram != nullptr)
                {
                    plan.program = *diskProgram;
                }
                return plan;
            }
        }

        if(diskProgram != nullptr && programCause == WinnerWriteCause::FRESH_MISS)
        {
            plan.program = *diskProgram;
            return plan;
        }
        plan.lines.push_back(encodeProgramLine(baseKey, *program));
        plan.program = *program;
        return plan;
    }

    /// `recordSlotted`'s disk half: reads the shard, plans and appends every line under one hold
    /// of the shard's lock. A disk failure degrades to the in-memory plan, as `writeBackToShard`
    /// does.
    SlottedWritePlan
        writeSlottedToShard(const WinnerKey& baseKey,
                            const std::vector<std::pair<std::string, WinnerRecord>>& slotRecords,
                            const std::optional<ProgramRecord>& program,
                            WinnerWriteCause slotCause,
                            WinnerWriteCause programCause) const
    {
        const auto& gcnArchName = baseKey.device.properties().gcnArchName;
        auto locked = lockShard(gcnArchName, &decodeWinnerLine);
        if(!locked.has_value())
        {
            return planSlottedWrite(
                baseKey, slotRecords, program, slotCause, programCause, nullptr);
        }

        auto plan = planSlottedWrite(
            baseKey, slotRecords, program, slotCause, programCause, &locked->lines);
        for(const auto& line : plan.lines)
        {
            if(hipdnn_data_sdk::utilities::appendLine(locked->shard, line)
               != hipdnn_data_sdk::utilities::LineStoreStatus::OK)
            {
                logShardFailureOnce(WinnerShardFailureKind::APPEND, gcnArchName);
                break;
            }
        }
        hipdnn_data_sdk::utilities::unlockLineStore(locked->shard);
        return plan;
    }

    enum class WinnerShardFailureKind
    {
        OPEN,
        LOCK,
        READ,
        APPEND,
        VERSION_MISMATCH,
    };

    /// Logs @p kind once per manager instance, never per call. Every kind here is a
    /// disk-level decline, never a throw; the caller has already fallen back to
    /// in-memory-only behavior by the time this runs.
    void logShardFailureOnce(WinnerShardFailureKind kind, const std::string& gcnArchName) const
    {
        const std::lock_guard<std::mutex> guard(_winnerCacheMutex);
        if(!_loggedShardFailureKinds.insert(kind).second)
        {
            return;
        }
        switch(kind)
        {
        case WinnerShardFailureKind::OPEN:
            HIPDNN_PLUGIN_LOG_INFO("ingestor: on-disk winner cache could not be opened for "
                                   "engine '"
                                   << _engine.name << "' arch '" << gcnArchName
                                   << "'; on-disk miss, in-memory behavior continues");
            break;
        case WinnerShardFailureKind::LOCK:
            HIPDNN_PLUGIN_LOG_INFO(
                "ingestor: could not lock the on-disk winner cache shard for engine '"
                << _engine.name << "' arch '" << gcnArchName
                << "'; on-disk write-back skipped for this call");
            break;
        case WinnerShardFailureKind::READ:
            HIPDNN_PLUGIN_LOG_INFO("ingestor: on-disk winner cache for engine '"
                                   << _engine.name << "' arch '" << gcnArchName
                                   << "' could not be read; on-disk miss, in-memory behavior "
                                      "continues");
            break;
        case WinnerShardFailureKind::APPEND:
            HIPDNN_PLUGIN_LOG_INFO(
                "ingestor: could not append a benchmarked ranking to the on-disk winner "
                "cache for engine '"
                << _engine.name << "' arch '" << gcnArchName
                << "'; the ranking is kept in-memory only for this process");
            break;
        case WinnerShardFailureKind::VERSION_MISMATCH:
            HIPDNN_PLUGIN_LOG_WARN("ingestor: on-disk winner cache for engine '"
                                   << _engine.name << "' arch '" << gcnArchName
                                   << "' declined: version mismatch; on-disk miss, in-memory "
                                      "behavior continues");
            break;
        default:
            // Unreachable; present because clang-tidy requires an explicit default.
            break;
        }
    }

    /// Shared, immutable, and aliased below: every reference member binds into it.
    std::shared_ptr<const KernelIngestorSharedState<THandle>> _state;
    bool _slotted;
    const std::vector<SlotState>& _slots;
    /// The bound token holding the shared workspace size; empty when none is declared.
    const std::string& _sharedWorkspaceToken;
    const std::unordered_map<DescriptorId, ResolvedMatcher, DescriptorIdHash>& _matchers;
    const std::unordered_map<DescriptorId, ResolvedDispatch<THandle>, DescriptorIdHash>&
        _dispatches;
    const ResolvedGraphMatch& _graphMatch;
    /// Keyed by slot: an unslotted engine's catalogs under the empty slot, a slotted engine's
    /// one entry per slot name.
    mutable LruCache<CatalogKey, Catalog, CatalogKeyHash> _catalogCache;
    /// The full catalog's calibrated ranking; a knob-pinned request restricts it instead of
    /// ranking its own subset (RFC 0019 §9.2).
    mutable LruCache<CatalogKey, CalibratedRanking, CatalogKeyHash> _calibratedCache;
    /// A slotted engine's verdict per (graph, device, engine version, metric), under the empty
    /// slot; built with the slot catalogs by one graph match.
    mutable LruCache<CatalogKey, SlotProgramVerdict, CatalogKeyHash> _verdictCache;

    /// The engine's identity. The name locates the on-disk winner-cache shard (empty disables
    /// it); the revision is the version half of every CatalogKey.
    EngineIdentity _engine;
    std::string _logPrefix;

    /// Separate from _catalogCache so benchmarked rankings and catalogs cannot evict each other.
    mutable LruCache<WinnerKey, WinnerRecord, WinnerKeyHash> _winnerCache;
    /// A slotted engine's program records, keyed by the whole-graph key (empty slot). Its own
    /// cache at the same capacity, so program records and slot records are each LRU-accounted
    /// and neither evicts the other.
    mutable LruCache<WinnerKey, ProgramRecord, WinnerKeyHash> _programCache;
    /// Which kernels each slot's catalog held for a (graph, device), keyed like a slot record.
    /// Lets programFor() check a program record against the catalogs without a MatchContext;
    /// refreshed by every slotted catalog access, so a missing entry means "not seen".
    mutable LruCache<WinnerKey, std::vector<DescriptorId>, WinnerKeyHash> _slotCatalogIds;
    /// Guards the two sets below, not _winnerCache, which locks internally.
    mutable std::mutex _winnerCacheMutex;
    /// Shard arch components (`stripArchFeatures(gcnArchName)`) whose on-disk shard has
    /// been read, or deterministically declined; see loadShardIfAbsent(). Guarded by
    /// _winnerCacheMutex.
    mutable std::unordered_set<std::string> _loadedWinnerShards;
    /// Failure kinds already logged once (see logShardFailureOnce()); guarded by
    /// _winnerCacheMutex.
    mutable std::unordered_set<WinnerShardFailureKind> _loggedShardFailureKinds;
};

} // namespace hipdnn_plugin_sdk::ingestor

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
