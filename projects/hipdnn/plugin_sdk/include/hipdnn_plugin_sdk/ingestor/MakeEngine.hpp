// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <algorithm>
#include <cctype>
#include <exception>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <system_error>
#include <unordered_set>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

#include <hipdnn_data_sdk/utilities/PlatformUtils.hpp>
#include <hipdnn_plugin_sdk/PluginLogging.hpp>
#include <hipdnn_plugin_sdk/ingestor/CompiledGraphPattern.hpp>
#include <hipdnn_plugin_sdk/ingestor/Descriptors.hpp>
#include <hipdnn_plugin_sdk/ingestor/GenericEngine.hpp>
#include <hipdnn_plugin_sdk/ingestor/IDeviceResolver.hpp>
#include <hipdnn_plugin_sdk/ingestor/KernelHeuristicFactory.hpp>
#include <hipdnn_plugin_sdk/ingestor/KernelIngestorStateManager.hpp>
#include <hipdnn_plugin_sdk/interfaces/IEngine.hpp>

/// @file MakeEngine.hpp
/// @brief Builds an engine from a descriptor set; nothing here is operation-specific.
namespace hipdnn_plugin_sdk::ingestor
{

namespace detail
{

/// @p adapter as it enters a selector revision or model hash. The codes are fixed here rather
/// than taken from the enumerator's position, so reordering UhdAdapter cannot change the
/// revision a shipped model records. A new adapter takes the next unused code.
inline int selectorCode(UhdAdapter adapter)
{
    switch(adapter)
    {
    case UhdAdapter::STATIC_ORDER:
        return 0;
    case UhdAdapter::NATIVE:
        return 1;
    case UhdAdapter::TREE_DATA:
        return 2;
    case UhdAdapter::TABLE:
        return 3;
    case UhdAdapter::CUSTOM_LIBRARY:
        return 4;
    case UhdAdapter::LINEAR_DATA:
        return 5;
    case UhdAdapter::MLP_DATA:
        return 6;
    // Required by -Wswitch-default; reached only by an adapter missing from this table.
    default:
        throw std::logic_error("UHD adapter has no selector code");
    }
}

/// @p kind as it enters a selector revision, fixed for the same reason as the adapter codes.
inline int selectorCode(KernelSourceKind kind)
{
    switch(kind)
    {
    case KernelSourceKind::EMBEDDED_SOURCE:
        return 0;
    case KernelSourceKind::KPACK:
        return 1;
    case KernelSourceKind::HSACO_FILE:
        return 2;
    case KernelSourceKind::ROCKE_BUILDER:
        return 3;
    // Required by -Wswitch-default; reached only by a source kind missing from this table.
    default:
        throw std::logic_error("kernel source kind has no selector code");
    }
}

/// What identifies one ranker to a selector revision and to the model hash.
inline nlohmann::json rankerIdentity(const HeuristicDescriptor& descriptor)
{
    return nlohmann::json{{"id", toString(descriptor.id)},
                          {"model_hash", descriptor.modelHash},
                          {"features_hash", descriptor.featuresHash},
                          {"adapter", selectorCode(descriptor.adapter)},
                          {"native", descriptor.nativeSymbol},
                          {"objective", descriptor.objective},
                          {"metric", descriptor.score.metric},
                          {"transform", descriptor.score.transform}};
}

/// What identifies an engine's graph_match to a selector revision: the bare native symbol
/// (empty when the engine declares none), or detail::compiledPatternIdentity() of its
/// compiled pattern. The native arm is the bare string so a native engine keeps the selector
/// revision its trained models record. Two patterns yield equal identities exactly when they
/// compare equal.
inline nlohmann::json graphMatchIdentity(const EngineDescriptor& engine)
{
    return engine.graphMatchPattern ? compiledPatternIdentity(*engine.graphMatchPattern)
                                    : nlohmann::json(engine.graphMatchNativeSymbol);
}

} // namespace detail

/// @brief Descriptor dependencies published even before the first L1 model is trained.
inline nlohmann::json enginePredictionProvenance(const DescriptorSet& set)
{
    const auto dependency = [](const auto& descriptor) {
        return nlohmann::json{{"id", toString(descriptor.id)},
                              {"revision",
                               std::to_string(descriptor.revision.major) + "."
                                   + std::to_string(descriptor.revision.minor)}};
    };
    auto provenance = nlohmann::json{{"ued", dependency(set.engine)}};
    if(set.slots.empty())
    {
        provenance["kmd"] = dependency(set.schema);
    }
    else
    {
        // RFC 0021 §9: a slotted engine names every slot's KMD, in launch order, instead of one.
        auto& kmds = provenance["kmds"] = nlohmann::json::array();
        for(const auto& slot : set.slots)
        {
            auto entry = dependency(slot.schema);
            entry["slot"] = slot.name;
            kmds.push_back(std::move(entry));
        }
    }
    provenance["umd"] = nlohmann::json::array();
    for(const auto& matcher : set.matchers)
    {
        provenance["umd"].push_back(dependency(matcher));
    }
    std::sort(provenance["umd"].begin(),
              provenance["umd"].end(),
              [](const auto& lhs, const auto& rhs) { return lhs.at("id") < rhs.at("id"); });
    return provenance;
}

namespace detail
{

/// Writes the rankers of one selection scope (an unslotted engine, or one slot) under
/// @p rankers: per metric, then arch, since which model ranks depends on the request's metric as
/// well as the device (RFC 0019 §11.4), so either changing is a different selector.
inline void describeRankers(
    nlohmann::json& rankers,
    const std::map<std::string, std::map<std::string, HeuristicDescriptor>>& heuristicsByMetric,
    const std::optional<HeuristicDescriptor>& heuristic,
    const std::map<std::string, std::set<std::string>>& unavailableHeuristicArches)
{
    for(const auto& [metric, byArch] : heuristicsByMetric)
    {
        for(const auto& [arch, descriptor] : byArch)
        {
            rankers[metric][arch] = rankerIdentity(descriptor);
        }
    }
    // A set built in memory may carry only its default ranker.
    if(heuristic && !rankers[heuristic->score.metric].contains("default"))
    {
        rankers[heuristic->score.metric]["default"] = rankerIdentity(*heuristic);
    }
    for(const auto& [metric, arches] : unavailableHeuristicArches)
    {
        for(const auto& arch : arches)
        {
            rankers[metric][arch] = "unavailable";
        }
    }
}

/// The key one pack is described under: its id and its arch list.
inline std::string packKey(const KernelDescriptorPack& pack)
{
    return toString(pack.id) + "/" + nlohmann::json(pack.arch).dump();
}

/// The code object @p source names, as a selector revision sees it: its compiler-independent
/// identity when the packager compiled it, otherwise the digest of its bytes, which are then
/// the kernel itself (RFC 0019 §8.1). The two keys differ, so the two forms never collide.
inline nlohmann::json codeIdentity(const KernelSource& source)
{
    return source.identity.empty() ? nlohmann::json{{"sha256", source.sha256}}
                                   : nlohmann::json{{"identity", source.identity}};
}

/// Writes @p packs under @p out["packs"], each with its dispatch and every kernel's identity,
/// one entry per launch for a multi-launch kernel.
inline void describePacks(nlohmann::json& out, const std::vector<KernelDescriptorPack>& packs)
{
    for(const auto& pack : packs)
    {
        auto& resolvedPack = out["packs"][packKey(pack)];
        resolvedPack["dispatch"] = toString(pack.dispatchId);
        for(const auto& kernel : pack.kernels)
        {
            auto& value = resolvedPack["kernels"][toString(kernel.id)];
            value = {{"priority", kernel.priority},
                     {"arch", kernel.arch},
                     {"source_kind", selectorCode(kernel.source.kind)},
                     {"entry_point", kernel.source.entryPoint},
                     {"source_file", kernel.source.sourceFile},
                     {"toc_key", kernel.source.tocKey},
                     {"symbol", kernel.source.symbol}};
            value.update(codeIdentity(kernel.source));
            // A multi-launch kernel keeps no `source`: each launch's code object is part of
            // what the selector's ranking was trained against.
            for(const auto& [launch, source] : kernel.sources)
            {
                auto& described = value["sources"][launch];
                described = {{"toc_key", source.tocKey}, {"symbol", source.symbol}};
                described.update(codeIdentity(source));
            }
            for(const auto& [name, metadata] : kernel.metadata)
            {
                value["metadata"][name] = metadataValueToJson(metadata);
            }
        }
    }
}

/// Writes the code-object digest of every kernel in @p packs under @p out["packs"], one per
/// launch for a multi-launch kernel.
inline void describeCodeObjects(nlohmann::json& out, const std::vector<KernelDescriptorPack>& packs)
{
    for(const auto& pack : packs)
    {
        auto& kernels = out["packs"][packKey(pack)];
        for(const auto& kernel : pack.kernels)
        {
            auto& value = kernels[toString(kernel.id)];
            value["sha256"] = kernel.source.sha256;
            for(const auto& [launch, source] : kernel.sources)
            {
                value["sources"][launch] = source.sha256;
            }
        }
    }
}

} // namespace detail

/// The prefix of every generic selector revision; the rest is the sha256 of the selector's
/// compact JSON.
constexpr const char* GENERIC_SELECTOR_REVISION_PREFIX = "generic-untuned-v1/";

/// @brief The document engineSelectorRevision() digests: every input of the selector, by name.
///
/// A slotted engine's selector adds a `slots` array in launch order: each slot's name, KMD,
/// knobs, rankers and packs, so renaming, reordering or retuning a slot is a different selector
/// (RFC 0021 §9). An unslotted engine's selector is unchanged.
///
/// Two builds' documents compared side by side name the inputs that moved the revision, which
/// the revision alone cannot: a model records only the digest.
inline nlohmann::json engineSelectorDocument(const DescriptorSet& set)
{
    auto selector = enginePredictionProvenance(set);
    selector["selector"] = "generic-untuned-v1";
    selector["graph_match"] = detail::graphMatchIdentity(set.engine);
    selector["knobs"] = set.engine.knobs;
    selector["rankers"] = nlohmann::json::object();
    detail::describeRankers(
        selector["rankers"], set.heuristicsByMetric, set.heuristic, set.unavailableHeuristicArches);
    for(const auto& matcher : set.matchers)
    {
        selector["matchers"][toString(matcher.id)] = matcher.matchSymbol;
    }
    for(const auto& dispatch : set.dispatches)
    {
        selector["dispatches"][toString(dispatch.id)] = dispatch.dispatchSymbol;
    }
    detail::describePacks(selector, set.packs);
    if(!set.slots.empty())
    {
        selector["shared_workspace"] = set.engine.sharedWorkspaceToken;
        selector["slots"] = nlohmann::json::array();
        for(size_t i = 0; i < set.slots.size(); ++i)
        {
            const auto& slot = set.slots[i];
            nlohmann::json described{{"name", slot.name}, {"rankers", nlohmann::json::object()}};
            // The knobs live on the UED's slot, which a set built in memory may not carry.
            described["knobs"] = i < set.engine.slots.size() ? set.engine.slots[i].knobs
                                                             : std::vector<std::string>{};
            detail::describeRankers(described["rankers"],
                                    slot.heuristicsByMetric,
                                    slot.heuristic,
                                    slot.unavailableHeuristicArches);
            detail::describePacks(described, slot.packs);
            selector["slots"].push_back(std::move(described));
        }
    }
    return selector;
}

/// @brief Stable selector identity, including ranker provenance but never evaluating L2: the
/// digest of engineSelectorDocument().
inline std::string engineSelectorRevision(const DescriptorSet& set)
{
    return GENERIC_SELECTOR_REVISION_PREFIX + uhd::sha256(engineSelectorDocument(set).dump());
}

/// @brief Digest of the bytes of every code object @p set loads (RFC 0019 §8.1
/// `codegen_revision`).
///
/// Moves with any rebuilt code object, including one only a compiler change rebuilt, which the
/// selector revision does not see for a kernel with an identity. A model that records another
/// codegen revision still binds; the engine warns that it was measured on other code objects.
/// Introduced in hipdnn_plugin_sdk 1.2.0.
inline std::string engineCodegenRevision(const DescriptorSet& set)
{
    auto codeObjects = nlohmann::json::object();
    detail::describeCodeObjects(codeObjects, set.packs);
    if(!set.slots.empty())
    {
        codeObjects["slots"] = nlohmann::json::array();
        for(const auto& slot : set.slots)
        {
            auto described = nlohmann::json{{"name", slot.name}};
            detail::describeCodeObjects(described, slot.packs);
            codeObjects["slots"].push_back(std::move(described));
        }
    }
    return "generic-codegen-v1/" + uhd::sha256(codeObjects.dump());
}

/// @brief What an engine's L1 binding compares a model's `trained_against` to: the descriptor
/// dependencies of enginePredictionProvenance, plus the engine's codegen_revision.
/// Introduced in hipdnn_plugin_sdk 1.2.0.
inline nlohmann::json engineBindingProvenance(const DescriptorSet& set)
{
    auto provenance = enginePredictionProvenance(set);
    provenance["codegen_revision"] = engineCodegenRevision(set);
    return provenance;
}

/// @brief Writes `{"engine", "selector_revision", "selector"}` for @p set into @p dir as
///        `<engine name>.selector.json`, every character of the name outside
///        `[A-Za-z0-9._-]` replaced by `_`.
/// @return The file written.
/// @throws std::runtime_error The directory cannot be created or the file written.
inline std::filesystem::path writeEngineSelector(const DescriptorSet& set,
                                                 const std::filesystem::path& dir)
{
    auto fileName = set.engine.name;
    std::replace_if(
        fileName.begin(),
        fileName.end(),
        [](unsigned char character) {
            return std::isalnum(character) == 0 && character != '.' && character != '_'
                   && character != '-';
        },
        '_');
    const auto description = engineSelectorDocument(set);
    const nlohmann::json document{
        {"engine", set.engine.name},
        {"selector_revision", GENERIC_SELECTOR_REVISION_PREFIX + uhd::sha256(description.dump())},
        {"selector", description}};

    std::error_code error;
    std::filesystem::create_directories(dir, error);
    const auto path = dir / (fileName + ".selector.json");
    std::ofstream file(path, std::ios::binary | std::ios::trunc);
    file << document.dump(2) << '\n';
    if(error || !file)
    {
        throw std::runtime_error("cannot write the selector of engine '" + set.engine.name + "' to "
                                 + path.string());
    }
    return path;
}

namespace detail
{

/// The revision makeEngine() gives an engine; when SELECTOR_DUMP_DIR_ENV names a directory,
/// the selector is written there too. A failed write is logged, never fatal: it is a
/// diagnostic, and the engine is served either way.
inline std::string servedSelectorRevision(const DescriptorSet& set)
{
    const auto dir = hipdnn_data_sdk::utilities::getEnv(SELECTOR_DUMP_DIR_ENV);
    if(!dir.empty())
    {
        try
        {
            const auto path = writeEngineSelector(set, dir);
            HIPDNN_PLUGIN_LOG_INFO("ingestor: wrote the selector of engine '"
                                   << set.engine.name << "' to " << path.string());
        }
        catch(const std::exception& error)
        {
            HIPDNN_PLUGIN_LOG_WARN("ingestor: " << SELECTOR_DUMP_DIR_ENV << ": " << error.what());
        }
    }
    return engineSelectorRevision(set);
}

} // namespace detail

namespace detail
{

/// The digest of every ranker one selection scope can resolve, or empty when it has none.
inline nlohmann::json rankersIdentity(
    const std::map<std::string, std::map<std::string, HeuristicDescriptor>>& heuristicsByMetric,
    const std::optional<HeuristicDescriptor>& heuristic)
{
    // An ordered map, so the digest does not depend on hash-table iteration order. Keyed by
    // metric and arch together: one UHD per (metric, arch key).
    std::map<std::string, nlohmann::json> rankers;
    for(const auto& [metric, byArch] : heuristicsByMetric)
    {
        const std::string metricPrefix = metric + "@";
        for(const auto& [arch, descriptor] : byArch)
        {
            rankers.emplace(metricPrefix + arch, rankerIdentity(descriptor));
        }
    }
    if(heuristic)
    {
        rankers.emplace(heuristic->score.metric + "@default", rankerIdentity(*heuristic));
    }
    return rankers.empty() ? nlohmann::json() : nlohmann::json(rankers);
}

/// Whether every ranker of one selection scope has a content identity: a ranker that names an
/// artifact needs a digest of it.
inline bool rankersContentIdentified(
    const std::map<std::string, std::map<std::string, HeuristicDescriptor>>& heuristicsByMetric,
    const std::optional<HeuristicDescriptor>& heuristic)
{
    const auto identified = [](const HeuristicDescriptor& descriptor) {
        return descriptor.modelArtifactPath.empty() || !descriptor.modelHash.empty();
    };
    for(const auto& byMetric : heuristicsByMetric)
    {
        for(const auto& byArch : byMetric.second)
        {
            if(!identified(byArch.second))
            {
                return false;
            }
        }
    }
    return !heuristic || identified(*heuristic);
}

} // namespace detail

/// @brief The engine facts a cached ranking's validity depends on, for `EngineIdentity`.
///
/// Digests every heuristic @p set can resolve: the per-arch choice happens at first
/// rank(), but the cache directory is not arch-keyed. Kernels are excluded; a new kernel is
/// the coverage gate's concern. Empty when an unslotted engine ships no heuristic.
///
/// A slotted engine hashes its slots' rankers in launch order, each under its slot name, so the
/// hash changes when any slot's ranker does and when the slots are reordered or renamed
/// (RFC 0021 §9). It is never empty for a slotted engine, even when no slot has a ranker.
inline std::string engineModelHash(const DescriptorSet& set)
{
    if(set.slots.empty())
    {
        const auto rankers = detail::rankersIdentity(set.heuristicsByMetric, set.heuristic);
        return rankers.is_null() ? std::string{} : uhd::sha256(rankers.dump());
    }

    auto slotRankers = nlohmann::json::array();
    for(const auto& slot : set.slots)
    {
        auto rankers = detail::rankersIdentity(slot.heuristicsByMetric, slot.heuristic);
        slotRankers.push_back(nlohmann::json{{"slot", slot.name}, {"rankers", std::move(rankers)}});
    }
    return uhd::sha256(slotRankers.dump());
}

/// @brief Whether every ranker @p set can resolve has a content identity.
///
/// False when one names an artifact but carries no digest: none was declared and no bytes
/// were present to digest at load. engineModelHash() cannot version such a model, so the
/// persistent winner cache is declined for the engine (EngineIdentity::contentIdentified). For
/// a slotted engine, every slot's rankers are checked.
inline bool engineContentIdentified(const DescriptorSet& set)
{
    if(set.slots.empty())
    {
        return detail::rankersContentIdentified(set.heuristicsByMetric, set.heuristic);
    }
    return std::all_of(set.slots.begin(), set.slots.end(), [](const SlotDescriptorSet& slot) {
        return detail::rankersContentIdentified(slot.heuristicsByMetric, slot.heuristic);
    });
}

/// @brief What identifies this engine to the caches that outlive one ranking.
///
/// The `uhdId` of a slotted engine is the UED id: the engine has one ranker per slot and none
/// of its own (RFC 0021 §9).
inline EngineIdentity engineIdentity(const DescriptorSet& set)
{
    // Read off the descriptor (the loader keeps it in step with DescriptorSet::heuristic) so
    // a set built in memory still identifies its cache directory.
    std::string uhdId;
    if(!set.slots.empty())
    {
        uhdId = toString(set.engine.id);
    }
    else if(set.engine.heuristicId.has_value())
    {
        uhdId = toString(*set.engine.heuristicId);
    }
    else if(set.heuristic)
    {
        uhdId = toString(set.heuristic->id);
    }
    EngineIdentity identity{set.engine.name, set.engine.revision, uhdId, engineModelHash(set)};
    identity.contentIdentified = engineContentIdentified(set);
    return identity;
}

/// As the makeStateManager() overload that takes a symbol, declared below, except that
/// @p graphMatchArg may be either arm of `graph_match`: std::monostate for none, a
/// NativeGraphMatch, or a compiled `nodes` pattern. Pass engineGraphMatch(set.engine),
/// read before @p set is moved, to serve whichever arm the UED declares.
/// @throws std::invalid_argument a null compiled graph pattern, or as the overload that takes
///         a symbol.
/// Introduced in hipdnn_plugin_sdk 1.2.0.
template <typename THandle,
          typename TGraphMatch,
          typename = decltype(GraphMatch(std::declval<TGraphMatch>()))>
std::unique_ptr<KernelIngestorStateManager<THandle>> makeStateManager(DescriptorSet set,
                                                                      TGraphMatch graphMatchArg,
                                                                      std::string describedBy = {},
                                                                      EngineIdentity engine = {},
                                                                      std::vector<std::string> knobs
                                                                      = {})
{
    GraphMatch graphMatch(std::move(graphMatchArg));
    if(describedBy.empty())
    {
        describedBy = describeDescriptor("engine", set.engine.name, set.engine.id);
    }
    if(engine.name.empty())
    {
        engine = engineIdentity(set);
    }
    if(knobs.empty())
    {
        knobs = set.engine.knobs;
    }
    if(!set.slots.empty())
    {
        const std::vector<std::string> noKnobs;
        std::vector<KernelSlotInput> slots;
        slots.reserve(set.slots.size());
        for(size_t i = 0; i < set.slots.size(); ++i)
        {
            auto& slot = set.slots[i];
            const auto slotFields = slot.schema.fieldNames();
            const auto& slotKnobs
                = i < set.engine.slots.size() ? set.engine.slots[i].knobs : noKnobs;
            const auto slotDescription = describedBy + " slot '" + slot.name + "'";
            auto heuristic = makeKernelHeuristic(slot.heuristic,
                                                 slotDescription,
                                                 slotKnobs,
                                                 slotFields,
                                                 slot.heuristicsByMetric,
                                                 slot.unavailableHeuristicArches,
                                                 /*reserveWorkspaceTokens=*/true);
            slots.push_back(KernelSlotInput{std::move(slot.name),
                                            std::move(slot.schema),
                                            std::move(slot.packs),
                                            std::move(heuristic)});
        }
        return std::make_unique<KernelIngestorStateManager<THandle>>(
            std::move(slots),
            std::move(set.matchers),
            std::move(set.dispatches),
            std::move(graphMatch),
            set.engine.sharedWorkspaceToken,
            describedBy,
            KernelIngestorStateManager<THandle>::DEFAULT_CATALOG_CACHE_CAPACITY,
            std::move(engine));
    }
    // Read before `set.schema` is moved below: a moved-from schema declares no fields and
    // would fail RFC 0019 §6.3 check 2 for every model reading `$kernel.*`.
    const auto kmdFields = set.schema.fieldNames();
    auto heuristic = makeKernelHeuristic(set.heuristic,
                                         describedBy,
                                         knobs,
                                         kmdFields,
                                         set.heuristicsByMetric,
                                         set.unavailableHeuristicArches);
    return std::make_unique<KernelIngestorStateManager<THandle>>(
        std::move(set.schema),
        std::move(set.matchers),
        std::move(set.dispatches),
        std::move(set.packs),
        std::move(heuristic),
        std::move(graphMatch),
        describedBy,
        KernelIngestorStateManager<THandle>::DEFAULT_CATALOG_CACHE_CAPACITY,
        std::move(engine));
}

/// Takes @p set by value so a caller building both an engine and its state manager
/// builds the set once.
/// @param graphMatchSymbol The engine's `graph_match` native symbol; empty means the
///        engine declares none and binds no tokens.
/// @param describedBy Names the engine in the graph_match resolution failure and in the
///        warning an engine shipping no heuristic gets. Defaulted from @p set, but a
///        caller that already moved `set.engine` out must pass it, or both name nothing.
/// @param engine The engine's identity, locating its winner-cache shard and versioning its
///        catalog cache. Defaulted from @p set; pass it if `set.engine` was moved out, or
///        the disk cache is disabled.
/// @param knobs The UED's declared knobs for RFC 0019 §6.3 check 2. Defaulted from @p set;
///        pass it if `set.engine` was moved out, or the check passes vacuously.
///
/// A set with `slots` builds a slotted manager, each slot's ranker built against that slot's own
/// KMD fields and knobs (RFC 0021 §6).
///
/// Carries only the `native` arm of `graph_match`. An empty symbol means none. Pass a
/// GraphMatch (see engineGraphMatch()) to serve a `nodes` pattern.
/// @throws std::invalid_argument when `set.engine` has a `nodes` pattern, which a symbol
///         cannot carry; a braced `{}` selects this overload too. Pass
///         engineGraphMatch(set.engine) to serve the pattern, or GraphMatch{} or
///         std::monostate{} to opt out of graph matching.
template <typename THandle>
std::unique_ptr<KernelIngestorStateManager<THandle>>
    makeStateManager(DescriptorSet set,
                     const std::string& graphMatchSymbol,
                     std::string describedBy = {},
                     EngineIdentity engine = {},
                     std::vector<std::string> knobs = {})
{
    if(set.engine.graphMatchPattern != nullptr)
    {
        throw std::invalid_argument(
            describeDescriptor("engine", set.engine.name, set.engine.id)
            + " declares a graph_match `nodes` pattern, which a graph_match symbol cannot "
              "carry; pass engineGraphMatch(set.engine) to serve the pattern, or GraphMatch{} "
              "or std::monostate{} to opt out of graph matching");
    }
    return makeStateManager<THandle>(std::move(set),
                                     detail::graphMatchFromNativeSymbol(graphMatchSymbol),
                                     std::move(describedBy),
                                     std::move(engine),
                                     std::move(knobs));
}

/// @param deviceResolver Held by reference by the engine; providers use a
///        process-lifetime static.
template <typename THandle, typename TSettings, typename TContext>
std::unique_ptr<IEngine<THandle, TSettings, TContext>>
    makeEngine(DescriptorSet set, const IDeviceResolver<THandle>& deviceResolver)
{
    // Each read of the UED is its own statement, sequenced before the moves below:
    // reading engine/describedBy/identity inside the same call as a move would be
    // unsequenced and could read an already-moved-from (empty) engine, silently
    // disabling the disk cache.
    auto describedBy = describeDescriptor("engine", set.engine.name, set.engine.id);
    auto identity = engineIdentity(set);
    auto knobs = set.engine.knobs;
    // The two prediction maps bind to const& parameters, so they are const and passed as they
    // are; std::move there would not avoid a copy.
    const auto predictions = std::move(set.enginePredictionsByMetric);
    const auto unavailablePredictionArches = std::move(set.unavailableEnginePredictionArches);
    auto provenance = engineBindingProvenance(set);
    auto selectorRevision = detail::servedSelectorRevision(set);
    auto engine = set.engine;
    auto graphMatch = engineGraphMatch(set.engine);
    return std::make_unique<GenericEngine<THandle, TSettings, TContext>>(
        std::move(engine),
        makeStateManager<THandle>(std::move(set),
                                  std::move(graphMatch),
                                  std::move(describedBy),
                                  std::move(identity),
                                  std::move(knobs)),
        deviceResolver,
        predictions,
        unavailablePredictionArches,
        std::move(selectorRevision),
        std::move(provenance));
}

/// The engine for @p set over a state manager already built from it, e.g. the one
/// loadValidatedDescriptorSets built while validating that set. @p set supplies the UED,
/// the engine-prediction bindings and the selector identity; its packs already belong to
/// @p stateManager and are not copied.
/// @throws std::invalid_argument @p stateManager is null.
template <typename THandle, typename TSettings, typename TContext>
std::unique_ptr<IEngine<THandle, TSettings, TContext>>
    makeEngine(const DescriptorSet& set,
               std::unique_ptr<KernelIngestorStateManager<THandle>> stateManager,
               const IDeviceResolver<THandle>& deviceResolver)
{
    // GenericEngine dereferences the state manager while constructing, so a null one
    // would be undefined behaviour there rather than an error a caller can catch.
    if(stateManager == nullptr)
    {
        throw std::invalid_argument("kernel ingestor engine requires a state manager");
    }
    return std::make_unique<GenericEngine<THandle, TSettings, TContext>>(
        set.engine,
        std::move(stateManager),
        deviceResolver,
        set.enginePredictionsByMetric,
        set.unavailableEnginePredictionArches,
        detail::servedSelectorRevision(set),
        engineBindingProvenance(set));
}

/// The engine for @p set over @p state, which other engines may already share: a fresh
/// state manager (its own caches, no copy of any kernel) is wrapped around it, so the cost
/// does not grow with the catalog. This is how a provider serves a descriptor set to every
/// Container after loading it once. @p set supplies the UED, the engine identity and the
/// engine-prediction bindings; its packs are not read.
/// @throws std::invalid_argument @p state is null.
template <typename THandle, typename TSettings, typename TContext>
std::unique_ptr<IEngine<THandle, TSettings, TContext>>
    makeEngine(const DescriptorSet& set,
               std::shared_ptr<const KernelIngestorSharedState<THandle>> state,
               const IDeviceResolver<THandle>& deviceResolver)
{
    auto stateManager = std::make_unique<KernelIngestorStateManager<THandle>>(
        std::move(state),
        KernelIngestorStateManager<THandle>::DEFAULT_CATALOG_CACHE_CAPACITY,
        engineIdentity(set));
    return makeEngine<THandle, TSettings, TContext>(set, std::move(stateManager), deviceResolver);
}

} // namespace hipdnn_plugin_sdk::ingestor

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
