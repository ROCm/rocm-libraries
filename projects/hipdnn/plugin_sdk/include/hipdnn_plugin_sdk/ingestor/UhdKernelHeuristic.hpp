// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <unordered_set>
#include <vector>

#include <hipdnn_data_sdk/utilities/RankingMetrics.hpp>
#include <hipdnn_plugin_sdk/PluginLogging.hpp>
#include <hipdnn_plugin_sdk/heuristics/EngineFeatures.hpp>
#include <hipdnn_plugin_sdk/heuristics/uhd/AdapterFactory.hpp>
#include <hipdnn_plugin_sdk/heuristics/uhd/FeatureExtractor.hpp>
#include <hipdnn_plugin_sdk/heuristics/uhd/ScoreTransform.hpp>
#include <hipdnn_plugin_sdk/heuristics/uhd/UhdConfig.hpp>
#include <hipdnn_plugin_sdk/heuristics/uhd/UhdParser.hpp>
#include <hipdnn_plugin_sdk/ingestor/Catalog.hpp>
#include <hipdnn_plugin_sdk/ingestor/Descriptors.hpp>
#include <hipdnn_plugin_sdk/ingestor/IKernelHeuristic.hpp>
#include <hipdnn_plugin_sdk/ingestor/KernelDefinition.hpp>
#include <hipdnn_plugin_sdk/ingestor/KernelFeatureRows.hpp>
#include <hipdnn_plugin_sdk/ingestor/MatchContext.hpp>

/// @file UhdKernelHeuristic.hpp
/// @brief Ranks an engine's kernels with a trained UHD (RFC 0019 §5).
namespace hipdnn_plugin_sdk::ingestor
{

namespace detail
{

/// Lets tests build a UhdKernelHeuristic around an adapter of their own; create() builds
/// adapters only from descriptors. Defined by the tests.
class UhdKernelHeuristicAccess;

inline uhd::FeatureExtractionContext::ValueMap queryVarsFrom(const BoundTokens& bound)
{
    uhd::FeatureExtractionContext::ValueMap vars;
    for(const auto& [name, value] : bound)
    {
        appendFeatureValue(vars, name, value);
    }
    return vars;
}

/// True for a name in a namespace the engine publishes itself: `graph.*` and `device.*`
/// (problemFeatures), `constraint.*` (engineFeatures) and `kernel.*` (kernel metadata).
/// @param reserveWorkspace Also reserves the `ws.*` root, the shared-workspace tokens of a
///        slotted engine's graph match (RFC 0021 §6); an unslotted engine's `ws.*` tokens stay
///        ordinary features.
inline bool isReservedFeatureName(const std::string& name, bool reserveWorkspace = false)
{
    const std::string_view bare
        = !name.empty() && name.front() == '$' ? std::string_view(name).substr(1) : name;
    for(const std::string_view reserved : {"graph.", "device.", "constraint.", "kernel."})
    {
        if(bare.substr(0, reserved.size()) == reserved)
        {
            return true;
        }
    }
    return reserveWorkspace && isWorkspaceToken(name);
}

/// True for a token a graph matcher binds only for its own kernel matchers: a name
/// starting with `_` (after an optional `$`) is never a feature, in a ranker or a corpus.
inline bool isPrivateToken(const std::string& name)
{
    const std::string_view bare
        = !name.empty() && name.front() == '$' ? std::string_view(name).substr(1) : name;
    return !bare.empty() && bare.front() == '_';
}

/// Binds graph-match tokens as features. Reserved names are skipped so a matcher cannot
/// override a canonical feature such as `graph.flops`, and private tokens are skipped.
inline void bindGraphMatchBindings(uhd::FeatureExtractionContext& features,
                                   const BoundTokens& bound,
                                   bool reserveWorkspace = false)
{
    for(const auto& entry : queryVarsFrom(bound))
    {
        if(!isReservedFeatureName(entry.first, reserveWorkspace) && !isPrivateToken(entry.first))
        {
            features.bind(entry.first, entry.second);
        }
    }
}

/// The problem half of every `sort_kernel_catalog` feature row: `graph.*`, `device.*` and
/// graph-match bindings. Shared by runtime ranking and training data so both see the same
/// features. Excludes `constraint.*` because ranked catalogs are cached per CatalogKey.
/// Compute once per graph, not per candidate.
inline uhd::FeatureExtractionContext catalogProblemFeatures(const MatchContext& context,
                                                            const BoundTokens& bound,
                                                            bool reserveWorkspace = false)
{
    auto features = heuristics::problemFeatures(context.graph, context.deviceProperties);
    bindGraphMatchBindings(features, bound, reserveWorkspace);
    return features;
}

/// What a stat says about a model artifact: whether it exists, when it was last written and
/// how large it is. Two equal stamps mean the file is taken to be unchanged; a rewrite within
/// the file system's timestamp granularity that keeps the size is not seen.
struct ArtifactStamp
{
    std::filesystem::path path;
    bool exists = false;
    std::filesystem::file_time_type modified;
    std::uintmax_t size = 0;

    /// Never throws: a file that cannot be stat'ed is stamped as absent.
    static ArtifactStamp of(const std::filesystem::path& path)
    {
        ArtifactStamp stamp;
        stamp.path = path;
        std::error_code error;
        const auto modified = std::filesystem::last_write_time(path, error);
        if(error)
        {
            return stamp;
        }
        const auto size = std::filesystem::file_size(path, error);
        if(error)
        {
            return stamp;
        }
        stamp.exists = true;
        stamp.modified = modified;
        stamp.size = size;
        return stamp;
    }

    friend bool operator==(const ArtifactStamp& lhs, const ArtifactStamp& rhs)
    {
        return lhs.path == rhs.path && lhs.exists == rhs.exists && lhs.modified == rhs.modified
               && lhs.size == rhs.size;
    }
    friend bool operator!=(const ArtifactStamp& lhs, const ArtifactStamp& rhs)
    {
        return !(lhs == rhs);
    }
};

/// One candidate's number, in the two forms that must not be conflated.
struct CandidateScore
{
    /// Higher wins; -infinity when there is no measurement, so it always sorts last.
    double ordering;
    /// RFC 0019.13 §15.2's figure of merit; 0 when there is no measurement (§5 step 4).
    double reported;
};

/// One scored candidate, as the ranking holds it before it becomes a ScoredKernel.
struct Ranked
{
    CandidateScore score;
    const KernelDefinition* entry;
    /// The grouping feature's value; NaN for a single-layer model (see ScoredKernel::group).
    double group = std::numeric_limits<double>::quiet_NaN();
    /// Early exit: the adapter stopped scoring this candidate after `stage` stages (see
    /// uhd::BatchScores). `partial`, the oriented partial sum, orders only candidates
    /// pruned at the same stage; `score` then carries the no-measurement values.
    bool pruned = false;
    uint8_t stage = 0;
    double partial = 0.0;
};

/// A candidate the adapter stopped scoring after @p stage early-exit stages, with @p raw the
/// partial sum it reached. The partial sum is in no unit: it only orders candidates pruned at
/// the same stage, so no physical estimate is reported for it (0, "no measurement").
inline Ranked prunedCandidate(
    const KernelDefinition* entry, double group, uint8_t stage, double raw, double objectiveSign)
{
    Ranked candidate{{-std::numeric_limits<double>::infinity(), 0.0}, entry, group};
    candidate.pruned = true;
    candidate.stage = stage;
    // NaN would break the strict weak ordering orderRanked needs.
    const double oriented = objectiveSign * raw;
    candidate.partial = std::isnan(oriented) ? -std::numeric_limits<double>::infinity() : oriented;
    return candidate;
}

/// The tier a candidate ranks in, best first: 0 a fully scored candidate with a usable score,
/// 1 a pruned one, 2 an unusable one (declined, or an out-of-range score), which therefore
/// ranks last exactly as without early exit.
inline int rankTier(const Ranked& candidate)
{
    if(candidate.pruned)
    {
        return 1;
    }
    return std::isfinite(candidate.score.ordering) ? 0 : 2;
}

/// Best first, by tier (see rankTier). Tier 0 orders by score; tier 1 by how many stages the
/// candidate survived, later first, then by partial sum. Ties fall to declared priority,
/// then kernel id. Scores are never NaN here (scoreFromRaw maps them to -infinity); NaN would
/// break the strict weak ordering std::stable_sort requires.
inline void orderRanked(std::vector<Ranked>& scored)
{
    std::stable_sort(scored.begin(), scored.end(), [](const Ranked& a, const Ranked& b) {
        const int tierA = rankTier(a);
        const int tierB = rankTier(b);
        if(tierA != tierB)
        {
            return tierA < tierB;
        }
        if(tierA == 1)
        {
            if(a.stage != b.stage)
            {
                return a.stage > b.stage;
            }
            if(a.partial != b.partial)
            {
                return a.partial > b.partial;
            }
        }
        else if(a.score.ordering != b.score.ordering)
        {
            return a.score.ordering > b.score.ordering;
        }
        if(a.entry->priority != b.entry->priority)
        {
            return a.entry->priority > b.entry->priority;
        }
        return a.entry->kernelId < b.entry->kernelId;
    });
}

} // namespace detail

/// @brief The `$kernel.*` axes a feature signature reads; `$kernel.priority` is not one.
///
/// RFC 0019 §6.3 check 2 requires this set to be a subset of `UED.knobs`, not equal to it:
/// a knob the model ignores is only a warning.
inline std::unordered_set<std::string> kernelAxesOf(const uhd::FeatureExtractor& extractor)
{
    std::unordered_set<std::string> axes;
    for(const auto& variable : extractor.getVariableRefs())
    {
        // `$kernel.tile[0]` ranks on knob `tile`.
        if(auto field = uhd::FeatureExtractor::kernelFieldOf(variable))
        {
            axes.insert(std::move(*field));
        }
    }
    return axes;
}

/// @brief Ranks an engine's kernels with a UHD model. Safe for concurrent selections.
///
/// `$device.*` offers the fields DeviceFeatures.hpp publishes (`cu_count`,
/// `multi_processor_count`, `warp_size`, `total_global_mem`, `memory_bus_width`,
/// `memory_clock_rate`, `lds_size`, `peak_memory_bandwidth`, `clock_rate`, `l2_cache_size`,
/// `regs_per_block`, `xcd_count`, `physical_cu_count`); `device_id` and `$kernel.id` are
/// unbound, and referencing either degrades ranking to declared order.
class UhdKernelHeuristic : public IKernelHeuristic
{
public:
    /// Builds an instance with no model of its own that lazily resolves a per-(metric, arch)
    /// model: longest matching arch-key prefix, then `default`, within the metric (RFC 0019
    /// §3.1, §8.3).
    /// @param byMetric Metric (`""` for the metric-less ranker) to arch key to descriptor.
    /// @param reserveWorkspaceTokens Keep `ws.*` graph-match tokens out of every feature row,
    ///        as a slotted engine's ranker requires (RFC 0021 §6).
    /// @param unavailable Metric to arch keys whose named model was refused: such a key never
    ///        falls back to the `default` key's model for the same metric.
    static std::shared_ptr<UhdKernelHeuristic> makeResolver(
        const std::map<std::string, std::map<std::string, HeuristicDescriptor>>& byMetric,
        const std::string& describedBy,
        const std::vector<std::string>& knobs,
        const std::unordered_set<std::string>& kmdFields = {},
        const std::map<std::string, std::set<std::string>>& unavailable = {},
        bool reserveWorkspaceTokens = false)
    {
        auto built = std::shared_ptr<UhdKernelHeuristic>(new UhdKernelHeuristic(describedBy));
        built->_byMetric = byMetric;
        built->_knobs = knobs;
        built->_kmdFields = kmdFields;
        built->_unavailable = unavailable;
        built->_reserveWorkspaceTokens = reserveWorkspaceTokens;
        return built;
    }

    /// @returns nullptr when the UHD cannot be brought up, so the caller can substitute
    ///          declared-order ranking. Never throws.
    /// @param knobs The UED's declared knob names; @p kmdFields the KMD's declared field
    ///        names. If either is empty, a model reading any `$kernel.*` axis is refused.
    static std::shared_ptr<UhdKernelHeuristic>
        tryCreate(const HeuristicDescriptor& descriptor,
                  const std::string& describedBy,
                  const std::vector<std::string>& knobs = {},
                  const std::unordered_set<std::string>& kmdFields = {})
    {
        std::ostringstream failure;
        bool awaitingArtifact = false;
        auto built = create(descriptor, describedBy, knobs, kmdFields, failure, awaitingArtifact);
        if(built == nullptr)
        {
            HIPDNN_PLUGIN_LOG_ERROR(failure.str());
        }
        return built;
    }

    /// The descriptor's fields, with the artifact path resolved against the file it was
    /// declared in.
    static uhd::UhdConfig configFrom(const HeuristicDescriptor& descriptor)
    {
        uhd::UhdConfig config;
        config.uhdId = toString(descriptor.id);
        config.name = descriptor.name;
        config.featuresSignature = descriptor.featuresSignature;
        config.featuresHash = descriptor.featuresHash;
        config.categoricalEncoding = descriptor.categoricalEncoding;
        config.objective = descriptor.objective;
        config.scoreMetric = descriptor.score.metric;
        config.scoreCalibrated = descriptor.score.calibrated;
        config.scoreTransform = descriptor.score.transform;
        config.nativeSymbol = descriptor.nativeSymbol;
        config.customLibrarySymbol = descriptor.customLibrarySymbol;
        config.modelHash = descriptor.modelHash;
        config.authoredArtifactPath = descriptor.authoredArtifactPath;
        config.engineName = descriptor.engineName;
        config.role = descriptor.role;
        config.arch = descriptor.arch;
        config.trainedAgainst = descriptor.trainedAgainstJson;

        switch(descriptor.adapter)
        {
        case UhdAdapter::STATIC_ORDER:
            config.adapterType = "static_order";
            break;
        case UhdAdapter::NATIVE:
            config.adapterType = "native";
            break;
        case UhdAdapter::TREE_DATA:
            config.adapterType = "tree_data";
            break;
        case UhdAdapter::LINEAR_DATA:
            config.adapterType = "linear_data";
            break;
        case UhdAdapter::MLP_DATA:
            config.adapterType = "mlp_data";
            break;
        case UhdAdapter::ONNX:
            config.adapterType = "onnx";
            break;
        case UhdAdapter::TABLE:
            config.adapterType = "table";
            break;
        case UhdAdapter::CUSTOM_LIBRARY:
            config.adapterType = "custom_library";
            break;
        // Required by -Wswitch-default; every enum member is handled above.
        default:
            config.adapterType = "static_order";
            break;
        }

        if(!descriptor.modelArtifactPath.empty())
        {
            config.modelArtifactPath = (descriptor.baseDir / descriptor.modelArtifactPath).string();
        }
        return config;
    }

    /// Scores one kernel by extracting a full row; rank() shares the problem half instead.
    double score(const MatchContext& context,
                 const BoundTokens& bound,
                 const KernelDefinition& kernel) const override
    {
        if(isResolver())
        {
            const auto choice = chooseRanker(std::string(context.rankingMetric),
                                             context.deviceProperties.gcnArchName);
            return choice.model ? choice.model->score(context, bound, kernel) : 0.0;
        }
        if(_direct)
        {
            return _direct->score(context, bound, kernel);
        }
        if(!_extractor)
        {
            return 0.0;
        }
        auto ctx = detail::catalogProblemFeatures(context, bound, _reserveWorkspaceTokens);
        ctx.bindKernelVars(detail::kernelVarsFrom(kernel));
        // The reported form; ranking goes through rankScored instead.
        return scoreCandidate(_extractor->extract(ctx)).reported;
    }

    /// @brief Scores the matching architecture in physical units of `context.rankingMetric`,
    ///        best first in that metric's direction, including a singleton catalog.
    ///
    /// Empty unless the requested metric's own calibrated model answers; the default ranker
    /// never substitutes for it (RFC 0019 §11.4).
    std::vector<ScoredKernel> calibratedRanking(const Catalog& catalog,
                                                const MatchContext& context,
                                                std::string& modelId) const override
    {
        if(isResolver())
        {
            const auto resolved = resolveFor(std::string(context.rankingMetric),
                                             context.deviceProperties.gcnArchName);
            return resolved ? resolved->calibratedRanking(catalog, context, modelId)
                            : std::vector<ScoredKernel>{};
        }
        const auto* metric = hipdnn_data_sdk::utilities::findRankingMetric(context.rankingMetric);
        if(!_hasDefaultModel || metric == nullptr
           || !answersCalibrated(_config.scoreMetric,
                                 _config.scoreCalibrated,
                                 _config.objective,
                                 context.rankingMetric)
           || (!_direct
               && (!_adapter || !_extractor
                   || !_adapter->isTrainedForArch(context.deviceProperties.gcnArchName))))
        {
            return {};
        }
        auto ranking = rankWith(catalog, context);
        for(auto& candidate : ranking)
        {
            // Undo orientation to recover the physical value; the 0 no-measurement sentinel
            // stays +0 under a `min` objective.
            candidate.score = candidate.score == 0.0 ? 0.0 : _objectiveSign * candidate.score;
        }
        // Degraded rankings use zero sentinels, never available physical estimates.
        if(ranking.empty() || ranking.front().score == 0.0
           || !hipdnn_data_sdk::utilities::isValidMetricValue(*metric, ranking.front().score))
        {
            return {};
        }
        modelId = _config.uhdId;
        return ranking;
    }

    /// RFC 0019 §12: what decides the ranking, spelled as in the trace line.
    std::string traceDecidedBy() const override
    {
        // Context-free: a resolver says declared_order though it may rank by model on a named
        // architecture; the per-ranking trace line is authoritative.
        return _hasDefaultModel ? "model" : "declared_order";
    }

    /// The signature entry at the adapter's group slot, `$` stripped, or nothing when the
    /// model decides in one layer.
    std::optional<std::string> groupFeature() const override
    {
        // No device here: answer for the default metric's `default` entry.
        if(isResolver())
        {
            const auto choice
                = chooseRanker(std::string(hipdnn_data_sdk::utilities::DEFAULT_RANKING_METRIC), {});
            return choice.model ? choice.model->groupFeature() : std::nullopt;
        }
        if(_adapter == nullptr)
        {
            return std::nullopt;
        }
        const int slot = _adapter->groupFeatureIndex();
        if(slot < 0 || static_cast<size_t>(slot) >= _config.featuresSignature.size())
        {
            return std::nullopt;
        }
        // A bare reference is unwrapped to its field; an expression is labelled by its text.
        const auto& entry = _config.featuresSignature[static_cast<size_t>(slot)];
        if(!entry.is_string())
        {
            return entry.dump();
        }
        std::string name = entry.get<std::string>();
        if(!name.empty() && name.front() == '$')
        {
            name.erase(name.begin());
        }
        return name;
    }

    std::vector<ScoredKernel> rankScored(const Catalog& catalog,
                                         const MatchContext& context) const override
    {
        // Only an empty catalog short-circuits. A sole candidate is still scored, since a 0
        // score means "no measurement" (§5 step 4), not "only one candidate".
        if(catalog.entries.empty())
        {
            return {};
        }
        if(!isResolver() && _hasDefaultModel)
        {
            return rankWith(catalog, context);
        }
        const auto& arch = context.deviceProperties.gcnArchName;
        const std::string metric(context.rankingMetric);
        // RFC 0019 §11.4 ranker choice, resolved lazily (§9.2) because descriptor discovery
        // runs before any device exists.
        if(const auto choice = chooseRanker(metric, arch); choice.model)
        {
            HIPDNN_PLUGIN_LOG_INFO("uhd trace: "
                                   << _describedBy << " metric=" << metric
                                   << " ranker=" << choice.source << " ranker_metric="
                                   << (choice.metric.empty() ? "(none)" : choice.metric)
                                   << " arch=" << arch);
            return choice.model->rankWith(catalog, context);
        }

        // §8.3: no matching or `default` model; never borrow another architecture's model.
        reportNoModelForArchOnce(arch, metric);

        // §12: degraded paths are traced too.
        HIPDNN_PLUGIN_LOG_INFO("uhd trace: " << _describedBy << " decided_by=declared_order"
                                             << " reason=no_model_for_arch" << " metric=" << metric
                                             << " arch=" << arch
                                             << " candidates=" << catalog.entries.size());
        return detail::asScored(detail::declaredOrder(catalog.entries));
    }

    /// The model @p metric's own entries name for @p arch, loaded once per (metric, arch key)
    /// and cached. A model that loads is kept for the resolver's lifetime. A model that is
    /// refused is cached as refused together with the stat signature (modification time and
    /// size) its artifact had when it was read, so an unchanged broken model is read and
    /// reported once; each later call costs one stat, and a model whose artifact has changed
    /// since is loaded again, so one replaced after a failed load (e.g. read while still being
    /// written) is used without a restart. A refusal that never read the artifact (e.g. a KMD
    /// field check) does not depend on it and stays cached. An artifact that is not deployed
    /// yet is not cached: it is retried on the next call so a model being deployed recovers
    /// (RFC 0019 §5), and reported once. Loads outside the lock; concurrent uses may both
    /// load, a loaded model is never replaced, and a newer outcome replaces a refusal.
    /// Fallback stays inside the metric (RFC 0019 §3.1).
    std::shared_ptr<const UhdKernelHeuristic> resolveFor(const std::string& metric,
                                                         const std::string& arch) const
    {
        std::string key;
        const auto* chosen = boundFor(metric, arch, key);
        if(chosen == nullptr)
        {
            return nullptr;
        }
        const auto cacheKey = std::make_pair(metric, key);
        std::optional<ArtifactStamp> refusedAt;
        {
            const std::lock_guard<std::mutex> lock(_archMutex);
            if(const auto cached = _archCache.find(cacheKey); cached != _archCache.end())
            {
                if(cached->second.model != nullptr || !cached->second.refusedAt.has_value())
                {
                    return cached->second.model;
                }
                refusedAt = cached->second.refusedAt;
            }
        }
        // Stat outside the lock: an artifact unchanged since it was refused is not read again.
        if(refusedAt.has_value() && ArtifactStamp::of(refusedAt->path) == *refusedAt)
        {
            return nullptr;
        }

        // Lazily resolved models face the same knob/field checks (RFC 0019 §8.3).
        std::ostringstream failure;
        bool awaitingArtifact = false;
        std::optional<ArtifactStamp> readAt;
        std::shared_ptr<const UhdKernelHeuristic> loaded = create(*chosen,
                                                                  _describedBy,
                                                                  _knobs,
                                                                  _kmdFields,
                                                                  failure,
                                                                  awaitingArtifact,
                                                                  _reserveWorkspaceTokens,
                                                                  &readAt);

        const std::lock_guard<std::mutex> lock(_archMutex);
        bool report = false;
        const auto cached = _archCache.find(cacheKey);
        if(awaitingArtifact)
        {
            // A refused artifact since removed is back to not deployed.
            if(cached != _archCache.end() && cached->second.model == nullptr)
            {
                _archCache.erase(cached);
            }
            report = _archAwaitingReported.insert(cacheKey).second;
        }
        else if(cached == _archCache.end())
        {
            report = loaded == nullptr;
            _archCache.emplace(cacheKey,
                               ArchEntry{loaded, loaded == nullptr ? readAt : std::nullopt});
        }
        else if(cached->second.model != nullptr)
        {
            // A concurrent load won; keep the model already handed out.
            loaded = cached->second.model;
        }
        else
        {
            // Replacing a refusal. A concurrent retry that read the same artifact already
            // reported it.
            report = loaded == nullptr && cached->second.refusedAt != readAt;
            if(loaded != nullptr)
            {
                HIPDNN_PLUGIN_LOG_INFO("uhd: " << _describedBy << " model for metric "
                                               << (metric.empty() ? "(none)" : "'" + metric + "'")
                                               << " on '" << key
                                               << "' loaded after its artifact changed");
            }
            cached->second = ArchEntry{loaded, loaded == nullptr ? readAt : std::nullopt};
        }
        if(report)
        {
            HIPDNN_PLUGIN_LOG_ERROR("uhd: " << _describedBy << " model for metric "
                                            << (metric.empty() ? "(none)" : "'" + metric + "'")
                                            << " on '" << key
                                            << "' failed to load: " << failure.str());
        }
        return loaded;
    }

    /// @brief The id of the model calibratedRanking() answers with for @p metric on @p arch.
    ///
    /// Loads no model and ranks nothing, so artifact arch coverage is not checked.
    std::string calibratedModelId(const std::string& metric, const std::string& arch) const override
    {
        if(isResolver())
        {
            std::string key;
            const auto* bound = boundFor(metric, arch, key);
            if(bound == nullptr
               || !answersCalibrated(
                   bound->score.metric, bound->score.calibrated, bound->objective, metric))
            {
                return {};
            }
            return toString(bound->id);
        }
        if(!_hasDefaultModel
           || !answersCalibrated(
               _config.scoreMetric, _config.scoreCalibrated, _config.objective, metric))
        {
            return {};
        }
        return _config.uhdId;
    }

private:
    friend class detail::UhdKernelHeuristicAccess;

    using ArtifactStamp = detail::ArtifactStamp;

    /// tryCreate() without the ERROR: why the UHD was refused goes to @p failure, so a caller
    /// that retries can report it once. @p awaitingArtifact is set when the refusal is only
    /// that the model artifact is not deployed yet, so a later call may succeed. @p readAt,
    /// when given, receives the artifact's stat signature taken just before the artifact is
    /// read, and stays empty when the outcome did not depend on reading it.
    static std::shared_ptr<UhdKernelHeuristic>
        create(const HeuristicDescriptor& descriptor,
               const std::string& describedBy,
               const std::vector<std::string>& knobs,
               const std::unordered_set<std::string>& kmdFields,
               std::ostream& failure,
               bool& awaitingArtifact,
               bool reserveWorkspaceTokens = false,
               std::optional<ArtifactStamp>* readAt = nullptr)
    {
        // RFC 0019 §9.4 load time: covers config, signature compilation and artifact read.
        const auto loadStart = Clock::now();
        try
        {
            auto config = configFrom(descriptor);
            // Also checked by the loader; repeated for descriptors that arrive another way.
            if(const auto mismatch
               = uhd::featureSemanticsMismatch(config.featuresSignature, config.trainedAgainst);
               !mismatch.empty())
            {
                failure << "uhd: " << describedBy << " " << mismatch
                        << "; the model is not used and kernels rank by priority, then id";
                return nullptr;
            }
            if(descriptor.adapter == UhdAdapter::STATIC_ORDER
               || (descriptor.adapter == UhdAdapter::NATIVE && config.featuresSignature.empty()))
            {
                auto built
                    = std::shared_ptr<UhdKernelHeuristic>(new UhdKernelHeuristic(describedBy));
                built->_objectiveSign = objectiveSignOf(config.objective);
                if(descriptor.adapter == UhdAdapter::STATIC_ORDER)
                {
                    built->_direct = std::make_shared<UnrankedKernelHeuristic>();
                }
                else
                {
                    // rankScored orders higher-first, so a cost scorer needs the objective.
                    built->_direct
                        = std::make_shared<NativeKernelHeuristic>(descriptor.nativeSymbol,
                                                                  describedBy,
                                                                  config.objective,
                                                                  config.scoreTransform,
                                                                  config.scoreMetric);
                }
                built->_config = std::move(config);
                built->_hasDefaultModel = true;
                return built;
            }

            auto extractor = std::make_shared<const uhd::FeatureExtractor>(
                config.featuresSignature, config.categoricalEncoding);
            // RFC 0019 §6.3 check 2: every axis the model ranks on must be an exposed knob;
            // otherwise degrade to declared order (§5 step 8).
            const auto axes = kernelAxesOf(*extractor);
            const std::unordered_set<std::string> exposed(knobs.begin(), knobs.end());
            const auto join = [](const auto& names) {
                std::string text;
                for(const auto& name : names)
                {
                    text += (text.empty() ? "" : ", ") + name;
                }
                return text.empty() ? std::string("<none>") : text;
            };

            // RFC 0019 §6.3 check 2, first assertion: `F ⊆ KMD.fields`. Re-checked here
            // because descriptor sets are drop-in and may be edited after generation.
            const auto undeclared = extractor->getMissingKmdFields(kmdFields);
            if(!undeclared.empty())
            {
                std::vector<std::string> missing = undeclared;
                std::sort(missing.begin(), missing.end());
                std::vector<std::string> declared(kmdFields.begin(), kmdFields.end());
                std::sort(declared.begin(), declared.end());
                failure << "uhd: "
                        << describeDescriptor("heuristic", descriptor.name, descriptor.id) << " on "
                        << describedBy << " reads [" << join(missing)
                        << "], which its KMD does not declare as fields [" << join(declared)
                        << "]; RFC 0019 §6.3 requires the model's axes to be declared, so the "
                           "model is not used and kernels rank by priority, then id";
                return nullptr;
            }

            std::vector<std::string> unexposed;
            for(const auto& axis : axes)
            {
                if(exposed.count(axis) == 0)
                {
                    unexposed.push_back(axis);
                }
            }
            if(!unexposed.empty())
            {
                std::sort(unexposed.begin(), unexposed.end());
                failure << "uhd: " << describedBy << " ranks on [" << join(unexposed)
                        << "], which its UED does not expose as knobs [" << join(exposed)
                        << "]; RFC 0019 §6.3 requires the model's axes to be exposed, so the "
                           "model is not used and kernels rank by priority, then id";
                return nullptr;
            }

            // Checked before the adapter reads the file, so a missing artifact is told apart
            // from a broken one. Native adapters have no artifact.
            if(config.adapterType != "native" && !config.modelArtifactPath.empty())
            {
                std::error_code error;
                if(!std::filesystem::exists(config.modelArtifactPath, error) && !error)
                {
                    awaitingArtifact = true;
                    failure << "uhd: " << describedBy << " model artifact '"
                            << config.modelArtifactPath
                            << "' is not deployed; kernels rank by priority, then id";
                    return nullptr;
                }
                // Before the read: a write that lands during it changes the signature, so
                // the next call retries.
                if(readAt != nullptr)
                {
                    *readAt = ArtifactStamp::of(config.modelArtifactPath);
                }
            }

            auto adapter = uhd::makeUhdAdapter(config);
            if(adapter == nullptr)
            {
                failure << "uhd: " << describedBy << " names adapter '" << config.adapterType
                        << "', which built no scorer";
                return nullptr;
            }

            // RFC 0019 §6.3: the descriptor's features hash must match the signature.
            if(!config.featuresSignature.empty()
               && extractor->getSignatureHash() != config.featuresHash)
            {
                failure << "uhd: " << describedBy << " signature hashes disagree -- "
                        << "descriptor declares '" << config.featuresHash
                        << "', signature computes '" << extractor->getSignatureHash() << "'";
                return nullptr;
            }

            // RFC 0019 §6.3 check 4: the hash does not cover artifact arity, and
            // TreeDataAdapter silently treats a short row as missing values.
            if(adapter->expectedFeatureCount() != extractor->featureCount())
            {
                failure << "uhd: " << describedBy << " model expects "
                        << adapter->expectedFeatureCount() << " features, its signature "
                        << "produces " << extractor->featureCount()
                        << "; the model is not used and kernels rank by priority, then id";
                return nullptr;
            }

            // Knobs the model does not read are legal (e.g. constant in training); warn only.
            std::vector<std::string> unread;
            for(const auto& knob : exposed)
            {
                if(axes.count(knob) == 0)
                {
                    unread.push_back(knob);
                }
            }
            if(!unread.empty())
            {
                std::sort(unread.begin(), unread.end());
                HIPDNN_PLUGIN_LOG_WARN("uhd: " << describedBy << " exposes knobs [" << join(unread)
                                               << "] its model does not rank on; selection "
                                                  "ignores them");
            }

            auto built = std::shared_ptr<UhdKernelHeuristic>(new UhdKernelHeuristic(
                std::move(config), std::move(adapter), std::move(extractor), describedBy));
            built->_timing.loadNs.store(elapsedNs(loadStart), std::memory_order_relaxed);
            built->_reserveWorkspaceTokens = reserveWorkspaceTokens;
            return built;
        }
        catch(const std::exception& e)
        {
            failure << "uhd: " << describedBy << " failed to load: " << e.what();
            return nullptr;
        }
    }

    /// The descriptor @p metric's own entries bind for @p arch, and its arch key, or null.
    /// A refused entry (matching or `default`) never falls through to a model it would shadow.
    const HeuristicDescriptor*
        boundFor(const std::string& metric, const std::string& arch, std::string& key) const
    {
        static const std::set<std::string> s_noneUnavailable;
        const auto refusedIt = _unavailable.find(metric);
        const auto& refused
            = refusedIt == _unavailable.end() ? s_noneUnavailable : refusedIt->second;
        for(const auto& unavailable : refused)
        {
            if(unavailable != "default" && archMatches(arch, unavailable, ArchMatchMode::PREFIX))
            {
                return nullptr;
            }
        }
        const auto models = _byMetric.find(metric);
        if(models == _byMetric.end())
        {
            return nullptr;
        }
        const HeuristicDescriptor* chosen = nullptr;
        key.clear();
        for(const auto& [candidate, descriptor] : models->second)
        {
            if(candidate != "default" && archMatches(arch, candidate, ArchMatchMode::PREFIX)
               && candidate.size() > key.size())
            {
                chosen = &descriptor;
                key = candidate;
            }
        }
        if(chosen == nullptr && refused.count("default") == 0)
        {
            if(const auto fallback = models->second.find("default");
               fallback != models->second.end())
            {
                chosen = &fallback->second;
                key = "default";
            }
        }
        return chosen;
    }

    /// Whether a model with this score answers calibratedRanking() in @p metric: the same
    /// registered metric (RFC 0019 §11.4), calibrated, ordered in the metric's direction.
    static bool answersCalibrated(const std::string& scoreMetric,
                                  bool calibrated,
                                  const std::string& objective,
                                  std::string_view metric)
    {
        const auto* registered = hipdnn_data_sdk::utilities::findRankingMetric(metric);
        return registered != nullptr && calibrated && scoreMetric == registered->name
               && objective == hipdnn_data_sdk::utilities::objectiveOf(*registered);
    }

    /// Which ranker decides a kernel choice, and why (§11.4).
    struct RankerChoice
    {
        std::shared_ptr<const UhdKernelHeuristic> model;
        /// `metric` for the requested metric's own ranker, `default` for the stand-in.
        const char* source = "declared_order";
        /// The metric the deciding UHD declares; empty for the metric-less ranker.
        std::string metric;
    };

    /// True for an instance built by makeResolver, which ranks through per-(metric, arch)
    /// children.
    bool isResolver() const
    {
        return !_byMetric.empty() || !_unavailable.empty();
    }

    /// RFC 0019 §3.1, §11.4: @p metric's ranker, else the metric-less ranker, else the
    /// DEFAULT_RANKING_METRIC ranker, else none (static order).
    RankerChoice chooseRanker(const std::string& metric, const std::string& arch) const
    {
        if(auto own = resolveFor(metric, arch))
        {
            return {std::move(own), "metric", metric};
        }
        for(const std::string& fallback :
            {std::string(), std::string(hipdnn_data_sdk::utilities::DEFAULT_RANKING_METRIC)})
        {
            if(fallback == metric)
            {
                continue;
            }
            if(auto standIn = resolveFor(fallback, arch))
            {
                return {std::move(standIn), "default", fallback};
            }
        }
        return {};
    }

    using CandidateScore = detail::CandidateScore;
    using Ranked = detail::Ranked;

    std::vector<ScoredKernel> rankWith(const Catalog& catalog, const MatchContext& context) const
    {
        if(_direct)
        {
            return _direct->rankScored(catalog, context);
        }
        try
        {
            if(!_adapter->isTrainedForArch(context.deviceProperties.gcnArchName))
            {
                // RFC 0019 §8.3: an unseen architecture is out-of-distribution, not refused.
                reportUntrainedArchOnce(context.deviceProperties.gcnArchName);
            }

            // RFC 0019 §5 step 2: problem/device slots are evaluated once per selection;
            // only kernel slots vary. §9.4 times the prefix and per-candidate tail apart.
            const auto prefixStart = Clock::now();
            auto ctx
                = detail::catalogProblemFeatures(context, catalog.bound, _reserveWorkspaceTokens);
            const auto prefix = _extractor->prepare(ctx);
            _timing.prefixNs.fetch_add(elapsedNs(prefixStart), std::memory_order_relaxed);
            _timing.selections.fetch_add(1, std::memory_order_relaxed);

            // One batched scoring call: a grouped model compares candidates against each other.
            // The tail is timed once around the whole candidate loop, not per candidate.
            const auto tailStart = Clock::now();
            const auto rows = _rows->build(ctx, prefix, catalog.entries);
            const uint64_t tailNs = elapsedNs(tailStart);

            const size_t width = _extractor->featureCount();
            const auto scoreStart = Clock::now();
            const auto batch = _adapter->scoreBatch(
                uhd::FeatureRows{rows.data(), catalog.entries.size(), width});
            const auto scoreNs = elapsedNs(scoreStart);
            if(!batch.describes(catalog.entries.size()))
            {
                // Indexing a short result reads out of bounds, and a long one cannot be matched
                // to the candidates either. The catch below degrades the whole ranking.
                throw std::runtime_error("the adapter returned " + std::to_string(batch.raw.size())
                                         + " scores and " + std::to_string(batch.stage.size())
                                         + " stage entries for "
                                         + std::to_string(catalog.entries.size()) + " candidates");
            }

            // Read the group from the scored row, not metadata, which derived or categorical
            // features could make disagree.
            const int groupSlot = _adapter->groupFeatureIndex();
            const auto groupOf = [&](size_t index) {
                return groupSlot >= 0 && static_cast<size_t>(groupSlot) < width
                           ? rows[(index * width) + static_cast<size_t>(groupSlot)]
                           : std::numeric_limits<double>::quiet_NaN();
            };

            std::vector<Ranked> scored;
            scored.reserve(catalog.entries.size());
            for(size_t index = 0; index < catalog.entries.size(); ++index)
            {
                Ranked candidate{{}, catalog.entries[index], groupOf(index)};
                if(batch.fullyScored(index))
                {
                    candidate.score = scoreFromRaw(batch.raw[index]);
                }
                else
                {
                    candidate = detail::prunedCandidate(candidate.entry,
                                                        candidate.group,
                                                        batch.stage[index],
                                                        batch.raw[index],
                                                        _objectiveSign);
                }
                scored.push_back(candidate);
            }

            _timing.tailNs.fetch_add(tailNs, std::memory_order_relaxed);
            _timing.scoreNs.fetch_add(scoreNs, std::memory_order_relaxed);
            _timing.candidates.fetch_add(scored.size(), std::memory_order_relaxed);

            // A raw -infinity is a candidate the adapter declined (a grouped model's losing
            // groups), not an out-of-range prediction; only the latter are reported, out of
            // the candidates fully scored. A pruned candidate is neither: it has no full
            // score to be out of range, so it counts in neither number.
            size_t declined = 0;
            size_t pruned = 0;
            size_t outOfRange = 0;
            for(size_t index = 0; index < scored.size(); ++index)
            {
                if(scored[index].pruned)
                {
                    ++pruned;
                }
                else if(batch.raw[index] == -std::numeric_limits<double>::infinity())
                {
                    ++declined;
                }
                else if(!std::isfinite(scored[index].score.ordering))
                {
                    ++outOfRange;
                }
            }
            reportOutOfRangeOnce(outOfRange, scored.size() - declined - pruned, pruned);

            detail::orderRanked(scored);

            std::vector<ScoredKernel> ordered;
            ordered.reserve(scored.size());
            for(const auto& candidate : scored)
            {
                ordered.push_back(
                    {candidate.entry->kernelId, candidate.score.reported, candidate.group});
            }

            traceSelection(scored, context);
            return ordered;
        }
        catch(const std::exception& e)
        {
            // The whole ranking degrades, never a partial mix (RFC 0019 §5 step 8).
            HIPDNN_PLUGIN_LOG_ERROR("uhd: " << _describedBy << " failed while ranking: " << e.what()
                                            << "; kernels rank by priority, then descriptor id");
            // RFC 0019 §12: trace the fallback too, with the same `declared_order` spelling
            // as UnrankedKernelHeuristic; `reason` says why.
            HIPDNN_PLUGIN_LOG_INFO(
                "uhd trace: " << _describedBy << " decided_by=declared_order"
                              << " reason=ranking_failed" << " metric=" << context.rankingMetric
                              << " candidates=" << catalog.entries.size()
                              << " uhd=" << _config.uhdId << " adapter=" << _config.adapterType
                              << " features_hash=" << _config.featuresHash);
            // Scores are 0, RFC 0019 §5 step 4's "no measurement".
            return detail::asScored(detail::declaredOrder(catalog.entries));
        }
    }

    /// RFC 0019 §12 selection trace and model provenance, logged at INFO because the plugin
    /// ABI has no trace-retrieval entry point.
    void traceSelection(const std::vector<Ranked>& scored, const MatchContext& context) const
    {
        // Check the level first: building the trace is O(candidates) per selection.
        if(scored.empty() || !::hipdnn_data_sdk::logging::isLogLevelEnabled(HIPDNN_SEV_INFO))
        {
            return;
        }

        std::ostringstream candidates;
        for(size_t i = 0; i < scored.size(); ++i)
        {
            candidates << (i == 0 ? "" : " ") << toString(scored[i].entry->kernelId) << "="
                       << scored[i].score.reported;
        }

        // A two-layer model also decides the group, so the trace records it.
        std::ostringstream group;
        if(const auto feature = groupFeature())
        {
            group << " group=" << *feature << "=" << scored.front().group;
        }

        HIPDNN_PLUGIN_LOG_INFO("uhd trace: "
                               << _describedBy << " decided_by=" << traceDecidedBy()
                               << " metric=" << context.rankingMetric
                               << " winner=" << toString(scored.front().entry->kernelId)
                               << group.str() << " candidates=" << scored.size() << " arch="
                               << context.deviceProperties.gcnArchName << " uhd=" << _config.uhdId
                               << " adapter=" << _config.adapterType << " score_metric="
                               << (_config.scoreMetric.empty() ? "(none)" : _config.scoreMetric)
                               << " objective=" << _config.objective
                               << " features_hash=" << _config.featuresHash << " " << timingTrace()
                               << " ranked=[" << candidates.str() << "]");
    }

    /// RFC 0019 §9.4 timings as running averages: load per instance, prefix per selection,
    /// tail and score per candidate.
    std::string timingTrace() const
    {
        const auto selections = _timing.selections.load(std::memory_order_relaxed);
        const auto candidates = _timing.candidates.load(std::memory_order_relaxed);
        const auto per
            = [](uint64_t total, uint64_t count) { return count == 0 ? 0 : total / count; };
        std::ostringstream out;
        out << "load_ns=" << _timing.loadNs.load(std::memory_order_relaxed)
            << " prefix_ns=" << per(_timing.prefixNs.load(std::memory_order_relaxed), selections)
            << " tail_ns=" << per(_timing.tailNs.load(std::memory_order_relaxed), candidates)
            << " score_ns=" << per(_timing.scoreNs.load(std::memory_order_relaxed), candidates)
            << " over=" << selections << "sel/" << candidates << "cand";
        return out.str();
    }

    explicit UhdKernelHeuristic(std::string describedBy)
        : _describedBy(std::move(describedBy))
    {
    }

    UhdKernelHeuristic(uhd::UhdConfig config,
                       std::shared_ptr<const uhd::IUhdAdapter> adapter,
                       std::shared_ptr<const uhd::FeatureExtractor> extractor,
                       std::string describedBy)
        : _config(std::move(config))
        , _adapter(std::move(adapter))
        , _extractor(std::move(extractor))
        , _rows(_extractor ? std::make_unique<const detail::KernelRowBuilder>(_extractor) : nullptr)
        , _objectiveSign(objectiveSignOf(_config.objective))
        , _positiveRequired(
              uhd::score_transform::isPhysicalScore(_config.scoreMetric, _config.scoreTransform))
        , _describedBy(std::move(describedBy))
        , _hasDefaultModel(true)
    {
    }

    /// rank() sorts descending, so a `min` (cost) objective is negated.
    static double objectiveSignOf(const std::string& objective)
    {
        return objective == "min" ? -1.0 : 1.0;
    }

    /// The model's score in its metric's units, oriented so higher wins. An unusable value
    /// (reachable from legal descriptors) reports 0, RFC 0019 §5 step 4's "no measurement".
    CandidateScore scoreCandidate(const std::vector<double>& row) const
    {
        return scoreFromRaw(_adapter->score(row));
    }

    /// Transform inversion, range check and orientation of one raw adapter score.
    CandidateScore scoreFromRaw(const double raw) const
    {
        const double recovered = uhd::score_transform::applyInverse(raw, _config.scoreTransform);

        // RFC 0019 §5 step 4: `recovered` must be finite and, when physical, strictly positive
        // (log1p's inverse can yield a finite negative). Checked here because only this layer
        // knows the score's units.
        if(!uhd::score_transform::isRankableScore(recovered, _positiveRequired))
        {
            // rankWith counts these and reports once per ranking.
            _lastOutOfRangeRaw = raw;
            _lastOutOfRangeRecovered = recovered;
            return {-std::numeric_limits<double>::infinity(), 0.0};
        }

        // Orient only after the range check: oriented scores are negative under `min`.
        const double oriented = _objectiveSign * recovered;
        return {oriented, oriented};
    }

    /// Reports that no model covers the running architecture, once per heuristic.
    void reportNoModelForArchOnce(const std::string& arch, const std::string& metric) const
    {
        if(_reportedNoModelForArch.exchange(true))
        {
            return;
        }

        std::ostringstream named;
        for(const auto& [modelMetric, byArch] : _byMetric)
        {
            for(const auto& [candidate, descriptor] : byArch)
            {
                named << (named.tellp() == std::streampos(0) ? "" : ", ")
                      << (modelMetric.empty() ? "(none)" : modelMetric) << "@" << candidate;
            }
        }
        HIPDNN_PLUGIN_LOG_WARN(
            "uhd: " << _describedBy << " names no model for '" << arch << "' in metric '" << metric
                    << "' and no default ranker or 'default' entry (it names: " << named.str()
                    << "); kernels rank by priority, then descriptor id. "
                       "Further occurrences are not logged.");
    }

    /// Reports ranking on an architecture outside the model's training set, once per
    /// heuristic and architecture. calibratedRanking() withholds the estimate for it.
    void reportUntrainedArchOnce(const std::string& arch) const
    {
        {
            const std::lock_guard<std::mutex> lock(_untrainedArchMutex);
            if(!_untrainedArchsReported.insert(arch).second)
            {
                return;
            }
        }
        HIPDNN_PLUGIN_LOG_WARN("uhd: " << _describedBy << " was not trained for '" << arch
                                       << "'; its calibrated estimate is withheld and it ranks "
                                          "kernels anyway. Further occurrences for this "
                                          "architecture are not logged.");
    }

    /// Reports a model predicting outside the range its target can occupy, once per heuristic.
    /// ERROR because the score is wrong, not merely uncertain, and is discarded.
    /// @param total The candidates fully scored; @p pruned were pruned by early exit.
    void reportOutOfRangeOnce(size_t affected, size_t total, size_t pruned) const
    {
        if(affected == 0 || _reportedScoreOutOfRange.exchange(true))
        {
            return;
        }
        const char* outcome = "The remaining candidates ranked on the model.";
        if(affected == total)
        {
            outcome = pruned == 0
                          ? "Every candidate was affected, so this ranking is declared order "
                            "and the model contributed nothing."
                          : "Every fully scored candidate was affected; the candidates early "
                            "exit pruned rank ahead of them on their partial scores.";
        }
        HIPDNN_PLUGIN_LOG_ERROR(
            "uhd: " << _describedBy << " predicted a score its target cannot take for " << affected
                    << " of " << total << " fully scored candidates (raw=" << _lastOutOfRangeRaw
                    << ", recovered=" << _lastOutOfRangeRecovered << ", transform='"
                    << _config.scoreTransform
                    << "'). A metric value cannot be negative, so those scores are discarded and "
                       "those candidates rank last. "
                    << outcome << " Further occurrences for this heuristic are not logged.");
    }

    /// Authored (metric, architecture) entries and their lazily loaded per-engine models.
    std::map<std::string, std::map<std::string, HeuristicDescriptor>> _byMetric;
    std::map<std::string, std::set<std::string>> _unavailable;
    std::vector<std::string> _knobs;
    /// Whether this ranker belongs to a slotted engine, whose `ws.*` tokens are not features.
    bool _reserveWorkspaceTokens = false;

    /// The KMD's declared field names, for checking lazily resolved models (§6.3 check 2).
    std::unordered_set<std::string> _kmdFields;
    mutable std::mutex _archMutex;
    /// One resolveFor() outcome.
    struct ArchEntry
    {
        /// Null when the model was refused.
        std::shared_ptr<const UhdKernelHeuristic> model;
        /// For a refused model whose artifact was read: the artifact as it was then, so a
        /// changed one is loaded again. Empty for a refusal that is permanent.
        std::optional<ArtifactStamp> refusedAt;
    };
    /// Keyed by (metric, arch key): one UHD per metric per key, so the pair names a model.
    /// Holds every load outcome, a failure as a null model, except an artifact not yet
    /// deployed.
    mutable std::map<std::pair<std::string, std::string>, ArchEntry> _archCache;
    /// Keys whose undeployed artifact was already logged; guarded by _archMutex.
    mutable std::set<std::pair<std::string, std::string>> _archAwaitingReported;

    uhd::UhdConfig _config;
    std::shared_ptr<const IKernelHeuristic> _direct;
    std::shared_ptr<const uhd::IUhdAdapter> _adapter;
    std::shared_ptr<const uhd::FeatureExtractor> _extractor;
    /// Builds this model's candidate rows and caches the per-kernel part of them; null
    /// without an extractor.
    std::unique_ptr<const detail::KernelRowBuilder> _rows;
    double _objectiveSign = 1.0;
    /// Whether §8.3 requires this model's recovered score to be positive as well as finite.
    bool _positiveRequired = true;

    /// Mutable and atomic: ranking runs through a shared_ptr<const> from any thread.
    mutable std::atomic<bool> _reportedScoreOutOfRange{false};

    mutable std::atomic<bool> _reportedNoModelForArch{false};
    mutable std::mutex _untrainedArchMutex;
    /// Architectures reportUntrainedArchOnce() has logged; guarded by _untrainedArchMutex.
    mutable std::set<std::string> _untrainedArchsReported;

    mutable std::atomic<double> _lastOutOfRangeRaw{0.0};
    mutable std::atomic<double> _lastOutOfRangeRecovered{0.0};
    std::string _describedBy;

    /// steady_clock: durations must not be affected by wall-clock adjustments.
    using Clock = std::chrono::steady_clock;

    static uint64_t elapsedNs(const Clock::time_point& start)
    {
        return static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count());
    }

    /// RFC 0019 §9.4 component timings in nanoseconds, accumulated per instance (so per
    /// architecture model). Relaxed atomics: read only for reporting.
    struct SelectionTiming
    {
        std::atomic<uint64_t> loadNs{0}; ///< Model parse + adapter build, once per instance.
        std::atomic<uint64_t> prefixNs{0}; ///< Shared problem/device slots, once per selection.
        std::atomic<uint64_t> tailNs{0}; ///< Per-candidate `$kernel.*` slots.
        std::atomic<uint64_t> scoreNs{0}; ///< Adapter inference plus the inverse transform.
        std::atomic<uint64_t> selections{0}; ///< Denominator for prefixNs.
        std::atomic<uint64_t> candidates{0}; ///< Denominator for tailNs and scoreNs.
    };
    mutable SelectionTiming _timing;

    /// False for an instance built by makeResolver, which has no model of its own.
    bool _hasDefaultModel = false;
};

} // namespace hipdnn_plugin_sdk::ingestor

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
