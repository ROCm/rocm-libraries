// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

/**
 * @file CorpusGen.cpp
 * @brief Generates an engine's problem corpus from declarations (RFC 0019.13 §4, §5).
 *
 * Operations are `*.opmeta.json` declarations explored uniformly; the engine is asked, not
 * modelled. Output: the problems the engine accepts, as graphs plus one bench command each.
 */

#include <hipdnn_corpus_gen/CorpusManifest.hpp>
#include <hipdnn_corpus_gen/CorpusOutput.hpp>
#include <hipdnn_corpus_gen/EngineCoverage.hpp>
#include <hipdnn_corpus_gen/EngineSelection.hpp>
#include <hipdnn_corpus_gen/GraphIdentity.hpp>
#include <hipdnn_corpus_gen/KernelCatalogSource.hpp>
#include <hipdnn_corpus_gen/MetadataCorpus.hpp>
#include <hipdnn_corpus_gen/ModelShapeSource.hpp>
#include <hipdnn_corpus_gen/PointFilter.hpp>
#include <hipdnn_corpus_gen/PoolAssembly.hpp>
#include <hipdnn_corpus_gen/RegimeFocus.hpp>
#include <hipdnn_corpus_gen/RegimeLabel.hpp>
#include <hipdnn_corpus_gen/ServedExtent.hpp>
#include <hipdnn_tools/CliArguments.hpp>
#include <hipdnn_tools/CliNumbers.hpp>

#include <hipdnn_frontend.hpp>
#include <hipdnn_frontend/version.h>
#include <sstream>

#include <hipdnn_backend.h>
#include <hipdnn_data_sdk/utilities/EngineNames.hpp>
#include <hipdnn_data_sdk/utilities/PlatformUtils.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace
{

using hipdnn_corpus_gen::asQueryColumns;
using hipdnn_corpus_gen::ExplorationRequest;
using hipdnn_corpus_gen::ProblemPoint;

/// @brief Every engine the loaded plugins registered, as (id, name).
///
/// Used to reject an unregistered engine: a misspelled name still hashes to a valid id and
/// would silently yield an empty corpus.
std::vector<std::pair<int64_t, std::string>> loadedEngines(hipdnnHandle_t handle)
{
    std::vector<std::pair<int64_t, std::string>> engines;
    size_t count = 0;
    if(hipdnnGetEngineCount_ext(handle, &count) != HIPDNN_STATUS_SUCCESS)
    {
        return engines;
    }
    for(size_t index = 0; index < count; ++index)
    {
        int64_t id = 0;
        size_t nameLength = 0;
        size_t pluginLength = 0;
        size_t versionLength = 0;
        size_t typeLength = 0;
        if(hipdnnGetEngineInfo_ext(handle,
                                   index,
                                   &id,
                                   nullptr,
                                   &nameLength,
                                   nullptr,
                                   &pluginLength,
                                   nullptr,
                                   &versionLength,
                                   nullptr,
                                   &typeLength)
           != HIPDNN_STATUS_SUCCESS)
        {
            continue;
        }
        std::string name(nameLength, '\0');
        std::string plugin(pluginLength, '\0');
        std::string version(versionLength, '\0');
        std::string type(typeLength, '\0');
        if(hipdnnGetEngineInfo_ext(handle,
                                   index,
                                   nullptr,
                                   name.data(),
                                   &nameLength,
                                   plugin.data(),
                                   &pluginLength,
                                   version.data(),
                                   &versionLength,
                                   type.data(),
                                   &typeLength)
           != HIPDNN_STATUS_SUCCESS)
        {
            continue;
        }
        name.resize(std::strlen(name.c_str()));
        engines.emplace_back(id, std::move(name));
    }
    return engines;
}

/// The most `--threads` takes: each thread holds a hipDNN handle and a stack, so a larger
/// value is a typo rather than a host, and one far past it can exhaust memory before it runs.
constexpr size_t MAX_SEARCH_THREADS = 256;

struct Options
{
    std::vector<std::string> pluginDirs;
    std::string operationsDir;
    std::string engineName;
    std::string outputDir;
    std::string benchPath = "hipdnn_bench";
    std::string onlyOperation;
    std::string probe;
    int64_t engineId = 0;
    bool haveEngineId = false;
    /// Engines that must also serve every problem (`--also-engine-name`); resolved to ids.
    std::vector<std::string> alsoEngineNames;
    std::vector<int64_t> alsoEngineIds;

    /// Explicit opt-out of engine verification. Without an engine the corpus is only what the
    /// declarations express, and engine refusals correlate with performance axes.
    bool withoutEngine = false;

    /// Anchor scaling is on unless --no-anchor-scaling: with fixed quotas, a --count past the
    /// first pass is filled by exploration, and an operation with few categorical combinations
    /// (matmul's 12, a norm's 9) came out a quarter anchored at --count 2000 against its
    /// declared four fifths, its K and hidden widths mostly ones no model has.
    /// The focused searches are bounded by --focus-queries: a NAIVE engine's regime floors ran
    /// past 12 hours at 2-4 ms an engine query.
    ExplorationRequest exploration = [] {
        ExplorationRequest request;
        request.anchorScaling = true;
        request.focusQueryLimit = 1000000;
        return request;
    }();

    /// Where the kernel pool comes from: `*.kdp.json` packs, or directories holding them.
    std::vector<std::filesystem::path> packRoots;

    /// Where the model pool comes from: CSVs of `q.<parameter>` columns.
    std::vector<std::filesystem::path> modelShapes;

    /// Corpus size per operation; 0 means everything the pools hold. Never padded.
    int64_t count = 0;

    std::map<std::string, double> shares = hipdnn_corpus_gen::defaultShares();

    std::vector<std::string> keep;

    /// Manifests whose graphs must not appear here (the held-out comparison set).
    std::vector<std::filesystem::path> excludeCorpora;

    /// Per-operation regime quotas; key "" (from `--regime-quota`) applies to every operation.
    std::map<std::string, std::map<std::string, int64_t>> regimeQuotas;
    std::vector<std::filesystem::path> regimeQuotaFiles;
    std::string quotaError;

    /// `--regime-floor`: at least this many problems in every regime the declaration can spell.
    /// Unlike a quota, a regime the engine does not serve is reported short and the run succeeds.
    int64_t regimeFloor = 0;

    /// `--form-floor`: at least this many problems under every label of every form axis an
    /// operation declares, reported and short-tolerant as a regime floor is.
    int64_t formFloor = 0;

    /// `--include-extremes`: take each numeric parameter's served min and max points first.
    bool includeExtremes = false;

    /// Ceiling in bytes across a searched problem's tensors.
    int64_t maxBytes = 256LL * 1024 * 1024;

    /// `--threads`: the search threads, each with its own hipDNN handle (and oracle), since a
    /// handle's resource managers are not thread-safe. The corpus does not depend on it.
    size_t threads = 1;
};

void printHelp(const char* program)
{
    std::cout
        << "Usage: " << program << " --operations <dir> --output <dir> [options]\n\n"
        << "  --operations <dir>     Directory of *.opmeta.json declarations (default:\n"
        << "                         the shipped ones installed beside this tool)\n"
        << "  --engine-name <name>   REQUIRED. Engine to generate for, e.g.\n"
        << "                         hipkernel:ConvFwd. Every problem is offered to it,\n"
        << "                         so the corpus is what that engine actually serves.\n"
        << "                         Needs a GPU and --plugin-dir. The engines the\n"
        << "                         plugins load that neither this nor\n"
        << "                         --also-engine-name names are added to\n"
        << "                         HIPDNN_DISABLE_ENGINES for the run (not for --probe).\n"
        << "  --engine-id <id>       Same, by id; decimal or 0x-prefixed hex\n"
        << "  --also-engine-name <name>  Another engine that must ALSO serve every\n"
        << "                         problem (repeatable): the corpus is then the\n"
        << "                         shapes all of them serve, for comparing engines.\n"
        << "  --without-engine       Generate with no engine, on no GPU. The corpus is\n"
        << "                         then every problem the DECLARATIONS express, which\n"
        << "                         is a superset of what any engine serves, and any\n"
        << "                         narrowing you add with --keep or --kdp-root is a\n"
        << "                         guess that nothing here verifies. Use only when a\n"
        << "                         provider cannot be staged.\n"
        << "  --plugin-dir <dir>     Engine plugin directory (repeatable)\n"
        << "  --output <dir>         Corpus root: graphs/, manifest.json, manifest.csv, and\n"
        << "                         commands.txt, one bench sweep per graph into results/\n"
        << "  --bench-path <path>    hipdnn_bench to name in commands.txt\n"
        << "  --operation <name>     Restrict to one declared operation\n"
        << "  --count <n>            Corpus size per operation. Combinations the engine\n"
        << "                         serves are searched further until it is met; fewer\n"
        << "                         is returned only when every one saturates (exit 0,\n"
        << "                         with a warning) and otherwise fails (exit 3).\n"
        << "                         0 (default) takes what the first pass finds. The\n"
        << "                         per-combination count is --per-combination. Each\n"
        << "                         served edge kept and one graph per admitted archetype\n"
        << "                         count against it ahead of the source shares.\n"
        << "  --per-combination <n>  First-pass problems per categorical combination\n"
        << "                         (default 50). Where a declaration weights the values\n"
        << "                         of a parameter (sdpa_fwd, sdpa_bwd) it is the mean\n"
        << "                         over the combinations of the unweighted parameters,\n"
        << "                         split among the combinations by weight. A combination\n"
        << "                         may get none (--count, the regime and form floors and\n"
        << "                         the quotas reach it), but every declared value some\n"
        << "                         combination can hold is drawn at least once, so the\n"
        << "                         first pass exceeds that budget only when there are\n"
        << "                         more such values than points\n"
        << "  --anchor-scaling       Scale each combination's archetype and neighbourhood\n"
        << "                         quotas with --count, to the mixture share of the larger\n"
        << "                         of its first-pass count and its share of --count (by\n"
        << "                         weight where values are weighted), so the declared\n"
        << "                         mixture holds at a large --count instead of diluting\n"
        << "                         into exploration. The default.\n"
        << "  --no-anchor-scaling    Fixed quotas instead: past the first pass, --count is\n"
        << "                         filled by exploration alone. manifest.json's\n"
        << "                         anchored_share reports, either way, the share of the\n"
        << "                         sweep's graphs in the corpus (after the --count cut)\n"
        << "                         drawn from archetypes or their neighbourhood\n"
        << "  --kdp-root <path>      A *.kdp.json pack, or a directory of them (repeatable)\n"
        << "  --model-shapes <csv>   Recorded shapes as q.<parameter> columns (repeatable). A\n"
        << "                         file with no column for a parameter the operation lists\n"
        << "                         in model_shape_defaults (form, layout, scale, window,\n"
        << "                         value_head_dim, sink_dtype) reads every row as the\n"
        << "                         listed value (plain, bshd, ...)\n"
        << "  --model-share <f>      Share of the corpus per source; a share of 0\n"
        << "  --kernel-share <f>     excludes that source rather than deferring it. With\n"
        << "  --sweep-share <f>      --count, each served edge kept and one sweep graph\n"
        << "                         per admitted archetype are taken ahead of the shares,\n"
        << "                         which cut what is left\n"
        << "  --keep q.<p>=<v>       Keep only problems with this facet. Repeatable:\n"
        << "                         different parameters conjoin, the same parameter\n"
        << "                         repeated widens it (q.head_dim=64 q.head_dim=128).\n"
        << "                         A clause on an enum or bool narrows the categorical\n"
        << "                         combinations before the search's bound applies\n"
        << "  --exclude-corpus <m>   manifest.json whose graphs must not recur (repeatable)\n"
        << "  --regime-quota <r>=<n> At least n problems in regime r, as manifest.csv\n"
        << "                         labels it (decode_short_mha); every operation.\n"
        << "                         Repeatable. A regime the first pass under-fills is\n"
        << "                         searched again with its declared equalities pinned.\n"
        << "                         --count below the quotas' sum does not trim them;\n"
        << "                         above it, the rest is cut as usual. 0 (default)\n"
        << "                         with quotas means the quotas alone. Exit 3 when a\n"
        << "                         quota is short and the search did not show the regime\n"
        << "                         holds no more (reported `not reached`).\n"
        << "  --regime-quotas <f>    The same as JSON: {\"<operation>\": {\"<regime>\": n}}\n"
        << "  --regime-floor <n>     At least n problems in every regime the declaration\n"
        << "                         can spell (a named quota overrides it). Searched as\n"
        << "                         quotas are; a regime the engine does not serve is\n"
        << "                         reported short in manifest.json, never an error.\n"
        << "  --form-floor <n>       At least n problems under every label of every form\n"
        << "                         axis an operation declares (sdpa_fwd's `form`: which\n"
        << "                         optional attributes and tensors the graph binds).\n"
        << "                         Keyed <axis>:<label> (form:padded) in manifest.json's\n"
        << "                         reports.regime_quota; searched and reported as\n"
        << "                         --regime-floor is, and a graph counts toward its\n"
        << "                         regime's floor too. A form is a column of its own in\n"
        << "                         manifest.csv, not part of the regime label. 0 (default)\n"
        << "                         asks for none.\n"
        << "  --focus-queries <n>    Engine queries an operation's focused searches (regime\n"
        << "                         quotas, regime and form floors) may spend (default\n"
        << "                         1000000; 0 is unlimited), split evenly over the\n"
        << "                         regimes still to search, what one leaves unspent\n"
        << "                         carried to the next. At the measured 2-4 ms a query,\n"
        << "                         1000000 is roughly 35-70 minutes. A regime it stops\n"
        << "                         short is reported short as a quota or floor is.\n"
        << "  --include-extremes     Take, before anything else, the served point with the\n"
        << "                         smallest and the largest value of each numeric\n"
        << "                         parameter: the edges of what the engine serves, which\n"
        << "                         a spread cut can leave out. Counts against --count.\n"
        << "                         manifest.json's served_extent is reported either way.\n"
        << "  --budget <n>           First-pass oracle calls per combination (default\n"
        << "                         20000); growth toward --count may reach 64x this\n"
        << "  --ceiling <n>          Largest extent to propose (default 4096). A served\n"
        << "                         maximum within a tenth of it is marked\n"
        << "                         at_search_ceiling in served_extent: the search's\n"
        << "                         edge, not the engine's\n"
        << "  --probe <k=v,...>      Report what happens to one point, and stop\n"
        << "  --max-bytes <n>        Ceiling on a searched problem's tensors (default\n"
        << "                         256 MiB). Pack and model shapes are exempt: they\n"
        << "                         are real workloads, not proposals.\n"
        << "  --max-skeleton <n>     Declared regime combinations to try (default 512)\n"
        << "  --threads <n>          Search threads (default 1, at most 256). The first\n"
        << "                         pass and each growth round search up to n\n"
        << "                         categorical combinations at once, each thread asking\n"
        << "                         the engine through a hipDNN handle of its own. The\n"
        << "                         output is identical, byte for byte, for any n.\n"
        << "                         Admission and the focused searches (quotas, floors)\n"
        << "                         stay on one thread.\n"
        << "  --seed <n>             Reproducibility seed\n\n"
        << "A search running past a minute says on stderr where it has got to, once a\n"
        << "minute.\n\n"
        << "Exit status: 0 success; 1 bad arguments or an unregistered engine; 2 empty\n"
        << "corpus; 3 fewer than --count without the engine being shown to serve no more.\n";
}

/// What the command line asks for: a run, the help text, or nothing it can parse.
enum class ParseOutcome
{
    RUN,
    HELP,
    INVALID
};

ParseOutcome parseArguments(const std::vector<std::string>& args, Options& options)
{
    for(size_t i = 1; i < args.size(); ++i)
    {
        const std::string& arg = args[i];
        // A following flag is not a value: `--output --count 5` must not write to "--count".
        // A number is the whole value or the argument is refused: `--count abc` (or an empty
        // value) must not run as `--count 0` (the whole pool), nor `--ceiling 0` leave the
        // search no extent to propose.
        hipdnn_tools::OptionReader reader(args, i);
        const auto next = [&reader]() { return reader.next(); };

        if(arg == "--help" || arg == "-h")
        {
            printHelp(args[0].c_str());
            return ParseOutcome::HELP;
        }
        if(arg == "--operations")
        {
            options.operationsDir = next();
        }
        else if(arg == "--engine-name")
        {
            options.engineName = next();
            options.engineId = hipdnn_data_sdk::utilities::engineNameToId(options.engineName);
            options.haveEngineId = true;
        }
        else if(arg == "--also-engine-name")
        {
            options.alsoEngineNames.push_back(next());
        }
        else if(arg == "--engine-id")
        {
            reader.number(
                options.engineId, hipdnn_tools::parseEngineId, std::numeric_limits<int64_t>::min());
            options.haveEngineId = true;
        }
        else if(arg == "--without-engine")
        {
            options.withoutEngine = true;
        }
        else if(arg == "--plugin-dir")
        {
            options.pluginDirs.push_back(next());
        }
        else if(arg == "--output")
        {
            options.outputDir = next();
        }
        else if(arg == "--bench-path")
        {
            options.benchPath = next();
        }
        else if(arg == "--operation")
        {
            options.onlyOperation = next();
        }
        else if(arg == "--count")
        {
            reader.integer(options.count, 0);
        }
        else if(arg == "--per-combination")
        {
            reader.integer(options.exploration.pointsPerCombination, 1);
        }
        else if(arg == "--anchor-scaling")
        {
            options.exploration.anchorScaling = true;
        }
        else if(arg == "--no-anchor-scaling")
        {
            options.exploration.anchorScaling = false;
        }
        else if(arg == "--kdp-root" || arg == "--kdp")
        {
            options.packRoots.emplace_back(next());
        }
        else if(arg == "--model-shapes")
        {
            options.modelShapes.emplace_back(next());
        }
        else if(arg == "--model-share")
        {
            reader.real(options.shares["model"], 0.0);
        }
        else if(arg == "--kernel-share")
        {
            reader.real(options.shares["kernel"], 0.0);
        }
        else if(arg == "--sweep-share")
        {
            reader.real(options.shares["sweep"], 0.0);
        }
        else if(arg == "--keep")
        {
            options.keep.push_back(next());
        }
        else if(arg == "--exclude-corpus")
        {
            options.excludeCorpora.emplace_back(next());
        }
        else if(arg == "--regime-quota")
        {
            const auto clause = next();
            const auto split = clause.rfind('=');
            if(split == std::string::npos || split == 0)
            {
                options.quotaError = "--regime-quota takes <regime>=<n>, not '" + clause + "'";
            }
            else
            {
                const auto quota = hipdnn_tools::parseInteger(clause.substr(split + 1));
                if(quota && *quota >= 0)
                {
                    options.regimeQuotas[""][clause.substr(0, split)] = *quota;
                }
                else
                {
                    options.quotaError = "--regime-quota takes <regime>=<n>, not '" + clause + "'";
                }
            }
        }
        else if(arg == "--regime-quotas")
        {
            options.regimeQuotaFiles.emplace_back(next());
        }
        else if(arg == "--regime-floor")
        {
            reader.integer(options.regimeFloor, 0);
        }
        else if(arg == "--form-floor")
        {
            reader.integer(options.formFloor, 0);
        }
        else if(arg == "--focus-queries")
        {
            reader.integer(options.exploration.focusQueryLimit, 0);
        }
        else if(arg == "--include-extremes")
        {
            options.includeExtremes = true;
        }
        else if(arg == "--budget")
        {
            reader.integer(options.exploration.budgetPerCombination, 1);
        }
        else if(arg == "--ceiling")
        {
            reader.integer(options.exploration.numericCeiling, 1);
        }
        else if(arg == "--probe")
        {
            options.probe = next();
        }
        else if(arg == "--restarts")
        {
            reader.integer(options.exploration.restarts, 1);
        }
        else if(arg == "--steps")
        {
            reader.integer(options.exploration.stepsPerStart, 1);
        }
        else if(arg == "--max-bytes")
        {
            reader.integer(options.maxBytes, 0);
        }
        else if(arg == "--max-skeleton")
        {
            reader.integer(options.exploration.maxSkeleton, 1);
        }
        else if(arg == "--seed")
        {
            // Non-negative, so the recorded (unsigned) seed passes back through --seed.
            reader.integer(options.exploration.seed, 0);
        }
        else if(arg == "--threads")
        {
            reader.integer(options.threads, 1);
            if(options.threads > MAX_SEARCH_THREADS)
            {
                std::cerr << "--threads needs a number of at most " << MAX_SEARCH_THREADS
                          << ", not '" << options.threads << "'\n";
                return ParseOutcome::INVALID;
            }
        }
        else
        {
            std::cerr << "Unknown argument: " << arg << "\n";
            printHelp(args[0].c_str());
            return ParseOutcome::INVALID;
        }
        if(reader.refused(arg, std::cerr))
        {
            return ParseOutcome::INVALID;
        }
    }
    return ParseOutcome::RUN;
}

/// The manifest's `served_extent` for one operation. With @p takeEdges, the edge points are
/// added to the sweep pool (where no pool holds them) and named in @p reserved so the cut keeps
/// them. @p admit stamps a new pool entry and returns its content key, or empty when held out.
///
/// A served maximum within a tenth of @p searchCeiling is marked `at_search_ceiling` (the walk
/// proposes nothing above it), unless the declaration bounds the parameter there.
nlohmann::json
    reportServedExtent(const hipdnn_corpus_gen::OperationMetadata& metadata,
                       const hipdnn_corpus_gen::ProblemCorpus& corpus,
                       hipdnn_corpus_gen::SourcePools& pools,
                       bool takeEdges,
                       bool searched,
                       int64_t searchCeiling,
                       std::set<std::string>& reserved,
                       const std::function<std::string(hipdnn_corpus_gen::PoolEntry&)>& admit)
{
    size_t pooledCount = 0;
    for(const auto& pool : pools)
    {
        pooledCount += pool.second.size();
    }
    std::vector<hipdnn_corpus_gen::ProblemPoint> pooled;
    pooled.reserve(pooledCount);
    std::set<std::string> pooledKeys;
    for(const auto& pool : pools)
    {
        for(const auto& entry : pool.second)
        {
            pooled.push_back(entry.point);
            pooledKeys.insert(hipdnn_corpus_gen::detail::describe(entry.point));
        }
    }
    const auto extent = hipdnn_corpus_gen::servedExtent(
        metadata, hipdnn_corpus_gen::servedPoints(corpus, pooled));

    nlohmann::json parameters = nlohmann::json::object();
    for(const auto& [name, range] : extent.ranges)
    {
        const auto* declared = metadata.find(name);
        const bool boundedBelowCeiling = declared != nullptr && declared->range.has_value()
                                         && declared->range->second <= searchCeiling;
        parameters[name]
            = {{"min", range.first},
               {"max", range.second},
               {"at_search_ceiling",
                searched && range.second * 10 >= searchCeiling * 9 && !boundedBelowCeiling}};
    }
    nlohmann::json taken = nlohmann::json::array();
    for(const auto& edge : takeEdges ? extent.edges : std::vector<hipdnn_corpus_gen::ServedEdge>{})
    {
        const auto key = hipdnn_corpus_gen::detail::describe(edge.point);
        hipdnn_corpus_gen::PoolEntry entry;
        entry.point = edge.point;
        entry.source = "sweep";
        entry.origin = metadata.operation + " extreme " + edge.end + " " + edge.parameter;
        entry.regime = hipdnn_corpus_gen::regimeLabel(metadata, entry.point);
        entry.owed = true;
        // Pooled or not, the key comes from the same stamp emission uses.
        const auto id = admit(entry);
        if(id.empty())
        {
            continue; // held out; the next most extreme is not searched for
        }
        if(pooledKeys.insert(key).second)
        {
            pools["sweep"].push_back(std::move(entry));
        }
        reserved.insert(key);
        taken.push_back({{"parameter", edge.parameter},
                         {"end", edge.end},
                         {"value", edge.value},
                         {"benchmark", id}});
    }
    bool capped = false;
    for(const auto& combination : corpus.combinations)
    {
        capped = capped || combination.searchCapped;
    }
    // How far the walks reached: a lower bound on the served region, not its edge.
    // `search_capped`: some search stopped while still finding points.
    return {{"parameters", parameters},
            {"search_ceiling", searchCeiling},
            {"served_points", extent.servedPoints},
            {"searched", searched},
            {"search_capped", capped},
            {"extremes", taken}};
}

/// Per operation, the declared value weights of each weighted categorical parameter, added to
/// `report` under the operation's name.
void addDeclaredWeights(nlohmann::json& report,
                        const hipdnn_corpus_gen::OperationMetadata& metadata)
{
    for(const auto& parameter : metadata.parameters)
    {
        if(!parameter.weights.empty())
        {
            report[metadata.operation][parameter.name] = parameter.weights;
        }
    }
}

/// Adds @p report to the manifest's @p reports under @p key, unless no operation contributed.
void addReport(nlohmann::json& reports, const char* key, const nlohmann::json& report)
{
    if(!report.empty())
    {
        reports[key] = report;
    }
}

/// The mixture of the corpus delivered, after the cut: of the sweep graphs in @p chosen, how
/// many the sweep of @p corpus drew from archetypes or their neighbourhood, and per declared
/// archetype how many of its draws the checks admitted and the cut delivered.
nlohmann::json deliveredAnchoredShare(const std::vector<hipdnn_corpus_gen::PoolEntry>& chosen,
                                      const hipdnn_corpus_gen::ProblemCorpus& corpus,
                                      bool anchorScaling)
{
    std::set<std::string> anchoredKeys;
    for(const auto& point : corpus.anchoredPoints())
    {
        anchoredKeys.insert(hipdnn_corpus_gen::detail::describe(point));
    }
    std::map<std::string, size_t> archetypeOf;
    for(const auto& combination : corpus.combinations)
    {
        for(size_t i = 0; i < combination.archetypeOf.size(); ++i)
        {
            archetypeOf.emplace(hipdnn_corpus_gen::detail::describe(combination.problems[i]),
                                combination.archetypeOf[i]);
        }
    }
    std::vector<int64_t> deliveredOf(corpus.archetypes.size(), 0);
    int64_t delivered = 0;
    int64_t anchored = 0;
    for(const auto& entry : chosen)
    {
        if(entry.source == "sweep")
        {
            ++delivered;
            const auto key = hipdnn_corpus_gen::detail::describe(entry.point);
            anchored += static_cast<int64_t>(anchoredKeys.count(key));
            const auto found = archetypeOf.find(key);
            if(found != archetypeOf.end())
            {
                ++deliveredOf[found->second];
            }
        }
    }
    auto archetypes = nlohmann::json::object();
    for(size_t i = 0; i < corpus.archetypes.size(); ++i)
    {
        const auto& tally = corpus.archetypes[i];
        archetypes[tally.name]
            = nlohmann::json{{"drawn", tally.drawn},
                             {"refused_by_constraints", tally.refusedByConstraints},
                             {"refused_by_oracle", tally.refusedByOracle},
                             {"admitted", tally.admitted},
                             {"held", tally.held},
                             {"repeated", tally.repeated},
                             {"delivered", deliveredOf[i]}};
    }
    return nlohmann::json{
        {"anchored", anchored},
        {"delivered", delivered},
        {"share",
         delivered == 0 ? 0.0 : static_cast<double>(anchored) / static_cast<double>(delivered)},
        {"anchor_scaling", anchorScaling},
        {"archetypes", archetypes}};
}

/// Why no draw of @p tally's archetype was admitted. Each refused point kept is classed: a
/// graph that does not build, one over the --max-bytes ceiling, or one the engine or a --keep
/// clause declined. Each class present is counted, with an example, since one point does not
/// tell a size ceiling from an engine that declines the archetype's other sizes too. With
/// @p kept (a --keep clause narrowed the combinations), an archetype given no points or only
/// points that break the constraints may simply fit none of the combinations left.
std::string whyNeverAdmitted(const hipdnn_corpus_gen::ArchetypeTally& tally,
                             const hipdnn_corpus_gen::OperationMetadata& metadata,
                             int64_t maxBytes,
                             bool kept)
{
    const std::string keepNote
        = kept ? " (--keep may have left out every combination it fits)" : "";
    if(tally.drawn == 0)
    {
        return tally.repeated > 0
                   ? std::string("every draw repeated a point its combination had already judged")
                   : "no explored combination it fits was given points" + keepNote;
    }
    const auto constraintRefusals
        = tally.refusedByConstraints > 0
              ? std::to_string(tally.refusedByConstraints) + " broke a declared constraint"
              : std::string();
    if(tally.refused.empty())
    {
        // Neither admitted, held nor refused by the oracle: every draw broke a constraint.
        return "every draw broke a declared constraint" + keepNote;
    }
    struct Class
    {
        int64_t count = 0;
        std::string example;
    };
    Class unbuildable;
    Class oversized;
    Class declined;
    for(const auto& point : tally.refused)
    {
        const auto described = hipdnn_corpus_gen::detail::describe(point);
        const auto built = hipdnn_corpus_gen::buildAdmissible(metadata, point);
        Class* into = &declined;
        std::string example = described;
        if(!built.has_value())
        {
            into = &unbuildable;
        }
        else if(const auto bytes = hipdnn_corpus_gen::graphBytes(*built);
                maxBytes > 0 && bytes > maxBytes)
        {
            into = &oversized;
            example += " needs " + std::to_string(bytes >> 20) + " MiB";
        }
        if(into->count++ == 0)
        {
            into->example = example;
        }
    }
    std::string reasons = "of " + std::to_string(tally.refused.size()) + " refused points kept";
    if(!constraintRefusals.empty())
    {
        reasons = constraintRefusals + "; " + reasons;
    }
    const auto add = [&reasons](const Class& found, const std::string& what) {
        if(found.count > 0)
        {
            reasons += "; " + std::to_string(found.count) + " " + what + ", e.g. " + found.example;
        }
    };
    add(oversized, "over --max-bytes (" + std::to_string(maxBytes >> 20) + " MiB)");
    add(declined, "declined by the engine or a --keep clause");
    add(unbuildable, "do not build");
    return reasons;
}

/// Weighs the sweep's pool of @p pools for the cut (weighGroups) and says on stderr which
/// unweighted parameters the declared constraints keep from equal shares.
void weighSweep(hipdnn_corpus_gen::SourcePools& pools,
                const hipdnn_corpus_gen::OperationMetadata& metadata,
                const std::string& operation)
{
    const auto sweep = pools.find("sweep");
    if(sweep == pools.end())
    {
        return;
    }
    const auto weighing = hipdnn_corpus_gen::weighGroups(sweep->second, metadata);
    if(weighing.uneven.empty())
    {
        return;
    }
    std::string names;
    for(const auto& name : weighing.uneven)
    {
        names += (names.empty() ? "" : ", ") + name;
    }
    std::cerr << operation << ": the declared constraints tie the values of " << names
              << " to others', so the --count cut keeps them as the first pass left them, "
                 "not at equal shares\n";
}

/// The focused searches of one operation's regimes short of their quota or floor.
///
/// `--focus-queries` (ExplorationRequest::focusQueryLimit) is split evenly over the regimes still
/// to search, and what one leaves unspent is carried to the next: a NAIVE engine's focus over
/// every regime ran past 12 hours with each lane bounded but nothing bounding their sum. Each
/// problem found is handed to @p keep; @p pooledBefore gets each regime's count before its search.
std::map<std::string, hipdnn_corpus_gen::RegimeSearchResult>
    searchShortRegimes(const hipdnn_corpus_gen::OperationMetadata& metadata,
                       const std::string& operation,
                       const std::map<std::string, int64_t>& quotas,
                       const std::map<std::string, std::set<std::string>>& byRegime,
                       bool coverageIsPack,
                       const ExplorationRequest& exploration,
                       const std::map<std::string, hipdnn_corpus_gen::RegimeFocus>& focus,
                       const hipdnn_corpus_gen::ProblemOracle& admits,
                       const hipdnn_corpus_gen::ProblemOracle& held,
                       const std::vector<ProblemPoint>& anchors,
                       std::map<std::string, int64_t>& pooledBefore,
                       const std::function<void(hipdnn_corpus_gen::PoolEntry)>& keep)
{
    const auto pooled = [&byRegime](const std::string& regime) {
        const auto counted = byRegime.find(regime);
        return counted == byRegime.end() ? int64_t{0}
                                         : static_cast<int64_t>(counted->second.size());
    };
    const auto focusLimit = exploration.focusQueryLimit;
    int64_t focusLeft = focusLimit;
    int64_t regimesLeft = 0;
    for(const auto& [regime, asked] : quotas)
    {
        if(pooled(regime) < asked && !coverageIsPack)
        {
            ++regimesLeft;
        }
    }

    std::map<std::string, hipdnn_corpus_gen::RegimeSearchResult> focused;
    for(const auto& [regime, asked] : quotas)
    {
        const auto have = pooled(regime);
        pooledBefore[regime] = have;
        if(have >= asked || coverageIsPack)
        {
            // A pack-coverage engine serves only its pack; searching cannot help.
            continue;
        }
        auto request = exploration;
        if(focusLimit > 0)
        {
            request.focusQueryLimit = focusLeft / regimesLeft;
        }
        --regimesLeft;
        hipdnn_corpus_gen::RegimeSearchResult found;
        if(focusLimit > 0 && request.focusQueryLimit == 0)
        {
            // Too little left to ask the engine once: short, as a spent search is.
            found.queryLimitReached = true;
        }
        else
        {
            found = hipdnn_corpus_gen::exploreRegime(
                metadata, focus.at(regime), request, asked - have, admits, held, anchors);
        }
        focusLeft -= found.queries;
        size_t draw = 0;
        for(const auto& point : found.problems)
        {
            hipdnn_corpus_gen::PoolEntry entry;
            entry.point = point;
            entry.source = "sweep";
            entry.origin = operation;
            entry.origin += " focus ";
            entry.origin += regime;
            entry.origin += " draw ";
            entry.origin += std::to_string(draw++);
            entry.regime = hipdnn_corpus_gen::regimeLabel(metadata, entry.point);
            entry.owed = true;
            keep(std::move(entry));
        }
        const char* stop = "";
        if(found.saturated)
        {
            stop = ", saturated";
        }
        else if(found.queryLimitReached)
        {
            stop = ", stopped at its share of --focus-queries";
        }
        else if(found.searchCapped)
        {
            stop = ", budget limit";
        }
        else if(static_cast<int64_t>(found.problems.size()) < asked - have)
        {
            stop = ", not reached";
        }
        std::cerr << "  focus " << regime << ": " << have << " pooled, " << asked - have
                  << " wanted, " << found.problems.size() << " found (" << found.inRegime << " of "
                  << found.proposed << " proposals in the regime, " << found.queries
                  << " engine queries)" << stop << "\n";
        focused.emplace(regime, std::move(found));
    }
    return focused;
}

/// The SHORT line of a quota its regime did not fill, saying why when @p search (the regime's
/// focused search, or null when none ran) stopped at a limit.
std::string shortQuotaLine(const std::string& operation,
                           const std::string& regime,
                           int64_t taken,
                           int64_t asked,
                           const hipdnn_corpus_gen::RegimeSearchResult* search)
{
    std::string line = operation;
    line += ' ';
    line += regime;
    line += ": ";
    line += std::to_string(taken);
    line += " of ";
    line += std::to_string(asked);
    if(search != nullptr && search->queryLimitReached)
    {
        line += " (focused search spent its share of --focus-queries (";
        line += std::to_string(search->queries);
        line += " engine queries); raise --focus-queries)";
    }
    else if(search != nullptr && search->searchCapped)
    {
        line += " (focused search stopped at its budget limit while still finding points; "
                "raise --budget)";
    }
    else
    {
        line += " (not reached)";
    }
    return line;
}

/// One line per operation searched against an engine: its queries, the time spent in them
/// against the wall time since @p searchStart, and their cost per query. When @p threads
/// searched at once, the query time is every thread's added up, thread-seconds that can exceed
/// the wall time, and the line says so.
void printQueryTiming(const std::string& operation,
                      const hipdnn_corpus_gen::OracleTiming& timing,
                      std::chrono::steady_clock::time_point searchStart,
                      size_t threads)
{
    if(timing.queries == 0)
    {
        return;
    }
    const auto wall
        = std::chrono::duration<double>(std::chrono::steady_clock::now() - searchStart).count();
    const auto perQuery
        = [&timing](double seconds) { return seconds * 1e6 / static_cast<double>(timing.queries); };
    const auto spent = timing.buildSeconds + timing.loadSeconds + timing.askSeconds;
    std::array<char, 64> spentText{};
    if(threads > 1)
    {
        std::snprintf(spentText.data(),
                      spentText.size(),
                      "%.1f thread-seconds (%zu threads)",
                      spent,
                      threads);
    }
    else
    {
        std::snprintf(spentText.data(), spentText.size(), "%.1f s", spent);
    }
    std::fprintf(stderr,
                 "%s: %lld engine queries in %s of %.1f s -- per query: build %.0f us, "
                 "load %.0f us, ask %.0f us\n",
                 operation.c_str(),
                 static_cast<long long>(timing.queries),
                 spentText.data(),
                 wall,
                 perQuery(timing.buildSeconds),
                 perQuery(timing.loadSeconds),
                 perQuery(timing.askSeconds));
}

/// The progress report of @p operation, whose clock started at @p start: a line on stderr once
/// it has run a minute, then at most once a minute, so a short run says nothing. Its searches
/// report through it, and so do the loops that admit and write its problems. It says only what
/// has finished, so it reads the same at any --threads but for the time; it writes nothing
/// else.
std::function<void(const hipdnn_corpus_gen::SearchProgress&)>
    progressLine(const std::string& operation, std::chrono::steady_clock::time_point start)
{
    static constexpr std::chrono::minutes INTERVAL{1};
    // Shared by the copies the searches' requests take, so every stage keeps the one pace.
    const auto due = std::make_shared<std::chrono::steady_clock::time_point>(start + INTERVAL);
    return [operation, start, due](const hipdnn_corpus_gen::SearchProgress& progress) {
        const auto now = std::chrono::steady_clock::now();
        if(now < *due)
        {
            return;
        }
        *due = now + INTERVAL;
        const auto seconds = std::chrono::duration_cast<std::chrono::seconds>(now - start).count();
        std::ostringstream line;
        line << "corpus_gen: " << operation << ": " << progress.stage << " " << progress.done << "/"
             << progress.total << " " << progress.unit << ", " << progress.queries
             << " oracle queries, ";
        const auto twoDigits
            = [&line](long long value) { line << (value < 10 ? "0" : "") << value; };
        if(seconds >= 3600)
        {
            line << seconds / 3600 << "h";
            twoDigits(seconds / 60 % 60);
        }
        else
        {
            line << seconds / 60;
        }
        line << "m";
        twoDigits(seconds % 60);
        line << "s\n";
        // One write, so the line is never split by another.
        std::cerr << line.str();
    };
}

/// Leaves the engines a run does not ask out of the plugins' load. A plugin answers one engine's
/// applicability by evaluating every engine it registered, so the engines of @p engines that
/// @p asked does not name go into HIPDNN_DISABLE_ENGINES (after the caller's own entries) and
/// the plugins are reloaded: eager unloading releases them now that no handle holds them; lazy
/// is the default. @p handle is then one made after the reload. False, having said why, when
/// the reload fails or an asked engine is not registered after it.
bool loadOnlyAskedEngines(hipdnnHandle_t& handle,
                          const std::vector<std::pair<int64_t, std::string>>& engines,
                          const std::vector<std::string>& asked)
{
    std::vector<std::string> loadedNames;
    loadedNames.reserve(engines.size());
    for(const auto& engine : engines)
    {
        loadedNames.push_back(engine.second);
    }
    const auto callerDisabled = hipdnn_data_sdk::utilities::getEnv("HIPDNN_DISABLE_ENGINES", "");
    const auto disabled = hipdnn_corpus_gen::disabledEngines(loadedNames, asked, callerDisabled);
    if(disabled == callerDisabled)
    {
        return true;
    }
    hipdnnDestroy(handle);
    handle = nullptr;
    hipdnn_data_sdk::utilities::setEnv("HIPDNN_DISABLE_ENGINES", disabled.c_str());
    if(hipdnnSetPluginUnloadMode_ext(HIPDNN_PLUGIN_UNLOAD_EAGER) != HIPDNN_STATUS_SUCCESS
       || hipdnnSetPluginUnloadMode_ext(HIPDNN_PLUGIN_UNLOAD_LAZY) != HIPDNN_STATUS_SUCCESS
       || hipdnnCreate(&handle) != HIPDNN_STATUS_SUCCESS)
    {
        std::cerr << "Failed to reload the engine plugins with only the asked engines\n";
        return false;
    }
    const auto reloaded = loadedEngines(handle);
    for(const auto& name : asked)
    {
        if(std::none_of(
               reloaded.begin(), reloaded.end(), [&](const auto& e) { return e.second == name; }))
        {
            std::cerr << "Engine '" << name
                      << "' is not registered once the plugins are reloaded; is it "
                         "listed in HIPDNN_DISABLE_ENGINES?\n";
            return false;
        }
    }
    return true;
}

/// Adds a hipDNN handle per search thread past the first to @p handles, @p threads in all with
/// the first's: a handle's resource managers are not thread-safe. False, having said why, when
/// one cannot be made.
bool createSearchHandles(size_t threads, std::vector<hipdnnHandle_t>& handles)
{
    for(size_t thread = 1; thread < threads; ++thread)
    {
        hipdnnHandle_t extra = nullptr;
        if(hipdnnCreate(&extra) != HIPDNN_STATUS_SUCCESS)
        {
            std::cerr << "Failed to create a hipDNN handle for search thread " << thread << "\n";
            return false;
        }
        handles.push_back(extra);
    }
    return true;
}

/// What a search thread past the first counts apart from the others. The first counts into the
/// operation's own tallies, as admission and the focused searches do: it uses the main thread's
/// handle, and the main thread only waits while the search runs.
struct SearchTally
{
    int64_t buildFailures = 0;
    std::string firstBuildError;
    hipdnn_corpus_gen::OracleTiming timing;
};

/// Adds what the search threads past the first counted in @p tallies to @p result and
/// @p timing, in thread order. The times become thread-seconds, more than the wall time.
void addSearchTallies(const std::vector<SearchTally>& tallies,
                      hipdnn_corpus_gen::MetadataOperationCorpus& result,
                      hipdnn_corpus_gen::OracleTiming& timing)
{
    for(size_t thread = 1; thread < tallies.size(); ++thread)
    {
        const auto& apart = tallies[thread];
        result.buildFailures += apart.buildFailures;
        if(result.firstBuildError.empty())
        {
            result.firstBuildError = apart.firstBuildError;
        }
        timing += apart.timing;
    }
}

/// The graphs of the excluded corpora (`--exclude-corpus`), asked about by point.
///
/// An excluded configuration is valid -- the engine serves it -- and only not returned: the
/// search holds it, as it holds a point already pooled, and keeps walking through it. Refused
/// instead, it fences the walk out of the region the excluded corpora cover, and a search that
/// starts there finds nothing new however many problems are asked for. The key is the one the
/// graph would be written under, computed exactly as emission computes it.
class ExcludedGraphs
{
public:
    using Declarations = std::vector<std::pair<std::string, hipdnn_corpus_gen::OperationMetadata>>;

    ExcludedGraphs(std::set<std::string> keys, const Declarations& declarations)
        : _keys(std::move(keys))
        , _declarations(&declarations)
    {
    }

    /// Whether an excluded corpus holds @p point's graph. It counts nothing, so the search may
    /// ask from every thread, and about runs it discards (see ProblemCorpus::heldReached).
    bool holds(const std::string& operation, const ProblemPoint& point)
    {
        return !keyOf(operation, point).empty();
    }

    /// The same, counting the graph as held out when one does.
    bool holdOut(const std::string& operation, const ProblemPoint& point)
    {
        return holdOut(keyOf(operation, point));
    }

    /// Whether an excluded corpus holds the graph keyed @p key, counting it as held out when one
    /// does.
    bool holdOut(const std::string& key)
    {
        if(key.empty() || _keys.count(key) == 0)
        {
            return false;
        }
        _heldOut.insert(key);
        return true;
    }

    /// Counts as held out what the search held of these: each point of @p reached
    /// (ProblemCorpus::heldReached) that @p pooled, described, does not hold, and that an
    /// excluded corpus does.
    void holdOutReached(const std::string& operation,
                        const std::vector<ProblemPoint>& reached,
                        const std::set<std::string>& pooled)
    {
        for(const auto& point : reached)
        {
            if(pooled.count(hipdnn_corpus_gen::detail::describe(point)) == 0)
            {
                holdOut(operation, point);
            }
        }
    }

    /// The excluded graphs this run held out.
    const std::set<std::string>& heldOut() const
    {
        return _heldOut;
    }

private:
    /// The content key of @p point's graph when an excluded corpus holds it, else empty. The
    /// memo is locked; the graph is built outside the lock, two threads racing on one point
    /// computing the same key.
    std::string keyOf(const std::string& operation, const ProblemPoint& point)
    {
        if(_keys.empty())
        {
            return {};
        }
        const auto described = operation + "|" + hipdnn_corpus_gen::detail::describe(point);
        {
            const std::lock_guard<std::mutex> lock(_mutex);
            const auto known = _memo.find(described);
            if(known != _memo.end())
            {
                return known->second;
            }
        }
        std::string held;
        const auto declaration
            = std::find_if(_declarations->begin(), _declarations->end(), [&](const auto& entry) {
                  return entry.second.operation == operation;
              });
        if(declaration != _declarations->end())
        {
            const auto graph = hipdnn_corpus_gen::buildGraphFor(declaration->second, point);
            if(graph.ok())
            {
                auto key = hipdnn_corpus_gen::stampGraphIdentity(
                               graph.bytes,
                               hipdnn_corpus_gen::graphNameFor(
                                   operation,
                                   hipdnn_corpus_gen::regimeLabel(declaration->second, point),
                                   point))
                               .key;
                if(_keys.count(key) > 0)
                {
                    held = std::move(key);
                }
            }
        }
        const std::lock_guard<std::mutex> lock(_mutex);
        _memo.emplace(described, held);
        return held;
    }

    std::set<std::string> _keys;
    const Declarations* _declarations;
    /// Per `<operation>|<point>`, keyOf's answer.
    std::map<std::string, std::string> _memo;
    std::mutex _mutex;
    std::set<std::string> _heldOut;
};

/// The search account's manifest report, also said on stderr.
nlohmann::json reportSearchAccount(const hipdnn_corpus_gen::ProblemCorpus& corpus)
{
    const auto& account = corpus.search;
    std::cerr << corpus.operation << ": " << corpus.constraintAdmissions
              << " oracle queries; first searches of " << account.searched
              << " combinations checked " << account.seedChecks << " seeds ("
              << account.seedsAccepted << " accepted), " << account.drawChecks
              << " foothold draws (" << account.drawsAccepted << " accepted), "
              << account.walkChecks << " walk steps; " << account.noSeedAccepted
              << " accepted no seed, of which " << account.recoveredByDraws
              << " found a foothold by drawing\n";
    return nlohmann::json{{"oracle_queries", corpus.constraintAdmissions},
                          {"searched", account.searched},
                          {"pooled_shapes", account.pooledShapes},
                          {"seed_checks", account.seedChecks},
                          {"seeds_accepted", account.seedsAccepted},
                          {"draw_checks", account.drawChecks},
                          {"draws_accepted", account.drawsAccepted},
                          {"walk_checks", account.walkChecks},
                          {"no_seed_accepted", account.noSeedAccepted},
                          {"recovered_by_draws", account.recoveredByDraws},
                          {"found_nothing", account.foundNothing}};
}

/// An archetype is a workload the declaration names; one with no point in the corpus is said,
/// with the reason, rather than left to be noticed missing. One whose admitted draws another
/// source already holds is in the corpus under that source.
void warnNeverAdmitted(const hipdnn_corpus_gen::ProblemCorpus& corpus,
                       const hipdnn_corpus_gen::OperationMetadata& metadata,
                       int64_t maxBytes,
                       bool kept)
{
    if(metadata.mixture.isExplorationOnly())
    {
        return;
    }
    for(const auto& tally : corpus.archetypes)
    {
        if(tally.admitted == 0 && tally.held == 0)
        {
            std::cerr << "\n  WARNING: archetype " << tally.name << " was never admitted ("
                      << tally.drawn
                      << " drawn): " << whyNeverAdmitted(tally, metadata, maxBytes, kept);
        }
    }
}

/// What the exploration of @p corpus reached, on stderr: the distinct feasible points and the
/// cells the corpus spreads them over, the declared constraints' verdicts where they refused
/// any or admitted none, what a bound left unexplored, and the archetypes never admitted
/// (@p kept: a --keep clause narrowed the combinations).
void reportExploration(const hipdnn_corpus_gen::ProblemCorpus& corpus,
                       const hipdnn_corpus_gen::OperationMetadata& metadata,
                       bool searched,
                       int64_t maxBytes,
                       bool kept)
{
    for(const auto& combination : corpus.combinations)
    {
        if(combination.stats.distinct > 0)
        {
            std::cerr << "\n    " << hipdnn_corpus_gen::detail::describe(combination.categorical)
                      << ": " << combination.stats.distinct << " distinct feasible, "
                      << combination.stats.cellsOccupied << "/" << combination.stats.cells
                      << " cells";
        }
    }
    if(searched && (corpus.constraintRejections > 0 || corpus.constraintAdmissions == 0))
    {
        std::cerr << " [constraints admitted " << corpus.constraintAdmissions << ", refused "
                  << corpus.constraintRejections << "]";
    }
    for(const auto& skipped : corpus.skippedCombinations)
    {
        std::cerr << "\n  " << skipped;
    }
    warnNeverAdmitted(corpus, metadata, maxBytes, kept);
}

/// One graph of each admitted archetype is kept through the cut, as the served edges are: an
/// archetype is a workload the declaration names, and a cut to @p count would otherwise drop
/// the rarer ones. Each one's first admitted point, within the room @p count leaves past
/// @p quotas and what @p reserved already holds, so the corpus never outgrows it; when not all
/// fit, @p seed picks which. Without a count (0) nothing is cut.
void reserveArchetypes(const hipdnn_corpus_gen::ProblemCorpus& corpus,
                       int64_t count,
                       const std::map<std::string, int64_t>& quotas,
                       uint64_t seed,
                       std::set<std::string>& reserved)
{
    if(count <= 0)
    {
        return;
    }
    int64_t room = count - static_cast<int64_t>(reserved.size());
    for(const auto& quota : quotas)
    {
        room -= quota.second;
    }
    std::vector<std::optional<ProblemPoint>> firstAdmitted(corpus.archetypes.size());
    for(const auto& combination : corpus.combinations)
    {
        for(size_t i = 0; i < combination.archetypeOf.size(); ++i)
        {
            auto& first = firstAdmitted[combination.archetypeOf[i]];
            if(!first.has_value())
            {
                first = combination.problems[i];
            }
        }
    }
    const hipdnn_corpus_gen::detail::ScatteredOrder order(firstAdmitted.size(), seed);
    for(size_t step = 0; step < firstAdmitted.size() && room > 0; ++step)
    {
        const auto& first = firstAdmitted[order(step)];
        if(first.has_value() && reserved.insert(hipdnn_corpus_gen::detail::describe(*first)).second)
        {
            --room;
        }
    }
}

int runGenerator(const std::vector<std::string>& args)
{
    Options options;
    const auto parse = parseArguments(args, options);
    if(parse == ParseOutcome::HELP)
    {
        return 0;
    }
    if(parse == ParseOutcome::INVALID)
    {
        return 1;
    }
    if(options.operationsDir.empty())
    {
        // The declarations installed beside the tool.
        options.operationsDir = (hipdnn_data_sdk::utilities::getCurrentExecutableDirectory()
                                 / HIPDNN_CORPUS_GEN_DEFAULT_OPERATIONS_RELDIR)
                                    .lexically_normal()
                                    .string();
    }
    if(!options.quotaError.empty())
    {
        std::cerr << options.quotaError << "\n";
        return 1;
    }
    // An engine is required unless explicitly waived: without one the corpus is a superset of
    // what any engine serves, and the survivors of benchmarking are a skewed sample.
    if(options.haveEngineId && options.withoutEngine)
    {
        std::cerr << "--without-engine contradicts --engine-name/--engine-id; pick one\n";
        return 1;
    }
    if(!options.haveEngineId && !options.withoutEngine)
    {
        std::cerr << "--engine-name (or --engine-id) is required.\n"
                  << "\n"
                  << "  A corpus is generated FOR an engine: every problem is offered to it, so\n"
                  << "  what comes out is what that engine serves. This needs a GPU and\n"
                  << "  --plugin-dir pointing at the provider.\n"
                  << "\n"
                  << "  To generate with no engine and no GPU, pass --without-engine. Understand\n"
                  << "  what that gives you: every problem the declarations express, which is a\n"
                  << "  superset of what any engine serves. --keep and --kdp-root narrow it by\n"
                  << "  inference, not by asking, and an engine trained on a corpus it mostly\n"
                  << "  declines is biased rather than merely small.\n";
        return 1;
    }
    if(options.withoutEngine)
    {
        std::cerr << "WARNING: generating without an engine. This corpus is UNVERIFIED -- no\n"
                  << "WARNING: engine was asked whether it serves any of these problems, and\n"
                  << "WARNING: any --keep/--kdp-root narrowing here is a guess. Do not train\n"
                  << "WARNING: an engine model on it without checking what survives\n"
                  << "WARNING: benchmarking, and do not treat the survivors as a random\n"
                  << "WARNING: sample of it.\n";
    }
    if(!options.probe.empty() && !options.haveEngineId)
    {
        // A probe reports which engines accept a point, so it needs an engine.
        std::cerr << "--probe needs --engine-name (or --engine-id)\n";
        return 1;
    }

    const auto declarations = hipdnn_corpus_gen::loadOperationDirectory(options.operationsDir);
    for(const auto& error : declarations.errors)
    {
        // A declaration that fails to load would otherwise look like an engine refusal.
        std::cerr << "metadata error: " << error << "\n";
    }
    if(declarations.operations.empty())
    {
        std::cerr << "no usable declarations in " << options.operationsDir << "\n";
        return 1;
    }

    auto selected = declarations;
    if(!options.onlyOperation.empty())
    {
        selected.operations.clear();
        for(const auto& entry : declarations.operations)
        {
            if(entry.second.operation == options.onlyOperation)
            {
                selected.operations.push_back(entry);
            }
        }
        if(selected.operations.empty())
        {
            // Either this build predates the declaration, or nothing declares the operation:
            // say which operations are declared and where a new one goes.
            std::cerr << "no declaration for operation '" << options.onlyOperation << "' in "
                      << options.operationsDir << "; declared:";
            for(const auto& entry : declarations.operations)
            {
                std::cerr << " " << entry.second.operation;
            }
            std::cerr << "\nan operation none of these declares needs an <operation>.opmeta.json "
                         "there and a graph builder in GraphBuilderRegistry.hpp before an "
                         "engine for it can be measured (projects/hipdnn/docs/"
                         "AddingNewOperations.md, Corpus Generation)\n";
            return 1;
        }
    }

    if(!options.pluginDirs.empty())
    {
        std::vector<const char*> paths;
        paths.reserve(options.pluginDirs.size());
        for(const auto& dir : options.pluginDirs)
        {
            paths.push_back(dir.c_str());
        }
        if(hipdnnSetEnginePluginPaths_ext(
               paths.size(), paths.data(), HIPDNN_PLUGIN_LOADING_ABSOLUTE)
           != HIPDNN_STATUS_SUCCESS)
        {
            std::cerr << "Failed to set engine plugin paths\n";
            return 1;
        }
    }

    // Clauses are validated against the loaded declarations' parameters.
    std::vector<std::string> declaredParameters;
    for(const auto& entry : selected.operations)
    {
        for(const auto& parameter : entry.second.parameters)
        {
            declaredParameters.push_back(parameter.name);
        }
    }
    // Parsed into the exploration request: the clauses on an enum or bool parameter narrow the
    // categorical combinations ahead of the search's bound, and every clause still filters
    // points in the search's oracle.
    const auto& keep = options.exploration.keep;
    std::string keepError;
    if(!hipdnn_corpus_gen::parseKeepClauses(
           options.keep, declaredParameters, options.exploration.keep, keepError))
    {
        std::cerr << keepError << "\n";
        return 1;
    }

    // Compile quotas up front: an unspellable regime would otherwise search, then report as
    // saturated.
    for(const auto& path : options.regimeQuotaFiles)
    {
        std::ifstream file(path);
        nlohmann::json quotas;
        if(!file || !(file >> quotas) || !quotas.is_object())
        {
            std::cerr << "cannot read --regime-quotas " << path
                      << " as {\"<operation>\": {\"<regime>\": n}}\n";
            return 1;
        }
        for(const auto& operation : quotas.items())
        {
            for(const auto& quota : operation.value().items())
            {
                if(!quota.value().is_number_integer())
                {
                    std::cerr << path << ": quota for " << operation.key() << "/" << quota.key()
                              << " is not an integer\n";
                    return 1;
                }
                options.regimeQuotas[operation.key()][quota.key()] = quota.value().get<int64_t>();
            }
        }
    }
    std::map<std::string, std::map<std::string, int64_t>> quotasFor;
    std::map<std::string, std::map<std::string, hipdnn_corpus_gen::RegimeFocus>> focusFor;
    for(const auto& requested : options.regimeQuotas)
    {
        const auto& operation = requested.first;
        const auto& quotas = requested.second;
        const bool named = !operation.empty();
        const bool selectedHere
            = std::any_of(selected.operations.begin(),
                          selected.operations.end(),
                          [&](const auto& entry) { return entry.second.operation == operation; });
        if(named && !selectedHere)
        {
            std::cerr << "--regime-quotas names operation '" << operation
                      << "', which is not among those being generated\n";
            return 1;
        }
        for(const auto& entry : selected.operations)
        {
            const auto& metadata = entry.second;
            if(named && metadata.operation != operation)
            {
                continue;
            }
            for(const auto& [regime, count] : quotas)
            {
                std::string error;
                const auto focus = hipdnn_corpus_gen::compileRegimeFocus(metadata, regime, error);
                if(!focus.has_value())
                {
                    std::cerr << error << "\n";
                    return 1;
                }
                if(count < 0)
                {
                    std::cerr << "quota for " << regime << " is negative\n";
                    return 1;
                }
                quotasFor[metadata.operation][regime] = count;
                focusFor[metadata.operation].emplace(regime, *focus);
            }
        }
    }
    // Floors: every regime the declaration spells, where no quota named it. Kept apart so a
    // short floor reports instead of failing the run.
    std::map<std::string, std::set<std::string>> floorsFor;
    if(options.regimeFloor < 0)
    {
        std::cerr << "--regime-floor is negative\n";
        return 1;
    }
    // A form key (`form:padded`) never equals a regime label, so regime and form floors share
    // the maps.
    const auto addFloors = [&](const std::string& operation,
                               std::map<std::string, hipdnn_corpus_gen::RegimeFocus> floors,
                               int64_t count) {
        for(auto& [key, focus] : floors)
        {
            quotasFor[operation][key] = count;
            focusFor[operation].emplace(key, std::move(focus));
            floorsFor[operation].insert(key);
        }
    };
    for(const auto& entry : selected.operations)
    {
        const auto& operation = entry.second.operation;
        if(options.regimeFloor > 0)
        {
            addFloors(operation,
                      hipdnn_corpus_gen::regimeFloors(entry.second, quotasFor[operation]),
                      options.regimeFloor);
        }
        if(options.formFloor > 0)
        {
            addFloors(operation, hipdnn_corpus_gen::formFloors(entry.second), options.formFloor);
        }
    }

    // Exclusion is by content key, so a graph an earlier set holds under another name is
    // still held out.
    std::set<std::string> excluded;
    try
    {
        excluded = hipdnn_corpus_gen::excludedGraphKeys(options.excludeCorpora);
    }
    catch(const std::exception& error)
    {
        std::cerr << "--exclude-corpus: " << error.what() << "\n";
        return 1;
    }

    // Only with an engine, so engine-free runs need no GPU. MIOpen's AI solver predictor
    // dominates applicability queries without changing the solution count this tool reads, so
    // disable it unless the caller set it.
    if(options.haveEngineId)
    {
        // An empty value counts as unset.
        if(hipdnn_data_sdk::utilities::getEnv("MIOPEN_DEBUG_ENABLE_AI_IMMED_MODE_FALLBACK").empty())
        {
            hipdnn_data_sdk::utilities::setEnv("MIOPEN_DEBUG_ENABLE_AI_IMMED_MODE_FALLBACK", "0");
        }
    }

    hipdnnHandle_t handle = nullptr;
    if(options.haveEngineId && hipdnnCreate(&handle) != HIPDNN_STATUS_SUCCESS)
    {
        std::cerr << "Failed to create a hipDNN handle\n";
        return 1;
    }
    /// The handles of the search threads past the first, which uses @ref handle.
    std::vector<hipdnnHandle_t> searchHandles;
    const auto release = [&handle, &searchHandles]() {
        if(handle != nullptr)
        {
            hipdnnDestroy(handle);
        }
        for(auto* extra : searchHandles)
        {
            hipdnnDestroy(extra);
        }
    };

    std::string resolvedEngine = options.engineName;
    if(handle != nullptr)
    {
        const auto engines = loadedEngines(handle);
        const auto requested = std::find_if(engines.begin(), engines.end(), [&](const auto& e) {
            return options.engineName.empty() ? e.first == options.engineId
                                              : e.second == options.engineName;
        });
        if(requested == engines.end())
        {
            std::cerr << "Engine "
                      << (options.engineName.empty() ? std::to_string(options.engineId)
                                                     : "'" + options.engineName + "'")
                      << " is not registered by any loaded plugin";
            if(options.pluginDirs.empty())
            {
                std::cerr << " (no --plugin-dir was given, so only the default search path "
                             "was loaded)";
            }
            std::cerr << ".\n";
            if(engines.empty())
            {
                std::cerr << "No engines are loaded at all: check --plugin-dir.\n";
            }
            else
            {
                std::cerr << "Loaded engines:\n";
                for(const auto& engine : engines)
                {
                    std::fprintf(stderr,
                                 "  %s (0x%016llX)\n",
                                 engine.second.c_str(),
                                 static_cast<unsigned long long>(engine.first));
                }
            }
            release();
            return 1;
        }
        // Use the registered id rather than the name's hash.
        options.engineId = requested->first;
        resolvedEngine = requested->second;
        for(const auto& name : options.alsoEngineNames)
        {
            const auto also = std::find_if(
                engines.begin(), engines.end(), [&](const auto& e) { return e.second == name; });
            if(also == engines.end())
            {
                std::cerr << "Engine '" << name << "' (--also-engine-name) is not registered by "
                          << "any loaded plugin.\n";
                release();
                return 1;
            }
            options.alsoEngineIds.push_back(also->first);
        }

        // Ask only the named engines. A probe ranks every loaded engine, so it keeps them all.
        std::vector<std::string> askedNames{resolvedEngine};
        askedNames.insert(
            askedNames.end(), options.alsoEngineNames.begin(), options.alsoEngineNames.end());
        if(options.probe.empty() && !loadOnlyAskedEngines(handle, engines, askedNames))
        {
            release();
            return 1;
        }
    }
    else if(!options.alsoEngineNames.empty())
    {
        std::cerr << "--also-engine-name needs an engine to ask: it cannot be combined with "
                     "--without-engine\n";
        release();
        return 1;
    }

    // Made after the reload above, so each loads only the asked engines; past the first, a
    // handle costs microseconds, the plugins being loaded already. A probe searches nothing.
    if(handle != nullptr && options.probe.empty()
       && !createSearchHandles(options.threads, searchHandles))
    {
        release();
        return 1;
    }

    // Recorded engine coverage from `engines.json`; absent means search every engine.
    hipdnn_corpus_gen::EngineCoverageEntry coverage;
    std::string coverageEngine = resolvedEngine;
    {
        const auto tablePath = std::filesystem::path(options.operationsDir) / "engines.json";
        if(std::filesystem::exists(tablePath))
        {
            hipdnn_corpus_gen::EngineCoverageTable table;
            std::string tableError;
            std::ifstream tableFile(tablePath);
            nlohmann::json tableDocument;
            try
            {
                tableFile >> tableDocument;
            }
            catch(const std::exception& error)
            {
                tableError = error.what();
            }
            if(!tableError.empty()
               || !hipdnn_corpus_gen::parseEngineCoverage(tableDocument, table, tableError))
            {
                std::cerr << tablePath.string() << ": " << tableError << "\n";
                release();
                return 1;
            }
            // The corpus must be served by every named engine, so the narrowest coverage wins.
            std::vector<std::string> named{resolvedEngine};
            named.insert(
                named.end(), options.alsoEngineNames.begin(), options.alsoEngineNames.end());
            for(const auto& name : named)
            {
                const auto known = table.find(name);
                if(known != table.end()
                   && (coverage.coverage != hipdnn_corpus_gen::EngineCoverage::PACK))
                {
                    coverage = known->second;
                    coverageEngine = name;
                }
            }
        }
    }
    const bool coverageIsPack = coverage.coverage == hipdnn_corpus_gen::EngineCoverage::PACK;
    if(coverageIsPack)
    {
        if(options.packRoots.empty())
        {
            std::cerr << coverageEngine
                      << " serves exactly its pack's shapes (engines.json: " << coverage.reason
                      << ")\n"
                      << "so its corpus comes from the pack: pass --kdp-root.\n";
            release();
            return 1;
        }
        std::cerr << coverageEngine << ": coverage is its pack (engines.json); no search is run.\n";
    }

    if(!options.probe.empty())
    {
        // Explain what happens to one point at each stage. Probe fields name no operation, so
        // exactly one must be selected.
        if(selected.operations.size() != 1)
        {
            std::cerr << "--probe needs --operation: " << selected.operations.size()
                      << " declarations are loaded and a probe names no operation\n";
            release();
            return 1;
        }

        ProblemPoint point;
        std::stringstream fields(options.probe);
        std::string field;
        while(std::getline(fields, field, ','))
        {
            const auto split = field.find('=');
            const auto name = field.substr(0, split);
            const auto text = field.substr(split + 1);
            const auto* parameter = selected.operations.front().second.find(name);
            if(parameter != nullptr && parameter->type == hipdnn_corpus_gen::ParameterType::ENUM)
            {
                point[name] = text;
            }
            else if(parameter != nullptr
                    && parameter->type == hipdnn_corpus_gen::ParameterType::BOOL)
            {
                // Parse bools as bools; an integer `1` would build a graph with the flag unset.
                point[name] = text == "true" || text == "1";
            }
            else
            {
                const auto value = hipdnn_tools::parseInteger(text);
                if(!value)
                {
                    std::cerr << "--probe " << name << " needs a number, not '" << text << "'\n";
                    return 1;
                }
                point[name] = *value;
            }
        }

        const auto& metadata = selected.operations.front().second;
        std::cout << "constraints: "
                  << (hipdnn_corpus_gen::detail::satisfiesConstraints(metadata, point) ? "satisfied"
                                                                                       : "REFUSED")
                  << "\n";

        const auto built = hipdnn_corpus_gen::buildGraphFor(metadata, point);
        std::cout << "build: " << (built.ok() ? "ok" : built.error) << "\n";
        if(built.ok())
        {
            hipdnn_frontend::graph::Graph graph;
            const auto restored = graph.deserialize(handle, built.bytes);
            std::cout << "deserialize: " << (restored.is_good() ? "ok" : restored.get_message())
                      << "\n";
            if(restored.is_good())
            {
                const auto finalized = graph.build_operation_graph(handle);
                std::cout << "finalize: " << (finalized.is_good() ? "ok" : finalized.get_message())
                          << "\n";
                if(finalized.is_good())
                {
                    std::string asJson;
                    if(graph.serialize(asJson).is_good())
                    {
                        std::cout << "graph: " << asJson << "\n";
                    }
                    std::vector<int64_t> engines;
                    const auto ranked = graph.get_ranked_engine_ids(engines);
                    std::cout << "engines: "
                              << (ranked.is_good() ? std::to_string(engines.size())
                                                   : ranked.get_message())
                              << "\n";
                    for(const auto id : engines)
                    {
                        std::printf("  0x%016llX%s\n",
                                    static_cast<unsigned long long>(id),
                                    id == options.engineId ? "  <- requested" : "");
                    }
                }
            }
        }
        release();
        return 0;
    }

    // `--keep` runs inside the search, ahead of the engine, so the search's target is spent on
    // points the corpus may contain.
    const hipdnn_corpus_gen::CorpusFilter searchFilter
        = [&](const std::string&, const ProblemPoint& point) {
              return hipdnn_corpus_gen::keeps(keep, point);
          };

    ExcludedGraphs excludedGraphs(std::move(excluded), selected.operations);

    const auto start = std::chrono::steady_clock::now();

    // Every pack is offered to every operation; a declaration accepts a pack by being able to
    // read its fields.
    const auto packPaths = hipdnn_corpus_gen::discoverPacks(options.packRoots);

    // A mistyped path is a request the run would silently ignore: refuse it before generating.
    for(const auto& root : options.packRoots)
    {
        if(!std::filesystem::exists(root))
        {
            std::cerr << "--kdp-root " << root << " does not exist\n";
            release();
            return 1;
        }
    }
    if(!options.packRoots.empty() && packPaths.empty())
    {
        std::cerr << "No *.kdp.json found under the --kdp-root paths given\n";
        release();
        return 1;
    }
    for(const auto& path : options.modelShapes)
    {
        if(!std::ifstream(path))
        {
            std::cerr << "--model-shapes " << path << " cannot be read\n";
            release();
            return 1;
        }
    }

    int64_t total = 0;
    int64_t requested = 0;
    std::vector<hipdnn_corpus_gen::ManifestEntry> manifestRows;
    /// Keyed `<operation>|<point>`: two operations may describe a point identically.
    std::map<std::string, hipdnn_corpus_gen::IdentifiedGraph> stamped;
    std::map<std::string, int64_t> allocationTotals;
    std::map<std::string, int64_t> droppedTotals;
    nlohmann::json sourceReports = nlohmann::json::object();
    std::vector<std::string> shortfall;
    bool searchCapped = false;
    /// A shortfall not shown to be saturation; only saturation may return fewer than `--count`.
    bool shortfallUnproven = false;
    /// Per operation and regime: what a quota asked, what the pools held before a focused
    /// search, what the search added, and what the cut took.
    nlohmann::json quotaReports = nlohmann::json::object();
    /// A quota left short without its focused search being shown saturated.
    std::vector<std::string> quotaShort;
    /// Per operation: each numeric parameter's served extent, and the extremes taken.
    nlohmann::json servedExtent = nlohmann::json::object();
    nlohmann::json anchoredShare = nlohmann::json::object();
    /// Per operation, the categorical combinations --keep leaves and how many the search's bound
    /// left unexplored.
    nlohmann::json categoricalCombinations = nlohmann::json::object();
    /// Per operation, where the sweep's oracle queries went (ProblemCorpus::search).
    nlohmann::json searchAccount = nlohmann::json::object();
    /// Per operation, the declared value weights of each weighted categorical parameter.
    nlohmann::json categoricalWeights = nlohmann::json::object();
    bool searchFoundMore = false;
    std::ofstream commands;
    std::filesystem::path root;
    if(!options.outputDir.empty())
    {
        root = options.outputDir;
        std::filesystem::create_directories(root / "graphs");
        // commands.txt writes one CSV per graph here.
        std::filesystem::create_directories(root / "results");
        commands.open(root / "commands.txt");
        if(!commands)
        {
            std::cerr << "Cannot write " << (root / "commands.txt") << "\n";
            release();
            return 1;
        }
        commands << "# hipdnn_bench invocations, one per problem, for "
                 << (resolvedEngine.empty() ? "NO ENGINE -- applicability is declared, "
                                              "not tested (--without-engine)"
                                            : resolvedEngine)
                 << "\n"
                 << "# Generated from declarations in " << options.operationsDir << "\n"
                 << "# Train on the times, not the rank column: configurations are often\n"
                 << "# separated by less than run-to-run variation.\n";
    }

    for(const auto& operationEntry : selected.operations)
    {
        const auto& metadata = operationEntry.second;
        hipdnn_corpus_gen::OracleTiming timing;
        const auto searchStart = std::chrono::steady_clock::now();
        hipdnn_corpus_gen::MetadataOperationCorpus result;
        result.metadataPath = operationEntry.first;
        result.operation = metadata.operation;
        addDeclaredWeights(categoricalWeights, metadata);

        // The operation's progress line, once it has run a minute: its searches report through
        // it, and so does each loop past them that admits or writes one problem at a time, so
        // no stage of the run is silent for long.
        const auto progress = progressLine(result.operation, searchStart);
        const auto reportStep = [&](const char* stage, size_t done, size_t total) {
            hipdnn_corpus_gen::SearchProgress step;
            step.stage = stage;
            step.done = static_cast<int64_t>(done);
            step.total = static_cast<int64_t>(total);
            step.unit = "problems";
            step.queries = handle != nullptr ? timing.queries : result.corpus.constraintAdmissions;
            progress(step);
        };

        // Every source passes the same engine test; a problem is served only if every named
        // engine serves it. The byte ceiling applies only to the search: pack and model shapes
        // are real workloads.
        std::vector<int64_t> askedEngines{options.engineId};
        askedEngines.insert(
            askedEngines.end(), options.alsoEngineIds.begin(), options.alsoEngineIds.end());
        std::vector<SearchTally> searchTallies(options.threads);
        const auto everyEngine = [&](int64_t maxBytes, size_t thread) {
            const bool first = thread == 0;
            auto& apart = searchTallies[thread];
            return hipdnn_corpus_gen::makeCorpusOracle(
                first || handle == nullptr ? handle : searchHandles[thread - 1],
                askedEngines,
                metadata,
                first ? &result.buildFailures : &apart.buildFailures,
                first ? &result.firstBuildError : &apart.firstBuildError,
                maxBytes,
                first ? &timing : &apart.timing);
        };
        const auto oracle = everyEngine(/*maxBytes=*/0, 0);
        std::vector<hipdnn_corpus_gen::ProblemOracle> searchOracles;
        searchOracles.reserve(options.threads);
        for(size_t thread = 0; thread < options.threads; ++thread)
        {
            searchOracles.push_back(everyEngine(options.maxBytes, thread));
        }

        // Graphs are built and stamped at admission, before selection, so `--exclude-corpus`
        // filters by content key and `--count` is not left short afterwards.
        const auto admit = [&](hipdnn_corpus_gen::PoolEntry& entry, bool alreadyAdmitted) {
            if(!hipdnn_corpus_gen::keeps(keep, entry.point))
            {
                return false;
            }
            const auto key
                = result.operation + "|" + hipdnn_corpus_gen::detail::describe(entry.point);
            auto known = stamped.find(key);
            if(known == stamped.end())
            {
                if(!alreadyAdmitted && !oracle(entry.point))
                {
                    return false;
                }
                const auto graph = hipdnn_corpus_gen::buildGraphFor(metadata, entry.point);
                if(!graph.ok())
                {
                    return false;
                }
                // Stamp the identity before writing: an id-less graph gets a random id from
                // `GraphDescriptor::finalize`, changing every run. See GraphIdentity.hpp.
                known = stamped
                            .emplace(key,
                                     hipdnn_corpus_gen::stampGraphIdentity(
                                         graph.bytes,
                                         hipdnn_corpus_gen::graphNameFor(
                                             result.operation, entry.regime, entry.point)))
                            .first;
            }
            return !excludedGraphs.holdOut(known->second.key);
        };

        // Pack and model shapes are admitted first (finite and cheap); the search then fills
        // only the remainder, starting its walks from the pooled points and walking through
        // them, but excluding them. A source with share 0 is not collected at all, or it would
        // displace enabled sources.
        const auto enabled = [&](const char* source) {
            return hipdnn_corpus_gen::sourceEnabled(options.shares, source);
        };
        hipdnn_corpus_gen::SourcePools pools;
        std::set<std::string> pooled;
        if(enabled("kernel"))
        {
            auto harvested = hipdnn_corpus_gen::collectPacks(metadata, packPaths, /*maxBytes=*/0);
            size_t done = 0;
            for(auto& entry : harvested.first)
            {
                if(admit(entry, false))
                {
                    pooled.insert(hipdnn_corpus_gen::detail::describe(entry.point));
                    pools["kernel"].push_back(std::move(entry));
                }
                reportStep("pack shapes", ++done, harvested.first.size());
            }
            for(const auto& report : harvested.second)
            {
                sourceReports["packs"].push_back(report.asJson());
                if(!report.shutOut.empty())
                {
                    std::cerr << "  " << report.shutOut << "\n";
                }
            }
        }

        for(const auto& path : options.modelShapes)
        {
            if(!enabled("model"))
            {
                continue;
            }
            hipdnn_corpus_gen::ModelShapeReport report;
            auto shapes = hipdnn_corpus_gen::readModelShapes(metadata, path, report);
            size_t done = 0;
            for(auto& entry : shapes)
            {
                if(admit(entry, false))
                {
                    pooled.insert(hipdnn_corpus_gen::detail::describe(entry.point));
                    pools["model"].push_back(std::move(entry));
                }
                reportStep("model shapes", ++done, shapes.size());
            }
            sourceReports["model_shapes"].push_back(
                nlohmann::json{{"path", report.path.string()},
                               {"op", result.operation},
                               {"rows", report.rows},
                               {"other_operation", report.otherOperation},
                               {"unusable", report.unusable},
                               {"first_problem", report.firstProblem},
                               {"defaulted", report.defaulted}});
        }

        auto request = options.exploration;
        request.progress = progress;
        request.corpusTarget
            = options.count > 0
                  ? std::max<int64_t>(0, options.count - static_cast<int64_t>(pooled.size()))
                  : 0;
        // The pack's geometries and the recorded shapes are where the engine's kernels and real
        // workloads are known to sit: the search starts from them.
        for(const auto& pool : pools)
        {
            for(const auto& entry : pool.second)
            {
                request.seedPoints.push_back(entry.point);
            }
        }
        // One per search thread, each asking through its own oracle.
        std::vector<hipdnn_corpus_gen::ProblemOracle> searchAdmits;
        searchAdmits.reserve(searchOracles.size());
        for(const auto& searchOracle : searchOracles)
        {
            searchAdmits.emplace_back([&, asks = &searchOracle](const ProblemPoint& point) {
                return searchFilter(result.operation, point) && (*asks)(point);
            });
        }
        const auto& admits = searchAdmits.front();
        const hipdnn_corpus_gen::ProblemOracle alreadyPooled = [&](const ProblemPoint& point) {
            return pooled.count(hipdnn_corpus_gen::detail::describe(point)) > 0
                   || excludedGraphs.holds(result.operation, point);
        };
        // A pack-coverage engine serves exactly its pack, so it is not searched; neither is a
        // sweep with no share.
        const bool searched = !coverageIsPack && enabled("sweep");
        if(searched)
        {
            result.corpus = hipdnn_corpus_gen::exploreProblemSpace(
                metadata, request, searchAdmits, alreadyPooled);
            addSearchTallies(searchTallies, result, timing);
            excludedGraphs.holdOutReached(result.operation, result.corpus.heldReached, pooled);
            categoricalCombinations[result.operation] = nlohmann::json{
                {"total", static_cast<int64_t>(result.corpus.categoricalTotal)},
                {"constraint_empty",
                 static_cast<int64_t>(result.corpus.categoricalConstraintEmpty)},
                {"not_explored", static_cast<int64_t>(result.corpus.categoricalNotExplored)}};
            searchAccount[result.operation] = reportSearchAccount(result.corpus);
        }
        else
        {
            result.corpus.operation = metadata.operation;
        }

        const auto problems = result.corpus.problems();
        printQueryTiming(result.operation, timing, searchStart, searched ? options.threads : 1);
        std::cerr << result.operation << ": " << problems.size() << " problems";
        if(result.buildFailures > 0)
        {
            // A metadata bug, not an engine refusal.
            std::cerr << " (" << result.buildFailures
                      << " failed to build: " << result.firstBuildError << ")";
        }
        reportExploration(
            result.corpus, metadata, searched, options.maxBytes, !options.keep.empty());
        // Sweep shortfalls are reported only if the corpus ends up short after selection.
        for(const auto& reason : result.corpus.shortfall)
        {
            shortfall.push_back(result.operation + ": " + reason);
        }
        for(const auto& combination : result.corpus.combinations)
        {
            searchCapped = searchCapped || combination.searchCapped;
            searchFoundMore = searchFoundMore || !combination.problems.empty();
            if(!result.corpus.shortfall.empty() && !combination.problems.empty()
               && !combination.saturated)
            {
                shortfallUnproven = true;
            }
        }
        std::cerr << "\n";

        for(size_t i = 0; i < problems.size(); ++i)
        {
            hipdnn_corpus_gen::PoolEntry entry;
            entry.point = problems[i];
            entry.source = "sweep";
            entry.origin = result.operation + " draw " + std::to_string(i);
            entry.regime = hipdnn_corpus_gen::regimeLabel(metadata, entry.point);
            if(admit(entry, true))
            {
                pools["sweep"].push_back(std::move(entry));
            }
            reportStep("admission", i + 1, problems.size());
        }

        // Under-filled regimes are searched again with their declared equalities pinned, for
        // the shortfall only, through the same engine and filters.
        // One graph, one key: two points a builder renders identically (one differing only in
        // a parameter the graph does not carry) share the content key stamped at admission.
        const auto contentKey = [&](const ProblemPoint& point) {
            const auto described
                = result.operation + "|" + hipdnn_corpus_gen::detail::describe(point);
            const auto found = stamped.find(described);
            return found != stamped.end() ? found->second.key : described;
        };

        const auto quotas = quotasFor.find(result.operation);
        std::map<std::string, hipdnn_corpus_gen::RegimeSearchResult> focused;
        std::map<std::string, int64_t> pooledBefore;
        // A --regime-floor creates an empty quota map for an operation whose declaration spells
        // no regime, and such an operation has no focus to search with.
        if(quotas != quotasFor.end() && !quotas->second.empty())
        {
            std::vector<ProblemPoint> anchors;
            std::map<std::string, std::set<std::string>> byRegime;
            std::set<std::string> everything;
            for(const auto& pool : pools)
            {
                for(const auto& entry : pool.second)
                {
                    // Counted as the deduplication below counts them, by graph. A form key
                    // counts beside the regime: one graph serves both quotas.
                    const auto key = contentKey(entry.point);
                    byRegime[entry.regime].insert(key);
                    for(const auto& form : hipdnn_corpus_gen::formQuotaKeys(metadata, entry.point))
                    {
                        byRegime[form].insert(key);
                    }
                    everything.insert(hipdnn_corpus_gen::detail::describe(entry.point));
                    anchors.push_back(entry.point);
                }
            }
            // The focused searches run on this thread alone, so their `held` counts directly.
            const hipdnn_corpus_gen::ProblemOracle alreadyHave = [&](const ProblemPoint& point) {
                return everything.count(hipdnn_corpus_gen::detail::describe(point)) > 0
                       || excludedGraphs.holdOut(result.operation, point);
            };
            auto focusRequest = options.exploration;
            focusRequest.progress = request.progress;
            focused = searchShortRegimes(
                metadata,
                result.operation,
                quotas->second,
                byRegime,
                coverageIsPack,
                focusRequest,
                focusFor.at(result.operation),
                admits,
                alreadyHave,
                anchors,
                pooledBefore,
                [&](hipdnn_corpus_gen::PoolEntry entry) {
                    if(admit(entry, true))
                    {
                        everything.insert(hipdnn_corpus_gen::detail::describe(entry.point));
                        pools["sweep"].push_back(std::move(entry));
                    }
                });
        }

        // The served edges, reported always and taken first with --include-extremes.
        std::set<std::string> reserved;
        servedExtent[result.operation] = reportServedExtent(
            metadata,
            result.corpus,
            pools,
            options.includeExtremes,
            searched,
            options.exploration.numericCeiling,
            reserved,
            [&](hipdnn_corpus_gen::PoolEntry& entry) {
                if(!admit(entry, true))
                {
                    return std::string(); // held out
                }
                return stamped
                    .at(result.operation + "|" + hipdnn_corpus_gen::detail::describe(entry.point))
                    .key;
            });
        reserveArchetypes(result.corpus,
                          options.count,
                          quotas != quotasFor.end() ? quotas->second
                                                    : std::map<std::string, int64_t>{},
                          request.seed,
                          reserved);

        // Spread a cut over categorical combinations as well as regimes.
        for(auto& pool : pools)
        {
            for(auto& entry : pool.second)
            {
                std::string stratum;
                for(const auto& parameter : metadata.parameters)
                {
                    if(parameter.type != hipdnn_corpus_gen::ParameterType::ENUM
                       && parameter.type != hipdnn_corpus_gen::ParameterType::BOOL)
                    {
                        continue;
                    }
                    const auto held = entry.point.find(parameter.name);
                    if(held != entry.point.end())
                    {
                        stratum
                            += parameter.name + "=" + hipdnn_corpus_gen::asText(held->second) + ",";
                    }
                }
                entry.stratum = stratum + "|" + entry.regime;
                entry.forms = hipdnn_corpus_gen::formQuotaKeys(metadata, entry.point);
            }
        }

        // A cut keeps the declared weights: the sweep's pool is cut by each categorical
        // combination's weight, not by what the first pass and the growth happened to leave.
        // A declaration with no weights, and recorded shapes (the model and kernel pools), are
        // cut in proportion to what they hold.
        weighSweep(pools, metadata, result.operation);

        std::map<std::string, int64_t> dropped;
        // One entry per graph: two points a builder renders identically (one differing only in
        // a parameter the graph does not carry) are one problem, whatever their names.
        const auto deduplicated = hipdnn_corpus_gen::deduplicate(
            pools, options.shares, dropped, [&](const hipdnn_corpus_gen::PoolEntry& entry) {
                return contentKey(entry.point);
            });

        // 0 means everything the pools hold. Larger requests are never filled: `allocate` is
        // capped by pool capacity and the shortfall is recorded against `requested`.
        int64_t count = options.count;
        if(count == 0)
        {
            for(const auto& pool : deduplicated)
            {
                count += static_cast<int64_t>(pool.second.size());
            }
        }

        std::map<std::string, int64_t> allocation;
        std::map<std::string, hipdnn_corpus_gen::RegimeQuotaOutcome> quotaOutcome;
        const auto& owed
            = quotas != quotasFor.end() ? quotas->second : std::map<std::string, int64_t>{};
        // With quotas and count 0, the corpus is the quotas alone; a short quota stays short
        // rather than being padded from another regime.
        const bool quotasAlone = !owed.empty() && options.count == 0;
        const auto chosen = hipdnn_corpus_gen::select(deduplicated,
                                                      quotasAlone ? 0 : count,
                                                      options.shares,
                                                      allocation,
                                                      owed,
                                                      quotaOutcome,
                                                      reserved);
        if(searched)
        {
            anchoredShare[result.operation]
                = deliveredAnchoredShare(chosen, result.corpus, request.anchorScaling);
        }
        if(quotasAlone)
        {
            // One graph can fill a regime's quota and a form's, so the quotas' sum overstates
            // what was asked. Ask for the graphs the quotas took plus the fewest more that
            // could fill what is still short, which keeps the gap to the row count the
            // shortfall. A graph has one regime and one label per form axis, so the regimes'
            // shortfalls (and the forms') need graphs of their own; a form key has a ':'.
            int64_t regimesShort = 0;
            int64_t formsShort = 0;
            for(const auto& [key, outcome] : quotaOutcome)
            {
                (key.find(':') == std::string::npos ? regimesShort : formsShort)
                    += outcome.asked - outcome.taken;
            }
            count = static_cast<int64_t>(chosen.size()) + std::max(regimesShort, formsShort);
        }
        for(const auto& [regime, outcome] : quotaOutcome)
        {
            const auto search = focused.find(regime);
            const bool focusSearched = search != focused.end();
            const bool saturated = coverageIsPack || (focusSearched && search->second.saturated);
            const bool floor = floorsFor[result.operation].count(regime) > 0;
            quotaReports[result.operation][regime] = nlohmann::json{
                {"floor", floor},
                {"asked", outcome.asked},
                {"delivered", outcome.taken},
                {"pooled_before_focus", pooledBefore[regime]},
                {"found_by_focus", focusSearched ? search->second.problems.size() : 0},
                {"focus_proposals", focusSearched ? search->second.proposed : 0},
                {"focus_proposals_in_regime", focusSearched ? search->second.inRegime : 0},
                // The declaration's own constraints exclude every point of this regime.
                {"excluded_by_constraints",
                 focusSearched && search->second.inRegime > 0 && search->second.admissible == 0},
                {"saturated", saturated},
                {"search_capped", focusSearched && search->second.searchCapped},
                {"focus_queries", focusSearched ? search->second.queries : 0},
                {"focus_query_limit_reached", focusSearched && search->second.queryLimitReached}};
            if(outcome.taken < outcome.asked && !saturated && !floor)
            {
                quotaShort.push_back(shortQuotaLine(result.operation,
                                                    regime,
                                                    outcome.taken,
                                                    outcome.asked,
                                                    focusSearched ? &search->second : nullptr));
            }
        }

        requested += count;
        for(const auto& share : allocation)
        {
            allocationTotals[share.first] += share.second;
        }
        for(const auto& loss : dropped)
        {
            droppedTotals[loss.first] += loss.second;
        }

        if(root.empty())
        {
            for(const auto& entry : chosen)
            {
                std::cout << asQueryColumns(entry.point, false) << "\n";
            }
            total += static_cast<int64_t>(chosen.size());
            continue;
        }

        // Maps problem id to q.* values without re-running the generator.
        std::ofstream index(root / (result.operation + ".problems.csv"));
        bool wroteHeader = false;
        size_t written = 0;
        for(const auto& entry : chosen)
        {
            const auto& graph = stamped.at(result.operation + "|"
                                           + hipdnn_corpus_gen::detail::describe(entry.point));

            // Stem must equal manifest `name`: scoring joins bench output by stem.
            const auto name = graph.name + ".fb";
            const auto graphPath = root / "graphs" / name;
            std::ofstream problem(hipdnn_corpus_gen::openablePath(graphPath), std::ios::binary);
            problem.write(reinterpret_cast<const char*>(graph.bytes.data()),
                          static_cast<std::streamsize>(graph.bytes.size()));
            problem.close();
            // The manifest lists this file, so a corpus missing its bytes must not be written.
            if(!problem)
            {
                throw std::runtime_error("Failed to write graph file: " + graphPath.string());
            }

            hipdnn_corpus_gen::ManifestEntry row;
            row.entry = entry;
            row.benchmark = graph.key;
            row.name = graph.name;
            row.file = "graphs/" + name;
            row.operation = result.operation;
            row.regimeAxes = metadata.regimeLabel;
            row.formAxes = metadata.formLabel;
            // Tensor footprint, not file size.
            row.bytes = hipdnn_corpus_gen::graphBytes(graph.bytes);
            manifestRows.push_back(std::move(row));

            if(!wroteHeader)
            {
                index << "problem," << asQueryColumns(entry.point, true) << "\n";
                wroteHeader = true;
            }
            index << graph.name << "," << asQueryColumns(entry.point, false) << "\n";

            commands << hipdnn_corpus_gen::benchCommandLine(
                options.benchPath,
                options.pluginDirs,
                graphPath.string(),
                // The registered name, also when the engine was named by --engine-id.
                resolvedEngine,
                graph.name,
                entry.point,
                (root / "results" / (graph.name + ".csv")).string())
                     << "\n";
            ++total;
            reportStep("writing graphs", ++written, chosen.size());
        }
        index.close();
        if(!index)
        {
            throw std::runtime_error("Failed to write "
                                     + (root / (result.operation + ".problems.csv")).string());
        }
    }
    if(commands.is_open())
    {
        commands.close();
    }
    if(!options.outputDir.empty() && !commands)
    {
        throw std::runtime_error("Failed to write " + (root / "commands.txt").string());
    }

    if(!excludedGraphs.heldOut().empty())
    {
        std::cerr << "Held out " << excludedGraphs.heldOut().size()
                  << " problem(s) already in the excluded corpora" << "\n";
    }

    if(!root.empty())
    {
        // Written even when empty, so the run's inputs are still recorded.
        hipdnn_corpus_gen::ManifestContext manifest;
        manifest.seed = options.exploration.seed;
        manifest.toolVersion = HIPDNN_FRONTEND_VERSION_STRING;
        // What was asked for; never filled, so the gap to the row count is the shortfall.
        manifest.requested = requested;
        manifest.allocation = allocationTotals;
        manifest.duplicatesDropped = droppedTotals;
        for(const auto& entry : selected.operations)
        {
            manifest.operations.push_back(entry.second.operation);
            manifest.inputs.emplace_back(entry.first);
        }
        for(const auto& path : packPaths)
        {
            manifest.inputs.push_back(path);
        }
        for(const auto& path : options.modelShapes)
        {
            manifest.inputs.push_back(path);
        }
        manifest.reports = sourceReports;
        manifest.reports["engine"]
            = options.engineName.empty() ? nlohmann::json() : nlohmann::json(options.engineName);
        if(!options.alsoEngineNames.empty())
        {
            manifest.reports["also_engines"] = options.alsoEngineNames;
        }
        manifest.reports["excluded"] = static_cast<int64_t>(excludedGraphs.heldOut().size());
        addReport(manifest.reports, "regime_quota", quotaReports);
        addReport(manifest.reports, "served_extent", servedExtent);
        addReport(manifest.reports, "anchored_share", anchoredShare);
        addReport(manifest.reports, "categorical_combinations", categoricalCombinations);
        addReport(manifest.reports, "search", searchAccount);
        addReport(manifest.reports, "categorical_weights", categoricalWeights);
        if(options.count > 0 && total < requested && !shortfall.empty())
        {
            manifest.reports["shortfall"] = shortfall;
        }

        // Rows alone cannot tell an engine-verified corpus from a declaration-wide one.
        manifest.reports["engine_verified"] = options.haveEngineId;
        if(coverageIsPack)
        {
            manifest.reports["coverage"]
                = nlohmann::json{{"kind", "pack"}, {"reason", coverage.reason}};
        }
        if(options.withoutEngine)
        {
            manifest.reports["warning"]
                = "Generated with --without-engine: no engine was asked whether it serves "
                  "these problems. Applicability here is declared, not tested, and any "
                  "--keep/--kdp-root narrowing is unverified.";
        }

        hipdnn_corpus_gen::writeCorpusManifest(root, manifestRows, manifest);
    }

    const auto elapsed
        = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    std::cerr << "Generated " << total << " problems in " << elapsed << " s\n";
    release();
    if(total == 0)
    {
        return 2;
    }
    if(!quotaShort.empty())
    {
        std::cerr << "SHORT of regime quotas:\n";
        for(const auto& line : quotaShort)
        {
            std::cerr << "  " << line << "\n";
        }
        return 3;
    }
    if(coverageIsPack)
    {
        if(options.count > 0 && total < requested)
        {
            std::cerr << "Corpus is the engine's whole coverage: " << total << " of " << requested
                      << " requested. " << coverageEngine
                      << " serves only its pack's shapes (engines.json).\n";
        }
        return 0;
    }
    if(options.count > 0 && total < requested)
    {
        std::cerr << "SHORT: " << total << " of " << requested << " requested problems.\n";
        for(const auto& reason : shortfall)
        {
            std::cerr << "  " << reason << "\n";
        }
        if(searchCapped || shortfallUnproven || shortfall.empty())
        {
            std::cerr << "  Not shown to be all the engine serves"
                      << (searchCapped ? ": a search reached its budget limit while still "
                                         "finding problems. Raise --budget."
                                       : "; see the SHORT lines above.")
                      << "\n";
            return 3;
        }
        if(!searchFoundMore)
        {
            std::cerr << "  The search found no served problem outside the pack and model shapes "
                         "already taken:\n"
                      << "  every problem this engine was found to serve is in the corpus.\n";
            return 0;
        }
        std::cerr << "  Every served combination saturated: doubling the search found no new "
                     "point.\n"
                  << "  That is the search's limit, not proof of the engine's: an engine whose "
                     "kernels are\n"
                  << "  compiled per exact shape serves isolated points a walk cannot step "
                     "between.\n"
                  << "  --kdp-root proposes those points directly.\n";
    }
    return 0;
}

} // namespace

int main(int argc, char* argv[])
{
    try
    {
        return runGenerator(std::vector<std::string>(argv, argv + argc));
    }
    catch(const std::exception& error)
    {
        std::cerr << "hipdnn_corpus_gen failed: " << error.what() << "\n";
        return 1;
    }
}
