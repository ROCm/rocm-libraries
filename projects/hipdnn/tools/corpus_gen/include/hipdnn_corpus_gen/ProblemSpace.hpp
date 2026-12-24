// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <hipdnn_corpus_gen/ArgumentResolver.hpp>
#include <hipdnn_corpus_gen/FeasibleShapeSet.hpp>
#include <hipdnn_corpus_gen/OperationMetadata.hpp>
#include <hipdnn_corpus_gen/PointFilter.hpp>
#include <hipdnn_corpus_gen/WorkloadSampling.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <exception>
#include <functional>
#include <iterator>
#include <limits>
#include <map>
#include <mutex>
#include <numeric>
#include <optional>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

/// @file ProblemSpace.hpp
/// @brief The single, engine-independent exploration of a problem space (RFC 0019.13 §4, §5).
///
/// Categorical axes (`enum`, `bool`) are enumerated from the declaration; numeric axes have no
/// declared bounds (§4.3.2) and are searched. Engines only filter the resulting points.
namespace hipdnn_corpus_gen
{

/// Whether a problem point is admissible; in production, whether the engine accepts it.
using ProblemOracle = std::function<bool(const ProblemPoint&)>;

/// Where a long search has got to, handed to ExplorationRequest::progress while it runs. Each
/// figure counts finished work only, so it is the same however many threads search.
struct SearchProgress
{
    /// What is running: "first pass", "growth round 2", "focus decode_short_mha".
    std::string stage;

    /// How far it is: @ref done of @ref total @ref unit ("combinations", "problems").
    int64_t done = 0;
    int64_t total = 0;
    std::string unit;

    /// Oracle queries the search has made so far.
    int64_t queries = 0;
};

/// Search limits, identical in meaning for every operation.
struct ExplorationRequest
{
    /// Problem points wanted per categorical combination, so one dtype cannot take the whole
    /// budget. When the declaration weights the values of a parameter (Parameter::weights) the
    /// weighted parameters split a budget rather than multiply it: the first pass is this many
    /// points for each distinct combination of the unweighted parameters, divided among the
    /// combinations by weight, so it is the mean per unweighted combination, not per combination.
    /// A combination may get none: the growth toward @ref corpusTarget, the regime floors and the
    /// quotas reach it. Every declared value that some combination can hold is drawn at least
    /// once, so the first pass is more than this budget only when there are more such values
    /// than points. See detail::firstPassTargets.
    int64_t pointsPerCombination = 50;

    /// Oracle calls per categorical combination.
    int64_t budgetPerCombination = 20000;

    /// Ceiling on every numeric parameter: the largest extent worth benchmarking (§4.3.2).
    int64_t numericCeiling = 4096;

    /// Independent footholds per combination (see FeasibleShapeSet).
    int64_t restarts = 8;

    /// Hit-and-run steps per walk. Together with @ref restarts this bounds how many distinct
    /// problems the search can produce.
    int64_t stepsPerStart = 400;

    /// Reproducibility seed (§5.8).
    uint64_t seed = 0;

    /// Largest number of categorical combinations to explore; reported when it binds.
    size_t maxCombinations = 1024;

    /// The caller's `--keep` clauses. Those on an enum or bool parameter narrow its axis before
    /// the combinations are counted and sampled, so @ref maxCombinations bounds the combinations
    /// a keep admits and not the full product; clauses on a numeric parameter do not apply here,
    /// since the caller's oracle filters them point by point.
    std::vector<KeepClause> keep;

    /// Oracle calls first spent probing a combination with no admitted archetype. If the probe
    /// finds nothing, the combination is declined without spending @ref budgetPerCombination.
    int64_t probeBudget = 2000;

    /// Largest enumerated regime skeleton to try before sampling; each point costs an oracle
    /// call.
    size_t maxSkeleton = 512;

    /// Problems other sources already hold: a pack's kernel geometries (`--kdp-root`) and
    /// recorded workload shapes (`--model-shapes`). Their numeric shapes go to the oracle in every
    /// combination ahead of the regime skeleton, those recorded under the combination's own
    /// categorical values first, so the walk starts from where the engine's kernels and real
    /// workloads are known to sit (RFC 0019.13 §5.3 step 3). At most @ref maxSkeleton per
    /// combination.
    std::vector<ProblemPoint> seedPoints;

    /// Problems wanted from the whole operation; 0 means just the per-combination pass. Short of
    /// it, combinations that found something are searched again with growing budgets;
    /// combinations that found nothing are not grown.
    int64_t corpusTarget = 0;

    /// Maximum oracle budget, as a multiple of @ref budgetPerCombination, a combination may grow
    /// to. Hitting it is a search limit, reported as such.
    int64_t budgetGrowthLimit = 64;

    /// Engine queries one focused regime search (exploreRegime) may make; 0 is unlimited. The
    /// generator hands each regime its share of `--focus-queries`. A search that spends it stops
    /// short and says so (RegimeSearchResult::queryLimitReached).
    int64_t focusQueryLimit = 0;

    /// Scales the archetype and neighbourhood quotas with @ref corpusTarget instead of fixing
    /// them at the mixture's share of the combination's first-pass count: each combination's
    /// anchored quota is the mixture share of max(its first-pass count, corpusTarget / the
    /// explored combinations that can hold a problem), times its relative size when values are
    /// weighted, so the quotas sum to the target and the declared mixture holds at a large
    /// --count rather than collapsing into the exploration share. Off by default (the fixed
    /// quotas); without a corpusTarget it changes nothing.
    bool anchorScaling = false;

    /// Told where the search has got to, on the thread that called it, never on a search
    /// thread: once every @ref progressTick while the first pass, a growth round or a lane
    /// search of a focused regime (exploreRegime) runs, and after each such lane search. When
    /// to say anything is the callee's choice; nothing it does changes the result. Empty: no
    /// reports. An exception it throws stops the search and is rethrown to the caller.
    std::function<void(const SearchProgress&)> progress;

    /// How often @ref progress is told.
    std::chrono::milliseconds progressTick{1000};
};

/// One categorical assignment and what the numeric search found under it.
struct CombinationResult
{
    /// How many of this combination's problems came from each source.
    int64_t fromArchetypes = 0;
    int64_t fromNeighbourhood = 0;
    int64_t fromExploration = 0;

    ProblemPoint categorical;
    std::vector<ProblemPoint> problems;
    FeasibleSetStats stats;

    /// The declared archetype (an index into OperationMetadata::archetypes) of each of the
    /// first @ref fromArchetypes problems.
    std::vector<size_t> archetypeOf;

    /// Growth toward @ref ExplorationRequest::corpusTarget stopped because doubling the search
    /// found no new point.
    bool saturated = false;

    /// Growth stopped at @ref ExplorationRequest::budgetGrowthLimit while still finding new
    /// points; more exist.
    bool searchCapped = false;

    /// Per numeric parameter (in @ref ProblemCorpus::numericParameters order), the served point
    /// with its smallest and largest value over every point the engine accepted here, selected
    /// or not. Empty when nothing was served. Ties go to the lexicographically first shape, so a
    /// seed reproduces them.
    std::vector<ProblemPoint> lowest;
    std::vector<ProblemPoint> highest;

    bool operator==(const CombinationResult& other) const
    {
        return fromArchetypes == other.fromArchetypes
               && fromNeighbourhood == other.fromNeighbourhood
               && fromExploration == other.fromExploration && categorical == other.categorical
               && problems == other.problems && stats == other.stats
               && archetypeOf == other.archetypeOf && saturated == other.saturated
               && searchCapped == other.searchCapped && lowest == other.lowest
               && highest == other.highest;
    }
    bool operator!=(const CombinationResult& other) const
    {
        return !(*this == other);
    }
};

/// What became of one declared archetype's draws over the whole exploration.
struct ArchetypeTally
{
    std::string name;

    /// Draws that fit a combination and were put to the checks, a repeat of a point already
    /// judged there aside. Each lands in exactly one of the outcomes below.
    int64_t drawn = 0;
    int64_t refusedByConstraints = 0;

    /// Refused by the oracle: the engine, the benchmarking size ceiling, or a graph that does
    /// not build.
    int64_t refusedByOracle = 0;
    int64_t admitted = 0;

    /// Admitted by the checks but already held by the caller (another source, such as a
    /// recorded workload or a kernel pack, supplies the point), so the point is in the corpus
    /// under that source rather than this archetype's.
    int64_t held = 0;

    /// Draws of a point already judged in their combination (by this archetype, another one or
    /// a neighbourhood draw), which are not put to the checks again and so not in @ref drawn.
    int64_t repeated = 0;

    /// The first points the oracle refused, at most @ref MAX_REFUSED_KEPT, so a caller can say
    /// why: one point does not tell a size ceiling from an engine declining the rest.
    static constexpr size_t MAX_REFUSED_KEPT = 16;
    std::vector<ProblemPoint> refused;

    /// Adds @p other's outcomes to these, keeping at most @ref MAX_REFUSED_KEPT refused points.
    /// Names every field, as operator== does, so a new one is summed and compared.
    void add(const ArchetypeTally& other)
    {
        drawn += other.drawn;
        refusedByConstraints += other.refusedByConstraints;
        refusedByOracle += other.refusedByOracle;
        admitted += other.admitted;
        held += other.held;
        repeated += other.repeated;
        for(const auto& point : other.refused)
        {
            if(refused.size() >= MAX_REFUSED_KEPT)
            {
                break;
            }
            refused.push_back(point);
        }
    }

    bool operator==(const ArchetypeTally& other) const
    {
        return name == other.name && drawn == other.drawn
               && refusedByConstraints == other.refusedByConstraints
               && refusedByOracle == other.refusedByOracle && admitted == other.admitted
               && held == other.held && repeated == other.repeated && refused == other.refused;
    }
    bool operator!=(const ArchetypeTally& other) const
    {
        return !(*this == other);
    }
};

/// What each combination's first search found from the seeds it was given, and where its
/// oracle queries went. Every oracle query over every pass is counted in
/// ProblemCorpus::constraintAdmissions (the declared constraints put each to the oracle);
/// memoized answers are not queries.
struct SearchAccount
{
    /// Combinations whose first pass ran a search.
    int64_t searched = 0;

    /// The distinct numeric shapes of the points other sources hold (ExplorationRequest's
    /// seedPoints), from which every walk starts besides the skeleton.
    int64_t pooledShapes = 0;

    /// Over those first searches: the given seeds checked and accepted, log-uniform draws for
    /// a foothold checked and accepted, and walk steps checked (memoized revisits included).
    int64_t seedChecks = 0;
    int64_t seedsAccepted = 0;
    int64_t drawChecks = 0;
    int64_t drawsAccepted = 0;
    int64_t walkChecks = 0;

    /// First searches in which no given seed was accepted; of those, how many a log-uniform
    /// draw found a foothold for, and how many found none at all.
    int64_t noSeedAccepted = 0;
    int64_t recoveredByDraws = 0;
    int64_t foundNothing = 0;

    /// Counts one first search, whose stats are @p stats. Names every per-search field, as
    /// operator== does; pooledShapes is set once for the whole exploration.
    void add(const FeasibleSetStats& stats)
    {
        ++searched;
        seedChecks += stats.callerSeedAttempts;
        seedsAccepted += stats.callerSeedsFound;
        drawChecks += stats.seedAttempts - stats.callerSeedAttempts;
        drawsAccepted += stats.seedsFound - stats.callerSeedsFound;
        walkChecks += stats.oracleCalls - stats.seedAttempts;
        if(stats.callerSeedsFound == 0)
        {
            ++noSeedAccepted;
            if(stats.seedsFound > 0)
            {
                ++recoveredByDraws;
            }
            else
            {
                ++foundNothing;
            }
        }
    }

    bool operator==(const SearchAccount& other) const
    {
        return searched == other.searched && pooledShapes == other.pooledShapes
               && seedChecks == other.seedChecks && seedsAccepted == other.seedsAccepted
               && drawChecks == other.drawChecks && drawsAccepted == other.drawsAccepted
               && walkChecks == other.walkChecks && noSeedAccepted == other.noSeedAccepted
               && recoveredByDraws == other.recoveredByDraws && foundNothing == other.foundNothing;
    }
    bool operator!=(const SearchAccount& other) const
    {
        return !(*this == other);
    }
};

/// The problem corpus and an account of how it was produced.
struct ProblemCorpus
{
    std::string operation;

    /// Parameter names in the numeric search's index order, mapping a shape to a point.
    std::vector<std::string> numericParameters;

    std::vector<CombinationResult> combinations;

    /// Combinations and skeleton points not explored because a cap bound, with explanations.
    std::vector<std::string> skippedCombinations;

    /// The categorical combinations the declaration holds (the product of each enum's and bool's
    /// values the request's `keep` clauses admit), how many of them the declared constraints
    /// leave unable to hold a problem (see detail::excludedByCategoricals), and how many of
    /// the rest ExplorationRequest::maxCombinations left unexplored: the combinations that
    /// could hold a problem and were not sampled. Without a bound that binds, none is left
    /// unexplored; constraint-empty ones are counted either way.
    size_t categoricalTotal = 0;
    size_t categoricalConstraintEmpty = 0;
    size_t categoricalNotExplored = 0;

    /// Candidates a declared constraint refused and admitted. An over-strong constraint empties
    /// the corpus, which would otherwise look like an engine that serves nothing.
    int64_t constraintRejections = 0;
    int64_t constraintAdmissions = 0;

    /// Why the corpus holds fewer than @ref ExplorationRequest::corpusTarget problems, one line
    /// per combination. Empty when the target was met or not set.
    std::vector<std::string> shortfall;

    /// Per declared archetype, in declaration order.
    std::vector<ArchetypeTally> archetypes;

    /// Every point the caller's `held` oracle marked that the search reached, once each, in
    /// combination order. A caller tallying what it held counts these, not `held`'s calls:
    /// with several search threads `held` is also asked about runs that are discarded.
    std::vector<ProblemPoint> heldReached;

    SearchAccount search;

    /// Every field equal: what a search reports, so the same search on any number of threads
    /// compares equal.
    bool operator==(const ProblemCorpus& other) const
    {
        return operation == other.operation && numericParameters == other.numericParameters
               && combinations == other.combinations
               && skippedCombinations == other.skippedCombinations
               && categoricalTotal == other.categoricalTotal
               && categoricalConstraintEmpty == other.categoricalConstraintEmpty
               && categoricalNotExplored == other.categoricalNotExplored
               && constraintRejections == other.constraintRejections
               && constraintAdmissions == other.constraintAdmissions && shortfall == other.shortfall
               && archetypes == other.archetypes && heldReached == other.heldReached
               && search == other.search;
    }
    bool operator!=(const ProblemCorpus& other) const
    {
        return !(*this == other);
    }

    /// Every problem point found, flattened.
    std::vector<ProblemPoint> problems() const
    {
        std::vector<ProblemPoint> all;
        for(const auto& combination : combinations)
        {
            all.insert(all.end(), combination.problems.begin(), combination.problems.end());
        }
        return all;
    }

    /// Problems drawn from archetypes or their neighbourhood, over every combination.
    int64_t anchoredProblems() const
    {
        int64_t anchored = 0;
        for(const auto& combination : combinations)
        {
            anchored += combination.fromArchetypes + combination.fromNeighbourhood;
        }
        return anchored;
    }

    /// Every problem drawn from archetypes or their neighbourhood, over every combination.
    std::vector<ProblemPoint> anchoredPoints() const
    {
        std::vector<ProblemPoint> anchored;
        for(const auto& combination : combinations)
        {
            const auto count
                = static_cast<size_t>(combination.fromArchetypes + combination.fromNeighbourhood);
            anchored.insert(
                anchored.end(),
                combination.problems.begin(),
                combination.problems.begin()
                    + static_cast<std::ptrdiff_t>(std::min(count, combination.problems.size())));
        }
        return anchored;
    }

    /// Anchored problems over every problem found, 0 for an empty corpus: the mixture the
    /// corpus actually realised, as against the one the declaration asks for.
    double anchoredShare() const
    {
        const auto all = problems().size();
        return all == 0 ? 0.0 : static_cast<double>(anchoredProblems()) / static_cast<double>(all);
    }
};

namespace detail
{

/// A reproducible pseudo-random key for part @p index under @p seed (splitmix64): the tie-break
/// of apportion, so equal remainders are not always settled in favour of the earliest parts,
/// which the enumeration order would turn into a bias toward the first value of the leading
/// parameters; also the round function of ScatteredOrder.
inline uint64_t tieKey(uint64_t seed, size_t index)
{
    uint64_t z = seed + 0x9e3779b97f4a7c15ULL * (static_cast<uint64_t>(index) + 1);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

/// A bijection of [0, @p total) chosen by @p seed, the order a product too large to take whole
/// is walked in: a balanced Feistel network over the bits of the smallest even power of two at
/// least @p total, each round keyed by tieKey of the seed and the round number, cycle-walked
/// (applied again until the value is in range), which keeps it a bijection of [0, total).
/// Unlike a stride through the product, it ties no digit of the mixed-radix index to another:
/// even a stride coprime to the product moves some digits together, and sdpa_fwd's 23040
/// combinations, before the fp8 dtypes,
/// walked at a stride of 14239 held 1 scale_unset combination where 56 were due,
/// because the one scale that form admits was a value of the digit the stride had tied to it.
/// Keyed by the seed, a given seed revisits the same combinations and another seed reaches
/// others, so regenerating a corpus under a new seed widens what the sample has covered.
class ScatteredOrder
{
public:
    ScatteredOrder(size_t total, uint64_t seed)
        : _total(total)
    {
        while(_halfBits < 32 && (uint64_t{1} << (2 * _halfBits)) < total)
        {
            ++_halfBits;
        }
        _halfMask = (uint64_t{1} << _halfBits) - 1;
        for(size_t round = 0; round < ROUNDS; ++round)
        {
            _roundKeys[round] = tieKey(seed, round);
        }
    }

    /// The combination index visited at @p step, for a step below the total.
    size_t operator()(size_t step) const
    {
        uint64_t value = step;
        do
        {
            value = permute(value);
        } while(value >= _total);
        return static_cast<size_t>(value);
    }

private:
    static constexpr size_t ROUNDS = 4;

    uint64_t permute(uint64_t value) const
    {
        uint64_t left = value >> _halfBits;
        uint64_t right = value & _halfMask;
        for(const auto key : _roundKeys)
        {
            const uint64_t mixed = left ^ (tieKey(key, static_cast<size_t>(right)) & _halfMask);
            left = right;
            right = mixed;
        }
        return (left << _halfBits) | right;
    }

    size_t _total;
    uint64_t _halfBits = 1;
    uint64_t _halfMask = 1;
    std::array<uint64_t, ROUNDS> _roundKeys{};
};

/// The cross product of every categorical parameter's declared values that @p keep admits, at
/// most @p limit of it plus whatever keeps every admitted value present; @p total receives the
/// full size of the admitted product, 0 when @p keep admits no value of some parameter.
///
/// Past the limit the product is sampled, not cut to a prefix (a prefix keeps only the first
/// values of the earliest parameters), and each value the sample missed gets a combination of
/// its own, so a model trained on the corpus has seen every value (§5.2). The sample walks the
/// product in a pseudo-random order @p seed chooses (ScatteredOrder), so it visits distinct
/// combinations spread over every pair of values rather than along whichever digits a stride
/// ties together. @p live, when given, says which combinations can hold a problem (see
/// excludedByCategoricals): only those are sampled, so the limit is spent on combinations that
/// count. The order is a function of the product and @p seed, so a seed reproduces its sample
/// and different seeds sample different combinations. Within the limit, @p seed is unused:
/// the whole product is enumerated in order.
///
/// @p constraintEmpty, when given, receives how many combinations of the admitted product @p
/// live refuses, counted over the whole product and not only the part the sample walks: past
/// the limit the walk goes on counting after the sample is full.
///
/// @p keep narrows each axis to the values it admits (admitsValue) before anything is counted,
/// so the limit and the per-value cover are spent on combinations the caller can keep rather
/// than on a sample the caller then discards.
inline std::vector<ProblemPoint>
    categoricalCombinations(const std::vector<Parameter>& parameters,
                            size_t limit,
                            uint64_t seed,
                            size_t& total,
                            const std::function<bool(const ProblemPoint&)>& live = {},
                            const std::vector<KeepClause>& keep = {},
                            size_t* constraintEmpty = nullptr)
{
    if(constraintEmpty != nullptr)
    {
        *constraintEmpty = 0;
    }
    std::vector<std::pair<std::string, std::vector<ParameterValue>>> axes;
    total = 1;
    for(const auto& parameter : parameters)
    {
        auto values = parameter.enumerable();
        if(values.empty())
        {
            continue;
        }
        values.erase(std::remove_if(values.begin(),
                                    values.end(),
                                    [&](const ParameterValue& value) {
                                        return !admitsValue(keep, parameter.name, value);
                                    }),
                     values.end());
        if(values.empty())
        {
            total = 0;
            return {};
        }
        total = total > std::numeric_limits<size_t>::max() / values.size()
                    ? std::numeric_limits<size_t>::max()
                    : total * values.size();
        axes.emplace_back(parameter.name, std::move(values));
    }

    // Combination `index`, the first parameter most significant.
    const auto at = [&axes](size_t index) {
        ProblemPoint point;
        for(size_t axis = axes.size(); axis > 0; --axis)
        {
            const auto& values = axes[axis - 1].second;
            point[axes[axis - 1].first] = values[index % values.size()];
            index /= values.size();
        }
        return point;
    };

    std::vector<ProblemPoint> combinations;
    if(total <= limit || limit == 0)
    {
        combinations.reserve(total);
        for(size_t index = 0; index < total; ++index)
        {
            combinations.push_back(at(index));
            if(constraintEmpty != nullptr && live && !live(combinations.back()))
            {
                ++*constraintEmpty;
            }
        }
        return combinations;
    }

    const ScatteredOrder order(total, seed);
    const auto counts = [&live](const ProblemPoint& point) { return !live || live(point); };

    combinations.reserve(limit);
    size_t visited = 0;
    size_t empty = 0;
    for(; visited < total && combinations.size() < limit; ++visited)
    {
        auto point = at(order(visited));
        if(counts(point))
        {
            combinations.push_back(std::move(point));
        }
        else
        {
            ++empty;
        }
    }
    if(constraintEmpty != nullptr)
    {
        for(size_t step = visited; step < total; ++step)
        {
            empty += counts(at(order(step))) ? 0 : 1;
        }
        *constraintEmpty = empty;
    }
    // A value the sample missed gets the next combination of the walk that holds it, if any
    // can; failing that, the first combination with the value swapped in.
    for(const auto& axis : axes)
    {
        const auto& name = axis.first;
        for(const auto& value : axis.second)
        {
            const bool present
                = std::any_of(combinations.begin(), combinations.end(), [&](const auto& point) {
                      return point.at(name) == value;
                  });
            if(present)
            {
                continue;
            }
            bool found = false;
            for(size_t step = visited; step < total && !found; ++step)
            {
                auto point = at(order(step));
                if(point.at(name) == value && counts(point))
                {
                    combinations.push_back(std::move(point));
                    found = true;
                }
            }
            // With no combination at all (a keep that every constraint empties) there is none to
            // swap the value into.
            if(!found && !combinations.empty())
            {
                auto point = combinations.front();
                point[name] = value;
                combinations.push_back(std::move(point));
            }
        }
    }
    return combinations;
}

/// Whether @p point satisfies every relation @p metadata declares. A constraint that fails to
/// evaluate counts as unsatisfied rather than ignored.
inline bool satisfiesConstraints(const OperationMetadata& metadata, const ProblemPoint& point)
{
    if(metadata.constraints.size() == 0)
    {
        return true;
    }

    const auto context = detail::contextFor(point);
    for(size_t i = 0; i < metadata.constraints.size(); ++i)
    {
        const auto value = metadata.constraints.evaluate(i, context);
        if(!value.isBool() || !value.asBool())
        {
            return false;
        }
    }
    return true;
}

/// Whether any parameter weights its values (Parameter::weights).
inline bool anyWeighted(const std::vector<Parameter>& parameters)
{
    return std::any_of(parameters.begin(), parameters.end(), [](const Parameter& parameter) {
        return !parameter.weights.empty();
    });
}

/// Whether the categorical values of @p combination alone make some declared constraint false.
/// The language is three-valued: a constraint that reads a numeric parameter (not bound here)
/// stays unresolved unless its other arms decide it, so only a definite false counts. This is
/// how (alignment bottom_right, non-causal, no window) is found empty without a shape.
inline bool excludedByCategoricals(const OperationMetadata& metadata,
                                   const ProblemPoint& combination)
{
    if(metadata.constraints.size() == 0)
    {
        return false;
    }
    const auto context = detail::contextFor(combination);
    for(size_t i = 0; i < metadata.constraints.size(); ++i)
    {
        const auto value = metadata.constraints.evaluate(i, context);
        if(!value.containsUnresolved() && value.isBool() && !value.asBool())
        {
            return true;
        }
    }
    return false;
}

/// How large each of @p combinations is relative to the average over those that can hold a
/// problem: 1 for every combination that can when nothing is weighted, else sized so that each
/// weighted parameter's values hold their declared weights' shares of the whole.
///
/// A combination its categorical values make empty (excludedByCategoricals) has size 0, whether
/// or not anything is weighted. Dropping one value's combinations from the sum would otherwise
/// leave that value short of its weight (a quarter of the window-none combinations are empty,
/// none of the windowed ones are), so the sizes start as the product of the values' relative
/// weights and are raked: each weighted parameter's values are rescaled in turn to their
/// weights' shares, over the values that have any combination left, until all agree. The one
/// definition the main search and the regime focus share, so both realise the declared shares.
///
/// The unweighted enum and bool parameters named in @p even are raked too, each value to an
/// equal share, so that a value fewer combinations can hold (a form that the constraints leave
/// in a few combinations) is not smaller than the others. When a constraint ties one value to
/// another, the shares may be reachable only by taking some combinations to 0, which the raking
/// approaches without reaching; @p converged (when given) is false then (see weighGroups).
inline std::vector<double> combinationSizes(const OperationMetadata& metadata,
                                            const std::vector<ProblemPoint>& combinations,
                                            const std::set<std::string>& even = {},
                                            bool* converged = nullptr)
{
    if(converged != nullptr)
    {
        *converged = true;
    }
    std::vector<double> sizes(combinations.size(), 1.0);
    const bool raked = !even.empty() || anyWeighted(metadata.parameters);
    size_t live = 0;
    for(size_t index = 0; index < combinations.size(); ++index)
    {
        if(excludedByCategoricals(metadata, combinations[index]))
        {
            sizes[index] = 0.0;
            continue;
        }
        ++live;
        for(const auto& parameter : metadata.parameters)
        {
            const auto found = combinations[index].find(parameter.name);
            if(!parameter.weights.empty() && found != combinations[index].end())
            {
                sizes[index] *= parameter.relativeWeight(std::get<std::string>(found->second));
            }
        }
    }
    if(!raked)
    {
        return sizes;
    }

    // The raked parameters: the weighted ones and the unweighted ones named in `even`.
    std::vector<const Parameter*> raking;
    for(const auto& parameter : metadata.parameters)
    {
        if(!parameter.weights.empty()
           || (!parameter.enumerable().empty() && even.count(parameter.name) > 0))
        {
            raking.push_back(&parameter);
        }
    }
    const auto keyOf = [](const ParameterValue& value) {
        if(const auto* text = std::get_if<std::string>(&value))
        {
            return *text;
        }
        const auto* flag = std::get_if<bool>(&value);
        return std::string(flag != nullptr && *flag ? "true" : "false");
    };

    const auto normalise = [&sizes, live]() {
        double sum = 0.0;
        for(const auto size : sizes)
        {
            sum += size;
        }
        if(sum > 0.0)
        {
            for(auto& size : sizes)
            {
                size *= static_cast<double>(live) / sum;
            }
        }
    };
    normalise();
    // A raking that settles is the shares met; one still moving after the last round is
    // approaching an unreachable boundary, a combination shrinking toward 0.
    double change = 0.0;
    for(int round = 0; round < 200; ++round)
    {
        change = 0.0;
        for(const auto* parameter : raking)
        {
            std::map<std::string, double> mass;
            for(size_t index = 0; index < combinations.size(); ++index)
            {
                const auto found = combinations[index].find(parameter->name);
                if(found != combinations[index].end())
                {
                    mass[keyOf(found->second)] += sizes[index];
                }
            }
            double total = 0.0;
            double weight = 0.0;
            for(const auto& [value, held] : mass)
            {
                if(held > 0.0)
                {
                    total += held;
                    weight += parameter->weightOf(value);
                }
            }
            if(!(total > 0.0))
            {
                continue;
            }
            for(size_t index = 0; index < combinations.size(); ++index)
            {
                const auto found = combinations[index].find(parameter->name);
                if(found == combinations[index].end())
                {
                    continue;
                }
                const auto value = keyOf(found->second);
                if(mass[value] > 0.0)
                {
                    const auto factor = total * parameter->weightOf(value) / weight / mass[value];
                    change = std::max(change, std::abs(factor - 1.0));
                    sizes[index] *= factor;
                }
            }
        }
        normalise();
        if(change < 1e-9)
        {
            break;
        }
    }
    if(converged != nullptr)
    {
        *converged = change < 1e-6;
    }
    return sizes;
}

/// Splits @p total into whole parts in proportion to @p sizes. The parts sum to @p total exactly
/// and each is its ideal share rounded down or up (a per-part ceiling or rounding would not sum,
/// and over a few points the error is the share).
///
/// The rounded-up units are not the largest remainders: when every ideal is below one (a need
/// of 60 over 864 parts), "largest remainder" hands every unit to the biggest parts and no
/// small part ever gets one. They are drawn by systematic sampling over the remainders instead,
/// in the order of @p tieKeys (index order when none are given), from a start the keys fix:
/// each part gets its extra unit with probability equal to its remainder, so the expected share
/// of every part, and of every value the parts group, is its size's.
inline std::vector<int64_t> apportion(int64_t total,
                                      const std::vector<double>& sizes,
                                      const std::vector<uint64_t>& tieKeys = {})
{
    std::vector<int64_t> parts(sizes.size(), 0);
    double sum = 0.0;
    for(const auto size : sizes)
    {
        sum += size;
    }
    if(total <= 0 || sizes.empty() || !(sum > 0.0))
    {
        return parts;
    }
    std::vector<double> remainder(sizes.size(), 0.0);
    int64_t given = 0;
    for(size_t i = 0; i < sizes.size(); ++i)
    {
        const double ideal = static_cast<double>(total) * sizes[i] / sum;
        parts[i] = static_cast<int64_t>(std::floor(ideal));
        given += parts[i];
        remainder[i] = ideal - static_cast<double>(parts[i]);
    }

    std::vector<size_t> order(sizes.size());
    for(size_t i = 0; i < order.size(); ++i)
    {
        order[i] = i;
    }
    uint64_t mixed = 0x9e3779b97f4a7c15ULL;
    if(!tieKeys.empty())
    {
        std::stable_sort(order.begin(), order.end(), [&tieKeys](size_t left, size_t right) {
            return tieKeys[left] < tieKeys[right];
        });
        for(const auto key : tieKeys)
        {
            mixed = (mixed ^ key) * 0xbf58476d1ce4e5b9ULL;
        }
    }
    // The start in [0, 1): the keys' own, or the middle (plain rounding of the running total).
    const double start
        = tieKeys.empty() ? 0.5 : static_cast<double>(mixed >> 11) / 9007199254740992.0;

    std::vector<bool> extra(sizes.size(), false);
    double running = 0.0;
    auto lastCount = static_cast<int64_t>(std::floor(start));
    for(const auto index : order)
    {
        running += remainder[index];
        const auto count = static_cast<int64_t>(std::floor(running + start));
        if(count > lastCount && given < total)
        {
            ++parts[index];
            extra[index] = true;
            ++given;
        }
        lastCount = count;
    }
    // Rounding in the running sum can leave one unit unplaced: give it to the largest remainder
    // not yet raised.
    while(given < total)
    {
        size_t best = sizes.size();
        for(const auto index : order)
        {
            if(!extra[index] && (best == sizes.size() || remainder[index] > remainder[best]))
            {
                best = index;
            }
        }
        if(best == sizes.size())
        {
            break;
        }
        ++parts[best];
        extra[best] = true;
        ++given;
    }
    return parts;
}

/// A point another source holds, split into the numeric shape a walk can start from and the
/// categorical values it was recorded under.
struct SeedShape
{
    ProblemPoint categorical;
    Shape shape;
};

/// The shapes of @p points over @p numericParameters; a point missing one of them is skipped.
inline std::vector<SeedShape> seedShapes(const std::vector<ProblemPoint>& points,
                                         const std::vector<std::string>& numericParameters)
{
    std::vector<SeedShape> seeds;
    seeds.reserve(points.size());
    for(const auto& point : points)
    {
        SeedShape seed;
        seed.shape.reserve(numericParameters.size());
        for(const auto& name : numericParameters)
        {
            const auto value = integerAt(point, name);
            if(!value.has_value())
            {
                break;
            }
            seed.shape.push_back(*value);
        }
        if(seed.shape.size() != numericParameters.size())
        {
            continue;
        }
        for(const auto& [name, value] : point)
        {
            if(std::find(numericParameters.begin(), numericParameters.end(), name)
               == numericParameters.end())
            {
                seed.categorical.emplace(name, value);
            }
        }
        seeds.push_back(std::move(seed));
    }
    return seeds;
}

/// The walk's first seeds under @p categorical: the shapes of @p pooled, those recorded under the
/// same categorical values first (a value the point does not record counts as the same), each
/// shape once, at most @p limit. The others still go to the oracle: a pack's geometry is a hint
/// about where kernels are, whatever layout or form the pack was recorded under.
inline std::vector<Shape>
    pooledSeeds(const std::vector<SeedShape>& pooled, const ProblemPoint& categorical, size_t limit)
{
    const auto recordedHere = [&categorical](const SeedShape& seed) {
        return std::all_of(categorical.begin(), categorical.end(), [&seed](const auto& value) {
            const auto found = seed.categorical.find(value.first);
            return found == seed.categorical.end() || found->second == value.second;
        });
    };
    std::vector<Shape> seeds;
    std::set<Shape> seen;
    for(const bool here : {true, false})
    {
        for(const auto& seed : pooled)
        {
            if(seeds.size() >= limit)
            {
                return seeds;
            }
            if(recordedHere(seed) == here && seen.insert(seed.shape).second)
            {
                seeds.push_back(seed.shape);
            }
        }
    }
    return seeds;
}

/// The shapes of @p sources taking turns: the first of each, then the second of each, and so on,
/// each source's own order kept. A walk starts from each of the first accepted seeds, so the
/// turns give every source footholds however many shapes another holds.
inline std::vector<Shape> takingTurns(const std::vector<std::vector<Shape>>& sources)
{
    std::vector<Shape> seeds;
    size_t longest = 0;
    for(const auto& source : sources)
    {
        longest = std::max(longest, source.size());
    }
    for(size_t turn = 0; turn < longest; ++turn)
    {
        for(const auto& source : sources)
        {
            if(turn < source.size())
            {
                seeds.push_back(source[turn]);
            }
        }
    }
    return seeds;
}

/// The shape of @p point over @p numericParameters, in that order; a parameter the point does
/// not hold reads as 1.
inline Shape shapeOf(const ProblemPoint& point, const std::vector<std::string>& numericParameters)
{
    Shape shape;
    shape.reserve(numericParameters.size());
    for(const auto& name : numericParameters)
    {
        shape.push_back(integerAt(point, name).value_or(1));
    }
    return shape;
}

/// The cross product of declared regime buckets and common values (§4.3.2, §4.3.5), used to
/// seed the search: these combinations are realistic by construction, unlike independent draws.
/// Parameters with neither take their floor and are left to the walk. Strided to @p limit;
/// @p total receives the full size.
inline std::vector<Shape> regimeSkeleton(const OperationMetadata& metadata,
                                         const std::vector<ShapeDimension>& window,
                                         const std::vector<std::string>& numericParameters,
                                         size_t limit,
                                         size_t& total)
{
    std::vector<std::vector<int64_t>> choices;
    choices.reserve(numericParameters.size());
    total = 1;

    for(size_t i = 0; i < numericParameters.size(); ++i)
    {
        std::vector<int64_t> values;
        for(const auto& entry : metadata.regimes)
        {
            if(entry.second.parameter != numericParameters[i] || !entry.second.derived.empty())
            {
                continue;
            }
            for(const auto& bucket : entry.second.buckets)
            {
                if(bucket.is_number_integer())
                {
                    const auto value = bucket.get<int64_t>();
                    if(value >= window[i].low && value <= window[i].high)
                    {
                        values.push_back(value);
                    }
                }
            }
        }

        // §4.3.2 common_values: representative values from recorded usage.
        if(const auto* parameter = metadata.find(numericParameters[i]))
        {
            for(const auto& value : parameter->commonValues)
            {
                if(const auto* held = std::get_if<int64_t>(&value))
                {
                    if(*held >= window[i].low && *held <= window[i].high)
                    {
                        values.push_back(*held);
                    }
                }
            }
        }

        if(values.empty())
        {
            values.push_back(window[i].low);
        }
        std::sort(values.begin(), values.end());
        values.erase(std::unique(values.begin(), values.end()), values.end());
        total *= values.size();
        choices.push_back(std::move(values));
    }

    // Shape `index` of the product, first parameter most significant, decoded without
    // materialising the product (which reaches hundreds of thousands of shapes).
    const auto shapeAt = [&choices](size_t index) {
        Shape shape(choices.size());
        for(size_t d = choices.size(); d > 0; --d)
        {
            const auto& values = choices[d - 1];
            shape[d - 1] = values[index % values.size()];
            index /= values.size();
        }
        return shape;
    };

    std::vector<Shape> skeleton;
    if(total <= limit || limit == 0)
    {
        skeleton.reserve(total);
        for(size_t i = 0; i < total; ++i)
        {
            skeleton.push_back(shapeAt(i));
        }
    }
    else
    {
        // Strided, not truncated: a prefix would keep only the smallest early parameters.
        skeleton.reserve(limit);
        const auto step = static_cast<double>(total) / static_cast<double>(limit);
        for(size_t i = 0; i < limit; ++i)
        {
            skeleton.push_back(shapeAt(static_cast<size_t>(static_cast<double>(i) * step)));
        }
    }
    return skeleton;
}

/// A one-line `name=value,...` rendering of @p point.
inline std::string describe(const ProblemPoint& point)
{
    std::string text;
    for(const auto& [name, value] : point)
    {
        if(!text.empty())
        {
            text += ',';
        }
        text += name + "=";
        std::visit(
            [&text](const auto& held) {
                using Held = std::decay_t<decltype(held)>;
                if constexpr(std::is_same_v<Held, std::string>)
                {
                    text += held;
                }
                else if constexpr(std::is_same_v<Held, bool>)
                {
                    text += held ? "true" : "false";
                }
                else
                {
                    text += std::to_string(held);
                }
            },
            value);
    }
    return text;
}

/// Every numeric parameter's search window: the declared range clipped to the ceiling, or the
/// ceiling alone, at the multiple the constraints require (Parameter::step). Shared with
/// RegimeFocus.hpp so both walk the same box.
inline std::vector<ShapeDimension> numericWindow(const OperationMetadata& metadata,
                                                 const ExplorationRequest& request)
{
    std::vector<ShapeDimension> window;
    for(const auto& parameter : metadata.parameters)
    {
        if(parameter.type != ParameterType::INT64 && parameter.type != ParameterType::FLOAT64)
        {
            continue;
        }
        ShapeDimension dimension{parameter.name, 1, request.numericCeiling};
        if(parameter.range.has_value())
        {
            // The declared floor may be 0: some engines accept only unpadded convolutions.
            dimension.low = parameter.range->first;
            dimension.high = std::min(request.numericCeiling, parameter.range->second);
        }
        dimension.step = parameter.step;
        window.push_back(dimension);
    }
    return window;
}

/// Makes sure the first pass draws every declared value of every enumerable parameter, weighted
/// or not, that some live combination holds. A value @p targets leaves with no point (a light
/// value spread over combinations whose shares each round to nothing) gets one in its live
/// combination of largest size, ties to the lowest key, and that point is taken from the
/// combination with the largest surplus over its exact share (@p budget split by @p sizes), so
/// the total stays the budget. A combination is only a donor if giving the point up leaves every
/// value it holds with a point. When none can give one the total grows by the points owed, which
/// happens only when there are more uncovered values than points.
inline void coverEveryValue(const OperationMetadata& metadata,
                            const std::vector<ProblemPoint>& combinations,
                            const std::vector<double>& sizes,
                            const std::vector<uint64_t>& keys,
                            double budget,
                            std::vector<int64_t>& targets)
{
    std::vector<std::vector<ParameterValue>> axes;
    std::vector<std::string> names;
    for(const auto& parameter : metadata.parameters)
    {
        auto values = parameter.enumerable();
        if(!values.empty())
        {
            names.push_back(parameter.name);
            axes.push_back(std::move(values));
        }
    }

    // Which value of each axis a combination holds (-1: it names none).
    std::vector<std::vector<int>> holds(combinations.size(), std::vector<int>(axes.size(), -1));
    std::vector<std::vector<int64_t>> points(axes.size());
    for(size_t axis = 0; axis < axes.size(); ++axis)
    {
        points[axis].assign(axes[axis].size(), 0);
    }
    double total = 0.0;
    for(const auto size : sizes)
    {
        total += size;
    }
    for(size_t index = 0; index < combinations.size(); ++index)
    {
        for(size_t axis = 0; axis < axes.size(); ++axis)
        {
            const auto found = combinations[index].find(names[axis]);
            if(found == combinations[index].end())
            {
                continue;
            }
            const auto& values = axes[axis];
            const auto at = std::find(values.begin(), values.end(), found->second);
            if(at != values.end())
            {
                holds[index][axis] = static_cast<int>(at - values.begin());
                points[axis][static_cast<size_t>(holds[index][axis])] += targets[index];
            }
        }
    }
    if(!(total > 0.0))
    {
        return;
    }

    const auto shift = [&](size_t index, int64_t by) {
        targets[index] += by;
        for(size_t axis = 0; axis < axes.size(); ++axis)
        {
            if(holds[index][axis] >= 0)
            {
                points[axis][static_cast<size_t>(holds[index][axis])] += by;
            }
        }
    };
    const auto keepsEveryValue = [&](size_t index) {
        if(targets[index] > 1)
        {
            return true;
        }
        for(size_t axis = 0; axis < axes.size(); ++axis)
        {
            if(holds[index][axis] >= 0 && points[axis][static_cast<size_t>(holds[index][axis])] < 2)
            {
                return false;
            }
        }
        return true;
    };

    constexpr auto NONE = std::numeric_limits<size_t>::max();
    for(size_t axis = 0; axis < axes.size(); ++axis)
    {
        for(size_t value = 0; value < axes[axis].size(); ++value)
        {
            if(points[axis][value] > 0)
            {
                continue;
            }
            auto taker = NONE;
            for(size_t index = 0; index < combinations.size(); ++index)
            {
                if(sizes[index] > 0.0 && holds[index][axis] == static_cast<int>(value)
                   && (taker == NONE || sizes[index] > sizes[taker]
                       || (sizes[index] == sizes[taker] && keys[index] < keys[taker])))
                {
                    taker = index;
                }
            }
            if(taker == NONE)
            {
                continue;
            }
            shift(taker, 1);
            auto donor = NONE;
            double donorSurplus = 0.0;
            for(size_t index = 0; index < combinations.size(); ++index)
            {
                if(index == taker || targets[index] <= 0 || !keepsEveryValue(index))
                {
                    continue;
                }
                const auto surplus
                    = static_cast<double>(targets[index]) - budget * sizes[index] / total;
                if(donor == NONE || surplus > donorSurplus
                   || (surplus == donorSurplus && keys[index] < keys[donor]))
                {
                    donor = index;
                    donorSurplus = surplus;
                }
            }
            if(donor != NONE)
            {
                shift(donor, -1);
            }
        }
    }
}

/// The first pass's problem count for each of @p combinations, @p sizes being their
/// combinationSizes.
///
/// Nothing weighted: pointsPerCombination for each. Weighted: the weighted parameters split a
/// budget and do not multiply it. The budget is pointsPerCombination for each distinct live
/// combination (one that can hold a problem) of the parameters that have no weights, so
/// declaring a weight on an enum such as layout, scale or window reshapes the corpus without
/// growing it by the number of their values. It is divided by size, the units placed as
/// apportion places them, so each weighted value holds its declared share of the first pass. No
/// combination is owed a point: one whose share rounds to nothing is left for the growth, the
/// regime floors and the quotas to reach. What is owed is every declared value that some live
/// combination holds (coverEveryValue): the first pass is the budget, or more only when there
/// are more uncovered values than points. A combination the declared constraints make empty
/// gets none.
inline std::vector<int64_t> firstPassTargets(const OperationMetadata& metadata,
                                             const ExplorationRequest& request,
                                             const std::vector<ProblemPoint>& combinations,
                                             const std::vector<double>& sizes)
{
    std::vector<int64_t> targets(combinations.size(), request.pointsPerCombination);
    if(!anyWeighted(metadata.parameters))
    {
        return targets;
    }

    std::vector<std::string> unweighted;
    for(const auto& parameter : metadata.parameters)
    {
        if(parameter.weights.empty() && !parameter.enumerable().empty())
        {
            unweighted.push_back(parameter.name);
        }
    }
    std::set<ProblemPoint> distinct;
    std::vector<uint64_t> keys(combinations.size());
    for(size_t index = 0; index < combinations.size(); ++index)
    {
        keys[index] = tieKey(request.seed, index);
        if(!(sizes[index] > 0.0))
        {
            continue;
        }
        ProblemPoint projected;
        for(const auto& name : unweighted)
        {
            const auto found = combinations[index].find(name);
            if(found != combinations[index].end())
            {
                projected.insert(*found);
            }
        }
        distinct.insert(std::move(projected));
    }

    const auto budget = request.pointsPerCombination
                        * std::max<int64_t>(1, static_cast<int64_t>(distinct.size()));

    targets = apportion(budget, sizes, keys);
    coverEveryValue(metadata, combinations, sizes, keys, static_cast<double>(budget), targets);
    return targets;
}

/// How a growth round splits the @p need still missing over the parts that can supply it,
/// whose sizes are @p sizes. Unweighted, equally, each part's share rounded up; weighted, by
/// size as apportion splits it, so the shares sum to the need instead of giving every small
/// part a whole point a round. @p keys are the tie-break of apportion.
inline std::vector<int64_t> splitNeed(int64_t need,
                                      bool weighted,
                                      const std::vector<double>& sizes,
                                      const std::vector<uint64_t>& keys)
{
    if(weighted)
    {
        return apportion(need, sizes, keys);
    }
    const auto parts = static_cast<int64_t>(sizes.size());
    return std::vector<int64_t>(sizes.size(), parts == 0 ? 0 : (need + parts - 1) / parts);
}

/// Tells ExplorationRequest::progress where a search has got to on a fixed schedule: a report
/// is due once every ExplorationRequest::progressTick from when the reporter was made, however
/// often its caller wakes, so a stream of quick wake-ups cannot put one off.
class ProgressReporter
{
public:
    explicit ProgressReporter(const ExplorationRequest& request)
        : _progress(request.progress)
        , _tick(std::max(request.progressTick, std::chrono::milliseconds{1}))
        , _next(std::chrono::steady_clock::now() + _tick)
    {
    }

    /// Whether there is anyone to tell.
    bool active() const
    {
        return static_cast<bool>(_progress);
    }

    /// When the next report is due.
    std::chrono::steady_clock::time_point next() const
    {
        return _next;
    }

    /// Whether a report is due now. If so, the next is due a tick later, or a tick from now
    /// when the caller has fallen more than a tick behind.
    bool due()
    {
        const auto now = std::chrono::steady_clock::now();
        if(!active() || now < _next)
        {
            return false;
        }
        _next += _tick;
        if(_next <= now)
        {
            _next = now + _tick;
        }
        return true;
    }

    /// Hands @p progress to ExplorationRequest::progress, when it is set.
    void tell(const SearchProgress& progress) const
    {
        if(active())
        {
            _progress(progress);
        }
    }

private:
    const std::function<void(const SearchProgress&)>& _progress;
    std::chrono::steady_clock::duration _tick;
    std::chrono::steady_clock::time_point _next;
};

/// A search's own threads, each running the work given to start() with its index, guarded by
/// @ref mutex and woken through @ref changed. The first exception a thread throws is kept and
/// stops the others (stopping()), and finish() rethrows it once every thread has returned.
/// Every started thread is joined on every path: should the calling thread unwind (a thread
/// that would not start, a progress report that threw), the destructor stops and joins them.
class SearchThreads
{
public:
    std::mutex mutex;
    std::condition_variable changed;

    SearchThreads() = default;
    SearchThreads(const SearchThreads&) = delete;
    SearchThreads& operator=(const SearchThreads&) = delete;

    ~SearchThreads()
    {
        stopAndJoin();
    }

    /// Starts @p count threads running @p work(thread). Called once.
    void start(size_t count, std::function<void(size_t)> work)
    {
        _work = std::move(work);
        _threads.reserve(count);
        for(size_t thread = 0; thread < count; ++thread)
        {
            _threads.emplace_back(&SearchThreads::run, this, thread);
        }
    }

    /// Whether a thread failed or the search is over, so the threads should return; read under
    /// @ref mutex.
    bool stopping() const
    {
        return _stopping;
    }

    /// Waits, holding @p lock on @ref mutex, until @p ready() or stopping(). Whenever @p reporter
    /// is due meanwhile, it tells what @p snapshot() says: taken under the lock, so what a
    /// thread wrote is in view, and told outside it, so a slow report never holds up a thread.
    template <typename Ready, typename Snapshot>
    void wait(std::unique_lock<std::mutex>& lock,
              ProgressReporter& reporter,
              const Ready& ready,
              const Snapshot& snapshot)
    {
        const auto over = [&]() { return _stopping || ready(); };
        if(!reporter.active())
        {
            changed.wait(lock, over);
            return;
        }
        for(;;)
        {
            changed.wait_until(lock, reporter.next(), over);
            if(reporter.due())
            {
                const SearchProgress progress = snapshot();
                lock.unlock();
                reporter.tell(progress);
                lock.lock();
            }
            if(over())
            {
                return;
            }
        }
    }

    /// Stops and joins every thread, then rethrows the first exception one threw. Called
    /// without holding @ref mutex.
    void finish()
    {
        stopAndJoin();
        if(_failure)
        {
            std::rethrow_exception(_failure);
        }
    }

private:
    void run(size_t thread)
    {
        try
        {
            _work(thread);
        }
        catch(...)
        {
            const std::lock_guard<std::mutex> lock(mutex);
            if(!_failure)
            {
                _failure = std::current_exception();
            }
            _stopping = true;
        }
        changed.notify_all();
    }

    void stopAndJoin()
    {
        {
            const std::lock_guard<std::mutex> lock(mutex);
            _stopping = true;
        }
        changed.notify_all();
        for(auto& thread : _threads)
        {
            if(thread.joinable())
            {
                thread.join();
            }
        }
    }

    std::function<void(size_t)> _work;
    std::vector<std::thread> _threads;
    std::exception_ptr _failure;
    bool _stopping = false;
};

/// Runs @p body(thread, item) for every item in [0, @p count) on @p threads SearchThreads,
/// starting the items in order. The calling thread only waits, telling @p reporter what
/// @p snapshot makes of which items have finished whenever a report is due. The first
/// exception a body throws stops new items from starting and is rethrown once every thread
/// has stopped.
inline void
    forEachOnThreads(size_t count,
                     size_t threads,
                     const std::function<void(size_t, size_t)>& body,
                     ProgressReporter& reporter,
                     const std::function<SearchProgress(const std::vector<char>&)>& snapshot)
{
    // char, not bool: vector<bool> packs its flags into shared words.
    std::vector<char> finished(count, 0);
    size_t started = 0;
    size_t finishedCount = 0;
    // Last, so it joins its threads before what they touch goes.
    SearchThreads group;
    group.start(std::min(threads, count), [&](size_t thread) {
        std::unique_lock<std::mutex> lock(group.mutex);
        while(started < count && !group.stopping())
        {
            const auto item = started++;
            lock.unlock();
            body(thread, item);
            lock.lock();
            finished[item] = 1;
            ++finishedCount;
            group.changed.notify_all();
        }
    });
    {
        std::unique_lock<std::mutex> lock(group.mutex);
        group.wait(
            lock,
            reporter,
            [&]() { return finishedCount == count; },
            [&]() { return snapshot(finished); });
    }
    group.finish();
}

} // namespace detail

/// @brief Explores the space @p metadata declares, keeping the points the oracles accept.
///
/// Categorical combinations are enumerated; each gets its own oracle budget for the numeric
/// search, so the first one searched cannot exhaust a shared budget.
///
/// The first pass and each growth round search their combinations on one thread per oracle in
/// @p oracles, which must all give the same answer for a point; each is only ever called on its
/// own thread, so one that is not thread-safe (a hipDNN handle's) may be passed. The result
/// does not depend on how many there are: every combination draws from its own seed and memo,
/// and what each found is committed in combination order.
///
/// @p held marks points the caller already has. They stay feasible to the walk and count as
/// served when deciding what to grow, but are left out of the result. It is called from every
/// search thread, so it must be thread-safe, and must depend on the point alone.
inline ProblemCorpus exploreProblemSpace(const OperationMetadata& metadata,
                                         const ExplorationRequest& request,
                                         const std::vector<ProblemOracle>& oracles,
                                         const ProblemOracle& held = {})
{
    if(oracles.empty())
    {
        throw std::invalid_argument("exploreProblemSpace needs at least one oracle");
    }
    ProblemCorpus corpus;
    corpus.operation = metadata.operation;
    for(const auto& archetype : metadata.archetypes)
    {
        ArchetypeTally tally;
        tally.name = archetype.name;
        corpus.archetypes.push_back(std::move(tally));
    }
    // Explored combinations whose archetype share rounds to no problem.
    size_t archetypeQuotaZero = 0;

    const auto numericWindow = detail::numericWindow(metadata, request);
    for(const auto& dimension : numericWindow)
    {
        corpus.numericParameters.push_back(dimension.name);
    }

    size_t totalCombinations = 0;
    size_t constraintEmpty = 0;
    const auto combinations = detail::categoricalCombinations(
        metadata.parameters,
        request.maxCombinations,
        request.seed,
        totalCombinations,
        [&metadata](const ProblemPoint& combination) {
            return !detail::excludedByCategoricals(metadata, combination);
        },
        request.keep,
        &constraintEmpty);

    corpus.categoricalTotal = totalCombinations;
    corpus.categoricalConstraintEmpty = constraintEmpty;
    // The sample holds only combinations that can hold a problem, but for the value cover's
    // swapped-in ones, which the constraints may empty: count the live ones it has.
    const auto sampled = static_cast<size_t>(std::count_if(
        combinations.begin(), combinations.end(), [&metadata](const ProblemPoint& combination) {
            return !detail::excludedByCategoricals(metadata, combination);
        }));
    const auto holders = totalCombinations - constraintEmpty;
    corpus.categoricalNotExplored = holders > sampled ? holders - sampled : 0;
    if(corpus.categoricalNotExplored > 0)
    {
        auto line = std::to_string(corpus.categoricalNotExplored) + " of " + std::to_string(holders)
                    + " categorical combinations that can hold a problem not explored "
                      "(maxCombinations bound)";
        if(constraintEmpty > 0)
        {
            line += "; the other " + std::to_string(constraintEmpty) + " of "
                    + std::to_string(totalCombinations)
                    + " hold none under the declared constraints";
        }
        corpus.skippedCombinations.push_back(std::move(line));
    }
    else if(totalCombinations > 0 && constraintEmpty == totalCombinations)
    {
        corpus.skippedCombinations.push_back(
            "every one of the " + std::to_string(totalCombinations)
            + " categorical combinations is empty under the declared constraints, so no problem "
              "can be generated");
    }

    // Per-combination state kept for the growth pass. The memo makes growing affordable: a
    // longer walk from the same seed retraces the shorter one, answered from here.
    std::vector<FeasibleSetRequest> searches(combinations.size());
    // How large each combination is relative to the average (Parameter::weights); 1 for every
    // combination that can hold a problem when nothing is weighted, 0 for one that cannot, and
    // then the counts below are the unweighted ones.
    const bool weighted = detail::anyWeighted(metadata.parameters);
    const auto sizes = detail::combinationSizes(metadata, combinations);
    // The first pass's per-combination problem count: pointsPerCombination for each, or, when
    // weighted, pointsPerCombination for each distinct unweighted combination split by size,
    // with every declared value drawn at least once. A live combination left with none is
    // untried: the growth treats it as open, not as one that found nothing.
    const auto firstPass = detail::firstPassTargets(metadata, request, combinations, sizes);
    // char, not bool, here and in `spent`: growth rounds write them from several threads, one
    // element each, and vector<bool> packs its flags into shared words.
    std::vector<char> untried(combinations.size(), 0);
    for(size_t i = 0; i < untried.size(); ++i)
    {
        untried[i] = sizes[i] > 0.0 && firstPass[i] == 0 ? 1 : 0;
    }
    // The combinations that can hold a problem, weighted or not.
    const auto live = std::max<std::ptrdiff_t>(
        1, std::count_if(sizes.begin(), sizes.end(), [](double size) { return size > 0.0; }));
    const auto pointsFor = [&firstPass](size_t index) { return firstPass[index]; };
    std::vector<size_t> anchoredCounts(combinations.size(), 0);
    std::vector<std::map<Shape, bool>> answered(combinations.size());
    /// Held points the search reached, per combination: how many its last search met, and
    /// every one it met (ProblemCorpus::heldReached), keyed by description.
    std::vector<int64_t> heldFound(combinations.size(), 0);
    using HeldPoints = std::map<std::string, ProblemPoint>;
    std::vector<HeldPoints> heldPoints(combinations.size());
    const auto isHeld = [&held](const ProblemPoint& point, HeldPoints& reached) {
        if(!held || !held(point))
        {
            return false;
        }
        reached.emplace(detail::describe(point), point);
        return true;
    };

    /// Constraint outcomes, counted apart by each first-pass run and growth search, which may
    /// be on different threads, and summed into the corpus.
    struct Counters
    {
        int64_t rejections = 0;
        int64_t admissions = 0;

        void addTo(ProblemCorpus& into) const
        {
            into.constraintRejections += rejections;
            into.constraintAdmissions += admissions;
        }
    };

    // Combination @p index's shape oracle: the declared constraints, then @p admits, answers
    // memoized in @p memo and outcomes counted in @p counters. @p earlier, when given, holds a
    // discarded run's answers for the same combination: a shape that run asked about is
    // answered from there, since an answer depends on the point alone, and still counted.
    const auto oracleFor
        = [&metadata, &combinations, &corpus](size_t index,
                                              std::map<Shape, bool>& memo,
                                              Counters& counters,
                                              const ProblemOracle& admits,
                                              const std::map<Shape, bool>* earlier) -> ShapeOracle {
        return [&metadata,
                &combinations,
                &corpus,
                index,
                answers = &memo,
                counted = &counters,
                asks = &admits,
                earlier](const Shape& shape) {
            const auto known = answers->find(shape);
            if(known != answers->end())
            {
                return known->second;
            }
            auto point = combinations[index];
            for(size_t i = 0; i < corpus.numericParameters.size(); ++i)
            {
                point[corpus.numericParameters[i]] = shape[i];
            }
            // Declared constraints first, so a non-problem never costs a graph build.
            bool verdict = false;
            if(!detail::satisfiesConstraints(metadata, point))
            {
                ++counted->rejections;
            }
            else
            {
                ++counted->admissions;
                verdict = [&]() {
                    if(earlier != nullptr)
                    {
                        const auto before = earlier->find(shape);
                        if(before != earlier->end())
                        {
                            return before->second;
                        }
                    }
                    return (*asks)(point);
                }();
            }
            answers->emplace(shape, verdict);
            return verdict;
        };
    };

    // The skeleton depends on the numeric window only, which no categorical value changes.
    size_t skeletonTotal = 0;
    const auto skeleton = numericWindow.empty() ? std::vector<Shape>{}
                                                : detail::regimeSkeleton(metadata,
                                                                         numericWindow,
                                                                         corpus.numericParameters,
                                                                         request.maxSkeleton,
                                                                         skeletonTotal);
    if(skeletonTotal > skeleton.size())
    {
        corpus.skippedCombinations.push_back(
            std::to_string(skeletonTotal - skeleton.size()) + " of " + std::to_string(skeletonTotal)
            + " declared regime combinations not tried (maxSkeleton bound)");
    }
    // The numeric shapes of the points other sources already hold, for each walk's first seeds.
    const auto pooledShapes = detail::seedShapes(request.seedPoints, corpus.numericParameters);
    {
        // One geometry pooled under several dtypes or layouts is one start.
        std::set<Shape> distinct;
        for(const auto& seed : pooledShapes)
        {
            distinct.insert(seed.shape);
        }
        corpus.search.pooledShapes = static_cast<int64_t>(distinct.size());
    }

    // Every archetype is drawn until a point of it is admitted somewhere, whatever the quotas,
    // as every declared categorical value is: an archetype is a workload the declaration names.
    // A few tries per combination it fits that the first pass gives points, within a bound per
    // archetype, so one the engine or the size ceiling refuses costs little.
    constexpr size_t FLOOR_TRIES_PER_COMBINATION = 4;
    constexpr int64_t FLOOR_DRAWS_PER_ARCHETYPE = 64;
    // The only state one combination's first pass reads from those before it: per archetype,
    // 0 when its floor is closed (admitted somewhere, or drawn its bound), else the floor draws
    // it may still make, capped at the tries one combination takes. Two states with the same
    // key give a combination the same run, so a run under a key stays valid until it changes.
    const auto floorKey = [&corpus]() {
        std::vector<int64_t> key(corpus.archetypes.size(), 0);
        for(size_t which = 0; which < key.size(); ++which)
        {
            const auto& tally = corpus.archetypes[which];
            if(tally.admitted == 0 && tally.drawn < FLOOR_DRAWS_PER_ARCHETYPE)
            {
                key[which] = std::min<int64_t>(FLOOR_DRAWS_PER_ARCHETYPE - tally.drawn,
                                               static_cast<int64_t>(FLOOR_TRIES_PER_COMBINATION));
            }
        }
        return key;
    };

    /// One combination's first pass, run apart from the corpus (on any search thread) and
    /// committed to it in combination order.
    struct FirstRun
    {
        CombinationResult result;
        Counters counters;
        /// What it adds to each archetype's tally, and to the corpus's skipped lines.
        std::vector<ArchetypeTally> tallies;
        std::vector<std::string> skipped;
        size_t quotaZero = 0;
        /// The first search's stats, for the search account, when it searched.
        std::optional<FeasibleSetStats> searched;
        /// What the growth carries on from.
        FeasibleSetRequest search;
        size_t anchoredCount = 0;
        std::map<Shape, bool> memo;
        int64_t heldFound = 0;
        HeldPoints held;
        /// The oracle's answers on the points drawn outside the walk (archetype and
        /// neighbourhood draws), which the memo of shapes does not hold.
        std::unordered_map<std::string, bool> judged;
    };
    /// A discarded run's answers, which its rerun takes rather than asking the oracle again.
    struct Earlier
    {
        std::map<Shape, bool> memo;
        std::unordered_map<std::string, bool> judged;
    };

    // Combination @p index's first pass under floor key @p key, asking @p admits.
    const auto runFirst = [&](size_t index,
                              const std::vector<int64_t>& key,
                              const ProblemOracle& admits,
                              const Earlier* earlier) {
        FirstRun run;
        run.tallies.resize(metadata.archetypes.size());
        const auto& categorical = combinations[index];
        auto& result = run.result;
        result.categorical = categorical;

        const auto asks = [&run, &admits, earlier](const ProblemPoint& point) {
            auto described = detail::describe(point);
            if(earlier != nullptr)
            {
                const auto known = earlier->judged.find(described);
                if(known != earlier->judged.end())
                {
                    run.judged.emplace(std::move(described), known->second);
                    return known->second;
                }
            }
            const bool verdict = admits(point);
            run.judged.emplace(std::move(described), verdict);
            return verdict;
        };

        if(numericWindow.empty())
        {
            // All-categorical operation: one problem per combination, through the same
            // constraint and held-out checks as a searched point.
            if(!detail::satisfiesConstraints(metadata, categorical))
            {
                ++run.counters.rejections;
            }
            else if(!isHeld(categorical, run.held))
            {
                ++run.counters.admissions;
                if(asks(categorical))
                {
                    result.problems.push_back(categorical);
                }
            }
            return run;
        }

        const auto oracle = oracleFor(
            index, run.memo, run.counters, admits, earlier != nullptr ? &earlier->memo : nullptr);

        FeasibleSetRequest search;
        search.dimensions = numericWindow;
        search.targetCount = pointsFor(index);
        search.oracleBudget = request.budgetPerCombination;
        search.restarts = request.restarts;
        search.stepsPerStart = request.stepsPerStart;
        // Varied per combination so dtypes do not retrace each other; still reproducible.
        search.seed = request.seed + index;

        // Workload half (§5.2): most points are drawn near recorded shapes; the remainder is left
        // to the region search.
        std::mt19937_64 rng(request.seed + index + 1);
        std::set<std::string> seen;
        std::vector<ProblemPoint> anchored;

        enum class Verdict
        {
            REPEATED,
            CONSTRAINT,
            ORACLE,
            HELD,
            ADMITTED
        };
        const auto judge = [&](const ProblemPoint& point) {
            if(!seen.insert(detail::describe(point)).second)
            {
                return Verdict::REPEATED;
            }
            if(!detail::satisfiesConstraints(metadata, point))
            {
                ++run.counters.rejections;
                return Verdict::CONSTRAINT;
            }
            ++run.counters.admissions;
            if(!asks(point))
            {
                return Verdict::ORACLE;
            }
            if(isHeld(point, run.held))
            {
                ++run.heldFound;
                return Verdict::HELD;
            }
            return Verdict::ADMITTED;
        };

        size_t archetypeQuota = 0;
        size_t neighbourhoodQuota = 0;
        if(!metadata.mixture.isExplorationOnly())
        {
            // Problems per combination the mixture shares apply to.
            auto total = static_cast<double>(pointsFor(index));
            if(request.anchorScaling && request.corpusTarget > 0)
            {
                total = std::max(total,
                                 static_cast<double>(request.corpusTarget) * sizes[index]
                                     / static_cast<double>(live));
            }
            archetypeQuota
                = static_cast<size_t>(std::max(0.0, metadata.mixture.archetypes * total));
            neighbourhoodQuota
                = static_cast<size_t>(std::max(0.0, metadata.mixture.neighbourhood * total));
        }

        // One draw from archetype @p which: false when it does not describe this combination
        // or a check refused the point.
        int64_t drawnHere = 0;
        const auto drawArchetype = [&](size_t which) {
            const auto drawn
                = detail::drawFromArchetype(metadata, metadata.archetypes[which], categorical, rng);
            if(!drawn.has_value())
            {
                return false;
            }
            ++drawnHere;
            auto& tally = run.tallies[which];
            const auto verdict = judge(*drawn);
            if(verdict != Verdict::REPEATED)
            {
                ++tally.drawn;
            }
            switch(verdict)
            {
            case Verdict::ADMITTED:
                ++tally.admitted;
                anchored.push_back(*drawn);
                result.problems.push_back(*drawn);
                result.archetypeOf.push_back(which);
                ++result.fromArchetypes;
                return true;
            case Verdict::CONSTRAINT:
                ++tally.refusedByConstraints;
                break;
            case Verdict::ORACLE:
                ++tally.refusedByOracle;
                if(tally.refused.size() < ArchetypeTally::MAX_REFUSED_KEPT)
                {
                    tally.refused.push_back(*drawn);
                }
                break;
            case Verdict::HELD:
                ++tally.held;
                break;
            case Verdict::REPEATED:
                ++tally.repeated;
                break;
            default:
                break;
            }
            return false;
        };

        if(!metadata.mixture.isExplorationOnly() && pointsFor(index) > 0)
        {
            for(size_t which = 0; which < metadata.archetypes.size(); ++which)
            {
                // The key's floor draws left, less what this combination drew.
                const auto& mine = run.tallies[which];
                for(size_t attempt = 0; attempt < FLOOR_TRIES_PER_COMBINATION && key[which] > 0
                                        && mine.admitted == 0 && mine.drawn < key[which];
                    ++attempt)
                {
                    drawArchetype(which);
                }
            }
        }

        // The cycle starts at an archetype the seed picks per combination: from the first
        // declared every time, a quota of one would always go to the first that fits.
        // Capped so archetypes the engine declines cannot consume the whole budget.
        const size_t firstArchetype = metadata.archetypes.empty()
                                          ? 0
                                          : static_cast<size_t>(detail::tieKey(request.seed, index)
                                                                % metadata.archetypes.size());
        const size_t archetypeAttempts = archetypeQuota * 20;
        for(size_t attempt = 0; attempt < archetypeAttempts && anchored.size() < archetypeQuota;
            ++attempt)
        {
            drawArchetype((firstArchetype + attempt) % metadata.archetypes.size());
        }

        // Perturb only admitted anchors; with none, the budget goes to exploration.
        // Give each admitted anchor an equal share first and spill only unfillable
        // remainder, so high-pass anchors cannot starve constrained or engine-restricted ones.
        size_t drawnNearby = 0;
        if(!anchored.empty() && neighbourhoodQuota > 0)
        {
            const size_t anchorCount = anchored.size();
            const size_t baseShare = neighbourhoodQuota / anchorCount;
            const size_t extra = neighbourhoodQuota % anchorCount;
            const auto startOffset = static_cast<size_t>(
                detail::tieKey(request.seed ^ 0x9e3779b97f4a7c15ULL, index) % anchorCount);
            std::vector<bool> exhausted(anchorCount, false);
            const size_t totalBudget = neighbourhoodQuota * 20;
            size_t attemptsUsed = 0;

            for(size_t offset = 0; offset < anchorCount && drawnNearby < neighbourhoodQuota
                                   && attemptsUsed < totalBudget;
                ++offset)
            {
                const size_t slot = (startOffset + offset) % anchorCount;
                const size_t target = baseShare + (offset < extra ? 1U : 0U);
                if(target == 0)
                {
                    continue;
                }
                const size_t attempts = std::min(target * 20, totalBudget - attemptsUsed);
                size_t admittedForAnchor = 0;
                for(size_t attempt = 0; attempt < attempts && admittedForAnchor < target; ++attempt)
                {
                    ++attemptsUsed;
                    const auto moved
                        = detail::perturbWithinNeighbourhood(metadata, anchored[slot], rng);
                    if(judge(moved) == Verdict::ADMITTED)
                    {
                        result.problems.push_back(moved);
                        ++result.fromNeighbourhood;
                        ++drawnNearby;
                        ++admittedForAnchor;
                    }
                }
                if(admittedForAnchor < target)
                {
                    exhausted[slot] = true;
                }
            }

            if(drawnNearby < neighbourhoodQuota && attemptsUsed < totalBudget)
            {
                std::vector<size_t> active;
                active.reserve(anchorCount);
                for(size_t offset = 0; offset < anchorCount; ++offset)
                {
                    const size_t slot = (startOffset + extra + offset) % anchorCount;
                    if(!exhausted[slot])
                    {
                        active.push_back(slot);
                    }
                }
                const size_t spillAttempts = active.empty() ? 0 : (totalBudget - attemptsUsed);
                for(size_t attempt = 0; attempt < spillAttempts && drawnNearby < neighbourhoodQuota;
                    ++attempt)
                {
                    const auto& anchor = anchored[active[attempt % active.size()]];
                    const auto moved = detail::perturbWithinNeighbourhood(metadata, anchor, rng);
                    if(judge(moved) == Verdict::ADMITTED)
                    {
                        result.problems.push_back(moved);
                        ++result.fromNeighbourhood;
                        ++drawnNearby;
                    }
                }
            }
        }

        // Reported so it is not mistaken for an operation with no declared workloads.
        if(!metadata.archetypes.empty() && anchored.empty() && pointsFor(index) > 0
           && !metadata.mixture.isExplorationOnly())
        {
            if(archetypeQuota == 0)
            {
                ++run.quotaZero;
            }
            else if(drawnHere > 0)
            {
                run.skipped.push_back("no declared archetype was admitted for "
                                      + detail::describe(categorical) + " ("
                                      + std::to_string(drawnHere)
                                      + " drawn, all refused); that combination is exploration "
                                        "only");
            }
            else
            {
                run.skipped.push_back("no declared archetype describes "
                                      + detail::describe(categorical)
                                      + "; that combination is exploration only");
            }
        }

        // The search fills whatever the anchored draws did not.
        search.targetCount
            = std::max<int64_t>(0, pointsFor(index) - static_cast<int64_t>(result.problems.size()));

        // The walks start from the first `restarts` accepted seeds, so the sources take turns: a
        // shape another source holds (a pack's geometry or a recorded workload), an admitted
        // archetype point, a regime skeleton shape. Each may sit on part of the served region
        // the others never reach, and a part is explored only from a foothold on it (RFC 0019.13
        // §5.3 step 4). The skeleton goes in a scattered order under the search's seed: in grid
        // order its first shapes all hold the leading parameters' smallest values, so every walk
        // it started would begin in one corner. Neighbourhood points sit beside the archetypes;
        // they go last, still put to the oracle as points the search reached.
        const auto shapeOf = [&corpus](const ProblemPoint& point) {
            return detail::shapeOf(point, corpus.numericParameters);
        };
        std::vector<Shape> archetypeShapes;
        archetypeShapes.reserve(anchored.size());
        for(const auto& point : anchored)
        {
            archetypeShapes.push_back(shapeOf(point));
        }
        std::vector<Shape> scatteredSkeleton;
        scatteredSkeleton.reserve(skeleton.size());
        const detail::ScatteredOrder skeletonOrder(skeleton.size(), search.seed);
        for(size_t step = 0; step < skeleton.size(); ++step)
        {
            scatteredSkeleton.push_back(skeleton[skeletonOrder(step)]);
        }
        search.seeds = detail::takingTurns(
            {detail::pooledSeeds(pooledShapes, categorical, request.maxSkeleton),
             std::move(archetypeShapes),
             std::move(scatteredSkeleton)});
        for(size_t i = anchored.size(); i < result.problems.size(); ++i)
        {
            search.seeds.push_back(shapeOf(result.problems[i]));
        }
        run.search = search;
        run.anchoredCount = result.problems.size();

        if(search.targetCount > 0)
        {
            const auto found = [&]() {
                if(!result.problems.empty() || request.probeBudget >= search.oracleBudget)
                {
                    return buildFeasibleShapeSet(oracle, search);
                }
                // Nothing anchored: probe first, and run the full search only if the probe found
                // something. The full search replays the probe's walk from the memo.
                auto probe = search;
                probe.oracleBudget = request.probeBudget;
                const auto probed = buildFeasibleShapeSet(oracle, probe);
                return probed.stats.distinct == 0 ? probed : buildFeasibleShapeSet(oracle, search);
            }();
            result.stats = found.stats;
            run.searched = found.stats;
            for(const auto& shape : found.shapes)
            {
                auto point = categorical;
                for(size_t i = 0; i < corpus.numericParameters.size(); ++i)
                {
                    point[corpus.numericParameters[i]] = shape[i];
                }
                if(isHeld(point, run.held))
                {
                    ++run.heldFound;
                    continue;
                }
                if(seen.insert(detail::describe(point)).second)
                {
                    result.problems.push_back(std::move(point));
                    ++result.fromExploration;
                }
            }
        }
        return run;
    };

    const auto commit = [&](size_t index, FirstRun& run) {
        run.counters.addTo(corpus);
        for(size_t which = 0; which < run.tallies.size(); ++which)
        {
            corpus.archetypes[which].add(run.tallies[which]);
        }
        for(auto& line : run.skipped)
        {
            corpus.skippedCombinations.push_back(std::move(line));
        }
        archetypeQuotaZero += run.quotaZero;
        if(run.searched.has_value())
        {
            corpus.search.add(*run.searched);
        }
        searches[index] = std::move(run.search);
        anchoredCounts[index] = run.anchoredCount;
        answered[index] = std::move(run.memo);
        heldFound[index] = run.heldFound;
        heldPoints[index] = std::move(run.held);
        corpus.combinations.push_back(std::move(run.result));
    };

    // One schedule for the whole search, so a report falls due on time across its stages.
    detail::ProgressReporter reporter(request);

    // The first pass, on one search thread per oracle, speculating over a sliding window: the
    // threads run the combinations nearest past the commit point under the floor key current
    // when each starts, and this thread commits them in combination order. A commit that
    // changes the key discards every finished run under the old one, as does a run finishing
    // under an old key; a discarded run is run again under the new key, answered from its own
    // answers where it asks the same. The key changes a few times per archetype at most, so
    // nearly every run is kept.
    {
        enum class State : char
        {
            PENDING,
            RUNNING,
            DONE
        };
        const auto count = combinations.size();
        const auto threads = std::min(oracles.size(), count);
        // Runs started past the commit point, per thread: enough that a thread seldom waits on
        // the slowest run before it, few enough that a key change discards little. One thread
        // runs only the next combination, so it never discards a run.
        constexpr size_t AHEAD_PER_THREAD = 4;
        const auto window = threads == 1 ? 1 : threads * AHEAD_PER_THREAD;
        std::vector<State> state(count, State::PENDING);
        std::vector<std::optional<FirstRun>> finished(count);
        std::vector<std::optional<Earlier>> earlier(count);
        // The floor key each combination's latest run started under: a finished run is
        // committed only while that is still the key.
        std::vector<std::vector<int64_t>> startedUnder(count);
        size_t committed = 0;
        auto current = floorKey();

        const auto discard = [&](size_t index) {
            auto& run = *finished[index];
            earlier[index] = Earlier{std::move(run.memo), std::move(run.judged)};
            finished[index].reset();
            state[index] = State::PENDING;
        };
        // After everything its threads touch, so it joins them before any of that goes.
        detail::SearchThreads group;
        const auto work = [&](size_t thread) {
            std::unique_lock<std::mutex> lock(group.mutex);
            for(;;)
            {
                size_t pick = count;
                group.changed.wait(lock, [&]() {
                    if(group.stopping() || committed == count)
                    {
                        return true;
                    }
                    for(size_t index = committed; index < std::min(count, committed + window);
                        ++index)
                    {
                        if(state[index] == State::PENDING)
                        {
                            pick = index;
                            return true;
                        }
                    }
                    return false;
                });
                if(pick == count)
                {
                    return;
                }
                state[pick] = State::RUNNING;
                startedUnder[pick] = current;
                // Only a finished run is discarded or committed, and a combination is picked
                // again only once its run is discarded, so these stay put meanwhile.
                const auto& key = startedUnder[pick];
                const Earlier* before = earlier[pick].has_value() ? &*earlier[pick] : nullptr;
                lock.unlock();
                auto run = runFirst(pick, key, oracles[thread], before);
                lock.lock();
                finished[pick] = std::move(run);
                state[pick] = State::DONE;
                if(startedUnder[pick] != current)
                {
                    discard(pick);
                }
                group.changed.notify_all();
            }
        };

        group.start(threads, work);
        {
            std::unique_lock<std::mutex> lock(group.mutex);
            const auto nextFinished = [&]() { return state[committed] == State::DONE; };
            const auto snapshot = [&]() {
                return SearchProgress{"first pass",
                                      static_cast<int64_t>(committed),
                                      static_cast<int64_t>(count),
                                      "combinations",
                                      corpus.constraintAdmissions};
            };
            while(committed < count)
            {
                group.wait(lock, reporter, nextFinished, snapshot);
                if(group.stopping())
                {
                    break;
                }
                // Under the current key: a run is discarded when the key changes after it
                // finished, or when it finishes after the key changed.
                commit(committed, *finished[committed]);
                finished[committed].reset();
                earlier[committed].reset();
                ++committed;
                auto next = floorKey();
                if(next != current)
                {
                    current = std::move(next);
                    for(size_t index = committed; index < count; ++index)
                    {
                        if(state[index] == State::DONE)
                        {
                            discard(index);
                        }
                    }
                }
                group.changed.notify_all();
            }
        }
        group.finish();
    }
    if(archetypeQuotaZero > 0)
    {
        corpus.skippedCombinations.push_back(
            std::to_string(archetypeQuotaZero)
            + " explored combinations drew no archetype: the mixture's archetype share of their "
              "points rounds to none (ExplorationRequest::anchorScaling, on unless "
              "--no-anchor-scaling, scales it toward the corpus target)");
    }

    // Growth toward corpusTarget: the first pass gave each combination a modest fixed target
    // so declined ones stay cheap; combinations that turned out to be served are searched
    // again for the remainder.
    const auto supplied = [&corpus]() {
        int64_t total = 0;
        for(const auto& combination : corpus.combinations)
        {
            total += static_cast<int64_t>(combination.problems.size());
        }
        return total;
    };

    std::vector<char> spent(combinations.size(), 0);
    const auto spentCount = [&spent]() { return std::count(spent.begin(), spent.end(), 1); };
    size_t round = 0;
    while(request.corpusTarget > 0 && !numericWindow.empty())
    {
        ++round;
        const auto before = supplied();
        const auto spentBefore = spentCount();
        const auto need = request.corpusTarget - before;
        if(need <= 0)
        {
            break;
        }

        std::vector<size_t> growable;
        for(size_t index = 0; index < corpus.combinations.size(); ++index)
        {
            if(spent[index] == 0
               && (untried[index] != 0 || !corpus.combinations[index].problems.empty()
                   || heldFound[index] > 0))
            {
                growable.push_back(index);
            }
        }
        if(growable.empty())
        {
            break;
        }

        // Each combination's share of what is missing.
        std::vector<double> growableSizes;
        std::vector<uint64_t> growableKeys;
        for(const auto index : growable)
        {
            growableSizes.push_back(sizes[index]);
            growableKeys.push_back(detail::tieKey(request.seed, index));
        }
        const auto shares = detail::splitNeed(need, weighted, growableSizes, growableKeys);
        // A round's searches each touch only their own combination's state, so they run on the
        // search threads side by side; the next round reads them all, so it waits for every one.
        std::vector<size_t> slots;
        for(size_t slot = 0; slot < growable.size(); ++slot)
        {
            if(shares[slot] != 0)
            {
                slots.push_back(slot);
            }
        }
        std::vector<Counters> slotCounters(slots.size());
        const auto growOne = [&](size_t thread, size_t item) {
            const auto slot = slots[item];
            const auto index = growable[slot];
            const auto share = shares[slot];
            auto& result = corpus.combinations[index];
            auto& search = searches[index];
            const auto oracle
                = oracleFor(index, answered[index], slotCounters[item], oracles[thread], nullptr);
            // Held points and anchored duplicates fill cells but add nothing, so they are
            // excluded from the fresh selection. Anchored draws are always kept.
            std::set<std::string> anchoredSeen;
            for(size_t i = 0; i < anchoredCounts[index]; ++i)
            {
                anchoredSeen.insert(detail::describe(result.problems[i]));
            }
            struct Selection
            {
                std::vector<ProblemPoint> fresh;
                int64_t held = 0;
            };
            const auto select = [&](const FeasibleShapeSet& set) {
                Selection selection;
                for(const auto& shape : set.shapes)
                {
                    auto point = result.categorical;
                    for(size_t i = 0; i < corpus.numericParameters.size(); ++i)
                    {
                        point[corpus.numericParameters[i]] = shape[i];
                    }
                    if(isHeld(point, heldPoints[index]))
                    {
                        ++selection.held;
                    }
                    else if(anchoredSeen.count(detail::describe(point)) == 0)
                    {
                        selection.fresh.push_back(std::move(point));
                    }
                }
                return selection;
            };

            // The new search replaces the old one's contribution, so it must resupply it plus
            // this round's share.
            const auto wanted
                = static_cast<int64_t>(result.problems.size() - anchoredCounts[index]) + share;
            // Sized to include anchored and held points, which the search also returns.
            search.targetCount
                = static_cast<int64_t>(result.problems.size()) + heldFound[index] + share;

            // Run at the current budget first (a larger target re-tessellates what the walk
            // observed). Then grow: by a quarter for sparse regions, so saturation is cheap to
            // establish, or doubling once the region proves productive.
            auto found = [&]() {
                if(untried[index] == 0 || request.probeBudget >= search.oracleBudget)
                {
                    return buildFeasibleShapeSet(oracle, search);
                }
                // Never searched: probe first, as the first pass does, so a combination the
                // engine declines costs the probe, not the whole budget.
                auto probe = search;
                probe.oracleBudget = request.probeBudget;
                const auto probed = buildFeasibleShapeSet(oracle, probe);
                return probed.stats.distinct == 0 ? probed : buildFeasibleShapeSet(oracle, search);
            }();
            if(untried[index] != 0 && found.stats.distinct == 0)
            {
                // Declined, like a combination the first pass found nothing in: not grown.
                result.stats = found.stats;
                result.saturated = true;
                spent[index] = 1;
                return;
            }
            untried[index] = 0;
            auto selection = select(found);
            // At least one new point per hundred queries counts as productive.
            bool productive = found.stats.oracleCalls > 0
                              && found.stats.distinct * 100 >= found.stats.oracleCalls;
            while(static_cast<int64_t>(selection.fresh.size()) < wanted)
            {
                const auto cells = static_cast<int64_t>(found.shapes.size());
                if(cells < found.stats.distinct)
                {
                    // Selection, not search, was the limit: held or anchored points took some
                    // cells. Ask for more cells over the same observations before spending
                    // more budget.
                    const auto fresh = static_cast<int64_t>(selection.fresh.size());
                    const auto deficit = wanted - fresh;
                    const auto extra
                        = fresh > 0 ? (deficit * cells + fresh - 1) / fresh : found.stats.distinct;
                    search.targetCount = std::min(cells + extra, found.stats.distinct);
                    found = buildFeasibleShapeSet(oracle, search);
                    selection = select(found);
                    continue;
                }
                if(search.oracleBudget >= request.budgetPerCombination * request.budgetGrowthLimit)
                {
                    result.searchCapped = true;
                    break;
                }
                const auto reached = found.stats.distinct;
                const auto grow = [](int64_t value, bool twice) {
                    return twice ? value * 2 : value + std::max<int64_t>(1, value / 4);
                };
                search.oracleBudget = grow(search.oracleBudget, productive);
                search.stepsPerStart = grow(search.stepsPerStart, productive);
                found = buildFeasibleShapeSet(oracle, search);
                selection = select(found);
                if(found.stats.distinct <= reached)
                {
                    result.saturated = true;
                    break;
                }
                productive = true;
            }
            spent[index] = result.saturated || result.searchCapped ? 1 : 0;

            result.problems.resize(anchoredCounts[index]);
            result.fromExploration = static_cast<int64_t>(selection.fresh.size());
            heldFound[index] = selection.held;
            result.stats = found.stats;
            result.problems.insert(result.problems.end(),
                                   std::make_move_iterator(selection.fresh.begin()),
                                   std::make_move_iterator(selection.fresh.end()));
        };
        const auto snapshot = [&](const std::vector<char>& finished) {
            int64_t done = 0;
            auto queries = corpus.constraintAdmissions;
            for(size_t item = 0; item < finished.size(); ++item)
            {
                if(finished[item] != 0)
                {
                    ++done;
                    queries += slotCounters[item].admissions;
                }
            }
            return SearchProgress{"growth round " + std::to_string(round),
                                  done,
                                  static_cast<int64_t>(slots.size()),
                                  "combinations",
                                  queries};
        };
        detail::forEachOnThreads(slots.size(), oracles.size(), growOne, reporter, snapshot);
        for(const auto& counted : slotCounters)
        {
            counted.addTo(corpus);
        }

        // Only the combinations that got a share were searched, and a small need leaves most
        // without one. A round that added no point but spent a combination (its search proved
        // saturated or capped) has not shown the others empty: the next splits the need over
        // those still open. Every round adds a point or spends one, so this ends.
        if(supplied() <= before && spentCount() == spentBefore)
        {
            break;
        }
    }

    // The served edges, from every answer the engine gave: the memo holds all each walk reached,
    // and anchored draws were asked outside it.
    for(size_t index = 0; index < corpus.combinations.size() && !numericWindow.empty(); ++index)
    {
        auto& result = corpus.combinations[index];
        const auto dimensions = corpus.numericParameters.size();
        std::vector<const Shape*> low(dimensions, nullptr);
        std::vector<const Shape*> high(dimensions, nullptr);
        std::vector<Shape> anchoredShapes;
        anchoredShapes.reserve(result.problems.size());
        for(const auto& point : result.problems)
        {
            anchoredShapes.push_back(detail::shapeOf(point, corpus.numericParameters));
        }
        const auto consider = [&](const Shape& shape) {
            for(size_t d = 0; d < dimensions; ++d)
            {
                if(low[d] == nullptr || shape[d] < (*low[d])[d]
                   || (shape[d] == (*low[d])[d] && shape < *low[d]))
                {
                    low[d] = &shape;
                }
                if(high[d] == nullptr || shape[d] > (*high[d])[d]
                   || (shape[d] == (*high[d])[d] && shape < *high[d]))
                {
                    high[d] = &shape;
                }
            }
        };
        for(const auto& [shape, verdict] : answered[index])
        {
            if(verdict)
            {
                consider(shape);
            }
        }
        for(const auto& shape : anchoredShapes)
        {
            consider(shape);
        }
        if(dimensions == 0 || low.front() == nullptr)
        {
            continue;
        }
        const auto pointOf = [&](const Shape& shape) {
            auto point = result.categorical;
            for(size_t d = 0; d < dimensions; ++d)
            {
                point[corpus.numericParameters[d]] = shape[d];
            }
            return point;
        };
        result.lowest.reserve(dimensions);
        result.highest.reserve(dimensions);
        for(size_t d = 0; d < dimensions; ++d)
        {
            result.lowest.push_back(pointOf(*low[d]));
            result.highest.push_back(pointOf(*high[d]));
        }
    }

    if(request.corpusTarget > 0 && supplied() < request.corpusTarget)
    {
        const auto total = supplied();
        corpus.shortfall.push_back(std::to_string(total) + " of "
                                   + std::to_string(request.corpusTarget) + " problems requested");
        for(size_t index = 0; index < corpus.combinations.size(); ++index)
        {
            const auto& result = corpus.combinations[index];
            if(result.problems.empty() && heldFound[index] == 0)
            {
                continue;
            }
            const auto who = detail::describe(result.categorical) + ": "
                             + std::to_string(result.problems.size()) + " new problems ("
                             + std::to_string(heldFound[index]) + " more already held), ";
            if(result.searchCapped)
            {
                corpus.shortfall.push_back(
                    who + "search stopped at its budget limit ("
                    + std::to_string(searches[index].oracleBudget)
                    + " oracle calls) while still finding new points -- more exist; raise "
                      "--budget");
            }
            else if(result.saturated)
            {
                corpus.shortfall.push_back(
                    who + "saturated: " + std::to_string(result.stats.distinct)
                    + " distinct served points observed, and doubling the search found no more");
            }
            else
            {
                corpus.shortfall.push_back(who
                                           + "grown, but its new points repeated ones it "
                                             "already held");
            }
        }
    }

    for(auto& reached : heldPoints)
    {
        for(auto& entry : reached)
        {
            corpus.heldReached.push_back(std::move(entry.second));
        }
    }
    return corpus;
}

/// The same search on one thread, every combination asking @p admits.
inline ProblemCorpus exploreProblemSpace(const OperationMetadata& metadata,
                                         const ExplorationRequest& request,
                                         const ProblemOracle& admits,
                                         const ProblemOracle& held = {})
{
    return exploreProblemSpace(metadata, request, std::vector<ProblemOracle>{admits}, held);
}

} // namespace hipdnn_corpus_gen
