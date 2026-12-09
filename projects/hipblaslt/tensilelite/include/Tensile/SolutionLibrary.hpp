/*******************************************************************************
 *
 * MIT License
 *
 * Copyright (C) 2022-2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 *
 *******************************************************************************/

#pragma once

#include <memory>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include <Tensile/Task.hpp>
#include <Tensile/Tensile.hpp>
#include <Tensile/Utils.hpp>

#include <tensilelitehost/export.h>

namespace TensileLite
{
    /**
 * \ingroup Tensile
 * \defgroup SolutionLibrary Solution Library Classes
 *
 * \copydoc TensileLite::SolutionLibrary
 */

    template <typename Tag>
    class QueryMatchScope;

    /**
     * The innermost QueryMatchScope open on this thread for a tag type.
     *
     * Defined only in tensilelite-host, for each problem type's
     * QueryMatchTag, so a library that opens a scope, such as hipBLASLt,
     * shares the slot that tensilelite-host's queries record into.
     *
     * @tparam Tag The matching tag type.
     * @return The slot; null when no scope is open.
     * @throws Nothing.
     */
    template <typename Tag>
    TENSILELITEHOST_EXPORT QueryMatchScope<Tag>*& innermostQueryMatchScope();

    /**
     * How the queries made while it is open matched the solutions they
     * returned, by solution index. A query records into the innermost scope
     * open on its own thread, so two queries never share a record, even when
     * they share a problem. With no scope open, nothing is recorded.
     *
     * @tparam Tag The matching tag type, a problem type's QueryMatchTag.
     */
    template <typename Tag>
    class QueryMatchScope
    {
    public:
        QueryMatchScope()
            : m_outer(innermostQueryMatchScope<Tag>())
        {
            innermostQueryMatchScope<Tag>() = this;
        }

        ~QueryMatchScope()
        {
            innermostQueryMatchScope<Tag>() = m_outer;
        }

        QueryMatchScope(QueryMatchScope const&)            = delete;
        QueryMatchScope& operator=(QueryMatchScope const&) = delete;

        /** The innermost scope open on this thread, or null. */
        static QueryMatchScope* current()
        {
            return innermostQueryMatchScope<Tag>();
        }

        void clear()
        {
            m_matches.clear();
        }

        /** Record how the solution at `index` matched, replacing an earlier record of it. */
        void record(int index, Tag tag)
        {
            for(auto& match : m_matches)
                if(match.first == index)
                {
                    match.second = tag;
                    return;
                }
            m_matches.emplace_back(index, tag);
        }

        std::optional<Tag> matchOf(int index) const
        {
            for(auto const& match : m_matches)
                if(match.first == index)
                    return match.second;
            return std::nullopt;
        }

        std::vector<std::pair<int, Tag>> const& matches() const
        {
            return m_matches;
        }

    private:
        QueryMatchScope*                 m_outer;
        std::vector<std::pair<int, Tag>> m_matches;
    };

    /** A problem type whose queries record how they matched, such as ContractionProblemGemm. */
    template <typename MyProblem>
    concept KeepsQueryMatches = requires { typename MyProblem::QueryMatchTag; };

    /**
     * Start a query's match record, in the scope open on this thread, for a
     * problem type that keeps one; do nothing for any other.
     *
     * @param problem The query's problem.
     * @return Nothing.
     * @throws Nothing.
     */
    template <typename MyProblem>
    void clearQueryMatches(MyProblem const& problem)
    {
        if constexpr(KeepsQueryMatches<MyProblem>)
            if(auto* scope = QueryMatchScope<typename MyProblem::QueryMatchTag>::current())
                scope->clear();
    }

    /**
     * Record how a query matched the solution at `index`, in the scope open on
     * this thread, for a problem type that keeps one; do nothing for any other.
     *
     * @param problem The query's problem.
     * @param index   The solution's index.
     * @param tag     How a row matched it.
     * @return Nothing.
     * @throws Nothing beyond allocation failure.
     */
    template <typename MyProblem, typename Tag>
    void recordQueryMatch(MyProblem const& problem, int index, Tag tag)
    {
        if constexpr(KeepsQueryMatches<MyProblem>)
            if(auto* scope = QueryMatchScope<typename MyProblem::QueryMatchTag>::current())
                scope->record(index, tag);
    }

    /**
     * The matches recorded in the scope open on this thread, for a problem
     * type that keeps them; empty for any other or with no scope open.
     *
     * @param problem The query's problem.
     * @return A copy of the matches.
     * @throws Nothing beyond allocation failure.
     */
    template <typename MyProblem>
    auto queryMatchesOf(MyProblem const& problem)
    {
        if constexpr(KeepsQueryMatches<MyProblem>)
        {
            using Tag        = typename MyProblem::QueryMatchTag;
            auto const* open = QueryMatchScope<Tag>::current();
            return open ? open->matches() : std::vector<std::pair<int, Tag>>{};
        }
        else
            return std::vector<std::pair<int, int>>{};
    }

    template <typename MyProblem>
    using QueryMatches = decltype(queryMatchesOf(std::declval<MyProblem const&>()));

    /**
     * Record saved matches again, for a cached result that skips the query
     * that recorded them.
     *
     * @param problem The query's problem.
     * @param matches What queryMatchesOf returned for the query that filled
     *                the cache.
     * @return Nothing.
     * @throws Nothing beyond allocation failure.
     */
    template <typename MyProblem>
    void replayQueryMatches(MyProblem const& problem, QueryMatches<MyProblem> const& matches)
    {
        for(auto const& [index, tag] : matches)
            recordQueryMatch(problem, index, tag);
    }

    /**
     * Run a query with what it matched recorded apart from the scope open on
     * this thread, so a caller can keep the records of only the results it
     * keeps.
     *
     * @param problem The query's problem.
     * @param query   Runs the query and returns its result.
     * @return The query's result and its matches; no matches when nothing
     *         would record them.
     * @throws Whatever `query` throws.
     */
    template <typename MyProblem, typename Query>
    auto queryWithMatchesApart(MyProblem const& problem, Query const& query)
        -> std::pair<decltype(query()), QueryMatches<MyProblem>>
    {
        if constexpr(KeepsQueryMatches<MyProblem>)
        {
            if(QueryMatchScope<typename MyProblem::QueryMatchTag>::current())
            {
                QueryMatchScope<typename MyProblem::QueryMatchTag> apart;
                auto result = query();
                return {std::move(result), apart.matches()};
            }
        }
        return {query(), {}};
    }

    /**
     * Run a query in a scope of its own, so what it matched is collected
     * whether or not the caller opened a scope, as a cache that keeps the
     * matches with a result needs.
     *
     * @param problem The query's problem.
     * @param query   Runs the query and returns its result.
     * @return The query's result and its matches; no matches for a problem
     *         type that keeps none.
     * @throws Whatever `query` throws.
     */
    template <typename MyProblem, typename Query>
    auto queryCollectingMatches(MyProblem const& problem, Query const& query)
        -> std::pair<decltype(query()), QueryMatches<MyProblem>>
    {
        if constexpr(KeepsQueryMatches<MyProblem>)
        {
            QueryMatchScope<typename MyProblem::QueryMatchTag> own;
            auto                                               result = query();
            return {std::move(result), own.matches()};
        }
        else
            return {query(), {}};
    }

    enum class SolutionLibrarySearchType
    {
        DEFAULT        = 1,
        GEMM_TYPE_ONLY = 2,
        HARDWARE_ONLY  = 3,
        // Same filtering as GEMM_TYPE_ONLY, but ExactLogicLibrary::findAllSolutions
        // additionally skips the ranking (GridBasedMatching / PredictionMatching)
        // rows on a standard-CU device. The heuristic fallback uses it because it
        // has already collected those candidates and does not want to re-rank them.
        // Everywhere else this must behave exactly like GEMM_TYPE_ONLY, which is
        // what isGemmTypeOnlySearch() below is for.
        GEMM_TYPE_ONLY_NO_RANKING = 4,
        COUNT                     = 5
    };

    /**
 * True for every search type whose software filter is "same GEMM type", i.e.
 * GEMM_TYPE_ONLY and its no-ranking variant. Use this instead of comparing
 * against GEMM_TYPE_ONLY directly.
 */
    inline bool isGemmTypeOnlySearch(SolutionLibrarySearchType searchType)
    {
        return searchType == SolutionLibrarySearchType::GEMM_TYPE_ONLY
               || searchType == SolutionLibrarySearchType::GEMM_TYPE_ONLY_NO_RANKING;
    }

    /**
 * True when the caller asked ExactLogicLibrary to skip the ranking matching
 * libraries (GridBasedMatching / PredictionMatching).
 */
    inline bool skipsRankingLibraries(SolutionLibrarySearchType searchType)
    {
        return searchType == SolutionLibrarySearchType::GEMM_TYPE_ONLY_NO_RANKING;
    }

    /**
 * The matching-library predicate types that rank solutions for a specific
 * problem size. skipsRankingLibraries() excludes exactly these rows.
 */
    inline bool isRankingMatchingLibrary(std::string const& predicateType)
    {
        return predicateType == "GridBasedMatching" || predicateType == "MeshBasedMatching"
               || predicateType == "PredictionMatching";
    }

    template <typename MySolution, typename MyProblem>
    inline bool isGemmTypeSame(const MySolution& solutions, const MyProblem& problem)
    {
        if(solutions.problemType.transA == problem.transA()
           && solutions.problemType.transB == problem.transB()
           && solutions.problemType.aType == problem.a().dataType()
           && solutions.problemType.bType == problem.b().dataType()
           && solutions.problemType.cType == problem.c().dataType()
           && solutions.problemType.dType == problem.d().dataType()
           && solutions.problemType.computeType == problem.computeType()
           && solutions.problemType.groupedGemm == problem.groupedGemm()
           && solutions.problemType.mxBlockA == problem.mxBlockA()
           && solutions.problemType.mxBlockB == problem.mxBlockB()
           && solutions.problemType.mxBlockFreeA == problem.mxBlockFreeA()
           && solutions.problemType.mxBlockFreeB == problem.mxBlockFreeB()
           && solutions.problemType.fusedA2A == problem.fusedA2A())
            return true;
        return false;
    }

    /**
     * The fields isGemmTypeSame compares, as one key: two problems have the
     * same key exactly when every solution is of the GEMM type of both or of
     * neither.
     *
     * @param problem The problem.
     * @return The key.
     * @throws Nothing beyond allocation failure.
     */
    template <typename MyProblem>
    std::string gemmTypeKey(const MyProblem& problem)
    {
        return concatenate(problem.transA(),
                           ',',
                           problem.transB(),
                           ',',
                           static_cast<int>(problem.a().dataType()),
                           ',',
                           static_cast<int>(problem.b().dataType()),
                           ',',
                           static_cast<int>(problem.c().dataType()),
                           ',',
                           static_cast<int>(problem.d().dataType()),
                           ',',
                           static_cast<int>(problem.computeType()),
                           ',',
                           problem.groupedGemm(),
                           ',',
                           problem.mxBlockA(),
                           ',',
                           problem.mxBlockB(),
                           ',',
                           problem.mxBlockFreeA(),
                           ',',
                           problem.mxBlockFreeB(),
                           ',',
                           static_cast<int>(problem.fusedA2A()));
    }

    template <typename MySolution, typename MyProblem>
    inline bool softwarePredicate(const SolutionLibrarySearchType& searchType,
                                  Task&                            task,
                                  Hardware const&                  hardware,
                                  const MySolution&                solutions,
                                  const MyProblem&                 problem)
    {
        switch(searchType)
        {
        case SolutionLibrarySearchType::DEFAULT:
            // streamKDynamicQueueSupported() excludes StreamK dynamic-queue /
            // work-stealing solutions (SK4 and the dynamic sub-path of SK5) on
            // devices whose XCD count is not a power of two, warning the user
            // once. This is reject-and-continue: selection falls through to
            // another (SK3-static / non-StreamK) solution for the GEMM.
            // uniformSummationOrderSupported() is the same kind of filter:
            // under USO it admits only kernels this problem can launch
            // (Synchronizer allocation is the remaining solve()-only clause).
            // Sites that gained this conjunction with the per-tile split mapping
            // reach it through selectionPredicate(), which with USO off falls back
            // to the narrower problemPredicate && taskPredicate it subsumes.
            return (*solutions.problemPredicate)(problem) && (*solutions.taskPredicate)(task)
                   && solutions.streamKDynamicQueueSupported(problem, hardware)
                   && solutions.uniformSummationOrderSupported(problem, hardware)
                   && solutions.deviceScalarAlphaSupported(problem);
            break;
        case SolutionLibrarySearchType::GEMM_TYPE_ONLY:
        case SolutionLibrarySearchType::GEMM_TYPE_ONLY_NO_RANKING:
            return isGemmTypeSame(solutions, problem);
            break;
        case SolutionLibrarySearchType::HARDWARE_ONLY:
            return true;
            break;
        default:
            break;
        }
        return false;
    }

    // With USO off this applies only problemPredicate && taskPredicate &&
    // hardwarePredicate, plus the independent device-scalar capability check.
    // With USO on, softwarePredicate() adds
    // streamKDynamicQueueSupported() and uniformSummationOrderSupported(), both
    // live filters on that arm. hardwarePredicate keeps each arm's original
    // position -- last off, first on -- because taskPredicate can warn via
    // requiredWorkspaceSize(), so short-circuit order is user-visible.
    template <typename MySolution, typename MyProblem>
    inline bool selectionPredicate(Task&             task,
                                   Hardware const&   hardware,
                                   const MySolution& solution,
                                   const MyProblem&  problem)
    {
        if(problem.getParams().uniformSummationOrder() != 0)
            return (*solution.hardwarePredicate)(hardware)
                   && softwarePredicate(
                       SolutionLibrarySearchType::DEFAULT, task, hardware, solution, problem);

        return (*solution.problemPredicate)(problem) && (*solution.taskPredicate)(task)
               && (*solution.hardwarePredicate)(hardware)
               && solution.deviceScalarAlphaSupported(problem);
    }

    template <typename MySolution>
    using SolutionSet = std::set<std::shared_ptr<MySolution>>;
    template <typename MySolution>
    using SolutionVector = std::vector<std::shared_ptr<MySolution>>;

    /**
 * \ingroup SolutionLibrary
 *
 * @brief Abstract base class for Library objects that can provide a
 * mapping from `Problem` and `Hardware` objects to Solution objects.
 *
 * A complete SolutionLibrary is a tree of objects which each handles a
 * single aspect of selecting a solution for a given problem. Each node in
 * the tree will handle an aspect such as:
 * - Compatibility with a particular model of GPU
 * - Selecting kernels that solve a particular type of problem (transpose,
 *   data type, etc.)
 * - Selecting the fastest kernel based on benchmark results or other logic
 * - Ensuring that a problem is compatible with any assumptions made by a
 *   particular kernel (e.g. size or stride requirements)
 *
 * A particular complete library might look like:
 * - Master library which manages serialization
 *   - GPU selection
 *     - Problem type selection
 *        - Predicated logic for specific sizes
 *          - Matching library based on benchmarks
 *            - Individual kernels
 *
 */
    template <typename MyProblem, typename MySolution = typename MyProblem::Solution>
    struct TENSILELITEHOST_EXPORT SolutionLibrary
    {
        virtual ~SolutionLibrary() = default;

        /**
   * Returns the single `Solution` object that best solves this
   * particular `problem` on this particular piece of `hardware`.
   *
   * May return `nullptr` if no such object exists.
   */
        virtual std::shared_ptr<MySolution> getSolutionByIndex(MyProblem const& problem,
                                                               Hardware const&  hardware,
                                                               const int        index) const
            = 0;

        virtual std::shared_ptr<MySolution> getSolutionByIndex(const int index) const
        {
            throw std::runtime_error("[getSolutionByIndex] You should not reach here.");
            return std::shared_ptr<MySolution>();
        }

        virtual std::shared_ptr<MySolution> getSolutionByIndex(Hardware const&  hardware, const int index) const
        {
            throw std::runtime_error("[getSolutionByIndex] You should not reach here.");
            return std::shared_ptr<MySolution>();
        }

        virtual std::shared_ptr<MySolution> findBestSolution(MyProblem const& problem,
                                                             Hardware const&  hardware,
                                                             double* fitness = nullptr) const
            = 0;

        virtual std::shared_ptr<MySolution> findBestSolution(std::vector<MyProblem> const& problems,
                                                             Hardware const&               hardware,
                                                             double* fitness = nullptr) const
        {
            return std::shared_ptr<MySolution>();
        }

        /**
   * Returns all `Solution` objects that are capable of correctly solving this
   * `problem` on this `hardware`.
   *
   * May return an empty set if no such object exists.
   */
        virtual SolutionSet<MySolution> findAllSolutions(MyProblem const&          problem,
                                                         Hardware const&           hardware,
                                                         SolutionLibrarySearchType searchType
                                                         = SolutionLibrarySearchType::DEFAULT) const
            = 0;

        virtual SolutionSet<MySolution>
            findAllSolutionsGroupedGemm(std::vector<MyProblem> const& problems,
                                        Hardware const&               hardware,
                                        SolutionLibrarySearchType     searchType
                                        = SolutionLibrarySearchType::DEFAULT) const
            = 0;

        virtual std::string type() const        = 0;
        virtual std::string description() const = 0;

        /**
   * Returns the multiple `Solution` object that best solves this
   * particular `problem` on this particular piece of `hardware`.
   *
   * May return `nullptr` if no such object exists.
   *
   * Fewer than `numSolutions` solutions means the library has nothing more for
   * this problem. A library may return more than `numSolutions`: CachingLibrary
   * returns its whole cached list once it holds at least that many.
   */
        virtual SolutionVector<MySolution> findTopSolutions(MyProblem const& problem,
                                                            Hardware const&  hardware,
                                                            int              numSolutions) const
        {
            return SolutionVector<MySolution>();
        }

        virtual SolutionVector<MySolution>
            findTopSolutionsGroupedGemm(std::vector<MyProblem> const& problems,
                                        Hardware const&               hardware,
                                        int                           numSolutions) const
        {
            return SolutionVector<MySolution>();
        }

        // Get the library filename for debug output (if available)
        virtual std::string getLibraryFileName() const
        {
            return "";
        }
    };

} // namespace TensileLite
