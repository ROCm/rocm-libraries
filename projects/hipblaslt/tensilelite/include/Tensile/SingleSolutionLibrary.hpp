/*******************************************************************************
 *
 * MIT License
 *
 * Copyright (C) 2022-2025 Advanced Micro Devices, Inc. All rights reserved.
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

#include <Tensile/Debug.hpp>
#include <Tensile/ExternalSolutionResolver.hpp>
#include <Tensile/PredicateDebugger.hpp>
#include <Tensile/SolutionBlobCache.hpp>
#include <Tensile/SolutionLibrary.hpp>
#include <Tensile/Utils.hpp>

#include <tensilelitehost/export.h>

namespace TensileLite
{
    /**
 * \ingroup SolutionLibrary
 *
 * Leaf of the tree. Represents a single `Solution` object. Can eliminate
 * itself from consideration based on restrictions of that particular
 * `Solution`.
 */
    template <typename MyProblem, typename MySolution>
    struct SingleSolutionLibrary : public SolutionLibrary<MyProblem, MySolution>
    {
        static std::string Type()
        {
            return "Single";
        }
        std::string type() const override
        {
            return Type();
        }
        std::string description() const override
        {
            std::string rv = type();
            if(solution != nullptr)
            {
                rv += ": ";
                rv += solution->name();
            }
            else if(m_external)
            {
                rv += concatenate(" (index ", m_index, ", external index ", m_targetIndex, ")");
            }
            else if(m_cache)
            {
                // Deliberately does not resolve: this is called from debug
                // printing on selection paths, and forcing a parse just to
                // build a log line would defeat lazy loading.
                rv += concatenate(" (index ", m_index, ", unresolved)");
            }
            else
            {
                rv += " (nullptr)";
            }

            return rv;
        }

        std::shared_ptr<MySolution> solution;

        SingleSolutionLibrary() = default;
        SingleSolutionLibrary(std::shared_ptr<MySolution> s)
            : solution(s)
        {
        }

        /// Lazy form: remembers which solution it stands for and asks the cache
        /// for it when a query actually needs it.
        SingleSolutionLibrary(int index, std::shared_ptr<SolutionBlobCache<MySolution>> cache)
            : m_index(index)
            , m_cache(std::move(cache))
        {
        }

        /// External form: an ExternalUID stub of the file, which runs the
        /// solution at `targetIndex` of the architecture's library. The target
        /// was built for other hardware, a 75a0 solution named by a 75a3
        /// library for instance, so its own hardware predicate is not checked;
        /// the predicates above this leaf have already chosen the hardware.
        SingleSolutionLibrary(int                                                   stubIndex,
                              int                                                   targetIndex,
                              std::shared_ptr<ExternalSolutionResolver<MySolution>> external)
            : m_index(stubIndex)
            , m_targetIndex(targetIndex)
            , m_external(std::move(external))
        {
        }

        /// The index the library file names for this leaf, without resolving a
        /// lazy leaf: the stub index for an external leaf. -1 if it names none.
        int solutionIndex() const
        {
            return solution ? solution->index : m_index;
        }

        /// The blob cache a lazy leaf resolves through, or nullptr for an eager
        /// or empty leaf.
        SolutionBlobCache<MySolution> const* blobCache() const
        {
            return solution ? nullptr : m_cache.get();
        }

        virtual std::shared_ptr<MySolution> getSolutionByIndex(MyProblem const& problem,
                                                               Hardware const&  hardware,
                                                               const int index) const override
        {
            if(m_external)
            {
                if(m_targetIndex != index)
                    return std::shared_ptr<MySolution>();
                return resolved();
            }

            // Compare before resolving. A tree walk looking for one index would
            // otherwise parse every leaf it passes.
            if(m_cache)
            {
                if(m_index != index)
                    return std::shared_ptr<MySolution>();
                return resolved();
            }

            if(solution && solution->index == index)
            {
                return solution;
            }
            return std::shared_ptr<MySolution>();
        }

        virtual std::shared_ptr<MySolution> findBestSolution(MyProblem const& problem,
                                                             Hardware const&  hardware,
                                                             double*          fitness
                                                             = nullptr) const override
        {
            bool debug = Debug::Instance().printPredicateEvaluation();

            auto solution = resolved();
            if(solution)
            {
                Task task(hardware, problem, *(solution));
                if(debug)
                {
                    PredicateDebugger::printHeader(std::cout, "Single: " + solution->name());
                    solution->hardwarePredicate->debugEval(hardware, std::cout);
                    solution->problemPredicate->debugEval(problem, std::cout);
                    solution->taskPredicate->debugEval(task, std::cout);
                }

                bool hwMatch = hardwareMatches(*solution, hardware);
                bool swMatch = softwarePredicate(
                    SolutionLibrarySearchType::DEFAULT, task, hardware, (*solution), problem);

                if(debug)
                    PredicateDebugger::printFooter(std::cout, hwMatch && swMatch);

                if(hwMatch && swMatch)
                    return solution;
            }
            else if(debug)
            {
                std::cout << " (empty library)";
            }

            return std::shared_ptr<MySolution>();
        }

        virtual std::shared_ptr<MySolution> findBestSolution(std::vector<MyProblem> const& problems,
                                                             Hardware const&               hardware,
                                                             double*                       fitness
                                                             = nullptr) const override
        {
            bool debug = Debug::Instance().printPredicateEvaluation();

            auto solution = resolved();
            if(solution && !solution->deviceScalarAlphaSupported(problems))
                return {};
            if(solution)
            {
                if(debug)
                {
                    PredicateDebugger::printHeader(std::cout, "Single (Grouped): " + solution->name());
                    solution->hardwarePredicate->debugEval(hardware, std::cout);
                    for(size_t idx = 0; idx < problems.size(); idx++)
                    {
                        auto problem = problems[idx];
                        Task task(hardware, problem, *(solution));
                        solution->problemPredicate->debugEval(problem, std::cout);
                        solution->taskPredicate->debugEval(task, std::cout);
                    }
                }

                if(!hardwareMatches(*solution, hardware))
                {
                    if(debug)
                        PredicateDebugger::printFooter(std::cout, false);
                    return std::shared_ptr<MySolution>();
                }

                // Workspace sizing throws for clustered StreamK on grouped GEMM.
                // Reject the solution so that throw cannot abort the search.
                if(solution->usesStreamKSpatialCluster())
                {
                    if(debug)
                        PredicateDebugger::printFooter(std::cout, false);
                    return std::shared_ptr<MySolution>();
                }

                size_t ws = (*solution).requiredWorkspaceSizeGroupedGemm(problems, hardware);

                for(size_t idx = 0; idx < problems.size(); idx++)
                {
                    auto problem = problems[idx];
                    Task task(hardware, problem, *(solution));
                    problem.setWorkspaceSizeGroupedGemm(ws);
                    problem.setGroupedGemmCount(problems.size());
                    // With uniform summation order off, the filter stays
                    // problemPredicate && taskPredicate. setGroupedGemm(true) is load-bearing for
                    // uniformSummationOrderSupported(), but it also re-aims GroupedGemmEqual /
                    // SynchronizerSizeCheck / LeadingFree1SizesGreaterOrEqual on this local
                    // problem copy, so it stays behind the USO check with softwarePredicate().
                    bool swMatch;
                    if(problem.getParams().uniformSummationOrder() != 0)
                    {
                        problem.setGroupedGemm(true);
                        swMatch = softwarePredicate(SolutionLibrarySearchType::DEFAULT,
                                                    task,
                                                    hardware,
                                                    (*solution),
                                                    problem);
                    }
                    else
                    {
                        swMatch = (*solution->problemPredicate)(problem)
                                  && (*solution->taskPredicate)(task);
                    }
                    if(!swMatch)
                    {
                        if(debug)
                            PredicateDebugger::printFooter(std::cout, false);
                        return std::shared_ptr<MySolution>();
                    }
                }

                solution->ensureRequiredHostWorkspaceSize(problems[0], hardware);

                if(debug)
                    PredicateDebugger::printFooter(std::cout, true);
                return solution;
            }
            else if(debug)
            {
                std::cout << " (empty library)" << std::endl;
            }

            return std::shared_ptr<MySolution>();
        }

        virtual SolutionSet<MySolution>
            findAllSolutions(MyProblem const&          problem,
                             Hardware const&           hardware,
                             SolutionLibrarySearchType searchType
                             = SolutionLibrarySearchType::DEFAULT) const override
        {
            bool debug = Debug::Instance().printPredicateEvaluation();

            auto solution    = resolved();
            bool useSolution = false;
            if(solution)
            {
                Task task(hardware, problem, (*solution));
                if(debug)
                {
                    PredicateDebugger::printHeader(std::cout, "Single: " + solution->name());
                    solution->hardwarePredicate->debugEval(hardware, std::cout);
                    if(searchType == SolutionLibrarySearchType::DEFAULT)
                    {
                        solution->problemPredicate->debugEval(problem, std::cout);
                        solution->taskPredicate->debugEval(task, std::cout);
                    }
                }

                if(hardwareMatches(*solution, hardware)
                   && softwarePredicate(searchType, task, hardware, (*solution), problem))
                    useSolution = true;

                if(debug)
                    PredicateDebugger::printFooter(std::cout, useSolution);
            }
            else if(debug)
            {
                std::cout << " (empty library)" << std::endl;
            }

            if(useSolution)
                return SolutionSet<MySolution>({solution});

            return SolutionSet<MySolution>();
        }

        virtual SolutionSet<MySolution>
            findAllSolutionsGroupedGemm(std::vector<MyProblem> const& problems,
                                        Hardware const&               hardware,
                                        SolutionLibrarySearchType     searchType
                                        = SolutionLibrarySearchType::DEFAULT) const override
        {
            bool debug = Debug::Instance().printPredicateEvaluation();

            auto solution    = resolved();
            if(solution && searchType == SolutionLibrarySearchType::DEFAULT
               && !solution->deviceScalarAlphaSupported(problems))
                return {};
            bool useSolution = false;
            if(solution)
            {
                if(debug)
                    PredicateDebugger::printHeader(std::cout, "Single (Grouped): " + solution->name());

                if(hardwareMatches(*solution, hardware))
                    useSolution = true;

                // Same rejection as findBestSolution(): do not size workspace for a
                // clustered StreamK solution, which throws on grouped GEMM.
                // DEFAULT search sizes workspace even when the hardware predicate
                // failed, so this has to win over that call.
                if(solution->usesStreamKSpatialCluster())
                    useSolution = false;
                else if(searchType == SolutionLibrarySearchType::DEFAULT)
                {
                    size_t ws = (*solution).requiredWorkspaceSizeGroupedGemm(problems, hardware);

                    for(size_t idx = 0; idx < problems.size(); idx++)
                    {
                        auto problem = problems[idx];
                        Task task(hardware, problem, (*solution));
                        problem.setWorkspaceSizeGroupedGemm(ws);
                        problem.setGroupedGemmCount(problems.size());
                        // See findBestSolution(): setGroupedGemm(true) and the
                        // softwarePredicate() widening stay behind the USO check, so with USO off
                        // this stays the problemPredicate && taskPredicate filter.
                        bool swMatch;
                        if(problem.getParams().uniformSummationOrder() != 0)
                        {
                            problem.setGroupedGemm(true);
                            swMatch
                                = softwarePredicate(searchType, task, hardware, (*solution), problem);
                        }
                        else
                        {
                            swMatch = (*solution->problemPredicate)(problem)
                                      && (*solution->taskPredicate)(task);
                        }
                        if(!swMatch)
                            useSolution = false;
                    }
                }
                else if(isGemmTypeOnlySearch(searchType))
                {
                    if(!isGemmTypeSame((*solution), problems[0]))
                        useSolution = false;
                }

                if(debug)
                {
                    solution->hardwarePredicate->debugEval(hardware, std::cout);
                    if(searchType == SolutionLibrarySearchType::DEFAULT)
                        for(size_t idx = 0; idx < problems.size(); idx++)
                        {
                            auto problem = problems[idx];
                            Task task(hardware, problem, (*solution));
                            solution->problemPredicate->debugEval(problem, std::cout);
                            solution->taskPredicate->debugEval(task, std::cout);
                        }
                    PredicateDebugger::printFooter(std::cout, useSolution);
                }
            }
            else if(debug)
            {
                std::cout << " (empty library)" << std::endl;
            }

            if(useSolution)
            {
                solution->ensureRequiredHostWorkspaceSize(problems[0], hardware);
                return SolutionSet<MySolution>({solution});
            }

            return SolutionSet<MySolution>();
        }

    private:
        /// The solution this leaf stands for, parsing it from the blob on first
        /// use when the library was loaded in indexed form.
        ///
        /// Deliberately does not memoize into `solution`: several matching table
        /// rows can wrap the same index, and concurrent queries would then race
        /// writing that shared_ptr. The cache is already the memo, and its hit
        /// path is a lookup under a shared lock.
        std::shared_ptr<MySolution> resolved() const
        {
            if(m_external)
            {
                auto target = m_external->get(m_targetIndex);
                if(!target && Debug::Instance().printDataInit())
                    std::cout << "ExternalUID stub index " << m_index << ": target index "
                              << m_targetIndex << " does not resolve, so the stub matches nothing"
                              << std::endl;
                return target;
            }

            if(solution || !m_cache)
                return solution;

            return m_cache->get(m_index);
        }

        // A stub is reached only through predicates that chose `hardware`, so
        // the master records that its target may run there.
        bool hardwareMatches(MySolution const& s, Hardware const& hardware) const
        {
            if(!m_external)
                return (*s.hardwarePredicate)(hardware);
            m_external->noteReached(m_targetIndex, hardware);
            return true;
        }

        int                                                   m_index       = -1;
        int                                                   m_targetIndex = -1;
        std::shared_ptr<SolutionBlobCache<MySolution>>        m_cache;
        std::shared_ptr<ExternalSolutionResolver<MySolution>> m_external;
    };
} // namespace TensileLite
