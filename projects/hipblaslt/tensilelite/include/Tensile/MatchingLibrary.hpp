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

#include <atomic>
#include <memory>
#include <mutex>
#include <set>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include <Tensile/PropertyMatching.hpp>
#include <Tensile/SingleSolutionLibrary.hpp>

#include <tensilelitehost/export.h>

namespace TensileLite
{
    /**
     * \ingroup SolutionLibrary
     *
     * Uses a distance function to select solutions based on benchmarks.
     * Benchmarks are performed to determine the optimal solution at a number of
     * specific sizes. At runtime, we find the benchmarked size that is closest
     * to the size asked for.
     */
    template <typename MyProblem, typename MySolution = typename MyProblem::Solution>
    struct ProblemMatchingLibrary : public SolutionLibrary<MyProblem, MySolution>
    {
        using Element = std::shared_ptr<SolutionLibrary<MyProblem, MySolution>>;
        using Table   = Matching::MatchingTable<MyProblem, Element, std::shared_ptr<MySolution>>;
        std::shared_ptr<Table>    table;

        static std::string Type()
        {
            return "Matching";
        }
        virtual std::string type() const override
        {
            return Type();
        }
        virtual std::string description() const override
        {
            if(table == nullptr)
                return concatenate(type(), ", table: nullptr");
            else
                return concatenate(type(), ": ", table->description());
        }

        virtual std::shared_ptr<MySolution> getSolutionByIndex(MyProblem const& problem,
                                                               Hardware const&  hardware,
                                                               const int index) const override
        {
            typename Table::Transform transform
                = [&](Element library) -> std::shared_ptr<MySolution> {
                return library->getSolutionByIndex(problem, hardware, index);
            };
            double                      fitness;
            std::shared_ptr<MySolution> solution;
            std::tie(solution, fitness) = table->findBestMatch(problem, transform);
            return solution;
        }

        virtual std::shared_ptr<MySolution> findBestSolution(MyProblem const& problem,
                                                             Hardware const&  hardware,
                                                             double*          fitness
                                                             = nullptr) const override
        {
            typename Table::Transform transform
                = [&](Element library) -> std::shared_ptr<MySolution> {
                return library->findBestSolution(problem, hardware);
            };

            double localFitness = std::numeric_limits<double>::max();
            fitness             = (fitness) ? fitness : &localFitness;
            std::shared_ptr<MySolution> solution;
            std::tie(solution, *fitness) = table->findBestMatch(problem, transform);
            return solution;
        }

        virtual SolutionSet<MySolution>
            findAllSolutions(MyProblem const&          problem,
                             Hardware const&           hardware,
                             SolutionLibrarySearchType searchType
                             = SolutionLibrarySearchType::DEFAULT) const override
        {
            SolutionSet<MySolution> rv;

            auto search = [&](std::vector<Element> const& rows) {
                for(auto const& row : rows)
                {
                    auto rowSolutions = row->findAllSolutions(problem, hardware, searchType);
                    rv.insert(rowSolutions.begin(), rowSolutions.end());
                }
            };

            if(searchType == SolutionLibrarySearchType::DEFAULT)
                search(table->matchesInOrder(problem));
            else
                search(*sizeIndependentRows());

            return rv;
        }

        virtual SolutionSet<MySolution>
            findAllSolutionsGroupedGemm(std::vector<MyProblem> const& problems,
                                        Hardware const&               hardware,
                                        SolutionLibrarySearchType     searchType
                                        = SolutionLibrarySearchType::DEFAULT) const override
        {
            SolutionSet<MySolution> rv;

            auto search = [&](std::vector<Element> const& rows) {
                for(auto const& row : rows)
                {
                    auto rowSolutions
                        = row->findAllSolutionsGroupedGemm(problems, hardware, searchType);
                    rv.insert(rowSolutions.begin(), rowSolutions.end());
                }
            };

            if(searchType == SolutionLibrarySearchType::DEFAULT)
                search(table->matchesInOrder(problems[0]));
            else
                search(*sizeIndependentRows());

            return rv;
        }

        virtual SolutionVector<MySolution> findTopSolutions(MyProblem const& problem,
                                                            Hardware const&  hardware,
                                                            int numSolutions) const override
        {
            typename Table::Transform transform
                = [&](Element library) -> std::shared_ptr<MySolution> {
                return library->findBestSolution(problem, hardware);
            };
            SolutionVector<MySolution> solutions
                = table->findTopMatch(problem, transform, numSolutions);

            if(Debug::Instance().printLibraryLogicIndex())
            {
                if(!solutions.empty()) {
                    std::cout << "Library logic index of top solutions: ";
                    for (auto &rv : solutions)
                        std::cout << rv->libraryLogicIndex << ", ";
                    std::cout << std::endl;
                }
                else
                    std::cout << "No solution found" << std::endl;
            }

            return solutions;
        }

        virtual RouteYield routeYield(unsigned) const override
        {
            return table && table->exactKeysOnly() ? RouteYield::ExactKeys : RouteYield::Some;
        }

        /// Whether the table returns only exact key matches and holds none for
        /// the problem; never while findTopSolutions or the key would print.
        /// Reads the problem's key before any predicate above has accepted the
        /// problem (MatchingTable::lacksKey states what that requires).
        virtual bool returnsNothing(MyProblem const& problem, unsigned) const override
        {
            if(!table || !table->exactKeysOnly())
                return false;
            Debug const& settings = Debug::Instance();
            if(settings.printLibraryLogicIndex() || settings.printPropertyEvaluation())
                return false;
            return table->lacksKey(problem);
        }

        virtual SolutionVector<MySolution>
            findTopSolutionsGroupedGemm(std::vector<MyProblem> const& problems,
                                        Hardware const&               hardware,
                                        int                           numSolutions) const override
        {
            typename Table::Transform transform
                = [&](Element library) -> std::shared_ptr<MySolution> {
                return library->findBestSolution(problems, hardware);
            };
            SolutionVector<MySolution> solutions
                = table->findTopMatch(problems[0], transform, numSolutions);
            return solutions;
        }

    private:
        struct SizeIndependentRows
        {
            SizeIndependentRows() = default;
            SizeIndependentRows(SizeIndependentRows const&) {}
            SizeIndependentRows& operator=(SizeIndependentRows const&)
            {
                builtFor.reset();
                rows.reset();
                return *this;
            }
            SizeIndependentRows(SizeIndependentRows&& other) noexcept
            {
                other.builtFor.reset();
                other.rows.reset();
            }
            SizeIndependentRows& operator=(SizeIndependentRows&& other) noexcept
            {
                builtFor.reset();
                rows.reset();
                other.builtFor.reset();
                other.rows.reset();
                return *this;
            }

            std::mutex                                  mutex;
            std::weak_ptr<Table>                        builtFor;
            std::shared_ptr<std::vector<Element> const> rows;
        };

        /// The table's rows for a search that ignores the problem size, keeping one
        /// SingleSolutionLibrary per resolved solution target (solution pointer for
        /// eager leaves, or (blobCache, index) for lazy leaves, without resolving
        /// lazy blobs). A table lists a solution at every size it won, often as a
        /// separate leaf per entry. Built on first use, because the table does not
        /// change after loading. Grouped searches rely on
        /// ensureRequiredHostWorkspaceSize() keeping the first value it stores, so one
        /// search per solution gives the same host workspace size as one per entry.
        std::shared_ptr<std::vector<Element> const> sizeIndependentRows() const
        {
            std::lock_guard<std::mutex> lock(m_sizeIndependentRows.mutex);
            auto                        builtFor = m_sizeIndependentRows.builtFor.lock();
            if(!builtFor || builtFor != table)
            {
                using Single    = SingleSolutionLibrary<MyProblem, MySolution>;
                using BlobCache = SolutionBlobCache<MySolution>;
                auto rows       = std::make_shared<std::vector<Element>>();
                std::unordered_set<MySolution const*>                         seenSolutions;
                std::unordered_map<BlobCache const*, std::unordered_set<int>> seenLazy;
                BlobCache const*                                              lastCache = nullptr;
                std::unordered_set<int>* lastCacheIndices                               = nullptr;
                for(auto const& row : table->GetAll())
                {
                    auto single = dynamic_cast<Single const*>(row.get());
                    if(!single)
                    {
                        rows->push_back(row);
                    }
                    else if(single->solution)
                    {
                        if(seenSolutions.insert(single->solution.get()).second)
                            rows->push_back(row);
                    }
                    else if(auto const* cache = single->blobCache())
                    {
                        if(cache != lastCache)
                        {
                            lastCache        = cache;
                            lastCacheIndices = &seenLazy[cache];
                        }
                        if(lastCacheIndices->insert(single->solutionIndex()).second)
                            rows->push_back(row);
                    }
                    else
                    {
                        rows->push_back(row);
                    }
                }
                m_sizeIndependentRows.rows     = std::move(rows);
                m_sizeIndependentRows.builtFor = table;
            }
            return m_sizeIndependentRows.rows;
        }

        mutable SizeIndependentRows m_sizeIndependentRows;
    };
} // namespace TensileLite
