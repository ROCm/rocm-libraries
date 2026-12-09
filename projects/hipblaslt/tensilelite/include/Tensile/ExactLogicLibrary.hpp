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

#include <algorithm>
#include <atomic>
#include <optional>
#include <set>

#include <Tensile/AMDGPU.hpp>
#include <Tensile/ContractionProblemPredicates.hpp>
#include <Tensile/Debug.hpp>
#include <Tensile/PredicateDebugger.hpp>
#include <Tensile/Predicates.hpp>
#include <Tensile/SolutionLibrary.hpp>

#include <tensilelitehost/export.h>

namespace TensileLite
{
    /**
 * \addtogroup SolutionLibrary
 * @{
 */
    template <typename MyProblem, typename MySolution>
    using LibraryEntry = std::shared_ptr<SolutionLibrary<MyProblem, MySolution>>;
    template <typename MyProblem, typename MySolution, typename MyPredicate>
    using LibraryRow = std::pair<MyPredicate, LibraryEntry<MyProblem, MySolution>>;

    /**
 * Represents a set of sub-libraries, each with associated predicates. It
 * should be placed in order of best to worst solutions. We assume the best
 * solution is the first one where we match the predicates.
 *
 * Examples: Picking solutions written for a particular GPU, solutions that
 * assume that a particular size is a multiple of something, etc.
 */
    template <typename MyProblem, typename MySolution, typename MyPredicate>
    struct ExactLogicLibrary : public SolutionLibrary<MyProblem, MySolution>
    {
        using Row = LibraryRow<MyProblem, MySolution, MyPredicate>;
        std::vector<Row>          rows;

        ExactLogicLibrary() = default;
        ExactLogicLibrary(std::initializer_list<Row> init)
            : rows(init)
        {
        }

        ExactLogicLibrary(std::vector<Row> const& init)
            : rows(init)
        {
        }

        /**
         * The matching tag of a solution a row returns, or none for a row that
         * is not a matching table, such as a hardware row.
         *
         * @param row The row the solution came from.
         * @return The tag, or std::nullopt.
         * @throws Nothing.
         */
        static std::optional<typename MySolution::MatchingTag> rowTag(Row const& row)
        {
            using Tag  = typename MySolution::MatchingTag;
            auto value = row.first.value.get();
            if(dynamic_cast<Predicates::Contraction::EqualityMatching*>(value))
                return Tag::Equal;
            if(dynamic_cast<Predicates::Contraction::GridBasedMatching*>(value))
                return Tag::GridBased;
            if(dynamic_cast<Predicates::Contraction::MeshBasedMatching*>(value))
                return Tag::MeshBased;
            if(dynamic_cast<Predicates::Contraction::RangeMatching*>(value))
                return Tag::Range;
            if(dynamic_cast<Predicates::Contraction::FreeSizeMatching*>(value))
                return Tag::FreeSize;
            if(dynamic_cast<Predicates::Contraction::PredictionMatching*>(value))
                return Tag::Prediction;
            return std::nullopt;
        }

        /**
         * Record how this row matched a solution in the query's
         * QueryMatchScope, for hipblaslt_ext::matmulIsTuned(), which opens the
         * scope around its query.
         *
         * The solution's own tag is shared by every query that returns it,
         * including through the ExternalUID stubs of other files, so a
         * concurrent or cached query would read another query's answer there.
         * It is written only for the debug log that prints it.
         *
         * @param problem  The query's problem.
         * @param row      The row the solution came from.
         * @param solution The solution, or null.
         * @return Nothing.
         * @throws Nothing beyond allocation failure.
         */
        static void tagResult(MyProblem const&                   problem,
                              Row const&                         row,
                              std::shared_ptr<MySolution> const& solution)
        {
            if(!solution)
                return;
            auto tag = rowTag(row);
            if(!tag)
                return;
            recordQueryMatch(problem, solution->index, *tag);
            if(Debug::Instance().printPropertyEvaluation())
                solution->tag = *tag;
        }

        virtual std::shared_ptr<MySolution> getSolutionByIndex(MyProblem const& problem,
                                                               Hardware const&  hardware,
                                                               const int index) const override
        {
            std::shared_ptr<MySolution> rv;
            const bool                  streamK = Debug::Instance().useExperimentalSelection() == 2;

            for(auto const& row : rows)
            {
                if(row.first.value->type() == "ExperimentalStreamK" && !streamK)
                    continue;

                if(row.first(problem, hardware))
                {
                    rv = row.second->getSolutionByIndex(problem, hardware, index);
                    if(rv)
                        return rv;
                }
            }

            return rv;
        }

        virtual std::shared_ptr<MySolution> findBestSolution(MyProblem const& problem,
                                                             Hardware const&  hardware,
                                                             double*          fitness
                                                             = nullptr) const override
        {
            std::shared_ptr<MySolution> fallbackRv;
            const bool                  streamK = Debug::Instance().useExperimentalSelection() == 2;
            const bool predictionOnly           = Debug::Instance().usePredictionLibrary();

            // Return exact match immediately; otherwise keep first successful fallback.
            for(auto const& row : rows)
            {
                if(row.first.value->type() == "ExperimentalStreamK" && !streamK)
                    continue;

                // TENSILE_PREDICTION_LIB drops the mesh, whatever TENSILE_USE_MESHBASED says.
                if(predictionOnly && row.first.value->type() == "MeshBasedMatching")
                    continue;

                if(!row.first(problem, hardware))
                    continue;

                if(!row.first.isFallbackMatch(hardware))
                {
                    auto rv = row.second->findBestSolution(problem, hardware, fitness);
                    tagResult(problem, row, rv);

                    if(rv)
                    {
                        if(Debug::Instance().printDeviceSelection())
                        {
                            std::cout << "  Solution found (exact): " << rv->name()
                                      << " [MatchingTag: " << rv->matchingTag() << "]" << std::endl;
                        }
                        return rv;
                    }
                }
                else if(!fallbackRv)
                {
                    fallbackRv = row.second->findBestSolution(problem, hardware, fitness);
                    tagResult(problem, row, fallbackRv);
                }
            }

            if(fallbackRv && Debug::Instance().printDeviceSelection())
            {
                std::cout << "  Solution found (fallback): " << fallbackRv->name()
                          << " [MatchingTag: " << fallbackRv->matchingTag() << "]" << std::endl;
            }

            return fallbackRv;
        }

    public:

        virtual SolutionSet<MySolution>
            findAllSolutions(MyProblem const&          problem,
                             Hardware const&           hardware,
                             SolutionLibrarySearchType searchType
                             = SolutionLibrarySearchType::DEFAULT) const override
        {
            SolutionSet<MySolution> rv;
            const bool              debug   = Debug::Instance().printPropertyEvaluation();
            const bool              streamK = Debug::Instance().useExperimentalSelection() == 2;
            const bool              skipRankingLibs = skipsRankingLibraries(searchType);

            auto amdGPU             = static_cast<AMDGPU const*>(&hardware);
            bool isStandardCUDevice = amdGPU->isStandardCU();

            const bool meshbasedLib = Debug::Instance().useMeshBasedLibrary();

            for(auto const& row : rows)
            {
                // The caller asked for a no-ranking search, so skip GridBased and
                // Prediction: it has already collected those candidates itself.
                // But if this is a non-standard-CU GPU, we still need to search all
                // for CU-Fallback solutions, so the skip does not apply there.
                if(skipRankingLibs && isStandardCUDevice)
                {
                    if(isRankingMatchingLibrary(row.first.value->type()))
                        continue;
                }

                if(row.first.value->type() == "ExperimentalStreamK" && !streamK)
                    continue;

                if(!meshbasedLib && row.first.value->type() == "MeshBasedMatching")
                    continue;

                if(row.first.value->type() == "AMDGPU" && !row.first(problem, hardware))
                    continue;

                auto rowSolutions = row.second->findAllSolutions(problem, hardware, searchType);

                // hipblaslt_ext::matmulIsTuned() -> rocblaslt_matmul_is_tuned() needs this Equal test
                if(dynamic_cast<Predicates::Contraction::EqualityMatching*>(row.first.value.get()))
                {
                    for(auto& sol : rowSolutions)
                        sol->tag = MySolution::MatchingTag::Equal;
                }
                // except for Equal, we test others only when debug mode.
                else if(debug)
                {
                    if(dynamic_cast<Predicates::Contraction::GridBasedMatching*>(
                           row.first.value.get()))
                    {
                        for(auto& sol : rowSolutions)
                            sol->tag = MySolution::MatchingTag::GridBased;
                    }
                    else if(dynamic_cast<Predicates::Contraction::MeshBasedMatching*>(
                                row.first.value.get()))
                    {
                        for(auto& sol : rowSolutions)
                            sol->tag = MySolution::MatchingTag::MeshBased;
                    }
                    else if(dynamic_cast<Predicates::Contraction::RangeMatching*>(
                                row.first.value.get()))
                    {
                        for(auto& sol : rowSolutions)
                            sol->tag = MySolution::MatchingTag::Range;
                    }
                    else if(dynamic_cast<Predicates::Contraction::FreeSizeMatching*>(
                                row.first.value.get()))
                    {
                        for(auto& sol : rowSolutions)
                            sol->tag = MySolution::MatchingTag::FreeSize;
                    }
                    else if(dynamic_cast<Predicates::Contraction::PredictionMatching*>(
                                row.first.value.get()))
                    {
                        for(auto& sol : rowSolutions)
                            sol->tag = MySolution::MatchingTag::Prediction;
                    }
                    // TODO- Experimental?
                }

                rv.insert(rowSolutions.begin(), rowSolutions.end());
            }

            return rv;
        }

        virtual SolutionSet<MySolution>
            findAllSolutionsGroupedGemm(std::vector<MyProblem> const& problems,
                                        Hardware const&               hardware,
                                        SolutionLibrarySearchType     searchType
                                        = SolutionLibrarySearchType::DEFAULT) const override
        {
            SolutionSet<MySolution> rv;

            for(auto const& row : rows)
            {
                if(row.first.value->type() == "AMDGPU" && !row.first(problems[0], hardware))
                    continue;

                auto rowSolutions
                    = row.second->findAllSolutionsGroupedGemm(problems, hardware, searchType);
                rv.insert(rowSolutions.begin(), rowSolutions.end());
            }

            return rv;
        }

        virtual std::string description() const override
        {
            return concatenate(this->type(), " library (", rows.size(), " rows)");
        }

        virtual SolutionVector<MySolution> findTopSolutions(MyProblem const& problem,
                                                            Hardware const&  hardware,
                                                            int numSolutions) const override
        {
            SolutionVector<MySolution> rv, solutions;
            const bool                 streamK = Debug::Instance().useExperimentalSelection() == 2;

            const auto forceDynamic = Debug::Instance().streamK5ForceMode();
            const bool effectiveDynamic =
                (forceDynamic == 1) ||
                (forceDynamic != 0 && problem.getParams().streamKTileSchedulingMode() != 0);
            const bool                 predictionOnly = Debug::Instance().usePredictionLibrary();
            const bool                 predictionLib  = predictionOnly || effectiveDynamic;

            // The mesh supplies at most one kernel per request, even when several mesh rows
            // match; the libraries after it fill the rest of the list.
            bool meshSupplied = false;

            for(auto const& row : rows)
            {
                if(row.first.value->type() == "ExperimentalStreamK" && !streamK)
                    continue;

                if(predictionLib
                   && ((row.first.value->type() == "EqualityMatching")
                       || (row.first.value->type() == "RangeMatching")))
                    continue;

                // TENSILE_PREDICTION_LIB also drops the mesh from lists, whatever
                // TENSILE_USE_MESHBASED says.
                const bool mesh = row.first.value->type() == "MeshBasedMatching";
                if(mesh && (meshSupplied || predictionOnly))
                    continue;

                if(row.first(problem, hardware))
                {
                    auto fetch = [&](int count) {
                        return queryWithMatchesApart(problem, [&] {
                            return row.second->findTopSolutions(problem, hardware, count);
                        });
                    };
                    if(mesh)
                    {
                        auto [found, matches] = fetch(1);
                        solutions             = std::move(found);
                        if(solutions.size() > 1)
                            solutions.resize(1);
                        if(!solutions.empty())
                            meshSupplied = true;
                        appendDistinct(rv, solutions, numSolutions, &problem, &row, matches);
                    }
                    else
                    {
                        fillFromRow(rv, numSolutions, &problem, &row, fetch);
                    }
                    if(static_cast<int>(rv.size()) >= numSolutions)
                        return rv;
                }
            }

            return rv;
        }

        virtual SolutionVector<MySolution>
            findTopSolutionsGroupedGemm(std::vector<MyProblem> const& problems,
                                        Hardware const&               hardware,
                                        int                           numSolutions) const override
        {
            SolutionVector<MySolution> rv;

            for(auto const& row : rows)
            {
                if(row.first(problems[0], hardware))
                {
                    fillFromRow(rv, numSolutions, nullptr, nullptr, [&](int count) {
                        return std::make_pair(
                            row.second->findTopSolutionsGroupedGemm(problems, hardware, count),
                            QueryMatches<MyProblem>{});
                    });
                    if(static_cast<int>(rv.size()) >= numSolutions)
                        return rv;
                }
            }

            return rv;
        }

    private:
        /**
         * Fill `rv` from one row up to `numSolutions`. The row is asked for the
         * missing count first, and for `numSolutions` only when some of its
         * results were ones `rv` already had, so that it can fill the rest.
         *
         * @param rv           The results so far.
         * @param numSolutions How many results the caller wants.
         * @param problem      The query's problem, to record how each
         *                     appended solution matched; null to record none.
         * @param row          The row the solutions come from; null to record
         *                     none.
         * @param fetch        Returns the row's best `count` solutions for
         *                     `fetch(count)`, with what its library recorded
         *                     about how it matched them.
         * @return Nothing.
         * @throws Whatever `fetch` throws.
         */
        template <typename Fetch>
        static void fillFromRow(SolutionVector<MySolution>& rv,
                                int                         numSolutions,
                                MyProblem const*            problem,
                                Row const*                  row,
                                Fetch const&                fetch)
        {
            const int missing = numSolutions - static_cast<int>(rv.size());
            if(missing <= 0)
                return;
            auto const [solutions, matches] = fetch(missing);
            if(appendDistinct(rv, solutions, numSolutions, problem, row, matches))
                return;
            if(static_cast<int>(solutions.size()) >= missing)
            {
                auto const [all, allMatches] = fetch(numSolutions);
                appendDistinct(rv, all, numSolutions, problem, row, allMatches);
            }
        }

        /**
         * Append the solutions of one row that `rv` does not have yet, until it
         * holds `numSolutions`. Two rows can return the same solution, as an
         * ExternalUID stub row and a ranking row naming its target can, and a
         * caller that asks for two solutions wants two.
         *
         * @param rv           The results so far.
         * @param solutions    The row's results, best first.
         * @param numSolutions How many results the caller wants.
         * @param problem      The query's problem, to record how each
         *                     appended solution matched; null to record none.
         * @param row          The row the solutions come from; null to record
         *                     none.
         * @param rowMatches   How the row's library matched its results. Only
         *                     the records of the results appended here are
         *                     kept, so a row cannot retag a result that an
         *                     earlier row supplied.
         * @return True once `rv` holds `numSolutions`.
         * @throws Nothing beyond allocation failure.
         */
        static bool appendDistinct(SolutionVector<MySolution>&       rv,
                                   SolutionVector<MySolution> const& solutions,
                                   int                               numSolutions,
                                   MyProblem const*                  problem,
                                   Row const*                        row,
                                   QueryMatches<MyProblem> const&    rowMatches)
        {
            for(auto const& solution : solutions)
            {
                if(static_cast<int>(rv.size()) >= numSolutions)
                    break;
                if(!solution)
                    continue;
                const bool seen = std::any_of(rv.begin(), rv.end(), [&](auto const& kept) {
                    return kept->index == solution->index;
                });
                if(seen)
                    continue;
                if(problem)
                    for(auto const& [index, tag] : rowMatches)
                        if(index == solution->index)
                            recordQueryMatch(*problem, index, tag);
                if(problem && row)
                    tagResult(*problem, *row, solution);
                rv.push_back(solution);
            }
            return static_cast<int>(rv.size()) >= numSolutions;
        }
    };

    struct HardwarePredicate
    {
        std::shared_ptr<Predicates::Predicate<Hardware>> value;

        // The chip IDs this predicate targets, if any. Set by callers that
        // know the chip IDs (e.g. makeHwPred, deserialization). When empty
        // the predicate has no chip-ID constraint and every match is exact.
        std::set<int> targetPciChipIds;

        HardwarePredicate() = default;
        HardwarePredicate(std::shared_ptr<Predicates::Predicate<Hardware>> init,
                          std::optional<int> chipId = std::nullopt)
            : value(init)
        {
            if(chipId)
                targetPciChipIds.insert(chipId.value());
        }

        HardwarePredicate(std::shared_ptr<Predicates::Predicate<Hardware>> init,
                          std::set<int>                                 chipIds)
            : value(init)
            , targetPciChipIds(chipIds)
        {
        }

        template <typename Any>
        bool operator()(Any const& problem, Hardware const& hardware) const
        {
            bool debug = Debug::Instance().printDeviceSelection();
            bool rv    = (*value)(hardware);

            if(debug)
            {
                PredicateDebugger::printHeader(std::cout, "ExactLogic: Hardware");
                value->debugEval(hardware, std::cout);
                PredicateDebugger::printFooter(std::cout, rv);
            }

            return rv;
        }

        // A match is a fallback when the predicate targets a specific chip ID
        // and the GPU's chip ID is different (operator() already confirmed
        // compatibility via ChipIdRegistry::canUseSolution).
        bool isFallbackMatch(Hardware const& hardware) const
        {
            if(targetPciChipIds.empty())
                return false;

            auto gpuChipId = hardware.pciChipId();
            if(!gpuChipId)
                return false;

            return targetPciChipIds.count(gpuChipId.value()) == 0;
        }
    };

    template <typename MyProblem, typename MySolution>
    struct HardwareSelectionLibrary
        : public ExactLogicLibrary<MyProblem, MySolution, HardwarePredicate>
    {
        using Base = ExactLogicLibrary<MyProblem, MySolution, HardwarePredicate>;

        HardwareSelectionLibrary() = default;
        HardwareSelectionLibrary(std::initializer_list<typename Base::Row> init)
            : Base(init)
        {
        }

        HardwareSelectionLibrary(std::vector<typename Base::Row> const& init)
            : Base(init)
        {
        }

        static std::string Type()
        {
            return "Hardware";
        }
        virtual std::string type() const override
        {
            return Type();
        }
    };

    template <typename MyProblem>
    struct ProblemPredicate
    {
        std::shared_ptr<Predicates::Predicate<MyProblem>> value;

        ProblemPredicate() = default;
        ProblemPredicate(std::shared_ptr<Predicates::Predicate<MyProblem>> init)
            : value(init)
        {
        }

        bool operator()(MyProblem const& problem, Hardware const& hardware) const
        {
            bool debug = Debug::Instance().printPredicateEvaluation();
            bool rv    = (*value)(problem);

            if(debug)
            {
                PredicateDebugger::printHeader(std::cout, "ExactLogic: Problem");
                value->debugEval(problem, std::cout);
                PredicateDebugger::printFooter(std::cout, rv);
            }

            return rv;
        }

        // Problem predicates never involve hardware fallback.
        bool isFallbackMatch(Hardware const&) const
        {
            return false;
        }
    };

    template <typename MyProblem, typename MySolution>
    struct ProblemSelectionLibrary
        : public ExactLogicLibrary<MyProblem, MySolution, ProblemPredicate<MyProblem>>
    {
        using Base = ExactLogicLibrary<MyProblem, MySolution, ProblemPredicate<MyProblem>>;

        ProblemSelectionLibrary() = default;
        ProblemSelectionLibrary(std::initializer_list<typename Base::Row> init)
            : Base(init)
        {
        }

        ProblemSelectionLibrary(std::vector<typename Base::Row> const& init)
            : Base(init)
        {
        }

        static std::string Type()
        {
            return "Problem";
        }
        virtual std::string type() const
        {
            return Type();
        }
    };

    /**
 * @}
 */

} // namespace TensileLite
