/*******************************************************************************
 *
 * MIT License
 *
 * Copyright (C) 2022-2024 Advanced Micro Devices, Inc. All rights reserved.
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

#include <Tensile/MasterSolutionLibrary.hpp>

#include "ProgramOptions.hpp"

#include <functional>
#include <vector>
#include <map>
#include <queue>

#include "RunListener.hpp"
#include <origami/simulator/tensilelite/formocast_simulator.hpp>

namespace TensileLite
{
    namespace Client
    {
        /**
 * Not an iterator by the traditional definition but I can't think of a better
 * name
 */
        class ClientProblemFactory;

        class SolutionIterator : public RunListener
        {
        public:
            // --split-devices: a solution must be valid for every device's slice.
            void setSplit(ClientProblemFactory const* split)
            {
                m_split = split;
            }

            static std::shared_ptr<SolutionIterator>
                Default(std::shared_ptr<MasterSolutionLibrary<ContractionProblemGemm>> library,
                        std::shared_ptr<Hardware>                                      hardware,
                        po::variables_map const&                                       args);

            virtual bool needMoreBenchmarkRuns() const override
            {
                return false;
            }
            virtual void preBenchmarkRun() override {}
            virtual void postBenchmarkRun() override {}

            virtual bool needMoreRunsInSolution() const override
            {
                return false;
            }

            virtual size_t numWarmupRuns() override
            {
                return 0;
            }
            virtual void setNumWarmupRuns(size_t count) override {}
            virtual void preWarmup() override {}
            virtual void postWarmup(TimingEvents const& startEvents,
                                    TimingEvents const& stopEvents) override
            {
            }
            virtual void validateWarmups(std::vector<size_t> const& slots,
                                         TimingEvents const&        startEvents,
                                         TimingEvents const&        stopEvents) override
            {
            }

            virtual size_t numSyncs() override
            {
                return 0;
            }
            virtual void setNumSyncs(size_t count) override {}
            virtual void preSyncs() override {}
            virtual void postSyncs() override {}

            virtual size_t numEnqueuesPerSync() override
            {
                return 0;
            }
            virtual void setNumEnqueuesPerSync(size_t count) override {}
            virtual void preEnqueues() override {}
            virtual void postEnqueues(TimingEvents const& startEvents,
                                      TimingEvents const& stopEvents) override
            {
            }
            virtual void validateEnqueues(std::vector<size_t> const& slots,
                                          TimingEvents const&        startEvents,
                                          TimingEvents const&        stopEvents) override
            {
            }

            virtual void finalizeReport() override {}

            virtual int error() const override
            {
                return 0;
            }

            virtual bool                                 moreSolutionsInProblem() const = 0;
            virtual std::shared_ptr<ContractionSolution> getSolution()                  = 0;
            virtual bool                                 runCurrentSolution();

            virtual void preProblem(ContractionProblem* const problem) override;

        protected:
            SolutionIterator(std::shared_ptr<MasterSolutionLibrary<ContractionProblemGemm>> library,
                             std::shared_ptr<Hardware> hardware,
                             bool                      printWinnerOnly,
                             bool                      printRejectedPredicates);

            virtual bool checkSolution(ContractionSolution&    solution,
                                       ContractionProblemGemm& problem,
                                       bool                    isReportValid=true);
            virtual bool checkSolution(ContractionSolution& solution);

            ClientProblemFactory const* m_split = nullptr;

            std::shared_ptr<MasterSolutionLibrary<ContractionProblemGemm>> m_library;
            std::shared_ptr<Hardware>                                      m_hardware;
            ContractionProblem*                                            m_problem;
            bool                                                           m_printWinnerOnly;
            // Log the predicate evaluation (debugEval) of rejected solutions at
            // Verbose. Off by default: debugEval re-evaluates and formats every
            // predicate of each rejected solution.
            bool                                                           m_printRejectedPredicates;
        };

        class AllSolutionsIterator : public SolutionIterator
        {
        public:
            using RunCriteria = std::vector<std::function<bool(
                ContractionProblemGemm const&, Hardware const&, ContractionSolution const&)>>;

            static RunCriteria CreateCriteria(
                std::shared_ptr<MasterSolutionLibrary<ContractionProblemGemm>> library,
                std::shared_ptr<Hardware>                                      hardware,
                po::variables_map const&                                       args);

            AllSolutionsIterator(
                std::shared_ptr<MasterSolutionLibrary<ContractionProblemGemm>> library,
                std::shared_ptr<Hardware>                                      hardware,
                double                                                         predictionThreshold,
                int                                                            firstSolutionIdx,
                int                                                            numSolutions,
                bool                                                           printWinnerOnly,
                bool                                                           printRejectedPredicates,
                RunCriteria runCriteria = RunCriteria());

            virtual void preProblem(ContractionProblem* const problem) override;
            virtual void postProblem() override;

            virtual void preSolution(ContractionSolution* const solution) override;
            virtual void postSolution() override;

            virtual bool                                 moreSolutionsInProblem() const override;
            virtual std::shared_ptr<ContractionSolution> getSolution() override;
            virtual bool                                 runCurrentSolution() override;

        private:
            std::vector<std::shared_ptr<ContractionSolution>> m_solutions;
            std::queue<std::pair<int,double>>                 m_qSolutionIdx;
            std::unordered_map<int,double>                    m_hitrate;
            std::unordered_map<int,origami::Formocast::PredictedPerformance> m_predPerf;

            double m_predictionThreshold;
            double m_currentPrediction = 0.0;
            // Set by preProblem: the solutions of the current problem are ranked by
            // predicted performance (m_qSolutionIdx) rather than run in index order.
            bool m_ranked = false;

            int m_firstSolutionIdx;
            int m_lastSolutionIdx;

            int m_currentSolutionIdx;
            int m_currentIdx = 0;

            RunCriteria m_runCriteria;
        };

        class BestSolutionIterator : public SolutionIterator
        {
        public:
            BestSolutionIterator(
                std::shared_ptr<MasterSolutionLibrary<ContractionProblemGemm>> library,
                std::shared_ptr<Hardware>                                      hardware,
                bool                                                           printWinnerOnly,
                bool                                                           printRejectedPredicates);

            virtual void preProblem(ContractionProblem* const problem) override;
            virtual void postProblem() override;

            virtual void preSolution(ContractionSolution* const solution) override;
            virtual void postSolution() override;

            virtual bool                                 moreSolutionsInProblem() const override;
            virtual std::shared_ptr<ContractionSolution> getSolution() override;

        private:
            std::shared_ptr<ContractionSolution> m_currentSolution;
            bool                                 m_usedCurrentSolution = false;
        };

        class TopSolutionIterator : public SolutionIterator
        {
        public:
            /// requireSelectedSolution: a problem for which the library selects no
            /// solution is counted as an error (error() != 0, so the client exits
            /// non-zero) and skipped, instead of falling back to library solution 0.
            TopSolutionIterator(
                std::shared_ptr<MasterSolutionLibrary<ContractionProblemGemm>> library,
                std::shared_ptr<Hardware>                                      hardware,
                double                                                         predictionThreshold,
                int                                                            numSolutions,
                bool                                                           requireSelectedSolution,
                bool                                                           printWinnerOnly,
                bool                                                           printRejectedPredicates);

            virtual void preProblem(ContractionProblem* const problem) override;
            virtual void postProblem() override;

            virtual void preSolution(ContractionSolution* const solution) override;
            virtual void postSolution() override;

            virtual int error() const override;

            virtual bool                                 moreSolutionsInProblem() const override;
            virtual std::shared_ptr<ContractionSolution> getSolution() override;

        private:
            std::vector<std::shared_ptr<ContractionSolution>> m_solutions;
            std::queue<std::pair<int,double>>                 m_qSolutionIdx;
            std::unordered_map<int,double>                    m_hitrate;
            std::unordered_map<int,origami::Formocast::PredictedPerformance> m_predPerf;

            int                                               m_numSolutions       = 1;
            int                                               m_currentSolutionIdx = 0;
            double                                            m_predictionThreshold;
            double                                            m_currentPrediction = 0.0;
            // Set by preProblem: the solutions of the current problem are ranked by
            // predicted performance (m_qSolutionIdx) rather than run in selection order.
            bool                                              m_ranked = false;
            bool                                              m_requireSelectedSolution  = false;
            int                                               m_problemsWithoutSelection = 0;
        };
    } // namespace Client
} // namespace TensileLite
