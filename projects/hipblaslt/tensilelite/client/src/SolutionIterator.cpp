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

#include "SolutionIterator.hpp"

#include "ClientProblemFactory.hpp"

#include "ResultReporter.hpp"
#include "TimingInstrumentation.hpp"
#include <Tensile/Debug.hpp>
#include <Tensile/hip/HipHardware.hpp>
#include <Tensile/UtilsOrigami.hpp>

#include <origami/simulator/tensilelite/formocast_simulator.hpp>

namespace TensileLite
{
    namespace Client
    {
        std::shared_ptr<SolutionIterator> SolutionIterator::Default(
            std::shared_ptr<MasterSolutionLibrary<ContractionProblemGemm>> library,
            std::shared_ptr<Hardware>                                      hardware,
            po::variables_map const&                                       args)
        {
            bool   bestSolution            = args["best-solution"].as<bool>();
            int    gridbasedTopSols        = Debug::Instance().getGridbasedTopSols();
            bool   printWinnerOnly         = args["PrintWinnersOnly"].as<bool>();
            double predictionThreshold     = args["prediction-threshold"].as<double>();
            bool   printRejectedPredicates = args["print-rejected-predicates"].as<bool>();
            bool   requireSelectedSolution = args["require-selected-solution"].as<bool>();

            if(bestSolution)
            {
                return std::make_shared<TopSolutionIterator>(library,
                                                             hardware,
                                                             predictionThreshold,
                                                             gridbasedTopSols,
                                                             requireSelectedSolution,
                                                             printWinnerOnly,
                                                             printRejectedPredicates);
            }
            else
            {
                int firstSolutionIdx = args["solution-start-idx"].as<int>();
                int numSolutions     = args["num-solutions"].as<int>();

                return std::make_shared<AllSolutionsIterator>(
                    library,
                    hardware,
                    predictionThreshold,
                    firstSolutionIdx,
                    numSolutions,
                    printWinnerOnly,
                    printRejectedPredicates,
                    AllSolutionsIterator::CreateCriteria(library, hardware, args));
            }
        }

        SolutionIterator::SolutionIterator(
            std::shared_ptr<MasterSolutionLibrary<ContractionProblemGemm>> library,
            std::shared_ptr<Hardware>                                      hardware,
            bool                                                           printWinnerOnly,
            bool                                                           printRejectedPredicates)
            : m_library(library)
            , m_hardware(hardware)
            , m_printWinnerOnly(printWinnerOnly)
            , m_printRejectedPredicates(printRejectedPredicates)
        {
        }

        void SolutionIterator::preProblem(ContractionProblem* const problem)
        {
            m_problem = problem;
        }

        bool SolutionIterator::checkSolution(ContractionSolution&    solution,
                                             ContractionProblemGemm& problem,
                                             bool                    isReportValid)
        {
            // A target that an ExternalUID stub of a file selected for this device
            // names runs here although its own predicate is for other hardware,
            // such as another CU count, as the library's selection allows.
            if(!(*solution.hardwarePredicate)(*m_hardware)
               && !(m_library
                    && m_library->externalTargetApplies(problem, *m_hardware, solution.index)))
            {
                if(isReportValid)
                    m_reporter->report(ResultKey::Validation, "WRONG_HARDWARE");
                if(m_printRejectedPredicates && m_reporter->logAtLevel(LogLevel::Verbose))
                {
                    std::ostringstream msg;
                    solution.hardwarePredicate->debugEval(*m_hardware, msg);
                    msg << std::endl;
                    if(isReportValid)
                        m_reporter->log(LogLevel::Verbose, msg.str());
                }

                return false;
            }

            // The all-solutions benchmark path selects kernels by index instead
            // of going through a SolutionLibrary search. Apply the dynamic
            // StreamK topology predicate explicitly so this path has the same
            // support boundary as normal library selection. In particular, a
            // gfx942 MI300A reports six XCDs while these kernels bake eight
            // per-XCD queues; launching one is invalid, but static StreamK and
            // non-StreamK solutions in the same config remain runnable.
            if(!solution.streamKDynamicQueueSupported(problem, *m_hardware))
            {
                if(isReportValid)
                    m_reporter->report(ResultKey::Validation, "UNSUPPORTED_XCD_TOPOLOGY");
                return false;
            }

            // Test if the persistent kernel is eligible for the current hw and solution
            problem.checkPersistentKernelEligibility(solution, *m_hardware);
            Task task(*m_hardware, problem, solution);
            if(!(*solution.problemPredicate)(problem) || !(*solution.taskPredicate)(task))
            {
                if(isReportValid)
                    m_reporter->report(ResultKey::Validation, "DID_NOT_SATISFY_ASSERTS");
                if(m_printRejectedPredicates && m_reporter->logAtLevel(LogLevel::Verbose)
                   && !m_printWinnerOnly)
                {
                    std::ostringstream msg;
                    solution.problemPredicate->debugEval(problem, msg);
                    msg << std::endl;
                    solution.taskPredicate->debugEval(task, msg);
                    msg << std::endl;
                    if(isReportValid)
                        m_reporter->log(LogLevel::Verbose, msg.str());
                }

                return false;
            }

            solution.ensureRequiredHostWorkspaceSize(problem, *m_hardware);
            return true;
        }

        bool SolutionIterator::checkSolution(ContractionSolution& solution)
        {
            if(auto problems = dynamic_cast<ContractionProblemGroupedGemm*>(m_problem))
            {
                for(int idx = 0; idx < problems->gemms.size(); idx++)
                {
                    size_t ws      = solution.requiredWorkspaceSizeGroupedGemm(problems->gemms, *m_hardware);
                    auto&  problem = problems->gemms[idx];
                    problem.setWorkspaceSizeGroupedGemm(ws);
                    problem.setGroupedGemmCount(problems->gemms.size());
                    if(!checkSolution(solution, problem))
                        return false;
                }
            }
            else if(auto problem = dynamic_cast<ContractionProblemGemm*>(m_problem))
            {
                if(m_split != nullptr && m_split->numSlices() > 1)
                {
                    for(size_t d = 0; d < m_split->numSlices(); d++)
                        if(!checkSolution(
                               solution,
                               *dynamic_cast<ContractionProblemGemm*>(
                                   m_split->sliceProblem(m_problem, d))))
                            return false;
                    return true;
                }
                return checkSolution(solution, *problem);
            }
            else
            {
                throw std::runtime_error(
                    "[SolutionIterator] Failed to cast to any ContractionProblem");
            }

            return true;
        }

        static std::string formatFormocastInfo(ContractionSolution* const solution,
                                               std::unordered_map<int,origami::Formocast::PredictedPerformance> predPerfs,
                                               int currentSolutionIdx, double currentPrediction, int currentIdx, int lastSolutionIdx)
        {
            auto predPerf = predPerfs[currentSolutionIdx];
            auto hitrate = predPerf.hitRate;
            auto predPerfStr = concatenate<true>(
                                "perf: ",predPerf.perf," us,",
                                "MT0: ",predPerf.MT0,",",
                                "MT1: ",predPerf.MT1,",",
                                "depthU: ",predPerf.depthU,",",
                                "NumCUs: ",predPerf.NumCUs,",",
                                "WorkGroupMapping: ",predPerf.WorkGroupMapping,",",
                                "CUOccupancy: ",predPerf.CUOccupancy,",",
                                "GlobalSplitU: ",predPerf.GlobalSplitU,",",
                                "LocalSplitU: ",predPerf.LocalSplitU,",",
                                "loopCnt: ",predPerf.loopCnt,",",
                                "init: ",predPerf.init," us,",
                                "preloop: ",predPerf.preloop," us,",
                                "Loop: ",predPerf.loop," us,",
                                "lsu: ",predPerf.lsu," us,",
                                "tail: ",predPerf.tail," us,",
                                "math_overall: ",predPerf.math_overall,",",
                                "mem_overall: ",predPerf.mem_overall,",",
                                "A_loop_hitrate_l1: ",predPerf.memCosts.cache_hits.L1_hit.tile0HitRate,",",
                                "B_loop_hitrate_l1: ",predPerf.memCosts.cache_hits.L1_hit.tile1HitRate,",",
                                "A_loop_hitrate_l2: ",predPerf.memCosts.cache_hits.L2_hit.tile0HitRate,",",
                                "B_loop_hitrate_l2: ",predPerf.memCosts.cache_hits.L2_hit.tile1HitRate,",",
                                "A_loop_hitrate_l3: ",predPerf.memCosts.cache_hits.L3_hit.tile0HitRate,",",
                                "B_loop_hitrate_l3: ",predPerf.memCosts.cache_hits.L3_hit.tile1HitRate,",",
                                "A_request_l1: ",predPerf.memCosts.A_mem_l1_req,",",
                                "B_request_l1: ",predPerf.memCosts.B_mem_l1_req,",",
                                "tcc_ea0_coalscedA: ",predPerf.memCosts.tcc_ea0_coalscedA,",",
                                "tcc_ea0_coalscedB: ",predPerf.memCosts.tcc_ea0_coalscedB,",",
                                "request_l1: ",predPerf.memCosts.mem_l1_req,",",
                                "request_l2: ",predPerf.memCosts.mem_l2_req,",",
                                "request_l3: ",predPerf.memCosts.mem_l3_req,",",
                                "request_hbm: ",predPerf.memCosts.mem_hbm_req,",",
                                "loop_request_l1: ",predPerf.memCosts.mem_loop_l1_req,",",
                                "loop_request_l2: ",predPerf.memCosts.mem_loop_l2_req,",",
                                "loop_request_l3: ",predPerf.memCosts.mem_loop_l3_req,",",
                                "loop_request_hbm: ",predPerf.memCosts.mem_loop_hbm_req,",",
                                "A_MT_request_l1: ",predPerf.memCosts.MT_A_L1_req,",",
                                "B_MT_request_l1: ",predPerf.memCosts.MT_B_L1_req,",",
                                "A_MT_request_l2: ",predPerf.memCosts.MT_A_L2_req,",",
                                "B_MT_request_l2: ",predPerf.memCosts.MT_B_L2_req,",",
                                "A_MT_request_l3: ",predPerf.memCosts.MT_A_L3_req,",",
                                "B_MT_request_l3: ",predPerf.memCosts.MT_B_L3_req,",",
                                "A_MT_request_hbm: ",predPerf.memCosts.MT_A_hbm_req,",",
                                "B_MT_request_hbm: ",predPerf.memCosts.MT_B_hbm_req,",",
                                "store: ",predPerf.store," us,",
                                "gsu: ",predPerf.gsu," us,",
                                "num_tiles: ",predPerf.num_tiles,","
                                "hitrate,", hitrate, ",",
                                currentSolutionIdx,"->", currentPrediction, " us, ", currentIdx, ", ",
                                currentSolutionIdx, "/", lastSolutionIdx
            );
            return predPerfStr;
        }

        static origami::Formocast::ProblemInfo getProblemInfo(ContractionSolution&    solution,
                                                           ContractionProblemGemm& problem)
        {
            origami::Formocast::ProblemInfo problemInfo;
            problemInfo.M = solution.calculateDimensionM(problem);
            problemInfo.N = solution.calculateDimensionN(problem);
            problemInfo.NumBatches = solution.calculateNumBatches(problem);

            problemInfo.K = problem.boundSize(0);
            problemInfo.transA = problem.transA();
            problemInfo.transB = problem.transB();
            problemInfo.bpeA = problem.a().elementBytes();
            problemInfo.bpeB = problem.b().elementBytes();
            problemInfo.bpeD = problem.d().elementBytes();
            problemInfo.bpeCompute = problem.computeTypeElementSize();

            problemInfo.swizzleTensorA = problem.swizzleTensorA();
            problemInfo.swizzleTensorB = problem.swizzleTensorB();

            problemInfo.dataType = datatypeToAnalyticalDatatype(problem.computeInputTypeA());
            return problemInfo;
        }

        static bool isPredictionAvailable(Hardware const& hardware)
        {
            auto const* hipAMDGPU = dynamic_cast<hip::HipAMDGPU const*>(&hardware);
            return hipAMDGPU && hipAMDGPU->analyticalHardware;
        }

        static origami::hardware_t::architecture_t getHardware(Hardware const& hardware)
        {
            hip::HipAMDGPU const* hipAMDGPU = dynamic_cast<hip::HipAMDGPU const*>(&hardware);
            if(!hipAMDGPU || !hipAMDGPU->analyticalHardware)
                throw std::runtime_error(
                    "[SolutionIterator] analyticalHardware is not available for this GPU");
            return hipAMDGPU->analyticalHardware->arch;
        }

        static origami::Formocast::SizeMapping getSizeMapping(ContractionSolution&    solution,
                                                           ContractionProblemGemm& problem,
                                                           Hardware const&         hardware)
        {
            auto sizeMapping = solution.getSizeMapping();
            origami::Formocast::SizeMapping sm;
            
            sm.waveNum = sizeMapping.waveNum;

            sm.macroTile[0] = sizeMapping.macroTile.x;
            sm.macroTile[1] = sizeMapping.macroTile.y;
            sm.matrixInstruction = sizeMapping.matrixInstruction;

            sm.grvwA = sizeMapping.grvwA;
            sm.grvwB = sizeMapping.grvwB;
            sm.gwvwC = sizeMapping.gwvwC;
            sm.gwvwD = sizeMapping.gwvwD;

            sm.depthU             = sizeMapping.depthU;
            sm.globalSplitU       = solution.calculateAutoGSU(problem, &hardware);

            sm.workGroupMapping   = sizeMapping.workGroupMapping;
            sm.globalAccumulation = sizeMapping.globalAccumulation;

            sm.workGroupMappingXCC                    = sizeMapping.workGroupMappingXCC;
            sm.workGroupMappingXCCGroup               = sizeMapping.workGroupMappingXCCGroup;
            sm.globalSplitUCoalesced                  = sizeMapping.globalSplitUCoalesced;
            sm.globalSplitUWorkGroupMappingRoundRobin = sizeMapping.globalSplitUWorkGroupMappingRoundRobin;

            sm.CUOccupancy            = sizeMapping.CUOccupancy;
            sm.PrefetchGlobalRead     = sizeMapping.PrefetchGlobalRead;
            sm.MathClocksUnrolledLoop = sizeMapping.MathClocksUnrolledLoop;

            sm.DirectToVgprA      = sizeMapping.DirectToVgprA;
            sm.DirectToVgprB      = sizeMapping.DirectToVgprB;
            sm.NumLoadsCoalescedA = sizeMapping.NumLoadsCoalescedA;
            sm.NumLoadsCoalescedB = sizeMapping.NumLoadsCoalescedB;
            sm.VectorWidthA       = sizeMapping.VectorWidthA;
            sm.VectorWidthB       = sizeMapping.VectorWidthB;
            sm.LocalSplitU        = sizeMapping.LocalSplitU;
            sm.DirectToLdsA       = sizeMapping.DirectToLdsA;
            sm.DirectToLdsB       = sizeMapping.DirectToLdsB;

            sm.waveGroup = sizeMapping.waveGroup;
            return sm;
        }

        bool SolutionIterator::runCurrentSolution()
        {
            auto solution = getSolution();
            return checkSolution(*solution);
        }

        AllSolutionsIterator::RunCriteria AllSolutionsIterator::CreateCriteria(
            std::shared_ptr<MasterSolutionLibrary<ContractionProblemGemm>> library,
            std::shared_ptr<Hardware>                                      hardware,
            po::variables_map const&                                       args)
        {
            RunCriteria criteria;

            double granThresh = args["granularity-threshold"].as<double>();
            if(granThresh > 0.0)
            {
                criteria.push_back([granThresh](ContractionProblemGemm const& problem,
                                                Hardware const&               hardware,
                                                ContractionSolution const&    solution) {
                    auto projPerf = solution.projectedPerformance(problem, hardware);
                    return projPerf.granularities.totalGranularity >= granThresh;
                });
            }
            return criteria;
        }

        AllSolutionsIterator::AllSolutionsIterator(
            std::shared_ptr<MasterSolutionLibrary<ContractionProblemGemm>> library,
            std::shared_ptr<Hardware>                                      hardware,
            double                                                         predictionThreshold,
            int                                                            firstSolutionIdx,
            int                                                            numSolutions,
            bool                                                           printWinnerOnly,
            bool                                                           printRejectedPredicates,
            RunCriteria                                                    runCriteria)
            : SolutionIterator(library, hardware, printWinnerOnly, printRejectedPredicates)
            , m_runCriteria(runCriteria)
            , m_predictionThreshold(predictionThreshold)
        {
            m_firstSolutionIdx = firstSolutionIdx;

            // Indexes library->solutions. For an indexed library that map is
            // empty until caches are parsed and published; materializeAllSolutions()
            // does both. The cache's own materializeAll() only parses, and
            // leaves the reads below on an empty map.
            //
            // Best/Top iterators must not call this: they measure selection
            // latency and should stay lazy.
            library->materializeAllSolutions();

            if(library->solutions.empty())
            {
                throw std::runtime_error(
                    "[AllSolutionsIterator] library contains no solutions to enumerate");
            }

            if(m_firstSolutionIdx < 0)
                m_firstSolutionIdx = library->solutions.begin()->first;

            if(numSolutions < 0)
            {
                auto iter         = library->solutions.rbegin();
                m_lastSolutionIdx = iter->first;
            }
            else
            {
                m_lastSolutionIdx = m_firstSolutionIdx + numSolutions - 1;
            }

            m_currentSolutionIdx = m_firstSolutionIdx;
        }

        void AllSolutionsIterator::preProblem(ContractionProblem* const problem)
        {
            SolutionIterator::preProblem(problem);
            // One decision for the whole problem: preSolution, postSolution and
            // moreSolutionsInProblem follow it, so hardware without an analytical
            // model runs the solutions in index order instead of running none.
            m_ranked = !(m_predictionThreshold > 1.0 || !isPredictionAvailable(*m_hardware));
            if (!m_ranked)
            {
                m_currentSolutionIdx = m_firstSolutionIdx;
            }
            else
            {
                std::vector<std::pair<int,double>>   performance;
                origami::Formocast formocast;
                for (int i = m_firstSolutionIdx; i <= m_lastSolutionIdx; i++)
                {
                    auto iter = m_library->solutions.find(i);
                    if(iter != m_library->solutions.end())
                    {
                        auto solution = iter->second;
                        if(auto gemmProblem = dynamic_cast<ContractionProblemGemm*>(problem))
                        {
                            if(!checkSolution(*solution, *gemmProblem, false))
                                continue;
                            origami::Formocast::PredictedPerformance predPerf;
                            origami::Formocast::ProblemInfo problemInfo = getProblemInfo(*solution, *gemmProblem);
                            origami::Formocast::SizeMapping sizeMapping = getSizeMapping(*solution, *gemmProblem, *m_hardware);
                            auto hwInfo = getHardware(*m_hardware);
                            formocast.setProblem(problemInfo);
                            formocast.setSolution(sizeMapping);
                            formocast.setHardware(hwInfo);
                            predPerf = formocast.predictedPerformance();
                            performance.push_back(std::pair(i,predPerf.microSeconds));
                            m_hitrate[i] = predPerf.hitRate;
                            m_predPerf[i] = predPerf;
                        }
                    }
                }

                auto comp = [](const std::pair<int, double>& e1, const std::pair<int, double>& e2) { return e1.second < e2.second; };
                std::stable_sort(performance.begin(),performance.end(),comp);
                // push content
                if(!m_qSolutionIdx.empty())
                {
                    throw std::runtime_error(
                        "[AllSolutionsIterator::preProblem] Solution queue is not empty");
                }
                // No solution passed the checks: leave the queue empty so none run.
                if(performance.empty())
                {
                    std::cout << "predict performance: no solution supports this problem"
                              << std::endl;
                    return;
                }
                // TODO: This is the simple threshold method.
                // May use the best perf * 1.x as threshold in the future.
                size_t index    = std::min(performance.size() - 1, size_t(performance.size() * m_predictionThreshold));
                auto threshhold = performance[index].second;

                for (int i=0; i<performance.size(); i++)
                {
                    if(m_predictionThreshold == 0.0)
                    {   
                        auto bestIdx = 0;
                        m_qSolutionIdx.push(performance[bestIdx]);
                        break;
                    }
                    else if(performance[i].second <= threshhold)
                    {
                        m_qSolutionIdx.push(performance[i]);
                    }
                    else
                    {
                        break;
                    }
                }
                m_currentSolutionIdx = m_qSolutionIdx.front().first;
                m_currentPrediction  = m_qSolutionIdx.front().second;
                m_currentIdx = 0;

                std::cout<<"predict performance is "<<performance[0].second<<" us, idx = "<<performance[0].first<<std::endl;
            }
        }

        void AllSolutionsIterator::postProblem() {}

        void AllSolutionsIterator::preSolution(ContractionSolution* const solution)
        {
            m_reporter->report(ResultKey::SolutionLibraryIndex, solution->libraryLogicIndex);
            m_reporter->report(ResultKey::SolutionIndex, m_currentSolutionIdx);
            if (!m_ranked)
            {
                m_reporter->report(ResultKey::SolutionProgress,
                     concatenate(m_currentSolutionIdx, "/", m_lastSolutionIdx));
            }
            else
            {
                m_reporter->report(ResultKey::SolutionProgress,
                                   formatFormocastInfo(solution, m_predPerf,
                                                       m_currentSolutionIdx, m_currentPrediction, m_currentIdx, m_lastSolutionIdx));
            }
        }

        void AllSolutionsIterator::postSolution()
        {
            ScopedTimer timer("post_solution_sol_advance");
            if (!m_ranked)
            {
                m_currentSolutionIdx++;
            }
            else
            {
                m_currentIdx++;
                m_qSolutionIdx.pop();
                if(!m_qSolutionIdx.empty())
                {
                    m_currentSolutionIdx = m_qSolutionIdx.front().first;
                    m_currentPrediction  = m_qSolutionIdx.front().second;
                }
            }
        }

        bool AllSolutionsIterator::moreSolutionsInProblem() const
        {
            if (!m_ranked)
                return m_currentSolutionIdx <= m_lastSolutionIdx;
            else
                return !m_qSolutionIdx.empty();
        }

        std::shared_ptr<ContractionSolution> AllSolutionsIterator::getSolution()
        {
            auto iter = m_library->solutions.find(m_currentSolutionIdx);
            if(iter == m_library->solutions.end())
                return std::shared_ptr<ContractionSolution>();

            return iter->second;
        }

        bool AllSolutionsIterator::runCurrentSolution()
        {
            auto solution = getSolution();

            if(!checkSolution(*solution))
                return false;

            for(auto const& criterion : m_runCriteria)
            {
                if(auto problem = dynamic_cast<ContractionProblemGroupedGemm*>(m_problem))
                {
                    if(!criterion(problem->gemms[0], *m_hardware, *solution))
                        return false;
                }
                else if(auto problem = dynamic_cast<ContractionProblemGemm*>(m_problem))
                {
                    if(!criterion(*problem, *m_hardware, *solution))
                        return false;
                }
                else
                {
                    std::cout << "Failed to cast problem to any ContractionProblem.";
                    return false;
                }
            }
            return true;
        }

        BestSolutionIterator::BestSolutionIterator(
            std::shared_ptr<MasterSolutionLibrary<ContractionProblemGemm>> library,
            std::shared_ptr<Hardware>                                      hardware,
            bool                                                           printWinnerOnly,
            bool                                                           printRejectedPredicates)
            : SolutionIterator(library, hardware, printWinnerOnly, printRejectedPredicates)
        {
        }

        void BestSolutionIterator::preProblem(ContractionProblem* const problem)
        {
            SolutionIterator::preProblem(problem);
            if(auto groupedProblem = dynamic_cast<const ContractionProblemGroupedGemm*>(problem))
            {
                m_currentSolution
                    = m_library->findBestSolution(groupedProblem->gemms[0], *m_hardware);
            }
            else if(auto gemmProblem = dynamic_cast<const ContractionProblemGemm*>(problem))
            {
                m_currentSolution = m_library->findBestSolution(*gemmProblem, *m_hardware);
            }
            else
            {
                throw std::runtime_error(
                    "[BestSolutionIterator] Failed to cast to any ContractionProblem");
            }
            if(m_currentSolution == nullptr)
            {
                // Goes through the resolver rather than solutions.find(0):
                // indexed libraries have not materialized index 0 yet, and the
                // old form dereferenced end() when it was missing.
                m_currentSolution = m_library->resolveSolutionByIndex(0);
            }
            m_usedCurrentSolution = false;
        }

        void BestSolutionIterator::postProblem() {}

        void BestSolutionIterator::preSolution(ContractionSolution* const solution)
        {
            m_reporter->report(ResultKey::SolutionLibraryIndex, solution->libraryLogicIndex);
            m_reporter->report(ResultKey::SolutionIndex, 0);
            m_reporter->report(ResultKey::SolutionProgress, "1/1");
        }

        void BestSolutionIterator::postSolution()
        {
            ScopedTimer timer("post_solution_sol_advance");
            m_usedCurrentSolution = true;
        }

        bool BestSolutionIterator::moreSolutionsInProblem() const
        {
            return !m_usedCurrentSolution;
        }

        std::shared_ptr<ContractionSolution> BestSolutionIterator::getSolution()
        {
            return m_currentSolution;
        }

        TopSolutionIterator::TopSolutionIterator(
            std::shared_ptr<MasterSolutionLibrary<ContractionProblemGemm>> library,
            std::shared_ptr<Hardware>                                      hardware,
            double                                                         predictionThreshold,
            int                                                            numSolutions,
            bool                                                           requireSelectedSolution,
            bool                                                           printWinnerOnly,
            bool                                                           printRejectedPredicates)
            : SolutionIterator(library, hardware, printWinnerOnly, printRejectedPredicates)
            , m_numSolutions(numSolutions)
            , m_predictionThreshold(predictionThreshold)
            , m_requireSelectedSolution(requireSelectedSolution)
        {
        }

        void TopSolutionIterator::preProblem(ContractionProblem* const problem)
        {
            SolutionIterator::preProblem(problem);
            // One decision for the whole problem: preSolution, postSolution and
            // moreSolutionsInProblem follow it, so hardware without an analytical
            // model runs the selected solutions in order instead of running none.
            m_ranked = !(m_predictionThreshold > 1.0 || !isPredictionAvailable(*m_hardware));
            if(auto groupedProblem = dynamic_cast<const ContractionProblemGroupedGemm*>(problem))
            {
                m_solutions = m_library->findTopSolutionsGroupedGemm(
                    groupedProblem->gemms, *m_hardware, m_numSolutions);
            }
            else if(auto gemmProblem = dynamic_cast<const ContractionProblemGemm*>(problem))
            {
                if(m_predictionThreshold > 1.0)
                {
                    m_solutions
                        = m_library->findTopSolutions(*gemmProblem, *m_hardware, m_numSolutions);
                }
                else
                {
                    if(m_numSolutions != -1)
                    {
                        m_solutions
                            = m_library->findTopSolutions(*gemmProblem, *m_hardware, m_numSolutions);
                    }
                }
            }
            else
            {
                throw std::runtime_error(
                    "[TopSolutionIterator] Failed to cast to any ContractionProblem");
            }
            if(m_solutions.size() == 0)
            {
                if(m_requireSelectedSolution)
                {
                    // No fallback: report it, count it as an error and skip the problem
                    // (moreSolutionsInProblem() is false with no solution and an empty queue).
                    m_problemsWithoutSelection++;
                    m_currentSolutionIdx = 0;
                    auto const* gemmProblem = dynamic_cast<const ContractionProblemGemm*>(problem);
                    if(auto groupedProblem
                       = dynamic_cast<const ContractionProblemGroupedGemm*>(problem))
                        gemmProblem = &groupedProblem->gemms[0];
                    std::ostringstream msg;
                    msg << "[TopSolutionIterator] No solution selected for problem "
                        << gemmProblem->operationIdentifier() << " sizes";
                    for(auto size : gemmProblem->problemSizes())
                        msg << " " << size;
                    msg << ": the library returned no solution and --require-selected-solution"
                           " is set, so library solution 0 is not used instead."
                        << std::endl;
                    m_reporter->log(LogLevel::Error, msg.str());
                    return;
                }
                // See the note in BestSolutionIterator::preProblem.
                if(auto fallback = m_library->resolveSolutionByIndex(0))
                    m_solutions.push_back(fallback);
            }

            if(!m_ranked)
            {
                m_currentSolutionIdx = 0;
            }
            else
            {
                origami::Formocast formocast;
                std::vector<std::pair<int,double>> performance;
                for (int i = 0; i < m_solutions.size(); i++)
                {
                    if(auto gemmProblem = dynamic_cast<ContractionProblemGemm*>(problem))
                    {
                        if(!checkSolution(*m_solutions[i], *gemmProblem, false))
                            continue;
                        origami::Formocast::PredictedPerformance predPerf;
                        origami::Formocast::ProblemInfo problemInfo = getProblemInfo(*m_solutions[i], *gemmProblem);
                        origami::Formocast::SizeMapping sizeMapping = getSizeMapping(*m_solutions[i], *gemmProblem, *m_hardware);
                        auto hwInfo = getHardware(*m_hardware);
                        formocast.setProblem(problemInfo);
                        formocast.setSolution(sizeMapping);
                        formocast.setHardware(hwInfo);
                        predPerf = formocast.predictedPerformance();
                        performance.push_back(std::pair(i,predPerf.microSeconds));
                        m_hitrate[i] = predPerf.hitRate;
                    }
                }

                auto comp = [](const std::pair<int, double>& e1, const std::pair<int, double>& e2) { return e1.second < e2.second; };
                std::stable_sort(performance.begin(),performance.end(),comp);
                // push content
                if(!m_qSolutionIdx.empty())
                {
                    throw std::runtime_error(
                        "[TopSolutionIterator::preProblem] Solution queue is not empty");
                }
                // No solution passed the checks: leave the queue empty so none run.
                if(performance.empty())
                    return;
                size_t index    = std::min(performance.size() - 1, size_t(performance.size() * m_predictionThreshold));
                auto threshhold = performance[index].second;

                for (int i=0; i<performance.size(); i++)
                {
                    if(performance[i].second <= threshhold)
                    {
                        m_qSolutionIdx.push(performance[i]);
                        break;
                    }
                }
                m_currentSolutionIdx = m_qSolutionIdx.front().first;
                m_currentPrediction  = m_qSolutionIdx.front().second;
            }
        }

        void TopSolutionIterator::postProblem() {}

        void TopSolutionIterator::preSolution(ContractionSolution* const solution)
        {
            m_reporter->report(ResultKey::SolutionLibraryIndex, solution->libraryLogicIndex);
            m_reporter->report(ResultKey::SolutionIndex, m_currentSolutionIdx);
            if(!m_ranked)
                m_reporter->report(ResultKey::SolutionProgress,
                               concatenate(m_currentSolutionIdx, "/", m_solutions.size()));
            else
                m_reporter->report(ResultKey::SolutionProgress,
                                   formatFormocastInfo(solution, m_predPerf,
                                                       m_currentSolutionIdx, m_currentPrediction, m_currentSolutionIdx, m_solutions.size()));
        }

        void TopSolutionIterator::postSolution()
        {
            ScopedTimer timer("post_solution_sol_advance");
            if(!m_ranked)
            {
                m_currentSolutionIdx++;
            }
            else
            {
                m_qSolutionIdx.pop();
                if(!m_qSolutionIdx.empty())
                {
                    m_currentSolutionIdx = m_qSolutionIdx.front().first;
                    m_currentPrediction  = m_qSolutionIdx.front().second;
                }
            }

        }

        int TopSolutionIterator::error() const
        {
            return m_problemsWithoutSelection;
        }

        bool TopSolutionIterator::moreSolutionsInProblem() const
        {
            if(!m_ranked)
                return m_currentSolutionIdx < m_solutions.size();
            else
                return !m_qSolutionIdx.empty();
        }

        std::shared_ptr<ContractionSolution> TopSolutionIterator::getSolution()
        {
            return m_solutions[m_currentSolutionIdx];
        }
    } // namespace Client
} // namespace TensileLite
