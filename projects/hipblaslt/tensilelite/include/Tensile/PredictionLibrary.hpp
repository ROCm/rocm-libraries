/*******************************************************************************
 *
 * MIT License
 *
 * Copyright (C) 2025 Advanced Micro Devices, Inc. All rights reserved.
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
#include <cmath>
#include <functional>
#include <iostream>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include <Tensile/Debug.hpp>
#include <Tensile/PredicateDebugger.hpp>
#include <Tensile/SolutionLibrary.hpp>
#include <Tensile/UtilsOrigami.hpp>

#if ORIGAMI_ENABLE_NN
#  include <origami/nn/nn.hpp>
#endif
#if ORIGAMI_ENABLE_OLC
#  include <Tensile/OrigamiOLC.hpp>
#endif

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
    struct ProblemPredictionLibrary : public SolutionLibrary<MyProblem, MySolution>
    {
        std::vector<std::pair<int, std::shared_ptr<MySolution>>> solution_list;
        std::vector<origami::config_t>                           origami_config_list;
        /// Positions in solution_list of the solutions with a runtime ClusterDim: their
        /// origami_config_list entry holds 1x1 and each problem ranks them with the shape
        /// they launch for it.
        std::vector<std::size_t> runtime_cluster_dim_positions;

#if ORIGAMI_ENABLE_NN
        /**
         * Tilewright weights for this logic file. Deserialization only records where they
         * would be; the manifest is parsed (YAML, int4 expansion) on the first findTopSolutions
         * call that resolves to nn or nn_fallback. The default mode is analytical, so most
         * libraries never load anything.
         */
        struct LazyNnModels
        {
            std::string logicStem;
            std::string weightsDir;

            LazyNnModels() = default;
            // A copy keeps the location and loads again on demand.
            LazyNnModels(LazyNnModels const& other)
                : logicStem(other.logicStem)
                , weightsDir(other.weightsDir)
            {
            }
            LazyNnModels& operator=(LazyNnModels const& other)
            {
                if(this != &other)
                {
                    std::lock_guard<std::mutex> lock(mutex);
                    logicStem  = other.logicStem;
                    weightsDir = other.weightsDir;
                    models.reset();
                }
                return *this;
            }

            // Loads on the first call. A missing manifest is a cached miss in origami, so
            // other libraries asking for the same stem do not read the index again.
            origami::nn::library_models_t const& get() const
            {
                std::lock_guard<std::mutex> lock(mutex);
                if(!models)
                {
                    models = origami::nn::load_models_for_logic(logicStem, weightsDir);
                    if(origami::nn::diagnostics_enabled())
                    {
                        std::fprintf(stderr,
                                     "[ORIGAMI_NN_DIAG] PredictionLibrary stem=%s dir=%s "
                                     "tilewright_handle=%d\n",
                                     logicStem.c_str(),
                                     weightsDir.c_str(),
                                     models->tilewright);
                        std::fflush(stderr);
                    }
                }
                return *models;
            }

        private:
            mutable std::mutex                                    mutex;
            mutable std::optional<origami::nn::library_models_t> models;
        };

        LazyNnModels nn_models;
#endif

#if ORIGAMI_ENABLE_OLC
        /// The Origami Learned Correction (OLC) model of this row's logic file
        /// (OrigamiOLC::loadForLogic), loaded with the row; invalid_handle without one.
        origami::nn::model_handle_t olc_model = origami::nn::invalid_handle;

        /// With an OLC model: per solution_list entry, the position of the first entry with
        /// the same solutionName (the re-rank skips repeated kernels by name; set with the model).
        std::vector<std::uint32_t> solution_name_ids;

        /// When set, called with each prediction row as it is deserialized on this thread
        /// (OrigamiOLC builds the library manifest of a model from it).
        static inline thread_local std::function<void(ProblemPredictionLibrary const&)> const*
            deserializeObserver = nullptr;
#endif

        static std::string Type()
        {
            return "Prediction";
        }
        virtual std::string type() const override
        {
            return Type();
        }
        virtual std::string description() const override
        {
            if(solution_list.empty())
                return concatenate(type(), ", solution_list: empty");
            return concatenate(type(), solution_list.size());
        }

        virtual std::shared_ptr<MySolution> getSolutionByIndex(MyProblem const& problem,
                                                               Hardware const&  hardware,
                                                               const int index) const override
        {
            auto indexMatch =
                std::find_if(solution_list.begin(), solution_list.end(),
                             [&index](auto& s){ return s.first == index; });
            if(indexMatch != solution_list.end())
                return indexMatch->second;
            return nullptr;
        }

        virtual std::shared_ptr<MySolution> findBestSolution(MyProblem const& problem,
                                                             Hardware const&  hardware,
                                                             double*          fitness
                                                             = nullptr) const override
        {
            auto                        topSolutions = findTopSolutions(problem, hardware, 1);
            std::shared_ptr<MySolution> solution;
            if(!topSolutions.empty())
            {
                solution = topSolutions[0];
            }
            return solution;
        }

        virtual SolutionSet<MySolution>
            findAllSolutions(MyProblem const&          problem,
                             Hardware const&           hardware,
                             SolutionLibrarySearchType searchType
                             = SolutionLibrarySearchType::DEFAULT) const override
        {
            bool                    debug = Debug::Instance().printPropertyEvaluation();
            SolutionSet<MySolution> rv;
            if(searchType == SolutionLibrarySearchType::DEFAULT)
                return rv;

            for(auto const& row : this->solution_list)
            {
                if(debug)
                    std::cout << row.second->description() << std::endl;
                rv.insert(row.second);
            }

            return rv;
        }

        virtual SolutionSet<MySolution>
            findAllSolutionsGroupedGemm(std::vector<MyProblem> const& problems,
                                        Hardware const&               hardware,
                                        SolutionLibrarySearchType     searchType
                                        = SolutionLibrarySearchType::DEFAULT) const override
        {
            bool                    debug = Debug::Instance().printPropertyEvaluation();
            SolutionSet<MySolution> rv;
            if(searchType == SolutionLibrarySearchType::DEFAULT)
                return rv;

            for(auto const& row : this->solution_list)
            {
                if(debug)
                    std::cout << row.second->description() << std::endl;
                rv.insert(row.second);
            }

            return rv;
        }

        virtual SolutionVector<MySolution> findTopSolutions(MyProblem const& problem,
                                                            Hardware const&  hardware,
                                                            int numSolutions) const override
        {
            SolutionVector<MySolution> rv;
            if(numSolutions == 0)
                return rv;
            size_t                     m     = 1;
            size_t                     n     = 1;
            size_t                     k     = 1;
            size_t                     batch = 1;
            for(size_t i = 0; i < problem.freeIndicesA().size(); i++)
            {
                m *= problem.freeSizeA(i);
            }
            for(size_t i = 0; i < problem.freeIndicesB().size(); i++)
            {
                n *= problem.freeSizeB(i);
            }
            for(size_t i = 0; i < problem.boundIndices().size(); ++i)
            {
                k *= problem.boundSize(i);
            }
            for(size_t i = 0; i < problem.batchIndices().size(); ++i)
            {
                batch *= problem.batchSize(i);
            }

            hip::HipAMDGPU const* pAMDGPU = dynamic_cast<hip::HipAMDGPU const*>(&hardware);

            const bool debug = Debug::Instance().printPropertyEvaluation();

            auto matches = [&](std::shared_ptr<MySolution> const& solution) {
                Task task(hardware, problem, *solution);
                const bool hwMatch = (*(solution->hardwarePredicate))(hardware);
                // With uniform summation order off, the filter stays
                // hardwarePredicate && problemPredicate, plus device-scalar capability.
                // The extra conjuncts in
                // softwarePredicate() (taskPredicate, StreamK dynamic queue) are
                // real filters, so they stay behind the check.
                const bool swMatch = problem.getParams().uniformSummationOrder() != 0
                                         ? softwarePredicate(SolutionLibrarySearchType::DEFAULT,
                                                             task,
                                                             hardware,
                                                             *solution,
                                                             problem)
                                         : (*(solution->problemPredicate))(problem)
                                               && solution->deviceScalarAlphaSupported(problem);
                // A runtime ClusterDim with no shape for this problem cannot launch it.
                const bool clusterMatch = !solution->sizeMapping.hasRuntimeClusterDim()
                                          || solution->resolveClusterDim(problem, hardware);
                const bool predicateMatch = hwMatch && swMatch && clusterMatch;

                if(debug)
                {
                    PredicateDebugger::printHeader(
                        std::cout, "Prediction: " + solution->name());
                    solution->hardwarePredicate->debugEval(hardware, std::cout);
                    solution->problemPredicate->debugEval(problem, std::cout);
                    solution->taskPredicate->debugEval(task, std::cout);
                    PredicateDebugger::printFooter(std::cout, predicateMatch);
                }

                return predicateMatch;
            };

#if ORIGAMI_ENABLE_OLC
            // OLC's re-rank: it re-orders Origami's order and takes the predicate
            // verdicts of the configs it offers.
            OrigamiOLC::RerankSource<MyProblem, MySolution, decltype(matches)> rerankSource(
                solution_list, solution_name_ids, matches);

#endif

            // The solution at @p index of solution_list (index < solution_list.size()).
            auto considerSolution = [&](std::size_t index) {
                auto const& solution = solution_list[index].second;
#if ORIGAMI_ENABLE_OLC
                const int  known = rerankSource.verdict(index);
                const bool match = known < 0 ? matches(solution) : known == 1;
#else
                const bool match = matches(solution);
#endif
                if(match)
                {
                    rv.emplace_back(solution);
                }
            };

            if(pAMDGPU && pAMDGPU->analyticalHardware)
            {
                auto miDataType = datatypeToAnalyticalDatatype(problem.computeInputTypeA());

                if(problem.f32XdlMathOp() == rocisa::DataType::XFloat32) // Check F32 compute type
                    miDataType = origami::data_type_t::XFloat32;
                origami::problem_t origami_problem = {
                    .size        = {m, n, k},
                    .batch       = batch,
                    // CU budget hint; 0 = use all CUs.
                    .num_cus     = static_cast<size_t>(problem.getParams().smCountTarget()),
                    // Ranks with the StreamK sub-path the launch will take.
                    .contention_unknown = problem.getParams().cuContentionUnknown(),
                    .a_transpose = problem.transA() ? origami::transpose_t::T : origami::transpose_t::N,
                    .b_transpose = problem.transB() ? origami::transpose_t::T : origami::transpose_t::N,
                    .a_dtype     = datatypeToAnalyticalDatatype(problem.a().dataType()),
                    .b_dtype     = datatypeToAnalyticalDatatype(problem.b().dataType()),
                    .c_dtype     = datatypeToAnalyticalDatatype(problem.c().dataType()),
                    .d_dtype     = datatypeToAnalyticalDatatype(problem.d().dataType()),
                    .mi_dtype    = miDataType,
                    .uniform_summation_order
                    = problem.getParams().uniformSummationOrder() != 0,
                };
                // MX block scales are part of the problem (set by setMXScaleA/B before the
                // library lookup), so the ranking sees the scale traffic.
                setOrigamiMXBlockSizes(origami_problem, problem);

                // A runtime ClusterDim is ranked with the shape it launches for this
                // problem, the one resolveClusterDim gives at launch.
                // One with no shape keeps 1x1 here; matches() turns it down.
                std::vector<origami::config_t> resolvedConfigs;
                if(!runtime_cluster_dim_positions.empty())
                {
                    resolvedConfigs = origami_config_list;
                    for(std::size_t i : runtime_cluster_dim_positions)
                        if(auto c = solution_list[i].second->resolveClusterDim(problem, hardware))
                            setOrigamiClusterDim(resolvedConfigs[i], *c);
                }
                auto const& configs
                    = resolvedConfigs.empty() ? origami_config_list : resolvedConfigs;

                origami::rank_options_t rank_options;
#if ORIGAMI_ENABLE_NN
                // Only an nn or nn_fallback call can use the weights, so only that call loads them.
                if(origami::nn::nn_inference_requested(rank_options.inference))
                {
                    rank_options.library_models = &nn_models.get();
                    const std::size_t nnDepth   = numSolutions < 0
                                                      ? std::numeric_limits<std::size_t>::max()
                                                      : static_cast<std::size_t>(numSolutions);
                    rank_options.nn.min_scored  = nnDepth;
                }
                // An nn call that finds no usable model throws from rank_configs, which knows the
                // backend and architecture but not which logic library it was ranking for.
                const bool nnRequested = rank_options.library_models != nullptr;
#endif
#if ORIGAMI_ENABLE_OLC
                // olc_model is set only with HIPBLASLT_ORIGAMI_OLC=1 (deserialization). A call
                // that asks for an NN ranking keeps it.
                origami::nn::library_models_t olc_models;
                olc_models.olc = olc_model;
                if(rank_options.library_models == nullptr && olc_model >= 0
                   && OrigamiOLC::problemClass(problem) != nullptr)
                {
                    rerankSource.activate(origami_problem);
                    rank_options.library_models   = &olc_models;
                    rank_options.inference        = origami::inference_mode_t::analytical_rerank;
                    rank_options.nn_backend       = origami::nn_backend_t::olc;
                    rank_options.nn.rerank_source = &rerankSource;
                }
#endif
#if ORIGAMI_ENABLE_NN
                auto prediction_result = [&] {
                    try
                    {
                        return origami::rank_configs(origami_problem,
                                                     *(pAMDGPU->analyticalHardware),
                                                     configs,
                                                     rank_options);
                    }
                    catch(std::runtime_error const& e)
                    {
                        if(!nnRequested)
                            throw;
                        throw std::runtime_error(std::string(e.what())
                                                 + " [logic library: " + nn_models.logicStem
                                                 + "]");
                    }
                }();
#else
                auto prediction_result = origami::rank_configs(
                    origami_problem, *(pAMDGPU->analyticalHardware), configs, rank_options);
#endif

#if ORIGAMI_ENABLE_NN
                std::vector<origami::config_t> unscored;
#endif
                for(const auto& r : prediction_result)
                {
                    if(r.config.index >= solution_list.size())
                    {
                        continue;
                    }
#if ORIGAMI_ENABLE_NN
                    // An analytical result has a latency and an NN result has a score. An entry
                    // with neither was not scored by the model; it is ranked separately below.
                    if(std::isnan(r.latency) && std::isnan(r.score))
                    {
                        unscored.push_back(r.config);
                        continue;
                    }
#endif
                    considerSolution(r.config.index);
                    if(rv.size() == static_cast<std::size_t>(numSolutions))
                    {
                        break;
                    }
                }

#if ORIGAMI_ENABLE_NN
                // The model scores only part of the candidates (the smart-K whitelist, say), so
                // when the scored ones do not fill the request, whether because they were all
                // unsupported or only some were, rank the rest with the analytical model and
                // take them in that order. Analytical mode never gets here: it has no unscored
                // entries.
                if(!unscored.empty() && rv.size() < static_cast<std::size_t>(numSolutions))
                {
                    origami::rank_options_t analytical_options;
                    analytical_options.inference = origami::inference_mode_t::analytical;
                    const auto remainder         = origami::rank_configs(origami_problem,
                                                                 *(pAMDGPU->analyticalHardware),
                                                                 unscored,
                                                                 analytical_options);
                    for(const auto& r : remainder)
                    {
                        if(r.config.index >= solution_list.size())
                        {
                            continue;
                        }
                        considerSolution(r.config.index);
                        if(rv.size() == static_cast<std::size_t>(numSolutions))
                        {
                            break;
                        }
                    }
                }
#endif
            }
            return rv;
        }

        virtual SolutionVector<MySolution>
            findTopSolutionsGroupedGemm(std::vector<MyProblem> const& problems,
                                        Hardware const&               hardware,
                                        int                           numSolutions) const override
        {
            SolutionVector<MySolution> solutions;
            return solutions;
        }
    };
} // namespace TensileLite

