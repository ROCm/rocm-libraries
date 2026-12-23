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
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <typeindex>
#include <utility>
#include <vector>

#include <Tensile/Debug.hpp>
#include <Tensile/PredicateDebugger.hpp>
#include <Tensile/Predicates.hpp>
#include <Tensile/ContractionSolution.hpp>
#include <Tensile/SolutionLibrary.hpp>
#include <Tensile/UtilsOrigami.hpp>

#if ORIGAMI_ENABLE_NN
#  include <origami/nn/nn.hpp>
#endif
#if ORIGAMI_ENABLE_OLC
#  include <Tensile/OrigamiOLC.hpp>
#endif

#ifdef TENSILELITE_HAS_TILEWRIGHT
#include <Tensile/TilewrightRanker.hpp>
#endif

#include <tensilelitehost/export.h>

namespace TensileLite
{
    // Declared unconditionally so ProblemPredictionLibrary has the same layout in
    // translation units built with and without TENSILELITE_HAS_TILEWRIGHT.
    class TilewrightRanker;
    template <typename MySolution>
    class TilewrightBank;

    // A call with a CU budget (sm_count_target) shares the device with other
    // work. Beside work that holds CUs for as long as it runs, a kernel
    // launched in clusters can wait forever for room to place a whole cluster
    // while that work waits for the call, so such a call is given no kernel
    // whose clusters hold coTenantClusterLimit() workgroups or more.

    // The limit TENSILE_COTENANT_CLUSTER_LIMIT sets when its value is `value`
    // (null: unset): the number it spells (0: no limit), else 8.
    inline size_t coTenantClusterLimit(char const* value)
    {
        if(value == nullptr || *value == '\0')
            return size_t{8};
        char*                    end    = nullptr;
        unsigned long long const parsed = std::strtoull(value, &end, 10);
        return *end == '\0' ? static_cast<size_t>(parsed) : size_t{8};
    }

    // The limit of this process: TENSILE_COTENANT_CLUSTER_LIMIT, read once.
    inline size_t coTenantClusterLimit()
    {
        static size_t const limit
            = coTenantClusterLimit(std::getenv("TENSILE_COTENANT_CLUSTER_LIMIT"));
        return limit;
    }

    // Whether `solution` may serve `problem` beside other work (above): every
    // kernel may serve a call without a CU budget; with one, a kernel whose
    // clusters hold fewer than `limit` workgroups (0: every kernel).
    template <typename MySolution, typename MyProblem>
    bool clusterFitsBesideOtherWork(MySolution const& solution,
                                    MyProblem const&  problem,
                                    size_t            limit = coTenantClusterLimit())
    {
        if(limit == 0 || problem.getParams().smCountTarget() <= 0)
            return true;
        auto const& cluster = solution.sizeMapping.clusterDim;
        return static_cast<size_t>(cluster.x) * cluster.y * cluster.z < limit;
    }

    // Whether the clusters of `solution` hold at most `wgpsPerSe` workgroups
    // (0: every kernel), the bound of a tilewright ranking on a CU mask or
    // beside another tenant (TilewrightRanker::clusterBound()).
    template <typename MySolution>
    bool clusterFitsWgps(MySolution const& solution, size_t wgpsPerSe)
    {
        if(wgpsPerSe == 0)
            return true;
        auto const& cluster = solution.sizeMapping.clusterDim;
        auto const  size    = [](auto value) {
            return value > 1 ? static_cast<size_t>(value) : size_t{1};
        };
        return size(cluster.x) * size(cluster.y) * size(cluster.z) <= wgpsPerSe;
    }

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
        // Pool position i of the ranker is solution_list[i].
        std::shared_ptr<const TilewrightRanker> tilewright_ranker;
        // Set when tilewright also ranks the problem type's Equality kernels; the
        // bank pools follow solution_list with the solutions of these libraries
        // (TilewrightBank). Without sources the bank is empty.
        std::shared_ptr<const TilewrightBank<MySolution>> tilewright_bank;
        std::function<std::vector<std::shared_ptr<SolutionLibrary<MyProblem, MySolution>>>()>
            tilewright_bank_sources;
        // The stem of the library file whose Prediction table serves the
        // problems that reach this one (TilewrightRanker::trainedLibrary());
        // while it is set, this library ranks nothing and returns no solution
        // to findTopSolutions or findBestSolution.
        std::string tilewright_trained_library;

        using Term = Predicates::Predicate<MyProblem>;

        // The terms of the problem predicate of each solution_list solution
        // that the row predicate `matched` does not hold, for the problems that
        // reach this library through that row: a term equal to one of the row's
        // in type and value holds for them already.
        struct ResidualTerms
        {
            void const*                           matched = nullptr;
            std::vector<std::vector<Term const*>> terms;
            // 0: evaluate the whole problem predicate.
            std::vector<char> reduced;
        };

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

        virtual bool hasTilewrightModel() const override
        {
            return tilewright_ranker != nullptr;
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

#ifdef TENSILELITE_HAS_TILEWRIGHT
        // Looks up the model of `logicFile` in the tilewright_index of its
        // directory. A file for one CU count whose problem type has a model
        // leaves its problems to the library the model was trained on, when
        // that file is next to it (TilewrightRanker::trainedLibrary()).
        void loadTilewright(std::string const& logicFile)
        {
            std::string modelStem;
            auto        model = TilewrightRanker::loadModel(logicFile, &modelStem);
            tilewright_trained_library
                = model ? TilewrightRanker::trainedLibrary(logicFile) : std::string();
            if(!tilewright_trained_library.empty())
                model = nullptr;
            bool const bank  = model && TilewrightRanker::ranksBank(*model);
            // A bank pool ranker, prepared when it is made, ranks in place of
            // this one and warns about the blocklist names its pool lacks.
            tilewright_ranker = TilewrightRanker::load(
                model, logicFile, modelStem, solution_list, !bank);
            if(tilewright_ranker && bank)
                tilewright_bank = std::make_shared<const TilewrightBank<MySolution>>(model);
            else if(tilewright_ranker)
                tilewright_ranker->warnUnresolvedBlocklistNames();
        }
#endif

        virtual SolutionVector<MySolution> findTopSolutions(MyProblem const& problem,
                                                            Hardware const&  hardware,
                                                            int numSolutions) const override
        {
            SolutionVector<MySolution> rv;
            if(numSolutions == 0 || !tilewright_trained_library.empty())
                return rv;
            hip::HipAMDGPU const* pAMDGPU = dynamic_cast<hip::HipAMDGPU const*>(&hardware);

            const bool debug = Debug::Instance().printPropertyEvaluation();
            const bool uso   = problem.getParams().uniformSummationOrder() != 0;

            ResidualTerms const* residual = debug ? nullptr : residualTerms();
            auto termsOf = [residual](size_t position) -> std::vector<Term const*> const* {
                return residual && residual->reduced[position] ? &residual->terms[position]
                                                               : nullptr;
            };

            // terms: the residual terms of the solution's problem predicate (termsOf), or
            // nullptr for the whole predicate.
            auto matches = [&](std::shared_ptr<MySolution> const& solution,
                               std::vector<Term const*> const*    terms = nullptr) {
                // The check reads the same solution, problem and device throughout;
                // with property printing on it resolves each launch afresh.
                std::optional<ClusteredSettingsScope> settingsScope;
                if(!debug)
                    settingsScope.emplace();
                Task task(hardware, problem, *solution);
                const bool hwMatch = (*(solution->hardwarePredicate))(hardware);
                // With uniform summation order off, the filter stays
                // hardwarePredicate && problemPredicate, plus device-scalar capability.
                // The extra conjuncts in
                // softwarePredicate() (taskPredicate, StreamK dynamic queue) are
                // real filters, so they stay behind the check.
                // The problem predicate, or the terms of it the row conjunction the
                // problem matched on the way here leaves.
                auto const problemMatches = [&] {
                    return terms ? std::all_of(terms->begin(),
                                               terms->end(),
                                               [&problem](Term const* term) {
                                                   return (*term)(problem);
                                               })
                                 : (*(solution->problemPredicate))(problem);
                };
                const bool swMatch
                    = uso ? defaultSoftwarePredicate(task, hardware, *solution, problem, problemMatches)
                          : problemMatches() && solution->deviceScalarAlphaSupported(problem);
                const bool predicateMatch
                    = hwMatch && swMatch && clusterFitsBesideOtherWork(*solution, problem);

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
                const bool match = known < 0 ? matches(solution, termsOf(index)) : known == 1;
#else
                const bool match = matches(solution, termsOf(index));
#endif
                if(match)
                {
                    rv.emplace_back(solution);
                }
            };

            if(pAMDGPU && pAMDGPU->analyticalHardware)
            {
#ifdef TENSILELITE_HAS_TILEWRIGHT
                TilewrightRanker const*                         ranker = tilewright_ranker.get();
                std::vector<std::shared_ptr<MySolution>> const* bank   = nullptr;
                if(ranker && tilewright_bank)
                {
                    auto const& pool = tilewright_bank->pool(
                        *pAMDGPU, [&]() { return makeBankPool(problem, hardware); });
                    if(pool.ranker)
                    {
                        ranker = pool.ranker.get();
                        bank   = &pool.bank;
                    }
                }

                // Pool positions tilewright offered, in order; origami ranks the rest.
                std::vector<size_t> ranked;
                size_t              offeredCount = 0;
                if(ranker)
                {
                    ranked = ranker->rank(problem, *pAMDGPU, numSolutions);
                    for(bool everyScored = false;; everyScored = true)
                    {
                        // What the offers of this pass read, asked for at once.
                        prefetchOffers(ranked, offeredCount, rv.size(), numSolutions, residual);
                        for(; offeredCount < ranked.size() && rv.size() != numSolutions;
                            offeredCount++)
                        {
                            // In a bank pool, a kernel can be the exact match an
                            // Equality row already returned.
                            size_t const position = ranked[offeredCount];
                            if(position < solution_list.size())
                            {
                                if(!bank
                                   || !SelectedSolutionsScope::contains(
                                       solution_list[position].first))
                                    considerSolution(position);
                            }
                            else if(bank && position - solution_list.size() < bank->size())
                            {
                                auto const& solution = (*bank)[position - solution_list.size()];
                                if(!SelectedSolutionsScope::contains(solution->index)
                                   && matches(solution))
                                    rv.emplace_back(solution);
                            }
                        }
                        // The first numSolutions ranked kernels did not all pass
                        // the predicates: offer the others the ranking scored.
                        if(everyScored || rv.size() == numSolutions || numSolutions < 0
                           || ranked.size() < static_cast<size_t>(numSolutions))
                            break;
                        ranked = ranker->rank(problem, *pAMDGPU, numSolutions, true);
                    }
                }
#endif

                if(rv.size() != numSolutions)
                {
                    size_t m     = 1;
                    size_t n     = 1;
                    size_t k     = 1;
                    size_t batch = 1;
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

                    auto miDataType = datatypeToAnalyticalDatatype(problem.computeInputTypeA());

                    if(problem.f32XdlMathOp()
                       == rocisa::DataType::XFloat32) // Check F32 compute type
                        miDataType = origami::data_type_t::XFloat32;
                    origami::problem_t origami_problem = {
                        .size  = {m, n, k},
                        .batch = batch,
                        // CU budget hint; 0 = use all CUs.
                        .num_cus = static_cast<size_t>(problem.getParams().smCountTarget()),
                        // Ranks with the StreamK sub-path the launch will take.
                        .contention_unknown = problem.getParams().cuContentionUnknown(),
                        .a_transpose
                        = problem.transA() ? origami::transpose_t::T : origami::transpose_t::N,
                        .b_transpose
                        = problem.transB() ? origami::transpose_t::T : origami::transpose_t::N,
                        .a_dtype         = datatypeToAnalyticalDatatype(problem.a().dataType()),
                        .b_dtype         = datatypeToAnalyticalDatatype(problem.b().dataType()),
                        .c_dtype         = datatypeToAnalyticalDatatype(problem.c().dataType()),
                        .d_dtype         = datatypeToAnalyticalDatatype(problem.d().dataType()),
                        .mi_dtype        = miDataType,
                        .a_mx_block_size = 0, // MX Data types come from rocroller
                        .b_mx_block_size = 0, // MX Data types come from rocroller
                        .uniform_summation_order = uso,
                    };

#ifdef TENSILELITE_HAS_TILEWRIGHT
                    std::vector<bool> offered;
                    if(ranker)
                    {
                        offered.assign(solution_list.size(), false);
                        for(size_t i = 0; i < offeredCount; i++)
                        {
                            if(ranked[i] < solution_list.size())
                                offered[ranked[i]] = true;
                        }
                        // Neither a blocked kernel, nor one whose guards deny
                        // the problem, nor one whose clusters the ranking's
                        // bound leaves out fills a slot.
                        size_t const wgpsPerSe = ranker->clusterBound(*pAMDGPU);
                        if(ranker->blocksAny() || ranker->guardsAny() || wgpsPerSe != 0)
                        {
                            for(size_t i = 0; i < solution_list.size(); i++)
                                offered[i]
                                    = offered[i] || ranker->blocked(i)
                                      || ranker->guardDenies(i, m, n)
                                      || !clusterFitsWgps(*solution_list[i].second, wgpsPerSe);
                        }
                    }
#endif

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
                                                         origami_config_list,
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
                        origami_problem, *(pAMDGPU->analyticalHardware), origami_config_list, rank_options);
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
#ifdef TENSILELITE_HAS_TILEWRIGHT
                        if(!offered.empty() && offered[r.config.index])
                        {
                            continue;
                        }
#endif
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

    private:
        // The ResidualTerms of the innermost And row predicate the problem
        // matched on the way to this library, or null.
        ResidualTerms const* residualTerms() const
        {
            auto const* matched = MatchedPredicateScope::innermostOf<Predicates::And<MyProblem>>();
            if(matched == nullptr)
                return nullptr;
            if(auto const* last = m_lastResidual.load(std::memory_order_acquire);
               last && last->matched == matched)
                return last;

            std::lock_guard<std::mutex> lock(m_residualGuard);
            for(auto const& entry : m_residuals)
            {
                if(entry.matched == matched)
                {
                    m_lastResidual.store(&entry, std::memory_order_release);
                    return &entry;
                }
            }
            if(m_residuals.size() >= MaxResidualSets)
                return nullptr;
            m_residuals.push_back(makeResidualTerms(*matched));
            m_lastResidual.store(&m_residuals.back(), std::memory_order_release);
            return &m_residuals.back();
        }

        ResidualTerms makeResidualTerms(Predicates::And<MyProblem> const& matched) const
        {
            std::set<std::type_index>                         heldTypes;
            std::set<std::pair<std::type_index, std::string>> held;
            for(auto const& term : matched.value)
            {
                heldTypes.emplace(typeid(*term));
                held.emplace(typeid(*term), term->toString());
            }

            ResidualTerms residual;
            residual.matched = &matched;
            residual.terms.resize(solution_list.size());
            residual.reduced.assign(solution_list.size(), 0);
            for(size_t i = 0; i < solution_list.size(); i++)
            {
                auto const* all = dynamic_cast<Predicates::And<MyProblem> const*>(
                    solution_list[i].second->problemPredicate.get());
                if(all == nullptr)
                    continue;
                for(auto const& term : all->value)
                {
                    std::type_index const type(typeid(*term));
                    if(heldTypes.count(type) == 0 || held.count({type, term->toString()}) == 0)
                        residual.terms[i].push_back(term.get());
                }
                residual.reduced[i] = 1;
            }
            return residual;
        }

        static constexpr size_t MaxResidualSets = 4;

        mutable std::mutex                        m_residualGuard;
        mutable std::list<ResidualTerms>          m_residuals;
        mutable std::atomic<ResidualTerms const*> m_lastResidual{nullptr};

#ifdef TENSILELITE_HAS_TILEWRIGHT
        // The most offers whose records prefetchOffers() asks for at once.
        static constexpr size_t MaxOfferPrefetch = 4;

        // Asks for what considerSolution() reads of the kernels the offer loop
        // takes next, ranked[first...], when each passes (numSolutions - found
        // of them, at most MaxOfferPrefetch), level by level: the
        // solution_list entries and the residual rows; the solutions'
        // predicate pointers and the residual term lists; the predicate
        // objects. A level's pointers are read only once the lines of the
        // whole level before it were asked for, so that the misses of these
        // independent heap objects overlap instead of following one another.
        // Reads only what considerSolution() reads; writes nothing.
        void prefetchOffers(std::vector<size_t> const& ranked,
                            size_t                     first,
                            size_t                     found,
                            int                        numSolutions,
                            ResidualTerms const*       residual) const noexcept
        {
            size_t count = MaxOfferPrefetch;
            if(numSolutions > 0)
                count = std::min(count,
                                 static_cast<size_t>(numSolutions)
                                     - std::min(found, static_cast<size_t>(numSolutions)));
            if(first >= ranked.size())
                return;
            size_t const end     = first + std::min(count, ranked.size() - first);
            auto const   own     = [&](size_t i) { return ranked[i] < solution_list.size(); };
            auto const   reduced = [&](size_t position) {
                return residual != nullptr && residual->reduced[position] != 0;
            };
            for(size_t i = first; i < end; i++)
            {
                if(!own(i))
                    continue;
                size_t const position = ranked[i];
                prefetchLines(&solution_list[position], sizeof(solution_list[position]));
                if(residual != nullptr)
                {
                    prefetchLines(&residual->reduced[position], 1);
                    prefetchLines(&residual->terms[position], sizeof(residual->terms[position]));
                }
            }
            for(size_t i = first; i < end; i++)
            {
                if(!own(i))
                    continue;
                size_t const position = ranked[i];
                if(auto const* solution = solution_list[position].second.get())
                {
                    prefetchLines(&solution->hardwarePredicate,
                                  sizeof(solution->hardwarePredicate));
                    if(!reduced(position))
                        prefetchLines(&solution->problemPredicate,
                                      sizeof(solution->problemPredicate));
                }
                if(reduced(position))
                {
                    auto const& terms = residual->terms[position];
                    prefetchLines(terms.data(), terms.size() * sizeof(Term const*));
                }
            }
            for(size_t i = first; i < end; i++)
            {
                if(!own(i))
                    continue;
                size_t const position = ranked[i];
                if(auto const* solution = solution_list[position].second.get())
                {
                    prefetchLines(solution->hardwarePredicate.get(), 64);
                    if(!reduced(position))
                        prefetchLines(solution->problemPredicate.get(), 64);
                }
                if(reduced(position))
                {
                    for(Term const* term : residual->terms[position])
                        prefetchLines(term, 64);
                }
            }
        }

        // The bank pool for the device of `hardware`. Failing to build one
        // leaves tilewright ranking solution_list alone on that device.
        typename TilewrightBank<MySolution>::Pool makeBankPool(MyProblem const& problem,
                                                               Hardware const&  hardware) const
        {
            typename TilewrightBank<MySolution>::Pool pool;
            try
            {
                std::map<int, std::shared_ptr<MySolution>> bank;
                if(tilewright_bank_sources)
                {
                    for(auto const& source : tilewright_bank_sources())
                    {
                        for(auto const& solution : source->findAllSolutions(
                                problem, hardware, SolutionLibrarySearchType::HARDWARE_ONLY))
                            bank.emplace(solution->index, solution);
                    }
                }
                for(auto const& entry : solution_list)
                    bank.erase(entry.first);

                if(Debug::Instance().printDataInit())
                    std::cout << "tilewright bank: " << bank.size() << " kernels after "
                              << solution_list.size() << " Prediction kernels" << std::endl;
                if(bank.empty())
                    return pool;

                pool.bank.reserve(bank.size());
                for(auto& entry : bank)
                    pool.bank.push_back(std::move(entry.second));
                size_t const own = solution_list.size();
                pool.ranker      = TilewrightRanker::make(
                    tilewright_bank->model(),
                    own + pool.bank.size(),
                    [&](size_t i) -> std::shared_ptr<MySolution> const& {
                        return i < own ? solution_list[i].second : pool.bank[i - own];
                    },
                    tilewright_ranker->arch(),
                    true,
                    tilewright_ranker->blocklist(),
                    tilewright_ranker->library(),
                    tilewright_ranker->guards());
                pool.ranker->warnUnresolvedBlocklistNames();
            }
            catch(std::exception const& e)
            {
                std::cerr << "hipBLASLt Warning: the tilewright bank could not be ranked ("
                          << e.what() << "); ranking the Prediction kernels alone.\n";
                pool = {};
            }
            return pool;
        }
#endif
    };
} // namespace TensileLite
