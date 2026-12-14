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
                const bool predicateMatch = hwMatch && swMatch;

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
                    .a_mx_block_size = 0, // MX Data types come from rocroller
                    .b_mx_block_size = 0, // MX Data types come from rocroller
                    .uniform_summation_order
                    = problem.getParams().uniformSummationOrder() != 0,
                };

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
                if(pAMDGPU->analyticalHardware->arch == origami::hardware_t::architecture_t::gfx1201
                   && origami_problem.a_dtype == origami::data_type_t::Int8
                   && origami_problem.b_dtype == origami::data_type_t::Int8
                   && problem.transA() && !problem.transB())
                {
                    calibrateGfx1201Int8Predictions(
                        prediction_result, solution_list, problem, hardware, m, n, k, batch);
                }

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

    private:
        /**
         * Physical latency calibration for gfx1201 (RDNA4, 64 CUs / 32 WGPs, 64 MiB MALL) INT8 TN GEMM.
         * Accounts for runtime Auto-GSU + MBSK/MB reduction cost, 64 MiB MALL reuse vs spill,
         * RDNA4 shared SIMD32 WMMA/VALU issue-slot scaling, and WGM / power-of-two ldd channel camping.
         */
        static void calibrateGfx1201Int8Predictions(
            std::vector<origami::prediction_result_t>&                     results,
            std::vector<std::pair<int, std::shared_ptr<MySolution>>> const& solList,
            MyProblem const&                                               problem,
            Hardware const&                                                hardware,
            size_t                                                         M,
            size_t                                                         N,
            size_t                                                         K,
            size_t                                                         batch)
        {
            constexpr double kMallCapBytes = 38.8608 * 1048576.0;
            const double     dBytes        = static_cast<double>(problem.d().elementBytes());
            const size_t     lddElems      = problem.d().strides().size() > 1 ? problem.d().strides()[1] : M;
            const int64_t    lddBytesInt   = static_cast<int64_t>(static_cast<double>(lddElems) * dBytes);
            const int64_t    pow2Ldd       = lddBytesInt > 0 ? (lddBytesInt & -lddBytesInt) : 0;

            const size_t bFactor  = std::max<size_t>(1, batch);
            const double uniqueAB = static_cast<double>(M * K + N * K);
            const double bBytes   = static_cast<double>(N * K);
            const double minAB    = static_cast<double>(std::min(M * K, N * K));
            const bool   bothLarge = minAB > 20.0 * 1048576.0;
            const size_t tiles128 = ((M + 127) / 128) * ((N + 127) / 128) * bFactor;
            const size_t tiles64  = ((M + 63) / 64) * ((N + 63) / 64) * bFactor;

            for(auto& r : results)
            {
                if(std::isnan(r.latency) || r.config.index >= solList.size())
                    continue;
                const auto& sol = solList[r.config.index].second;
                if(!sol)
                    continue;
                const auto& sm  = sol->sizeMapping;
                const size_t mt0 = std::max<size_t>(1, sm.macroTile.x);
                const size_t mt1 = std::max<size_t>(1, sm.macroTile.y);
                const size_t du  = std::max<size_t>(1, sm.depthU);
                const size_t mi0 = std::max<size_t>(1, sm.matrixInstruction[0] ? sm.matrixInstruction[0] : 16);
                const size_t mi1 = std::max<size_t>(1, sm.matrixInstruction[1] ? sm.matrixInstruction[1] : 16);
                const size_t wgm0 = std::max<size_t>(1, sm.waveGroup[0]);
                const size_t wgn0 = std::max<size_t>(1, sm.waveGroup[1]);
                const size_t lsu  = std::max<size_t>(1, sm.LocalSplitU);
                const size_t waves = wgm0 * wgn0 * lsu;
                const double wt0   = static_cast<double>(std::max<size_t>(1, mt0 / (mi0 * wgm0)));
                const double wt1   = static_cast<double>(std::max<size_t>(1, mt1 / (mi1 * wgn0)));
                const double wtProd = wt0 * wt1;

                const size_t gridM = (M + mt0 - 1) / mt0;
                const size_t gridN = (N + mt1 - 1) / mt1;
                const size_t tiles = std::max<size_t>(1, gridM * gridN * bFactor);
                const size_t gsu   = problem.getParams().gsu() != 0
                                         ? static_cast<size_t>(problem.getParams().gsu())
                                         : std::max<size_t>(1, sol->calculateAutoGSU(problem, &hardware));
                const int    cuOcc = std::max<int>(1, sm.CUOccupancy);
                double       lat   = r.latency;

                // 1. Auto-GSU scaling + workspace reduction cost (non-StreamK solutions enter Origami with split=1)
                if(gsu > 1 && !sm.isStreamK())
                {
                    const double oldWaves  = std::ceil(static_cast<double>(tiles) / 64.0);
                    const double newWaves  = std::ceil(static_cast<double>(tiles * gsu) / 64.0);
                    const double gsuScale  = (newWaves / std::max(oldWaves, 1.0)) / static_cast<double>(gsu);
                    const double kItersSpl = std::max(1.0, std::ceil((static_cast<double>(K) / static_cast<double>(gsu)) / static_cast<double>(du)));
                    lat                    = lat * gsuScale * (1.0 + 0.85 / kItersSpl);
                    const double wsRwBytes = static_cast<double>(M * N * bFactor) * (8.0 * static_cast<double>(gsu) + dBytes);
                    lat += (sm.globalAccumulation == 3) ? (8000.0 + wsRwBytes / 260.0) : (31200.0 + wsRwBytes / 180.0);
                }

                // 2. CUOccupancy=1 adjustments (single-wave <=64 WGs, narrow-N 128x64x128, & 16-wave 256x256 MALL spill)
                if(cuOcc == 1 && du >= 128 && K >= 4096 && (K % du) == 0 && (M <= mt0 || (M % mt0) == 0)
                   && (tiles * gsu <= 64 || (mt0 == 128 && mt1 == 64 && N <= 1024 && tiles * gsu <= 128)))
                    lat *= 0.68;
                else if(waves >= 16 && cuOcc == 1)
                    lat *= (tiles >= 64 && uniqueAB > kMallCapBytes && bothLarge) ? 0.72 : 1.18;

                if(M <= 16 && mt0 == 32 && mt1 >= 32 && du >= 512 && gridM == 1 && (K % du) == 0)
                    lat /= std::sqrt(32.0 / std::max(4.0, static_cast<double>(M)));
                if(mt1 <= 16 && N >= 1024)
                    lat *= 1.20;
                if(mt0 == 48 && (M % 64) == 0)
                    lat *= 1.22;

                // 3. 64 MiB Infinity Cache (MALL) capacity vs large 8/16-wave macro-tiles & deep DepthU
                if(mt0 * mt1 >= 24576)
                {
                    if(tiles >= 64 && uniqueAB > kMallCapBytes && (bothLarge || bBytes >= 48.0 * 1048576.0) && M >= 1024)
                        lat *= 1.0 - 0.14 * std::min(1.0, (uniqueAB - kMallCapBytes) / uniqueAB);
                    else if(M >= 2048 && N >= 2048 && bBytes <= 20.0 * 1048576.0 && mt1 >= 256)
                        lat *= 1.48;
                    else if(uniqueAB <= kMallCapBytes && (K <= 3072 || (tiles < 256 && (tiles % 64) != 0)))
                        lat *= 1.25;
                    if(mt1 == 192 && (N % 128) == 0)
                        lat *= 1.12;
                }
                if(du >= 128 && mt0 * mt1 >= 8192 && !(mt0 == 128 && N <= 1024)
                   && (tiles128 >= 64 || (mt0 == 64 && tiles64 >= 64 && M >= 128)))
                    lat *= 1.25;
                if(du >= 256 && M >= 96 && mt0 * mt1 >= 2048 && ((tiles64 >= 64 && N >= 2048) || tiles128 >= 64))
                    lat *= 1.32;

                // 4. RDNA4 shared SIMD32 issue ceiling & wide-N small/medium-M B-streaming / coalesced epilogue
                if(wtProd < 16.0 && M >= 96 && !(M <= 128 && N >= 3584 && K <= 16384) && !(M <= 256 && N >= 4096 && K <= 2048))
                {
                    const double compShare = std::min(1.0, static_cast<double>(M) / (static_cast<double>(M) + 256.0));
                    lat *= 1.0 + 0.8677 * compShare * ((16.0 - wtProd) / 16.0);
                }
                if(M <= 256 && N >= 3072)
                {
                    const double kItersRaw = static_cast<double>(K) / static_cast<double>(du);
                    if(kItersRaw <= 12.0 && du >= 128)
                        lat *= 1.0 + 0.65 * (12.0 - kItersRaw) / 12.0;
                    if(K <= 16384 && (M <= 128 || K <= 2048) && mt0 == 64 && mt1 == 64 && tiles >= 64
                       && (!sm.SourceSwap || static_cast<double>(sm.gwvwD) * dBytes >= 8.0))
                    {
                        const double dimUndo = std::max(1.0, 64.0 / std::max(16.0, static_cast<double>(M)))
                                               * std::max(1.0, 128.0 / static_cast<double>(du));
                        lat = (lat / std::pow(dimUndo, 1.1058)) * 0.72;
                    }
                }
                if(M >= 192 && M <= 1024 && N >= 4096 && mt0 == 128 && mt1 == 128 && sm.gwvwD >= 8)
                    lat *= 0.72;

                // 5. WorkGroupMapping (WGM), MALL single-wave footprint, and power-of-two ldd channel camping
                const size_t wgmAbs  = std::max<size_t>(1, static_cast<size_t>(std::abs(sm.workGroupMapping)));
                const size_t wgsWave = std::min<size_t>(64, tiles * gsu);
                const size_t mnWave  = std::max<size_t>(1, (wgsWave + gsu - 1) / gsu);
                const size_t slabW   = std::min<size_t>(gridN, wgmAbs);
                const size_t concM   = std::min<size_t>(gridM, std::max<size_t>(1, (mnWave + slabW - 1) / slabW));
                const size_t concN   = std::min<size_t>(gridN, std::max<size_t>(1, std::min(mnWave, slabW) * std::max<size_t>(1, (mnWave + gridM * slabW - 1) / std::max<size_t>(1, gridM * slabW))));
                const double waveWs  = static_cast<double>(concM * std::min(M, mt0) + concN * std::min(N, mt1)) * (static_cast<double>(K) / static_cast<double>(gsu));

                if(waveWs > kMallCapBytes)
                    lat *= 1.0 + 0.90 * ((waveWs - kMallCapBytes) / waveWs);
                if(pow2Ldd >= 16384 && M >= 4096 && gridN >= 4 && K <= 2560)
                {
                    const double cov = std::min(1.0, static_cast<double>(concM * mt0) * dBytes / 32768.0);
                    lat *= 1.0 + 0.85 * (1.0 - cov) * (2048.0 / std::max(static_cast<double>(K), 512.0));
                    if(K <= 1536 && mt1 >= 256)
                        lat *= 1.15;
                }
                if(wgmAbs == 1 && !(pow2Ldd >= 16384 && M >= 4096 && K <= 2560))
                {
                    if(gridM <= 32 && bBytes >= 48.0 * 1048576.0 && M >= 1024 && waveWs <= kMallCapBytes)
                        lat *= 0.92;
                    else if(N <= 1024 && bBytes <= 8.0 * 1048576.0 && M >= 1024 && waveWs <= kMallCapBytes)
                        lat *= 0.93;
                    else
                        lat *= 1.06;
                }

                // 6. Vector width & loop scheduling tie-breakers
                if(sm.grvwA < 16 || sm.grvwB < 16)
                    lat *= (std::min(sm.grvwA, sm.grvwB) <= 4) ? 1.08 : 1.015;
                if(!sm.OneLDSBuffer && sm.PrefetchGlobalRead >= 2 && K >= 4 * du
                   && sol->name().find("_ONLL1_") != std::string::npos)
                    lat *= 0.985;
                if(sm.OneLDSBuffer && mt0 * mt1 >= 16384)
                    lat *= 1.04;

                r.latency = lat;
            }

            std::stable_sort(results.begin(),
                             results.end(),
                             [](origami::prediction_result_t const& a,
                                origami::prediction_result_t const& b) {
                                 if(std::isnan(a.latency))
                                     return false;
                                 if(std::isnan(b.latency))
                                     return true;
                                 return a.latency < b.latency;
                             });
        }
    };
} // namespace TensileLite

