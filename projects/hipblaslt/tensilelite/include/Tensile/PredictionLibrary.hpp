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

            auto considerSolution = [&](std::shared_ptr<MySolution> const& solution) {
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

                if(predicateMatch)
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
                    .a_transpose = problem.transA() ? origami::transpose_t::T : origami::transpose_t::N,
                    .b_transpose = problem.transB() ? origami::transpose_t::T : origami::transpose_t::N,
                    .a_dtype     = datatypeToAnalyticalDatatype(problem.a().dataType()),
                    .b_dtype     = datatypeToAnalyticalDatatype(problem.b().dataType()),
                    .c_dtype     = datatypeToAnalyticalDatatype(problem.c().dataType()),
                    .d_dtype     = datatypeToAnalyticalDatatype(problem.d().dataType()),
                    .mi_dtype    = miDataType,
                    .a_mx_block_size = 0, // MX Data types come from rocroller
                    .b_mx_block_size = 0, // MX Data types come from rocroller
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
                auto       prediction_result = [&] {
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
                   && isGfx1201Fp8DataType(origami_problem.a_dtype)
                   && isGfx1201Fp8DataType(origami_problem.b_dtype)
                   && problem.transA() && !problem.transB())
                {
                    calibrateGfx1201Fp8Predictions(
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
                    considerSolution(solution_list[r.config.index].second);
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
                        considerSolution(solution_list[r.config.index].second);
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
        static bool isGfx1201Fp8DataType(origami::data_type_t dt)
        {
            return dt == origami::data_type_t::Float8
                   || dt == origami::data_type_t::BFloat8
                   || dt == origami::data_type_t::Float8BFloat8
                   || dt == origami::data_type_t::BFloat8Float8;
        }

        /**
         * Physical latency calibration for gfx1201 (RDNA4, 64 CUs / 32 WGPs, 8 MiB L2, 64 MiB MALL)
         * FP8 TN GEMM. Models runtime Auto-GSU / MBSK workspace reduction cost, RDNA4 32-WGP wave
         * distribution, 8 MiB L2 & 64 MiB MALL asymmetric operand reloads, sub-cacheline GRVW
         * coalescing pressure, and WorkGroupMapping / power-of-two ldd channel anti-camping.
         */
        static void calibrateGfx1201Fp8Predictions(
            std::vector<origami::prediction_result_t>&                       results,
            std::vector<std::pair<int, std::shared_ptr<MySolution>>> const&  solList,
            MyProblem const&                                                 problem,
            Hardware const&                                                  hardware,
            size_t                                                           M,
            size_t                                                           N,
            size_t                                                           K,
            size_t                                                           batch)
        {
            constexpr double kL2CapBytes   = 6.0 * 1048576.0;
            constexpr double kMallCapBytes = 39.0 * 1048576.0;
            const double     dBytes        = static_cast<double>(problem.d().elementBytes());
            const size_t     lddElems      = problem.d().strides().size() > 1 ? problem.d().strides()[1] : M;
            const int64_t    lddBytesInt   = static_cast<int64_t>(static_cast<double>(lddElems) * dBytes);
            const int64_t    pow2Ldd       = lddBytesInt > 0 ? (lddBytesInt & -lddBytesInt) : 0;

            const size_t bFactor   = std::max<size_t>(1, batch);
            const double aBytes    = static_cast<double>(M * K);
            const double bBytes    = static_cast<double>(N * K);
            const double uniqueAB  = aBytes + bBytes;
            const size_t minMN     = std::min(M, N);
            const size_t maxMN     = std::max(M, N);
            const size_t tiles128  = ((M + 127) / 128) * ((N + 127) / 128) * bFactor;
            const size_t tiles64   = ((M + 63) / 64) * ((N + 63) / 64) * bFactor;

            for(auto& r : results)
            {
                if(std::isnan(r.latency) || r.config.index >= solList.size())
                    continue;
                const auto& sol = solList[r.config.index].second;
                if(!sol)
                    continue;
                const auto&  sm    = sol->sizeMapping;
                const size_t mt0   = std::max<size_t>(1, sm.macroTile.x);
                const size_t mt1   = std::max<size_t>(1, sm.macroTile.y);
                const size_t du    = std::max<size_t>(1, sm.depthU);
                const size_t wgm0  = std::max<size_t>(1, sm.waveGroup[0]);
                const size_t wgn0  = std::max<size_t>(1, sm.waveGroup[1]);
                const size_t lsu   = std::max<size_t>(1, sm.LocalSplitU);
                const size_t waves = wgm0 * wgn0 * lsu;

                const size_t gridM = (M + mt0 - 1) / mt0;
                const size_t gridN = (N + mt1 - 1) / mt1;
                const size_t tiles = std::max<size_t>(1, gridM * gridN * bFactor);
                const size_t gsu   = problem.getParams().gsu() != 0
                                         ? static_cast<size_t>(problem.getParams().gsu())
                                         : std::max<size_t>(1, sol->calculateAutoGSU(problem, &hardware));
                const int    cuOcc = std::max<int>(1, sm.CUOccupancy);
                double       lat   = r.latency;

                // 1. Universal fallback & sub-cacheline GlobalReadVectorWidth coalescing physics
                const auto minGrvw = std::min(sm.grvwA, sm.grvwB);
                if(sm.grvwA == 1 || sm.grvwB == 1)
                    lat *= 4.0;
                else if(sm.grvwA <= 4 && sm.grvwB <= 4)
                    lat *= 1.55;
                else if(minGrvw <= 4)
                {
                    if(minMN > 96)
                        lat *= 1.18;
                    else if(K >= 4096)
                        lat *= 1.32;
                    else if(K <= 1536 && maxMN >= 4096)
                        lat *= 0.65;
                }
                else if(minGrvw <= 8)
                    lat *= 1.015;

                // 2. Auto-GSU scaling + MBSK/MultipleBuffer reduction cost, & static GSU=1 fast path
                if(gsu > 1 && !sm.isStreamK())
                {
                    const double oldWaves  = std::ceil(static_cast<double>(tiles) / 64.0);
                    const double newWaves  = std::ceil(static_cast<double>(tiles * gsu) / 64.0);
                    const double gsuScale  = (newWaves / std::max(oldWaves, 1.0)) / static_cast<double>(gsu);
                    const double kItersSpl = std::max(
                        1.0, std::ceil((static_cast<double>(K) / static_cast<double>(gsu)) / static_cast<double>(du)));
                    lat                    = lat * gsuScale * (1.0 + 0.80 / kItersSpl);
                    const double wsRwBytes = static_cast<double>(M * N * bFactor) * (8.0 * static_cast<double>(gsu) + dBytes);
                    lat += (sm.globalAccumulation == 3) ? (7500.0 + wsRwBytes / 260.0) : (29000.0 + wsRwBytes / 180.0);
                }
                else if(sm.globalSplitU == 1 && tiles >= static_cast<size_t>(64 * cuOcc) && K >= 4096
                        && minMN >= 256 && dBytes <= 2.0)
                {
                    lat *= 0.94;
                }

                // 3. RDNA4 32-WGP wave distribution & CUOccupancy=1 adjustment
                if(waves == 8 && cuOcc >= 2 && gsu == 1 && tiles >= 24 && tiles < 64 && K >= 3072 && minMN <= 256)
                {
                    const double wgpActive = std::min(32.0, static_cast<double>(tiles));
                    lat *= (static_cast<double>(tiles) / 64.0) / (wgpActive / 32.0) * 1.02;
                }
                else if(waves >= 16 && cuOcc == 1)
                {
                    if(gsu == 1 && K >= 4096 && minMN >= 512 && maxMN >= 4096 && (tiles >= 64 || tiles == 32))
                        lat *= (tiles == 32) ? 0.68 : 0.84;
                    else if(tiles < 48)
                        lat *= 1.18;
                }

                if(minMN <= 16 && mt0 == 32 && mt1 == 32 && du >= 256 && K >= 4096 && (K % du) == 0)
                {
                    lat /= std::sqrt(32.0 / std::max(4.0, static_cast<double>(minMN)));
                    if(du >= 512 && maxMN <= 1024)
                        lat *= 0.72;
                }

                // 4. 8 MiB L2 & 64 MiB MALL asymmetric operand reloads & DepthU saturation physics
                if(aBytes >= kL2CapBytes && bBytes <= kL2CapBytes && K >= 3072)
                {
                    const double reloadPen = std::min(
                        2.0, static_cast<double>(gridN - 1) * std::min(1.0, aBytes / (32.0 * 1048576.0)));
                    lat *= 1.0 + 0.24 * reloadPen;
                    if(gsu == 1 && gridN == 1 && mt1 >= N && N >= 96)
                        lat *= 0.82;
                }
                else if(bBytes >= kL2CapBytes && aBytes <= kL2CapBytes && K >= 3072)
                {
                    const double reloadPen = std::min(
                        2.0, static_cast<double>(gridM - 1) * std::min(1.0, bBytes / (32.0 * 1048576.0)));
                    lat *= 1.0 + 0.24 * reloadPen;
                    if(gsu == 1 && gridM == 1 && mt0 >= M && M >= 96)
                        lat *= 0.82;
                }
                else if(aBytes > kMallCapBytes && bBytes <= 0.58 * kMallCapBytes && K >= 4096)
                {
                    lat *= 1.0 + 0.08 * std::min(4.0, static_cast<double>(gridN - 1));
                }
                else if(bBytes > kMallCapBytes && aBytes <= 0.58 * kMallCapBytes && K >= 4096)
                {
                    lat *= 1.0 + 0.08 * std::min(4.0, static_cast<double>(gridM - 1));
                }

                if(du >= 256)
                {
                    if(minMN <= 16 && K >= 4096 && du >= 512)
                        lat *= 0.85;
                    else if(minMN >= 192 && tiles64 >= 32 && !(N == 192 && K >= 4096 && mt0 >= 128 && mt1 == 32))
                        lat *= 1.38;
                    else if(minMN >= 96 && maxMN >= 2048
                            && !((N <= 256 && mt1 >= N && gridM >= 8) || (M <= 256 && mt0 >= M && gridN >= 8)))
                        lat *= 1.24;
                }
                else if(du == 128 && mt0 * mt1 >= 8192 && tiles128 >= 32)
                {
                    lat *= 1.20;
                }

                if(K <= 1536 && maxMN >= 4096)
                {
                    if(minMN <= 512 && mt0 * mt1 >= 32768)
                        lat *= 1.18;
                    if(minMN <= 256 && mt0 * mt1 >= 16384 && tiles <= 128)
                        lat *= 1.20;
                    else if(minMN == 256 && du == 128
                            && ((N == 256 && mt0 >= 128 && mt1 == 32) || (M == 256 && mt1 >= 128 && mt0 == 32)))
                        lat *= 0.78;
                }

                if(gsu == 1
                   && ((mt1 == 192 && N >= 192 && (N % 192) == 0 && (N % 128) != 0)
                       || (mt0 == 192 && M >= 192 && (M % 192) == 0 && (M % 128) != 0)))
                    lat *= 0.78;
                else if((mt1 == 192 && (N % 128) == 0) || (mt0 == 192 && (M % 128) == 0))
                    lat *= 1.08;
                if((mt0 == 48 && (M % 64) == 0) || (mt1 == 48 && (N % 64) == 0))
                    lat *= 1.18;
                if((mt0 == 80 && (M % 64) == 0) || (mt1 == 80 && (N % 64) == 0))
                    lat *= 1.10;

                if(K >= 4096 && M >= 512 && M <= 1024 && N >= 512 && N <= 1024 && mt0 == mt1
                   && ((mt0 == 64 && du == 128) || (mt0 == 128 && du == 64)))
                    lat *= 0.86;

                // 5. WorkGroupMapping (WGM), MALL wave-footprint, & power-of-two ldd channel anti-camping
                const int    wgmVal  = sm.workGroupMapping;
                const size_t wgmAbs  = std::max<size_t>(1, static_cast<size_t>(std::abs(wgmVal)));
                const size_t wgsWave = std::min<size_t>(64, tiles * gsu);
                const size_t mnWave  = std::max<size_t>(1, (wgsWave + gsu - 1) / gsu);
                size_t       concM   = 1;
                size_t       concN   = 1;
                if(wgmVal >= 0)
                {
                    const size_t slabN = std::min<size_t>(gridN, wgmAbs);
                    concM              = std::min<size_t>(gridM, std::max<size_t>(1, (mnWave + slabN - 1) / slabN));
                    concN              = std::min<size_t>(
                        gridN,
                        std::max<size_t>(1,
                                         std::min<size_t>(mnWave, slabN)
                                             * std::max<size_t>(
                                                 1, (mnWave + gridM * slabN - 1) / std::max<size_t>(1, gridM * slabN))));
                }
                else
                {
                    const size_t slabM = std::min<size_t>(gridM, wgmAbs);
                    concN              = std::min<size_t>(gridN, std::max<size_t>(1, (mnWave + slabM - 1) / slabM));
                    concM              = std::min<size_t>(
                        gridM,
                        std::max<size_t>(1,
                                         std::min<size_t>(mnWave, slabM)
                                             * std::max<size_t>(
                                                 1, (mnWave + gridN * slabM - 1) / std::max<size_t>(1, gridN * slabM))));
                }
                const double waveWs = static_cast<double>(concM * std::min(M, mt0) + concN * std::min(N, mt1))
                                      * (static_cast<double>(K) / static_cast<double>(gsu));

                if(waveWs > kMallCapBytes)
                    lat *= 1.0 + 0.90 * ((waveWs - kMallCapBytes) / waveWs);

                const bool lddCamp = (pow2Ldd >= 16384 && M >= 4096 && gridN >= 4 && K <= 2560);
                if(lddCamp)
                {
                    const double cov = std::min(1.0, static_cast<double>(concM * mt0) * dBytes / 32768.0);
                    lat *= 1.0 + 0.70 * (1.0 - cov) * (2048.0 / std::max(static_cast<double>(K), 512.0));
                    if(dBytes >= 4.0 && mt1 >= 256)
                        lat *= 1.12;
                }

                if(wgmVal == 1)
                {
                    if(lddCamp)
                        lat *= 0.95;
                    else if(waveWs <= kMallCapBytes && bBytes >= 32.0 * 1048576.0 && aBytes <= 36.0 * 1048576.0
                            && gridM <= 64)
                        lat *= 0.95;
                    else if(waveWs <= kMallCapBytes && bBytes >= 64.0 * 1048576.0 && aBytes <= 68.0 * 1048576.0
                            && gridM <= 64)
                        lat *= 0.965;
                    else
                        lat *= 1.015;
                }
                else if(wgmVal == 4)
                    lat *= (uniqueAB > kMallCapBytes && tiles >= 64) ? 0.975 : 0.985;
                else if(wgmVal == 8)
                    lat *= (minMN >= 512 && tiles >= 64 && !lddCamp) ? 0.982 : 0.988;
                else if(wgmVal == 16)
                    lat *= 1.005;
                else if(wgmVal < 0)
                    lat *= (M <= 512 && N >= 4096 && K >= 4096) ? 0.980 : (M > 1024 ? 1.25 : 1.04);

                if(sm.staggerUMapping == 3)
                    lat *= 0.97;
                if(!sm.OneLDSBuffer && sm.PrefetchGlobalRead >= 2 && K >= 4 * du
                   && sol->name().find("_ONLL1_") != std::string::npos)
                    lat *= 0.988;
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

