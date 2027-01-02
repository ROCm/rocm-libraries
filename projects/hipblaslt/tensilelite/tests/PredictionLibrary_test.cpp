/*******************************************************************************
 *
 * MIT License
 *
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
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

// Host-only tests for ProblemPredictionLibrary deserialization: the Prediction
// node stores a table of solution indices, then MappingTraits copies each
// resolved ContractionSolution's SizeMapping into an aligned origami::config_t.
// These tests pin clusterDim x/y/z -> origami cluster_dim m/n/k, including the
// default {1,1,1} when SizeMapping never sets the field.

#include <gtest/gtest.h>

#include <limits>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include <Tensile/AMDGPUPredicates.hpp>
#include <Tensile/ContractionLibrary.hpp>
#include <Tensile/ContractionSolution.hpp>
#include <Tensile/ContractionTaskPredicates.hpp>
#include <Tensile/MLPClassification.hpp>
#include <Tensile/MasterSolutionLibrary.hpp>

#if defined(TENSILE_MSGPACK)
#include <Tensile/msgpack/MessagePack.hpp>
#include <msgpack.hpp>
#elif defined(TENSILE_YAML)
#include <Tensile/llvm/YAML.hpp>
#else
#error "PredictionLibrary_test requires TENSILE_MSGPACK or TENSILE_YAML"
#endif

using namespace TensileLite;

namespace
{
    std::shared_ptr<ContractionSolution> makeMappedSolution(int index)
    {
        auto solution            = std::make_shared<ContractionSolution>();
        solution->index          = index;
        solution->kernelName     = "cluster-dim-probe";
        solution->sizeMapping.macroTile         = TensileLite::dim3(256, 256, 1);
        solution->sizeMapping.depthU            = 64;
        solution->sizeMapping.matrixInstruction = {16, 16, 16, 1};
        solution->sizeMapping.CUOccupancy       = 4;
        solution->sizeMapping.workGroupMapping  = 1;
        return solution;
    }

    std::shared_ptr<ContractionSolution> makeMappedSolution(int index, TensileLite::dim3 clusterDim)
    {
        auto solution                    = makeMappedSolution(index);
        solution->sizeMapping.clusterDim = clusterDim;
        return solution;
    }

    // A split-K multiple-buffer solution: needs GSU partial tiles of workspace and
    // carries the WorkspaceCheck task predicate, as TensileCreateLibrary emits it.
    std::shared_ptr<ContractionSolution> makeSplitKSolution(int index)
    {
        auto solution                               = makeMappedSolution(index);
        solution->sizeMapping.globalSplitU          = 4;
        solution->sizeMapping.workspaceSizePerElemC = 4;
        solution->taskPredicate = std::make_shared<Predicates::Contraction::WorkspaceCheck>();
        return solution;
    }

    void expectClusterDim(origami::config_t const& cfg, TensileLite::dim3 const& clusterDim)
    {
        // Tensile SizeMapping is {x,y,z}; Origami dim3_t is {m,n,k}.
        EXPECT_EQ(cfg.cluster_dim.m, clusterDim.x);
        EXPECT_EQ(cfg.cluster_dim.n, clusterDim.y);
        EXPECT_EQ(cfg.cluster_dim.k, clusterDim.z);
    }

    // Fills `lib` in place: ProblemPredictionLibrary is not copyable (std::atomic).
    void loadPredictionLibrary(std::vector<int> const&              table,
                               SolutionMap<ContractionSolution>&    solutions,
                               ContractionProblemPredictionLibrary& lib)
    {
        LibraryIOContext<ContractionSolution> ctx{"", {}, &solutions};

#if defined(TENSILE_MSGPACK)
        msgpack::sbuffer buffer;
        msgpack::pack(buffer, std::map<std::string, std::vector<int>>{{"table", table}});
        auto handle = msgpack::unpack(buffer.data(), buffer.size());

        Serialization::MessagePackInput input(handle.get(), &ctx);
        input.input(lib);

        std::string errors;
        for(auto const& err : input.error)
        {
            if(!errors.empty())
                errors += "; ";
            errors += err;
        }
        EXPECT_TRUE(input.error.empty()) << errors;
#elif defined(TENSILE_YAML)
        std::ostringstream yaml;
        yaml << "table: [";
        for(size_t i = 0; i < table.size(); ++i)
        {
            if(i != 0)
                yaml << ", ";
            yaml << table[i];
        }
        yaml << "]\n";

        llvm::yaml::Input yin(llvm::StringRef(yaml.str()), &ctx);
        yin >> lib;
        EXPECT_FALSE(yin.error()) << yin.error().message();
#endif
    }
}

TEST(PredictionLibraryTest, DenseLayerWeightsAreReadableByConsumers)
{
    const std::vector<float>            weights{1.0f, -2.0f, 3.0f, 4.0f, 5.0f, -6.0f};
    const MLPClassification::DenseLayer layer(weights, {0.5f, -0.5f});
    EXPECT_EQ(layer.weights(), weights);
}

TEST(PredictionLibraryTest, CopiesClusterDimIntoOrigamiConfig)
{
    auto solution = makeMappedSolution(42, TensileLite::dim3(2, 4, 1));

    SolutionMap<ContractionSolution> solutions;
    solutions.emplace(42, solution);

    ContractionProblemPredictionLibrary lib;
    loadPredictionLibrary({42}, solutions, lib);
    ASSERT_EQ(lib.solution_list.size(), 1u);
    ASSERT_EQ(lib.origami_config_list.size(), 1u);
    EXPECT_EQ(lib.solution_list[0].first, 42);
    EXPECT_EQ(lib.solution_list[0].second, solution);

    expectClusterDim(lib.origami_config_list[0], solution->sizeMapping.clusterDim);
    EXPECT_EQ(lib.origami_config_list[0].cluster_dim, (origami::dim3_t{2, 4, 1}));
}

TEST(PredictionLibraryTest, DeviceScalarAlphaFiltersUnadvertisedSolutions)
{
    // Exercise ranking without querying a physical GPU.
    hip::HipAMDGPU hardware;
    hardware.processor = AMDGPU::Processor::gfx950;
    hardware.computeUnitCount = 256;
    hardware.deviceName = "device-alpha-selection-test";
    hardware.analyticalHardware = std::make_shared<origami::hardware_t>(
        origami::hardware_t::architecture_t::gfx950,
        256, 163840, 262144, 8, 1.0, 1.0, 1.0, 4000000, 1.2, 1,
        std::make_tuple(0.0, 0.008, 0.0));

    auto legacy                          = makeMappedSolution(0);
    auto scalar                          = makeMappedSolution(1);
    legacy->sizeMapping.macroTile        = TensileLite::dim3(64, 64, 1);
    legacy->sizeMapping.depthU           = 64;
    scalar->sizeMapping.macroTile        = TensileLite::dim3(512, 512, 1);
    scalar->sizeMapping.depthU           = 256;
    legacy->problemType.useScaleAlphaVec = 1;
    scalar->problemType.useScaleAlphaVec = 5;
    SolutionMap<ContractionSolution>    solutions{{0, legacy}, {1, scalar}};
    ContractionProblemPredictionLibrary lib;
    loadPredictionLibrary({0, 1}, solutions, lib);
    auto problem
        = ContractionProblemGemm::GEMM(false, false, 256, 256, 64, 256, 64, 256, 1.0, false, 1);
    problem.setUseScaleAlphaVec(1);
    problem.setComputeInputTypeA(rocisa::DataType::Float);
    problem.setComputeInputTypeB(rocisa::DataType::Float);
    auto selected = lib.findTopSolutions(problem, hardware, 1);
    ASSERT_EQ(selected.size(), 1u);
    EXPECT_EQ(selected.front(), legacy);

    problem.setParams().setDeviceScalarAlpha(true);
    selected = lib.findTopSolutions(problem, hardware, 1);
    ASSERT_EQ(selected.size(), 1u);
    EXPECT_EQ(selected.front(), scalar);
    scalar->problemType.useScaleAlphaVec = 0;
    EXPECT_TRUE(lib.findTopSolutions(problem, hardware, 2).empty());
}

TEST(PredictionLibraryTest, MlpDeviceScalarAlphaFiltersUnadvertisedSolutions)
{
    const AMDGPU hardware(AMDGPU::Processor::gfx900, 64, "selection test");
    auto legacy = makeMappedSolution(0);
    auto scalar = makeMappedSolution(1);
    legacy->libraryLogicIndex = 0;
    scalar->libraryLogicIndex = 1;
    legacy->problemType.useScaleAlphaVec = 1;
    scalar->problemType.useScaleAlphaVec = 5;
    MLPClassificationLibrary<ContractionProblemGemm> lib;
    lib.solutionmap = {{0, legacy}, {1, scalar}};
    lib.probFeatures = {std::make_shared<MLFeatures::FreeSizeA>(),
                        std::make_shared<MLFeatures::FreeSizeB>(),
                        std::make_shared<MLFeatures::BatchSize>(),
                        std::make_shared<MLFeatures::BoundSize>()};
    lib.model = std::make_shared<MLPClassification::MLPNet>();
    lib.model->scaler.mean.assign(12, 0.0f);
    lib.model->scaler.scale.assign(12, 1.0f);
    // Rank the unsupported solution first, then fall through to the capable one.
    lib.model->dense = MLPClassification::DenseLayer(std::vector<float>(24, 0.0f), {2.0f, 1.0f});
    ASSERT_TRUE(lib.model->valid());
    auto problem = ContractionProblemGemm::GEMM(false, false, 4, 4, 4, 4, 4, 4, 1.0, false, 1);
    problem.setUseScaleAlphaVec(1);
    ASSERT_EQ(lib.findTopSolutions(problem, hardware, 2).size(), 2u);

    problem.setParams().setDeviceScalarAlpha(true);
    auto selected = lib.findTopSolutions(problem, hardware, 2);
    ASSERT_EQ(selected.size(), 1u);
    EXPECT_EQ(selected.front(), scalar);
    scalar->problemType.useScaleAlphaVec = 0;
    EXPECT_TRUE(lib.findTopSolutions(problem, hardware, 2).empty());
}

// ROCM-34287: with uniform summation order off, the heuristic returned split-K
// solutions needing more workspace than the caller allowed (0 bytes).
TEST(PredictionLibraryTest, WorkspaceCheckFiltersWithUniformSummationOrderOff)
{
    hip::HipAMDGPU hardware;
    hardware.processor = AMDGPU::Processor::gfx950;
    hardware.computeUnitCount = 256;
    hardware.deviceName = "workspace-selection-test";
    hardware.analyticalHardware = std::make_shared<origami::hardware_t>(
        origami::hardware_t::architecture_t::gfx950,
        256, 163840, 262144, 8, 1.0, 1.0, 1.0, 4000000, 1.2, 1,
        std::make_tuple(0.0, 0.008, 0.0));

    auto fits   = makeMappedSolution(0);
    auto splitK = makeSplitKSolution(1);
    SolutionMap<ContractionSolution> solutions{{0, fits}, {1, splitK}};
    ContractionProblemPredictionLibrary lib;
    loadPredictionLibrary({0, 1}, solutions, lib);
    auto problem = ContractionProblemGemm::GEMM(false, false, 256, 256, 64,
                                               256, 64, 256, 1.0, false, 1);
    problem.setComputeInputTypeA(rocisa::DataType::Float);
    problem.setComputeInputTypeB(rocisa::DataType::Float);
    problem.setParams().setUniformSummationOrder(false);
    problem.setParams().setGSU(4); // Fixed split count: workspace sizing needs no auto-GSU model.

    problem.setWorkspaceSize(std::numeric_limits<size_t>::max());
    ASSERT_EQ(lib.findTopSolutions(problem, hardware, 2).size(), 2u);

    problem.setWorkspaceSize(0);
    auto selected = lib.findTopSolutions(problem, hardware, 2);
    ASSERT_EQ(selected.size(), 1u);
    EXPECT_EQ(selected.front(), fits);
}

TEST(PredictionLibraryTest, MlpWorkspaceCheckFiltersWithUniformSummationOrderOff)
{
    const AMDGPU hardware(AMDGPU::Processor::gfx900, 64, "workspace selection test");
    auto splitK = makeSplitKSolution(0);
    auto fits   = makeMappedSolution(1);
    splitK->libraryLogicIndex = 0;
    fits->libraryLogicIndex   = 1;
    MLPClassificationLibrary<ContractionProblemGemm> lib;
    lib.solutionmap = {{0, splitK}, {1, fits}};
    lib.probFeatures = {std::make_shared<MLFeatures::FreeSizeA>(),
                        std::make_shared<MLFeatures::FreeSizeB>(),
                        std::make_shared<MLFeatures::BatchSize>(),
                        std::make_shared<MLFeatures::BoundSize>()};
    lib.model = std::make_shared<MLPClassification::MLPNet>();
    lib.model->scaler.mean.assign(12, 0.0f);
    lib.model->scaler.scale.assign(12, 1.0f);
    // Rank the split-K solution first, then fall through to the one that fits.
    lib.model->dense = MLPClassification::DenseLayer(std::vector<float>(24, 0.0f), {2.0f, 1.0f});
    ASSERT_TRUE(lib.model->valid());
    auto problem = ContractionProblemGemm::GEMM(false, false, 4, 4, 4, 4, 4, 4, 1.0, false, 1);
    problem.setParams().setUniformSummationOrder(false);
    problem.setParams().setGSU(4); // Fixed split count: workspace sizing needs no auto-GSU model.

    problem.setWorkspaceSize(std::numeric_limits<size_t>::max());
    ASSERT_EQ(lib.findTopSolutions(problem, hardware, 2).size(), 2u);

    problem.setWorkspaceSize(0);
    auto selected = lib.findTopSolutions(problem, hardware, 2);
    ASSERT_EQ(selected.size(), 1u);
    EXPECT_EQ(selected.front(), fits);
}

TEST(PredictionLibraryTest, DefaultClusterDimWhenUnset)
{
    auto solution = makeMappedSolution(42);
    EXPECT_EQ(solution->sizeMapping.clusterDim.x, 1u);
    EXPECT_EQ(solution->sizeMapping.clusterDim.y, 1u);
    EXPECT_EQ(solution->sizeMapping.clusterDim.z, 1u);

    SolutionMap<ContractionSolution> solutions;
    solutions.emplace(42, solution);

    ContractionProblemPredictionLibrary lib;
    loadPredictionLibrary({42}, solutions, lib);
    ASSERT_EQ(lib.origami_config_list.size(), 1u);
    expectClusterDim(lib.origami_config_list[0], TensileLite::dim3(1, 1, 1));
}

TEST(PredictionLibraryTest, ClusterDimAxesAreNotSwapped)
{
    auto solution = makeMappedSolution(42, TensileLite::dim3(2, 1, 1));

    SolutionMap<ContractionSolution> solutions;
    solutions.emplace(42, solution);

    ContractionProblemPredictionLibrary lib;
    loadPredictionLibrary({42}, solutions, lib);
    ASSERT_EQ(lib.origami_config_list.size(), 1u);

    auto const& cfg = lib.origami_config_list[0];
    expectClusterDim(cfg, TensileLite::dim3(2, 1, 1));
    EXPECT_NE(cfg.cluster_dim, (origami::dim3_t{1, 2, 1}));
}

TEST(PredictionLibraryTest, ClusterDimStaysIndexAlignedWithSolutionList)
{
    auto clustered = makeMappedSolution(42, TensileLite::dim3(2, 4, 1));
    auto plain     = makeMappedSolution(7);

    SolutionMap<ContractionSolution> solutions;
    solutions.emplace(42, clustered);
    solutions.emplace(7, plain);

    ContractionProblemPredictionLibrary lib;
    loadPredictionLibrary({42, 7}, solutions, lib);
    ASSERT_EQ(lib.solution_list.size(), 2u);
    ASSERT_EQ(lib.origami_config_list.size(), 2u);

    EXPECT_EQ(lib.solution_list[0].first, 42);
    EXPECT_EQ(lib.solution_list[1].first, 7);
    expectClusterDim(lib.origami_config_list[0], TensileLite::dim3(2, 4, 1));
    expectClusterDim(lib.origami_config_list[1], TensileLite::dim3(1, 1, 1));
}

TEST(PredictionLibraryTest, LegacyNonTemporalBecomesOrigamiCacheHint)
{
    auto solution                      = makeMappedSolution(42);
    solution->sizeMapping.nonTemporalA = 4;
    solution->sizeMapping.nonTemporalB = 0;

    SolutionMap<ContractionSolution> solutions;
    solutions.emplace(42, solution);

    ContractionProblemPredictionLibrary lib;
    loadPredictionLibrary({42}, solutions, lib);
    ASSERT_EQ(lib.origami_config_list.size(), 1u);
    EXPECT_EQ(lib.origami_config_list[0].cache_hints_a, 4);
    EXPECT_EQ(lib.origami_config_list[0].cache_hints_b, 0);
}

TEST(PredictionLibraryTest, TemporalHintsOverrideLegacyNonTemporal)
{
    auto solution                         = makeMappedSolution(42);
    solution->sizeMapping.hasTemporalHint = true;
    solution->sizeMapping.temporalHintA   = 1;
    solution->sizeMapping.temporalHintB   = 2;
    solution->sizeMapping.nonTemporalA    = 0;
    solution->sizeMapping.nonTemporalB    = 4;

    SolutionMap<ContractionSolution> solutions;
    solutions.emplace(42, solution);

    ContractionProblemPredictionLibrary lib;
    loadPredictionLibrary({42}, solutions, lib);
    ASSERT_EQ(lib.origami_config_list.size(), 1u);
    EXPECT_EQ(lib.origami_config_list[0].cache_hints_a, 4);
    EXPECT_EQ(lib.origami_config_list[0].cache_hints_b, 0);
}

// cacheHintA/B only treat temporal hints 1 (TH_NT) and 3 (TH_LU / TH_WB) as
// non-temporal. TH_NT_RT, TH_RT_NT, TH_NT_HT, and TH_NT_WB (4-7) stay cached,
// and that mapping overrides a legacy non-temporal value.
TEST(PredictionLibraryTest, UnmappedTemporalHintsStayCached)
{
    struct Case
    {
        int hint;
        int cache;
    };
    // 3 is the other non-temporal encoding. 4-7 currently collapse to 0.
    Case const cases[] = {{3, 4}, {4, 0}, {5, 0}, {6, 0}, {7, 0}};

    for(auto const& c : cases)
    {
        auto solution                         = makeMappedSolution(42);
        solution->sizeMapping.hasTemporalHint = true;
        solution->sizeMapping.temporalHintA   = c.hint;
        solution->sizeMapping.temporalHintB   = c.hint;
        solution->sizeMapping.nonTemporalA    = 4;
        solution->sizeMapping.nonTemporalB    = 4;

        SolutionMap<ContractionSolution> solutions;
        solutions.emplace(42, solution);

        ContractionProblemPredictionLibrary lib;
        loadPredictionLibrary({42}, solutions, lib);
        ASSERT_EQ(lib.origami_config_list.size(), 1u) << "temporalHint " << c.hint;
        EXPECT_EQ(lib.origami_config_list[0].cache_hints_a, c.cache) << "temporalHint " << c.hint;
        EXPECT_EQ(lib.origami_config_list[0].cache_hints_b, c.cache) << "temporalHint " << c.hint;
    }
}

// gfx1250 kernel knobs the latency model reads: tensor DMA, GL2 prefetch, local-read prefetch,
// the solution's own workgroup mapping, cluster sharing, and the store cache hint.
TEST(PredictionLibraryTest, Gfx1250KnobsReachOrigamiConfig)
{
    auto solution                                  = makeMappedSolution(42);
    solution->sizeMapping.TDMInst                  = 3;
    solution->sizeMapping.TDMFuse                  = 1;
    solution->sizeMapping.PrefetchGL2              = 2;
    solution->sizeMapping.PrefetchLocalRead        = 1;
    solution->sizeMapping.HalfPLR                  = 3;
    solution->sizeMapping.Multicast                = 1;
    solution->sizeMapping.workGroupMappingXCC      = 8;
    solution->sizeMapping.workGroupMappingXCCGroup = -1;
    solution->sizeMapping.hasTemporalHint          = true;
    solution->sizeMapping.temporalHintA            = 2;
    solution->sizeMapping.temporalHintB            = 3;
    solution->sizeMapping.temporalHintD            = 1;
    solution->sizeMapping.NonTemporalD             = 2;

    SolutionMap<ContractionSolution> solutions;
    solutions.emplace(42, solution);

    ContractionProblemPredictionLibrary lib;
    loadPredictionLibrary({42}, solutions, lib);
    ASSERT_EQ(lib.origami_config_list.size(), 1u);
    auto const& config = lib.origami_config_list[0];
    auto const& tp     = config.tensile();
    EXPECT_EQ(tp.tdm_inst, 3);
    EXPECT_EQ(tp.tdm_fuse, 1);
    EXPECT_EQ(tp.prefetch_gl2, 2);
    EXPECT_EQ(tp.prefetch_local_read, 1);
    EXPECT_EQ(tp.half_plr, 3);
    EXPECT_TRUE(tp.multicast);
    EXPECT_EQ(tp.workgroup_mapping_xcc, 8);
    EXPECT_EQ(tp.workgroup_mapping_xcc_group, -1);
    EXPECT_EQ(tp.temporal_hint_a, 2);
    EXPECT_EQ(tp.temporal_hint_b, 3);
    EXPECT_EQ(tp.temporal_hint_d, 1);
    // On TemporalHint archs NonTemporalD is a scope selector; TemporalHintD carries the hint.
    EXPECT_EQ(config.cache_hints_d, 4);
}

// The Stream-K launch inputs Origami models the launch with (and OLC's features read) are the
// kernel's own: its per-element workspace and whether it hands out per-tile extra iterations.
TEST(PredictionLibraryTest, StreamKLaunchInputsReachOrigamiConfig)
{
    auto plain                                     = makeMappedSolution(7);
    auto streamK                                   = makeMappedSolution(8);
    streamK->sizeMapping.workspaceSizePerElemC     = 4;
    streamK->internalArgsSupport.perTileExtraIters = true;

    SolutionMap<ContractionSolution>    solutions{{7, plain}, {8, streamK}};
    ContractionProblemPredictionLibrary lib;
    loadPredictionLibrary({7, 8}, solutions, lib);
    ASSERT_EQ(lib.origami_config_list.size(), 2u);
    EXPECT_EQ(lib.origami_config_list[0].workspace_size_per_elem_c, 0u);
    EXPECT_FALSE(lib.origami_config_list[0].tensile().stream_k_per_tile_extra_iters);
    EXPECT_EQ(lib.origami_config_list[1].workspace_size_per_elem_c, 4u);
    EXPECT_TRUE(lib.origami_config_list[1].tensile().stream_k_per_tile_extra_iters);
}

// Without TemporalHint the hints are unknown, so Origami sees -1 for all three.
TEST(PredictionLibraryTest, MissingTemporalHintReachesOrigamiAsUnknown)
{
    auto solution                         = makeMappedSolution(42);
    solution->sizeMapping.hasTemporalHint = false;
    solution->sizeMapping.temporalHintA   = 2;
    solution->sizeMapping.temporalHintB   = 3;
    solution->sizeMapping.temporalHintD   = 1;

    SolutionMap<ContractionSolution> solutions;
    solutions.emplace(42, solution);

    ContractionProblemPredictionLibrary lib;
    loadPredictionLibrary({42}, solutions, lib);
    ASSERT_EQ(lib.origami_config_list.size(), 1u);
    auto const& tp = lib.origami_config_list[0].tensile();
    EXPECT_EQ(tp.temporal_hint_a, -1);
    EXPECT_EQ(tp.temporal_hint_b, -1);
    EXPECT_EQ(tp.temporal_hint_d, -1);
}

// The per-tile flags are written once while the library is loaded.
// An NT-B solution at 128x256 must not mark the 256x256 solution.
TEST(PredictionLibraryTest, NonTemporalAvailabilityIsMemoizedPerMacroTile)
{
    auto ntB                        = makeMappedSolution(42);
    ntB->sizeMapping.macroTile      = TensileLite::dim3(128, 256, 1);
    ntB->sizeMapping.nonTemporalB   = 4;
    auto temporal                   = makeMappedSolution(7);
    temporal->sizeMapping.macroTile = TensileLite::dim3(256, 256, 1);

    SolutionMap<ContractionSolution> solutions;
    solutions.emplace(42, ntB);
    solutions.emplace(7, temporal);

    ContractionProblemPredictionLibrary lib;
    loadPredictionLibrary({42, 7}, solutions, lib);
    ASSERT_EQ(lib.origami_config_list.size(), 2u);

    EXPECT_FALSE(lib.origami_config_list[0].non_temporal_a_available);
    EXPECT_TRUE(lib.origami_config_list[0].non_temporal_b_available);
    EXPECT_FALSE(lib.origami_config_list[1].non_temporal_a_available);
    EXPECT_FALSE(lib.origami_config_list[1].non_temporal_b_available);
}

namespace
{
    std::shared_ptr<ContractionSolution> makeArchSolution(int index, AMDGPU::Processor processor)
    {
        auto solution               = makeMappedSolution(index);
        solution->hardwarePredicate = std::make_shared<Predicates::IsSubclass<Hardware, AMDGPU>>(
            std::make_shared<Predicates::GPU::ProcessorEqual>(processor));
        return solution;
    }

    // Loads each solution into a library of its own and returns its effective config.
    origami::config_t effectiveConfig(std::shared_ptr<ContractionSolution> const& solution)
    {
        SolutionMap<ContractionSolution> solutions;
        solutions.emplace(solution->index, solution);
        ContractionProblemPredictionLibrary lib;
        loadPredictionLibrary({solution->index}, solutions, lib);
        EXPECT_EQ(lib.origami_config_list.size(), 1u);
        return lib.origami_config_list.at(0);
    }
}

// Configs keep every declared value; nothing is rewritten.
TEST(PredictionLibraryTest, Gfx950ConfigsKeepTheirDeclaredValues)
{
    auto solution                                  = makeArchSolution(1, AMDGPU::Processor::gfx950);
    solution->sizeMapping.tileProcessingStrategy   = TileProcessingStrategy::StreamK;
    solution->sizeMapping.workGroupMapping         = -8;
    solution->sizeMapping.workGroupMappingXCC      = 8;
    solution->sizeMapping.workGroupMappingXCCGroup = 64;
    solution->sizeMapping.nonTemporalA             = 4;
    solution->sizeMapping.TDMInst                  = 3;
    solution->sizeMapping.waveNum                  = 4;
    auto const config                              = effectiveConfig(solution);
    EXPECT_EQ(config.workgroup_mapping, -8);
    EXPECT_EQ(config.tensile().workgroup_mapping_xcc, 8);
    EXPECT_EQ(config.tensile().workgroup_mapping_xcc_group, 64);
    EXPECT_EQ(config.cache_hints_a, 4);
    EXPECT_EQ(config.cache_hints_b, 0);
}

// W4A16 Prediction libraries rank problems whose A is Int4.
TEST(PredictionLibraryTest, Int4MapsToOrigamiInt4)
{
    EXPECT_EQ(datatypeToAnalyticalDatatype(rocisa::DataType::Int4), origami::data_type_t::Int4);
}

namespace
{
    // An FP4 GEMM; mxBlock 0 leaves the problem without block scales.
    ContractionProblemGemm makeMXProblem(size_t m,
                                         size_t n,
                                         size_t k,
                                         int    mxBlockA,
                                         int    mxBlockB,
                                         int    mxBlockFreeA = 1,
                                         int    mxBlockFreeB = 1)
    {
        auto problem = ContractionProblemGemm::GEMM_Strides(true,
                                                            false,
                                                            rocisa::DataType::Float4,
                                                            rocisa::DataType::Float4,
                                                            rocisa::DataType::BFloat16,
                                                            rocisa::DataType::BFloat16,
                                                            m,
                                                            n,
                                                            k,
                                                            1,
                                                            k,
                                                            k * m,
                                                            k,
                                                            k * n,
                                                            m,
                                                            m * n,
                                                            m,
                                                            m * n,
                                                            0.0);
        problem.setComputeInputTypeA(rocisa::DataType::Float);
        problem.setComputeInputTypeB(rocisa::DataType::Float);
        if(mxBlockA)
            problem.setMXScaleA(rocisa::DataType::E8, mxBlockA, {}, true, mxBlockFreeA);
        if(mxBlockB)
            problem.setMXScaleB(rocisa::DataType::E8, mxBlockB, {}, true, mxBlockFreeB);
        return problem;
    }
}

// Origami counts elements per scale: the K extent of the scaling tile times its free-dimension
// extent. A 1x32 layout is 32, a 4x32 tile is 128, and an operand without scales is 0.
TEST(PredictionLibraryTest, MXBlockSizesFollowTheProblemScaleLayout)
{
    origami::problem_t origamiProblem;

    setOrigamiMXBlockSizes(origamiProblem, makeMXProblem(256, 256, 1024, 32, 32));
    EXPECT_EQ(origamiProblem.a_mx_block_size, 32u);
    EXPECT_EQ(origamiProblem.b_mx_block_size, 32u);

    // Each operand has its own scale layout.
    setOrigamiMXBlockSizes(origamiProblem, makeMXProblem(256, 256, 1024, 32, 16));
    EXPECT_EQ(origamiProblem.a_mx_block_size, 32u);
    EXPECT_EQ(origamiProblem.b_mx_block_size, 16u);

    setOrigamiMXBlockSizes(origamiProblem, makeMXProblem(256, 256, 1024, 32, 32, 4, 2));
    EXPECT_EQ(origamiProblem.a_mx_block_size, 32u * 4u);
    EXPECT_EQ(origamiProblem.b_mx_block_size, 32u * 2u);

    // The problem is reused across calls: a stale size must not survive a problem without scales.
    setOrigamiMXBlockSizes(origamiProblem, makeMXProblem(256, 256, 1024, 0, 0));
    EXPECT_EQ(origamiProblem.a_mx_block_size, 0u);
    EXPECT_EQ(origamiProblem.b_mx_block_size, 0u);

    setOrigamiMXBlockSizes(origamiProblem, makeMXProblem(256, 256, 1024, 32, 0));
    EXPECT_EQ(origamiProblem.a_mx_block_size, 32u);
    EXPECT_EQ(origamiProblem.b_mx_block_size, 0u);
}
