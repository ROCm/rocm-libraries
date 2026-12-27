// Copyright (C) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <gtest/gtest.h>

#include <array>
#include <atomic>
#include <cstdlib>
#include <iostream>
#include <optional>
#include <set>
#include <string>
#include <thread>
#include <vector>

#include <Tensile/AMDGPU.hpp>
#include <Tensile/ContractionLibrary.hpp>
#include <Tensile/ContractionProblemPredicates.hpp>
#include <Tensile/ContractionProblemProperties.hpp>
#include <Tensile/Debug.hpp>
#include <Tensile/ExactLogicLibrary.hpp>

#include "FallbackTestUtils.hpp"

using namespace TensileLite;
using namespace TensileLite::testing;

namespace
{
    class StubTopLibrary : public ContractionLibrary
    {
    public:
        explicit StubTopLibrary(std::shared_ptr<ContractionSolution> solution)
            : m_solution(std::move(solution))
        {
        }

        std::shared_ptr<ContractionSolution> getSolutionByIndex(ContractionProblemGemm const&,
                                                                  Hardware const&,
                                                                  int) const override
        {
            return {};
        }

        std::shared_ptr<ContractionSolution> findBestSolution(ContractionProblemGemm const&,
                                                              Hardware const&,
                                                              double* = nullptr) const override
        {
            return m_solution;
        }

        SolutionSet<ContractionSolution> findAllSolutions(ContractionProblemGemm const&,
                                                          Hardware const&,
                                                          SolutionLibrarySearchType
                                                          = SolutionLibrarySearchType::DEFAULT) const override
        {
            return m_solution ? SolutionSet<ContractionSolution>({m_solution})
                              : SolutionSet<ContractionSolution>();
        }

        SolutionSet<ContractionSolution>
            findAllSolutionsGroupedGemm(std::vector<ContractionProblemGemm> const&,
                                        Hardware const&,
                                        SolutionLibrarySearchType
                                        = SolutionLibrarySearchType::DEFAULT) const override
        {
            return {};
        }

        std::string type() const override
        {
            return "StubTop";
        }

        std::string description() const override
        {
            return "StubTop";
        }

        SolutionVector<ContractionSolution> findTopSolutions(ContractionProblemGemm const&,
                                                             Hardware const&,
                                                             int) const override
        {
            return m_solution ? SolutionVector<ContractionSolution>({m_solution})
                              : SolutionVector<ContractionSolution>();
        }

    private:
        std::shared_ptr<ContractionSolution> m_solution;
    };

    // Returns as many solutions as asked for, named <prefix>0, <prefix>1, ..., and records
    // the last count it was asked for.
    class ListTopLibrary : public ContractionLibrary
    {
    public:
        ListTopLibrary(std::string prefix, int available)
            : m_prefix(std::move(prefix))
            , m_available(available)
        {
        }

        std::shared_ptr<ContractionSolution>
            getSolutionByIndex(ContractionProblemGemm const&, Hardware const&, int) const override
        {
            return {};
        }

        std::shared_ptr<ContractionSolution> findBestSolution(ContractionProblemGemm const&,
                                                              Hardware const&,
                                                              double* = nullptr) const override
        {
            return makeSolution(m_prefix + "0", 0);
        }

        SolutionSet<ContractionSolution>
            findAllSolutions(ContractionProblemGemm const&,
                             Hardware const&,
                             SolutionLibrarySearchType
                             = SolutionLibrarySearchType::DEFAULT) const override
        {
            return {};
        }

        SolutionSet<ContractionSolution>
            findAllSolutionsGroupedGemm(std::vector<ContractionProblemGemm> const&,
                                        Hardware const&,
                                        SolutionLibrarySearchType
                                        = SolutionLibrarySearchType::DEFAULT) const override
        {
            return {};
        }

        std::string type() const override
        {
            return "ListTop";
        }

        std::string description() const override
        {
            return "ListTop";
        }

        SolutionVector<ContractionSolution>
            findTopSolutions(ContractionProblemGemm const&, Hardware const&, int n) const override
        {
            m_lastRequested = n;
            SolutionVector<ContractionSolution> rv;
            for(int i = 0; i < std::min(n, m_available); ++i)
                rv.push_back(makeSolution(m_prefix + std::to_string(i), i));
            return rv;
        }

        int lastRequested() const
        {
            return m_lastRequested;
        }

    private:
        std::string m_prefix;
        int         m_available;
        mutable int m_lastRequested = -1;
    };

    class ScopedStreamK5ForceMode
    {
    public:
        explicit ScopedStreamK5ForceMode(std::optional<std::string> value)
        {
            m_previous = std::getenv("TENSILE_STREAMK5_FORCE_MODE");
            if(m_previous)
                m_previousValue = m_previous;

            if(value)
                setenv("TENSILE_STREAMK5_FORCE_MODE", value->c_str(), 1);
            else
                unsetenv("TENSILE_STREAMK5_FORCE_MODE");

            Debug::Instance().reloadDebugBitsForTest();
        }

        ~ScopedStreamK5ForceMode()
        {
            if(m_previous)
                setenv("TENSILE_STREAMK5_FORCE_MODE", m_previousValue.c_str(), 1);
            else
                unsetenv("TENSILE_STREAMK5_FORCE_MODE");

            Debug::Instance().reloadDebugBitsForTest();
        }

    private:
        const char* m_previous = nullptr;
        std::string m_previousValue;
    };

    class ScopedMeshBasedLib
    {
    public:
        explicit ScopedMeshBasedLib(std::optional<std::string> value)
        {
            m_previous = std::getenv("TENSILE_USE_MESHBASED");
            if(m_previous)
                m_previousValue = m_previous;

            if(value)
                setenv("TENSILE_USE_MESHBASED", value->c_str(), 1);
            else
                unsetenv("TENSILE_USE_MESHBASED");

            Debug::Instance().reloadDebugBitsForTest();
        }

        ~ScopedMeshBasedLib()
        {
            if(m_previous)
                setenv("TENSILE_USE_MESHBASED", m_previousValue.c_str(), 1);
            else
                unsetenv("TENSILE_USE_MESHBASED");

            Debug::Instance().reloadDebugBitsForTest();
        }

    private:
        const char* m_previous = nullptr;
        std::string m_previousValue;
    };

    class ScopedPredictionLib
    {
    public:
        explicit ScopedPredictionLib(std::optional<std::string> value)
        {
            m_previous = std::getenv("TENSILE_PREDICTION_LIB");
            if(m_previous)
                m_previousValue = m_previous;

            if(value)
                setenv("TENSILE_PREDICTION_LIB", value->c_str(), 1);
            else
                unsetenv("TENSILE_PREDICTION_LIB");

            Debug::Instance().reloadDebugBitsForTest();
        }

        ~ScopedPredictionLib()
        {
            if(m_previous)
                setenv("TENSILE_PREDICTION_LIB", m_previousValue.c_str(), 1);
            else
                unsetenv("TENSILE_PREDICTION_LIB");

            Debug::Instance().reloadDebugBitsForTest();
        }

    private:
        const char* m_previous = nullptr;
        std::string m_previousValue;
    };

    ContractionProblemPredicate makeRowPredicate(
        std::shared_ptr<Predicates::Predicate<ContractionProblemGemm>> predicate)
    {
        return ContractionProblemPredicate(std::move(predicate));
    }

    std::shared_ptr<ContractionProblemSelectionLibrary> buildMatchingRowsLibrary()
    {
        auto lib = std::make_shared<ContractionProblemSelectionLibrary>();

        lib->rows.push_back(ContractionProblemSelectionLibrary::Row(
            makeRowPredicate(std::make_shared<Predicates::Contraction::EqualityMatching>()),
            std::make_shared<StubTopLibrary>(makeSolution("equality", 1))));

        lib->rows.push_back(ContractionProblemSelectionLibrary::Row(
            makeRowPredicate(std::make_shared<Predicates::Contraction::RangeMatching>()),
            std::make_shared<StubTopLibrary>(makeSolution("range", 2))));

        lib->rows.push_back(ContractionProblemSelectionLibrary::Row(
            makeRowPredicate(std::make_shared<Predicates::Contraction::PredictionMatching>()),
            std::make_shared<StubTopLibrary>(makeSolution("prediction", 3))));

        return lib;
    }

    // Stub that records the SolutionLibrarySearchType it was handed, so a test can
    // check both the row set ExactLogicLibrary searched and what it forwarded down.
    class RecordingLibrary : public ContractionLibrary
    {
    public:
        explicit RecordingLibrary(std::shared_ptr<ContractionSolution> solution)
            : m_solution(std::move(solution))
        {
        }

        std::shared_ptr<ContractionSolution>
            getSolutionByIndex(ContractionProblemGemm const&, Hardware const&, int) const override
        {
            return {};
        }

        std::shared_ptr<ContractionSolution> findBestSolution(ContractionProblemGemm const&,
                                                              Hardware const&,
                                                              double* = nullptr) const override
        {
            return m_solution;
        }

        SolutionSet<ContractionSolution>
            findAllSolutions(ContractionProblemGemm const&,
                             Hardware const&,
                             SolutionLibrarySearchType searchType
                             = SolutionLibrarySearchType::DEFAULT) const override
        {
            m_lastSearchType = searchType;
            return m_solution ? SolutionSet<ContractionSolution>({m_solution})
                              : SolutionSet<ContractionSolution>();
        }

        SolutionSet<ContractionSolution>
            findAllSolutionsGroupedGemm(std::vector<ContractionProblemGemm> const&,
                                        Hardware const&,
                                        SolutionLibrarySearchType searchType
                                        = SolutionLibrarySearchType::DEFAULT) const override
        {
            m_lastSearchType = searchType;
            return {};
        }

        std::string type() const override
        {
            return "Recording";
        }

        std::string description() const override
        {
            return "Recording";
        }

        SolutionVector<ContractionSolution>
            findTopSolutions(ContractionProblemGemm const&, Hardware const&, int) const override
        {
            return m_solution ? SolutionVector<ContractionSolution>({m_solution})
                              : SolutionVector<ContractionSolution>();
        }

        SolutionLibrarySearchType lastSearchType() const
        {
            return m_lastSearchType;
        }

    private:
        std::shared_ptr<ContractionSolution>           m_solution;
        mutable SolutionLibrarySearchType m_lastSearchType = SolutionLibrarySearchType::COUNT;
    };

    // equality / gridbased / prediction rows, where the latter two are the
    // "ranking" matching libraries a no-ranking search must skip. Each call
    // builds its own solutions.
    std::shared_ptr<ContractionProblemSelectionLibrary> buildRankingRowsLibrary()
    {
        auto lib = std::make_shared<ContractionProblemSelectionLibrary>();

        lib->rows.push_back(ContractionProblemSelectionLibrary::Row(
            makeRowPredicate(std::make_shared<Predicates::Contraction::EqualityMatching>()),
            std::make_shared<RecordingLibrary>(makeSolution("equality", 1))));

        lib->rows.push_back(ContractionProblemSelectionLibrary::Row(
            makeRowPredicate(std::make_shared<Predicates::Contraction::GridBasedMatching>()),
            std::make_shared<RecordingLibrary>(makeSolution("gridbased", 2))));

        lib->rows.push_back(ContractionProblemSelectionLibrary::Row(
            makeRowPredicate(std::make_shared<Predicates::Contraction::PredictionMatching>()),
            std::make_shared<RecordingLibrary>(makeSolution("prediction", 3))));

        return lib;
    }

    std::shared_ptr<ContractionProblemSelectionLibrary> buildMatchingRowsWithMeshLibrary()
    {
        auto lib = std::make_shared<ContractionProblemSelectionLibrary>();

        lib->rows.push_back(ContractionProblemSelectionLibrary::Row(
            makeRowPredicate(std::make_shared<Predicates::Contraction::EqualityMatching>()),
            std::make_shared<StubTopLibrary>(makeSolution("equality", 1))));

        lib->rows.push_back(ContractionProblemSelectionLibrary::Row(
            makeRowPredicate(std::make_shared<Predicates::Contraction::MeshBasedMatching>()),
            std::make_shared<StubTopLibrary>(makeSolution("meshbased", 2))));

        lib->rows.push_back(ContractionProblemSelectionLibrary::Row(
            makeRowPredicate(std::make_shared<Predicates::Contraction::PredictionMatching>()),
            std::make_shared<StubTopLibrary>(makeSolution("prediction", 3))));

        return lib;
    }

    using Predicates::Contraction::MeshBasedMatching;
    using Predicates::Contraction::MeshRegion;

    ContractionProblemGemm meshProblem(size_t m, size_t n, size_t k, size_t batch = 1)
    {
        auto problem = ContractionProblemGemm::GEMM(false, false, m, n, k, m, k, m, 1.0, false, batch);
        problem.setComputeInputTypeA(rocisa::DataType::Float);
        problem.setComputeInputTypeB(rocisa::DataType::Float);
        return problem;
    }

    // mesh, then prediction: the order Properties.py sorts them into. A null
    // meshSolution stands for a mesh with no valid kernel for the problem.
    std::shared_ptr<ContractionProblemSelectionLibrary>
        buildMeshAndPredictionLibrary(std::vector<MeshRegion>              regions,
                                      std::shared_ptr<ContractionSolution> meshSolution)
    {
        auto lib = std::make_shared<ContractionProblemSelectionLibrary>();

        lib->rows.push_back(ContractionProblemSelectionLibrary::Row(
            makeRowPredicate(std::make_shared<MeshBasedMatching>(std::move(regions))),
            std::make_shared<StubTopLibrary>(std::move(meshSolution))));

        lib->rows.push_back(ContractionProblemSelectionLibrary::Row(
            makeRowPredicate(std::make_shared<Predicates::Contraction::PredictionMatching>()),
            std::make_shared<StubTopLibrary>(makeSolution("prediction", 1))));

        return lib;
    }

    // M in [1, 4096], N in [1, 4096], any batch, K in [1, 8192].
    const MeshRegion smallRegion{1, 4096, 1, 4096, -1, -1, 1, 8192};

    std::string bestName(ContractionProblemSelectionLibrary const& lib,
                         ContractionProblemGemm const&             problem)
    {
        const AMDGPU device   = makeDevice(_MI350_CHIP_ID, _SPX_CU, "mi350spx");
        auto         solution = lib.findBestSolution(problem, device);
        return solution ? solution->solutionName : "<none>";
    }

    std::set<std::string> solutionNameSet(SolutionSet<ContractionSolution> const& solutions)
    {
        std::set<std::string> names;
        for(auto const& solution : solutions)
            names.insert(solution->solutionName);
        return names;
    }

    // gfx942 is the only processor in AMDGPU's StandardCUMap, so it is the only
    // way to build a device for which isStandardCU() is false.
    AMDGPU makeNonStandardCuDevice()
    {
        return AMDGPU(AMDGPU::Processor::gfx942, 38, "mi300x-cpx", std::nullopt);
    }

    std::vector<std::string> solutionNames(SolutionVector<ContractionSolution> const& solutions)
    {
        std::vector<std::string> names;
        names.reserve(solutions.size());
        for(auto const& solution : solutions)
            names.push_back(solution->solutionName);
        return names;
    }
} // namespace

// GEMM_TYPE_ONLY_NO_RANKING skips GridBasedMatching and PredictionMatching
// rows on a standard-CU device. A full GEMM_TYPE_ONLY search on the same
// library still returns those rows.

TEST(ExactLogicLibraryTest, FindAllSolutionsGemmTypeOnlySearchesRankingRows)
{
    auto         lib     = buildRankingRowsLibrary();
    auto         problem = dummyProblem();
    const AMDGPU device  = makeDevice(_MI350_CHIP_ID, _SPX_CU, "mi350spx");
    ASSERT_TRUE(device.isStandardCU());

    EXPECT_EQ(solutionNameSet(lib->findAllSolutions(
                  problem, device, SolutionLibrarySearchType::GEMM_TYPE_ONLY)),
              (std::set<std::string>{"equality", "gridbased", "prediction"}));
}

TEST(ExactLogicLibraryTest, FindAllSolutionsNoRankingSkipsRankingRows)
{
    auto         lib     = buildRankingRowsLibrary();
    auto         problem = dummyProblem();
    const AMDGPU device  = makeDevice(_MI350_CHIP_ID, _SPX_CU, "mi350spx");

    EXPECT_EQ(solutionNameSet(lib->findAllSolutions(
                  problem, device, SolutionLibrarySearchType::GEMM_TYPE_ONLY_NO_RANKING)),
              (std::set<std::string>{"equality"}));
}

// The skip is suppressed on a non-standard-CU GPU, which still needs every row
// searched to find CU-fallback solutions.
TEST(ExactLogicLibraryTest, FindAllSolutionsNoRankingSearchesAllRowsOnNonStandardCuDevice)
{
    auto         lib     = buildRankingRowsLibrary();
    auto         problem = dummyProblem();
    const AMDGPU device  = makeNonStandardCuDevice();
    ASSERT_FALSE(device.isStandardCU());

    EXPECT_EQ(solutionNameSet(lib->findAllSolutions(
                  problem, device, SolutionLibrarySearchType::GEMM_TYPE_ONLY_NO_RANKING)),
              (std::set<std::string>{"equality", "gridbased", "prediction"}));
}

// The search type must reach the leaf library unchanged, so that the rows that
// are searched still apply the same "same GEMM type" filter GEMM_TYPE_ONLY does.
TEST(ExactLogicLibraryTest, FindAllSolutionsForwardsNoRankingSearchTypeToSubLibrary)
{
    auto         lib     = buildRankingRowsLibrary();
    auto         problem = dummyProblem();
    const AMDGPU device  = makeDevice(_MI350_CHIP_ID, _SPX_CU, "mi350spx");

    lib->findAllSolutions(problem, device, SolutionLibrarySearchType::GEMM_TYPE_ONLY_NO_RANKING);

    auto const& equalityRow = *static_cast<RecordingLibrary const*>(lib->rows[0].second.get());
    EXPECT_EQ(equalityRow.lastSearchType(), SolutionLibrarySearchType::GEMM_TYPE_ONLY_NO_RANKING);
    EXPECT_TRUE(isGemmTypeOnlySearch(equalityRow.lastSearchType()));
}

TEST(ExactLogicLibraryTest, FindTopSolutionsIncludesEqualityAndRangeByDefault)
{
    auto        lib     = buildMatchingRowsLibrary();
    auto        problem = dummyProblem();
    const AMDGPU device = makeDevice(_MI350_CHIP_ID, _SPX_CU, "mi350spx");

    EXPECT_EQ(solutionNames(lib->findTopSolutions(problem, device, 3)),
              (std::vector<std::string>{"equality", "range", "prediction"}));
}

TEST(ExactLogicLibraryTest, FindTopSolutionsSkipsEqualityAndRangeWhenStreamKSchedulingOn)
{
    auto lib     = buildMatchingRowsLibrary();
    auto problem = dummyProblem();
    problem.setParams().setStreamKTileSchedulingMode(1);
    const AMDGPU device = makeDevice(_MI350_CHIP_ID, _SPX_CU, "mi350spx");

    EXPECT_EQ(solutionNames(lib->findTopSolutions(problem, device, 3)),
              (std::vector<std::string>{"prediction"}));
}

TEST(ExactLogicLibraryTest, FindTopSolutionsSkipsEqualityAndRangeWhenStreamKSchedulingAuto)
{
    auto lib     = buildMatchingRowsLibrary();
    auto problem = dummyProblem();
    problem.setParams().setStreamKTileSchedulingMode(2);
    const AMDGPU device = makeDevice(_MI350_CHIP_ID, _SPX_CU, "mi350spx");

    EXPECT_EQ(solutionNames(lib->findTopSolutions(problem, device, 3)),
              (std::vector<std::string>{"prediction"}));
}

TEST(ExactLogicLibraryTest, FindTopSolutionsSkipsEqualityAndRangeWhenStreamK5ForceDynamic)
{
    ScopedStreamK5ForceMode forceDynamic("1");

    auto        lib     = buildMatchingRowsLibrary();
    auto        problem = dummyProblem();
    const AMDGPU device = makeDevice(_MI350_CHIP_ID, _SPX_CU, "mi350spx");

    EXPECT_EQ(solutionNames(lib->findTopSolutions(problem, device, 3)),
              (std::vector<std::string>{"prediction"}));
}

TEST(ExactLogicLibraryTest, FindTopSolutionsForceStaticDoesNotSkipEqualityAndRange)
{
    ScopedStreamK5ForceMode forceStatic("0");

    auto        lib     = buildMatchingRowsLibrary();
    auto        problem = dummyProblem();
    const AMDGPU device = makeDevice(_MI350_CHIP_ID, _SPX_CU, "mi350spx");

    EXPECT_EQ(solutionNames(lib->findTopSolutions(problem, device, 3)),
              (std::vector<std::string>{"equality", "range", "prediction"}));
}

TEST(ExactLogicLibraryTest, FindTopSolutionsForceStaticOverridesStreamKScheduling)
{
    ScopedStreamK5ForceMode forceStatic("0");

    auto lib     = buildMatchingRowsLibrary();
    auto problem = dummyProblem();
    problem.setParams().setStreamKTileSchedulingMode(1);
    const AMDGPU device = makeDevice(_MI350_CHIP_ID, _SPX_CU, "mi350spx");

    EXPECT_EQ(solutionNames(lib->findTopSolutions(problem, device, 3)),
              (std::vector<std::string>{"equality", "range", "prediction"}));
}

// A non-standard-CU device stays false while several threads publish the flag.
TEST(ExactLogicLibraryTest, IsStandardCUOnNonStandardDeviceStaysFalse)
{
    AMDGPU                   device = makeNonStandardCuDevice();
    std::atomic<int>         sawTrue{0};
    std::atomic<bool>        go{false};
    std::vector<std::thread> threads;
    for(int i = 0; i < 8; ++i)
    {
        threads.emplace_back([&] {
            while(!go.load(std::memory_order_acquire))
                ;
            for(int n = 0; n < 200; ++n)
            {
                if(device.isStandardCU())
                    sawTrue.fetch_add(1, std::memory_order_relaxed);
            }
        });
    }
    go.store(true, std::memory_order_release);
    for(auto& th : threads)
        th.join();

    EXPECT_FALSE(device.isStandardCU());
    EXPECT_EQ(sawTrue.load(), 0);
}

TEST(ExactLogicLibraryTest, EqualityTableKeysOnWorld)
{
    using Key   = std::array<int64_t, 6>;
    using Table = Matching::DistanceMatchingTable<Key,
                                                  ContractionProblemGemm,
                                                  std::shared_ptr<ContractionLibrary>,
                                                  std::shared_ptr<ContractionSolution>,
                                                  Matching::Equality<Key>>;

    auto freeA   = std::make_shared<Contraction::FreeSizeA>();
    auto freeB   = std::make_shared<Contraction::FreeSizeB>();
    auto batch   = std::make_shared<Contraction::BatchSize>();
    auto bound   = std::make_shared<Contraction::BoundSize>();
    freeA->index = freeB->index = batch->index = bound->index = 0;

    auto table        = std::make_shared<Table>();
    table->properties = {freeA,
                         freeB,
                         batch,
                         bound,
                         std::make_shared<Contraction::World>(),
                         std::make_shared<Contraction::FusedA2AExtent>()};
    table->table.push_back({Key{3072, 512, 1, 2048, 2, 2048},
                            std::make_shared<StubTopLibrary>(makeSolution("world2", 1)),
                            0.0});
    table->table.push_back({Key{3072, 512, 1, 2048, 4, 2048},
                            std::make_shared<StubTopLibrary>(makeSolution("world4", 2)),
                            0.0});

    ContractionProblemMatchingLibrary lib;
    lib.table = table;

    const AMDGPU device  = makeDevice(_MI350_CHIP_ID, _SPX_CU, "mi350spx");
    auto         problem = ContractionProblemGemm::GEMM(
        true, false, 3072, 512, 2048, 2048, 2048, 3072, 0.0, false, 1);
    problem.setFusedA2A(FusedA2A::GemmA2A);
    problem.setFusedA2AExtent(2048);

    problem.setWorld(2);
    auto solution = lib.findBestSolution(problem, device);
    ASSERT_TRUE(solution);
    EXPECT_EQ(solution->solutionName, "world2");

    problem.setWorld(4);
    solution = lib.findBestSolution(problem, device);
    ASSERT_TRUE(solution);
    EXPECT_EQ(solution->solutionName, "world4");

    problem.setWorld(8);
    EXPECT_FALSE(lib.findBestSolution(problem, device));
}

TEST(ExactLogicLibraryTest, FindTopSolutionsRanksMeshAheadOfPrediction)
{
    ScopedMeshBasedLib meshOn("1");

    auto        lib     = buildMatchingRowsWithMeshLibrary();
    auto        problem = dummyProblem();
    const AMDGPU device = makeDevice(_MI350_CHIP_ID, _SPX_CU, "mi350spx");

    auto names = solutionNames(lib->findTopSolutions(problem, device, 3));
    EXPECT_EQ(names, (std::vector<std::string>{"equality", "meshbased", "prediction"}));
}

TEST(ExactLogicLibraryTest, FindTopSolutionsSkipsMeshBasedWhenDisabled)
{
    ScopedMeshBasedLib meshOff("0");

    auto        lib     = buildMatchingRowsWithMeshLibrary();
    auto        problem = dummyProblem();
    const AMDGPU device = makeDevice(_MI350_CHIP_ID, _SPX_CU, "mi350spx");

    EXPECT_EQ(solutionNames(lib->findTopSolutions(problem, device, 3)),
              (std::vector<std::string>{"equality", "prediction"}));
}

TEST(ExactLogicLibraryTest, FindBestSolutionTagsMeshBased)
{
    ScopedMeshBasedLib meshOn("1");

    auto lib = std::make_shared<ContractionProblemSelectionLibrary>();
    lib->rows.push_back(ContractionProblemSelectionLibrary::Row(
        makeRowPredicate(std::make_shared<Predicates::Contraction::MeshBasedMatching>()),
        std::make_shared<StubTopLibrary>(makeSolution("meshbased", 1))));

    auto         problem  = dummyProblem();
    const AMDGPU device   = makeDevice(_MI350_CHIP_ID, _SPX_CU, "mi350spx");
    auto         solution = lib->findBestSolution(problem, device);

    ASSERT_NE(solution, nullptr);
    EXPECT_EQ(solution->solutionName, "meshbased");
    EXPECT_EQ(solution->tag, ContractionSolution::MatchingTag::MeshBased);
}

TEST(MeshBasedMatchingTest, NoRegionsMatchesEveryProblem)
{
    ScopedMeshBasedLib meshOn("1");
    MeshBasedMatching pred;
    EXPECT_TRUE(pred(meshProblem(1, 1, 1)));
    EXPECT_TRUE(pred(meshProblem(100000, 3, 50000, 16)));
}

TEST(MeshBasedMatchingTest, RegionBoundsAreInclusive)
{
    ScopedMeshBasedLib meshOn("1");
    MeshBasedMatching pred({smallRegion});
    EXPECT_TRUE(pred(meshProblem(1, 1, 1)));
    EXPECT_TRUE(pred(meshProblem(4096, 4096, 8192)));
    EXPECT_FALSE(pred(meshProblem(4097, 4096, 8192)));
    EXPECT_FALSE(pred(meshProblem(4096, 4097, 8192)));
    EXPECT_FALSE(pred(meshProblem(4096, 4096, 8193)));
}

TEST(MeshBasedMatchingTest, MinusOneLeavesOneSideUnbounded)
{
    ScopedMeshBasedLib meshOn("1");
    // M >= 8192 with no ceiling, batch exactly 1, N and K unconstrained.
    MeshBasedMatching pred({{8192, -1, -1, -1, 1, 1, -1, -1}});
    EXPECT_TRUE(pred(meshProblem(8192, 1, 1)));
    EXPECT_TRUE(pred(meshProblem(1 << 20, 7, 3)));
    EXPECT_FALSE(pred(meshProblem(8191, 1, 1)));
    EXPECT_FALSE(pred(meshProblem(8192, 1, 1, 2)));
}

TEST(MeshBasedMatchingTest, MatchesWhenInsideAnyRegion)
{
    ScopedMeshBasedLib meshOn("1");
    MeshBasedMatching pred(
        std::vector<MeshRegion>{smallRegion, {8192, 16384, 1, 256, -1, -1, -1, -1}});
    EXPECT_TRUE(pred(meshProblem(1024, 1024, 1024)));
    EXPECT_TRUE(pred(meshProblem(10000, 128, 100000)));
    EXPECT_FALSE(pred(meshProblem(6000, 128, 1024)));
    EXPECT_FALSE(pred(meshProblem(10000, 512, 1024)));
}

TEST(ExactLogicLibraryTest, MeshAnswersInsideRegion)
{
    ScopedMeshBasedLib meshOn("1");
    auto lib = buildMeshAndPredictionLibrary({smallRegion}, makeSolution("meshbased", 2));

    EXPECT_EQ(bestName(*lib, meshProblem(1024, 1024, 1024)), "meshbased");
}

TEST(ExactLogicLibraryTest, MeshFallsBackToPredictionOutsideRegion)
{
    ScopedMeshBasedLib meshOn("1");
    auto lib = buildMeshAndPredictionLibrary({smallRegion}, makeSolution("meshbased", 2));

    EXPECT_EQ(bestName(*lib, meshProblem(8192, 1024, 1024)), "prediction");
}

TEST(ExactLogicLibraryTest, MeshFallsBackToPredictionWithoutValidKernel)
{
    ScopedMeshBasedLib meshOn("1");
    auto lib = buildMeshAndPredictionLibrary({smallRegion}, nullptr);

    EXPECT_EQ(bestName(*lib, meshProblem(1024, 1024, 1024)), "prediction");
}

TEST(ExactLogicLibraryTest, MeshEnabledWhenEnvUnset)
{
    ScopedMeshBasedLib meshUnset(std::nullopt);
    auto lib = buildMeshAndPredictionLibrary({}, makeSolution("meshbased", 2));

    EXPECT_EQ(bestName(*lib, meshProblem(1024, 1024, 1024)), "meshbased");
}

TEST(ExactLogicLibraryTest, MeshRegionsIgnoredWhenMeshDisabled)
{
    ScopedMeshBasedLib meshOff("0");
    auto lib = buildMeshAndPredictionLibrary({smallRegion}, makeSolution("meshbased", 2));

    EXPECT_EQ(bestName(*lib, meshProblem(1024, 1024, 1024)), "prediction");
}

TEST(ExactLogicLibraryTest, FindTopSolutionsPredictionFillsAfterMesh)
{
    ScopedMeshBasedLib meshOn("1");
    auto         lib    = buildMeshAndPredictionLibrary({}, makeSolution("meshbased", 2));
    const AMDGPU device = makeDevice(_MI350_CHIP_ID, _SPX_CU, "mi350spx");

    EXPECT_EQ(solutionNames(lib->findTopSolutions(meshProblem(1024, 1024, 1024), device, 3)),
              (std::vector<std::string>{"meshbased", "prediction"}));
    EXPECT_EQ(solutionNames(lib->findTopSolutions(meshProblem(1024, 1024, 1024), device, 1)),
              (std::vector<std::string>{"meshbased"}));
}

TEST(ExactLogicLibraryTest, FindTopSolutionsMeshWithoutValidKernelUsesPrediction)
{
    ScopedMeshBasedLib meshOn("1");
    auto         lib    = buildMeshAndPredictionLibrary({}, nullptr);
    const AMDGPU device = makeDevice(_MI350_CHIP_ID, _SPX_CU, "mi350spx");

    EXPECT_EQ(solutionNames(lib->findTopSolutions(meshProblem(1024, 1024, 1024), device, 3)),
              (std::vector<std::string>{"prediction"}));
}

TEST(ExactLogicLibraryTest, FindTopSolutionsMeshOutsideRegionUsesPrediction)
{
    ScopedMeshBasedLib meshOn("1");
    auto lib = buildMeshAndPredictionLibrary({smallRegion}, makeSolution("meshbased", 2));
    const AMDGPU device = makeDevice(_MI350_CHIP_ID, _SPX_CU, "mi350spx");

    EXPECT_EQ(solutionNames(lib->findTopSolutions(meshProblem(1024, 1024, 9000), device, 3)),
              (std::vector<std::string>{"prediction"}));
    EXPECT_EQ(solutionNames(lib->findTopSolutions(meshProblem(1024, 1024, 1024), device, 3)),
              (std::vector<std::string>{"meshbased", "prediction"}));
}

TEST(MeshBasedMatchingTest, NeverMatchesWhenMeshDisabled)
{
    ScopedMeshBasedLib meshOff("0");
    EXPECT_FALSE(MeshBasedMatching()(meshProblem(1024, 1024, 1024)));
    EXPECT_FALSE(MeshBasedMatching({smallRegion})(meshProblem(1024, 1024, 1024)));
}

TEST(ExactLogicLibraryTest, FindTopSolutionsTakesOneKernelFromMesh)
{
    ScopedMeshBasedLib meshOn("1");

    auto meshLib       = std::make_shared<ListTopLibrary>("mesh", 8);
    auto predictionLib = std::make_shared<ListTopLibrary>("prediction", 8);

    auto lib = std::make_shared<ContractionProblemSelectionLibrary>();
    lib->rows.push_back(ContractionProblemSelectionLibrary::Row(
        makeRowPredicate(std::make_shared<MeshBasedMatching>()), meshLib));
    lib->rows.push_back(ContractionProblemSelectionLibrary::Row(
        makeRowPredicate(std::make_shared<Predicates::Contraction::PredictionMatching>()),
        predictionLib));

    const AMDGPU device  = makeDevice(_MI350_CHIP_ID, _SPX_CU, "mi350spx");
    auto         problem = meshProblem(1024, 1024, 1024);

    EXPECT_EQ(solutionNames(lib->findTopSolutions(problem, device, 4)),
              (std::vector<std::string>{"mesh0", "prediction0", "prediction1", "prediction2"}));
    EXPECT_EQ(meshLib->lastRequested(), 1);
    EXPECT_EQ(predictionLib->lastRequested(), 3);

    EXPECT_EQ(solutionNames(lib->findTopSolutions(problem, device, 1)),
              (std::vector<std::string>{"mesh0"}));
}

// Overlapping mesh rows (two mesh files for one GEMM type) still yield one mesh kernel per list.
TEST(ExactLogicLibraryTest, FindTopSolutionsTakesOneKernelAcrossMeshRows)
{
    ScopedMeshBasedLib meshOn("1");

    const AMDGPU device  = makeDevice(_MI350_CHIP_ID, _SPX_CU, "mi350spx");
    auto         problem = meshProblem(1024, 1024, 1024);

    auto buildLibrary = [](std::shared_ptr<ContractionLibrary> firstMesh,
                           std::shared_ptr<ContractionLibrary> secondMesh) {
        auto lib = std::make_shared<ContractionProblemSelectionLibrary>();
        lib->rows.push_back(ContractionProblemSelectionLibrary::Row(
            makeRowPredicate(std::make_shared<MeshBasedMatching>()), firstMesh));
        lib->rows.push_back(ContractionProblemSelectionLibrary::Row(
            makeRowPredicate(std::make_shared<MeshBasedMatching>(
                std::vector<MeshRegion>{smallRegion})),
            secondMesh));
        lib->rows.push_back(ContractionProblemSelectionLibrary::Row(
            makeRowPredicate(std::make_shared<Predicates::Contraction::PredictionMatching>()),
            std::make_shared<ListTopLibrary>("prediction", 8)));
        return lib;
    };

    auto secondMesh = std::make_shared<ListTopLibrary>("meshB", 8);
    auto lib = buildLibrary(std::make_shared<ListTopLibrary>("meshA", 8), secondMesh);
    EXPECT_EQ(solutionNames(lib->findTopSolutions(problem, device, 2)),
              (std::vector<std::string>{"meshA0", "prediction0"}));
    EXPECT_EQ(secondMesh->lastRequested(), -1);

    // A mesh row with no valid kernel does not use up the request's mesh slot.
    lib = buildLibrary(std::make_shared<ListTopLibrary>("meshA", 0),
                       std::make_shared<ListTopLibrary>("meshB", 8));
    EXPECT_EQ(solutionNames(lib->findTopSolutions(problem, device, 2)),
              (std::vector<std::string>{"meshB0", "prediction0"}));
}

// TENSILE_PREDICTION_LIB drops Equality, Range and the mesh from lists, even with the mesh on.
TEST(ExactLogicLibraryTest, FindTopSolutionsPredictionLibSkipsMesh)
{
    ScopedMeshBasedLib  meshOn("1");
    ScopedPredictionLib predictionOnly("1");

    auto         lib    = buildMatchingRowsWithMeshLibrary();
    const AMDGPU device = makeDevice(_MI350_CHIP_ID, _SPX_CU, "mi350spx");

    EXPECT_EQ(solutionNames(lib->findTopSolutions(dummyProblem(), device, 3)),
              (std::vector<std::string>{"prediction"}));
}

TEST(ExactLogicLibraryTest, FindBestSolutionPredictionLibSkipsMesh)
{
    ScopedMeshBasedLib  meshOn("1");
    ScopedPredictionLib predictionOnly("1");
    auto lib = buildMeshAndPredictionLibrary({}, makeSolution("meshbased", 2));

    EXPECT_EQ(bestName(*lib, meshProblem(1024, 1024, 1024)), "prediction");
}

// Dynamic Stream-K drops Equality and Range from lists but keeps the mesh.
TEST(ExactLogicLibraryTest, FindTopSolutionsStreamKSchedulingKeepsMesh)
{
    ScopedMeshBasedLib  meshOn("1");
    ScopedPredictionLib predictionUnset(std::nullopt);

    auto lib     = buildMatchingRowsWithMeshLibrary();
    auto problem = dummyProblem();
    problem.setParams().setStreamKTileSchedulingMode(1);
    const AMDGPU device = makeDevice(_MI350_CHIP_ID, _SPX_CU, "mi350spx");

    EXPECT_EQ(solutionNames(lib->findTopSolutions(problem, device, 3)),
              (std::vector<std::string>{"meshbased", "prediction"}));
}

namespace
{
    class ScopedTensileDb
    {
    public:
        explicit ScopedTensileDb(std::string const& value)
        {
            m_previous = std::getenv("TENSILE_DB");
            if(m_previous)
                m_previousValue = m_previous;
            setenv("TENSILE_DB", value.c_str(), 1);
            Debug::Instance().reloadDebugBitsForTest();
        }

        ~ScopedTensileDb()
        {
            if(m_previous)
                setenv("TENSILE_DB", m_previousValue.c_str(), 1);
            else
                unsetenv("TENSILE_DB");
            Debug::Instance().reloadDebugBitsForTest();
        }

    private:
        const char* m_previous = nullptr;
        std::string m_previousValue;
    };
}

// The mesh's nearest-point search runs on ordinary heuristic calls, so it must not change
// the caller's std::cout formatting, with or without its debug output.
TEST(ExactLogicLibraryTest, GridBasedLookupLeavesCoutFormattingAlone)
{
    using Key   = std::array<int64_t, 4>;
    using Table = Matching::DistanceMatchingTable<Key,
                                                  ContractionProblemGemm,
                                                  std::shared_ptr<ContractionLibrary>,
                                                  std::shared_ptr<ContractionSolution>,
                                                  Matching::GridBasedDistance<Key>>;

    Table table;
    table.table.push_back(
        {Key{1024, 1024, 1, 1024}, std::make_shared<StubTopLibrary>(makeSolution("a", 0)), 0.0});
    table.table.push_back(
        {Key{1024, 2048, 1, 1024}, std::make_shared<StubTopLibrary>(makeSolution("b", 1)), 0.0});
    table.table.push_back(
        {Key{2048, 2048, 1, 2048}, std::make_shared<StubTopLibrary>(makeSolution("c", 2)), 0.0});

    const AMDGPU device    = makeDevice(_MI350_CHIP_ID, _SPX_CU, "mi350spx");
    auto         problem   = meshProblem(1000, 1500, 1000);
    auto         transform = [&](std::shared_ptr<ContractionLibrary> lib) {
        return lib->findBestSolution(problem, device);
    };

    auto const savedFlags     = std::cout.flags();
    auto const savedPrecision = std::cout.precision();
    std::cout.setf(std::ios::scientific, std::ios::floatfield);
    std::cout.precision(7);
    auto const flags = std::cout.flags();

    EXPECT_FALSE(table.findTopKeyMatch(Key{1000, 1500, 1, 1000}, transform, 2).empty());
    EXPECT_EQ(std::cout.flags(), flags);
    EXPECT_EQ(std::cout.precision(), 7);

    {
        ScopedTensileDb propertyEvaluation("0x2");
        ::testing::internal::CaptureStdout();
        auto found  = table.findTopKeyMatch(Key{1000, 1500, 1, 1000}, transform, 2);
        auto output = ::testing::internal::GetCapturedStdout();
        EXPECT_FALSE(found.empty());
        EXPECT_FALSE(output.empty());
    }
    EXPECT_EQ(std::cout.flags(), flags);
    EXPECT_EQ(std::cout.precision(), 7);

    std::cout.flags(savedFlags);
    std::cout.precision(savedPrecision);
}
