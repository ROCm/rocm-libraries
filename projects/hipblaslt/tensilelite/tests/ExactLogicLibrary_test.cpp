// Copyright (C) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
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
#include <Tensile/Distance.hpp>
#include <Tensile/ExactLogicLibrary.hpp>
#include <Tensile/MapLibrary.hpp>
#include <Tensile/MatchingLibrary.hpp>
#include <Tensile/PropertyMatching.hpp>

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

    std::shared_ptr<ContractionProblemSelectionLibrary> buildAllMatchingKindsLibrary()
    {
        auto lib = buildMatchingRowsLibrary();

        lib->rows.push_back(ContractionProblemSelectionLibrary::Row(
            makeRowPredicate(std::make_shared<Predicates::Contraction::GridBasedMatching>()),
            std::make_shared<StubTopLibrary>(makeSolution("gridbased", 4))));

        lib->rows.push_back(ContractionProblemSelectionLibrary::Row(
            makeRowPredicate(std::make_shared<Predicates::Contraction::FreeSizeMatching>()),
            std::make_shared<StubTopLibrary>(makeSolution("freesize", 5))));

        return lib;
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

    using Types = std::array<rocisa::DataType, 6>;

    Types allOf(rocisa::DataType type)
    {
        return {type, type, type, type, type, type};
    }

    // And(TypesEqual(types), HighPrecisionAccumulate(hpa)).
    ContractionProblemPredicate typesRow(Types const& types, bool hpa)
    {
        auto typesEqual   = std::make_shared<Predicates::Contraction::TypesEqual>();
        typesEqual->value = types;
        auto accumulate = std::make_shared<Predicates::Contraction::HighPrecisionAccumulateEqual>();
        accumulate->value = hpa;
        return makeRowPredicate(std::make_shared<Predicates::And<ContractionProblemGemm>>(
            std::vector<std::shared_ptr<Predicates::Predicate<ContractionProblemGemm>>>{
                typesEqual, accumulate}));
    }

    // Rows selecting on data types, with rows for Float problems in several
    // places, so that the selected rows are not adjacent.
    std::vector<ContractionProblemSelectionLibrary::Row> typedRows()
    {
        using rocisa::DataType;
        std::vector<ContractionProblemSelectionLibrary::Row> rows;
        auto add = [&rows](Types const& types, bool hpa, std::string const& name, int index) {
            rows.emplace_back(typesRow(types, hpa),
                              std::make_shared<StubTopLibrary>(makeSolution(name, index)));
        };
        add(allOf(DataType::Half), false, "half", 1);
        add(allOf(DataType::Float), false, "float-a", 2);
        add(allOf(DataType::BFloat16), true, "bf16", 3);
        add(allOf(DataType::Float), true, "float-hpa", 4);
        add(allOf(DataType::Half), true, "half-hpa", 5);
        add(allOf(DataType::Float), false, "float-b", 6);
        return rows;
    }

    std::vector<ContractionProblemGemm> typedProblems()
    {
        std::vector<ContractionProblemGemm> problems;
        for(auto type : {rocisa::DataType::Float, rocisa::DataType::Half, rocisa::DataType::Double})
        {
            for(bool hpa : {false, true})
            {
                auto problem = ContractionProblemGemm::GEMM_Strides(false,
                                                                    false,
                                                                    type,
                                                                    type,
                                                                    type,
                                                                    type,
                                                                    64,
                                                                    64,
                                                                    64,
                                                                    1,
                                                                    64,
                                                                    4096,
                                                                    64,
                                                                    4096,
                                                                    64,
                                                                    4096,
                                                                    64,
                                                                    4096,
                                                                    1.0);
                problem.setComputeInputTypeA(type);
                problem.setComputeInputTypeB(type);
                problem.setHighPrecisionAccumulate(hpa);
                problems.push_back(problem);
            }
        }
        return problems;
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

TEST(ExactLogicLibraryTest, FindTopSolutionsKeepsGridBasedAndFreeSizeWhenStreamKSchedulingOn)
{
    auto lib     = buildAllMatchingKindsLibrary();
    auto problem = dummyProblem();
    problem.setParams().setStreamKTileSchedulingMode(1);
    const AMDGPU device = makeDevice(_MI350_CHIP_ID, _SPX_CU, "mi350spx");

    EXPECT_EQ(solutionNames(lib->findTopSolutions(problem, device, 5)),
              (std::vector<std::string>{"prediction", "gridbased", "freesize"}));
}

TEST(ExactLogicLibraryTest, FindTopSolutionsKeepsGridBasedAndFreeSizeWhenStreamK5ForceDynamic)
{
    ScopedStreamK5ForceMode forceDynamic("1");

    auto         lib     = buildAllMatchingKindsLibrary();
    auto         problem = dummyProblem();
    const AMDGPU device  = makeDevice(_MI350_CHIP_ID, _SPX_CU, "mi350spx");

    EXPECT_EQ(solutionNames(lib->findTopSolutions(problem, device, 5)),
              (std::vector<std::string>{"prediction", "gridbased", "freesize"}));
}

TEST(ExactLogicLibraryTest, PreparedRowsSelectLikeRowsAddedOneByOne)
{
    ContractionProblemSelectionLibrary prepared(typedRows());
    ContractionProblemSelectionLibrary added;
    for(auto const& row : typedRows())
        added.rows.push_back(row);

    const AMDGPU device = makeDevice(_MI350_CHIP_ID, _SPX_CU, "mi350spx");
    for(auto const& problem : typedProblems())
    {
        SCOPED_TRACE(problem.description());
        for(int count : {1, 2, 3})
        {
            auto const expected = solutionNames(added.findTopSolutions(problem, device, count));
            EXPECT_EQ(solutionNames(prepared.findTopSolutions(problem, device, count)), expected);
        }
        auto const best     = prepared.findBestSolution(problem, device);
        auto const expected = added.findBestSolution(problem, device);
        EXPECT_EQ(best ? best->solutionName : "", expected ? expected->solutionName : "");
    }
}

TEST(ExactLogicLibraryTest, RowsOfTheProblemTypesAreReturnedInRowOrder)
{
    ContractionProblemSelectionLibrary lib(typedRows());
    auto                               problem = typedProblems().front();
    ASSERT_EQ(problem.a().dataType(), rocisa::DataType::Float);
    ASSERT_FALSE(problem.highPrecisionAccumulate());

    const AMDGPU device = makeDevice(_MI350_CHIP_ID, _SPX_CU, "mi350spx");
    EXPECT_EQ(solutionNames(lib.findTopSolutions(problem, device, 3)),
              (std::vector<std::string>{"float-a", "float-b"}));
    EXPECT_EQ(lib.findBestSolution(problem, device)->solutionName, "float-a");

    problem.setHighPrecisionAccumulate(true);
    EXPECT_EQ(solutionNames(lib.findTopSolutions(problem, device, 3)),
              (std::vector<std::string>{"float-hpa"}));
}

TEST(ExactLogicLibraryTest, RowsWithoutLeadingTypesAreAllEvaluated)
{
    auto rows = typedRows();
    rows.insert(rows.begin() + 2,
                ContractionProblemSelectionLibrary::Row(
                    makeRowPredicate(std::make_shared<Predicates::True<ContractionProblemGemm>>()),
                    std::make_shared<StubTopLibrary>(makeSolution("any", 7))));
    ContractionProblemSelectionLibrary lib(rows);

    const AMDGPU device = makeDevice(_MI350_CHIP_ID, _SPX_CU, "mi350spx");
    EXPECT_EQ(solutionNames(lib.findTopSolutions(typedProblems().front(), device, 4)),
              (std::vector<std::string>{"float-a", "any", "float-b"}));
}

TEST(ExactLogicLibraryTest, PredicateDebuggingEvaluatesEveryRow)
{
    const char*       previous = std::getenv("TENSILE_DB");
    const std::string saved    = previous ? previous : "";
    setenv("TENSILE_DB", "0x40010", 1);
    Debug::Instance().reloadDebugBitsForTest();

    ContractionProblemSelectionLibrary lib(typedRows());
    const AMDGPU                       device = makeDevice(_MI350_CHIP_ID, _SPX_CU, "mi350spx");
    ::testing::internal::CaptureStdout();
    auto const names = solutionNames(lib.findTopSolutions(typedProblems().front(), device, 3));
    auto const trace = ::testing::internal::GetCapturedStdout();

    if(previous)
        setenv("TENSILE_DB", saved.c_str(), 1);
    else
        unsetenv("TENSILE_DB");
    Debug::Instance().reloadDebugBitsForTest();

    EXPECT_EQ(names, (std::vector<std::string>{"float-a", "float-b"}));
    size_t rows = 0;
    for(size_t at = trace.find("PREDICATE: ExactLogic: Problem"); at != std::string::npos;
        at        = trace.find("PREDICATE: ExactLogic: Problem", at + 1))
        rows++;
    EXPECT_EQ(rows, lib.rows.size());
}

TEST(ExactLogicLibraryTest, RowKindsSkipTheSameRowsAsTheirTypeNames)
{
    auto lib = buildAllMatchingKindsLibrary();
    for(size_t i = 0; i < lib->rows.size(); i++)
        EXPECT_EQ(lib->rowKind(i), libraryRowKind(lib->rows[i].first)) << i;

    ContractionProblemSelectionLibrary prepared(lib->rows);
    auto const                         problem = dummyProblem();
    const AMDGPU                       device  = makeDevice(_MI350_CHIP_ID, _SPX_CU, "mi350spx");
    EXPECT_EQ(solutionNames(prepared.findTopSolutions(problem, device, 5)),
              solutionNames(lib->findTopSolutions(problem, device, 5)));

    EXPECT_EQ(prepared.rowKind(0), LibraryRowKind::EqualityMatching);
    EXPECT_EQ(prepared.rowKind(1), LibraryRowKind::RangeMatching);
    EXPECT_EQ(prepared.rowKind(2), LibraryRowKind::PredictionMatching);
    EXPECT_EQ(prepared.rowKind(3), LibraryRowKind::GridBasedMatching);
    EXPECT_EQ(prepared.rowKind(4), LibraryRowKind::FreeSizeMatching);
}

TEST(ExactLogicLibraryTest, HardwareRowsSelectLikeRowsAddedOneByOne)
{
    using Rows = std::vector<ContractionHardwareSelectionLibrary::Row>;
    auto row   = [](HardwarePredicate predicate, std::string const& name, int index) {
        return ContractionHardwareSelectionLibrary::Row(
            std::move(predicate), std::make_shared<StubTopLibrary>(makeSolution(name, index)));
    };
    Rows const rows{row(makeHwPred(AMDGPU::Processor::gfx950, _MI355_CHIP_ID), "mi355", 1),
                    row(makeHwPred(AMDGPU::Processor::gfx950, _MI350_CHIP_ID, _SPX_CU), "spx", 2),
                    row(makeHwPred(AMDGPU::Processor::gfx950, _MI350_CHIP_ID, _CPX_CU), "cpx", 3),
                    row(makeHwPred(AMDGPU::Processor::gfx950, _MI350_CHIP_ID), "mi350", 4),
                    row(makeHwPred(AMDGPU::Processor::gfx942), "gfx942", 5)};

    ContractionHardwareSelectionLibrary prepared(rows);
    ContractionHardwareSelectionLibrary added;
    for(auto const& r : rows)
        added.rows.push_back(r);

    auto const problem = dummyProblem();
    for(auto const& device : {makeDevice(_MI350_CHIP_ID, _SPX_CU, "mi350spx"),
                              makeDevice(_MI350_CHIP_ID, _CPX_CU, "mi350cpx"),
                              makeDevice(_MI355_CHIP_ID, _SPX_CU, "mi355spx"),
                              makeDevice(_MI350_CHIP_ID, _SPX_CU, "mi350spx")})
    {
        SCOPED_TRACE(device.deviceName + " " + std::to_string(device.computeUnitCount));
        // Twice: the second call reads the rows remembered for the device.
        for(int repeat = 0; repeat < 2; repeat++)
        {
            EXPECT_EQ(solutionNames(prepared.findTopSolutions(problem, device, 5)),
                      solutionNames(added.findTopSolutions(problem, device, 5)));
            EXPECT_EQ(prepared.findBestSolution(problem, device)->solutionName,
                      added.findBestSolution(problem, device)->solutionName);
        }
    }
    EXPECT_EQ(solutionNames(prepared.findTopSolutions(
                  problem, makeDevice(_MI355_CHIP_ID, _SPX_CU, "mi355spx"), 5)),
              (std::vector<std::string>{"mi355", "spx", "mi350"}));
}

TEST(ExactLogicLibraryTest, HardwareRowsReadingMoreThanTheDeviceAreEvaluatedEveryCall)
{
    struct NamedDevice : public Predicates::Predicate_CRTP<NamedDevice, AMDGPU>
    {
        enum
        {
            HasIndex = false,
            HasValue = false
        };
        static std::string Type()
        {
            return "NamedDevice";
        }
        bool operator()(AMDGPU const& gpu) const override
        {
            return gpu.deviceName == "first";
        }
    };

    ContractionHardwareSelectionLibrary lib(std::vector<ContractionHardwareSelectionLibrary::Row>{
        {HardwarePredicate(std::make_shared<Predicates::IsSubclass<Hardware, AMDGPU>>(
             std::make_shared<NamedDevice>())),
         std::make_shared<StubTopLibrary>(makeSolution("named", 1))}});

    auto const problem = dummyProblem();
    EXPECT_EQ(solutionNames(
                  lib.findTopSolutions(problem, makeDevice(_MI350_CHIP_ID, _SPX_CU, "first"), 1)),
              (std::vector<std::string>{"named"}));
    EXPECT_TRUE(
        lib.findTopSolutions(problem, makeDevice(_MI350_CHIP_ID, _SPX_CU, "second"), 1).empty());
}

TEST(ProblemMapLibraryTest, OperationIdentifierKeyFindsTheSameLibrary)
{
    auto problem = dummyProblem();
    auto other   = ContractionProblemGemm::GEMM(true, false, 64, 64, 64, 64, 64, 64, 1.0, false, 1);
    ASSERT_NE(problem.operationIdentifier(), other.operationIdentifier());

    ContractionProblemMapLibrary lib;
    lib.property = std::make_shared<Contraction::OperationIdentifier>();
    lib.map.emplace(problem.operationIdentifier(),
                    std::make_shared<StubTopLibrary>(makeSolution("mapped", 1)));

    const AMDGPU device = makeDevice(_MI350_CHIP_ID, _SPX_CU, "mi350spx");
    for(bool byOperationIdentifier : {false, true})
    {
        SCOPED_TRACE(byOperationIdentifier);
        lib.keyIsOperationIdentifier = byOperationIdentifier;
        EXPECT_EQ(solutionNames(lib.findTopSolutions(problem, device, 1)),
                  (std::vector<std::string>{"mapped"}));
        EXPECT_TRUE(lib.findTopSolutions(other, device, 1).empty());
    }
}

TEST(ExactLogicLibraryTest, FindTopSolutionsReturnsOnlyPredictionWithPredictionLib)
{
    const char*       previous = std::getenv("TENSILE_PREDICTION_LIB");
    const std::string saved    = previous ? previous : "";
    setenv("TENSILE_PREDICTION_LIB", "1", 1);
    Debug::Instance().reloadDebugBitsForTest();

    auto         lib     = buildAllMatchingKindsLibrary();
    auto         problem = dummyProblem();
    const AMDGPU device  = makeDevice(_MI350_CHIP_ID, _SPX_CU, "mi350spx");
    const auto   names   = solutionNames(lib->findTopSolutions(problem, device, 5));

    if(previous)
        setenv("TENSILE_PREDICTION_LIB", saved.c_str(), 1);
    else
        unsetenv("TENSILE_PREDICTION_LIB");
    Debug::Instance().reloadDebugBitsForTest();

    EXPECT_EQ(names, (std::vector<std::string>{"prediction"}));
}

namespace
{
    // Sets an environment variable (unsets it for nullopt) for the lifetime of
    // the object, and makes Debug read it again.
    class ScopedSetting
    {
    public:
        ScopedSetting(char const* name, std::optional<std::string> value)
            : m_name(name)
        {
            if(char const* previous = std::getenv(name))
                m_previous = previous;
            if(value)
                setenv(name, value->c_str(), 1);
            else
                unsetenv(name);
            Debug::Instance().reloadDebugBitsForTest();
        }

        ~ScopedSetting()
        {
            if(m_previous)
                setenv(m_name, m_previous->c_str(), 1);
            else
                unsetenv(m_name);
            Debug::Instance().reloadDebugBitsForTest();
        }

        ScopedSetting(ScopedSetting const&)            = delete;
        ScopedSetting& operator=(ScopedSetting const&) = delete;

    private:
        char const*                m_name;
        std::optional<std::string> m_previous;
    };

    // Returns its kernels, as many as asked for, and counts the calls that ask
    // and those made in a TilewrightRowOrder; as a Prediction row's library it
    // says whether a tilewright model ranks it.
    class KernelRow : public ContractionLibrary
    {
    public:
        explicit KernelRow(std::vector<std::string> const& names, bool model = false)
            : m_model(model)
        {
            for(auto const& name : names)
                m_solutions.push_back(makeSolution(name, static_cast<int>(m_solutions.size())));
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
            return m_solutions.empty() ? nullptr : m_solutions.front();
        }

        SolutionSet<ContractionSolution>
            findAllSolutions(ContractionProblemGemm const&,
                             Hardware const&,
                             SolutionLibrarySearchType
                             = SolutionLibrarySearchType::DEFAULT) const override
        {
            return SolutionSet<ContractionSolution>(m_solutions.begin(), m_solutions.end());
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
            return "KernelRow";
        }

        std::string description() const override
        {
            return "KernelRow";
        }

        SolutionVector<ContractionSolution> findTopSolutions(ContractionProblemGemm const&,
                                                             Hardware const&,
                                                             int count) const override
        {
            m_calls++;
            if(TilewrightRowOrder::current() != nullptr)
                m_ordered++;
            return SolutionVector<ContractionSolution>(
                m_solutions.begin(),
                m_solutions.begin() + std::min<size_t>(m_solutions.size(), std::max(count, 0)));
        }

        bool hasTilewrightModel() const override
        {
            return m_model;
        }

        int calls() const
        {
            return m_calls;
        }

        int ordered() const
        {
            return m_ordered;
        }

    private:
        SolutionVector<ContractionSolution> m_solutions;
        bool                                m_model;
        mutable int                         m_calls   = 0;
        mutable int                         m_ordered = 0;
    };

    using Row       = ContractionProblemSelectionLibrary::Row;
    using Rows      = std::vector<Row>;
    using Equality  = Predicates::Contraction::EqualityMatching;
    using GridBased = Predicates::Contraction::GridBasedMatching;
    using Predicted = Predicates::Contraction::PredictionMatching;
    using AnyRow    = Predicates::True<ContractionProblemGemm>;

    template <typename Kind>
    Row rowOf(std::shared_ptr<ContractionLibrary> library)
    {
        return Row(makeRowPredicate(std::make_shared<Kind>()), std::move(library));
    }

    std::shared_ptr<KernelRow> kernels(std::vector<std::string> const& names, bool model = false)
    {
        return std::make_shared<KernelRow>(names, model);
    }

    // The library files of a problem type as a lazily loaded library holds
    // them: a row of the problem's types for each file, in the given order,
    // holding the rows of that file.
    std::shared_ptr<ContractionProblemSelectionLibrary> files(std::vector<Rows> const& rows)
    {
        Rows typeRows;
        for(auto const& file : rows)
            typeRows.emplace_back(typesRow(allOf(rocisa::DataType::Float), false),
                                  std::make_shared<ContractionProblemSelectionLibrary>(file));
        return std::make_shared<ContractionProblemSelectionLibrary>(typeRows);
    }

    using Names = std::vector<std::string>;

    // The solutions `lib` returns for `count` with tilewright off and on.
    std::pair<Names, Names> bothOrders(ContractionProblemSelectionLibrary const& lib, int count)
    {
        auto const   problem = typedProblems().front();
        const AMDGPU device  = makeDevice(_MI350_CHIP_ID, _SPX_CU, "mi350spx");
        Names        off, on;
        {
            ScopedSetting tilewright("TENSILE_USE_TILEWRIGHT", std::nullopt);
            off = solutionNames(lib.findTopSolutions(problem, device, count));
        }
        {
            ScopedSetting tilewright("TENSILE_USE_TILEWRIGHT", "1");
            on = solutionNames(lib.findTopSolutions(problem, device, count));
        }
        return {off, on};
    }
} // namespace

TEST(ExactLogicLibraryTest, ALoadedTilewrightModelIsSearchedBeforeTheGridBasedRowsBeforeIt)
{
    // An Equality file without the problem's size, a GridBased file, then the
    // file of the Prediction table, which holds a GridBased row of its own.
    auto exact = kernels({});
    auto grid  = kernels({"gridbased"});
    auto table = kernels({"prediction-1", "prediction-2"}, true);
    auto own   = kernels({"gridbased-2"});
    auto lib   = files({{rowOf<Equality>(exact)},
                        {rowOf<GridBased>(grid)},
                        {rowOf<Predicted>(table), rowOf<GridBased>(own)}});

    auto const [off1, on1] = bothOrders(*lib, 1);
    EXPECT_EQ(off1, (Names{"gridbased"}));
    EXPECT_EQ(on1, (Names{"prediction-1"}));
    // With tilewright on, the rows after the model's were not searched.
    EXPECT_EQ(exact->calls(), 2);
    EXPECT_EQ(grid->calls(), 1);
    EXPECT_EQ(table->calls(), 1);
    EXPECT_EQ(own->calls(), 0);
    EXPECT_EQ(exact->ordered(), 1);
    EXPECT_EQ(table->ordered(), 1);

    auto const [off, on] = bothOrders(*lib, 5);
    EXPECT_EQ(off, (Names{"gridbased", "prediction-1", "prediction-2", "gridbased-2"}));
    EXPECT_EQ(on, (Names{"prediction-1", "prediction-2", "gridbased", "gridbased-2"}));
    // Each walk searched each row once.
    EXPECT_EQ(exact->calls(), 4);
    EXPECT_EQ(grid->calls(), 3);
    EXPECT_EQ(table->calls(), 3);
    EXPECT_EQ(own->calls(), 2);
}

TEST(ExactLogicLibraryTest, TheRowsKeepTheirOrderWithoutALoadedTilewrightModel)
{
    auto grid  = kernels({"gridbased"});
    auto table = kernels({"prediction-1", "prediction-2"});
    auto own   = kernels({"gridbased-2"});

    auto lib = files({{rowOf<GridBased>(grid)}, {rowOf<Predicted>(table), rowOf<GridBased>(own)}});

    auto const [off1, on1] = bothOrders(*lib, 1);
    EXPECT_EQ(on1, off1);
    EXPECT_EQ(on1, (Names{"gridbased"}));
    auto const [off, on] = bothOrders(*lib, 5);
    EXPECT_EQ(on, off);
    EXPECT_EQ(on, (Names{"gridbased", "prediction-1", "prediction-2", "gridbased-2"}));
    EXPECT_EQ(grid->calls(), 4);
    EXPECT_EQ(table->calls(), 2);
    EXPECT_EQ(own->calls(), 2);
}

TEST(ExactLogicLibraryTest, EqualityRowsAnswerTheirSizesBeforeALoadedTilewrightModel)
{
    for(bool model : {true, false})
    {
        SCOPED_TRACE(model);
        auto exact = kernels({"equality"});
        auto grid  = kernels({"gridbased"});
        auto table = kernels({"prediction"}, model);

        auto lib = files(
            {{rowOf<GridBased>(grid)}, {rowOf<Equality>(exact)}, {rowOf<Predicted>(table)}});

        auto const [off1, on1] = bothOrders(*lib, 1);
        EXPECT_EQ(off1, (Names{"gridbased"}));
        EXPECT_EQ(on1, (model ? Names{"equality"} : Names{"gridbased"}));
        auto const [off, on] = bothOrders(*lib, 3);
        EXPECT_EQ(off, (Names{"gridbased", "equality", "prediction"}));
        EXPECT_EQ(on, (model ? Names{"equality", "prediction", "gridbased"} : off));
        // With a model, the second walk searched the Equality row, which
        // answered a request for one solution.
        EXPECT_EQ(exact->calls(), model ? 3 : 2);
        EXPECT_EQ(table->calls(), 2);
    }

    auto exact = kernels({"equality"});
    auto lib   = files({{rowOf<Equality>(exact)},
                        {rowOf<GridBased>(kernels({"gridbased"}))},
                        {rowOf<Predicted>(kernels({"prediction"}, true))}});
    EXPECT_EQ(bothOrders(*lib, 1).second, (Names{"equality"}));
    EXPECT_EQ(bothOrders(*lib, 3).second, (Names{"equality", "prediction", "gridbased"}));
}

TEST(ExactLogicLibraryTest, TheRowsAfterALoadedTilewrightModelFollowInTheirOrder)
{
    auto lib = files({{rowOf<Predicted>(kernels({"origami"}))},
                      {rowOf<GridBased>(kernels({"gridbased-1"}))},
                      {rowOf<Predicted>(kernels({"prediction"}, true))},
                      {rowOf<GridBased>(kernels({"gridbased-2"}))},
                      {rowOf<Equality>(kernels({"equality"}))}});

    auto const [off, on] = bothOrders(*lib, 8);
    EXPECT_EQ(off, (Names{"origami", "gridbased-1", "prediction", "gridbased-2", "equality"}));
    EXPECT_EQ(on, (Names{"origami", "prediction", "gridbased-1", "gridbased-2", "equality"}));

    // A model whose row the search reaches before any GridBased row is in place.
    lib = files({{rowOf<Predicted>(kernels({"prediction"}, true))},
                 {rowOf<GridBased>(kernels({"gridbased"}))}});

    auto const [off2, on2] = bothOrders(*lib, 4);
    EXPECT_EQ(on2, off2);
    EXPECT_EQ(on2, (Names{"prediction", "gridbased"}));

    // The search looks ahead to the next Prediction row only.
    lib = files({{rowOf<GridBased>(kernels({"gridbased"}))},
                 {rowOf<Predicted>(kernels({"origami"}))},
                 {rowOf<Predicted>(kernels({"prediction"}, true))}});

    auto const [off3, on3] = bothOrders(*lib, 4);
    EXPECT_EQ(on3, off3);
}

TEST(ExactLogicLibraryTest, RowsHoldingKernelsOfOtherKindsKeepTheRowOrder)
{
    // A row of no selection kind that holds kernels before the GridBased row
    // is searched once, in its place.
    auto other = kernels({"other"});
    auto lib   = files({{rowOf<AnyRow>(other)},
                        {rowOf<GridBased>(kernels({"gridbased"}))},
                        {rowOf<Predicted>(kernels({"prediction"}, true))}});
    EXPECT_EQ(bothOrders(*lib, 4).second, (Names{"other", "prediction", "gridbased"}));
    EXPECT_EQ(other->calls(), 2);

    // One between the GridBased row and the model's cannot wait for it: the
    // rows keep their order, and each is searched once more.
    auto between = kernels({"other"});
    auto grid    = kernels({"gridbased"});
    auto table   = kernels({"prediction"}, true);

    lib = files({{rowOf<GridBased>(grid)}, {rowOf<AnyRow>(between)}, {rowOf<Predicted>(table)}});

    auto const [off, on] = bothOrders(*lib, 4);
    EXPECT_EQ(on, off);
    EXPECT_EQ(on, (Names{"gridbased", "other", "prediction"}));
    EXPECT_EQ(grid->calls(), 2);
    EXPECT_EQ(table->calls(), 2);
    EXPECT_EQ(between->calls(), 3);
}

TEST(ExactLogicLibraryTest, PredictionLibWithTilewrightReturnsOnlyPrediction)
{
    ScopedSetting predictionLib("TENSILE_PREDICTION_LIB", "1");

    auto table = kernels({"prediction"}, true);
    auto lib   = files({{rowOf<Equality>(kernels({"equality"}))},
                        {rowOf<GridBased>(kernels({"gridbased"}))},
                        {rowOf<Predicted>(table)}});

    auto const [off, on] = bothOrders(*lib, 3);
    EXPECT_EQ(off, (Names{"prediction"}));
    EXPECT_EQ(on, (Names{"prediction"}));
    // Prediction rows alone answer, in their order: no order is made.
    EXPECT_EQ(table->calls(), 2);
    EXPECT_EQ(table->ordered(), 0);
}

TEST(ExactLogicLibraryTest, AnOrderOfManyRowsSearchesEachRowOnce)
{
    // More rows than an order keeps in place: files of an Equality row
    // without the problem's size before the GridBased row and the model's,
    // and files of Equality rows that answer after them.
    std::vector<std::shared_ptr<KernelRow>> before, after;
    std::vector<Rows>                       rows;
    for(int i = 0; i < 10; i++)
    {
        before.push_back(kernels({}));
        rows.push_back({rowOf<Equality>(before.back())});
    }
    auto grid  = kernels({"gridbased"});
    auto table = kernels({"prediction-1", "prediction-2"}, true);
    rows.push_back({rowOf<GridBased>(grid)});
    rows.push_back({rowOf<Predicted>(table)});
    Names tail;
    for(int i = 0; i < 10; i++)
    {
        tail.push_back("equality-" + std::to_string(i));
        after.push_back(kernels({tail.back()}));
        rows.push_back({rowOf<Equality>(after.back())});
    }
    auto lib = files(rows);

    auto const [off, on] = bothOrders(*lib, 32);
    Names expectedOff{"gridbased", "prediction-1", "prediction-2"};
    Names expectedOn{"prediction-1", "prediction-2", "gridbased"};
    expectedOff.insert(expectedOff.end(), tail.begin(), tail.end());
    expectedOn.insert(expectedOn.end(), tail.begin(), tail.end());
    EXPECT_EQ(off, expectedOff);
    EXPECT_EQ(on, expectedOn);
    // Once with tilewright off, once in the order's walks.
    for(auto const& row : before)
    {
        EXPECT_EQ(row->calls(), 2);
        EXPECT_EQ(row->ordered(), 1);
    }
    for(auto const& row : after)
        EXPECT_EQ(row->calls(), 2);
    EXPECT_EQ(grid->calls(), 2);
    EXPECT_EQ(table->calls(), 2);
}

namespace
{
    // The routes of findTopRows: tilewright off, tilewright on, and
    // TENSILE_PREDICTION_LIB with tilewright on.
    struct Route
    {
        char const*                name;
        std::optional<std::string> tilewright;
        std::optional<std::string> predictionLib;
    };

    std::vector<Route> const routes = {{"tilewright off", std::nullopt, std::nullopt},
                                       {"tilewright on", "1", std::nullopt},
                                       {"prediction library", "1", "1"}};

    // True, counting its evaluations.
    class CountingTrue : public Predicates::Predicate_CRTP<CountingTrue, ContractionProblemGemm>
    {
    public:
        enum
        {
            HasIndex = false,
            HasValue = false
        };

        static std::string Type()
        {
            return "CountingTrue";
        }

        bool operator()(ContractionProblemGemm const&) const override
        {
            evaluations++;
            return true;
        }

        bool debugEval(ContractionProblemGemm const& problem, std::ostream&) const override
        {
            return (*this)(problem);
        }

        mutable int evaluations = 0;
    };

    // A library that answers that it returns only exact keys, and none for any
    // problem.
    class NoKeys : public KernelRow
    {
    public:
        NoKeys()
            : KernelRow({"no-keys"})
        {
        }

        RouteYield routeYield(unsigned) const override
        {
            return RouteYield::ExactKeys;
        }

        bool returnsNothing(ContractionProblemGemm const&, unsigned) const override
        {
            return true;
        }
    };

    ContractionProblemGemm gemmOf(size_t m, size_t n, size_t k)
    {
        auto problem = ContractionProblemGemm::GEMM(false, false, m, n, k, m, k, m, 1.0, false, 1);
        problem.setComputeInputTypeA(rocisa::DataType::Float);
        problem.setComputeInputTypeB(rocisa::DataType::Float);
        return problem;
    }

    // An Equality bank keyed as TensileCreateLibrary keys one (FreeSizeA,
    // FreeSizeB, BatchSize and BoundSize, each of index 0), holding `kernel` at
    // the size of `problem`.
    std::shared_ptr<ContractionProblemMatchingLibrary> bankOf(ContractionProblemGemm const& problem,
                                                              std::shared_ptr<KernelRow>    kernel)
    {
        using Key   = std::array<int64_t, 4>;
        using Table = Matching::DistanceMatchingTable<Key,
                                                      ContractionProblemGemm,
                                                      std::shared_ptr<ContractionLibrary>,
                                                      std::shared_ptr<ContractionSolution>,
                                                      Matching::Equality<Key>>;

        auto freeA   = std::make_shared<Contraction::FreeSizeA>();
        freeA->index = 0;
        auto freeB   = std::make_shared<Contraction::FreeSizeB>();
        freeB->index = 0;
        auto batch   = std::make_shared<Contraction::BatchSize>();
        batch->index = 0;
        auto bound   = std::make_shared<Contraction::BoundSize>();
        bound->index = 0;

        auto table        = std::make_shared<Table>();
        table->properties = {freeA, freeB, batch, bound};
        Key const key{static_cast<int64_t>(problem.freeSizeA(0)),
                      static_cast<int64_t>(problem.freeSizeB(0)),
                      static_cast<int64_t>(problem.batchSize(0)),
                      static_cast<int64_t>(problem.boundSize(0))};
        table->table.push_back({key, std::move(kernel), 1.0});
        auto lib   = std::make_shared<ContractionProblemMatchingLibrary>();
        lib->table = table;
        return lib;
    }
} // namespace

// A row whose predicate rejects the problem is passed over on every route
// without its library being asked anything, also when it has none.
TEST(ExactLogicLibraryTest, ARejectedRowWithoutALibraryIsPassedOver)
{
    const AMDGPU                       device = makeDevice(_MI350_CHIP_ID, _SPX_CU, "mi350spx");
    ContractionProblemSelectionLibrary lib(
        Rows{Row(makeRowPredicate(std::make_shared<Predicates::False<ContractionProblemGemm>>()),
                 nullptr),
             rowOf<AnyRow>(kernels({"next"}))});
    for(auto const& route : routes)
    {
        SCOPED_TRACE(route.name);
        ScopedSetting tilewright("TENSILE_USE_TILEWRIGHT", route.tilewright);
        ScopedSetting predictionLib("TENSILE_PREDICTION_LIB", route.predictionLib);
        EXPECT_EQ(solutionNames(lib.findTopSolutions(gemmOf(1024, 1024, 1024), device, 1)),
                  (Names{"next"}));
    }
}

// The row of a CU-specific Equality bank, a row of the problem's types that
// leads to a library of one Equality row, answers the size it holds and is
// passed over before its predicate for any other size; the prediction library
// drops Equality rows, so there it is always passed over.
TEST(ExactLogicLibraryTest, AnEqualityBankRowIsPassedOverForSizesItDoesNotHold)
{
    const AMDGPU device = makeDevice(_MI350_CHIP_ID, _SPX_CU, "mi350spx");
    auto const   held   = gemmOf(4096, 4096, 512);
    auto const   other  = gemmOf(1024, 1024, 1024);
    auto const   gate   = std::make_shared<CountingTrue>();
    auto const   bank   = std::make_shared<ContractionProblemSelectionLibrary>(
        Rows{rowOf<Equality>(bankOf(held, kernels({"bank"})))});
    ContractionProblemSelectionLibrary lib(
        Rows{Row(makeRowPredicate(gate), bank), rowOf<Predicted>(kernels({"model"}))});
    for(auto const& route : routes)
    {
        SCOPED_TRACE(route.name);
        ScopedSetting tilewright("TENSILE_USE_TILEWRIGHT", route.tilewright);
        ScopedSetting predictionLib("TENSILE_PREDICTION_LIB", route.predictionLib);
        bool const    prediction = route.predictionLib.has_value();

        int const before = gate->evaluations;
        EXPECT_EQ(solutionNames(lib.findTopSolutions(other, device, 1)), (Names{"model"}));
        EXPECT_EQ(gate->evaluations, before);

        EXPECT_EQ(solutionNames(lib.findTopSolutions(held, device, 1)),
                  (Names{prediction ? "model" : "bank"}));
        EXPECT_EQ(gate->evaluations, before + (prediction ? 0 : 1));
    }
}

// Whether a library returns nothing never reads a row without a library: rows
// do not change once a library answers, but one cleared afterwards makes the
// answer "possibly something", and the row is searched again.
TEST(ExactLogicLibraryTest, ReturnsNothingReadsNoRowWithoutALibrary)
{
    const AMDGPU device = makeDevice(_MI350_CHIP_ID, _SPX_CU, "mi350spx");
    auto const   inner  = std::make_shared<ContractionProblemSelectionLibrary>(
        Rows{Row(makeRowPredicate(std::make_shared<Predicates::False<ContractionProblemGemm>>()),
                 std::make_shared<NoKeys>())});
    ContractionProblemSelectionLibrary outer(
        Rows{rowOf<AnyRow>(inner), rowOf<AnyRow>(kernels({"next"}))});
    ScopedSetting tilewright("TENSILE_USE_TILEWRIGHT", std::nullopt);
    ScopedSetting predictionLib("TENSILE_PREDICTION_LIB", std::nullopt);
    auto const    problem = gemmOf(1024, 1024, 1024);

    EXPECT_EQ(inner->routeYield(0), RouteYield::ExactKeys);
    EXPECT_TRUE(inner->returnsNothing(problem, 0));
    EXPECT_EQ(solutionNames(outer.findTopSolutions(problem, device, 1)), (Names{"next"}));
    inner->rows[0].second = nullptr;
    EXPECT_FALSE(inner->returnsNothing(problem, 0));
    EXPECT_EQ(solutionNames(outer.findTopSolutions(problem, device, 1)), (Names{"next"}));
}

namespace
{
    using BankKey   = std::array<int64_t, 4>;
    using BankTable = Matching::DistanceMatchingTable<BankKey,
                                                      ContractionProblemGemm,
                                                      std::shared_ptr<ContractionLibrary>,
                                                      std::shared_ptr<ContractionSolution>,
                                                      Matching::Equality<BankKey>>;

    // A problem whose key in a table keyed as bankOf() keys one (FreeSizeA,
    // FreeSizeB, BatchSize, BoundSize) is `key`.
    ContractionProblemGemm problemOfKey(BankKey const& key)
    {
        size_t const m = key[0], n = key[1], batch = key[2], k = key[3];
        auto         problem = ContractionProblemGemm::GEMM_Strides(false,
                                                            false,
                                                            rocisa::DataType::Float,
                                                            rocisa::DataType::Float,
                                                            rocisa::DataType::Float,
                                                            rocisa::DataType::Float,
                                                            m,
                                                            n,
                                                            k,
                                                            batch,
                                                            m,
                                                            m * k,
                                                            k,
                                                            k * n,
                                                            m,
                                                            m * n,
                                                            m,
                                                            m * n,
                                                            1.0);
        problem.setComputeInputTypeA(rocisa::DataType::Float);
        problem.setComputeInputTypeB(rocisa::DataType::Float);
        return problem;
    }

    // A table keyed as bankOf() keys one, with an entry at each of `keys`,
    // sorted as deserialization sorts it; its entries name no library.
    std::shared_ptr<BankTable> bankTableOf(std::vector<BankKey> const& keys)
    {
        auto freeA   = std::make_shared<Contraction::FreeSizeA>();
        freeA->index = 0;
        auto freeB   = std::make_shared<Contraction::FreeSizeB>();
        freeB->index = 0;
        auto batch   = std::make_shared<Contraction::BatchSize>();
        batch->index = 0;
        auto bound   = std::make_shared<Contraction::BoundSize>();
        bound->index = 0;

        auto table        = std::make_shared<BankTable>();
        table->properties = {freeA, freeB, batch, bound};
        for(auto const& key : keys)
            table->table.push_back({key, nullptr, 1.0});
        std::sort(table->table.begin(), table->table.end(), [](auto const& a, auto const& b) {
            return a.key < b.key;
        });
        return table;
    }

    // Distinct keys of sizes TensileCreateLibrary's banks hold, from a fixed
    // sequence.
    std::vector<BankKey> bankKeys(size_t count, std::uint64_t seed)
    {
        std::vector<BankKey> keys;
        std::uint64_t        state = seed;
        auto                 next  = [&state](int64_t bound) {
            state = state * 6364136223846793005ull + 1442695040888963407ull;
            return static_cast<int64_t>((state >> 33) % static_cast<std::uint64_t>(bound)) + 1;
        };
        while(keys.size() < count)
        {
            BankKey const key{next(16384), next(16384), next(4), next(65536)};
            if(std::find(keys.begin(), keys.end(), key) == keys.end())
                keys.push_back(key);
        }
        return keys;
    }

    bool holds(std::vector<BankKey> sorted, BankKey const& key)
    {
        std::sort(sorted.begin(), sorted.end());
        return std::binary_search(sorted.begin(), sorted.end(), key);
    }
} // namespace

// An Equality table's key filter is made from its keys when it is loaded; with
// it, the table lacks exactly the keys its search does not find: every key it
// holds, every key next to one (each size one up or down) and keys of the
// sizes its keys have answer as std::lower_bound does, and the filter turns
// away most keys the table lacks without a search.
TEST(ExactLogicLibraryTest, AnEqualityTableLacksTheKeysItsSearchLacks)
{
    for(size_t const count : {size_t{0}, size_t{1}, size_t{2}, size_t{3}, size_t{64}, size_t{2600}})
    {
        SCOPED_TRACE(count);
        auto const keys  = bankKeys(count, 0x5eed + count);
        auto const table = bankTableOf(keys);
        EXPECT_FALSE(table->keyFilter.built());
        table->buildKeyFilter();
        EXPECT_TRUE(table->keyFilter.built());

        std::vector<BankKey> others = bankKeys(2000, 0xa11 + count);
        for(auto const& key : keys)
        {
            EXPECT_FALSE(table->lacksKey(problemOfKey(key)));
            for(size_t i = 0; i < key.size(); ++i)
            {
                for(int64_t const step : {int64_t{-1}, int64_t{1}})
                {
                    BankKey next = key;
                    next[i] += step;
                    if(next[i] >= 1)
                        others.push_back(next);
                }
            }
        }
        size_t absent = 0, turnedAway = 0;
        for(auto const& key : others)
        {
            bool const held = holds(keys, key);
            EXPECT_EQ(table->lacksKey(problemOfKey(key)), !held);
            if(!held)
            {
                ++absent;
                turnedAway += table->keyFilter.mayHold(key, table->table.size()) ? 0 : 1;
            }
        }
        // The filter turns away all but a few of the keys that a table lacks.
        EXPECT_GE(turnedAway * 10, absent * 9);
    }
}

// A table without a key filter of its entries searches for every key: one
// made by hand, and one that gains an entry after its filter was made, until
// the filter is made again.
TEST(ExactLogicLibraryTest, AnEqualityTableSearchesWithoutAFilterOfItsEntries)
{
    auto const keys  = bankKeys(65, 0xbeef);
    auto const first = std::vector<BankKey>(keys.begin(), keys.end() - 1);
    auto const table = bankTableOf(first);
    for(auto const& key : keys)
        EXPECT_EQ(table->lacksKey(problemOfKey(key)), !holds(first, key));

    table->buildKeyFilter();
    EXPECT_TRUE(table->lacksKey(problemOfKey(keys.back())));
    table->table.push_back({keys.back(), nullptr, 1.0});
    std::sort(table->table.begin(), table->table.end(), [](auto const& a, auto const& b) {
        return a.key < b.key;
    });
    for(auto const& key : keys)
        EXPECT_FALSE(table->lacksKey(problemOfKey(key)));
    table->buildKeyFilter();
    for(auto const& key : keys)
        EXPECT_FALSE(table->lacksKey(problemOfKey(key)));
}

// A table whose keys change in place after its filter was made, with as many
// entries, keeps a filter of other keys: madeFrom() tells it, builds with
// assertions stop at a key that filter turns away, and the table answers for
// its new keys once the filter is made again. The same keys in another order
// keep the filter.
TEST(ExactLogicLibraryTest, AnEqualityTableMakesItsFilterAgainAfterItsKeysChange)
{
    auto const keys      = bankKeys(65, 0xf00d);
    auto const table     = bankTableOf(keys);
    auto const sortTable = [&table]() {
        std::sort(table->table.begin(), table->table.end(), [](auto const& a, auto const& b) {
            return a.key < b.key;
        });
    };
    table->buildKeyFilter();
    EXPECT_TRUE(table->keyFilter.madeFrom(table->table));
    std::reverse(table->table.begin(), table->table.end());
    EXPECT_TRUE(table->keyFilter.madeFrom(table->table));
    sortTable();

    // A key the table lacks, and that its filter turns away, replaces one of
    // its keys in place.
    BankKey changed{};
    for(auto const& candidate : bankKeys(1000, 0xc0ffee))
    {
        if(!holds(keys, candidate) && !table->keyFilter.mayHold(candidate, table->table.size()))
        {
            changed = candidate;
            break;
        }
    }
    ASSERT_NE(changed, BankKey{});
    BankKey const removed = table->table[32].key;
    table->table[32].key  = changed;
    sortTable();
    EXPECT_EQ(table->table.size(), keys.size());
    EXPECT_FALSE(table->keyFilter.madeFrom(table->table));
    EXPECT_DEBUG_DEATH(table->lacksKey(problemOfKey(changed)), "madeFrom");

    table->buildKeyFilter();
    EXPECT_TRUE(table->keyFilter.madeFrom(table->table));
    std::vector<BankKey> now;
    for(auto const& entry : table->table)
        now.push_back(entry.key);
    EXPECT_FALSE(table->lacksKey(problemOfKey(changed)));
    EXPECT_TRUE(table->lacksKey(problemOfKey(removed)));
    for(auto const& key : keys)
        EXPECT_EQ(table->lacksKey(problemOfKey(key)), !holds(now, key));
}

// The filter of a table whose keys have more properties than the fixed-size
// keys (a std::vector key) holds them as well.
TEST(ExactLogicLibraryTest, AKeyFilterHoldsVectorKeys)
{
    using Key = std::vector<int64_t>;
    std::vector<Matching::MatchingTableEntry<Key, int>> entries;
    for(int64_t i = 1; i <= 500; ++i)
        entries.push_back({Key{i, 2 * i, 3 * i, 5, 7, 11, 13, 17, 19, 23, i % 3}, 0, 1.0});
    Matching::KeyFilter<Key> filter;
    EXPECT_TRUE(filter.mayHold(entries.front().key, entries.size()));
    filter.build(entries);
    size_t turnedAway = 0;
    for(auto const& entry : entries)
    {
        EXPECT_TRUE(filter.mayHold(entry.key, entries.size()));
        Key other = entry.key;
        other[1] += 1;
        turnedAway += filter.mayHold(other, entries.size()) ? 0 : 1;
        EXPECT_TRUE(filter.mayHold(other, entries.size() + 1));
    }
    EXPECT_GE(turnedAway * 10, entries.size() * 9);
}
