// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// The `externals` key as the YAML backend reads it: a matching-table row that
// names a stub selects, through the normal query, the solution the stub names.

#include <gtest/gtest.h>

#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <string>

#include <unistd.h>

#include <llvm/Support/raw_ostream.h>

#include <Tensile/ContractionLibrary.hpp>
#include <Tensile/MasterSolutionLibrary.hpp>
#include <Tensile/Predicates.hpp>
#include <Tensile/SingleSolutionLibrary.hpp>
#include <Tensile/Tensile.hpp>
#include <Tensile/llvm/YAML.hpp>

namespace fs = std::filesystem;

using namespace TensileLite;

namespace
{
    using Gemm   = ContractionProblemGemm;
    using Master = MasterSolutionLibrary<Gemm, ContractionSolution>;
    using Single = SingleSolutionLibrary<Gemm, ContractionSolution>;

    constexpr int      kStubIndex   = 1 << 20;
    constexpr int      kTargetIndex = 0;
    constexpr uint64_t kTargetUid   = 0x8000000000000123ull;

    /// The flow collection the YAML writer gives `key`, such as `[ ... ]`.
    /// Empty if `key` has no flow collection. Quoted scalars may hold brackets.
    std::string flowValue(std::string const& text, std::string const& key)
    {
        const auto at = text.find(key + ": ");
        if(at == std::string::npos)
            return {};
        const auto begin = at + key.size() + 2;
        if(begin >= text.size() || (text[begin] != '[' && text[begin] != '{'))
            return {};
        int  depth = 0;
        char quote = 0;
        for(size_t i = begin; i < text.size(); ++i)
        {
            const char c = text[i];
            if(quote)
                quote = c == quote ? 0 : quote;
            else if(c == '\'' || c == '"')
                quote = c;
            else if(c == '[' || c == '{')
                ++depth;
            else if((c == ']' || c == '}') && --depth == 0)
                return text.substr(begin, i + 1 - begin);
        }
        return {};
    }

    /// A matching table whose one Range row, for M in [128, 768], N in
    /// [1024, 1408], any batch and K in [49024, 49280], names the stub.
    std::string treeNamingTheStub()
    {
        return "library:\n"
               "  type: Matching\n"
               "  distance: Range\n"
               "  properties:\n"
               "  - {index: 0, type: FreeSizeA}\n"
               "  - {index: 0, type: FreeSizeA}\n"
               "  - {index: 0, type: FreeSizeB}\n"
               "  - {index: 0, type: FreeSizeB}\n"
               "  - {index: 0, type: BatchSize}\n"
               "  - {index: 0, type: BatchSize}\n"
               "  - {index: 0, type: BoundSize}\n"
               "  - {index: 0, type: BoundSize}\n"
               "  table:\n"
               "  - index: "
               + std::to_string(kStubIndex)
               + "\n"
                 "    key: [128, 768, 1024, 1408, -1, -1, 49024, 49280]\n"
                 "    speed: 0\n";
    }

    /// A master holding only the target, which accepts every problem and
    /// device, and the stub that names it. Written by the YAML writer, so the
    /// solution has every key the reader requires.
    std::shared_ptr<Master> stubAndTarget()
    {
        auto target               = std::make_shared<ContractionSolution>();
        target->index             = kTargetIndex;
        target->solutionUid       = kTargetUid;
        target->problemPredicate  = std::make_shared<Predicates::True<Gemm>>();
        target->hardwarePredicate = std::make_shared<Predicates::True<Hardware>>();
        // A fixed mapping: 0 asks the query for a HIP device to compute one.
        target->sizeMapping.workGroupMapping    = 1;
        target->sizeMapping.workGroupMappingXCC = 1;

        auto master                     = std::make_shared<Master>();
        master->solutions[kTargetIndex] = target;
        master->library                 = std::make_shared<Single>(target);
        master->externals = std::make_shared<ExternalSolutionResolver<ContractionSolution>>();
        master->externals->targets = {{kStubIndex, kTargetIndex}};
        return master;
    }

    std::string yamlText(Master& master)
    {
        std::string text;
        {
            llvm::raw_string_ostream stream(text);
            llvm::yaml::Output       writer(stream);
            writer << master;
        }
        return text;
    }

    /// A problem inside the table's one Range row.
    Gemm inRangeProblem()
    {
        const size_t M = 128, N = 1024, B = 1, K = 49024;
        auto         problem = Gemm::GEMM_Strides(true,
                                          false,
                                          rocisa::DataType::BFloat16,
                                          rocisa::DataType::BFloat16,
                                          rocisa::DataType::BFloat16,
                                          rocisa::DataType::BFloat16,
                                          M,
                                          N,
                                          K,
                                          B,
                                          K,
                                          M * K,
                                          K,
                                          K * N,
                                          M,
                                          M * N,
                                          M,
                                          M * N,
                                          2.0);
        problem.setComputeInputTypeA(rocisa::DataType::BFloat16);
        problem.setComputeInputTypeB(rocisa::DataType::BFloat16);
        problem.setHighPrecisionAccumulate(true);
        problem.setWorkspaceSize(120324096);
        return problem;
    }
} // namespace

TEST(ExternalSolutionYamlTest, MatchingRowNamingAStubSelectsItsTarget)
{
    auto       written   = stubAndTarget();
    const auto text      = yamlText(*written);
    const auto solutions = flowValue(text, "solutions");
    const auto externals = flowValue(text, "externals");
    ASSERT_FALSE(solutions.empty()) << text;
    ASSERT_FALSE(externals.empty()) << text;

    const auto dir
        = fs::temp_directory_path()
          / ("hipblaslt-external-yaml-" + std::to_string(static_cast<long long>(getpid())));
    fs::create_directories(dir);
    const auto path = dir / "TensileLibrary_gfx950.yaml";
    std::ofstream(path) << "---\n"
                        << treeNamingTheStub() << "externals: " << externals
                        << "\nsolutions: " << solutions << "\n...\n";

    auto            library = LoadLibraryFile<Gemm, ContractionSolution>(path.string());
    std::error_code ec;
    fs::remove_all(dir, ec);
    auto master = std::dynamic_pointer_cast<Master>(library);
    ASSERT_NE(master, nullptr);
    ASSERT_NE(master->externals, nullptr);
    EXPECT_EQ(master->externals->targets, (std::map<int, int>{{kStubIndex, kTargetIndex}}));
    EXPECT_EQ(master->solutions.count(kStubIndex), 0u) << "a stub is not a solution";

    const AMDGPU hardware(AMDGPU::Processor::gfx950, 256, "gfx950");
    const auto   problem = inRangeProblem();
    const auto   target  = master->solutions.at(kTargetIndex);
    EXPECT_EQ(target->solutionUid, kTargetUid);

    EXPECT_EQ(library->findBestSolution(problem, hardware), target);
    auto top = library->findTopSolutions(problem, hardware, 1);
    ASSERT_EQ(top.size(), 1u);
    EXPECT_EQ(top.front(), target);
    EXPECT_TRUE(master->externalTargetReached(kTargetIndex, hardware));
}

// The standalone YAML client opens its library through LoadMasterLibraryFile.
// A lazy YAML master has no mapping this build can read, so it loads as
// before, and a stub whose target is in the same file still selects it.
TEST(ExternalSolutionYamlTest, LazyYamlMasterLoadsWithoutAMapping)
{
    auto       written   = stubAndTarget();
    const auto text      = yamlText(*written);
    const auto solutions = flowValue(text, "solutions");
    const auto externals = flowValue(text, "externals");
    ASSERT_FALSE(solutions.empty()) << text;
    ASSERT_FALSE(externals.empty()) << text;

    const auto dir
        = fs::temp_directory_path()
          / ("hipblaslt-external-yaml-lazy-" + std::to_string(static_cast<long long>(getpid())));
    fs::create_directories(dir);
    const auto path = dir / "TensileLibrary_lazy_gfx950.yaml";
    std::ofstream(path) << "---\n"
                        << treeNamingTheStub() << "externals: " << externals
                        << "\nsolutions: " << solutions << "\n...\n";

    std::shared_ptr<Master> master;
    EXPECT_NO_THROW((master = LoadMasterLibraryFile<Gemm, ContractionSolution>(path.string())));
    std::error_code ec;
    fs::remove_all(dir, ec);
    ASSERT_NE(master, nullptr);

    const AMDGPU hardware(AMDGPU::Processor::gfx950, 256, "gfx950");
    EXPECT_EQ(master->findBestSolution(inRangeProblem(), hardware),
              master->solutions.at(kTargetIndex));
}
