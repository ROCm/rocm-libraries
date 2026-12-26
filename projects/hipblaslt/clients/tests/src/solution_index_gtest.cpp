// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// Opt-in GEMM cases for selected solution indices of a built library. Each case
// is built from the solution's own record (solution_index_case.hpp) and runs
// through testing_matmul with that explicit solution index.
//
// Select indices with exactly one of:
//   HIPBLASLT_SOLUTION_INDEX_LIST=FILE  unique nonnegative indices separated by
//                                       whitespace; an index the library lacks fails.
//   HIPBLASLT_SOLUTION_INDEX_RANGE=B:E  every index of the library in [B, E).
// HIPBLASLT_TENSILE_LIBPATH names the directory that holds the device's lazy
// library. Range selection requires every mapped metadata shard to load.
// An invalid selection or setup error fails the single test
// Library/SolutionIndexTest.matmul/Setup. A solution the client cannot express,
// or whose hardware predicate rejects the device, is skipped with the reason.
// HIPBLASLT_SOLUTION_INDEX_MAX_MULTIPLY_ADDS=N limits the work of each run,
// summed over batches and grouped members. The reason for skipping a run
// starts with "multiply-add limit".
//
// With rocjitsu's race plugin writing to file sinks under RJ_SINK_DIR, each case
// run also requires exactly one dispatch of the solution's kernel and no race
// reports. Each case can run the solution with two sets of arguments:
//   aligned  One macro tile of output, whole DepthU blocks of K, beta 0 and, for
//            grouped GEMM, hipBLASLt's internal argument layout.
//   general  One whole and three partial tiles of output and a K tail where
//            size predicates permit, beta 2 when the solution has beta, and
//            device UserArguments via GroupedGemm::run with a device pointer
//            when the grouped solution supports them. These take the
//            edge-store, K-tail, C-read and external argument-loading paths the
//            aligned run skips, and store both whole and partial tiles with
//            beta. Solutions whose kernel expects a wider record (such as MX
//            grouped kernels) keep the internal layout, because
//            hipblaslt_ext::UserArguments has only the non-MX layout.
// The general run is skipped, with its reason in the log, when the client
// cannot express it or it exceeds the multiply-add limit. In that case a
// compatible grouped solution still exercises device UserArguments with the
// aligned dimensions.

#include "solution_index_case.hpp"

#include <gtest/gtest.h>
#include <hipblaslt/hipblaslt.h>

#include <Tensile/LongPath.hpp>
#include <Tensile/MasterSolutionLibrary.hpp>
#include <Tensile/Tensile.hpp>
#include <Tensile/hip/HipHardware.hpp>

#include <algorithm>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <optional>
#include <ostream>
#include <set>
#include <sstream>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <variant>
#include <vector>

// Use the same numerical validation and explicit-index path as the other matmul tests.
void testing_matmul(Arguments const& arg);

namespace
{
    using ContractionLibrary
        = TensileLite::MasterSolutionLibrary<TensileLite::ContractionProblemGemm>;
    using hipblaslt_client::ReductionTail;
    using hipblaslt_client::SolutionCaseOptions;
    using hipblaslt_client::TileCoverage;
    using hipblaslt_client::UnsupportedSolution;

    struct CaseFailure
    {
        std::string reason;
    };

    // One GEMM of a case, named in its failure trace.
    struct CaseRun
    {
        std::string                                  name;
        std::variant<Arguments, UnsupportedSolution> plan;
    };

    struct SolutionCase
    {
        int         index;
        std::string kernel;
        // GoogleTest copies parameters when registering the cases.
        std::variant<std::monostate,
                     std::shared_ptr<std::vector<CaseRun> const>,
                     UnsupportedSolution,
                     CaseFailure>
            plan;
    };

    // run_solution_indices.py reads the kernel name and skip reason from the
    // printed parameter.
    void PrintTo(SolutionCase const& c, std::ostream* out)
    {
        *out << "solution index " << c.index;
        if(!c.kernel.empty())
            *out << ", kernel " << c.kernel;
        if(auto const* unsupported = std::get_if<UnsupportedSolution>(&c.plan))
            *out << " (" << unsupported->reason << ")";
        else if(auto const* failure = std::get_if<CaseFailure>(&c.plan))
            *out << " (" << failure->reason << ")";
    }

    std::vector<SolutionCase> setupFailure(std::string reason)
    {
        return {{-1, {}, CaseFailure{std::move(reason)}}};
    }

    template <typename Integer = int>
    std::optional<Integer> parseIndex(std::string_view text)
    {
        Integer     index = 0;
        auto const* end   = text.data() + text.size();
        auto        value = std::from_chars(text.data(), end, index);
        if(value.ec != std::errc{} || value.ptr != end || index < 0)
            return std::nullopt;
        return index;
    }

    // The indices of the list file, or why it is invalid.
    std::variant<std::vector<int>, std::string> listedIndices(char const* list)
    {
        std::ifstream input(TensileLite::longPathSafe(list));
        if(!input)
            return "cannot read index file: " + std::string(list);

        std::set<int> indices;
        for(std::string token; input >> token;)
        {
            auto index = parseIndex(token);
            if(!index)
                return "invalid solution index: " + token;
            if(!indices.insert(*index).second)
                return "duplicate solution index: " + token;
        }
        if(!input.eof() || input.bad() || indices.empty())
            return "index file is empty or unreadable";
        return std::vector<int>(indices.begin(), indices.end());
    }

    // The library's indices within the half-open range, or why there are none.
    std::variant<std::vector<int>, std::string> rangeIndices(std::string_view          range,
                                                             ContractionLibrary const& library)
    {
        auto const colon = range.find(':');
        auto const begin = parseIndex(range.substr(0, colon));
        auto const end   = colon == std::string_view::npos
                               ? std::nullopt
                               : parseIndex<int64_t>(range.substr(colon + 1));
        if(!begin || !end || *end < *begin)
            return "invalid range " + std::string(range) + "; expected BEGIN:END";

        for(auto const& [index, prefix] : library.libraryMapping)
        {
            library.loadLibrary(index);
            if(library.loadedFiles.find(prefix) == library.loadedFiles.end())
            {
                auto const shard
                    = std::filesystem::path(library.libraryDirectory) / (prefix + library.suffix);
                return "cannot load mapped metadata shard: " + shard.string();
            }
        }

        // An indexed table still lists records that cannot be decoded.
        // Include those indices so their cases fail when resolving the record.
        std::vector<int> indices;
        auto const       add = [&](int index) {
            if(index >= *begin && index < *end)
                indices.push_back(index);
        };
        auto const addIndexed = [&](auto const& cache) {
            for(int index : cache->indices())
                add(index);
        };
        for(auto const& entry : library.solutions)
            add(entry.first);
        if(library.blobCache)
            addIndexed(library.blobCache);
        for(auto const& entry : library.solutionSources)
            addIndexed(entry.second);
        if(indices.empty())
            return "the library has no index in " + std::string(range);
        std::sort(indices.begin(), indices.end());
        indices.erase(std::unique(indices.begin(), indices.end()), indices.end());
        return indices;
    }

    // M * N * K summed over every batch and grouped member.
    bool exceedsMultiplyAdds(Arguments const& arg, std::uint64_t limit)
    {
        for(int member = 0; member < std::max(arg.grouped_gemm, 1); ++member)
        {
            std::uint64_t work = 1;
            // The case builder supplies positive dimensions and batch counts.
            for(auto const dimension : {arg.M[member],
                                        arg.N[member],
                                        arg.K[member],
                                        static_cast<int64_t>(arg.batch_count)})
            {
                if(work > limit / dimension)
                    return true;
                work *= dimension;
            }
            limit -= work;
        }
        return false;
    }

    SolutionCase buildCase(int                                index,
                           ContractionLibrary const&          library,
                           TensileLite::Hardware const&       hardware,
                           std::optional<std::uint64_t> const maxMultiplyAdds)
    try
    {
        auto solution = library.resolveSolutionByIndex(index);
        if(!solution)
            return {index, {}, CaseFailure{"solution index is absent from the library"}};

        auto const& kernel = solution->kernelName;
        if(solution->hardwarePredicate && !(*solution->hardwarePredicate)(hardware))
        {
            std::ostringstream reason;
            solution->hardwarePredicate->debugEval(hardware, reason);
            return {index, kernel, UnsupportedSolution{"hardware predicate: " + reason.str()}};
        }

        auto build = [&](SolutionCaseOptions const& options) {
            auto  result = hipblaslt_client::solutionIndexCase(*solution, options);
            auto* arg    = std::get_if<Arguments>(&result);
            if(arg && maxMultiplyAdds && exceedsMultiplyAdds(*arg, *maxMultiplyAdds))
                result = UnsupportedSolution{"multiply-add limit: case exceeds "
                                             + std::to_string(*maxMultiplyAdds)};
            return result;
        };

        auto aligned = build({});
        if(auto* unsupported = std::get_if<UnsupportedSolution>(&aligned))
            return {index, kernel, std::move(*unsupported)};

        SolutionCaseOptions options;
        options.tiles         = TileCoverage::PartialTiles;
        options.reductionTail = ReductionTail::Partial;
        options.beta          = solution->problemType.useBeta ? 2 : 0;

        auto       general           = build(options);
        auto*      generalArgs       = std::get_if<Arguments>(&general);
        bool const useDeviceUserArgs = hipblaslt_client::supportsGroupedDeviceUserArgs(*solution);
        bool const needsFallback     = useDeviceUserArgs && !generalArgs;
        if(generalArgs)
            generalArgs->use_user_args = useDeviceUserArgs;

        std::vector<CaseRun> runs;
        runs.reserve(needsFallback ? 3 : 2);
        runs.push_back({"aligned", std::move(aligned)});
        runs.push_back({"general", std::move(general)});
        if(needsFallback)
        {
            Arguments fallback     = std::get<Arguments>(runs.front().plan);
            fallback.use_user_args = true;
            runs.push_back({"aligned device UserArguments", std::move(fallback)});
        }
        return {index, kernel, std::make_shared<std::vector<CaseRun> const>(std::move(runs))};
    }
    catch(std::exception const& e)
    {
        return {index, {}, CaseFailure{e.what()}};
    }

    std::vector<SolutionCase> buildCases()
    try
    {
        auto const* list  = std::getenv("HIPBLASLT_SOLUTION_INDEX_LIST");
        auto const* range = std::getenv("HIPBLASLT_SOLUTION_INDEX_RANGE");
        if(!list && !range)
            return {};
        if(list && range)
            return setupFailure(
                "set only one of HIPBLASLT_SOLUTION_INDEX_LIST and HIPBLASLT_SOLUTION_INDEX_RANGE");

        auto const* directory = std::getenv("HIPBLASLT_TENSILE_LIBPATH");
        if(!directory || !*directory)
            return setupFailure("set HIPBLASLT_TENSILE_LIBPATH to the device library directory");

        char*                                       archName = nullptr;
        auto const                                  status   = hipblasLtGetArchName(&archName);
        std::unique_ptr<char, decltype(&std::free)> arch(archName, &std::free);
        if(status != HIPBLAS_STATUS_SUCCESS || !arch || !*arch)
            return setupFailure("cannot determine the device architecture");

        auto const path = TensileLite::longPathSafe(directory)
                          / ("TensileLibrary_lazy_" + std::string(arch.get()) + ".dat");
        auto library = std::dynamic_pointer_cast<ContractionLibrary>(
            TensileLite::LoadLibraryFile<TensileLite::ContractionProblemGemm>(path.string()));
        if(!library || !library->initLibraryMapping(path.string()))
            return setupFailure("cannot load device library: " + path.string());

        auto selected = list ? listedIndices(list) : rangeIndices(range, *library);
        if(auto const* error = std::get_if<std::string>(&selected))
            return setupFailure(*error);

        std::optional<std::uint64_t> maxMultiplyAdds;
        if(auto const* limit = std::getenv("HIPBLASLT_SOLUTION_INDEX_MAX_MULTIPLY_ADDS"))
        {
            std::string_view text(limit);
            std::uint64_t    value = 0;
            auto parsed            = std::from_chars(text.data(), text.data() + text.size(), value);
            if(parsed.ec != std::errc{} || parsed.ptr != text.data() + text.size())
                return setupFailure("invalid HIPBLASLT_SOLUTION_INDEX_MAX_MULTIPLY_ADDS: "
                                    + std::string(text));
            maxMultiplyAdds = value;
        }

        auto const&               indices = std::get<std::vector<int>>(selected);
        std::vector<SolutionCase> cases;
        cases.reserve(indices.size());
        if(GTEST_FLAG_GET(list_tests))
        {
            for(int index : indices)
                cases.push_back({index, {}, std::monostate{}});
        }
        else
        {
            auto hardware = TensileLite::hip::GetCurrentDevice();
            if(!hardware)
                return setupFailure("cannot determine the TensileLite hardware");
            for(int index : indices)
                cases.push_back(buildCase(index, *library, *hardware, maxMultiplyAdds));
        }
        return cases;
    }
    catch(std::exception const& e)
    {
        return setupFailure(e.what());
    }

    // Checks the race plugin's output appended to its file sink during one test.
    class RaceLog
    {
    public:
        RaceLog()
        {
            if(auto const* dir = std::getenv("RJ_SINK_DIR"); dir && *dir)
            {
                path = TensileLite::longPathSafe(dir) / "race.log";
                std::error_code error;
                auto const      bytes = std::filesystem::file_size(path, error);
                if(!error)
                    start = bytes;
            }
        }

        void check(std::string const& kernel) const
        {
            if(path.empty())
                return;

            std::ifstream file(path, std::ios::binary);
            ASSERT_TRUE(file) << "could not open " << path;
            ASSERT_TRUE(file.seekg(static_cast<std::streamoff>(start)))
                << "could not seek " << path;

            std::string const dispatch = "Kernel dispatch: \"" + kernel + "\"";
            std::size_t       count    = 0;
            std::string       races;
            for(std::string line; std::getline(file, line);)
            {
                if(line.find(dispatch) != std::string::npos)
                    ++count;
                if(line.rfind("RACE ", 0) == 0)
                    races += line + '\n';
            }
            EXPECT_EQ(count, 1u) << "expected one dispatch of " << kernel;
            EXPECT_TRUE(races.empty()) << "rocjitsu reported races:\n" << races;
        }

    private:
        std::filesystem::path path;
        std::uintmax_t        start = 0;
    };

    class SolutionIndexTest : public ::testing::TestWithParam<SolutionCase>
    {
    };

    TEST_P(SolutionIndexTest, matmul)
    {
        auto const& c = GetParam();
        // Names the kernel in the log, which is all that remains when a crash
        // prevents gtest from writing its report.
        std::cout << ::testing::PrintToString(c) << std::endl;
        if(auto const* failure = std::get_if<CaseFailure>(&c.plan))
            FAIL() << failure->reason;
        if(auto const* unsupported = std::get_if<UnsupportedSolution>(&c.plan))
            GTEST_SKIP() << unsupported->reason;

        // A failed run can leave the device unusable, so later runs stop.
        for(auto const& run : *std::get<std::shared_ptr<std::vector<CaseRun> const>>(c.plan))
        {
            if(HasFailure() || IsSkipped())
                break;
            if(auto const* unsupported = std::get_if<UnsupportedSolution>(&run.plan))
            {
                std::cout << run.name << " run not built: " << unsupported->reason << std::endl;
                continue;
            }
            SCOPED_TRACE(run.name + " run");
            RaceLog log;
            testing_matmul(std::get<Arguments>(run.plan));
            if(!IsSkipped())
                log.check(c.kernel);
        }
    }

    INSTANTIATE_TEST_SUITE_P(Library,
                             SolutionIndexTest,
                             ::testing::ValuesIn(buildCases()),
                             [](auto const& info) {
                                 auto const index = info.param.index;
                                 return index < 0 ? "Setup" : "idx" + std::to_string(index);
                             });
    GTEST_ALLOW_UNINSTANTIATED_PARAMETERIZED_TEST(SolutionIndexTest);
}
