// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "hipblaslt_arguments.hpp"
#include "hipblaslt_bench_options.hpp"
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <gtest/gtest.h>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace
{
    class HostUnitBenchUniformSummationOrder
        : public ::testing::TestWithParam<std::tuple<int32_t, int32_t, int32_t>>
    {
        int32_t saved_cli = hipblaslt_bench_options::uniform_summation_order();

        void TearDown() override
        {
            hipblaslt_bench_options::uniform_summation_order() = saved_cli;
        }
    };

    TEST_P(HostUnitBenchUniformSummationOrder, smoke_CaseOverridesCliAndUnsetStaysUnspecified)
    {
        const auto [argument, cli, expected] = GetParam();
        Arguments arg;
        arg.init();
        arg.uniform_summation_order                        = argument;
        hipblaslt_bench_options::uniform_summation_order() = cli;

        hipblaslt_bench_options::apply_to(arg);
        EXPECT_EQ(arg.uniform_summation_order, expected);
        EXPECT_EQ(hipblaslt_bench_options::uniform_summation_order(), cli);
    }

    INSTANTIATE_TEST_SUITE_P(
        ClientOptions,
        HostUnitBenchUniformSummationOrder,
        ::testing::Values(std::make_tuple(-1, -1, -1),
                          std::make_tuple(-1, 0, 0),
                          std::make_tuple(-1, 1, 1),
                          std::make_tuple(0, -1, 0),
                          std::make_tuple(0, 0, 0),
                          std::make_tuple(0, 1, 0),
                          std::make_tuple(1, -1, 1),
                          std::make_tuple(1, 0, 1),
                          std::make_tuple(1, 1, 1)),
        ([](const ::testing::TestParamInfo<HostUnitBenchUniformSummationOrder::ParamType>& info) {
            const auto [argument, cli, expected] = info.param;
            auto name                            = [](int32_t value) {
                return value < 0 ? std::string("Unset") : std::to_string(value);
            };
            return "Arg" + name(argument) + "Cli" + name(cli) + "Expected" + name(expected);
        }));

    constexpr const char* kRotateEnv = "HIPBLASLT_ICACHE_ROTATE_COPIES";

    std::optional<std::string> getEnv(const char* name)
    {
        const char* value = std::getenv(name);
        return value ? std::optional<std::string>(value) : std::nullopt;
    }

    void setEnv(const char* name, std::optional<std::string> const& value)
    {
#ifdef _WIN32
        _putenv_s(name, value ? value->c_str() : "");
#else
        if(value)
            setenv(name, value->c_str(), 1);
        else
            unsetenv(name);
#endif
    }

    // --icache_rotate sets the library's HIPBLASLT_ICACHE_ROTATE_COPIES. Each test
    // restores the option and the variable.
    class HostUnitBenchIcacheRotate : public ::testing::Test
    {
        int32_t                    saved_option = hipblaslt_bench_options::icache_rotate();
        std::optional<std::string> saved_env    = getEnv(kRotateEnv);

        void TearDown() override
        {
            hipblaslt_bench_options::icache_rotate() = saved_option;
            setEnv(kRotateEnv, saved_env);
        }
    };

    TEST_F(HostUnitBenchIcacheRotate, smoke_PositiveCountSetsTheLibraryVariable)
    {
        setEnv(kRotateEnv, std::nullopt);
        hipblaslt_bench_options::icache_rotate() = 16;
        hipblaslt_bench_options::apply_icache_rotate();
        EXPECT_EQ(getEnv(kRotateEnv), std::optional<std::string>("16"));

        // The option overrides a value already in the environment.
        hipblaslt_bench_options::icache_rotate() = hipblaslt_bench_options::icache_rotate_max;
        hipblaslt_bench_options::apply_icache_rotate();
        EXPECT_EQ(getEnv(kRotateEnv),
                  std::to_string(hipblaslt_bench_options::icache_rotate_max));
    }

    TEST_F(HostUnitBenchIcacheRotate, smoke_ZeroLeavesTheEnvironmentAlone)
    {
        setEnv(kRotateEnv, std::string("7"));
        hipblaslt_bench_options::icache_rotate() = 0;
        hipblaslt_bench_options::apply_icache_rotate();
        EXPECT_EQ(getEnv(kRotateEnv), std::optional<std::string>("7"));

        setEnv(kRotateEnv, std::nullopt);
        hipblaslt_bench_options::icache_rotate() = 0;
        hipblaslt_bench_options::apply_icache_rotate();
        EXPECT_EQ(getEnv(kRotateEnv), std::nullopt);
        EXPECT_EQ(hipblaslt_bench_options::icache_rotate(), 0);
    }

    // The library rotates with the variable set and the option not given, so the
    // run reports the variable's value, which the results then carry.
    TEST_F(HostUnitBenchIcacheRotate, smoke_ZeroTakesTheCountTheLibraryWillUse)
    {
        setEnv(kRotateEnv, std::string("7"));
        hipblaslt_bench_options::icache_rotate() = 0;
        hipblaslt_bench_options::apply_icache_rotate();
        EXPECT_EQ(hipblaslt_bench_options::icache_rotate(), 7);

        // Values the library ignores leave rotation reported as off.
        for(const char* ignored : {"0", "-3", "abc", "12x", "1025"})
        {
            setEnv(kRotateEnv, std::string(ignored));
            hipblaslt_bench_options::icache_rotate() = 0;
            hipblaslt_bench_options::apply_icache_rotate();
            EXPECT_EQ(hipblaslt_bench_options::icache_rotate(), 0)
                << "HIPBLASLT_ICACHE_ROTATE_COPIES=" << ignored;
            EXPECT_EQ(getEnv(kRotateEnv), std::optional<std::string>(ignored));
        }
    }

    TEST_F(HostUnitBenchIcacheRotate, smoke_OutOfRangeCountIsRejectedWithoutSettingTheVariable)
    {
        setEnv(kRotateEnv, std::nullopt);
        for(int32_t copies : {-1, hipblaslt_bench_options::icache_rotate_max + 1})
        {
            hipblaslt_bench_options::icache_rotate() = copies;
            EXPECT_THROW(hipblaslt_bench_options::apply_icache_rotate(), std::invalid_argument)
                << "--icache_rotate " << copies;
            EXPECT_EQ(getEnv(kRotateEnv), std::nullopt) << "--icache_rotate " << copies;
        }
    }

    using Indices = std::vector<int32_t>;

    // The list a --skip_faulting_solutions parent passes a child: solution indices only.
    TEST(HostUnitBenchSearchSkip, smoke_ParsesIndices)
    {
        EXPECT_EQ(hipblaslt_bench_options::parse_solution_indices(""), Indices{});
        EXPECT_EQ(hipblaslt_bench_options::parse_solution_indices("7"), (Indices{7}));
        EXPECT_EQ(hipblaslt_bench_options::parse_solution_indices("56046,55825"),
                  (Indices{56046, 55825}));
        EXPECT_EQ(hipblaslt_bench_options::parse_solution_indices("0,2147483647"),
                  (Indices{0, 2147483647}));
    }

    TEST(HostUnitBenchSearchSkip, smoke_RejectsMalformedLists)
    {
        for(const char* list : {",", "1,", ",1", "1,,2", "-1", "1-2", "a", "1 ,2", "2147483648"})
            EXPECT_THROW(hipblaslt_bench_options::parse_solution_indices(list),
                         std::invalid_argument)
                << list;
    }

    TEST(HostUnitBenchSearchSkip, smoke_IsSkippedSolutionMatchesTheList)
    {
        const Indices saved                    = hipblaslt_bench_options::search_skip();
        hipblaslt_bench_options::search_skip() = {10, 20};
        EXPECT_FALSE(hipblaslt_bench_options::is_skipped_solution(9));
        EXPECT_TRUE(hipblaslt_bench_options::is_skipped_solution(10));
        EXPECT_FALSE(hipblaslt_bench_options::is_skipped_solution(11));
        EXPECT_TRUE(hipblaslt_bench_options::is_skipped_solution(20));
        hipblaslt_bench_options::search_skip() = saved;
    }

    using IndexResults = std::vector<std::pair<int32_t, double>>;

    TEST(HostUnitBenchSearchProgress, smoke_ParsesRecordsAndIgnoresCutLine)
    {
        const auto ran = hipblaslt_bench_options::parse_search_progress(
            "list 5 9 3 7\nstart 5 Cijk_A\nresult 5 12.500000\nstart 9 Cijk_B\nstart 3 Cijk_C\n"
            "result 3 10.250000\nstart 7 Cijk_D\nresult 7 11.000000\nend\n");
        EXPECT_EQ(ran.list, (std::vector<int32_t>{5, 9, 3, 7}));
        EXPECT_EQ(ran.started, 7);
        EXPECT_EQ(ran.started_kernel, "Cijk_D");
        EXPECT_TRUE(ran.finished);
        EXPECT_EQ(ran.results, (IndexResults{{5, 12.5}, {3, 10.25}, {7, 11.0}}));

        // The child ended after starting 9; its last line was cut short.
        const auto ended = hipblaslt_bench_options::parse_search_progress(
            "list 5 9 3\nstart 5 Cijk_A\nresult 5 12.500000\nstart 9 Cijk_B\nresult 9 1");
        EXPECT_EQ(ended.started, 9);
        EXPECT_EQ(ended.started_kernel, "Cijk_B");
        EXPECT_FALSE(ended.finished);
        EXPECT_EQ(ended.results, (IndexResults{{5, 12.5}}));

        const auto none = hipblaslt_bench_options::parse_search_progress("");
        EXPECT_TRUE(none.list.empty());
        EXPECT_EQ(none.started, -1);
        EXPECT_FALSE(none.finished);
    }

    TEST(HostUnitBenchSearchProgress, smoke_NextSolutionStartFollowsTheFaultedSolution)
    {
        const std::vector<int32_t> list{50, 51, 52, 53, 54, 55};
        // A run of the whole list.
        EXPECT_EQ(hipblaslt_bench_options::next_solution_start(list, 0, 53), 3);
        EXPECT_EQ(hipblaslt_bench_options::next_solution_start(list, 1, 51), 1);
        EXPECT_EQ(hipblaslt_bench_options::next_solution_start(list, 0, 50), 0);
        // A run that resumed at position 3, keeping 51 after position 0.
        EXPECT_EQ(hipblaslt_bench_options::next_solution_start(list, 3, 54), 4);
        EXPECT_EQ(hipblaslt_bench_options::next_solution_start(list, 3, 53), 3);
        EXPECT_EQ(hipblaslt_bench_options::next_solution_start(list, 3, 50), 2);
        EXPECT_EQ(hipblaslt_bench_options::next_solution_start(list, 3, 51), 2);
        EXPECT_THROW(hipblaslt_bench_options::next_solution_start(list, 0, 99),
                     std::invalid_argument);
    }

    // Runs the parent's side of --skip_faulting_solutions on children simulated in this process.
    // They read their environment, pick their solutions and write their progress through the
    // functions the bench's children use, and end at the solutions listed in faults.
    class HostUnitBenchSearchChildren : public ::testing::Test
    {
    protected:
        using Exit = hipblaslt_bench_options::SearchChildExit;
        using Runs = std::vector<std::vector<int32_t>>;

        struct Fault
        {
            Exit exit;
            int launch = 1; // The solution ends its child the first time, or a later time, it runs.
        };

        const std::vector<int32_t> solutions{50, 51, 52, 53, 54, 55};
        std::map<int32_t, double>  median_us{
             {50, 13.0}, {51, 10.0}, {52, 12.0}, {53, 11.0}, {54, 9.0}, {55, 14.0}};
        std::map<int32_t, Fault> faults;
        std::optional<Exit>      endsBeforeSearch;

        Runs                     timed; // The solutions each child measured, in order.
        std::vector<std::string> printed;

        int search()
        {
            return hipblaslt_bench_options::search_in_children(
                progress_path,
                [this](std::vector<std::string> const& environment) {
                    return runChild(environment);
                },
                [this](std::string const& line) { printed.push_back(line); });
        }

        static std::string endedRun(int32_t index, int run, std::string const& how)
        {
            return "--skip_faulting_solutions: solution " + std::to_string(index) + " (Cijk_"
                   + std::to_string(index) + ") ended run " + std::to_string(run) + " with " + how
                   + "; skipping it and timing the remaining solutions";
        }

        void SetUp() override
        {
            for(const char* name : variables)
            {
                saved_env[name] = getEnv(name);
                setEnv(name, std::nullopt);
            }
        }

        void TearDown() override
        {
            for(auto const& [name, value] : saved_env)
                setEnv(name.c_str(), value);
            hipblaslt_bench_options::search_skip().clear();
            hipblaslt_bench_options::search_start()      = 0;
            hipblaslt_bench_options::search_keep_index() = -1;
            std::remove(progress_path.c_str());
        }

    private:
        static constexpr const char* variables[] = {hipblaslt_bench_options::search_progress_env,
                                                    hipblaslt_bench_options::search_skip_env,
                                                    hipblaslt_bench_options::search_start_env,
                                                    hipblaslt_bench_options::search_keep_env,
                                                    hipblaslt_bench_options::search_test_fault_env};

        const std::string progress_path
            = ::testing::TempDir() + "hipblaslt_bench_search_"
              + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
        std::map<std::string, std::optional<std::string>> saved_env;
        std::map<int32_t, int>                            launches;

        Exit runChild(std::vector<std::string> const& environment)
        {
            // Each child but the last removes a solution, so more children means an endless search.
            if(timed.size() > solutions.size())
                throw std::runtime_error("the search does not end");
            for(auto const& variable : environment)
            {
                const size_t equals = variable.find('=');
                setEnv(variable.substr(0, equals).c_str(), variable.substr(equals + 1));
            }
            timed.emplace_back();
            if(endsBeforeSearch)
                return *endsBeforeSearch;

            hipblaslt_bench_options::apply_search_child_environment();
            const auto positions = hipblaslt_bench_options::begin_search(solutions);
            // The bench prints "NO solution found!" and exits with 0.
            if(positions.empty())
                return Exit{};
            for(size_t position : positions)
            {
                const int32_t index = solutions[position];
                hipblaslt_bench_options::record_search_start(index,
                                                             "Cijk_" + std::to_string(index));
                const auto fault = faults.find(index);
                if(fault != faults.end() && ++launches[index] == fault->second.launch)
                    return fault->second.exit;
                hipblaslt_bench_options::record_search_result(index, median_us[index]);
                timed.back().push_back(index);
            }
            hipblaslt_bench_options::record_search_end();
            return Exit{};
        }
    };

    TEST_F(HostUnitBenchSearchChildren, smoke_WithoutAFaultOneChildTimesEverySolution)
    {
        EXPECT_EQ(search(), 0);
        EXPECT_EQ(timed, (Runs{{50, 51, 52, 53, 54, 55}}));
        EXPECT_TRUE(printed.empty());
    }

    TEST_F(HostUnitBenchSearchChildren, smoke_FaultIsReportedAndTheRestIsTimed)
    {
        faults[54] = {{true, 11}};
        EXPECT_EQ(search(), 0);
        // The second child times the top solution and the fastest one so far, 51, again.
        EXPECT_EQ(timed, (Runs{{50, 51, 52, 53}, {50, 51, 55}}));
        EXPECT_EQ(printed,
                  (std::vector<std::string>{
                      endedRun(54, 1, "signal 11"),
                      "--skip_faulting_solutions: skipped 1 solution that ended a run (index, "
                      "kernel name):",
                      "    54 Cijk_54"}));
    }

    TEST_F(HostUnitBenchSearchChildren, smoke_SeveralFaultsAreAllSkipped)
    {
        faults[52] = {{true, 11}};
        faults[53] = {{false, 1}};
        EXPECT_EQ(search(), 0);
        EXPECT_EQ(timed, (Runs{{50, 51}, {50, 51}, {50, 51, 54, 55}}));
        EXPECT_EQ(printed,
                  (std::vector<std::string>{
                      endedRun(52, 1, "signal 11"),
                      endedRun(53, 2, "exit code 1"),
                      "--skip_faulting_solutions: skipped 2 solutions that ended a run (index, "
                      "kernel name):",
                      "    52 Cijk_52",
                      "    53 Cijk_53"}));
    }

    TEST_F(HostUnitBenchSearchChildren, smoke_FaultOfTheTopSolutionIsSkipped)
    {
        faults[50] = {{true, 6}};
        EXPECT_EQ(search(), 0);
        EXPECT_EQ(timed, (Runs{{}, {51, 52, 53, 54, 55}}));
        EXPECT_EQ(printed.front(), endedRun(50, 1, "signal 6"));
        EXPECT_EQ(printed.back(), "    50 Cijk_50");
    }

    // 51 is the fastest solution when 54 faults, and faults itself when the second child times it
    // again, so the third child keeps 53, the fastest of the solutions that never faulted.
    TEST_F(HostUnitBenchSearchChildren, smoke_FaultOfTheKeptSolutionKeepsTheNextFastest)
    {
        faults[54] = {{true, 11}};
        faults[51] = {{true, 11}, 2};
        EXPECT_EQ(search(), 0);
        EXPECT_EQ(timed, (Runs{{50, 51, 52, 53}, {50}, {50, 53, 55}}));
        EXPECT_EQ(printed.size(), 5u);
        EXPECT_EQ(printed[1], endedRun(51, 2, "signal 11"));
    }

    TEST_F(HostUnitBenchSearchChildren, smoke_EndsWhenEverySolutionFaults)
    {
        for(int32_t index : solutions)
            faults[index] = {{true, 11}};
        EXPECT_EQ(search(), 0);
        EXPECT_EQ(timed.size(), solutions.size() + 1);
        EXPECT_EQ(printed.size(), 2 * solutions.size() + 1);
    }

    // For example a child that runs out of memory while it sets up the problem.
    TEST_F(HostUnitBenchSearchChildren, smoke_ChildThatStartsNoSolutionEndsTheSearch)
    {
        endsBeforeSearch = Exit{true, 9};
        EXPECT_EQ(search(), 128 + 9);
        EXPECT_EQ(timed.size(), 1u);
        EXPECT_TRUE(printed.empty());
    }
}
