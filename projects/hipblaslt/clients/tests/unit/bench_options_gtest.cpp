// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "argument_model.hpp"
#include "hipblaslt_arguments.hpp"
#include "hipblaslt_bench_options.hpp"
#include <cstdint>
#include <cstdlib>
#include <gtest/gtest.h>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>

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

    constexpr const char* kPrefetchEnv = "HIPBLASLT_LAUNCH_PREFETCH_AB";

    // --launch_prefetch_AB sets the library's HIPBLASLT_LAUNCH_PREFETCH_AB. Each test
    // restores the option and the variable.
    class HostUnitBenchLaunchPrefetchAB : public ::testing::Test
    {
        std::string                saved_option = hipblaslt_bench_options::launch_prefetch_AB();
        std::optional<std::string> saved_env    = getEnv(kPrefetchEnv);

        void TearDown() override
        {
            hipblaslt_bench_options::launch_prefetch_AB() = saved_option;
            setEnv(kPrefetchEnv, saved_env);
        }

    protected:
        // The option as given on the command line, "" for a command line without it.
        static void apply(std::string const& option)
        {
            hipblaslt_bench_options::launch_prefetch_AB() = option;
            hipblaslt_bench_options::apply_launch_prefetch_AB();
        }
    };

    TEST_F(HostUnitBenchLaunchPrefetchAB, smoke_ValueSetsTheLibraryVariable)
    {
        setEnv(kPrefetchEnv, std::nullopt);
        // Each value replaces the one before it, and "0" turns off what the environment turns on.
        for(const char* value : {"1", "2", "0"})
        {
            apply(value);
            EXPECT_EQ(getEnv(kPrefetchEnv), std::optional<std::string>(value));
            EXPECT_EQ(hipblaslt_bench_options::launch_prefetch_AB(), value);
        }
    }

    // Without the option the variable stays as it is, and the results carry its value if the
    // library takes it.
    TEST_F(HostUnitBenchLaunchPrefetchAB, smoke_NoOptionLeavesTheEnvironmentAlone)
    {
        setEnv(kPrefetchEnv, std::nullopt);
        apply("");
        EXPECT_EQ(getEnv(kPrefetchEnv), std::nullopt);
        EXPECT_EQ(hipblaslt_bench_options::launch_prefetch_AB(), "");

        for(const char* value : {"0", "1", "2"})
        {
            setEnv(kPrefetchEnv, std::string(value));
            apply("");
            EXPECT_EQ(getEnv(kPrefetchEnv), std::optional<std::string>(value));
            EXPECT_EQ(hipblaslt_bench_options::launch_prefetch_AB(), value);
        }
        for(const char* ignored : {"3", "2d", "on"})
        {
            setEnv(kPrefetchEnv, std::string(ignored));
            apply("");
            EXPECT_EQ(getEnv(kPrefetchEnv), std::optional<std::string>(ignored));
            EXPECT_EQ(hipblaslt_bench_options::launch_prefetch_AB(), "") << ignored;
        }
    }

    // The results have a column for the value once there is one, 0 included.
    TEST_F(HostUnitBenchLaunchPrefetchAB, smoke_ResultsCarryTheValue)
    {
        // What the results of one GEMM have in that column.
        auto const column = []() -> std::optional<std::string> {
            Arguments arg;
            arg.init();
            hipblaslt_internal_ostream out;
            std::string                none;
            ArgumentModel<e_transA>{}.log_args(
                HIP_R_32F, out, 0, 0, 0, none, none, none, none, arg, 0, 0, 1.0, 1.0);
            std::istringstream lines(out.str());
            std::string        names, values, name, value;
            std::getline(lines, names);
            std::getline(lines, values);
            std::istringstream nameList(names), valueList(values);
            while(std::getline(nameList, name, ',') && std::getline(valueList, value, ','))
                if(name == "launch_prefetch_AB")
                    return value;
            return std::nullopt;
        };

        setEnv(kPrefetchEnv, std::nullopt);
        apply("");
        EXPECT_EQ(column(), std::nullopt);
        for(const char* value : {"0", "1", "2"})
        {
            apply(value);
            EXPECT_EQ(column(), std::optional<std::string>(value));
        }
    }

    TEST_F(HostUnitBenchLaunchPrefetchAB, smoke_UnknownValueIsRejectedWithoutSettingTheVariable)
    {
        setEnv(kPrefetchEnv, std::nullopt);
        for(const char* value : {"3", "-1", "1d", "2d", "01", "on", " 1"})
        {
            EXPECT_THROW(apply(value), std::invalid_argument) << value;
            EXPECT_EQ(getEnv(kPrefetchEnv), std::nullopt) << value;
        }
    }
}
