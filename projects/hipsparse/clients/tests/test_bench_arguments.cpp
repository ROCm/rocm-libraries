/* ************************************************************************
* Copyright (C) 2026 Advanced Micro Devices, Inc. All rights Reserved.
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
* OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
* THE SOFTWARE.
*
* ************************************************************************ */

#include "../benchmarks/hipsparse_arguments_config.hpp"
#include "../benchmarks/hipsparse_routine.hpp"
#include "display.hpp"
#include "flops.hpp"
#include "gbyte.hpp"
#include "hipsparse_test_dispatch.hpp"
#include "hipsparse_type_dispatch.hpp"
#include <gtest/gtest.h>
#include <limits>
#include <set>
#include <sstream>
#include <tuple>
#include <type_traits>
#include <utility>

namespace
{
    class bench_arguments : public testing::TestWithParam<int>
    {
    protected:
        hipsparse_arguments_config config;

        void parse(std::vector<std::string> args)
        {
            args.insert(args.begin(), "hipsparse-bench");
            std::vector<char*> tokens;
            for(auto& arg : args)
                tokens.push_back(arg.data());

            int                 argc = static_cast<int>(tokens.size());
            char**              argv = tokens.data();
            options_description desc("bench");
            config.set_description(desc);
            ASSERT_EQ(config.parse(argc, argv, desc), 0);
        }
    };

    TEST_P(bench_arguments, throughput_at_timer_resolution)
    {
        for(double count : {0.0, 1.0})
        {
            EXPECT_DOUBLE_EQ(get_gpu_gflops(0.0, count), 0.0);
            EXPECT_DOUBLE_EQ(get_gpu_gbyte(0.0, count), 0.0);
        }

        // A positive time can still round to 0.00 ms in the benchmark output.
        EXPECT_DOUBLE_EQ(get_gpu_gflops(0.25, 1e-6), 4.0);
        EXPECT_DOUBLE_EQ(get_gpu_gbyte(0.25, 2e-6), 8.0);
    }

    TEST_P(bench_arguments, long_function_names_keep_columns_aligned)
    {
        for(const char* function : {"gtsv_interleaved_batch",
                                    "gpsv_interleaved_batch",
                                    "gtsv2_strided_batch",
                                    "csr2csr_compress"})
        {
            SCOPED_TRACE(function);
            std::ostringstream legend, values;
            display_timing_info_columns(legend,
                                        values,
                                        16,
                                        false,
                                        display_key_t::function,
                                        function,
                                        display_key_t::itype,
                                        "i32");
            EXPECT_EQ(legend.str().find("itype"), values.str().find("i32"));
            std::istringstream row(values.str());
            std::string        name, type;
            ASSERT_TRUE(row >> name >> type);
            EXPECT_EQ(name, function);
            EXPECT_EQ(type, "i32");
        }
    }

    TEST_P(bench_arguments, scalar_precision_in_table_and_sweep)
    {
        for(bool params_only : {false, true})
        {
            std::ostringstream legend, values;
            display_timing_info_columns(legend,
                                        values,
                                        16,
                                        params_only,
                                        display_key_t::alpha,
                                        0.001f,
                                        display_key_t::beta,
                                        make_hipDoubleComplex(0.123456789, -0.00025),
                                        display_key_t::time_ms,
                                        0.001);
            std::istringstream row(values.str());
            std::string        alpha, beta, time;
            ASSERT_TRUE(row >> alpha >> beta);
            EXPECT_EQ(alpha, "0.001");
            EXPECT_EQ(beta, "(0.123456789,-0.00025)");
            if(params_only)
            {
                EXPECT_EQ(legend.str(), " alpha beta");
                EXPECT_FALSE(row >> time);
            }
            else
            {
                EXPECT_EQ(legend.str().find("msec"), values.str().rfind("0.00"));
                ASSERT_TRUE(row >> time);
                EXPECT_EQ(time, "0.00");
            }
        }
    }

    TEST_P(bench_arguments, function_help_lists_all_registered_routines)
    {
        options_description desc("bench");
        config.set_description(desc);
        std::ostringstream out;
        out << desc;
        const auto help  = out.str();
        const auto start = help.find("--function ");
        ASSERT_NE(start, std::string::npos);
        std::istringstream    options(help.substr(start, help.find("\n\n", start) - start));
        std::set<std::string> words;
        for(std::string word; options >> word;)
        {
            if(word.back() == ',')
                word.pop_back();
            words.insert(word);
        }

#define HIPSPARSE_DO_ROUTINE(name) #name,
        const char* routines[] = {HIPSPARSE_FOREACH_ROUTINE};
#undef HIPSPARSE_DO_ROUTINE
        for(const auto* name : routines)
            EXPECT_EQ(words.count(name), 1u) << name;
    }

    TEST_P(bench_arguments, presets_and_defaults)
    {
        parse({"-f", "csrmm", "-r", "h", "--indextype", "m"});
        EXPECT_EQ(config.index_type_I, HIPSPARSE_INDEX_64I);
        EXPECT_EQ(config.index_type_J, HIPSPARSE_INDEX_32I);
        EXPECT_EQ(config.compute_type, HIP_R_16F);
        EXPECT_EQ(config.timing, 1);
        EXPECT_EQ(config.unit_check, 0);
        EXPECT_FALSE(config.graph_test);
        EXPECT_TRUE(config.call_preprocess);

        for(const auto& [code, type] : {std::pair{"s", HIP_R_32F},
                                        std::pair{"d", HIP_R_64F},
                                        std::pair{"c", HIP_C_32F},
                                        std::pair{"z", HIP_C_64F},
                                        std::pair{"h", HIP_R_16F}})
        {
            SCOPED_TRACE(code);
            parse({"--precision", code});
            EXPECT_EQ(config.a_type, type);
            EXPECT_EQ(config.b_type, type);
            EXPECT_EQ(config.c_type, type);
            EXPECT_EQ(config.x_type, type);
            EXPECT_EQ(config.y_type, type);
            EXPECT_EQ(config.compute_type, type);
        }
    }

    template <typename... Ts>
    struct is_half_to_float
    {
        bool operator()(const Arguments&) const
        {
            using expected
                = std::tuple<int64_t, int32_t, hipsparseFloat16, hipsparseFloat16, float, float>;
            return std::is_same_v<std::tuple<Ts...>, expected>;
        }
    };

    TEST_P(bench_arguments, mixed_vector_and_matrix_types_are_independent)
    {
        parse({"-f",
               "csrmv",
               "--index_type_I",
               "i64",
               "--indextype",
               "s",
               "--index_type_J",
               "i32",
               "--a_type",
               "f16_r",
               "--x_type",
               "f16_r",
               "--y_type",
               "f32_r",
               "--compute_type",
               "f32_r"});
        EXPECT_EQ(config.index_type_I, HIPSPARSE_INDEX_64I);
        EXPECT_EQ(config.index_type_J, HIPSPARSE_INDEX_32I);
        EXPECT_EQ(config.a_type, HIP_R_16F);
        EXPECT_EQ(config.b_type, HIP_R_32F);
        EXPECT_EQ(config.c_type, HIP_R_32F);
        EXPECT_EQ(config.x_type, HIP_R_16F);
        EXPECT_EQ(config.y_type, HIP_R_32F);
        EXPECT_EQ(config.compute_type, HIP_R_32F);
        EXPECT_TRUE(hipsparse_ijaxyt_spmv_dispatch<is_half_to_float>(config));
        EXPECT_FALSE(hipsparse_ijabct_spmm_dispatch<is_half_to_float>(config));
        EXPECT_FALSE(hipsparse_ijabct_sddmm_dispatch<is_half_to_float>(config));

        parse({"-f",
               "csrmm",
               "--c_type",
               "f32_r",
               "--b_type",
               "f16_r",
               "--a_type",
               "f16_r",
               "--compute_type",
               "f32_r",
               "--indextype",
               "d",
               "--index_type_J",
               "i32"});
        EXPECT_EQ(config.index_type_I, HIPSPARSE_INDEX_64I);
        EXPECT_EQ(config.index_type_J, HIPSPARSE_INDEX_32I);
        EXPECT_EQ(config.a_type, HIP_R_16F);
        EXPECT_EQ(config.b_type, HIP_R_16F);
        EXPECT_EQ(config.c_type, HIP_R_32F);
        EXPECT_EQ(config.x_type, HIP_R_32F);
        EXPECT_EQ(config.y_type, HIP_R_32F);
        EXPECT_EQ(config.compute_type, HIP_R_32F);
        EXPECT_TRUE(hipsparse_ijabct_spmm_dispatch<is_half_to_float>(config));
        EXPECT_TRUE(hipsparse_ijabct_sddmm_dispatch<is_half_to_float>(config));
        EXPECT_FALSE(hipsparse_ijaxyt_spmv_dispatch<is_half_to_float>(config));

        parse({"-f",
               "csrmm",
               "--indextype",
               "m",
               "--a_type",
               "f16_r",
               "--b_type",
               "f16_r",
               "--c_type",
               "f16_r"});
        EXPECT_EQ(config.c_type, HIP_R_16F);
        EXPECT_EQ(config.y_type, HIP_R_32F);
        EXPECT_EQ(config.compute_type, HIP_R_32F);
        EXPECT_FALSE(hipsparse_ijabct_spmm_dispatch<is_half_to_float>(config));
        EXPECT_FALSE(hipsparse_ijabct_sddmm_dispatch<is_half_to_float>(config));
    }

    template <typename... Ts>
    struct is_supported
    {
        bool operator()(const Arguments&) const
        {
            return !std::is_same_v<std::tuple<Ts...>, std::tuple<void>>;
        }
    };

    TEST_P(bench_arguments, product_dispatch_uses_routine_specific_precisions)
    {
        using kind = hipsparse_test_dispatch_enum;
        parse({"--a_type", "i8_r", "--b_type", "i8_r", "--x_type", "i8_r"});
        EXPECT_TRUE(hipsparse_test_dispatch<kind::ijaxyt_spmv>::dispatch<is_supported>(config));
        EXPECT_TRUE(hipsparse_test_dispatch<kind::iaxyt_spmv>::dispatch<is_supported>(config));
        EXPECT_TRUE(hipsparse_test_dispatch<kind::ijabct_spmm>::dispatch<is_supported>(config));
        EXPECT_TRUE(hipsparse_test_dispatch<kind::iabct_spmm>::dispatch<is_supported>(config));
        EXPECT_FALSE(hipsparse_test_dispatch<kind::ijabct_sddmm>::dispatch<is_supported>(config));
        EXPECT_FALSE(hipsparse_test_dispatch<kind::iabct_sddmm>::dispatch<is_supported>(config));
    }

    TEST_P(bench_arguments, precision_rejects_conflicting_types_in_either_order)
    {
        for(const char* option :
            {"--a_type", "--b_type", "--c_type", "--x_type", "--y_type", "--compute_type"})
        {
            SCOPED_TRACE(option);
            EXPECT_THROW(parse({"--precision", "s", option, "f16_r"}), std::invalid_argument);
            EXPECT_THROW(parse({option, "f32_r", "-r", "h"}), std::invalid_argument);
        }
    }

    TEST_P(bench_arguments, scalars_and_execution)
    {
        parse({"--alphai",
               "-0.5",
               "--betai",
               "2",
               "--c",
               "0.6",
               "--s",
               "-0.8",
               "--numericboost",
               "1",
               "--boosttol",
               "0.25",
               "--boostval",
               "5",
               "--boostvali",
               "-3",
               "--slice_size",
               "8",
               "-v",
               "1",
               "--graph_test",
               "1",
               "--call_preprocess",
               "0"});
        EXPECT_EQ(config.alphai, -0.5);
        EXPECT_EQ(config.betai, 2);
        EXPECT_EQ(config.c, 0.6);
        EXPECT_EQ(config.s, -0.8);
        EXPECT_EQ(config.numericboost, 1);
        EXPECT_EQ(config.boosttol, 0.25);
        EXPECT_EQ(config.boostval, 5);
        EXPECT_EQ(config.boostvali, -3);
        EXPECT_EQ(config.slice_size, 8);
        EXPECT_EQ(config.timing, 1);
        EXPECT_EQ(config.unit_check, 1);
        EXPECT_TRUE(config.graph_test);
        EXPECT_FALSE(config.call_preprocess);
    }

    TEST_P(bench_arguments, spmv_rejects_unsupported_graph_capture)
    {
        for(const char* function : {"csrmv", "coomv", "sellmv"})
        {
            SCOPED_TRACE(function);
            parse({"-f", function, "--graph_test", "0"});
            EXPECT_FALSE(config.graph_test);
            try
            {
                parse({"--graph_test=1", "-f", function});
                FAIL() << "SpMV must not silently ignore graph capture";
            }
            catch(const std::invalid_argument& error)
            {
                const std::string message = error.what();
                EXPECT_NE(message.find("--graph_test"), std::string::npos);
                EXPECT_NE(message.find(function), std::string::npos);
            }
        }
    }

    TEST_P(bench_arguments, floating_point_scalar_range)
    {
        for(const char* option :
            {"--alpha", "--beta", "--alphai", "--betai", "--boostval", "--boostvali"})
        {
            SCOPED_TRACE(option);
            EXPECT_THROW(parse({option, "1e99", "-r", "c"}), std::invalid_argument);
            EXPECT_THROW(parse({"-r", "c", option, "-1e-60"}), std::invalid_argument);
            parse({option, "1e99", "-r", "z"});
        }
        try
        {
            parse({"-f", "csrmv", "--alpha", "1e99"});
            FAIL() << "FP32 overflow must stop the benchmark";
        }
        catch(const std::invalid_argument& error)
        {
            const std::string message = error.what();
            EXPECT_NE(message.find("--alpha"), std::string::npos);
            EXPECT_NE(message.find("1e99"), std::string::npos);
            EXPECT_NE(message.find("FP32"), std::string::npos);
        }
        EXPECT_THROW(parse({"--beta=-1e-60"}), std::invalid_argument);
        EXPECT_THROW(parse({"-r", "d", "--alpha", "1e-999"}), std::invalid_argument);
        EXPECT_THROW(parse({"--boosttol", "-1e-999"}), std::invalid_argument);
        EXPECT_THROW(parse({"--c", "1e99"}), std::invalid_argument);
        EXPECT_THROW(parse({"--s", "1e-60"}), std::invalid_argument);
        EXPECT_THROW(parse({"--threshold", "1e99"}), std::invalid_argument);
        EXPECT_THROW(parse({"--percentage", "1e-60"}), std::invalid_argument);
        EXPECT_THROW(parse({"--alpha", "+-1"}), std::invalid_argument);

        parse({"--alpha", "+0.1", "--beta", "1e-45", "--boosttol", "1e99"});
        EXPECT_EQ(config.get_alpha<float>(), 0.1f);
        EXPECT_EQ(config.get_beta<float>(), std::numeric_limits<float>::denorm_min());
        EXPECT_EQ(config.boosttol, 1e99);
        parse({"--alpha", "1e99", "--beta", "5e-324", "-r", "d"});
        EXPECT_EQ(config.get_alpha<double>(), 1e99);
        EXPECT_EQ(config.get_beta<double>(), std::numeric_limits<double>::denorm_min());
        parse({"--alpha", "0e-999", "--beta", "-0.0"});
        EXPECT_EQ(config.alpha, 0);
        EXPECT_EQ(config.beta, 0);
    }

    TEST_P(bench_arguments, integer_compute_requires_in_range_whole_scalars)
    {
        for(const char* option : {"--alpha", "--beta"})
        {
            for(const char* number :
                {"1.5", "-0.25", "-2147483649", "2147483648", "1e99", "1.00000000000000001"})
            {
                SCOPED_TRACE(option);
                SCOPED_TRACE(number);
                EXPECT_THROW(parse({option, number, "--compute_type", "i32_r"}),
                             std::invalid_argument);
            }
        }
        parse({"--compute_type", "i32_r", "--alpha", "-2147483648", "--beta", "2147483647"});
        EXPECT_EQ(config.get_alpha<int32_t>(), std::numeric_limits<int32_t>::min());
        EXPECT_EQ(config.get_beta<int32_t>(), std::numeric_limits<int32_t>::max());
        parse({"--compute_type", "i32_r", "--alpha=20.0e-1", "--beta", "-.1e3"});
        EXPECT_EQ(config.get_alpha<int32_t>(), 2);
        EXPECT_EQ(config.get_beta<int32_t>(), -100);
    }

    TEST_P(bench_arguments, invalid_values)
    {
        EXPECT_THROW(parse({"--index_type_I", "u16"}), std::invalid_argument);
        EXPECT_THROW(parse({"--index_type_J", "i64", "--index_type_I", "i32"}),
                     std::invalid_argument);
        EXPECT_THROW(parse({"--x_type", "bad"}), std::invalid_argument);
        EXPECT_THROW(parse({"--b_type", "bad"}), std::invalid_argument);
        EXPECT_THROW(parse({"--c_type", "bad"}), std::invalid_argument);
        EXPECT_THROW(parse({"--graph_test", "2"}), std::invalid_argument);
        EXPECT_THROW(parse({"--call_preprocess", "-1"}), std::invalid_argument);
        EXPECT_THROW(parse({"--timing", "0"}), std::invalid_argument);
        EXPECT_THROW(parse({"--timing", "1"}), std::invalid_argument);
        EXPECT_THROW(parse({"--timing=0"}), std::invalid_argument);
        EXPECT_THROW(parse({"--numericboost", "2"}), std::invalid_argument);
        EXPECT_THROW(parse({"--slice_size", "0"}), std::invalid_argument);
    }

    TEST_P(bench_arguments, duplicate_options_cannot_overwrite_earlier_values)
    {
        EXPECT_THROW(parse({"-f", "csrmv", "--transposeA", "Z", "--transposeA", "N"}),
                     std::invalid_argument);
        EXPECT_THROW(parse({"--sizek", "-1", "-k", "10"}), std::invalid_argument);
        EXPECT_EQ(config.K, -1);
        EXPECT_THROW(parse({"-k=10", "--sizek=10"}), std::invalid_argument);
        EXPECT_THROW(parse({"--alpha=1e99", "--alpha", "1"}), std::invalid_argument);
        EXPECT_THROW(parse({"-r", "s", "--precision=d"}), std::invalid_argument);
        EXPECT_THROW(parse({"--format", "-1", "--formatA", "1"}), std::invalid_argument);
        EXPECT_THROW(parse({"--formatA=1", "--format=2"}), std::invalid_argument);
        try
        {
            parse({"--format", "1", "--formatA", "-1"});
            FAIL() << "Aliases must not overwrite one another";
        }
        catch(const std::invalid_argument& error)
        {
            EXPECT_STREQ(error.what(), "Duplicate option --formatA; already specified as --format");
        }
    }

    TEST_P(bench_arguments, format_alias_preserves_user_spelling)
    {
        for(const std::string option : {"--format", "--formatA"})
        {
            parse({option, "1", "--formatB", "3"});
            EXPECT_EQ(config.formatA, HIPSPARSE_FORMAT_CSR);
            EXPECT_EQ(config.formatB, HIPSPARSE_FORMAT_COO);
            try
            {
                parse({option + "=-1"});
                FAIL() << "Invalid format must stop the benchmark";
            }
            catch(const std::invalid_argument& error)
            {
                EXPECT_EQ(std::string(error.what()).find("Invalid value for " + option + ": '-1'"),
                          0u);
            }
        }
    }

    TEST_P(bench_arguments, invalid_transpose_reports_option_value_and_choices)
    {
        for(const auto& args : {std::vector<std::string>{"-f", "csrmv", "--transposeA", "Z"},
                                std::vector<std::string>{"-f", "csrmv", "--transposeA=Z"}})
        {
            try
            {
                parse(args);
                FAIL() << "An invalid transpose must stop the benchmark";
            }
            catch(const std::invalid_argument& error)
            {
                const std::string message = error.what();
                EXPECT_NE(message.find("--transposeA"), std::string::npos);
                EXPECT_NE(message.find("Z"), std::string::npos);
                EXPECT_NE(message.find("N, T, C"), std::string::npos);
            }
        }
    }

    TEST_P(bench_arguments, invalid_enums_and_flags)
    {
        for(const char* option :
            {"--transposeB", "--diag", "--uplo", "--solve_policy", "--precision", "--indextype"})
        {
            SCOPED_TRACE(option);
            EXPECT_THROW(parse({option, "Z"}), std::invalid_argument);
        }
        for(const char* option : {"--indexbaseA",
                                  "--indexbaseB",
                                  "--indexbaseC",
                                  "--indexbaseD",
                                  "--action",
                                  "--dirA",
                                  "--orderA",
                                  "--orderB",
                                  "--orderC",
                                  "--numericboost",
                                  "--permute",
                                  "--verify",
                                  "--graph_test",
                                  "--call_preprocess"})
        {
            SCOPED_TRACE(option);
            EXPECT_THROW(parse({option, "2"}), std::invalid_argument);
            EXPECT_THROW(parse({option, "-1"}), std::invalid_argument);
        }
        for(const char* option : {"--hybpart",
                                  "--format",
                                  "--formatA",
                                  "--formatB",
                                  "--csr2csc_alg",
                                  "--dense2sparse_alg",
                                  "--sparse2dense_alg",
                                  "--sddmm_alg",
                                  "--spgemm_alg",
                                  "--spmm_alg",
                                  "--spmv_alg",
                                  "--spsm_alg",
                                  "--spsv_alg",
                                  "--gtsv_alg",
                                  "--gpsv_alg"})
        {
            SCOPED_TRACE(option);
            EXPECT_THROW(parse({option, "99"}), std::invalid_argument);
            EXPECT_THROW(parse({option, "-1"}), std::invalid_argument);
        }
        EXPECT_THROW(parse({"--spmm_alg", "7"}), std::invalid_argument);
        EXPECT_THROW(parse({"-f", "csrmv", "--spmv_alg", "1"}), std::invalid_argument);
        EXPECT_THROW(parse({"-f", "coomm", "--spmm_alg", "4"}), std::invalid_argument);
    }

    TEST_P(bench_arguments, invalid_sizes_and_ranges)
    {
        for(const char* option : {"--sizem",
                                  "--sizen",
                                  "--sizek",
                                  "--sizennz",
                                  "--ell_width",
                                  "--device",
                                  "--threshold",
                                  "--percentage",
                                  "--boosttol"})
        {
            SCOPED_TRACE(option);
            EXPECT_THROW(parse({option, "-1"}), std::invalid_argument);
        }
        for(const char* option : {"--blockdim",
                                  "--row-blockdimA",
                                  "--col-blockdimA",
                                  "--row-blockdimB",
                                  "--col-blockdimB",
                                  "--lda",
                                  "--ldb",
                                  "--ldc",
                                  "--batch_count",
                                  "--slice_size",
                                  "--iters"})
        {
            SCOPED_TRACE(option);
            EXPECT_THROW(parse({option, "0"}), std::invalid_argument);
            EXPECT_THROW(parse({option, "-1"}), std::invalid_argument);
        }
        EXPECT_THROW(parse({"--percentage", "100.1"}), std::invalid_argument);
        EXPECT_THROW(parse({"-f", "axpyi", "-n", "2", "-z", "3"}), std::invalid_argument);
        EXPECT_THROW(parse({"--file", std::string(sizeof(config.filename), 'x')}),
                     std::invalid_argument);
        EXPECT_THROW(parse({"--function", std::string(sizeof(config.function), 'x')}),
                     std::invalid_argument);
    }

    TEST_P(bench_arguments, malformed_values_and_unknown_options)
    {
        EXPECT_THROW(parse({"--transposeA", "Transpose"}), std::invalid_argument);
        EXPECT_THROW(parse({"--transposeA="}), std::invalid_argument);
        EXPECT_THROW(parse({"--transposeB"}), std::invalid_argument);
        EXPECT_THROW(parse({"--transopseA", "N"}), std::invalid_argument);
        EXPECT_THROW(parse({"--file", "--verify", "1"}), std::invalid_argument);
        EXPECT_THROW(parse({"--file", "-v"}), std::invalid_argument);
        EXPECT_THROW(parse({"--file="}), std::invalid_argument);
        EXPECT_THROW(parse({"--function="}), std::invalid_argument);
        EXPECT_THROW(parse({"-m", "12rows"}), std::invalid_argument);
        EXPECT_THROW(parse({"--sizek=1.5"}), std::invalid_argument);
        EXPECT_THROW(parse({"--sizennz", "4294967296"}), std::invalid_argument);
        EXPECT_THROW(parse({"--alpha", "2.5x"}), std::invalid_argument);
        EXPECT_THROW(parse({"--percentage", "nan"}), std::invalid_argument);
        EXPECT_THROW(parse({"--boosttol", "1e999"}), std::invalid_argument);
    }

    TEST_P(bench_arguments, valid_boundaries_and_enum_mappings)
    {
        parse({"--function=csrmv",
               "-m",
               "0",
               "-n",
               "0",
               "-k",
               "0",
               "-z",
               "0",
               "--transposeA=T",
               "--transposeB",
               "C",
               "--orderA",
               "0",
               "--orderB",
               "1",
               "--indexbaseC=1",
               "--dirA",
               "1",
               "--action",
               "0",
               "--hybpart",
               "2",
               "--diag",
               "U",
               "--uplo",
               "U",
               "--solve_policy",
               "L",
               "--percentage",
               "100",
               "--alpha=-1.5",
               "--beta",
               "-.5",
               "--iters=1",
               "--spmv_alg=2"});
        EXPECT_EQ(config.transA, HIPSPARSE_OPERATION_TRANSPOSE);
        EXPECT_EQ(config.transB, HIPSPARSE_OPERATION_CONJUGATE_TRANSPOSE);
        EXPECT_EQ(config.orderA, HIPSPARSE_ORDER_ROW);
        EXPECT_EQ(config.orderB, HIPSPARSE_ORDER_COL);
        EXPECT_EQ(config.baseC, HIPSPARSE_INDEX_BASE_ONE);
        EXPECT_EQ(config.dirA, HIPSPARSE_DIRECTION_COLUMN);
        EXPECT_EQ(config.action, HIPSPARSE_ACTION_NUMERIC);
        EXPECT_EQ(config.part, HIPSPARSE_HYB_PARTITION_MAX);
        EXPECT_EQ(config.diag_type, HIPSPARSE_DIAG_TYPE_UNIT);
        EXPECT_EQ(config.fill_mode, HIPSPARSE_FILL_MODE_UPPER);
        EXPECT_EQ(config.solve_policy, HIPSPARSE_SOLVE_POLICY_USE_LEVEL);
        EXPECT_EQ(config.alpha, -1.5);
        EXPECT_EQ(config.beta, -0.5);
        EXPECT_EQ(config.iters, 1);
        EXPECT_EQ(config.spmv_alg, 2);
        parse({"-f", "csr2hyb", "--ell_width", "-33"});
        EXPECT_EQ(config.ell_width, -33);
#if !defined(CUDART_VERSION)
        parse({"-f", "csrmm", "--spmm_alg=12", "--formatA=7", "--spmv_alg=7"});
        EXPECT_EQ(config.spmm_alg, HIPSPARSE_SPMM_CSR_ALG3);
        EXPECT_EQ(config.formatA, HIPSPARSE_FORMAT_BSR);
        EXPECT_EQ(config.spmv_alg, HIPSPARSE_SPMV_CSR_ALG3);
#endif
    }

    INSTANTIATE_TEST_SUITE_P(pre_checkin, bench_arguments, testing::Values(0));
}
