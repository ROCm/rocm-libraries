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
#include "hipsparse_routine_parameters.hpp"
#include "hipsparse_test_dispatch.hpp"
#include "hipsparse_test_utility.hpp"
#include "hipsparse_type_dispatch.hpp"
#include <gtest/gtest.h>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <tuple>
#include <type_traits>
#include <utility>

namespace
{
#define HIPSPARSE_DO_ROUTINE(name) #name,
    constexpr const char* routines[] = {HIPSPARSE_FOREACH_ROUTINE};
#undef HIPSPARSE_DO_ROUTINE

    // Some general CLI options (e.g. --format) have no registered consumer.
    // Test their value constraints without selecting a fictitious routine.
    constexpr const char* unregistered = "";

    struct routine_option
    {
        const char* function;
        const char* option;
    };

    class bench_arguments : public testing::TestWithParam<int>
    {
    protected:
        hipsparse_arguments_config config;

        void parse(std::vector<std::string> args, bool global_options = false)
        {
            args.insert(args.begin(), "hipsparse-bench");
            std::vector<char*> tokens;
            for(auto& arg : args)
                tokens.push_back(arg.data());

            int                 argc = static_cast<int>(tokens.size());
            char**              argv = tokens.data();
            options_description desc("bench");
            config.set_description(desc);
            if(global_options)
                config.function_name.clear();
            ASSERT_EQ(config.parse(argc, argv, desc), 0);
        }

        void parse_global(std::vector<std::string> args)
        {
            parse(std::move(args), true);
        }

        void expect_unsupported(const std::string& function,
                                const std::string& option,
                                const std::string& value)
        {
            SCOPED_TRACE(function);
            SCOPED_TRACE(option);
            try
            {
                parse({option, value, "-f", function});
                FAIL() << "Unused option accepted";
            }
            catch(const std::invalid_argument& ex)
            {
                const std::string message = ex.what();
                EXPECT_NE(message.find(option + " is not supported for " + function),
                          std::string::npos);
                EXPECT_NE(message.find("-f " + function + " --help"), std::string::npos);
            }
        }

        void expect_invalid_value(const char* function,
                                  const char* option,
                                  const char* value,
                                  const char* choices = nullptr)
        {
            SCOPED_TRACE(function);
            SCOPED_TRACE(option);
            SCOPED_TRACE(value);
            try
            {
                if(*function)
                    parse({"-f", function, option, value});
                else
                    parse_global({option, value});
                FAIL() << "Invalid value accepted";
            }
            catch(const std::invalid_argument& ex)
            {
                const std::string message = ex.what();
                EXPECT_EQ(message.find(std::string("Invalid value for ") + option), 0u);
                EXPECT_NE(message.find(" (expected "), std::string::npos);
                if(choices)
                    EXPECT_EQ(message,
                              std::string("Invalid value for ") + option + ": '" + value
                                  + "' (expected " + choices + ")");
            }
        }
    };

    TEST_P(bench_arguments, solver_dimensions)
    {
        for(const char* f :
            {"gtsv2", "gtsv2_nopivot", "gtsv2_strided_batch", "gtsv_interleaved_batch"})
        {
            expect_invalid_value(f, "--sizem", "1");
            parse({"-f", f, "-m", "2"});
        }
        expect_invalid_value("gpsv_interleaved_batch", "--sizem", "2");
        parse({"-f", "gpsv_interleaved_batch", "-m", "3"});

        for(const char* f : {"csrsv", "cscsv", "coosm", "csrsm", "cscsm"})
        {
            SCOPED_TRACE(f);
            EXPECT_THROW(parse({"-f", f, "-m", "128", "-n", "64"}), std::invalid_argument);
            parse({"-f", f, "-m", "64", "-n", "64"});
        }
    }

    TEST_P(bench_arguments, solver_batch_size_fits_int)
    {
        // Check the last valid M and the first overflow with two batches.
        const int max = std::numeric_limits<int>::max();
        for(const char* f :
            {"gtsv_interleaved_batch", "gpsv_interleaved_batch", "gtsv2_strided_batch"})
        {
            SCOPED_TRACE(f);
            parse({"-f", f, "-m", std::to_string(max / 2), "--batch_count=2"});
            EXPECT_THROW(parse({"-f", f, "-m", std::to_string(max / 2 + 1), "--batch_count=2"}),
                         std::invalid_argument);
        }
    }

    TEST_P(bench_arguments, gtsv2_ld_multiplier)
    {
        const int max = std::numeric_limits<int>::max();
        for(const std::string f : {"gtsv2", "gtsv2_nopivot", "gtsv2_strided_batch"})
        {
            SCOPED_TRACE(f);
            const char* count = f == "gtsv2_strided_batch" ? "--batch_count=2" : "--sizen=2";
            parse({"-f", f});
            EXPECT_EQ(config.ld_multiplier_A, 1);
            parse({"-f", f, "--ld_multiplier_A", "3", "-m", std::to_string(max / 6), count});
            EXPECT_EQ(config.ld_multiplier_A, 3);
            EXPECT_THROW(
                parse({"-f", f, "--ld_multiplier_A=3", "-m", std::to_string(max / 6 + 1), count}),
                std::invalid_argument);
            EXPECT_THROW(parse({"-f", f, "--ld_multiplier_A=2", "-m", std::to_string(max / 2 + 1)}),
                         std::invalid_argument);
        }
        expect_unsupported("gtsv_interleaved_batch", "--ld_multiplier_A", "2");
        expect_unsupported("gpsv_interleaved_batch", "--ld_multiplier_A", "2");
    }

    TEST_P(bench_arguments, file_backed_products_reject_overwritten_dimensions)
    {
        for(const char* f : {"coomm", "cscmm", "csrmm"})
        {
            SCOPED_TRACE(f);
            EXPECT_THROW(parse({"-f", f, "--file=A.bin", "-m", "128"}), std::invalid_argument);
            EXPECT_THROW(parse({"-f", f, "--sizek=128", "--file=A.bin"}), std::invalid_argument);
            parse({"-f", f, "--file=A.bin", "-n", "17"});
            EXPECT_EQ(config.N, 17);
            parse({"-f", f, "--file=*", "-m", "11", "-k", "13"});
        }
        for(const char* f : {"coomv", "csrmv", "sellmv"})
        {
            SCOPED_TRACE(f);
            EXPECT_THROW(parse({"-f", f, "--file=A.bin", "--sizem=128"}), std::invalid_argument);
            EXPECT_THROW(parse({"-f", f, "-n", "128", "--file=A.bin"}), std::invalid_argument);
            parse({"-f", f, "--file=A.bin"});
            parse({"-f", f, "--file=*", "-m", "11", "-n", "13"});
        }
    }

    TEST_P(bench_arguments, sell_slice_uses_matrix_rows)
    {
        EXPECT_THROW(parse({"-f", "sellmv", "-m", "128", "--slice_size", "256"}),
                     std::invalid_argument);
        parse({"-f", "sellmv", "-m", "128", "--slice_size", "128"});
        parse({"-f", "sellmv", "--file", "A.bin", "--slice_size", "256"});
    }

    TEST_P(bench_arguments, transposed_csrmv_bandwidth)
    {
        // A is 64 x 128. Transposition swaps the vector sizes, not the CSR offsets.
        const auto bytes
            = csrmv_gbyte_count<hipsparseFloat16, hipsparseFloat16, float>(64, 64, 128, 256, true);
        EXPECT_DOUBLE_EQ(bytes, (65 * 4 + 256 * (4 + 2) + 64 * 2 + 128 * 4 * 2) / 1e9);
    }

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

    TEST_P(bench_arguments, dense_leading_dimension_multipliers)
    {
        for(const char* f : {"csrmm", "cscmm", "coomm", "csrsm", "cscsm", "coosm"})
        {
            SCOPED_TRACE(f);
            parse({"-f", f});
            EXPECT_EQ(config.ld_multiplier_B, 1);
            EXPECT_EQ(config.ld_multiplier_C, 1);
            parse({"-f", f, "--ld_multiplier_B=2", "--ld_multiplier_C", "3"});
            EXPECT_EQ(config.ld_multiplier_B, 2);
            EXPECT_EQ(config.ld_multiplier_C, 3);
            expect_unsupported(f, "--ld_multiplier_A", "2");
        }
        for(const char* f : {"sddmm_csr", "sddmm_csc", "sddmm_coo", "sddmm_coo_aos"})
        {
            SCOPED_TRACE(f);
            parse({"-f", f, "--ld_multiplier_A=3", "--ld_multiplier_B=2"});
            EXPECT_EQ(config.ld_multiplier_A, 3);
            EXPECT_EQ(config.ld_multiplier_B, 2);
            expect_unsupported(f, "--ld_multiplier_C", "2");
        }
    }

    TEST_P(bench_arguments, sddmm_csr_shared_parameters)
    {
        parse({"-f",
               "sddmm_csr",
               "-r",
               "c",
               "-m",
               "7",
               "-n",
               "9",
               "-k",
               "4",
               "--alpha=2",
               "--alphai=-1",
               "--beta=3",
               "--betai=0.5",
               "--transposeA=T",
               "--orderA=1",
               "--orderB=0",
               "--ld_multiplier_A=2",
               "--ld_multiplier_B=3",
               "--indexbaseC=1",
               "--graph_test=1",
               "--call_preprocess=0"});

        namespace p = hipsparse_parameters;
        std::ostringstream suffix;
        hipsparse_test_name_suffix_generator(
            suffix, static_cast<const Arguments&>(config), p::sddmm_csr.fields);
        EXPECT_EQ(suffix.str(), "7_9_4_2_-1_3_0.5_T_NT_col_row_2_3_1b_default_1_0");

        // A file can replace the requested dimensions. Report the actual matrix
        // and the complex scalars used by the API, not the raw test-name fields.
        const benchmark_columns columns(config,
                                        p::sddmm_csr,
                                        {{p::M, 3},
                                         {p::N, 5},
                                         {p::K, 4},
                                         {p::alpha, config.get_alpha<hipComplex>()},
                                         {p::beta, config.get_beta<hipComplex>()}});
        for(bool params_only : {false, true})
        {
            SCOPED_TRACE(params_only);
            std::stringstream legend, values;
            display_benchmark_columns(legend,
                                      values,
                                      16,
                                      params_only,
                                      columns,
                                      display_key_t::nnz,
                                      6,
                                      display_key_t::time_ms,
                                      1.0);

            std::map<std::string, std::string> fields;
            std::string                        name, value;
            while(legend >> name)
            {
                ASSERT_TRUE(values >> value);
                ASSERT_TRUE(fields.emplace(name, value).second) << name;
            }
            EXPECT_FALSE(values >> value);
            EXPECT_EQ(fields["M"], "3");
            EXPECT_EQ(fields["N"], "5");
            EXPECT_EQ(fields["K"], "4");
            EXPECT_EQ(fields["nnz"], "6");
            EXPECT_EQ(fields["alpha"], "(2,-1)");
            EXPECT_EQ(fields["beta"], "(3,0.5)");
            EXPECT_EQ(fields["orderA"], "col");
            EXPECT_EQ(fields["orderB"], "row");
            EXPECT_EQ(fields["ld_multiplier_A"], "2");
            EXPECT_EQ(fields["ld_multiplier_B"], "3");
            EXPECT_EQ(fields["baseC"], "1b");
            EXPECT_EQ(fields["graph_test"], "yes");
            EXPECT_EQ(fields["call_preprocess"], "no");
            EXPECT_EQ(fields["compute_type"], "f32_c");
            EXPECT_EQ(fields.count("msec"), params_only ? 0u : 1u);
            for(const auto* key : {"orderC", "x_type", "y_type"})
                EXPECT_EQ(fields.count(key), 0u) << key;
        }
    }

    TEST_P(bench_arguments, sddmm_csr_input_options)
    {
        parse({"--file=nos1.bin",
               "--function=sddmm_csr",
               "--indextype=m",
               "--index_type_I=i64",
               "--index_type_J=i32",
               "--a_type=f16_r",
               "--b_type=f16_r",
               "--c_type=f32_r",
               "--compute_type=f32_r",
               "--transposeB=N",
               "--sddmm_alg=0",
               "-d",
               "0",
               "-v",
               "1",
               "-i",
               "3"});
        EXPECT_STREQ(config.filename, "nos1.bin");
        EXPECT_EQ(config.a_type, HIP_R_16F);
        EXPECT_EQ(config.iters, 3);
        EXPECT_THROW(parse({"-f", "sddmm_csr", "--orderB=2"}), std::invalid_argument);
    }

    TEST_P(bench_arguments, sddmm_csr_rejects_unused_options)
    {
        // Explicit defaults are still user requests. Diagnose the spelling the
        // user supplied, including aliases for --sizennz and --formatA.
        for(const char* option :
            {"--orderC", "--indexbaseA", "--x_type", "--y_type", "--spmm_alg", "-z", "--format"})
        {
            const std::string name = option;
            expect_unsupported(
                "sddmm_csr", name, name == "--x_type" || name == "--y_type" ? "f32_r" : "0");
        }
        EXPECT_THROW(parse({"-f", "sddmm_csr", "--orderC=1"}), std::invalid_argument);
        parse({"-f", "csrmm", "--orderC=0"});
        EXPECT_EQ(config.orderC, HIPSPARSE_ORDER_ROW);
    }

    TEST_P(bench_arguments, registered_routines_restrict_explicit_options)
    {
        for(const auto* function : routines)
        {
            SCOPED_TRACE(function);
            parse({"-f",
                   function,
                   "-r",
                   "s",
                   "--compute_type=f32_r",
                   "-i",
                   "2",
                   "-v",
                   "1",
                   "-d",
                   "0"});
            EXPECT_STREQ(config.function, function);
            EXPECT_EQ(config.iters, 2);
            EXPECT_EQ(config.unit_check, 1);
            expect_unsupported(function, "--format", "1");
        }
    }

    TEST_P(bench_arguments, routine_specific_inputs)
    {
        // Omitting -f still selects axpyi and must apply its restrictions.
        parse({"-n=8", "-z=3", "--alpha=2"});
        EXPECT_STREQ(config.function, "axpyi");
        EXPECT_THROW(parse({"-m=128"}), std::invalid_argument);
        expect_unsupported("axpyi", "--sizem", "128");
        expect_unsupported("roti", "--alpha", "1");
        expect_unsupported("csrmv", "-k", "128");
        expect_unsupported("csrmv", "--slice_size", "2");
        expect_unsupported("csrmv", "--b_type", "f32_r");
        expect_unsupported("csrmm", "--x_type", "f32_r");
        expect_unsupported("cscmm", "--orderA", "1");
        expect_unsupported("sddmm_csc", "--orderC", "1");
        expect_unsupported("csrsv", "--solve_policy", "N");
        expect_unsupported("csrsm", "--beta", "0");
        expect_unsupported("csrgemm", "-n", "128");
        expect_unsupported("csrgemm", "--spgemm_alg", "0");
        expect_unsupported("csric02", "--numericboost", "0");
        expect_unsupported("gtsv2", "--batch_count", "1");
        expect_unsupported("gtsv2_strided_batch", "--gtsv_alg", "0");
        expect_unsupported("gpsv_interleaved_batch", "--gtsv_alg", "0");
        expect_unsupported("csr2gebsr", "--row-blockdimB", "2");
        expect_unsupported("dense2csr", "--file", "nos1.bin");
        expect_unsupported("csr2dense", "--dense2sparse_alg", "0");
    }

    TEST_P(bench_arguments, single_index_routines_use_only_index_type_I)
    {
        for(const char* function :
            {"coomv", "coomm", "coosm", "sddmm_coo", "sddmm_coo_aos", "coo2dense", "dense2coo"})
        {
            SCOPED_TRACE(function);
            parse({"--indextype=m", "--function", function});
            EXPECT_EQ(config.index_type_I, HIPSPARSE_INDEX_64I);
            EXPECT_EQ(config.index_type_J, HIPSPARSE_INDEX_64I);
            parse({"--index_type_I=i32", "-f", function});
            EXPECT_EQ(config.index_type_I, HIPSPARSE_INDEX_32I);
            expect_unsupported(function, "--index_type_J", "i32");
        }
    }

    TEST_P(bench_arguments, uniform_compute_type_sets_storage)
    {
        for(const char* function : {"axpyi", "csrsv", "coosm", "dense2csr"})
        {
            SCOPED_TRACE(function);
            parse({"-f", function, "--compute_type=f64_r"});
            EXPECT_EQ(config.compute_type, HIP_R_64F);
            EXPECT_EQ(config.a_type, config.compute_type);
            EXPECT_EQ(config.b_type, config.compute_type);
            EXPECT_EQ(config.c_type, config.compute_type);
            EXPECT_EQ(config.x_type, config.compute_type);
            EXPECT_EQ(config.y_type, config.compute_type);
            expect_unsupported(function, "--a_type", "f32_r");
            EXPECT_THROW(parse({"-f", function, "-r", "s", "--compute_type=f64_r"}),
                         std::invalid_argument);
        }
    }

    TEST_P(bench_arguments, global_help_shows_only_registered_and_global_options)
    {
        std::ostringstream out;
        hipsparse_arguments_config::print_help("", out);
        const auto help = out.str();
        for(const char* option : {"--function", "--help", "--device", "--iters", "--verify"})
            EXPECT_NE(help.find(option), std::string::npos) << option;
        for(const char* option :
            {"--spmm_alg", "--spmv_alg", "--ell_width", "--gpsv_alg", "--file"})
            EXPECT_NE(help.find(option), std::string::npos) << option;
        for(const char* option : {"--format", "--spgemm_alg", "--permute", "--threshold", "--lda"})
            EXPECT_EQ(help.find(option), std::string::npos) << option;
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
        parse({"-f", "csrmv", "--a_type", "i8_r", "--x_type", "i8_r"});
        EXPECT_TRUE(hipsparse_test_dispatch<kind::ijaxyt_spmv>::dispatch<is_supported>(config));
        EXPECT_TRUE(hipsparse_test_dispatch<kind::iaxyt_spmv>::dispatch<is_supported>(config));

        parse({"-f", "csrmm", "--a_type", "i8_r", "--b_type", "i8_r"});
        EXPECT_TRUE(hipsparse_test_dispatch<kind::ijabct_spmm>::dispatch<is_supported>(config));
        EXPECT_TRUE(hipsparse_test_dispatch<kind::iabct_spmm>::dispatch<is_supported>(config));
        EXPECT_FALSE(hipsparse_test_dispatch<kind::ijabct_sddmm>::dispatch<is_supported>(config));
        EXPECT_FALSE(hipsparse_test_dispatch<kind::iabct_sddmm>::dispatch<is_supported>(config));
    }

    TEST_P(bench_arguments, precision_rejects_conflicting_types_in_either_order)
    {
        const routine_option types[] = {{"csrmm", "--a_type"},
                                        {"csrmm", "--b_type"},
                                        {"csrmm", "--c_type"},
                                        {"csrmv", "--x_type"},
                                        {"csrmv", "--y_type"},
                                        {"csrmv", "--compute_type"}};
        for(const auto& [function, option] : types)
        {
            SCOPED_TRACE(option);
            EXPECT_THROW(parse({"-f", function, "--precision", "s", option, "f16_r"}),
                         std::invalid_argument);
            EXPECT_THROW(parse({"-f", function, option, "f32_r", "-r", "h"}),
                         std::invalid_argument);
        }
    }

    TEST_P(bench_arguments, scalars_and_execution)
    {
        parse({"-f",
               "sddmm_csr",
               "-r",
               "c",
               "--alphai",
               "-0.5",
               "--betai",
               "2",
               "-v",
               "1",
               "--graph_test",
               "1",
               "--call_preprocess",
               "0"});
        EXPECT_EQ(config.alphai, -0.5);
        EXPECT_EQ(config.betai, 2);
        EXPECT_EQ(config.timing, 1);
        EXPECT_EQ(config.unit_check, 1);
        EXPECT_TRUE(config.graph_test);
        EXPECT_FALSE(config.call_preprocess);

        parse({"-f", "roti", "--c", "0.6", "--s", "-0.8"});
        EXPECT_EQ(config.c, 0.6);
        EXPECT_EQ(config.s, -0.8);

        parse({"-f",
               "csrilu02",
               "-r",
               "z",
               "--numericboost",
               "1",
               "--boosttol",
               "0.25",
               "--boostval",
               "5",
               "--boostvali",
               "-3"});
        EXPECT_EQ(config.numericboost, 1);
        EXPECT_EQ(config.boosttol, 0.25);
        EXPECT_EQ(config.boostval, 5);
        EXPECT_EQ(config.boostvali, -3);

        parse({"-f", "sellmv", "--slice_size", "8"});
        EXPECT_EQ(config.slice_size, 8);
    }

    TEST_P(bench_arguments, imaginary_scalars_require_complex_compute)
    {
        const routine_option scalars[] = {{"csrmv", "--alphai"},
                                          {"csrmv", "--betai"},
                                          {"csr2csr_compress", "--toli"},
                                          {"csrilu02", "--boostvali"}};
        for(const auto& [function, option] : scalars)
        {
            SCOPED_TRACE(option);
            expect_invalid_value(function, option, "1");
            EXPECT_THROW(parse({"-f", function, option, "-2", "-r", "d"}), std::invalid_argument);
            parse({"-f", function, "-r", "d", option, "0"});
            parse({"-f", function, option, "3", "--compute_type", "f32_c"});
        }
    }

    TEST_P(bench_arguments, compression_tolerance)
    {
        const char* f = "csr2csr_compress";
        parse({"-f", f});
        EXPECT_EQ(config.tol, 1.0);
        EXPECT_EQ(config.toli, 0.0);
        expect_unsupported(f, "--alpha", "1");
        expect_unsupported(f, "--alphai", "0");
        expect_unsupported("csrmv", "--tol", "1");
        expect_unsupported("csrmv", "--toli", "0");
        expect_invalid_value(f, "--tol", "-1", "a non-negative value");
        expect_invalid_value(f, "--tol", "NaN", "a finite number");
        expect_invalid_value(f, "--toli", "NaN", "a finite number");
        for(const char* precision : {"s", "d", "c", "z"})
        {
            SCOPED_TRACE(precision);
            EXPECT_THROW(parse({"-f", f, "-r", precision, "--tol=-0.5"}), std::invalid_argument);
            parse({"-f", f, "-r", precision, "--tol=0"});
            EXPECT_EQ(config.tol, 0.0);
            parse({"-f", f, "-r", precision, "--tol", "0.5"});
            EXPECT_EQ(config.tol, 0.5);
        }
        parse({"-f", f, "-r", "c", "--tol=0.25", "--toli=-0.5"});
        const auto tol = config.get_tol<hipComplex>();
        EXPECT_EQ(tol.x, 0.25f);
        EXPECT_EQ(tol.y, -0.5f);
    }

    TEST_P(bench_arguments, explicit_ell_width_requires_user_partition)
    {
        for(const char* f : {"hybmv", "csr2hyb"})
        {
            SCOPED_TRACE(f);
            EXPECT_THROW(parse({"-f", f, "--ell_width=0"}), std::invalid_argument);
            EXPECT_THROW(parse({"-f", f, "--hybpart=2", "--ell_width=1"}), std::invalid_argument);
            parse({"-f", f, "--hybpart=2"});
            parse({"-f", f, "--ell_width=1", "--hybpart=1"});
        }
        EXPECT_THROW(parse({"-f", "csr2hyb", "--ell_width=-33"}), std::invalid_argument);
        EXPECT_THROW(parse({"-f", "hybmv", "--hybpart=1", "--ell_width=-33"}),
                     std::invalid_argument);
    }

    TEST_P(bench_arguments, transpose_restrictions)
    {
        for(const char* function : {"bsrmm", "gemvi", "csrgemm"})
        {
            expect_invalid_value(function, "--transposeA", "T");
            expect_invalid_value(function, "--transposeA", "C");
        }
        expect_invalid_value("csrgemm", "--transposeB", "T");
        expect_invalid_value("csrgemm", "--transposeB", "C");
        expect_invalid_value("bsrsv2", "--transposeA", "C");
        expect_invalid_value("bsrmm", "--transposeB", "C");
        expect_invalid_value("bsrsm2", "--transposeA", "C", "N or T for bsrsm2");
        expect_invalid_value("bsrsm2", "--transposeB", "C", "N or T for bsrsm2");
        parse({"-f", "bsrsm2", "--transposeA", "T", "--transposeB", "T"});
        parse({"-f", "bsrsv2", "--transposeA", "T"});
        parse({"-f", "bsrmm", "--transposeB", "T"});

        for(const char* function : {"sddmm_csr", "sddmm_csc", "sddmm_coo", "sddmm_coo_aos"})
        {
            expect_invalid_value(function, "--transposeA", "C");
            expect_invalid_value(function, "--transposeB", "C");
            parse({"-f", function, "--transposeA", "T", "--transposeB", "T"});
        }
    }

    TEST_P(bench_arguments, bsrilu02_requires_nonzero_boost_when_enabled)
    {
        try
        {
            parse({"-f", "bsrilu02", "--numericboost", "1"});
            FAIL() << "Enabled boosting accepted the default zero boost";
        }
        catch(const std::invalid_argument& error)
        {
            EXPECT_EQ(std::string(error.what()).find("Invalid value for --boostval:"), 0u);
        }
        EXPECT_THROW(parse({"-f", "bsrilu02", "--numericboost=1", "--boostval=0", "-r", "c"}),
                     std::invalid_argument);
        parse({"-f", "bsrilu02", "--numericboost=1", "--boostval=-2"});
        parse({"-f", "bsrilu02", "--numericboost=1", "-r", "c", "--boostvali=1"});
        parse({"-f", "bsrilu02", "--numericboost=0", "--boostval=0"});
        parse({"-f", "csrilu02", "--numericboost=1", "--boostval=0"});
    }

    TEST_P(bench_arguments, interleaved_solver_algorithm_ranges)
    {
        parse({"-f", "gtsv_interleaved_batch", "--gtsv_alg", "3"});
        EXPECT_EQ(config.gtsv_alg, 3);
        expect_invalid_value("gtsv_interleaved_batch", "--gtsv_alg", "4");
        parse({"-f", "gpsv_interleaved_batch", "--gpsv_alg", "1"});
        EXPECT_EQ(config.gpsv_alg, 1);
        expect_invalid_value("gpsv_interleaved_batch", "--gpsv_alg", "2");
    }

    TEST_P(bench_arguments, spmv_rejects_unsupported_graph_capture)
    {
        for(const char* function : {"csrmv", "coomv", "sellmv"})
        {
            SCOPED_TRACE(function);
            parse({"-f", function});
            EXPECT_FALSE(config.graph_test);
            expect_unsupported(function, "--graph_test", "0");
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
        const routine_option scalars[] = {{"csrmv", "--alpha"},
                                          {"csrmv", "--beta"},
                                          {"csrmv", "--alphai"},
                                          {"csrmv", "--betai"},
                                          {"csr2csr_compress", "--tol"},
                                          {"csr2csr_compress", "--toli"},
                                          {"csrilu02", "--boostval"},
                                          {"csrilu02", "--boostvali"}};
        for(const auto& [function, option] : scalars)
        {
            SCOPED_TRACE(option);
            EXPECT_THROW(parse({"-f", function, option, "1e99", "-r", "c"}), std::invalid_argument);
            EXPECT_THROW(parse({"-f", function, "-r", "c", option, "-1e-60"}),
                         std::invalid_argument);
            parse({"-f", function, option, "1e99", "-r", "z"});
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
        EXPECT_THROW(parse({"-f", "csrmv", "--beta=-1e-60"}), std::invalid_argument);
        EXPECT_THROW(parse({"-r", "d", "--alpha", "1e-999"}), std::invalid_argument);
        expect_invalid_value("csrilu02", "--boosttol", "-1e-999");
        expect_invalid_value("roti", "--c", "1e99");
        expect_invalid_value("roti", "--s", "1e-60");
        expect_invalid_value(unregistered, "--threshold", "1e99");
        expect_invalid_value(unregistered, "--percentage", "1e-60");
        EXPECT_THROW(parse({"--alpha", "+-1"}), std::invalid_argument);

        parse({"-f", "csrmv", "--alpha", "+0.1", "--beta", "1e-45"});
        EXPECT_EQ(config.get_alpha<float>(), 0.1f);
        EXPECT_EQ(config.get_beta<float>(), std::numeric_limits<float>::denorm_min());
        parse({"-f", "csrilu02", "--boosttol", "1e99"});
        EXPECT_EQ(config.boosttol, 1e99);
        parse({"-f", "csrmv", "--alpha", "1e99", "--beta", "5e-324", "-r", "d"});
        EXPECT_EQ(config.get_alpha<double>(), 1e99);
        EXPECT_EQ(config.get_beta<double>(), std::numeric_limits<double>::denorm_min());
        parse({"-f", "csrmv", "--alpha", "0e-999", "--beta", "-0.0"});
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
                EXPECT_THROW(parse({"-f", "csrmv", option, number, "--compute_type", "i32_r"}),
                             std::invalid_argument);
            }
        }
        parse({"-f",
               "csrmv",
               "--compute_type",
               "i32_r",
               "--alpha",
               "-2147483648",
               "--beta",
               "2147483647"});
        EXPECT_EQ(config.get_alpha<int32_t>(), std::numeric_limits<int32_t>::min());
        EXPECT_EQ(config.get_beta<int32_t>(), std::numeric_limits<int32_t>::max());
        parse({"-f", "csrmv", "--compute_type", "i32_r", "--alpha=20.0e-1", "--beta", "-.1e3"});
        EXPECT_EQ(config.get_alpha<int32_t>(), 2);
        EXPECT_EQ(config.get_beta<int32_t>(), -100);
    }

    TEST_P(bench_arguments, symbolic_errors_precede_help_and_numeric_errors)
    {
        for(const auto& [function, option, value] :
            {std::make_tuple("csrmm", "--precision", "Q"),
             std::make_tuple("csrmv", "--indextype", "Q"),
             std::make_tuple("csrmv", "--index_type_I", "i23"),
             std::make_tuple("csrmv", "--x_type", "f23_r"),
             std::make_tuple("csrmm", "--compute_type", "f23_r"),
             std::make_tuple("csrmm", "--transposeB", "Z"),
             std::make_tuple("bsrsv2", "--diag", "Z"),
             std::make_tuple("bsrsv2", "--uplo", "Z"),
             std::make_tuple("bsrsv2", "--solve_policy", "Z")})
        {
            SCOPED_TRACE(option);
            for(const char* size : {"-1", "bad"})
            {
                try
                {
                    parse({"-m", size, "--help", "-f", function, option, value});
                    FAIL() << "Help must not hide invalid symbolic values";
                }
                catch(const std::invalid_argument& error)
                {
                    EXPECT_NE(std::string(error.what()).find(option), std::string::npos);
                }
            }
        }
    }

    TEST_P(bench_arguments, invalid_values)
    {
        expect_invalid_value("csrmv", "--index_type_I", "u16");
        EXPECT_THROW(parse({"-f", "csrmv", "--index_type_J", "i64", "--index_type_I", "i32"}),
                     std::invalid_argument);
        expect_invalid_value("csrmv", "--x_type", "bad");
        expect_invalid_value("csrmm", "--b_type", "bad");
        expect_invalid_value("csrmm", "--c_type", "bad");
        expect_invalid_value("sddmm_csr", "--graph_test", "2");
        expect_invalid_value("csrmv", "--call_preprocess", "-1");
        EXPECT_THROW(parse({"--timing", "0"}), std::invalid_argument);
        EXPECT_THROW(parse({"--timing", "1"}), std::invalid_argument);
        EXPECT_THROW(parse({"--timing=0"}), std::invalid_argument);
        expect_invalid_value("csrilu02", "--numericboost", "2");
        expect_invalid_value("sellmv", "--slice_size", "0");
    }

    TEST_P(bench_arguments, duplicate_options_cannot_overwrite_earlier_values)
    {
        EXPECT_THROW(parse({"-f", "csrmv", "--transposeA", "Z", "--transposeA", "N"}),
                     std::invalid_argument);
        EXPECT_THROW(parse({"-f", "csrmm", "--sizek", "-1", "-k", "10"}), std::invalid_argument);
        EXPECT_EQ(config.K, -1);
        EXPECT_THROW(parse({"-f", "csrmm", "-k=10", "--sizek=10"}), std::invalid_argument);
        EXPECT_THROW(parse({"--alpha=1e99", "--alpha", "1"}), std::invalid_argument);
        EXPECT_THROW(parse({"-r", "s", "--precision=d"}), std::invalid_argument);
        EXPECT_THROW(parse_global({"--format", "-1", "--formatA", "1"}), std::invalid_argument);
        EXPECT_THROW(parse_global({"--formatA=1", "--format=2"}), std::invalid_argument);
        try
        {
            parse_global({"--format", "1", "--formatA", "-1"});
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
            parse_global({option, "1", "--formatB", "3"});
            EXPECT_EQ(config.formatA, HIPSPARSE_FORMAT_CSR);
            EXPECT_EQ(config.formatB, HIPSPARSE_FORMAT_COO);
            try
            {
                parse_global({option + "=-1"});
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

    TEST_P(bench_arguments, invalid_text_lists_supported_choices)
    {
        expect_invalid_value("csrmm", "--verify", "true", "0 or 1");
        expect_invalid_value("csrmm", "-v", "false", "0 or 1");
        expect_invalid_value("csrmv", "--transposeA", "NT", "N, T, C");
        expect_invalid_value("bsrmm", "--transposeA", "Z", "N for bsrmm");
        expect_invalid_value("sddmm_csr", "--transposeB", "CT", "N or T for sddmm_csr");
        expect_invalid_value("csrsv", "--diag", "unit", "N, U");
        expect_invalid_value("csrsv", "--uplo", "lower", "L, U");
        expect_invalid_value("bsrsv2", "--solve_policy", "level", "N, L");
        expect_invalid_value("csrmm", "-r", "single", "s, d, c, z");
        expect_invalid_value("roti", "--precision", "complex", "s, d for roti");
        expect_invalid_value("roti", "--compute_type", "fp32", "f32_r, f64_r or auto");
        expect_invalid_value("axpyi", "--indextype", "int32", "s for axpyi");
        expect_invalid_value("csrmv", "--indextype", "int32", "s, d, m");
        expect_invalid_value("csrmv", "--index_type_I", "int32", "i32, i64 or auto");
        expect_invalid_value("csrmm", "--iters", "ten", "an integer");
        expect_invalid_value("csrmm", "--alpha", "NaN", "a finite number");
    }

    TEST_P(bench_arguments, invalid_enums_and_flags)
    {
        expect_invalid_value("csrmm", "--transposeB", "Z");
        expect_invalid_value("csrsv", "--diag", "Z");
        expect_invalid_value("csrsv", "--uplo", "Z");
        expect_invalid_value("bsrsv2", "--solve_policy", "Z");
        expect_invalid_value("csrmv", "--precision", "Z");
        expect_invalid_value("csrmv", "--indextype", "Z");

        const routine_option flags[] = {{"csrmv", "--indexbaseA"},
                                        {"csrgeam", "--indexbaseB"},
                                        {"csrgeam", "--indexbaseC"},
                                        {unregistered, "--indexbaseD"},
                                        {"csr2csc", "--action"},
                                        {"bsrmm", "--dirA"},
                                        {"dense2csr", "--orderA"},
                                        {"csrmm", "--orderB"},
                                        {"csrmm", "--orderC"},
                                        {"csrilu02", "--numericboost"},
                                        {unregistered, "--permute"},
                                        {"axpyi", "--verify"},
                                        {"sddmm_csr", "--graph_test"},
                                        {"csrmm", "--call_preprocess"}};
        for(const auto& [function, option] : flags)
        {
            expect_invalid_value(function, option, "2");
            expect_invalid_value(function, option, "-1");
            expect_invalid_value(function, option, "yes", "0 or 1");
        }
        const routine_option enums[] = {{"csr2hyb", "--hybpart"},
                                        {unregistered, "--format"},
                                        {unregistered, "--formatA"},
                                        {unregistered, "--formatB"},
                                        {unregistered, "--csr2csc_alg"},
                                        {"dense2csr", "--dense2sparse_alg"},
                                        {"csr2dense", "--sparse2dense_alg"},
                                        {"sddmm_csr", "--sddmm_alg"},
                                        {unregistered, "--spgemm_alg"},
                                        {"csrmm", "--spmm_alg"},
                                        {"csrmv", "--spmv_alg"},
                                        {"csrsm", "--spsm_alg"},
                                        {"csrsv", "--spsv_alg"},
                                        {"gtsv_interleaved_batch", "--gtsv_alg"},
                                        {"gpsv_interleaved_batch", "--gpsv_alg"}};
        for(const auto& [function, option] : enums)
        {
            expect_invalid_value(function, option, "99");
            expect_invalid_value(function, option, "-1");
            expect_invalid_value(function, option, "default");
        }
        expect_invalid_value("csrmm", "--spmm_alg", "7");
        expect_invalid_value("csrmv", "--spmv_alg", "1");
        expect_invalid_value("coomm", "--spmm_alg", "4");
    }

    TEST_P(bench_arguments, invalid_sizes_and_ranges)
    {
        expect_invalid_value("csrmm", "--sizem", "-1");
        expect_invalid_value("csrmm", "--sizen", "-1");
        expect_invalid_value("csrmm", "--sizek", "-1");
        expect_invalid_value("axpyi", "--sizennz", "-1");
        expect_invalid_value("csr2hyb", "--ell_width", "-1");
        expect_invalid_value("axpyi", "--device", "-1");
        expect_invalid_value(unregistered, "--threshold", "-1");
        expect_invalid_value(unregistered, "--percentage", "-1");
        expect_invalid_value("csrilu02", "--boosttol", "-1");

        const routine_option positive[] = {{"bsrmm", "--blockdim"},
                                           {"gebsr2gebsr", "--row-blockdimA"},
                                           {"gebsr2gebsr", "--col-blockdimA"},
                                           {"gebsr2gebsr", "--row-blockdimB"},
                                           {"gebsr2gebsr", "--col-blockdimB"},
                                           {unregistered, "--lda"},
                                           {unregistered, "--ldb"},
                                           {unregistered, "--ldc"},
                                           {"gtsv2", "--ld_multiplier_A"},
                                           {"csrmm", "--ld_multiplier_B"},
                                           {"csrmm", "--ld_multiplier_C"},
                                           {"gtsv2_strided_batch", "--batch_count"},
                                           {"sellmv", "--slice_size"},
                                           {"axpyi", "--iters"}};
        for(const auto& [function, option] : positive)
        {
            expect_invalid_value(function, option, "0");
            expect_invalid_value(function, option, "-1");
        }
        expect_invalid_value(unregistered, "--percentage", "100.1");
        EXPECT_THROW(parse({"-f", "axpyi", "-n", "2", "-z", "3"}), std::invalid_argument);
        EXPECT_THROW(parse({"-f", "csrmv", "--file", std::string(sizeof(config.filename), 'x')}),
                     std::invalid_argument);
        EXPECT_THROW(parse({"--function", std::string(sizeof(config.function), 'x')}),
                     std::invalid_argument);
    }

    TEST_P(bench_arguments, missing_value_before_short_option_with_equals)
    {
        for(const std::string option : {"--file", "--alpha"})
        {
            try
            {
                parse({"-f", "csrmm", option, "-i=1"});
                FAIL() << "Expected a missing value for " << option;
            }
            catch(const std::invalid_argument& error)
            {
                EXPECT_EQ(std::string(error.what()), "Missing value for " + option);
            }
        }

        parse({"-f", "csrmm", "--file=-i=1", "-i=2"});
        EXPECT_STREQ(config.filename, "-i=1");
        EXPECT_EQ(config.iters, 2);
    }

    TEST_P(bench_arguments, malformed_values_and_unknown_options)
    {
        EXPECT_THROW(parse({"-f", "csrmv", "--transposeA", "Transpose"}), std::invalid_argument);
        EXPECT_THROW(parse({"-f", "csrmv", "--transposeA="}), std::invalid_argument);
        EXPECT_THROW(parse({"-f", "csrmm", "--transposeB"}), std::invalid_argument);
        EXPECT_THROW(parse({"-f", "csrmv", "--transopseA", "N"}), std::invalid_argument);
        EXPECT_THROW(parse({"-f", "csrmv", "--file", "--verify", "1"}), std::invalid_argument);
        EXPECT_THROW(parse({"-f", "csrmv", "--file", "-v"}), std::invalid_argument);
        EXPECT_THROW(parse({"-f", "csrmv", "--file="}), std::invalid_argument);
        EXPECT_THROW(parse({"--function="}), std::invalid_argument);
        EXPECT_THROW(parse({"-f", "csrmv", "-m", "12rows"}), std::invalid_argument);
        EXPECT_THROW(parse({"-f", "csrmm", "--sizek=1.5"}), std::invalid_argument);
        EXPECT_THROW(parse({"--sizennz", "4294967296"}), std::invalid_argument);
        EXPECT_THROW(parse({"--alpha", "2.5x"}), std::invalid_argument);
        expect_invalid_value(unregistered, "--percentage", "nan");
        expect_invalid_value("csrilu02", "--boosttol", "1e999");
    }

    TEST_P(bench_arguments, valid_boundaries_and_enum_mappings)
    {
        parse({"--function=csrmv",
               "-m",
               "0",
               "-n",
               "0",
               "--transposeA=T",
               "--alpha=-1.5",
               "--beta",
               "-.5",
               "--iters=1",
               "--spmv_alg=2"});
        EXPECT_EQ(config.M, 0);
        EXPECT_EQ(config.N, 0);
        EXPECT_EQ(config.transA, HIPSPARSE_OPERATION_TRANSPOSE);
        EXPECT_EQ(config.alpha, -1.5);
        EXPECT_EQ(config.beta, -0.5);
        EXPECT_EQ(config.iters, 1);
        EXPECT_EQ(config.spmv_alg, 2);

        parse({"-f", "axpyi", "-n", "0", "-z", "0"});
        EXPECT_EQ(config.nnz, 0);

        parse({"-f",
               "sddmm_csr",
               "-k",
               "0",
               "--transposeB",
               "T",
               "--orderA",
               "0",
               "--orderB",
               "1",
               "--indexbaseC=1"});
        EXPECT_EQ(config.K, 0);
        EXPECT_EQ(config.transB, HIPSPARSE_OPERATION_TRANSPOSE);
        EXPECT_EQ(config.orderA, HIPSPARSE_ORDER_ROW);
        EXPECT_EQ(config.orderB, HIPSPARSE_ORDER_COL);
        EXPECT_EQ(config.baseC, HIPSPARSE_INDEX_BASE_ONE);

        parse({"-f", "csrmm", "--transposeB", "C"});
        EXPECT_EQ(config.transB, HIPSPARSE_OPERATION_CONJUGATE_TRANSPOSE);

        parse({"-f", "bsrsv2", "--dirA", "1", "--diag", "U", "--uplo", "U", "--solve_policy", "L"});
        EXPECT_EQ(config.dirA, HIPSPARSE_DIRECTION_COLUMN);
        EXPECT_EQ(config.diag_type, HIPSPARSE_DIAG_TYPE_UNIT);
        EXPECT_EQ(config.fill_mode, HIPSPARSE_FILL_MODE_UPPER);
        EXPECT_EQ(config.solve_policy, HIPSPARSE_SOLVE_POLICY_USE_LEVEL);

        parse({"-f", "csr2csc", "--action", "0"});
        EXPECT_EQ(config.action, HIPSPARSE_ACTION_NUMERIC);
        parse({"-f", "csr2hyb", "--hybpart", "1", "--ell_width", "-33"});
        EXPECT_EQ(config.part, HIPSPARSE_HYB_PARTITION_USER);
        EXPECT_EQ(config.ell_width, -33);
        parse_global({"--percentage", "100"});
        EXPECT_EQ(config.percentage, 100);
#if !defined(CUDART_VERSION)
        parse({"-f", "csrmm", "--spmm_alg=12"});
        EXPECT_EQ(config.spmm_alg, HIPSPARSE_SPMM_CSR_ALG3);
        parse_global({"--formatA=7"});
        EXPECT_EQ(config.formatA, HIPSPARSE_FORMAT_BSR);
        parse({"-f", "csrmv", "--spmv_alg=7"});
        EXPECT_EQ(config.spmv_alg, HIPSPARSE_SPMV_CSR_ALG3);
#endif
    }

    INSTANTIATE_TEST_SUITE_P(pre_checkin, bench_arguments, testing::Values(0));
}
