/*! \file */
/* ************************************************************************
* Copyright (C) 2024-2026 Advanced Micro Devices, Inc. All rights Reserved.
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

#include "hipsparse_arguments_config.hpp"
#include "hipsparse_bench_cmdlines.hpp"
#include "hipsparse_routine.hpp"
#include "hipsparse_routine_parameters.hpp"
#include "utility.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <string_view>
#include <utility>

namespace
{
    using option_names = std::set<std::string_view>;

    option_names supported_options(const hipsparse_parameters::routine& routine)
    {
        option_names names{"function", "help", "device", "iters", "verify"};
        for(const auto& type : routine.types)
            names.insert(type.option);
        for(const auto& field : routine.fields)
            names.insert(field.option);
        return names;
    }

    const auto& registered_options()
    {
        // Adding a benchmark without its matching parameter definition must fail to build.
#define HIPSPARSE_DO_ROUTINE(name) {#name, supported_options(hipsparse_parameters::name)},
        static const std::map<std::string_view, option_names> options{HIPSPARSE_FOREACH_ROUTINE};
#undef HIPSPARSE_DO_ROUTINE
        return options;
    }

    const option_names* routine_options(const std::string& function)
    {
        if(function.empty())
            return nullptr;

        const auto& options = registered_options();
        const auto  found   = options.find(function);
        if(found == options.end())
        {
            std::ostringstream message;
            message << "Invalid value for --function: '" << function << "'. Valid functions:";
            for(const auto& entry : options)
                message << "\n  - " << entry.first;
            throw std::invalid_argument(message.str());
        }
        return &found->second;
    }

    void validate_options(const std::string&   function,
                          const option_names&  options,
                          const variables_map& vm)
    {
        for(const auto& [name, option] : vm)
        {
            if(options.count(name))
                continue;

            std::ostringstream message;
            message << "Option " << option.name << " is not supported for " << function << ".";
            if(name.rfind("order", 0) == 0)
            {
                const char* separator = "\nSupported matrix order parameters: ";
                for(auto supported : options)
                {
                    if(supported.rfind("order", 0) == 0)
                    {
                        message << separator << "--" << supported;
                        separator = ", ";
                    }
                }
            }
            message << "\nRun hipsparse-bench -f " << function << " --help for supported options.";
            throw std::invalid_argument(message.str());
        }
    }

    template <typename T>
    [[noreturn]] void invalid_value(const char* name, T value, const std::string& expected)
    {
        std::ostringstream message;
        message << "Invalid value for --" << name << ": '" << value << "' (expected " << expected
                << ")";
        throw std::invalid_argument(message.str());
    }

    template <typename T>
    void check_nonnegative(const char* name, T value)
    {
        if(value < 0)
            invalid_value(name, value, "a non-negative value");
    }

    void check_positive(const char* name, int value)
    {
        if(value < 1)
            invalid_value(name, value, "a positive integer");
    }

    bool is_int32_scalar(const std::string& text, double value)
    {
        if(value == 0)
            return true;
        if(value < std::numeric_limits<int32_t>::min()
           || value > std::numeric_limits<int32_t>::max() || std::trunc(value) != value)
            return false;

        // A fraction such as 1.00000000000000001 can already have rounded to an integer
        // in double. Check that the last nonzero digit precedes the shifted decimal point.
        const auto e        = text.find_first_of("eE");
        const int  exponent = e == std::string::npos ? 0 : std::stoi(text.substr(e + 1));
        auto       digits   = text.substr(0, e);
        const auto point    = digits.find('.');
        if(point != std::string::npos)
            digits.erase(point, 1);
        const int64_t decimal = point == std::string::npos ? digits.size() : point;
        return static_cast<int64_t>(digits.find_last_not_of('0')) < decimal + exponent;
    }

    template <size_t N>
    void copy_option(const char* name, const std::string& value, char (&dest)[N])
    {
        if(value.size() >= N)
            invalid_value(name, value, "at most " + std::to_string(N - 1) + " bytes");
        std::memcpy(dest, value.c_str(), value.size() + 1);
    }

    // CLI codes need not match the underlying hipSPARSE enum values.
    template <typename Enum>
    Enum parse_code(const parsed_option&                         input,
                    char                                         value,
                    std::initializer_list<std::pair<char, Enum>> options,
                    const char*                                  supported = nullptr)
    {
        std::string expected;
        for(const auto& [code, option] : options)
        {
            if(!input.conversion_error && value == code)
                return option;
            if(!expected.empty())
                expected += ", ";
            expected += code;
        }
        input.reject(supported ? supported : expected);
    }

    hipsparseOperation_t parse_operation(const parsed_option& input,
                                         char                 value,
                                         const std::string&   routine,
                                         bool                 operand_a)
    {
        // Apply the routine's restrictions even when the token isn't a single letter.
        if(routine == "csrgemm"
           || (operand_a && (routine == "sellmv" || routine == "bsrmm" || routine == "gemvi")))
        {
            if(input.conversion_error || value != 'N')
                input.reject("N for " + routine);
        }
        else if(routine.rfind("sddmm_", 0) == 0 || routine == "bsrsm2"
                || (operand_a && routine == "bsrsv2") || (!operand_a && routine == "bsrmm"))
        {
            if(input.conversion_error || (value != 'N' && value != 'T'))
                input.reject("N or T for " + routine);
        }
        return parse_code<hipsparseOperation_t>(input,
                                                value,
                                                {{'N', HIPSPARSE_OPERATION_NON_TRANSPOSE},
                                                 {'T', HIPSPARSE_OPERATION_TRANSPOSE},
                                                 {'C', HIPSPARSE_OPERATION_CONJUGATE_TRANSPOSE}});
    }

    // Validate integer IDs before casting. Some enum sets have holes and vary by toolkit.
    template <typename Enum>
    Enum parse_enum(const parsed_option& input, int value, const std::vector<int>& choices)
    {
        if(input.conversion_error
           || std::find(choices.begin(), choices.end(), value) == choices.end())
        {
            std::string expected;
            for(int choice : choices)
            {
                if(!expected.empty())
                    expected += ", ";
                expected += std::to_string(choice);
            }
            input.reject(expected);
        }
        return static_cast<Enum>(value);
    }

    template <typename Enum>
    Enum parse_default_algorithm(const parsed_option& input, int value, Enum default_algorithm)
    {
        if(input.conversion_error || value != static_cast<int>(default_algorithm))
            input.reject(std::to_string(default_algorithm));
        return default_algorithm;
    }

    const std::vector<int> formats = {
        HIPSPARSE_FORMAT_CSR,
#if !defined(CUDART_VERSION) || CUDART_VERSION >= 11021
        HIPSPARSE_FORMAT_CSC,
#endif
        HIPSPARSE_FORMAT_COO,
#if !defined(CUDART_VERSION) || CUDART_VERSION < 12000
        HIPSPARSE_FORMAT_COO_AOS,
#endif
#if !defined(CUDART_VERSION) || CUDART_VERSION >= 11021
        HIPSPARSE_FORMAT_BLOCKED_ELL,
#endif
#if !defined(CUDART_VERSION) || CUDART_VERSION >= 12011
        HIPSPARSE_FORMAT_SLICED_ELL,
#endif
#if !defined(CUDART_VERSION)
        HIPSPARSE_FORMAT_BSR,
#endif
    };

    std::vector<int> spmv_algorithms(const std::string& function = {})
    {
        std::vector<int> ids{spmv_alg_support::get_default_algorithm()};
        const bool       all = function != "coomv" && function != "csrmv" && function != "sellmv";
        if(all || function == "coomv")
        {
#if defined(CUDART_VERSION) && CUDART_VERSION < 11021
            ids.push_back(HIPSPARSE_COOMV_ALG);
#else
            ids.insert(ids.end(), {HIPSPARSE_SPMV_COO_ALG1, HIPSPARSE_SPMV_COO_ALG2});
#endif
        }
        if(all || function == "csrmv")
        {
#if defined(CUDART_VERSION) && CUDART_VERSION < 11021
            ids.insert(ids.end(), {HIPSPARSE_CSRMV_ALG1, HIPSPARSE_CSRMV_ALG2});
#else
            ids.insert(ids.end(), {HIPSPARSE_SPMV_CSR_ALG1, HIPSPARSE_SPMV_CSR_ALG2});
#endif
#if !defined(CUDART_VERSION)
            ids.push_back(HIPSPARSE_SPMV_CSR_ALG3);
#endif
        }
#if !defined(CUDART_VERSION) || CUDART_VERSION >= 12011
        if(all || function == "sellmv")
            ids.push_back(HIPSPARSE_SPMV_SELL_ALG1);
#endif
#if !defined(CUDART_VERSION) || CUDART_VERSION >= 13001
        if(all)
            ids.push_back(HIPSPARSE_SPMV_BSR_ALG1);
#endif
        std::sort(ids.begin(), ids.end());
        return ids;
    }

    std::vector<int> spmm_algorithms(const std::string& function = {})
    {
        std::vector<int> ids{spmm_alg_support::get_default_algorithm()};
        const bool       all = function != "coomm" && function != "csrmm" && function != "cscmm";
        if(all || function == "coomm")
        {
#if defined(CUDART_VERSION) && CUDART_VERSION < 11003
            ids.insert(ids.end(),
                       {HIPSPARSE_COOMM_ALG1, HIPSPARSE_COOMM_ALG2, HIPSPARSE_COOMM_ALG3});
#else
            ids.insert(ids.end(),
                       {HIPSPARSE_SPMM_COO_ALG1,
                        HIPSPARSE_SPMM_COO_ALG2,
                        HIPSPARSE_SPMM_COO_ALG3,
                        HIPSPARSE_SPMM_COO_ALG4});
#endif
        }
        if(all || function == "csrmm" || function == "cscmm")
        {
#if defined(CUDART_VERSION) && CUDART_VERSION < 11003
            ids.push_back(HIPSPARSE_CSRMM_ALG1);
#else
            ids.insert(ids.end(), {HIPSPARSE_SPMM_CSR_ALG1, HIPSPARSE_SPMM_CSR_ALG2});
#endif
#if !defined(CUDART_VERSION) || CUDART_VERSION >= 11021
            ids.push_back(HIPSPARSE_SPMM_CSR_ALG3);
#endif
        }
#if !defined(CUDART_VERSION) || CUDART_VERSION >= 11003
        if(all)
            ids.push_back(HIPSPARSE_SPMM_BLOCKED_ELL_ALG1);
#endif
#if !defined(CUDART_VERSION) || CUDART_VERSION >= 12051
        if(all)
            ids.push_back(HIPSPARSE_SPMM_BSR_ALG1);
#endif
        std::sort(ids.begin(), ids.end());
        return ids;
    }

    const std::vector<int> spgemm_algorithms = {
        HIPSPARSE_SPGEMM_DEFAULT,
#if !defined(CUDART_VERSION) || CUDART_VERSION >= 11031
        HIPSPARSE_SPGEMM_CSR_ALG_DETERMINISTIC,
        HIPSPARSE_SPGEMM_CSR_ALG_NONDETERMINISTIC,
#endif
#if !defined(CUDART_VERSION) || CUDART_VERSION >= 12000
        HIPSPARSE_SPGEMM_ALG1,
        HIPSPARSE_SPGEMM_ALG2,
        HIPSPARSE_SPGEMM_ALG3,
#endif
    };

    template <typename Enum>
    std::string describe_choices(const std::string&      label,
                                 const std::vector<int>& choices,
                                 const char* (*to_string)(Enum))
    {
        std::string result    = label + ": ";
        const char* separator = "";
        for(int id : choices)
        {
            result += separator + std::to_string(id) + " = " + to_string(static_cast<Enum>(id));
            separator = ", ";
        }
        return result;
    }

    hipsparseIndexType_t
        parse_index_type(const char* name, const std::string& value, hipsparseIndexType_t fallback)
    {
        if(value == "auto")
            return fallback;
        for(auto type : {HIPSPARSE_INDEX_32I, HIPSPARSE_INDEX_64I})
            if(value == hipsparse_indextype2string(type))
                return type;
        invalid_value(name, value, "i32, i64 or auto");
    }

    hipDataType parse_data_type(const char*        name,
                                const std::string& value,
                                hipDataType        fallback,
                                const std::string& routine)
    {
        if(value == "auto")
            return fallback;
        for(auto type : {HIP_R_8I,
                         HIP_R_32I,
                         HIP_R_16F,
                         HIP_R_16BF,
                         HIP_R_32F,
                         HIP_R_64F,
                         HIP_C_32F,
                         HIP_C_64F})
            if(value == hipsparse_datatype2string(type))
                return type;

        // Suggest types usable in this operand's role. Dispatch checks the full tuple.
        const auto*            options = routine_options(routine);
        const std::string_view field   = name;
        std::string            choices;
        if(!options || options->count("spmm_alg") || options->count("spmv_alg"))
        {
            const bool input = field == "a_type" || field == "b_type" || field == "x_type";
            choices          = input ? "i8_r, " : "i32_r, ";
        }
        if(field != "compute_type")
            choices += "f16_r, bf16_r, ";
        choices += "f32_r, f64_r";
        if(routine != "roti")
            choices += ", f32_c, f64_c";
        invalid_value(name, value, choices + " or auto");
    }

    bool parse_flag(const parsed_option& input, int value)
    {
        if(input.conversion_error || (value != 0 && value != 1))
            input.reject("0 or 1");
        return value != 0;
    }
}

hipsparse_arguments_config::hipsparse_arguments_config()
{
    this->timing = 1;
}

void hipsparse_arguments_config::set_description(options_description& desc,
                                                 const std::string&   routine)
{
    desc.reject_duplicates();
    const auto* options = routine_options(routine);
    const bool  uniform = options && !options->count("a_type");

    // Keep the options in Arguments declaration order, followed by benchmark-only options.
    // clang-format off
    desc.add_options()
    ("sizem,m",
     value<int>(&this->M)->default_value(128),
     "Specific matrix size testing: sizem is only applicable to SPARSE-2 "
     "& SPARSE-3: the number of rows.")

    ("sizen,n",
     value<int>(&this->N)->default_value(128),
     "Specific matrix/vector size testing: SPARSE-1: the length of the "
     "dense vector. SPARSE-2 & SPARSE-3: the number of columns")

    ("sizek,k",
     value<int>(&this->K)->default_value(128),
     "Specific matrix/vector size testing: SPARSE-3: the number of columns")

    ("sizennz,z",
     value<int>(&this->nnz)->default_value(32),
     "Specific vector size testing, LEVEL-1: the number of non-zero elements "
     "of the sparse vector.")

    ("blockdim",
     value<int>(&this->block_dim)->default_value(2),
     "BSR block dimension (default: 2)")

    ("row-blockdimA",
     value<int>(&this->row_block_dimA)->default_value(2),
     "General BSR row block dimension (default: 2)")

    ("col-blockdimA",
     value<int>(&this->col_block_dimA)->default_value(2),
     "General BSR col block dimension (default: 2)")

    ("row-blockdimB",
     value<int>(&this->row_block_dimB)->default_value(2),
     "General BSR row block dimension (default: 2)")

    ("col-blockdimB",
     value<int>(&this->col_block_dimB)->default_value(2),
     "General BSR col block dimension (default: 2)")

    ("lda",
     value<int>(&this->lda)->default_value(2),
     "Leading dimension (default: 2)")

    ("ldb",
     value<int>(&this->ldb)->default_value(2),
     "Leading dimension (default: 2)")

    ("ldc",
     value<int>(&this->ldc)->default_value(2),
     "Leading dimension (default: 2)")

    ("ld_multiplier_A",
     value<int>(&this->ld_multiplier_A)->default_value(1),
     "Positive multiplier for the leading dimension of A or the GTSV2 RHS stride (default: 1)")

    ("ld_multiplier_B",
     value<int>(&this->ld_multiplier_B)->default_value(1),
     "Positive multiplier for the leading dimension of dense B (default: 1)")

    ("ld_multiplier_C",
     value<int>(&this->ld_multiplier_C)->default_value(1),
     "Positive multiplier for the leading dimension of dense C (default: 1)")

    ("batch_count",
     value<int>(&this->batch_count)->default_value(1),
     "Batch count (default: 1)")

    ("index_type_I",
     value<std::string>(&this->b_index_type_I)->default_value("auto"),
     "Offset or single index type: i32 or i64. Overrides --indextype.")

    ("index_type_J",
     value<std::string>(&this->b_index_type_J)->default_value("auto"),
     "Row/column index type: i32 or i64. Overrides --indextype. Valid I/J: i32/i32, i64/i32, i64/i64.")

    ("a_type",
     value<std::string>(&this->b_a_type)->default_value("auto"),
     "Matrix A storage type. Individual types default to f32_r when --precision is omitted. "
     "Type names: i8_r, i32_r, f16_r, bf16_r, f32_r, f64_r, f32_c, f64_c. Support depends on routine.")

    ("b_type",
     value<std::string>(&this->b_b_type)->default_value("auto"),
     "Matrix B storage type for SpMM and SDDMM. See --a_type.")

    ("c_type",
     value<std::string>(&this->b_c_type)->default_value("auto"),
     "Matrix C storage type for SpMM and SDDMM. See --a_type.")

    ("x_type",
     value<std::string>(&this->b_x_type)->default_value("auto"),
     "Vector X storage type. See --a_type.")

    ("y_type",
     value<std::string>(&this->b_y_type)->default_value("auto"),
     "Vector Y storage type. See --a_type.")

    ("compute_type",
     value<std::string>(&this->b_compute_type)->default_value("auto"),
     uniform ? "Uniform storage, compute and scalar type: f32_r, f64_r, f32_c or f64_c where supported."
             : "Compute and scalar type. See --a_type. Scalars must fit the compute type; "
               "i32_r requires integer values (no truncation).")

    ("alpha",
     value<double>(&this->alpha)->default_value(1.0), "specifies the scalar alpha")

    ("alphai",
     value<double>(&this->alphai)->default_value(0.0), "Imaginary part of alpha")

    ("beta",
     value<double>(&this->beta)->default_value(0.0), "specifies the scalar beta")

    ("betai",
     value<double>(&this->betai)->default_value(0.0), "Imaginary part of beta")

    ("tol",
     value<double>(&this->tol)->default_value(1.0), "Non-negative real part of the compression tolerance")

    ("toli",
     value<double>(&this->toli)->default_value(0.0), "Imaginary part of tol (ignored by compression)")

    ("threshold",
     value<double>(&this->threshold)->default_value(1.0), "specifies the scalar threshold")

    ("percentage",
     value<double>(&this->percentage)->default_value(0.0), "specifies the scalar percentage")

    ("c",
     value<double>(&this->c)->default_value(1.0), "Cosine parameter for roti")

    ("s",
     value<double>(&this->s)->default_value(1.0), "Sine parameter for roti")

    ("transposeA",
     value<char>(&this->b_transA)->default_value('N'),
     routine == "bsrsm2" ? "N = no transpose, T = transpose"
                         : "N = no transpose, T = transpose, C = conjugate transpose")

    ("transposeB",
     value<char>(&this->b_transB)->default_value('N'),
     routine == "bsrsm2" ? "N = no transpose, T = transpose"
                         : "N = no transpose, T = transpose, C = conjugate transpose, (default = N)")

    ("indexbaseA",
     value<int>(&this->b_baseA)->default_value(0),
     "0 = zero-based indexing, 1 = one-based indexing, (default: 0)")

    ("indexbaseB",
     value<int>(&this->b_baseB)->default_value(0),
     "0 = zero-based indexing, 1 = one-based indexing, (default: 0)")

    ("indexbaseC",
     value<int>(&this->b_baseC)->default_value(0),
     "0 = zero-based indexing, 1 = one-based indexing, (default: 0)")

    ("indexbaseD",
     value<int>(&this->b_baseD)->default_value(0),
     "0 = zero-based indexing, 1 = one-based indexing, (default: 0)")

    ("action",
     value<int>(&this->b_action)->default_value(0),
     "0 = HIPSPARSE_ACTION_NUMERIC, 1 = HIPSPARSE_ACTION_SYMBOLIC, (default: 0)")

    ("hybpart",
     value<int>(&this->b_part)->default_value(0),
     "0 = HIPSPARSE_HYB_PARTITION_AUTO, 1 = HIPSPARSE_HYB_PARTITION_USER,\n"
     "2 = HIPSPARSE_HYB_PARTITION_MAX, (default: 0)")

    ("diag",
     value<char>(&this->b_diag)->default_value('N'),
     "N = non-unit diagonal, U = unit diagonal, (default = N)")

    ("uplo",
     value<char>(&this->b_uplo)->default_value('L'),
     "L = lower fill, U = upper fill, (default = L)")

    ("solve_policy",
     value<char>(&this->b_spol)->default_value('N'),
     "N = no level data, L = level data, (default = N)")

    ("dirA",
     value<int>(&this->b_dir)->default_value(HIPSPARSE_DIRECTION_ROW),
     "Indicates whether BSR blocks should be laid out in row-major storage or by column-major storage: row-major storage = 0, column-major storage = 1 (default: 0)")

    ("orderA",
     value<int>(&this->b_orderA)->default_value(HIPSPARSE_ORDER_COL),
     "Indicates whether a dense matrix is laid out in column-major storage: 1, or row-major storage 0 (default: 1)")

    ("orderB",
     value<int>(&this->b_orderB)->default_value(HIPSPARSE_ORDER_COL),
     "Indicates whether a dense matrix is laid out in column-major storage: 1, or row-major storage 0 (default: 1)")

    ("orderC",
     value<int>(&this->b_orderC)->default_value(HIPSPARSE_ORDER_COL),
     "Indicates whether a dense matrix is laid out in column-major storage: 1, or row-major storage 0 (default: 1)")

    ("formatA,format",
     value<int>(&this->b_formatA)->default_value(HIPSPARSE_FORMAT_COO),
     describe_choices("Sparse matrix A format", formats, hipsparse_format2string))

    ("formatB",
     value<int>(&this->b_formatB)->default_value(HIPSPARSE_FORMAT_COO),
     describe_choices("Sparse matrix B format", formats, hipsparse_format2string))

    ("csr2csc_alg",
     value<int>(&this->b_csr2csc_alg)->default_value(csr2csc_alg_support::get_default_algorithm()),
     csr2csc_alg_support::get_description())

    ("dense2sparse_alg",
     value<int>(&this->b_dense2sparse_alg)->default_value(dense2sparse_alg_support::get_default_algorithm()),
     dense2sparse_alg_support::get_description())

    ("sparse2dense_alg",
     value<int>(&this->b_sparse2dense_alg)->default_value(sparse2dense_alg_support::get_default_algorithm()),
     sparse2dense_alg_support::get_description())

    ("sddmm_alg",
     value<int>(&this->b_sddmm_alg)->default_value(sddmm_alg_support::get_default_algorithm()),
     sddmm_alg_support::get_description())

    ("spgemm_alg",
     value<int>(&this->b_spgemm_alg)->default_value(spgemm_alg_support::get_default_algorithm()),
     spgemm_alg_support::get_description())

    ("spmm_alg",
     value<int>(&this->b_spmm_alg)->default_value(spmm_alg_support::get_default_algorithm()),
     describe_choices<hipsparseSpMMAlg_t>("SpMM algorithm", spmm_algorithms(routine), hipsparse_spmmalg2string))

    ("spmv_alg",
     value<int>(&this->b_spmv_alg)->default_value(spmv_alg_support::get_default_algorithm()),
     describe_choices("SpMV algorithm", spmv_algorithms(routine), hipsparse_spmvalg2string))

    ("spsm_alg",
     value<int>(&this->b_spsm_alg)->default_value(spsm_alg_support::get_default_algorithm()),
     spsm_alg_support::get_description())

    ("spsv_alg",
     value<int>(&this->b_spsv_alg)->default_value(spsv_alg_support::get_default_algorithm()),
     spsv_alg_support::get_description())

    ("numericboost",
     value<int>(&this->numericboost)->default_value(0), "Enable numeric boost for ILU (0 or 1)")

    ("boosttol",
     value<double>(&this->boosttol)->default_value(0.0), "Tolerance for numeric boost")

    ("boostval",
     value<double>(&this->boostval)->default_value(0.0), "Real part of the boost value")

    ("boostvali",
     value<double>(&this->boostvali)->default_value(0.0), "Imaginary part of the boost value")

    ("slice_size",
     value<int>(&this->slice_size)->default_value(2),
     "Number of rows per sliced ELL slice for sellmv (must be positive)")

    ("ell_width",
     value<int>(&this->ell_width)->default_value(0),
     "Non-negative ELL width (default 0); requires --hybpart 1 (USER). "
     "csr2hyb also accepts -33 for automatic width")

    ("permute",
     value<int>(&this->permute)->default_value(0),
     "Using permutation vector in coosort, csrsort, cscsort. Do not use vector: 0, Use vector: 1 (default 0)")

#if !defined(CUDART_VERSION)
    ("gtsv_alg",
     value<int>(&this->gtsv_alg)->default_value(0),
     "GTSV algorithm: 0 = default, 1 = Thomas, 2 = LU, 3 = QR")

    ("gpsv_alg",
     value<int>(&this->gpsv_alg)->default_value(0),
     "GPSV algorithm: 0 = default, 1 = QR")
#else
    ("gtsv_alg",
     value<int>(&this->gtsv_alg)->default_value(0),
     "GTSV algorithm: 0 = Thomas, 1 = LU, 2 = QR")

    ("gpsv_alg",
     value<int>(&this->gpsv_alg)->default_value(0),
     "GPSV algorithm: 0 = QR")
#endif

    ("verify,v",
     value<int>(&this->unit_check)->default_value(0),
     "Validate GPU results with CPU? 0 = No, 1 = Yes (default: No)")

    ("iters,i",
     value<int>(&this->iters)->default_value(10),
     "Iterations to run inside timing loop")

    ("graph_test",
     value<int>(&this->b_graph_test)->default_value(0),
     "Test graph capture where supported (0 or 1).")

    ("call_preprocess",
     value<int>(&this->b_call_preprocess)->default_value(1),
     "Call preprocessing (1, default) or skip it (0). For SpMM and SDDMM, 0 is for testing only.")

    ("file",
     value<std::string>(&this->b_filename)->default_value(""),
     "read from file with file extension detection.")

    ("function,f",
     value<std::string>(&function_name)->default_value("axpyi"),
     "SPARSE function to test. Options:\n"
     "  Level1: axpyi, doti, dotci, gthr, gthrz, roti, sctr\n"
     "  Level2: bsrsv2, coomv, csrmv, sellmv, csrsv, cscsv, gemvi, hybmv\n"
     "  Level3: bsrmm, bsrsm2, coomm, cscmm, csrmm, coosm, csrsm, cscsm, gemmi\n"
     "  Sampled dense-dense matrix multiplication: sddmm_coo, sddmm_coo_aos, sddmm_csc, sddmm_csr\n"
     "  Extra: csrgeam, csrgemm\n"
     "  Preconditioner: bsric02, bsrilu02, csric02, csrilu02, gtsv2, gtsv2_nopivot, gtsv2_strided_batch, gtsv_interleaved_batch, gpsv_interleaved_batch\n"
     "  Conversion: bsr2csr, csr2coo, csr2csc, csr2hyb, csr2bsr, csr2gebsr, csr2csr_compress, coo2csr, hyb2csr, csr2dense, csc2dense, coo2dense,\n"
     "              dense2csr, dense2csc, dense2coo, gebsr2csr, gebsr2gebsc, gebsr2gebsr\n")

    ("indextype",
     value<char>(&this->indextype)->default_value('s'),
     options && !options->count("index_type_I") ? "This routine requires 32-bit indices (s)."
     : options && !options->count("index_type_J") ? "Single index type: int32_t (s) or int64_t (d or m)."
     : "Specify index types to be int32_t (s), int64_t (d) or mixed (m). Options: s,d,m")

    ("precision,r",
     value<char>(&this->precision)->default_value('s'),
     std::string("Uniform storage and compute precision: s = single, d = double, c = complex single, "
                 "z = complex double. Support depends on the routine.")
         + (uniform ? "" : "\n  --precision h requests FP16 storage and FP16 compute. No benchmark routine currently supports FP16 compute.\n"
                           "  For mixed precision, omit --precision and set the individual types.")
         + (options ? "" : " Example with FP16 storage and FP32 compute:\n"
                           "  hipsparse-bench -f csrmm --a_type f16_r --b_type f16_r --c_type f16_r --compute_type f32_r"))

    ("device,d",
     value<int>(&this->device_id)->default_value(0),
     "Set default device to be used for subsequent program runs")

    ("help,h", "Use -f <function> --help to show only that routine's options. Specify each option only once, including aliases. "
               "For sweeps, list multiple values after one option.");
    // clang-format on
}

void hipsparse_arguments_config::print_help(const std::string& routine, std::ostream& out)
{
    // Always show the original defaults, even if other options accompanied --help.
    hipsparse_arguments_config defaults;
    options_description        help("bench");
    defaults.set_description(help, routine);
    if(const auto* options = routine_options(routine))
    {
        out << "Usage: hipsparse-bench -f " << routine << " [options]\n\n";
        help.print(out, [&](const std::string& name) {
            return name != "function" && options->count(name);
        });
    }
    else
    {
        option_names used;
        for(const auto& [name, supported] : registered_options())
            used.insert(supported.begin(), supported.end());
        help.print(out, [&](const std::string& name) { return used.count(name); });
        hipsparse_bench_cmdlines::help(out);
    }
}

int hipsparse_arguments_config::parse(int& argc, char**& argv, options_description& desc)
{
    for(int i = 1; i < argc; ++i)
    {
        if(std::strcmp(argv[i], "--timing") == 0 || std::strncmp(argv[i], "--timing=", 9) == 0)
            throw std::invalid_argument("--timing is not configurable; benchmarking always runs");
    }

    variables_map vm;
    store(parse_command_line(argc, argv, desc), vm);
    // Global help has no selected routine, unlike a run with the default function.
    if(vm.count("help") && !vm.count("function"))
        function_name.clear();
    validate_values(vm);
    return vm.count("help") ? -2 : 0;
}

void hipsparse_arguments_config::validate_values(const variables_map& vm)
{
    copy_option("function", function_name, function);
    const auto* options = routine_options(function_name);
    if(options)
        validate_options(function_name, *options, vm);
    copy_option("file", b_filename, filename);

    // A failed conversion leaves the bound value at its default. Check the original
    // token as well so "true" and "2" both get the same choices for --verify.
    const auto input = [&](const char* name) -> const parsed_option& {
        static const parsed_option omitted{};
        const auto                 it = vm.find(name);
        return it == vm.end() ? omitted : it->second;
    };

    // Explicit index types override --indextype independently of argv order.
    const auto& index = input("indextype");
    if(index.conversion_error || (indextype != 's' && indextype != 'd' && indextype != 'm'))
        index.reject(options && !options->count("index_type_I") ? "s for " + function_name
                                                                : "s, d, m");

    index_type_I = parse_index_type("index_type_I",
                                    b_index_type_I,
                                    indextype == 's' ? HIPSPARSE_INDEX_32I : HIPSPARSE_INDEX_64I);
    index_type_J = parse_index_type("index_type_J",
                                    b_index_type_J,
                                    indextype == 'd' ? HIPSPARSE_INDEX_64I : HIPSPARSE_INDEX_32I);

    // COO has only one index type. Preserve the historical use of I for --indextype m.
    if(options && options->count("index_type_I") && !options->count("index_type_J"))
        index_type_J = index_type_I;
    if(index_type_I == HIPSPARSE_INDEX_32I && index_type_J == HIPSPARSE_INDEX_64I)
        throw std::invalid_argument("Unsupported index combination: i32/i64");

    const auto storage = parse_code<hipDataType>(
        input("precision"),
        precision,
        {{'s', HIP_R_32F}, {'d', HIP_R_64F}, {'c', HIP_C_32F}, {'z', HIP_C_64F}, {'h', HIP_R_16F}},
        function_name == "roti" ? "s, d for roti" : "s, d, c, z");

    compute_type = parse_data_type("compute_type", b_compute_type, storage, function_name);
    // A uniform-type routine has no independent storage options. Keep the
    // dispatcher's storage slots in sync when --compute_type is used without -r.
    const auto data_type = options && !options->count("a_type") ? compute_type : storage;
    a_type               = parse_data_type("a_type", b_a_type, data_type, function_name);
    b_type               = parse_data_type("b_type", b_b_type, data_type, function_name);
    c_type               = parse_data_type("c_type", b_c_type, data_type, function_name);
    x_type               = parse_data_type("x_type", b_x_type, data_type, function_name);
    y_type               = parse_data_type("y_type", b_y_type, data_type, function_name);

    if(vm.count("precision")
       && (a_type != storage || b_type != storage || c_type != storage || x_type != storage
           || y_type != storage || compute_type != storage))
        throw std::invalid_argument(
            "--precision sets uniform storage and compute types; "
            "omit --precision and use individual types for mixed precision");

    transA = parse_operation(input("transposeA"), b_transA, function_name, true);
    transB = parse_operation(input("transposeB"), b_transB, function_name, false);

    diag_type = parse_code<hipsparseDiagType_t>(
        input("diag"),
        b_diag,
        {{'N', HIPSPARSE_DIAG_TYPE_NON_UNIT}, {'U', HIPSPARSE_DIAG_TYPE_UNIT}});
    fill_mode = parse_code<hipsparseFillMode_t>(
        input("uplo"),
        b_uplo,
        {{'L', HIPSPARSE_FILL_MODE_LOWER}, {'U', HIPSPARSE_FILL_MODE_UPPER}});
    solve_policy = parse_code<hipsparseSolvePolicy_t>(
        input("solve_policy"),
        b_spol,
        {{'N', HIPSPARSE_SOLVE_POLICY_NO_LEVEL}, {'L', HIPSPARSE_SOLVE_POLICY_USE_LEVEL}});

    baseA  = parse_flag(input("indexbaseA"), b_baseA) ? HIPSPARSE_INDEX_BASE_ONE
                                                      : HIPSPARSE_INDEX_BASE_ZERO;
    baseB  = parse_flag(input("indexbaseB"), b_baseB) ? HIPSPARSE_INDEX_BASE_ONE
                                                      : HIPSPARSE_INDEX_BASE_ZERO;
    baseC  = parse_flag(input("indexbaseC"), b_baseC) ? HIPSPARSE_INDEX_BASE_ONE
                                                      : HIPSPARSE_INDEX_BASE_ZERO;
    baseD  = parse_flag(input("indexbaseD"), b_baseD) ? HIPSPARSE_INDEX_BASE_ONE
                                                      : HIPSPARSE_INDEX_BASE_ZERO;
    action = parse_flag(input("action"), b_action) ? HIPSPARSE_ACTION_SYMBOLIC
                                                   : HIPSPARSE_ACTION_NUMERIC;
    part   = parse_enum<hipsparseHybPartition_t>(
        input("hybpart"),
        b_part,
        {HIPSPARSE_HYB_PARTITION_AUTO, HIPSPARSE_HYB_PARTITION_USER, HIPSPARSE_HYB_PARTITION_MAX});

    dirA = parse_flag(input("dirA"), b_dir) ? HIPSPARSE_DIRECTION_COLUMN : HIPSPARSE_DIRECTION_ROW;
    orderA  = parse_flag(input("orderA"), b_orderA) ? HIPSPARSE_ORDER_COL : HIPSPARSE_ORDER_ROW;
    orderB  = parse_flag(input("orderB"), b_orderB) ? HIPSPARSE_ORDER_COL : HIPSPARSE_ORDER_ROW;
    orderC  = parse_flag(input("orderC"), b_orderC) ? HIPSPARSE_ORDER_COL : HIPSPARSE_ORDER_ROW;
    formatA = parse_enum<hipsparseFormat_t>(input("formatA"), b_formatA, formats);
    formatB = parse_enum<hipsparseFormat_t>(input("formatB"), b_formatB, formats);

    csr2csc_alg = parse_enum<hipsparseCsr2CscAlg_t>(
        input("csr2csc_alg"), b_csr2csc_alg, csr2csc_alg_support::get_supported_algorithms());
    dense2sparse_alg = parse_default_algorithm(input("dense2sparse_alg"),
                                               b_dense2sparse_alg,
                                               dense2sparse_alg_support::get_default_algorithm());
    sparse2dense_alg = parse_default_algorithm(input("sparse2dense_alg"),
                                               b_sparse2dense_alg,
                                               sparse2dense_alg_support::get_default_algorithm());
    sddmm_alg        = parse_default_algorithm(
        input("sddmm_alg"), b_sddmm_alg, sddmm_alg_support::get_default_algorithm());
    spgemm_alg
        = parse_enum<hipsparseSpGEMMAlg_t>(input("spgemm_alg"), b_spgemm_alg, spgemm_algorithms);
    spmm_alg = parse_enum<hipsparseSpMMAlg_t>(
        input("spmm_alg"), b_spmm_alg, spmm_algorithms(function_name));
    spmv_alg = parse_enum<hipsparseSpMVAlg_t>(
        input("spmv_alg"), b_spmv_alg, spmv_algorithms(function_name));
    spsm_alg = parse_default_algorithm(
        input("spsm_alg"), b_spsm_alg, spsm_alg_support::get_default_algorithm());
    spsv_alg = parse_default_algorithm(
        input("spsv_alg"), b_spsv_alg, spsv_alg_support::get_default_algorithm());

    parse_enum<int>(input("gtsv_alg"), gtsv_alg, {0, 1, 2, 3});
    parse_flag(input("gpsv_alg"), gpsv_alg);
    parse_flag(input("numericboost"), numericboost);
    parse_flag(input("permute"), permute);
    parse_flag(input("verify"), unit_check);
    graph_test      = parse_flag(input("graph_test"), b_graph_test);
    call_preprocess = parse_flag(input("call_preprocess"), b_call_preprocess);

    // Help still requires well-formed arguments, but not runnable dimensions or scalar ranges.
    notify(vm);
    if(vm.count("help"))
        return;

    check_nonnegative("sizem", M);
    check_nonnegative("sizen", N);
    check_nonnegative("sizek", K);
    check_nonnegative("sizennz", nnz);
    check_positive("blockdim", block_dim);
    check_positive("row-blockdimA", row_block_dimA);
    check_positive("col-blockdimA", col_block_dimA);
    check_positive("row-blockdimB", row_block_dimB);
    check_positive("col-blockdimB", col_block_dimB);
    check_positive("lda", lda);
    check_positive("ldb", ldb);
    check_positive("ldc", ldc);
    check_positive("ld_multiplier_A", ld_multiplier_A);
    check_positive("ld_multiplier_B", ld_multiplier_B);
    check_positive("ld_multiplier_C", ld_multiplier_C);
    check_positive("batch_count", batch_count);

    // The host drivers initialize the boundary diagonals before calling the solver.
    if((function_name == "gtsv2" || function_name == "gtsv2_nopivot"
        || function_name == "gtsv2_strided_batch" || function_name == "gtsv_interleaved_batch")
       && M < 2)
        invalid_value("sizem", M, "at least 2 for " + function_name);
    if(function_name == "gpsv_interleaved_batch" && M < 3)
        invalid_value("sizem", M, "at least 3 for " + function_name);

    // The host solvers use int indices. Check the stride before multiplying by the count.
    if((function_name == "gtsv_interleaved_batch" || function_name == "gpsv_interleaved_batch")
       && static_cast<int64_t>(M) * batch_count > std::numeric_limits<int>::max())
        throw std::invalid_argument(function_name
                                    + " requires --sizem * --batch_count to fit in an int");
    if(function_name == "gtsv2" || function_name == "gtsv2_nopivot"
       || function_name == "gtsv2_strided_batch")
    {
        const bool    batched = function_name == "gtsv2_strided_batch";
        const int64_t stride  = static_cast<int64_t>(M) * ld_multiplier_A;
        if(stride > std::numeric_limits<int>::max())
            throw std::invalid_argument(function_name
                                        + " requires --sizem * --ld_multiplier_A to fit in an int");
        if(stride * (batched ? batch_count : N) > std::numeric_limits<int>::max())
            throw std::invalid_argument(function_name + " requires --sizem * --ld_multiplier_A * "
                                        + (batched ? "--batch_count" : "--sizen")
                                        + " to fit in an int");
    }

    // A file supplies the sparse matrix dimensions, but not SpMM's dense column count.
    const bool generated = b_filename.empty() || b_filename == "*";
    if(!generated && options && (options->count("spmm_alg") || options->count("spmv_alg")))
    {
        for(const char* dimension : {"sizem", options->count("spmm_alg") ? "sizek" : "sizen"})
        {
            if(vm.count(dimension))
                throw std::invalid_argument("Option " + input(dimension).name
                                            + " conflicts with --file for " + function_name
                                            + ": matrix dimensions come from the file");
        }
    }
    if(generated && M != N && options && (options->count("spsv_alg") || options->count("spsm_alg")))
        throw std::invalid_argument(function_name
                                    + " requires a square matrix (--sizem == --sizen)");

    if(nnz > N && options && options->count("sizennz"))
        invalid_value("sizennz", nnz, "at most --sizen for " + function_name);

    // All inputs are finite doubles. Check narrowing only after resolving the compute type.
    const auto check_scalar = [&](const char* name, double scalar) {
        const auto option = vm.find(name);
        if(option == vm.end())
            return;
        const auto& text = option->second.text;
        if(compute_type == HIP_R_32F || compute_type == HIP_C_32F)
        {
            if(std::abs(scalar) > std::numeric_limits<float>::max())
                invalid_value(name, text, "a value within the FP32 range");
            if(scalar != 0 && static_cast<float>(scalar) == 0)
                invalid_value(
                    name, text, "zero or a value that does not underflow to zero in FP32");
        }
        else if(compute_type == HIP_R_32I && !is_int32_scalar(text, scalar))
            invalid_value(name, text, "an integer in [-2147483648, 2147483647] for i32_r compute");
    };
    check_scalar("alpha", alpha);
    check_scalar("alphai", alphai);
    check_scalar("beta", beta);
    check_scalar("betai", betai);
    check_scalar("tol", tol);
    check_scalar("toli", toli);
    if(compute_type != HIP_C_32F && compute_type != HIP_C_64F)
    {
        if(alphai != 0)
            invalid_value("alphai", alphai, "zero for a real compute type");
        if(betai != 0)
            invalid_value("betai", betai, "zero for a real compute type");
        if(toli != 0)
            invalid_value("toli", toli, "zero for a real compute type");
        if(boostvali != 0)
            invalid_value("boostvali", boostvali, "zero for a real compute type");
    }
    check_scalar("threshold", threshold);
    check_scalar("percentage", percentage);
    check_scalar("c", c);
    check_scalar("s", s);
    check_nonnegative("tol", tol);
    check_nonnegative("threshold", threshold);
    if(percentage < 0 || percentage > 100)
        invalid_value("percentage", percentage, "a value from 0 to 100");

    // boosttol is always passed to the backend as a double.
    check_nonnegative("boosttol", boosttol);
    check_scalar("boostval", boostval);
    check_scalar("boostvali", boostvali);
    // BSR ILU divides by the boosted diagonal without a second pivot check.
    if(function_name == "bsrilu02" && numericboost && boostval == 0 && boostvali == 0)
        invalid_value("boostval", boostval, "a nonzero boost for bsrilu02 with --numericboost 1");
    check_positive("slice_size", slice_size);
    if(generated && function_name == "sellmv" && slice_size > M)
        invalid_value("slice_size", slice_size, "at most --sizem for sellmv");
    if(function_name != "csr2hyb" || ell_width != -33)
        check_nonnegative("ell_width", ell_width);
    if((function_name == "hybmv" || function_name == "csr2hyb") && vm.count("ell_width")
       && part != HIPSPARSE_HYB_PARTITION_USER)
        throw std::invalid_argument("--ell_width requires --hybpart 1 (USER) for " + function_name);
    // For generated CSR inputs the dimensions alone determine the USER width limit.
    if(generated && function_name == "csr2hyb" && part == HIPSPARSE_HYB_PARTITION_USER && M > 0
       && N > 0 && ell_width != -33)
    {
        const auto limit = hyb_width_limit(M, generated_csr_nnz(M, N));
        if(ell_width > limit)
            throw std::invalid_argument("csr2hyb: --ell_width " + std::to_string(ell_width)
                                        + " exceeds the ELL width limit of "
                                        + std::to_string(limit));
    }
    check_positive("iters", iters);
    check_nonnegative("device", device_id);
}
