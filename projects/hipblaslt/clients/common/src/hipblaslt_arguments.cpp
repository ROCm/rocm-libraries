/*******************************************************************************
 *
 * MIT License
 *
 * Copyright (C) 2022-2026 Advanced Micro Devices, Inc.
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

#include "hipblaslt_arguments.hpp"
#include "datatype_interface.hpp"
#include "hipblaslt/client/MatmulProblem.hpp"
#include "hipblaslt_bench_options.hpp"
#include "hipblaslt_datatype2string.hpp"
#include "solution_uid.hpp"
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <hipblaslt_benchmark/benchmark_stats.hpp>
#include <iomanip>
#include <istream>
#include <limits>
#include <ostream>
#include <regex>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>

void hipblaslt_bench_options::apply_to(Arguments& arg)
{
    if(arg.uniform_summation_order < 0)
        arg.uniform_summation_order = uniform_summation_order();
    if(arg.fast_accum < 0)
        arg.fast_accum = fast_accum();

    if(verify_strict() || post_bench_verify_iters() > 0)
    {
        arg.norm_check     = 1;
        arg.allclose_check = 1;
    }
    // Let the benchmark collect every failure before choosing its strict exit code.
    if(verify_strict())
        arg.norm_check_assert = false;
}

void hipblaslt_bench_options::validate_post_bench_verify(const Arguments& arg)
{
    if(post_bench_verify_iters() <= 0 || !arg.c_equal_d)
        return;

    // Use the coefficient supplied to GEMM, including complex betai and the NaN-to-zero rule.
    const auto           types = hipblaslt::client::resolveMatmulDataTypes(arg);
    computeTypeInterface beta{};
    set_beta_type(beta, arg, types.computeScalar, arg.a_type);
    if(compute_type_value_as_double(beta, types.coefficient) != 0)
        throw std::invalid_argument("--post_bench_verify_iters does not support --c_equal_d with "
                                    "a nonzero beta, since each launch then reads the D the "
                                    "previous launch wrote");
}

void Arguments::init()
{
    // Fields without an assignment below default to zero, false or empty in
    // hipblaslt_common.yaml.
    *this = Arguments{};

    strcpy(function, "matmul");
    strcpy(name, "hipblaslt-bench");
    category[0]            = 0;
    known_bug_platforms[0] = 0;

    alpha  = 1.0;
    alphai = 0.0;
    beta   = 0.0;
    betai  = 0.0;

    memset(stride_a, 0, sizeof(int64_t) * MAX_SUPPORTED_NUM_PROBLEMS);
    memset(stride_b, 0, sizeof(int64_t) * MAX_SUPPORTED_NUM_PROBLEMS);
    memset(stride_c, 0, sizeof(int64_t) * MAX_SUPPORTED_NUM_PROBLEMS);
    memset(stride_d, 0, sizeof(int64_t) * MAX_SUPPORTED_NUM_PROBLEMS);
    memset(stride_e, 0, sizeof(int64_t) * MAX_SUPPORTED_NUM_PROBLEMS);

    user_allocated_workspace = 128 * 1024 * 1024;

    M[0] = 128;
    N[0] = 128;
    K[0] = 128;

    memset(lda, 0, sizeof(int64_t) * MAX_SUPPORTED_NUM_PROBLEMS);
    memset(ldb, 0, sizeof(int64_t) * MAX_SUPPORTED_NUM_PROBLEMS);
    memset(ldc, 0, sizeof(int64_t) * MAX_SUPPORTED_NUM_PROBLEMS);
    memset(ldd, 0, sizeof(int64_t) * MAX_SUPPORTED_NUM_PROBLEMS);
    memset(lde, 0, sizeof(int64_t) * MAX_SUPPORTED_NUM_PROBLEMS);

    batch_count = 1;

    iters      = 10;
    cold_iters = 2;

    // Adaptive timing: off by default (gated on `adaptive`); the per-knob values are
    // the preset defaults, used when `adaptive` is enabled.
    warmup_time         = hipblaslt_bench::adaptive_defaults::warmup_time;
    sample_time         = hipblaslt_bench::adaptive_defaults::sample_time;
    measure_time        = hipblaslt_bench::adaptive_defaults::measure_time;
    max_measure_time    = hipblaslt_bench::adaptive_defaults::max_measure_time;
    noise_threshold     = hipblaslt_bench::adaptive_defaults::noise_threshold;
    min_iters           = hipblaslt_bench::adaptive_defaults::min_iters;
    max_iters           = hipblaslt_bench::adaptive_defaults::max_iters;
    stability_threshold = hipblaslt_bench::adaptive_defaults::stability_threshold;
    stability_window    = hipblaslt_bench::adaptive_defaults::stability_window;
    stability_interval  = hipblaslt_bench::adaptive_defaults::stability_interval;
    adaptive            = false;

    algo                   = 0;
    solution_index         = -1;
    solution_uid           = 0;
    requested_solution_num = 1;

    a_type              = HIP_R_16F;
    b_type              = HIP_R_16F;
    c_type              = HIP_R_16F;
    d_type              = HIP_R_16F;
    compute_type        = HIPBLAS_COMPUTE_32F;
    compute_input_typeA = HIPBLASLT_DATATYPE_INVALID;
    compute_input_typeB = HIPBLASLT_DATATYPE_INVALID;
    scale_type          = HIP_R_32F;

    initialization = hipblaslt_initialization::hpl;

    // memory padding for testing write out of bounds
    pad = 4096;

    // 16 bit
    threads = 0;
    streams = 0;

    // bytes
    devices = 0;

    a2a_world  = 1;
    partitions = 1;
    split_dim  = 'N';
    strcpy(part_place, "SSSS");
    a2a_extent = 0;

    norm_check               = 0;
    allclose_check           = 0;
    unit_check               = 1;
    ulp_check                = 0;
    freivalds                = 0;
    bounds_check             = 0;
    placement[0]             = 0;
    placement_offset         = 0;
    validation_iters         = 1;
    validation_inject        = -1;
    requires_streamk         = 0;
    skip_launch_solution     = -1;
    integer_exact_pattern[0] = 0;
    allow_no_solution        = 0;
    memset(require_solution_chip_ids, 0, sizeof(require_solution_chip_ids));
    expect_no_solution       = 0;
    timing         = 0;

    transA = '*';
    transB = '*';

    activation_type   = hipblaslt_activation_type::none;
    activation_arg1   = 0.0f;
    activation_arg2   = std::numeric_limits<float>::infinity();
    bias_type         = HIPBLASLT_DATATYPE_INVALID;
    bias_source       = hipblaslt_bias_source::d;
    bias_vector       = false;
    scaleA            = hipblaslt_scaling_format::none;
    scaleB            = hipblaslt_scaling_format::none;
    int4_encoding     = 0; // HIPBLASLT_INT4_ENCODING_SIGNED_EXT
    scaleC            = false;
    scaleD            = false;
    scaleE            = false;
    scaleAlpha_vector = false;
    device_scalar_alpha = false;
    grouped_gemm      = 0;
    c_equal_d         = false;
    HMM               = false;
    use_e             = false;
    aux_type          = HIPBLASLT_DATATYPE_INVALID;
    gradient          = false;
    norm_check_assert = true;

    use_ext                  = false;
    use_ext_setproblem       = false;
    algo_method              = 0;
    use_user_args            = false;
    rotating                 = 0;
    use_gpu_timer            = false;
    skip_slow_solution_ratio = 0.0;
    uniform_summation_order  = -1;
    fast_accum               = -1;
    uniform_check            = hipblaslt_uniform_check::none;
    uniform_check_inject     = 0;

    // tuning
    gsu_vector[0] = 0;
    for(int32_t i = 1; i < MAX_SUPPORTED_NUM_PROBLEMS; i++)
    {
        gsu_vector[i] = -1;
    }
    wgm_vector[0] = 0;
    for(int32_t i = 1; i < MAX_SUPPORTED_NUM_PROBLEMS; i++)
    {
        wgm_vector[i] = -1;
    }

    print_solution_found              = false;
    flush                             = false;
    tensile_solution_selection_method = -1;
}

// Function to print Arguments out to stream in YAML format
hipblaslt_internal_ostream& operator<<(hipblaslt_internal_ostream& os, const Arguments& arg)
{
    // delim starts as "{ " and becomes ", " afterwards
    auto print_pair = [&, delim = "{ "](const char* name, const auto& value) mutable {
        // A SolutionUID is printed as the text --solution_uid and the YAML test data
        // read, so a printed case can be run again; 0 is the search, not 0u0.
        if constexpr(std::is_same_v<std::decay_t<decltype(value)>, uint64_t>)
        {
            if(std::strcmp(name, "solution_uid") == 0)
            {
                os << delim
                   << std::make_pair(name,
                                     value == 0 ? std::string("0")
                                                : hipblaslt_client::format_solution_uid(value));
                delim = ", ";
                return;
            }
        }
        os << delim << std::make_pair(name, value);
        delim = ", ";
    };

    // Print each (name, value) tuple pair
#define NAME_VALUE_PAIR(NAME) print_pair(#NAME, arg.NAME)
    // cppcheck-suppress unknownMacro
    FOR_EACH_ARGUMENT(NAME_VALUE_PAIR, ;);

    // Closing brace
    return os << " }\n";
}

// Google Tests uses this automatically with std::ostream to dump parameters
std::ostream& operator<<(std::ostream& os, const Arguments& arg)
{
    hipblaslt_internal_ostream oss;
    // Print to hipblaslt_internal_ostream, then transfer to std::ostream
    return os << (oss << arg);
}

// Function to read Structures data from stream
std::istream& operator>>(std::istream& is, Arguments& arg)
{
    is.read(reinterpret_cast<char*>(&arg), sizeof(arg));
    return is;
}

// Error message about incompatible binary file format
static void validation_error [[noreturn]] (const char* name)
{
    hipblaslt_cerr << "Arguments field \"" << name
                   << "\" does not match format.\n\n"
                      "Fatal error: Binary test data does match input format.\n"
                      "Ensure that hipblaslt_arguments.hpp and hipblaslt_common.yaml\n"
                      "define exactly the same Arguments, that hipblaslt_gentest.py\n"
                      "generates the data correctly, and that endianness is the same."
                   << std::endl;
    hipblaslt_abort();
}

void Arguments::raise_to_packed_layout(bool strides)
{
    auto      raise    = [](int64_t& value, int64_t minimum) { value = std::max(value, minimum); };
    int const problems = grouped_gemm == 0 ? 1 : grouped_gemm;
    for(int i = 0; i < problems; i++)
    {
        raise(lda[i], transA == 'N' ? M[i] : K[i]);
        raise(ldb[i], transB == 'N' ? K[i] : N[i]);
        raise(ldc[i], M[i]);
        raise(ldd[i], M[i]);
        raise(lde[i], M[i]);
        if(!strides)
            continue;
        raise(stride_a[i], lda[i] * (transA == 'N' ? K[i] : M[i]));
        raise(stride_b[i], ldb[i] * (transB == 'N' ? N[i] : K[i]));
        raise(stride_c[i], ldc[i] * N[i]);
        raise(stride_d[i], ldd[i] * N[i]);
        raise(stride_e[i], lde[i] * N[i]);
    }
}

// hipblaslt_gentest.py is expected to conform to this format.
// hipblaslt_gentest.py uses hipblaslt_common.yaml to generate this format.
void Arguments::validate(std::istream& ifs)
{
    char      header[10]{}, trailer[10]{};
    Arguments arg{};

    ifs.read(header, sizeof(header));
    ifs >> arg;
    ifs.read(trailer, sizeof(trailer));
    if(strcmp(header, "hipBLASLt"))
        validation_error("header");
    if(strcmp(trailer, "HIPblaslT"))
        validation_error("trailer");

    auto check_func = [sig = 0u](const char* name, const auto& value) mutable {
        static_assert(sizeof(value) <= 256,
                      "Fatal error: Arguments field is too large (greater than 256 bytes).");
        for(size_t i = 0; i < sizeof(value); ++i)
        {
            if(reinterpret_cast<const unsigned char*>(&value)[i] ^ sig ^ i)
                validation_error(name);
        }
        sig = (sig + 89) % 256;
    };

    // Apply check_func to each pair (name, value) of Arguments as a tuple
#define CHECK_FUNC(NAME) check_func(#NAME, arg.NAME)
    FOR_EACH_ARGUMENT(CHECK_FUNC, ;);
}

std::tuple<hipDataType, hipDataType> derive_unset_compute_input_type(const Arguments& arg)
{
    static const std::set<hipDataType> supported_compute_input_types = {
        HIP_R_32F,
        HIP_R_16BF,
        HIP_R_16F,
        HIP_R_8F_E4M3,
        HIP_R_8F_E5M2,
        HIP_R_8F_E4M3_FNUZ,
        HIP_R_8F_E5M2_FNUZ,
        static_cast<hipDataType>(HIP_R_6F_E2M3),
        static_cast<hipDataType>(HIP_R_6F_E3M2),
        static_cast<hipDataType>(HIP_R_4F_E2M1),
    };

    hipDataType real_compute_input_typeA = arg.compute_input_typeA;
    hipDataType real_compute_input_typeB = arg.compute_input_typeB;

    if(real_compute_input_typeA != HIPBLASLT_DATATYPE_INVALID
       && !supported_compute_input_types.count(real_compute_input_typeA))
        throw std::invalid_argument(
            "Invalid compute_input_typeA "
            + std::string(hip_datatype_to_string(real_compute_input_typeA)));

    if(real_compute_input_typeB != HIPBLASLT_DATATYPE_INVALID
       && !supported_compute_input_types.count(real_compute_input_typeB))
        throw std::invalid_argument(
            "Invalid compute_input_typeB "
            + std::string(hip_datatype_to_string(real_compute_input_typeB)));

    if(real_compute_input_typeA == HIPBLASLT_DATATYPE_INVALID)
    {
        real_compute_input_typeA = computeTypeToRealDataType(arg.compute_type);
    }

    if(real_compute_input_typeB == HIPBLASLT_DATATYPE_INVALID)
    {
        real_compute_input_typeB = computeTypeToRealDataType(arg.compute_type);
    }

    return {real_compute_input_typeA, real_compute_input_typeB};
}

hipDataType derive_unset_bias_type(const Arguments& arg)
{
    static const std::set<hipDataType> supported_bias_types
        = {HIP_R_32F, HIP_R_16F, HIP_R_16BF, HIP_R_64F, HIP_R_32I, HIP_C_32F, HIP_C_64F,
           HIP_C_16F, HIP_C_16BF};

    hipDataType real_bias_type = arg.bias_type;

    if(arg.bias_type == HIPBLASLT_DATATYPE_INVALID)
    {
        if(arg.compute_type == HIPBLAS_COMPUTE_32I)
        {
            real_bias_type = HIP_R_32I;
        }
        else if(arg.compute_type == HIPBLAS_COMPUTE_32F_FAST_TF32)
        {
            real_bias_type = HIP_R_32F;
        }
        else if((arg.a_type == HIP_R_8F_E4M3_FNUZ || arg.a_type == HIP_R_8F_E5M2_FNUZ)
                && (arg.b_type == HIP_R_8F_E4M3_FNUZ || arg.b_type == HIP_R_8F_E5M2_FNUZ))
        {
            if(arg.d_type == HIP_R_32F || arg.d_type == HIP_R_16BF)
                real_bias_type = HIP_R_16BF;
            else if(arg.d_type == HIP_R_16F)
                real_bias_type = HIP_R_16F;
            else
                real_bias_type = HIP_R_16F;
        }
        else if((arg.a_type == HIP_R_8F_E4M3 || arg.a_type == HIP_R_8F_E5M2)
                && (arg.b_type == HIP_R_8F_E4M3 || arg.b_type == HIP_R_8F_E5M2))
        {
            if(arg.d_type == HIP_R_32F || arg.d_type == HIP_R_16BF)
                real_bias_type = HIP_R_16BF;
            else if(arg.d_type == HIP_R_16F)
                real_bias_type = HIP_R_16F;
            else
                real_bias_type = HIP_R_16F;
        }
        else if((arg.a_type == HIP_R_6F_E2M3 && arg.b_type == HIP_R_6F_E2M3)
                || (arg.a_type == HIP_R_6F_E3M2 && arg.b_type == HIP_R_6F_E3M2)
                || (arg.a_type == HIP_R_4F_E2M1 && arg.b_type == HIP_R_4F_E2M1))
        {
            if(arg.d_type == HIP_R_32F || arg.d_type == HIP_R_16BF)
                real_bias_type = HIP_R_16BF;
            else if(arg.d_type == HIP_R_16F)
                real_bias_type = HIP_R_16F;
            else
                real_bias_type = HIP_R_16F;
        }
        else
        {
            real_bias_type = arg.d_type;
        }
    }

    // A valid D type may be unsupported for bias, which matters only when bias is used.
    if(arg.bias_vector && supported_bias_types.count(real_bias_type) == 0)
        throw std::invalid_argument("Invalid bias type "
                                    + std::string(hip_datatype_to_string(real_bias_type)));

    return real_bias_type;
}
