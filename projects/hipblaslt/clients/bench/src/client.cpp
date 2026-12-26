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

#include "program_options.hpp"

#include "hipblaslt_bench_options.hpp"
#include "hipblaslt_data.hpp"
#include "hipblaslt_datatype2string.hpp"
#include "hipblaslt_parse_data.hpp"
#include "solution_uid.hpp"
#include "utility.hpp"
#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <type_traits>

#ifdef __linux__
#include <cerrno>
#include <csignal>
#include <sys/prctl.h>
#include <sys/wait.h>
#include <unistd.h>
extern char** environ;
#endif

#include "efficiency_monitor.hpp"

#include "testing_matmul.hpp"

using namespace roc; // For emulated program_options
using namespace std::literals; // For std::string literals of form "str"s

struct perf_matmul : hipblaslt_test_valid
{
    void operator()(const Arguments& arg)
    {
        if(strcmp(arg.function, "matmul"))
            throw std::invalid_argument("Invalid combination --function "s + arg.function
                                        + " --a_type "s + hip_datatype_to_string(arg.a_type));

        testing_matmul(arg);
    }
};

int run_bench_test(Arguments&         arg,
                   const std::string& filter,
                   bool               any_stride,
                   hipDeviceProp_t&   props,
                   bool               yaml = false)
{
    hipblaslt_cout << std::setiosflags(std::ios::fixed)
                   << std::setprecision(7); // Set precision to 7 digits

    // disable unit_check in client benchmark, it is only used in gtest unit test
    arg.unit_check = 0;

    hipblaslt_bench_options::apply_to(arg);

    // enable timing check,otherwise no performance data collected
    arg.timing = 1;

    // One stream and one thread (0 indicates to use default behavior)
    arg.streams = 0;
    arg.threads = 0;

    // Enable information cout
    arg.print_solution_found = true;

    // Skip past any testing_ prefix in function
    static constexpr char prefix[] = "testing_";
    const char*           function = arg.function;
    if(!strncmp(function, prefix, sizeof(prefix) - 1))
        function += sizeof(prefix) - 1;

    if(yaml && strstr(function, "_bad_arg"))
        return 0;
    if(!filter.empty())
    {
        if(!strstr(function, filter.c_str()))
            return 0;
    }

    // Leading dimensions and strides below packed storage are raised;
    // --any_stride keeps the given strides.
    arg.raise_to_packed_layout(!any_stride);

    // Check for F8 OCP data types and convert to NANOO
    {
        std::string deviceFullString(props.gcnArchName);
        std::string deviceString = deviceFullString.substr(0, deviceFullString.find(":"));

        bool isGFX942 = deviceString.find("gfx942") != std::string::npos;

        if(isGFX942)
        {
            auto convertF8Type = [](hipDataType type) {
                if(type == HIP_R_8F_E4M3)
                {
                    hipblaslt_cerr << "hipblaslt-bench INFO: Using f8_fnuz_r instead of f8_r"
                                   << std::endl;
                    return HIP_R_8F_E4M3_FNUZ;
                }
                if(type == HIP_R_8F_E5M2)
                {
                    hipblaslt_cerr << "hipblaslt-bench INFO: Using b8_fnuz_r instead of b8_r"
                                   << std::endl;
                    return HIP_R_8F_E5M2_FNUZ;
                }
                else
                    return type;
            };

            arg.a_type   = convertF8Type(arg.a_type);
            arg.b_type   = convertF8Type(arg.b_type);
            arg.c_type   = convertF8Type(arg.c_type);
            arg.d_type   = convertF8Type(arg.d_type);
            arg.aux_type = convertF8Type(arg.aux_type);
        }
    }

    perf_matmul{}(arg);
    return 0;
}

int hipblaslt_bench_datafile(const std::string& filter, bool any_stride, hipDeviceProp_t& props)
{
    int ret = 0;
    for(Arguments arg : HipBlasLt_TestData())
        ret |= run_bench_test(arg, filter, any_stride, props, true);
    test_cleanup::cleanup();
    return ret;
}

int verification_exit(int ret)
{
    const int code = hipblaslt_bench_options::verification_exit_code(ret);
    if(code != ret)
        hipblaslt_cerr << "hipblaslt-bench: " << hipblaslt_bench_options::verification_failures()
                       << " --verify check(s) failed; exiting with code " << code
                       << " (--verify_strict)" << std::endl;
    return code;
}

// Replace --batch with --batch_count for backward compatibility
void fix_batch(int argc, char* argv[])
{
    static char b_c[] = "--batch_count";
    for(int i = 1; i < argc; ++i)
        if(!strcmp(argv[i], "--batch"))
        {
            static int once
                = (hipblaslt_cerr << argv[0]
                                  << " warning: --batch is deprecated, and --batch_count "
                                     "should be used instead."
                                  << std::endl,
                   0);
            argv[i] = b_c;
        }
}

bool tuning_path_compare_git_version(const char* tuningEnv)
{
    char                   git_version[128];
    hipblaslt_local_handle handle;
    hipblasLtGetGitRevision(handle, &git_version[0]);
    std::string   tuningPath = tuningEnv;
    std::ifstream file_read(tuningPath);

    if(file_read.peek() == std::ifstream::traits_type::eof())
    {
        std::ofstream file_write(tuningPath, std::ios::app);
        file_write << "Git Version: " << (std::string)git_version << std::endl;
        hipblaslt_cout << "Initialize tuning file." << std::endl;
        return true;
    }
    else
    {
        std::string firstline;
        std::string prefix = "Git Version: ";
        std::getline(file_read, firstline);
        size_t pos = firstline.find(prefix);
        if(pos != std::string::npos)
        {
            std::string file_version = firstline.substr(pos + prefix.length());
            hipblaslt_cout << "tuning file git version: " << file_version << std::endl;
            if(file_version == git_version)
            {
                return true;
            }
        }
    }

    hipblaslt_cout << "The hipBLASLt git version and the tuning file git version are not the same."
                   << std::endl;
    return false;
}

// --skip_faulting_solutions: runs this command in child processes until one has timed every
// solution, skipping each solution a child ended on, and returns the exit code of the last child.
int search_in_child_processes(char* argv[])
{
#ifdef __linux__
    using hipblaslt_bench_options::SearchChildExit;

    const char* tmp = getenv("TMPDIR");
    std::string dir = std::string(tmp && *tmp ? tmp : "/tmp") + "/hipblaslt-bench-XXXXXX";
    if(!mkdtemp(dir.data()))
        throw std::runtime_error("--skip_faulting_solutions: cannot create " + dir + ": "
                                 + strerror(errno));
    const std::string progressPath = dir + "/progress";

    // Runs this command with the variables in place of the ones of the same name in the environment.
    auto runChild = [argv](std::vector<std::string> const& variables) {
        std::vector<std::string> env = variables;
        for(char** entry = environ; *entry; entry++)
        {
            const std::string inherited(*entry);
            if(std::none_of(
                   variables.begin(), variables.end(), [&inherited](std::string const& variable) {
                       const size_t name = variable.find('=') + 1;
                       return inherited.compare(0, name, variable, 0, name) == 0;
                   }))
                env.push_back(inherited);
        }
        std::vector<char*> envp;
        for(auto& variable : env)
            envp.push_back(variable.data());
        envp.push_back(nullptr);

        // Between fork and execve the child may only make async-signal-safe calls.
        const pid_t parent = getpid();
        const pid_t child  = fork();
        if(child < 0)
            throw std::runtime_error(std::string("--skip_faulting_solutions: fork failed: ")
                                     + strerror(errno));
        if(child == 0)
        {
            prctl(PR_SET_PDEATHSIG, SIGKILL);
            if(getppid() == parent)
                execve("/proc/self/exe", argv, envp.data());
            _exit(127);
        }
        int status = 0;
        while(waitpid(child, &status, 0) < 0)
            if(errno != EINTR)
                throw std::runtime_error(std::string("--skip_faulting_solutions: waitpid failed: ")
                                         + strerror(errno));
        return WIFSIGNALED(status) ? SearchChildExit{true, WTERMSIG(status)}
                                   : SearchChildExit{false, WEXITSTATUS(status)};
    };
    const int exitCode = hipblaslt_bench_options::search_in_children(
        progressPath, runChild, [](std::string const& line) {
            hipblaslt_cout << line << std::endl;
        });
    std::remove(progressPath.c_str());
    rmdir(dir.c_str());
    return exitCode;
#else
    throw std::invalid_argument("--skip_faulting_solutions is supported only on Linux");
#endif
}

int main(int argc, char* argv[])
try
{
    fix_batch(argc, argv);
    const std::string commandLineConflict
        = hipblaslt_client::command_line_selector_conflict(argc, argv);
    if(!commandLineConflict.empty())
    {
        hipblaslt_cerr << "error: " << commandLineConflict << std::endl;
        return 1;
    }
    Arguments   arg;
    std::string function;
    std::string precision;
    std::string a_type;
    std::string b_type;
    std::string c_type;
    std::string d_type;
    std::string compute_type;
    std::string compute_input_typeA;
    std::string compute_input_typeB;
    std::string scale_type;
    std::string bias_type;
    std::string bias_source;
    std::string uniform_check;
    std::string initialization;
    std::string filter;
    std::string activation_type;
    std::string aux_type;
    std::string int4_encoding;
    int         scaleAFormat;
    int         scaleBFormat;
    int         scaleCFormat;
    int         scaleDFormat;
    int         device_id;
    int         flags             = 0;
    bool        datafile          = hipblaslt_parse_data(argc, argv);
    bool        log_function_name = false;
    bool        any_stride        = false;
    bool        dump_matrix       = false;

    int         api_method      = 0;
    std::string api_method_str  = "";
    std::string algo_method_str = "";
    std::string solution_uid_str = "0";

    int         partitions_opt = 1;
    std::string split_dim_str  = "N";
    std::string part_place_str[4] = {"shared", "shared", "shared", "shared"};

    bool verify = 0;
    bool ulp    = 0;

    bool                  grouped_gemm;
    std::vector<int64_t>  m, n, k;
    std::vector<int64_t>  lda, ldb, ldc, ldd, lde;
    std::vector<int64_t>  stride_a, stride_b, stride_c, stride_d, stride_e;
    std::vector<uint32_t> gsu_vector, wgm_vector;
    arg.init(); // set all defaults
    const char* tuningEnv          = getenv("HIPBLASLT_TUNING_FILE");
    const char* tuningMaxWorkSpace = getenv("HIPBLASLT_TUNING_USER_MAX_WORKSPACE");
    if(tuningEnv)
    {
        bool tuning_success = tuning_path_compare_git_version(tuningEnv);
        if(tuning_success)
        {
            hipblaslt_cout << "HIPBLASLT_TUNING_FILE is the correct setting." << std::endl;
        }
        else
            return 1;
    }

    options_description desc("hipblaslt-bench command line options");
    desc.add_options()
        // clang-format off
        ("sizem,m",
         valueVec<int64_t>(&m)->default_value(128),
         "Specific matrix size: the number of rows or columns in matrix.")

        ("sizen,n",
         valueVec<int64_t>(&n)->default_value(128),
         "Specific matrix the number of rows or columns in matrix")

        ("sizek,k",
         valueVec<int64_t>(&k)->default_value(128),
         "Specific matrix size: the number of columns in A and rows in B.")

        ("lda",
         valueVec<int64_t>(&lda),
         "Leading dimension of matrix A.")

        ("ldb",
         valueVec<int64_t>(&ldb),
         "Leading dimension of matrix B.")

        ("ldc",
         valueVec<int64_t>(&ldc),
         "Leading dimension of matrix C.")

        ("ldd",
         valueVec<int64_t>(&ldd),
         "Leading dimension of matrix D.")

        ("lde",
         valueVec<int64_t>(&lde),
         "Leading dimension of matrix E.")

        ("any_stride",
         value<bool>(&any_stride)->default_value(false),
         "Do not modify input strides based on leading dimensions")

        ("stride_a",
         valueVec<int64_t>(&stride_a),
         "Specific stride of strided_batched matrix A, second dimension * leading dimension.")

        ("stride_b",
         valueVec<int64_t>(&stride_b),
         "Specific stride of strided_batched matrix B, second dimension * leading dimension.")

        ("stride_c",
         valueVec<int64_t>(&stride_c),
         "Specific stride of strided_batched matrix C, second dimension * leading dimension.")

        ("stride_d",
         valueVec<int64_t>(&stride_d),
         "Specific stride of strided_batched matrix D, second dimension * leading dimension.")

        ("stride_e",
         valueVec<int64_t>(&stride_e),
         "Specific stride of strided_batched matrix E, second dimension * leading dimension.")

        ("alpha",
          value<double>(&arg.alpha)->default_value(1.0), "specifies the scalar alpha")

        ("alphai",
          value<double>(&arg.alphai)->default_value(0.0), "specifies the scalar alphai")

        ("beta",
         value<double>(&arg.beta)->default_value(0.0), "specifies the scalar beta")

        ("betai",
          value<double>(&arg.betai)->default_value(0.0), "specifies the scalar betai")

        ("function,f",
         value<std::string>(&function)->default_value("matmul"), "BLASLt function to test. "
         "Options: matmul")

        ("precision,r",
         value<std::string>(&precision)->default_value("f16_r"), "Precision of matrix A,B,C,D  "
         "Options: f32_r,f16_r,bf16_r,f64_r,i32_r,i8_r,f32_c,f64_c")

        ("a_type",
         value<std::string>(&a_type), "Precision of matrix A. "
        "Options: f32_r,f16_r,bf16_r,f64_r,i32_r,i8_r,f32_c,f64_c")

        ("b_type",
         value<std::string>(&b_type), "Precision of matrix B. "
        "Options: f32_r,f16_r,bf16_r,f64_r,i32_r,i8_r,f32_c,f64_c")

        ("c_type",
         value<std::string>(&c_type), "Precision of matrix C. "
         "Options: f32_r,f16_r,bf16_r,f64_r,i32_r,i8_r,f32_c,f64_c")

        ("d_type",
         value<std::string>(&d_type), "Precision of matrix D. "
        "Options: f32_r,f16_r,bf16_r,f64_r,i32_r,i8_r,f32_c,f64_c")

        ("compute_type",
         value<std::string>(&compute_type)->default_value("f32_r"), "Precision of computation. "
         "Options: s,f32_r,x,xf32_r,f64_r,i32_r,f32_bf16_r")

        ("compute_input_typeA",
         value<std::string>(&compute_input_typeA), "Precision of computation input A. "
         "Options: f32_r, f16_r, bf16_r, f8_r, bf8_r, f8_fnuz_r, bf8_fnuz_r, f6_r, bf6_r, f4_r. The default value indicates that the compute_input_typeA has no effect.")

        ("compute_input_typeB",
         value<std::string>(&compute_input_typeB), "Precision of computation input B. "
         "Options: f32_r, f16_r, bf16_r, f8_r, bf8_r, f8_fnuz_r, bf8_fnuz_r, f6_r, bf6_r, f4_r. The default value indicates that the compute_input_typeB has no effect.")

        ("scale_type",
         value<std::string>(&scale_type), "Precision of scalar. "
        "Options: f16_r,bf16_r,f32_c,f64_c")

        ("initialization",
         value<std::string>(&initialization)->default_value("hpl"),
         "Initialize matrix data."
         "Options: rand_int, trig_float, hpl(floating), special, zero, norm_dist, uniform_01, integer_exact, "
         "fp16_accumulator_probe, maf1_0, maf2_0, maf2_0_unit_scale")

        ("transA",
         value<char>(&arg.transA)->default_value('N'),
         "N = no transpose, T = transpose, C = conjugate transpose")

        ("transB",
         value<char>(&arg.transB)->default_value('N'),
         "N = no transpose, T = transpose, C = conjugate transpose")

        ("swizzleA",
         value<bool>(&arg.swizzle_a)->default_value(false),
         "Enable tensor swizzling for A")

        ("swizzleB",
         value<bool>(&arg.swizzle_b)->default_value(false),
         "Enable tensor swizzling for B")

        ("batch_count",
         value<int32_t>(&arg.batch_count)->default_value(1),
         "Number of matrices. Only applicable to batched and strided_batched routines")

        ("batch_mode",
         value<int32_t>(&arg.batch_mode)->default_value(0),
         "Strided Batched GEMM or General Batched GEMM. 0 = Strided Batched GEMM, 1 = General Batched GEMM")         

        ("HMM",
         value<bool>(&arg.HMM)->default_value(false),
         "Parameter requesting the use of HipManagedMemory")

        ("verify,v",
         value<bool>(&verify)->default_value(false),
         "Validate GPU results with CPU?")

        ("verify_strict",
         value<bool>(&hipblaslt_bench_options::verify_strict())->default_value(false),
         "Exit with code 2 if a --verify check of D fails (norm_error above its limit, or allclose "
         "failed). Checks D only. Implies --verify. Computes a CPU reference per problem and "
         "copies and compares D on the host for each solution.")

        ("post_bench_verify_iters",
         value<int32_t>(&hipblaslt_bench_options::post_bench_verify_iters())->default_value(0),
         "After timing, relaunch each solution this many more times, untimed and without host "
         "synchronization between relaunches, and check on the GPU that every relaunch gives the "
         "same D, bit for bit, as the first launch, which --verify compares with the CPU. The "
         "timed launches are not checked. A difference counts as a failed check for "
         "--verify_strict, but the solution stays in the ranking. 0 turns it off. Implies "
         "--verify, so it also runs the CPU reference.")

        ("ulp",
         value<bool>(&ulp)->default_value(false),
         "Report ULP (unit in the last place) error vs CPU; reports max and average. Implies --verify.")

        ("uniform_check",
         value<std::string>(&uniform_check)->default_value("none"),
         "none, row or column. row makes the inputs uniform along M (every row of op(A), "
         "C, E, and the bias and scale vectors along M, equal to row 0) and checks after timing "
         "that every row of D is bitwise equal to row 0, adding the row_uniform (pass, FAIL or "
         "skip), row_uniform_bad_cols and row_uniform_first_row result columns. column does the "
         "same along N (every column of op(B), C and E equal to column 0 and the scaleB vector "
         "constant; every column of D equal to column 0) and adds col_uniform, "
         "col_uniform_bad_rows and col_uniform_first_col; a row-major PyTorch X@W reaches "
         "hipBLASLt as W^T X^T, so equal rows of X are equal columns of op(B) and its output rows "
         "are columns of D. Check row and column in separate runs. A failure is reported on stderr "
         "and does not stop the run. With uniform summation order on, it counts as a failed check "
         "for --verify_strict. Inputs that sum exactly in any order (rand_int, integer_exact, "
         "integer types, ...) get a warning, since a pass shows little. Also a YAML key.")

        ("iters,i",
         value<int32_t>(&arg.iters)->default_value(tuningEnv? 1000 : 10),
         "Iterations to run inside timing loop")

        ("cold_iters,j",
         value<int32_t>(&arg.cold_iters)->default_value(tuningEnv? 1000 : 2),
         "Cold Iterations to run before entering the timing loop")

        ("adaptive",
         value<bool>(&arg.adaptive)->default_value(false),
         "Enable adaptive timing: collect timed samples and report the mean with "
         "median/min/cv columns. Tune with the --adaptive_* options below. Not compatible "
         "with --iters / --cold_iters.")

        ("adaptive_warmup_time",
         value<float>(&arg.warmup_time)->default_value(hipblaslt_bench::adaptive_defaults::warmup_time),
         "Adaptive timing: warm up until this many ms have elapsed")

        ("adaptive_sample_time",
         value<float>(&arg.sample_time)->default_value(hipblaslt_bench::adaptive_defaults::sample_time),
         "Adaptive timing: target wall-time (ms) of each timed sample; sets the back-to-back "
         "batch size (larger = fewer, bigger samples; a value >= adaptive_measure_time makes "
         "the whole measurement a single batch)")

        ("adaptive_measure_time",
         value<float>(&arg.measure_time)->default_value(hipblaslt_bench::adaptive_defaults::measure_time),
         "Adaptive timing: minimum total measurement time in ms")

        ("adaptive_max_measure_time",
         value<float>(&arg.max_measure_time)->default_value(hipblaslt_bench::adaptive_defaults::max_measure_time),
         "Adaptive timing: measurement ceiling in ms (0 = unbounded)")

        ("adaptive_min_iters",
         value<int32_t>(&arg.min_iters)->default_value(hipblaslt_bench::adaptive_defaults::min_iters),
         "Adaptive timing: floor on total timed iterations (with adaptive_measure_time, the "
         "minimum collected before convergence can end the run)")

        ("adaptive_max_iters",
         value<int32_t>(&arg.max_iters)->default_value(hipblaslt_bench::adaptive_defaults::max_iters),
         "Adaptive timing: ceiling on total timed iterations (0 = unbounded)")

        ("adaptive_noise_threshold",
         value<float>(&arg.noise_threshold)->default_value(hipblaslt_bench::adaptive_defaults::noise_threshold),
         "Adaptive timing: convergence target. Past the floor (adaptive_min_iters and "
         "adaptive_measure_time) the run stops when the mean's relative standard error "
         "(stddev/mean/sqrt(n)) falls below this fraction, e.g. 0.01 = 1% (status converged); "
         "or, if it cannot, when the robust spread (IQR/median) plateaus (status stable); else "
         "at the ceiling (adaptive_max_measure_time / adaptive_max_iters, status noisy). "
         "0 disables both checks: the run goes to the ceiling")

        ("adaptive_stability_threshold",
         value<float>(&arg.stability_threshold)->default_value(hipblaslt_bench::adaptive_defaults::stability_threshold),
         "Adaptive timing: noise-plateau fallback. When the precision target cannot be met, "
         "stop anyway (status stable) once the robust spread (IQR/median) settles -- i.e. the "
         "last adaptive_stability_window readings vary by less than this fraction. 0 disables "
         "the fallback (a non-converging run then goes to the ceiling, status noisy)")

        ("adaptive_stability_window",
         value<int32_t>(&arg.stability_window)->default_value(hipblaslt_bench::adaptive_defaults::stability_window),
         "Adaptive timing: number of recent rel_iqr readings the stability fallback tests "
         "for a plateau (>= 2)")

        ("adaptive_stability_interval",
         value<int32_t>(&arg.stability_interval)->default_value(hipblaslt_bench::adaptive_defaults::stability_interval),
         "Adaptive timing: record one rel_iqr reading for the stability fallback every N "
         "samples (>= 1)")

        ("algo_method",
         value<std::string>(&algo_method_str)->default_value("heuristic"),
         "Use different algorithm search API. Options: heuristic, all, index, uid (index is build-specific; a UID stored in the logic YAML persists across builds that ship its solution). With HIPBLASLT_TUNING_FILE set, all, index and uid use heuristic.")

        ("solution_index",
         value<int32_t>(&arg.solution_index)->default_value(-1),
         "Used with --algo_method index.  Specify solution index to use in benchmark. An index names a solution only in this build of the library; --algo_method uid selects the solution in a later build that ships it, if its UID is stored in the logic YAML.")

        ("solution_uid",
         value<std::string>(&solution_uid_str)->default_value("0"),
         "Used with --algo_method uid.  Specify a 0u base62 SolutionUID, as the --Solution UID line of --print_kernel_info shows it; 0 searches the solutions that have a UID.")

        ("requested_solution",
         value<int32_t>(&arg.requested_solution_num)->default_value(tuningEnv? -1 : 1),
         "Requested solution num. Set to -1 to get all solutions. Only valid when algo_method is set to heuristic.")

        ("activation_type",
         value<std::string>(&activation_type)->default_value("none"),
         "Options: none, gelu, relu, swish, clamp")

        ("activation_arg1",
         value<float>(&arg.activation_arg1)->default_value(0),
         "First extra argument for activation function if needed.")

        ("activation_arg2",
         value<float>(&arg.activation_arg2)->default_value(std::numeric_limits<float>::infinity()),
         "Second extra argument for activation function if needed.")

        ("bias_type",
         value<std::string>(&bias_type), "Precision of bias vector."
        "Options: f16_r,bf16_r,f32_r,default(same with D type)")

        ("bias_source",
         value<std::string>(&bias_source)->default_value("d"),
         "Choose bias source: a, b, d")

        ("bias_vector",
         bool_switch(&arg.bias_vector)->default_value(false),
         "Apply bias vector")

        ("bias_stride",
         value<int32_t>(&arg.bias_stride)->default_value(0),
         "Stride within bias vector for strided batch cases where each batch has unique bias value.")

        ("scaleA",
         value<int>(&scaleAFormat)->default_value(0),
         "Apply scale for A buffer. 0 = None, 1 = scalar, 2 = vector, 3 = B32E8, 4 = B16E8, 5 = B32E4M3, 6 = B16E4M3, 7 = B32E5M3, 8 = B16E5M3, 1001 = block_preswizzled_32x8, "
         "1018 = B32E8 in 128x4 tiles (f6_r/bf6_r TN with --swizzleA and optionally --swizzleB, on A and B), "
         "1019 = B128E8 (K multiple of 128). "
         "w4a16 group scales (require --a_type i4_r), numbered as hipblasLtMatmulMatrixScale_t: "
         "bf16 scales: 1006 = VEC32, 1007 = VEC64, 1008 = VEC128, 1009 = VEC32_ZP, "
         "1010 = VEC64_ZP, 1011 = VEC128_ZP; fp16 scales: 1012..1017 in the same "
         "order. The named scale type must match --b_type.")

        ("int4_encoding",
         value<std::string>(&int4_encoding)->default_value("signed"),
         "w4a16 only: encoding of the int4 weights in A (hipblasLtInt4Encoding_t). "
         "signed = two's complement, unsigned_bias8 = unsigned with an implicit "
         "zero-point of 8 (GPTQ). The numerals 0 and 1 are also accepted.")

        ("scaleB",
         value<int>(&scaleBFormat)->default_value(0),
         "Apply scale for B buffer. 0 = None, 1 = scalar, 2 = vector, 3 = B32E8, 4 = B16E8, 5 = B32E4M3, 6 = B16E4M3, 7 = B32E5M3, 8 = B16E5M3, 1001 = block_preswizzled_32x8, "
         "1018 = B32E8 in 128x4 tiles (f6_r/bf6_r TN with --swizzleA and optionally --swizzleB, on A and B), "
         "1019 = B128E8 (K multiple of 128).")

        ("scaleC",
         value<int>(&scaleCFormat)->default_value(0),
         "Apply scale for C buffer. 0 = None, 1 = scalar")

        ("scaleD",
         value<int>(&scaleDFormat)->default_value(0),
         "Apply scale for D buffer. 0 = None, 1 = scalar")

        ("scaleAlpha_vector",
         bool_switch(&arg.scaleAlpha_vector)->default_value(false),
         "Apply scaleAlpha vector")

        ("device_scalar_alpha",
         bool_switch(&arg.device_scalar_alpha)->default_value(false),
         "Read alpha as one scalar from device memory")

        ("amaxScaleA",
         bool_switch(&arg.amaxScaleA)->default_value(false),
         "Apply scale for A buffer by abs max of A buffer")

        ("amaxScaleB",
         bool_switch(&arg.amaxScaleB)->default_value(false),
         "Apply scale for B buffer by abs max of B buffer")

        ("amaxD",
         bool_switch(&arg.amaxD)->default_value(false),
         "Output Amax of intermediate D matrix")

        ("use_e",
         bool_switch(&arg.use_e)->default_value(false),
         "Apply AUX output/ gradient input")

        ("aux_type",
         value<std::string>(&aux_type), "Used with --use_e. Precision of AUX output (matrix E)."
	 "Options: f16_r, default (same with D type)")

        ("gradient",
         bool_switch(&arg.gradient)->default_value(false),
         "Enable gradient")

        ("grouped_gemm",
         value<bool>(&grouped_gemm)->default_value(false),
         "Use grouped_gemm.")

        ("use_user_args",
        value<bool>(&arg.use_user_args)->default_value(false),
        "Use UserArguments located in device memory for grouped gemm.")

        ("device",
         value<int>(&device_id)->default_value(0),
         "Set default device to be used for subsequent program runs")

        ("c_equal_d",
         bool_switch(&arg.c_equal_d)->default_value(false),
         "C and D are stored in same memory")

        ("workspace",
         value<size_t>(&arg.user_allocated_workspace)->default_value(tuningEnv && tuningMaxWorkSpace ? atoi(tuningMaxWorkSpace) : 128 * 1024 * 1024),
         "Set fixed workspace memory size (bytes) instead of using hipblaslt managed memory")

        ("log_function_name",
         bool_switch(&log_function_name)->default_value(false),
         "Function name precedes other items.")

        ("function_filter",
         value<std::string>(&filter),
         "Simple strstr filter on function name only without wildcards")

        ("api_method",
         value<std::string>(&api_method_str)->default_value("c"),
         "Use extension API. c: C style API. mix: declaration with C hipblasLtMatmul Layout/Desc but set, initialize, and run the problem with C++ extension API. cpp: Using C++ extension API only. "
         "grouped_gemm_c: with --grouped_gemm, grouped matrix layouts and hipblasLtMatmul instead of the C++ GroupedGemm class. "
         "Options: c, mix, cpp, grouped_gemm_c.")

        ("partitions",
         value<int>(&partitions_opt)->default_value(1),
         "Run each GEMM as slices on this many partitions, one stream each, with "
         "hipblaslt_experimental::PartitionedGemm. The devices are the DPX group of the current "
         "device when it is in one (the current device is partition 0), otherwise the current device "
         "once per partition (SPX: correct results, only for checking them, not for speed). The time "
         "is the full span, first launch to last partition done. Data placement follows "
         "--part_place_a/b/c/d: shared (one copy in the first partition's buffers, which the other "
         "partitions read over peer access) or replicated (a copy per partition); the epilogue "
         "tensors follow A (scaleA), B (scaleB), D (aux, a bias gradient) or C (the others), and "
         "amaxD is one per partition, reduced to the largest. Needs the heuristic solution "
         "selection; a split PartitionedGemm cannot slice is skipped. 1 = off.")

        ("split_dim",
         value<std::string>(&split_dim_str)->default_value("N"),
         "With --partitions: the dimension to split, M, N or B (the batch). The first partitions take "
         "size/partitions and the last takes the rest.")

        ("part_place_a",
         value<std::string>(&part_place_str[0])->default_value("shared"),
         "With --partitions: shared (one copy of A in the first partition's buffer, read by every "
         "partition over peer access) or replicated (a copy on each partition device).")

        ("part_place_b",
         value<std::string>(&part_place_str[1])->default_value("shared"),
         "With --partitions: shared or replicated B, as --part_place_a.")

        ("part_place_c",
         value<std::string>(&part_place_str[2])->default_value("shared"),
         "With --partitions: shared or replicated C, as --part_place_a.")

        ("part_place_d",
         value<std::string>(&part_place_str[3])->default_value("shared"),
         "With --partitions: shared (every partition writes its slice into the device 0 D) or "
         "replicated (a D on each partition device; the slices are gathered into the device 0 D "
         "after a verified run, outside the timing).")

        ("print_kernel_info",
         value<bool>(&arg.print_kernel_info)->default_value(false),
         "Print solution, kernel name, solution index and SolutionUID.")

        ("rotating",
         value<int32_t>(&arg.rotating)->default_value(tuningEnv ? 512 : 0),
         "Use rotating memory blocks for each iteration, size in MB.")

        ("use_gpu_timer",
         value<bool>(&arg.use_gpu_timer)->default_value(false),
         "Use hipEventElapsedTime to profile elapsed time.")

        ("skip_slow_solution_ratio",
          value<float>(&arg.skip_slow_solution_ratio)->default_value(0.0),
          "Specifies a ratio to skip slow solution when warm up stage. "
          "Skip condition: (current solution's warm up time * ratio) > best solution's warm up time. "
          "Ratio range: 0 ~ 1. 0 means no skip.")

        ("skip_faulting_solutions",
         bool_switch(&hipblaslt_bench_options::skip_faulting_solutions())->default_value(false),
         "Time the solutions in child hipblaslt-bench processes (Linux only). When a solution ends a "
         "child, for example with a GPU memory access fault, report its index and kernel name, skip "
         "it, and time the remaining solutions, so the winner is picked from the solutions that ran.")

        ("splitk",
         valueVec<uint32_t>(&gsu_vector),
         "[Tuning parameter] Set split K for a solution, 0 is use solution's default value. (Only support GEMM + api_method mix or cpp)")

        ("wgm",
         valueVec<uint32_t>(&wgm_vector),
         "[Tuning parameter] Set workgroup mapping for a solution, 0 is use solution's default value. (Only support GEMM + api_method mix or cpp)")

        ("flush",
        value<bool>(&arg.flush)->default_value(tuningEnv ? true : false),
        "Flush icache, only works for gemm.")

        ("icache_rotate",
         value<int32_t>(&hipblaslt_bench_options::icache_rotate())->default_value(0),
         "Load every code object N more times and run each kernel launch from the next copy, "
         "so that no launch finds its code in the instruction cache, as in a workload that runs "
         "other kernels between GEMMs. Unlike --flush, no kernel runs between the GEMM launches. "
         "Sets HIPBLASLT_ICACHE_ROTATE_COPIES; 0 (default) leaves the value as it is. "
         "Each copy takes device memory for every code object loaded.")

        ("dump_matrix",
        value<bool>(&arg.dump_matrix)->default_value(false),
        "Dump input and output matrices to a file.")

        ("cotenant-cus",
         value<int32_t>(&hipblaslt_bench_options::cotenant_cus())->default_value(0),
         "Cotenant workgroup count on a separate stream; 0 (default) disables it. Must not exceed the device CU count. With max occupancy > 1, workgroups may share CUs.")

        ("cotenant-max-occupancy",
         value<int32_t>(&hipblaslt_bench_options::cotenant_max_occupancy())->default_value(1),
         "Cotenant LDS-based workgroups-per-CU limit, 1-64 (default: 1).")

        ("sm_count_target",
         value<int32_t>(&hipblaslt_bench_options::sm_count_target())->default_value(0),
         "Target compute-unit (CU) count for the matmul kernel selection and "
         "persistent-grid sizing. 0 (default) means use all CUs the device exposes. "
         "Negative values are rejected by the library.")

        ("streamk_tile_scheduling",
         value<std::string>(&hipblaslt_bench_options::streamk_tile_scheduling_mode_str())->default_value(""),
         "Legacy alias for hybrid_assignment_policy for API methods c, mix, and cpp. "
         "Accepts off|0, on|1, auto|2 (case-insensitive). When omitted the bench "
         "leaves the mode unset so the library default applies.")

        ("hybrid_assignment_policy",
         value<std::string>(&hipblaslt_bench_options::hybrid_assignment_policy_str())->default_value(""),
         "Launch policy for a selected WorkAssignment=Hybrid kernel: Default, DynamicWorkQueue, or Auto. "
         "Default preserves the existing behavior, including the heuristic with a positive sm_count_target. "
         "This option does not select a kernel family.")

        ("uniform_summation_order",
         value<std::string>(&hipblaslt_bench_options::uniform_summation_order_str())->default_value(""),
         "Set the handle-level uniform summation order request for every API method. "
         "Accepts off|0, on|1 (case-insensitive). When on, the matmul returns "
         "HIPBLAS_STATUS_INVALID_VALUE if no configuration honoring the guarantee exists. "
         "A YAML case's explicit 0 or 1 overrides the command-line value. "
         "When neither specifies a value, the library default for the device applies.")

        ("help,h", "produces this help message")

        ("version", "Prints the version number");
    // clang-format on

    // parse command line into arg structure and stack variables using desc
    variables_map vm;
    store(parse_command_line(argc, argv, desc), vm);
    notify(vm);

    if((argc <= 1 && !datafile) || vm.count("help"))
    {
        hipblaslt_cout << desc << std::endl;
        return 0;
    }

    // Before the first GEMM sets up the device, which is when the library reads it.
    // The results carry the count in their icache_rotate column; HIPBLASLT_LOG_LEVEL=4
    // also has the library log it.
    hipblaslt_bench_options::apply_icache_rotate();

    // Reject misuse rather than silently ignore, so a misconfigured run never
    // reports mislabeled numbers. The --adaptive_* options require --adaptive;
    // conversely --iters/--cold_iters cannot be used with --adaptive (warmup and
    // batch are sized adaptively) -- passing either is an error.
    if(!arg.adaptive)
    {
        for(const char* opt : {"adaptive_warmup_time",
                               "adaptive_sample_time",
                               "adaptive_measure_time",
                               "adaptive_max_measure_time",
                               "adaptive_min_iters",
                               "adaptive_max_iters",
                               "adaptive_noise_threshold",
                               "adaptive_stability_threshold",
                               "adaptive_stability_window",
                               "adaptive_stability_interval"})
        {
            if(vm.count(opt) && !vm[opt].defaulted())
            {
                hipblaslt_cerr << "error: --" << opt << " requires --adaptive" << std::endl;
                return EXIT_FAILURE;
            }
        }
    }
    else
    {
        for(const char* opt : {"iters", "cold_iters"})
        {
            if(vm.count(opt) && !vm[opt].defaulted())
            {
                hipblaslt_cerr << "error: --" << opt
                               << " cannot be used with --adaptive (use --adaptive_* options)"
                               << std::endl;
                return EXIT_FAILURE;
            }
        }
        {
            hipblaslt_bench::TimingConfig tmp;
            tmp.warmup_time         = arg.warmup_time;
            tmp.sample_time         = arg.sample_time;
            tmp.min_iters           = arg.min_iters;
            tmp.max_iters           = arg.max_iters;
            tmp.measure_time        = arg.measure_time;
            tmp.max_measure_time    = arg.max_measure_time;
            tmp.noise_threshold     = arg.noise_threshold;
            tmp.stability_threshold = arg.stability_threshold;
            tmp.stability_window    = arg.stability_window;
            tmp.stability_interval  = arg.stability_interval;
            if(const auto err = hipblaslt_bench::validate_adaptive_config(tmp); !err.empty())
            {
                hipblaslt_cerr << "error: " << err << std::endl;
                return EXIT_FAILURE;
            }
        }
    }

    hipblaslt_print_version();

    if(vm.find("version") != vm.end())
    {
        return 0;
    }

    if(!hipblaslt_timing_allowed_with_adaptive_sm_count())
        return EXIT_FAILURE;

    if(api_method_str.compare("c") == 0)
    {
        api_method = 0;
    }
    else if(api_method_str.compare("mix") == 0)
    {
        api_method = 1;
    }
    else if(api_method_str.compare("cpp") == 0)
    {
        api_method = 2;
    }
    else if(api_method_str.compare("grouped_gemm_c") == 0)
    {
        api_method = kApiMethodGroupedC;
    }
    else
    {
        hipblaslt_cerr << "Invalid api method: " << api_method_str << std::endl;
        return 1;
    }

    if(partitions_opt < 1 || partitions_opt > 255)
    {
        hipblaslt_cerr << "Invalid --partitions: " << partitions_opt << std::endl;
        return 1;
    }
    if(split_dim_str.size() != 1
       || std::string("MNBmnb").find(split_dim_str[0]) == std::string::npos)
    {
        hipblaslt_cerr << "Invalid --split_dim: " << split_dim_str << " (M, N or B)" << std::endl;
        return 1;
    }
    for(int t = 0; t < 4; t++)
    {
        if(part_place_str[t] != "shared" && part_place_str[t] != "replicated")
        {
            hipblaslt_cerr << "Invalid --part_place_" << char('a' + t) << ": " << part_place_str[t]
                           << " (shared or replicated)" << std::endl;
            return 1;
        }
        arg.part_place[t] = part_place_str[t] == "replicated" ? 'R' : 'S';
    }
    arg.part_place[4] = 0;
    arg.partitions = static_cast<uint8_t>(partitions_opt);
    arg.split_dim     = char(std::toupper(static_cast<unsigned char>(split_dim_str[0])));

    if(algo_method_str.compare("heuristic") == 0)
    {
        arg.algo_method = 0;
    }
    else if(algo_method_str.compare("all") == 0)
    {
        arg.algo_method = tuningEnv ? 0 : 1;
    }
    else if(algo_method_str.compare("index") == 0)
    {
        arg.algo_method = tuningEnv ? 0 : 2;
    }
    else if(algo_method_str.compare("uid") == 0)
    {
        arg.algo_method = tuningEnv ? 0 : 3;
    }
    else
    {
        hipblaslt_cerr << "Invalid algo method: " << algo_method_str << std::endl;
        return 1;
    }

    // A replayed `--algo_method uid` command names one kernel; running another
    // without a word would look like a pass.
    if(tuningEnv && algo_method_str != "heuristic")
        hipblaslt_cerr << "warning: HIPBLASLT_TUNING_FILE is set, so --algo_method "
                       << algo_method_str
                       << " runs the heuristic and --solution_index and --solution_uid are "
                          "not used"
                       << std::endl;

    for(const auto& [opt, method] :
        {std::pair{"solution_index", "index"}, std::pair{"solution_uid", "uid"}})
    {
        if(vm.count(opt) && !vm[opt].defaulted() && algo_method_str != method)
            hipblaslt_cerr << "warning: --" << opt << " is read only with --algo_method " << method
                           << "; it is ignored with --algo_method " << algo_method_str << std::endl;
    }

    int max_gsu = 0;
    if(gsu_vector.size() > MAX_SUPPORTED_NUM_PROBLEMS)
    {
        hipblaslt_cerr << "Too many gsu parameters, maximum is: " << MAX_SUPPORTED_NUM_PROBLEMS
                       << std::endl;
        return 1;
    }
    for(size_t i = 0; i < gsu_vector.size(); i++)
    {
        if(gsu_vector[i] < 0 || gsu_vector[i] > 255)
        {
            hipblaslt_cerr << "SplitK range is 0~255." << std::endl;
            return 1;
        }
        arg.gsu_vector[i] = gsu_vector[i];
        max_gsu           = max(max_gsu, arg.gsu_vector[i]);
    }
    if((max_gsu > 0) && ((api_method == 0) || arg.grouped_gemm))
    {
        hipblaslt_cerr << "Currently split K only supports GEMM + api_method mix or cpp."
                       << std::endl;
        return 1;
    }
    int max_wgm = 0;
    if(wgm_vector.size() > MAX_SUPPORTED_NUM_PROBLEMS)
    {
        hipblaslt_cerr << "Too many wgm parameters, maximum is: " << MAX_SUPPORTED_NUM_PROBLEMS
                       << std::endl;
        return 1;
    }
    for(size_t i = 0; i < wgm_vector.size(); i++)
    {
        if(wgm_vector[i] < 0 || wgm_vector[i] > 255)
        {
            hipblaslt_cerr << "Workgroup mapping range is 0~255." << std::endl;
            return 1;
        }
        arg.wgm_vector[i] = wgm_vector[i];
        max_wgm           = max(max_wgm, arg.wgm_vector[i]);
    }
    if((max_wgm > 0) && (api_method == 0))
    {
        hipblaslt_cerr << "Currently workgroup mapping only supports api_method mix or cpp."
                       << std::endl;
        return 1;
    }

    if(const auto err = hipblaslt_cotenant::validate_options(
           hipblaslt_bench_options::cotenant_cus(),
           hipblaslt_bench_options::cotenant_max_occupancy());
       !err.empty())
    {
        hipblaslt_cerr << err << std::endl;
        return 1;
    }

    if(hipblaslt_bench_options::sm_count_target() < 0)
    {
        hipblaslt_cerr << "sm_count_target must be >= 0 (0 means \"use all CUs\")." << std::endl;
        return 1;
    }

    // Empty string stays unset (-1). off|0, on|1, and optionally auto|2.
    auto parseModeFlag = [](std::string mode, bool allowAuto, const char* err) -> int32_t {
        std::transform(mode.begin(), mode.end(), mode.begin(), [](unsigned char c) {
            return static_cast<char>(std::tolower(c));
        });
        if(mode.empty())
            return -1;
        if(mode == "off" || mode == "0")
            return 0;
        if(mode == "on" || mode == "1")
            return 1;
        if(allowAuto && (mode == "auto" || mode == "2"))
            return 2;
        hipblaslt_cerr << err << std::endl;
        return -2;
    };

    try
    {
        hipblaslt_bench_options::streamk_tile_scheduling_mode()
            = hipblaslt_bench_options::resolve_hybrid_assignment_policy(
                hipblaslt_bench_options::hybrid_assignment_policy_str(),
                hipblaslt_bench_options::streamk_tile_scheduling_mode_str());
    }
    catch(std::invalid_argument const& error)
    {
        hipblaslt_cerr << error.what() << std::endl;
        return 1;
    }

    {
        const int32_t resolved = parseModeFlag(hipblaslt_bench_options::uniform_summation_order_str(),
                                               false,
                                               "uniform_summation_order must be one of off|0, on|1.");
        if(resolved == -2)
            return 1;
        hipblaslt_bench_options::uniform_summation_order() = resolved;
    }

    try
    {
        hipblaslt_bench_options::apply_search_child_environment();
    }
    catch(std::invalid_argument const& error)
    {
        hipblaslt_cerr << "--skip_faulting_solutions: " << error.what() << std::endl;
        return 1;
    }

    // transfer local variable state
    ArgumentModel_set_log_function_name(log_function_name);

    // Fill in the sizes to arguments
    size_t length = 1;
    if(grouped_gemm)
    {
        length           = std::max(m.size(), n.size());
        length           = std::max(length, k.size());
        length           = std::max(length, lda.size());
        length           = std::max(length, ldb.size());
        length           = std::max(length, ldc.size());
        length           = std::max(length, ldd.size());
        length           = std::max(length, lde.size());
        length           = std::max(length, stride_a.size());
        length           = std::max(length, stride_b.size());
        length           = std::max(length, stride_c.size());
        length           = std::max(length, stride_d.size());
        length           = std::max(length, stride_e.size());
        length           = std::min(length, MAX_SUPPORTED_NUM_PROBLEMS);
        arg.grouped_gemm = length;
    }
    else
    {
        arg.grouped_gemm = 0;
    }
    for(size_t i = 0; i < length; i++)
    {
        if(m.size() > 0)
            arg.M[i] = m.size() >= length ? m[i] : m[m.size() - 1];
        if(n.size() > 0)
            arg.N[i] = n.size() >= length ? n[i] : n[n.size() - 1];
        if(k.size() > 0)
            arg.K[i] = k.size() >= length ? k[i] : k[k.size() - 1];

        if(lda.size() > 0)
            arg.lda[i] = lda.size() >= length ? lda[i] : lda[lda.size() - 1];
        if(ldb.size() > 0)
            arg.ldb[i] = ldb.size() >= length ? ldb[i] : ldb[ldb.size() - 1];
        if(ldc.size() > 0)
            arg.ldc[i] = ldc.size() >= length ? ldc[i] : ldc[ldc.size() - 1];
        if(ldd.size() > 0)
            arg.ldd[i] = ldd.size() >= length ? ldd[i] : ldd[ldd.size() - 1];
        if(lde.size() > 0)
            arg.lde[i] = lde.size() >= length ? lde[i] : lde[lde.size() - 1];

        if(stride_a.size() > 0)
            arg.stride_a[i]
                = stride_a.size() >= length ? stride_a[i] : stride_a[stride_a.size() - 1];
        if(stride_b.size() > 0)
            arg.stride_b[i]
                = stride_b.size() >= length ? stride_b[i] : stride_b[stride_b.size() - 1];
        if(stride_c.size() > 0)
            arg.stride_c[i]
                = stride_c.size() >= length ? stride_c[i] : stride_c[stride_c.size() - 1];
        if(stride_d.size() > 0)
            arg.stride_d[i]
                = stride_d.size() >= length ? stride_d[i] : stride_d[stride_d.size() - 1];
        if(stride_e.size() > 0)
            arg.stride_e[i]
                = stride_e.size() >= length ? stride_e[i] : stride_e[stride_e.size() - 1];
    }

    // Device Query
    hipDeviceProp_t props;
    int64_t         device_count = query_device_property(device_id, props);

    hipblaslt_cout << std::endl;
    if(device_count <= device_id)
        throw std::invalid_argument("Invalid Device ID");
    set_device(device_id);

    if(hipblaslt_bench_options::cotenant_cus() > props.multiProcessorCount)
        throw std::invalid_argument("cotenant-cus must not exceed the device CU count ("
                                    + std::to_string(props.multiProcessorCount) + ").");

    auto perf_monitor = EfficiencyMonitor::create();
    if(perf_monitor->enabled())
        perf_monitor->setDeviceId(device_id);

    const std::string selectorConflict = hipblaslt_client::datafile_selector_conflict(
        datafile,
        algo_method_str,
        vm.count("solution_index") && !vm["solution_index"].defaulted(),
        vm.count("solution_uid") && !vm["solution_uid"].defaulted());
    if(!selectorConflict.empty())
    {
        hipblaslt_cerr << "error: " << selectorConflict << std::endl;
        return 1;
    }

    if(datafile && hipblaslt_bench_options::skip_faulting_solutions())
        throw std::invalid_argument("--skip_faulting_solutions does not support --yaml or --data");
    if(datafile)
        return verification_exit(hipblaslt_bench_datafile(filter, any_stride, props));

    // single bench run

    // validate arguments. Checked before HIPBLASLT_TUNING_FILE's heuristic runs,
    // so a UID that names no solution is an error with tuning too.
    {
        try
        {
            arg.solution_uid
                = hipblaslt_client::requested_solution_uid(algo_method_str, solution_uid_str);
        }
        catch(const std::exception& error)
        {
            hipblaslt_cerr << "Invalid --solution_uid: " << error.what() << std::endl;
            return 1;
        }
    }

    if(arg.algo_method == 1)
    {
        arg.requested_solution_num = HIPBLASLT_MAX_REQUESTED_SOLUTION_NUM;
    }
    else if(arg.algo_method == 2 || arg.algo_method == 3)
    {
        arg.requested_solution_num = 1;
    }

    std::transform(precision.begin(), precision.end(), precision.begin(), ::tolower);
    auto prec = string_to_hip_datatype(precision);
    if(prec == HIPBLASLT_DATATYPE_INVALID)
        throw std::invalid_argument("Invalid value for --precision " + precision);

    arg.a_type = a_type == "" ? prec : string_to_hip_datatype(a_type);
    if(arg.a_type == HIPBLASLT_DATATYPE_INVALID)
        throw std::invalid_argument("Invalid value for --a_type " + a_type);

    arg.b_type = b_type == "" ? prec : string_to_hip_datatype(b_type);
    if(arg.b_type == HIPBLASLT_DATATYPE_INVALID)
        throw std::invalid_argument("Invalid value for --b_type " + b_type);

    arg.c_type = c_type == "" ? prec : string_to_hip_datatype(c_type);
    if(arg.c_type == HIPBLASLT_DATATYPE_INVALID)
        throw std::invalid_argument("Invalid value for --c_type " + c_type);

    arg.d_type = d_type == "" ? prec : string_to_hip_datatype(d_type);
    if(arg.d_type == HIPBLASLT_DATATYPE_INVALID)
        throw std::invalid_argument("Invalid value for --d_type " + d_type);

    if(arg.c_type != arg.d_type)
        throw std::invalid_argument(
            "Invalid: --c_type " + std::string(hip_datatype_to_string(arg.c_type))
            + " is not equal to --d_type " + std::string(hip_datatype_to_string(arg.d_type)));

    bool is_f16 = arg.a_type == HIP_R_16F || arg.a_type == HIP_R_16BF;
    bool is_f32 = arg.a_type == HIP_R_32F || arg.a_type == HIP_C_32F;
    arg.compute_type
        = compute_type == "" ? (HIPBLAS_COMPUTE_32F) : string_to_hipblas_computetype(compute_type);
    if(arg.compute_type == HIPBLASLT_COMPUTE_TYPE_INVALID)
        throw std::invalid_argument("Invalid value for --compute_type " + compute_type);

    // The value HIPBLASLT_DATATYPE_INVALID indicates that the compute_input_typeA has no effect.
    arg.compute_input_typeA = (compute_input_typeA != "")
                                  ? string_to_hip_datatype(compute_input_typeA)
                                  : HIPBLASLT_DATATYPE_INVALID;
    if(arg.compute_input_typeA == HIPBLASLT_DATATYPE_INVALID && compute_input_typeA != "")
        throw std::invalid_argument("Invalid value for --compute_input_typeA "
                                    + compute_input_typeA);

    arg.compute_input_typeB = (compute_input_typeB != "")
                                  ? string_to_hip_datatype(compute_input_typeB)
                                  : HIPBLASLT_DATATYPE_INVALID;
    if(arg.compute_input_typeB == HIPBLASLT_DATATYPE_INVALID && compute_input_typeB != "")
        throw std::invalid_argument("Invalid value for --compute_input_typeB "
                                    + compute_input_typeB);

    if(string_to_hip_datatype(bias_type) == HIPBLASLT_DATATYPE_INVALID && bias_type != ""
       && bias_type != "default")
        throw std::invalid_argument("Invalid value for --bias_type " + bias_type);
    else
        arg.bias_type = string_to_hip_datatype(bias_type);

    if(auto parsed = string2hipblaslt_initialization(initialization))
    {
        arg.initialization = *parsed;
    }
    else
    {
        throw std::invalid_argument("Invalid value for --initialization " + initialization);
    }

    if(vm["initialization"].defaulted()
       && (arg.a_type == HIP_R_4F_E2M1 || arg.b_type == HIP_R_4F_E2M1))
    {
        arg.initialization = hipblaslt_initialization::uniform_low_precision;
        hipblaslt_cerr << "Note: 'hpl' init produces ~50% zero rate for FP4. "
                       << "Using 'uniform_low_precision' for FP4 by default. "
                       << "Use '--initialization hpl' to override." << std::endl;
    }

    arg.activation_type = string_to_hipblaslt_activation_type(activation_type);
    if(arg.activation_type == static_cast<hipblaslt_activation_type>(-1))
        throw std::invalid_argument("Invalid value for --activation_type " + activation_type);

    arg.bias_source = string_to_hipblaslt_bias_source(bias_source);

    arg.uniform_check = string_to_hipblaslt_uniform_check(uniform_check);
    if(arg.uniform_check == static_cast<hipblaslt_uniform_check>(-1))
        throw std::invalid_argument("Invalid value for --uniform_check " + uniform_check);

    if(arg.bias_source == hipblaslt_bias_source::a && arg.bias_stride < arg.M[0] && arg.batch_mode == 0)
        throw std::invalid_argument("Invalid value for --bias_stride. Bias stride should be >= M when bias source is A and batch_mode is 0.");
    if(arg.bias_source == hipblaslt_bias_source::b && arg.bias_stride < arg.N[0] && arg.batch_mode == 0)
        throw std::invalid_argument("Invalid value for --bias_stride. Bias stride should be >= N when bias source is B and batch_mode is 0.");
    if(arg.bias_source == hipblaslt_bias_source::d && arg.bias_stride > arg.M[0] && arg.batch_mode == 0)
        throw std::invalid_argument("Invalid value for --bias_stride. Bias stride should be >= M when bias source is D and batch_mode is 0.");

    if(!(aux_type == "" || aux_type == "default" || arg.use_e))
        hipblaslt_cerr << "warning: --use_e not set but --aux_type is provided" << std::endl;

    arg.aux_type
        = (aux_type == "" || aux_type == "default") ? arg.d_type : string_to_hip_datatype(aux_type);
    if(arg.aux_type == HIPBLASLT_DATATYPE_INVALID)
        throw std::invalid_argument("Invalid value for --aux_type " + aux_type);

    if(arg.swizzle_a
       && (arg.transA != 'T' || arg.transB != 'N'
           || (arg.a_type != string_to_hip_datatype("f16_r")
               && arg.a_type != string_to_hip_datatype("f8_fnuz_r")
               && arg.a_type != string_to_hip_datatype("f8_r")
               && arg.a_type != string_to_hip_datatype("bf16_r")
               && arg.a_type != string_to_hip_datatype("f6_r")
               && arg.a_type != string_to_hip_datatype("bf6_r")
               && arg.b_type != string_to_hip_datatype("f4_r"))))
    {
        hipblaslt_cerr << "For swizzle-A, problem type must be FP16 or BF16 or FP8 or FP4 or FP6 TN"
                       << std::endl;
        return 1;
    }

    if(arg.swizzle_b
       && (arg.transA != 'T' || arg.transB != 'N'
           || (arg.b_type != string_to_hip_datatype("f16_r")
               && arg.b_type != string_to_hip_datatype("f8_fnuz_r")
               && arg.b_type != string_to_hip_datatype("f8_r")
               && arg.b_type != string_to_hip_datatype("bf16_r")
               && arg.b_type != string_to_hip_datatype("f6_r")
               && arg.b_type != string_to_hip_datatype("bf6_r")
               && arg.b_type != string_to_hip_datatype("f4_r"))))
    {
        hipblaslt_cerr << "For swizzle-B, problem type must be FP16 or BF16 or FP8 or FP4 or FP6 TN"
                       << std::endl;
        return 1;
    }

    auto scaleInt2Enum = [](int s) {
        if(s == 0)
            return hipblaslt_scaling_format::none;
        if(s == 1)
            return hipblaslt_scaling_format::Scalar;
        if(s == 2)
            return hipblaslt_scaling_format::Vector;
        if(s == 3)
            return hipblaslt_scaling_format::Block_32_UE8M0;
        if(s == 4)
            return hipblaslt_scaling_format::Block_16_UE8M0;
        if(s == 5)
            return hipblaslt_scaling_format::Block_32_UE4M3;
        if(s == 6)
            return hipblaslt_scaling_format::Block_16_UE4M3;
        if(s == 7)
            return hipblaslt_scaling_format::Block_32_UE5M3;
        if(s == 8)
            return hipblaslt_scaling_format::Block_16_UE5M3;
        if(s == 1001)
            return hipblaslt_scaling_format::Block_32_UE8M0_32_8_EXT;
        if(s == 1018)
            return hipblaslt_scaling_format::Block_32_UE8M0_128_4_EXT;
        if(s == 1019)
            return hipblaslt_scaling_format::Block_128_UE8M0;
        // w4a16 group scales; numbered as hipblasLtMatmulMatrixScale_t.
        if(s >= 1006 && s <= 1017)
            return static_cast<hipblaslt_scaling_format>(s);
        return hipblaslt_scaling_format::none;
    };
    arg.scaleA = scaleInt2Enum(scaleAFormat);
    arg.scaleB = scaleInt2Enum(scaleBFormat);
    arg.scaleC = scaleCFormat;
    arg.scaleD = scaleDFormat;
    if(arg.batch_mode < 0 || arg.batch_mode > 1)
        throw std::invalid_argument("Invalid value for --batch_mode " + std::to_string(arg.batch_mode));
    /** Introduced this check to stay consistent with cublaslt behavior as documented at
     *  https://docs.nvidia.com/cuda/cublas/#narrow-precision-data-types-usage under the 
     *  Notes Section.
     */
    if(arg.batch_mode == 1 && (arg.scaleA == hipblaslt_scaling_format::Vector
                            || arg.scaleA == hipblaslt_scaling_format::Block_32_UE8M0
                            || arg.scaleA == hipblaslt_scaling_format::Block_16_UE8M0
                            || arg.scaleA == hipblaslt_scaling_format::Block_32_UE4M3
                            || arg.scaleA == hipblaslt_scaling_format::Block_16_UE4M3
                            || arg.scaleA == hipblaslt_scaling_format::Block_32_UE5M3
                            || arg.scaleA == hipblaslt_scaling_format::Block_16_UE5M3
                            || arg.scaleA == hipblaslt_scaling_format::Block_32_UE8M0_32_8_EXT
                            || arg.scaleA == hipblaslt_scaling_format::Block_128_UE8M0
                            || arg.scaleA == hipblaslt_scaling_format::Block_32_UE8M0_128_4_EXT))
        throw std::invalid_argument("Only Tensorwide scaling is supported when batch_mode is HIPBLASLT_BATCH_MODE_POINTER_ARRAY (General Batched Gemm) for matrix A.");
    if(arg.batch_mode == 1 && (arg.scaleB == hipblaslt_scaling_format::Vector
                            || arg.scaleB == hipblaslt_scaling_format::Block_32_UE8M0
                            || arg.scaleB == hipblaslt_scaling_format::Block_16_UE8M0
                            || arg.scaleB == hipblaslt_scaling_format::Block_32_UE4M3
                            || arg.scaleB == hipblaslt_scaling_format::Block_16_UE4M3
                            || arg.scaleB == hipblaslt_scaling_format::Block_32_UE5M3
                            || arg.scaleB == hipblaslt_scaling_format::Block_16_UE5M3
                            || arg.scaleB == hipblaslt_scaling_format::Block_32_UE8M0_32_8_EXT
                            || arg.scaleB == hipblaslt_scaling_format::Block_128_UE8M0
                            || arg.scaleB == hipblaslt_scaling_format::Block_32_UE8M0_128_4_EXT))
        throw std::invalid_argument("Only Tensorwide scaling is supported when batch_mode is HIPBLASLT_BATCH_MODE_POINTER_ARRAY (General Batched Gemm) for matrix B.");

    // Block scaling only allows F8/F6/F4
    if(isBlockScaling(arg.scaleA))
    {
        if(arg.a_type != HIP_R_8F_E4M3 && arg.a_type != HIP_R_8F_E5M2
           && arg.a_type != HIP_R_4F_E2M1 && arg.a_type != HIP_R_6F_E2M3
           && arg.a_type != HIP_R_6F_E3M2)
            throw std::invalid_argument("Invalid a_type for block scaling format: "s
                                        + hip_datatype_to_string(arg.a_type));
    }
    if(isBlockScaling(arg.scaleB))
    {
        if(arg.b_type != HIP_R_8F_E4M3 && arg.b_type != HIP_R_8F_E5M2
           && arg.b_type != HIP_R_4F_E2M1 && arg.b_type != HIP_R_6F_E2M3
           && arg.b_type != HIP_R_6F_E3M2)
            throw std::invalid_argument("Invalid b_type for block scaling format: "s
                                        + hip_datatype_to_string(arg.b_type));
    }
    if(isBlockScaling(arg.scaleA) || isBlockScaling(arg.scaleB))
    {
        if(arg.compute_type != HIPBLAS_COMPUTE_32F)
            throw std::invalid_argument("Block scaling only supports f32 as compute type not "s
                                        + compute_type);

        // For C and D, only F32/BF16/F16 allowed when A or B is block scaling format
        if(arg.c_type != HIP_R_32F && arg.c_type != HIP_R_16F && arg.c_type != HIP_R_16BF)
            throw std::invalid_argument("Invalid c_type for block scaling format: "s
                                        + hip_datatype_to_string(arg.c_type));
        if(arg.d_type != HIP_R_32F && arg.d_type != HIP_R_16F && arg.d_type != HIP_R_16BF)
            throw std::invalid_argument("Invalid d_type for block scaling format: "s
                                        + hip_datatype_to_string(arg.d_type));
    }

    // Require int4 A, 16-bit B, and group scales together.
    {
        const auto encoding = string_to_int4_encoding(int4_encoding);
        if(encoding == HIPBLASLT_INT4_ENCODING_END_EXT)
            throw std::invalid_argument("Invalid --int4_encoding "s + int4_encoding
                                        + "; expected one of " + c_int4_encoding_names);
        arg.int4_encoding = static_cast<int32_t>(encoding);

        // w4a16 modes are A-only; reject here rather than surface a bare B_SCALE_MODE status.
        if(isW4A16Scaling(arg.scaleB))
            throw std::invalid_argument(
                "--scaleB does not accept the w4a16 group-scale modes 1006..1017; got "s
                + std::to_string(static_cast<int>(arg.scaleB)));

        const bool int4A = (arg.a_type == HIP_R_4I);
        if(int4A != isW4A16Scaling(arg.scaleA))
            throw std::invalid_argument(
                "w4a16 needs --a_type i4_r together with --scaleA 1006..1017; got --a_type "s
                + hip_datatype_to_string(arg.a_type) + " --scaleA "
                + std::to_string(static_cast<int>(arg.scaleA)));
        if(int4A)
        {
            if(arg.b_type != HIP_R_16BF && arg.b_type != HIP_R_16F)
                throw std::invalid_argument("w4a16 requires --b_type bf16_r or f16_r, got "s
                                            + hip_datatype_to_string(arg.b_type));
        }
    }

    if(arg.M[0] < 0)
        throw std::invalid_argument("Invalid value for -m " + std::to_string(arg.M[0]));
    if(arg.N[0] < 0)
        throw std::invalid_argument("Invalid value for -n " + std::to_string(arg.N[0]));
    if(arg.K[0] < 0)
        throw std::invalid_argument("Invalid value for -k " + std::to_string(arg.K[0]));

    int copied = snprintf(arg.function, sizeof(arg.function), "%s", function.c_str());
    if(copied <= 0 || copied >= sizeof(arg.function))
        throw std::invalid_argument("Invalid value for --function");

    if(arg.skip_slow_solution_ratio < 0 || arg.skip_slow_solution_ratio > 1)
        throw std::invalid_argument(
            "Valid value for --skip_slow_solution_ratio is in range (0.0 ~ 1.0).");

    if(arg.algo_method == 2 && hipblaslt_bench_options::skip_faulting_solutions())
        throw std::invalid_argument(
            "--skip_faulting_solutions needs more than one solution to time, not --algo_method index");

    if(hipblaslt_bench_options::post_bench_verify_iters() < 0)
        throw std::invalid_argument("--post_bench_verify_iters must be 0 or more");
    if(hipblaslt_bench_options::post_bench_verify_iters() > 0 && arg.c_equal_d && arg.beta != 0)
        throw std::invalid_argument("--post_bench_verify_iters does not support --c_equal_d with "
                                    "a nonzero beta, since each launch then reads the D the "
                                    "previous launch wrote");

    if(verify || ulp || hipblaslt_bench_options::post_bench_verify_iters() > 0)
    {
        arg.norm_check     = 1;
        arg.allclose_check = 1;
    }
    if(ulp)
    {
        arg.ulp_check = 1;
    }

    arg.api_method = api_method;
    switch(api_method)
    {
    case 0:
    case kApiMethodGroupedC:
        arg.use_ext            = false;
        arg.use_ext_setproblem = false;
        break;
    case 1:
        arg.use_ext            = true;
        arg.use_ext_setproblem = false;
        break;
    case 2:
        arg.use_ext            = true;
        arg.use_ext_setproblem = true;
        break;
    default:
        throw std::invalid_argument("Invalid value for api_method: " + std::to_string(api_method));
        break;
    }

    arg.norm_check_assert = false;
    if(hipblaslt_bench_options::skip_faulting_solutions()
       && !hipblaslt_bench_options::search_progress_path())
        return search_in_child_processes(argv);
    return verification_exit(run_bench_test(arg, filter, any_stride, props));
}
catch(const std::invalid_argument& exp)
{
    hipblaslt_cerr << exp.what() << std::endl;
    return -1;
}
catch(const std::runtime_error& exp)
{
    hipblaslt_cerr << exp.what() << std::endl;
    return -1;
}
