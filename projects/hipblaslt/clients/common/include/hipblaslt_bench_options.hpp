/*******************************************************************************
 *
 * Copyright © Advanced Micro Devices, Inc., or its affiliates.
 * SPDX-License-Identifier: MIT
 *
 *******************************************************************************/
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <utility>
#include <vector>

struct Arguments;

// Process-wide CLI settings for hipblaslt-bench. apply_to resolves the settings
// represented in Arguments before a benchmark case enters the shared client code.
//
// cotenant_cus is the workgroup count of a busy kernel kept resident on a separate
// stream during timed runs (0 disables it); cotenant_max_occupancy caps its
// workgroups per CU through LDS reservation.
//
// sm_count_target sets the handle's compute-unit target for both C and C++ problems.
// streamk_tile_scheduling_mode sets the matmul descriptor, C++ GEMM instance,
// and C++ heuristic preference as a tri-state {0=OFF, 1=ON, 2=AUTO}.
// The resolved mode defaults to -1
// ("unset"): a negative value tells the bench to leave the setting untouched
// so the library default applies. streamk_tile_scheduling_mode_str() holds the raw
// CLI token (off|on|auto or 0|1|2) before client.cpp resolves it.
//
// uniform_summation_order is {0=off, 1=on, -1=unspecified}. apply_to preserves an
// explicit case value and otherwise uses the CLI value. The client handle applies
// the resolved request; leaving both inputs unspecified keeps the library default.
//
// verification_failures counts the -v checks of D that failed: one per gemm, per solution,
// for each of the norm and allclose checks, plus one per solution whose post_bench_verify_iters
// relaunches differed from the first launch (however many gemms or relaunches differed), plus
// one per solution whose uniform_check failed with uniform summation order on. With
// verify_strict set, verification_exit_code turns a run that would exit 0 into exit code 2 when
// any check of D failed. apply_to enables these checks for every case when verify_strict
// is set, even if a case disables them; strict verification is a run-wide requirement.
// extra_check_failures counts the failed norm checks of E, the bias gradient and amaxD,
// which do not affect the exit code; reported_failures is the sum of both.
//
// post_bench_verify_iters is the number of untimed relaunches of each solution after timing
// (0 turns them off); every relaunch must give the same D, bit for bit, as the first launch.
//
// icache_rotate is the number of extra copies of every code object the library loads and
// rotates through, one per kernel launch, so that every launch starts with a cold instruction
// cache. apply_icache_rotate rejects a value outside [0, icache_rotate_max] and, for a positive
// one, sets HIPBLASLT_ICACHE_ROTATE_COPIES, which the library reads when it first sets up a
// device, before the first GEMM. 0 leaves the environment as it is, and takes a valid value
// already there into icache_rotate, so the run reports the copies the library uses. A positive
// icache_rotate adds an icache_rotate column to the results.
//
// skip_faulting_solutions times the solutions of a problem in child hipblaslt-bench processes,
// since a solution that faults, for example with a GPU memory access fault, ends the process that
// runs it. search_in_children is the parent's side. It starts one child at a time through
// run_child, which sets the given "NAME=value" variables in the child's environment and returns
// how the child ended. The variables are the search_*_env ones: the solutions to leave out
// (search_skip), the position to continue at (search_start) and the fastest solution measured so
// far (search_keep_index), which apply_search_child_environment reads in the child.
//
// The child writes its progress, one record per line, to the file in search_progress_env: "list"
// and the solution indices left after search_skip, "start", the index and kernel name of each
// solution before it is prepared, "result", the index and median microseconds of each solution
// measured, and "end" once every solution has run. begin_search writes the list and returns the
// positions the child times: position 0, search_keep_index, and those from search_start on. A
// child that stops after a "start" without an "end" ended on that solution: the parent reports it,
// adds it to search_skip, and starts the next child at next_solution_start. The child that reaches
// "end" picks the winner among every solution that ran. search_in_children returns the exit code
// of the last child, or 128 plus the number of the signal that ended it.
// search_test_fault_env lists solution indices at which a child aborts, for testing.
namespace hipblaslt_bench_options
{
    // Same limit as the library's for HIPBLASLT_ICACHE_ROTATE_COPIES.
    constexpr int32_t icache_rotate_max = 1024;
    int32_t&          icache_rotate();
    void              apply_icache_rotate();

    int32_t&     cotenant_cus();
    int32_t&     cotenant_max_occupancy();
    int32_t&     sm_count_target();
    int32_t&     streamk_tile_scheduling_mode();
    std::string& streamk_tile_scheduling_mode_str();
    std::string& hybrid_assignment_policy_str();
    int32_t resolve_hybrid_assignment_policy(std::string const& canonical,
                                            std::string legacy);
    int32_t&     uniform_summation_order();
    std::string& uniform_summation_order_str();
    bool&        verify_strict();
    int64_t&     verification_failures();
    int64_t&     extra_check_failures();
    int64_t      reported_failures();
    int          verification_exit_code(int ret);
    // Defined in hipblaslt_arguments.cpp because tensilelite-tests compiles
    // hipblaslt_bench_options.cpp without the headers required by Arguments.
    void         apply_to(Arguments& arg);
    int32_t&     post_bench_verify_iters();

    inline constexpr char search_progress_env[]   = "HIPBLASLT_BENCH_SEARCH_PROGRESS";
    inline constexpr char search_skip_env[]       = "HIPBLASLT_BENCH_SEARCH_SKIP";
    inline constexpr char search_start_env[]      = "HIPBLASLT_BENCH_SEARCH_START";
    inline constexpr char search_keep_env[]       = "HIPBLASLT_BENCH_SEARCH_KEEP";
    inline constexpr char search_test_fault_env[] = "HIPBLASLT_BENCH_SEARCH_TEST_FAULT";

    struct SearchProgress
    {
        std::vector<int32_t>                    list;
        int32_t                                 started = -1;
        std::string                             started_kernel;
        bool                                    finished = false;
        std::vector<std::pair<int32_t, double>> results;
    };

    // How a child ended: with an exit code or, when signaled, by the signal with that number.
    struct SearchChildExit
    {
        bool signaled = false;
        int  code     = 0;
    };
    using SearchChildRunner = std::function<SearchChildExit(std::vector<std::string> const&)>;

    bool&                 skip_faulting_solutions();
    std::vector<int32_t>  parse_solution_indices(std::string const& list);
    std::vector<int32_t>& search_skip();
    bool                  is_skipped_solution(int32_t index);
    int32_t&              search_start();
    int32_t&              search_keep_index();
    const char*           search_progress_path();
    void                  apply_search_child_environment();
    std::vector<size_t>   begin_search(std::vector<int32_t> const& indices);
    void                  record_search_start(int32_t index, std::string const& kernel);
    void                  record_search_result(int32_t index, double median_us);
    void                  record_search_end();
    SearchProgress        parse_search_progress(std::string const& text);
    int32_t next_solution_start(std::vector<int32_t> const& list, int32_t start, int32_t faulted);
    int     search_in_children(std::string const&                             progress_path,
                               SearchChildRunner const&                       run_child,
                               std::function<void(std::string const&)> const& print_line);
}
