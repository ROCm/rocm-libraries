/*******************************************************************************
 *
 * Copyright © Advanced Micro Devices, Inc., or its affiliates.
 * SPDX-License-Identifier: MIT
 *
 *******************************************************************************/
#pragma once

#include <cstdint>
#include <string>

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
// launch_prefetch_AB makes every GEMM launch ask the command processor to load A and B, or the
// first rows of large ones, into GL2 before the kernel starts (gfx1250). apply_launch_prefetch_AB
// rejects a value other than 0, 1 and 2 and sets HIPBLASLT_LAUNCH_PREFETCH_AB, which the library
// reads when it first sets up a device, before the first GEMM. An empty string, the default,
// leaves the environment as it is, and takes a valid value already there into launch_prefetch_AB.
// A value, 0 included, adds a launch_prefetch_AB column to the results.
namespace hipblaslt_bench_options
{
    // Same limit as the library's for HIPBLASLT_ICACHE_ROTATE_COPIES.
    constexpr int32_t icache_rotate_max = 1024;
    int32_t&          icache_rotate();
    void              apply_icache_rotate();

    std::string& launch_prefetch_AB();
    void         apply_launch_prefetch_AB();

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
    int32_t&     fast_accum();
    std::string& fast_accum_str();
    bool&        verify_strict();
    int64_t&     verification_failures();
    int64_t&     extra_check_failures();
    int64_t      reported_failures();
    int          verification_exit_code(int ret);
    // Defined in hipblaslt_arguments.cpp because tensilelite-tests compiles
    // hipblaslt_bench_options.cpp without the headers required by Arguments.
    void         apply_to(Arguments& arg);
    int32_t&     post_bench_verify_iters();
}
