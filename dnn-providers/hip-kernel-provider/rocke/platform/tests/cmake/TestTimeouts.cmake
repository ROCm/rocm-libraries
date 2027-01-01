# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
#
# The CTest TIMEOUT of every rocKE test entry, build tree and installed tree.
# Included from platform/CMakeLists.txt before any test is registered, so the
# limits reach tests/, library/cpp/tests/ and library/tests/ctest_lists.cmake.
#
# One generous limit per class of entry, not one tuned limit per entry. An
# entry takes the limit of its class:
#
#   quick      an entry the quick tier runs: a native unit-test binary, or a
#              host enablement check of the installed package
#   cpu        host Python or a native C++ binary; no compiler, no GPU
#   toolchain  also runs or probes the compiler (COMGR, hipcc, llvm-objdump):
#              its environment carries the compiler tools, or it measures them
#   gpu        launches kernels on a GPU
#   scheduled  a toolchain or GPU entry that only the comprehensive tier runs
#
# Each limit sits well above the slowest entry of its class seen on the slowest
# CI runners, so a limit fails an entry only when it hangs. A tight limit per
# entry turned runner speed into red runs: every recurring CI flake of these
# entries was a time limit. When an entry nears its class limit, make it
# cheaper or split it; do not raise the limit for one entry.
#
# Each limit is also at most the cap of the cheapest CI tier whose entries take
# it: twice the tier's rocKE time budget per shard (rocke/tools/
# check_entry_times.py, CI_TIERS and TIMEOUT_CAP_FACTOR; TESTING.md section
# 5.0.3). So a hang ends its entry, named in the CI log, well inside the CI
# step, and the shard's other entries still run. That check fails an entry
# whose TIMEOUT is over the cap of a tier that runs it.
#
#   quick                 the quick cap, 2 x quick's budget (Q1)
#   cpu, toolchain, gpu   at most the standard cap, 2 x standard's budget (S4)
#
# The comprehensive tier has no rocKE budget yet, so it has no cap either: its
# scheduled entries and the counted compiler gate below keep their limits.
set(ROCKE_TEST_TIMEOUT_QUICK 60)
set(ROCKE_TEST_TIMEOUT_CPU 900)
set(ROCKE_TEST_TIMEOUT_TOOLCHAIN 1080)
set(ROCKE_TEST_TIMEOUT_GPU 1080)
set(ROCKE_TEST_TIMEOUT_SCHEDULED 1800)
# rocke_library_counted_compiler_gate compiles and disassembles the full
# counted-sync matrix and runs only in the comprehensive and full tiers.
set(ROCKE_TEST_TIMEOUT_COUNTED_COMPILER_GATE 7200)

# The per-test limit of the GPU pytest entries (platform/CMakeLists.txt,
# _ROCKE_INSTALLED_PYTEST_GPU_TEST_LIMIT, says why): a small part of a CI
# shard's time budget, so a stalled test fails under its own name long before
# the shard runs out of time. A GPU test that needs more than half of it
# declares its slowest measured CI time with the rocke_measured_seconds mark,
# which raises that test's limit alone (rocke.tests.item_time_limit).
set(ROCKE_TEST_ITEM_TIMEOUT_GPU 120)

# Give every test the calling directory registered without a TIMEOUT the quick
# limit. Call it after the directory's registrations. It covers the native C++
# unit-test binaries, which the quick tier runs, so their many registrations
# need not repeat the limit; a test of another class sets its limit where it is
# registered. It must run in the directory that registered the tests: before
# CMake 3.28 a directory can set properties only on its own tests.
function(rocke_set_quick_timeout_on_untimed_tests)
  get_property(_rocke_tests DIRECTORY PROPERTY TESTS)
  foreach(_rocke_test IN LISTS _rocke_tests)
    get_test_property(${_rocke_test} TIMEOUT _rocke_timeout)
    if(NOT _rocke_timeout)
      set_tests_properties(${_rocke_test} PROPERTIES TIMEOUT ${ROCKE_TEST_TIMEOUT_QUICK})
    endif()
  endforeach()
endfunction()
