# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
# Kernels brought in from other projects: the hip kernel provider's HIP kernels (hipdnn/), built against jitkc like
# any external kernel tree.
# It uses only the jitkc package interface: find_package(jitkc) when configured on its own, or the same
# targets, variables and functions that jitkc's own build defines when it adds this directory.
#
# Tests (labels ported plus nogpu / gpu / slow):
#   jitkc_test_<name>         hipdnn/tests (jitkc_add_kernel_tests), run on their directory
#   jitkc_ported_tree         layout, operations stated once, test files and NOTES.md (check_kernel_tree.py)
#   jitkc_ported_budgets      resource budgets and the codegen change report (golden.py)
#   jitkc_ported_determinism  byte-identical compiles across processes (check_determinism.py)
#   jitkc_ported_isa_listing  --emit isa is LLVM's listing of the shipped code (check_isa_listing.py)
#   jitkc_ported_run_dry      every port naming an operation (or with a run file) validates, compiles and binds
#                           (run_cases.py --dry-run)
#   jitkc_ported_run_gpu      jitkc-tools run against the reference (tests/run_cases.json)
cmake_minimum_required(VERSION 3.25)
project(jitkc_ported LANGUAGES C CXX)
if(NOT TARGET jitkc::jitkc)
  find_package(jitkc REQUIRED)
  enable_testing()
endif()
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

jitkc_add_kernel_tests(DIR hipdnn/tests ROOT hipdnn LABELS ported)

if(Python3_FOUND)
  set(_py ${Python3_EXECUTABLE})
  set(_t ${JITKC_TOOLS_DIR})
  set(_p ${CMAKE_CURRENT_SOURCE_DIR})
  set(_checked ${_p}/hipdnn)
  add_test(NAME jitkc_ported_tree COMMAND ${_py} ${_t}/check_kernel_tree.py ${_p})
  set_tests_properties(jitkc_ported_tree PROPERTIES LABELS "nogpu;ported" TIMEOUT 300)
  add_test(NAME jitkc_ported_budgets COMMAND ${_py} ${_t}/golden.py check ${JITKC_ROOT} ${_checked} --rocm ${JITKC_ROCM_PATH})
  set_tests_properties(jitkc_ported_budgets PROPERTIES LABELS "nogpu;ported" TIMEOUT 900)
  add_test(NAME jitkc_ported_determinism COMMAND ${_py} ${_t}/check_determinism.py ${JITKC_ROOT} ${_checked})
  set_tests_properties(jitkc_ported_determinism PROPERTIES LABELS "nogpu;slow;ported" TIMEOUT 3600)
  add_test(NAME jitkc_ported_isa_listing COMMAND ${_py} ${_t}/check_isa_listing.py ${JITKC_ROOT} ${_checked})
  set_tests_properties(jitkc_ported_isa_listing PROPERTIES LABELS "nogpu;slow;ported" TIMEOUT 1800)
  add_test(NAME jitkc_ported_run_dry COMMAND ${_py} ${_t}/run_cases.py ${JITKC_ROOT} --dry-run ${_p})
  set_tests_properties(jitkc_ported_run_dry PROPERTIES LABELS "nogpu;ported" TIMEOUT 900)
  if(JITKC_HIP_LIB)
    add_test(NAME jitkc_ported_run_gpu COMMAND ${_py} ${_t}/run_cases.py ${JITKC_ROOT} ${_p}/tests/run_cases.json
                                             --target ${JITKC_TEST_TARGET})
    set_tests_properties(jitkc_ported_run_gpu PROPERTIES LABELS "gpu;ported" RESOURCE_LOCK gpu TIMEOUT 1200)
  endif()
endif()

jitkc_kernel_tree_test_environment()
