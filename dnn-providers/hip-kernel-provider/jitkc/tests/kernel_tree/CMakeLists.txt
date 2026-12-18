# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
# The kernel tree example: the smallest kernel tree, written as a separate project against the jitkc package interface
# only, as a tree outside jitkc is (a library's kernels, or the hip kernel provider's engines). It proves that interface:
# find_package(jitkc) when configured on its own (cmake -S tests/kernel_tree -DCMAKE_PREFIX_PATH=<jitkc install>), or
# the same targets, variables and functions that jitkc's own build defines when it adds this directory with its tests.
# Its kernels are jitkc's test kernels (../kernels); it adds no kernel of its own.
#
# Tests (label kernel_tree plus nogpu / gpu):
#   jitkc_test_rownorm         tests/test_rownorm.cpp on ../kernels (jitkc_add_kernel_tests; jitkc::test_support)
#   jitkc_kernel_tree_layout   layout, operations stated once, test files and NOTES.md (check_kernel_tree.py)
#   jitkc_kernel_tree_run_dry  every kernel naming an operation validates, compiles and binds (run_cases.py --dry-run)
#   jitkc_kernel_tree_run_gpu  jitkc-tools run on rownorm against its operation's reference (run_cases.json)
cmake_minimum_required(VERSION 3.25)
project(jitkc_kernel_tree LANGUAGES C CXX)
if(NOT TARGET jitkc::jitkc)
  find_package(jitkc REQUIRED)
  enable_testing()
endif()
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

get_filename_component(_k ${CMAKE_CURRENT_SOURCE_DIR}/../kernels ABSOLUTE)
jitkc_add_kernel_tests(DIR tests ROOT ${_k} LABELS kernel_tree)

if(Python3_FOUND)
  set(_py ${Python3_EXECUTABLE})
  set(_t ${JITKC_TOOLS_DIR})
  add_test(NAME jitkc_kernel_tree_layout COMMAND ${_py} ${_t}/check_kernel_tree.py ${_k})
  set_tests_properties(jitkc_kernel_tree_layout PROPERTIES LABELS "nogpu;kernel_tree" TIMEOUT 120)
  add_test(NAME jitkc_kernel_tree_run_dry COMMAND ${_py} ${_t}/run_cases.py ${JITKC_ROOT} --dry-run ${_k})
  set_tests_properties(jitkc_kernel_tree_run_dry PROPERTIES LABELS "nogpu;kernel_tree" TIMEOUT 900)
  if(JITKC_HIP_LIB)
    add_test(NAME jitkc_kernel_tree_run_gpu
             COMMAND ${_py} ${_t}/run_cases.py ${JITKC_ROOT} ${CMAKE_CURRENT_SOURCE_DIR}/run_cases.json
                     --target ${JITKC_TEST_TARGET})
    set_tests_properties(jitkc_kernel_tree_run_gpu PROPERTIES LABELS "gpu;kernel_tree" RESOURCE_LOCK gpu TIMEOUT 1200)
  endif()
endif()

jitkc_kernel_tree_test_environment()
