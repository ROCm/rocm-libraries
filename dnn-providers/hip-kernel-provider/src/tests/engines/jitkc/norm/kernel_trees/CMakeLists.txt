# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
# The jitkc normalization kernel tree: every engine's kernels/ under src/engines/jitkc/norm, tested like any external
# kernel tree, through the jitkc package interface only. The hip kernel provider adds this directory with jitkc's own
# tests (_hkp_jitkc_add_kernel_trees, cmake/HkpJitkc.cmake), passing HKP_JITKC_ENGINES_DIR; it also configures on
# its own against an installed jitkc (find_package(jitkc)), with HKP_JITKC_ENGINES_DIR defaulting to the source tree
# beside this file.
#
# Tests (labels jitkc and jitkc_norm plus nogpu / gpu / slow):
#   jitkc_test_<name>        src/tests/engines/jitkc/norm/<engine>/kernels/test_<name>.cpp (jitkc_add_kernel_tests),
#                            run on src/engines/jitkc/norm
#   jitkc_norm_tree          layout, operations stated once, test files and NOTES.md (check_kernel_tree.py)
#   jitkc_norm_budgets       resource budgets and the codegen change report (golden.py)
#   jitkc_norm_determinism   byte-identical compiles across processes (check_determinism.py)
#   jitkc_norm_isa_listing   --emit isa is LLVM's listing of the shipped code (check_isa_listing.py)
#   jitkc_norm_run_dry       every kernel naming an operation validates, compiles and binds (run_cases.py --dry-run)
#   jitkc_norm_run_gpu       jitkc-tools run against the reference (every <kernel>.cases.json)
cmake_minimum_required(VERSION 3.25)
project(jitkc_norm_kernel_tree LANGUAGES C CXX)
if(NOT TARGET jitkc::jitkc)
  find_package(jitkc REQUIRED)
  enable_testing()
endif()
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

get_filename_component(_tests "${CMAKE_CURRENT_SOURCE_DIR}/.." ABSOLUTE)
if(NOT HKP_JITKC_ENGINES_DIR)
  get_filename_component(HKP_JITKC_ENGINES_DIR "${_tests}/../../../../engines/jitkc" ABSOLUTE)
endif()
set(_k ${HKP_JITKC_ENGINES_DIR}/norm)
get_filename_component(_hkp "${HKP_JITKC_ENGINES_DIR}/../../.." ABSOLUTE)

file(GLOB _engine_tests LIST_DIRECTORIES true "${_tests}/*/kernels")
foreach(_dir IN LISTS _engine_tests)
  jitkc_add_kernel_tests(DIR ${_dir} ROOT ${_k} LABELS jitkc jitkc_norm)
endforeach()

# Registered whatever the machine has: what a test needs is a jitkc prerequisite test (JitkcTesting.cmake), which
# jitkc_kernel_tree_test_environment() below makes every test require.
set(_py ${JITKC_PYTHON})
set(_t ${JITKC_TOOLS_DIR})
block()
  # NOTES.md paths resolve against the provider's tree and the parent of the knowledge base the jitkc package
  # exports (JITKC_KB_DIR: kb/ in the source tree here, <datadir>/jitkc/kb in an install), so `kb/...` citations
  # resolve either way.
  get_filename_component(_jitkc_base "${JITKC_KB_DIR}/.." ABSOLUTE)
  add_test(NAME jitkc_norm_tree COMMAND ${_py} ${_t}/check_kernel_tree.py ${_k}
                                        --path-base ${_hkp} --path-base ${_jitkc_base})
  set_tests_properties(jitkc_norm_tree PROPERTIES LABELS "jitkc;nogpu;jitkc_norm" TIMEOUT 300)
  add_test(NAME jitkc_norm_budgets COMMAND ${_py} ${_t}/golden.py check ${JITKC_ROOT} ${_k} --rocm ${JITKC_ROCM_PATH})
  set_tests_properties(jitkc_norm_budgets PROPERTIES LABELS "jitkc;nogpu;jitkc_norm" TIMEOUT 900)
  add_test(NAME jitkc_norm_determinism COMMAND ${_py} ${_t}/check_determinism.py ${JITKC_ROOT} ${_k})
  set_tests_properties(jitkc_norm_determinism PROPERTIES LABELS "jitkc;nogpu;slow;jitkc_norm" TIMEOUT 3600)
  add_test(NAME jitkc_norm_isa_listing COMMAND ${_py} ${_t}/check_isa_listing.py ${JITKC_ROOT} ${_k})
  set_tests_properties(jitkc_norm_isa_listing PROPERTIES LABELS "jitkc;nogpu;slow;jitkc_norm" TIMEOUT 1800)
  add_test(NAME jitkc_norm_run_dry COMMAND ${_py} ${_t}/run_cases.py ${JITKC_ROOT} --dry-run ${_k})
  set_tests_properties(jitkc_norm_run_dry PROPERTIES LABELS "jitkc;nogpu;jitkc_norm" TIMEOUT 900)
  jitkc_gpu_script_test(jitkc_norm_run_gpu 1200 ${_py} ${_t}/run_cases.py ${JITKC_ROOT} ${_k}
                        --target ${JITKC_TEST_TARGET})
  set_property(TEST jitkc_norm_run_gpu APPEND PROPERTY LABELS jitkc jitkc_norm)
  # Unbuffered, so a case that hangs past the timeout still leaves the cases before it in the log.
  set_tests_properties(jitkc_norm_run_gpu PROPERTIES ENVIRONMENT PYTHONUNBUFFERED=1)
endblock()

jitkc_kernel_tree_test_environment()
