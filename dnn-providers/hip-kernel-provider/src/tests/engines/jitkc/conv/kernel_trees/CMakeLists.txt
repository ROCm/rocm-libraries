# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
# The jitkc convolution kernel tree: every family's kernels/ under src/engines/jitkc/conv, tested like any external
# kernel tree, through the jitkc package interface only. The hip kernel provider adds this directory with jitkc's own
# tests (HIPKERNELPROVIDER_JITKC_TESTS; hkp_add_jitkc_kernel_trees, docs/jitkc-engines.md), passing
# HKP_JITKC_ENGINES_DIR; it also configures on its own against an installed jitkc (find_package(jitkc)), with
# HKP_JITKC_CONV_DIR naming the tree.
#
# Tests (labels jitkc and jitkc_conv plus nogpu / gpu / slow):
#   jitkc_test_<name>        src/tests/engines/jitkc/conv/<family>/kernels/test_<name>.cpp (jitkc_add_kernel_tests),
#                            run on src/engines/jitkc/conv
#   jitkc_conv_tree          layout, operations stated once, test files and NOTES.md (check_kernel_tree.py)
#   jitkc_conv_budgets       resource budgets and the codegen change report (golden.py)
#   jitkc_conv_determinism   byte-identical compiles across processes (check_determinism.py)
#   jitkc_conv_isa_listing   --emit isa is LLVM's listing of the shipped code (check_isa_listing.py)
#   jitkc_conv_run_dry       every kernel naming an operation (or with a run file) validates, compiles and binds
#                            (run_cases.py --dry-run)
#   jitkc_conv_run_gpu       jitkc-tools run against the reference (common/kernels/run_cases.json and every
#                            <kernel>.cases.json)
cmake_minimum_required(VERSION 3.25)
project(jitkc_conv_kernel_tree LANGUAGES C CXX)
if(NOT TARGET jitkc::jitkc)
  find_package(jitkc REQUIRED)
  enable_testing()
endif()
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

get_filename_component(_tests "${CMAKE_CURRENT_SOURCE_DIR}/.." ABSOLUTE)
if(NOT HKP_JITKC_CONV_DIR AND HKP_JITKC_ENGINES_DIR)
  set(HKP_JITKC_CONV_DIR "${HKP_JITKC_ENGINES_DIR}/conv")
elseif(NOT HKP_JITKC_CONV_DIR)
  get_filename_component(HKP_JITKC_CONV_DIR "${_tests}/../../../../engines/jitkc/conv" ABSOLUTE)
endif()
get_filename_component(_hkp "${HKP_JITKC_CONV_DIR}/../../../.." ABSOLUTE)
set(_k ${HKP_JITKC_CONV_DIR})

file(GLOB _family_tests LIST_DIRECTORIES true "${_tests}/*/kernels")
foreach(_dir IN LISTS _family_tests)
  jitkc_add_kernel_tests(DIR ${_dir} ROOT ${_k} LABELS jitkc jitkc_conv INCLUDE_DIRS ${_tests}/common/kernels)
endforeach()

find_package(Python3 COMPONENTS Interpreter)
if(Python3_FOUND)
  set(_py ${Python3_EXECUTABLE})
  set(_t ${JITKC_TOOLS_DIR})
  # NOTES.md paths resolve against the provider's tree and jitkc's source tree (beside it, whether jitkc is
  # built here or installed: an install carries only part of kb/).
  add_test(NAME jitkc_conv_tree COMMAND ${_py} ${_t}/check_kernel_tree.py ${_k}
                                        --path-base ${_hkp} --path-base ${_hkp}/jitkc)
  set_tests_properties(jitkc_conv_tree PROPERTIES LABELS "jitkc;nogpu;jitkc_conv" TIMEOUT 300)
  # gfx1250 is a first-class target: checked beside golden.py's defaults (gfx1151, gfx11-generic, gfx942, gfx950).
  add_test(NAME jitkc_conv_budgets COMMAND ${_py} ${_t}/golden.py check ${JITKC_ROOT} ${_k} --rocm ${JITKC_ROCM_PATH}
           --targets gfx1151,gfx11-generic,gfx942,gfx950,gfx1250)
  set_tests_properties(jitkc_conv_budgets PROPERTIES LABELS "jitkc;nogpu;jitkc_conv" TIMEOUT 900)
  add_test(NAME jitkc_conv_determinism COMMAND ${_py} ${_t}/check_determinism.py ${JITKC_ROOT} ${_k})
  set_tests_properties(jitkc_conv_determinism PROPERTIES LABELS "jitkc;nogpu;slow;jitkc_conv" TIMEOUT 3600)
  add_test(NAME jitkc_conv_isa_listing COMMAND ${_py} ${_t}/check_isa_listing.py ${JITKC_ROOT} ${_k})
  set_tests_properties(jitkc_conv_isa_listing PROPERTIES LABELS "jitkc;nogpu;slow;jitkc_conv" TIMEOUT 3600)
  # gfx1250 last: the gfx1250-only kernels (conv_winograd_nd_fwd) compile nowhere else.
  add_test(NAME jitkc_conv_run_dry COMMAND ${_py} ${_t}/run_cases.py ${JITKC_ROOT} --dry-run ${_k}
                                           --targets gfx1151,gfx942,gfx1250)
  set_tests_properties(jitkc_conv_run_dry PROPERTIES LABELS "jitkc;nogpu;jitkc_conv" TIMEOUT 900)
  if(JITKC_HIP_LIB)
    jitkc_gpu_script_test(jitkc_conv_run_gpu 1200 ${_py} ${_t}/run_cases.py ${JITKC_ROOT}
                          ${_tests}/common/kernels/run_cases.json ${_k} --target ${JITKC_TEST_TARGET})
    # Unbuffered, so a case that hangs past the timeout still leaves the cases before it in the log.
    set_property(TEST jitkc_conv_run_gpu APPEND PROPERTY LABELS jitkc jitkc_conv)
    set_tests_properties(jitkc_conv_run_gpu PROPERTIES ENVIRONMENT PYTHONUNBUFFERED=1)
  endif()
endif()

jitkc_kernel_tree_test_environment()
