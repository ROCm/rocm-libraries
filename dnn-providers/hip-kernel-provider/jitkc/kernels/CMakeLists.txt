# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
# Native kernels by family, built against jitkc like any external kernel tree. It uses only the jitkc
# package interface: find_package(jitkc) when configured on its own (cmake -S kernels -DCMAKE_PREFIX_PATH=<jitkc
# install>), or the same targets, variables and functions that jitkc's own build defines when it adds this
# directory (JITKC_BUILD_KERNEL_TREES).
#
# Tests (labels kernels plus nogpu / gpu / slow):
#   jitkc_test_<name>          <family>/tests/test_<name>.cpp, each run on its family directory (jitkc_add_kernel_tests)
#   jitkc_kernels_tree         layout, operations stated once, test files and NOTES.md (check_kernel_tree.py)
#   jitkc_kernels_budgets      resource budgets and the codegen change report for every kernel (golden.py)
#   jitkc_kernels_determinism  every kernel compiles byte-identically across processes (check_determinism.py)
#   jitkc_kernels_isa_listing  every kernel's --emit isa is LLVM's listing of the shipped code (check_isa_listing.py)
#   jitkc_kernels_run_dry      every kernel naming an operation validates, compiles and binds (run_cases.py --dry-run)
#   jitkc_kernels_flydsl_sdpa_cdna_{descriptor,catalog}  the generated descriptor and catalog are up to date
#   jitkc_kernels_flydsl_sdpa_cdna_binding  its sdpa_fwd binding packs the provider engine's kernel arguments
#   jitkc_kernels_run_gpu      jitkc-tools run on one kernel per family against its reference (tests/run_cases.json)
cmake_minimum_required(VERSION 3.25)
project(jitkc_kernels LANGUAGES C CXX)
if(NOT TARGET jitkc::jitkc)
  find_package(jitkc REQUIRED)
  enable_testing()
endif()
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

foreach(family attention conv norm)
  jitkc_add_kernel_tests(DIR ${family}/tests ROOT ${family} LABELS kernels)
endforeach()

if(Python3_FOUND)
  set(_py ${Python3_EXECUTABLE})
  set(_t ${JITKC_TOOLS_DIR})
  set(_k ${CMAKE_CURRENT_SOURCE_DIR})
  add_test(NAME jitkc_kernels_tree COMMAND ${_py} ${_t}/check_kernel_tree.py ${_k})
  set_tests_properties(jitkc_kernels_tree PROPERTIES LABELS "nogpu;kernels" TIMEOUT 120)
  add_test(NAME jitkc_kernels_budgets COMMAND ${_py} ${_t}/golden.py check ${JITKC_ROOT} ${_k} --rocm ${JITKC_ROCM_PATH})
  set_tests_properties(jitkc_kernels_budgets PROPERTIES LABELS "nogpu;kernels" TIMEOUT 900)
  add_test(NAME jitkc_kernels_determinism COMMAND ${_py} ${_t}/check_determinism.py ${JITKC_ROOT} ${_k})
  set_tests_properties(jitkc_kernels_determinism PROPERTIES LABELS "nogpu;slow;kernels" TIMEOUT 3600)
  add_test(NAME jitkc_kernels_isa_listing COMMAND ${_py} ${_t}/check_isa_listing.py ${JITKC_ROOT} ${_k})
  set_tests_properties(jitkc_kernels_isa_listing PROPERTIES LABELS "nogpu;slow;kernels" TIMEOUT 1800)
  add_test(NAME jitkc_kernels_run_dry COMMAND ${_py} ${_t}/run_cases.py ${JITKC_ROOT} --dry-run ${_k})
  set_tests_properties(jitkc_kernels_run_dry PROPERTIES LABELS "nogpu;kernels" TIMEOUT 900)
  # flydsl_sdpa_cdna's descriptor and catalog are generated: from its generator, and from FlyDSL's instance lists,
  # which the hip kernel provider holds beside this tree (checked only where they are present).
  set(_fwd_prefill ${_k}/attention/fwd_prefill_flydsl)
  add_test(NAME jitkc_kernels_flydsl_sdpa_cdna_descriptor COMMAND ${_py} ${_fwd_prefill}/gen_descriptor.py --check)
  set_tests_properties(jitkc_kernels_flydsl_sdpa_cdna_descriptor PROPERTIES LABELS "nogpu;kernels" TIMEOUT 60)
  add_test(NAME jitkc_kernels_flydsl_sdpa_cdna_binding
           COMMAND ${_py} ${_k}/attention/tests/check_flydsl_sdpa_cdna_binding.py ${JITKC_ROOT})
  set_tests_properties(jitkc_kernels_flydsl_sdpa_cdna_binding PROPERTIES LABELS "nogpu;kernels" TIMEOUT 600)
  get_filename_component(_flydsl ${_k}/../../flydsl ABSOLUTE)
  if(EXISTS ${_flydsl}/generators/_instances.py)
    add_test(NAME jitkc_kernels_flydsl_sdpa_cdna_catalog
             COMMAND ${_py} ${_fwd_prefill}/gen_catalog.py --flydsl ${_flydsl} --check)
    set_tests_properties(jitkc_kernels_flydsl_sdpa_cdna_catalog PROPERTIES LABELS "nogpu;kernels" TIMEOUT 60)
  endif()
  if(JITKC_HIP_LIB)
    add_test(NAME jitkc_kernels_run_gpu COMMAND ${_py} ${_t}/run_cases.py ${JITKC_ROOT} ${_k}/tests/run_cases.json
                                              --target ${JITKC_TEST_TARGET})
    set_tests_properties(jitkc_kernels_run_gpu PROPERTIES LABELS "gpu;kernels" RESOURCE_LOCK gpu TIMEOUT 1200)
  endif()
endif()

jitkc_kernel_tree_test_environment()
