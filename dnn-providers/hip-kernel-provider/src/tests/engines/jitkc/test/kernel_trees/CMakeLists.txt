# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
# The test family's kernel tree: jitkc's generic test kernels (jitkc/tests/kernels), tested through the jitkc package
# interface only, as a family's kernel tree is. It proves that the provider discovers a family's kernel_trees/
# directory (hkp_add_jitkc_kernel_trees, cmake/HkpJitkcAot.cmake) and gives it that interface; it ships nothing. It
# also configures on its own against an installed jitkc (find_package(jitkc)).
#
# Tests (labels jitkc, kernel_tree and nogpu):
#   hkp_jitkc_test_kernel_tree_layout   layout, operations stated once, test files and NOTES.md (check_kernel_tree.py)
cmake_minimum_required(VERSION 3.25)
project(hkp_jitkc_test_kernel_tree LANGUAGES C CXX)
if(NOT TARGET jitkc::jitkc)
  find_package(jitkc REQUIRED)
  enable_testing()
endif()

get_filename_component(_k "${CMAKE_CURRENT_SOURCE_DIR}/../../../../../../jitkc/tests/kernels" ABSOLUTE)

find_package(Python3 COMPONENTS Interpreter)
if(Python3_FOUND)
  add_test(NAME hkp_jitkc_test_kernel_tree_layout
           COMMAND ${Python3_EXECUTABLE} ${JITKC_TOOLS_DIR}/check_kernel_tree.py ${_k})
  set_tests_properties(hkp_jitkc_test_kernel_tree_layout PROPERTIES LABELS "jitkc;nogpu;kernel_tree" TIMEOUT 120)
endif()

jitkc_kernel_tree_test_environment()
