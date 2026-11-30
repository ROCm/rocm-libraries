# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

# Configuring this project has to fail: the YAML below is one that the parser behind the
# selected CATEGORY_API rejects, and the function turns the parser's "invalid config"
# status into a configure error. ../CMakeLists.txt registers one test per API, which runs
# ../expect_configure_failure.cmake against this project.
#
# CATEGORY_API:
#   gtest        apply_test_category_labels()         an invalid gtest pattern
#   catch2       apply_catch2_test_category_labels()  an invalid Catch2 tag
#   ctest        apply_ctest_category_labels()        a top level that is not a mapping
#   ctest_names  get_ctest_category_names()           a top level that is not a mapping

cmake_minimum_required(VERSION 3.25.2)
project(shared-ctest-invalid-config-is-fatal LANGUAGES NONE)

if(NOT DEFINED ROCM_LIBRARIES_ROOT)
    get_filename_component(ROCM_LIBRARIES_ROOT "${CMAKE_CURRENT_LIST_DIR}/../../../.." ABSOLUTE)
endif()

include("${ROCM_LIBRARIES_ROOT}/shared/ctest/TestCategories.cmake")

set(_working_dir "${CMAKE_CURRENT_BINARY_DIR}/staging")
file(MAKE_DIRECTORY "${_working_dir}")

set(_yaml_file "${CMAKE_CURRENT_BINARY_DIR}/test_categories.yaml")

if(CATEGORY_API STREQUAL "gtest")
    file(
        WRITE
        "${_yaml_file}"
        [=[
test_categories:
  quick:
    test_patterns:
      - "Suite?.Test"
    labels:
      - quick
]=]
    )
    apply_test_category_labels(invalid_config_target "${_yaml_file}" "${_working_dir}")
elseif(CATEGORY_API STREQUAL "catch2")
    file(
        WRITE
        "${_yaml_file}"
        [=[
test_categories:
  quick:
    test_tags:
      - "not a tag"
    labels:
      - quick
]=]
    )
    apply_catch2_test_category_labels(invalid_config_target "${_yaml_file}" "${_working_dir}")
elseif(CATEGORY_API STREQUAL "ctest")
    file(WRITE "${_yaml_file}" "- quick\n- standard\n")
    apply_ctest_category_labels("${_yaml_file}")
elseif(CATEGORY_API STREQUAL "ctest_names")
    file(WRITE "${_yaml_file}" "- quick\n- standard\n")
    get_ctest_category_names("${_yaml_file}" _category_names)
else()
    message(FATAL_ERROR "CATEGORY_API has to be gtest, catch2, ctest or ctest_names, got '${CATEGORY_API}'")
endif()

# Reached only when the function above did not stop the configure.
message(STATUS "${CATEGORY_API} returned for an invalid YAML")
