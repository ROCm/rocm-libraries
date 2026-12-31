# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

get_filename_component(_rocm_libraries_root "${CMAKE_CURRENT_LIST_DIR}/../../.." ABSOLUTE)

find_package(Python3 COMPONENTS Interpreter)

add_test(
    NAME shared_ctest_optional_args_scope
    COMMAND
        ${CMAKE_COMMAND} -S "${CMAKE_CURRENT_LIST_DIR}/optional_args_scope" -B
        "${CMAKE_CURRENT_BINARY_DIR}/optional_args_scope"
        -DROCM_LIBRARIES_ROOT=${_rocm_libraries_root}
)

if(Python3_FOUND)
    foreach(_parser test ctest catch2)
        add_test(
            NAME shared_ctest_parse_${_parser}_categories_unit
            COMMAND
                ${Python3_EXECUTABLE} -m unittest discover -v
                -s "${CMAKE_CURRENT_LIST_DIR}"
                -p "test_parse_${_parser}_categories.py"
        )
    endforeach()

    # What configuring a project does when a category function's parser fails on its
    # input: a rejected YAML or argument (parser status 2) has to stop the configure with
    # the parser's message, for every function that runs a parser, because a warning would
    # register the tests without their tier labels; any other failure (here an unreadable
    # file, status 1) has to stay a warning. expect_configure.cmake checks the exit status
    # as well as the message, which PASS_REGULAR_EXPRESSION would not.
    # Each entry: test name | CATEGORY_API | expected result | expected message
    set(
        _category_parse_failure_cases
        "shared_ctest_invalid_config_is_fatal_gtest|gtest|failure|Invalid test categories YAML"
        "shared_ctest_invalid_config_is_fatal_catch2|catch2|failure|Invalid Catch2 test categories YAML"
        "shared_ctest_invalid_config_is_fatal_ctest|ctest|failure|Invalid test categories YAML"
        "shared_ctest_invalid_config_is_fatal_ctest_names|ctest_names|failure|Invalid test category names"
        "shared_ctest_other_failure_is_a_warning|unreadable|success|Failed to parse test categories YAML"
    )
    foreach(_case IN LISTS _category_parse_failure_cases)
        string(REPLACE "|" ";" _case "${_case}")
        list(GET _case 0 _name)
        list(GET _case 1 _api)
        list(GET _case 2 _expected_result)
        list(GET _case 3 _expected_message)
        add_test(
            NAME ${_name}
            COMMAND
                ${CMAKE_COMMAND}
                -DFIXTURE_SOURCE_DIR=${CMAKE_CURRENT_LIST_DIR}/category_parse_failure
                -DFIXTURE_BINARY_DIR=${CMAKE_CURRENT_BINARY_DIR}/${_name}
                -DROCM_LIBRARIES_ROOT=${_rocm_libraries_root} -DCATEGORY_API=${_api}
                -DEXPECTED_RESULT=${_expected_result} "-DEXPECTED_MESSAGE=${_expected_message}"
                -P "${CMAKE_CURRENT_LIST_DIR}/expect_configure.cmake"
        )
    endforeach()
endif()
