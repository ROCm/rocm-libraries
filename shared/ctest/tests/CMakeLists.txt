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
    add_test(
        NAME shared_ctest_parse_test_categories_unit
        COMMAND
            ${Python3_EXECUTABLE} -m unittest discover -v
            -s "${CMAKE_CURRENT_LIST_DIR}"
            -p "test_parse_test_categories.py"
    )

    add_test(
        NAME shared_ctest_parse_ctest_categories_unit
        COMMAND
            ${Python3_EXECUTABLE} -m unittest discover -v
            -s "${CMAKE_CURRENT_LIST_DIR}"
            -p "test_parse_ctest_categories.py"
    )

    add_test(
        NAME shared_ctest_parse_catch2_categories_unit
        COMMAND
            ${Python3_EXECUTABLE} -m unittest discover -v
            -s "${CMAKE_CURRENT_LIST_DIR}"
            -p "test_parse_catch2_categories.py"
    )

    # Configuring a project whose category YAML the parser rejects has to fail, with the
    # parser's message, for every function that runs a parser. A warning would register
    # the tests without their tier labels. expect_configure_failure.cmake checks the exit
    # status as well as the message, which PASS_REGULAR_EXPRESSION would not.
    set(
        _invalid_config_cases
        "gtest|Invalid test categories YAML"
        "catch2|Invalid Catch2 test categories YAML"
        "ctest|Invalid test categories YAML"
        "ctest_names|Invalid test category names"
    )
    foreach(_case IN LISTS _invalid_config_cases)
        string(REPLACE "|" ";" _case "${_case}")
        list(GET _case 0 _api)
        list(GET _case 1 _expected_error)
        add_test(
            NAME shared_ctest_invalid_config_is_fatal_${_api}
            COMMAND
                ${CMAKE_COMMAND}
                -DFIXTURE_SOURCE_DIR=${CMAKE_CURRENT_LIST_DIR}/invalid_config_is_fatal
                -DFIXTURE_BINARY_DIR=${CMAKE_CURRENT_BINARY_DIR}/invalid_config_is_fatal_${_api}
                -DROCM_LIBRARIES_ROOT=${_rocm_libraries_root} -DCATEGORY_API=${_api}
                "-DEXPECTED_ERROR=${_expected_error}" -P
                "${CMAKE_CURRENT_LIST_DIR}/expect_configure_failure.cmake"
        )
    endforeach()
endif()
