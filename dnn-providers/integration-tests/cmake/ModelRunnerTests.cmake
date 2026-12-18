# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

# ModelRunnerTests
# ----------------
#
# Helpers for hipdnn_model_runner_tests.

set(HIPDNN_MODEL_RUNNER_INSTALL_SUBDIR "hipdnn_integration_tests_ctest")

# ~~~
# hipdnn_model_runner_stage_models(<models source dir>)
#
# Copies <models source dir>/<op>/* to <build>/lib/integration-test-bundles/models/<op>/ at
# build time. The install(DIRECTORY) of lib/integration-test-bundles installs them.
# ~~~
function(hipdnn_model_runner_stage_models models_source_dir)
    file(GLOB_RECURSE _model_files CONFIGURE_DEPENDS
        LIST_DIRECTORIES false
        RELATIVE "${models_source_dir}"
        "${models_source_dir}/*")
    set(_outputs "")
    foreach(_file IN LISTS _model_files)
        set(_out "${CMAKE_BINARY_DIR}/lib/integration-test-bundles/models/${_file}")
        add_custom_command(
            OUTPUT "${_out}"
            COMMAND ${CMAKE_COMMAND} -E copy_if_different "${models_source_dir}/${_file}" "${_out}"
            DEPENDS "${models_source_dir}/${_file}"
            COMMENT "Staging model file ${_file}"
            VERBATIM)
        list(APPEND _outputs "${_out}")
    endforeach()
    add_custom_target(hipdnn_model_runner_models ALL
        DEPENDS ${_outputs}
        COMMENT "Staging model runner model files")
endfunction()

# Gives <test_name> the tier labels from test_categories_model_runner.yaml, then <labels>, and
# SKIP_RETURN_CODE 77. Returns the resulting label list in <out_var>. The source tree keeps the
# YAML in the parent directory of this file. The install tree keeps it next to this file.
function(_hipdnn_model_runner_label_test test_name labels out_var)
    if(NOT COMMAND apply_ctest_category_labels OR NOT Python3_FOUND)
        message(FATAL_ERROR "hipdnn_add_model_runner_test: the tier labels need Python3 and "
                            "shared/ctest/TestCategories.cmake in this directory scope.")
    endif()
    set(_yaml "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/test_categories_model_runner.yaml")
    if(NOT EXISTS "${_yaml}")
        get_filename_component(_yaml
            "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../test_categories_model_runner.yaml" ABSOLUTE)
    endif()
    if(NOT EXISTS "${_yaml}")
        message(FATAL_ERROR "hipdnn_add_model_runner_test: test_categories_model_runner.yaml not "
                            "found next to or above ${CMAKE_CURRENT_FUNCTION_LIST_DIR}")
    endif()
    apply_ctest_category_labels("${_yaml}" EXPLICIT_TESTS ${test_name})
    set_property(TEST ${test_name} APPEND PROPERTY LABELS ${labels})
    set_tests_properties(${test_name} PROPERTIES SKIP_RETURN_CODE 77)
    get_property(_labels TEST ${test_name} PROPERTY LABELS)
    set(${out_var} "${_labels}" PARENT_SCOPE)
endfunction()

# Appends an install-tree add_test() entry to the staging property of <subdir>.
function(_hipdnn_model_runner_stage_install test_name install_bin install_args labels subdir)
    set(_install_cmd "add_test(\"${test_name}\" \"${install_bin}\"")
    foreach(_arg IN LISTS install_args)
        string(APPEND _install_cmd " \"${_arg}\"")
    endforeach()
    string(APPEND _install_cmd ")\n")
    string(APPEND _install_cmd
        "set_tests_properties(\"${test_name}\" PROPERTIES LABELS \"${labels}\""
        " SKIP_RETURN_CODE 77)\n")
    set_property(GLOBAL APPEND_STRING
        PROPERTY "EXTERNAL_TEST_INSTALL_STAGING_${subdir}"
        "${_install_cmd}")
endfunction()

# ~~~
# hipdnn_add_model_runner_test(OP <op> TIER <tier>
#                              [GENERATOR <settings_stepwise_near_base|random>]
#                              [ENGINE <name> [PLUGIN_TARGET <target>] [TEST_CONFIG <toml>]
#                               [INSTALL_SUBDIR <subdir>] [CONFIG_INSTALL_DIR <dir>]
#                               [EXTRA_ARGS <arg>...]])
#
# Adds two CTests. The generated test runs `--op <op> --tier <tier> --cases generated --generator
# <generator>` (default generator: settings_stepwise_near_base); the pins test, named
# hipdnn_model_runner_<op>[_<engine>]_pins_<tier>, runs `--op <op> --tier <tier> --cases pins`.
# Each runs its whole tier. A call with TIER standard adds a third test, named
# hipdnn_model_runner_<op>[_<engine>]_gaps_standard, that runs `--op <op> --cases
# model-reference-gaps` (a gaps run has no tier). Without ENGINE the tests list the cases
# (--list). With ENGINE they run the cases against the engine. PLUGIN_TARGET gives --test-article,
# TEST_CONFIG gives --test-config, and EXTRA_ARGS follow them. test_categories_model_runner.yaml
# gives each test its tier labels: a generated or pins test the label of its tier only, a gaps
# test the labels standard, comprehensive and full. The other labels are model_runner, <op>, the
# case kind (generated, pins or gaps) and, with ENGINE, the engine name with each character
# outside [A-Za-z0-9_.-] changed to '_'. The install-tree entries have the same labels.
# They go to bin/<INSTALL_SUBDIR>/ (default hipdnn_integration_tests_ctest). The TOML is
# installed next to them, or to CONFIG_INSTALL_DIR (relative to the install prefix) when given.
# ~~~
# cmake-lint: disable=R0915
function(hipdnn_add_model_runner_test)
    cmake_parse_arguments(ARG ""
        "OP;TIER;GENERATOR;ENGINE;PLUGIN_TARGET;TEST_CONFIG;INSTALL_SUBDIR;CONFIG_INSTALL_DIR"
        "EXTRA_ARGS" ${ARGN})
    if(NOT ARG_OP OR NOT ARG_TIER MATCHES "^(quick|standard|comprehensive|full)$")
        message(FATAL_ERROR "hipdnn_add_model_runner_test: OP and TIER (quick, standard, "
                            "comprehensive or full) are required")
    endif()
    if(NOT ARG_GENERATOR)
        set(ARG_GENERATOR settings_stepwise_near_base)
    endif()
    if(NOT ARG_INSTALL_SUBDIR)
        set(ARG_INSTALL_SUBDIR "${HIPDNN_MODEL_RUNNER_INSTALL_SUBDIR}")
    endif()

    set(_labels model_runner ${ARG_OP})
    string(REGEX REPLACE "^_" "" _op_name "${ARG_OP}")

    set(_args "")
    set(_install_args "")
    set(_install_dest "${CMAKE_INSTALL_BINDIR}/${ARG_INSTALL_SUBDIR}")
    set(_synthetic_root "/__hipdnn_install_root__")
    file(RELATIVE_PATH _install_bin "${_synthetic_root}/${_install_dest}"
        "${_synthetic_root}/${CMAKE_INSTALL_BINDIR}/hipdnn_model_runner_tests${CMAKE_EXECUTABLE_SUFFIX}")
    if(ARG_ENGINE)
        string(REGEX REPLACE "[^A-Za-z0-9_.-]" "_" _engine_label "${ARG_ENGINE}")
        list(APPEND _labels ${_engine_label})
        set(_test_stem "hipdnn_model_runner_${_op_name}_${_engine_label}")
        list(APPEND _args --engine ${ARG_ENGINE})
        list(APPEND _install_args --engine ${ARG_ENGINE})
        if(ARG_PLUGIN_TARGET)
            file(RELATIVE_PATH _install_plugin "${_synthetic_root}/${_install_dest}"
                "${_synthetic_root}/${HIPDNN_RELATIVE_INSTALL_PLUGIN_ENGINE_DIR}/${CMAKE_SHARED_LIBRARY_PREFIX}${ARG_PLUGIN_TARGET}${CMAKE_SHARED_LIBRARY_SUFFIX}")
            list(APPEND _args --test-article $<TARGET_FILE:${ARG_PLUGIN_TARGET}>)
            list(APPEND _install_args --test-article ${_install_plugin})
        endif()
        if(ARG_TEST_CONFIG)
            get_filename_component(_config_name "${ARG_TEST_CONFIG}" NAME)
            set(_config_dest "${_install_dest}")
            if(ARG_CONFIG_INSTALL_DIR)
                set(_config_dest "${ARG_CONFIG_INSTALL_DIR}")
            endif()
            install(FILES "${ARG_TEST_CONFIG}" DESTINATION "${_config_dest}")
            file(RELATIVE_PATH _install_config "${_synthetic_root}/${_install_dest}"
                "${_synthetic_root}/${_config_dest}/${_config_name}")
            list(APPEND _args --test-config ${ARG_TEST_CONFIG})
            list(APPEND _install_args --test-config ${_install_config})
        endif()
        list(APPEND _args ${ARG_EXTRA_ARGS})
        list(APPEND _install_args ${ARG_EXTRA_ARGS})
    else()
        set(_test_stem "hipdnn_model_runner_${_op_name}")
        list(APPEND _args --list)
        list(APPEND _install_args --list)
    endif()

    set(_kinds generated pins)
    if(ARG_TIER STREQUAL "standard")
        list(APPEND _kinds gaps)
    endif()
    foreach(_kind IN LISTS _kinds)
        set(_common_args --op ${ARG_OP} --tier ${ARG_TIER})
        if(_kind STREQUAL "generated")
            set(_test_name "${_test_stem}_${ARG_TIER}")
            set(_kind_args --cases generated --generator ${ARG_GENERATOR})
        elseif(_kind STREQUAL "pins")
            set(_test_name "${_test_stem}_pins_${ARG_TIER}")
            set(_kind_args --cases pins)
        else()
            set(_test_name "${_test_stem}_gaps_${ARG_TIER}")
            set(_common_args --op ${ARG_OP})
            set(_kind_args --cases model-reference-gaps)
        endif()
        set(_test_args ${_common_args} ${_kind_args} ${_args})
        set(_test_install_args ${_common_args} ${_kind_args} ${_install_args})

        add_test(NAME ${_test_name} COMMAND hipdnn_model_runner_tests ${_test_args})
        _hipdnn_model_runner_label_test(${_test_name} "${_labels};${_kind}" _test_labels)

        _hipdnn_model_runner_stage_install("${_test_name}" "${_install_bin}"
            "${_test_install_args}" "${_test_labels}" "${ARG_INSTALL_SUBDIR}")
    endforeach()
endfunction()

# ~~~
# hipdnn_add_model_runner_schema_check(OP <op>)
#
# Adds the CTest hipdnn_model_runner_<op>_schema_check. It runs
# scripts/model_runner/schema_coverage.py --op <op> from the source tree and needs no GPU. The
# test exists in the build tree only. test_categories_model_runner.yaml gives it the labels
# standard, comprehensive and full; the others are model_runner, <op> and schema_check.
# ~~~
function(hipdnn_add_model_runner_schema_check)
    cmake_parse_arguments(ARG "" "OP" "" ${ARGN})
    if(NOT ARG_OP)
        message(FATAL_ERROR "hipdnn_add_model_runner_schema_check: OP is required")
    endif()
    set(_test_name "hipdnn_model_runner_${ARG_OP}_schema_check")
    add_test(NAME ${_test_name}
        COMMAND ${Python3_EXECUTABLE}
                "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../scripts/model_runner/schema_coverage.py"
                --op ${ARG_OP})
    _hipdnn_model_runner_label_test(${_test_name} "model_runner;${ARG_OP};schema_check" _labels)
endfunction()
