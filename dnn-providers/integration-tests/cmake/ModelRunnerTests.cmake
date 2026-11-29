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

# Cumulative tier labels: a tier carries its own label and the labels of every tier above it.
function(_hipdnn_model_runner_tier_labels tier out_var)
    set(_tiers quick standard comprehensive full)
    list(FIND _tiers "${tier}" _index)
    if(_index LESS 0)
        message(FATAL_ERROR "hipdnn_add_model_runner_test: unknown TIER '${tier}'")
    endif()
    list(SUBLIST _tiers ${_index} -1 _labels)
    set(${out_var} "${_labels}" PARENT_SCOPE)
endfunction()

# ~~~
# hipdnn_add_model_runner_test(OP <op> TIER <tier> [GENERATOR <plan|poc|random>])
#
# Adds a CTest that runs `--op <op> --tier <tier> --increment --list --generator <generator>`
# (default generator: plan). Its labels are the
# cumulative tier labels plus model_runner and <op>. It also stages an install-tree entry for
# bin/hipdnn_integration_tests_ctest/.
# ~~~
function(hipdnn_add_model_runner_test)
    cmake_parse_arguments(ARG "" "OP;TIER;GENERATOR" "" ${ARGN})
    if(NOT ARG_OP OR NOT ARG_TIER)
        message(FATAL_ERROR "hipdnn_add_model_runner_test: OP and TIER are required")
    endif()

    _hipdnn_model_runner_tier_labels(${ARG_TIER} _labels)
    list(APPEND _labels model_runner ${ARG_OP})

    string(REGEX REPLACE "^_" "" _op_name "${ARG_OP}")
    set(_test_name "hipdnn_model_runner_${_op_name}_${ARG_TIER}")
    if(NOT ARG_GENERATOR)
        set(ARG_GENERATOR plan)
    endif()
    set(_args --op ${ARG_OP} --tier ${ARG_TIER} --increment --list --generator ${ARG_GENERATOR})

    add_test(NAME ${_test_name} COMMAND hipdnn_model_runner_tests ${_args})
    set_tests_properties(${_test_name} PROPERTIES LABELS "${_labels}")

    set(_install_cmd "add_test(\"${_test_name}\" \"../hipdnn_model_runner_tests${CMAKE_EXECUTABLE_SUFFIX}\"")
    foreach(_arg IN LISTS _args)
        string(APPEND _install_cmd " \"${_arg}\"")
    endforeach()
    string(APPEND _install_cmd ")\n")
    string(APPEND _install_cmd
        "set_tests_properties(\"${_test_name}\" PROPERTIES LABELS \"${_labels}\")\n")
    set_property(GLOBAL APPEND_STRING
        PROPERTY "EXTERNAL_TEST_INSTALL_STAGING_${HIPDNN_MODEL_RUNNER_INSTALL_SUBDIR}"
        "${_install_cmd}")
endfunction()
