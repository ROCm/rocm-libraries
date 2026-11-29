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
# hipdnn_add_model_runner_test(OP <op> TIER <tier> [GENERATOR <plan|poc|random>]
#                              [ENGINE <name> [PLUGIN_TARGET <target>] [TEST_CONFIG <toml>]
#                               [INSTALL_SUBDIR <subdir>] [CONFIG_INSTALL_DIR <dir>]
#                               [EXTRA_ARGS <arg>...]])
#
# Adds a CTest that runs `--op <op> --tier <tier> --increment --generator <generator>` (default
# generator: plan). Without ENGINE the test lists the cases (--list). With ENGINE the test runs
# the cases against the engine. PLUGIN_TARGET gives --test-article, TEST_CONFIG gives
# --test-config, and EXTRA_ARGS follow them. The labels are the cumulative tier labels,
# model_runner, <op> and, with ENGINE, the engine name with each character outside
# [A-Za-z0-9_.-] changed to '_'. The install-tree entry goes to bin/<INSTALL_SUBDIR>/ (default
# hipdnn_integration_tests_ctest). The TOML is installed next to it, or to CONFIG_INSTALL_DIR
# (relative to the install prefix) when given.
# ~~~
function(hipdnn_add_model_runner_test)
    cmake_parse_arguments(ARG ""
        "OP;TIER;GENERATOR;ENGINE;PLUGIN_TARGET;TEST_CONFIG;INSTALL_SUBDIR;CONFIG_INSTALL_DIR"
        "EXTRA_ARGS" ${ARGN})
    if(NOT ARG_OP OR NOT ARG_TIER)
        message(FATAL_ERROR "hipdnn_add_model_runner_test: OP and TIER are required")
    endif()
    if(NOT ARG_GENERATOR)
        set(ARG_GENERATOR plan)
    endif()
    if(NOT ARG_INSTALL_SUBDIR)
        set(ARG_INSTALL_SUBDIR "${HIPDNN_MODEL_RUNNER_INSTALL_SUBDIR}")
    endif()

    _hipdnn_model_runner_tier_labels(${ARG_TIER} _labels)
    list(APPEND _labels model_runner ${ARG_OP})
    string(REGEX REPLACE "^_" "" _op_name "${ARG_OP}")

    set(_args --op ${ARG_OP} --tier ${ARG_TIER} --increment --generator ${ARG_GENERATOR})
    set(_install_args ${_args})
    set(_install_dest "${CMAKE_INSTALL_BINDIR}/${ARG_INSTALL_SUBDIR}")
    set(_synthetic_root "/__hipdnn_install_root__")
    file(RELATIVE_PATH _install_bin "${_synthetic_root}/${_install_dest}"
        "${_synthetic_root}/${CMAKE_INSTALL_BINDIR}/hipdnn_model_runner_tests${CMAKE_EXECUTABLE_SUFFIX}")
    if(ARG_ENGINE)
        string(REGEX REPLACE "[^A-Za-z0-9_.-]" "_" _engine_label "${ARG_ENGINE}")
        list(APPEND _labels ${_engine_label})
        set(_test_name "hipdnn_model_runner_${_op_name}_${_engine_label}_${ARG_TIER}")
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
        set(_test_name "hipdnn_model_runner_${_op_name}_${ARG_TIER}")
        list(APPEND _args --list)
        list(APPEND _install_args --list)
    endif()

    add_test(NAME ${_test_name} COMMAND hipdnn_model_runner_tests ${_args})
    set_tests_properties(${_test_name} PROPERTIES LABELS "${_labels}" SKIP_RETURN_CODE 77)

    _hipdnn_model_runner_stage_install("${_test_name}" "${_install_bin}" "${_install_args}"
        "${_labels}" "${ARG_INSTALL_SUBDIR}")
endfunction()
