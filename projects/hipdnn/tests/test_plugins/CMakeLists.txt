# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

cmake_minimum_required(VERSION 3.25.2)

find_package(hip REQUIRED)

# Plugin target names are defined in cmake/TestPluginNames.cmake (included by
# the root CMakeLists.txt) so they are available to both this directory and
# the test executables that depend on these targets, regardless of the order
# subdirectories are added.

# Function to create a test plugin with common configuration
function(add_test_plugin target_name)
    set(source_files ${ARGN})

    add_library(${target_name} SHARED ${source_files})

    target_compile_definitions(
        ${target_name} PRIVATE HIPDNN_COMPONENT_NAME="${target_name}" HIPDNN_TEST_PLUGIN_BUILD
                               __HIP_PLATFORM_AMD__
    )

    target_include_directories(${target_name} PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})

    target_link_libraries(${target_name} PUBLIC hipdnn_data_sdk hipdnn_flatbuffers_sdk hipdnn_plugin_sdk hip::host)

    target_compile_options(${target_name} PRIVATE ${HIPDNN_WARNING_COMPILE_OPTIONS})

    # Default to custom test plugin directory unless overridden
    if(NOT DEFINED ${target_name}_OUTPUT_DIR)
        set(${target_name}_OUTPUT_DIR "${HIPDNN_TEST_PLUGIN_DIR}/custom")
        set(${target_name}_INSTALL_DIR "${HIPDNN_TEST_PLUGIN_INSTALL_DIR}/custom")
    endif()

    set_target_properties(
        ${target_name}
        PROPERTIES
            LIBRARY_OUTPUT_DIRECTORY "${${target_name}_OUTPUT_DIR}"
            RUNTIME_OUTPUT_DIRECTORY "${${target_name}_OUTPUT_DIR}"
            ARCHIVE_OUTPUT_DIRECTORY "${${target_name}_OUTPUT_DIR}"
            THEROCK_INSTALL_RPATH_ORIGIN "${${target_name}_INSTALL_DIR}"
    )

    install(TARGETS ${target_name} LIBRARY DESTINATION "${${target_name}_INSTALL_DIR}"
            RUNTIME DESTINATION "${${target_name}_INSTALL_DIR}"
    )

    clang_tidy_check(${target_name})

endfunction()

# NOTE: If you add a new test plugin, then ensure it is listed in the frontend and backend
# CMakeLists.txt files as a dependency, and add the plugin name define.

# test_good_plugin is a well-behaved plugin that returns a happy path
add_test_plugin(${TEST_GOOD_PLUGIN_NAME} TestGoodPlugin.cpp)

# test_execute_fails_plugin is a plugin that fails during execution
add_test_plugin(${TEST_EXECUTE_FAILS_PLUGIN_NAME} TestExecuteFailsPlugin.cpp)

# test_no_solver_plugin reports its engine applicable, then fails to create the execution plan
# with HIPDNN_PLUGIN_STATUS_INTERNAL_ERROR
add_test_plugin(${TEST_NO_SOLVER_PLUGIN_NAME} TestNoSolverPlugin.cpp)

# test_resource_fail_plugin reports its engine applicable, then fails to create the execution plan
# with HIPDNN_PLUGIN_STATUS_ALLOC_FAILED
add_test_plugin(${TEST_RESOURCE_FAIL_PLUGIN_NAME} TestResourceFailPlugin.cpp)

# test_hashed_name_plugin is a well-behaved plugin whose engine id is the hash of its own engine
# name, mirroring what HIPDNN_REGISTER_ENGINE does for production plugins. It lives in custom/ so
# that default/ keeps holding exactly one plugin.
add_test_plugin(${TEST_HASHED_NAME_PLUGIN_NAME} TestHashedNamePlugin.cpp)

# test_lying_engine_name_plugin exports the optional engine-name entry point and answers it
# badly, one malformed answer per engine id, so the host's rejection branches are reachable.
add_test_plugin(${TEST_LYING_ENGINE_NAME_PLUGIN_NAME} TestLyingEngineNamePlugin.cpp)

# test_mismatched_name_plugin names its engine well but hardcodes an id the name does not hash
# back to.
add_test_plugin(${TEST_MISMATCHED_NAME_PLUGIN_NAME} TestMismatchedNamePlugin.cpp)

# test_no_applicable_engines_a/b_plugin is a plugin that reports no applicable engines
add_test_plugin(${TEST_NO_APPLICABLE_ENGINES_A_PLUGIN_NAME} TestNoApplicableEnginesAPlugin.cpp)
add_test_plugin(${TEST_NO_APPLICABLE_ENGINES_B_PLUGIN_NAME} TestNoApplicableEnginesBPlugin.cpp)

# test_good_plugin_duplicate_id_a/b shares an engine id with each other
add_test_plugin(${TEST_DUPLICATE_ID_A_PLUGIN_NAME} TestDuplicateIdAPlugin.cpp)
add_test_plugin(${TEST_DUPLICATE_ID_B_PLUGIN_NAME} TestDuplicateIdBPlugin.cpp)

# test_incomplete_api_plugin only implements part of the plugin API
add_test_plugin(${TEST_INCOMPLETE_API_PLUGIN_NAME} TestIncompleteApiPlugin.cpp)

# test_knobs_plugin is a plugin that exposes engine configuration knobs
add_test_plugin(${TEST_KNOBS_PLUGIN_NAME} TestKnobsPlugin.cpp)

# test_knob_constraint_validation_plugin is a plugin that validates knob constraint types
add_test_plugin(${TEST_KNOB_CONSTRAINT_VALIDATION_PLUGIN_NAME} TestKnobConstraintValidationPlugin.cpp)

# test_incompatible_version_plugin is a plugin that returns an incompatible plugin API version
add_test_plugin(${TEST_INCOMPATIBLE_VERSION_PLUGIN_NAME} TestIncompatibleVersionPlugin.cpp)

# Override-implementing fake: reports `K_OVERRIDE_EXECUTE_MIN_API_VERSION`
# and exports the optional override-execute symbol.
add_test_plugin(${HIPDNN_TEST_OVERRIDE_IMPLEMENTING_PLUGIN_TARGET} TestOverrideImplementingPlugin.cpp)

# Override-omitting fake: reports the baseline API and omits the override symbol.
add_test_plugin(${HIPDNN_TEST_OVERRIDE_OMITTING_PLUGIN_TARGET} TestOverrideOmittingPlugin.cpp)

# Version-liar fake: reports the override API version but omits the override symbol.
add_test_plugin(${HIPDNN_TEST_VERSION_LIAR_PLUGIN_TARGET} TestVersionLiarPlugin.cpp)

# Second override-implementing fake with a distinct engine id.
add_test_plugin(${HIPDNN_TEST_SECOND_OVERRIDE_PLUGIN_TARGET} TestSecondOverridePlugin.cpp)

# Malformed-version fake exercises load-time API-version parse rejection.
add_test_plugin(${HIPDNN_TEST_MALFORMED_VERSION_PLUGIN_TARGET} TestMalformedVersionPlugin.cpp)

# Version-zero fake reports a parseable but too-low API version.
add_test_plugin(${HIPDNN_TEST_VERSION_ZERO_PLUGIN_TARGET} TestVersionZeroPlugin.cpp)

# Runtime pass-by-value fake: reports K_PASS_BY_VALUE_MIN_API_VERSION ("1.2.0").
add_test_plugin(${HIPDNN_TEST_PASS_BY_VALUE_PLUGIN_TARGET} TestPassByValuePlugin.cpp)

# Runtime pass-by-value RECORDER fake: records the scalar it resolves from
# device_buffers at execute, for host-scalar delivery verification.
add_test_plugin(${HIPDNN_TEST_PASS_BY_VALUE_RECORDER_PLUGIN_TARGET} TestPassByValueRecorderPlugin.cpp)

# Cache-callback fakes export hipdnnPluginSetCacheCallbacks and round-trip one entry through the
# table. The duplicate is the same source under the same plugin name (own engine id), so the
# backend must give the table to only one of them. They live in their own directory: tests that
# load all of custom/ must not write their probe entry into the configured cache.
foreach(_cache_plugin ${HIPDNN_TEST_CACHE_CALLBACKS_PLUGIN_TARGET}
                      ${HIPDNN_TEST_CACHE_CALLBACKS_DUPLICATE_PLUGIN_TARGET})
    set(${_cache_plugin}_OUTPUT_DIR "${HIPDNN_TEST_PLUGIN_DIR}/cache_callbacks")
    set(${_cache_plugin}_INSTALL_DIR "${HIPDNN_TEST_PLUGIN_INSTALL_DIR}/cache_callbacks")
endforeach()
add_test_plugin(${HIPDNN_TEST_CACHE_CALLBACKS_PLUGIN_TARGET} TestCacheCallbacksPlugin.cpp)
add_test_plugin(${HIPDNN_TEST_CACHE_CALLBACKS_DUPLICATE_PLUGIN_TARGET} TestCacheCallbacksPlugin.cpp)
target_compile_definitions(
    ${HIPDNN_TEST_CACHE_CALLBACKS_DUPLICATE_PLUGIN_TARGET} PRIVATE TEST_CACHE_CALLBACKS_DUPLICATE
)

# test_autotune_plugin supports the autotune workflow with global.benchmarking and test knobs
add_test_plugin(${TEST_AUTOTUNE_PLUGIN_NAME} TestAutotunePlugin.cpp)

# test_cudnn_compatibility_v8_plugin backs the cuDNN v8 compatibility layer integration tests: one engine with a
# cuDNN-projectable knob and plan serialization, one whose execution context always fails
add_test_plugin(${TEST_CUDNN_COMPATIBILITY_V8_PLUGIN_NAME} TestCudnnCompatibilityV8Plugin.cpp)

# Create the default plugin in test_plugins/default
set(test_good_default_plugin_OUTPUT_DIR "${HIPDNN_TEST_PLUGIN_DIR}/default")
set(test_good_default_plugin_INSTALL_DIR "${HIPDNN_TEST_PLUGIN_INSTALL_DIR}/default")
add_test_plugin(${TEST_GOOD_DEFAULT_PLUGIN_NAME} TestGoodDefaultPlugin.cpp)

# Heuristic test plugins
# test_good_heuristic_plugin implements the full heuristic plugin API
add_test_plugin(${TEST_GOOD_HEURISTIC_PLUGIN_NAME} TestGoodHeuristicPlugin.cpp)

# test_incomplete_heuristic_api_plugin is missing required symbols (for error testing)
add_test_plugin(${TEST_INCOMPLETE_HEURISTIC_API_PLUGIN_NAME} TestIncompleteHeuristicApiPlugin.cpp)

# test_no_optional_heuristic_plugin omits optional symbols (GetPolicyName, SetLogLevel)
add_test_plugin(${TEST_NO_OPTIONAL_HEURISTIC_PLUGIN_NAME} TestNoOptionalHeuristicPlugin.cpp)

# test_bad_api_version_heuristic_plugin returns incompatible API version
add_test_plugin(${TEST_BAD_API_VERSION_HEURISTIC_PLUGIN_NAME} TestBadApiVersionHeuristicPlugin.cpp)

# test_empty_name_heuristic_plugin returns empty policy name
add_test_plugin(${TEST_EMPTY_NAME_HEURISTIC_PLUGIN_NAME} TestEmptyNameHeuristicPlugin.cpp)

# test_duplicate_policy_id_a/b_plugin return same policy name (same ID)
add_test_plugin(${TEST_DUPLICATE_POLICY_ID_A_PLUGIN_NAME} TestDuplicatePolicyIdAPlugin.cpp)
add_test_plugin(${TEST_DUPLICATE_POLICY_ID_B_PLUGIN_NAME} TestDuplicatePolicyIdBPlugin.cpp)

# Plugin names are exported via cmake/TestPluginNames.cmake; no PARENT_SCOPE
# re-export needed.
