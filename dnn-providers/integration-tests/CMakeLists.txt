# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

cmake_minimum_required(VERSION 3.25.2)

set(CMAKE_TOOLCHAIN_FILE "${CMAKE_CURRENT_SOURCE_DIR}/../cmake/ClangToolChain.cmake"
    CACHE STRING "Toolchain file"
)

project(hipdnn-integration-tests LANGUAGES CXX)

if(NOT DEFINED ROCM_LIBRARIES_ROOT)
    set(ROCM_LIBRARIES_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../..")
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(CMAKE_INSTALL_RPATH_USE_LINK_PATH TRUE
    CACHE BOOL "Add paths to linker search and installed rpath"
)

if(NOT DEFINED ROCM_PATH)
    set(ROCM_PATH "/opt/rocm")
endif()

# Only set if not already specified by user
if(CMAKE_INSTALL_PREFIX_INITIALIZED_TO_DEFAULT AND ROCM_PATH)
    set(CMAKE_INSTALL_PREFIX "${ROCM_PATH}" CACHE PATH "Install path prefix" FORCE)
    message(STATUS "CMAKE_INSTALL_PREFIX set using ROCM_PATH: ${CMAKE_INSTALL_PREFIX}")
elseif(CMAKE_INSTALL_PREFIX_INITIALIZED_TO_DEFAULT AND ROCM_CMAKE_PATH)
    set(CMAKE_INSTALL_PREFIX "${ROCM_CMAKE_PATH}" CACHE PATH "Install path prefix" FORCE)
    message(STATUS "CMAKE_INSTALL_PREFIX set using ROCM_CMAKE_PATH: ${CMAKE_INSTALL_PREFIX}")
else()
    message(STATUS "CMAKE_INSTALL_PREFIX set to default: ${CMAKE_INSTALL_PREFIX}")
endif()

list(APPEND CMAKE_MODULE_PATH ${CMAKE_CURRENT_SOURCE_DIR}/cmake
     ${CMAKE_CURRENT_SOURCE_DIR}/../cmake
)

option(ENABLE_CLANG_FORMAT "Enable Clang-Format checks" ON)
if(NOT ENABLE_CLANG_FORMAT)
    message(WARNING "Clang-Format checks are disabled. CI requires passing clang-format checks.")
endif()

if(WIN32)
    option(ENABLE_CLANG_TIDY "Enable Clang-Tidy checks" OFF)
    if(ENABLE_CLANG_TIDY)
        message(WARNING "Clang-Tidy enabled on Windows - this significantly increases build time.")
    endif()
else()
    option(ENABLE_CLANG_TIDY "Enable Clang-Tidy checks" ON)
    if(NOT ENABLE_CLANG_TIDY)
        message(WARNING "Clang-Tidy checks are disabled. CI requires passing clang-tidy checks.")
    endif()
endif()

option(BUILD_ADDRESS_SANITIZER "Build with Address Sanitizer enabled" OFF)

set(RANDOMIZATION_LIBRARY "rocrand"  CACHE STRING "Name of the randomization library")

# Derive USE_ROCRAND as a boolean based on the RANDOMIZATION_LIBRARY value
if(RANDOMIZATION_LIBRARY STREQUAL "rocrand")
    set(USE_ROCRAND TRUE)
else()
    set(USE_ROCRAND FALSE)
endif()

include(GNUInstallDirs)
# Explicit path: in a superbuild a plain include() would load the shared cmake/modules copy.
include(${CMAKE_CURRENT_SOURCE_DIR}/../cmake/ClangTidy.cmake)
include(ClangCheck)
include(Sanitizers)
include(WindowsDllStaging)
include(Tests)
include(LongPathManifest)
include(HipdnnIntegrationTestHelpers)

list(
    PREPEND
    INTEGRATION_TESTS_WARNING_COMPILE_OPTIONS
    -Werror # Treat all warnings as errors
    -Wall # Enable most common warnings
    -Wextra # Enable additional warnings not covered by -Wall
    -Wpedantic # Enforce strict ISO C++ compliance
    -Wshadow # Warn about variable shadowing
    -Wnon-virtual-dtor # Warn if a class with virtual functions has a non-virtual destructor
    -Wold-style-cast # Warn about C-style casts
    -Wcast-align # Warn about potential performance issues with misaligned casts
    -Woverloaded-virtual # Warn if a base class function is hidden by a derived class function with
                         # the same name
    -Wconversion # Warn about implicit type conversions that may alter a value
    -Wsign-conversion # Warn about implicit conversions between signed and unsigned types
    -Wnull-dereference # Warn about dereferencing null pointers
    -Wdouble-promotion # Warn when a float is implicitly promoted to a double
    -Wformat=2 # Enable stricter format string checks
    -Winit-self # Warn about variables initialized with itself
    -Wunreachable-code # Warn about unreachable code
    -Wswitch-default # Warn if a switch statement does not have a default case
)

if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    list(APPEND INTEGRATION_TESTS_WARNING_COMPILE_OPTIONS
        -Wno-error=unused-command-line-argument # Clang-specific: disable error for unused CLI args
    )
endif()

find_package(hip REQUIRED)

if(NOT TARGET hipdnn_test_sdk)
    find_package(hipdnn_test_sdk REQUIRED)
endif()

if(NOT TARGET hipdnn_plugin_sdk)
    find_package(hipdnn_plugin_sdk REQUIRED)
endif()

find_package(Threads REQUIRED)

find_package(rocrand QUIET)
if(USE_ROCRAND AND NOT TARGET roc::rocrand)
    message(WARNING "rocRAND not found, falling back to CPU random number generation")
    set(USE_ROCRAND OFF)
endif()

# FillInputs.cpp generates large inputs with rocRAND (DeviceInputFiller). Only that
# file is built with USE_ROCRAND: rocrand.h declares a global `half`, which is
# ambiguous in any file that also pulls in hipdnn_data_sdk::types::half unqualified.
if(USE_ROCRAND)
    set_source_files_properties(src/harness/input-init/FillInputs.cpp
        PROPERTIES COMPILE_DEFINITIONS USE_ROCRAND)
endif()

include(Dependencies)
fetch_gtest_dependency()

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

# Copy integration test bundles into the build tree so tests can find them at
# <exe_dir>/../lib/integration-test-bundles/
# NOTE: file(COPY) runs at configure time only. If you add or modify files
# under integration-test-bundles/, re-run cmake to pick up the changes.
file(COPY "${CMAKE_CURRENT_SOURCE_DIR}/integration-test-bundles/"
     DESTINATION "${CMAKE_BINARY_DIR}/lib/integration-test-bundles")

if(Python3_FOUND)
    add_test(
        NAME hipdnn_bundle_verifier_python_tests
        COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/reference-data-scripts/tests/test_verify_golden_bundles.py
    )
    # Labels are applied via the shared YAML category path below (test_categories_external.yaml)
    # so this pre-registered test gets the tier labels.
    set(HIPDNN_IT_BUNDLE_VERIFIER_TEST hipdnn_bundle_verifier_python_tests)

    add_test(
        NAME hipdnn_support_claim_verifier_python_tests
        COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/scripts/test_verify_support_claims.py
    )
    set(HIPDNN_IT_SUPPORT_CLAIM_VERIFIER_TEST hipdnn_support_claim_verifier_python_tests)

    add_test(
        NAME hipdnn_support_claim_harvest_python_tests
        COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/scripts/test_harvest_support_claims.py
    )
    set(HIPDNN_IT_SUPPORT_CLAIM_HARVEST_TEST hipdnn_support_claim_harvest_python_tests)

    add_test(
        NAME hipdnn_support_sidecar_python_tests
        COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/scripts/test_support_sidecar.py
    )
    set(HIPDNN_IT_SUPPORT_SIDECAR_TEST hipdnn_support_sidecar_python_tests)

    add_test(
        NAME hipdnn_migration_scripts_python_tests
        COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/migration-scripts/test_migration.py
    )
    set(HIPDNN_IT_MIGRATION_SCRIPTS_TEST hipdnn_migration_scripts_python_tests)

    # pytest-style suites (fixtures, parametrize), so they run under -m pytest
    # rather than as scripts; a bare `python file.py` would collect nothing.
    add_test(
        NAME hipdnn_bundle_discovery_python_tests
        COMMAND ${Python3_EXECUTABLE} -m pytest -q -p no:cacheprovider
                ${CMAKE_CURRENT_SOURCE_DIR}/scripts/test_bundle_discovery.py
    )
    set(HIPDNN_IT_BUNDLE_DISCOVERY_TEST hipdnn_bundle_discovery_python_tests)

    add_test(
        NAME hipdnn_support_matrix_renderer_python_tests
        COMMAND ${Python3_EXECUTABLE} -m pytest -q -p no:cacheprovider
                ${CMAKE_CURRENT_SOURCE_DIR}/scripts/test_render_support_matrix.py
    )
    set(HIPDNN_IT_SUPPORT_MATRIX_RENDERER_TEST hipdnn_support_matrix_renderer_python_tests)

    add_test(
        NAME hipdnn_support_features_python_tests
        COMMAND ${Python3_EXECUTABLE} -m pytest -q -p no:cacheprovider
                ${CMAKE_CURRENT_SOURCE_DIR}/scripts/test_support_features.py
    )
    set(HIPDNN_IT_SUPPORT_FEATURES_TEST hipdnn_support_features_python_tests)

    # The partition check's own tests (the check itself is registered with the tier suites
    # below).
    add_test(
        NAME hipdnn_tier_partition_python_tests
        COMMAND ${Python3_EXECUTABLE} -m pytest -q -p no:cacheprovider
                ${CMAKE_CURRENT_SOURCE_DIR}/scripts/test_check_tier_partition.py
    )

    # None of these suites uses a third-party plugin; don't let a broken one
    # installed in the developer's environment fail them.
    set_tests_properties(
        hipdnn_bundle_discovery_python_tests hipdnn_support_matrix_renderer_python_tests
        hipdnn_support_features_python_tests hipdnn_tier_partition_python_tests
        PROPERTIES ENVIRONMENT "PYTEST_DISABLE_PLUGIN_AUTOLOAD=1"
    )

    # Skips itself (exit 77) when PyTorch, which the generator needs, is not installed.
    add_test(
        NAME hipdnn_golden_sdpa_fwd_generator_python_tests
        COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/reference-data-scripts/tests/test_generate_sdpa_fwd_golden.py
    )
    set_tests_properties(hipdnn_golden_sdpa_fwd_generator_python_tests
                         PROPERTIES SKIP_RETURN_CODE 77)
    set(HIPDNN_IT_GOLDEN_SDPA_FWD_GENERATOR_TEST hipdnn_golden_sdpa_fwd_generator_python_tests)

    # Skips itself (exit 77) when PyTorch, which the generator needs, is not installed.
    add_test(
        NAME hipdnn_golden_sdpa_bwd_generator_python_tests
        COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/reference-data-scripts/tests/test_generate_sdpa_bwd_golden.py
    )
    set_tests_properties(hipdnn_golden_sdpa_bwd_generator_python_tests
                         PROPERTIES SKIP_RETURN_CODE 77)
    set(HIPDNN_IT_GOLDEN_SDPA_BWD_GENERATOR_TEST hipdnn_golden_sdpa_bwd_generator_python_tests)

    # Skips itself (exit 77) when PyTorch, which the generator needs, is not installed.
    add_test(
        NAME hipdnn_golden_sdpa_fwd_paged_generator_python_tests
        COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_CURRENT_SOURCE_DIR}/reference-data-scripts/tests/test_generate_sdpa_fwd_paged_golden.py
    )
    set_tests_properties(hipdnn_golden_sdpa_fwd_paged_generator_python_tests
                         PROPERTIES SKIP_RETURN_CODE 77)
    set(HIPDNN_IT_GOLDEN_SDPA_FWD_PAGED_GENERATOR_TEST
        hipdnn_golden_sdpa_fwd_paged_generator_python_tests)
    # The SdpaBackward bundles and their engine TOML rows are generated from the
    # test plan; this pytest suite fails when they drift from the generator.
    add_test(
        NAME hipdnn_sdpa_bwd_bundle_generator_python_tests
        COMMAND ${Python3_EXECUTABLE} -m pytest -q -p no:cacheprovider
                ${CMAKE_CURRENT_SOURCE_DIR}/reference-data-scripts/tests/test_generate_sdpa_bwd_bundles.py
    )
    set_tests_properties(
        hipdnn_sdpa_bwd_bundle_generator_python_tests
        PROPERTIES ENVIRONMENT "PYTEST_DISABLE_PLUGIN_AUTOLOAD=1"
    )
    set(HIPDNN_IT_SDPA_BWD_GENERATOR_TEST hipdnn_sdpa_bwd_bundle_generator_python_tests)
    # The BatchnormInference bundles are generated from the test plan; this pytest
    # suite fails when they drift from the generator.
    add_test(
        NAME hipdnn_batchnorm_inference_bundle_generator_python_tests
        COMMAND ${Python3_EXECUTABLE} -m pytest -q -p no:cacheprovider
                ${CMAKE_CURRENT_SOURCE_DIR}/reference-data-scripts/tests/test_generate_batchnorm_inference_bundles.py
    )
    set_tests_properties(
        hipdnn_batchnorm_inference_bundle_generator_python_tests
        PROPERTIES ENVIRONMENT "PYTEST_DISABLE_PLUGIN_AUTOLOAD=1"
    )
    set(HIPDNN_IT_BN_INFERENCE_GENERATOR_TEST
        hipdnn_batchnorm_inference_bundle_generator_python_tests)
endif()

# Install integration test bundles so installed tests can find them at
# <exe_dir>/../lib/integration-test-bundles/
install(DIRECTORY "${CMAKE_BINARY_DIR}/lib/integration-test-bundles"
        DESTINATION ${CMAKE_INSTALL_LIBDIR}
)

set(INTEGRATION_TESTS_EXE hipdnn_integration_tests)

add_executable(${INTEGRATION_TESTS_EXE}
    src/main.cpp
    src/harness/CpuReferenceGraphExecutorAdapter.cpp
    src/harness/ReferenceExecutorPool.cpp
    src/harness/ReferenceGraphExecutorFactory.cpp
    src/harness/bundle/FrontendGraphEngineRunner.cpp
    src/harness/bundle/GraphSession.cpp
    src/harness/bundle/HarnessDependencies.cpp
    src/harness/bundle/IntegrationBundleVerificationHarness.cpp
    src/harness/bundle/OutputComparison.cpp
    src/harness/bundle/ProductionPolicy.cpp
    src/harness/bundle/SupportClaimReport.cpp
    src/harness/bundle/SupportClaimWriter.cpp
    src/harness/bundle/SupportClaims.cpp
    src/harness/bundle/SupportVerdict.cpp
    src/harness/bundle/SweepManifestCache.cpp
    src/harness/bundle/VariantPackBuilder.cpp
    src/harness/gpu-graph-executor/GpuReferenceGraphExecutor.cpp
    src/harness/input-init/FillInputs.cpp
    src/harness/input-init/ResampleBackwardInputs.cpp
    src/harness/input-init/SdpaBackwardInputs.cpp
)

# Golden-data validation: validates our checked-in .bin data against our own
# reference executors. Deliberately a separate binary rather than a mode of
# hipdnn_integration_tests -- it loads no plugin, creates no handle, and builds no
# engine table, so "this run cannot reach an engine" is a property of the link
# rather than of a flag. FrontendGraphEngineRunner.cpp and HarnessDependencies.cpp
# are absent for exactly that reason.
#
# It is also NOT registered through add_external_integration_test_target(): that
# parameterizes a binary over a provider's plugin and engine, and no engine is
# involved here. Registering it once, below, is what stops the same golden data
# being revalidated once per provider.
set(GOLDEN_DATA_TESTS_EXE hipdnn_golden_data_tests)

add_executable(${GOLDEN_DATA_TESTS_EXE}
    src/golden_data_main.cpp
    src/harness/CpuReferenceGraphExecutorAdapter.cpp
    src/harness/ReferenceExecutorPool.cpp
    src/harness/bundle/GraphSession.cpp
    src/harness/bundle/OutputComparison.cpp
    src/harness/bundle/SupportClaimReport.cpp
    src/harness/bundle/SupportClaims.cpp
    src/harness/bundle/SupportVerdict.cpp
    src/harness/bundle/SweepManifestCache.cpp
    src/harness/bundle/VariantPackBuilder.cpp
    src/harness/gpu-graph-executor/GpuReferenceGraphExecutor.cpp
    src/harness/input-init/FillInputs.cpp
    src/harness/input-init/ResampleBackwardInputs.cpp
    src/harness/input-init/SdpaBackwardInputs.cpp
    src/harness/reference-validation/BundleReferenceValidationHarness.cpp
    src/harness/reference-validation/GoldenDataPlan.cpp
    src/harness/reference-validation/GoldenDataRegistration.cpp
    src/harness/reference-validation/GoldenOutputProbe.cpp
    src/harness/reference-validation/ReferenceOpCoverage.cpp
)

target_include_directories(${GOLDEN_DATA_TESTS_EXE} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_include_directories(${GOLDEN_DATA_TESTS_EXE} SYSTEM PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src/third-party/argparse
    ${CMAKE_CURRENT_SOURCE_DIR}/src/third-party/tomlplusplus
)

target_link_libraries(${GOLDEN_DATA_TESTS_EXE}
    PRIVATE
        hip::host
        hipdnn_gpu_ref
        hipdnn_test_sdk
        hipdnn_plugin_sdk
        GTest::gtest
        Threads::Threads
        $<$<BOOL:${USE_ROCRAND}>:roc::rocrand>
        $<$<PLATFORM_ID:Windows>:shlwapi>
)

target_compile_options(${GOLDEN_DATA_TESTS_EXE}
    PRIVATE ${INTEGRATION_TESTS_WARNING_COMPILE_OPTIONS})

clang_tidy_check(${GOLDEN_DATA_TESTS_EXE})

# These checks need no plugin: a command line the binary must refuse before any engine loads.
# PASS_REGULAR_EXPRESSION replaces the exit-code check, and the refusal message is printed only
# on that exit. CLI parsing and validation run before the HIP device check, so invalid flags exit
# 1 even on a device-less runner; the entries are also staged into the installed CTest file below.
#   - --benchmark-reference with a mode that never runs a reference
#   - --reference-compute with a value that is not a compute policy
#   - --require-verified-on-arch with missing, empty, or conflicting arguments
set(HIPDNN_IT_BENCHMARK_REFERENCE_REFUSAL_TEST hipdnn_integration_tests_benchmark_reference_refusal)
set(HIPDNN_IT_REFERENCE_COMPUTE_REFUSAL_TEST hipdnn_integration_tests_reference_compute_refusal)
set(HIPDNN_IT_REQUIRE_VERIFIED_ON_ARCH_REFUSAL_TEST hipdnn_integration_tests_require_verified_on_arch_refusal)
set(HIPDNN_IT_REQUIRE_VERIFIED_ON_ARCH_EMPTY_REFUSAL_TEST hipdnn_integration_tests_require_verified_on_arch_empty_refusal)
set(HIPDNN_IT_REQUIRE_VERIFIED_ON_ARCH_SKIP_REFUSAL_TEST hipdnn_integration_tests_require_verified_on_arch_skip_refusal)
set(HIPDNN_IT_REQUIRE_VERIFIED_ON_ARCH_NOBUNDLES_REFUSAL_TEST hipdnn_integration_tests_require_verified_on_arch_nobundles_refusal)
set(HIPDNN_IT_REQUIRE_VERIFIED_ON_ARCH_CAPTURE_REFUSAL_TEST hipdnn_integration_tests_require_verified_on_arch_capture_refusal)
set(HIPDNN_IT_REQUIRE_VERIFIED_ON_ARCH_CLAIMS_REFUSAL_TEST hipdnn_integration_tests_require_verified_on_arch_claims_refusal)
set(HIPDNN_IT_CLI_REFUSAL_TESTS
    ${HIPDNN_IT_BENCHMARK_REFERENCE_REFUSAL_TEST}
    ${HIPDNN_IT_REFERENCE_COMPUTE_REFUSAL_TEST}
    ${HIPDNN_IT_REQUIRE_VERIFIED_ON_ARCH_REFUSAL_TEST}
    ${HIPDNN_IT_REQUIRE_VERIFIED_ON_ARCH_EMPTY_REFUSAL_TEST}
    ${HIPDNN_IT_REQUIRE_VERIFIED_ON_ARCH_SKIP_REFUSAL_TEST}
    ${HIPDNN_IT_REQUIRE_VERIFIED_ON_ARCH_NOBUNDLES_REFUSAL_TEST}
    ${HIPDNN_IT_REQUIRE_VERIFIED_ON_ARCH_CAPTURE_REFUSAL_TEST}
    ${HIPDNN_IT_REQUIRE_VERIFIED_ON_ARCH_CLAIMS_REFUSAL_TEST}
)
# Per test: <test>_ARGS (the command line) and <test>_PASS (the refusal message).
set(${HIPDNN_IT_BENCHMARK_REFERENCE_REFUSAL_TEST}_ARGS --benchmark-reference --skip-graph-validation)
set(${HIPDNN_IT_BENCHMARK_REFERENCE_REFUSAL_TEST}_PASS
    "--benchmark-reference cannot be combined with --skip-graph-validation"
)
set(${HIPDNN_IT_REFERENCE_COMPUTE_REFUSAL_TEST}_ARGS --reference-compute half)
set(${HIPDNN_IT_REFERENCE_COMPUTE_REFUSAL_TEST}_PASS
    "--reference-compute must be 'float' or 'graph'"
)
set(${HIPDNN_IT_REQUIRE_VERIFIED_ON_ARCH_REFUSAL_TEST}_ARGS --require-verified-on-arch)
set(${HIPDNN_IT_REQUIRE_VERIFIED_ON_ARCH_REFUSAL_TEST}_PASS
    "Too few arguments for '--require-verified-on-arch'"
)
set(${HIPDNN_IT_REQUIRE_VERIFIED_ON_ARCH_EMPTY_REFUSAL_TEST}_ARGS --require-verified-on-arch :sramecc+)
set(${HIPDNN_IT_REQUIRE_VERIFIED_ON_ARCH_EMPTY_REFUSAL_TEST}_PASS
    "--require-verified-on-arch requires a non-empty architecture"
)
set(${HIPDNN_IT_REQUIRE_VERIFIED_ON_ARCH_SKIP_REFUSAL_TEST}_ARGS --require-verified-on-arch gfx942 --skip-graph-validation)
set(${HIPDNN_IT_REQUIRE_VERIFIED_ON_ARCH_SKIP_REFUSAL_TEST}_PASS
    "--require-verified-on-arch cannot be combined with --skip-graph-validation"
)
set(${HIPDNN_IT_REQUIRE_VERIFIED_ON_ARCH_NOBUNDLES_REFUSAL_TEST}_ARGS --require-verified-on-arch gfx942 --no-bundles)
set(${HIPDNN_IT_REQUIRE_VERIFIED_ON_ARCH_NOBUNDLES_REFUSAL_TEST}_PASS
    "--require-verified-on-arch cannot be combined with --no-bundles"
)
set(${HIPDNN_IT_REQUIRE_VERIFIED_ON_ARCH_CAPTURE_REFUSAL_TEST}_ARGS --require-verified-on-arch gfx942 --capture-bundles /tmp)
set(${HIPDNN_IT_REQUIRE_VERIFIED_ON_ARCH_CAPTURE_REFUSAL_TEST}_PASS
    "--require-verified-on-arch cannot be combined with --capture-bundles"
)
set(${HIPDNN_IT_REQUIRE_VERIFIED_ON_ARCH_CLAIMS_REFUSAL_TEST}_ARGS --require-verified-on-arch gfx942 --write-support-claims)
set(${HIPDNN_IT_REQUIRE_VERIFIED_ON_ARCH_CLAIMS_REFUSAL_TEST}_PASS
    "--require-verified-on-arch cannot be combined with --write-support-claims"
)
foreach(_refusal_test IN LISTS HIPDNN_IT_CLI_REFUSAL_TESTS)
    add_test(
        NAME ${_refusal_test}
        COMMAND ${INTEGRATION_TESTS_EXE} ${${_refusal_test}_ARGS}
    )
    set_tests_properties(${_refusal_test} PROPERTIES
        PASS_REGULAR_EXPRESSION "${${_refusal_test}_PASS}"
    )
    if(TEST_ENVIRONMENT)
        set_tests_properties(${_refusal_test} PROPERTIES
            ENVIRONMENT "${TEST_ENVIRONMENT}")
    endif()
    if(TEST_ENVIRONMENT_MODIFICATION)
        set_tests_properties(${_refusal_test} PROPERTIES
            ENVIRONMENT_MODIFICATION "${TEST_ENVIRONMENT_MODIFICATION}")
    endif()
endforeach()

# YAML test categorization has to be set up before the first add_*_test_target() call below:
# _add_test_target_internal() (dnn-providers/cmake/Tests.cmake) skips the raw, unlabeled
# add_test() for a target only while DNN_PROVIDER_TEST_CATEGORY_YAMLS is already set. Set
# after hipdnn_golden_data_tests was registered, the binary ran twice: once as the tiered
# *_suite entries and once as an unlabeled raw test.
set(HIPDNN_IT_GTEST_CATEGORIES_YAML "${CMAKE_CURRENT_SOURCE_DIR}/test_categories.yaml")
set(HIPDNN_IT_CTEST_CATEGORIES_YAML "${CMAKE_CURRENT_SOURCE_DIR}/test_categories_external.yaml")
foreach(_it_required_file "${HIPDNN_IT_GTEST_CATEGORIES_YAML}" "${HIPDNN_IT_CTEST_CATEGORIES_YAML}"
                          "${ROCM_LIBRARIES_ROOT}/shared/ctest/TestCategories.cmake")
    if(NOT EXISTS "${_it_required_file}")
        message(FATAL_ERROR "hipdnn-integration-tests: required test category file not found: "
                            "${_it_required_file}")
    endif()
endforeach()
include("${ROCM_LIBRARIES_ROOT}/shared/ctest/TestCategories.cmake")
set(DNN_PROVIDER_TEST_CATEGORY_YAMLS "${HIPDNN_IT_GTEST_CATEGORIES_YAML}")
set(DNN_PROVIDER_CTEST_CATEGORIES_YAML "${HIPDNN_IT_CTEST_CATEGORIES_YAML}")
# Label the pre-registered bundle-verifier ctest test via the shared YAML path
# (it is registered directly above, not by _create_test_name_validation_target_internal).
if(HIPDNN_IT_BUNDLE_VERIFIER_TEST)
    _apply_provider_ctest_category_labels(${HIPDNN_IT_BUNDLE_VERIFIER_TEST})
endif()
if(HIPDNN_IT_SUPPORT_CLAIM_VERIFIER_TEST)
    _apply_provider_ctest_category_labels(${HIPDNN_IT_SUPPORT_CLAIM_VERIFIER_TEST})
endif()
if(HIPDNN_IT_SUPPORT_CLAIM_HARVEST_TEST)
    _apply_provider_ctest_category_labels(${HIPDNN_IT_SUPPORT_CLAIM_HARVEST_TEST})
endif()
if(HIPDNN_IT_SUPPORT_SIDECAR_TEST)
    _apply_provider_ctest_category_labels(${HIPDNN_IT_SUPPORT_SIDECAR_TEST})
endif()
if(HIPDNN_IT_MIGRATION_SCRIPTS_TEST)
    _apply_provider_ctest_category_labels(${HIPDNN_IT_MIGRATION_SCRIPTS_TEST})
endif()
if(HIPDNN_IT_BUNDLE_DISCOVERY_TEST)
    _apply_provider_ctest_category_labels(${HIPDNN_IT_BUNDLE_DISCOVERY_TEST})
endif()
if(HIPDNN_IT_SUPPORT_MATRIX_RENDERER_TEST)
    _apply_provider_ctest_category_labels(${HIPDNN_IT_SUPPORT_MATRIX_RENDERER_TEST})
endif()
if(HIPDNN_IT_SUPPORT_FEATURES_TEST)
    _apply_provider_ctest_category_labels(${HIPDNN_IT_SUPPORT_FEATURES_TEST})
endif()
if(HIPDNN_IT_GOLDEN_SDPA_FWD_GENERATOR_TEST)
    _apply_provider_ctest_category_labels(${HIPDNN_IT_GOLDEN_SDPA_FWD_GENERATOR_TEST})
endif()
if(HIPDNN_IT_GOLDEN_SDPA_BWD_GENERATOR_TEST)
    _apply_provider_ctest_category_labels(${HIPDNN_IT_GOLDEN_SDPA_BWD_GENERATOR_TEST})
endif()
if(HIPDNN_IT_GOLDEN_SDPA_FWD_PAGED_GENERATOR_TEST)
    _apply_provider_ctest_category_labels(${HIPDNN_IT_GOLDEN_SDPA_FWD_PAGED_GENERATOR_TEST})
endif()
if(HIPDNN_IT_SDPA_BWD_GENERATOR_TEST)
    _apply_provider_ctest_category_labels(${HIPDNN_IT_SDPA_BWD_GENERATOR_TEST})
endif()
if(HIPDNN_IT_BN_INFERENCE_GENERATOR_TEST)
    _apply_provider_ctest_category_labels(${HIPDNN_IT_BN_INFERENCE_GENERATOR_TEST})
endif()
foreach(_refusal_test IN LISTS HIPDNN_IT_CLI_REFUSAL_TESTS)
    _apply_provider_ctest_category_labels(${_refusal_test})
endforeach()

# SKIP_NAME_VALIDATION: every test this binary registers is named after a bundle's
# directory path (deriveTestName() in BundleDiscovery.hpp), so the names are
# lower_snake_case by construction -- `quick_SdpaFwd_bhsd_bf16_hd128_causal_batch_
# Small_CpuRef.Small`. The PascalCase convention the validator enforces is for
# hand-written C++ test names; satisfying it here would mean renaming the checked-in
# bundle tree, which is the data, not the test code. hipdnn_integration_tests
# registers the same bundle-derived names and is likewise absent from the validated
# set, because it is not a tiered ctest target (see the note below).
add_integration_test_target(${GOLDEN_DATA_TESTS_EXE} ${CMAKE_CURRENT_BINARY_DIR}
    SKIP_NAME_VALIDATION)

add_subdirectory(src/integration-tests)

option(HIPDNNINTEGRATIONTESTS_ENABLE_MODEL_RUNNER
       "Build hipdnn_model_runner_tests (generates test cases from an operation model at run time)" ON)
if(HIPDNNINTEGRATIONTESTS_ENABLE_MODEL_RUNNER)
    include(ModelRunnerTests)
    add_subdirectory(src/model-runner)
    hipdnn_model_runner_stage_models("${CMAKE_CURRENT_SOURCE_DIR}/models")
    add_dependencies(hipdnn_model_runner_tests hipdnn_model_runner_models)
    foreach(_mr_tier quick standard comprehensive full)
        hipdnn_add_model_runner_test(OP _selftest TIER ${_mr_tier})
    endforeach()
    # The settings_stepwise_near_base generator gives fewer cases than the full tier asks for.
    # The generated run reports the shortfall and exits 0; the pins run lists the pin.
    foreach(_mr_check exit_code reported)
        set(_mr_name hipdnn_model_runner_selftest_shortfall_${_mr_check}_full)
        add_test(NAME ${_mr_name}
            COMMAND hipdnn_model_runner_tests --op _selftest --tier full --cases generated
                    --generator settings_stepwise_near_base --list)
        _hipdnn_model_runner_label_test(${_mr_name} "model_runner;_selftest" _mr_labels)
    endforeach()
    add_test(NAME hipdnn_model_runner_selftest_shortfall_pin_listed_full
        COMMAND hipdnn_model_runner_tests --op _selftest --tier full --cases pins --list)
    _hipdnn_model_runner_label_test(
        hipdnn_model_runner_selftest_shortfall_pin_listed_full "model_runner;_selftest" _mr_labels)
    set_tests_properties(hipdnn_model_runner_selftest_shortfall_reported_full PROPERTIES
        PASS_REGULAR_EXPRESSION "shortfall: generator settings_stepwise_near_base gives 49 cases")
    set_tests_properties(hipdnn_model_runner_selftest_shortfall_pin_listed_full PROPERTIES
        PASS_REGULAR_EXPRESSION " pin=selftest-after-shortfall")
    # Self-check: the GPU reference as the engine under test, against the CPU reference.
    foreach(_mr_op sdpa_fwd pointwise conv_fwd sdpa_bwd)
        foreach(_mr_tier quick standard)
            hipdnn_add_model_runner_test(OP ${_mr_op} TIER ${_mr_tier} ENGINE GPU_REF
                TEST_CONFIG "${CMAKE_CURRENT_SOURCE_DIR}/config/GPU_REF.toml"
                CONFIG_INSTALL_DIR "${CMAKE_INSTALL_LIBDIR}/integration-test-bundles/model-runner-config"
                EXTRA_ARGS --oracle cpu)
        endforeach()
    endforeach()
    # One schema-coverage check per operation, in the build tree only.
    foreach(_mr_op sdpa_fwd pointwise conv_fwd sdpa_bwd)
        hipdnn_add_model_runner_schema_check(OP ${_mr_op})
    endforeach()
    # GPU_REF has a narrow_only pointwise envelope: --narrow narrows the run, and the verdict
    # uses no envelope.
    add_test(NAME hipdnn_model_runner_pointwise_GPU_REF_narrow_only
        COMMAND hipdnn_model_runner_tests --op pointwise --tier quick --cases generated --count 2
                --engine GPU_REF
                --test-config "${CMAKE_CURRENT_SOURCE_DIR}/config/GPU_REF.toml" --oracle cpu
                --narrow)
    set_tests_properties(hipdnn_model_runner_pointwise_GPU_REF_narrow_only PROPERTIES
        LABELS "model_runner;pointwise;GPU_REF"
        SKIP_RETURN_CODE 77
        PASS_REGULAR_EXPRESSION " envelope=none narrow")
endif()

target_include_directories(${INTEGRATION_TESTS_EXE} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_include_directories(${INTEGRATION_TESTS_EXE} SYSTEM PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src/third-party/argparse
    ${CMAKE_CURRENT_SOURCE_DIR}/src/third-party/tomlplusplus
)

target_link_libraries(${INTEGRATION_TESTS_EXE}
    PRIVATE
        hip::host
        hipdnn_gpu_ref
        hipdnn_test_sdk
        hipdnn_plugin_sdk
        GTest::gtest
        Threads::Threads
        $<$<BOOL:${USE_ROCRAND}>:roc::rocrand>
        $<$<PLATFORM_ID:Windows>:shlwapi>
)

target_compile_options(${INTEGRATION_TESTS_EXE} PRIVATE ${INTEGRATION_TESTS_WARNING_COMPILE_OPTIONS})

clang_tidy_check(${INTEGRATION_TESTS_EXE})

# NOTE: hipdnn_integration_tests is intentionally NOT registered as a tiered
# ctest target here. The bundle sweep tests it carries exercise the plugin, so
# they are driven by each provider's add_external_integration_test_target()
# (see dnn-providers/miopen-provider) which runs this binary against a specific
# engine and selects tests via that provider's test_categories_integration.yaml.

add_subdirectory(gpu-ref)
add_subdirectory(tests)

# Finalize test targets with prefix to avoid collisions in superbuild mode
# Keep this after all build folders have been added so they have a chance to register their tests
# using add_*_test_target()
finalize_test_targets("${PROJECT_NAME}")

enable_testing()
set(HIPDNN_IT_CTEST_INSTALL_FILE "${CMAKE_CURRENT_BINARY_DIR}/install_CTestTestfile.cmake")
file(WRITE "${HIPDNN_IT_CTEST_INSTALL_FILE}"
     "# Autogenerated CTestTestfile for installed hipdnn-integration-tests categories.\n"
     "# Tests use relative paths to work in the installed tree.\n")

# The GTest binaries land in CMAKE_BINARY_DIR/bin only once built (RUNTIME_OUTPUT_DIRECTORY,
# Tests.cmake:_add_test_target_internal), but apply_test_category_labels() validates the
# working directory at configure time -- create it up front so a from-scratch configure
# doesn't fail validation before anything has been built.
file(MAKE_DIRECTORY "${CMAKE_BINARY_DIR}/${CMAKE_INSTALL_BINDIR}")

# No FIXTURES_REQUIRED/hipdnn_clear_miopen_test_cache here: none of these
# targets link against or invoke MIOpen (they exercise the hipDNN backend, the
# from-scratch GPU reference implementation, and our own golden data directly),
# so the ASAN-only MIOpen-cache-clear fixture miopen-provider/hipblaslt-provider
# wire up does not apply here.
# hipdnn_gpu_ref_tests has its own tier file: its quick tier is an opt-in list of one
# fp32 case per kernel family (see test_categories_gpu_ref.yaml).
set(HIPDNN_IT_GPU_REF_CATEGORIES_YAML "${CMAKE_CURRENT_SOURCE_DIR}/test_categories_gpu_ref.yaml")
foreach(_it_target hipdnn_integration_tests_unit_tests hipdnn_gpu_ref_tests
                   hipdnn_golden_data_tests)
    set(_it_yaml "${HIPDNN_IT_GTEST_CATEGORIES_YAML}")
    if(_it_target STREQUAL "hipdnn_gpu_ref_tests")
        set(_it_yaml "${HIPDNN_IT_GPU_REF_CATEGORIES_YAML}")
    endif()
    apply_test_category_labels(
        ${_it_target}
        "${_it_yaml}"
        "${CMAKE_BINARY_DIR}/${CMAKE_INSTALL_BINDIR}"
        "${HIPDNN_IT_CTEST_INSTALL_FILE}"
        ENVIRONMENT ${TEST_ENVIRONMENT}
        ENVIRONMENT_MODIFICATION ${TEST_ENVIRONMENT_MODIFICATION}
    )
endforeach()

# Every test of these binaries must run in exactly one tier, and every quick-tier
# pattern must select a test: a test no tier selects never runs, and the YAML filters
# do not report one. The unit-test quick tier must also select no device test. Unlabeled,
# so the superbuild lane (which runs the suites that carry no tier label) runs it, and not
# the per-tier TheRock lanes.
if(Python3_FOUND)
    foreach(_tp_target hipdnn_integration_tests_unit_tests hipdnn_gpu_ref_tests)
        set(_tp_yaml "${HIPDNN_IT_GTEST_CATEGORIES_YAML}")
        # The unit-test quick tier must run on a host without a GPU, so it may select no
        # test that skips for lack of a device. The gpu-ref quick tier runs on the GPU.
        set(_tp_no_device_skips --no-device-skips quick)
        if(_tp_target STREQUAL "hipdnn_gpu_ref_tests")
            set(_tp_yaml "${HIPDNN_IT_GPU_REF_CATEGORIES_YAML}")
            set(_tp_no_device_skips)
        endif()
        add_test(
            NAME ${_tp_target}_tier_partition
            COMMAND ${Python3_EXECUTABLE}
                    ${CMAKE_CURRENT_SOURCE_DIR}/scripts/check_tier_partition.py
                    --yaml ${_tp_yaml}
                    --exe $<TARGET_FILE:${_tp_target}>
                    --require-match quick
                    ${_tp_no_device_skips}
        )
        if(TEST_ENVIRONMENT)
            set_tests_properties(${_tp_target}_tier_partition
                PROPERTIES ENVIRONMENT "${TEST_ENVIRONMENT}")
        endif()
        if(TEST_ENVIRONMENT_MODIFICATION)
            set_tests_properties(${_tp_target}_tier_partition
                PROPERTIES ENVIRONMENT_MODIFICATION "${TEST_ENVIRONMENT_MODIFICATION}")
        endif()
    endforeach()
endif()

# The refusal checks, next to the GTest suites. They are the only pre-registered checks
# staged here: the others run python scripts from the source tree. Labelled from
# test_categories_external.yaml, which matches them by exact name only.
foreach(_refusal_test IN LISTS HIPDNN_IT_CLI_REFUSAL_TESTS)
    set(_refusal_install_cmd
        "add_test(\"${_refusal_test}\" \"../hipdnn_integration_tests${CMAKE_EXECUTABLE_SUFFIX}\""
    )
    foreach(_refusal_arg IN LISTS ${_refusal_test}_ARGS)
        string(APPEND _refusal_install_cmd " \"${_refusal_arg}\"")
    endforeach()
    string(APPEND _refusal_install_cmd ")\n")
    set(_refusal_install_properties
        "PASS_REGULAR_EXPRESSION \"${${_refusal_test}_PASS}\"")
    # Unescaped, as the GTest suites above write theirs: ctest splits the quoted list.
    if(TEST_ENVIRONMENT)
        string(APPEND _refusal_install_properties " ENVIRONMENT \"${TEST_ENVIRONMENT}\"")
    endif()
    if(TEST_ENVIRONMENT_MODIFICATION)
        string(APPEND _refusal_install_properties
               " ENVIRONMENT_MODIFICATION \"${TEST_ENVIRONMENT_MODIFICATION}\"")
    endif()
    file(APPEND "${HIPDNN_IT_CTEST_INSTALL_FILE}"
         "\n${_refusal_install_cmd}"
         "set_tests_properties(\"${_refusal_test}\" PROPERTIES ${_refusal_install_properties})\n")
endforeach()
get_property(_it_staged_install_tests GLOBAL
    PROPERTY "EXTERNAL_TEST_INSTALL_STAGING_hipdnn_integration_tests_ctest")
if(_it_staged_install_tests)
    file(APPEND "${HIPDNN_IT_CTEST_INSTALL_FILE}" "\n${_it_staged_install_tests}")
endif()
apply_ctest_category_labels("${HIPDNN_IT_CTEST_CATEGORIES_YAML}" "${HIPDNN_IT_CTEST_INSTALL_FILE}")

# Install the generated (category-labeled) CTestTestfile so
# `ctest -L quick|standard|...` works from the installed tree.
install(FILES "${HIPDNN_IT_CTEST_INSTALL_FILE}"
        DESTINATION "${CMAKE_INSTALL_BINDIR}/hipdnn_integration_tests_ctest"
        RENAME "CTestTestfile.cmake")

include(CMakePackageConfigHelpers)

set(HIPDNN_INTEGRATION_TESTS_VERSION "0.1.0")

set_target_properties(
    ${INTEGRATION_TESTS_EXE}
    PROPERTIES
        INSTALL_RPATH
        "\$ORIGIN/../${CMAKE_INSTALL_LIBDIR};\$ORIGIN/../${CMAKE_INSTALL_LIBDIR}/hipdnn_plugins/engines"
        INSTALL_RPATH_USE_LINK_PATH TRUE
        BUILD_RPATH_USE_ORIGIN TRUE
)

# Install the executables with an export set
install(TARGETS ${INTEGRATION_TESTS_EXE}
    EXPORT ${INTEGRATION_TESTS_EXE}_targets
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
)

# --- Package export infrastructure ---

# Generate Config.cmake from template
configure_package_config_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/cmake/${INTEGRATION_TESTS_EXE}Config.cmake.in"
    "${CMAKE_BINARY_DIR}/${CMAKE_INSTALL_LIBDIR}/cmake/${INTEGRATION_TESTS_EXE}/${INTEGRATION_TESTS_EXE}Config.cmake"
    INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/${INTEGRATION_TESTS_EXE}
)

# Generate ConfigVersion.cmake
write_basic_package_version_file(
    "${CMAKE_BINARY_DIR}/${CMAKE_INSTALL_LIBDIR}/cmake/${INTEGRATION_TESTS_EXE}/${INTEGRATION_TESTS_EXE}ConfigVersion.cmake"
    VERSION ${HIPDNN_INTEGRATION_TESTS_VERSION}
    COMPATIBILITY AnyNewerVersion
)

# Build-tree export so superbuild consumers can find the package without installing
set(_it_exported_targets ${INTEGRATION_TESTS_EXE})
if(TARGET hipdnn_model_runner_tests)
    list(APPEND _it_exported_targets hipdnn_model_runner_tests)
endif()
export(TARGETS ${_it_exported_targets}
    FILE "${CMAKE_BINARY_DIR}/${CMAKE_INSTALL_LIBDIR}/cmake/${INTEGRATION_TESTS_EXE}/${INTEGRATION_TESTS_EXE}Targets.cmake"
)

# Install-tree exports
install(EXPORT ${INTEGRATION_TESTS_EXE}_targets
    FILE ${INTEGRATION_TESTS_EXE}Targets.cmake
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/${INTEGRATION_TESTS_EXE}
)

install(FILES
    "${CMAKE_BINARY_DIR}/${CMAKE_INSTALL_LIBDIR}/cmake/${INTEGRATION_TESTS_EXE}/${INTEGRATION_TESTS_EXE}Config.cmake"
    "${CMAKE_BINARY_DIR}/${CMAKE_INSTALL_LIBDIR}/cmake/${INTEGRATION_TESTS_EXE}/${INTEGRATION_TESTS_EXE}ConfigVersion.cmake"
    "${CMAKE_CURRENT_SOURCE_DIR}/cmake/HipdnnIntegrationTestHelpers.cmake"
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/${INTEGRATION_TESTS_EXE}
)
if(HIPDNNINTEGRATIONTESTS_ENABLE_MODEL_RUNNER)
    install(FILES "${CMAKE_CURRENT_SOURCE_DIR}/cmake/ModelRunnerTests.cmake"
                  "${CMAKE_CURRENT_SOURCE_DIR}/test_categories_model_runner.yaml"
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/${INTEGRATION_TESTS_EXE})
endif()

add_clang_tidy_custom_target()
hipdnn_apply_long_path_manifest()
