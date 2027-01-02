# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

foreach(required_variable
        COMPONENT_SOURCE_DIR
        COMPONENT_BINARY_DIR
        PACKAGE_SOURCE_DIR
        PACKAGE_WORK_DIR
        TEST_GENERATOR
        TEST_WITH_BLAS
        CTEST_COMMAND)
    if(NOT DEFINED ${required_variable})
        message(FATAL_ERROR "${required_variable} is required.")
    endif()
endforeach()

# Initialize fresh builds with the parent's launcher, including any arguments.
if(TEST_CXX_COMPILER_LAUNCHER)
    set(ENV{CMAKE_CXX_COMPILER_LAUNCHER} "${TEST_CXX_COMPILER_LAUNCHER}")
endif()

set(_generator_arguments -G "${TEST_GENERATOR}")
if(TEST_GENERATOR_PLATFORM)
    list(APPEND _generator_arguments -A "${TEST_GENERATOR_PLATFORM}")
endif()
if(TEST_GENERATOR_TOOLSET)
    list(APPEND _generator_arguments -T "${TEST_GENERATOR_TOOLSET}")
endif()

set(_configure_cache_arguments "-DHOSTNUMERICS_SOURCE_DIR=${COMPONENT_SOURCE_DIR}")
if(TEST_CXX_COMPILER)
    list(
        APPEND
        _configure_cache_arguments
        "-DCMAKE_CXX_COMPILER:FILEPATH=${TEST_CXX_COMPILER}"
    )
endif()
if(TEST_MAKE_PROGRAM)
    list(
        APPEND
        _configure_cache_arguments
        "-DCMAKE_MAKE_PROGRAM:FILEPATH=${TEST_MAKE_PROGRAM}"
    )
endif()
if(TEST_CONFIG)
    list(
        APPEND
        _configure_cache_arguments
        "-DCMAKE_BUILD_TYPE=${TEST_CONFIG}"
    )
endif()
# Reuse GoogleTest from the parent test build rather than fetching it per consumer.
if(TEST_GTEST_SOURCE_DIR)
    list(APPEND _configure_cache_arguments "-DFETCHCONTENT_SOURCE_DIR_GOOGLETEST=${TEST_GTEST_SOURCE_DIR}")
elseif(TEST_GTEST_DIR)
    list(APPEND _configure_cache_arguments "-DGTest_DIR=${TEST_GTEST_DIR}")
endif()
if(DEFINED TEST_CXX_FLAGS)
    list(
        APPEND
        _configure_cache_arguments
        "-DCMAKE_CXX_FLAGS=${TEST_CXX_FLAGS}"
    )
endif()
if(DEFINED TEST_EXE_LINKER_FLAGS)
    list(
        APPEND
        _configure_cache_arguments
        "-DCMAKE_EXE_LINKER_FLAGS=${TEST_EXE_LINKER_FLAGS}"
    )
endif()

# Build one nested producer or consumer with the package-test CPU budget.
function(_build_project build_dir label)
    # This test runs serially, so nested builds use the job's CMAKE_BUILD_PARALLEL_LEVEL when it
    # sets one. Otherwise they keep a small budget.
    set(_build_command "${CMAKE_COMMAND}" --build "${build_dir}")
    if(NOT DEFINED ENV{CMAKE_BUILD_PARALLEL_LEVEL})
        list(APPEND _build_command --parallel 2)
    endif()
    if(TEST_CONFIG)
        list(APPEND _build_command --config "${TEST_CONFIG}")
    endif()
    execute_process(
        COMMAND ${_build_command}
        RESULT_VARIABLE _build_result
        OUTPUT_VARIABLE _build_output
        ERROR_VARIABLE _build_error
    )
    if(NOT _build_result EQUAL 0)
        message(FATAL_ERROR
            "${label} build failed.\n${_build_output}\n${_build_error}"
        )
    endif()
endfunction()

# Install one nested producer into its task-owned prefix.
function(_install_project build_dir install_dir label)
    set(
        _install_command
        "${CMAKE_COMMAND}" --install "${build_dir}" --prefix "${install_dir}"
    )
    if(TEST_CONFIG)
        list(APPEND _install_command --config "${TEST_CONFIG}")
    endif()
    execute_process(
        COMMAND ${_install_command}
        RESULT_VARIABLE _install_result
        OUTPUT_VARIABLE _install_output
        ERROR_VARIABLE _install_error
    )
    if(NOT _install_result EQUAL 0)
        message(FATAL_ERROR
            "${label} install failed.\n"
            "${_install_output}\n${_install_error}"
        )
    endif()

    # Public metadata headers, descriptor adapters, and device generators
    # use these internal headers.
    file(GLOB_RECURSE _installed_detail_headers
        LIST_DIRECTORIES FALSE
        RELATIVE "${install_dir}/include/roc/hostnumerics/detail"
        "${install_dir}/include/roc/hostnumerics/detail/*"
    )
    if(NOT _installed_detail_headers STREQUAL
       "counter_random.hpp;layout_offset.hpp;prime.hpp;small_float.hpp")
        message(FATAL_ERROR
            "${label} installed unexpected internal headers: "
            "${_installed_detail_headers}."
        )
    endif()

endfunction()

# Configure a fresh downstream project and run its installed-package tests.
function(_run_consumer install_dir case_name project)
    set(_build_dir "${PACKAGE_WORK_DIR}/${case_name}")
    file(REMOVE_RECURSE "${_build_dir}")
    set(
        _configure_command
        "${CMAKE_COMMAND}"
        -S "${PACKAGE_SOURCE_DIR}/${project}"
        -B "${_build_dir}"
        ${_generator_arguments}
        ${_configure_cache_arguments}
        "-DCMAKE_PREFIX_PATH=${install_dir}"
        ${ARGN}
    )
    execute_process(
        COMMAND ${_configure_command}
        RESULT_VARIABLE _configure_result
        OUTPUT_VARIABLE _configure_output
        ERROR_VARIABLE _configure_error
    )
    if(NOT _configure_result EQUAL 0)
        message(FATAL_ERROR
            "${case_name} configure failed.\n"
            "${_configure_output}\n${_configure_error}"
        )
    endif()

    _build_project("${_build_dir}" "${case_name}")

    set(
        _test_command
        "${CTEST_COMMAND}" --test-dir "${_build_dir}" --output-on-failure --no-tests=error
    )
    if(TEST_CONFIG)
        list(APPEND _test_command --build-config "${TEST_CONFIG}")
    endif()
    execute_process(
        COMMAND ${_test_command}
        RESULT_VARIABLE _test_result
        OUTPUT_VARIABLE _test_output
        ERROR_VARIABLE _test_error
    )
    if(NOT _test_result EQUAL 0)
        message(FATAL_ERROR
            "${case_name} test failed.\n${_test_output}\n${_test_error}"
        )
    endif()
endfunction()

# Assert that requesting one package component fails with a stable diagnostic.
function(
    _expect_component_failure
    install_dir
    case_name
    component
    expected_message
)
    set(_build_dir "${PACKAGE_WORK_DIR}/${case_name}")
    file(REMOVE_RECURSE "${_build_dir}")
    set(
        _configure_command
        "${CMAKE_COMMAND}"
        -S "${PACKAGE_SOURCE_DIR}/component"
        -B "${_build_dir}"
        ${_generator_arguments}
        ${_configure_cache_arguments}
        "-DCMAKE_PREFIX_PATH=${install_dir}"
        "-DHostNumerics_TEST_COMPONENT=${component}"
        "-DHostNumerics_TEST_EXPECTED_COMPONENTS=${component}"
        ${ARGN}
    )
    execute_process(
        COMMAND ${_configure_command}
        RESULT_VARIABLE _configure_result
        OUTPUT_VARIABLE _configure_output
        ERROR_VARIABLE _configure_error
    )
    if(_configure_result EQUAL 0)
        message(FATAL_ERROR
            "${case_name} unexpectedly configured successfully."
        )
    endif()

    set(_combined_output "${_configure_output}\n${_configure_error}")
    string(FIND "${_combined_output}" "${expected_message}" _message_position)
    if(_message_position EQUAL -1)
        message(FATAL_ERROR
            "${case_name} failed without the expected diagnostic:\n"
            "  ${expected_message}\n"
            "Actual output:\n${_combined_output}"
        )
    endif()
endfunction()

# Check which targets an explicit component request makes available.
function(_run_component install_dir case_name component expected_components)
    _run_consumer(
        "${install_dir}" "${case_name}" component
        "-DHostNumerics_TEST_COMPONENT=${component}"
        "-DHostNumerics_TEST_EXPECTED_COMPONENTS=${expected_components}"
        ${ARGN}
    )
endfunction()

file(REMOVE_RECURSE "${PACKAGE_WORK_DIR}")
file(MAKE_DIRECTORY "${PACKAGE_WORK_DIR}")

set(_full_install_dir "${PACKAGE_WORK_DIR}/full-install")
_build_project("${COMPONENT_BINARY_DIR}" "HostNumerics producer")
_install_project(
    "${COMPONENT_BINARY_DIR}"
    "${_full_install_dir}"
    "HostNumerics producer"
)

_run_component(
    "${_full_install_dir}"
    full-core
    Core
    Core
    "-DCMAKE_MODULE_PATH=${PACKAGE_SOURCE_DIR}/dependency-search-traps"
)
_run_component(
    "${_full_install_dir}"
    full-operations
    Operations
    "Core,Operations"
)
_run_consumer("${_full_install_dir}" full-default no_components)
_run_component(
    "${_full_install_dir}"
    full-amd-gpu-layout
    AMDGPULayout
    "Core,AMDGPULayout"
)

file(
    GLOB_RECURSE
    _blas_target_files
    "${_full_install_dir}/*HostNumericsBLASTargets.cmake"
)
if(TEST_WITH_BLAS)
    if(NOT _blas_target_files)
        message(FATAL_ERROR "The BLAS build did not install the BLAS target.")
    endif()
    list(GET _blas_target_files 0 _blas_target_file)
    file(READ "${_blas_target_file}" _blas_targets)
    if(NOT _blas_targets MATCHES "CBLAS::CBLAS")
        message(FATAL_ERROR
            "The installed BLAS target does not link through CBLAS::CBLAS."
        )
    endif()
    _run_component(
        "${_full_install_dir}"
        full-blas
        BLAS
        "Core,Operations,BLAS"
    )
    _expect_component_failure(
        "${_full_install_dir}"
        missing-cblas-dependency
        BLAS
        "the BLAS component requires CBLAS::CBLAS"
        -DCMAKE_DISABLE_FIND_PACKAGE_CBLAS=TRUE
    )
    _expect_component_failure(
        "${_full_install_dir}"
        incompatible-cblas-integer-abi
        BLAS
        "the BLAS component requires CBLAS::CBLAS"
        "-DCMAKE_MODULE_PATH=${PACKAGE_SOURCE_DIR}/fake-ilp64-cblas"
        "-DCBLAS_INCLUDE_DIR=${PACKAGE_SOURCE_DIR}/fake-ilp64-cblas"
    )
elseif(_blas_target_files)
    message(FATAL_ERROR "The build without BLAS installed an unexpected BLAS target.")
endif()

foreach(_openmp_component Core Operations AMDGPULayout)
    _expect_component_failure(
        "${_full_install_dir}"
        "missing-openmp-dependency-${_openmp_component}"
        "${_openmp_component}"
        "the Core component requires OpenMP::OpenMP_CXX"
        -DCMAKE_DISABLE_FIND_PACKAGE_OpenMP=TRUE
    )
endforeach()

_expect_component_failure(
    "${_full_install_dir}"
    unknown-component
    NotAComponent
    "does not support component \"NotAComponent\""
)

set(_source_build_dir "${PACKAGE_WORK_DIR}/source-producer")

# Reconfigure the same embedded build for the parent's aliased BLAS provider.
# Separate install prefixes keep exports from one configuration out of the other.
function(_install_source_package install_dir with_blas)
    execute_process(
        COMMAND
            "${CMAKE_COMMAND}"
            -S "${PACKAGE_SOURCE_DIR}/source_build"
            -B "${_source_build_dir}"
            ${_generator_arguments}
            ${_configure_cache_arguments}
            "-DHostNumerics_SOURCE_DIR=${COMPONENT_SOURCE_DIR}"
            "-DHOSTNUMERICS_BUILD_BLAS_BACKEND=${with_blas}"
        RESULT_VARIABLE _result
        OUTPUT_VARIABLE _output
        ERROR_VARIABLE _error
    )
    if(NOT _result EQUAL 0)
        message(FATAL_ERROR
            "Source build (BLAS ${with_blas}) configure failed.\n${_output}\n${_error}"
        )
    endif()
    _build_project("${_source_build_dir}" "Source producer (BLAS ${with_blas})")
    _install_project("${_source_build_dir}" "${install_dir}" "Source producer (BLAS ${with_blas})")
endfunction()

set(_minimal_install_dir "${PACKAGE_WORK_DIR}/minimal-install")
_install_source_package("${_minimal_install_dir}" OFF)
_run_consumer("${_minimal_install_dir}" minimal-default no_components)
_expect_component_failure(
    "${_minimal_install_dir}"
    unavailable-blas-component
    BLAS
    "component \"BLAS\" is unavailable: this installation was built without "
)

if(TEST_WITH_BLAS)
    set(_source_install_dir "${PACKAGE_WORK_DIR}/source-install")
    _install_source_package("${_source_install_dir}" ON)
    _run_component("${_source_install_dir}" source-blas BLAS "Core,Operations,BLAS")
    _run_consumer("${_source_install_dir}" source-default no_components)
endif()

message(STATUS "HostNumerics package component tests passed.")
