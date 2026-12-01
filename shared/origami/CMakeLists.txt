# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

cmake_minimum_required(VERSION 3.25.2)

project(Origami VERSION 1.0.0 LANGUAGES CXX)

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")

include(dependencies)

rocm_setup_version(VERSION ${PROJECT_VERSION})

option(ORIGAMI_BUILD_SHARED_LIBS "Build Origami libraries as shared vs static." ON)
option(ORIGAMI_ENABLE_PYTHON "Enable Python bindings." OFF)
option(ORIGAMI_BUILD_TESTING "Build tests." OFF)
option(ORIGAMI_ENABLE_FETCH "Auto-fetch dependencies with FetchContent" ON)

find_package(hip REQUIRED)

set(BUILD_SHARED_LIBS "${ORIGAMI_BUILD_SHARED_LIBS}")
add_library(origami)

rocm_set_soversion(origami "${PROJECT_VERSION_MAJOR}.${PROJECT_VERSION_MINOR}")

add_library(roc::origami ALIAS origami)

set_target_properties(origami PROPERTIES
    POSITION_INDEPENDENT_CODE ON
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON
)
target_compile_features(origami PUBLIC cxx_std_17)

include(GenerateExportHeader)
generate_export_header(origami
    BASE_NAME ORIGAMI
    EXPORT_MACRO_NAME ORIGAMI_EXPORT
    EXPORT_FILE_NAME "${PROJECT_BINARY_DIR}/include/origami/origami_export.h"
    STATIC_DEFINE ORIGAMI_STATIC
)
if(NOT BUILD_SHARED_LIBS)
    target_compile_definitions(origami PUBLIC ORIGAMI_STATIC)
endif()

add_library(origami-headers INTERFACE)
add_library(roc::origami-headers ALIAS origami-headers)

target_compile_features(origami-headers INTERFACE cxx_std_17)

target_sources(origami-headers
    INTERFACE
    FILE_SET HEADERS
    BASE_DIRS
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
        "${PROJECT_BINARY_DIR}/include"
    FILES
        "${CMAKE_CURRENT_SOURCE_DIR}/include/origami/attention.hpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/include/origami/gemm.hpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/include/origami/hardware.hpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/include/origami/heuristics.hpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/include/origami/logger.hpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/include/origami/math.hpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/include/origami/origami.hpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/include/origami/streamk.hpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/include/origami/types.hpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/include/origami/simulator/tensilelite/formocast.hpp"
        "${CMAKE_CURRENT_SOURCE_DIR}/include/origami/simulator/tensilelite/formocast_simulator.hpp"
        "${PROJECT_BINARY_DIR}/include/origami/origami_export.h"
)
target_include_directories(
    origami-headers INTERFACE $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)

target_link_libraries(origami-headers INTERFACE hip::host)

set_target_properties(origami-headers PROPERTIES VERIFY_INTERFACE_HEADER_SETS ON)

target_link_libraries(origami PUBLIC roc::origami-headers)

add_dependencies(origami origami-headers_verify_interface_header_sets)

target_sources(
    origami
    PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src/origami/attention.cpp"
            "${CMAKE_CURRENT_SOURCE_DIR}/src/origami/gemm.cpp"
            "${CMAKE_CURRENT_SOURCE_DIR}/src/origami/hardware.cpp"
            "${CMAKE_CURRENT_SOURCE_DIR}/src/origami/heuristics.cpp"
            "${CMAKE_CURRENT_SOURCE_DIR}/src/origami/logger.cpp"
            "${CMAKE_CURRENT_SOURCE_DIR}/src/origami/origami.cpp"
            "${CMAKE_CURRENT_SOURCE_DIR}/src/origami/streamk.cpp"
            "${CMAKE_CURRENT_SOURCE_DIR}/src/origami/types.cpp"
            "${CMAKE_CURRENT_SOURCE_DIR}/src/simulator/tensilelite/formocast_simulator.cpp"
            "${CMAKE_CURRENT_SOURCE_DIR}/src/simulator/tensilelite/formocast.cpp"
)

target_link_libraries(origami PRIVATE hip::host)

# Windows VERSIONINFO for the shipped origami DLL and test binary. Each binary is stamped where it
# is created, and the check at the end of this file fails configure, on every platform, if a DLL/EXE
# target here has no version resource. The sparse checkout for the Python install in README.md
# includes the shared module; checkouts without it, such as an sdist, skip version resources.
include("${CMAKE_CURRENT_SOURCE_DIR}/../../cmake/modules/rocm_libraries_version_resource.cmake"
        OPTIONAL RESULT_VARIABLE _origami_version_resource_module)
if(NOT _origami_version_resource_module AND WIN32)
    message(WARNING "Origami: cmake/modules/rocm_libraries_version_resource.cmake is not in this checkout; "
                    "origami.dll will be built without a version resource. Add cmake/modules to a sparse "
                    "checkout to embed it.")
endif()
set(ORIGAMI_VERSION_COMMIT_ID "unknown")
if(WIN32 AND GIT)
    execute_process(
        COMMAND "${GIT}" rev-parse HEAD
        WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
        OUTPUT_VARIABLE _origami_git_commit_id
        RESULT_VARIABLE _origami_git_result
        OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_QUIET)
    if(_origami_git_result EQUAL 0 AND _origami_git_commit_id)
        set(ORIGAMI_VERSION_COMMIT_ID "${_origami_git_commit_id}")
    endif()
endif()

# Stamp TARGET with origami's version resource. Does nothing without the shared module, or for a
# static library, which has no PE image of its own.
function(origami_add_version_resource TARGET DESCRIPTION)
    get_target_property(type ${TARGET} TYPE)
    if(NOT _origami_version_resource_module OR type STREQUAL "STATIC_LIBRARY")
        return()
    endif()
    rocm_libraries_add_version_resource(${TARGET} "${TARGET}" "${DESCRIPTION}"
        VERSION "${PROJECT_VERSION_MAJOR}.${PROJECT_VERSION_MINOR}.${PROJECT_VERSION_PATCH}"
        PRODUCT_NAME "AMD ROCm Origami ${PROJECT_VERSION_MAJOR}.${PROJECT_VERSION_MINOR} (${PROJECT_VERSION_TWEAK})"
        COMMENTS "Git commit: ${ORIGAMI_VERSION_COMMIT_ID}")
endfunction()

origami_add_version_resource(origami
    "AMD Origami - Analytical GEMM Kernel Configuration Selection Library for GPU Computing")

if(ORIGAMI_ENABLE_PYTHON)
    add_subdirectory(python)
endif()

if(ORIGAMI_BUILD_TESTING OR BUILD_TESTING)
    enable_testing()
    add_subdirectory(tests)
endif()

if(ORIGAMI_INSTALL_COMPONENT)
    rocm_install(TARGETS origami COMPONENT "${ORIGAMI_INSTALL_COMPONENT}")

    install(TARGETS origami-headers
        EXPORT origami-targets
        FILE_SET HEADERS
        DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}"
        COMPONENT "${ORIGAMI_INSTALL_COMPONENT}"
    )

    set(_origami_config_dir "${CMAKE_INSTALL_LIBDIR}/cmake/origami")
    install(EXPORT origami-targets
        NAMESPACE roc::
        DESTINATION "${_origami_config_dir}"
        COMPONENT "${ORIGAMI_INSTALL_COMPONENT}"
    )

    include(CMakePackageConfigHelpers)
    configure_package_config_file(
        "${CMAKE_CURRENT_SOURCE_DIR}/cmake/origami-config.cmake.in"
        "${CMAKE_CURRENT_BINARY_DIR}/origami-config.cmake"
        INSTALL_DESTINATION "${_origami_config_dir}"
    )
    write_basic_package_version_file(
        "${CMAKE_CURRENT_BINARY_DIR}/origami-config-version.cmake"
        VERSION "${PROJECT_VERSION}"
        COMPATIBILITY SameMajorVersion
    )
    install(FILES
        "${CMAKE_CURRENT_BINARY_DIR}/origami-config.cmake"
        "${CMAKE_CURRENT_BINARY_DIR}/origami-config-version.cmake"
        DESTINATION "${_origami_config_dir}"
        COMPONENT "${ORIGAMI_INSTALL_COMPONENT}"
    )
    unset(_origami_config_dir)
else()
    rocm_install(TARGETS origami)

    install(TARGETS origami-headers
        EXPORT origami-targets
        FILE_SET HEADERS
        DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}"
        COMPONENT devel
    )

    rocm_export_targets(
        TARGETS
        roc::origami
        roc::origami-headers
        DEPENDS
        PACKAGE
        hip
        NAMESPACE
        roc::
    )
endif()

if(ORIGAMI_BUILD_TESTING OR BUILD_TESTING)
    rocm_install(TARGETS origami-tests COMPONENT tests)
endif()

# Every DLL/EXE target defined here needs origami_add_version_resource where it is created. The
# Python extension is excluded because it installs as a Python package, not to bin/.
if(_origami_version_resource_module)
    rocm_libraries_check_version_resources(
        DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
        EXCLUDE _pyorigami)
endif()
