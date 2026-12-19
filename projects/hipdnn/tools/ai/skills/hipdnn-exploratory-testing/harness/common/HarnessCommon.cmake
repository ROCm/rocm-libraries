# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

# Shared CMake for every harness lane. A lane's CMakeLists.txt does:
#
#   cmake_minimum_required(VERSION 3.25.2)
#   project(harness_<lane> LANGUAGES CXX)
#   if(NOT HARNESS_COMMON)
#       set(HARNESS_COMMON "${CMAKE_CURRENT_LIST_DIR}/../common")
#   endif()
#   include("${HARNESS_COMMON}/HarnessCommon.cmake")
#   harness_add_test(<name> <sources...>)
#
# `build-lane.sh` passes HARNESS_COMMON (the directory holding this file), so a lane builds from any
# checkout layout. The lane consumes an installed hipDNN exactly like an external user:
# find_package() only, no in-tree targets, no private headers.
#
# Cache variables:
#   HIPDNN_INSTALL     hipDNN install prefix under test (required)
#   ROCM_PATH          ROCm prefix (default: $ENV{ROCM_PATH}, else /opt/rocm)
#   HARNESS_NO_RTTI    compile with -fno-rtti like hipDNN's samples and tests (default ON)
#
# Other prefixes (for example one that holds GTest) come from CMAKE_PREFIX_PATH in the environment.
# Compiler and linker flags come from CXXFLAGS and LDFLAGS in the environment, so a sanitizer
# variant needs no lane change.

include_guard(GLOBAL)

get_filename_component(HARNESS_COMMON_DIR "${CMAKE_CURRENT_LIST_DIR}" ABSOLUTE)

set(HIPDNN_INSTALL "" CACHE PATH "hipDNN install prefix under test")
if(DEFINED ENV{ROCM_PATH} AND NOT "$ENV{ROCM_PATH}" STREQUAL "")
    set(_harness_rocm_default "$ENV{ROCM_PATH}")
else()
    set(_harness_rocm_default "/opt/rocm")
endif()
set(ROCM_PATH "${_harness_rocm_default}" CACHE PATH "ROCm prefix")
option(HARNESS_NO_RTTI "Compile with -fno-rtti, matching hipDNN's samples and tests" ON)

if(NOT EXISTS "${HIPDNN_INSTALL}/lib/cmake/hipdnn_frontend/hipdnn_frontendConfig.cmake")
    message(FATAL_ERROR
        "No hipDNN install at HIPDNN_INSTALL='${HIPDNN_INSTALL}': "
        "expected lib/cmake/hipdnn_frontend/hipdnn_frontendConfig.cmake. "
        "Pass -DHIPDNN_INSTALL=<prefix>."
    )
endif()

# Consumers find hipDNN through CMAKE_PREFIX_PATH, as a user of a ROCm + hipDNN install would.
list(PREPEND CMAKE_PREFIX_PATH "${HIPDNN_INSTALL}" "${ROCM_PATH}")

# ROCm clang is required: hipDNN's headers and the HIP runtime headers are consumed with it.
if(NOT CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    message(FATAL_ERROR
        "Configure with ROCm clang: -DCMAKE_CXX_COMPILER=${ROCM_PATH}/llvm/bin/clang++ "
        "(got ${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER})."
    )
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON) # plugin loading uses dlopen; matches hipDNN's samples
if(HARNESS_NO_RTTI)
    add_compile_options(-fno-rtti)
endif()
add_compile_options(-Wall -Wextra)

find_package(hip REQUIRED)
find_package(Threads REQUIRED)
find_package(hipdnn_frontend CONFIG REQUIRED)  # targets: hipdnn_frontend, hipdnn_frontend_dynamic
# hipdnn_test_sdk is the only home of the CPU reference (CpuFpReference*.hpp) and its tolerances.
# It is installed (Development component), and hipDNN's own samples link it for validation.
find_package(hipdnn_test_sdk CONFIG REQUIRED)  # target: hipdnn_test_sdk
# cuDNN-compat shim headers are optional: present when HIPDNN_ENABLE_CUDNN_COMPATIBILITY was ON.
if(hipdnn_frontend_cudnn_compatibility_FOUND)
    set(HARNESS_HAS_CUDNN_COMPAT ON)
else()
    set(HARNESS_HAS_CUDNN_COMPAT OFF)
endif()

# GTest comes from an installed package on CMAKE_PREFIX_PATH or the system; nothing is fetched.
find_package(GTest CONFIG QUIET)
if(NOT TARGET GTest::gtest_main)
    find_package(GTest REQUIRED)
endif()

# Where each lane's test binaries land: <build-dir>/<lane-id>/bin, which run-tests.sh scans.
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

# harness_add_test(<name> <sources...>)
#   Builds one gtest executable linked to the frontend, test SDK, hip, GTest and the harness
#   helpers. run-tests.sh lists its tests and runs each as one process. Name tests that execute on
#   the device Device*; the listing never executes a test body.
function(harness_add_test name)
    add_executable(${name} ${ARGN})
    target_include_directories(${name} PRIVATE "${HARNESS_COMMON_DIR}/include")
    target_link_libraries(${name} PRIVATE
        hip::host hipdnn_frontend hipdnn_test_sdk Threads::Threads GTest::gtest_main
    )
    if(TARGET GTest::gmock)
        target_link_libraries(${name} PRIVATE GTest::gmock)
    endif()
    if(HARNESS_HAS_CUDNN_COMPAT)
        target_compile_definitions(${name} PRIVATE HARNESS_HAS_CUDNN_COMPAT=1)
    endif()
endfunction()

# harness_add_drafts(<drafts-dir>)
#   Builds every <drafts-dir>/*.cpp as its own gtest executable `draft_<file>` through
#   harness_add_test, so a draft added later needs no CMake edit (an empty or absent directory
#   adds nothing). CONFIGURE_DEPENDS makes a rebuild notice new files.
function(harness_add_drafts drafts_dir)
    file(GLOB draft_sources CONFIGURE_DEPENDS "${drafts_dir}/*.cpp")
    foreach(src IN LISTS draft_sources)
        get_filename_component(draft_name "${src}" NAME_WE)
        harness_add_test(draft_${draft_name} "${src}")
    endforeach()
endfunction()
