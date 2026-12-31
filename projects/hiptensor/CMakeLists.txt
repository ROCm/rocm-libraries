###############################################################################
 #
 # MIT License
 #
 # Copyright (C) 2023-2026 Advanced Micro Devices, Inc. All rights reserved.
 #
 # Permission is hereby granted, free of charge, to any person obtaining a copy
 # of this software and associated documentation files (the "Software"), to deal
 # in the Software without restriction, including without limitation the rights
 # to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 # copies of the Software, and to permit persons to whom the Software is
 # furnished to do so, subject to the following conditions:
 #
 # The above copyright notice and this permission notice shall be included in
 # all copies or substantial portions of the Software.
 #
 # THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 # IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 # FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 # AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 # LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 # OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
 # THE SOFTWARE.
 #
 ###############################################################################

cmake_minimum_required(VERSION 3.14)
message(STATUS "CMake version: ${CMAKE_VERSION}")

# NOTE: This has to be initialized before the project() command appears
# Set the default of CMAKE_BUILD_TYPE to be release, unless user specifies with -D.  MSVC_IDE does not use CMAKE_BUILD_TYPE
if(NOT DEFINED CMAKE_CONFIGURATION_TYPES AND NOT DEFINED CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Choose the type of build, options are: Debug Release RelWithDebInfo MinSizeRel.")
endif()
message(STATUS "CMAKE_BUILD_TYPE=${CMAKE_BUILD_TYPE}")
set(CMAKE_EXPORT_COMPILE_COMMANDS ON CACHE BOOL "" FORCE)

if(NOT DEFINED CMAKE_INSTALL_PREFIX)
    if(NOT WIN32)
        set(CMAKE_INSTALL_PREFIX "/opt/rocm" CACHE PATH "Install path prefix, prepended onto install directories")
    else()
        set(CMAKE_INSTALL_PREFIX "C:/dist/TheRock" CACHE PATH "Install path prefix, prepended onto install directories")
    endif()
endif()
if(NOT DEFINED CPACK_PACKAGING_INSTALL_PREFIX)
    set(CPACK_PACKAGING_INSTALL_PREFIX "${CMAKE_INSTALL_PREFIX}" CACHE PATH "Install path prefix for packages.")
    set(CPACK_SET_DESTDIR OFF)
endif()

# This helps cmake properly find hip-config.cmake
list(APPEND CMAKE_PREFIX_PATH $ENV{ROCM_PATH} ${ROCM_PATH} /opt/rocm)
# Append our library helper cmake path and the cmake path for hip (for convenience).
# Users may override HIP path by specifying their own in CMAKE_MODULE_PATH
list(APPEND CMAKE_MODULE_PATH ${CMAKE_CURRENT_SOURCE_DIR}/cmake)

# Build shared libs
set(BUILD_SHARED_LIBS ON)

project(hiptensor)

# Enable the RC language so the Windows version resource (version.rc) is compiled.
# Visual Studio generators handle .rc natively, but the Ninja/Makefile generators
# TheRock uses with clang on Windows need RC enabled to configure CMAKE_RC_COMPILER
# (llvm-rc).
if(WIN32)
    enable_language(RC)
endif()

# Set ROCM_LIBRARIES_ROOT if not already set (for monorepo builds vs standalone)
if(NOT DEFINED ROCM_LIBRARIES_ROOT)
    set(ROCM_LIBRARIES_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../..")
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

#Set clang - driver mode to g++
set(CLANG_DRIVER_MODE "--driver-mode=g++")
set(CMAKE_CXX_FLAGS_DEBUG "${CMAKE_CXX_FLAGS_DEBUG} -g -O1 -ggdb")           # clang++ crashes with -O0
set(CMAKE_CXX_FLAGS_MINSIZEREL "${CMAKE_CXX_FLAGS_MINSIZEREL} -O2 -DNDEBUG") # clang++ failed to build the project with the default -Os

# Project options
if(CMAKE_PROJECT_NAME STREQUAL "hiptensor")
    option(HIPTENSOR_BUILD_TESTS "Build hiptensor tests" ON)
    option(HIPTENSOR_BUILD_SAMPLES "Build hiptensor samples" ON)
    option(HIPTENSOR_BUILD_COMPRESSED_DBG "Enable compressed debug symbols" ON)
    option(HIPTENSOR_DEFAULT_STRIDES_COL_MAJOR "Set hiptensor default strides to column major" ON)
    option(BUILD_OFFLOAD_COMPRESS "Build hiptensor with offload compression" ON)
    option(HIPTENSOR_ENABLE_COVERAGE "Build with LLVM source-based code coverage (clang only)" OFF)
    option(HIPTENSOR_CODE_COVERAGE "Deprecated alias of HIPTENSOR_ENABLE_COVERAGE" OFF)
    option(HIPTENSOR_INLINE_UNARY_OPS "Inline all unary ops for best runtime performance (slower compilation)" OFF)
    option(HIPTENSOR_ENABLE_ROCKE_BACKEND "Build the rocKE backend, which plans select with HIPTENSOR_BACKEND=rocke" OFF)
    option(HIPTENSOR_ENABLE_ROCKE_JIT "Build the rocKE backend's JIT and kernel cache (needs HIPTENSOR_ENABLE_ROCKE_BACKEND; links COMGR)" ON)
    option(HIPTENSOR_ENABLE_KE_BACKEND "Build the KE backend, which plans select with HIPTENSOR_BACKEND=ke" ON)
    option(HIPTENSOR_ENABLE_KE_JIT "Build the KE backend's JIT and kernel cache (needs HIPTENSOR_ENABLE_KE_BACKEND; links hipRTC)" ON)
    if(WIN32)
        option(CREATE_TEST_APP_LOCAL_DEPLOY "Copy ROCm runtime DLLs next to test binaries so they take precedence over System32 (Windows only)" OFF)
    endif()
endif()

# Setup output paths
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY  ${CMAKE_BINARY_DIR}/bin)
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY  ${CMAKE_BINARY_DIR}/lib)
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY  ${CMAKE_BINARY_DIR}/lib)

# ROCm setup
find_package(ROCmCMakeBuildTools 0.8 CONFIG REQUIRED)
include(ROCMSetupVersion)
include(ROCMCreatePackage)
include(ROCMInstallTargets)
include(ROCMCheckTargetIds)
include(ROCMClients)

include(ROCMPackageConfigHelpers)
include(ROCMInstallSymlinks)
include(CheckCXXCompilerFlag)

# check if ROCm supports `__hip_fp8_e5m2` and `__hip_fp8_e4m3`
include(cmake/Macros/CheckF8.cmake)
check_f8(F8_EXISTS)
if(F8_EXISTS)
    message(STATUS "Performing Test `__hip_fp8_e5m2` and `__hip_fp8_e4m3` - Success")
else()
    # Inform but do not fail the build, as these data types are not required for the library to function.
    message(STATUS "The detected ROCm does not support data type `__hip_fp8_e5m2` or `__hip_fp8_e4m3`.")
endif()

# check if asan is enabled
if (NOT DEFINED ADDRESS_SANITIZER AND DEFINED ENV{ADDRESS_SANITIZER})
    set(ADDRESS_SANITIZER $ENV{ADDRESS_SANITIZER})
endif()
if (ADDRESS_SANITIZER OR CMAKE_CXX_FLAGS MATCHES "-fsanitize=address")
    set(ADDRESS_SANITIZER_ENABLED ON)
else()
    set(ADDRESS_SANITIZER_ENABLED OFF)
endif()

include(cmake/Functions/hiptensorSupportedArchitectures.cmake)
include(cmake/Functions/hiptensorEmbedFiles.cmake)
if (ADDRESS_SANITIZER_ENABLED)
    rocm_check_target_ids(DEFAULT_GPU_TARGETS
        TARGETS "gfx90a:xnack+;gfx942:xnack+;gfx950:xnack+")
else()
    hiptensor_get_default_architectures(DEFAULT_ARCHS)
    rocm_check_target_ids(DEFAULT_GPU_TARGETS
        TARGETS ${DEFAULT_ARCHS})
endif()

# Check if offload compression is supported
include(CheckCXXCompilerFlag)
if (BUILD_OFFLOAD_COMPRESS)
    check_cxx_compiler_flag("--offload-compress" CXX_COMPILER_SUPPORTS_OFFLOAD_COMPRESS)
    if (NOT CXX_COMPILER_SUPPORTS_OFFLOAD_COMPRESS)
        message(WARNING "BUILD_OFFLOAD_COMPRESS=ON but flag not supported by compiler. Ignoring option.")
        set(CMAKE_NO_BUILTIN_CHRPATH ON)
    else()
        set(CMAKE_NO_BUILTIN_CHRPATH OFF)
    endif()
endif()

# Variable GPU_TARGET must be a cached variable and must be specified before calling find_package(hip)
# This is because hip-config.cmake sets --offload-arch via GPU_TARGET cached variable __after__ setting
# default cached variable GPU_TARGET to "gfx900;gfx906;gfx908", where not all archs are compatible with MFMA instructions
#
# By rule, once cached variable is set, it cannot be overridden unless we use the FORCE option
if(GPU_TARGETS)
    set(GPU_TARGETS "${GPU_TARGETS}" CACHE STRING "List of specific machine types for library to target")
elseif(AMDGPU_TARGETS)
    set(GPU_TARGETS "${AMDGPU_TARGETS}" CACHE STRING "List of specific machine types for library to target")
    message(DEPRECATION "AMDGPU_TARGETS use is deprecated. Use GPU_TARGETS.")
elseif(DEFINED GPU_TARGETS OR DEFINED AMDGPU_TARGETS)
    message(FATAL_ERROR
    "GPU_TARGETS resolved to an empty list. hipTensor requires at least one "
    "supported GPU target; set -DGPU_TARGETS=<target gfx> (e.g. -DGPU_TARGETS=gfx942).")
else()
    set(GPU_TARGETS "${DEFAULT_GPU_TARGETS}" CACHE STRING "List of specific machine types for library to target")
endif()
message(STATUS "GPU_TARGETS=${GPU_TARGETS}")

if(HIPTENSOR_DEFAULT_STRIDES_COL_MAJOR)
    add_compile_definitions(HIPTENSOR_DEFAULT_STRIDES_COL_MAJOR=1)
else()
    add_compile_definitions(HIPTENSOR_DEFAULT_STRIDES_COL_MAJOR=0)
endif()
message(STATUS "HIPTENSOR_DEFAULT_STRIDES_COL_MAJOR=${HIPTENSOR_DEFAULT_STRIDES_COL_MAJOR}")

if(HIPTENSOR_INLINE_UNARY_OPS)
  add_compile_definitions(HIPTENSOR_INLINE_UNARY_OPS=1)
else()
  add_compile_definitions(HIPTENSOR_INLINE_UNARY_OPS=0)
endif()
message(STATUS "HIPTENSOR_INLINE_UNARY_OPS=${HIPTENSOR_INLINE_UNARY_OPS}")
message(STATUS "HIPTENSOR_ENABLE_KE_BACKEND=${HIPTENSOR_ENABLE_KE_BACKEND}")
message(STATUS "HIPTENSOR_ENABLE_ROCKE_BACKEND=${HIPTENSOR_ENABLE_ROCKE_BACKEND}")
if(HIPTENSOR_ENABLE_ROCKE_BACKEND)
    # The rocKE source tree whose C++ engine builds the kernel packs (and the JIT).
    set(HIPTENSOR_ROCKE_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../dnn-providers/hip-kernel-provider/rocke"
        CACHE PATH "rocKE source tree the rocKE kernel packs are built from")
    set(HIPTENSOR_ROCKE_PACK_DIR "" CACHE PATH
        "Directory of prebuilt rocKE packs (<target>/rocke.htpk); when set, no pack is built")
    set(HIPTENSOR_ROCKE_PACK_TARGETS "" CACHE STRING
        "GPU targets to build rocKE packs for (default: the targets of GPU_TARGETS rocKE supports)")
    set(HIPTENSOR_ROCKE_PACK_JOBS "" CACHE STRING "Parallel compile jobs of the rocKE pack build")
    set(HIPTENSOR_ROCKE_SELECT_MODEL_DIR "${CMAKE_CURRENT_SOURCE_DIR}/library/src/backends/rocke/select"
        CACHE PATH "Kernel selection models written into the rocKE packs (<target>/<cell>.model)")
    include(cmake/Functions/hiptensorRockePack.cmake)
    message(STATUS "HIPTENSOR_ROCKE_SOURCE_DIR=${HIPTENSOR_ROCKE_SOURCE_DIR}")
    message(STATUS "HIPTENSOR_ENABLE_ROCKE_JIT=${HIPTENSOR_ENABLE_ROCKE_JIT}")
endif()

# Setup HIP
find_package(hip REQUIRED)
math(EXPR hip_VERSION_FLAT "(${hip_VERSION_MAJOR} * 1000 + ${hip_VERSION_MINOR}) * 100000 + ${hip_VERSION_PATCH}")
message(STATUS "hip_version_flat=${hip_VERSION_FLAT}")

# No assumption that HIP kernels are launched with uniform block size for backward compatibility
# SWDEV-413293 and https://reviews.llvm.org/D155213
if(NOT WIN32 AND ${hip_VERSION_FLAT} GREATER 500723302)
    message(STATUS "Adding the fno-offload-uniform-block compiler flag")
    add_compile_options(-fno-offload-uniform-block)
endif()
# Add optimization flags needed by backend
if(NOT WIN32 AND ${hip_VERSION_FLAT} GREATER 600140090)
    message(STATUS "Adding the enable-post-misched=0 compiler flag")
    add_compile_options("SHELL: -mllvm -enable-post-misched=0")
endif()

if(HIPTENSOR_CODE_COVERAGE)
    set(HIPTENSOR_ENABLE_COVERAGE ON)
endif()

if(HIPTENSOR_ENABLE_COVERAGE)
    # Device code is instrumented too: with host-only instrumentation, the profile runtime of
    # every instrumented test executable aborts at exit looking for device profile data.
    add_compile_options(-fprofile-instr-generate -fcoverage-mapping)
    add_compile_definitions(HIPTENSOR_ENABLE_COVERAGE=1)
    add_link_options(-fprofile-instr-generate)
endif()

# disable warning about 'amdgpu-waves-per-eu'
add_compile_options(-Wno-pass-failed)

# hipTensor instantiates the CK templates itself and links no CK instance library, so it only
# needs the CK headers. Prefer the header-only `headers` component: CK configured with
# CK_HEADERS_ONLY ships no instance library at all. Fall back to the include directories of an
# instance library for CK packages that predate the component. Older CK package configs error out
# on an unknown component even with QUIET, so locate the package first and only request `headers`
# when its targets file exists.
find_package(composable_kernel 1.0.0 REQUIRED)
if(EXISTS "${composable_kernel_DIR}/composable_kernelheadersTargets.cmake")
    find_package(composable_kernel 1.0.0 REQUIRED COMPONENTS headers)
    set(HIPTENSOR_CK_INCLUDE_TARGET composable_kernel::headers)
else()
    find_package(composable_kernel 1.0.0 REQUIRED COMPONENTS device_other_operations)
    set(HIPTENSOR_CK_INCLUDE_TARGET composable_kernel::device_other_operations)
endif()
message(STATUS "Using Composable Kernel headers from ${HIPTENSOR_CK_INCLUDE_TARGET}")
rocm_package_add_dependencies("composable_kernel >= 1.0.0" COMPONENT tests)

# Configure library build
add_subdirectory(library/src)

# Configure testing setup
if(HIPTENSOR_BUILD_TESTS OR HIPTENSOR_BUILD_SAMPLES)
    enable_testing()
    rocm_package_setup_component(clients)
endif()

# Configure tests build
if(HIPTENSOR_BUILD_TESTS)
    rocm_package_setup_client_component(tests)

    # amd-smi samples the GPU clocks during the test clients' timing loops (HIPTENSOR_BENCH_FREQ).
    # It is optional: without it the clock columns are not reported. The tests package depends on
    # it when the tests link it. The dependency is added here because rocm_create_package only
    # sees the dependencies added in this scope.
    if(NOT WIN32)
        find_package(amd_smi CONFIG QUIET)
    endif()
    if(amd_smi_FOUND)
        rocm_package_add_dependencies(COMPONENT tests DEPENDS "amd-smi-lib")
    else()
        message(STATUS "amd_smi not found: the hipTensor test clients will not report GPU clocks")
    endif()

    add_subdirectory(test)
endif()

# Configure clients build
if(HIPTENSOR_BUILD_SAMPLES)
    rocm_package_setup_client_component(samples)
    add_subdirectory(samples)
endif()

# Versioning via rocm-cmake
set (VERSION_STRING "2.7.0")
rocm_setup_version(VERSION ${VERSION_STRING})

# Configure a header file to pass the CMake version settings to the source
configure_file("${CMAKE_CURRENT_SOURCE_DIR}/library/include/hiptensor/internal/hiptensor-version.h.in"
               "${CMAKE_CURRENT_SOURCE_DIR}/library/include/hiptensor/internal/hiptensor-version.h")

# Configure Windows version resource file so hiptensor.dll exposes file metadata
# (File description, version, product name, copyright) in Explorer properties.
if(WIN32)
    # Git is optional: a source tarball build (or a machine without Git) must not
    # fail here. Fall back to "unknown" for the commit id.
    set(hiptensor_VERSION_COMMIT_ID "unknown")

    find_package(Git QUIET)
    if(Git_FOUND)
        execute_process(
            COMMAND "${GIT_EXECUTABLE}" log -1 --format=%H .
            WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}"
            OUTPUT_VARIABLE _hiptensor_commit_id
            OUTPUT_STRIP_TRAILING_WHITESPACE
            RESULT_VARIABLE _hiptensor_git_result
            ERROR_QUIET
        )
        if(_hiptensor_git_result EQUAL 0 AND _hiptensor_commit_id)
            set(hiptensor_VERSION_COMMIT_ID "${_hiptensor_commit_id}")
        endif()
    endif()

    string(TIMESTAMP HIPTENSOR_COPYRIGHT_YEAR "%Y")
    configure_file("${CMAKE_CURRENT_SOURCE_DIR}/library/src/version.rc.in"
                   "${PROJECT_BINARY_DIR}/version.rc" @ONLY)
endif()

# Define package dependencies for export
set(PACKAGE_DEPENDS
    PACKAGE hip
)

set(PACKAGE_STATIC_DEPENDS
    PACKAGE Threads
)

# Export targets using ROCm automation
rocm_export_targets(
    TARGETS hiptensor
    DEPENDS
        ${PACKAGE_DEPENDS}
    STATIC_DEPENDS
        ${PACKAGE_STATIC_DEPENDS}
)

set(CPACK_RESOURCE_FILE_LICENSE "${CMAKE_CURRENT_SOURCE_DIR}/LICENSE")

rocm_create_package(
    NAME hiptensor
    DESCRIPTION "AMD high-performance HIP library for tensor primitives"
    MAINTAINER "hiptensor Maintainer <hiptensor-maintainer@amd.com>"
    LDCONFIG
)
