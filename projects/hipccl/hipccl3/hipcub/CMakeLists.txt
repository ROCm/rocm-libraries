# MIT License
#
# Copyright (c) 2017-2026 Advanced Micro Devices, Inc. All rights reserved.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

cmake_minimum_required(VERSION 3.19 FATAL_ERROR)
cmake_policy(VERSION 3.19...3.25)

# ROCm libraries root (for shared/ctest and other shared resources).
# Only set the default when not already defined (e.g. by superproject /
# rocm-libraries). The default assumes the standard
# rocm-libraries/projects/hipcub layout.
# NOTE(hipccl3): two extra ".." vs upstream (rocm-libraries/projects/hipcub)
# - this copy lives two directory levels deeper
# (rocm-libraries/projects/hipccl/hipccl3/hipcub). Without this, the
# ${ROCM_LIBRARIES_ROOT}/shared/ctest/TestCategories.cmake existence check in
# test/CMakeLists.txt silently resolves to a nonexistent path and skips the
# shared CTest category labeling with no error.
if(NOT DEFINED ROCM_LIBRARIES_ROOT)
  set(ROCM_LIBRARIES_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../../../")
endif()

# --------------------------------------
# Update these variables at release time
#
# Set the library version
# NOTE(hipccl3): deliberately independent of the root's HIPCCL_VERSION. The
# hipCCL umbrella package and the individual component APIs are versioned
# separately - see ../../README.md. Do not force these to match: hipCUB has
# already shipped at 4.x, so aligning it down to the umbrella version would
# be a backwards version move and would break downstream
# find_package(hipcub 4.x) consumers.
set(VERSION_STRING "5.2.0")
# Set the CCCL-compatible version.
set(HIPCUB_CCCL_VERSION_MAJOR 3)
set(HIPCUB_CCCL_VERSION_MINOR 2)
set(HIPCUB_CCCL_VERSION_PATCH 1)
# Set the minimum required rocPRIM version
set(MIN_ROCPRIM_PACKAGE_VERSION "5.2.0" CACHE STRING "Minimum version of rocPRIM to search for when ROCPRIM_FETCH_METHOD is set to PACKAGE.")
# Set the minimum required libhipcxx version
set(MIN_LIBHIPCXX_PACKAGE_VERSION "3.4.0" CACHE STRING "Minimum version of libhipcxx to search for when LIBHIPCXX_FETCH_METHOD is set to PACKAGE.")
# Set download branch for dependency rocPRIM
set(ROCM_DEP_RELEASE_BRANCH "release/therock-10.0" CACHE STRING "Download branch for ROCm dependencies")
# --------------------------------------

# Install prefix
set(CMAKE_INSTALL_PREFIX "/opt/rocm" CACHE PATH "Install path prefix, prepended onto install directories")

# NOTE(hipccl3): defaults the header install directory to the unified hipccl
# layout even for a fully standalone build of this copy. Set before
# project()/GNUInstallDirs claim the cache variable with the plain "include"
# default, so this wins first - matching the CMAKE_INSTALL_PREFIX pattern
# above. hipccl3's root CMakeLists.txt also forces this same value
# (CACHE ... FORCE) before add_subdirectory(hipcub); through the superbuild,
# that FORCE already claimed it, so this line is a harmless no-op there.
set(CMAKE_INSTALL_INCLUDEDIR "include/hipccl" CACHE PATH "Install path for headers, relative to CMAKE_INSTALL_PREFIX")

# hipCUB project
project(hipcub LANGUAGES CXX)

# Set CXX flags
if (NOT DEFINED CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 17)
endif()
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_CXX_STANDARD EQUAL 17)
  message(FATAL_ERROR "Only C++17 are supported")
endif()

# Set HIP flags
set(CMAKE_HIP_STANDARD 17)
set(CMAKE_HIP_STANDARD_REQUIRED ON)
set(CMAKE_HIP_EXTENSIONS OFF)

include(CheckLanguage)
include(CMakeDependentOption)

# Build options
option(BUILD_TEST "Build tests (requires googletest)" OFF)
option(EXTERNAL_DEPS_FORCE_DOWNLOAD "Download non-ROCm dependencies and do not search for packages" OFF)
option(DOWNLOAD_CUB "Download CUB and thrust. Do not search for CUB package" OFF)
option(BUILD_BENCHMARK "Build benchmarks" OFF)
option(BUILD_EXAMPLE "Build Examples" OFF)
option(BUILD_ADDRESS_SANITIZER "Build with address sanitizer enabled" OFF)
option(BUILD_OFFLOAD_COMPRESS "Build hipCUB with offload compression" ON)
option(BUILD_COMPUTE_SANITIZER "Build tests with cuda's compute sanitizer enabled" OFF)
# No-op when nested under the hipccl3 root, which declares the same option.
option(HIPCCL_USE_LEGACY_API "Enable legacy APIs from before CCCL 3.0 parity, restored for backward compatibility" ON)
cmake_dependent_option(USE_SYSTEM_LIB "Use installed hipCUB when building tests" OFF BUILD_TEST OFF)
option(HIPCUB_ENABLE_COVERAGE "Build hipCUB with code coverage enabled" OFF)
if(DEFINED BUILD_CODE_COVERAGE)
    message(DEPRECATION "BUILD_CODE_COVERAGE is deprecated and will be removed soon; use HIPCUB_ENABLE_COVERAGE instead.")
    set(HIPCUB_ENABLE_COVERAGE ${BUILD_CODE_COVERAGE} CACHE BOOL "" FORCE)
    unset(BUILD_CODE_COVERAGE CACHE)
    unset(BUILD_CODE_COVERAGE)
endif()

if(DEFINED CODE_COVERAGE)
    message(DEPRECATION "CODE_COVERAGE is deprecated and has been removed; use HIPCUB_ENABLE_COVERAGE instead.")
endif()

# Fetch a legacy implementation of hipCUB and use that instead. This option
# should REALLY not be used and must be removed as soon as possible.
option(
  HIPCUB_SWAP_TO_LEGACY_AND_IGNORE_PROJECT_VERSIONING
  "Swap to a legacy implementation of hipCUB. This should only be used as a last-resort. This option will be removed without warning. Using this option changes behavior that is not reflected by the version number."
  OFF
)

# Check and test cuda compiler, defines 'CMAKE_HIP_COMPILER'
check_language(HIP)
cmake_dependent_option(USE_HIPCXX "Use CMake HIP language support" OFF CMAKE_HIP_COMPILER OFF)

# Check and test cuda compiler, defines 'CMAKE_CUDA_COMPILER'
check_language(CUDA)

# Set the ROCM install directory.
if(WIN32)
  set(ROCM_ROOT "$ENV{HIP_PATH}" CACHE PATH "Root directory of the ROCm installation")
else()
  set(ROCM_ROOT "/opt/rocm" CACHE PATH "Root directory of the ROCm installation")
endif()

# Set up options for obtaining dependency rocPRIM.
# PACKAGE: Search for an install package that contains the dependency.
# MONOREPO: Assume this is a monorepo checkout and search for the dependency in the directory at ../../projects/.
# DOWNLOAD: Download the dependency from the monorepo.
set(FETCH_METHOD_OPTIONS "PACKAGE" "MONOREPO" "DOWNLOAD")

set(ROCPRIM_FETCH_METHOD "PACKAGE" CACHE STRING "How to obtain the rocPRIM dependency")

# This function checks to see if the fetch method variable it's passed is defined, and contains a valid value.
# If it does not contain a valid value, it issues a fatal failure with an error message.
function(check_fetch_method method fetch_method_options)
  if (DEFINED ${method} AND NOT ${${method}} IN_LIST ${fetch_method_options})
    message(FATAL_ERROR "Unrecognized ${method}: \"${${method}}\". Valid options are: ${fetch_method_options}.")
  endif()
endfunction()

check_fetch_method(ROCPRIM_FETCH_METHOD FETCH_METHOD_OPTIONS)

# TODO: update code below to use the above fetch options when that is possible
# Set up options for obtaining dependency libhipcxx
# PACKAGE: Search for an install package that contains the dependency.
set(LIBHIPCXX_FETCH_METHOD_OPTIONS "PACKAGE")

set(LIBHIPCXX_FETCH_METHOD "PACKAGE" CACHE STRING "How to obtain the libhipcxx dependency")

check_fetch_method(LIBHIPCXX_FETCH_METHOD LIBHIPCXX_FETCH_METHOD_OPTIONS)

# Add hipCUB's CMake modules
list(APPEND CMAKE_MODULE_PATH 
  ${CMAKE_CURRENT_SOURCE_DIR}/../../shared/cmake
  ${CMAKE_CURRENT_SOURCE_DIR}/cmake
)

# Set a default build type if none was specified
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES AND NOT HIPCUB_ENABLE_COVERAGE)
  message(STATUS "Setting build type to 'Release' as none was specified.")
  set(CMAKE_BUILD_TYPE "Release" CACHE STRING "Choose the type of build." FORCE)
  set_property(CACHE CMAKE_BUILD_TYPE PROPERTY STRINGS "" "Debug" "Release" "MinSizeRel" "RelWithDebInfo")
endif()

set(CMAKE_INSTALL_RPATH_USE_LINK_PATH TRUE CACHE BOOL "Add paths to linker search and installed rpath")

# rocm-cmake has to be included early so that it's available to set GPU_TARGETS
# If hip is included prior to setting that then it defaults to building only for the current architecture
include(ROCmCMakeBuildToolsDependency)

# Detect compiler through use of result from 'check_language(...)'
if(USE_HIPCXX)
  enable_language(HIP)
elseif(NOT (CMAKE_CXX_COMPILER MATCHES ".*nvcc$" OR "${CMAKE_CXX_COMPILER_ID}" STREQUAL "GNU"))
  # Detected HIP through archaic match by checking passed CXX compiler. This can
  # be removed once we bump minimum CMake version to 3.21 or higher.

  # Setup GPU targets for rocm platform
  message(STATUS "CMake could not derive language via 'check_language'. Falling back to legacy compiler checks.")
  if(NOT DEFINED AMDGPU_TARGETS)
    set(GPU_TARGETS "all" CACHE STRING "GPU architectures to compile for")
  else()
    set(GPU_TARGETS "${AMDGPU_TARGETS}" CACHE STRING "GPU architectures to compile for")
  endif()
  set_property(CACHE GPU_TARGETS PROPERTY STRINGS "all")

  if(GPU_TARGETS STREQUAL "all")
    if(BUILD_ADDRESS_SANITIZER)
      # ASAN builds require xnack
      rocm_check_target_ids(DEFAULT_AMDGPU_TARGETS
        TARGETS "gfx908:xnack+;gfx90a:xnack+;gfx942:xnack+;gfx950:xnack+"
      )
    else()
      rocm_check_target_ids(DEFAULT_AMDGPU_TARGETS
        TARGETS "gfx906:xnack-;gfx908:xnack-;gfx90a:xnack-;gfx90a:xnack+;gfx942;gfx950;gfx1030;gfx1100;gfx1101;gfx1102;gfx1150;gfx1151;gfx1152;gfx1153;gfx1170;gfx1171;gfx1200;gfx1201;gfx1250;gfx1251"
      )
    endif()
    set(GPU_TARGETS "${DEFAULT_AMDGPU_TARGETS}" CACHE STRING "GPU architectures to compile for" FORCE)
  endif()
elseif(CMAKE_CUDA_COMPILER)
  # We haven't detected HIP, so surely we must be on a CUDA-compatible compiler.
  # Contrary to HIP, 'enable_language(CUDA)' is supported from CMake 3.8 and higher.
  enable_language(CUDA)

  # Hack: let CMake think that our 'hip' files are actually CUDA files.
  set(CMAKE_CUDA_SOURCE_FILE_EXTENSIONS hip;cu)
endif()

# Setup the library version
rocm_setup_version(VERSION ${VERSION_STRING})
math(EXPR hipcub_VERSION_NUMBER "${hipcub_VERSION_MAJOR} * 100000 + ${hipcub_VERSION_MINOR} * 100 + ${hipcub_VERSION_PATCH}")
math(EXPR HIPCUB_CCCL_VERSION_NUMBER "${HIPCUB_CCCL_VERSION_MAJOR} * 100000 + ${HIPCUB_CCCL_VERSION_MINOR} * 100 + ${HIPCUB_CCCL_VERSION_PATCH}")

# Find and verify HIP.
include(VerifyCompiler)

# Get dependencies (except rocm-cmake, included earlier)
include(Dependencies)

if(BUILD_ADDRESS_SANITIZER)
  add_compile_options(-fsanitize=address -shared-libasan)
  add_link_options(-fuse-ld=lld)
endif()

include(CheckCXXCompilerFlag)

# Function that checks if a HIP compiler function exists.
function(hip_check_compiler_flag _flag _var)
  if(USE_HIPCXX)
    cmake_check_compiler_flag(HIP "${_flag}" ${_var})
  else()
    check_cxx_compiler_flag("-xhip ${_flag}" ${_var})
  endif()
endfunction(hip_check_compiler_flag)

# Enable offload compress.
if(BUILD_OFFLOAD_COMPRESS)
  # Except on SPIR-V!
  if ("amdgcnspirv" IN_LIST HIP_ARCHITECTURES)
    message(FATAL_ERROR "Cannot combine SPIR-V and BUILD_OFFLOAD_COMPRESS")
  endif()

  # Detect capability and add flag.
  hip_check_compiler_flag("--offload-compress" HIP_COMPILER_SUPPORTS_OFFLOAD_COMPRESS)
  if(HIP_COMPILER_SUPPORTS_OFFLOAD_COMPRESS)
    # Device code is compiled as HIP with USE_HIPCXX and as CXX (with -x hip)
    # without it, so pass the flag to the language that compiles device code.
    if(USE_HIPCXX)
      add_compile_options($<$<COMPILE_LANGUAGE:HIP>:--offload-compress>)
    else()
      add_compile_options($<$<COMPILE_LANGUAGE:CXX>:--offload-compress>)
    endif()
  else()
    message(WARNING "BUILD_OFFLOAD_COMPRESS=ON but flag not supported by compiler. Ignoring option.")
  endif()
endif()

# hipCUB library

if(HIPCUB_SWAP_TO_LEGACY_AND_IGNORE_PROJECT_VERSIONING)
  message(WARNING "Do not rely on HIPCUB_SWAP_TO_LEGACY_AND_IGNORE_PROJECT_VERSIONING! It will be removed without warning!")

  # 'GIT_PATH' is set by including 'cmake/Dependencies.cmake'.
  if(NOT DEFINED GIT_PATH)
    message(FATAL_ERROR "Git could not be found on the system!")
  endif()

  set(HIPCUB_LEGACY_REPO_DIR "${CMAKE_CURRENT_BINARY_DIR}/hipcub-legacy-src")
  set(HIPCUB_LEGACY_TAG "therock-7.13")

  find_path(FOUND_HIPCUB_LEGACY NAMES "." PATHS "${HIPCUB_LEGACY_REPO_DIR}" NO_CACHE NO_DEFAULT_PATH)
  if(${FOUND_HIPCUB_LEGACY} STREQUAL "FOUND_HIPCUB_LEGACY-NOTFOUND")
    # If not found, use a sparse checkout to download it.
    # Any failure here is treated as fatal.
    execute_process(COMMAND ${GIT_PATH} clone --branch ${HIPCUB_LEGACY_TAG} --no-checkout --depth=1 --filter=tree:0 https://github.com/ROCm/rocm-libraries.git "${HIPCUB_LEGACY_REPO_DIR}"
                    COMMAND_ERROR_IS_FATAL ANY)
    execute_process(COMMAND ${GIT_PATH} sparse-checkout init --cone
                    WORKING_DIRECTORY "${HIPCUB_LEGACY_REPO_DIR}"
                    COMMAND_ERROR_IS_FATAL ANY)
    execute_process(COMMAND ${GIT_PATH} sparse-checkout set "projects/hipcub"
                    WORKING_DIRECTORY "${HIPCUB_LEGACY_REPO_DIR}"
                    COMMAND_ERROR_IS_FATAL ANY)
  endif()
  # Always ensure we checkout the right tag.
  # This also ensures the repository is valid.
  execute_process(COMMAND ${GIT_PATH} checkout ${HIPCUB_LEGACY_TAG}
                  WORKING_DIRECTORY "${HIPCUB_LEGACY_REPO_DIR}"
                  COMMAND_ERROR_IS_FATAL ANY)
  set(HIPCUB_LEGACY_DIR "${HIPCUB_LEGACY_REPO_DIR}/projects/hipcub")

  set(CMAKE_CURRENT_SOURCE_DIR_OLD ${CMAKE_CURRENT_SOURCE_DIR})
  set(CMAKE_CURRENT_SOURCE_DIR ${HIPCUB_LEGACY_DIR})
  add_subdirectory(${HIPCUB_LEGACY_DIR}/hipcub)
  set(CMAKE_CURRENT_SOURCE_DIR ${CMAKE_CURRENT_SOURCE_DIR_OLD})
else()
  add_subdirectory(hipcub)
endif()

# --- Legacy header symlink (temporary migration aid, standalone builds only) ---
# NOTE(hipccl3): when built through hipccl3's root CMakeLists.txt, that root
# installs this compatibility symlink itself (after all components are added),
# so this block is skipped there - otherwise the same install(CODE ...) rule
# would be declared twice. It exists for the standalone path
# (cd hipccl3/hipcub && cmake .. && make install), which still relocates
# headers to <prefix>/include/hipccl/hipcub via the CMAKE_INSTALL_INCLUDEDIR
# override near the top of this file, and would otherwise leave nothing at the
# old, flat <prefix>/include/hipcub path.
#
# Must come after the add_subdirectory() above: install() rules run in
# declaration order, and the symlink's target has to be installed first.
if(CMAKE_CURRENT_SOURCE_DIR STREQUAL CMAKE_SOURCE_DIR)
  list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/../cmake/modules")
  include(install_legacy_header_symlink)
  option(HIPCCL_INSTALL_LEGACY_HEADER_SYMLINKS
      "Install compatibility symlinks at the old, pre-hipccl flat include paths (temporary migration aid)" ON)
  if(HIPCCL_INSTALL_LEGACY_HEADER_SYMLINKS)
    hipccl_install_legacy_header_symlink(hipcub)
  endif()
endif()

if(HIPCUB_ENABLE_COVERAGE)
  add_compile_options(
    $<$<COMPILE_LANGUAGE:CXX>:-O0>
    "$<$<COMPILE_LANGUAGE:CXX>:SHELL:-Xarch_host -fprofile-instr-generate>"
    "$<$<COMPILE_LANGUAGE:CXX>:SHELL:-Xarch_host -fcoverage-mapping>"
  )
  add_link_options(
    "$<$<LINK_LANGUAGE:CXX>:SHELL:-Xarch_host -fprofile-instr-generate>"
  )
endif()

if(BUILD_TEST OR (BUILD_BENCHMARK AND NOT ONLY_INSTALL))
  rocm_package_setup_component(clients)
endif()

# Tests
if(BUILD_TEST)
  if(USE_SYSTEM_LIB)
    # On ROCm hipCUB requires rocPRIM
    if(HIP_COMPILER STREQUAL "clang")
      find_package(rocprim REQUIRED CONFIG PATHS "/opt/rocm/lib/cmake/rocprim")
      if (${rocprim_VERSION} VERSION_LESS ${MIN_ROCPRIM_PACKAGE_VERSION})
        message(WARNING "The installed rocprim version, ${rocprim_VERSION}, is less than the minimum required version ${MIN_ROCPRIM_PACKAGE_VERSION}. Building tests with USE_SYSTEM_LIB=ON may not work properly.")
      endif()
    endif()
    find_package(hipcub REQUIRED CONFIG PATHS "/opt/rocm/lib/cmake/hipcub")
    if (NOT ${hipcub_VERSION} VERSION_EQUAL ${VERSION_STRING})
      message(WARNING "The installed hipcub version, ${hipcub_VERSION}, does not match project version ${VERSION_STRING}. Building tests with USE_SYSTEM_LIB=ON may not work properly.")
    endif()
  endif()

  # Used by tests to define their RESOURCE_GROUPS
  set(DEFAULT_GPU_RESOURCE "gpus")

  enable_testing()
  rocm_package_setup_client_component(tests)
  if(HIPCUB_SWAP_TO_LEGACY_AND_IGNORE_PROJECT_VERSIONING)
    add_subdirectory(${HIPCUB_LEGACY_DIR}/test)
  else()
    add_subdirectory(test)
  endif()
endif()

# Examples
if(BUILD_EXAMPLE AND NOT HIPCUB_SWAP_TO_LEGACY_AND_IGNORE_PROJECT_VERSIONING)
  add_subdirectory(examples)
endif()

# Benchmarks
if(BUILD_BENCHMARK AND NOT ONLY_INSTALL AND NOT HIPCUB_SWAP_TO_LEGACY_AND_IGNORE_PROJECT_VERSIONING)
  rocm_package_setup_client_component(benchmarks)
  add_subdirectory(benchmark)
endif()

# Package
# NOTE(hipccl3): standalone packaging (rocm_create_package(), which triggers
# include(CPack), and the rocprim-dev/rocprim-devel cross-dependency that
# only makes sense alongside it) is intentionally disabled for this hipccl3
# copy of hipcub, unconditionally - not just when nested under the hipccl3
# superbuild. A standalone "hipcub" package built from inside hipccl3/hipcub
# would be a different, differently-named artifact than the unified "hipccl"
# package hipccl3's root CMakeLists.txt produces, installable side-by-side by
# a package manager that has no idea they overlap - risking duplicate/
# conflicting installs of the same headers. Build through hipccl3's root
# CMakeLists.txt (which calls rocm_create_package() once, unconditionally) to
# get a real distributable package; this copy only supports configure/build/
# `cmake --install`, matching how upstream NVIDIA CCCL's cub/thrust support
# standalone builds for dev/test purposes only, with no standalone packaging
# story at all. The original (pre-guard) logic is preserved in git history if
# ever needed. rocm-libraries' own projects/hipcub and hipccl2's copy are
# untouched and still package standalone exactly as before.

# Print configuration summary
include(cmake/Summary.cmake)
print_configuration_summary()
