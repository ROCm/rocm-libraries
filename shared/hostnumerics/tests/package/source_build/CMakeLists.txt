# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

cmake_minimum_required(VERSION 3.25.2)
project(HostNumericsSourceBuild LANGUAGES CXX)

if(NOT DEFINED HostNumerics_SOURCE_DIR)
    message(FATAL_ERROR "HostNumerics_SOURCE_DIR is required.")
endif()

set(HOSTNUMERICS_BUILD_TESTING OFF CACHE BOOL "" FORCE)
set(HOSTNUMERICS_BUILD_PYTHON OFF CACHE BOOL "" FORCE)
if(HOSTNUMERICS_BUILD_BLAS_BACKEND)
    list(PREPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/../aliased-blas")
else()
    list(PREPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/../dependency-search-traps")
endif()
add_subdirectory("${HostNumerics_SOURCE_DIR}" hostnumerics)

foreach(required_target
        roc::hostnumerics-core
        roc::hostnumerics
        roc::hostnumerics-amd-gpu-layout)
    if(NOT TARGET "${required_target}")
        message(FATAL_ERROR
            "Source build did not define required target ${required_target}."
        )
    endif()
endforeach()

if(HOSTNUMERICS_BUILD_BLAS_BACKEND)
    if(NOT TARGET roc::hostnumerics-blas OR NOT ALIASED_BLAS_LIBRARY)
        message(FATAL_ERROR "The source build did not use the aliased BLAS provider.")
    endif()
elseif(TARGET roc::hostnumerics-blas)
    message(FATAL_ERROR "The minimal source build enabled BLAS.")
endif()
