# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

# The jitkc convolution engines (HIPKERNELPROVIDER_ENABLE_JITKC_CONV). Each family directory holds its design doc,
# its host code and, under kernels/, its jitkc descriptors and kernel files; the engine registrations
# (hkp_engine.cmake, read by cmake/HkpJitkcAot.cmake) are under
# src/engines/kernel_ingestor_engine/descriptors/jitkc/conv/.
#
# The host code builds into the kernel ingestor's object library: the shared plumbing in common/, then one file per
# engine (or engine family), <family>/JitkcConv<Stem>.cpp, each defining enginesOf<Stem>(). The registry
# (common/JitkcConvRegistry.cpp, common/JitkcConvEngineFiles.hpp) includes the generated JitkcConvEngines.inc, one
# line per file; nothing is checked in.
target_sources(hip_kernel_provider_impl PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/common/JitkcConvEpilogue.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/common/JitkcConvPlan.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/common/JitkcConvProblem.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/common/JitkcConvRegistry.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/common/JitkcConvSplitReduce.cpp)
file(GLOB _jitkc_conv_engine_sources CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/*/JitkcConv*.cpp")
list(FILTER _jitkc_conv_engine_sources EXCLUDE REGEX "/common/[^/]*$")
set(_jitkc_conv_engines_inc "")
foreach(_source IN LISTS _jitkc_conv_engine_sources)
    get_filename_component(_stem "${_source}" NAME_WE)
    string(REGEX REPLACE "^JitkcConv" "" _stem "${_stem}")
    if(NOT _stem MATCHES "^[A-Za-z0-9_]+$")
        message(FATAL_ERROR "${_source}: an engine file is named JitkcConv<Stem>.cpp")
    endif()
    file(STRINGS "${_source}" _defines
        REGEX "^std::vector<EngineEntry> enginesOf${_stem}\\(\\)$")
    if(NOT _defines)
        message(FATAL_ERROR
            "${_source}: an engine file defines `std::vector<EngineEntry> "
            "enginesOf${_stem}()` (inside namespace jitkc_conv, on a line of its own)")
    endif()
    string(APPEND _jitkc_conv_engines_inc "HKP_JITKC_CONV_ENGINE_FILE(${_stem})\n")
endforeach()
set(_jitkc_conv_generated "${CMAKE_CURRENT_BINARY_DIR}/jitkc_conv_generated")
# Written through a copy so an unchanged list leaves the file (and its users) untouched.
file(WRITE "${_jitkc_conv_generated}/JitkcConvEngines.inc.in" "${_jitkc_conv_engines_inc}")
configure_file("${_jitkc_conv_generated}/JitkcConvEngines.inc.in"
    "${_jitkc_conv_generated}/JitkcConvEngines.inc" COPYONLY)
target_sources(hip_kernel_provider_impl PRIVATE ${_jitkc_conv_engine_sources})
target_include_directories(hip_kernel_provider_impl PRIVATE "${_jitkc_conv_generated}")
target_compile_definitions(hip_kernel_provider_impl PUBLIC HIPDNN_ENGINE_JITKC_CONV=1)
