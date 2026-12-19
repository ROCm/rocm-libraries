# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

# The jitkc convolution engines' pack, jitkc:conv (docs/jitkc-engines.md, "Shared family code"). Each engine
# family directory holds its design doc, its host code and, under kernels/<kernel>/, its jitkc descriptors,
# kernel files and the hkp_engine.cmake that registers the kernel's engines (hkp_jitkc_engine). This file
# declares the one pack all of them build into: every engine file, <family>/JitkcConv<Stem>.cpp (each
# defining `std::vector<EngineEntry> enginesOf<Stem>()` inside namespace jitkc_conv), the shared plumbing in
# common/, and common/JitkcConvPack.cpp, which folds the files into the pack with jitkcFamilyPack().
# JitkcConvEngines.inc, generated here in the build tree with one HKP_JITKC_CONV_ENGINE_FILE(<Stem>) line
# per engine file in path order, lists them for the registry and the pack; nothing is checked in, so an
# engine file joins by existing.
file(GLOB _jitkc_conv_engine_sources CONFIGURE_DEPENDS "${CMAKE_CURRENT_LIST_DIR}/*/JitkcConv*.cpp")
list(FILTER _jitkc_conv_engine_sources EXCLUDE REGEX "/common/[^/]*$")
list(SORT _jitkc_conv_engine_sources)
set(_jitkc_conv_engines_inc "")
foreach(_source IN LISTS _jitkc_conv_engine_sources)
    get_filename_component(_stem "${_source}" NAME_WE)
    string(REGEX REPLACE "^JitkcConv" "" _stem "${_stem}")
    if(NOT _stem MATCHES "^[A-Za-z0-9_]+$")
        message(FATAL_ERROR "${_source}: an engine file is named JitkcConv<Stem>.cpp")
    endif()
    file(STRINGS "${_source}" _defines REGEX "^std::vector<EngineEntry> enginesOf${_stem}\\(\\)$")
    if(NOT _defines)
        message(FATAL_ERROR
            "${_source}: an engine file defines `std::vector<EngineEntry> "
            "enginesOf${_stem}()` (inside namespace jitkc_conv, on a line of its own)")
    endif()
    string(APPEND _jitkc_conv_engines_inc "HKP_JITKC_CONV_ENGINE_FILE(${_stem})\n")
endforeach()
set(_jitkc_conv_generated "${PROJECT_BINARY_DIR}/jitkc_conv_generated")
# Written through a copy so an unchanged list leaves the file (and its users) untouched.
file(WRITE "${_jitkc_conv_generated}/JitkcConvEngines.inc.in" "${_jitkc_conv_engines_inc}")
configure_file("${_jitkc_conv_generated}/JitkcConvEngines.inc.in"
    "${_jitkc_conv_generated}/JitkcConvEngines.inc" COPYONLY)
file(GLOB _jitkc_conv_common_sources CONFIGURE_DEPENDS "${CMAKE_CURRENT_LIST_DIR}/common/*.cpp")
list(SORT _jitkc_conv_common_sources)

hkp_jitkc_pack(
    PACK Conv
    SOURCES ${_jitkc_conv_common_sources} ${_jitkc_conv_engine_sources}
    INCLUDE_DIRECTORIES "${_jitkc_conv_generated}")
