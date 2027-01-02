# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

# Finds an installed ONNX Runtime for the UHD `onnx` adapter (HIPDNN_ENABLE_UHD_ONNX) and
# provides the imported target onnxruntime::onnxruntime.
#
# An install that ships a CMake package (the release tarballs, a source build) is used as is.
# Otherwise the headers and the shared library are searched for under CMAKE_PREFIX_PATH,
# which covers the NuGet package and distribution layouts that ship no CMake files.
#
# Result variables: onnxruntime_FOUND, onnxruntime_INCLUDE_DIR, onnxruntime_LIBRARY. With a
# CMake package the last two are read back from the imported target and may be empty if the
# package does not set the matching target properties.
#
# No minimum version is checked here. The headers decide the API version the adapter is built
# against. A runtime of a different release than the one linked may be refused by the dynamic
# loader (an older one was seen refused, for a missing version node).

find_package(onnxruntime CONFIG QUIET)
if(TARGET onnxruntime::onnxruntime)
    set(onnxruntime_FOUND TRUE)
    get_target_property(_onnxruntime_type onnxruntime::onnxruntime TYPE)
    if(NOT _onnxruntime_type STREQUAL "INTERFACE_LIBRARY")
        get_target_property(onnxruntime_LIBRARY onnxruntime::onnxruntime LOCATION)
    endif()
    get_target_property(onnxruntime_INCLUDE_DIR onnxruntime::onnxruntime INTERFACE_INCLUDE_DIRECTORIES)
    foreach(_onnxruntime_var onnxruntime_LIBRARY onnxruntime_INCLUDE_DIR)
        if(NOT ${_onnxruntime_var})
            set(${_onnxruntime_var} "")
        endif()
    endforeach()
    unset(_onnxruntime_type)
    unset(_onnxruntime_var)
    return()
endif()

find_path(onnxruntime_INCLUDE_DIR
    NAMES onnxruntime_cxx_api.h
    PATH_SUFFIXES onnxruntime include/onnxruntime
)
find_library(onnxruntime_LIBRARY NAMES onnxruntime)

include(FindPackageHandleStandardArgs)
find_package_handle_standard_args(onnxruntime
    REQUIRED_VARS onnxruntime_LIBRARY onnxruntime_INCLUDE_DIR
)
mark_as_advanced(onnxruntime_INCLUDE_DIR onnxruntime_LIBRARY)

if(onnxruntime_FOUND AND NOT TARGET onnxruntime::onnxruntime)
    # UNKNOWN: find_library returns the shared object here and the import library on Windows,
    # and either is what the linker takes.
    add_library(onnxruntime::onnxruntime UNKNOWN IMPORTED GLOBAL)
    set_target_properties(onnxruntime::onnxruntime PROPERTIES
        IMPORTED_LOCATION "${onnxruntime_LIBRARY}"
        INTERFACE_INCLUDE_DIRECTORIES "${onnxruntime_INCLUDE_DIR}"
    )
endif()
