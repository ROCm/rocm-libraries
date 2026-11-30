# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

# Finds an installed ONNX Runtime for the UHD `onnx` adapter (HIPDNN_ENABLE_UHD_ONNX) and
# provides the imported target onnxruntime::onnxruntime.
#
# An install that ships a CMake package (the release tarballs, a source build) is used as is.
# Otherwise the headers and the shared library are searched for under CMAKE_PREFIX_PATH,
# which covers the NuGet package and distribution layouts that ship no CMake files.
#
# Result variables: onnxruntime_FOUND, onnxruntime_INCLUDE_DIR, onnxruntime_LIBRARY.

find_package(onnxruntime CONFIG QUIET)
if(TARGET onnxruntime::onnxruntime)
    set(onnxruntime_FOUND TRUE)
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
