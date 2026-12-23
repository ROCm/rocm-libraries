# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

# Checks that the Tensile library directory LIBRARY_DIR holds the weights
# directory WEIGHTS_DIR as tilewright_install_models.cmake installs it: the
# tilewright_index and every model, blocklist, guards, first-pass prior and
# cell veto file, each equal to its shipped copy, and no blocklist, guards,
# prior or veto file the directory does not ship.
#
# Invoked as cmake -DWEIGHTS_DIR=<dir> -DLIBRARY_DIR=<dir> -P <this file>.

cmake_minimum_required(VERSION 3.25.2)

if(NOT IS_DIRECTORY "${WEIGHTS_DIR}" OR NOT IS_DIRECTORY "${LIBRARY_DIR}")
    message(FATAL_ERROR "WEIGHTS_DIR must name a weights directory and LIBRARY_DIR a directory")
endif()

if(NOT EXISTS "${WEIGHTS_DIR}/tilewright_index")
    message(FATAL_ERROR "${WEIGHTS_DIR} holds no tilewright_index")
endif()

file(GLOB _shipped LIST_DIRECTORIES false "${WEIGHTS_DIR}/tilewright_index" "${WEIGHTS_DIR}/*.tilewright.bin"
     "${WEIGHTS_DIR}/*.tilewright.blocklist" "${WEIGHTS_DIR}/*.tilewright.guards"
     "${WEIGHTS_DIR}/*.tilewright.prior" "${WEIGHTS_DIR}/*.tilewright.veto")
set(_names)
set(_wrong)
foreach(_file IN LISTS _shipped)
    cmake_path(GET _file FILENAME _name)
    list(APPEND _names "${_name}")
    if(NOT EXISTS "${LIBRARY_DIR}/${_name}")
        list(APPEND _wrong "${_name} (missing)")
        continue()
    endif()
    file(SHA256 "${_file}" _shipped_hash)
    file(SHA256 "${LIBRARY_DIR}/${_name}" _installed_hash)
    if(NOT _installed_hash STREQUAL _shipped_hash)
        list(APPEND _wrong "${_name} (differs)")
    endif()
endforeach()

file(GLOB _sidecars LIST_DIRECTORIES false "${LIBRARY_DIR}/*.tilewright.blocklist"
     "${LIBRARY_DIR}/*.tilewright.guards" "${LIBRARY_DIR}/*.tilewright.prior"
     "${LIBRARY_DIR}/*.tilewright.veto")
foreach(_sidecar IN LISTS _sidecars)
    cmake_path(GET _sidecar FILENAME _name)
    if(NOT _name IN_LIST _names)
        list(APPEND _wrong "${_name} (not shipped)")
    endif()
endforeach()

if(_wrong)
    list(JOIN _wrong "; " _wrong)
    message(FATAL_ERROR "${LIBRARY_DIR} does not hold the tilewright models of ${WEIGHTS_DIR}: ${_wrong}")
endif()
list(LENGTH _shipped _count)
message(STATUS "${LIBRARY_DIR} holds the ${_count} tilewright files of ${WEIGHTS_DIR}")
