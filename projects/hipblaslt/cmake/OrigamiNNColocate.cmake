# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
#
# Build-time copy of the origami::nn model files of each backend (TileWright manifests, OLC
# models). Globbing happens here, not at configure time, so models fetched after configure are
# still copied. The library directory gets one origami_nn_index: the indexes of the backends
# present, concatenated.
# cmake -DSRC=<backend arch dir>[|<backend arch dir>...] -DDST=<Tensile library arch dir>
#       -P OrigamiNNColocate.cmake

if(NOT DEFINED SRC OR NOT DEFINED DST)
    message(FATAL_ERROR "OrigamiNNColocate.cmake requires -DSRC and -DDST")
endif()

string(REPLACE "|" ";" _srcs "${SRC}")
set(_index_text "")
set(_models "")
foreach(_src IN LISTS _srcs)
    if(NOT EXISTS "${_src}/origami_nn_index")
        message(STATUS "origami NN models not found (skip): ${_src}")
        continue()
    endif()
    file(READ "${_src}/origami_nn_index" _text)
    if(NOT _text MATCHES "\n$")
        string(APPEND _text "\n")
    endif()
    string(APPEND _index_text "${_text}")
    file(GLOB _files "${_src}/*.tilewright.yaml" "${_src}/*.tilewright.wts.yaml" "${_src}/*.orr")
    list(APPEND _models ${_files})
endforeach()

if(_index_text STREQUAL "")
    return()
endif()

file(MAKE_DIRECTORY "${DST}")
file(WRITE "${DST}/origami_nn_index.new" "${_index_text}")
file(COPY_FILE "${DST}/origami_nn_index.new" "${DST}/origami_nn_index" ONLY_IF_DIFFERENT)
file(REMOVE "${DST}/origami_nn_index.new")

foreach(_file IN LISTS _models)
    cmake_path(GET _file FILENAME _name)
    file(COPY_FILE "${_file}" "${DST}/${_name}" ONLY_IF_DIFFERENT)
endforeach()
