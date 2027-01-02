# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

# Builds origami-score and its native module in the build tree. Included by the Origami
# CMakeLists.txt when ORIGAMI_BUILD_EDIT_DELTA_CLI is ON.
find_package(Python 3.9 REQUIRED COMPONENTS Interpreter Development.Module)
execute_process(COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
                OUTPUT_VARIABLE _nanobind_dir OUTPUT_STRIP_TRAILING_WHITESPACE
                COMMAND_ERROR_IS_FATAL ANY)
find_package(nanobind CONFIG REQUIRED PATHS "${_nanobind_dir}")
nanobind_add_module(_origami_edit_delta edit_delta/bindings.cpp)
target_link_libraries(_origami_edit_delta PRIVATE roc::origami)
# origami-score imports the module from its own directory. The generator expression keeps a
# multi-config generator from adding a directory per configuration.
set_target_properties(_origami_edit_delta PROPERTIES
                      LIBRARY_OUTPUT_DIRECTORY "$<1:${CMAKE_CURRENT_BINARY_DIR}>")
# The scorer reads TensileLite logic, so it takes type ids from TensileLite's type table.
set(ORIGAMI_TENSILELITE_ROCISA_DIR
    "${CMAKE_CURRENT_LIST_DIR}/../../../projects/hipblaslt/tensilelite/rocisa"
    CACHE PATH "Directory holding rocisa/include/enum.hpp (TensileLite's type table)")
if(NOT EXISTS "${ORIGAMI_TENSILELITE_ROCISA_DIR}/rocisa/include/enum.hpp")
    message(FATAL_ERROR "origami-score needs TensileLite's type table. Set "
                        "ORIGAMI_TENSILELITE_ROCISA_DIR to the directory that holds "
                        "rocisa/include/enum.hpp.")
endif()
target_include_directories(_origami_edit_delta PRIVATE "${ORIGAMI_TENSILELITE_ROCISA_DIR}")
# The reference device records are embedded, so the module needs no data file beside it.
file(READ "${CMAKE_CURRENT_LIST_DIR}/devices.json" ORIGAMI_REFERENCE_DEVICES)
configure_file(edit_delta/reference_devices.hpp.in
               "${CMAKE_CURRENT_BINARY_DIR}/edit_delta/reference_devices.hpp" @ONLY)
target_include_directories(_origami_edit_delta PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/edit_delta")
origami_add_version_resource(_origami_edit_delta "AMD Origami edit score adapter")
# Digest of the scorer's own sources. origami-score reports it as scorer_source_hash.
set(_edit_delta_hashes "")
foreach(_file IN ITEMS bindings.cpp cli.cmake devices.json edit_delta.cpp include/origami/edit_delta.hpp
                       reference_devices.hpp.in score.py.in)
    set(_source "${CMAKE_CURRENT_LIST_DIR}/${_file}")
    file(SHA256 "${_source}" _digest)
    string(APPEND _edit_delta_hashes "${_file}\t${_digest}\n")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_source}")
endforeach()
file(SHA256 "${ORIGAMI_TENSILELITE_ROCISA_DIR}/rocisa/include/enum.hpp" _digest)
string(APPEND _edit_delta_hashes "rocisa/include/enum.hpp\t${_digest}\n")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
             "${ORIGAMI_TENSILELITE_ROCISA_DIR}/rocisa/include/enum.hpp")
string(SHA256 _edit_delta_hash "${_edit_delta_hashes}")
configure_file(edit_delta/score.py.in origami-score @ONLY
               FILE_PERMISSIONS OWNER_READ OWNER_WRITE OWNER_EXECUTE GROUP_READ GROUP_EXECUTE
                                WORLD_READ WORLD_EXECUTE)
