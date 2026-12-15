# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

# Builds the helper that converts SuiteSparse Matrix Market files to the hipSPARSE .bin format.
# See README in this directory.
cmake_minimum_required(VERSION 3.5)
project(hipsparse_mtx2bin CXX)

add_executable(hipsparse_mtx2bin ../../deps/convert.cpp)

if(WIN32)
  target_compile_definitions(hipsparse_mtx2bin PRIVATE _CRT_SECURE_NO_WARNINGS)
endif()
