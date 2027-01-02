# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

cmake_minimum_required(VERSION 3.25.2)
project(harness_smoke LANGUAGES CXX)

if(NOT HARNESS_COMMON)
    set(HARNESS_COMMON "${CMAKE_CURRENT_LIST_DIR}/../common")
endif()
include("${HARNESS_COMMON}/HarnessCommon.cmake")

harness_add_test(smoke_conv SmokeConvTest.cpp)
