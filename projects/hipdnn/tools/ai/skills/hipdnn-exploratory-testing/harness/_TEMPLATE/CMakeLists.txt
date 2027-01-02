# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

# Copy this directory to <run-dir>/lanes/<lane>/ and edit.
cmake_minimum_required(VERSION 3.25.2)
project(harness_lane_template LANGUAGES CXX)

if(NOT HARNESS_COMMON)
    set(HARNESS_COMMON "${CMAKE_CURRENT_LIST_DIR}/../common")
endif()
include("${HARNESS_COMMON}/HarnessCommon.cmake")

# One executable per area. run-tests.sh runs every test of every executable as its own process.
#   Probes:  TEST(<Lane>, <Name>)         probes that stop before execution
#            TEST(<Lane>, Device<Name>)   probes that execute on the device
#   Drafts:  drafts/<draft>.cpp, one gtest suite Issue_<lane>_<nn>_<slug> per file; see ../README.md
harness_add_test(lane_probes ProbesTest.cpp)
harness_add_drafts("${CMAKE_CURRENT_LIST_DIR}/drafts")
