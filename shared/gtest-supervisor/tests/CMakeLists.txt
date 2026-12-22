# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

cmake_minimum_required(VERSION 3.18)
project(GTestSupervisorTests LANGUAGES CXX)

if(DEFINED GOOGLETEST_SOURCE_DIR)
    set(INSTALL_GTEST OFF)
    add_subdirectory("${GOOGLETEST_SOURCE_DIR}" googletest)
else()
    find_package(GTest CONFIG REQUIRED)
endif()
find_package(Python3 REQUIRED COMPONENTS Interpreter)

add_executable(supervisor-fixture supervisor_fixture.cpp)
include("../gtest_supervisor.cmake")
rocm_gtest_supervisor_enable(supervisor-fixture)
target_compile_features(supervisor-fixture PRIVATE cxx_std_17)
target_link_libraries(supervisor-fixture PRIVATE GTest::gtest)
target_link_options(supervisor-fixture PRIVATE "LINKER:--wrap=kill")

enable_testing()
add_test(NAME gtest-supervisor
         COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/test_supervisor.py"
                 "$<TARGET_FILE:supervisor-fixture>")
set_tests_properties(gtest-supervisor PROPERTIES TIMEOUT 90)
