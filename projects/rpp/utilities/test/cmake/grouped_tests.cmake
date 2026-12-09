#[[
MIT License

Copyright (c) 2026 Advanced Micro Devices, Inc.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
]]

# Registers one CTest test per GTest suite (i.e. per RPP operator) instead of one per case, since
# per-case registration spends most of its time on process start and RPP/HIP handle setup.
#
# Like gtest_discover_tests' PRE_TEST mode, the built binary is asked for its suite list when CTest
# runs, and a CTest include file is generated from it.

set(RPP_GROUPED_TESTS_IMPL "${CMAKE_CURRENT_LIST_DIR}/grouped_tests_impl.cmake"
    CACHE INTERNAL "Script that turns --gtest_list_tests output into add_test() calls")

# rpp_discover_grouped_tests(<target> [TIMEOUT <seconds>] [WORKING_DIRECTORY <dir>])
function(rpp_discover_grouped_tests TARGET)
    cmake_parse_arguments(_arg "" "TIMEOUT;WORKING_DIRECTORY" "" ${ARGN})

    if(NOT _arg_TIMEOUT)
        # Suites run 0.5-3s each here; the margin is for slow or contended machines.
        set(_arg_TIMEOUT 900)
    endif()
    if(NOT _arg_WORKING_DIRECTORY)
        set(_arg_WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")
    endif()

    set(_testsFile "${CMAKE_CURRENT_BINARY_DIR}/${TARGET}_grouped_tests.cmake")
    set(_includeFile "${CMAKE_CURRENT_BINARY_DIR}/${TARGET}_grouped_include.cmake")

    # Listing runs when CTest loads the include file, not at build time. The placeholder test fails
    # loudly rather than reporting an empty, all-green run.
    set(_exe "$<TARGET_FILE:${TARGET}>")
    string(CONCAT _content
        "if(NOT EXISTS \"${_exe}\")\n"
        "  add_test(${TARGET}_NOT_BUILT ${TARGET}_NOT_BUILT)\n"
        "  return()\n"
        "endif()\n"
        "if(NOT EXISTS \"${_testsFile}\" OR \"${_exe}\" IS_NEWER_THAN \"${_testsFile}\")\n"
        "  set(TEST_EXECUTABLE \"${_exe}\")\n"
        "  set(TEST_OUTPUT_FILE \"${_testsFile}\")\n"
        "  set(TEST_WORKING_DIRECTORY \"${_arg_WORKING_DIRECTORY}\")\n"
        "  set(TEST_TIMEOUT \"${_arg_TIMEOUT}\")\n"
        "  include(\"${RPP_GROUPED_TESTS_IMPL}\")\n"
        "endif()\n"
        "include(\"${_testsFile}\")\n")
    file(GENERATE OUTPUT "${_includeFile}" CONTENT "${_content}")

    set_property(DIRECTORY APPEND PROPERTY TEST_INCLUDE_FILES "${_includeFile}")
endfunction()
