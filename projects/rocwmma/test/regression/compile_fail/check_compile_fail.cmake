###############################################################################
 #
 # MIT License
 #
 # Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 #
 # Permission is hereby granted, free of charge, to any person obtaining a copy
 # of this software and associated documentation files (the "Software"), to deal
 # in the Software without restriction, including without limitation the rights
 # to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 # copies of the Software, and to permit persons to whom the Software is
 # furnished to do so, subject to the following conditions:
 #
 # The above copyright notice and this permission notice shall be included in
 # all copies or substantial portions of the Software.
 #
 # THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 # IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 # FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 # AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 # LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 # OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 # SOFTWARE.
 #
 ###############################################################################

# Builds TARGET in BUILD_DIR and passes only if the build fails and its output matches
# EXPECTED_REGEX. Checking the result as well as the output stops a successful build
# from passing because a warning happens to contain the expected text.
#
# Usage: cmake -DBUILD_DIR=<dir> -DTARGET=<target> -DCONFIG=<config>
#              -DEXPECTED_REGEX=<regex> -P check_compile_fail.cmake

execute_process(COMMAND ${CMAKE_COMMAND} --build ${BUILD_DIR} --target ${TARGET} --config ${CONFIG}
                RESULT_VARIABLE BUILD_RESULT
                OUTPUT_VARIABLE BUILD_OUTPUT
                ERROR_VARIABLE BUILD_OUTPUT)
message("${BUILD_OUTPUT}")

if(BUILD_RESULT EQUAL 0)
    message(FATAL_ERROR "${TARGET} compiled, but it must fail to compile.")
endif()
if(NOT BUILD_OUTPUT MATCHES "${EXPECTED_REGEX}")
    message(FATAL_ERROR "${TARGET} failed to compile without the expected diagnostic: ${EXPECTED_REGEX}")
endif()
