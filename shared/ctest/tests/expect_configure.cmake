# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

# Configures a fixture project and fails unless the configure ends as expected.
#
# A CTest test that sets PASS_REGULAR_EXPRESSION ignores the exit status of its command,
# so it would stay green if the configure ended the wrong way but printed the expected
# text. This script checks both the exit status and the message on stderr.
#
# Usage:
#   cmake -DFIXTURE_SOURCE_DIR=<dir> -DFIXTURE_BINARY_DIR=<dir> -DROCM_LIBRARIES_ROOT=<dir>
#         -DCATEGORY_API=<name> -DEXPECTED_RESULT=<failure|success> -DEXPECTED_MESSAGE=<regex>
#         -P expect_configure.cmake

foreach(
    _required
    FIXTURE_SOURCE_DIR
    FIXTURE_BINARY_DIR
    ROCM_LIBRARIES_ROOT
    CATEGORY_API
    EXPECTED_RESULT
    EXPECTED_MESSAGE
)
    if(NOT DEFINED ${_required})
        message(FATAL_ERROR "${_required} is required")
    endif()
endforeach()

if(NOT EXPECTED_RESULT STREQUAL "failure" AND NOT EXPECTED_RESULT STREQUAL "success")
    message(FATAL_ERROR "EXPECTED_RESULT has to be failure or success, got '${EXPECTED_RESULT}'")
endif()

# A stale cache or staging directory from an earlier run must not influence this one.
file(REMOVE_RECURSE "${FIXTURE_BINARY_DIR}")

execute_process(
    COMMAND
        "${CMAKE_COMMAND}" -S "${FIXTURE_SOURCE_DIR}" -B "${FIXTURE_BINARY_DIR}"
        -DROCM_LIBRARIES_ROOT=${ROCM_LIBRARIES_ROOT} -DCATEGORY_API=${CATEGORY_API}
    RESULT_VARIABLE _result
    OUTPUT_VARIABLE _output
    ERROR_VARIABLE _error
)

if(EXPECTED_RESULT STREQUAL "failure" AND _result EQUAL 0)
    message(FATAL_ERROR "The configure succeeded, it has to fail for ${CATEGORY_API}:\n${_output}${_error}")
endif()

if(EXPECTED_RESULT STREQUAL "success" AND NOT _result EQUAL 0)
    message(FATAL_ERROR "The configure failed (${_result}), it has to succeed for ${CATEGORY_API}:\n${_output}${_error}")
endif()

if(NOT "${_output}${_error}" MATCHES "${EXPECTED_MESSAGE}")
    message(
        FATAL_ERROR
        "The configure ended (${_result}) without \"${EXPECTED_MESSAGE}\" for ${CATEGORY_API}:\n${_output}${_error}"
    )
endif()

message(STATUS "The configure ended with ${EXPECTED_RESULT} as expected for ${CATEGORY_API}")
