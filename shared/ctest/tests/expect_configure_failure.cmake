# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

# Configures a fixture project that has to fail, and fails unless it does.
#
# A CTest test that sets PASS_REGULAR_EXPRESSION ignores the exit status of its command,
# so it would stay green if the configure succeeded but printed the expected text. This
# script checks both: a non-zero exit status and the expected message on stderr.
#
# Usage:
#   cmake -DFIXTURE_SOURCE_DIR=<dir> -DFIXTURE_BINARY_DIR=<dir> -DROCM_LIBRARIES_ROOT=<dir>
#         -DCATEGORY_API=<name> -DEXPECTED_ERROR=<regex> -P expect_configure_failure.cmake

foreach(_required FIXTURE_SOURCE_DIR FIXTURE_BINARY_DIR ROCM_LIBRARIES_ROOT CATEGORY_API EXPECTED_ERROR)
    if(NOT DEFINED ${_required})
        message(FATAL_ERROR "${_required} is required")
    endif()
endforeach()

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

if(_result EQUAL 0)
    message(FATAL_ERROR "The configure succeeded, it has to fail for ${CATEGORY_API}:\n${_output}${_error}")
endif()

if(NOT _error MATCHES "${EXPECTED_ERROR}")
    message(
        FATAL_ERROR
        "The configure failed (${_result}) without \"${EXPECTED_ERROR}\" for ${CATEGORY_API}:\n${_output}${_error}"
    )
endif()

message(STATUS "The configure failed as expected for ${CATEGORY_API}")
