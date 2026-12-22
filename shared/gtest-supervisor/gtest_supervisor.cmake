# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

# Enables Linux GTest supervision for an executable when the source is available.
#
# Arguments:
#   target_name - GTest executable target name
function(rocm_gtest_supervisor_enable target_name)
    set(supervisor_dir "${CMAKE_CURRENT_FUNCTION_LIST_DIR}")
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND EXISTS "${supervisor_dir}/gtest_supervisor.cpp")
        target_sources(${target_name} PRIVATE "${supervisor_dir}/gtest_supervisor.cpp")
        target_include_directories(${target_name} PRIVATE "${supervisor_dir}")
        target_compile_definitions(${target_name} PRIVATE ROCM_GTEST_SUPERVISOR)
    else()
        message(STATUS "${target_name}: GTest supervision requires Linux and sources in ${supervisor_dir}")
    endif()
endfunction()
