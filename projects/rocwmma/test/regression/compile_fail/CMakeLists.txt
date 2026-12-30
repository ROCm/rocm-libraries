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

# Compile-time checks that must fail with a specific diagnostic.
#
# Each source becomes an object library that is not part of the default build.
# Its test builds it and passes only if the build fails and the build output contains
# the expected message (see check_compile_fail.cmake). These tests run from the build
# tree only and are not installed. Arguments after EXPECTED_REGEX are compile definitions.

function(add_rocwmma_compile_fail_test TEST_NAME SOURCE EXPECTED_REGEX)
    add_library(${TEST_NAME} OBJECT EXCLUDE_FROM_ALL ${SOURCE})
    target_link_libraries(${TEST_NAME} PRIVATE rocwmma)
    target_include_directories(${TEST_NAME} PRIVATE ${ROCWMMA_TEST_INCLUDE_DIRS})
    if(ARGN)
        target_compile_definitions(${TEST_NAME} PRIVATE ${ARGN})
    endif()
    add_test(NAME ${TEST_NAME}
             COMMAND ${CMAKE_COMMAND}
                     -DBUILD_DIR=${CMAKE_BINARY_DIR}
                     -DTARGET=${TEST_NAME}
                     -DCONFIG=$<CONFIG>
                     "-DEXPECTED_REGEX=${EXPECTED_REGEX}"
                     -P ${CMAKE_CURRENT_SOURCE_DIR}/check_compile_fail.cmake)
    # Serialize these builds when CTest runs tests in parallel.
    set_tests_properties(${TEST_NAME} PROPERTIES RESOURCE_LOCK rocwmma_build_tree)
endfunction()

set(ROCWMMA_AMBIGUOUS_WMMA_OPS_MESSAGE "rocWMMA: the WMMA capability list of this target has two operations")
add_rocwmma_compile_fail_test(wmma_ops_duplicate_fails
                              ${CMAKE_CURRENT_SOURCE_DIR}/wmma_ops_duplicate.cpp
                              "${ROCWMMA_AMBIGUOUS_WMMA_OPS_MESSAGE}")
add_rocwmma_compile_fail_test(wmma_ops_overlap_fails
                              ${CMAKE_CURRENT_SOURCE_DIR}/wmma_ops_overlap.cpp
                              "${ROCWMMA_AMBIGUOUS_WMMA_OPS_MESSAGE}")

add_rocwmma_compile_fail_test(register_layout_transform_unsupported_fails
                              ${CMAKE_CURRENT_SOURCE_DIR}/register_layout_transform_unsupported.cpp
                              "Register layout transform is not supported: the source and destination")

# The same source compiles when the user opts in to the previous pass-through behavior.
add_library(register_layout_transform_unsupported_allowed OBJECT EXCLUDE_FROM_ALL
            ${CMAKE_CURRENT_SOURCE_DIR}/register_layout_transform_unsupported.cpp)
target_link_libraries(register_layout_transform_unsupported_allowed PRIVATE rocwmma)
target_include_directories(register_layout_transform_unsupported_allowed PRIVATE ${ROCWMMA_TEST_INCLUDE_DIRS})
target_compile_definitions(register_layout_transform_unsupported_allowed
                           PRIVATE ROCWMMA_ALLOW_UNSUPPORTED_LAYOUT_TRANSFORM)
add_test(NAME register_layout_transform_unsupported_allowed
         COMMAND ${CMAKE_COMMAND} --build ${CMAKE_BINARY_DIR} --target register_layout_transform_unsupported_allowed
                 --config $<CONFIG>)
set_tests_properties(register_layout_transform_unsupported_allowed PROPERTIES RESOURCE_LOCK rocwmma_build_tree)

add_rocwmma_compile_fail_test(mma_unsupported_block_k_fails
                              ${CMAKE_CURRENT_SOURCE_DIR}/mma_unsupported_block_k.cpp
                              "rocWMMA: no mma instruction is available for this fragment size")

# The same source compiles when the user opts in to the previous pass-through behavior.
add_library(mma_unsupported_block_k_allowed OBJECT EXCLUDE_FROM_ALL
            ${CMAKE_CURRENT_SOURCE_DIR}/mma_unsupported_block_k.cpp)
target_link_libraries(mma_unsupported_block_k_allowed PRIVATE rocwmma)
target_include_directories(mma_unsupported_block_k_allowed PRIVATE ${ROCWMMA_TEST_INCLUDE_DIRS})
target_compile_definitions(mma_unsupported_block_k_allowed PRIVATE ROCWMMA_ALLOW_UNSUPPORTED_MMA)
add_test(NAME mma_unsupported_block_k_allowed
         COMMAND ${CMAKE_COMMAND} --build ${CMAKE_BINARY_DIR} --target mma_unsupported_block_k_allowed
                 --config $<CONFIG>)
set_tests_properties(mma_unsupported_block_k_allowed PROPERTIES RESOURCE_LOCK rocwmma_build_tree)

add_rocwmma_compile_fail_test(mma_xfloat32_accumulator_fails
                              ${CMAKE_CURRENT_SOURCE_DIR}/mma_xfloat32_accumulator.cpp
                              "rocWMMA: xfloat32_t is not supported as an accumulator type")

# A missing builtin is diagnosed in the device pass of a target that uses it.
if(GPU_TARGETS MATCHES "gfx11|gfx12")
    add_rocwmma_compile_fail_test(wmma_builtin_unavailable_fails
                                  ${CMAKE_CURRENT_SOURCE_DIR}/wmma_builtin_unavailable.cpp
                                  "rocWMMA: the compiler does not provide __builtin_amdgcn_wmma_")
endif()

# apply_fragment between fragments that do not hold the same data.
set(ROCWMMA_APPLY_FRAGMENT_SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/apply_fragment_mismatch.cpp)
set(ROCWMMA_APPLY_FRAGMENT_GEOMETRY_MESSAGE
    "apply_fragment: the source and destination fragments must have the same BlockDim and KDim")
add_rocwmma_compile_fail_test(apply_fragment_size_mismatch_fails
                              ${ROCWMMA_APPLY_FRAGMENT_SOURCE}
                              "${ROCWMMA_APPLY_FRAGMENT_GEOMETRY_MESSAGE}"
                              ROCWMMA_TEST_SIZE_MISMATCH)
add_rocwmma_compile_fail_test(apply_fragment_context_mismatch_fails
                              ${ROCWMMA_APPLY_FRAGMENT_SOURCE}
                              "${ROCWMMA_APPLY_FRAGMENT_GEOMETRY_MESSAGE}"
                              ROCWMMA_TEST_CONTEXT_MISMATCH)
add_rocwmma_compile_fail_test(apply_fragment_padded_size_mismatch_fails
                              ${ROCWMMA_APPLY_FRAGMENT_SOURCE}
                              "${ROCWMMA_APPLY_FRAGMENT_GEOMETRY_MESSAGE}"
                              ROCWMMA_TEST_PADDED_SIZE_MISMATCH)
add_rocwmma_compile_fail_test(apply_fragment_scheduler_mismatch_fails
                              ${ROCWMMA_APPLY_FRAGMENT_SOURCE}
                              "apply_fragment: the source and destination fragments must have the same scheduler"
                              ROCWMMA_TEST_SCHEDULER_MISMATCH)
# A fragment of an fp8 type that the target does not support names the supported targets.
set(ROCWMMA_UNSUPPORTED_FP8_MESSAGE "rocWMMA: this fp8 data type is not supported on the current target")
if(GPU_TARGETS MATCHES "gfx942")
    add_rocwmma_compile_fail_test(fragment_fp8_ocp_gfx942_fails
                                  ${CMAKE_CURRENT_SOURCE_DIR}/fragment_fp8_ocp_gfx942.cpp
                                  "${ROCWMMA_UNSUPPORTED_FP8_MESSAGE}")
endif()
if(GPU_TARGETS MATCHES "gfx950")
    add_rocwmma_compile_fail_test(fragment_fp8_fnuz_gfx950_fails
                                  ${CMAKE_CURRENT_SOURCE_DIR}/fragment_fp8_fnuz_gfx950.cpp
                                  "${ROCWMMA_UNSUPPORTED_FP8_MESSAGE}")
endif()

# A cooperative scheduler TBlockX that is not a multiple of the wave size fails on every target.
add_rocwmma_compile_fail_test(coop_tblock_x_not_wave_multiple_fails
                              ${CMAKE_CURRENT_SOURCE_DIR}/coop_tblock_x_not_wave_multiple.cpp
                              "rocWMMA: TBlockX of a cooperative fragment scheduler must be a multiple")
