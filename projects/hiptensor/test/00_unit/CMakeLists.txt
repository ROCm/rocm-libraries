###############################################################################
 #
 # MIT License
 #
 # Copyright (C) 2023-2026 Advanced Micro Devices, Inc. All rights reserved.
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
 # OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
 # THE SOFTWARE.
 #
 ###############################################################################

 add_hiptensor_unit_test(logger_test ${CMAKE_CURRENT_SOURCE_DIR}/logger_test.cpp)
 add_hiptensor_unit_test(yaml_test ${CMAKE_CURRENT_SOURCE_DIR}/yaml_test.cpp)
 add_hiptensor_unit_test(elementwise_op_test
     ${HIPTENSOR_COMMON_TEST_SOURCES}
     ${CMAKE_CURRENT_SOURCE_DIR}/elementwise_op_test.cpp
     )
 add_hiptensor_unit_test(util_test
     ${HIPTENSOR_COMMON_TEST_SOURCES}
     ${CMAKE_CURRENT_SOURCE_DIR}/util_test.cpp
     )
 add_hiptensor_unit_test(hiptensor_options_test
     ${HIPTENSOR_COMMON_TEST_SOURCES}
     ${CMAKE_CURRENT_SOURCE_DIR}/hiptensor_options_test.cpp
     )
 add_hiptensor_unit_test(api_attribute_test
     ${HIPTENSOR_COMMON_TEST_SOURCES}
     ${CMAKE_CURRENT_SOURCE_DIR}/api_attribute_test.cpp
     )
 add_hiptensor_unit_test(plan_lifetime_test
     ${HIPTENSOR_COMMON_TEST_SOURCES}
     ${CMAKE_CURRENT_SOURCE_DIR}/plan_lifetime_test.cpp
     )
 add_hiptensor_unit_test(plan_cache_lru_test
     ${HIPTENSOR_COMMON_TEST_SOURCES}
     ${CMAKE_CURRENT_SOURCE_DIR}/plan_cache_lru_test.cpp
     )
 add_hiptensor_unit_test(plan_cache_api_test
     ${HIPTENSOR_COMMON_TEST_SOURCES}
     ${CMAKE_CURRENT_SOURCE_DIR}/plan_cache_api_test.cpp
     )
 add_hiptensor_unit_test(plan_cache_key_test
     ${HIPTENSOR_COMMON_TEST_SOURCES}
     ${CMAKE_CURRENT_SOURCE_DIR}/plan_cache_key_test.cpp
     )
 add_hiptensor_unit_test(bench_perf_model_test
     ${HIPTENSOR_COMMON_TEST_SOURCES}
     ${CMAKE_CURRENT_SOURCE_DIR}/bench_perf_model_test.cpp
     )
 add_hiptensor_unit_test(plan_cache_collision_test
     ${HIPTENSOR_COMMON_TEST_SOURCES}
     ${CMAKE_CURRENT_SOURCE_DIR}/plan_cache_collision_test.cpp
     )
 add_hiptensor_unit_test(plan_cache_file_test
     ${HIPTENSOR_COMMON_TEST_SOURCES}
     ${CMAKE_CURRENT_SOURCE_DIR}/plan_cache_file_test.cpp
     )
 add_hiptensor_unit_test(batched_contraction_test
     ${HIPTENSOR_COMMON_TEST_SOURCES}
     ${CMAKE_CURRENT_SOURCE_DIR}/batched_contraction_test.cpp
     )
add_hiptensor_unit_test(contraction_mode_validation_test
    ${HIPTENSOR_COMMON_TEST_SOURCES}
    ${CMAKE_CURRENT_SOURCE_DIR}/contraction_mode_validation_test.cpp
    )
add_hiptensor_unit_test(contraction_pack_util_test
    ${HIPTENSOR_COMMON_TEST_SOURCES}
    ${CMAKE_CURRENT_SOURCE_DIR}/contraction_pack_util_test.cpp
    )
add_hiptensor_unit_test(elementwise_mode_test
    ${HIPTENSOR_COMMON_TEST_SOURCES}
    ${CMAKE_CURRENT_SOURCE_DIR}/elementwise_mode_test.cpp
    )
add_hiptensor_unit_test(elementwise_plan_check_test
    ${HIPTENSOR_COMMON_TEST_SOURCES}
    ${CMAKE_CURRENT_SOURCE_DIR}/elementwise_plan_check_test.cpp
    )
add_hiptensor_unit_test(elementwise_broadcast_test
    ${HIPTENSOR_COMMON_TEST_SOURCES}
    ${CMAKE_CURRENT_SOURCE_DIR}/elementwise_broadcast_test.cpp
    )
add_hiptensor_unit_test(elementwise_instance_selection_test
    ${HIPTENSOR_COMMON_TEST_SOURCES}
    ${CMAKE_CURRENT_SOURCE_DIR}/elementwise_instance_selection_test.cpp
    )
add_hiptensor_unit_test(reduction_mode_test
    ${HIPTENSOR_COMMON_TEST_SOURCES}
    ${CMAKE_CURRENT_SOURCE_DIR}/reduction_mode_test.cpp
    )
add_hiptensor_unit_test(reduction_plan_check_test
    ${HIPTENSOR_COMMON_TEST_SOURCES}
    ${CMAKE_CURRENT_SOURCE_DIR}/reduction_plan_check_test.cpp
    )
add_hiptensor_unit_test(operator_validation_test
    ${HIPTENSOR_COMMON_TEST_SOURCES}
    ${CMAKE_CURRENT_SOURCE_DIR}/operator_validation_test.cpp
    )
add_hiptensor_unit_test(compute_descriptor_test
    ${HIPTENSOR_COMMON_TEST_SOURCES}
    ${CMAKE_CURRENT_SOURCE_DIR}/compute_descriptor_test.cpp
    )
add_hiptensor_unit_test(device_init_test
    ${CMAKE_CURRENT_SOURCE_DIR}/device_init_test.cpp
    )
add_hiptensor_unit_test(concurrency_test
    ${HIPTENSOR_COMMON_TEST_SOURCES}
    ${CMAKE_CURRENT_SOURCE_DIR}/concurrency_test.cpp
    )
add_hiptensor_unit_test(create_plan_args_test
    ${HIPTENSOR_COMMON_TEST_SOURCES}
    ${CMAKE_CURRENT_SOURCE_DIR}/create_plan_args_test.cpp
    )
add_hiptensor_unit_test(tensor_size_limit_test
    ${HIPTENSOR_COMMON_TEST_SOURCES}
    ${CMAKE_CURRENT_SOURCE_DIR}/tensor_size_limit_test.cpp
    )
add_hiptensor_unit_test(tensor_descriptor_test
    ${HIPTENSOR_COMMON_TEST_SOURCES}
    ${CMAKE_CURRENT_SOURCE_DIR}/tensor_descriptor_test.cpp
    )
add_hiptensor_unit_test(contraction_runnable_selection_test
    ${HIPTENSOR_COMMON_TEST_SOURCES}
    ${CMAKE_CURRENT_SOURCE_DIR}/contraction_runnable_selection_test.cpp
    )
add_hiptensor_unit_test(contraction_workspace_estimate_test
    ${HIPTENSOR_COMMON_TEST_SOURCES}
    ${CMAKE_CURRENT_SOURCE_DIR}/contraction_workspace_estimate_test.cpp
    )
# The cases that need the actor-critic tables for row-major strides, which are selected when the
# process starts. They report that message when the tables are not selected.
set(_HIPTENSOR_ROW_MAJOR_TABLES_ENV "HIPTENSOR_DEFAULT_STRIDES_COL_MAJOR=OFF")
if(WIN32)
    list(APPEND _HIPTENSOR_ROW_MAJOR_TABLES_ENV
        "PATH=${CMAKE_INSTALL_PREFIX}/bin$<SEMICOLON>${CMAKE_RUNTIME_OUTPUT_DIRECTORY}$<SEMICOLON>$ENV{PATH}")
endif()
add_test(NAME contraction_runnable_selection_test_row_major_tables
         COMMAND contraction_runnable_selection_test
                 --gtest_filter=ActorCriticRowMajorTablesTest.*)
set_tests_properties(contraction_runnable_selection_test_row_major_tables PROPERTIES
    ENVIRONMENT "${_HIPTENSOR_ROW_MAJOR_TABLES_ENV}"
    SKIP_REGULAR_EXPRESSION "HIPTENSOR_STATUS_ARCH_MISMATCH;unsupported host device"
    FAIL_REGULAR_EXPRESSION "Needs the row-major actor-critic tables"
    WORKING_DIRECTORY ${CMAKE_RUNTIME_OUTPUT_DIRECTORY})
add_hiptensor_unit_test(api_exception_test
    ${HIPTENSOR_COMMON_TEST_SOURCES}
    ${CMAKE_CURRENT_SOURCE_DIR}/api_exception_test.cpp
    )
add_hiptensor_unit_test(backend_seam_test DEVICE_SKIP_ONLY
    ${HIPTENSOR_COMMON_TEST_SOURCES}
    ${CMAKE_CURRENT_SOURCE_DIR}/backend_seam_test.cpp
    )

# The KE backend's kernels through the public API (HIPTENSOR_BACKEND=ke, no fallback).
if(HIPTENSOR_ENABLE_KE_BACKEND)
    add_hiptensor_unit_test(ke_backend_test DEVICE_SKIP_ONLY NO_INSTALL_ENTRIES
        ${HIPTENSOR_COMMON_TEST_SOURCES}
        ${CMAKE_CURRENT_SOURCE_DIR}/ke_backend_test.cpp
        )
    if(HIPTENSOR_ENABLE_KE_JIT)
        # The KE JIT and its kernel cache (the test reads the cache files: kpack's SHA-256).
        add_hiptensor_unit_test(ke_jit_test DEVICE_SKIP_ONLY NO_INSTALL_ENTRIES
            ${HIPTENSOR_COMMON_TEST_SOURCES}
            ${CMAKE_CURRENT_SOURCE_DIR}/ke_jit_test.cpp
            ${PROJECT_SOURCE_DIR}/library/src/backends/kpack/sha256.cpp
            )
    endif()
endif()

add_hiptensor_unit_test(scalar_alignment_test
    ${HIPTENSOR_COMMON_TEST_SOURCES}
    ${CMAKE_CURRENT_SOURCE_DIR}/scalar_alignment_test.cpp
    )
add_hiptensor_unit_test(brute_force_selection_test
    ${HIPTENSOR_COMMON_TEST_SOURCES}
    ${CMAKE_CURRENT_SOURCE_DIR}/brute_force_selection_test.cpp
    )
 # add_hiptensor_unit_test(interface_test
     # ${HIPTENSOR_COMMON_TEST_SOURCES}
     # ${CMAKE_CURRENT_SOURCE_DIR}/interface_test.cpp
     # )
