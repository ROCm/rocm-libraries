# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

set(hostnumerics_core_test_sources
    "${CMAKE_CURRENT_LIST_DIR}/core_test.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/expected_test.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/integer_conversion_test.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/scalar_storage_test.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/reshape_permutation_test.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/result_integration_test.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/layout_test.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/periodic_initialization_test.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/tensor_basics_test.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/tensor_conversion_test.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/tensor_encoded_copy_test.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/tensor_storage_test.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/tensor_transformations_test.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/tensor_tutorial_test.cpp"
)
