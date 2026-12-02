# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

set(TEST_NAME "test_ck_tile_gdpa")

# The GDPA code generator: instance inventory, dispatch constraints and the dispatcher compiled
# for the host against stub instances. Pure Python, no GPU required.
add_test(
    NAME test_ck_tile_gdpa_fwd_codegen
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/test_gdpa_fwd_codegen.py -v
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
)
set_tests_properties(test_ck_tile_gdpa_fwd_codegen PROPERTIES
    LABELS "${TEST_NAME};CK_TILE_GDPA_TESTS")
