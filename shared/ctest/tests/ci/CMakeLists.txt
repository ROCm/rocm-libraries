# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

# Runs the shared/ctest tests without configuring the rest of rocm-libraries, which
# registers them only under ROCM_LIBS_ENABLE_ROOT_CTEST. Used by the Shared CTest CI
# workflow:
#   cmake -S shared/ctest/tests/ci -B build/shared-ctest-tests
#   ctest --test-dir build/shared-ctest-tests --output-on-failure

cmake_minimum_required(VERSION 3.25.2)
project(shared-ctest-tests LANGUAGES NONE)

enable_testing()

add_subdirectory(.. tests)
