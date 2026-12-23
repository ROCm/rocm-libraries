# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

# =============================================================================
# Sample application demonstrating plugin loading, engine selection, and
# correctness verification. Registered as a ctest for automated acceptance
# testing.
#
# This executable links against the hipDNN frontend library and exercises
# all plugin loading modes (ADDITIVE, ABSOLUTE) as well as engine selection
# by name. GPU operations (ReLU and ConvFwd) use HIP device memory via
# hipMalloc/hipMemcpy. Correctness is verified using hardcoded expected values.
#
# No-GPU behavior: returns 0 (success) when no GPU is detected, running
# non-GPU portions only.
# =============================================================================

find_package(hipdnn_frontend CONFIG REQUIRED)
find_package(hip REQUIRED)
find_package(Threads REQUIRED)

add_executable(hipdnn_example_provider_sample ExampleProviderSample.cpp)

target_link_libraries(
    hipdnn_example_provider_sample
    PRIVATE
        hipdnn_frontend
        hip::host
        Threads::Threads
        example_provider_compile_options
)

# Prefer the adjacent build/install tree lib/ directory ahead of ROCm toolchain paths so
# installed or wheel-bundled hipDNN libraries cannot shadow freshly built dependencies.
set_target_properties(
    hipdnn_example_provider_sample
    PROPERTIES
        INSTALL_RPATH "\$ORIGIN/../${CMAKE_INSTALL_LIBDIR}"
        BUILD_WITH_INSTALL_RPATH ${CMAKE_INSTALL_RPATH_USE_LINK_PATH}
)

add_test(NAME hipdnn_example_provider_sample COMMAND hipdnn_example_provider_sample)
