# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

# The jitkc convolution engines' host tests (HIPKERNELPROVIDER_ENABLE_JITKC_CONV), in the provider's unit binary:
# every <family>/Test*.cpp, one or two per engine file (host cases: the shared conv parse, the engine's gates, its
# kernel matcher against the descriptor in src/engines/jitkc/conv/<family>/kernels/; device cases that JIT-compile
# that descriptor, JITKC_WORKER_PATH), plus the registry's and the plans' own cases in common/ (a two-launch test
# engine on the naive descriptor). The kernel-tree tests (kernels/ of each family) are registered by
# kernel_trees/CMakeLists.txt with jitkc's own tests.
file(GLOB _jitkc_conv_tests CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/*/Test*.cpp")
target_sources(hip_kernel_provider_tests PRIVATE ${_jitkc_conv_tests})
target_compile_definitions(hip_kernel_provider_tests PRIVATE
    HKP_JITKC_CONV_DIR="${CMAKE_CURRENT_SOURCE_DIR}/../../../../engines/jitkc/conv")
