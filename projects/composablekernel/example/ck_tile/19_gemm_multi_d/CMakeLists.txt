# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

if(NOT GPU_TARGETS MATCHES "gfx10")
    add_executable(tile_example_gemm_multi_d_fp16 gemm_multi_d_fp16.cpp)
    set(EXAMPLE_GEMM_COMPILE_OPTIONS)
    if(CK_USE_OCP_FP8)
        list(APPEND EXAMPLE_GEMM_COMPILE_OPTIONS -DCK_TILE_USE_OCP_FP8)
    endif()
    target_compile_options(tile_example_gemm_multi_d_fp16 PRIVATE ${EXAMPLE_GEMM_COMPILE_OPTIONS})
endif()

set(BIAS_RELU_TARGETS ${SUPPORTED_GPU_TARGETS})
list(FILTER BIAS_RELU_TARGETS INCLUDE REGEX "^gfx(942|950)")
if(BIAS_RELU_TARGETS)
    set_source_files_properties(gemm_bias_relu.cpp PROPERTIES LANGUAGE HIP)
    add_executable(tile_example_gemm_bias_relu gemm_bias_relu.cpp)
    set_property(TARGET tile_example_gemm_bias_relu PROPERTY HIP_ARCHITECTURES ${BIAS_RELU_TARGETS})
    target_compile_definitions(tile_example_gemm_bias_relu PRIVATE
        CK_TILE_FLOAT_TO_BFLOAT16_DEFAULT=CK_TILE_FLOAT_TO_BFLOAT16_STANDARD)
endif()

# Keep TDM instantiations out of the gfx942/gfx950 executable, including in multi-arch builds.
if(SUPPORTED_GPU_TARGETS MATCHES "gfx1250")
    set_source_files_properties(gemm_bias_relu_gfx1250.cpp PROPERTIES LANGUAGE HIP)
    add_executable(tile_example_gemm_bias_relu_gfx1250 gemm_bias_relu_gfx1250.cpp)
    set_property(TARGET tile_example_gemm_bias_relu_gfx1250 PROPERTY HIP_ARCHITECTURES gfx1250)
    target_compile_definitions(tile_example_gemm_bias_relu_gfx1250 PRIVATE
        CK_TILE_FLOAT_TO_BFLOAT16_DEFAULT=CK_TILE_FLOAT_TO_BFLOAT16_STANDARD)
endif()
