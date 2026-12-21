# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

set(EXAMPLE_GEMM_COMPILE_OPTIONS)
if(CK_USE_OCP_FP8)
    list(APPEND EXAMPLE_GEMM_COMPILE_OPTIONS -DCK_TILE_USE_OCP_FP8)
endif()

if(GPU_TARGETS MATCHES "gfx94|gfx95|gfx12")
    add_gtest_executable(test_gemm_multi_d_cshuffle test_gemm_multi_d_cshuffle.cpp)
    add_gtest_executable(test_gemm_multi_d_default2d test_gemm_multi_d_default2d.cpp)
    target_compile_definitions(test_gemm_multi_d_cshuffle PRIVATE ${EXAMPLE_GEMM_COMPILE_OPTIONS})
    target_compile_definitions(test_gemm_multi_d_default2d PRIVATE ${EXAMPLE_GEMM_COMPILE_OPTIONS})
endif()

if(SUPPORTED_GPU_TARGETS MATCHES "gfx942|gfx950")
    add_gtest_executable(test_gemm_bias_relu_bf16 test_gemm_bias_relu_bf16.cpp)
    if(TARGET test_gemm_bias_relu_bf16)
        ck_tile_restrict_archs(test_gemm_bias_relu_bf16 "^gfx(942|950)")
        target_include_directories(test_gemm_bias_relu_bf16 PRIVATE ${PROJECT_SOURCE_DIR})
        target_compile_definitions(test_gemm_bias_relu_bf16 PRIVATE
            CK_TILE_FLOAT_TO_BFLOAT16_DEFAULT=CK_TILE_FLOAT_TO_BFLOAT16_STANDARD)
    endif()
endif()

if("gfx1250" IN_LIST SUPPORTED_GPU_TARGETS)
    add_gtest_executable(test_gemm_bias_relu_bf16_gfx1250 test_gemm_bias_relu_bf16_gfx1250_wmma.cpp)
    if(TARGET test_gemm_bias_relu_bf16_gfx1250)
        ck_tile_restrict_archs(test_gemm_bias_relu_bf16_gfx1250 "^gfx1250$")
        target_include_directories(test_gemm_bias_relu_bf16_gfx1250 PRIVATE ${PROJECT_SOURCE_DIR})
        target_compile_definitions(test_gemm_bias_relu_bf16_gfx1250 PRIVATE
            CK_TILE_FLOAT_TO_BFLOAT16_DEFAULT=CK_TILE_FLOAT_TO_BFLOAT16_STANDARD)
    endif()
endif()

# Multi-D GEMM with the TDM pipelines and TdmMultiDEpilogue (gfx1250 only).
# The "_wmma" suffix drops gfx9 targets; the remaining gfx11/gfx12 targets are removed below
# because the TDM pipelines are gfx125-only (and the 128x128x64 configs exceed 64 KB LDS there).
if(GPU_TARGETS MATCHES "gfx125")
    add_gtest_executable(test_gemm_multi_d_tdm test_gemm_multi_d_tdm_wmma.cpp)
    if(TARGET test_gemm_multi_d_tdm)
        ck_tile_restrict_archs(test_gemm_multi_d_tdm "^gfx125")
        target_compile_definitions(test_gemm_multi_d_tdm PRIVATE ${EXAMPLE_GEMM_COMPILE_OPTIONS})
    endif()
    # The run-ahead pipeline and the row-broadcast D path, in their own executable so the two
    # type lists compile in parallel.
    add_gtest_executable(test_gemm_multi_d_tdm_run_ahead test_gemm_multi_d_tdm_run_ahead_wmma.cpp)
    if(TARGET test_gemm_multi_d_tdm_run_ahead)
        ck_tile_restrict_archs(test_gemm_multi_d_tdm_run_ahead "^gfx125")
        target_compile_definitions(test_gemm_multi_d_tdm_run_ahead
            PRIVATE ${EXAMPLE_GEMM_COMPILE_OPTIONS})
    endif()
endif()
