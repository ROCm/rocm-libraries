# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

cmake_policy(SET CMP0057 NEW)

include(ExportHeader)
if(MIOPEN_ENABLE_SQLITE)
    add_subdirectory(sqlite)
endif()

if(MIOPEN_USE_HIPCONV)
    # MIOpen provides its own 1x1/pointwise path, so drop hipconv's hipBLASLt-backed ones.
    set(HIPCONV_ENABLE_EXPLICIT_GEMM OFF CACHE BOOL "" FORCE)
    # MIOpen installs only libMIOpen.so, so libhipconv must be linked into it.
    set(HIPCONV_FORCE_STATIC ON)
    add_subdirectory(hipconv)
endif()

# Truncation rounding or (default) rounding to nearest even (RNE) is enabled.
# This switch controls two related but different aspects of MIOpen behavior
# 1.  How host code performs conversions of float to bfloat16, important only
#     for testing.
# 2.  How BF16 kernels (which are kind of mixed-precision now and expected to
#     remain in the future)  perform final conversion (and rounding) of FP32
#     to BF16 results. This affects the main functionality of the library.
option( MIOPEN_USE_RNE_BFLOAT16 "Sets rounding scheme for bfloat16 type" ON )
option( MIOPEN_FP8_CLIPPING "Sets the FP8 clipping" ON)

configure_file("${PROJECT_SOURCE_DIR}/include/miopen/config.h.in" "${PROJECT_BINARY_DIR}/include/miopen/config.h")

# configure a header file to pass the CMake version settings to the source, and package the header files in the output archive
configure_file( "${PROJECT_SOURCE_DIR}/include/miopen/version.h.in" "${PROJECT_BINARY_DIR}/include/miopen/version.h" )

message( STATUS "MIOpen_VERSION= ${MIOpen_VERSION}" )
if(NOT MIOPEN_GENERATOR_IS_MULTI_CONFIG)
    message( STATUS "CMAKE_BUILD_TYPE= ${CMAKE_BUILD_TYPE}" )
endif()

# This is incremented when the ABI to the library changes
set( MIOpen_SOVERSION 1.0 )

# Embed a Windows VERSIONINFO resource into a DLL target. No resource-compiler
# availability guard is needed here: cmake/ResourceCompiler.cmake already fails configuration if no
# usable resource compiler was found, so by the time this runs CMAKE_RC_COMPILER is guaranteed good.
#
#   target            DLL target to attach the resource to.
#   file_description  VERSIONINFO FileDescription field.
#   internal_name     VERSIONINFO InternalName; also names the generated .rc and is used verbatim
#                     for OriginalFilename as "${internal_name}.dll". Callers that override a
#                     target's OUTPUT_NAME must pass a matching internal_name or the recorded
#                     OriginalFilename will be wrong.
#
# Callable from any directory: add_custom_command(TARGET) below resolves in the caller's scope,
# which is where ${target} is defined.
function(miopen_embed_version_resource target file_description internal_name)
    # Shared libraries only. ${_MIOPEN_IMPL_TARGET} is declared without an explicit SHARED, so it
    # follows BUILD_SHARED_LIBS and becomes a static archive under -DBUILD_SHARED_LIBS=OFF or
    # -DMIOPEN_EMBED_BUILD=ON (which forces it off). A VERSIONINFO resource in a static archive is
    # meaningless -- the linker does not propagate it into the consuming binary -- and the
    # POST_BUILD check below would be handed a .lib, which has no version resource to read, and
    # would fail the build. Executables are skipped for a different reason: MIOpen.rc.in hardcodes
    # FILETYPE VFT_DLL, so the resource would be wrong for one.
    get_target_property(_type ${target} TYPE)
    if(NOT WIN32 OR NOT _type MATCHES "^(SHARED|MODULE)_LIBRARY$")
        return()
    endif()
    # Derived here rather than at directory scope so the function is self-contained and renders the
    # same copyright year regardless of which directory calls it.
    string(TIMESTAMP MIOPEN_COPYRIGHT_YEAR "%Y")
    # rocm_setup_version leaves MIOpen_VERSION_TWEAK as "<short-sha>[-dirty]". Carrying the commit
    # hash in the StringFileInfo strings is deliberate and matches hipDNN (RFC 0005); the binary
    # FILEVERSION/PRODUCTVERSION fields are four 16-bit integers and keep 0. The "-dirty" marker is
    # dropped so the DLL's bytes do not depend on working-tree cleanliness, which would make builds
    # non-reproducible and could ship "-dirty" in a release artifact's metadata.
    string(REGEX REPLACE "-dirty$" "" MIOPEN_RC_VERSION_TWEAK "${MIOpen_VERSION_TWEAK}")
    set(MIOPEN_RC_FILE_DESCRIPTION "${file_description}")
    set(MIOPEN_RC_INTERNAL_NAME "${internal_name}")
    set(MIOPEN_RC_ORIGINAL_FILENAME "${internal_name}.dll")
    configure_file(
        "${PROJECT_SOURCE_DIR}/src/MIOpen.rc.in"
        "${CMAKE_CURRENT_BINARY_DIR}/${internal_name}.rc"
        @ONLY
    )
    target_sources(${target} PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/${internal_name}.rc")

    # Verify the resource actually landed in the linked DLL. Done at build time rather than as a
    # test so it also covers BUILD_TESTING=OFF release builds and rides along on the existing
    # Windows build job without needing a GPU test machine. The target only exists when
    # MIOPEN_VALIDATE_VERSIONINFO is ON and we are not cross-compiling (see the top-level
    # CMakeLists.txt), so this guard carries that gating without repeating it.
    if(TARGET win_versioninfo_check)
        add_custom_command(TARGET ${target} POST_BUILD
            COMMAND win_versioninfo_check
                    "${MIOpen_VERSION_MAJOR}.${MIOpen_VERSION_MINOR}.${MIOpen_VERSION_PATCH}"
                    "$<TARGET_FILE:${target}>"
            COMMENT "Verifying VERSIONINFO in $<TARGET_FILE_NAME:${target}>"
            VERBATIM
        )
        add_dependencies(${target} win_versioninfo_check)
    endif()
endfunction()

# Generate source that embeds the given kernel files as initializer data.
function(add_kernels FILE_NAME VAR_PREFIX VAR_SUFFIX KERNEL_FILES)
    set(INIT_KERNELS_LIST)
    set(INSERT_KERNELS_LIST)
    set(KERNELS_DECLS)
    foreach(KERNEL_FILE ${KERNEL_FILES})
        get_filename_component(KERNEL_FILENAME ${KERNEL_FILE} NAME)
        get_filename_component(BASE_NAME ${KERNEL_FILE} NAME_WE)
        string(TOUPPER "${BASE_NAME}" KEY_NAME)
        string(MAKE_C_IDENTIFIER "${KEY_NAME}" VAR_NAME)
        string(APPEND KERNELS_DECLS "extern const size_t ${VAR_PREFIX}${VAR_NAME}${VAR_SUFFIX}_SIZE;\n")
        string(APPEND KERNELS_DECLS "extern const char ${VAR_PREFIX}${VAR_NAME}${VAR_SUFFIX}[];\n")
        list(APPEND INIT_KERNELS_LIST "    { \"${KERNEL_FILENAME}\", { ${VAR_PREFIX}${VAR_NAME}${VAR_SUFFIX}, ${VAR_PREFIX}${VAR_NAME}${VAR_SUFFIX}_SIZE } }")
        list(APPEND INSERT_KERNELS_LIST "    ADD_KERNEL(*map, \"${KERNEL_FILENAME}\", ${VAR_PREFIX}${VAR_NAME}${VAR_SUFFIX}, ${VAR_PREFIX}${VAR_NAME}${VAR_SUFFIX}_SIZE)")
    endforeach()
    string(REPLACE ";" ",\n" INIT_KERNELS "${INIT_KERNELS_LIST}")
    string(REPLACE ";" ";\n" INSERT_KERNELS "${INSERT_KERNELS_LIST}")
    configure_file(kernels/${FILE_NAME}.in ${PROJECT_BINARY_DIR}/${FILE_NAME})
endfunction()
set( MIOpen_Source
    activ/problem_description.cpp
    activ_api.cpp
    adam/problem_description.cpp
    adam_api.cpp
    addlayernorm_api.cpp
    api/find2_0_commons.cpp
    api/tuning.cpp
    batch_norm.cpp
    batch_norm_api.cpp
    batchnorm/problem_description.cpp
    buffer_info.cpp
    cat_api.cpp
    cat/problem_description.cpp
    check_numerics.cpp
    conv/invokers/gcn_asm_1x1u.cpp
    conv/invokers/gcn_asm_1x1u_ss.cpp
    conv/invokers/gcn_asm_1x1u_us.cpp
    conv/invokers/gcn_asm_wino.cpp
    conv/invokers/gen_x_w_y_pad.cpp
    conv/invokers/impl_gemm.cpp
    conv/invokers/impl_gemm_dynamic.cpp
    conv/invokers/wrw_rdc.cpp
    conv/kernel_interface/winograd_kernel_interface.cpp
    conv/problem_description.cpp
    conv/solver_finders.cpp
    conv_algo_name.cpp
    convolution.cpp
    convolution_api.cpp
    ctc.cpp
    ctc_api.cpp
    db.cpp
    db_record.cpp
    demangle.cpp
    driver_arguments.cpp
    dropout.cpp
    dropout_api.cpp
    env.cpp
    env_debug.cpp
    execution_context.cpp
    expanduser.cpp
    filesystem_checker.cpp
    fin/fin_interface.cpp
    find_controls.cpp
    find_db.cpp
    fused_api.cpp
    fusion.cpp
    fusion/problem_description.cpp
    generic_search.cpp
    getitem_api.cpp
    gpu_conv_reference.cpp
    glu/problem_description.cpp
    glu_api.cpp
    groupnorm_api.cpp
    groupnorm/problem_description.cpp
    handle_api.cpp
    invoker_cache.cpp
    getitem/problem_description.cpp
    kernel_build_params.cpp
    kernel_warnings.cpp
    kthvalue/problem_description.cpp
    kthvalue_api.cpp
    layernorm_api.cpp
    layernorm/problem_description.cpp
    load_file.cpp
    lock_file.cpp
    logger.cpp
    lrn_api.cpp
    mha/mha_descriptor.cpp
    mha/problem_description.cpp
    multimarginloss/problem_description.cpp
    multimarginloss_api.cpp
    op_args.cpp
    operator.cpp
    performance_config.cpp
    pooling/problem_description.cpp
    pooling_api.cpp
    prelu/problem_description.cpp
    prelu_api.cpp
    problem.cpp
    process.cpp
    ramdb.cpp
    readonlyramdb.cpp
    reducecalculation_api.cpp
    reduceextreme_api.cpp
    reducetensor.cpp
    reducetensor_api.cpp
    reduce/problem_description.cpp
    rnn.cpp
    rnn_api.cpp
    rnn/rnn_util.cpp
    rnn/selector.cpp
    rnn/Solutions/rnn_transformer.cpp
    rnn/Solutions/Base/fw_data_modular.cpp
    rnn/Solutions/Base/bw_weights_modular.cpp
    rnn/Solutions/Base/bw_data_modular.cpp
    rnn/Solutions/fwd_s_stream.cpp
    rnn/Solutions/bwd_s_stream.cpp
    rnn/Solutions/bwd_multi_stream.cpp
    rnn/Solutions/bww_s_steam.cpp
    rnn/Solutions/bww_multi_stream.cpp
    rope_api.cpp
    rope/problem_description.cpp
    scalar.cpp
    softmarginloss/problem_description.cpp
    softmarginloss_api.cpp
    softmax.cpp
    softmax_api.cpp
    softmax/problem_description.cpp
    solution.cpp
    solver.cpp
    solver/activ/bwd_0.cpp
    solver/activ/bwd_1.cpp
    solver/activ/fwd_0.cpp
    solver/activ/fwd_1.cpp
    solver/adam/adam.cpp
    solver/adam/transformers_adam_w.cpp
    solver/batchnorm/backward_per_activation.cpp
    solver/batchnorm/backward_per_activation_fused.cpp
    solver/batchnorm/backward_spatial.cpp
    solver/batchnorm/forward_inference.cpp
    solver/batchnorm/forward_inference_fused.cpp
    solver/batchnorm/forward_per_activation.cpp
    solver/batchnorm/forward_per_activation_fused.cpp
    solver/batchnorm/forward_spatial.cpp
    solver/cat/forward_cat.cpp
    solver/conv/conv_asm_1x1u.cpp
    solver/conv/conv_asm_1x1u_stride2.cpp
    solver/conv/conv_asm_3x3u.cpp
    solver/conv/conv_asm_5x10u2v2b1.cpp
    solver/conv/conv_asm_5x10u2v2f1.cpp
    solver/conv/conv_asm_7x7c3h224w224k64u2v2p3q3f1.cpp
    solver/conv/conv_asm_dir_BwdWrW1x1.cpp
    solver/conv/conv_asm_dir_BwdWrW3x3.cpp
    solver/conv/conv_asm_implicit_gemm_bwd_v4r1_dynamic.cpp
    solver/conv/conv_asm_implicit_gemm_gtc_bwd.cpp
    solver/conv/conv_asm_implicit_gemm_gtc_bwd_nhwc.cpp
    solver/conv/conv_asm_implicit_gemm_gtc_fwd.cpp
    solver/conv/conv_asm_implicit_gemm_gtc_fwd_nhwc.cpp
    solver/conv/conv_asm_implicit_gemm_gtc_fwd_nchwc.cpp
    solver/conv/conv_asm_implicit_gemm_gtc_perf_config.cpp
    solver/conv/conv_asm_implicit_gemm_gtc_wrw_nhwc.cpp
    solver/conv/conv_asm_implicit_gemm_v4r1_dynamic.cpp
    solver/conv/conv_asm_implicit_gemm_wrw_gtc_dynamic_xdlops.cpp
    solver/conv/conv_asm_implicit_gemm_wrw_v4r1_dynamic.cpp
    solver/conv/conv_bin_wino3x3U.cpp
    solver/conv/conv_bin_winoRxS.cpp
    solver/conv/conv_direct_depthwise_fwd_2d.cpp
    solver/conv/conv_direct_naive_conv.cpp
    solver/conv/conv_direct_naive_conv_bwd.cpp
    solver/conv/conv_direct_naive_conv_fwd.cpp
    solver/conv/conv_direct_naive_conv_wrw.cpp

    solver/conv/conv_hip_implicit_gemm_bwd_v1r1.cpp
    solver/conv/conv_hip_implicit_gemm_bwd_v4r1_xdlops.cpp
    solver/conv/conv_hip_implicit_gemm_fwd_v4r1.cpp
    solver/conv/conv_hip_implicit_gemm_fwd_v4r4.cpp
    solver/conv/conv_hip_implicit_gemm_fwd_v4r4_xdlops.cpp
    solver/conv/conv_hip_implicit_gemm_fwd_v4r4_xdlops_padded_gemm.cpp
    solver/conv/conv_hip_implicit_gemm_fwd_v4r5_xdlops.cpp
    solver/conv/conv_hip_implicit_gemm_grouped_fwd_xdlops.cpp
    solver/conv/conv_hip_implicit_gemm_grouped_bwd_xdlops.cpp
    solver/conv/conv_hip_implicit_gemm_grouped_wrw_xdlops.cpp
    solver/ck_impl_lib_loader.cpp
    solver/conv/conv_hip_implicit_gemm_3d_grouped_fwd_xdlops.cpp
    solver/conv/conv_hip_implicit_gemm_3d_grouped_wrw_xdlops.cpp
    solver/conv/conv_hip_implicit_gemm_3d_grouped_bwd_xdlops.cpp
    solver/conv/conv_hip_implicit_gemm_nonxdlops_common.cpp
    solver/conv/conv_hip_implicit_gemm_wrw_v4r4.cpp
    solver/conv/conv_hip_implicit_gemm_wrw_v4r4_xdlops.cpp
    solver/conv/conv_hip_implicit_gemm_wrw_v4r4_xdlops_padded_gemm.cpp
    solver/conv/conv_MP_bidirectional_winograd.cpp
    solver/conv/conv_mlir_igemm_bwd.cpp
    solver/conv/conv_mlir_igemm_bwd_xdlops.cpp
    solver/conv/conv_mlir_igemm_fwd.cpp
    solver/conv/conv_mlir_igemm_fwd_xdlops.cpp
    solver/conv/conv_mlir_igemm_wrw.cpp
    solver/conv/conv_mlir_igemm_wrw_xdlops.cpp
    solver/conv/conv_multipass_wino3x3WrW.cpp
    solver/conv/conv_hip_dir2D_bwdWrW_53.cpp
    solver/conv/conv_hip_dir2D11x11.cpp
    solver/conv/conv_hip_dir2Dfwd.cpp
    solver/conv/conv_hip_dir2Dfwd_exhaustive_search.cpp
    solver/conv/conv_wino_fury_RxS.cpp
    solver/conv/conv_wino_rage_RxS.cpp
    solver/conv/conv_winoRxS.cpp
    solver/conv/fft.cpp
    solver/conv/gemm.cpp
    solver/conv/gemm_bwd.cpp
    solver/conv/gemm_common.cpp
    solver/conv/gemm_wrw.cpp
    solver/conv/conv_ck_grouped_conv_fwd.cpp
    solver/conv/conv_3d_depthwise_fwd.cpp
    solver/conv_asm_1x1u_bias_activ_fused.cpp
    solver/conv_ck_igemm_grp_fwd_activ_fused.cpp
    solver/conv_ck_igemm_fwd_bias_activ_fused.cpp
    solver/conv_ck_igemm_grp_fwd_bias_activ_fused.cpp
    solver/conv_ck_igemm_fwd_bias_res_add_activ_fused.cpp
    solver/conv_hip_dir2Dfwd_fused.cpp
    solver/conv_winoRxS_fused.cpp
    solver/glu/backward_glu.cpp
    solver/glu/forward_glu.cpp
    solver/groupnorm/forward_groupnorm.cpp
    solver/getitem/backward_getitem.cpp
    solver/kthvalue/forward_kthvalue.cpp
    solver/layernorm/backward_layernorm.cpp
    solver/layernorm/backward_t5layernorm.cpp
    solver/layernorm/common_layernorm.cpp
    solver/layernorm/forward_addlayernorm.cpp
    solver/layernorm/forward_layernorm.cpp
    solver/layernorm/forward_t5layernorm.cpp
    solver/mha/mha_solver_backward.cpp
    solver/mha/mha_solver_forward.cpp
    solver/multimarginloss/forward_multimarginloss.cpp
    solver/pooling/forward2d.cpp
    solver/pooling/forwardNaive.cpp
    solver/pooling/forwardNd.cpp
    solver/pooling/backward2d.cpp
    solver/pooling/backwardNd.cpp
    solver/pooling/performanceConfig2d.cpp
    solver/pooling/performanceConfigNd.cpp
    solver/prelu/backward_prelu_multi_weights.cpp
    solver/prelu/backward_prelu_single_weight.cpp
    solver/prelu/utils.cpp
    solver/reduce/forward_argmax.cpp
    solver/reduce/forward_argmin.cpp
    solver/reduce/forward_max.cpp
    solver/reduce/forward_min.cpp
    solver/reduce/forward_prod.cpp
    solver/reduce/forward_sum.cpp
    solver/rope/backward_rope.cpp
    solver/rope/forward_rope.cpp
    solver/softmarginloss/backward_softmarginloss.cpp
    solver/softmarginloss/forward_softmarginloss.cpp
    solver/softmax/attn_softmax.cpp
    solver/softmax/softmax.cpp
    solver/softmax/softmax_noncontiguous.cpp
    solver/tensorOp/Op1dTensorGeneric.cpp
    solver/tensorOp/Op2dTensorGeneric.cpp
    solver/tensorOp/Op2dTensorLite.cpp
    solver/tensorOp/Op2dTensorSquash.cpp
    solver/tensorOp/Op3dTensorGeneric.cpp
    solver/tensorOp/Op4dTensorGeneric.cpp
    solver/tensorOp/Op4dTensorLite.cpp
    solver/tensorOp/Op5dTensorGeneric.cpp
    solver/tensorOp/OpTensorFwdBias.cpp
    solver/tensorOp/OpTensorLeadingOnes.cpp
    subbuffers.cpp
    sysinfo_utils.cpp
    t5layernorm_api.cpp
    target_properties.cpp
    temp_file.cpp
    tensor.cpp
    tensorOp/problem_description.cpp
    tensor_api.cpp
    transformers_adam_w_api.cpp
    seq_tensor.cpp
    unique_path.cpp
)

if(MIOPEN_ENABLE_AI_KERNEL_TUNING OR MIOPEN_ENABLE_AI_IMMED_MODE_FALLBACK)
    list(APPEND MIOpen_Source conv/heuristics/ai_heuristics.cpp)
    list(APPEND MIOpen_Source conv/heuristics/metadata_nd.cpp)
    list(APPEND MIOpen_Source conv/heuristics/ai_candidate_selection.cpp)
    list(APPEND MIOpen_Source conv/heuristics/ai_conv_nd_kernel_tuning_utils.cpp)
    list(APPEND MIOpen_Source anyramdb.cpp)
endif()

if(MIOPEN_ENABLE_AI_IMMED_MODE_FALLBACK)
    list(APPEND MIOpen_Source
        conv/heuristics/lgbm_pick.cpp
        conv/heuristics/lgbm_metadata.cpp
        conv/heuristics/lgbm_forest.cpp)
    # The rank model ships as a compact binary asset (kernels/lgbm_rank.bin,
    # installed with the other model assets below) and is read at runtime by
    # lgbm_forest.cpp -- no generated C, no text/JSON parse.

    # Perf-config picker: one LightGBM lambdarank model PER tuneable solver, all
    # packed into a single binary bundle (kernels/lgbm_pcfg.bin, installed with
    # the other model assets below) and read at runtime by the pcfg metadata
    # loader. See lgbm_binary.hpp and script/convert_lgbm_binary.py.
    list(APPEND MIOpen_Source
        conv/heuristics/lgbm_pcfg_pick.cpp
        conv/heuristics/lgbm_pcfg_metadata.cpp)
endif()

list(APPEND MIOpen_Source tmp_dir.cpp binary_cache.cpp md5.cpp)
if(MIOPEN_ENABLE_SQLITE)
    list(APPEND MIOpen_Source sqlite_db.cpp)
endif()

list(APPEND MIOpen_Source solver/conv/conv_hipconv.cpp)

if(MIOPEN_ENABLE_SQLITE AND MIOPEN_ENABLE_SQLITE_KERN_CACHE)
    list(APPEND MIOpen_Source kern_db.cpp bz2.cpp)
endif()

if( MIOPEN_BACKEND STREQUAL "HIPOC" OR MIOPEN_BACKEND STREQUAL "HIP" OR MIOPEN_BACKEND STREQUAL "HIPNOGPU")
    include(${PROJECT_SOURCE_DIR}/cmake/CopyExternalHeader.cmake)
    find_path(ROCRAND_INCLUDE_DIR "rocrand/rocrand_xorwow.h")
    if(ROCRAND_INCLUDE_DIR)
        message(STATUS "Found rocrand headers at: ${ROCRAND_INCLUDE_DIR}")
        set(ROCRAND_XORWOW_INLINED_PATH ${PROJECT_BINARY_DIR}/kernels/rocrand_xorwow_inlined.h)
        copy_external_header(
            TARGET inline_rocrand_header
            SOURCE_HEADER ${ROCRAND_INCLUDE_DIR}/rocrand/rocrand_xorwow.h
            ROOT_INCLUDE_DIR ${ROCRAND_INCLUDE_DIR}
            OUTPUT_PATH ${ROCRAND_XORWOW_INLINED_PATH}
            COMMENT "Inlining rocrand_xorwow.h with all dependencies as C++ source"
        )
    else()
        message(WARNING "rocrand headers not found - rocrand_xorwow.h will not be inlined")
    endif()

    file(GLOB_RECURSE STATIC_COMPOSABLE_KERNEL_INCLUDE "kernels/static_composable_kernel/include/*/*.hpp")
    file(GLOB_RECURSE STATIC_COMPOSABLE_KERNEL_SOURCE "kernels/static_composable_kernel/src/*/*.cpp")
    file(GLOB_RECURSE COMPOSABLE_KERNEL_INCLUDE "legacy_composable_kernel/composable_kernel/include/*.hpp")
    file(GLOB_RECURSE COMPOSABLE_KERNEL_SOURCE "legacy_composable_kernel/composable_kernel/src/*.cpp")
    file(GLOB_RECURSE COMPOSABLE_KERNEL_DYNAMIC_ASM_SOURCE "kernels/dynamic_igemm/*.s")
    if(_MIOPEN_GFX115X_ONLY)
        file(GLOB_RECURSE COMPOSABLE_KERNEL_DYNAMIC_ASM_MFMA
            "kernels/dynamic_igemm/igemm_gtc_bwd/*.s"
            "kernels/dynamic_igemm/igemm_gtc_bwd_fp16/*.s"
            "kernels/dynamic_igemm/igemm_gtc_fwd/*.s"
            "kernels/dynamic_igemm/igemm_gtc_fwd_fp16/*.s"
            "kernels/dynamic_igemm/igemm_gtc_wrw_fp16/*.s"
            "kernels/dynamic_igemm/igemm_gtc_xdlops_nhwc/*.s"
            "kernels/dynamic_igemm/igemm_gtc_xdlops_nhwc_gfx90a/*.s"
            "kernels/dynamic_igemm/igemm_gtc_xdlops_nhwc_gfx940/*.s"
            "kernels/dynamic_igemm/igemm_gtc_xdlops_nhwc_gfx950/*.s"
            "kernels/dynamic_igemm/igemm_wrw_gtc_gfx908/*.s"
        )
        if(COMPOSABLE_KERNEL_DYNAMIC_ASM_MFMA)
            list(REMOVE_ITEM COMPOSABLE_KERNEL_DYNAMIC_ASM_SOURCE ${COMPOSABLE_KERNEL_DYNAMIC_ASM_MFMA})
        endif()
        file(GLOB_RECURSE COMPOSABLE_KERNEL_DYNAMIC_ASM_OTHER_ARCH
            "kernels/dynamic_igemm/igemm_gtc_nchwc_gfx1030/*.s"
            "kernels/dynamic_igemm/igemm_v4r1_dynamic.s"
            "kernels/dynamic_igemm/igemm_v4r1_wrw_dynamic.s"
            "kernels/dynamic_igemm/igemm_bwd_gtc_dynamic.s"
        )
        if(COMPOSABLE_KERNEL_DYNAMIC_ASM_OTHER_ARCH)
            list(REMOVE_ITEM COMPOSABLE_KERNEL_DYNAMIC_ASM_SOURCE ${COMPOSABLE_KERNEL_DYNAMIC_ASM_OTHER_ARCH})
        endif()
    endif()
    file(GLOB_RECURSE COMPOSABLE_KERNEL_DYNAMIC_ASM_INCLUDE "kernels/dynamic_igemm/*.inc")
    file(GLOB_RECURSE COMPOSABLE_KERNEL_DYNAMIC_CPP_SOURCE "kernels/dynamic_igemm/*.cpp")
    file(GLOB_RECURSE GPU_REFERENCE_KERNEL_HIP "kernels/gpu_reference_kernel/*.cpp")
    file(GLOB_RECURSE GPU_REFERENCE_KERNEL_ASM "kernels/gpu_reference_kernel/*.s")
    file(GLOB_RECURSE GPU_BATCHED_TRANSPOSE_KERNEL_HIP "kernels/gpu_batched_transpose_kernel/*.cpp")
    file(GLOB_RECURSE GPU_GENERAL_TENSOR_REORDER_KERNEL_HIP_INCLUDE "kernels/gpu_general_tensor_reorder_kernel/*.hpp")
    file(GLOB_RECURSE GPU_GENERAL_TENSOR_REORDER_KERNEL_HIP_SOURCE "kernels/gpu_general_tensor_reorder_kernel/*.cpp")

    if(NOT _MIOPEN_GFX115X_ONLY)
        set(_MIOPEN_LEGACY_WINOGRAD_INCLUDES
            kernels/Conv_Winograd_v13_3_12_fp16dot_stride1.inc
            kernels/Conv_Winograd_v13_3_12_fp16dot_stride2_dec.inc
            kernels/Conv_Winograd_v13_3_12_fp16dot_stride2_dil.inc
            kernels/Conv_Winograd_v14_3_3_fp16dot_stride1.inc
            kernels/Conv_Winograd_v14_3_3_fp16dot_stride2_dec.inc
            kernels/Conv_Winograd_v14_3_3_fp16dot_stride2_dil.inc)
        set(_MIOPEN_GFX9_WINOGRAD_INCLUDES
            kernels/Conv_Winograd_v21_1_3_gfx9_fp16_dot2_edc_f2x3_dilation2.inc
            kernels/Conv_Winograd_v21_1_3_gfx9_fp16_dot2_edc_f2x3_stride1.inc
            kernels/Conv_Winograd_v21_1_3_gfx9_fp16_dot2_edc_f2x3_stride2.inc
            kernels/Conv_Winograd_v21_1_3_gfx9_fp16_dot2_edc_f3x2_stride1.inc
            kernels/Conv_Winograd_v21_1_3_gfx9_fp32_f2x3_dilation2.inc
            kernels/Conv_Winograd_v21_1_3_gfx9_fp32_f2x3_stride1.inc
            kernels/Conv_Winograd_v21_1_3_gfx9_fp32_f2x3_stride2.inc
            kernels/Conv_Winograd_v21_1_3_gfx9_fp32_f3x2_stride1.inc
            kernels/Conv_Winograd_v21_1_3_metadata.inc)
        set(_MIOPEN_LEGACY_ASM_KERNELS
            kernels/conv3x3.s
            kernels/conv1x1u.s
            kernels/conv1x1u_stride2.s
            kernels/conv1x1u_bias_activ.s
            kernels/conv3x3wrw.s
            kernels/conv1x1wrw.s
            kernels/conv5x10u2v2f1.s
            kernels/conv5x10u2v2b1.s
            kernels/conv7x7c3h224w224k64u2v2p3q3f1.s)
        set(_MIOPEN_LEGACY_WINOGRAD_KERNELS
            kernels/Conv_Winograd_v13_3_12_fp16dot_stride1.s
            kernels/Conv_Winograd_v13_3_12_fp16dot_stride2_dec.s
            kernels/Conv_Winograd_v13_3_12_fp16dot_stride2_dil.s
            kernels/Conv_Winograd_v14_3_3_fp16dot_stride1.s
            kernels/Conv_Winograd_v14_3_3_fp16dot_stride2_dec.s
            kernels/Conv_Winograd_v14_3_3_fp16dot_stride2_dil.s
            kernels/Conv_Winograd_v16_5_0_stride1.s
            kernels/conv_3x3_wheel_alpha_v9_0_15_stride_2_dil.s
            kernels/conv_3x3_wheel_alpha_v9_0_15_stride_2_dec.s
            kernels/conv_3x3_wheel_alpha_v9_0_15.s
            kernels/conv_3x3_wheel_alpha_v7_0_3b.s
            kernels/Conv_Winograd_v21_1_3_fp16_dot2_f2x3_dilation2.s
            kernels/Conv_Winograd_v21_1_3_fp16_dot2_f2x3_stride1.s
            kernels/Conv_Winograd_v21_1_3_fp16_dot2_f2x3_stride2.s
            kernels/Conv_Winograd_v21_1_3_fp16_dot2_f3x2_stride1.s
            kernels/Conv_Winograd_v21_1_3_fp32_f2x3_dilation2.s
            kernels/Conv_Winograd_v21_1_3_fp32_f2x3_stride1.s
            kernels/Conv_Winograd_v21_1_3_fp32_f2x3_stride2.s
            kernels/Conv_Winograd_v21_1_3_fp32_f3x2_stride1.s)
    endif()

    set(MIOPEN_KERNEL_INCLUDES
        ${STATIC_COMPOSABLE_KERNEL_INCLUDE}
        ${COMPOSABLE_KERNEL_INCLUDE}
        ${COMPOSABLE_KERNEL_DYNAMIC_ASM_INCLUDE}
        ${GPU_GENERAL_TENSOR_REORDER_KERNEL_HIP_INCLUDE}
        kernels/vector_types.hpp
        kernels/static_unroll.hpp
        kernels/MIOpenRNNBiasReduction.hpp
        kernels/activation_functions.hpp
        kernels/batchnorm_functions.hpp
        kernels/bnorm_spatial_activation_functions.hpp
        kernels/reduction_functions.hpp
        kernels/configuration.hpp
        kernels/default_configurations.hpp
        kernels/gpu_reference_kernel/naive_conv.hpp
        kernels/gpu_reference_kernel/fp8_kern_types.h
        ${_MIOPEN_LEGACY_WINOGRAD_INCLUDES}
        kernels/Conv_Winograd_v13_3_12_epilogue.inc
        kernels/Conv_Winograd_v13_3_12_prologue.inc
        kernels/Conv_Winograd_v16_5_0_epilogue.inc
        kernels/Conv_Winograd_v16_5_0_prologue.inc
        kernels/Conv_Winograd_v16_5_0_stride1.inc
        kernels/conv_3x3_wheel_alpha_v7_0_3b_epilogue.inc
        kernels/conv_3x3_wheel_alpha_v7_0_3b_prologue.inc
        kernels/conv_3x3_wheel_alpha_v7_0_3b.inc
        kernels/conv_3x3_wheel_alpha_v9_0_15_epilogue.inc
        kernels/conv_3x3_wheel_alpha_v9_0_15_prologue.inc
        kernels/conv_3x3_wheel_alpha_v9_0_15_gfx9_stride_2_dil.inc
        kernels/conv_3x3_wheel_alpha_v9_0_15_gfx9_stride_2_dec.inc
        kernels/conv_3x3_wheel_alpha_v9_0_15_gfx9.inc
        ${_MIOPEN_GFX9_WINOGRAD_INCLUDES}
        kernels/Conv_Winograd_v30_3_1_gfx94x_fp16_dot2_edc_f2x3_dilation2.inc
        kernels/Conv_Winograd_v30_3_1_gfx94x_fp16_dot2_edc_f2x3_stride1.inc
        kernels/Conv_Winograd_v30_3_1_gfx94x_fp16_dot2_edc_f2x3_stride2.inc
        kernels/Conv_Winograd_v30_3_1_gfx94x_fp32_f2x3_dilation2.inc
        kernels/Conv_Winograd_v30_3_1_gfx94x_fp32_f2x3_stride1.inc
        kernels/Conv_Winograd_v30_3_1_gfx94x_fp32_f2x3_stride2.inc
        kernels/Conv_Winograd_v30_3_1_gfx9_fp16_dot2_edc_f2x3_dilation2.inc
        kernels/Conv_Winograd_v30_3_1_gfx9_fp16_dot2_edc_f2x3_stride1.inc
        kernels/Conv_Winograd_v30_3_1_gfx9_fp16_dot2_edc_f2x3_stride2.inc
        kernels/Conv_Winograd_v30_3_1_gfx9_fp32_f2x3_dilation2.inc
        kernels/Conv_Winograd_v30_3_1_gfx9_fp32_f2x3_stride1.inc
        kernels/Conv_Winograd_v30_3_1_gfx9_fp32_f2x3_stride2.inc
        kernels/Conv_Winograd_v30_3_1_gfx10_fp16_dot2_f2x3_dilation2.inc
        kernels/Conv_Winograd_v30_3_1_gfx10_fp16_dot2_f2x3_stride1.inc
        kernels/Conv_Winograd_v30_3_1_gfx10_fp16_dot2_f2x3_stride2.inc
        kernels/Conv_Winograd_v30_3_1_gfx10_fp32_f2x3_dilation2.inc
        kernels/Conv_Winograd_v30_3_1_gfx10_fp32_f2x3_stride1.inc
        kernels/Conv_Winograd_v30_3_1_gfx10_fp32_f2x3_stride2.inc
        kernels/Conv_Winograd_v30_3_1_gfx11_fp16_dot2_f2x3_dilation2.inc
        kernels/Conv_Winograd_v30_3_1_gfx11_fp16_dot2_f2x3_stride1.inc
        kernels/Conv_Winograd_v30_3_1_gfx11_fp16_dot2_f2x3_stride2.inc
        kernels/Conv_Winograd_v30_3_1_gfx11_fp32_f2x3_dilation2.inc
        kernels/Conv_Winograd_v30_3_1_gfx11_fp32_f2x3_stride1.inc
        kernels/Conv_Winograd_v30_3_1_gfx11_fp32_f2x3_stride2.inc
        kernels/Conv_Winograd_v30_3_1_gfx94x_fp16_dot2_edc_f3x2_dilation2.inc
        kernels/Conv_Winograd_v30_3_1_gfx94x_fp16_dot2_edc_f3x2_stride1.inc
        kernels/Conv_Winograd_v30_3_1_gfx94x_fp16_dot2_edc_f3x2_stride2.inc
        kernels/Conv_Winograd_v30_3_1_gfx94x_fp32_f3x2_dilation2.inc
        kernels/Conv_Winograd_v30_3_1_gfx94x_fp32_f3x2_stride1.inc
        kernels/Conv_Winograd_v30_3_1_gfx94x_fp32_f3x2_stride2.inc
        kernels/Conv_Winograd_v30_3_1_gfx9_fp16_dot2_edc_f3x2_dilation2.inc
        kernels/Conv_Winograd_v30_3_1_gfx9_fp16_dot2_edc_f3x2_stride1.inc
        kernels/Conv_Winograd_v30_3_1_gfx9_fp16_dot2_edc_f3x2_stride2.inc
        kernels/Conv_Winograd_v30_3_1_gfx9_fp32_f3x2_dilation2.inc
        kernels/Conv_Winograd_v30_3_1_gfx9_fp32_f3x2_stride1.inc
        kernels/Conv_Winograd_v30_3_1_gfx9_fp32_f3x2_stride2.inc
        kernels/Conv_Winograd_v30_3_1_gfx10_fp16_dot2_f3x2_dilation2.inc
        kernels/Conv_Winograd_v30_3_1_gfx10_fp16_dot2_f3x2_stride1.inc
        kernels/Conv_Winograd_v30_3_1_gfx10_fp16_dot2_f3x2_stride2.inc
        kernels/Conv_Winograd_v30_3_1_gfx10_fp32_f3x2_dilation2.inc
        kernels/Conv_Winograd_v30_3_1_gfx10_fp32_f3x2_stride1.inc
        kernels/Conv_Winograd_v30_3_1_gfx10_fp32_f3x2_stride2.inc
        kernels/Conv_Winograd_v30_3_1_gfx11_fp16_dot2_f3x2_dilation2.inc
        kernels/Conv_Winograd_v30_3_1_gfx11_fp16_dot2_f3x2_stride1.inc
        kernels/Conv_Winograd_v30_3_1_gfx11_fp16_dot2_f3x2_stride2.inc
        kernels/Conv_Winograd_v30_3_1_gfx11_fp32_f3x2_dilation2.inc
        kernels/Conv_Winograd_v30_3_1_gfx11_fp32_f3x2_stride1.inc
        kernels/Conv_Winograd_v30_3_1_gfx11_fp32_f3x2_stride2.inc
        kernels/Conv_Winograd_v30_3_1_metadata.inc
        kernels/Conv_Winograd_v40_6_0_gfx12_fp16_dot2_f2x3_dilation2.inc
        kernels/Conv_Winograd_v40_6_0_gfx12_fp16_dot2_f2x3_stride1.inc
        kernels/Conv_Winograd_v40_6_0_gfx12_fp16_dot2_f2x3_stride2.inc
        kernels/Conv_Winograd_v40_6_0_gfx12_fp16_dot2_f3x2_dilation2.inc
        kernels/Conv_Winograd_v40_6_0_gfx12_fp16_dot2_f3x2_stride1.inc
        kernels/Conv_Winograd_v40_6_0_gfx12_fp16_dot2_f3x2_stride2.inc
        kernels/Conv_Winograd_v40_6_0_gfx12_fp32_f2x3_dilation2.inc
        kernels/Conv_Winograd_v40_6_0_gfx12_fp32_f2x3_stride1.inc
        kernels/Conv_Winograd_v40_6_0_gfx12_fp32_f2x3_stride2.inc
        kernels/Conv_Winograd_v40_6_0_gfx12_fp32_f3x2_dilation2.inc
        kernels/Conv_Winograd_v40_6_0_gfx12_fp32_f3x2_stride1.inc
        kernels/Conv_Winograd_v40_6_0_gfx12_fp32_f3x2_stride2.inc
        kernels/Conv_Winograd_v40_6_0_metadata.inc
        kernels/MIOpenReduceCalculation.hpp
        kernels/MIOpenReduceExtreme.hpp
        kernels/bfloat16_dev.hpp
        kernels/fp8_dev.hpp
        kernels/block_reduce.hpp
        kernels/conv_common.inc
        kernels/conv_sizes.inc
        kernels/float_types.h
        kernels/pooling_functions.h
        kernels/gpr_alloc.inc
        kernels/hip_atomic.hpp
        kernels/hip_f8_impl.hpp
        kernels/hip_float8.hpp
        kernels/hip_math_ops.hpp
        kernels/inst_wrappers.inc
        kernels/miopen_cstdint.hpp
        kernels/miopen_initializer_list.hpp
        kernels/miopen_limits.hpp
        kernels/miopen_math.hpp
        kernels/miopen_rocrand.hpp
        ${ROCRAND_XORWOW_INLINED_PATH}
        kernels/miopen_type_traits.hpp
        kernels/miopen_utility.hpp
        kernels/miopen_warp_size.hpp
        kernels/neuron.inc
        kernels/radix.hpp
        kernels/rocm_version.inc
        kernels/stride_array.hpp
        kernels/tensor_view.hpp
        kernels/utilities.inc
        kernels/warp_reduce.hpp
        kernels/winograd/Conv_Winograd_Fury_v2_4_1_gfx11_1536vgprs_fp16_fp16acc_f2x3_c16_stride1.inc
        kernels/winograd/Conv_Winograd_Fury_v2_4_1_gfx11_1536vgprs_fp16_fp16acc_f2x3_c32_stride1.inc
        kernels/winograd/Conv_Winograd_Fury_v2_4_1_gfx11_1024vgprs_fp16_fp16acc_f2x3_c16_stride1.inc
        kernels/winograd/Conv_Winograd_Fury_v4_6_0_gfx12_1536vgprs_fp16_fp32acc_f2x3_c16_stride1.inc
        kernels/winograd/Conv_Winograd_Fury_v4_6_0_gfx12_1536vgprs_fp16_fp32acc_f2x3_c32_stride1.inc
        kernels/winograd/Conv_Winograd_Fury_v4_7_0_gfx117_1024vgprs_fp16_fp16acc_f2x3_c16_stride1.inc
        kernels/winograd/Conv_Winograd_Fury_v2_X_X_X_metadata.inc
        kernels/winograd/Conv_Winograd_Rage_v4_6_1_gfx12x_fp16_fp32acc_f2x3_stride1.inc
        kernels/winograd/Conv_Winograd_Rage_v4_6_1_gfx94x_gfx95x_fp16_fp32acc_f2x3_stride1.inc
        kernels/winograd/Conv_Winograd_Rage_v4_9_1_gfx12x_fp16_fp32acc_f2x3_stride1.inc
        kernels/winograd/Conv_Winograd_Rage_v4_11_0_gfx117x_fp16_fp32acc_f2x3_stride1.inc
        kernels/winograd/Conv_Winograd_Rage_v4_9_1_gfx94x_fp16_fp32acc_f2x3_stride1.inc
        kernels/winograd/Conv_Winograd_Rage_v4_9_1_gfx95x_fp16_fp32acc_f2x3_stride1.inc
        kernels/winograd/Conv_Winograd_Rage_v4_X_X_metadata.inc
        kernels/xform_bidirect_winograd_code.inc
        kernels/xform_data_filter.inc
        kernels/xform_kd_cov2.inc
        kernels/xform_metadata.inc
        )

    set(MIOPEN_KERNELS
        ${STATIC_COMPOSABLE_KERNEL_SOURCE}
        ${COMPOSABLE_KERNEL_SOURCE}
        ${COMPOSABLE_KERNEL_DYNAMIC_ASM_SOURCE}
        ${COMPOSABLE_KERNEL_DYNAMIC_CPP_SOURCE}
        ${GPU_REFERENCE_KERNEL_HIP}
        ${GPU_REFERENCE_KERNEL_ASM}
        ${GPU_BATCHED_TRANSPOSE_KERNEL_HIP}
        ${GPU_GENERAL_TENSOR_REORDER_KERNEL_HIP_SOURCE}
        kernels/miopen_conv2d_depthwise_fwd.cpp
        kernels/miopen_conv3d_depthwise_fwd.cpp
        kernels/MIOpenAdam.cpp
        kernels/MIOpenAddLayerNorm.cpp
        kernels/MIOpenCat.cpp
        kernels/MIOpenCheckNumerics.cpp
        kernels/MIOpenBatchNormActivBwdPerAct.cpp
        kernels/MIOpenBatchNormActivBwdSpatial.cpp
        kernels/MIOpenBatchNormActivFwdTrainPerAct.cpp
        kernels/MIOpenBatchNormActivFwdTrainSpatial.cpp
        kernels/MIOpenBatchNormFwdTrainSpatial.cpp
        kernels/MIOpenBatchNormFwdTrainPerAct.cpp
        kernels/MIOpenBatchNormFwdInferSpatial.cpp
        kernels/MIOpenBatchNormFwdInferPerAct.cpp
        kernels/MIOpenBatchNormBwdSpatial.cpp
        kernels/MIOpenBatchNormBwdPerAct.cpp
        kernels/MIOpenConvDirUniHip.cpp
        kernels/MIOpenConvDirBatchNormActivHip.cpp
        kernels/MIOpenGLU.cpp
        kernels/MIOpenGroupNorm.cpp
        kernels/MIOpenGetitem.cpp
        kernels/MIOpenKthvalue.cpp
        kernels/MIOpenLayerNorm.cpp
        kernels/MIOpenLRNBwd.cpp
        kernels/MIOpenLRNFwd.cpp
        kernels/MIOpenMultiMarginLoss.cpp
        kernels/MIOpenNeuron.cpp
        kernels/MIOpenPReLU.cpp
        kernels/MIOpenPooling.cpp
        kernels/MIOpenPoolingBwd.cpp
        kernels/MIOpenPoolingBwdND.cpp
        kernels/MIOpenPoolingForwardNaive.cpp
        kernels/MIOpenPoolingND.cpp

        kernels/MIOpenReduceCalculation.cpp
        kernels/MIOpenReduceExtreme.cpp
        kernels/MIOpenReduceSum.cpp
        kernels/MIOpenRoPE.cpp
        kernels/MIOpenSoftMarginLoss.cpp
        kernels/MIOpenSoftmax.cpp
        kernels/MIOpenSoftmaxAttn.cpp
        kernels/MIOpenSoftmaxNoncontiguous.cpp
        kernels/MIOpenSubSample.cpp
        kernels/MIOpenT5LayerNorm.cpp
        kernels/MIOpenUpSample.cpp
        kernels/MIOpenUtilKernels4.cpp
        kernels/MIOpenUtilKernels5.cpp
        kernels/MIOpenIm2d2Col.cpp
        kernels/MIOpenIm3d2Col.cpp
        kernels/MIOpenCol2Im2d.cpp
        kernels/MIOpenCol2Im3d.cpp
        kernels/MIOpenConvBwdWrW_LxG_P53Hip.cpp
        kernels/MIOpenGroupConvBwdWrW_LxG_P53Hip.cpp
        kernels/MIOpenConvFwd_LxL_11.cpp

        kernels/MIOpenConvFFT.cpp
        kernels/MIOpenRNNBiasReduction.cpp
        kernels/MIOpenRNNHiddenStateUpdate.cpp
        kernels/MIOpenRNNFusedInference.cpp
        kernels/bugzilla_34765_detect.s
        kernels/dummy_kernel.s
        ${_MIOPEN_LEGACY_ASM_KERNELS}
        kernels/xform_out.s
        kernels/MIOpenTensorKernelsHip.cpp
        kernels/MIOpenSubTensorOpWithScalarKernel.cpp
        kernels/MIOpenSubTensorOpWithSubTensorKernel.cpp
        kernels/MIOpenSubTensorOpWithCastTensorKernel.cpp
        kernels/MIOpenSubTensorOpWithTransformKernel.cpp
        ${_MIOPEN_LEGACY_WINOGRAD_KERNELS}
        kernels/Conv_Winograd_v30_3_1_fp16_dot2_f2x3_dilation2.s
        kernels/Conv_Winograd_v30_3_1_fp16_dot2_f2x3_stride1.s
        kernels/Conv_Winograd_v30_3_1_fp16_dot2_f2x3_stride2.s
        kernels/Conv_Winograd_v30_3_1_fp32_f2x3_dilation2.s
        kernels/Conv_Winograd_v30_3_1_fp32_f2x3_stride1.s
        kernels/Conv_Winograd_v30_3_1_fp32_f2x3_stride2.s
        kernels/Conv_Winograd_v30_3_1_fp16_dot2_f3x2_dilation2.s
        kernels/Conv_Winograd_v30_3_1_fp16_dot2_f3x2_stride1.s
        kernels/Conv_Winograd_v30_3_1_fp16_dot2_f3x2_stride2.s
        kernels/Conv_Winograd_v30_3_1_fp32_f3x2_dilation2.s
        kernels/Conv_Winograd_v30_3_1_fp32_f3x2_stride1.s
        kernels/Conv_Winograd_v30_3_1_fp32_f3x2_stride2.s
        kernels/Conv_Winograd_v40_6_0_fp16_dot2_f2x3_dilation2.s
        kernels/Conv_Winograd_v40_6_0_fp16_dot2_f2x3_stride1.s
        kernels/Conv_Winograd_v40_6_0_fp16_dot2_f2x3_stride2.s
        kernels/Conv_Winograd_v40_6_0_fp16_dot2_f3x2_dilation2.s
        kernels/Conv_Winograd_v40_6_0_fp16_dot2_f3x2_stride1.s
        kernels/Conv_Winograd_v40_6_0_fp16_dot2_f3x2_stride2.s
        kernels/Conv_Winograd_v40_6_0_fp32_f2x3_dilation2.s
        kernels/Conv_Winograd_v40_6_0_fp32_f2x3_stride1.s
        kernels/Conv_Winograd_v40_6_0_fp32_f2x3_stride2.s
        kernels/Conv_Winograd_v40_6_0_fp32_f3x2_dilation2.s
        kernels/Conv_Winograd_v40_6_0_fp32_f3x2_stride1.s
        kernels/Conv_Winograd_v40_6_0_fp32_f3x2_stride2.s
        kernels/MIOpenBatchNormActivInfer.cpp
        kernels/MIOpenCTCLoss.cpp
        kernels/MIOpenDropoutHIP.cpp
        kernels/winograd/Conv_Winograd_Fury_v2_4_1_fp16_fp16acc_f2x3_c16_stride1.s
        kernels/winograd/Conv_Winograd_Fury_v2_4_1_fp16_fp16acc_f2x3_c32_stride1.s
        kernels/winograd/Conv_Winograd_Fury_v4_6_0_fp16_fp32acc_f2x3_c16_stride1.s
        kernels/winograd/Conv_Winograd_Fury_v4_6_0_fp16_fp32acc_f2x3_c32_stride1.s
        kernels/winograd/Conv_Winograd_Fury_v4_7_0_fp16_fp16acc_f2x3_c16_stride1.s
        kernels/winograd/Conv_Winograd_Rage_v4_6_1_fp16_fp32acc_f2x3_stride1.s
        kernels/winograd/Conv_Winograd_Rage_v4_9_1_fp16_fp32acc_f2x3_stride1.s
        kernels/winograd/Conv_Winograd_Rage_v4_11_0_fp16_fp32acc_f2x3_stride1.s
        kernels/xform_data.s
        kernels/xform_filter.s
        kernels/xform_bidirect_winograd_data.s
        kernels/xform_bidirect_winograd_filter.s
        kernels/xform_bidirect_winograd_out.s
        kernels/UniversalTranspose.cpp)

        if(_MIOPEN_GFX115X_ONLY)
           list(FILTER MIOPEN_KERNEL_INCLUDES EXCLUDE REGEX
               "Conv_Winograd_v30_3_1_(gfx9|gfx94x|gfx10)_|Conv_Winograd_v40_6_0|Conv_Winograd_Fury_v4_|Conv_Winograd_Rage_|conv_3x3_wheel_alpha_[a-z0-9_]*gfx9")
           list(FILTER MIOPEN_KERNELS EXCLUDE REGEX
               "Conv_Winograd_v40_6_0|Conv_Winograd_Fury_v4_|Conv_Winograd_Rage_")
        endif()

    # Kernels in development lists.
    # Should be ALWAYS empty in develop branch (at the time of PR merge)
    # Intention: to speed up kernel development rebuild time
    set(MIOPEN_DEVELOPMENT_KERNELS)

    # Only referenced by MIOPEN_DEVELOPMENT_KERNELS
    set(MIOPEN_DEVELOPMENT_KERNEL_INCLUDES)

    LIST(LENGTH MIOPEN_DEVELOPMENT_KERNELS MIOPEN_DEVELOPMENT_KERNELS_COUNT)
    LIST(LENGTH MIOPEN_DEVELOPMENT_KERNEL_INCLUDES MIOPEN_DEVELOPMENT_KERNEL_INCLUDES_COUNT)

    add_kernels("kernel.cpp" "MIOPEN_KERNEL_" "" "${MIOPEN_KERNELS}")
    add_kernels("kernel_includes.cpp" "MIOPEN_KERNEL_" "_INCLUDE" "${MIOPEN_KERNEL_INCLUDES}")

    if(${MIOPEN_DEVELOPMENT_KERNELS_COUNT})
        add_kernels("kernel.cpp" "MIOPEN_KERNEL_" "" "${MIOPEN_DEVELOPMENT_KERNELS}")
    endif()

    if(${MIOPEN_DEVELOPMENT_KERNEL_INCLUDES_COUNT})
        add_kernels("kernel_includes.cpp" "MIOPEN_KERNEL_" "_INCLUDE" "${MIOPEN_DEVELOPMENT_KERNEL_INCLUDES}")
    endif()

    configure_file(db_path.cpp.in ${PROJECT_BINARY_DIR}/db_path.cpp)
    list(APPEND MIOpen_Source
        activ.cpp
        adam.cpp
        addlayernorm.cpp
        cat.cpp
        groupnorm.cpp
        getitem.cpp
        glu.cpp
        kernel_cache.cpp
        kthvalue.cpp
        layernorm.cpp
        lrn.cpp
        mlo_dir_conv.cpp
        multimarginloss.cpp
        hip/activ_ocl.cpp
        hip/batchnormocl.cpp
        hip/convolutionocl.cpp
        hip/dropoutocl.cpp
        hip/fusionopbiasbnactivocl.cpp
        hip/fusionopconvocl.cpp
        hip/gcn_asm_utils.cpp
        hip/hip_build_utils.cpp
        hip/lrn_ocl.cpp
        hip/mloNorm.cpp
        hip/rnnocl.cpp
        hip/utilocl.cpp
        hip/batched_transpose_sol.cpp
        hip/general_tensor_reorder_sol.cpp
        pooling.cpp
        t5layernorm.cpp
        prelu.cpp
        reducecalculation.cpp
        reduceextreme.cpp
        rope.cpp
        softmarginloss.cpp
        transformers_adam_w.cpp
        ${PROJECT_BINARY_DIR}/db_path.cpp
        )

    list(INSERT MIOpen_Source 0
        ${PROJECT_BINARY_DIR}/kernel.cpp
        ${PROJECT_BINARY_DIR}/kernel_includes.cpp
        )
endif()

if(MIOPEN_USE_ROCBLAS OR MIOPEN_USE_HIPBLASLT)
    list(APPEND MIOpen_Source
        gemm_v2.cpp
    )
endif()

if( MIOPEN_BACKEND STREQUAL "HIPOC" OR MIOPEN_BACKEND STREQUAL "HIP")
    list(APPEND MIOpen_Source
        hip/hiperrors.cpp
        hip/handlehip.cpp
        hipoc/hipoc_kernel.cpp
        hipoc/hipoc_program.cpp
        )
endif()

if( MIOPEN_BACKEND STREQUAL "HIPNOGPU")
    list(APPEND MIOpen_Source
        hip/hiperrors.cpp
        nogpu/handle.cpp
        hipoc/hipoc_kernel.cpp
        hipoc/hipoc_program.cpp
        )
endif()

if( MIOPEN_BACKEND STREQUAL "HIPOC" OR MIOPEN_BACKEND STREQUAL "HIP" OR MIOPEN_BACKEND STREQUAL "HIPNOGPU")
    set(KERNELS_SRC_BATCH_FACTOR 50 CACHE STRING "Amount of kernel source files to inline to a single object file.")
    set(KERNELS_BATCH_ID 0)

    # Batch kernel sources into grouped object files to reduce object count.
    function(inline_kernels_src BATCH_FACTOR KERNELS KERNEL_INCLUDES EXTRA_OPTIONS MESSAGE_SUFFIX)
        set(KERNELS_BATCH)
        set(KERNELS_BATCH_SIZE 0)
        set(PROCESSED 0)
        list(LENGTH KERNELS KERNELS_NUMBER)

        foreach(KERNEL ${KERNELS})
            list(APPEND KERNELS_BATCH ${KERNEL})
            list(LENGTH KERNELS_BATCH KERNELS_BATCH_SIZE)
            math(EXPR PROCESSED "1+${PROCESSED}")
            if((KERNELS_BATCH_SIZE EQUAL ${BATCH_FACTOR}) OR (PROCESSED EQUAL KERNELS_NUMBER))
                set(KERNEL_SRC_HPP_FILENAME batch_${KERNELS_BATCH_ID}.cpp.hpp)
                set(KERNEL_SRC_HPP_PATH ${PROJECT_BINARY_DIR}/inlined_kernels/${KERNEL_SRC_HPP_FILENAME})
                set(KERNEL_SRC_CPP_PATH ${PROJECT_BINARY_DIR}/inlined_kernels/batch_${KERNELS_BATCH_ID}.cpp)
                set(KERNEL_SRC_ASM_PATH ${PROJECT_BINARY_DIR}/inlined_kernels/batch_${KERNELS_BATCH_ID}.S)
                set(KERNEL_SRC_BIN_PATH ${PROJECT_BINARY_DIR}/inlined_kernels/batch_${KERNELS_BATCH_ID}.bin)

                # Generate response file for this batch to avoid command line length limits
                set(KERNEL_RESPONSE_FILE ${PROJECT_BINARY_DIR}/inlined_kernels/batch_${KERNELS_BATCH_ID}_files.txt)
                file(WRITE ${KERNEL_RESPONSE_FILE} "")
                foreach(kernel_file ${KERNELS_BATCH})
                    file(APPEND ${KERNEL_RESPONSE_FILE} "${kernel_file}\n")
                endforeach()

                if(MIOPEN_INCBIN)
                    add_custom_command(
                        OUTPUT ${KERNEL_SRC_HPP_PATH} ${KERNEL_SRC_ASM_PATH} ${KERNEL_SRC_BIN_PATH}
                        WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
                        DEPENDS addkernels ${KERNELS_BATCH} ${KERNEL_INCLUDES} ${KERNEL_RESPONSE_FILE}
                        COMMAND $<TARGET_FILE:addkernels> -asm ${KERNEL_SRC_ASM_PATH} ${KERNEL_SRC_BIN_PATH} -target ${KERNEL_SRC_HPP_PATH} -extern ${EXTRA_OPTIONS} @${KERNEL_RESPONSE_FILE}
                        COMMENT "Inlining kernels batch #${KERNELS_BATCH_ID}${MESSAGE_SUFFIX}"
                        )
                    list(APPEND MIOpen_Source ${KERNEL_SRC_HPP_PATH} ${KERNEL_SRC_ASM_PATH})
                else()
                    add_custom_command(
                        OUTPUT ${KERNEL_SRC_HPP_PATH}
                        WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
                        DEPENDS addkernels ${KERNELS_BATCH} ${KERNEL_INCLUDES} ${KERNEL_RESPONSE_FILE}
                        COMMAND $<TARGET_FILE:addkernels> -target ${KERNEL_SRC_HPP_PATH} -extern ${EXTRA_OPTIONS} @${KERNEL_RESPONSE_FILE}
                        COMMENT "Inlining kernels batch #${KERNELS_BATCH_ID}${MESSAGE_SUFFIX}"
                        )
                    configure_file(kernels/kernels_batch.cpp.in ${KERNEL_SRC_CPP_PATH})
                    list(APPEND MIOpen_Source ${KERNEL_SRC_CPP_PATH} ${KERNEL_SRC_HPP_PATH})
                endif()

                set(KERNELS_BATCH)
                math(EXPR KERNELS_BATCH_ID "1+${KERNELS_BATCH_ID}")
            endif()
        endforeach()

        set(KERNELS_BATCH_ID ${KERNELS_BATCH_ID} PARENT_SCOPE)
        set(MIOpen_Source ${MIOpen_Source} PARENT_SCOPE)
    endfunction()

    inline_kernels_src(${KERNELS_SRC_BATCH_FACTOR} "${MIOPEN_KERNELS}" "${MIOPEN_KERNEL_INCLUDES}" "" "")
    inline_kernels_src(${KERNELS_SRC_BATCH_FACTOR} "${MIOPEN_KERNEL_INCLUDES}" "" "-no-recurse;-mark-includes" " (includes)")

    set(MIOPEN_DEVELOPMENT_KERNELS_DEPS ${MIOPEN_KERNEL_INCLUDES})
    list(APPEND MIOPEN_DEVELOPMENT_KERNELS_DEPS ${MIOPEN_DEVELOPMENT_KERNEL_INCLUDES})

    if(${MIOPEN_DEVELOPMENT_KERNELS_COUNT})
        inline_kernels_src(${KERNELS_SRC_BATCH_FACTOR} "${MIOPEN_DEVELOPMENT_KERNELS}" "${MIOPEN_DEVELOPMENT_KERNELS_DEPS}" "" " (dev kernels)")
    endif()

    if(${MIOPEN_DEVELOPMENT_KERNEL_INCLUDES_COUNT})
        inline_kernels_src(${KERNELS_SRC_BATCH_FACTOR} "${MIOPEN_DEVELOPMENT_KERNEL_INCLUDES}" "" "-no-recurse;-mark-includes" " (dev includes)")
    endif()

endif()

if(MIOPEN_USE_COMGR)
    list(APPEND MIOpen_Source comgr.cpp)
endif()

if(MIOPEN_USE_MLIR)
    list(APPEND MIOpen_Source
        conv/invokers/mlir_impl_gemm.cpp
        mlir_build.cpp
        solver/conv/mlir_common.cpp
        )
endif()

# Public/private library split (RFC 0001), gated by MIOPEN_ENABLE_HIPDNN_WRAPPER.
# When ON, the implementation is built as the private library MIOpen_private
# (libMIOpen_private.so) and the public-facing MIOpen target (libMIOpen.so) is a
# thin wrapper that forwards each public C entry point to its renamed _impl
# counterpart in MIOpen_private. When OFF (the default), _MIOPEN_IMPL_TARGET is
# MIOpen and a single libMIOpen.so is produced exactly as before the split, so
# the flag-off build is byte-equivalent to the pre-wrapper baseline.
if(MIOPEN_ENABLE_HIPDNN_WRAPPER)
    set(_MIOPEN_IMPL_TARGET MIOpen_private)
    set(_MIOPEN_INSTALL_TARGETS MIOpen MIOpen_private)
else()
    set(_MIOPEN_IMPL_TARGET MIOpen)
    set(_MIOPEN_INSTALL_TARGETS MIOpen)
endif()

# build library (implementation; the private library when the wrapper is enabled)
if(MIOPEN_ENABLE_SQLITE)
    add_library( ${_MIOPEN_IMPL_TARGET}
        ${MIOpen_Source}
        $<TARGET_OBJECTS:sqlite_memvfs>
        )
else()
    add_library( ${_MIOPEN_IMPL_TARGET}
        ${MIOpen_Source}
        )
endif()

miopen_embed_version_resource(${_MIOPEN_IMPL_TARGET} "MIOpen Library" "${_MIOPEN_IMPL_TARGET}")

if(MIOPEN_ENABLE_HIPDNN_WRAPPER)
    # Rename the private library's C entry points to their _impl form by
    # force-including the redefinition header into every private source. The
    # header is pure preprocessor #defines and is guarded by
    # MIOPEN_BUILDING_PRIVATE, so the MIOpen source tree stays untouched. The
    # option is restricted to CXX and the path is quoted, so neither a checkout
    # path containing a space nor the generated .S sources added under
    # MIOPEN_INCBIN can be handed a C++ header. clang-cl takes /FI and ignores
    # -include with only a warning, which would leave the _impl names unrenamed.
    #
    # Code built against the private library's internals that calls a renamed
    # entry point needs the same rename, or it would reference a plain name that
    # only the public wrapper defines. The CK grouped-convolution plugins
    # (src/ck_impl) do, through implicitgemm_ck_util_common.hpp.
    function(miopen_apply_private_rename TARGET)
        target_compile_definitions(${TARGET} PRIVATE MIOPEN_BUILDING_PRIVATE)
        if(CMAKE_CXX_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC")
            set(_miopen_force_include "/FI")
        else()
            set(_miopen_force_include "-include")
        endif()
        target_compile_options(${TARGET} PRIVATE
            "$<$<COMPILE_LANGUAGE:CXX>:SHELL:${_miopen_force_include} \"${PROJECT_SOURCE_DIR}/src/private/miopen_private_rename.h\">")
    endfunction()
    miopen_apply_private_rename(${_MIOPEN_IMPL_TARGET})

    target_sources(${_MIOPEN_IMPL_TARGET} PRIVATE
        ${PROJECT_SOURCE_DIR}/src/private_accessors.cpp)

    # Public wrapper library. src/private/wrapper_passthrough.cpp (generated from
    # <miopen/miopen.h> and <miopen/miopen_internal.h> by
    # script/generate_wrapper_sources.py) and src/private/wrapper.cpp (the stubs
    # that do more than pass a call through) define an extern "C" stub for every
    # MIOPEN_EXPORT entry point in those headers, each routing through
    # src/private/routing.cpp to either hipDNN or its renamed _impl symbol in
    # MIOpen_private. PUBLIC linkage propagates the implementation's include
    # directories and link interface to consumers of the wrapper, so existing
    # consumers (driver, tests) that link MIOpen keep resolving
    # MIOpen's internal C++ symbols against libMIOpen_private.so.
    add_library(MIOpen
        ${PROJECT_SOURCE_DIR}/src/private/wrapper.cpp
        ${PROJECT_SOURCE_DIR}/src/private/wrapper_passthrough.cpp
        ${PROJECT_SOURCE_DIR}/src/private/routing.cpp)
    target_link_libraries(MIOpen PUBLIC ${_MIOPEN_IMPL_TARGET})
    miopen_embed_version_resource(MIOpen "MIOpen Public Wrapper" MIOpen)

    # The hipDNN side of the seam. hipdnn_frontend_dynamic is the header-only
    # frontend configured to dlopen the backend at first use, so libMIOpen.so
    # carries no DT_NEEDED entry for libhipdnn_backend.so and a machine without
    # hipDNN installed still loads MIOpen. Linking hipdnn_frontend instead would
    # make the backend a hard load-time dependency of every MIOpen consumer.
    # In a superbuild hipDNN is already part of the build graph; its generated
    # package config re-creates these targets as imported ones, which collides.
    if(NOT TARGET hipdnn_frontend_dynamic)
        find_package(hipdnn_frontend REQUIRED)
    else()
        # An in-tree target's headers arrive as -I, so MIOpen's -Werror set gets
        # applied to them. An installed hipDNN arrives as -isystem and does not.
        set_target_properties(hipdnn_frontend_dynamic PROPERTIES SYSTEM TRUE)
    endif()
    target_sources(MIOpen PRIVATE
        ${PROJECT_SOURCE_DIR}/src/private/hipdnn_batchnorm.cpp
        ${PROJECT_SOURCE_DIR}/src/private/hipdnn_conv.cpp
        ${PROJECT_SOURCE_DIR}/src/private/hipdnn_graph.cpp
        ${PROJECT_SOURCE_DIR}/src/private/hipdnn_tensor.cpp
        ${PROJECT_SOURCE_DIR}/src/private/hipdnn_types.cpp)
    target_link_libraries(MIOpen PRIVATE hipdnn_frontend_dynamic)

    # The wrapper is meant to see only C declarations (miopen.h,
    # miopen_internal.h and its own _impl declarations): a stub that included an
    # internal C++ header would re-couple the public shim to types that live
    # behind libMIOpen_private.so. This target adds no src/include, but the PUBLIC
    # link to the private target above brings it in, so the build does not
    # enforce that rule.
    # CMAKE_BINARY_DIR/include holds the generated export.h and is listed here
    # rather than relied on from miopen_generate_export_header() further down,
    # so the target is complete at its point of definition even in a superbuild
    # where PROJECT_BINARY_DIR and CMAKE_BINARY_DIR differ.
    target_include_directories(MIOpen PRIVATE
        ${PROJECT_SOURCE_DIR}/include
        ${PROJECT_BINARY_DIR}/include
        ${CMAKE_BINARY_DIR}/include)

    # Added here because the rocm_install_targets(INCLUDE ...) call below only
    # adds the include path as a side effect of installing. PUBLIC so in-tree
    # consumers, such as forwarding_failure_probe, find hipdnn_forwarding.h.
    target_include_directories(MIOpen PUBLIC
        $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include_wrapper>)

    # The wrapper's only dependency is the private library, so every symbol it
    # references must resolve at link time. This turns a stub that calls an _impl
    # function the private library does not define (a hand-written stub for a
    # name missing from the rename list, say) from a runtime failure into a link
    # error. An entry point whose generated files are stale is not caught
    # here, because no stub refers to it; generate_wrapper_sources.py --check and
    # check_public_abi.py check-wrapper catch that.
    if(NOT WIN32 AND NOT APPLE)
        target_link_options(MIOpen PRIVATE "LINKER:--no-undefined")
    endif()

    # The forwarding code, generated stubs included, is the part of this change
    # most in need of automated checking, and clang_tidy_check() below runs
    # against the implementation target only.
    clang_tidy_check(MIOpen)

    # The generated public export header (miopen_generate_export_header below)
    # keys MIOPEN_EXPORT off <target>_EXPORTS. It targets MIOpen (the wrapper),
    # so the check is MIOpen_EXPORTS -- auto-defined for wrapper sources but not
    # for the private sources. Define it explicitly on MIOpen_private so that
    # MIOPEN_EXPORT means "default visibility" on the renamed _impl symbols.
    target_compile_definitions(${_MIOPEN_IMPL_TARGET} PRIVATE MIOpen_EXPORTS)

    # The private library needs the binary include dir (export.h, config.h,
    # version.h); miopen_generate_export_header below only adds it to MIOpen.
    target_include_directories(${_MIOPEN_IMPL_TARGET} PUBLIC
        $<BUILD_INTERFACE:${CMAKE_BINARY_DIR}/include>)
endif()

# ---- implementation-target configuration ----

# Leave AMDGPU device code uninstrumented under a host UBSan build (see the detection in the
# top-level CMakeLists.txt). -Xarch_device scopes -fno-sanitize=undefined to the device
# sub-compile only, so host code keeps UBSan. Applied as a target option on the MIOpen library
# only, not a directory-wide add_compile_options, so it does not touch host tools, tests,
# driver, or fin. SHELL: keeps the two tokens together and un-deduplicated.
#
# The same opt-out is needed at link time. These shared libraries link with --hip-link, and the
# device toolchain otherwise inherits the host -fsanitize=undefined. Since LLVM #219973, clang then
# links the host-side libclang_rt.ubsan_offload.a into the shared library. That archive references
# sanitizer_common internals (e.g. __sanitizer::SanitizerToolName) that only the static
# ubsan_standalone runtime of the executable defines and that the executable does not export, so
# every consumer fails to load with "undefined symbol: _ZN11__sanitizer17SanitizerToolNameE".
# The link option is per-target, not add_link_options: links without --hip-link (host tools)
# would reject the unused -Xarch_device argument under -Werror.
if(MIOPEN_DISABLE_DEVICE_UBSAN)
    target_compile_options(${_MIOPEN_IMPL_TARGET} PRIVATE
        "$<$<COMPILE_LANGUAGE:CXX>:SHELL:-Xarch_device -fno-sanitize=undefined>")
    foreach(_miopen_lib IN LISTS _MIOPEN_INSTALL_TARGETS)
        target_link_options(${_miopen_lib} PRIVATE "SHELL:-Xarch_device -fno-sanitize=undefined")
    endforeach()
endif()

# Add dependency on inlined rocrand header if it was created
if(TARGET inline_rocrand_header)
    add_dependencies(${_MIOPEN_IMPL_TARGET} inline_rocrand_header)
endif()

# Both halves of the split must carry the same SOVERSION; iterating the install
# list keeps them from drifting. Flag-off the list is just MIOpen, so this is
# identical to the pre-split single call.
foreach(_miopen_target IN LISTS _MIOPEN_INSTALL_TARGETS)
    rocm_set_soversion(${_miopen_target} ${MIOpen_SOVERSION})
endforeach()

clang_tidy_check(${_MIOPEN_IMPL_TARGET})

if(HAS_LIB_STD_FILESYSTEM)
    target_link_libraries(${_MIOPEN_IMPL_TARGET} PRIVATE stdc++fs)
endif()

find_package(zstd QUIET)
if(zstd_FOUND)
    target_link_libraries(${_MIOPEN_IMPL_TARGET} PRIVATE $<IF:$<TARGET_EXISTS:zstd::libzstd_shared>,zstd::libzstd_shared,zstd::libzstd_static>)
endif()

# Link the given libraries into TARGET for both build and interface usage.
function(target_internal_library TARGET)
    target_link_libraries(${TARGET} PRIVATE ${ARGN})
    target_link_libraries(${TARGET} INTERFACE $<BUILD_INTERFACE:${ARGN}>)
endfunction()

target_include_directories(${_MIOPEN_IMPL_TARGET} PUBLIC
    $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/src/include>
)

if(MIOPEN_USE_COMPOSABLEKERNEL)
    if(MIOPEN_BUILD_CK)
        if(MIOPEN_CK_BUILDER_EXPERIMENTAL)
            add_definitions(-DCK_EXPERIMENTAL_BUILDER)
        endif()
    endif()
    miopen_apply_ck_compile_definitions(${_MIOPEN_IMPL_TARGET})

    # Build per-GPU-target CK grouped conv shared libraries
    add_subdirectory(ck_impl)
endif()

# Proxy target that bundles MIOpen linkage with build-order dependencies on the
# CK plugin shared libraries (MIOpenCKGroupedConv_*.so).  Internal consumers
# (tests, driver, speedtests) link this instead of MIOpen directly so that
# building any single executable also builds the plugins it loads via dlopen.
# When CK is disabled, CK_PLUGIN_TARGETS is empty and this is a plain
# pass-through to MIOpen. MIOpen is the public wrapper; consumers that need
# MIOpen's internal C++ symbols resolve them transitively against
# libMIOpen_private.so via the wrapper's PUBLIC link to MIOpen_private.
add_library(MIOpen_with_plugins INTERFACE)
target_link_libraries(MIOpen_with_plugins INTERFACE MIOpen)
if(CK_PLUGIN_TARGETS)
    add_dependencies(MIOpen_with_plugins ${CK_PLUGIN_TARGETS})
endif()

if(WIN32)
    # Refer to https://en.cppreference.com/w/cpp/language/types for details.
    target_compile_options(${_MIOPEN_IMPL_TARGET} PRIVATE $<BUILD_INTERFACE:$<$<CXX_COMPILER_ID:Clang>:-U__LP64__>>)
endif()

target_include_directories(${_MIOPEN_IMPL_TARGET} SYSTEM PUBLIC $<BUILD_INTERFACE:${HALF_INCLUDE_DIR}>)
# Workaround : change in rocm-cmake was causing linking error so had to add ${CMAKE_DL_LIBS}
#               We can remove ${CMAKE_DL_LIBS} once root cause is identified.
target_link_libraries(${_MIOPEN_IMPL_TARGET} PRIVATE ${CMAKE_DL_LIBS} Threads::Threads BZip2::BZip2)
if(MIOPEN_USE_HIPCONV)
    target_link_libraries(${_MIOPEN_IMPL_TARGET} PRIVATE hipconv)
    target_compile_definitions(${_MIOPEN_IMPL_TARGET} PRIVATE MIOPEN_USE_HIPCONV=1)
endif()
miopen_generate_export_header(MIOpen)

if(WIN32)
    # Temporary workaround on rocMLIR not exporting correctly libraries it depends on.
    target_link_libraries(${_MIOPEN_IMPL_TARGET} PRIVATE ntdll)
endif()

generate_export_header(${_MIOPEN_IMPL_TARGET} BASE_NAME MIOPEN_INTERNALS EXPORT_FILE_NAME ${CMAKE_BINARY_DIR}/include/miopen/export_internals.h)

if(BUILD_TESTING)
    target_compile_definitions(${_MIOPEN_IMPL_TARGET} PUBLIC $<BUILD_INTERFACE:MIOPEN_BUILD_TESTING>)
endif()

if(MIOPEN_CK_BUILDER_EXPERIMENTAL)
    target_compile_definitions(${_MIOPEN_IMPL_TARGET} PRIVATE CK_EXPERIMENTAL_BUILDER)
endif()

if(MIOPEN_ENABLE_AI_KERNEL_TUNING OR MIOPEN_ENABLE_AI_IMMED_MODE_FALLBACK)
    target_link_libraries(${_MIOPEN_IMPL_TARGET} PRIVATE frugally-deep::fdeep Eigen3::Eigen)
    if(NOT TARGET nlohmann_json)
        # frugally-deep has broken linking to nlohmann_json
        add_library(nlohmann_json INTERFACE IMPORTED GLOBAL)
        target_link_libraries(nlohmann_json INTERFACE nlohmann_json::nlohmann_json)
    endif()
    file(GLOB MODEL_FILES CONFIGURE_DEPENDS
        kernels/*.model
        kernels/*_kernel_config_embeddings.bin
        kernels/lgbm_model_meta.json
        kernels/lgbm_rank.bin
        kernels/lgbm_pcfg.bin)
    if(MIOPEN_FDEEP_MODEL_FORMAT STREQUAL "keras2")
        # frugally-deep 0.15.x: replace the Keras 3 models with their Keras 2 copies (same names).
        # The config-embedding *.bin tables carry an md5 of the input encoder they were generated
        # alongside, so the Keras 2 table (stamped to the Keras 2 encoder) must replace the Keras 3
        # one whenever the Keras 2 encoder is installed, else the loader rejects it (md5 mismatch).
        file(GLOB KERAS2_MODEL_FILES CONFIGURE_DEPENDS
            kernels/keras2/*.model
            kernels/keras2/*_kernel_config_embeddings.bin)
        foreach(KERAS2_MODEL_FILE ${KERAS2_MODEL_FILES})
            get_filename_component(KERAS2_MODEL_FILENAME "${KERAS2_MODEL_FILE}" NAME)
            list(REMOVE_ITEM MODEL_FILES "${CMAKE_CURRENT_SOURCE_DIR}/kernels/${KERAS2_MODEL_FILENAME}")
        endforeach()
        list(APPEND MODEL_FILES ${KERAS2_MODEL_FILES})
    endif()
    if(_MIOPEN_GFX115X_ONLY)
        # Keep the architecture-neutral files (lgbm_*) and the gfx1150-gfx1153 ones.
        set(_MIOPEN_OTHER_ARCH_MODELS ${MODEL_FILES})
        list(FILTER _MIOPEN_OTHER_ARCH_MODELS INCLUDE REGEX "/gfx[0-9a-f]+[_.]")
        list(FILTER _MIOPEN_OTHER_ARCH_MODELS EXCLUDE REGEX "/gfx115[0-3][_.]")
        list(REMOVE_ITEM MODEL_FILES ${_MIOPEN_OTHER_ARCH_MODELS})
    endif()
    if(NOT ENABLE_ASAN_PACKAGING AND MODEL_FILES)
        install(FILES ${MODEL_FILES} DESTINATION ${DATABASE_INSTALL_DIR})
    endif()
    # Test-only golden-vector fixtures for the LGBM forest walker parity gates
    # (test/gtest/lgbm_picker.cpp, lgbm_pcfg_picker.cpp). Copied next to the
    # model assets so the tests find them via GetSystemDbPath() in the build
    # tree. test/gtest/CMakeLists.txt installs them with miopen_gtest.
    if(BUILD_TESTING)
        configure_file("kernels/lgbm_rank_golden.json"
            "${KERNELS_BINARY_DIR}/lgbm_rank_golden.json" COPYONLY)
        configure_file("kernels/lgbm_pcfg_golden.json"
            "${KERNELS_BINARY_DIR}/lgbm_pcfg_golden.json" COPYONLY)
    endif()
    foreach(MODEL_FILE ${MODEL_FILES})
        get_filename_component(MODEL_FILE_FILENAME "${MODEL_FILE}" NAME)
        configure_file("${MODEL_FILE}" "${KERNELS_BINARY_DIR}/${MODEL_FILE_FILENAME}" COPYONLY)
    endforeach()
endif()

if(MIOPEN_BACKEND STREQUAL "HIPOC" OR MIOPEN_BACKEND STREQUAL "HIP")
    target_link_libraries( ${_MIOPEN_IMPL_TARGET} PRIVATE hip::device )
    target_link_libraries( ${_MIOPEN_IMPL_TARGET} INTERFACE hip::host )
    if(MIOPEN_USE_HIPRTC)
        if(WIN32)
            target_link_libraries( ${_MIOPEN_IMPL_TARGET} PRIVATE hiprtc::hiprtc )
        else()
            target_link_libraries( ${_MIOPEN_IMPL_TARGET} PRIVATE hiprtc)
        endif()
    endif()
    if(ENABLE_HIP_WORKAROUNDS)
        # Workaround hip not setting its usage requirements correctly
        target_compile_definitions( ${_MIOPEN_IMPL_TARGET} PRIVATE -D__HIP_PLATFORM_AMD__=1 )
    endif()
    # This is helpful for the tests
    target_link_libraries( ${_MIOPEN_IMPL_TARGET} INTERFACE $<BUILD_INTERFACE:hip::device> )
    list(APPEND PACKAGE_DEPENDS PACKAGE hip)
endif()

if(MIOPEN_USE_COMGR)
    list(APPEND PACKAGE_DEPENDS PACKAGE amd_comgr)
    target_internal_library(${_MIOPEN_IMPL_TARGET} amd_comgr)
endif()

if(MIOPEN_OFFLINE_COMPILER_PATHS_V2)
    # Adding rocm-core library dependency for API getROCmInstallPath()
    target_link_libraries(${_MIOPEN_IMPL_TARGET} PRIVATE rocm-core)
endif()

if(rocblas_FOUND)
    target_link_libraries( ${_MIOPEN_IMPL_TARGET} INTERFACE $<BUILD_INTERFACE:roc::rocblas> )
    target_link_libraries( ${_MIOPEN_IMPL_TARGET} PRIVATE roc::rocblas )
    list(APPEND PACKAGE_STATIC_DEPENDS PACKAGE rocblas)
endif()

if(hipblaslt_FOUND)
    target_link_libraries( ${_MIOPEN_IMPL_TARGET} PRIVATE roc::hipblaslt )
    target_include_directories( ${_MIOPEN_IMPL_TARGET} SYSTEM INTERFACE
        $<BUILD_INTERFACE:${HIPBLAS-COMMON_INCLUDE_DIR}> )
endif()

target_include_directories( ${_MIOPEN_IMPL_TARGET} SYSTEM PRIVATE ${ROCRAND_INCLUDE_DIR} )

# For backward compatibility with ROCm 5.3
# Build with library libMLIRMIOpen
if(LIBMLIRMIOPEN)
    target_link_libraries(${_MIOPEN_IMPL_TARGET} PRIVATE ${LIBMLIRMIOPEN})
endif()

# Build with package rocMLIR
if(rocMLIR_FOUND)
    target_link_libraries(${_MIOPEN_IMPL_TARGET} PRIVATE rocMLIR::rockCompiler)
endif()

target_link_libraries(${_MIOPEN_IMPL_TARGET} PRIVATE nlohmann_json::nlohmann_json)
target_link_libraries(${_MIOPEN_IMPL_TARGET} INTERFACE $<BUILD_INTERFACE:nlohmann_json::nlohmann_json>)

# Symbol visibility must match across the split, so apply it to every installed
# library rather than keeping a second copy in the wrapper block above.
if(NOT WIN32 AND NOT APPLE)
    foreach(_miopen_target IN LISTS _MIOPEN_INSTALL_TARGETS)
        target_link_libraries(${_miopen_target} PRIVATE "-Wl,--exclude-libs,ALL")
        set_target_properties(${_miopen_target} PROPERTIES CXX_VISIBILITY_PRESET hidden)
        set_target_properties(${_miopen_target} PROPERTIES VISIBILITY_INLINES_HIDDEN 1)
    endforeach()
endif()
#######################################
if(MIOPEN_ENABLE_SQLITE)
    # MIOpen_private depends on SQLite
    target_link_libraries(${_MIOPEN_IMPL_TARGET} PRIVATE SQLite::SQLite3)
    target_link_libraries(${_MIOPEN_IMPL_TARGET} INTERFACE  $<BUILD_INTERFACE:SQLite::SQLite3>)
endif()
############################################################

if(MIOPEN_USE_ROCTRACER)
    target_include_directories(${_MIOPEN_IMPL_TARGET} PRIVATE ${ROCTRACER_INCLUDE_DIR})
    target_include_directories(${_MIOPEN_IMPL_TARGET} INTERFACE $<BUILD_INTERFACE:${ROCTRACER_INCLUDE_DIR}>)
    target_link_libraries(${_MIOPEN_IMPL_TARGET} PRIVATE ${rocTracer})
endif()

############################################################
# Installation
set(MIOPEN_CXX_HEADER_PATH)
if(MIOPEN_INSTALL_CXX_HEADERS)
set(MIOPEN_CXX_HEADER_PATH ${PROJECT_SOURCE_DIR}/src/include)
endif()
# Installs hipdnn_forwarding.h. rocm_install_targets also adds the directory to
# the include path of every target it installs, MIOpen_private included, but
# MIOpen does not rely on that: it gets the path from its own include above.
set(MIOPEN_WRAPPER_HEADER_PATH)
if(MIOPEN_ENABLE_HIPDNN_WRAPPER)
set(MIOPEN_WRAPPER_HEADER_PATH ${PROJECT_SOURCE_DIR}/include_wrapper)
endif()

rocm_install_targets(
  TARGETS ${_MIOPEN_INSTALL_TARGETS}
  INCLUDE
    ${PROJECT_SOURCE_DIR}/include
    ${PROJECT_BINARY_DIR}/include
    ${MIOPEN_CXX_HEADER_PATH}
    ${MIOPEN_WRAPPER_HEADER_PATH}
)

rocm_export_targets(
  TARGETS ${_MIOPEN_INSTALL_TARGETS}
  DEPENDS
    ${PACKAGE_DEPENDS}
  STATIC_DEPENDS
    ${PACKAGE_STATIC_DEPENDS}
)

# Install db files
if(NOT MIOPEN_EMBED_DB STREQUAL "")
    include(embed)
    if(MIOPEN_EMBED_BINCACHE AND MIOPEN_BINCACHE_PATH STREQUAL "")
        if(MIOPEN_NO_DVC_PULLED)
            message(WARNING "Binary cache files have not been pulled down from DVC, will not embed.")
        else()
            set(MIOPEN_BINCACHE_PATH ${KERNELS_BINARY_DIR})
            message("MIOPEN_BINCACHE_PATH: ${MIOPEN_BINCACHE_PATH}")
        endif()
    else()
        message(WARNING "MIOPEN_EMBED_BINCACHE is set and MIOPEN_BINCACHE_PATH was used to override default binary cache files. Proceed at your own risk!")
    endif()
# embed find db
    foreach(EMBED_ARCH ${MIOPEN_EMBED_DB})
        message(STATUS "Adding find db for arch: ${EMBED_ARCH}")
        list(APPEND CODE_OBJECTS "${KERNELS_BINARY_DIR}/${EMBED_ARCH}.${MIOPEN_BACKEND}.fdb.txt")
        message(STATUS "Adding perf db for arch: ${EMBED_ARCH}")
        list(APPEND CODE_OBJECTS "${KERNELS_BINARY_DIR}/${EMBED_ARCH}.db${PERFDB_SUFFIX}")
    endforeach()
# Embed Bin Cache
    if(NOT MIOPEN_BINCACHE_PATH STREQUAL "")
        foreach(EMBED_ARCH ${MIOPEN_EMBED_DB})
            message(STATUS "Adding binary cache for arch: ${EMBED_ARCH}")
            download_binary(OUTPUT_PATH "${MIOPEN_BINCACHE_PATH}" "${EMBED_ARCH}")
            list(APPEND CODE_OBJECTS "${OUTPUT_PATH}")
        endforeach()
    endif()
    add_embed_library(miopen_data ${CODE_OBJECTS})
    target_link_libraries(${_MIOPEN_IMPL_TARGET} PRIVATE $<BUILD_INTERFACE:miopen_data> )
endif()
