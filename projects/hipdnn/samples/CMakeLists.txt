# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

cmake_minimum_required(VERSION 3.25.2)

# Enable PIC/PIE to ensure compatibility with the plugin loader system (dlopen). This prevents
# potential Thread Local Storage (TLS) model mismatches between the executable and dynamically
# loaded backend plugins.
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

project(hipdnn_samples VERSION 0.1.0 LANGUAGES C CXX)
include(GNUInstallDirs)
set(CMAKE_CXX_STANDARD 17)

# Under TheRock, therock_global_post_subproject.cmake assigns $ORIGIN-relative INSTALL_RPATHs.
# Standalone and superbuilds keep link paths enabled to locate external ROCm runtime libraries.
if(DEFINED THEROCK_SUBPROJECT_TARGET)
    set(_hipdnn_samples_default_rpath_use_link_path FALSE)
else()
    set(_hipdnn_samples_default_rpath_use_link_path TRUE)
endif()
set(CMAKE_INSTALL_RPATH_USE_LINK_PATH ${_hipdnn_samples_default_rpath_use_link_path}
    CACHE BOOL "Add paths to linker search and installed rpath"
)

option(ALLOW_FETCH_DEPS
       "Allow fetching third-party dependencies the build environment does not provide"
       OFF
)

# Sanitizer support - inherit from parent build when BUILD_ADDRESS_SANITIZER is set
option(BUILD_ADDRESS_SANITIZER "Build with Address Sanitizer enabled" OFF)
option(BUILD_THREAD_SANITIZER "Build with Thread Sanitizer enabled" OFF)
include(${CMAKE_CURRENT_SOURCE_DIR}/../cmake/Sanitizers.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/../cmake/WindowsDllStaging.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/../cmake/LongPathManifest.cmake)

option(ENABLE_CLANG_TIDY "Enable Clang-Tidy checks" ON)
if(NOT ENABLE_CLANG_TIDY)
    message(WARNING "Clang-Tidy is disabled - some build issues may be missed.")
endif()
include(${CMAKE_CURRENT_SOURCE_DIR}/../cmake/ClangTidy.cmake)

set(HIPDNN_SAMPLE_NO_RTTI_OPTIONS
    $<$<CXX_COMPILER_ID:MSVC>:/GR->
    $<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-fno-rtti>
)

set(HIPDNN_SAMPLE_WARNING_OPTIONS
    $<$<CXX_COMPILER_ID:GNU,Clang>:-Werror>
    $<$<CXX_COMPILER_ID:GNU,Clang>:-Wall>
    $<$<CXX_COMPILER_ID:GNU,Clang>:-Wextra>
    $<$<CXX_COMPILER_ID:GNU,Clang>:-Wpedantic>
    $<$<CXX_COMPILER_ID:MSVC>:/W4>
    $<$<CXX_COMPILER_ID:MSVC>:/WX>
)

find_package(hip REQUIRED)
find_package(Threads REQUIRED)

# Technically this is all found as part of hipdnn_test_sdk, but including these as an example for
# consumers. hipdnn_test_sdk shouldn't be needed by normal users of hipDNN, and is only incuded here
# for validation purposes.
if(NOT TARGET hipdnn_frontend)
    find_package(hipdnn_frontend CONFIG REQUIRED)
endif()
# Superbuild: the hipDNN option; standalone: the installed frontend's cudnn_compatibility component.
if(HIPDNN_ENABLE_CUDNN_COMPATIBILITY OR hipdnn_frontend_cudnn_compatibility_FOUND)
    set(HIPDNN_SAMPLES_CUDNN_COMPATIBILITY ON)
else()
    set(HIPDNN_SAMPLES_CUDNN_COMPATIBILITY OFF)
endif()
if(NOT TARGET hipdnn_flatbuffers_sdk)
    find_package(hipdnn_flatbuffers_sdk CONFIG REQUIRED)
endif()

# !! NOTE !! - hipdnn_test_sdk is needed for sample validation, regular users of hipDNN do not need
# this package.
if(NOT TARGET hipdnn_test_sdk)
    find_package(hipdnn_test_sdk CONFIG REQUIRED)
endif()

# All sample targets are accumulated into this list for the umbrella build target
set(HIPDNN_ALL_SAMPLES "")

# Samples favor the explicit `config.<field>.size() > N` form over the .empty()
# idiom so the parallel dimension-parsing blocks read uniformly. Append a
# command-line check override to the clang-tidy properties set by
# clang_tidy_check(); --checks= extends the -config-file= checks list, and the
# leading '-' disables that single check for sample targets only.
function(disable_container_size_empty_check TARGET)
    foreach(_prop CXX_CLANG_TIDY C_CLANG_TIDY HIP_CLANG_TIDY)
        get_target_property(_cmd ${TARGET} ${_prop})
        if(_cmd)
            # clang-tidy honours only the last --checks= on the command line, so
            # fold this into an existing one (Windows builds add their own)
            # rather than appending a second that would shadow it.
            set(_merged "")
            set(_folded FALSE)
            foreach(_arg IN LISTS _cmd)
                if(_arg MATCHES "^--checks=")
                    string(APPEND _arg ",-readability-container-size-empty")
                    set(_folded TRUE)
                endif()
                list(APPEND _merged "${_arg}")
            endforeach()
            if(NOT _folded)
                list(APPEND _merged "--checks=-readability-container-size-empty")
            endif()
            set_target_properties(${TARGET} PROPERTIES ${_prop} "${_merged}")
        endif()
    endforeach()
endfunction()

# Helper macro to add a hipDNN sample executable NAME: The name of the executable target SOURCE:
# The source file for the sample
macro(add_hipdnn_sample NAME SOURCE)
    add_executable(${NAME} ${SOURCE})
    # !! NOTE !! - hipdnn_test_sdk is needed for sample validation, regular users of hipDNN do not
    # need this package. Linking against hipdnn_frontend would be sufficient for normal users
    # (brings in hipdnn_flatbuffers_sdk as well).
    target_link_libraries(${NAME} PRIVATE hip::host Threads::Threads hipdnn_frontend hipdnn_test_sdk)
    target_compile_options(${NAME} PRIVATE ${HIPDNN_SAMPLE_NO_RTTI_OPTIONS} ${HIPDNN_SAMPLE_WARNING_OPTIONS})
    # Prefer adjacent build/install tree libraries ahead of ROCm toolchain paths so installed or
    # wheel-bundled hipDNN libraries cannot shadow freshly built dependencies. Under TheRock,
    # leave BUILD_WITH_INSTALL_RPATH off so installed artifacts get TheRock's $ORIGIN-only RPATH.
    set(_hipdnn_sample_build_with_install_rpath FALSE)
    if(CMAKE_INSTALL_RPATH_USE_LINK_PATH AND NOT DEFINED THEROCK_SUBPROJECT_TARGET)
        set(_hipdnn_sample_build_with_install_rpath TRUE)
    endif()
    set_target_properties(
        ${NAME}
        PROPERTIES
            RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/${CMAKE_INSTALL_BINDIR}"
            INSTALL_RPATH "\$ORIGIN/../${CMAKE_INSTALL_LIBDIR}"
            BUILD_WITH_INSTALL_RPATH ${_hipdnn_sample_build_with_install_rpath}
    )
    unset(_hipdnn_sample_build_with_install_rpath)
    clang_tidy_check(${NAME})
    disable_container_size_empty_check(${NAME})
    list(APPEND HIPDNN_ALL_SAMPLES ${NAME})
endmacro()

# Dynamic backend-loading sample. Links ONLY hipdnn_frontend_dynamic --
# deliberately NOT hipdnn_test_sdk, which links the direct hipdnn_frontend and
# would pull libhipdnn_backend back onto the link line.
add_executable(hipdnn_sample_dynamic_backend_loading dynamic/DynamicBackendLoading.cpp)
target_link_libraries(hipdnn_sample_dynamic_backend_loading
    PRIVATE Threads::Threads hipdnn_frontend_dynamic)
target_compile_options(hipdnn_sample_dynamic_backend_loading PRIVATE ${HIPDNN_SAMPLE_NO_RTTI_OPTIONS} ${HIPDNN_SAMPLE_WARNING_OPTIONS})
# The dynamic sample does not link libhipdnn_backend. In build trees, point its
# runtime search path at the backend target directory. In installed Linux/ELF
# layouts, keep the search relative from bin/ to lib/.
set_target_properties(hipdnn_sample_dynamic_backend_loading PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/${CMAKE_INSTALL_BINDIR}"
    INSTALL_RPATH "\$ORIGIN/../${CMAKE_INSTALL_LIBDIR}"
    BUILD_RPATH "$<TARGET_FILE_DIR:hipdnn_backend>"
)
clang_tidy_check(hipdnn_sample_dynamic_backend_loading)
disable_container_size_empty_check(hipdnn_sample_dynamic_backend_loading)
list(APPEND HIPDNN_ALL_SAMPLES hipdnn_sample_dynamic_backend_loading)

add_hipdnn_sample(hipdnn_sample_bn_inference batchnorm/BnInference.cpp)
add_hipdnn_sample(hipdnn_sample_bn_inference_with_variance batchnorm/BnInferenceWithVariance.cpp)
add_hipdnn_sample(hipdnn_sample_bn_training batchnorm/BnTraining.cpp)
add_hipdnn_sample(hipdnn_sample_fused_bn_training_activ batchnorm/FusedBnTrainingActiv.cpp)
add_hipdnn_sample(hipdnn_sample_bn_backward batchnorm/BnBackward.cpp)
add_hipdnn_sample(hipdnn_sample_fused_bn_inference_activ batchnorm/FusedBnInferenceActiv.cpp)
add_hipdnn_sample(hipdnn_sample_fused_bn_inference_variance_activ batchnorm/FusedBnInferenceVarianceActiv.cpp)
add_hipdnn_sample(hipdnn_sample_fused_bn_inference_drelu_bn_backward batchnorm/FusedBnInfDReluBnBwd.cpp)

add_hipdnn_sample(hipdnn_sample_conv_dgrad convolution/ConvDgrad.cpp)
add_hipdnn_sample(hipdnn_sample_conv_fprop convolution/ConvFprop.cpp)
add_hipdnn_sample(hipdnn_sample_fused_conv_fprop_activ convolution/FusedConvFpropActiv.cpp)
add_hipdnn_sample(hipdnn_sample_fused_conv_fprop_bias_activ convolution/FusedConvFpropBiasActiv.cpp)
add_hipdnn_sample(hipdnn_sample_conv_wgrad convolution/ConvWgrad.cpp)
add_hipdnn_sample(hipdnn_sample_conv_fprop_deterministic convolution/ConvFpropDeterministic.cpp)

if(HIPDNN_ENABLE_SDPA)
    add_hipdnn_sample(hipdnn_sample_sdpa_fprop sdpa/SdpaFprop.cpp)
    add_hipdnn_sample(hipdnn_sample_sdpa_ragged_fprop sdpa/SdpaRaggedFprop.cpp)
    add_hipdnn_sample(hipdnn_sample_sdpa_bprop sdpa/SdpaBprop.cpp)
    add_hipdnn_sample(hipdnn_sample_sdpa_ragged_bprop sdpa/SdpaRaggedBprop.cpp)
endif()

add_hipdnn_sample(hipdnn_sample_serialization_roundtrip serialization/SerializationRoundTrip.cpp)

if(HIPDNN_SAMPLES_CUDNN_COMPATIBILITY AND HIPDNN_ENABLE_SDPA)
    add_hipdnn_sample(
        hipdnn_sample_cudnn_shim_sdpa_round_trip
        cudnn_shim/SdpaRoundTrip.cpp
    )
endif()

# cuDNN compatibility samples. The v9 graph samples validate on the host, except HipifyConvFprop; it and the
# v8 builder samples (*_v8) execute on a GPU.
if(HIPDNN_SAMPLES_CUDNN_COMPATIBILITY)
    add_hipdnn_sample(hipdnn_sample_cudnn_shim_conv_fprop cudnn_shim/ConvFprop.cpp)
    add_hipdnn_sample(hipdnn_sample_cudnn_shim_matmul cudnn_shim/Matmul.cpp)
    add_hipdnn_sample(hipdnn_sample_cudnn_shim_layernorm cudnn_shim/Layernorm.cpp)
    add_hipdnn_sample(hipdnn_sample_cudnn_shim_pointwise cudnn_shim/Pointwise.cpp)
    add_hipdnn_sample(hipdnn_sample_cudnn_shim_hipify_conv_fprop cudnn_shim/HipifyConvFprop.cpp)
    add_hipdnn_sample(hipdnn_sample_cudnn_compatibility_conv_fprop_v8 cudnn_shim/ConvFpropV8.cpp)
    add_hipdnn_sample(hipdnn_sample_cudnn_compatibility_conv_dgrad_v8 cudnn_shim/ConvDgradV8.cpp)
    add_hipdnn_sample(hipdnn_sample_cudnn_compatibility_conv_wgrad_v8 cudnn_shim/ConvWgradV8.cpp)
    add_hipdnn_sample(hipdnn_sample_cudnn_compatibility_conv_bias_relu_v8 cudnn_shim/ConvBiasReluV8.cpp)
    add_hipdnn_sample(hipdnn_sample_cudnn_compatibility_matmul_bias_act_v8 cudnn_shim/MatmulBiasActV8.cpp)
    add_hipdnn_sample(hipdnn_sample_cudnn_compatibility_pointwise_relu_v8 cudnn_shim/PointwiseReluV8.cpp)
    add_hipdnn_sample(hipdnn_sample_cudnn_compatibility_batchnorm_v8 cudnn_shim/BatchnormV8.cpp)
    add_hipdnn_sample(hipdnn_sample_cudnn_compatibility_layernorm_v8 cudnn_shim/LayernormV8.cpp)
    add_hipdnn_sample(hipdnn_sample_cudnn_compatibility_reduction_v8 cudnn_shim/ReductionV8.cpp)
    add_hipdnn_sample(hipdnn_sample_cudnn_compatibility_resample_v8 cudnn_shim/ResampleV8.cpp)
endif()

add_hipdnn_sample(hipdnn_sample_knobs_usage knobs/KnobsUsage.cpp)

add_hipdnn_sample(hipdnn_sample_autotune autotune/AutotuneSample.cpp)

# Enable testing and add sample tests
enable_testing()

# On ASAN builds (HIPDNN_TEST_MIOPEN_CACHE_DIR set by Sanitizers.cmake), a fixture wipes the build-local
# MIOpen cache once per ctest run; samples opt in via FIXTURES_REQUIRED below. The GLOBAL-property
# guard defines it once across the build tree (shared with the hipdnn/provider Tests.cmake
# registrations).
# A scope block keeps the intermediate path variables out of the including project's scope; the
# fixture registration (add_test / set_property GLOBAL) is not variable-scoped, so it escapes.
block(SCOPE_FOR VARIABLES)
    get_property(_fixture_added GLOBAL PROPERTY _hipdnn_clear_miopen_test_cache_fixture_added)
    if(DEFINED HIPDNN_TEST_MIOPEN_CACHE_DIR AND NOT _fixture_added)
        # Safety: this path is baked into a generated `rm -rf`, so require it to be strictly under the build tree.
        get_filename_component(_cache_dir_abs "${HIPDNN_TEST_MIOPEN_CACHE_DIR}" ABSOLUTE)
        get_filename_component(_binary_dir_abs "${CMAKE_BINARY_DIR}" ABSOLUTE)
        string(FIND "${_cache_dir_abs}" "${_binary_dir_abs}/" _binary_dir_prefix_pos)
        if(NOT _binary_dir_prefix_pos EQUAL 0)
            message(FATAL_ERROR
                "HIPDNN_TEST_MIOPEN_CACHE_DIR ('${HIPDNN_TEST_MIOPEN_CACHE_DIR}') must be a subdirectory "
                "of the build tree ('${CMAKE_BINARY_DIR}'); abort during hipdnn miopen cache clear fixture registration.")
        endif()
        set_property(GLOBAL PROPERTY _hipdnn_clear_miopen_test_cache_fixture_added TRUE)
        add_test(NAME hipdnn_clear_miopen_test_cache
            COMMAND ${CMAKE_COMMAND} -E rm -rf "${HIPDNN_TEST_MIOPEN_CACHE_DIR}")
        set_tests_properties(hipdnn_clear_miopen_test_cache
            PROPERTIES FIXTURES_SETUP hipdnn_clear_miopen_test_cache)
    endif()
endblock()

set(HIPDNN_SAMPLES_CTEST_FILE_INSTALL_PATH "${CMAKE_INSTALL_BINDIR}/hipdnn_samples")
# Generate a new CTestTestfile.cmake that references installed test executables
set(INSTALLED_CTEST_FILE "${CMAKE_CURRENT_BINARY_DIR}/CTestTestfile.cmake.install")

file(WRITE "${INSTALLED_CTEST_FILE}"
        "# Autogenerated CTestTestfile for installed hipDNN tests\n"
)
file(APPEND "${INSTALLED_CTEST_FILE}" "# Generated by hipDNN build system\n\n")

# Registers TEST_NAME, running TARGET_NAME with ARGS, in the build tree and, unless BUILD_TREE_ONLY,
# in the installed CTest file. A SKIP_REGULAR_EXPRESSION match reports the test Skipped; a
# PASS_REGULAR_EXPRESSION replaces the exit-status check rather than adding to it. WILL_FAIL passes
# only on a nonzero exit; pair it with a PASS_REGULAR_EXPRESSION test to check both.
function(add_hipdnn_sample_command_test TEST_NAME TARGET_NAME)
    cmake_parse_arguments(PARSE_ARGV 2 ARG "BUILD_TREE_ONLY;WILL_FAIL"
                          "PASS_REGULAR_EXPRESSION;SKIP_REGULAR_EXPRESSION" "ARGS")
    add_test(NAME ${TEST_NAME} COMMAND ${TARGET_NAME} ${ARG_ARGS})
    set_property(GLOBAL APPEND PROPERTY HIPDNN_SAMPLE_TEST_TARGETS ${TEST_NAME})

    if(TEST_ENVIRONMENT)
        set_tests_properties(${TEST_NAME} PROPERTIES ENVIRONMENT "${TEST_ENVIRONMENT}")
    endif()
    # PATH prepends (Windows ASAN runtime / ROCm / build DLL dirs) via ENVIRONMENT_MODIFICATION so
    # the runtime PATH is extended, not replaced.
    if(TEST_ENVIRONMENT_MODIFICATION)
        set_tests_properties(${TEST_NAME} PROPERTIES
            ENVIRONMENT_MODIFICATION "${TEST_ENVIRONMENT_MODIFICATION}")
    endif()
    # Clear the build-local MIOpen cache before this sample runs (ASAN builds only).
    if(HIPDNN_TEST_MIOPEN_CACHE_DIR)
        set_tests_properties(${TEST_NAME} PROPERTIES
            FIXTURES_REQUIRED hipdnn_clear_miopen_test_cache)
    endif()

    if(NOT ARG_BUILD_TREE_ONLY)
        set(_installed_command "\"../${TARGET_NAME}\"")
        foreach(_arg IN LISTS ARG_ARGS)
            string(APPEND _installed_command " \"${_arg}\"")
        endforeach()
        file(APPEND "${INSTALLED_CTEST_FILE}" "add_test(${TEST_NAME} ${_installed_command})\n")
    endif()
    foreach(_regex PASS_REGULAR_EXPRESSION SKIP_REGULAR_EXPRESSION)
        if(DEFINED ARG_${_regex})
            set_tests_properties(${TEST_NAME} PROPERTIES ${_regex} "${ARG_${_regex}}")
            if(NOT ARG_BUILD_TREE_ONLY)
                file(APPEND "${INSTALLED_CTEST_FILE}"
                     "set_tests_properties(${TEST_NAME} PROPERTIES"
                     " ${_regex} \"${ARG_${_regex}}\")\n")
            endif()
        endif()
    endforeach()
    if(ARG_WILL_FAIL)
        set_tests_properties(${TEST_NAME} PROPERTIES WILL_FAIL TRUE)
        if(NOT ARG_BUILD_TREE_ONLY)
            file(APPEND "${INSTALLED_CTEST_FILE}"
                 "set_tests_properties(${TEST_NAME} PROPERTIES WILL_FAIL TRUE)\n")
        endif()
    endif()
endfunction()

# Registers a sample as a test of the same name run with --verify-cpu and ARGS, and installs it.
function(add_hipdnn_sample_test TARGET_NAME)
    cmake_parse_arguments(PARSE_ARGV 1 ARG "" "SKIP_REGULAR_EXPRESSION" "ARGS")
    set(_forwarded ARGS --verify-cpu ${ARG_ARGS})
    if(DEFINED ARG_SKIP_REGULAR_EXPRESSION)
        list(APPEND _forwarded SKIP_REGULAR_EXPRESSION "${ARG_SKIP_REGULAR_EXPRESSION}")
    endif()
    add_hipdnn_sample_command_test(${TARGET_NAME} ${TARGET_NAME} ${_forwarded})

    install(TARGETS ${TARGET_NAME} RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})

    # On Windows, stage the shadowed ROCm DLLs before this sample is built so a partial build
    # (`cmake --build --target ${TARGET_NAME}`) doesn't load the stale System32 ROCm DLLs.
    if(TARGET stage_shadowed_rocm_dlls)
        add_dependencies(${TARGET_NAME} stage_shadowed_rocm_dlls)
    endif()
endfunction()

# Register convolution samples as tests
add_hipdnn_sample_test(hipdnn_sample_conv_fprop)
add_hipdnn_sample_test(hipdnn_sample_conv_dgrad)
add_hipdnn_sample_test(hipdnn_sample_conv_wgrad)

# The only coverage of warnOnUnknownEngineName() in Helpers.hpp: a --engine-name that
# resolves to no loaded engine must say so on stderr instead of silently falling back to
# the heuristic's pick. One dtype/layout pair keeps the run short. The pass regex replaces
# the exit-status check, so this test asserts the warning only; hipdnn_sample_conv_fprop
# above covers the same binary exiting cleanly.
# The sample returns 0 from RETURN_SUCCESS_IF_NO_DEVICE() before it reads --engine-name, so on a
# GPU-less runner the warning never prints. SKIP_REGULAR_EXPRESSION outranks an unmatched
# PASS_REGULAR_EXPRESSION, so that run reports Skipped rather than a missing-regex failure.
add_hipdnn_sample_command_test(
    hipdnn_sample_conv_fprop_unknown_engine_name hipdnn_sample_conv_fprop
    ARGS --verify-cpu --dtype fp32 --layout nchw --engine-name NOT_A_LOADED_ENGINE_NAME
    PASS_REGULAR_EXPRESSION "no loaded engine carries"
    SKIP_REGULAR_EXPRESSION "SKIPPED: No GPU devices available"
)

if(NOT WIN32)
    # Some fused conv samples are not supported on windows due to lack of CK support
    add_hipdnn_sample_test(hipdnn_sample_fused_conv_fprop_activ)
    add_hipdnn_sample_test(hipdnn_sample_fused_conv_fprop_bias_activ)
    add_hipdnn_sample_test(hipdnn_sample_conv_fprop_deterministic)
endif()

# Register batchnorm samples as tests
add_hipdnn_sample_test(hipdnn_sample_bn_inference)
add_hipdnn_sample_test(hipdnn_sample_bn_inference_with_variance)
add_hipdnn_sample_test(hipdnn_sample_bn_training)
add_hipdnn_sample_test(hipdnn_sample_fused_bn_training_activ)
add_hipdnn_sample_test(hipdnn_sample_bn_backward)
add_hipdnn_sample_test(hipdnn_sample_fused_bn_inference_activ)
add_hipdnn_sample_test(hipdnn_sample_fused_bn_inference_drelu_bn_backward)
add_hipdnn_sample_test(hipdnn_sample_fused_bn_inference_variance_activ)

# Register SDPA samples as tests
# Note: SDPA sample test is disabled until the ASM SDPA engine's isApplicable
# check properly gates on architecture, data type, and head dimension.
# add_hipdnn_sample_test(hipdnn_sample_sdpa_fprop)
# add_hipdnn_sample_test(hipdnn_sample_sdpa_ragged_fprop)
# add_hipdnn_sample_test(hipdnn_sample_sdpa_bprop)
# add_hipdnn_sample_test(hipdnn_sample_sdpa_ragged_bprop)

# Register serialization samples as tests
add_hipdnn_sample_test(hipdnn_sample_serialization_roundtrip)

if(HIPDNN_SAMPLES_CUDNN_COMPATIBILITY AND HIPDNN_ENABLE_SDPA)
    add_hipdnn_sample_test(hipdnn_sample_cudnn_shim_sdpa_round_trip)
endif()

if(HIPDNN_SAMPLES_CUDNN_COMPATIBILITY)
    add_hipdnn_sample_test(hipdnn_sample_cudnn_shim_conv_fprop)
    add_hipdnn_sample_test(hipdnn_sample_cudnn_shim_matmul)
    add_hipdnn_sample_test(hipdnn_sample_cudnn_shim_layernorm)
    add_hipdnn_sample_test(hipdnn_sample_cudnn_shim_pointwise)
    # Executes on a GPU; report the no-device path as Skipped.
    add_hipdnn_sample_test(hipdnn_sample_cudnn_shim_hipify_conv_fprop
        SKIP_REGULAR_EXPRESSION "SKIPPED: No GPU devices available")

    set(HIPDNN_CUDNN_V8_SKIP_REGEX "SKIPPED: (No GPU devices available|no applicable engine)")
    # The v8 samples execute on a GPU. Only the whole-binary tokens match; a per-variant skip does
    # not, so a sample that validated nothing reports Skipped rather than Passed.
    # FLOOR (--require-ran) is the number of fp32 variants MIOpen runs on every device, and each
    # named fp32 variant (--require-variant) must run, so losing those engines fails instead of
    # skipping, and losing fp32 while fp16 or bf16 still run fails too. WAIVE_ARCH lists arch stems
    # (--waive-arch) on which a provider gate removes the engine, so both floors are dropped there.
    function(add_hipdnn_cudnn_v8_sample_test SAMPLE FLOOR)
        cmake_parse_arguments(PARSE_ARGV 2 ARG "" "" "WAIVE_ARCH")
        set(_args --require-ran ${FLOOR})
        foreach(_variant IN LISTS ARG_UNPARSED_ARGUMENTS)
            list(APPEND _args --require-variant "${_variant}")
        endforeach()
        foreach(_stem IN LISTS ARG_WAIVE_ARCH)
            list(APPEND _args --waive-arch "${_stem}")
        endforeach()
        add_hipdnn_sample_test(hipdnn_sample_cudnn_compatibility_${SAMPLE}
            SKIP_REGULAR_EXPRESSION "${HIPDNN_CUDNN_V8_SKIP_REGEX}"
            ARGS ${_args})
    endfunction()
    add_hipdnn_cudnn_v8_sample_test(conv_fprop_v8 2 "fp32 [NCHW]")
    # The CUDNN_CONVOLUTION and asymmetric-padding variants are skipped: MIOpen rejects them.
    add_hipdnn_cudnn_v8_sample_test(conv_dgrad_v8 2 "dgrad fp32 [NCHW]")
    add_hipdnn_cudnn_v8_sample_test(conv_wgrad_v8 2 "wgrad fp32 [NCHW]")
    # The MIOpen provider disables conv+bias+activation fusion on gfx90a (rocm-libraries#5409,
    # dnn-providers/miopen-provider/Workarounds.hpp).
    add_hipdnn_cudnn_v8_sample_test(conv_bias_relu_v8 1 "fp32 [NCHW] K=1" WAIVE_ARCH gfx90a)
    add_hipdnn_cudnn_v8_sample_test(pointwise_relu_v8 2 "pointwise relu fp32 [NCHW]")
    add_hipdnn_cudnn_v8_sample_test(batchnorm_v8 4
        "batch norm forward training fp32 [NCHW]" "batch norm backward fp32 [NCHW]")
    # Floor 0: no engine in TheRock's samples job, which loads only the MIOpen provider. Matmul
    # needs hipBLASLt, and layer norm and resample need hip-kernel-provider; these floors rise once
    # that job loads both providers.
    add_hipdnn_cudnn_v8_sample_test(matmul_bias_act_v8 0)
    add_hipdnn_cudnn_v8_sample_test(layernorm_v8 0)
    add_hipdnn_cudnn_v8_sample_test(resample_v8 0)
    # The sample writes y in fp32, and the MIOpen provider needs x and y in one data type, so it
    # runs the fp32 reductions only; the fp16 and bf16 variants are skipped.
    add_hipdnn_cudnn_v8_sample_test(reduction_v8 4
        "reduction add fp32 [NCHW]" "reduction max fp32 [NCHW]")

    # The v8 samples run the heuristics' first engine config, so an engine preference must be
    # refused rather than ignored.
    add_hipdnn_sample_command_test(
        hipdnn_sample_cudnn_compatibility_conv_fprop_v8_rejects_engine_id
        hipdnn_sample_cudnn_compatibility_conv_fprop_v8
        ARGS --dtype fp32 --layout nchw --engine-id 12345
        PASS_REGULAR_EXPRESSION "--engine-id and --engine-name are not supported"
        SKIP_REGULAR_EXPRESSION "SKIPPED: No GPU devices available"
    )

    # A named variant that did not run fails the sample even when the variant count is met. The
    # PASS_REGULAR_EXPRESSION test ignores the exit status, so a second run requires it nonzero.
    set(_require_variant_args --dtype fp32 --layout nhwc --require-variant "fp32 [NCHW]")
    add_hipdnn_sample_command_test(
        hipdnn_sample_cudnn_compatibility_conv_fprop_v8_require_variant
        hipdnn_sample_cudnn_compatibility_conv_fprop_v8
        ARGS ${_require_variant_args}
        PASS_REGULAR_EXPRESSION "--require-variant .* did not run"
        SKIP_REGULAR_EXPRESSION "SKIPPED: No GPU devices available"
    )
    add_hipdnn_sample_command_test(
        hipdnn_sample_cudnn_compatibility_conv_fprop_v8_require_variant_exit_status
        hipdnn_sample_cudnn_compatibility_conv_fprop_v8
        ARGS ${_require_variant_args}
        WILL_FAIL
        SKIP_REGULAR_EXPRESSION "SKIPPED: No GPU devices available"
    )

    # --waive-arch drops the floors only on a matching device: the stem "gfx" matches every AMD
    # device, so an unreachable floor passes with the waiver line; "gfx0" matches none, so it fails.
    set(_waive_arch_args --dtype fp32 --layout nchw --require-ran 99 --waive-arch gfx)
    add_hipdnn_sample_command_test(
        hipdnn_sample_cudnn_compatibility_conv_bias_relu_v8_waive_arch
        hipdnn_sample_cudnn_compatibility_conv_bias_relu_v8
        ARGS ${_waive_arch_args}
        PASS_REGULAR_EXPRESSION "NOTE: floor waived on gfx.* .--waive-arch gfx."
        SKIP_REGULAR_EXPRESSION "SKIPPED: No GPU devices available"
    )
    add_hipdnn_sample_command_test(
        hipdnn_sample_cudnn_compatibility_conv_bias_relu_v8_waive_arch_exit_status
        hipdnn_sample_cudnn_compatibility_conv_bias_relu_v8
        ARGS ${_waive_arch_args}
        SKIP_REGULAR_EXPRESSION "SKIPPED: No GPU devices available"
    )
    set(_unwaived_arch_args --dtype fp32 --layout nchw --require-ran 99 --waive-arch gfx0)
    add_hipdnn_sample_command_test(
        hipdnn_sample_cudnn_compatibility_conv_bias_relu_v8_unwaived_arch
        hipdnn_sample_cudnn_compatibility_conv_bias_relu_v8
        ARGS ${_unwaived_arch_args}
        PASS_REGULAR_EXPRESSION "--require-ran expects at least"
        SKIP_REGULAR_EXPRESSION "SKIPPED: No GPU devices available"
    )
    add_hipdnn_sample_command_test(
        hipdnn_sample_cudnn_compatibility_conv_bias_relu_v8_unwaived_arch_exit_status
        hipdnn_sample_cudnn_compatibility_conv_bias_relu_v8
        ARGS ${_unwaived_arch_args}
        WILL_FAIL
        SKIP_REGULAR_EXPRESSION "SKIPPED: No GPU devices available"
    )

    # Overhead report: build tree only (not installed), serial, never under sanitizers. The
    # wall-clock budgets are reported, not gated (--enforce-budget gates them); the perf label lets
    # a dedicated performance job select it.
    if(NOT BUILD_ADDRESS_SANITIZER AND NOT BUILD_THREAD_SANITIZER AND NOT THEROCK_SANITIZER)
        set(HIPDNN_CUDNN_V8_OVERHEAD_TEST hipdnn_sample_cudnn_compatibility_conv_fprop_v8_overhead)
        add_hipdnn_sample_command_test(
            ${HIPDNN_CUDNN_V8_OVERHEAD_TEST} hipdnn_sample_cudnn_compatibility_conv_fprop_v8 BUILD_TREE_ONLY
            ARGS --overhead --dtype fp32 --layout nchw
            SKIP_REGULAR_EXPRESSION "${HIPDNN_CUDNN_V8_SKIP_REGEX}"
        )
        set_tests_properties(${HIPDNN_CUDNN_V8_OVERHEAD_TEST} PROPERTIES RUN_SERIAL TRUE LABELS perf)
    endif()
endif()

# Register knobs sample
# Note: knobs_usage is informational/educational, not validation
install(TARGETS hipdnn_sample_knobs_usage RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})

# Register dynamic backend-loading sample
add_hipdnn_sample_test(hipdnn_sample_dynamic_backend_loading)
# Under ASAN the dlopen interceptor ignores the executable RUNPATH, so
# the bare-name backend .so is only found via LD_LIBRARY_PATH.
if(BUILD_ADDRESS_SANITIZER OR THEROCK_SANITIZER STREQUAL "ASAN")
    set_property(TEST hipdnn_sample_dynamic_backend_loading APPEND PROPERTY
        ENVIRONMENT_MODIFICATION "LD_LIBRARY_PATH=path_list_prepend:$<TARGET_FILE_DIR:hipdnn_backend>")
endif()

# Register autotune sample
add_hipdnn_sample_test(hipdnn_sample_autotune)

# Umbrella target for superbuild dependency tracking
add_custom_target(hipdnn_samples COMMENT "Building all hipDNN samples" DEPENDS ${HIPDNN_ALL_SAMPLES})

# Optional YAML-driven CTest categorization. Guarded so standalone /
# sparse checkouts without shared/ctest still build (falls back to unlabeled
# install). apply_ctest_category_labels() scans the add_test() names already
# written into INSTALLED_CTEST_FILE and appends per-test
# set_tests_properties(... LABELS ...) lines, so `ctest -L quick` works from
# the installed bin/hipdnn_samples/ tree that TheRock CI consumes.
if(NOT DEFINED ROCM_LIBRARIES_ROOT)
    set(ROCM_LIBRARIES_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../..")
endif()
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test_categories.yaml"
   AND EXISTS "${ROCM_LIBRARIES_ROOT}/shared/ctest/TestCategories.cmake")
    include("${ROCM_LIBRARIES_ROOT}/shared/ctest/TestCategories.cmake")
    get_property(_hipdnn_sample_test_targets GLOBAL PROPERTY HIPDNN_SAMPLE_TEST_TARGETS)
    foreach(_hipdnn_sample_test IN LISTS _hipdnn_sample_test_targets)
        apply_ctest_category_labels(
            "${CMAKE_CURRENT_SOURCE_DIR}/test_categories.yaml"
            EXPLICIT_TESTS ${_hipdnn_sample_test}
        )
    endforeach()
    apply_ctest_category_labels(
        "${CMAKE_CURRENT_SOURCE_DIR}/test_categories.yaml"
        "${INSTALLED_CTEST_FILE}"
    )
endif()

# Install the generated CTestTestfile.cmake to HIPDNN_SAMPLES_CTEST_FILE_INSTALL_PATH
install(FILES "${INSTALLED_CTEST_FILE}" DESTINATION ${HIPDNN_SAMPLES_CTEST_FILE_INSTALL_PATH}
        RENAME CTestTestfile.cmake
)

# =============================================================================
# Example engine plugin — built as an external project to preserve its
# standalone build capability. In superbuild mode, hipdnn is installed to a
# staging directory, matching the environment that the standalone project
# will be used in and enabling find_package() to work correctly.
# Tests are forwarded to this project's CTest.
# =============================================================================
find_package(hiprtc REQUIRED)
include(ExternalProject)

set(EXAMPLE_ENGINE_PLUGIN_CLANG_TIDY_CACHE_ARGS "")
set(EXAMPLE_ENGINE_PLUGIN_CLANG_TIDY_CMAKE_ARGS "")
message(VERBOSE "ENABLE_CLANG_TIDY=${ENABLE_CLANG_TIDY} CLANG_TIDY_EXE=${CLANG_TIDY_EXE}")
if(ENABLE_CLANG_TIDY AND CLANG_TIDY_EXE)
    list(APPEND EXAMPLE_ENGINE_PLUGIN_CLANG_TIDY_CACHE_ARGS
        "-DCMAKE_CXX_CLANG_TIDY:STRING=${CLANG_TIDY_EXE}"
    )
else()
    list(APPEND EXAMPLE_ENGINE_PLUGIN_CLANG_TIDY_CMAKE_ARGS
        "-UCMAKE_CXX_CLANG_TIDY"
        "-UCLANG_TIDY_EXE"
    )
endif()

# Force the example plugin external project to reconfigure whenever the samples project is reconfigured
file(REMOVE
    "${CMAKE_CURRENT_BINARY_DIR}/example_engine_plugin-prefix/src/example_engine_plugin-stamp/example_engine_plugin-configure"
)

# Build CMAKE_PREFIX_PATH for the example plugin external project
set(_example_plugin_prefix_path "${CMAKE_PREFIX_PATH}")
set(_example_plugin_depends "")

if(ROCM_LIBS_SUPERBUILD)
    # In superbuild mode, install hipdnn to a staging directory so the plugin
    # can use find_package() as intended for standalone builds.
    set(EXAMPLE_PLUGIN_HIPDNN_STAGING_DIR "${CMAKE_BINARY_DIR}/hipdnn-staging")

    # Clear the staging prefix at the start of every configure to ensure the most
    # recent selected dependencies are used.
    file(REMOVE_RECURSE "${EXAMPLE_PLUGIN_HIPDNN_STAGING_DIR}")

    # Custom target to install hipdnn to staging directory for the example plugin project.
    # Only install Runtime and Development components - skip test binaries which may not be built.
    # This only runs when example_engine_plugin is built (due to DEPENDS).
    add_custom_target(example_plugin_hipdnn-staging-install
        COMMAND ${CMAKE_COMMAND} -E make_directory ${EXAMPLE_PLUGIN_HIPDNN_STAGING_DIR}
        COMMAND ${CMAKE_COMMAND}
                -DBUILD_DIR=${CMAKE_BINARY_DIR}/projects/hipdnn
                -DPREFIX=${EXAMPLE_PLUGIN_HIPDNN_STAGING_DIR}
                -DCOMPONENT=Runtime
                -P ${CMAKE_CURRENT_SOURCE_DIR}/../cmake/scripts/quiet_install.cmake
        COMMAND ${CMAKE_COMMAND}
                -DBUILD_DIR=${CMAKE_BINARY_DIR}/projects/hipdnn
                -DPREFIX=${EXAMPLE_PLUGIN_HIPDNN_STAGING_DIR}
                -DCOMPONENT=Development
                -P ${CMAKE_CURRENT_SOURCE_DIR}/../cmake/scripts/quiet_install.cmake
        DEPENDS hipdnn_backend hipdnn_data_sdk hipdnn_plugin_sdk hipdnn_flatbuffers_sdk hipdnn_frontend
        COMMENT "Installing hipDNN to staging directory for example_engine_plugin"
    )

    # Stage the workspace's fetched nlohmann_json only when it was FETCHED.
    include(FetchContent)
    FetchContent_GetProperties(nlohmann_json)
    string(FIND "${nlohmann_json_DIR}" "${CMAKE_BINARY_DIR}" _nlohmann_fetched_in_build_tree)
    if(nlohmann_json_DIR AND _nlohmann_fetched_in_build_tree EQUAL 0)
        add_custom_command(
            TARGET example_plugin_hipdnn-staging-install
            POST_BUILD
            COMMAND ${CMAKE_COMMAND}
                    -DBUILD_DIR=${nlohmann_json_BINARY_DIR}
                    -DPREFIX=${EXAMPLE_PLUGIN_HIPDNN_STAGING_DIR}
                    -P ${CMAKE_CURRENT_SOURCE_DIR}/../cmake/scripts/quiet_install.cmake
            COMMENT "Staging fetched nlohmann_json for example_engine_plugin"
        )
    endif()

    # Stage the workspace's fetched flatbuffers only when it was FETCHED. Its
    # install rules need the flatbuffers library and flatc to be built first.
    FetchContent_GetProperties(flatbuffers)
    if(flatbuffers_POPULATED)
        foreach(_flatbuffers_target IN ITEMS flatbuffers flatc)
            if(TARGET ${_flatbuffers_target})
                add_dependencies(example_plugin_hipdnn-staging-install ${_flatbuffers_target})
            endif()
        endforeach()
        add_custom_command(
            TARGET example_plugin_hipdnn-staging-install
            POST_BUILD
            COMMAND ${CMAKE_COMMAND}
                    -DBUILD_DIR=${flatbuffers_BINARY_DIR}
                    -DPREFIX=${EXAMPLE_PLUGIN_HIPDNN_STAGING_DIR}
                    -P ${CMAKE_CURRENT_SOURCE_DIR}/../cmake/scripts/quiet_install.cmake
            COMMENT "Staging fetched flatbuffers for example_engine_plugin"
        )
    endif()

    list(PREPEND _example_plugin_prefix_path "${EXAMPLE_PLUGIN_HIPDNN_STAGING_DIR}/${CMAKE_INSTALL_LIBDIR}/cmake")
    list(PREPEND _example_plugin_prefix_path "${EXAMPLE_PLUGIN_HIPDNN_STAGING_DIR}")
    list(APPEND _example_plugin_depends example_plugin_hipdnn-staging-install)
endif()

# The plugin configures as its own CMake project, so this project's package
# resolution does not reach it. Forward what resolves here.
#
# Not the stubs under CMAKE_FIND_PACKAGE_REDIRECTS_DIR: FetchContent writes
# those for content it made available in THIS build, naming in-tree targets the
# plugin's separate build does not have.
find_package(GTest CONFIG QUIET)
set(EXAMPLE_ENGINE_PLUGIN_GTEST_CACHE_ARGS "")
if(GTest_DIR
   AND IS_DIRECTORY "${GTest_DIR}"
   AND NOT "${GTest_DIR}" PATH_EQUAL "${CMAKE_FIND_PACKAGE_REDIRECTS_DIR}"
)
    list(APPEND EXAMPLE_ENGINE_PLUGIN_GTEST_CACHE_ARGS
         "-DGTest_DIR:PATH=${GTest_DIR}"
    )
endif()

# No usable package. If FetchContent already populated GoogleTest here, hand
# over that source tree so the plugin adopts it instead of downloading a second
# copy.
set(_example_plugin_gtest_from_source FALSE)
if(NOT EXAMPLE_ENGINE_PLUGIN_GTEST_CACHE_ARGS)
    include(FetchContent)
    FetchContent_GetProperties(GTest SOURCE_DIR _example_plugin_gtest_src)
    if(_example_plugin_gtest_src AND IS_DIRECTORY "${_example_plugin_gtest_src}")
        list(APPEND EXAMPLE_ENGINE_PLUGIN_GTEST_CACHE_ARGS
             "-DFETCHCONTENT_SOURCE_DIR_GOOGLETEST:PATH=${_example_plugin_gtest_src}"
        )
        set(_example_plugin_gtest_from_source TRUE)
    endif()
endif()
# Only when the plugin will fetch by tag: a forwarded source tree wins over
# GIT_TAG, so pairing them would record a version the build did not use.
if(HIPDNN_GTEST_VERSION AND NOT _example_plugin_gtest_from_source)
    list(APPEND EXAMPLE_ENGINE_PLUGIN_GTEST_CACHE_ARGS
         "-DEXAMPLE_PROVIDER_GTEST_VERSION:STRING=${HIPDNN_GTEST_VERSION}"
    )
endif()

ExternalProject_Add(example_engine_plugin
    SOURCE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/example_engine_plugin
    BUILD_ALWAYS TRUE
    USES_TERMINAL_CONFIGURE TRUE
    USES_TERMINAL_BUILD TRUE
    CMAKE_CACHE_ARGS
        "-DCMAKE_MESSAGE_LOG_LEVEL:STRING=${CMAKE_MESSAGE_LOG_LEVEL}"
        "-DCMAKE_PREFIX_PATH:STRING=${_example_plugin_prefix_path}"
        "-DCMAKE_CXX_COMPILER:FILEPATH=${CMAKE_CXX_COMPILER}"
        "-DCMAKE_C_COMPILER:FILEPATH=${CMAKE_C_COMPILER}"
        "-DCMAKE_RC_COMPILER:FILEPATH=${CMAKE_RC_COMPILER}"
        "-DCMAKE_BUILD_TYPE:STRING=${CMAKE_BUILD_TYPE}"
        "-DCMAKE_MAKE_PROGRAM:FILEPATH=${CMAKE_MAKE_PROGRAM}"
        "-DCMAKE_INSTALL_RPATH_USE_LINK_PATH:BOOL=${CMAKE_INSTALL_RPATH_USE_LINK_PATH}"
        "-DALLOW_FETCH_DEPS:BOOL=${ALLOW_FETCH_DEPS}"
        "-DEXAMPLEPROVIDER_BUILD_UNIT_TESTS:BOOL=ON"
        "-DEXAMPLEPROVIDER_BUILD_SAMPLE:BOOL=ON"
        "-DHIP_PLATFORM:STRING=${HIP_PLATFORM}"
        "-Dhip_DIR:PATH=${hip_DIR}"
        "-Dhiprtc_DIR:PATH=${hiprtc_DIR}"
        "-Dflatbuffers_DIR:PATH=${flatbuffers_DIR}"
        "-DBUILD_ADDRESS_SANITIZER:BOOL=${BUILD_ADDRESS_SANITIZER}"
        "-DTEST_ENVIRONMENT:STRING=${TEST_ENVIRONMENT}"
        "-DEXAMPLEPROVIDER_ENABLE_CLANG_TIDY:BOOL=${EXAMPLEPROVIDER_ENABLE_CLANG_TIDY}"
        ${EXAMPLE_ENGINE_PLUGIN_CLANG_TIDY_CACHE_ARGS}
        ${EXAMPLE_ENGINE_PLUGIN_GTEST_CACHE_ARGS}
    CMAKE_ARGS
        # Clear any cached nlohmann_json_DIR so find_package re-resolves it.
        "-Unlohmann_json_DIR"
        # Same for the GoogleTest hand-off: these entries are conditional, so a
        # value that stops being forwarded must not linger in the sub-build's
        # cache and quietly keep resolving.
        "-UGTest_DIR"
        "-UFETCHCONTENT_SOURCE_DIR_GOOGLETEST"
        "-UEXAMPLE_PROVIDER_GTEST_VERSION"
        ${EXAMPLE_ENGINE_PLUGIN_CLANG_TIDY_CMAKE_ARGS}
    DEPENDS ${_example_plugin_depends}
    INSTALL_COMMAND ""
)

block(SCOPE_FOR VARIABLES)
    ExternalProject_Get_Property(example_engine_plugin BINARY_DIR)

    # Copy example provider executables and plugin DLL to main bin directory for DLL resolution on Windows
    add_custom_command(
        TARGET example_engine_plugin POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${BINARY_DIR}/bin/hipdnn_example_provider_unit_tests${CMAKE_EXECUTABLE_SUFFIX}"
            "${CMAKE_BINARY_DIR}/${CMAKE_INSTALL_BINDIR}/hipdnn_example_provider_unit_tests${CMAKE_EXECUTABLE_SUFFIX}"
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${BINARY_DIR}/bin/hipdnn_example_provider_sample${CMAKE_EXECUTABLE_SUFFIX}"
            "${CMAKE_BINARY_DIR}/${CMAKE_INSTALL_BINDIR}/hipdnn_example_provider_sample${CMAKE_EXECUTABLE_SUFFIX}"
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${BINARY_DIR}/bin/${CMAKE_SHARED_LIBRARY_PREFIX}example_provider_plugin${CMAKE_SHARED_LIBRARY_SUFFIX}"
            "${CMAKE_BINARY_DIR}/${CMAKE_INSTALL_BINDIR}/${CMAKE_SHARED_LIBRARY_PREFIX}example_provider_plugin${CMAKE_SHARED_LIBRARY_SUFFIX}"
        COMMENT "Copying example provider executables and plugin DLL to superbuild bin directory"
    )

    add_test(
        NAME hipdnn_example_provider_unit_tests
        COMMAND ${CMAKE_BINARY_DIR}/${CMAKE_INSTALL_BINDIR}/hipdnn_example_provider_unit_tests
    )

    add_test(
        NAME hipdnn_example_provider_sample
        COMMAND ${CMAKE_BINARY_DIR}/${CMAKE_INSTALL_BINDIR}/hipdnn_example_provider_sample
    )

    # These example-provider tests are registered after the categorization block above,
    # so they cannot join HIPDNN_SAMPLE_TEST_TARGETS. Label them directly via the YAML.
    if(COMMAND apply_ctest_category_labels)
        foreach(_hipdnn_example_provider_test
                hipdnn_example_provider_unit_tests hipdnn_example_provider_sample)
            apply_ctest_category_labels(
                "${CMAKE_CURRENT_SOURCE_DIR}/test_categories.yaml"
                EXPLICIT_TESTS ${_hipdnn_example_provider_test}
            )
        endforeach()
    endif()

    if(TEST_ENVIRONMENT)
        set_tests_properties(hipdnn_example_provider_unit_tests hipdnn_example_provider_sample
            PROPERTIES ENVIRONMENT "${TEST_ENVIRONMENT}")
    endif()
    # PATH prepends (Windows ASAN runtime / ROCm / build DLL dirs) via ENVIRONMENT_MODIFICATION so
    # the runtime PATH is extended, not replaced, without ';' colliding with the list separator.
    if(TEST_ENVIRONMENT_MODIFICATION)
        set_tests_properties(hipdnn_example_provider_unit_tests hipdnn_example_provider_sample
            PROPERTIES ENVIRONMENT_MODIFICATION "${TEST_ENVIRONMENT_MODIFICATION}")
    endif()
    # Clear the build-local MIOpen cache before these run (ASAN builds only).
    if(HIPDNN_TEST_MIOPEN_CACHE_DIR)
        set_tests_properties(hipdnn_example_provider_unit_tests hipdnn_example_provider_sample
            PROPERTIES FIXTURES_REQUIRED hipdnn_clear_miopen_test_cache)
    endif()
endblock()
hipdnn_apply_long_path_manifest()
