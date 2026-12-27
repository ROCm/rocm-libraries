# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

# ApplicabilityPool runs worker threads.
find_package(Threads REQUIRED)

# OBJECT library with all implementation
add_library(
    hip_kernel_provider_impl OBJECT
    core/ApplicabilityManager.cpp
    core/ApplicabilityPool.cpp
    core/Handle.cpp
    core/Container.cpp
    core/PluginPublic.cpp
    core/Utils.cpp
    compilation/Kernel.cpp
    compilation/Program.cpp
    utilities/Digest.cpp
    utilities/sha256.cpp
)

add_subdirectory(engines)

# --- kpack C runtime library (needed by ASM SDPA and/or kernel ingestor) ---
# find_package lives here (not in asm_sdpa_engine/) so the imported target is
# visible to _impl, _private, and the shared hip_kernel_provider.
set(KPACK_NEEDED FALSE)
if(ENABLE_ASM_SDPA_ENGINE OR HIPDNN_ENABLE_KERNEL_INGESTOR)
    set(KPACK_NEEDED TRUE)
    if(NOT TARGET rocm::rocm_kpack)
        find_package(rocm-kpack CONFIG REQUIRED)
    endif()
endif()

target_include_directories(hip_kernel_provider_impl PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_LIST_DIR}/../include
    ${CMAKE_BINARY_DIR}
    ${CMAKE_CURRENT_BINARY_DIR}/engines/
)

dnn_provider_generate_version_header(hip_kernel_provider hip_kernel_provider_impl ${CMAKE_CURRENT_LIST_DIR}/..)
target_link_libraries(hip_kernel_provider_impl PUBLIC hip::host hipdnn_data_sdk hipdnn_flatbuffers_sdk hipdnn_plugin_sdk hiprtc::hiprtc Threads::Threads)
if(KPACK_NEEDED)
    target_link_libraries(hip_kernel_provider_impl PRIVATE rocm::rocm_kpack)
    if(NOT WIN32)
        target_link_libraries(hip_kernel_provider_impl PRIVATE dl)
    endif()
endif()

target_compile_options(hip_kernel_provider_impl PRIVATE ${HIPDNN_WARNING_COMPILE_OPTIONS})
set_target_properties(hip_kernel_provider_impl PROPERTIES
    CXX_VISIBILITY_PRESET hidden
    POSITION_INDEPENDENT_CODE ON
)
clang_tidy_check(hip_kernel_provider_impl)
add_clang_tidy_custom_target()

# Static library for unit tests to link against (provides access to internal implementation)
add_library(hip_kernel_provider_private STATIC
    $<TARGET_OBJECTS:hip_kernel_provider_impl>
)
target_include_directories(hip_kernel_provider_private PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_BINARY_DIR}/include
)
target_link_libraries(hip_kernel_provider_private PUBLIC hipdnn_data_sdk hipdnn_flatbuffers_sdk hipdnn_plugin_sdk hiprtc::hiprtc hip_kernel_provider_impl)
if(ENABLE_ASM_SDPA_ENGINE)
    target_compile_definitions(hip_kernel_provider_private PUBLIC HIPDNN_ENGINE_ASM_SDPA=1)
endif()
if(KPACK_NEEDED)
    target_link_libraries(hip_kernel_provider_private PUBLIC rocm::rocm_kpack)
    if(NOT WIN32)
        target_link_libraries(hip_kernel_provider_private PUBLIC dl)
    endif()
endif()

if(ENABLE_HIP_FLASH2_ENGINE)
    # Precompiled-kernel engine: compile the host-side engine/plan sources into the
    # provider object library. HipFlash2FwdPlan.hip is intentionally excluded (it is
    # the offline source for the shipped .co files and needs rocWMMA headers).
    target_sources(hip_kernel_provider_impl PRIVATE
        engines/hip_flash2_engine/HipFlash2Engine.cpp
        engines/hip_flash2_engine/HipFlash2FwdPlan.cpp
        engines/hip_flash2_engine/HipFlash2FwdPlanBuilder.cpp)
    target_compile_definitions(hip_kernel_provider_impl PRIVATE
        HIPDNN_ENGINE_HIP_FLASH2
        HIP_FLASH2_KERNEL_DIR="${CMAKE_INSTALL_PREFIX}/${HIPDNN_RELATIVE_INSTALL_PLUGIN_ENGINE_DIR}/hip_kernel_provider/hip_flash2_kernels")
    target_compile_definitions(hip_kernel_provider_private PUBLIC HIPDNN_ENGINE_HIP_FLASH2=1)
    # Defect E fix: copy .co files to build tree so build-tree test runs work without
    # manual HIP_FLASH2_KERNEL_DIR export (mirrors asm_sdpa_engine pattern)
    # Copy every .co present, not just the legacy object: naming only the
    # legacy one meant a build-tree ctest could never exercise a variant even
    # when the install was correct (S. Reeder had to stage objects by hand to
    # test the dispatcher at all).
    file(GLOB _f2_build_cos
         ${CMAKE_CURRENT_SOURCE_DIR}/engines/hip_flash2_engine/kernels/*.co)
    file(COPY ${_f2_build_cos}
        DESTINATION ${CMAKE_CURRENT_BINARY_DIR}/hip_flash2_kernels)
    # Override HIP_FLASH2_KERNEL_DIR at test time to point to build tree
    set(HIP_FLASH2_KERNEL_DIR_BUILD "${CMAKE_CURRENT_BINARY_DIR}/hip_flash2_kernels"
        CACHE STRING "Build-tree path for Flash2 .co kernels (for test runs)")
endif()
if(HIPDNN_ENABLE_KERNEL_INGESTOR)
    target_compile_definitions(hip_kernel_provider_private PUBLIC HIPDNN_ENABLE_KERNEL_INGESTOR=1)
    # Only the install path is compiled in. Baking the build tree in as well would ship an
    # absolute path from this machine inside the plugin and prefer it on any host where it
    # happened to exist, which also means nothing would ever exercise the installed copy.
    # Build-tree runs set HIPDNN_DESCRIPTOR_DIR instead; the test targets do it for ctest.
    target_compile_definitions(hip_kernel_provider_impl PRIVATE
        HIPKERNELPROVIDER_DESCRIPTOR_INSTALL_DIR="${CMAKE_INSTALL_PREFIX}/${HIPDNN_RELATIVE_INSTALL_PLUGIN_ENGINE_DIR}/${HIPKERNELPROVIDER_DESCRIPTOR_SUBDIR}"
        # Container.cpp resolves this relative to the loaded .so first, so a
        # DESTDIR-staged, relocated, or repackaged install still finds its own
        # descriptors; HIPKERNELPROVIDER_DESCRIPTOR_INSTALL_DIR above is only its fallback.
        HIPKERNELPROVIDER_DESCRIPTOR_SUBDIR="${HIPKERNELPROVIDER_DESCRIPTOR_SUBDIR}"
    )

    # The kpack kernel source adapter, and the loader for saved code objects. Listed here
    # rather than beside Kernel.cpp above because they do not compile without the
    # ingestor: KpackArchive.cpp is the only translation unit in the provider that
    # includes <rocm_kpack/kpack.h>.
    target_sources(hip_kernel_provider_impl PRIVATE
        compilation/CodeObjectLoad.cpp
        compilation/KpackArchive.cpp
        compilation/KpackKernelLoader.cpp
        compilation/KpackProgram.cpp
    )

    # The plan serialization hooks. They save and load only ingestor plans, so a build
    # without the ingestor exports none of them.
    target_sources(hip_kernel_provider_impl PRIVATE
        core/PluginSerialization.cpp
    )
endif()

# hip_kernel_provider - SHARED library (the actual plugin)
add_library(hip_kernel_provider SHARED
    $<TARGET_OBJECTS:hip_kernel_provider_impl>
)
target_link_libraries(hip_kernel_provider PRIVATE hipdnn_data_sdk hipdnn_flatbuffers_sdk hipdnn_plugin_sdk hiprtc::hiprtc hip::host Threads::Threads)
if(KPACK_NEEDED)
    # $<TARGET_OBJECTS:...> carries no link interface, so the plugin has to name
    # the kpack reader itself (same for _private above).
    target_link_libraries(hip_kernel_provider PRIVATE rocm::rocm_kpack)
    if(NOT WIN32)
        target_link_libraries(hip_kernel_provider PRIVATE dl)
    endif()
endif()

if(HIPDNN_ENABLE_KERNEL_INGESTOR)
    set(_hkp_sdpa_dir "${CMAKE_CURRENT_SOURCE_DIR}/engines/gfx1250_sdpa_engine")
    target_sources(hip_kernel_provider_impl PRIVATE
        "${_hkp_sdpa_dir}/Gfx1250SplitKvPlan.cpp"
        "${_hkp_sdpa_dir}/Gfx1250SingleVisibleBackwardPlan.cpp"
        "${_hkp_sdpa_dir}/Gfx1250ShortMhaBackwardPlan.cpp"
        "${_hkp_sdpa_dir}/Gfx1250Fp32BackwardPlan.cpp"
        "${_hkp_sdpa_dir}/Gfx1250SdpaLaunchers.cpp")
    target_compile_definitions(hip_kernel_provider_impl PRIVATE HIPDNN_FLYDSL_GFX1250_BWD_PITCH)
    target_compile_definitions(hip_kernel_provider_private PUBLIC HIPDNN_FLYDSL_GFX1250_BWD_PITCH)
endif()

if(NOT WIN32)
    target_link_libraries(hip_kernel_provider PRIVATE "-Xlinker --exclude-libs=ALL")
endif()

target_compile_options(hip_kernel_provider PRIVATE ${HIPDNN_WARNING_COMPILE_OPTIONS})
# Prefer the adjacent install/prefix lib/ directory so plain `cmake --install` trees stay
# relocatable without hardcoding ${ROCM_PATH}/lib. TheRock overwrites INSTALL_RPATH via its
# global post-subproject hook.
set(_hkp_plugin_build_with_install_rpath FALSE)
if(CMAKE_INSTALL_RPATH_USE_LINK_PATH AND NOT DEFINED THEROCK_SUBPROJECT_TARGET)
    set(_hkp_plugin_build_with_install_rpath TRUE)
endif()
set_target_properties(
    hip_kernel_provider
    PROPERTIES CXX_VISIBILITY_PRESET hidden
               LIBRARY_OUTPUT_DIRECTORY "${HIPDNN_BUILD_PLUGIN_ENGINE_DIR}"
               RUNTIME_OUTPUT_DIRECTORY "${HIPDNN_BUILD_PLUGIN_ENGINE_DIR}"
               ARCHIVE_OUTPUT_DIRECTORY "${HIPDNN_BUILD_PLUGIN_ENGINE_DIR}"
               INSTALL_RPATH "\$ORIGIN/../.."
               BUILD_WITH_INSTALL_RPATH ${_hkp_plugin_build_with_install_rpath}
)

# Set RPATH origin for TheRock integration
set_target_properties(hip_kernel_provider PROPERTIES
    THEROCK_INSTALL_RPATH_ORIGIN "lib/hipdnn_plugins/engines")

# ============================================================================
# Tests
# ============================================================================
if(HIPKERNELPROVIDER_ENABLE_TESTS)

    # Bundle filters for the attention engines' external integration checks below and
    # their GPU-reference targets in integration_tests/. Under YAML categorization the
    # checks' CTest suites select from each engine's
    # ../hipkernel_Gfx9*Attention*_test_categories_integration.yaml instead, and
    # ../descriptor-packaging/tests/test_attention_bundle_filters.py fails on a mismatch.
    # The SdpaFwdPlan bundles are the generic SDPA forward tests every SDPA engine runs.
    # The GPU-reference targets use the same filters and run every SdpaFwdPlan case on purpose:
    # they check each attention engine against the GPU reference on the full set.
    string(JOIN ":" HKP_SDPA_FWD_DEFAULT_GTEST_FILTER
        "quick_SdpaFwd_Default.*" "standard_SdpaFwd_Default.*"
        "comprehensive_SdpaFwd_Default.*" "full_SdpaFwd_Default.*"
        "quick_SdpaFwdPlan_*" "standard_SdpaFwdPlan_*"
        "comprehensive_SdpaFwdPlan_*" "full_SdpaFwdPlan_*")
    # Plus the dense BSHD stats (LSE) bundles: no other SdpaFwd bundle binds a stats
    # output Gfx942AttentionDense serves.
    set(HKP_GFX942_ATTENTION_DENSE_GTEST_FILTER
        "${HKP_SDPA_FWD_DEFAULT_GTEST_FILTER}:*_SdpaFwd_bshd_*_stats_*")
    # Plus the BSHD stats bundles the gfx950 unified engines' LSE-on twins serve. The
    # gfx950 rows share one categories YAML, so they share this filter.
    set(HKP_GFX950_ATTENTION_GTEST_FILTER
        "${HKP_SDPA_FWD_DEFAULT_GTEST_FILTER}:*_SdpaFwd_BshdStats.*")

    # The engine-pinned attention engines, each with an external integration check below,
    # a GPU-reference target in integration_tests/ and a census in tests/. Six fields per
    # engine: <arch> <snake slug> <engine local name> <bundle filter variable>, then its
    # TOML under ../config/ and its categories YAML variable from ../CMakeLists.txt.
    # test_attention_bundle_filters.py reads the rows to pair each filter with its YAML.
    set(HKP_PINNED_ATTENTION_ENGINES
        gfx950 dense Gfx950AttentionDense HKP_GFX950_ATTENTION_GTEST_FILTER
            hipkernel_Gfx950Attention.toml
            HIPKERNELPROVIDER_GFX950_ATTENTION_INTEGRATION_CATEGORIES_YAML
        gfx950 unified_2d Gfx950AttentionUnified2D HKP_GFX950_ATTENTION_GTEST_FILTER
            hipkernel_Gfx950Attention.toml
            HIPKERNELPROVIDER_GFX950_ATTENTION_INTEGRATION_CATEGORIES_YAML
        gfx950 unified_3d Gfx950AttentionUnified3D HKP_GFX950_ATTENTION_GTEST_FILTER
            hipkernel_Gfx950Attention.toml
            HIPKERNELPROVIDER_GFX950_ATTENTION_INTEGRATION_CATEGORIES_YAML
        gfx942 unified_3d Gfx942AttentionUnified3d HKP_SDPA_FWD_DEFAULT_GTEST_FILTER
            hipkernel_Gfx942AttentionUnified3d.toml
            HIPKERNELPROVIDER_GFX942_ATTENTION_UNIFIED_3D_INTEGRATION_CATEGORIES_YAML
        gfx942 unified_2d Gfx942AttentionUnified2D HKP_SDPA_FWD_DEFAULT_GTEST_FILTER
            hipkernel_Gfx942AttentionUnified2D.toml
            HIPKERNELPROVIDER_GFX942_ATTENTION_UNIFIED_2D_INTEGRATION_CATEGORIES_YAML
        gfx942 dense Gfx942AttentionDense HKP_GFX942_ATTENTION_DENSE_GTEST_FILTER
            hipkernel_Gfx942AttentionDense.toml
            HIPKERNELPROVIDER_GFX942_ATTENTION_DENSE_INTEGRATION_CATEGORIES_YAML
    )

    # The SdpaBackward bundles hipkernel:AttentionGeneralBwd's external integration entry
    # serves, and the engines whose entry is written out by hand below rather than read from
    # a table row: <bundle filter variable> <categories YAML variable> per engine.
    # test_attention_bundle_filters.py reads these pairs as well as the table's.
    string(JOIN ":" HKP_ATTENTION_GENERAL_BWD_GTEST_FILTER
        "quick_SdpaBackward_*.*" "standard_SdpaBackward_*.*"
        "comprehensive_SdpaBackward_*.*" "full_SdpaBackward_*.*")
    set(HKP_HANDWRITTEN_ATTENTION_ENGINES
        HKP_ATTENTION_GENERAL_BWD_GTEST_FILTER
            HIPKERNELPROVIDER_ATTENTION_GENERAL_BWD_INTEGRATION_CATEGORIES_YAML
    )

    add_subdirectory(tests)
    add_subdirectory(integration_tests)

    if(NOT TARGET hipdnn_integration_tests)
        find_package(hipdnn_integration_tests CONFIG QUIET)
    endif()

    set(DNN_PROVIDER_TEST_RUN_DEPENDS hip_kernel_provider_tests hip_kernel_provider_integration_tests)
    if(TARGET hipdnn_integration_tests)
        list(APPEND DNN_PROVIDER_TEST_RUN_DEPENDS hip_kernel_provider hipdnn_integration_tests)
    endif()

    # Keep this after all build folders have been added so they have a chance to register their tests
    # using add_*_test_target()
    if(HIPKERNELPROVIDER_ENABLE_COVERAGE)
        finalize_test_targets("${PROJECT_NAME}" ENABLE_COVERAGE)
    else()
        finalize_test_targets("${PROJECT_NAME}")
    endif()

    if(HIPKERNELPROVIDER_YAML_CATEGORIZATION_ENABLED)
        enable_testing()
        file(MAKE_DIRECTORY "${PROJECT_BINARY_DIR}/staging")
        # Install-time CTestTestfile uses relative paths so `ctest` can run from the
        # installed location (bin/hip_kernel_provider/) and reach ../hip_kernel_provider_tests etc.
        set(HIPKERNELPROVIDER_CTEST_INSTALL_FILE "${CMAKE_CURRENT_BINARY_DIR}/install_CTestTestfile.cmake")
        file(WRITE "${HIPKERNELPROVIDER_CTEST_INSTALL_FILE}"
[=[
# This is a test file generated by hip-kernel-provider for install time.
# Tests are defined with relative paths to work in the installed location.
]=]
        )
        # The GTest YAML applies to both test binaries; each call appends its category suites
        # (e.g. hip_kernel_provider_tests_quick_suite, hip_kernel_provider_integration_tests_quick_suite)
        # to the same install-time CTestTestfile.cmake. ENVIRONMENT forwards the CMake-side
        # TEST_ENVIRONMENT (ASAN symbolizer path, coverage LLVM_PROFILE_FILE, set by
        # dnn-providers/cmake/Sanitizers.cmake / _build_test_environment_list_internal) to
        # every generated suite; without it those suites run unsanitized/uninstrumented.
        # The per-target published variable is that same ambient set merged with anything
        # passed to add_unit_test_target() -- HIPDNN_DESCRIPTOR_DIR, without which the
        # descriptor-backed engines are absent and every test that reads one fails.
        apply_test_category_labels(
            hip_kernel_provider_tests
            "${HIPKERNELPROVIDER_GTEST_CATEGORIES_YAML}"
            "${PROJECT_BINARY_DIR}/staging"
            "${HIPKERNELPROVIDER_CTEST_INSTALL_FILE}"
            ENVIRONMENT ${hip_kernel_provider_tests_TEST_ENVIRONMENT}
            ENVIRONMENT_MODIFICATION ${TEST_ENVIRONMENT_MODIFICATION}
        )
        # hip_kernel_provider_integration_tests_TEST_ENVIRONMENT is TEST_ENVIRONMENT
        # merged with any per-target ENVIRONMENT passed to add_integration_test_target(),
        # published by dnn-providers/cmake/Tests.cmake since the raw test name below is
        # never itself registered as a CTest test in this YAML-categorized mode.
        apply_test_category_labels(
            hip_kernel_provider_integration_tests
            "${HIPKERNELPROVIDER_GTEST_CATEGORIES_YAML}"
            "${PROJECT_BINARY_DIR}/staging"
            "${HIPKERNELPROVIDER_CTEST_INSTALL_FILE}"
            ENVIRONMENT ${hip_kernel_provider_integration_tests_TEST_ENVIRONMENT}
            ENVIRONMENT_MODIFICATION ${TEST_ENVIRONMENT_MODIFICATION}
        )
    endif()

    # Graph-capture lanes. Every engine that reports SUPPORTS_GRAPH_CAPTURE and has an
    # external integration lane below gets a sibling lane, pinned to the same engine, that
    # runs a few quick bundle suites with --graph-capture: each case the engine verifies is
    # also captured into a HIP graph, replayed, and verified again. A further lane per
    # engine passes --graph-capture-first-execute instead, for the first execute of a
    # freshly built plan. The suites are GRAPH_CAPTURE_test_categories_integration.yaml
    # (GRAPH_CAPTURE_FIRST_EXECUTE_test_categories_integration.yaml for the second lane)
    # under YAML categorization and this filter otherwise; keep them in step.
    set(HKP_GRAPH_CAPTURE_GTEST_FILTER
        "quick_Batchnorm_Default.*"
        "quick_BatchnormBackward_Default.*"
        "quick_BatchnormInference_Default.*"
        "quick_Layernorm_Default.*"
        "quick_LayernormBackward_Default.*"
        "quick_ResampleFwd_Default.*"
        "quick_ResampleBwd_Default.*"
        "quick_RMSNorm_Default.*"
        "quick_RMSNorm_Variant2.*"
        "quick_RMSNorm_Variant3.*"
        "quick_RMSNormBackward_Variant2.*"
        "quick_PRelu_ForwardBackward.*"
        "quick_StandalonePointwise_*.*"
        "quick_SdpaFwd_*.*"
        "quick_SdpaBackward_*.*"
        "-*DISABLED*"
        "quick_SdpaBackward_*_fwd_pair*"
        "*_SdpaFwd_bhsd_fp16_hd128_causal_gqa4_Small.*"
        "*_SdpaFwd_bhsd_fp16_hd128_causal_mha_Small.*"
    )

    # _hkp_add_graph_capture_lane_variant(<lane> <flag> <categories yaml> <stem>
    #                                     <install test file> <lane arguments>...)
    #   Registers <stem>-<lane>-external-integration-check, which passes <flag>.
    function(_hkp_add_graph_capture_lane_variant lane flag categories_yaml stem install_test_file)
        cmake_parse_arguments(PARSE_ARGV 5 CAPTURE "" "REQUIRE_VERIFIED_ON_ARCH" "")
        set(_capture_args ${flag})
        if(CAPTURE_REQUIRE_VERIFIED_ON_ARCH)
            list(APPEND _capture_args --require-verified-on-arch "${CAPTURE_REQUIRE_VERIFIED_ON_ARCH}")
        endif()
        set(_category_args "")
        if(HIPKERNELPROVIDER_YAML_CATEGORIZATION_ENABLED)
            list(APPEND _category_args
                TEST_CATEGORIES_YAML "${categories_yaml}"
                INSTALL_TEST_FILE "${install_test_file}"
                TEST_NAME_PREFIX ${stem}-${lane}-external-integration
            )
        endif()
        add_external_integration_test_target(
            TARGET_NAME    ${stem}-${lane}-external-integration-check
            PLUGIN_TARGET  hip_kernel_provider
            EXTRA_ARGS     ${_capture_args}
            GTEST_FILTER   ${HKP_GRAPH_CAPTURE_GTEST_FILTER}
            ENVIRONMENT    ${TEST_ENVIRONMENT}
            ENVIRONMENT_MODIFICATION ${TEST_ENVIRONMENT_MODIFICATION}
            ${CAPTURE_UNPARSED_ARGUMENTS}
            ${_category_args}
        )
    endfunction()

    # _hkp_add_graph_capture_lane(<stem> <install test file> <lane arguments>...)
    #   Registers <stem>-graph-capture-external-integration-check and
    #   <stem>-graph-capture-first-execute-external-integration-check. The second passes
    #   --graph-capture-first-execute: it captures the first execute of a freshly built
    #   plan in every stream capture mode, with the same suites. The lane arguments are
    #   those of the engine's own lane (engine, TOML, reference executor, install routing);
    #   <install test file> receives the categorized suites, as the engine's own lane's do.
    function(_hkp_add_graph_capture_lane stem install_test_file)
        _hkp_add_graph_capture_lane_variant(graph-capture --graph-capture
            "${HIPKERNELPROVIDER_GRAPH_CAPTURE_INTEGRATION_CATEGORIES_YAML}"
            ${stem} "${install_test_file}" ${ARGN})
        _hkp_add_graph_capture_lane_variant(graph-capture-first-execute --graph-capture-first-execute
            "${HIPKERNELPROVIDER_GRAPH_CAPTURE_FIRST_EXECUTE_INTEGRATION_CATEGORIES_YAML}"
            ${stem} "${install_test_file}" ${ARGN})
    endfunction()

    if(TARGET hipdnn_integration_tests)
        # The provider's pre-registered CTest tests (not GTest binaries) are labeled via
        # apply_ctest_category_labels()/HIP_KERNEL_PROVIDER_test_categories_external.yaml.
        if(HIPKERNELPROVIDER_YAML_CATEGORIZATION_ENABLED)
            if(HIPKERNELPROVIDER_CTEST_INSTALL_FILE)
                # Fold the staged add_test() into the labeled file before labeling;
                # apply_ctest_category_labels() scans the file's add_test() names.
                get_property(_external_staging GLOBAL
                    PROPERTY "EXTERNAL_TEST_INSTALL_STAGING_hip_kernel_provider"
                )
                if(_external_staging)
                    file(APPEND "${HIPKERNELPROVIDER_CTEST_INSTALL_FILE}"
                         "\n# External integration test (cross-provider suite)\n${_external_staging}"
                    )
                endif()
                # Consumed. A second drain further down catches external targets
                # registered below this point; emptying the property here is what stops
                # that pass re-emitting everything above.
                set_property(GLOBAL PROPERTY
                    "EXTERNAL_TEST_INSTALL_STAGING_hip_kernel_provider" "")
                # Install tree.
                apply_ctest_category_labels(
                    "${HIPKERNELPROVIDER_CTEST_CATEGORIES_YAML}"
                    "${HIPKERNELPROVIDER_CTEST_INSTALL_FILE}"
                )
                # Also apply rocKE's pre-registered CTest categories now that
                # the platform's staged add_test() entries (folded above) are
                # present in the file. This overwrites -- rather than merges
                # with -- the ad hoc "ckc;unit;host" / "ckc;python;..." labels
                # rocke/platform/CMakeLists.txt bakes into its install text:
                # ctest's install-tree script interpreter only honors the
                # last set_tests_properties() call per test, and
                # quick/standard/comprehensive/full is the RFC0010-standardized
                # replacement for those ad hoc tags (see ALMIOPEN-2278).
                apply_ctest_category_labels(
                    "${ROCKE_ENGINE_CTEST_CATEGORIES_YAML}"
                    "${HIPKERNELPROVIDER_CTEST_INSTALL_FILE}"
                )
            endif()
        endif()
    else()
        message(STATUS "hipdnn_integration_tests not found - skipping external-integration-check")
    endif()

    set(_pointwise_available FALSE)
    if(HIPDNN_ENABLE_KERNEL_INGESTOR)
        hkp_product_offers_engine(_pointwise_available "hipkernel:StandalonePointwise")
    endif()
    if(_pointwise_available AND TARGET hipdnn_integration_tests)
        set(_pointwise_external_category_args "")
        if(HIPKERNELPROVIDER_YAML_CATEGORIZATION_ENABLED)
            list(APPEND _pointwise_external_category_args
                TEST_CATEGORIES_YAML "${CMAKE_CURRENT_SOURCE_DIR}/../hipkernel_StandalonePointwise_test_categories_integration.yaml"
                INSTALL_TEST_FILE "${HIPKERNELPROVIDER_CTEST_INSTALL_FILE}"
                TEST_NAME_PREFIX ${PROJECT_NAME}-standalone-pointwise-external-integration
                ENVIRONMENT ${TEST_ENVIRONMENT}
                ENVIRONMENT_MODIFICATION ${TEST_ENVIRONMENT_MODIFICATION}
            )
        endif()
        add_external_integration_test_target(
            TARGET_NAME ${PROJECT_NAME}-standalone-pointwise-external-integration-check
            PLUGIN_TARGET hip_kernel_provider
            ENGINE_NAME "hipkernel:StandalonePointwise"
            INSTALL_SUBDIR hip_kernel_provider
            TEST_CONFIG ${CMAKE_CURRENT_SOURCE_DIR}/../config/hipkernel_StandalonePointwise.toml
            ${_pointwise_external_category_args}
        )
        _hkp_add_graph_capture_lane(${PROJECT_NAME}-standalone-pointwise "${HIPKERNELPROVIDER_CTEST_INSTALL_FILE}"
            ENGINE_NAME    "hipkernel:StandalonePointwise"
            INSTALL_SUBDIR hip_kernel_provider
            TEST_CONFIG    ${CMAKE_CURRENT_SOURCE_DIR}/../config/hipkernel_StandalonePointwise.toml
        )
    elseif(HIPDNN_ENABLE_KERNEL_INGESTOR AND NOT _pointwise_available)
        message(STATUS
            "hipkernel:StandalonePointwise is not shipped by this descriptor configuration - skipping standalone-pointwise-external-integration-check")
    endif()

    # The HIP MLOps operations on the kernel ingestor, one engine per primary operation, which
    # serve the bundles the retired HIP_MLOPS_ENGINE served. Each gets an external integration
    # lane pinned to it, over the bundle folders of the graphs it serves, with
    # ../config/hipkernel_<engine>.toml and, under YAML categorization,
    # ../hipkernel_<engine>_test_categories_integration.yaml, whose patterns name the same
    # folders; ../descriptor-packaging/tests/test_mlops_bundle_filters.py fails on a mismatch.
    # Three fields per engine: its HipMlops descriptor folder, its engine local name and its
    # bundle folders, comma-separated.
    #
    # Gated, like the standalone pointwise lane above, on the `product` root offering the
    # engine, so a build whose root ships other descriptors reads as absent rather than
    # failing on a missing engine. The kernels compile at run time for any architecture, so
    # the entries go to the common arch-neutral file, as that lane's does.
    #
    # GTEST_FILTER, ENVIRONMENT and ENVIRONMENT_MODIFICATION belong in the call for the
    # reason the attention entries below give: a legacy-label build would otherwise run the
    # whole bundle tree pinned to the engine, without TEST_ENVIRONMENT.
    #
    # Every one of these engines reports supports_graph_capture, and the shared graph-capture
    # suites (HKP_GRAPH_CAPTURE_GTEST_FILTER) name a quick bundle suite each engine in
    # _hkp_mlops_graph_capture_engines serves, so each gets a graph-capture lane. An engine
    # added there needs a suite it serves in that filter, or its lane would select nothing.
    set(HKP_MLOPS_INGESTOR_ENGINES
        prelu               PRelu              PRelu
        resample_fwd        ResampleFwd        ResampleFwd
        resample_bwd        ResampleBwd        ResampleBwd
        layernorm_fwd       LayernormFwd       Layernorm
        layernorm_bwd       LayernormBwd       LayernormBackward
        rms_norm_fwd        RmsNormFwd         RMSNorm,RMSNormPointwise
        rms_norm_bwd        RmsNormBwd         RMSNormBackward,PointwiseRMSNormBackward
        batchnorm_inference BatchnormInference BatchnormInference,BatchnormFwdInference,BatchnormInferenceAttributesVarianceExt,BatchnormInferenceAttributesVarianceExtPointwise,BatchnormInferencePointwise
        batchnorm_training  BatchnormTraining  Batchnorm,BatchnormPointwise
        batchnorm_backward  BatchnormBackward  BatchnormBackward,BatchnormInferencePointwiseBatchnormBackward
    )
    set(_hkp_mlops_graph_capture_engines
        ResampleFwd ResampleBwd LayernormFwd LayernormBwd RmsNormFwd RmsNormBwd
        BatchnormInference BatchnormTraining BatchnormBackward PRelu)
    if(HIPDNN_ENABLE_KERNEL_INGESTOR AND TARGET hipdnn_integration_tests)
        set(_engines ${HKP_MLOPS_INGESTOR_ENGINES})
        while(_engines)
            list(POP_FRONT _engines _snake _local _folders)
            string(REPLACE "_" "-" _dash "${_snake}")
            set(_stem ${PROJECT_NAME}-mlops-${_dash})

            set(_available FALSE)
            hkp_product_offers_engine(_available "hipkernel:${_local}")
            if(NOT _available)
                message(STATUS "hipkernel:${_local} is not shipped by this descriptor "
                               "configuration - skipping ${_stem}-external-integration-check")
                continue()
            endif()

            string(REPLACE "," ";" _folders "${_folders}")
            set(_filter "")
            foreach(_tier IN ITEMS quick standard comprehensive full)
                foreach(_folder IN LISTS _folders)
                    list(APPEND _filter "${_tier}_${_folder}_*.*")
                endforeach()
            endforeach()
            list(JOIN _filter ":" _filter)

            set(_config "${CMAKE_CURRENT_SOURCE_DIR}/../config/hipkernel_${_local}.toml")
            set(_lane_environment ${TEST_ENVIRONMENT})
            if(_local STREQUAL "PRelu")
                # Keep the two-case lane intact when CI shards every GTest binary.
                list(APPEND _lane_environment GTEST_TOTAL_SHARDS=1 GTEST_SHARD_INDEX=0)
            endif()
            set(_category_args "")
            if(HIPKERNELPROVIDER_YAML_CATEGORIZATION_ENABLED)
                list(APPEND _category_args
                    TEST_CATEGORIES_YAML "${CMAKE_CURRENT_SOURCE_DIR}/../hipkernel_${_local}_test_categories_integration.yaml"
                    INSTALL_TEST_FILE "${HIPKERNELPROVIDER_CTEST_INSTALL_FILE}"
                    TEST_NAME_PREFIX ${_stem}-external-integration
                )
            endif()
            add_external_integration_test_target(
                TARGET_NAME    ${_stem}-external-integration-check
                PLUGIN_TARGET  hip_kernel_provider
                ENGINE_NAME    "hipkernel:${_local}"
                INSTALL_SUBDIR hip_kernel_provider
                TEST_CONFIG    ${_config}
                GTEST_FILTER   "${_filter}"
                ENVIRONMENT    ${_lane_environment}
                ENVIRONMENT_MODIFICATION ${TEST_ENVIRONMENT_MODIFICATION}
                ${_category_args}
            )
            message(STATUS "Created ${_stem}-external-integration-check target")
            if(_local IN_LIST _hkp_mlops_graph_capture_engines)
                _hkp_add_graph_capture_lane(${_stem} "${HIPKERNELPROVIDER_CTEST_INSTALL_FILE}"
                    ENGINE_NAME    "hipkernel:${_local}"
                    INSTALL_SUBDIR hip_kernel_provider
                    TEST_CONFIG    ${_config}
                )
            endif()
        endwhile()
    endif()

    # Not gated on HIPDNN_ENABLE_SDPA: the shared SDPA bundles run through
    # hipdnn_integration_tests either way, and TheRock builds hipDNN with SDPA off, so
    # that gate would leave this engine with no execution coverage in TheRock CI
    # (ALMIOPEN-2767). The provider's own SDPA C++ integration tests stay gated in
    # integration_tests/CMakeLists.txt.
    set(_asm_sdpa_external_category_args "")
    if(HIPKERNELPROVIDER_YAML_CATEGORIZATION_ENABLED AND ENABLE_ASM_SDPA_ENGINE)
        list(APPEND _asm_sdpa_external_category_args
            TEST_CATEGORIES_YAML "${HIPKERNELPROVIDER_ASM_SDPA_INTEGRATION_CATEGORIES_YAML}"
            INSTALL_TEST_FILE "${HIPKERNELPROVIDER_CTEST_INSTALL_FILE}"
            TEST_NAME_PREFIX ${PROJECT_NAME}-asm-sdpa-external-integration
            ENVIRONMENT ${TEST_ENVIRONMENT}
            ENVIRONMENT_MODIFICATION ${TEST_ENVIRONMENT_MODIFICATION}
        )
    endif()

    if(ENABLE_ASM_SDPA_ENGINE AND TARGET hipdnn_integration_tests)
        add_external_integration_test_target(
            TARGET_NAME    ${PROJECT_NAME}-asm-sdpa-external-integration-check
            PLUGIN_TARGET  hip_kernel_provider
            ENGINE_NAME    ASM_SDPA_ENGINE
            INSTALL_SUBDIR hip_kernel_provider
            TEST_CONFIG    ${CMAKE_CURRENT_SOURCE_DIR}/../config/ASM_SDPA_ENGINE.toml
            ${_asm_sdpa_external_category_args}
        )
        message(STATUS "Created ${PROJECT_NAME}-asm-sdpa-external-integration-check target")
        _hkp_add_graph_capture_lane(${PROJECT_NAME}-asm-sdpa "${HIPKERNELPROVIDER_CTEST_INSTALL_FILE}"
            ENGINE_NAME    ASM_SDPA_ENGINE
            INSTALL_SUBDIR hip_kernel_provider
            TEST_CONFIG    ${CMAKE_CURRENT_SOURCE_DIR}/../config/ASM_SDPA_ENGINE.toml
        )

        # Unlike the provider-wide block above, this target does not re-fold
        # EXTERNAL_TEST_INSTALL_STAGING_hip_kernel_provider or re-apply
        # HIPKERNELPROVIDER_CTEST_CATEGORIES_YAML (the provider-wide
        # _external.yaml): that staging/labeling is provider-wide and already
        # applied exactly once above. Re-running it here would re-append the
        # same rocke-staged add_test() entries into
        # HIPKERNELPROVIDER_CTEST_INSTALL_FILE a second time (duplicate CTest
        # test names). ASM_SDPA's own category suites are labeled via
        # TEST_CATEGORIES_YAML/INSTALL_TEST_FILE in
        # _asm_sdpa_external_category_args above.
    elseif(NOT ENABLE_ASM_SDPA_ENGINE)
        message(STATUS "ASM SDPA engine disabled - skipping asm-sdpa-external-integration-check")
    else()
        message(STATUS "hipdnn_integration_tests not found - skipping asm-sdpa-external-integration-check")
    endif()

    # _hkp_census_external_test_file(<out> <arch>)
    #   The per-arch file an engine-pinned entry's categorized suites are appended to, as
    #   INSTALL_TEST_FILE, for hkp_finalize_census_install() to fold into <arch>'s shard:
    #   categorized suites reach the install tree only through that file. Created empty on
    #   first use in each configure, because apply_test_category_labels() appends and a
    #   stale file would carry entries from a previous configure into this one.
    function(_hkp_census_external_test_file out_var arch)
        get_property(_file GLOBAL PROPERTY HKP_CENSUS_EXTERNAL_TEST_FILE_${arch})
        if(NOT _file)
            set(_file "${CMAKE_CURRENT_BINARY_DIR}/census_external_${arch}_CTestTestfile.cmake")
            file(WRITE "${_file}" "")
            set_property(GLOBAL PROPERTY HKP_CENSUS_EXTERNAL_TEST_FILE_${arch} "${_file}")
        endif()
        set(${out_var} "${_file}" PARENT_SCOPE)
    endfunction()

    # The packaged forward AOT-instance engine's own external-integration-check:
    # dnn-providers/integration-tests/integration-test-bundles/*/Gfx950ConvFwd/ claims
    # hipkernel:Gfx950ConvFwdAot, but nothing short of this target checks that claim --
    # IntegrationGpuGfx950ConvFwd.cpp (integration_tests/) is the provider's own suite,
    # built from rocKE's sweep grid directly, and never reads these bundle files. Routed
    # into gfx950's own census shard (INSTALL_DESTINATION/INSTALL_STAGING_KEY) and
    # categorized, like the pinned attention engines below, rather than the common
    # arch-neutral file: without a tier, ctest -L standard never selected it. Gated on
    # hkp_product_ships_engine_for_arch for gfx950: a build whose `product` root ships
    # only another bundle reads as absent rather than a missing-engine failure.
    set(_hkp_conv_fwd_aot_available FALSE)
    if(HIPDNN_ENABLE_KERNEL_INGESTOR)
        hkp_product_ships_engine_for_arch(_hkp_conv_fwd_aot_available "hipkernel:Gfx950ConvFwdAot" gfx950)
    endif()
    if(_hkp_conv_fwd_aot_available AND TARGET hipdnn_integration_tests)
        _hkp_census_external_test_file(_hkp_conv_fwd_aot_shard_ctest gfx950)
        set(_hkp_conv_fwd_aot_config "${CMAKE_CURRENT_SOURCE_DIR}/../config/hipkernel_Gfx950ConvFwdAot.toml")
        hkp_reserve_census_shard(_hkp_conv_fwd_aot_shard_dest gfx950 FILES "${_hkp_conv_fwd_aot_config}")

        set(_hkp_conv_fwd_aot_category_args "")
        if(HIPKERNELPROVIDER_YAML_CATEGORIZATION_ENABLED)
            list(APPEND _hkp_conv_fwd_aot_category_args
                TEST_CATEGORIES_YAML "${HIPKERNELPROVIDER_GFX950_CONV_FWD_AOT_INTEGRATION_CATEGORIES_YAML}"
                INSTALL_TEST_FILE "${_hkp_conv_fwd_aot_shard_ctest}"
                TEST_NAME_PREFIX ${PROJECT_NAME}-gfx950-conv-fwd-aot-external-integration
            )
        endif()

        add_external_integration_test_target(
            TARGET_NAME    ${PROJECT_NAME}-gfx950-conv-fwd-aot-external-integration-check
            PLUGIN_TARGET  hip_kernel_provider
            ENGINE_NAME    "hipkernel:Gfx950ConvFwdAot"
            INSTALL_SUBDIR hip_kernel_provider
            INSTALL_DESTINATION "${_hkp_conv_fwd_aot_shard_dest}"
            INSTALL_STAGING_KEY hkp_census_gfx950
            TEST_CONFIG    "${_hkp_conv_fwd_aot_config}"
            ENVIRONMENT    ${TEST_ENVIRONMENT}
            ENVIRONMENT_MODIFICATION ${TEST_ENVIRONMENT_MODIFICATION}
            ${_hkp_conv_fwd_aot_category_args}
        )
        message(STATUS "Created ${PROJECT_NAME}-gfx950-conv-fwd-aot-external-integration-check target")
    elseif(NOT _hkp_conv_fwd_aot_available)
        message(STATUS "hipkernel:Gfx950ConvFwdAot not shipped by this configuration - "
                       "skipping gfx950-conv-fwd-aot-external-integration-check")
    else()
        message(STATUS "hipdnn_integration_tests not found - skipping "
                       "gfx950-conv-fwd-aot-external-integration-check")
    endif()

    # One engine-pinned external integration entry per HKP_PINNED_ATTENTION_ENGINES engine,
    # serving the bundles its filter variable names (the unified 3D engines serve only
    # their decode, seqlen_q 1, cases and decline the rest).
    #
    # Gated on the same predicate the census uses: the feature flags alone would register
    # an engine-pinned target on a build whose `product` root ships another bundle, where
    # it fails as a missing engine rather than reading as absent. It lives in
    # HkpPackaging.cmake, which only an ingestor build includes -- hence the guard.
    #
    # Route the installed entry and its TOML into the engine's architecture shard, rather
    # than the common arch-neutral file, so pruning to another architecture removes them
    # along with the engine they name; the gpu_ref registration in
    # integration_tests/CMakeLists.txt says why that matters. Reserved per engine rather
    # than earlier so the shard is claimed exactly when something is registered into it.
    # The TOML goes to the reservation as well as TEST_CONFIG; hkp_reserve_census_shard()
    # says why.
    #
    # Both YAML modes. Each gets a common entrypoint further down -- the categorized file,
    # or the one install_provider_ctest_files() writes -- and the discovery stub is
    # appended to whichever it is, so a sharded entry is reachable either way. Both
    # keywords move together: the staging key alone would divert the uncategorized
    # fallback out of the drain that serves that path.
    #
    # GTEST_FILTER, ENVIRONMENT and ENVIRONMENT_MODIFICATION belong in the call rather than
    # in _category_args: that list is populated only under YAML categorization, so anything
    # folded into it is absent from a legacy-label build, which then enumerates the whole
    # bundle tree pinned to this engine and runs without TEST_ENVIRONMENT (ASAN symbolizer,
    # HSA_XNACK).
    #
    # Of these engines only the ones in _graph_capture_attention_engines report
    # SUPPORTS_GRAPH_CAPTURE, so only they get a graph-capture lane.
    set(_graph_capture_attention_engines Gfx950AttentionDense)
    set(_engines ${HKP_PINNED_ATTENTION_ENGINES})
    while(_engines)
        list(POP_FRONT _engines _arch _snake _local _filter_var _toml _categories_var)
        string(REPLACE "_" "-" _dash "${_snake}")
        set(_target ${PROJECT_NAME}-${_arch}-attention-${_dash}-external-integration-check)
        _hkp_census_external_test_file(_shard_ctest ${_arch})

        set(_category_args "")
        if(HIPKERNELPROVIDER_YAML_CATEGORIZATION_ENABLED AND DEFINED ${_categories_var})
            list(APPEND _category_args
                TEST_CATEGORIES_YAML "${${_categories_var}}"
                INSTALL_TEST_FILE "${_shard_ctest}"
                TEST_NAME_PREFIX ${PROJECT_NAME}-${_arch}-attention-${_dash}-external-integration
            )
        endif()

        set(_available FALSE)
        if(HIPDNN_ENABLE_KERNEL_INGESTOR)
            hkp_product_ships_engine_for_arch(_available "hipkernel:${_local}" ${_arch})
        endif()
        if(HIPDNN_ENABLE_KERNEL_INGESTOR AND HIPDNN_ENABLE_SDPA
           AND _available
           AND TARGET hipdnn_integration_tests)
            set(_config "${CMAKE_CURRENT_SOURCE_DIR}/../config/${_toml}")
            hkp_reserve_census_shard(_shard_dest ${_arch} FILES "${_config}")

            add_external_integration_test_target(
                TARGET_NAME    ${_target}
                PLUGIN_TARGET  hip_kernel_provider
                ENGINE_NAME    "hipkernel:${_local}"
                INSTALL_SUBDIR hip_kernel_provider
                INSTALL_DESTINATION "${_shard_dest}"
                INSTALL_STAGING_KEY hkp_census_${_arch}
                TEST_CONFIG    ${_config}
                GTEST_FILTER   "${${_filter_var}}"
                ENVIRONMENT    ${TEST_ENVIRONMENT}
                ENVIRONMENT_MODIFICATION ${TEST_ENVIRONMENT_MODIFICATION}
                ${_category_args}
            )
            message(STATUS "Created ${_target} target")
            if(_local IN_LIST _graph_capture_attention_engines)
                _hkp_add_graph_capture_lane(
                    ${PROJECT_NAME}-${_arch}-attention-${_dash} "${_shard_ctest}"
                    ENGINE_NAME    "hipkernel:${_local}"
                    INSTALL_SUBDIR hip_kernel_provider
                    INSTALL_DESTINATION "${_shard_dest}"
                    INSTALL_STAGING_KEY hkp_census_${_arch}
                    TEST_CONFIG    ${_config}
                )
            endif()
        else()
            message(STATUS "hipkernel:${_local} is not shipped for ${_arch} by this "
                           "configuration - skipping ${_target}")
        endif()
    endwhile()

    # FlyDSL engines against the shared bundles, checked by the GPU reference executor.
    # One entry per engine and architecture it carries content for, routed into that
    # architecture's shard like the attention entries above, so pruning an artifact to other
    # architectures removes it. Gated on FlyDSL content, not GPU_TARGETS: a multi-arch
    # install pairs this build's host artifacts with other builds' shards.
    #
    # A generic-target family ships the same engine in every member's shard, and a
    # package for the family holds all of them, so each member's entry would run the
    # whole suite on whichever member the runner has; a build tree holds every entry.
    # Each entry's TOML therefore skips every other architecture FlyDSL ships for (the
    # harness has no "only on" form), so on any runner only the entries for its own
    # architecture run.
    #
    # Every FlyDSL engine reports SUPPORTS_GRAPH_CAPTURE (GRAPH_CAPTURE_OPS in
    # flydsl/gen_descriptors.py), so each entry also gets a graph-capture lane.
    if(HIPKERNELPROVIDER_FLYDSL_ACTIVE AND TARGET hipdnn_integration_tests)
        set(_flydsl_engine_ops
            rmsnorm rmsnorm_bwd sdpa_rdna sdpa_rdna_decode sdpa_aiw
            sdpa_gfx1250 sdpa_gfx1250_prefill
            sdpa_cdna sdpa_cdna_decode sdpa_cdna_dualwave)
        set(_flydsl_all_archs "")
        foreach(_op IN LISTS _flydsl_engine_ops)
            list(APPEND _flydsl_all_archs ${HIPKERNELPROVIDER_FLYDSL_CONTENT_ARCHS_${_op}})
        endforeach()
        list(REMOVE_DUPLICATES _flydsl_all_archs)
        # The SDPA forward engines share config/hipkernel_flydsl_sdpa.toml, which leads each of
        # their generated files.
        set(_flydsl_sdpa_static "${CMAKE_CURRENT_SOURCE_DIR}/../config/hipkernel_flydsl_sdpa.toml")
        foreach(_op IN LISTS _flydsl_engine_ops)
            if(_op MATCHES "^sdpa_")
                if(NOT HIPDNN_ENABLE_SDPA)
                    continue()
                endif()
                # The SdpaFwdPlan bundles are the generic SDPA forward tests every SDPA engine runs.
                set(_bundles SdpaFwd SdpaFwdPlan)
                set(_yaml "${CMAKE_CURRENT_SOURCE_DIR}/../hipkernel_flydsl_sdpa_test_categories_integration.yaml")
            elseif(_op STREQUAL "rmsnorm")
                set(_bundles RMSNorm)
                set(_yaml "${CMAKE_CURRENT_SOURCE_DIR}/../hipkernel_flydsl_rmsnorm_test_categories_integration.yaml")
            else()
                set(_bundles RMSNormBackward)
                set(_yaml "${CMAKE_CURRENT_SOURCE_DIR}/../hipkernel_flydsl_rmsnorm_bwd_test_categories_integration.yaml")
            endif()
            set(_engine "hipkernel:flydsl_${_op}")
            string(REPLACE "_" "-" _op_dash "${_op}")
            set(_archs "${HIPKERNELPROVIDER_FLYDSL_CONTENT_ARCHS_${_op}}")
            set(_filter "")
            foreach(_tier IN ITEMS quick standard comprehensive full)
                foreach(_bundle IN LISTS _bundles)
                    list(APPEND _filter "${_tier}_${_bundle}_*.*")
                endforeach()
            endforeach()
            list(JOIN _filter ":" _filter)

            foreach(_arch IN LISTS _archs)
                set(_toml "${CMAKE_CURRENT_BINARY_DIR}/flydsl_integration/hipkernel_flydsl_${_op}_${_arch}.toml")
                set(_toml_static "")
                set(_toml_trailer "")
                # A padded or fully masked query row has LSE = -inf in the engine and in the
                # reference alike (SEM-008), which plain allclose fails. Only the SDPA stats
                # output is graded with matching infinities; O keeps the default. That
                # validator is host-only, so these entries also run with
                # HIPDNN_TEST_VALIDATOR=cpu (below).
                set(_lane_environment ${TEST_ENVIRONMENT})
                if(_op MATCHES "^sdpa_")
                    set(_toml_static "${_flydsl_sdpa_static}")
                    string(CONCAT _toml_trailer
                        "\n[[validator_overrides]]\nfilters = [\"*_SdpaFwd*\"]\n"
                        "tensors = [\"LSE\", \"*::Stats\"]\n"
                        "validator = \"allclose_matching_infinities\"\n")
                    list(APPEND _lane_environment "HIPDNN_TEST_VALIDATOR=cpu")
                endif()
                hkp_flydsl_arch_toml("${_toml}"
                    ENGINE "${_engine}"
                    ARCH "${_arch}"
                    GENERATED_BY "hip-kernel-provider/src/CMakeLists.txt"
                    STATIC_TOML "${_toml_static}"
                    ARCHS ${_flydsl_all_archs}
                    TRAILER "${_toml_trailer}")

                _hkp_census_external_test_file(_shard_ctest ${_arch})
                # The shard names this TOML, so it is reserved with the shard as well as
                # passed as TEST_CONFIG; hkp_reserve_census_shard() says why.
                hkp_reserve_census_shard(_shard_dest ${_arch} FILES "${_toml}")

                set(_category_args "")
                if(HIPKERNELPROVIDER_YAML_CATEGORIZATION_ENABLED)
                    list(APPEND _category_args
                        TEST_CATEGORIES_YAML "${_yaml}"
                        INSTALL_TEST_FILE "${_shard_ctest}"
                        TEST_NAME_PREFIX ${PROJECT_NAME}-flydsl-${_op_dash}-${_arch}-external-integration)
                endif()
                add_external_integration_test_target(
                    TARGET_NAME    ${PROJECT_NAME}-flydsl-${_op_dash}-${_arch}-external-integration-check
                    PLUGIN_TARGET  hip_kernel_provider
                    ENGINE_NAME    "${_engine}"
                    INSTALL_SUBDIR hip_kernel_provider
                    INSTALL_DESTINATION "${_shard_dest}"
                    INSTALL_STAGING_KEY hkp_census_${_arch}
                    TEST_CONFIG    "${_toml}"
                    REFERENCE_EXECUTOR gpu
                    GTEST_FILTER   "${_filter}"
                    ENVIRONMENT    ${_lane_environment}
                    ENVIRONMENT_MODIFICATION ${TEST_ENVIRONMENT_MODIFICATION}
                    ${_category_args}
                )
                _hkp_add_graph_capture_lane(
                    ${PROJECT_NAME}-flydsl-${_op_dash}-${_arch} "${_shard_ctest}"
                    ENGINE_NAME    "${_engine}"
                    INSTALL_SUBDIR hip_kernel_provider
                    INSTALL_DESTINATION "${_shard_dest}"
                    INSTALL_STAGING_KEY hkp_census_${_arch}
                    TEST_CONFIG    "${_toml}"
                    REFERENCE_EXECUTOR gpu
                )
            endforeach()
        endforeach()
        message(STATUS "Created the FlyDSL external integration targets (one per engine and architecture)")
    endif()

    # hipkernel:AttentionGeneralBwd against the shared SdpaBackward bundles, one entry per
    # architecture it ships for (gfx942, gfx950), routed into that architecture's shard
    # like the entries above and for the same reasons. Pinning plus the bundles' support
    # claims select what runs. Each entry's generated TOML skips the other shipped
    # architecture, so a tree holding both entries runs the suite once.
    # hkp_product_ships_engine_for_arch() lives in HkpPackaging.cmake, which only an
    # ingestor build includes -- hence the guard.
    if(HIPDNN_ENABLE_KERNEL_INGESTOR AND HIPDNN_ENABLE_SDPA AND TARGET hipdnn_integration_tests)
        set(_general_bwd_engine "hipkernel:AttentionGeneralBwd")
        set(_general_bwd_archs "")
        foreach(_arch IN ITEMS gfx942 gfx950)
            hkp_product_ships_engine_for_arch(_ships "${_general_bwd_engine}" ${_arch})
            if(_ships)
                list(APPEND _general_bwd_archs ${_arch})
            endif()
        endforeach()
        # The engine's TOML (the SdpaBackward tolerance classes) heads every entry's copy.
        set(_general_bwd_config "${CMAKE_CURRENT_SOURCE_DIR}/../config/hipkernel_AttentionGeneralBwd.toml")
        set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_general_bwd_config}")
        file(READ "${_general_bwd_config}" _general_bwd_config_text)
        foreach(_arch IN LISTS _general_bwd_archs)
            set(_others "${_general_bwd_archs}")
            list(REMOVE_ITEM _others "${_arch}")
            set(_toml "${CMAKE_CURRENT_BINARY_DIR}/attention_general_bwd_integration/hipkernel_AttentionGeneralBwd_${_arch}.toml")
            string(CONCAT _toml_text
                "# Generated by hip-kernel-provider/src/CMakeLists.txt for ${_general_bwd_engine}, ${_arch} shard.\n"
                "${_general_bwd_config_text}")
            if(_others)
                list(TRANSFORM _others PREPEND "\"")
                list(TRANSFORM _others APPEND "\"")
                list(JOIN _others ", " _others_toml)
                string(APPEND _toml_text
                    "\n[[test_skips]]\narchs = [${_others_toml}]\nfilters = [\"*\"]\n"
                    "reason = \"${_general_bwd_engine}: this entry runs on ${_arch} only\"\n")
            endif()
            file(WRITE "${_toml}" "${_toml_text}")

            _hkp_census_external_test_file(_shard_ctest ${_arch})
            hkp_reserve_census_shard(_shard_dest ${_arch} FILES "${_toml}")

            set(_category_args "")
            if(HIPKERNELPROVIDER_YAML_CATEGORIZATION_ENABLED)
                list(APPEND _category_args
                    TEST_CATEGORIES_YAML "${HIPKERNELPROVIDER_ATTENTION_GENERAL_BWD_INTEGRATION_CATEGORIES_YAML}"
                    INSTALL_TEST_FILE "${_shard_ctest}"
                    TEST_NAME_PREFIX ${PROJECT_NAME}-attention-general-bwd-${_arch}-external-integration)
            endif()
            add_external_integration_test_target(
                TARGET_NAME    ${PROJECT_NAME}-attention-general-bwd-${_arch}-external-integration-check
                PLUGIN_TARGET  hip_kernel_provider
                ENGINE_NAME    "${_general_bwd_engine}"
                INSTALL_SUBDIR hip_kernel_provider
                INSTALL_DESTINATION "${_shard_dest}"
                INSTALL_STAGING_KEY hkp_census_${_arch}
                TEST_CONFIG    "${_toml}"
                GTEST_FILTER   "${HKP_ATTENTION_GENERAL_BWD_GTEST_FILTER}:-*_fwd_pair*"
                ENVIRONMENT    ${TEST_ENVIRONMENT}
                ENVIRONMENT_MODIFICATION ${TEST_ENVIRONMENT_MODIFICATION}
                ${_category_args}
            )
        endforeach()
        if(_general_bwd_archs)
            message(STATUS "Created the hipkernel:AttentionGeneralBwd external integration targets for ${_general_bwd_archs}")
        else()
            message(STATUS "hipkernel:AttentionGeneralBwd is not shipped by this configuration - skipping its external integration targets")
        endif()
    endif()

    # hipkernel:hip_conv_fwd_fma_igemm_rdna against the shared ConvolutionFwd sweeps, one entry per
    # RDNA arch the product pack ships it for: the shape of the gfx950 attention entries
    # above -- routed into the arch's shard, GTEST_FILTER and ENVIRONMENT kept out of the
    # categorization-only argument list.
    foreach(_arch IN ITEMS gfx1010 gfx1011 gfx1012 gfx1013
                           gfx1030 gfx1031 gfx1032 gfx1033 gfx1034 gfx1035 gfx1036
                           gfx1100 gfx1101 gfx1102 gfx1103
                           gfx1150 gfx1151 gfx1152 gfx1153 gfx1154
                           gfx1170 gfx1171 gfx1172
                           gfx1200 gfx1201)
        set(_hkp_hip_conv_fwd_fma_igemm_rdna FALSE)
        if(HIPDNN_ENABLE_KERNEL_INGESTOR)
            hkp_product_ships_engine_for_arch(_hkp_hip_conv_fwd_fma_igemm_rdna
                                              "hipkernel:hip_conv_fwd_fma_igemm_rdna" ${_arch})
        endif()
        if(NOT _hkp_hip_conv_fwd_fma_igemm_rdna OR NOT TARGET hipdnn_integration_tests)
            continue()
        endif()
        set(_target ${PROJECT_NAME}-${_arch}-hip-conv-fwd-fma-igemm-rdna-external-integration-check)
        _hkp_census_external_test_file(_shard_ctest ${_arch})
        set(_category_args "")
        if(HIPKERNELPROVIDER_YAML_CATEGORIZATION_ENABLED
           AND DEFINED HIPKERNELPROVIDER_HIP_CONV_FWD_FMA_IGEMM_RDNA_INTEGRATION_CATEGORIES_YAML)
            list(APPEND _category_args
                TEST_CATEGORIES_YAML "${HIPKERNELPROVIDER_HIP_CONV_FWD_FMA_IGEMM_RDNA_INTEGRATION_CATEGORIES_YAML}"
                INSTALL_TEST_FILE "${_shard_ctest}"
                TEST_NAME_PREFIX ${PROJECT_NAME}-${_arch}-hip-conv-fwd-fma-igemm-rdna-external-integration
            )
        endif()
        # The TOML goes to the reservation as well as TEST_CONFIG; hkp_reserve_census_shard()
        # says why.
        set(_config "${CMAKE_CURRENT_SOURCE_DIR}/../config/hipkernel_hip_conv_fwd_fma_igemm_rdna.toml")
        hkp_reserve_census_shard(_shard_dest ${_arch} FILES "${_config}")
        add_external_integration_test_target(
            TARGET_NAME    ${_target}
            PLUGIN_TARGET  hip_kernel_provider
            ENGINE_NAME    "hipkernel:hip_conv_fwd_fma_igemm_rdna"
            INSTALL_SUBDIR hip_kernel_provider
            INSTALL_DESTINATION "${_shard_dest}"
            INSTALL_STAGING_KEY hkp_census_${_arch}
            TEST_CONFIG    ${_config}
            GTEST_FILTER   "quick_ConvolutionFwd_Default.*:standard_ConvolutionFwd_Default.*:comprehensive_ConvolutionFwd_Default.*:full_ConvolutionFwd_Default.*"
            ENVIRONMENT    ${TEST_ENVIRONMENT}
            ENVIRONMENT_MODIFICATION ${TEST_ENVIRONMENT_MODIFICATION}
            ${_category_args}
        )
        message(STATUS "Created ${_target} target")
    endforeach()

    # hipkernel:hip_conv_fwd_bias_act_fma_igemm_rdna against the shared conv -> (bias ->) activation
    # sweeps (ConvolutionFwdPointwise/Default and /Variant2), one entry per RDNA arch the product
    # pack ships it for, in the shape of the hipkernel:hip_conv_fwd_fma_igemm_rdna entry above.
    foreach(_arch IN ITEMS gfx1010 gfx1011 gfx1012 gfx1013
                           gfx1030 gfx1031 gfx1032 gfx1033 gfx1034 gfx1035 gfx1036
                           gfx1100 gfx1101 gfx1102 gfx1103
                           gfx1150 gfx1151 gfx1152 gfx1153 gfx1154
                           gfx1170 gfx1171 gfx1172
                           gfx1200 gfx1201)
        set(_hkp_hip_conv_fwd_bias_act_fma_igemm_rdna FALSE)
        if(HIPDNN_ENABLE_KERNEL_INGESTOR)
            hkp_product_ships_engine_for_arch(_hkp_hip_conv_fwd_bias_act_fma_igemm_rdna
                                              "hipkernel:hip_conv_fwd_bias_act_fma_igemm_rdna" ${_arch})
        endif()
        if(NOT _hkp_hip_conv_fwd_bias_act_fma_igemm_rdna OR NOT TARGET hipdnn_integration_tests)
            continue()
        endif()
        set(_target ${PROJECT_NAME}-${_arch}-hip-conv-fwd-bias-act-fma-igemm-rdna-external-integration-check)
        _hkp_census_external_test_file(_shard_ctest ${_arch})
        set(_category_args "")
        if(HIPKERNELPROVIDER_YAML_CATEGORIZATION_ENABLED
           AND DEFINED HIPKERNELPROVIDER_HIP_CONV_FWD_BIAS_ACT_FMA_IGEMM_RDNA_INTEGRATION_CATEGORIES_YAML)
            list(APPEND _category_args
                TEST_CATEGORIES_YAML "${HIPKERNELPROVIDER_HIP_CONV_FWD_BIAS_ACT_FMA_IGEMM_RDNA_INTEGRATION_CATEGORIES_YAML}"
                INSTALL_TEST_FILE "${_shard_ctest}"
                TEST_NAME_PREFIX ${PROJECT_NAME}-${_arch}-hip-conv-fwd-bias-act-fma-igemm-rdna-external-integration
            )
        endif()
        # The TOML goes to the reservation as well as TEST_CONFIG; hkp_reserve_census_shard()
        # says why.
        set(_config "${CMAKE_CURRENT_SOURCE_DIR}/../config/hipkernel_hip_conv_fwd_bias_act_fma_igemm_rdna.toml")
        hkp_reserve_census_shard(_shard_dest ${_arch} FILES "${_config}")
        add_external_integration_test_target(
            TARGET_NAME    ${_target}
            PLUGIN_TARGET  hip_kernel_provider
            ENGINE_NAME    "hipkernel:hip_conv_fwd_bias_act_fma_igemm_rdna"
            INSTALL_SUBDIR hip_kernel_provider
            INSTALL_DESTINATION "${_shard_dest}"
            INSTALL_STAGING_KEY hkp_census_${_arch}
            TEST_CONFIG    ${_config}
            GTEST_FILTER   "quick_ConvolutionFwdPointwise_Default.*:standard_ConvolutionFwdPointwise_Default.*:comprehensive_ConvolutionFwdPointwise_Default.*:full_ConvolutionFwdPointwise_Default.*:quick_ConvolutionFwdPointwise_Variant2.*:standard_ConvolutionFwdPointwise_Variant2.*:comprehensive_ConvolutionFwdPointwise_Variant2.*:full_ConvolutionFwdPointwise_Variant2.*"
            ENVIRONMENT    ${TEST_ENVIRONMENT}
            ENVIRONMENT_MODIFICATION ${TEST_ENVIRONMENT_MODIFICATION}
            ${_category_args}
        )
        message(STATUS "Created ${_target} target")
    endforeach()

    # hipkernel:hip_conv_fwd_residual_fma_igemm_rdna against the shared conv -> residual sweeps
    # (ConvolutionFwdPointwise/Variant4, /Variant5 and /Variant6, quick and standard tiers), one
    # entry per RDNA arch the product pack ships it for, in the shape of the
    # hipkernel:hip_conv_fwd_fma_igemm_rdna entry above.
    foreach(_arch IN ITEMS gfx1010 gfx1011 gfx1012 gfx1013
                           gfx1030 gfx1031 gfx1032 gfx1033 gfx1034 gfx1035 gfx1036
                           gfx1100 gfx1101 gfx1102 gfx1103
                           gfx1150 gfx1151 gfx1152 gfx1153 gfx1154
                           gfx1170 gfx1171 gfx1172
                           gfx1200 gfx1201)
        set(_hkp_hip_conv_fwd_residual_fma_igemm_rdna FALSE)
        if(HIPDNN_ENABLE_KERNEL_INGESTOR)
            hkp_product_ships_engine_for_arch(_hkp_hip_conv_fwd_residual_fma_igemm_rdna
                                              "hipkernel:hip_conv_fwd_residual_fma_igemm_rdna" ${_arch})
        endif()
        if(NOT _hkp_hip_conv_fwd_residual_fma_igemm_rdna OR NOT TARGET hipdnn_integration_tests)
            continue()
        endif()
        set(_target ${PROJECT_NAME}-${_arch}-hip-conv-fwd-residual-fma-igemm-rdna-external-integration-check)
        _hkp_census_external_test_file(_shard_ctest ${_arch})
        set(_category_args "")
        if(HIPKERNELPROVIDER_YAML_CATEGORIZATION_ENABLED
           AND DEFINED HIPKERNELPROVIDER_HIP_CONV_FWD_RESIDUAL_FMA_IGEMM_RDNA_INTEGRATION_CATEGORIES_YAML)
            list(APPEND _category_args
                TEST_CATEGORIES_YAML "${HIPKERNELPROVIDER_HIP_CONV_FWD_RESIDUAL_FMA_IGEMM_RDNA_INTEGRATION_CATEGORIES_YAML}"
                INSTALL_TEST_FILE "${_shard_ctest}"
                TEST_NAME_PREFIX ${PROJECT_NAME}-${_arch}-hip-conv-fwd-residual-fma-igemm-rdna-external-integration
            )
        endif()
        # The TOML goes to the reservation as well as TEST_CONFIG; hkp_reserve_census_shard()
        # says why.
        set(_config "${CMAKE_CURRENT_SOURCE_DIR}/../config/hipkernel_hip_conv_fwd_residual_fma_igemm_rdna.toml")
        hkp_reserve_census_shard(_shard_dest ${_arch} FILES "${_config}")
        add_external_integration_test_target(
            TARGET_NAME    ${_target}
            PLUGIN_TARGET  hip_kernel_provider
            ENGINE_NAME    "hipkernel:hip_conv_fwd_residual_fma_igemm_rdna"
            INSTALL_SUBDIR hip_kernel_provider
            INSTALL_DESTINATION "${_shard_dest}"
            INSTALL_STAGING_KEY hkp_census_${_arch}
            TEST_CONFIG    ${_config}
            GTEST_FILTER   "quick_ConvolutionFwdPointwise_Variant4.*:quick_ConvolutionFwdPointwise_Variant5.*:quick_ConvolutionFwdPointwise_Variant6.*:standard_ConvolutionFwdPointwise_Variant4.*:standard_ConvolutionFwdPointwise_Variant5.*:standard_ConvolutionFwdPointwise_Variant6.*"
            ENVIRONMENT    ${TEST_ENVIRONMENT}
            ENVIRONMENT_MODIFICATION ${TEST_ENVIRONMENT_MODIFICATION}
            ${_category_args}
        )
        message(STATUS "Created ${_target} target")
    endforeach()

    # The FlyDSL SDPA backward engines, hipkernel:flydsl_sdpa_bwd_split and
    # hipkernel:flydsl_sdpa_bwd_merged. Split ships concrete gfx950, gfx942, gfx90a and gfx1250
    # content, plus gfx11-generic and gfx12-generic content that expands to each member this build
    # targets. Merged ships gfx950 only. Each (engine, architecture) the product ships gets its own
    # engine-pinned target in that architecture's shard, for the reason the gfx950 dense
    # registration above sets out: pruning an artifact to another architecture removes the
    # entry along with the engine it names. An engine the product does not ship for an
    # architecture registers nothing there. The gfx950 shard's external file is the one
    # created above; another shard's is created on its first registration here, truncated
    # for the same reason.
    foreach(_hkp_bwd_engine IN ITEMS split merged)
        string(TOUPPER "${_hkp_bwd_engine}" _hkp_bwd_engine_upper)
        foreach(_hkp_bwd_arch IN LISTS HKP_FLYDSL_SDPA_BWD_ARCHS)
            set(_hkp_bwd_ships FALSE)
            if(HIPDNN_ENABLE_KERNEL_INGESTOR)
                hkp_product_ships_engine_for_arch(_hkp_bwd_ships
                    "hipkernel:flydsl_sdpa_bwd_${_hkp_bwd_engine}" ${_hkp_bwd_arch})
            endif()
            if(NOT (HIPKERNELPROVIDER_FLYDSL_ACTIVE AND HIPDNN_ENABLE_KERNEL_INGESTOR
                    AND HIPDNN_ENABLE_SDPA AND _hkp_bwd_ships
                    AND TARGET hipdnn_integration_tests))
                continue()
            endif()

            # The shard names this TOML, so it is reserved with the shard as well as
            # passed as TEST_CONFIG; hkp_reserve_census_shard() says why. It is the
            # per-architecture file the gpu-reference registration shares.
            hkp_flydsl_sdpa_bwd_arch_toml(_hkp_bwd_toml ${_hkp_bwd_engine} ${_hkp_bwd_arch})
            hkp_reserve_census_shard(_hkp_bwd_shard_dest ${_hkp_bwd_arch} FILES "${_hkp_bwd_toml}")
            set(_hkp_bwd_shard_args
                INSTALL_DESTINATION "${_hkp_bwd_shard_dest}"
                INSTALL_STAGING_KEY hkp_census_${_hkp_bwd_arch})

            set(_hkp_bwd_category_args "")
            if(HIPKERNELPROVIDER_YAML_CATEGORIZATION_ENABLED)
                set(_hkp_bwd_external_ctest
                    "${CMAKE_CURRENT_BINARY_DIR}/census_external_${_hkp_bwd_arch}_CTestTestfile.cmake")
                get_property(_hkp_bwd_file_known GLOBAL PROPERTY
                             HKP_CENSUS_EXTERNAL_TEST_FILE_${_hkp_bwd_arch} SET)
                if(NOT _hkp_bwd_file_known)
                    file(WRITE "${_hkp_bwd_external_ctest}" "")
                    set_property(GLOBAL PROPERTY
                        HKP_CENSUS_EXTERNAL_TEST_FILE_${_hkp_bwd_arch} "${_hkp_bwd_external_ctest}")
                endif()
                list(APPEND _hkp_bwd_category_args
                    TEST_CATEGORIES_YAML "${HIPKERNELPROVIDER_FLYDSL_SDPA_BWD_${_hkp_bwd_engine_upper}_INTEGRATION_CATEGORIES_YAML}"
                    INSTALL_TEST_FILE "${_hkp_bwd_external_ctest}"
                    TEST_NAME_PREFIX ${PROJECT_NAME}-flydsl-sdpa-bwd-${_hkp_bwd_engine}-${_hkp_bwd_arch}-external-integration
                )
            endif()
            set(_hkp_bwd_verify_args "")
            set(_hkp_bwd_capture_args "")
            if(_hkp_bwd_arch STREQUAL "gfx1250")
                set(_hkp_bwd_verify_args --require-verified-on-arch gfx1250)
                set(_hkp_bwd_capture_args REQUIRE_VERIFIED_ON_ARCH gfx1250)
            endif()

            add_external_integration_test_target(
                TARGET_NAME    ${PROJECT_NAME}-flydsl-sdpa-bwd-${_hkp_bwd_engine}-${_hkp_bwd_arch}-external-integration-check
                PLUGIN_TARGET  hip_kernel_provider
                ENGINE_NAME    "hipkernel:flydsl_sdpa_bwd_${_hkp_bwd_engine}"
                INSTALL_SUBDIR hip_kernel_provider
                TEST_CONFIG    "${_hkp_bwd_toml}"
                EXTRA_ARGS     ${_hkp_bwd_verify_args}
                ${_hkp_bwd_shard_args}
                GTEST_FILTER   "quick_SdpaBackward_*:standard_SdpaBackward_*:comprehensive_SdpaBackward_*:full_SdpaBackward_*:-*_fwd_pair*"
                ENVIRONMENT    ${TEST_ENVIRONMENT}
                ENVIRONMENT_MODIFICATION ${TEST_ENVIRONMENT_MODIFICATION}
                ${_hkp_bwd_category_args}
            )
            message(STATUS "Created ${PROJECT_NAME}-flydsl-sdpa-bwd-${_hkp_bwd_engine}-${_hkp_bwd_arch}-external-integration-check target")
            _hkp_add_graph_capture_lane(
                ${PROJECT_NAME}-flydsl-sdpa-bwd-${_hkp_bwd_engine}-${_hkp_bwd_arch}
                "${_hkp_bwd_external_ctest}"
                ENGINE_NAME    "hipkernel:flydsl_sdpa_bwd_${_hkp_bwd_engine}"
                INSTALL_SUBDIR hip_kernel_provider
                TEST_CONFIG    "${_hkp_bwd_toml}"
                ${_hkp_bwd_capture_args}
                ${_hkp_bwd_shard_args}
            )
        endforeach()
    endforeach()

    # Graph-capture lanes for the gfx1250 FlyDSL SDPA backward selective, direct, and
    # decode engines are omitted until support.json integration bundles exist for them.

    # Second drain of the common external staging, after every registration above.
    #
    # The first drain sits beside the cross-provider target, far higher up, so it can
    # only carry what was staged before it, and the property is emptied when consumed --
    # anything here is by definition late. Nothing is today, every gfx950 and gfx942
    # registration routing to its own architecture's shard, but an external target
    # registered below that first drain would otherwise never reach the install tree.
    #
    # Only the YAML path needs it. Without categorization there is no common file to
    # append to and install_provider_ctest_files() below does its own drain, which
    # already runs after every registration.
    if(HIPKERNELPROVIDER_YAML_CATEGORIZATION_ENABLED AND HIPKERNELPROVIDER_CTEST_INSTALL_FILE)
        get_property(_late_external_staging GLOBAL
            PROPERTY "EXTERNAL_TEST_INSTALL_STAGING_hip_kernel_provider"
        )
        if(_late_external_staging)
            file(APPEND "${HIPKERNELPROVIDER_CTEST_INSTALL_FILE}"
                 "\n# External integration tests registered after the first drain\n${_late_external_staging}"
            )
            set_property(GLOBAL PROPERTY
                "EXTERNAL_TEST_INSTALL_STAGING_hip_kernel_provider" "")

            # Label what was just folded in. The parser keys on add_test() names in the
            # file, so entries appended after the earlier pass carry no tier until it is
            # run again over the grown file. Re-labelling an already-labelled entry is
            # harmless: ctest honours the last set_tests_properties() per test, which is
            # the same property the earlier pass relies on.
            if(COMMAND apply_ctest_category_labels)
                apply_ctest_category_labels(
                    "${HIPKERNELPROVIDER_CTEST_CATEGORIES_YAML}"
                    "${HIPKERNELPROVIDER_CTEST_INSTALL_FILE}"
                )
                # If the cross-provider target was absent, this is the first drain
                # and therefore the first chance to categorize rocKE's staged
                # CTests. When the first drain already ran, reapplying the same
                # categories after late registration is harmless.
                apply_ctest_category_labels(
                    "${ROCKE_ENGINE_CTEST_CATEGORIES_YAML}"
                    "${HIPKERNELPROVIDER_CTEST_INSTALL_FILE}"
                )
            endif()
        endif()
    endif()

    # Install the ctest files. When YAML-based categorization is active, install the
    # generated install_CTestTestfile.cmake to bin/hip_kernel_provider/ so TheRock CI's
    # test_runner.py can drive `ctest -L quick` (etc.) from the artifact's install tree.
    # Otherwise, fall back to the project's own install_provider_ctest_files() which
    # emits an unlabeled CTestTestfile.cmake.
    #
    # Either way the result is the common entrypoint the census discovery stub is
    # appended to.
    if(HIPKERNELPROVIDER_CTEST_INSTALL_FILE)
        install(FILES "${HIPKERNELPROVIDER_CTEST_INSTALL_FILE}"
                DESTINATION "${CMAKE_INSTALL_BINDIR}/hip_kernel_provider"
                RENAME "CTestTestfile.cmake"
        )
        set(_hkp_common_ctest "${HIPKERNELPROVIDER_CTEST_INSTALL_FILE}")
    else()
        install_provider_ctest_files("hip_kernel_provider")
        # The name that function writes in its caller's binary directory. Both modes
        # ship their entrypoint with install(FILES), which copies at install time rather
        # than at configure time, so appending below still reaches the artifact.
        set(_hkp_common_ctest "${CMAKE_CURRENT_BINARY_DIR}/CTestTestfile.cmake.install")
    endif()

    # Materialise the installed census now that every registration has run and the
    # common entrypoint exists.
    #
    # Placed after the install block, not before it, because the non-categorized
    # entrypoint does not exist until install_provider_ctest_files() writes it -- and
    # that function truncates, so a stub appended earlier would be lost.
    if(HIPDNN_ENABLE_KERNEL_INGESTOR)
        hkp_finalize_census_install(
            COMMON_TEST_FILE   "${_hkp_common_ctest}"
            BINDIR             "${CMAKE_INSTALL_BINDIR}"
            PLUGIN_ENGINE_DIR  "${HIPDNN_RELATIVE_INSTALL_PLUGIN_ENGINE_DIR}"
        )
    endif()
endif()

# Process all kernels marked for inlining
include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/KernelEmbedding.cmake")

# The plugin embeds production kernels only. A test descriptor set names its sources for
# the test binary alone, so a test source registered here would ship in the shared
# library.
get_target_property(_plugin_kernel_files hip_kernel_provider_impl KERNELEMBEDDING_KERNEL_FILES)
foreach(_plugin_kernel_file IN LISTS _plugin_kernel_files)
    if(_plugin_kernel_file MATCHES "(^|/)test_descriptors(/|$)")
        message(FATAL_ERROR
                "hip_kernel_provider_impl embeds a test descriptor set's kernel source:\n"
                "  ${_plugin_kernel_file}\n"
                "Register it on the test binary instead.")
    endif()
endforeach()

# Generate embedded kernel sources and includes at configure time
embed_kernel_sources(
    TARGET hip_kernel_provider_impl
    OUTPUT_SRCS_CPP ${CMAKE_CURRENT_BINARY_DIR}/engines/kernel_sources.cpp
    OUTPUT_SRCS_HPP ${CMAKE_CURRENT_BINARY_DIR}/engines/kernel_sources.hpp
    OUTPUT_INCS_CPP ${CMAKE_CURRENT_BINARY_DIR}/engines/kernel_includes.cpp
    OUTPUT_INCS_HPP ${CMAKE_CURRENT_BINARY_DIR}/engines/kernel_includes.hpp
)

set(HIP_KERNEL_PROVIDER_GENERATED_SOURCES
    ${CMAKE_CURRENT_BINARY_DIR}/engines/kernel_sources.cpp
    ${CMAKE_CURRENT_BINARY_DIR}/engines/kernel_includes.cpp)

set_source_files_properties(${HIP_KERNEL_PROVIDER_GENERATED_SOURCES} TARGET_DIRECTORY hip_kernel_provider_impl PROPERTIES COMPILE_OPTIONS "-Wno-overlength-strings")

target_sources(hip_kernel_provider_impl PRIVATE "${HIP_KERNEL_PROVIDER_GENERATED_SOURCES}")

if(HIPDNN_ENABLE_KERNEL_INGESTOR)
    hkp_verify_embedded_sources(
        TARGET hip_kernel_provider_impl
        STAGED_DESCRIPTOR_ROOTS ${HIPKERNELPROVIDER_DESCRIPTOR_BUILD_DIR}
        PACK_NAMES product
    )
endif()
