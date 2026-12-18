# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

find_package(Threads REQUIRED)

# hipdnn SDK dependencies - use targets directly if available (superbuild),
# otherwise find installed packages (true standalone)
if(NOT TARGET hipdnn_test_sdk)
    find_package(hipdnn_test_sdk CONFIG REQUIRED)
    find_package(hipdnn_frontend CONFIG QUIET OPTIONAL_COMPONENTS cudnn_compatibility)
endif()
if(NOT TARGET hipdnn_plugin_sdk)
    find_package(hipdnn_plugin_sdk CONFIG REQUIRED)
endif()

add_executable(
    hip_kernel_provider_integration_tests
    main.cpp
    IntegrationGraphVerificationReference.cpp
)

target_compile_options(hip_kernel_provider_integration_tests PRIVATE ${HIPDNN_WARNING_COMPILE_OPTIONS})

# To use the build tree plugin, we use the path relative to the test binary instead of the installed
# libhipdnn_backend.so. HIPKERNELPROVIDER_PLUGIN_ENGINE_RELDIR is the offset from the binary
# directory to the plugin engine directory, derived from the configured install layout.
target_compile_definitions(
    hip_kernel_provider_integration_tests
    PRIVATE
        PLUGIN_PATH="${HIPKERNELPROVIDER_PLUGIN_ENGINE_RELDIR}/hip_kernel_provider"
)

target_include_directories(hip_kernel_provider_integration_tests PRIVATE
    ${CMAKE_CURRENT_LIST_DIR}/../../include
    ${CMAKE_CURRENT_LIST_DIR}/..
)

target_link_libraries(
    hip_kernel_provider_integration_tests PUBLIC GTest::gtest hip::host hipdnn_test_sdk hipdnn_plugin_sdk Threads::Threads
)

# Ensure that the hip_kernel_plugin is built before the integration tests
add_dependencies(hip_kernel_provider_integration_tests hip_kernel_provider)

if(ENABLE_ASM_SDPA_ENGINE)
    if(NOT HIPDNN_ENABLE_SDPA)
        message(WARNING
                "ENABLE_ASM_SDPA_ENGINE is ON but hipDNN was built with HIPDNN_ENABLE_SDPA=OFF. "
                "Skipping SDPA integration tests. Rebuild hipDNN with -DHIPDNN_ENABLE_SDPA=ON to enable them.")
    else()
        target_sources(hip_kernel_provider_integration_tests PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/../tests/engines/asm_sdpa_engine/AsmSdpaConfigHelpers.cpp
            asm_sdpa_engine/IntegrationGpuSdpaForward.cpp
            asm_sdpa_engine/IntegrationGpuSdpaBackward.cpp
            # Group mode against the CPU reference (compiles empty without the ingestor,
            # whose frontend-built lane it uses).
            asm_sdpa_engine/IntegrationGpuSdpaForwardRagged.cpp
        )
        # Add include path for codegen-generated headers (e.g., asm_fmha_v3_fwd_configs.hpp)
        # and the shared test helpers (AsmSdpaConfigHelpers.hpp)
        target_include_directories(hip_kernel_provider_integration_tests PRIVATE
            ${CMAKE_CURRENT_BINARY_DIR}/../engines/asm_sdpa_engine/generated
            ${CMAKE_CURRENT_SOURCE_DIR}/../tests/engines/asm_sdpa_engine
        )
        # Ensure codegen runs before compiling the integration tests
        add_dependencies(hip_kernel_provider_integration_tests asm_kernel_codegen)
    endif()
endif()

if(ENABLE_HIP_FLASH2_ENGINE)
    if(NOT HIPDNN_ENABLE_SDPA)
        message(WARNING
                "ENABLE_HIP_FLASH2_ENGINE is ON but hipDNN was built with HIPDNN_ENABLE_SDPA=OFF. "
                "Rebuild hipDNN with -DHIPDNN_ENABLE_SDPA=ON to enable Flash2 integration tests.")
    else()
        add_subdirectory(hip_flash2_engine)
    endif()
endif()

if(HIPDNN_ENABLE_SDPA AND HIPDNN_ENABLE_KERNEL_INGESTOR)
    target_sources(hip_kernel_provider_integration_tests PRIVATE
        IntegrationGpuGfx1250SdpaAlgorithms.cpp
    )
    if(HIPKERNELPROVIDER_FLYDSL_ACTIVE)
        target_compile_definitions(hip_kernel_provider_integration_tests
            PRIVATE HKP_TEST_GFX1250_SPLIT_PLAN_SERIALIZATION=1)
    endif()
endif()

add_subdirectory(determinism)

if(HIPDNN_ENABLE_KERNEL_INGESTOR)
    # The attention knob suites: each a source and the comma-separated engines it pins. A
    # suite is compiled whenever the product root carries all of them, on any build arch,
    # so a binary built for one arch still runs it against another build's content for the
    # engines' arch, and it GTEST_SKIPs on other devices. The predicate is arch-agnostic and
    # lives in HkpPackaging.cmake, which only an ingestor build includes -- hence this guard.
    set(_knob_suites
        IntegrationGpuGfx950AttentionDenseKnobs.cpp Gfx950AttentionDense
        IntegrationGpuGfx950AttentionUnifiedKnobs.cpp
            Gfx950AttentionUnified2D,Gfx950AttentionUnified3D
        IntegrationGpuGfx950AttentionUnifiedMetadataFill.cpp
            Gfx950AttentionUnified2D,Gfx950AttentionUnified3D
        IntegrationGpuGfx942AttentionUnified3dKnobs.cpp Gfx942AttentionUnified3d
        IntegrationGpuGfx942AttentionUnified3dMetadataFill.cpp Gfx942AttentionUnified3d
        IntegrationGpuGfx942AttentionUnified2DKnobs.cpp Gfx942AttentionUnified2D
        IntegrationGpuGfx942AttentionUnified2DMetadataFill.cpp Gfx942AttentionUnified2D
        IntegrationGpuGfx942AttentionDenseKnobs.cpp Gfx942AttentionDense
    )
    while(_knob_suites)
        list(POP_FRONT _knob_suites _source _engines)
        string(REPLACE "," ";" _engines "${_engines}")
        set(_offered TRUE)
        foreach(_engine IN LISTS _engines)
            hkp_product_offers_engine(_offers "hipkernel:${_engine}")
            if(NOT _offers)
                set(_offered FALSE)
            endif()
        endforeach()
        if(_offered AND NOT HIPDNN_ENABLE_SDPA)
            message(WARNING
                    "HIPDNN_ENABLE_KERNEL_INGESTOR is ON but hipDNN was built with "
                    "HIPDNN_ENABLE_SDPA=OFF. Skipping ${_source}. Rebuild hipDNN with "
                    "-DHIPDNN_ENABLE_SDPA=ON to enable it.")
        elseif(_offered)
            target_sources(hip_kernel_provider_integration_tests PRIVATE
                kernel_ingestor_engine/${_source}
            )
        endif()
    endwhile()
    # The HIP MLOps runtime suites, each a source and the comma-separated engines it runs on,
    # on the same rule as the knob suites above: compiled whenever the product root offers
    # every one of them, so a build whose root ships no HipMlops bundle (the superbuild CI's
    # example descriptor tree) leaves them out rather than failing on a missing engine.
    set(_hip_mlops_suites
        IntegrationGpuPassByValue.cpp
            BatchnormInference,BatchnormTraining,LayernormFwd,RmsNormFwd
        IntegrationGpuLayernormBackwardPrecision.cpp LayernormBwd
        IntegrationGpuBatchnormTrainingSpatialBeyondWorkgroup.cpp BatchnormTraining
        IntegrationGpuKnobQueryConcurrency.cpp LayernormFwd
        IntegrationGpuBatchnorm.cpp
            BatchnormInference,BatchnormTraining,BatchnormBackward
    )
    while(_hip_mlops_suites)
        list(POP_FRONT _hip_mlops_suites _source _engines)
        string(REPLACE "," ";" _engines "${_engines}")
        set(_offered TRUE)
        foreach(_engine IN LISTS _engines)
            hkp_product_offers_engine(_offers "hipkernel:${_engine}")
            if(NOT _offers)
                set(_offered FALSE)
            endif()
        endforeach()
        if(_offered)
            target_sources(hip_kernel_provider_integration_tests PRIVATE
                kernel_ingestor_engine/hip_mlops/${_source}
            )
        else()
            message(STATUS "hkp: this configuration does not ship the HipMlops engines "
                           "${_source} runs on, so it is not built.")
        endif()
    endwhile()
    # Building and destroying a plan of each unified attention engine while another thread
    # holds a global-mode stream capture. One source for all four engines: it is compiled when
    # the product offers any of them, and one define per offered engine tells it which cases to
    # register, so an engine the product leaves out never has a case that fails plan creation.
    # Each case still skips on a device its engine does not serve.
    set(_hkp_unified_capture_offered FALSE)
    set(_hkp_unified_capture_engines
        Gfx942AttentionUnified2D Gfx942AttentionUnified3d
        Gfx950AttentionUnified2D Gfx950AttentionUnified3D)
    set(_hkp_unified_capture_defines)
    foreach(_engine IN LISTS _hkp_unified_capture_engines)
        hkp_product_offers_engine(_offers "hipkernel:${_engine}")
        if(_offers)
            set(_hkp_unified_capture_offered TRUE)
            string(TOUPPER "${_engine}" _engine_upper)
            list(APPEND _hkp_unified_capture_defines "HKP_TEST_UNIFIED_CAPTURE_${_engine_upper}=1")
        endif()
    endforeach()
    if(_hkp_unified_capture_offered AND HIPDNN_ENABLE_SDPA)
        target_sources(hip_kernel_provider_integration_tests PRIVATE
            kernel_ingestor_engine/IntegrationGpuUnifiedAttentionPlanBuildCapture.cpp
        )
        target_compile_definitions(hip_kernel_provider_integration_tests
            PRIVATE ${_hkp_unified_capture_defines}
        )
    endif()
    # The packaged convolution suites follow the same rule as the knobs suite above, one
    # define per engine: the AOT-instance engine is its own product bundle. The AOT seed
    # is test content of this build's own integration root, so its gate is arch-aware
    # instead.
    hkp_product_offers_engine(_hkp_conv_fwd_aot_bundle "hipkernel:Gfx950ConvFwdAot")
    hkp_gfx950_conv_fwd_aot_seed_available(_hkp_conv_fwd_aot_seed_bundle)
    if(_hkp_conv_fwd_aot_bundle OR _hkp_conv_fwd_aot_seed_bundle)
        target_sources(hip_kernel_provider_integration_tests PRIVATE
            kernel_ingestor_engine/IntegrationGpuGfx950ConvFwd.cpp
        )
    endif()
    foreach(_hkp_conv_suite IN ITEMS conv_fwd_aot conv_fwd_aot_seed)
        if(_hkp_${_hkp_conv_suite}_bundle)
            string(TOUPPER "HKP_TEST_GFX950_${_hkp_conv_suite}" _hkp_conv_define)
            target_compile_definitions(hip_kernel_provider_integration_tests
                PRIVATE ${_hkp_conv_define}=1
            )
        endif()
    endforeach()
    # The dgrad AOT-instance engine is a product bundle of its own, gated like the knob
    # suites; it needs no SDPA.
    hkp_product_offers_engine(_hkp_conv_dgrad_aot_bundle "hipkernel:Gfx950ConvDgradAot")
    if(_hkp_conv_dgrad_aot_bundle)
        target_sources(hip_kernel_provider_integration_tests PRIVATE
            kernel_ingestor_engine/IntegrationGpuGfx950ConvDgrad.cpp
        )
        target_compile_definitions(hip_kernel_provider_integration_tests
            PRIVATE HKP_TEST_GFX950_CONV_DGRAD_AOT=1
        )
    endif()
    hkp_product_offers_engine(_hkp_gfx942_conv_dgrad_aot_bundle "hipkernel:Gfx942ConvDgradAot")
    if(_hkp_gfx942_conv_dgrad_aot_bundle)
        target_sources(hip_kernel_provider_integration_tests PRIVATE
            kernel_ingestor_engine/IntegrationGpuGfx942ConvDgrad.cpp
        )
        target_compile_definitions(hip_kernel_provider_integration_tests
            PRIVATE HKP_TEST_GFX942_CONV_DGRAD_AOT=1
        )
    endif()
    hkp_product_offers_engine(_hkp_gfx942_conv_fwd_aot_bundle "hipkernel:Gfx942ConvFwdAot")
    if(_hkp_gfx942_conv_fwd_aot_bundle)
        target_sources(hip_kernel_provider_integration_tests PRIVATE
            kernel_ingestor_engine/IntegrationGpuGfx942ConvFwd.cpp
        )
        target_compile_definitions(hip_kernel_provider_integration_tests
            PRIVATE HKP_TEST_GFX942_CONV_FWD_AOT=1
        )
    endif()
    hkp_product_offers_engine(_hkp_gfx1250_conv_dgrad_aot_bundle "hipkernel:Gfx1250ConvDgradAot")
    if(_hkp_gfx1250_conv_dgrad_aot_bundle)
        target_sources(hip_kernel_provider_integration_tests PRIVATE
            kernel_ingestor_engine/IntegrationGpuGfx1250ConvDgrad.cpp
        )
        target_compile_definitions(hip_kernel_provider_integration_tests
            PRIVATE HKP_TEST_GFX1250_CONV_DGRAD_AOT=1
        )
    endif()
    # The gfx1250 forward-convolution AOT-instance engine, gated like the dgrad one; it
    # GTEST_SKIPs off gfx1250.
    hkp_product_offers_engine(_hkp_gfx1250_conv_fwd_aot_bundle "hipkernel:Gfx1250ConvFwdAot")
    if(_hkp_gfx1250_conv_fwd_aot_bundle)
        target_sources(hip_kernel_provider_integration_tests PRIVATE
            kernel_ingestor_engine/IntegrationGpuGfx1250ConvFwd.cpp
        )
        target_compile_definitions(hip_kernel_provider_integration_tests
            PRIVATE HKP_TEST_GFX1250_CONV_FWD_AOT=1
        )
    endif()
    # The hipkernel:AttentionGeneralBwd device suites: compiled whenever the product carries
    # the bundle and the hipDNN GPU SDPA reference is a target of this configure,
    # GTEST_SKIP on a device of the other arch (see the dense block above). hipdnn_gpu_ref
    # is a static library of the integration-tests component that its package does not
    # export, so only a configure that adds that component's sources builds these suites.
    hkp_product_offers_engine(_hkp_general_bwd_bundle "hipkernel:AttentionGeneralBwd")
    if(_hkp_general_bwd_bundle AND HIPDNN_ENABLE_SDPA AND TARGET hipdnn_gpu_ref)
        if(NOT TARGET hiprtc::hiprtc)
            find_package(hiprtc REQUIRED)
        endif()
        target_sources(hip_kernel_provider_integration_tests PRIVATE
            kernel_ingestor_engine/IntegrationGpuGfx942AttentionGeneralBwd.cpp
            kernel_ingestor_engine/IntegrationGpuGfx950AttentionGeneralBwd.cpp
        )
        target_link_libraries(hip_kernel_provider_integration_tests PRIVATE hipdnn_gpu_ref)
    elseif(_hkp_general_bwd_bundle)
        message(WARNING
                "hipkernel:AttentionGeneralBwd is packaged, but HIPDNN_ENABLE_SDPA is OFF or "
                "hipdnn_gpu_ref is not a target of this configure (the integration-tests "
                "package does not export it). Skipping its device integration tests.")
    endif()
    # The FlyDSL SDPA engines end to end through the frontend Graph API (Graph::sdpa needs
    # HIPDNN_ENABLE_SDPA; the source compiles empty without it).
    if(HIPKERNELPROVIDER_ENABLE_FLYDSL AND HIPDNN_ENABLE_SDPA)
        target_sources(hip_kernel_provider_integration_tests PRIVATE
            kernel_ingestor_engine/IntegrationGpuFlydslSdpaFrontend.cpp
            kernel_ingestor_engine/IntegrationGpuFlydslSdpaFrontendFeatures.cpp
        )
    endif()
    set(_flydsl_sdpa_archs "")
    if(HIPKERNELPROVIDER_FLYDSL_ACTIVE)
        foreach(_flydsl_op sdpa_rdna sdpa_rdna_decode sdpa_aiw sdpa_gfx1250 sdpa_gfx1250_prefill
                           sdpa_cdna sdpa_cdna_decode)
            list(APPEND _flydsl_sdpa_archs ${HIPKERNELPROVIDER_FLYDSL_CONTENT_ARCHS_${_flydsl_op}})
        endforeach()
        list(REMOVE_DUPLICATES _flydsl_sdpa_archs)
    endif()
    string(REPLACE ";" "," _flydsl_sdpa_archs "${_flydsl_sdpa_archs}")
    target_compile_definitions(hip_kernel_provider_integration_tests
        PRIVATE HIPKERNELPROVIDER_FLYDSL_SDPA_ARCHS="${_flydsl_sdpa_archs}"
    )
    # The paged-K/V suite of the RDNA prefill engine, gated like the knob suites; it
    # GTEST_SKIPs on devices the engine's objects are not built for.
    hkp_product_offers_engine(_hkp_rdna_attention_bundle "hipkernel:Gfx1151WmmaAttention")
    if(_hkp_rdna_attention_bundle AND NOT HIPDNN_ENABLE_SDPA)
        message(WARNING
                "HIPDNN_ENABLE_KERNEL_INGESTOR is ON but hipDNN was built with "
                "HIPDNN_ENABLE_SDPA=OFF. Skipping IntegrationGpuGfx1151WmmaAttentionPaged.cpp. "
                "Rebuild hipDNN with -DHIPDNN_ENABLE_SDPA=ON to enable it.")
    elseif(_hkp_rdna_attention_bundle)
        target_sources(hip_kernel_provider_integration_tests PRIVATE
            kernel_ingestor_engine/IntegrationGpuGfx1151WmmaAttentionPaged.cpp
        )
    endif()
    target_sources(hip_kernel_provider_integration_tests PRIVATE
        kernel_ingestor_engine/IntegrationGpuKernelIngestor.cpp
        kernel_ingestor_engine/IntegrationKernelIngestorEngineCensus.cpp
        kernel_ingestor_engine/IntegrationGpuKernelIngestorKpack.cpp
        kernel_ingestor_engine/IntegrationGraphVerificationContext.cpp
    )
    # The conv engine group's engines, end to end. The definition is set directly for the
    # same reason as the ingestor's below: this target does not link the provider.
    if(HIPKERNELPROVIDER_ENABLE_CONV)
        # Naive's suite needs naive's catalogs; the coverage census reads every family's
        # engines, so it needs every family's (conv/ConvContent.cmake).
        if("naive" IN_LIST HIPKERNELPROVIDER_CONV_FAMILIES)
            target_sources(hip_kernel_provider_integration_tests PRIVATE
                kernel_ingestor_engine/IntegrationGpuConvNaive.cpp)
            # The failure-path suite falls back from, and caches, the naive engine; its
            # workspace cases skip a family this build does not ship.
            target_sources(hip_kernel_provider_integration_tests PRIVATE
                kernel_ingestor_engine/IntegrationGpuConvRobustness.cpp)
        endif()
        # The census classifies graphs the explicit-GEMM conv engines serve as tier b. It loads
        # them when the hipBLASLt provider beside this one was built with
        # HIPBLASLTPROVIDER_ENABLE_CONV=ON; without them it skips the b rows and the wrw twins
        # only they serve, and says so.
        if(HIPKERNELPROVIDER_CONV_ALL_FAMILIES_SERVED)
            target_sources(hip_kernel_provider_integration_tests PRIVATE
                kernel_ingestor_engine/IntegrationConvCoverageCensus.cpp)
        else()
            message(STATUS "conv: coverage census not built -- not every conv family is "
                           "served (${HIPKERNELPROVIDER_CONV_UNSERVED_FAMILIES})")
        endif()
        target_compile_definitions(hip_kernel_provider_integration_tests PRIVATE HIPDNN_ENGINE_CONV=1)
        # The suites read the conv group's opt-in (ConvEngineGroupGate.hpp) and the naive pack's
        # budget constants: headers only, nothing linked.
        target_include_directories(hip_kernel_provider_integration_tests PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/..)
        # The coverage census reads its map beside the binary, in the build tree and the
        # install tree alike.
        set(_hkp_conv_coverage_map
            ${CMAKE_CURRENT_SOURCE_DIR}/kernel_ingestor_engine/hip_kernel_provider_conv_coverage_map.json)
        configure_file(${_hkp_conv_coverage_map}
                       ${CMAKE_BINARY_DIR}/${CMAKE_INSTALL_BINDIR}/hip_kernel_provider_conv_coverage_map.json
                       COPYONLY)
        install(FILES ${_hkp_conv_coverage_map} DESTINATION ${CMAKE_INSTALL_BINDIR})
    endif()
    # This target links only the SDKs, not hip_kernel_provider_private, so it does not
    # inherit the provider's gate and needs the definition set directly.
    target_compile_definitions(hip_kernel_provider_integration_tests
        PRIVATE HIPDNN_ENABLE_KERNEL_INGESTOR=1
    )
    # The one descriptor set this binary's cases resolve, as the offset from the binary to
    # the staged tree. main() applies it when the environment names no set, so the binary
    # runs standalone, and the offset holds in the install tree too, so no machine-specific
    # path is compiled in or reaches the CTest files.
    target_compile_definitions(hip_kernel_provider_integration_tests
        PRIVATE HIPKERNELPROVIDER_TEST_SET_INTEGRATION_RELDIR="${HIPKERNELPROVIDER_TEST_DESCRIPTOR_RELDIR}/${HIPKERNELPROVIDER_TEST_SET_INTEGRATION}"
    )
    # The production descriptor tree, loaded beside the integration set so the shipped
    # engines load in this binary too; the attention knob suites above need their
    # engines. A fixed binary-relative offset like the set above, so it holds in the build
    # and the install tree alike, and main() uses it only when the directory exists at run
    # time. The definition must not depend on this build's GPU targets: a multi-arch
    # install pairs this binary with another build's device content, so a build that packs
    # no production tree still names where one would be. The dependency applies only when
    # this configuration packs one (the top-level install rule keys on the same target).
    target_compile_definitions(hip_kernel_provider_integration_tests
        PRIVATE HIPKERNELPROVIDER_PRODUCT_DESCRIPTOR_RELDIR="${HIPKERNELPROVIDER_PLUGIN_ENGINE_RELDIR}/${HIPKERNELPROVIDER_DESCRIPTOR_SUBDIR}"
    )
    if(TARGET hkp_packaging_product)
        add_dependencies(hip_kernel_provider_integration_tests hkp_packaging_product)
    endif()
    # The shared descriptor-root resolver lives with the unit tests
    target_include_directories(hip_kernel_provider_integration_tests PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../tests
    )
    # The relative layout only, never an absolute build path: the kpack suite locates the
    # staged tree by walking from the loaded plugin exactly as the loader does, and needs
    # the same spelling of the subdirectory the provider compiled in. An absolute path
    # here would be baked into the installed test binary as well, naming a build tree it
    # cannot see.
    target_compile_definitions(hip_kernel_provider_integration_tests
        PRIVATE HIPKERNELPROVIDER_PACKAGED_FIXTURE_SUBDIR="${HIPKERNELPROVIDER_TEST_DESCRIPTOR_SUBDIR}/${HIPKERNELPROVIDER_TEST_SET_INTEGRATION}/${HIPKERNELPROVIDER_TEST_SET_ARCHIVE_FIXTURE}"
    )
    # The integration root is packed by three roots, and each stages under its own
    # packaging target. Name each one individually.
    foreach(_hkp_set hkp_packaging_integration hkp_packaging_integration_shared
                     hkp_packaging_archive_fixture)
        if(TARGET ${_hkp_set})
            add_dependencies(hip_kernel_provider_integration_tests ${_hkp_set})
        endif()
    endforeach()

    # The parent of the integration descriptor sets, which holds all three. A
    # walk of a parent reaches every subtree staged under it, so a further pack
    # there comes under the check with no edit here.
    hkp_verify_embedded_sources(
        TARGET hip_kernel_provider_integration_tests
        STAGED_DESCRIPTOR_ROOTS ${HIPKERNELPROVIDER_INTEGRATION_BUILD_DIR}
        PACK_NAMES integration integration_shared archive_fixture
    )
endif()

# The SDPA note-selection suites: with deselect_numeric_notes({NONDETERMINISTIC}) set, which
# engines survive each row is computed at run time from the engines' reported notes, not from a
# claim list in sdpa_selection/SdpaProvenEngines.hpp (SelectionRow::unclaimedRanked names the
# engines expected to report NONDETERMINISTIC for that row).
# A row exists only for an architecture some engine of this build serves its graph on, as the
# determinism device cases gate theirs (determinism/CMakeLists.txt). This binary's row lists are
# host code shared by every shard of a multi-arch build, so FlyDSL's contribution below reads
# HIPKERNELPROVIDER_FLYDSL_PULLED_ARCHS_<op> (objects pulled into this build's descriptor root),
# never the GPU_TARGETS-and-packaging-filtered HIPKERNELPROVIDER_FLYDSL_ARCHS_<op>: the row
# lists must not depend on which targets this particular shard was configured for.
# The lists are passed into the code as comma-separated architectures: HKP_SDPA_SELECTION_FWD_ARCHS
# for the forward graph (bf16, head size 64, causal: an offered rocKE engine on its target
# architecture, the WMMA engines on gfx1100 and gfx1201, FlyDSL forward content; neither ASM
# forward nor Flash2 serves it) and HKP_SDPA_SELECTION_BWD_ARCHS for the backward graph (ASM on
# gfx942 and gfx950, FlyDSL content: merged and the split engine, which needs prep, dkdv and dq).
# HKP_SDPA_SELECTION_FWD_CLAIMED_ARCHS is the subset of HKP_SDPA_SELECTION_FWD_ARCHS that ships a
# claimed forward engine (rocKE and WMMA only: hipkernel:flydsl_sdpa_cdna, _rdna and _aiw rank
# the same bf16/hd64/causal graph through their generic unsplit prefill kernel but are never
# claimed, so an architecture only one of them serves gets no survivor).
# HKP_SDPA_SELECTION_BWD_CLAIMED_ARCHS is the subset of HKP_SDPA_SELECTION_BWD_ARCHS that ships a
# claimed backward engine (the FlyDSL part only: ASM_SDPA_ENGINE's backward is never claimed, so
# it is excluded even on the archs it serves).
# HKP_SDPA_SELECTION_FLYDSL_CDNA_ARCHS, _RDNA_ARCHS and _AIW_ARCHS are the architectures each of
# those three unclaimed engines ships forward content for, so SdpaProvenEngines.hpp can name the
# one(s) of them that rank the forward graph on a given architecture.
# HKP_SDPA_SELECTION_ASM_ONLY enables the graph only ASM_SDPA_ENGINE serves.
set(_hkp_selection_fwd_archs "")
set(_hkp_selection_fwd_claimed_archs "")
set(_hkp_selection_bwd_archs "")
set(_hkp_selection_bwd_claimed_archs "")
set(_hkp_selection_flydsl_cdna_archs "")
set(_hkp_selection_flydsl_rdna_archs "")
set(_hkp_selection_flydsl_aiw_archs "")
if(ENABLE_ASM_SDPA_ENGINE)
    list(APPEND _hkp_selection_bwd_archs gfx942 gfx950)
    target_compile_definitions(hip_kernel_provider_integration_tests
        PRIVATE HKP_SDPA_SELECTION_ASM_ONLY=1
    )
endif()
if(HIPDNN_ENABLE_KERNEL_INGESTOR)
    set(_hkp_selection_rocke
        Gfx950AttentionDense gfx950
        Gfx942AttentionDense gfx942
        Gfx942AttentionUnified2D gfx942
        Gfx942AttentionUnified3d gfx942
        Gfx950AttentionUnified2D gfx950
        Gfx950AttentionUnified3D gfx950
        Gfx1151WmmaAttention "gfx1100,gfx1201"
        Gfx1151WmmaAttentionDecode "gfx1100,gfx1201"
    )
    while(_hkp_selection_rocke)
        list(POP_FRONT _hkp_selection_rocke _hkp_selection_engine _hkp_selection_engine_archs)
        string(REPLACE "," ";" _hkp_selection_engine_archs "${_hkp_selection_engine_archs}")
        hkp_product_offers_engine(_hkp_selection_offered "hipkernel:${_hkp_selection_engine}")
        if(_hkp_selection_offered)
            list(APPEND _hkp_selection_fwd_archs ${_hkp_selection_engine_archs})
            # Every rocKE and WMMA forward engine is claimed, so its architectures count toward
            # whether this row's graph has a surviving engine.
            list(APPEND _hkp_selection_fwd_claimed_archs ${_hkp_selection_engine_archs})
        endif()
    endwhile()
    if(HIPKERNELPROVIDER_ENABLE_FLYDSL AND HIPKERNELPROVIDER_FLYDSL_ACTIVE)
        foreach(_hkp_selection_op IN ITEMS sdpa_rdna sdpa_rdna_decode sdpa_aiw sdpa_cdna
                                           sdpa_cdna_decode sdpa_cdna_dualwave)
            list(APPEND _hkp_selection_fwd_archs
                 ${HIPKERNELPROVIDER_FLYDSL_PULLED_ARCHS_${_hkp_selection_op}})
        endforeach()
        # hipkernel:flydsl_sdpa_cdna, _rdna and _aiw are never claimed (the head-pad copy they
        # wrap is unproven), so their architectures are tracked separately: a row's forward graph
        # is theirs alone, not a claimed engine's, wherever only they serve it.
        list(APPEND _hkp_selection_flydsl_cdna_archs
             ${HIPKERNELPROVIDER_FLYDSL_PULLED_ARCHS_sdpa_cdna})
        list(APPEND _hkp_selection_flydsl_rdna_archs
             ${HIPKERNELPROVIDER_FLYDSL_PULLED_ARCHS_sdpa_rdna})
        list(APPEND _hkp_selection_flydsl_aiw_archs
             ${HIPKERNELPROVIDER_FLYDSL_PULLED_ARCHS_sdpa_aiw})
        list(APPEND _hkp_selection_bwd_claimed_archs
             ${HIPKERNELPROVIDER_FLYDSL_PULLED_ARCHS_sdpa_bwd_merged})
        foreach(_hkp_selection_arch IN LISTS HIPKERNELPROVIDER_FLYDSL_PULLED_ARCHS_sdpa_bwd_prep)
            if(_hkp_selection_arch IN_LIST HIPKERNELPROVIDER_FLYDSL_PULLED_ARCHS_sdpa_bwd_dkdv
               AND _hkp_selection_arch IN_LIST HIPKERNELPROVIDER_FLYDSL_PULLED_ARCHS_sdpa_bwd_dq)
                list(APPEND _hkp_selection_bwd_claimed_archs ${_hkp_selection_arch})
            endif()
        endforeach()
        list(APPEND _hkp_selection_bwd_archs ${_hkp_selection_bwd_claimed_archs})
    endif()
endif()
list(REMOVE_DUPLICATES _hkp_selection_fwd_archs)
list(REMOVE_DUPLICATES _hkp_selection_fwd_claimed_archs)
list(REMOVE_DUPLICATES _hkp_selection_bwd_archs)
list(REMOVE_DUPLICATES _hkp_selection_bwd_claimed_archs)
list(REMOVE_DUPLICATES _hkp_selection_flydsl_cdna_archs)
list(REMOVE_DUPLICATES _hkp_selection_flydsl_rdna_archs)
list(REMOVE_DUPLICATES _hkp_selection_flydsl_aiw_archs)
string(REPLACE ";" "," _hkp_selection_fwd_archs "${_hkp_selection_fwd_archs}")
string(REPLACE ";" "," _hkp_selection_fwd_claimed_archs "${_hkp_selection_fwd_claimed_archs}")
string(REPLACE ";" "," _hkp_selection_bwd_archs "${_hkp_selection_bwd_archs}")
string(REPLACE ";" "," _hkp_selection_bwd_claimed_archs "${_hkp_selection_bwd_claimed_archs}")
string(REPLACE ";" "," _hkp_selection_flydsl_cdna_archs "${_hkp_selection_flydsl_cdna_archs}")
string(REPLACE ";" "," _hkp_selection_flydsl_rdna_archs "${_hkp_selection_flydsl_rdna_archs}")
string(REPLACE ";" "," _hkp_selection_flydsl_aiw_archs "${_hkp_selection_flydsl_aiw_archs}")
target_compile_definitions(hip_kernel_provider_integration_tests
    PRIVATE
        HKP_SDPA_SELECTION_FWD_ARCHS="${_hkp_selection_fwd_archs}"
        HKP_SDPA_SELECTION_FWD_CLAIMED_ARCHS="${_hkp_selection_fwd_claimed_archs}"
        HKP_SDPA_SELECTION_BWD_ARCHS="${_hkp_selection_bwd_archs}"
        HKP_SDPA_SELECTION_BWD_CLAIMED_ARCHS="${_hkp_selection_bwd_claimed_archs}"
        HKP_SDPA_SELECTION_FLYDSL_CDNA_ARCHS="${_hkp_selection_flydsl_cdna_archs}"
        HKP_SDPA_SELECTION_FLYDSL_RDNA_ARCHS="${_hkp_selection_flydsl_rdna_archs}"
        HKP_SDPA_SELECTION_FLYDSL_AIW_ARCHS="${_hkp_selection_flydsl_aiw_archs}"
)
# The native suite drives the frontend graph builders of the ingestor lane, so it follows their
# gate (the one of the determinism device cases in determinism/CMakeLists.txt).
if(HIPDNN_ENABLE_KERNEL_INGESTOR AND HIPDNN_ENABLE_SDPA)
    target_sources(hip_kernel_provider_integration_tests PRIVATE
        sdpa_selection/IntegrationGpuSdpaNativeNoteFilter.cpp
    )
endif()
# The v9 shim suite needs the shim headers: the hipDNN option in a superbuild, the installed
# frontend's cudnn_compatibility component standalone (the pattern of
# miopen-provider/integration_tests/CMakeLists.txt). Graph::sdpa needs HIPDNN_ENABLE_SDPA.
if((HIPDNN_ENABLE_CUDNN_COMPATIBILITY OR hipdnn_frontend_cudnn_compatibility_FOUND) AND HIPDNN_ENABLE_SDPA)
    target_sources(hip_kernel_provider_integration_tests PRIVATE
        cudnn_shim/IntegrationGpuCudnnShimSdpaDeterministic.cpp
    )
    target_compile_definitions(hip_kernel_provider_integration_tests
        PRIVATE HKP_CUDNN_SHIM_SDPA_TESTS=1
    )
endif()

clang_tidy_check(hip_kernel_provider_integration_tests)

# ENVIRONMENT is forwarded to add_integration_test_target() rather than set
# afterward via set_tests_properties(): when YAML-driven CTest
# categorization is active (DNN_PROVIDER_CTEST_CATEGORIES_YAML), the raw
# hip_kernel_provider_integration_tests CTest test is never registered --
# only the tiered suites created later by apply_test_category_labels() in
# ../CMakeLists.txt are, and set_tests_properties() on the unregistered
# name is a hard CMake configure error. add_integration_test_target()
# publishes the merged environment as
# hip_kernel_provider_integration_tests_TEST_ENVIRONMENT so that later call
# can forward it to whichever suites actually exist.
#
# No descriptor entry: this suite loads the real plugin, and the engine resolves its
# descriptor tree relative to the loaded module -- the staged copy in a build tree, the
# installed copy in an install tree. Naming one explicitly would pin the build path into
# the install-time CTest file and stop the installed descriptors from ever being read.
# The conv engine group is opt-in at runtime (HIP_KERNEL_PROVIDER_ENABLE_CONV); a build that
# ships it runs its suites with the group enabled.
set(_hkp_integration_environment "")
if(HIPDNN_ENABLE_KERNEL_INGESTOR AND HIPKERNELPROVIDER_ENABLE_CONV)
    list(APPEND _hkp_integration_environment "HIP_KERNEL_PROVIDER_ENABLE_CONV=1")
endif()
add_integration_test_target(hip_kernel_provider_integration_tests ${CMAKE_CURRENT_BINARY_DIR}
    LABELS slow ENVIRONMENT ${_hkp_integration_environment})

# The same binary with the conv group not enabled: none of its engines is offered.
if(HIPDNN_ENABLE_KERNEL_INGESTOR AND HIPKERNELPROVIDER_ENABLE_CONV
   AND "naive" IN_LIST HIPKERNELPROVIDER_CONV_FAMILIES)
    add_test(NAME hip_kernel_provider_conv_opt_in_off
             COMMAND hip_kernel_provider_integration_tests
                     --gtest_filter=*IntegrationGpuConvNaive.IsOfferedOnlyWhenTheConvGroupIsEnabled*
             WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})
    set_tests_properties(hip_kernel_provider_conv_opt_in_off PROPERTIES
        LABELS "slow" ENVIRONMENT "HIP_KERNEL_PROVIDER_ENABLE_CONV=0")
endif()

# Forward the merged raw-test environment (published by add_integration_test_target)
# to the parent scope so the tiered CTest suites created in ../CMakeLists.txt can
# pick it up. Setting ENVIRONMENT directly on the raw test name here is a hard
# configure error when YAML categorization is active, hence the forwarding.
if(DEFINED hip_kernel_provider_integration_tests_TEST_ENVIRONMENT)
    set(hip_kernel_provider_integration_tests_TEST_ENVIRONMENT
        "${hip_kernel_provider_integration_tests_TEST_ENVIRONMENT}" PARENT_SCOPE)
endif()

# Register the cross-provider ASM SDPA gpu-reference integration test target. In
# standalone provider builds the harness may not already be in scope, so try to
# import it first.
if(NOT COMMAND add_external_integration_test_target)
    find_package(hipdnn_integration_tests CONFIG QUIET)
endif()

# One gpu_ref entry per HKP_PINNED_ATTENTION_ENGINES engine (src/CMakeLists.txt), serving
# the bundles its filter variable names (the unified 3D engines serve only their decode,
# seqlen_q 1, cases).
#
# Gated on the same predicate as the census and the external integration target:
# ENGINE_NAME pins this target, so a build that does not ship the engine registers one
# whose engine never appears. The predicate lives in HkpPackaging.cmake, which only an
# ingestor build includes.
#
# Routed into the engine's architecture shard, not the common arch-neutral directory: the
# handler prunes by the first gfx directory in the path, so the entry goes when the engine
# does. Left in the common file it survives into a package for another architecture,
# where the engine ranks nothing, every case declines and the entry reports success
# having run nothing.
#
# hkp_finalize_census_install() folds the accumulator into that shard's CTest file,
# in both YAML modes: src/ hands it whichever common entrypoint that configuration
# produced, and the discovery stub goes there, so a sharded entry is reachable
# whether or not categorization is on.
#
# An unset filter variable expands to "", and add_external_integration_test_target() then
# passes no --gtest_filter: the engine-pinned target runs every bundle.
if(NOT HKP_PINNED_ATTENTION_ENGINES)
    message(FATAL_ERROR
        "HKP_PINNED_ATTENTION_ENGINES must be set in src/CMakeLists.txt before "
        "add_subdirectory(integration_tests)")
endif()
set(_engines ${HKP_PINNED_ATTENTION_ENGINES})
while(_engines)
    list(POP_FRONT _engines _arch _snake _local _filter_var _toml _categories_var)
    if(NOT ${_filter_var})
        message(FATAL_ERROR
            "${_filter_var} must be set in src/CMakeLists.txt before "
            "add_subdirectory(integration_tests)")
    endif()

    set(_available FALSE)
    if(HIPDNN_ENABLE_KERNEL_INGESTOR)
        hkp_product_ships_engine_for_arch(_available "hipkernel:${_local}" ${_arch})
    endif()
    if(HIPDNN_ENABLE_KERNEL_INGESTOR AND HIPDNN_ENABLE_SDPA
       AND _available
       AND TARGET hipdnn_integration_tests AND COMMAND add_external_integration_test_target)
        hkp_reserve_census_shard(_shard_dest ${_arch})

        add_external_integration_test_target(
            TARGET_NAME hip_kernel_provider_${_arch}_attention_${_snake}_gpu_ref_integration_tests
            PLUGIN_TARGET hip_kernel_provider
            ENGINE_NAME   "hipkernel:${_local}"
            INSTALL_SUBDIR hip_kernel_provider
            INSTALL_DESTINATION "${_shard_dest}"
            INSTALL_STAGING_KEY hkp_census_${_arch}
            REFERENCE_EXECUTOR gpu
            GTEST_FILTER "${${_filter_var}}"
            ENVIRONMENT_MODIFICATION ${TEST_ENVIRONMENT_MODIFICATION}
        )
    endif()
endwhile()

# The FlyDSL SDPA backward engines, one gpu-reference target per (engine, architecture)
# the product ships. Split ships gfx950, gfx90a, gfx942, gfx11-generic and gfx12-generic content, which the pack
# expands to every gfx11 and gfx12 member this build targets; merged ships gfx950 only. Gated and
# routed per architecture exactly as the pinned attention targets above: the predicate is
# the one the census uses, and the entry installs into that architecture's shard so a
# package without the architecture carries no entry for an engine it no longer ships. The
# backward bundles include bf16 cases, so the target takes the engine's tolerance config,
# as its tiered checks do.
foreach(_hkp_bwd_engine IN ITEMS split merged)
    foreach(_hkp_bwd_arch IN LISTS HKP_FLYDSL_SDPA_BWD_ARCHS)
        set(_hkp_bwd_ships FALSE)
        if(HIPDNN_ENABLE_KERNEL_INGESTOR)
            hkp_product_ships_engine_for_arch(_hkp_bwd_ships
                "hipkernel:flydsl_sdpa_bwd_${_hkp_bwd_engine}" ${_hkp_bwd_arch})
        endif()
        if(NOT (HIPKERNELPROVIDER_FLYDSL_ACTIVE AND HIPDNN_ENABLE_KERNEL_INGESTOR
                AND HIPDNN_ENABLE_SDPA AND _hkp_bwd_ships
                AND TARGET hipdnn_integration_tests AND COMMAND add_external_integration_test_target))
            continue()
        endif()

        # The shard names this TOML, so it is reserved with the shard as well as passed as
        # TEST_CONFIG; hkp_reserve_census_shard() says why. It is the per-architecture file
        # the external-integration registration shares.
        hkp_flydsl_sdpa_bwd_arch_toml(_hkp_bwd_toml ${_hkp_bwd_engine} ${_hkp_bwd_arch})
        hkp_reserve_census_shard(_hkp_bwd_shard_dest ${_hkp_bwd_arch} FILES "${_hkp_bwd_toml}")
        set(_hkp_bwd_verify_args "")
        if(_hkp_bwd_arch STREQUAL "gfx1250")
            set(_hkp_bwd_verify_args --require-verified-on-arch gfx1250)
        endif()
        add_external_integration_test_target(
            TARGET_NAME hip_kernel_provider_flydsl_sdpa_bwd_${_hkp_bwd_engine}_${_hkp_bwd_arch}_gpu_ref_integration_tests
            PLUGIN_TARGET hip_kernel_provider
            ENGINE_NAME   "hipkernel:flydsl_sdpa_bwd_${_hkp_bwd_engine}"
            INSTALL_SUBDIR hip_kernel_provider
            INSTALL_DESTINATION "${_hkp_bwd_shard_dest}"
            INSTALL_STAGING_KEY hkp_census_${_hkp_bwd_arch}
            REFERENCE_EXECUTOR gpu
            TEST_CONFIG "${_hkp_bwd_toml}"
            EXTRA_ARGS ${_hkp_bwd_verify_args}
            GTEST_FILTER "quick_SdpaBackward_*:standard_SdpaBackward_*:comprehensive_SdpaBackward_*:full_SdpaBackward_*:-*_fwd_pair*"
            ENVIRONMENT_MODIFICATION ${TEST_ENVIRONMENT_MODIFICATION}
        )
    endforeach()
endforeach()

# The ASM SDPA forward engine against the GPU reference, on the quick forward bundles. The
# C++ suite this once named (Smoke/IntegrationGpuSdpaFwdBfp16) no longer builds by default
# (BUILD_CPP_GRAPH_TESTS), so a filter on it ran zero tests and failed; the bundle suites
# are always registered, and are named after their folder (quick_SdpaFwd_<layout>).
if(ENABLE_ASM_SDPA_ENGINE AND HIPDNN_ENABLE_SDPA
   AND TARGET hipdnn_integration_tests AND COMMAND add_external_integration_test_target)
    add_external_integration_test_target(
        TARGET_NAME hip_kernel_provider_asm_sdpa_gpu_ref_integration_tests
        PLUGIN_TARGET hip_kernel_provider
        ENGINE_NAME ASM_SDPA_ENGINE
        INSTALL_SUBDIR hip_kernel_provider
        REFERENCE_EXECUTOR gpu
        GTEST_FILTER
            quick_SdpaFwd_*
        ENVIRONMENT_MODIFICATION
            ${TEST_ENVIRONMENT_MODIFICATION}
    )
endif()
