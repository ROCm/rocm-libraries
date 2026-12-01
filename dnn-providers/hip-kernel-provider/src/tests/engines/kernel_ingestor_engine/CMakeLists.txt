# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

target_sources(hip_kernel_provider_tests PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/TestCodeObjectTarget.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/TestConvEngineGroupGate.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/TestHandleDeviceResolver.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/TestIngestorKernelCode.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/TestIngestorPlanRestoreChecks.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/TestKernelIngestorEngine.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/TestLaunchKernelDefinition.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/TestMultiLaunchEndToEnd.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/TestRankingTraceSupport.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/TestUnpulledModelsRecord.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/TestRestoredIngestorPlan.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestPointwiseAddDispatchHandler.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestPointwiseAddMatchers.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestStandalonePointwise.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestConvFwdPack.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestAttentionDensePersistent.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestGfx950AttentionDenseMatchers.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestAttentionDenseGeometry.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestAttentionDenseSignature.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestAttentionDenseDispatch.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestAttentionDenseMatchers.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestGfx942AttentionUnified3dGeometry.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestGfx942AttentionUnified3dSplitRule.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestGfx942AttentionUnified3dAdmission.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestGfx942AttentionUnified3dMatchers.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestGfx942AttentionUnified3dScorer.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestGfx942AttentionUnified3dSignature.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestGfx942AttentionUnified3dArguments.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestGfx950AttentionUnified2DMatchers.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestGfx950AttentionUnified2DGeometry.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestGfx950AttentionUnified2DSignature.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestGfx950AttentionUnified2DDispatch.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestGfx950AttentionUnified3DMatchers.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestGfx950AttentionUnified3DGeometry.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestGfx950AttentionUnified3DSignature.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestGfx950AttentionUnified3DDispatch.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestGfx942AttentionUnified2DMatchers.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestGfx942AttentionUnified2DGeometry.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestGfx942AttentionUnified2DSignature.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestGfx942AttentionUnified2DDispatch.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestUnifiedAttentionGeometry.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestGfx950ConvFwdMatchers.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestGfx950ConvFwdGeometry.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestGfx950ConvFwdAotSelection.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestGfx942AttentionDenseMatchers.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestGfx1151WmmaAttentionMatchers.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestFlydslSdpaBwdMatcher.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestGfx950ConvDgradGeometry.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestGfx950ConvDgradMatchers.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestGfx1250ConvDgradGeometry.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestGfx1250ConvDgradMatchers.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestGfx1151WmmaAttentionPaged.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestIngestorDispatchAliases.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestPackLaunchValues.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/serialization/TestIngestorPlanHeader.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/serialization/TestIngestorPlanCodec.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/serialization/TestIngestorPlanLaunchContractGoldens.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/serialization/TestSerializableSourceKind.cpp
)

# The gfx942 unified 3D host tests check the engine's C++ restatements of rocKE rules
# (admission, split rule, kernel arguments) against tables rocKE itself
# answers. Each table is generated here, in the build tree, from the rocKE source tree and
# is never committed, so it cannot drift from rocKE. The generators need only the standard
# library and rocKE's Python, so this runs whether or not the rocKE engine is built. The
# depfile lists every rocKE module a generator imported: changing any of them regenerates
# its table, and the test that includes it then checks the C++ against the new answers.
find_package(Python3 COMPONENTS Interpreter REQUIRED)
set(_gfx942_u3d_packs "${CMAKE_CURRENT_SOURCE_DIR}/packs")
set(_gfx942_u3d_generated "${CMAKE_CURRENT_BINARY_DIR}/generated")
set(_gfx942_u3d_tables)
foreach(_table admission:Admission split_rule:SplitRule arguments:Arguments)
    string(REPLACE ":" ";" _table "${_table}")
    list(GET _table 0 _script)
    list(GET _table 1 _name)
    set(_inc "${_gfx942_u3d_generated}/Gfx942AttentionUnified3d${_name}Table.inc")
    add_custom_command(
        OUTPUT "${_inc}"
        COMMAND "${Python3_EXECUTABLE}" -I
                "${_gfx942_u3d_packs}/gen_gfx942_attention_unified_3d_table.py"
                "${_gfx942_u3d_packs}/gen_gfx942_attention_unified_3d_${_script}.py"
                --out "${_inc}" --depfile "${_inc}.d"
        DEPENDS "${_gfx942_u3d_packs}/gen_gfx942_attention_unified_3d_table.py"
                "${_gfx942_u3d_packs}/gen_gfx942_attention_unified_3d_${_script}.py"
        DEPFILE "${_inc}.d"
        COMMENT "Generating the gfx942 unified 3D ${_script} table from rocKE"
        VERBATIM)
    list(APPEND _gfx942_u3d_tables "${_inc}")
endforeach()
# hip_kernel_provider_tests is created in the parent directory, so the custom commands
# above reach it through this target rather than as its sources.
add_custom_target(hkp_gfx942_unified_3d_test_tables DEPENDS ${_gfx942_u3d_tables}
                  COMMENT "gfx942 unified 3D test tables generated from rocKE")
add_dependencies(hip_kernel_provider_tests hkp_gfx942_unified_3d_test_tables)
target_include_directories(hip_kernel_provider_tests PRIVATE "${_gfx942_u3d_generated}")

# The schema hash test compares the pinned constant with the hash of the schema file. Line
# ends are normalised to LF, so a CRLF checkout gives the same hash.
set(HKP_INGESTOR_PLAN_SOURCE_DIR
    "${CMAKE_CURRENT_SOURCE_DIR}/../../../engines/kernel_ingestor_engine")
set(HKP_INGESTOR_PLAN_SCHEMA "${HKP_INGESTOR_PLAN_SOURCE_DIR}/serialization/ingestor_plan.fbs")
file(READ "${HKP_INGESTOR_PLAN_SCHEMA}" HKP_INGESTOR_PLAN_SCHEMA_TEXT)
string(REPLACE "\r\n" "\n" HKP_INGESTOR_PLAN_SCHEMA_TEXT "${HKP_INGESTOR_PLAN_SCHEMA_TEXT}")
string(SHA256 HKP_INGESTOR_PLAN_SCHEMA_HASH "${HKP_INGESTOR_PLAN_SCHEMA_TEXT}")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${HKP_INGESTOR_PLAN_SCHEMA}")
set_property(
    SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/serialization/TestIngestorPlanHeader.cpp
    TARGET_DIRECTORY hip_kernel_provider_tests
    APPEND PROPERTY COMPILE_DEFINITIONS
    "HKP_INGESTOR_PLAN_SCHEMA_SHA256=\"${HKP_INGESTOR_PLAN_SCHEMA_HASH}\"")

# The census suites, which live in the binary that is never invoked bare because each
# needs a shard and an architecture supplied by the entry that runs it. TestConvFwdPack
# stays above: it reads across the unit and unit_shared shards, so no single-shard entry
# can carry it and it states its inventory through the ordinary host run instead.
target_sources(hip_kernel_provider_census_tests PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestStandalonePointwisePacks.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestPointwisePacks.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestGfx950AttentionDensePacks.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestGfx950ConvFwdAotPacks.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestGfx950ConvFwdAotSeedPacks.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestGfx950AttentionDenseCatalogTiles.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestGfx942AttentionUnified3dPacks.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestGfx942AttentionUnified3dModelBinding.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestGfx950AttentionUnified2DPacks.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestGfx950AttentionUnified2DCatalogTiles.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestGfx942AttentionUnified2DPacks.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestGfx942AttentionUnified2DCatalogTiles.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestGfx950AttentionUnified3DPacks.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestGfx950AttentionUnified3DCatalogTiles.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestGfx942AttentionDensePacks.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestGfx942AttentionDenseCatalogTiles.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestGfx942AttentionDenseModelBinding.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestGfx1151WmmaAttentionPacks.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestGfx1151WmmaAttentionCatalog.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestGfx1151WmmaAttentionDecodePacks.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestGfx950ConvDgradAotPacks.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestGfx1250ConvDgradAotPacks.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestGfx1250ConvDgradAotModelBinding.cpp
)

# FlyDSL's suites ride FlyDSL's gate, not the ingestor's: they read a shard only FlyDSL
# stages, and the cases that do it call loadedSet(), which throws rather than skipping when
# no shard is there. The sources above are the generic ingestor suites and stay ungated.
#
# Split across the two binaries on the same rule as the packs above: the census over the
# staged shard goes to the census binary, and the seam suites -- matchers, scoring,
# dispatch, the real launches -- stay in the ordinary one.
if(HIPKERNELPROVIDER_ENABLE_CONV)
    # The host-side problem and gate suites. They resolve the family's native symbols, so
    # each builds with its family's registration (one with none builds always).
    target_sources(hip_kernel_provider_tests PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestConvDepthwiseValuProblem.cpp)
    target_sources(hip_kernel_provider_tests PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestGpuWrwReference.cpp)
    target_include_directories(hip_kernel_provider_tests PRIVATE "${PROJECT_SOURCE_DIR}/conv/tools")
    if("naive" IN_LIST HIPKERNELPROVIDER_CONV_FAMILIES)
        target_sources(hip_kernel_provider_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestConvNaiveProblem.cpp
                                                          ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestConvEpilogue.cpp
                                                          ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestGpuConvEpilogueActivations.cpp)
    endif()
    if("depthwise_rows" IN_LIST HIPKERNELPROVIDER_CONV_FAMILIES)
        target_sources(hip_kernel_provider_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestConvDepthwiseRowsProblem.cpp)
    endif()
    if("depthwise_mfma" IN_LIST HIPKERNELPROVIDER_CONV_FAMILIES)
        target_sources(hip_kernel_provider_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestConvDepthwiseMfmaProblem.cpp)
    endif()
    if("igemm_nchw" IN_LIST HIPKERNELPROVIDER_CONV_FAMILIES)
        target_sources(hip_kernel_provider_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestConvIgemmNchwProblem.cpp)
    endif()
    if("wrw" IN_LIST HIPKERNELPROVIDER_CONV_FAMILIES)
        target_sources(hip_kernel_provider_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestConvWrwProblem.cpp)
    endif()
    if("stem_bwd" IN_LIST HIPKERNELPROVIDER_CONV_FAMILIES)
        target_sources(hip_kernel_provider_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestConvStemBwdProblem.cpp)
    endif()
    if("winograd" IN_LIST HIPKERNELPROVIDER_CONV_FAMILIES)
        target_sources(hip_kernel_provider_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestConvWinogradProblem.cpp)
    endif()
    if("winograd_nd" IN_LIST HIPKERNELPROVIDER_CONV_FAMILIES)
        target_sources(hip_kernel_provider_tests PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestConvWinogradNdProblem.cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestGpuConvWinogradNd.cpp)
    endif()
    if("direct" IN_LIST HIPKERNELPROVIDER_CONV_FAMILIES)
        target_sources(hip_kernel_provider_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestConvDirectProblem.cpp)
    endif()
    if("smallc" IN_LIST HIPKERNELPROVIDER_CONV_FAMILIES)
        target_sources(hip_kernel_provider_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestConvSmallcProblem.cpp)
    endif()
    if("fft" IN_LIST HIPKERNELPROVIDER_CONV_FAMILIES)
        target_sources(hip_kernel_provider_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestConvFftProblem.cpp)
    endif()
    if("group_valu_wrw" IN_LIST HIPKERNELPROVIDER_CONV_FAMILIES)
        target_sources(hip_kernel_provider_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestConvGroupValuWrwProblem.cpp)
    endif()
    if("group_valu" IN_LIST HIPKERNELPROVIDER_CONV_FAMILIES)
        target_sources(hip_kernel_provider_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestConvGroupValuProblem.cpp)
    endif()
    if("narrow" IN_LIST HIPKERNELPROVIDER_CONV_FAMILIES)
        target_sources(hip_kernel_provider_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestConvNarrowProblem.cpp)
    endif()
    # A family's engine suites load its catalogs and resolve its native symbols, so they
    # build only when the family is served -- its DVC-stored catalogs were pulled
    # (conv/ConvContent.cmake).
    if("naive" IN_LIST HIPKERNELPROVIDER_CONV_FAMILIES)
        target_sources(hip_kernel_provider_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestGpuConvNaive.cpp)
    endif()
    # One suite for the depthwise VALU forward/backward-data and backward-weights engines.
    if("depthwise_valu" IN_LIST HIPKERNELPROVIDER_CONV_FAMILIES
       AND "depthwise_valu_wrw" IN_LIST HIPKERNELPROVIDER_CONV_FAMILIES)
        target_sources(hip_kernel_provider_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestGpuConvDepthwiseValu.cpp)
    endif()
    if("depthwise_rows" IN_LIST HIPKERNELPROVIDER_CONV_FAMILIES)
        target_sources(hip_kernel_provider_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestGpuConvDepthwiseRows.cpp)
    endif()
    if("depthwise_mfma" IN_LIST HIPKERNELPROVIDER_CONV_FAMILIES)
        target_sources(hip_kernel_provider_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestGpuConvDepthwiseMfma.cpp)
    endif()
    if("igemm" IN_LIST HIPKERNELPROVIDER_CONV_FAMILIES)
        target_sources(hip_kernel_provider_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestGpuConvIgemm.cpp)
    endif()
    if("igemm_nchw" IN_LIST HIPKERNELPROVIDER_CONV_FAMILIES)
        target_sources(hip_kernel_provider_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestGpuConvIgemmNchw.cpp)
    endif()
    if("wrw" IN_LIST HIPKERNELPROVIDER_CONV_FAMILIES)
        target_sources(hip_kernel_provider_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestGpuConvWrw.cpp)
    endif()
    if("stem_bwd" IN_LIST HIPKERNELPROVIDER_CONV_FAMILIES)
        target_sources(hip_kernel_provider_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestGpuConvStemBwd.cpp)
    endif()
    if("winograd" IN_LIST HIPKERNELPROVIDER_CONV_FAMILIES)
        target_sources(hip_kernel_provider_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestGpuConvWinograd.cpp)
    endif()
    if("direct" IN_LIST HIPKERNELPROVIDER_CONV_FAMILIES)
        target_sources(hip_kernel_provider_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestGpuConvDirect.cpp)
    endif()
    if("smallc" IN_LIST HIPKERNELPROVIDER_CONV_FAMILIES)
        target_sources(hip_kernel_provider_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestGpuConvSmallc.cpp)
    endif()
    if("group" IN_LIST HIPKERNELPROVIDER_CONV_FAMILIES)
        target_sources(hip_kernel_provider_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestGpuConvGroup.cpp)
    endif()
    if("fft" IN_LIST HIPKERNELPROVIDER_CONV_FAMILIES)
        target_sources(hip_kernel_provider_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestGpuConvFft.cpp)
    endif()
    if("group_valu_wrw" IN_LIST HIPKERNELPROVIDER_CONV_FAMILIES)
        target_sources(hip_kernel_provider_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestGpuConvGroupValuWrw.cpp)
    endif()
    if("group_valu" IN_LIST HIPKERNELPROVIDER_CONV_FAMILIES)
        target_sources(hip_kernel_provider_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestGpuConvGroupValu.cpp)
    endif()
    if("narrow" IN_LIST HIPKERNELPROVIDER_CONV_FAMILIES)
        target_sources(hip_kernel_provider_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestGpuConvNarrow.cpp)
    endif()
    if(HIPKERNELPROVIDER_CONV_FAMILIES)
        target_sources(hip_kernel_provider_tests PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestConvDescriptorShards.cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestConvCompileCensus.cpp)
    endif()
endif()

if(HIPKERNELPROVIDER_FLYDSL_ACTIVE)
    target_sources(hip_kernel_provider_tests PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestFlydslRmsNormEngine.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestFlydslRmsNormBwdEngine.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestFlydslRmsNormObjects.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestFlydslSdpaRdnaEngine.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestFlydslSdpaCdnaEngine.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestFlydslSdpaBwdEngine.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestFlydslSdpaBwdSplitEngine.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestFlydslSdpaBwdObjects.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestFlydslSdpaBwdRemovedKeys.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestFlydslSdpaBwdParity.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestFlydslSdpaBwdObjectsPerObject.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestFlydslSdpaBwdPhiloxOracle.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestFlydslSdpaBwdPhiloxDevice.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestFlydslSdpaObjects.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestFlydslSdpaDropout.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestFlydslSdpaHeadPad.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestFlydslSdpaAiwClasses.cpp
    )
    # The architectures each op has objects for, so a device case that finds none
    # staged on one of them fails instead of skipping (FlydslNormDeviceTestSupport.hpp).
    # The content list, not what this build packs: both test binaries are host artifacts that
    # a multi-arch build (TheRock RFC 0008) compiles in one architecture's shard and runs on
    # every other, so the tests ask at run time whether the device's shard is staged.
    foreach(_flydsl_op rmsnorm rmsnorm_bwd sdpa_cdna sdpa_cdna_dualwave sdpa_cdna_decode
                       sdpa_rdna sdpa_rdna_decode sdpa_aiw sdpa_dropout_mask
                       sdpa_head_pad sdpa_bwd_merged sdpa_bwd_prep sdpa_bwd_dkdv
                       sdpa_bwd_dq)
        string(REPLACE ";" "," _flydsl_archs
                       "${HIPKERNELPROVIDER_FLYDSL_CONTENT_ARCHS_${_flydsl_op}}")
        string(TOUPPER "${_flydsl_op}" _flydsl_op_upper)
        foreach(_hkp_target hip_kernel_provider_tests hip_kernel_provider_census_tests)
            target_compile_definitions(${_hkp_target} PRIVATE
                HIPKERNELPROVIDER_FLYDSL_ARCHS_${_flydsl_op_upper}="${_flydsl_archs}")
        endforeach()
    endforeach()
    # The gfx11, gfx12, gfx90a and gfx942 verdict tables and the manifests whose hashes they name, staged beside the
    # descriptor trees so a relocated or staged build tree carries them: the split SDPA
    # backward suites (census and seam) resolve them from the executable's own directory like
    # the descriptor roots. configure_file re-copies when a source changes.
    set(HKP_FLYDSL_SDPA_BWD_DATA_RELDIR "${HIPKERNELPROVIDER_TEST_DESCRIPTOR_RELDIR}/flydsl_sdpa_bwd")
    set(_hkp_bwd_data "${HIPKERNELPROVIDER_TEST_DESCRIPTOR_BUILD_DIR}/flydsl_sdpa_bwd")
    set(_hkp_provider_root "${HKP_INGESTOR_PLAN_SOURCE_DIR}/../../..")
    configure_file("${_hkp_provider_root}/flydsl/tests/data/sdpa_bwd_probe_graphs.csv"
                   "${_hkp_bwd_data}/sdpa_bwd_probe_graphs.csv" COPYONLY)
    # Each entry is <verdict table arch>:<content directory the table's hashes name>.
    foreach(_hkp_bwd_table gfx11:gfx11-generic gfx12:gfx12-generic gfx90a:gfx90a gfx942:gfx942)
        string(REPLACE ":" ";" _hkp_bwd_table_parts "${_hkp_bwd_table}")
        list(GET _hkp_bwd_table_parts 0 _hkp_bwd_table_arch)
        list(GET _hkp_bwd_table_parts 1 _hkp_bwd_table_content)
        configure_file("${_hkp_provider_root}/flydsl/tests/data/sdpa_bwd_${_hkp_bwd_table_arch}_verdicts.csv"
                       "${_hkp_bwd_data}/sdpa_bwd_${_hkp_bwd_table_arch}_verdicts.csv" COPYONLY)
        foreach(_hkp_bwd_op sdpa_bwd_prep sdpa_bwd_dkdv sdpa_bwd_dq)
            set(_hkp_bwd_manifest
                "${HKP_INGESTOR_PLAN_SOURCE_DIR}/descriptors/FlyDSL/${_hkp_bwd_op}/${_hkp_bwd_table_content}/manifest.json")
            if(EXISTS "${_hkp_bwd_manifest}")
                configure_file("${_hkp_bwd_manifest}"
                               "${_hkp_bwd_data}/${_hkp_bwd_op}/${_hkp_bwd_table_content}/manifest.json" COPYONLY)
            endif()
        endforeach()
    endforeach()
    foreach(_hkp_verdict_target hip_kernel_provider_tests hip_kernel_provider_census_tests)
        target_compile_definitions(${_hkp_verdict_target} PRIVATE
            HKP_FLYDSL_SDPA_BWD_DATA_RELDIR="${HKP_FLYDSL_SDPA_BWD_DATA_RELDIR}")
    endforeach()
    target_sources(hip_kernel_provider_census_tests PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestFlydslRmsNormPacks.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestFlydslRmsNormBwdPacks.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestFlydslSdpaRdnaPacks.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestFlydslSdpaRdnaDecodePacks.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestFlydslSdpaAiwPacks.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestFlydslSdpaCdnaPacks.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestFlydslSdpaBwdPacks.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestFlydslSdpaBwdSplitPacks.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestFlydslModelBinding.cpp
    )
endif()
