# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

target_sources(hip_kernel_provider_tests PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/TestCodeObjectTarget.cpp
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
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestAttentionDenseStrides.cpp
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
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestSdpaGraphMatch.cpp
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
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestAttentionGeneralBwdMatch.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestAttentionGeneralBwdGeometry.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestAttentionGeneralBwdSignature.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestAttentionGeneralBwdReplay.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestGfx1151WmmaAttentionPaged.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestIngestorDispatchAliases.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestPackLaunchValues.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/serialization/TestIngestorPlanHeader.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/serialization/TestIngestorPlanCodec.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/serialization/TestIngestorPlanLaunchContractGoldens.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/serialization/TestSerializableSourceKind.cpp
)

# Some host tests check the engine's C++ restatements of rocKE rules (admission, split
# rule, kernel arguments) against tables rocKE itself answers. Each table is generated
# here, in the build tree, from the rocKE source tree by one gen_*.py script under
# packs/, run through packs/gen_rocke_table.py, and is never committed, so it cannot
# drift from rocKE. The generators need only the standard library and rocKE's Python,
# so this runs whether or not the rocKE engine is built. The depfile lists every rocKE
# module a generator imported: changing any of them regenerates its table, and the test
# that includes it then checks the C++ against the new answers.
find_package(Python3 COMPONENTS Interpreter REQUIRED)
set(_rocke_table_packs "${CMAKE_CURRENT_SOURCE_DIR}/packs")
set(_rocke_table_generated "${CMAKE_CURRENT_BINARY_DIR}/generated")
set(_rocke_tables)
# <generator script, without .py>:<table, without .inc>
foreach(_table
        gen_gfx942_attention_unified_3d_admission:Gfx942AttentionUnified3dAdmissionTable
        gen_gfx942_attention_unified_3d_split_rule:Gfx942AttentionUnified3dSplitRuleTable
        gen_gfx942_attention_unified_3d_arguments:Gfx942AttentionUnified3dArgumentsTable
        gen_rocke_kernel_signatures:RockeKernelSignaturesTable)
    string(REPLACE ":" ";" _table "${_table}")
    list(GET _table 0 _script)
    list(GET _table 1 _name)
    set(_inc "${_rocke_table_generated}/${_name}.inc")
    add_custom_command(
        OUTPUT "${_inc}"
        COMMAND "${Python3_EXECUTABLE}" -I
                "${_rocke_table_packs}/gen_rocke_table.py"
                "${_rocke_table_packs}/${_script}.py"
                --out "${_inc}" --depfile "${_inc}.d"
        DEPENDS "${_rocke_table_packs}/gen_rocke_table.py"
                "${_rocke_table_packs}/${_script}.py"
        DEPFILE "${_inc}.d"
        COMMENT "Generating ${_name} from rocKE"
        VERBATIM)
    list(APPEND _rocke_tables "${_inc}")
endforeach()
# hip_kernel_provider_tests is created in the parent directory, so the custom commands
# above reach it through this target rather than as its sources.
add_custom_target(hkp_rocke_test_tables DEPENDS ${_rocke_tables}
                  COMMENT "Host test tables generated from rocKE")
foreach(_tests hip_kernel_provider_tests hip_kernel_provider_census_tests)
    add_dependencies(${_tests} hkp_rocke_test_tables)
    target_include_directories(${_tests} PRIVATE "${_rocke_table_generated}")
endforeach()

# Which dense bodies read their strides, as rocKE answers it for every kernel the pack ships and
# for one flip of each body class, for the census to hold the engine's rule to (the census suites
# TestGfx9[45]0AttentionDenseCatalogTiles). Same mechanism as the tables above: generated into the
# build tree from the rocKE source tree, never committed. The input is each arch's shipped kernel
# descriptor pack (`*_attention_dense.kdp.json`, which records the rocKE spec each kernel is built
# from), found under the production source root the pack step compiles from; with none the table is
# empty and the census says so. The driver and the `_gfx942_u3d_*` paths are the ones above: the
# driver runs any table generator it is given, so this gfx950 and gfx942 table shares them.
set(_dense_served_args)
set(_dense_served_inputs)
foreach(_arch gfx950 gfx942)
    set(_kdp)
    if(HIPKERNELPROVIDER_PRODUCTION_SOURCE_ROOT)
        file(GLOB_RECURSE _kdp
             "${HIPKERNELPROVIDER_PRODUCTION_SOURCE_ROOT}/*${_arch}_attention_dense.kdp.json")
    endif()
    if(_kdp)
        list(GET _kdp 0 _kdp)
        list(APPEND _dense_served_args "--generator-arg=${_arch}=${_kdp}")
        list(APPEND _dense_served_inputs "${_kdp}")
    endif()
endforeach()
set(_dense_served_inc "${_gfx942_u3d_generated}/AttentionDenseServedSetTable.inc")
add_custom_command(
    OUTPUT "${_dense_served_inc}"
    COMMAND "${Python3_EXECUTABLE}" -I
            "${_gfx942_u3d_packs}/gen_gfx942_attention_unified_3d_table.py"
            "${_gfx942_u3d_packs}/gen_attention_dense_served_set.py"
            --out "${_dense_served_inc}" --depfile "${_dense_served_inc}.d"
            ${_dense_served_args}
    DEPENDS "${_gfx942_u3d_packs}/gen_gfx942_attention_unified_3d_table.py"
            "${_gfx942_u3d_packs}/gen_attention_dense_served_set.py"
            ${_dense_served_inputs}
    DEPFILE "${_dense_served_inc}.d"
    COMMENT "Generating the dense attention served-set table from rocKE"
    VERBATIM)
add_custom_target(hkp_dense_served_set_table DEPENDS "${_dense_served_inc}"
                  COMMENT "dense attention served-set table generated from rocKE")
add_dependencies(hip_kernel_provider_census_tests hkp_dense_served_set_table)
target_include_directories(hip_kernel_provider_census_tests PRIVATE "${_gfx942_u3d_generated}")

# The dense stride predicate's C++ twin is held to the vectors file rocKE's Python predicate
# is held to (TestAttentionDenseStrides). rocKE owns the file, so the test reads it from the
# rocKE tree, embedded into the test binary at configure time as rocKE's own C++ twin tests do,
# so an installed test needs no data path. configure_file rewrites the .inc only when the bytes
# change, so a reconfigure does not force a recompile.
set(_dense_stride_vectors
    "${CMAKE_CURRENT_SOURCE_DIR}/../../../../rocke/platform/tests/golden/attention_dense_stride_vectors.json")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_dense_stride_vectors}")
file(READ "${_dense_stride_vectors}" _dense_stride_vectors_hex HEX)
string(REGEX REPLACE "([0-9a-f][0-9a-f])" "0x\\1," _dense_stride_vectors_bytes
                     "${_dense_stride_vectors_hex}")
string(REGEX REPLACE "(0x..,0x..,0x..,0x..,0x..,0x..,0x..,0x..,0x..,0x..,0x..,0x..,0x..,0x..,0x..,0x..,)"
                     "\\1\n" _dense_stride_vectors_bytes "${_dense_stride_vectors_bytes}")
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/generated/attention_dense_stride_vectors.inc.tmp"
     "${_dense_stride_vectors_bytes}\n")
configure_file("${CMAKE_CURRENT_BINARY_DIR}/generated/attention_dense_stride_vectors.inc.tmp"
               "${CMAKE_CURRENT_BINARY_DIR}/generated/attention_dense_stride_vectors.inc"
               COPYONLY)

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
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestAttentionGeneralBwdPacks.cpp
)

# FlyDSL's suites ride FlyDSL's gate, not the ingestor's: they read a shard only FlyDSL
# stages, and the cases that do it call loadedSet(), which throws rather than skipping when
# no shard is there. The sources above are the generic ingestor suites and stay ungated.
#
# Split across the two binaries on the same rule as the packs above: the census over the
# staged shard goes to the census binary, and the seam suites -- matchers, scoring,
# dispatch, the real launches -- stay in the ordinary one.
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
    # The gfx11, gfx90a and gfx942 verdict tables and the manifests whose hashes they name, staged beside the
    # descriptor trees so a relocated or staged build tree carries them: the split SDPA
    # backward suites (census and seam) resolve them from the executable's own directory like
    # the descriptor roots. configure_file re-copies when a source changes.
    set(HKP_FLYDSL_SDPA_BWD_DATA_RELDIR "${HIPKERNELPROVIDER_TEST_DESCRIPTOR_RELDIR}/flydsl_sdpa_bwd")
    set(_hkp_bwd_data "${HIPKERNELPROVIDER_TEST_DESCRIPTOR_BUILD_DIR}/flydsl_sdpa_bwd")
    set(_hkp_provider_root "${HKP_INGESTOR_PLAN_SOURCE_DIR}/../../..")
    configure_file("${_hkp_provider_root}/flydsl/tests/data/sdpa_bwd_probe_graphs.csv"
                   "${_hkp_bwd_data}/sdpa_bwd_probe_graphs.csv" COPYONLY)
    # Each entry is <verdict table arch>:<content directory the table's hashes name>.
    foreach(_hkp_bwd_table gfx11:gfx11-generic gfx90a:gfx90a gfx942:gfx942)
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
