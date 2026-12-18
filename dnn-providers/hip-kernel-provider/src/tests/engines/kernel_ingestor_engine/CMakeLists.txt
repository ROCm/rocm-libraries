# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

target_sources(hip_kernel_provider_tests PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/TestCodeObjectTarget.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/TestConvEngineGroupGate.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/TestHandleDeviceResolver.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/TestIngestorKernelCode.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/TestIngestorPlanMultiKernelCapture.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/TestIngestorPlanMultiKernelRestore.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/TestIngestorPlanRestoreChecks.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/TestKernelIngestorEngine.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/TestLaunchKernelDefinition.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/TestMultiLaunchEndToEnd.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/TestMultiLaunchSaveLoad.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/TestRankingTraceSupport.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/TestUnpulledModelsRecord.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/TestRestoredIngestorPlan.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/TestRestoredSlotProgramPlan.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestEnginePredictorCensus.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestModelBindingSupport.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/helpers/TestMetadataFillContract.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/helpers/TestMetadataFillGpu.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/helpers/TestMetadataFillHiprtc.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/helpers/TestMetadataFillPlan.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/helpers/TestMetadataFillProgramCache.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/helpers/TestMetadataFillSections.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestPointwiseAddDispatchHandler.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestPointwiseAddMatchers.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestStandalonePointwise.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestBatchnormInferencePointwisePack.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestConvFwdPack.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestPointwiseDeclarativeMatch.cpp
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
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestConvNchwTranspose.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestGfx950ConvFwdGeometry.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestGfx950ConvFwdAotSelection.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestGfx942ConvFwdGeometry.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestGfx942ConvFwdMatchers.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestGfx942ConvFwdAotSelection.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestGfx942AttentionDenseMatchers.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestGfx1151WmmaAttentionMatchers.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestFlydslSdpaBwdMatcher.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestGfx950ConvDgradGeometry.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestGfx950ConvDgradMatchers.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestGfx942ConvDgradGeometry.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestGfx942ConvDgradMatchers.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestGfx1250ConvDgradGeometry.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestGfx1250ConvDgradMatchers.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestAttentionGeneralBwdMatch.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestAttentionGeneralBwdGeometry.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestAttentionGeneralBwdSignature.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestAttentionGeneralBwdReplay.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestGfx1151WmmaAttentionPaged.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestGfx1250ConvFwdAotGeometry.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestGfx1250ConvFwdAotMatchers.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestIngestorDispatchAliases.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestIngestorScalarBindings.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestPackLaunchValues.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/serialization/TestIngestorPlanHeader.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/serialization/TestIngestorPlanCodec.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/serialization/TestIngestorPlanMultiKernelCodec.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/serialization/TestIngestorPlanLaunchContractGoldens.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/serialization/TestSerializableSourceKind.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestStandalonePointwiseV2.cpp
)

if(HIPDNN_ENABLE_SDPA)
    target_sources(hip_kernel_provider_tests PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestGfx1250ShortMhaBackward.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestGfx1250SplitKv.cpp)
endif()

# The HIP MLOps code the HipMlops pack shares (packs/hip_mlops/): each family's applicability
# checks, compile options and launches. These read no descriptors, so they build with the
# ingestor whatever its production root ships.
target_sources(hip_kernel_provider_tests PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/hip_mlops/TestPlanUtils.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/hip_mlops/batchnorm/TestBatchnormApplicabilityChecks.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/hip_mlops/batchnorm/TestBatchnormCommon.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/hip_mlops/batchnorm/TestBatchnormFwdInferenceKernel.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/hip_mlops/batchnorm/TestBatchnormFwdInferenceWithVarianceKernel.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/hip_mlops/batchnorm/TestBatchnormFwdTrainingKernel.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/hip_mlops/batchnorm/TestBatchnormFwdTrainingActivKernel.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/hip_mlops/batchnorm/TestBatchnormBwdKernel.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/hip_mlops/layernorm/TestLayernormApplicabilityChecks.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/hip_mlops/layernorm/TestLayernormFwdKernel.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/hip_mlops/layernorm/TestLayernormBwdKernel.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/hip_mlops/rmsnorm/TestRMSnormApplicabilityChecks.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/hip_mlops/rmsnorm/TestRMSnormFwdKernel.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/hip_mlops/rmsnorm/TestRMSnormBwdKernel.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/hip_mlops/resample/TestResampleApplicabilityChecks.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/hip_mlops/resample/TestResampleFwdKernel.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/hip_mlops/resample/TestResampleBwdKernel.cpp
)

# The HIP MLOps engines' own suites read their staged descriptors (loadedSet(), which throws
# rather than skipping when no set is there) and run them through the provider, so they ride
# HKP_HIP_MLOPS_SHIPPED (../../CMakeLists.txt): the production root ships the HipMlops bundles.
if(HKP_HIP_MLOPS_SHIPPED)
    target_sources(hip_kernel_provider_tests PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/packs/hip_mlops/TestHipMlopsResamplePack.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/packs/hip_mlops/TestHipMlopsLayernormPack.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/packs/hip_mlops/TestHipMlopsRmsnormPack.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/packs/hip_mlops/TestHipMlopsBatchnormInferencePack.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/packs/hip_mlops/TestHipMlopsBatchnormTrainingPack.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/packs/hip_mlops/TestHipMlopsDeterminism.cpp
    )
endif()

# The PReLU pack is independently selectable as a production descriptor root.
hkp_product_offers_engine(_hkp_prelu_shipped "hipkernel:PRelu")
if(_hkp_prelu_shipped)
    target_sources(hip_kernel_provider_tests PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/packs/hip_mlops/TestHipMlopsPreluPack.cpp)
endif()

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
# empty and the census says so. The driver and the `_rocke_table_*` paths are the ones above; the
# kernel descriptor packs reach the generator as its arguments.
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
set(_dense_served_inc "${_rocke_table_generated}/AttentionDenseServedSetTable.inc")
add_custom_command(
    OUTPUT "${_dense_served_inc}"
    COMMAND "${Python3_EXECUTABLE}" -I
            "${_rocke_table_packs}/gen_rocke_table.py"
            "${_rocke_table_packs}/gen_attention_dense_served_set.py"
            --out "${_dense_served_inc}" --depfile "${_dense_served_inc}.d"
            ${_dense_served_args}
    DEPENDS "${_rocke_table_packs}/gen_rocke_table.py"
            "${_rocke_table_packs}/gen_attention_dense_served_set.py"
            ${_dense_served_inputs}
    DEPFILE "${_dense_served_inc}.d"
    COMMENT "Generating the dense attention served-set table from rocKE"
    VERBATIM)
add_custom_target(hkp_dense_served_set_table DEPENDS "${_dense_served_inc}"
                  COMMENT "dense attention served-set table generated from rocKE")
add_dependencies(hip_kernel_provider_census_tests hkp_dense_served_set_table)
target_include_directories(hip_kernel_provider_census_tests PRIVATE "${_rocke_table_generated}")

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
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestGfx942ConvFwdAotPacks.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestGfx942ConvFwdAotModelBinding.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestGfx950AttentionDenseCatalogTiles.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestGfx942AttentionUnified3dPacks.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestGfx942AttentionUnified3dModelBinding.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestGfx950AttentionUnified2DPacks.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestGfx950AttentionUnified2DCatalogTiles.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestGfx942AttentionUnified2DPacks.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestGfx942AttentionUnified2DCatalogTiles.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestGfx942AttentionUnified2DModelBinding.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestGfx950AttentionUnified3DPacks.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestGfx950AttentionUnified3DCatalogTiles.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestGfx942AttentionDensePacks.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestGfx942AttentionDenseCatalogTiles.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestGfx942AttentionDenseModelBinding.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestGfx1151WmmaAttentionPacks.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestGfx1151WmmaAttentionCatalog.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestGfx1151WmmaAttentionDecodePacks.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestGfx950ConvDgradAotPacks.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestGfx942ConvDgradAotPacks.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestGfx942ConvDgradAotModelBinding.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestGfx1250ConvDgradAotPacks.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestGfx1250ConvDgradAotModelBinding.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestGfx1250ConvFwdAotPacks.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestGfx1250ConvFwdAotModelBinding.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestShippedEnginePredictors.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestAttentionGeneralBwdPacks.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestAttentionGeneralBwdModelBinding.cpp
)

# Every (engine, architecture key) the product root binds an L1 model under, read from the
# UED role maps of the root the product pack packs (HIPKERNELPROVIDER_PRODUCTION_SOURCE_ROOT),
# so TestShippedEnginePredictors holds every trained one to being checked and names the
# bindings a build left out (an engine family that is off) instead of passing silently over
# them. Each records whether a bound model is trained (any adapter but native): a native
# estimate is compiled code with no selector revision to hold it to.
# CONFIGURE_DEPENDS re-globs only for files added or removed, so every file read below is a
# configure dependency too: a UED that starts binding a trained L1, or a UHD whose adapter
# changes, regenerates the table rather than leaving the census skipping a stale "native".
# The root is the packaging probe's own spelling of it, since the probe lists the same files
# as configure dependencies and Ninja rejects one file listed twice under two spellings.
set(_hkp_source_ueds "")
if(HIPKERNELPROVIDER_PRODUCTION_SOURCE_ROOT)
    file(GLOB_RECURSE _hkp_source_ueds CONFIGURE_DEPENDS
        "${HIPKERNELPROVIDER_PRODUCTION_SOURCE_ROOT}/*.ued.json")
endif()
set(_hkp_l1_bindings "")
set(_hkp_l1_binding_count 0)
foreach(_hkp_ued IN LISTS _hkp_source_ueds)
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_hkp_ued}")
    file(READ "${_hkp_ued}" _hkp_ued_text)
    string(JSON _hkp_l1_keys ERROR_VARIABLE _hkp_no_l1 LENGTH "${_hkp_ued_text}" predict_engine)
    if(_hkp_no_l1 OR _hkp_l1_keys EQUAL 0)
        continue()
    endif()
    string(JSON _hkp_engine GET "${_hkp_ued_text}" name)

    # The adapter of every UHD in the bundle, by lowercase id.
    cmake_path(GET _hkp_ued PARENT_PATH _hkp_bundle)
    file(GLOB_RECURSE _hkp_uhds CONFIGURE_DEPENDS "${_hkp_bundle}/*.uhd.json")
    set(_hkp_native_ids "")
    foreach(_hkp_uhd IN LISTS _hkp_uhds)
        set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_hkp_uhd}")
        file(READ "${_hkp_uhd}" _hkp_uhd_text)
        string(JSON _hkp_uhd_id ERROR_VARIABLE _hkp_no_id GET "${_hkp_uhd_text}" id)
        string(JSON _hkp_adapter ERROR_VARIABLE _hkp_no_adapter GET "${_hkp_uhd_text}" adapter)
        if(NOT _hkp_no_id AND NOT _hkp_no_adapter AND _hkp_adapter STREQUAL "native")
            string(TOLOWER "${_hkp_uhd_id}" _hkp_uhd_id)
            list(APPEND _hkp_native_ids "${_hkp_uhd_id}")
        endif()
    endforeach()

    math(EXPR _hkp_last "${_hkp_l1_keys} - 1")
    # cmake-lint: disable=E1120
    foreach(_hkp_index RANGE ${_hkp_last})
        string(JSON _hkp_key MEMBER "${_hkp_ued_text}" predict_engine ${_hkp_index})
        string(JSON _hkp_kind TYPE "${_hkp_ued_text}" predict_engine "${_hkp_key}")
        set(_hkp_ids "")
        if(_hkp_kind STREQUAL "STRING")
            string(JSON _hkp_ids GET "${_hkp_ued_text}" predict_engine "${_hkp_key}")
        else()
            string(JSON _hkp_id_count LENGTH "${_hkp_ued_text}" predict_engine "${_hkp_key}")
            # An empty list binds nothing, and RANGE -1 is a configure error.
            if(_hkp_id_count GREATER 0)
                math(EXPR _hkp_id_last "${_hkp_id_count} - 1")
                # cmake-lint: disable=E1120
                foreach(_hkp_id_index RANGE ${_hkp_id_last})
                    string(JSON _hkp_id GET "${_hkp_ued_text}" predict_engine "${_hkp_key}"
                           ${_hkp_id_index})
                    list(APPEND _hkp_ids "${_hkp_id}")
                endforeach()
            endif()
        endif()
        # Trained unless every bound id names a native UHD of the bundle.
        set(_hkp_trained false)
        foreach(_hkp_id IN LISTS _hkp_ids)
            string(TOLOWER "${_hkp_id}" _hkp_id)
            if(NOT _hkp_id IN_LIST _hkp_native_ids)
                set(_hkp_trained true)
            endif()
        endforeach()
        string(APPEND _hkp_l1_bindings
            "    Binding{\"${_hkp_engine}\", \"${_hkp_key}\", ${_hkp_trained}},\n")
        math(EXPR _hkp_l1_binding_count "${_hkp_l1_binding_count} + 1")
    endforeach()
endforeach()

# What a product shard of each architecture ships, as the packer answered at configure, for
# every architecture the product root or the generic-targets table names, never this build's
# GPU_TARGETS: TheRock packages this binary as target-neutral, so one family's tests may run
# another family's build of it. The census fails when an engine the shard ships for the census
# architecture binds a trained L1 there but has no descriptor set in the shard.
hkp_product_engines_by_arch(_hkp_shipped_known _hkp_shipped_pairs)
if(_hkp_shipped_known)
    set(_hkp_shipped_known true)
else()
    set(_hkp_shipped_known false)
endif()
set(_hkp_shipped_rows "")
set(_hkp_shipped_count 0)
foreach(_hkp_pair IN LISTS _hkp_shipped_pairs)
    string(FIND "${_hkp_pair}" "=" _hkp_split)
    string(SUBSTRING "${_hkp_pair}" 0 ${_hkp_split} _hkp_shipped_arch)
    math(EXPR _hkp_split "${_hkp_split} + 1")
    string(SUBSTRING "${_hkp_pair}" ${_hkp_split} -1 _hkp_shipped_engine)
    string(APPEND _hkp_shipped_rows
        "    ShippedEngine{\"${_hkp_shipped_arch}\", \"${_hkp_shipped_engine}\"},\n")
    math(EXPR _hkp_shipped_count "${_hkp_shipped_count} + 1")
endforeach()
# An empty std::array takes `{}`; a nested brace list with no element is not portable.
foreach(_hkp_table IN ITEMS l1_bindings shipped_rows)
    if(_hkp_${_hkp_table})
        set(_hkp_${_hkp_table}_init "{{\n${_hkp_${_hkp_table}}}}")
    else()
        set(_hkp_${_hkp_table}_init "{}")
    endif()
endforeach()
string(CONCAT _hkp_l1_header
    "// Generated by ${CMAKE_CURRENT_LIST_FILE}. Do not edit.\n"
    "#pragma once\n\n"
    "#include <array>\n"
    "#include <string_view>\n\n"
    "namespace shipped_engine_predictor_sources\n{\n\n"
    "struct Binding\n{\n    std::string_view engine;\n    std::string_view archKey;\n"
    "    bool trained;\n};\n\n"
    "inline constexpr std::array<Binding, ${_hkp_l1_binding_count}> BINDINGS"
    "${_hkp_l1_bindings_init};\n\n"
    "struct ShippedEngine\n{\n    std::string_view arch;\n    std::string_view engine;\n};\n\n"
    "inline constexpr bool SHIPPED_KNOWN = ${_hkp_shipped_known};\n"
    "inline constexpr std::array<ShippedEngine, ${_hkp_shipped_count}> SHIPPED"
    "${_hkp_shipped_rows_init};\n\n"
    "} // namespace shipped_engine_predictor_sources\n")
# Rewritten only when the tables change, so a reconfigure recompiles nothing.
set(_hkp_l1_header_path "${CMAKE_CURRENT_BINARY_DIR}/ShippedEnginePredictorSources.hpp")
set(_hkp_l1_previous "")
if(EXISTS "${_hkp_l1_header_path}")
    file(READ "${_hkp_l1_header_path}" _hkp_l1_previous)
endif()
if(NOT _hkp_l1_previous STREQUAL _hkp_l1_header)
    file(WRITE "${_hkp_l1_header_path}" "${_hkp_l1_header}")
endif()
target_include_directories(hip_kernel_provider_census_tests PRIVATE ${CMAKE_CURRENT_BINARY_DIR})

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
        ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestEndGuardedAllocation.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestFlydslRmsNormEngine.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestFlydslRmsNormBwdEngine.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestFlydslRmsNormObjects.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestFlydslSdpaRdnaEngine.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestFlydslSdpaGfx1250Engine.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestFlydslSdpaGfx1250RemovedValues.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestFlydslSdpaCdnaEngine.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestFlydslSdpaBwdEngine.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestFlydslSdpaBwdSplitEngine.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestFlydslSdpaBwdSplitSmallSq.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestFlydslSdpaBwdSplitSmallSqDevice.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestFlydslSdpaBwdTail.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestFlydslSdpaBwdObjects.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestFlydslSdpaBwdRemovedKeys.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestFlydslSdpaBwdParity.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestFlydslSdpaBwdHandlerRestore.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestFlydslSdpaBwdSaveLoad.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/serialization/TestFlydslSdpaBwdLaunchContractGoldens.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestFlydslSdpaBwdObjectsPerObject.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestFlydslSdpaBwdPhiloxOracle.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestFlydslSdpaBwdPhiloxDevice.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestFlydslSdpaBwdSink.cpp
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
                       sdpa_gfx1250 sdpa_gfx1250_prefill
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
        ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestFlydslSdpaGfx1250Packs.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestFlydslSdpaCdnaPacks.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestFlydslSdpaBwdPacks.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestFlydslSdpaBwdSplitPacks.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/packs/TestFlydslModelBinding.cpp
    )
endif()
