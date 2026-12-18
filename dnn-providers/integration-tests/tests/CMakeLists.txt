# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

# NOTE: FrontendGraphEngineRunner.cpp, ReferenceExecutorPool.cpp and
# HarnessDependencies.cpp are deliberately absent. They are the only places that
# touch the frontend Graph or a hipdnnHandle_t, or hand the harness a pooled reference
# executor. CpuReferenceGraphExecutorAdapter.cpp, GpuReferenceGraphExecutor.cpp and
# ReferenceGraphExecutorFactory.cpp ARE linked: the direct executor tests construct
# reference executors themselves.
# Leaving the pool, HarnessDependencies.cpp and GoldenDataRegistration.cpp out keeps
# "harness code paths cannot get a pooled executor" a link-time guarantee rather than
# a convention. GoldenDataRegistration.cpp is absent for the same reason: it registers
# gtest tests and reaches the shared reference executors. Its decisions live in
# GoldenDataPlan.cpp and GoldenOutputProbe.cpp, which are linked and tested here.
add_executable(hipdnn_integration_tests_unit_tests
    main.cpp
    ../src/harness/CpuReferenceGraphExecutorAdapter.cpp
    ../src/harness/ReferenceGraphExecutorFactory.cpp
    ../src/harness/bundle/GraphSession.cpp
    ../src/harness/bundle/IntegrationBundleVerificationHarness.cpp
    ../src/harness/bundle/OutputComparison.cpp
    ../src/harness/bundle/ProductionPolicy.cpp
    ../src/harness/bundle/SupportClaimReport.cpp
    ../src/harness/bundle/SupportClaimWriter.cpp
    ../src/harness/bundle/SupportClaims.cpp
    ../src/harness/bundle/SupportVerdict.cpp
    ../src/harness/bundle/SweepManifestCache.cpp
    ../src/harness/bundle/VariantPackBuilder.cpp
    ../src/harness/gpu-graph-executor/GpuReferenceGraphExecutor.cpp
    ../src/harness/input-init/FillInputs.cpp
    ../src/harness/input-init/ResampleBackwardInputs.cpp
    ../src/harness/input-init/SdpaBackwardInputs.cpp
    ../src/harness/reference-validation/BundleReferenceValidationHarness.cpp
    ../src/harness/reference-validation/GoldenDataPlan.cpp
    ../src/harness/reference-validation/GoldenOutputProbe.cpp
    ../src/harness/reference-validation/ReferenceOpCoverage.cpp
    TestBundleMetadata.cpp
    TestSupportClaims.cpp
    TestGraphDescription.cpp
    TestNodeTypeToString.cpp
    TestPlatformUtils.cpp
    TestSupportMatrixCollector.cpp
    TestTestConfig.cpp
    TestTestSettings.cpp
    TestTomlGuards.cpp
    TestGpuReferenceGraphExecutor.cpp
    TestGpuBatchnormBwdPlan.cpp
    TestGpuBlockScalePlan.cpp
    TestGpuBatchnormFwdTrainPlan.cpp
    TestGpuConvolutionBwdPlan.cpp
    TestGpuReferenceDataTypeParity.cpp
    TestGpuBatchnormDataTypeParity.cpp
    TestGpuBlockScaleDataTypeParity.cpp
    TestGpuConvolutionBwdDataTypeParity.cpp
    TestGpuConvolutionWrwDataTypeParity.cpp
    TestGpuLayernormDataTypeParity.cpp
    TestGpuMatmulDataTypeParity.cpp
    TestGpuPointwiseDataTypeParity.cpp
    TestGpuRMSNormDataTypeParity.cpp
    TestGpuReductionDataTypeParity.cpp
    TestGpuResampleDataTypeParity.cpp
    TestGpuSdpaDataTypeParity.cpp
    TestGpuReferenceLowPrecisionStorage.cpp
    TestGpuReferenceComputePolicy.cpp
    TestGpuPointwisePlan.cpp
    TestGpuConvolutionFwdPlan.cpp
    TestGpuConvolutionWrwPlan.cpp
    TestGpuLayernormBwdPlan.cpp
    TestGpuLayernormFwdPlan.cpp
    TestGpuMatmulPlan.cpp
    TestGpuSdpaBwdPlan.cpp
    TestGpuSdpaFwdPlan.cpp
    TestGpuSdpaFwdPlanZeroDropout.cpp
    TestGpuSdpaPhiloxPlan.cpp
    $<$<BOOL:${HIPDNN_ENABLE_SDPA}>:TestGpuSdpaFwdPlanVllmForm.cpp>
    $<$<BOOL:${HIPDNN_ENABLE_SDPA}>:TestGpuSdpaFwdPlanSeqLenKvOnly.cpp>
    TestGpuSdpaPagedFwdPlan.cpp
    TestGpuRaggedSdpaDensify.cpp
    TestGpuRaggedSdpaMapping.cpp
    TestGpuReductionPlan.cpp
    TestGpuResamplePlan.cpp
    TestGpuRMSNormPlan.cpp
    TestGpuSdpaRaggedFwdPlan.cpp
    TestGpuBatchnormFwdInfPlan.cpp
    TestGpuBatchnormFwdInfVariancePlan.cpp
    TestGpuPlanRegistrySignatureKey.cpp
    TestGpuFusedOperationsGraphExecutor.cpp
    TestReferenceGraphExecutorFactory.cpp
    TestBundleDiscovery.cpp
    TestGTestFilter.cpp
    TestVerificationPaths.cpp
    TestBundleVerificationHarness.cpp
    TestGraphVerificationHarness.cpp
    TestBenchmark.cpp
    TestCapture.cpp
    TestCrossThreadCapture.cpp
    TestInputFillRecipes.cpp
    TestFillInputs.cpp
    TestToleranceResolver.cpp
    TestConvBwdDynamicTolerance.cpp
    TestConvFwdDynamicTolerance.cpp
    TestConvFwdToleranceGrading.cpp
    TestSdpaBwdDynamicTolerance.cpp
    TestSdpaBwdToleranceGrading.cpp
    TestVerificationModePaths.cpp
    TestVerifierTally.cpp
    TestExpectedRejection.cpp
    TestErrorPaths.cpp
    TestLoadedEngineTable.cpp
    TestReferenceOpCoverage.cpp
    TestSupportClaimReport.cpp
    TestSupportClaimEnforcement.cpp
    TestEnforcementRungs.cpp
    TestSupportClaimRoundTrip.cpp
    TestSupportClaimWriter.cpp
    TestObserveSupportOnly.cpp
    TestSupportVerdict.cpp
    TestClaimModeResolution.cpp
    TestUnpinnedRunEnforcement.cpp
    TestBundleReferenceValidationHarness.cpp
    TestGoldenDataPlan.cpp
    TestGoldenOutputProbe.cpp
    TestProductionPolicy.cpp
    TestGraphSession.cpp
    TestEnginePlanSteps.cpp
    TestOutputComparison.cpp
    TestOutputDump.cpp
    TestRngDumpHandoff.cpp
    TestArchVerificationGate.cpp
)

target_include_directories(hipdnn_integration_tests_unit_tests
    PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../src)
target_include_directories(hipdnn_integration_tests_unit_tests SYSTEM PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../src/third-party/tomlplusplus)

target_link_libraries(hipdnn_integration_tests_unit_tests
    PRIVATE
        hip::host
        hipdnn_gpu_ref
        hipdnn_test_sdk
        hipdnn_plugin_sdk
        GTest::gmock
        GTest::gtest
        Threads::Threads
        $<$<BOOL:${USE_ROCRAND}>:roc::rocrand>
        $<$<PLATFORM_ID:Windows>:shlwapi>
)

target_compile_options(hipdnn_integration_tests_unit_tests
    PRIVATE ${INTEGRATION_TESTS_WARNING_COMPILE_OPTIONS})

if(TARGET hipdnn_model_runner_core)
    target_sources(hipdnn_integration_tests_unit_tests PRIVATE
        TestModelRunnerCapacity.cpp
        TestModelRunnerCaseKey.cpp
        TestModelRunnerConvToleranceFor.cpp
        TestModelRunnerDumpManifest.cpp
        TestModelRunnerEngineConfig.cpp
        TestModelRunnerEngineStages.cpp
        TestModelRunnerEnvelope.cpp
        TestModelRunnerFuzz.cpp
        TestModelRunnerGraph.cpp
        TestModelRunnerLedger.cpp
        TestModelRunnerModel.cpp
        TestModelRunnerPocListing.cpp
        TestModelRunnerPositions.cpp
        TestModelRunnerVerdict.cpp
    )
    set_source_files_properties(TestModelRunnerEngineConfig.cpp PROPERTIES COMPILE_DEFINITIONS
        "MODEL_RUNNER_DNN_PROVIDERS_DIR=\"${CMAKE_CURRENT_SOURCE_DIR}/../..\"")
    target_link_libraries(hipdnn_integration_tests_unit_tests PRIVATE hipdnn_model_runner_core)
    add_dependencies(hipdnn_integration_tests_unit_tests hipdnn_model_runner_models)
endif()

clang_tidy_check(hipdnn_integration_tests_unit_tests)

# FillInputs.cpp generates large inputs with rocRAND (DeviceInputFiller). Only that
# file is built with USE_ROCRAND: rocrand.h declares a global `half`, which is
# ambiguous in any file that also pulls in hipdnn_data_sdk::types::half unqualified.
if(USE_ROCRAND)
    set_source_files_properties(../src/harness/input-init/FillInputs.cpp
        PROPERTIES COMPILE_DEFINITIONS USE_ROCRAND)
endif()

add_unit_test_target(hipdnn_integration_tests_unit_tests ${CMAKE_CURRENT_BINARY_DIR})

add_executable(hipdnn_gpu_ref_tests
    gpu-ref/main.cpp
    gpu-ref/TestGpuFpReferenceBlockScale.cpp
    gpu-ref/TestGpuFpReferencePointwise.cpp
    gpu-ref/TestGpuFpReferenceConvolution.cpp
    gpu-ref/TestGpuFpReferenceSdpa.cpp
    gpu-ref/TestGpuFpReferenceSdpaBwd.cpp
    gpu-ref/TestGpuFpReferenceSdpaPhilox.cpp
    gpu-ref/TestGpuFpReferenceSdpaRagged.cpp
    gpu-ref/TestGpuFpReferenceDgrad.cpp
    gpu-ref/TestGpuFpReferenceLayernormBwd.cpp
    gpu-ref/TestGpuFpReferenceLayernormFwd.cpp
    gpu-ref/TestGpuFpReferenceMatmul.cpp
    gpu-ref/TestGpuFpReferenceWgrad.cpp
    gpu-ref/TestGpuFpReferenceReduction.cpp
    gpu-ref/TestGpuFpReferenceResampleBwd.cpp
    gpu-ref/TestGpuFpReferenceResampleFwd.cpp
    gpu-ref/TestGpuFpReferenceRMSNormFwd.cpp
    gpu-ref/TestGpuFpReferenceRMSNormBwd.cpp
    gpu-ref/TestGpuFpReferenceRmsValidation.cpp
    gpu-ref/TestGpuFpReferenceMaxAbs.cpp
    gpu-ref/TestGpuFpReferenceValidation.cpp
    gpu-ref/TestGpuRefHipError.cpp
    gpu-ref/TestGpuRefKernelCompiler.cpp
    gpu-ref/TestShallowDeviceOnlyMigratableMemory.cpp
    gpu-ref/TestShallowGpuTensor.cpp
    gpu-ref/TestGpuFpReferenceCommon.cpp
    gpu-ref/TestGpuFpReferenceBatchnormFwdInf.cpp
    gpu-ref/TestGpuFpReferenceBatchnormFwdInfWithVariance.cpp
    gpu-ref/TestGpuFpReferenceBatchnormFwdTrain.cpp
    gpu-ref/TestGpuFpReferenceBatchnormBwd.cpp
    gpu-ref/TestGpuRefLaunch.cpp

)

target_link_libraries(hipdnn_gpu_ref_tests
    PRIVATE
        hipdnn_gpu_ref
        hipdnn_test_sdk
        hipdnn_plugin_sdk
        GTest::gtest
        Threads::Threads
        hip::host
        $<$<BOOL:${USE_ROCRAND}>:roc::rocrand>
)

target_compile_options(hipdnn_gpu_ref_tests
    PRIVATE ${INTEGRATION_TESTS_WARNING_COMPILE_OPTIONS})

clang_tidy_check(hipdnn_gpu_ref_tests)

add_integration_test_target(hipdnn_gpu_ref_tests ${CMAKE_CURRENT_BINARY_DIR})

if(USE_ROCRAND)
    target_compile_definitions(hipdnn_gpu_ref_tests PRIVATE USE_ROCRAND)
endif()
