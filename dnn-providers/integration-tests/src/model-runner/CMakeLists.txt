# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

set(_it_src ${CMAKE_CURRENT_SOURCE_DIR}/..)

fetch_yaml_cpp_dependency()

add_library(hipdnn_model_runner_core STATIC
    Capacity.cpp
    CaseKey.cpp
    CaseScope.cpp
    Coverage.cpp
    DumpManifest.cpp
    EngineConfig.cpp
    EngineStages.cpp
    Envelope.cpp
    Fuzz.cpp
    Gaps.cpp
    Generator.cpp
    GraphTemplate.cpp
    Ledger.cpp
    Model.cpp
    ModelLoader.cpp
    OpHooks.cpp
    Positions.cpp
    RunRecord.cpp
    ShapeExpr.cpp
    Tiers.cpp
    Verdict.cpp
    bench/PeakMemory.cpp
    detail/CaseBuilder.cpp
    detail/NonFinite.cpp
    detail/PocListing.cpp
    detail/Sampler.cpp
    detail/ShapesGenerator.cpp
    detail/ShapesView.cpp
    detail/Yaml.cpp
    ops/sdpa/Hooks.cpp
)
target_include_directories(hipdnn_model_runner_core PUBLIC ${_it_src})
target_include_directories(hipdnn_model_runner_core SYSTEM PRIVATE ${_it_src}/third-party/tomlplusplus)
target_link_libraries(hipdnn_model_runner_core
    PUBLIC
        hipdnn_test_sdk
    PRIVATE
        yaml-cpp::yaml-cpp
        $<$<PLATFORM_ID:Windows>:shlwapi>
)
target_compile_options(hipdnn_model_runner_core PRIVATE ${INTEGRATION_TESTS_WARNING_COMPILE_OPTIONS})

# Graph building, engines, references and comparison: the harness sources the runner needs.
add_library(hipdnn_model_runner_exec STATIC
    CaseExecutor.cpp
    ${_it_src}/harness/CpuReferenceGraphExecutorAdapter.cpp
    ${_it_src}/harness/ReferenceExecutorPool.cpp
    ${_it_src}/harness/bundle/FrontendGraphEngineRunner.cpp
    ${_it_src}/harness/bundle/GraphSession.cpp
    ${_it_src}/harness/bundle/OutputComparison.cpp
    ${_it_src}/harness/bundle/VariantPackBuilder.cpp
    ${_it_src}/harness/gpu-graph-executor/GpuReferenceGraphExecutor.cpp
    ${_it_src}/harness/input-init/FillInputs.cpp
    ${_it_src}/harness/input-init/ResampleBackwardInputs.cpp
    ${_it_src}/harness/input-init/SdpaBackwardInputs.cpp
)
if(USE_ROCRAND)
    set_source_files_properties(${_it_src}/harness/input-init/FillInputs.cpp
        PROPERTIES COMPILE_DEFINITIONS USE_ROCRAND)
endif()
target_include_directories(hipdnn_model_runner_exec PUBLIC ${_it_src})
target_include_directories(hipdnn_model_runner_exec SYSTEM PRIVATE ${_it_src}/third-party/tomlplusplus)
target_link_libraries(hipdnn_model_runner_exec
    PUBLIC
        hipdnn_model_runner_core
        hip::host
        hipdnn_gpu_ref
        hipdnn_test_sdk
        hipdnn_plugin_sdk
        GTest::gtest
        Threads::Threads
        $<$<BOOL:${USE_ROCRAND}>:roc::rocrand>
)
target_compile_options(hipdnn_model_runner_exec PRIVATE ${INTEGRATION_TESTS_WARNING_COMPILE_OPTIONS})

add_executable(hipdnn_model_runner_tests Main.cpp)
target_include_directories(hipdnn_model_runner_tests SYSTEM PRIVATE ${_it_src}/third-party/argparse)
target_link_libraries(hipdnn_model_runner_tests PRIVATE hipdnn_model_runner_exec)
target_compile_options(hipdnn_model_runner_tests
    PRIVATE ${INTEGRATION_TESTS_WARNING_COMPILE_OPTIONS})

install(TARGETS hipdnn_model_runner_tests
    EXPORT hipdnn_integration_tests_targets
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
