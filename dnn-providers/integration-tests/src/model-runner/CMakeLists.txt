# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

set(_it_src ${CMAKE_CURRENT_SOURCE_DIR}/..)

# rapidyaml v0.16.0 (MIT), vendored as its release source tree.
set(_ryml_dir ${_it_src}/third-party/rapidyaml)
add_library(hipdnn_model_runner_rapidyaml STATIC
    ${_ryml_dir}/src/c4/yml/common.cpp
    ${_ryml_dir}/src/c4/yml/emit_buf.cpp
    ${_ryml_dir}/src/c4/yml/emit_file.cpp
    ${_ryml_dir}/src/c4/yml/node_type.cpp
    ${_ryml_dir}/src/c4/yml/parse.cpp
    ${_ryml_dir}/src/c4/yml/reference_resolver.cpp
    ${_ryml_dir}/src/c4/yml/scalar_style.cpp
    ${_ryml_dir}/src/c4/yml/tag.cpp
    ${_ryml_dir}/src/c4/yml/tree.cpp
    ${_ryml_dir}/src/c4/yml/version.cpp
    ${_ryml_dir}/ext/c4core.src/c4/base64.cpp
    ${_ryml_dir}/ext/c4core.src/c4/error.cpp
    ${_ryml_dir}/ext/c4core.src/c4/format.cpp
    ${_ryml_dir}/ext/c4core.src/c4/language.cpp
    ${_ryml_dir}/ext/c4core.src/c4/memory_util.cpp
    ${_ryml_dir}/ext/c4core.src/c4/utf.cpp
    ${_ryml_dir}/ext/c4core.src/c4/version.cpp
)
target_include_directories(hipdnn_model_runner_rapidyaml SYSTEM PUBLIC
    ${_ryml_dir}/src
    ${_ryml_dir}/ext/c4core.src
)
# rapidyaml reports a parse error as a C++ exception.
target_compile_definitions(hipdnn_model_runner_rapidyaml PUBLIC RYML_DEFAULT_CALLBACK_USES_EXCEPTIONS)
set_target_properties(hipdnn_model_runner_rapidyaml PROPERTIES POSITION_INDEPENDENT_CODE ON)

add_library(hipdnn_model_runner_core STATIC
    CaseKey.cpp
    CaseScope.cpp
    Coverage.cpp
    EngineConfig.cpp
    Fuzz.cpp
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
    detail/Sampler.cpp
    detail/Yaml.cpp
    ops/sdpa/Hooks.cpp
)
target_include_directories(hipdnn_model_runner_core PUBLIC ${_it_src})
target_include_directories(hipdnn_model_runner_core SYSTEM PRIVATE ${_it_src}/third-party/tomlplusplus)
target_link_libraries(hipdnn_model_runner_core
    PUBLIC
        hipdnn_test_sdk
    PRIVATE
        hipdnn_model_runner_rapidyaml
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
