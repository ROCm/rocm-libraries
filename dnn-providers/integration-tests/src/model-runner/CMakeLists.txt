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
    Generator.cpp
    GraphTemplate.cpp
    Model.cpp
    ModelLoader.cpp
    OpHooks.cpp
    Positions.cpp
    RunRecord.cpp
    ShapeExpr.cpp
    Tiers.cpp
    bench/PeakMemory.cpp
    detail/CaseBuilder.cpp
    detail/Sampler.cpp
    detail/Yaml.cpp
    ops/sdpa_fwd/Hooks.cpp
)
target_include_directories(hipdnn_model_runner_core PUBLIC ${_it_src})
target_link_libraries(hipdnn_model_runner_core
    PUBLIC
        hipdnn_test_sdk
    PRIVATE
        hipdnn_model_runner_rapidyaml
        $<$<PLATFORM_ID:Windows>:shlwapi>
)
target_compile_options(hipdnn_model_runner_core PRIVATE ${INTEGRATION_TESTS_WARNING_COMPILE_OPTIONS})

add_executable(hipdnn_model_runner_tests Main.cpp)
target_include_directories(hipdnn_model_runner_tests SYSTEM PRIVATE ${_it_src}/third-party/argparse)
target_link_libraries(hipdnn_model_runner_tests PRIVATE hipdnn_model_runner_core)
target_compile_options(hipdnn_model_runner_tests
    PRIVATE ${INTEGRATION_TESTS_WARNING_COMPILE_OPTIONS})

install(TARGETS hipdnn_model_runner_tests RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
