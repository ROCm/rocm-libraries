# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

# The bespoke fixture library is validated on gfx950 only.
set(_fixture_arch gfx950)
set(_fixture_targets ${TENSILELITE_GPU_TARGETS})
list(FILTER _fixture_targets INCLUDE REGEX "^${_fixture_arch}(:|$)")
if(NOT _fixture_targets)
    return()
endif()

set(_fixture_target "hipblaslt-bespoke-fixture-${_fixture_arch}")
# hipblaslt-test looks for the library next to its own executable.
set(_fixture_output "${hipblaslt_BINARY_DIR}/clients/bespoke-fixture/${_fixture_arch}")
create_device_library(
    TARGET "${_fixture_target}"
    GENERATOR tensilelite-generator
    LOGIC_PATH "${CMAKE_CURRENT_SOURCE_DIR}/${_fixture_arch}"
    OUTPUT_DIR "${_fixture_output}"
    ARCHES ${_fixture_targets}
    LOGIC_FILTER "*"
    YAML_FORMAT "${HIPBLASLT_ENABLE_YAML}"
    LAZY_LOAD "${HIPBLASLT_ENABLE_LAZY_LOAD}"
    ASAN "${HIPBLASLT_ENABLE_ASAN}"
    KEEP_BUILD_TMP ON
)
set(_fixture_indices "${_fixture_output}/indices.txt")
add_custom_command(
    OUTPUT "${_fixture_indices}"
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/check_fixture.py"
            "${_fixture_output}" "${CMAKE_CURRENT_BINARY_DIR}/MatchTable.yaml"
            "${_fixture_indices}"
    DEPENDS "${CMAKE_CURRENT_BINARY_DIR}/${_fixture_target}.stamp"
            "${CMAKE_CURRENT_SOURCE_DIR}/check_fixture.py"
    VERBATIM
)
add_custom_target("${_fixture_target}-checked" DEPENDS "${_fixture_indices}")
add_dependencies(hipblaslt-test "${_fixture_target}-checked")
target_compile_definitions(hipblaslt-test PRIVATE HIPBLASLT_HAS_BESPOKE_FIXTURE)
install(DIRECTORY "${_fixture_output}/library/"
        DESTINATION "${CMAKE_INSTALL_BINDIR}/bespoke-fixture/${_fixture_arch}/library"
        COMPONENT tests)
install(DIRECTORY "${_fixture_output}/carrier-library/"
        DESTINATION "${CMAKE_INSTALL_BINDIR}/bespoke-fixture/${_fixture_arch}/carrier-library"
        COMPONENT tests)
install(FILES "${_fixture_indices}"
        DESTINATION "${CMAKE_INSTALL_BINDIR}/bespoke-fixture/${_fixture_arch}"
        COMPONENT tests)
