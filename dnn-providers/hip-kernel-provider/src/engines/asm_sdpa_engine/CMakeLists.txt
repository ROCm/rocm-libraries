# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

# ============================================================================
# ASM Kernel Code Generation
# ============================================================================
# Find Python interpreter for code generation
find_package(Python3 REQUIRED COMPONENTS Interpreter)

# Define paths for code generation
set(ASM_CODEGEN_SCRIPT "${CMAKE_CURRENT_SOURCE_DIR}/asm/asm_kernels/codegen.py")
set(ASM_CODEGEN_SOURCES
    ${ASM_CODEGEN_SCRIPT}
    "${CMAKE_CURRENT_SOURCE_DIR}/asm/asm_kernels/co_metadata.py"
)
set(ASM_CODEGEN_OUTPUT_DIR "${CMAKE_CURRENT_BINARY_DIR}/generated")
set(ASM_FMHA_FWD_CONFIG_HEADER "${ASM_CODEGEN_OUTPUT_DIR}/asm_fmha_v3_fwd_configs.hpp")
set(ASM_FMHA_BWD_CONFIG_HEADER "${ASM_CODEGEN_OUTPUT_DIR}/asm_fmha_v3_bwd_configs.hpp")

# Define supported GPU architectures (used for both glob patterns and AITER_GPU_ARCHS)
set(ASM_SDPA_GPU_ARCHS gfx942 gfx950)

# CSV files and code objects that the codegen script reads (iterate over all
# architectures). It records each kernel's .max_flat_workgroup_size from its .co.
set(ASM_KERNEL_CSV_FILES "")
set(ASM_KERNEL_CO_FILES "")
foreach(ARCH ${ASM_SDPA_GPU_ARCHS})
    file(GLOB_RECURSE ARCH_CSV_FILES
        "${CMAKE_CURRENT_SOURCE_DIR}/asm/asm_kernels/${ARCH}/**/*.csv"
    )
    list(APPEND ASM_KERNEL_CSV_FILES ${ARCH_CSV_FILES})
    file(GLOB_RECURSE ARCH_CO_FILES
        "${CMAKE_CURRENT_SOURCE_DIR}/asm/asm_kernels/${ARCH}/**/*.co"
    )
    list(APPEND ASM_KERNEL_CO_FILES ${ARCH_CO_FILES})
endforeach()

# Create the output directory
file(MAKE_DIRECTORY ${ASM_CODEGEN_OUTPUT_DIR})

# Custom command to generate ASM kernel config headers (forward path)
add_custom_command(
    OUTPUT ${ASM_FMHA_FWD_CONFIG_HEADER}
    COMMAND ${CMAKE_COMMAND} -E env "AITER_GPU_ARCHS=${ASM_SDPA_GPU_ARCHS}"
            "PYTHONDONTWRITEBYTECODE=1" --
            ${Python3_EXECUTABLE} ${ASM_CODEGEN_SCRIPT}
            -m fmha_v3_fwd
            -o ${ASM_CODEGEN_OUTPUT_DIR}
    DEPENDS ${ASM_CODEGEN_SOURCES} ${ASM_KERNEL_CSV_FILES} ${ASM_KERNEL_CO_FILES}
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/asm/asm_kernels
    COMMENT "Generating ASM fwd kernel configuration header for ${ASM_SDPA_GPU_ARCHS}"
    VERBATIM
)

# Custom command to generate ASM kernel config headers (backward path)
add_custom_command(
    OUTPUT ${ASM_FMHA_BWD_CONFIG_HEADER}
    COMMAND ${CMAKE_COMMAND} -E env "AITER_GPU_ARCHS=${ASM_SDPA_GPU_ARCHS}"
            "PYTHONDONTWRITEBYTECODE=1" --
            ${Python3_EXECUTABLE} ${ASM_CODEGEN_SCRIPT}
            -m fmha_v3_bwd
            -o ${ASM_CODEGEN_OUTPUT_DIR}
    DEPENDS ${ASM_CODEGEN_SOURCES} ${ASM_KERNEL_CSV_FILES} ${ASM_KERNEL_CO_FILES}
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/asm/asm_kernels
    COMMENT "Generating ASM bwd kernel configuration header for ${ASM_SDPA_GPU_ARCHS}"
    VERBATIM
)

# Create a custom target for the generated headers
add_custom_target(asm_kernel_codegen
    DEPENDS ${ASM_FMHA_FWD_CONFIG_HEADER} ${ASM_FMHA_BWD_CONFIG_HEADER}
    COMMENT "Generating headers for asm sdpa kernels..."
)

# Ensure codegen runs before compiling the implementation
add_dependencies(hip_kernel_provider_impl asm_kernel_codegen)

# Add generated headers to include directories
target_include_directories(hip_kernel_provider_impl PRIVATE
    ${ASM_CODEGEN_OUTPUT_DIR}
)

target_sources(hip_kernel_provider_impl PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/AsmSdpaEngine.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/asm/PluginModuleDir.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/plans/SdpaBwdPlanBuilder.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/plans/SdpaFwdPlanBuilder.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/plans/SdpaBwdPlan.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/plans/SdpaFwdPlan.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/plans/SdpaKernelResolvers.cpp
)

target_include_directories(hip_kernel_provider_impl PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
)

target_compile_definitions(hip_kernel_provider_impl PUBLIC HIPDNN_ENGINE_ASM_SDPA=1)

# ============================================================================
# Selector revision
# ============================================================================
# The `selector_revision` a deployed L1 model for this engine must record; inputs are
# documented in AsmSdpaSelectorRevision.cmake. The selector dump beside it is what the L1
# model gate in TestAsmSdpaEngine.cpp points to when a shipped model no longer binds.
include("${CMAKE_CURRENT_SOURCE_DIR}/AsmSdpaSelectorRevision.cmake")
hkp_asm_sdpa_revision(_asm_sdpa_revision "${CMAKE_CURRENT_SOURCE_DIR}" CONFIGURE_DEPENDS
    MANIFEST "${CMAKE_BINARY_DIR}/selector_revisions/ASM_SDPA_ENGINE.selector.json")
target_compile_definitions(hip_kernel_provider_impl PRIVATE
    HKP_ASM_SDPA_REVISION="${_asm_sdpa_revision}")
message(STATUS "hip-kernel-provider: asm_sdpa selector revision ${_asm_sdpa_revision}")

# ============================================================================
# License notice
# ============================================================================
# The packed code objects are AITER's, whose MIT license asks that its notice go with
# them in object form.
install(
    FILES "${CMAKE_CURRENT_SOURCE_DIR}/asm/asm_kernels/THIRD_PARTY_LICENSES.md"
    DESTINATION "${CMAKE_INSTALL_DATAROOTDIR}/doc/hip-kernel-provider/asm_sdpa"
)

# ============================================================================
# Kpack Packing (build-time .co → .kpack)
# ============================================================================
#
# The runtime loads kernels exclusively from .kpack archives (AsmKpackArchive).
# Loose .co files are neither installed nor loaded. Packing failures are fatal.

include(KpackPython)

kpack_resolve_python_dir(_KPACK_PYTHON_DIR)

set(ASM_KPACK_ENABLED TRUE)
if("${_KPACK_PYTHON_DIR}" STREQUAL "")
    kpack_unset_reason(_kpack_reason)
    message(FATAL_ERROR "ASM SDPA: .kpack packing is required but failed -- ${_kpack_reason}.")
else()
    kpack_check_python_deps("${Python3_EXECUTABLE}" "${_KPACK_PYTHON_DIR}"
                            _KPACK_MISSING_DEPS)
    if(_KPACK_MISSING_DEPS)
        string(REPLACE ";" ", " _missing_csv "${_KPACK_MISSING_DEPS}")
        message(FATAL_ERROR "ASM SDPA: .kpack packing is required but "
            "${Python3_EXECUTABLE} cannot import ${_missing_csv} from "
            "${_KPACK_PYTHON_DIR} (rocm_kpack needs zstandard>=0.20.0 and msgpack).")
    endif()
endif()

if(ASM_KPACK_ENABLED)
    # --- Per-arch kpack packing custom commands ---
    set(ASM_KPACK_PACK_SCRIPT "${CMAKE_CURRENT_SOURCE_DIR}/asm/asm_kernels/pack.py")
    set(ASM_KPACK_OUTPUT_DIR "${CMAKE_CURRENT_BINARY_DIR}/.kpack")

    set(ASM_KPACK_OUTPUTS "")
    foreach(ARCH ${ASM_SDPA_GPU_ARCHS})
        set(_KPACK_FILE "${ASM_KPACK_OUTPUT_DIR}/hip_kernel_provider_sdpa_${ARCH}.kpack")
        list(APPEND ASM_KPACK_OUTPUTS "${_KPACK_FILE}")

        add_custom_command(
            OUTPUT "${_KPACK_FILE}"
            COMMAND ${CMAKE_COMMAND} -E env
                "PYTHONPATH=${_KPACK_PYTHON_DIR}"
                "PYTHONDONTWRITEBYTECODE=1"
                --
                ${Python3_EXECUTABLE} ${ASM_KPACK_PACK_SCRIPT}
                --kernel-dir ${CMAKE_CURRENT_SOURCE_DIR}/asm/asm_kernels
                --arch ${ARCH}
                --out-dir ${ASM_KPACK_OUTPUT_DIR}
            DEPENDS ${ASM_KPACK_PACK_SCRIPT} ${ASM_KERNEL_CO_FILES}
            COMMENT "Packing ASM SDPA kernels for ${ARCH} into .kpack"
            VERBATIM
        )
    endforeach()

    add_custom_target(asm_kernel_kpack ALL
        DEPENDS ${ASM_KPACK_OUTPUTS}
        COMMENT "Pack ASM SDPA .co kernels into .kpack archives"
    )
    add_dependencies(asm_kernel_kpack asm_kernel_codegen)

    # --- Copy .kpack files next to the plugin .so for build-tree testing ---
    # The runtime resolves kpack archives relative to the plugin directory
    # (currentPluginDirectory() / "arch_content" / "asm_sdpa" / <arch> / "<file>.kpack").
    foreach(ARCH ${ASM_SDPA_GPU_ARCHS})
        set(_SRC "${ASM_KPACK_OUTPUT_DIR}/hip_kernel_provider_sdpa_${ARCH}.kpack")
        set(_DST "${HIPDNN_BUILD_PLUGIN_ENGINE_DIR}/arch_content/asm_sdpa/${ARCH}/")
        add_custom_command(TARGET asm_kernel_kpack POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E make_directory "${_DST}"
            COMMAND ${CMAKE_COMMAND} -E copy_if_different "${_SRC}" "${_DST}"
            COMMENT "Copying ${ARCH} .kpack to build dir"
        )
        # The unit tests link the provider statically, so the runtime resolves archives
        # relative to the test executable rather than the plugin. Staged beside it in the
        # build tree so unit tests can load real kernels; an installed unit test finds none
        # and skips.
        if(HIPKERNELPROVIDER_ENABLE_TESTS)
            set(_TEST_DST "${CMAKE_RUNTIME_OUTPUT_DIRECTORY}/arch_content/asm_sdpa/${ARCH}/")
            add_custom_command(TARGET asm_kernel_kpack POST_BUILD
                COMMAND ${CMAKE_COMMAND} -E make_directory "${_TEST_DST}"
                COMMAND ${CMAKE_COMMAND} -E copy_if_different "${_SRC}" "${_TEST_DST}"
                COMMENT "Copying ${ARCH} .kpack beside the unit tests"
            )
        endif()
    endforeach()

    # --- Install .kpack archives next to the installed plugin ---
    foreach(ARCH ${ASM_SDPA_GPU_ARCHS})
        install(FILES "${ASM_KPACK_OUTPUT_DIR}/hip_kernel_provider_sdpa_${ARCH}.kpack"
            DESTINATION ${HIPDNN_RELATIVE_INSTALL_PLUGIN_ENGINE_DIR}/arch_content/asm_sdpa/${ARCH}
        )
    endforeach()
endif()
