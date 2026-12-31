###############################################################################
 #
 # MIT License
 #
 # Copyright (C) 2023-2026 Advanced Micro Devices, Inc. All rights reserved.
 #
 # Permission is hereby granted, free of charge, to any person obtaining a copy
 # of this software and associated documentation files (the "Software"), to deal
 # in the Software without restriction, including without limitation the rights
 # to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 # copies of the Software, and to permit persons to whom the Software is
 # furnished to do so, subject to the following conditions:
 #
 # The above copyright notice and this permission notice shall be included in
 # all copies or substantial portions of the Software.
 #
 # THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 # IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 # FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 # AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 # LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 # OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
 # THE SOFTWARE.
 #
 ###############################################################################

set(THREADS_PREFER_PTHREAD_FLAG ON)
find_package(Threads REQUIRED)

# The 'amdgpu-waves-per-eu' diagnostic that -Wno-pass-failed hides is re-emitted by lld, where
# that flag does not reach, so the device linker is silenced as well. This lives here rather than
# at the top level because the option is only meaningful while compiling device code: on a host
# only translation unit clang never runs the offload linker and warns that the argument is unused.
# The CK kernels that provoke the diagnostic are all built from this directory.
add_compile_options("SHELL: -Xoffload-linker -w")

# Create test executables and deploy
function(add_hiptensor_component COMPONENT_NAME COMPONENT_SOURCES)

    message( STATUS "adding hiptensor component: ${COMPONENT_NAME}")

    # Ensure that all the sources are captured
    list(APPEND COMPONENT_SOURCES ${ARGN})

    # Build components as object files.
    # Make sure they have -fPIC and that they inherit the hip::device environment
    # so that they build for all archs in GPU_TARGETS
    add_library(${COMPONENT_NAME} OBJECT ${COMPONENT_SOURCES})
    target_compile_options(${COMPONENT_NAME} PRIVATE ${CLANG_DRIVER_MODE})
    target_link_options(${COMPONENT_NAME} PRIVATE ${CLANG_DRIVER_MODE})
    set_target_properties(${COMPONENT_NAME} PROPERTIES POSITION_INDEPENDENT_CODE ON)

    # Hidden-visibility baseline. The translation units are compiled in these OBJECT libraries,
    # not in the final shared target, so the visibility flags must be set here to take effect.
    # With this baseline the HIPTENSOR_EXPORT (visibility("default")) tags on the public C API
    # act as the real allowlist; everything else stays local to libhiptensor.so. On Windows these
    # presets are inert (export is __declspec-driven), so the behavior there is unchanged.
    set_target_properties(${COMPONENT_NAME} PROPERTIES
        CXX_VISIBILITY_PRESET     hidden
        C_VISIBILITY_PRESET       hidden
        VISIBILITY_INLINES_HIDDEN ON)

    target_link_libraries(${COMPONENT_NAME} PRIVATE hip::device)

    # Don't link to consume ck instances, however will customize and create our own.
    # Make the ck includes visible so we can build instances.
    get_target_property(composable_kernel_INCLUDES ${HIPTENSOR_CK_INCLUDE_TARGET} INTERFACE_INCLUDE_DIRECTORIES)
    target_include_directories(${COMPONENT_NAME} PRIVATE
        ${PROJECT_BINARY_DIR}/include/hiptensor
        ${PROJECT_BINARY_DIR}/include
        ${composable_kernel_INCLUDES}
    )
    target_compile_definitions(${COMPONENT_NAME} PRIVATE hiptensor_EXPORTS)

    # -Wno-ignored-attributes to avoid warning: __declspec attribute 'dllexport' is not supported [-Wignored-attributes] which is used by msvc compiler
    # -Wno-unknown-warning-option to suppress warnings from CK headers about unknown warning groups
    if(WIN32 AND CMAKE_CXX_COMPILER_ID MATCHES "Clang")
        target_compile_options(${COMPONENT_NAME} PRIVATE -Wno-ignored-attributes -Wno-unknown-warning-option)
    endif()

    # Use offload compress flag if it is supported
    if(BUILD_OFFLOAD_COMPRESS AND CXX_COMPILER_SUPPORTS_OFFLOAD_COMPRESS)
        target_compile_options(${COMPONENT_NAME} PRIVATE "--offload-compress")
    endif()

    if(HIPTENSOR_BUILD_COMPRESSED_DBG)
        target_compile_options(${COMPONENT_NAME} PRIVATE
            "$<$<CONFIG:Debug>:-gz>"
            "$<$<CONFIG:RelWithDebInfo>:-gz>"
            )
    endif()

endfunction()

# Compile sources that define no GPU kernels for the host only. Their per-GPU-target device
# pass emits no kernels but still parses the CK/HIP headers once per target, which only costs
# build time. Source properties are directory-scoped, so call this from the directory that
# creates the target compiling the sources. Target-wide offload flags (e.g. --offload-compress)
# are unused without a device pass, hence the warning suppression.
# A listed source that does define a kernel fails the build: its host object references an
# undefined __hip_fatbin_<hash>, which the -Wl,--no-undefined link of libhiptensor rejects.
function(hiptensor_set_host_only_sources)
    set_source_files_properties(${ARGN} PROPERTIES
        COMPILE_OPTIONS "--offload-host-only;-Wno-unused-command-line-argument")
endfunction()

# Create shared library target
function(create_hiptensor_shared_library)
    add_library(hiptensor SHARED
        $<TARGET_OBJECTS:hiptensor_core>
        $<TARGET_OBJECTS:hiptensor_contraction>
        $<TARGET_OBJECTS:hiptensor_contraction_instances>
        $<TARGET_OBJECTS:hiptensor_elementwise>
        $<TARGET_OBJECTS:hiptensor_reduction>
        $<$<BOOL:${HIPTENSOR_ENABLE_KE_BACKEND}>:$<TARGET_OBJECTS:hiptensor_ke>>
    )

    # Create alias for users
    add_library(hiptensor::hiptensor ALIAS hiptensor)

    # Embed Windows version resource so hiptensor.dll exposes file metadata
    # (description, version, product name, copyright) in Explorer properties.
    if(WIN32)
        target_sources(hiptensor PRIVATE "${PROJECT_BINARY_DIR}/version.rc")
        # Adding a .rc source can lead CMake to infer RC as the linker language;
        # pin it to CXX so the link step is correct.
        set_target_properties(hiptensor PROPERTIES LINKER_LANGUAGE CXX)
    endif()

    # Add driver mode to both cxx and link flags
    target_compile_options(hiptensor PRIVATE ${CMAKE_CXX_FLAGS} ${CLANG_DRIVER_MODE})
    target_link_options(hiptensor PRIVATE ${CLANG_DRIVER_MODE})

    # Linker version script: belt-and-suspenders ELF allowlist on top of the hidden-visibility
    # baseline. ELF-only (GNU ld / lld); on Windows the DLL export set is driven entirely by
    # __declspec, so this is skipped there. Keep the script's global set in lockstep with
    # scripts/check_exported_symbols.py.
    if(NOT WIN32)
        target_link_options(hiptensor PRIVATE
            "-Wl,--version-script=${CMAKE_CURRENT_SOURCE_DIR}/hiptensor.map")
        # Relink when the script changes (not tracked as a link input otherwise).
        set_target_properties(hiptensor PROPERTIES
            LINK_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/hiptensor.map")
        # Reject undefined symbols. Besides catching missing dependencies, this guards the
        # host-only sources (hiptensor_set_host_only_sources): a source that defines a kernel but
        # is compiled --offload-host-only references an undefined __hip_fatbin_<hash>, which
        # would otherwise link silently and fail at run time. (Executables and the Windows DLL
        # already reject undefined symbols.) Skipped with ASan, whose runtime symbols are left
        # undefined in shared libraries.
        if(NOT ADDRESS_SANITIZER_ENABLED)
            target_link_options(hiptensor PRIVATE "-Wl,--no-undefined")
        endif()
    endif()

    # Add export definitions
    target_compile_definitions(hiptensor PRIVATE hiptensor_EXPORTS)

    # Copy other compile flags
    if(BUILD_OFFLOAD_COMPRESS AND CXX_COMPILER_SUPPORTS_OFFLOAD_COMPRESS)
        target_compile_options(hiptensor PRIVATE "--offload-compress")
    endif()

    if(HIPTENSOR_BUILD_COMPRESSED_DBG)
        target_compile_options(hiptensor PRIVATE
            "$<$<CONFIG:Debug>:-gz>"
            "$<$<CONFIG:RelWithDebInfo>:-gz>"
        )
    endif()

    # Set version information
    set(hiptensor_SOVERSION 0.1)
    # nvcc can not recognize shared library file name with suffix other than *.so when linking.
    if(NOT BUILD_WITH_COMPILER STREQUAL "HIP-NVCC")
        rocm_set_soversion(hiptensor ${hiptensor_SOVERSION})
    endif()

    # HIP runtime symbols are required by hipTensor and users of hipTensor. Users only need the
    # host side: the public headers define no kernels, so hip::device (-x hip and one device
    # pass per GPU target) stays private and is not forced onto consumers.
    target_link_libraries(hiptensor PUBLIC hip::host PRIVATE hip::device)
    target_link_libraries(hiptensor PRIVATE Threads::Threads)
    set_target_properties(hiptensor PROPERTIES POSITION_INDEPENDENT_CODE ON)
endfunction()

include_directories(BEFORE
    ${PROJECT_SOURCE_DIR}/library/include
    ${PROJECT_SOURCE_DIR}/library/src/include
    ${PROJECT_SOURCE_DIR}/library/src
)

if (ADDRESS_SANITIZER_ENABLED)
    add_compile_options(-mcmodel=large)
    add_link_options(-mcmodel=large)
endif()

# Generates hiptensor_contraction and hiptensor_contraction_instances
add_subdirectory(contraction)
# Generates hiptensor_elementwise
add_subdirectory(elementwise)
# Generates hiptensor_reduction
add_subdirectory(reduction)

# Core API code
set(HIPTENSOR_CORE_SOURCES
   ${CMAKE_CURRENT_SOURCE_DIR}/hiptensor.cpp
   ${CMAKE_CURRENT_SOURCE_DIR}/logger.cpp
   ${CMAKE_CURRENT_SOURCE_DIR}/platform.cpp
   ${CMAKE_CURRENT_SOURCE_DIR}/performance.cpp
   ${CMAKE_CURRENT_SOURCE_DIR}/data_types.cpp
   ${CMAKE_CURRENT_SOURCE_DIR}/hip_device.cpp
   ${CMAKE_CURRENT_SOURCE_DIR}/handle.cpp
   ${CMAKE_CURRENT_SOURCE_DIR}/hiptensor_options.cpp
   ${CMAKE_CURRENT_SOURCE_DIR}/plan_cache.cpp
   ${CMAKE_CURRENT_SOURCE_DIR}/backends/common/autotune.cpp
   ${CMAKE_CURRENT_SOURCE_DIR}/backends/common/problem.cpp
   ${CMAKE_CURRENT_SOURCE_DIR}/backends/common/registry.cpp
   ${CMAKE_CURRENT_SOURCE_DIR}/backends/ck/ck_backend.cpp
)

# The rocKE backend is optional; the Composable Kernel backend is always built and stays the
# default backend.
if(HIPTENSOR_ENABLE_ROCKE_BACKEND)
    list(APPEND HIPTENSOR_CORE_SOURCES
        ${CMAKE_CURRENT_SOURCE_DIR}/backends/kpack/runtime.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/backends/rocke/rocke_autotune.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/backends/rocke/rocke_backend.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/backends/rocke/rocke_plan.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/backends/rocke/rocke_runtime.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/backends/rocke/rocke_select.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/backends/rocke/rocke_select_model.cpp
    )
    if(HIPTENSOR_ENABLE_ROCKE_JIT)
        list(APPEND HIPTENSOR_CORE_SOURCES
            ${CMAKE_CURRENT_SOURCE_DIR}/backends/kpack/codeobject.cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/backends/kpack/comgr.cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/backends/rocke/rocke_gett_jit.cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/backends/rocke/rocke_jit.cpp
        )
    endif()
endif()

hiptensor_set_host_only_sources(${HIPTENSOR_CORE_SOURCES})
add_hiptensor_component(hiptensor_core ${HIPTENSOR_CORE_SOURCES})
if(HIPTENSOR_ENABLE_ROCKE_BACKEND)
    target_compile_definitions(hiptensor_core PRIVATE HIPTENSOR_ENABLE_ROCKE_BACKEND)
endif()

# The KE backend: its kernels are compiled for every target of GPU_TARGETS
# (backends/ke/ke_*_kernels.cpp); its planner is host code.
if(HIPTENSOR_ENABLE_KE_BACKEND)
    set(HIPTENSOR_KE_HOST_SOURCES
        ${CMAKE_CURRENT_SOURCE_DIR}/backends/ke/ke_backend.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/backends/ke/ke_gemm.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/backends/ke/ke_gett.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/backends/ke/ke_reduce.cpp
    )
    hiptensor_set_host_only_sources(${HIPTENSOR_KE_HOST_SOURCES})
    add_hiptensor_component(hiptensor_ke
        ${HIPTENSOR_KE_HOST_SOURCES}
        ${CMAKE_CURRENT_SOURCE_DIR}/backends/ke/ke_ew_kernels.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/backends/ke/ke_gemm_kernels.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/backends/ke/ke_gett_kernels.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/backends/ke/ke_reduce_kernels.cpp
    )
    target_compile_definitions(hiptensor_core PRIVATE HIPTENSOR_ENABLE_KE_BACKEND)

    # Its JIT: kernels specialized at plan creation, compiled with hipRTC from the device headers
    # embedded in the library, kept in a kernel cache (kpack/kernel_cache.hpp).
    if(HIPTENSOR_ENABLE_KE_JIT)
        find_package(hiprtc REQUIRED CONFIG PATHS ${ROCM_PATH} /opt/rocm)
        find_file(HIPTENSOR_HIP_LIBRARY_TYPES_H hip/library_types.h
                  HINTS ${ROCM_PATH}/include /opt/rocm/include)
        if(NOT HIPTENSOR_HIP_LIBRARY_TYPES_H)
            message(FATAL_ERROR "HIPTENSOR_ENABLE_KE_JIT needs hip/library_types.h")
        endif()
        set(_ke_dir ${CMAKE_CURRENT_SOURCE_DIR}/backends/ke)
        file(GLOB _ke_device_headers RELATIVE ${_ke_dir} CONFIGURE_DEPENDS ${_ke_dir}/device/*.hpp)
        set(_ke_embedded
            ke_args.hpp=${_ke_dir}/ke_args.hpp
            hiptensor/hiptensor_types.h=${PROJECT_SOURCE_DIR}/library/include/hiptensor/hiptensor_types.h
            hip/library_types.h=${HIPTENSOR_HIP_LIBRARY_TYPES_H})
        foreach(_h ${_ke_device_headers})
            list(APPEND _ke_embedded ${_h}=${_ke_dir}/${_h})
        endforeach()
        set(_ke_jit_headers ${CMAKE_CURRENT_BINARY_DIR}/ke_jit_headers.cpp)
        hiptensor_embed_files(${_ke_jit_headers} hiptensor::ke::jit ${_ke_embedded})
        set(HIPTENSOR_KE_JIT_SOURCES
            ${_ke_dir}/ke_jit.cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/backends/kpack/kernel_cache.cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/backends/kpack/rtc.cpp
            ${CMAKE_CURRENT_SOURCE_DIR}/backends/kpack/sha256.cpp
            ${_ke_jit_headers})
        hiptensor_set_host_only_sources(${HIPTENSOR_KE_JIT_SOURCES})
        target_sources(hiptensor_ke PRIVATE ${HIPTENSOR_KE_JIT_SOURCES})
        target_compile_definitions(hiptensor_ke PRIVATE HIPTENSOR_ENABLE_KE_JIT)
        target_link_libraries(hiptensor_ke PRIVATE hiprtc::hiprtc)
    endif()
endif()

# Create shared library for production use
create_hiptensor_shared_library()

if(HIPTENSOR_ENABLE_KE_BACKEND AND HIPTENSOR_ENABLE_KE_JIT)
    target_link_libraries(hiptensor PRIVATE hiprtc::hiprtc)
endif()

# The rocKE backend's kernel packs (built at build time, installed next to the library), and
# its JIT
if(HIPTENSOR_ENABLE_ROCKE_BACKEND)
    hiptensor_add_rocke_pack(hiptensor)
    if(HIPTENSOR_ENABLE_ROCKE_JIT)
        hiptensor_add_rocke_jit(hiptensor hiptensor_core)
    endif()
endif()

# Host-side CPU reference + stateless data-type helpers, built as a static library for the
# test suite only.
# With the hidden-visibility baseline the symbols are local to the .so, so the tests get their
# own copy here instead.
# The shared singletons (HiptensorOptions, Logger) are NOT here: they are exported from the
# .so so the harness and the library share one instance.
#
# The CPU references are compiled only here: nothing in libhiptensor.so calls them. The other
# sources are deliberately compiled twice: into libhiptensor.so (hidden) and here (for the
# tests). Keeping them in the .so would re-export the symbols and defeat the baseline.
#
# None of these sources define GPU kernels, so the whole library is compiled host-only (see
# hiptensor_set_host_only_sources() for the warning suppression).
if(HIPTENSOR_BUILD_TESTS)
    set(HIPTENSOR_HOST_REFERENCE_SOURCES
        ${CMAKE_CURRENT_SOURCE_DIR}/data_types.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/contraction/contraction_cpu_reference.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/contraction/contraction_cpu_reference_instances.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/contraction/contraction_solution.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/contraction/contraction_solution_registry.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/reduction/reduction_cpu_reference.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/reduction/reduction_cpu_reference_instances.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/reduction/reduction_solution.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/reduction/reduction_solution_registry.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/elementwise/elementwise_cpu_reference.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/elementwise/elementwise_cpu_reference_instances.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/elementwise/instances/elementwise_cpu_reference_rank2_instances.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/elementwise/instances/elementwise_cpu_reference_rank3_instances.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/elementwise/instances/elementwise_cpu_reference_rank4_instances.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/elementwise/instances/elementwise_cpu_reference_rank5_instances.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/elementwise/instances/elementwise_cpu_reference_rank6_instances.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/elementwise/elementwise_solution.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/elementwise/elementwise_solution_registry.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/elementwise/elementwise_instance_selection.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/elementwise/device/instance_params.cpp
    )

    add_library(hiptensor_host_reference STATIC ${HIPTENSOR_HOST_REFERENCE_SOURCES})
    add_library(hiptensor::host_reference ALIAS hiptensor_host_reference)

    target_compile_options(hiptensor_host_reference PRIVATE
        ${CLANG_DRIVER_MODE} --offload-host-only -Wno-unused-command-line-argument)
    target_link_options(hiptensor_host_reference PRIVATE ${CLANG_DRIVER_MODE})
    set_target_properties(hiptensor_host_reference PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_link_libraries(hiptensor_host_reference PRIVATE hip::device)

    get_target_property(composable_kernel_INCLUDES ${HIPTENSOR_CK_INCLUDE_TARGET} INTERFACE_INCLUDE_DIRECTORIES)
    target_include_directories(hiptensor_host_reference PRIVATE
        ${PROJECT_BINARY_DIR}/include/hiptensor
        ${PROJECT_BINARY_DIR}/include
        ${composable_kernel_INCLUDES}
    )

    if(WIN32 AND CMAKE_CXX_COMPILER_ID MATCHES "Clang")
        target_compile_options(hiptensor_host_reference PRIVATE -Wno-ignored-attributes -Wno-unknown-warning-option)
    endif()

    if(HIPTENSOR_BUILD_COMPRESSED_DBG)
        target_compile_options(hiptensor_host_reference PRIVATE
            "$<$<CONFIG:Debug>:-gz>"
            "$<$<CONFIG:RelWithDebInfo>:-gz>"
            )
    endif()
endif()

# Set visibility for function names exported from shared library
include(GenerateExportHeader)
generate_export_header(hiptensor EXPORT_FILE_NAME ${PROJECT_BINARY_DIR}/include/hiptensor/internal/hiptensor-export.h)

# -Wno-ignored-attributes to avoid warning: __declspec attribute 'dllexport' is not supported [-Wignored-attributes] which is used by msvc compiler
# -Wno-unknown-warning-option to suppress warnings from CK headers about unknown warning groups
if(WIN32 AND CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    target_compile_options(hiptensor PRIVATE -Wno-ignored-attributes -Wno-unknown-warning-option)
endif()

rocm_install_targets(
    TARGETS hiptensor
    INCLUDE
      ${PROJECT_SOURCE_DIR}/library/include
      ${PROJECT_BINARY_DIR}/include
)
