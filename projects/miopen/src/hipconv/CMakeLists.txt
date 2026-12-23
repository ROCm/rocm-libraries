cmake_minimum_required(VERSION 3.21)

# The GPU hipconv builds for when GPU_TARGETS names no offload target.
#
# gfx942 is cdna3's target, and cdna3 has no kernels of its own.
set(HIPCONV_BASELINE_GPU gfx942)

# Take the GPU list from GPU_TARGETS when nothing has already named the GPUs.
#
# GPU_TARGETS is ROCm's GPU list, set by the consumer or filled from amdgpu-arch by
# find_package(hip) when unset, and MIOpen enables no HIP language, so it names its
# GPUs this way alone. CMake's HIP language reads CMAKE_HIP_ARCHITECTURES and fills
# it from the build machine's own devices, so this has to precede project(). A
# consumer that sets CMAKE_HIP_ARCHITECTURES itself, as TheRock's toolchain does,
# skips this. Entries naming no offload target are dropped, hipconv serving no
# generic target. A '-strict' suffix names a specific silicon revision rather than a
# generic family, so it is kept.
if(NOT CMAKE_HIP_ARCHITECTURES AND GPU_TARGETS)
    set(_hipconv_gpus "")
    foreach(_hipconv_gpu IN LISTS GPU_TARGETS)
        string(REGEX REPLACE ":.*" "" _hipconv_logical "${_hipconv_gpu}")
        if(_hipconv_logical MATCHES "^gfx[0-9a-f]+(-strict)?$")
            list(APPEND _hipconv_gpus "${_hipconv_gpu}")
        else()
            message(STATUS
                "hipconv: skipping GPU_TARGETS entry '${_hipconv_gpu}' (not an offload target)")
        endif()
    endforeach()
    if(_hipconv_gpus)
        set(CMAKE_HIP_ARCHITECTURES "${_hipconv_gpus}")
    else()
        # Detecting the build machine's devices instead would compile kernels for GPUs
        # this build was never asked to serve.
        message(WARNING
            "hipconv: no GPU_TARGETS entry is an offload target; building for "
            "${HIPCONV_BASELINE_GPU}. "
            "Set CMAKE_HIP_ARCHITECTURES to name the GPUs hipconv should serve.")
        set(CMAKE_HIP_ARCHITECTURES ${HIPCONV_BASELINE_GPU})
    endif()
endif()

project(hipconv LANGUAGES CXX HIP)

set(HIPCONV_NUM_SHARDS 8 CACHE STRING "Number of shards for parallel kernel compilation")
if(NOT HIPCONV_NUM_SHARDS MATCHES "^[1-9][0-9]*$")
    message(FATAL_ERROR
        "HIPCONV_NUM_SHARDS must be a positive integer; got '${HIPCONV_NUM_SHARDS}'")
endif()

if(NOT DEFINED CMAKE_CXX_STANDARD)
    set(CMAKE_CXX_STANDARD 20)
endif()

if(NOT DEFINED CMAKE_CXX_STANDARD_REQUIRED)
    set(CMAKE_CXX_STANDARD_REQUIRED ON)
endif()

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    if(NOT CMAKE_HIP_ARCHITECTURES)
        set(CMAKE_HIP_ARCHITECTURES gfx950)
    endif()
    list(APPEND CMAKE_PREFIX_PATH /opt/rocm)
    find_package(hip REQUIRED)

    if(NOT CMAKE_BUILD_TYPE)
        set(CMAKE_BUILD_TYPE Release)
    endif()
endif()

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
include(GpuArch)
include(AsyncMark)

set(HIPCONV_ROOT ${CMAKE_CURRENT_SOURCE_DIR})

# The CRT deprecates getenv in favour of _dupenv_s.
#
# Directory-scoped, so it reaches the arch libraries and the shard generators without
# leaking to a consumer. A consumer's Windows toolchain typically sets this for its CXX
# targets and not its HIP ones, which is where the kernels compile.
if(WIN32)
    add_compile_definitions(_CRT_SECURE_NO_WARNINGS)
endif()

# Experimental cdna4 depthwise 2D patch-Toeplitz kernel; off by default since it never
# wins the auto-pick.
#
# ON compiles it back in so its configs stay reachable via --config / the tuner. Must
# precede the arch subdirectories, since hipconv_add_arch_lib reads it.
option(HIPCONV_ENABLE_CDNA4_DW_2D_TOEPLITZ
    "Build the experimental cdna4 depthwise 2D patch-Toeplitz kernel (slower than 1D; not auto-selected)" OFF)

# The explicit-GEMM families (1x1 and patch embedding) are backed by hipBLASLt.
# Off by default so a build takes on that dependency only when it asks for it,
# and so a framework providing its own GEMM-based convolutions can drop the code.
#
# An option() for this was lost in the arch-registry rewrite (350e6ef), leaving the
# `if(HIPCONV_ENABLE_EXPLICIT_GEMM)` guards below reading an undeclared variable.
# Declaring it here restores `cmake -LH` discoverability and the misspelling check;
# the default matches what the build has actually been doing since then.
option(HIPCONV_ENABLE_EXPLICIT_GEMM
    "Build the hipBLASLt-backed explicit-GEMM convolution paths (1x1 and patch embedding)" OFF)

# Environment variables that tests use to force kernel paths, such as direct_flex_wgrad's rebase.
# The repository's own build turns them on; a consumer's build leaves them out.
option(HIPCONV_TEST_HOOKS "Compile in the environment variables the tests use to force kernel paths" OFF)
if(HIPCONV_TEST_HOOKS)
    add_compile_definitions(HIPCONV_TEST_HOOKS)
endif()

option(HIPCONV_LINE_TABLES "Emit DWARF line tables for device code (-gline-tables-only)" OFF)
if(HIPCONV_LINE_TABLES)
    string(APPEND CMAKE_HIP_FLAGS " -gline-tables-only")
endif()

# Optimize device code in every build type, and give it no debug info beyond line tables.
#
# Below -O2, values that pin_sgpr constrains to SGPRs are reloaded from scratch memory, which makes
# them divergent, and the backend fails with "illegal VGPR to SGPR copy". Device debug info takes
# libhipconv past the 2 GiB reach of an x86-64 PC-relative relocation. Host code keeps the build
# type's optimization and debug info.
set(HIPCONV_DEVICE_CODEGEN_OPTIONS "SHELL:-Xarch_device -O3")
if(HIPCONV_LINE_TABLES)
    list(APPEND HIPCONV_DEVICE_CODEGEN_OPTIONS "SHELL:-Xarch_device -gline-tables-only")
else()
    list(APPEND HIPCONV_DEVICE_CODEGEN_OPTIONS "SHELL:-Xarch_device -g0")
endif()
get_directory_property(_hipconv_parent_dir PARENT_DIRECTORY)
if(_hipconv_parent_dir)
    set(HIPCONV_DEVICE_CODEGEN_OPTIONS "${HIPCONV_DEVICE_CODEGEN_OPTIONS}" PARENT_SCOPE)
endif()

# Device LTO costs up to 8x on the kernels this library exists to provide.
#
# Some ROCm clangs default the AMDGCN LTO mode to full, and under that pipeline the
# register allocator spills into direct_wgrad's software-pipelined row loop. The
# computation is unchanged and no test can see it. docs/rocm-device-lto-regression.md
# has the measurements; ROCm/llvm-project#4434 is the upstream report.
#
# Carried on the targets rather than in CMAKE_HIP_FLAGS because a consumer may compile
# these sources as CXX -- MIOpen does -- and then the HIP flags never reach them.
option(HIPCONV_OFFLOAD_LTO "Leave the compiler's device LTO default alone" OFF)
set(HIPCONV_DEVICE_COMPILE_OPTIONS ${HIPCONV_DEVICE_CODEGEN_OPTIONS})
if(NOT HIPCONV_OFFLOAD_LTO)
    list(APPEND HIPCONV_DEVICE_COMPILE_OPTIONS -fno-offload-lto)
endif()

# Compile hipconv without ASAN instrumentation, for a consumer built with -fsanitize=address.
#
# ASAN stack instrumentation of hipconv's many template instantiations can push an R_X86_64_PC32
# relocation out of range when the consumer links hipconv's static archive into its shared library.
option(HIPCONV_DISABLE_ASAN "Compile hipconv without ASAN instrumentation" OFF)
set(HIPCONV_SANITIZER_COMPILE_OPTIONS "")
if(HIPCONV_DISABLE_ASAN)
    set(HIPCONV_SANITIZER_COMPILE_OPTIONS -fno-sanitize=address)
endif()

# hipconv_headers carries the public headers and the generated export.hpp to targets that compile
# hipconv sources or include its headers.
#
# On Windows, HIPCONV_STATIC_DEFINE defines HIPCONV_API as empty, because export.hpp defines no
# dllexport for HIPCONV_INTERNAL_API and the amdgcn device compilation warns on __declspec.
#
# Elsewhere HIPCONV_API has default visibility, so a library built with
# hipconv_add_plugin(... EXPORT_ALL) exports the C++ API.
set(HIPCONV_GENERATED_INCLUDE_DIR "${CMAKE_CURRENT_BINARY_DIR}/include")
add_library(hipconv_headers INTERFACE)
target_include_directories(hipconv_headers INTERFACE
    "${CMAKE_CURRENT_SOURCE_DIR}/include" "${HIPCONV_GENERATED_INCLUDE_DIR}")
if(WIN32)
    target_compile_definitions(hipconv_headers INTERFACE HIPCONV_STATIC_DEFINE)
endif()

# The arch libraries pass the asyncmark stage mask when the compiler takes one. hipconv_headers
# carries the definition to them and, through hipconv_host, to the repository's targets that link
# common.
hipconv_check_asyncmark_stages()
foreach(_lang IN ITEMS HIP CXX)
    if(HIPCONV_${_lang}_ASYNCMARK_STAGES)
        target_compile_definitions(hipconv_headers INTERFACE
            "$<$<COMPILE_LANGUAGE:${_lang}>:HIPCONV_ASYNCMARK_STAGES>")
    endif()
endforeach()

# Add every architecture under src/arch; hipconv_add_arch_lib skips one that supports no GPU in
# the build.
file(GLOB _hipconv_arch_directories RELATIVE ${CMAKE_CURRENT_SOURCE_DIR} "src/arch/*")
set(_arch_targets "")
foreach(_arch_dir IN LISTS _hipconv_arch_directories)
    # Skip tooling directories; an arch declares itself with a CMakeLists.
    if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${_arch_dir}/CMakeLists.txt")
        continue()
    endif()
    add_subdirectory(${_arch_dir})
    get_property(_targets DIRECTORY ${_arch_dir} PROPERTY BUILDSYSTEM_TARGETS)
    foreach(_target IN LISTS _targets)
        get_target_property(_name ${_target} HIPCONV_ARCH_NAME)
        if(_name)
            list(APPEND _arch_targets "${_target}")
        endif()
    endforeach()
endforeach()

# hipconv::version(), regenerated at build time so a new commit needs no reconfigure;
# cmake/write_version.cmake says where the version comes from.
set(_version_cpp "${CMAKE_CURRENT_BINARY_DIR}/version.cpp")
add_custom_target(hipconv_version
    COMMAND "${CMAKE_COMMAND}"
            "-DSOURCE_DIR=${CMAKE_CURRENT_SOURCE_DIR}"
            "-DTEMPLATE=${CMAKE_CURRENT_SOURCE_DIR}/cmake/version.cpp.in"
            "-DOUTPUT=${_version_cpp}"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/write_version.cmake"
    BYPRODUCTS "${_version_cpp}"
    VERBATIM)
set_source_files_properties("${_version_cpp}" PROPERTIES GENERATED TRUE)

# GPU-independent host code, which a consumer that loads hipconv_<gpu> at run time links as well.
set(_hipconv_host_srcs src/conv_params.cpp src/tolerance.cpp "${_version_cpp}")
add_library(hipconv_host STATIC ${_hipconv_host_srcs})
set_source_files_properties(${_hipconv_host_srcs} PROPERTIES LANGUAGE CXX)
add_dependencies(hipconv_host hipconv_version)
set_target_properties(hipconv_host PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(hipconv_host PRIVATE src)
target_link_libraries(hipconv_host PUBLIC hipconv_headers PRIVATE hip::host)
target_compile_options(hipconv_host PRIVATE ${HIPCONV_HOST_WARNING_FLAGS}
                                            ${HIPCONV_SANITIZER_COMPILE_OPTIONS})

# Sources of hipconv_common: host code compiled once as C++, whose objects every hipconv_<gpu>
# archive contains. Consumers link hipconv_<gpu>, not hipconv_common.
set(_hipconv_common_srcs
    src/conv_kernel.cpp
    src/data_type_field.cpp
    src/direction_field.cpp
    src/kv_descriptor.cpp
    src/perf_model/predicted_time.cpp
    src/registry.cpp
)
if(HIPCONV_ENABLE_EXPLICIT_GEMM)
    find_package(hipblaslt REQUIRED)
    list(APPEND _hipconv_common_srcs
        src/explicit_gemm/explicit_gemm_algorithm.cpp
        src/explicit_gemm/pointwise/pointwise_kernel.cpp
        src/explicit_gemm/hipblaslt_matmul.cpp
    )
endif()

add_library(hipconv_common OBJECT ${_hipconv_common_srcs})
set_source_files_properties(${_hipconv_common_srcs} PROPERTIES LANGUAGE CXX)
# predicted_time.cpp needs clang for the #embed in each architecture's weights header and for
# mlp.h's VNNI code, so it compiles as host-only HIP whichever C++ compiler is configured.
set_source_files_properties(src/perf_model/predicted_time.cpp PROPERTIES LANGUAGE HIP
                            COMPILE_OPTIONS --offload-host-only)
set_target_properties(hipconv_common PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(hipconv_common PRIVATE src)
target_link_libraries(hipconv_common PRIVATE hipconv_headers hip::host)
target_compile_options(hipconv_common PRIVATE -fvisibility=hidden -fvisibility-inlines-hidden
                                              ${HIPCONV_HOST_WARNING_FLAGS}
                                              ${HIPCONV_SANITIZER_COMPILE_OPTIONS})
if(NOT WIN32)
    target_compile_definitions(hipconv_common PRIVATE HIPCONV_EXPORT_INTERNALS)
endif()
if(HIPCONV_ENABLE_EXPLICIT_GEMM)
    target_link_libraries(hipconv_common PRIVATE roc::hipblaslt)
    target_compile_definitions(hipconv_common PRIVATE HIPCONV_ENABLE_EXPLICIT_GEMM)
endif()

# device_code_anchor.cpp holds the never-launched kernel that has_device_code (registry.cpp)
# queries; it compiles for each hipconv_<gpu>'s GPU.
set(_hipconv_anchor_src src/device_code_anchor.cpp)
set_source_files_properties(${_hipconv_anchor_src} PROPERTIES LANGUAGE HIP)
set(_hipconv_explicit_gemm_device_srcs src/explicit_gemm/patch_embed/patch_embed.cpp)
set_source_files_properties(${_hipconv_explicit_gemm_device_srcs} PROPERTIES LANGUAGE HIP)

# Add a hipconv library of the common objects, a registry of `arch_targets` and the objects of
# `object_targets`, compiled for `gpus`. Further arguments go to hipconv_make_arch_registry.
function(hipconv_add_library target gpus arch_targets object_targets registry)
    hipconv_make_arch_registry("${arch_targets}" "${registry}" ${ARGN})
    set_source_files_properties("${registry}" PROPERTIES LANGUAGE HIP)
    add_library(${target} STATIC ${_hipconv_anchor_src} "${registry}"
                                 $<TARGET_OBJECTS:hipconv_common>)
    # The explicit-GEMM path's kernels, which no architecture owns: every architecture's
    # registry offers explicit_gemm_algo.
    if(HIPCONV_ENABLE_EXPLICIT_GEMM)
        string(REGEX REPLACE "^hipconv_" "hipconv_explicit_gemm_" _explicit_gemm "${target}")
        add_library(${_explicit_gemm} OBJECT ${_hipconv_explicit_gemm_device_srcs})
        set_target_properties(${_explicit_gemm} PROPERTIES
            POSITION_INDEPENDENT_CODE ON
            HIP_ARCHITECTURES "${gpus}")
        target_include_directories(${_explicit_gemm} PRIVATE src)
        target_link_libraries(${_explicit_gemm} PRIVATE hipconv_headers hip::device roc::hipblaslt)
        target_compile_options(${_explicit_gemm} PRIVATE -fvisibility=hidden
                                                         -fvisibility-inlines-hidden
                                                         ${HIPCONV_DEVICE_COMPILE_OPTIONS})
        target_compile_definitions(${_explicit_gemm} PRIVATE HIPCONV_ENABLE_EXPLICIT_GEMM)
        if(NOT WIN32)
            target_compile_definitions(${_explicit_gemm} PRIVATE HIPCONV_EXPORT_INTERNALS)
        endif()
        list(APPEND object_targets ${_explicit_gemm})
    endif()
    foreach(_object_target IN LISTS object_targets)
        target_sources(${target} PRIVATE $<TARGET_OBJECTS:${_object_target}>)
        target_compile_options(${_object_target} PRIVATE ${HIPCONV_SANITIZER_COMPILE_OPTIONS})
    endforeach()
    # The kernel resource table of each architecture that has one.
    hipconv_gpu_suffix("${gpus}" _gpu_suffix)
    foreach(_arch_target IN LISTS arch_targets)
        get_target_property(_has_resources ${_arch_target} HIPCONV_ARCH_KERNEL_RESOURCES)
        if(_has_resources)
            get_target_property(_arch_name ${_arch_target} HIPCONV_ARCH_NAME)
            hipconv_add_kernel_resources(${target} hipconv_arch_${_arch_name}_${_gpu_suffix}
                                         "${gpus}")
        endif()
    endforeach()
    target_include_directories(${target} PRIVATE src)
    target_link_libraries(${target} PUBLIC hipconv_headers hipconv_host hip::device)
    # Position-independent so the static library can link into a shared library.
    set_target_properties(${target} PROPERTIES
        POSITION_INDEPENDENT_CODE ON
        HIP_ARCHITECTURES "${gpus}")
    target_compile_options(${target} PRIVATE -fvisibility=hidden -fvisibility-inlines-hidden
                                             ${HIPCONV_DEVICE_COMPILE_OPTIONS}
                                             ${HIPCONV_SANITIZER_COMPILE_OPTIONS})
    if(NOT WIN32)
        target_compile_definitions(${target} PRIVATE HIPCONV_EXPORT_INTERNALS)
    endif()
    if(HIPCONV_ENABLE_EXPLICIT_GEMM)
        target_link_libraries(${target} PUBLIC roc::hipblaslt)
        target_compile_definitions(${target} PUBLIC HIPCONV_ENABLE_EXPLICIT_GEMM)
    endif()
endfunction()

# hipconv_<gpu> for each GPU in the build that a built architecture supports.
#
# Each holds the architectures that support its GPU, compiled for that GPU alone, and a registry
# of that GPU alone. They define the same symbols, so a consumer loads the one for a device at run
# time, from a shared library that hipconv_add_plugin builds. HIPCONV_GPU_LIBRARIES lists them, and
# each one's HIPCONV_GPU property names its GPU.
set(HIPCONV_GPU_LIBRARIES "")
foreach(_gpu IN LISTS CMAKE_HIP_ARCHITECTURES)
    hipconv_gpu_suffix("${_gpu}" _suffix)
    set(_gpu_arch_targets "")
    set(_gpu_object_targets "")
    foreach(_arch_target IN LISTS _arch_targets)
        get_target_property(_arch_name ${_arch_target} HIPCONV_ARCH_NAME)
        if(TARGET hipconv_arch_${_arch_name}_${_suffix})
            list(APPEND _gpu_arch_targets ${_arch_target})
            list(APPEND _gpu_object_targets hipconv_arch_${_arch_name}_${_suffix})
        endif()
    endforeach()
    if(NOT _gpu_arch_targets OR TARGET hipconv_${_suffix})
        continue()
    endif()
    hipconv_add_library(hipconv_${_suffix} "${_gpu}" "${_gpu_arch_targets}"
        "${_gpu_object_targets}" "src/arch_registry_${_suffix}.cpp" ONLY_GPU "${_gpu}")
    set_target_properties(hipconv_${_suffix} PROPERTIES HIPCONV_GPU "${_gpu}")
    list(APPEND HIPCONV_GPU_LIBRARIES hipconv_${_suffix})
endforeach()
# hipconv_no_gpu, with no architecture, for a build with no supported GPU: its tests link it.
if(NOT HIPCONV_GPU_LIBRARIES)
    list(GET CMAKE_HIP_ARCHITECTURES 0 _gpu)
    hipconv_add_library(hipconv_no_gpu "${_gpu}" "" "" "src/arch_registry_no_gpu.cpp")
    set_target_properties(hipconv_no_gpu PROPERTIES EXCLUDE_FROM_ALL ON)
endif()
if(_hipconv_parent_dir)
    set(HIPCONV_GPU_LIBRARIES "${HIPCONV_GPU_LIBRARIES}" PARENT_SCOPE)
endif()

# generate_export_header requires a library target; hipconv_export_header exists only for that and
# is never built.
include(GenerateExportHeader)
add_library(hipconv_export_header OBJECT EXCLUDE_FROM_ALL src/kv_descriptor.cpp)
generate_export_header(hipconv_export_header
    BASE_NAME hipconv
    EXPORT_MACRO_NAME HIPCONV_API
    EXPORT_FILE_NAME "${HIPCONV_GENERATED_INCLUDE_DIR}/hipconv/export.hpp")

# Add `target`, a shared library that links the static library `library` (a hipconv_<gpu>) and
# exports the functions of hipconv/plugin_api.hpp, which call into it.
#
# `target` exports only the hipconv_plugin_* functions, unless EXPORT_ALL is given: then it holds
# all of `library` and exports hipconv's C++ API and the internals its tests use as well. Defined in
# this file so a consumer that adds hipconv/ as a subdirectory can call it.
function(hipconv_add_plugin target library)
    cmake_parse_arguments(ARG "EXPORT_ALL" "" "" ${ARGN})
    set(source "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/src/plugin_api.cpp")
    # Host C++ in an object library of its own: the source has no device code, and hip::device,
    # which `library` links publicly, would compile it for every GPU in GPU_TARGETS.
    add_library(${target}_api OBJECT "${source}")
    set_source_files_properties("${source}" PROPERTIES LANGUAGE CXX)
    set_target_properties(${target}_api PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_link_libraries(${target}_api PRIVATE hipconv_headers hip::host)
    target_compile_definitions(${target}_api PRIVATE HIPCONV_PLUGIN_BUILDING)
    target_compile_options(${target}_api PRIVATE -fvisibility=hidden -fvisibility-inlines-hidden
                                                 ${HIPCONV_HOST_WARNING_FLAGS}
                                                 ${HIPCONV_SANITIZER_COMPILE_OPTIONS})
    add_library(${target} SHARED $<TARGET_OBJECTS:${target}_api>)
    if(ARG_EXPORT_ALL AND NOT WIN32)
        target_link_libraries(${target} PRIVATE
            "-Wl,--whole-archive" ${library} "-Wl,--no-whole-archive")
        # Every libhipconv_<gpu> exports the same symbols; bind each to its own definitions.
        if(NOT APPLE)
            target_link_options(${target} PRIVATE "LINKER:-Bsymbolic")
        endif()
    else()
        target_link_libraries(${target} PRIVATE ${library})
    endif()
    # hip::device's link flags need clang; the CXX compiler may be another one where HIP is a
    # language of its own. MIOpen, with no HIP language, compiles C++ with clang.
    if(DEFINED CMAKE_HIP_COMPILE_OBJECT)
        get_target_property(gpus ${library} HIP_ARCHITECTURES)
        set_target_properties(${target} PROPERTIES LINKER_LANGUAGE HIP HIP_ARCHITECTURES "${gpus}")
    endif()
    if(NOT ARG_EXPORT_ALL AND NOT WIN32 AND NOT APPLE)
        target_link_options(${target} PRIVATE "LINKER:--exclude-libs,ALL")
    endif()
endfunction()
