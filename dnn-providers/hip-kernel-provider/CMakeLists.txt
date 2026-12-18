# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

cmake_minimum_required(VERSION 3.25.2)
add_compile_definitions(__HIP_PLATFORM_AMD__)

set(CMAKE_TOOLCHAIN_FILE "${CMAKE_CURRENT_SOURCE_DIR}/../cmake/ClangToolChain.cmake"
    CACHE STRING "Toolchain file"
)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

include(${CMAKE_CURRENT_LIST_DIR}/../cmake/VersionUtils.cmake)

dnn_provider_setup_version(hip_kernel_provider ${CMAKE_CURRENT_LIST_DIR})

project(hip-kernel-provider VERSION ${HIP_KERNEL_PROVIDER_VERSION} LANGUAGES CXX)

# shared/ctest is only present in a full rocm-libraries checkout; guard the check at the
# point of use so standalone / sparse checkouts that lack shared/ctest still build.
if(NOT DEFINED ROCM_LIBRARIES_ROOT)
    set(ROCM_LIBRARIES_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../..")
endif()

if(NOT WIN32 AND DEFINED ROCM_PATH)
    # Only set if not already specified by user
    if(CMAKE_INSTALL_PREFIX_INITIALIZED_TO_DEFAULT)
        set(CMAKE_INSTALL_PREFIX "${ROCM_PATH}" CACHE PATH "Install path prefix" FORCE)
    endif()
    message(STATUS "Setting CMAKE_INSTALL_PREFIX to ${CMAKE_INSTALL_PREFIX}")
endif()

include(GNUInstallDirs)

set(CMAKE_CXX_STANDARD 17)

set(CMAKE_INSTALL_RPATH_USE_LINK_PATH TRUE
    CACHE BOOL "Add paths to linker search and installed rpath"
)

set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/${CMAKE_INSTALL_LIBDIR})
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/${CMAKE_INSTALL_LIBDIR})
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/${CMAKE_INSTALL_BINDIR})

list(APPEND CMAKE_MODULE_PATH ${CMAKE_CURRENT_SOURCE_DIR}/cmake
     ${CMAKE_CURRENT_SOURCE_DIR}/../cmake ${ROCM_PATH}/lib/cmake/hip ${HIP_DIR}/cmake
)

option(HIPKERNELPROVIDER_ENABLE_TESTS "Build tests" ON)
option(HIPKERNELPROVIDER_ENABLE_ROCKE "Build rocKE engine and smoke tests" OFF)
# ON on this UHD evaluation branch so the UHD pipeline's engine images build the jitkc engines;
# develop and the jitkc branch keep it OFF.
option(HIPKERNELPROVIDER_ENABLE_JITKC "Build the jitkc kernel compiler and its engines, AOT catalogs included (needs the kernel ingestor)" ON)
option(HIPKERNELPROVIDER_JITKC_TESTS "Build jitkc's own tests (with HIPKERNELPROVIDER_ENABLE_JITKC); GPU tests run on JITKC_TEST_TARGET" OFF)
# The jitkc convolution engines (src/engines/jitkc/conv): ON whenever jitkc is. OFF leaves jitkc's
# other engine (jitkc:rmsnorm) and drops the conv engines' host code,
# registrations, test fixture and tests.
include(CMakeDependentOption)
cmake_dependent_option(HIPKERNELPROVIDER_ENABLE_JITKC_CONV
    "Build the jitkc convolution engines (with HIPKERNELPROVIDER_ENABLE_JITKC)" ON
    "HIPKERNELPROVIDER_ENABLE_JITKC" OFF)
option(HIPKERNELPROVIDER_REQUIRE_DVC_DESCRIPTORS "Fail configure, instead of warning, when a DVC-stored rocKE or FlyDSL descriptor is not pulled" OFF)
# A TheRock build compiles the committed serialization headers by default.
if(DEFINED THEROCK_SUBPROJECT_TARGET)
    set(_hkp_generate_serialize_default OFF)
else()
    set(_hkp_generate_serialize_default ON)
endif()
option(HIPKERNELPROVIDER_GENERATE_SERIALIZE_HEADERS
       "Regenerate FlatBuffers serialization headers from schema during build"
       ${_hkp_generate_serialize_default}
)

# Gates the generic kernel ingestor. ON by default, as in hipDNN (ALMIOPEN-3077). It compiles
# embedded-source kernels through the shared compilation::HiprtcKernelCompiler. With it ON,
# configure needs a concrete gfx architecture to pack for in GPU_TARGETS (find_package(hip)
# sets it when it detects a local GPU), the rocm-kpack package, and rocm_kpack's Python packer
# with msgpack and zstandard (cmake/KpackPython.cmake). -DHIPDNN_ENABLE_KERNEL_INGESTOR=OFF
# builds without all three.
#
# The HIP MLOps operations (resample, layernorm, RMSnorm and batchnorm) are served only by the
# ingestor's engines, one per primary operation (hipkernel:ResampleFwd ...
# hipkernel:BatchnormBackward, from descriptors/HipMlops/): with the ingestor OFF the provider
# serves none of them. The hand-written HIP_MLOPS_ENGINE that served them was removed in
# ALMIOPEN-3078.
option(HIPDNN_ENABLE_KERNEL_INGESTOR "Enable the generic kernel ingestor" ON)

# A second kernel set for the ingestor, independent of rocKE: prebuilt FlyDSL
# AOT objects, fetched with `dvc pull` (flydsl/README.md), packed and staged by
# flydsl/. OFF by default, like rocKE: TheRock's feature flags can only turn an
# option ON, so TheRock enables it through its HIPKERNELPROVIDER_ENABLE_FLYDSL
# flag and can switch it off there. Only the ingestor loads its shard, so with
# HIPDNN_ENABLE_KERNEL_INGESTOR OFF it builds nothing.
option(HIPKERNELPROVIDER_ENABLE_FLYDSL
       "Pack the prebuilt FlyDSL kernels for the kernel ingestor" OFF)
option(ENABLE_ASM_SDPA_ENGINE "Build the ASM SDPA engine" ON)

# ENABLE_HIP_MLOPS_ENGINE and HIPKERNELPROVIDER_MLOPS_ENABLE_INGESTOR chose between the
# hand-written HIP_MLOPS_ENGINE and the ingestor's engines until ALMIOPEN-3078 removed the
# former. A value passed on the command line, or cached by an older build directory, no longer
# selects anything: say so once and drop it, with the defaults ALMIOPEN-3077 recorded for them.
foreach(_hkp_removed_option IN ITEMS ENABLE_HIP_MLOPS_ENGINE HIPKERNELPROVIDER_MLOPS_ENABLE_INGESTOR)
    if(DEFINED CACHE{${_hkp_removed_option}})
        message(WARNING
                "${_hkp_removed_option} was removed: the HIP MLOps operations are served by the "
                "kernel ingestor's engines whenever HIPDNN_ENABLE_KERNEL_INGESTOR is ON, and by "
                "no engine when it is OFF. The setting is ignored and dropped from the cache.")
        unset(${_hkp_removed_option} CACHE)
    endif()
    unset(_HKP_MLOPS_DEFAULT_${_hkp_removed_option} CACHE)
endforeach()
if(HIPDNN_ENABLE_KERNEL_INGESTOR)
    message(STATUS "HIP MLOps operations served by the kernel ingestor's engines")
else()
    message(STATUS "HIP MLOps operations not served: HIPDNN_ENABLE_KERNEL_INGESTOR is OFF")
endif()

option(BUILD_ADDRESS_SANITIZER "Build with Address Sanitizer enabled" OFF)
option(ENABLE_CLANG_FORMAT "Enable Clang-Format checks" ON)
if(WIN32)
    option(ENABLE_CLANG_TIDY "Enable Clang-Tidy checks" OFF)
else()
    option(ENABLE_CLANG_TIDY "Enable Clang-Tidy checks" ON)
endif()
option(HIPKERNELPROVIDER_ENABLE_COVERAGE "Build with code coverage flags" OFF)

if(HIPKERNELPROVIDER_ENABLE_COVERAGE)
    message(VERBOSE "Enabling compile flags for coverage-mapping")
    add_compile_options(-fprofile-instr-generate -fcoverage-mapping)
    add_link_options(-fprofile-instr-generate -fcoverage-mapping)
endif()

if(ENABLE_ASM_SDPA_ENGINE)
    message(STATUS "ASM SDPA engine enabled")
else()
    message(STATUS "ASM SDPA engine disabled")
endif()

option(ENABLE_HIP_FLASH2_ENGINE "Build the HIP Flash-Attention 2 SDPA engine (FP16, gfx942)" OFF)
if(ENABLE_HIP_FLASH2_ENGINE)
    message(STATUS "HIP Flash2 SDPA engine enabled")
    # Engine sources and compile definitions are wired onto the provider's object
    # library in src/CMakeLists.txt (hip_kernel_provider target does not exist yet
    # at this point -- it is created by add_subdirectory(src) below).
    # The Flash2 kernel is shipped as a precompiled .co file (gfx942).
    # HipFlash2FwdPlan.hip is NOT compiled here -- it is the offline source for
    # the .co files and requires rocWMMA headers.
    # At runtime the .co is loaded via hipModuleLoad in HipFlash2KernelUtils.hpp.
    install(FILES
        src/engines/hip_flash2_engine/kernels/hip_flash2_fwd_gfx942.co
        DESTINATION ${HIPDNN_RELATIVE_INSTALL_PLUGIN_ENGINE_DIR}/hip_kernel_provider/hip_flash2_kernels)

    # ------------------------------------------------------------------
    # Kernel variant regeneration (opt-in, requires a HIP compiler)
    #
    # The dispatcher in Flash2Dispatch.hpp selects among several tilings, each
    # a separate .co built from HipFlash2FwdPlanVariant.hip with different
    # F2_* macros. The variant table and this list MUST stay in sync: the
    # builder checks HIP_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK against the
    # geometry the table claims and hard-errors on mismatch.
    #
    # Off by default. Only the legacy hip_flash2_fwd_gfx942.co is tracked in
    # git; the per-variant objects are not, so build this target before
    # installing if you want per-shape dispatch to be active:
    #   cmake -DENABLE_HIP_FLASH2_ENGINE=ON -DHIP_FLASH2_BUILD_VARIANTS=ON ...
    #   cmake --build . --target hip_flash2_variants
    #
    # IMPORTANT: build these with the SAME ROCm as the shipped default object.
    # The current hip_flash2_fwd_gfx942.co was built with ROCm 10.0.0 and is
    # ~1.4x faster than the identical source built with 7.2 (S=2048 D=128
    # causal: 54.1 vs 38.3 TFLOPS). Mixing toolchains makes most shapes slower
    # while looking like an upgrade.
    option(HIP_FLASH2_BUILD_VARIANTS "Regenerate the Flash2 kernel variant .co files" OFF)
    if(HIP_FLASH2_BUILD_VARIANTS)
        # Use the HIP compiler directly instead of hipcc.
        if(CMAKE_HIP_COMPILER)
            set(HIP_FLASH2_COMPILER "${CMAKE_HIP_COMPILER}")
        else()
            set(HIP_FLASH2_COMPILER "${CMAKE_CXX_COMPILER}")
        endif()
        if(NOT HIP_FLASH2_COMPILER)
            message(FATAL_ERROR "HIP_FLASH2_BUILD_VARIANTS=ON but no HIP compiler was found")
        endif()
        # Derive hip-path and device-lib-path for the compiler.
        if(hip_DIR)
            get_filename_component(_f2_hip_path "${hip_DIR}/../../.." ABSOLUTE)
        else()
            set(_f2_hip_path "")
        endif()
        get_filename_component(_f2_compiler_dir "${HIP_FLASH2_COMPILER}" DIRECTORY)
        set(_f2_device_lib_candidate "${_f2_compiler_dir}/../amdgcn/bitcode")
        if(IS_DIRECTORY "${_f2_device_lib_candidate}")
            get_filename_component(_f2_device_lib_path "${_f2_device_lib_candidate}" ABSOLUTE)
        else()
            set(_f2_device_lib_path "")
        endif()

        # Respect GPU_TARGETS rather than hardcoding gfx942: hardcoding both the
        # flag and the output filename silently produces mislabelled objects if
        # anyone points the build at another arch. Single-arch only -- the
        # variant filename encodes one arch, so a multi-arch GPU_TARGETS list
        # takes the first entry.
        set(_f2_arch "gfx942")
        if(GPU_TARGETS)
            list(GET GPU_TARGETS 0 _f2_arch)
        endif()

        set(_f2_src ${CMAKE_CURRENT_SOURCE_DIR}/src/engines/hip_flash2_engine/HipFlash2FwdPlanVariant.hip)
        set(_f2_out ${CMAKE_CURRENT_SOURCE_DIR}/src/engines/hip_flash2_engine/kernels)

        # tag;WAVES;QG;KG -- all other knobs stay at the source defaults
        # (F2_PIPE=0, F2_PAD=8, F2_PADK=8, F2_VTMAJOR=1, F2_SKIPRESCALE=1).
        # Verified: rebuilding at these defaults reproduces the shipped
        # objects' LDS footprint exactly for all five variants.
        set(_f2_variants
            "w4q1k4 4 1 4"
            "w8q1k4 8 1 4"
            "w8q2k4 8 2 4"
            "w8q3k2 8 3 2"
            "w8q3k4 8 3 4")

        set(_f2_targets "")
        foreach(_v IN LISTS _f2_variants)
            # Space-separated, then re-split: a ;-list would be flattened by
            # foreach(... IN LISTS ...), leaving each entry a bare scalar.
            string(REPLACE " " ";" _vf "${_v}")
            list(GET _vf 0 _tag)
            list(GET _vf 1 _waves)
            list(GET _vf 2 _qg)
            list(GET _vf 3 _kg)
            set(_co ${_f2_out}/hip_flash2_fwd_${_f2_arch}_${_tag}.co)
            add_custom_command(
                OUTPUT ${_co}
                COMMAND ${HIP_FLASH2_COMPILER} --offload-device-only -x hip
                        -O3 -std=c++17 --offload-arch=${_f2_arch}
                        "$<$<BOOL:${_f2_hip_path}>:--hip-path=${_f2_hip_path}>"
                        "$<$<BOOL:${_f2_device_lib_path}>:--hip-device-lib-path=${_f2_device_lib_path}>"
                        -DF2_WAVES=${_waves} -DF2_QG=${_qg} -DF2_KG=${_kg}
                        ${_f2_src} -o ${_co}
                DEPENDS ${_f2_src}
                COMMENT "Flash2: building variant ${_tag} (waves=${_waves} qg=${_qg} kg=${_kg})"
                VERBATIM)
            list(APPEND _f2_targets ${_co})
        endforeach()

        # The partial-tile correctness probe is a standalone HIP program, built
        # only under this same opt-in flag. Leaving it in no target at all was
        # the same class of problem as the dispatch test, which was fixed by
        # registering it with hip_kernel_provider_tests.
        add_executable(hip_flash2_partial_tile_probe EXCLUDE_FROM_ALL
            ${CMAKE_CURRENT_SOURCE_DIR}/src/engines/hip_flash2_engine/tools/partial_tile_probe.cpp)
        target_link_libraries(hip_flash2_partial_tile_probe PRIVATE hip::host)

        add_custom_target(hip_flash2_variants
            DEPENDS ${_f2_targets}
            COMMENT "Regenerating all Flash2 kernel variant objects")
    endif()

    # Install any variant objects that are present. The engine falls back to
    # the legacy single-kernel object when a variant is absent, so a partial
    # or empty set is safe.
    #
    # The glob MUST be evaluated at install time, not configure time. The
    # documented workflow is configure -> build hip_flash2_variants -> install,
    # so at configure time the variant objects do not exist yet. A plain
    # file(GLOB) + install(FILES) silently installs nothing in that order and
    # leaves the dispatcher inert with no diagnostic (found by S. Reeder, who
    # measured it: variants staged after configure -> legacy object only;
    # staged before configure -> all six).
    install(CODE "
        file(GLOB _f2_co
             \"${CMAKE_CURRENT_SOURCE_DIR}/src/engines/hip_flash2_engine/kernels/hip_flash2_fwd_*_*.co\")
        if(_f2_co)
            file(INSTALL
                 DESTINATION \"\${CMAKE_INSTALL_PREFIX}/${HIPDNN_RELATIVE_INSTALL_PLUGIN_ENGINE_DIR}/hip_kernel_provider/hip_flash2_kernels\"
                 TYPE FILE FILES \${_f2_co})
        else()
            message(STATUS
                \"HipFlash2: no variant .co objects found; installing the legacy \"
                \"single-kernel object only. Build the hip_flash2_variants target \"
                \"before installing to enable per-shape dispatch.\")
        endif()
    ")
else()
    message(STATUS "HIP Flash2 SDPA engine disabled")
endif()

list(
    PREPEND
    HIPDNN_WARNING_COMPILE_OPTIONS
    -Werror
    -Wall
    -Wextra
    -Wpedantic
    -Wshadow
    -Wnon-virtual-dtor
    -Wold-style-cast
    -Wcast-align
    -Woverloaded-virtual
    -Wconversion
    -Wsign-conversion
    -Wnull-dereference
    -Wdouble-promotion
    -Wformat=2
    -Winit-self
    -Wunreachable-code
    -Wno-error=unused-command-line-argument
    -Wswitch-default
)

# NOTE: Workaround until llvm & hip cmake modules fixes symlink logic in their config files;
# remove when fixed. Added to prevent issues with not finding hip cmake.
list(APPEND CMAKE_PREFIX_PATH ${ROCM_PATH}/llvm ${ROCM_PATH} ${ROCM_PATH}/hip)

find_package(hip REQUIRED)
find_package(hiprtc REQUIRED)

# hipdnn SDK dependencies - use targets directly if available (superbuild),
# otherwise find installed packages (true standalone)
if(NOT TARGET hipdnn_data_sdk)
    find_package(hipdnn_data_sdk CONFIG REQUIRED)
endif()
if(NOT TARGET hipdnn_flatbuffers_sdk)
    find_package(hipdnn_flatbuffers_sdk CONFIG REQUIRED)
endif()
if(NOT TARGET hipdnn_plugin_sdk)
    # Drop a stale cached table path so an older SDK Config cannot be answered by it.
    unset(HIPDNN_PLUGIN_SDK_GPU_GENERIC_TARGETS_JSON CACHE)
    find_package(hipdnn_plugin_sdk CONFIG REQUIRED)
    # The ingestor's SDK headers are installed only by a hipDNN built with it, so a hipDNN
    # installed before the ingestor became the default fails here rather than mid-build.
    if(HIPDNN_ENABLE_KERNEL_INGESTOR
       AND DEFINED HIPDNN_PLUGIN_SDK_ENABLE_KERNEL_INGESTOR
       AND NOT HIPDNN_PLUGIN_SDK_ENABLE_KERNEL_INGESTOR)
        message(FATAL_ERROR
                "HIPDNN_ENABLE_KERNEL_INGESTOR is ON (the default), but the hipdnn_plugin_sdk "
                "in ${hipdnn_plugin_sdk_DIR} was built without the kernel ingestor and installs "
                "none of its headers. Build against a hipDNN configured with "
                "HIPDNN_ENABLE_KERNEL_INGESTOR=ON (its default), or configure with "
                "-DHIPDNN_ENABLE_KERNEL_INGESTOR=OFF.")
    endif()
    if(HIPDNN_ENABLE_KERNEL_INGESTOR)
        get_target_property(_hkp_plugin_sdk_includes hipdnn_plugin_sdk INTERFACE_INCLUDE_DIRECTORIES)
        set(_hkp_checked_plugin_sdk_include FALSE)
        set(_hkp_found_binding_publication FALSE)
        if(_hkp_plugin_sdk_includes)
            foreach(_dir IN LISTS _hkp_plugin_sdk_includes)
                if(NOT _dir MATCHES "\\$<")
                    set(_hkp_checked_plugin_sdk_include TRUE)
                    if(EXISTS "${_dir}/hipdnn_plugin_sdk/ingestor/BindingPublication.hpp")
                        set(_hkp_found_binding_publication TRUE)
                        break()
                    endif()
                endif()
            endforeach()
        endif()
        if(_hkp_checked_plugin_sdk_include AND NOT _hkp_found_binding_publication)
            message(FATAL_ERROR
                    "HIPDNN_ENABLE_KERNEL_INGESTOR is ON, but the hipdnn_plugin_sdk in "
                    "${hipdnn_plugin_sdk_DIR} does not provide "
                    "hipdnn_plugin_sdk/ingestor/BindingPublication.hpp. Rebuild or upgrade "
                    "hipDNN with HIPDNN_ENABLE_KERNEL_INGESTOR=ON, or configure with "
                    "-DHIPDNN_ENABLE_KERNEL_INGESTOR=OFF.")
        endif()
        unset(_hkp_plugin_sdk_includes)
        unset(_hkp_checked_plugin_sdk_include)
        unset(_hkp_found_binding_publication)
        unset(_dir)
    endif()
endif()

# Explicit paths: in a superbuild the root puts cmake/modules first on CMAKE_MODULE_PATH, so a
# plain include() would load the shared copies of these two modules instead of the providers'.
include(${CMAKE_CURRENT_SOURCE_DIR}/../cmake/CheckToolVersion.cmake)
include(ClangCheck)
include(${CMAKE_CURRENT_SOURCE_DIR}/../cmake/ClangTidy.cmake)
include(Sanitizers)
include(WindowsDllStaging)

# Setup testing dependencies
include(Dependencies)
if(HIPKERNELPROVIDER_ENABLE_TESTS)
    fetch_gtest_dependency()
endif()
include(Tests)
include(LongPathManifest)

if(NOT HIPDNN_RELATIVE_INSTALL_PLUGIN_ENGINE_DIR)
    message(FATAL_ERROR
        "HIPDNN_RELATIVE_INSTALL_PLUGIN_ENGINE_DIR was not set by hipdnn_data_sdk package import.")
endif()

# Build output, install destination and the test lookup below all resolve from this one
# SDK-provided relative directory, so the build tree mirrors the install tree.
set(HIPDNN_BUILD_PLUGIN_ENGINE_DIR
    "${CMAKE_BINARY_DIR}/${HIPDNN_RELATIVE_INSTALL_PLUGIN_ENGINE_DIR}"
)

message(STATUS "Plugin build directory: ${HIPDNN_BUILD_PLUGIN_ENGINE_DIR}")
message(STATUS "Plugin install directory (relative): ${HIPDNN_RELATIVE_INSTALL_PLUGIN_ENGINE_DIR}")
file(MAKE_DIRECTORY ${HIPDNN_BUILD_PLUGIN_ENGINE_DIR})

# The offset a test binary walks from its own directory to reach the plugin engine
# directory and the trees hanging off it. Binaries land under CMAKE_INSTALL_BINDIR, the
# plugin engine directory under HIPDNN_RELATIVE_INSTALL_PLUGIN_ENGINE_DIR; both are
# relative to ${CMAKE_BINARY_DIR} in the build tree and to the prefix in the install tree,
# so this one offset reaches them in either -- and a binary carries no path belonging to
# the machine that configured it. Computed against a synthetic root because
# file(RELATIVE_PATH) needs two absolute paths, and only the relationship between them
# matters here.
set(_synthetic_root "/__hipkernelprovider_root__")
file(RELATIVE_PATH HIPKERNELPROVIDER_PLUGIN_ENGINE_RELDIR
     "${_synthetic_root}/${CMAKE_INSTALL_BINDIR}"
     "${_synthetic_root}/${HIPDNN_RELATIVE_INSTALL_PLUGIN_ENGINE_DIR}")

if(HIPDNN_ENABLE_KERNEL_INGESTOR)
    # Production content.
    set(HIPKERNELPROVIDER_DESCRIPTOR_SUBDIR "arch_content/hip-kernel-provider")
    set(HIPKERNELPROVIDER_DESCRIPTOR_BUILD_DIR
        "${HIPDNN_BUILD_PLUGIN_ENGINE_DIR}/${HIPKERNELPROVIDER_DESCRIPTOR_SUBDIR}"
    )

    # Test content lives in a sibling of arch_content/, under a provider segment for the
    # same reason arch_content/ has one: the engines directory is shared by every provider,
    # so an unqualified test_arch_content/ would let two providers collide on a set name --
    # and would let this provider's install(DIRECTORY) ship another provider's content.

    set(HIPKERNELPROVIDER_TEST_DESCRIPTOR_SUBDIR "test_arch_content/hip-kernel-provider")
    set(HIPKERNELPROVIDER_TEST_DESCRIPTOR_BUILD_DIR
        "${HIPDNN_BUILD_PLUGIN_ENGINE_DIR}/${HIPKERNELPROVIDER_TEST_DESCRIPTOR_SUBDIR}"
    )

    # Two test descriptor roots, one per test binary, plus sibling slotted fixture roots
    # (`slotted`, `slotted_hsaco`, and with rocKE on `slotted_multi_launch`). The unit root
    # holds two packed subtrees, the integration root three and each slotted root one. Two
    # more packed subtrees stage beside the roots and not inside any of them: the unit
    # binary's copy of archive_fixture, so the unit engine does not discover it, and
    # multi_launch, which no Container loads. All are wired in
    # descriptor-packaging/cmake/HkpPackaging.cmake. The packer stages each authored
    # subtree per architecture: it rewrites an authored hip descriptor to kpack and writes
    # the archive beside it. An embedded_source descriptor names a kernel compiled into a
    # binary and JIT-compiled at load; for one of those the packer stamps the shard
    # architecture and records the authored values in the descriptor's provenance sidecar,
    # and the subtree gets descriptors and no archive. Every root stages into the build tree
    # rather than being read from the source tree, so the build tree matches the install
    # tree.
    set(HIPKERNELPROVIDER_TEST_SET_UNIT "unit")
    set(HIPKERNELPROVIDER_TEST_SET_INTEGRATION "integration")
    set(HIPKERNELPROVIDER_TEST_SET_SLOTTED "slotted")
    set(HIPKERNELPROVIDER_TEST_SET_SLOTTED_HSACO "slotted_hsaco")
    set(HIPKERNELPROVIDER_TEST_SET_SLOTTED_MULTI_LAUNCH "slotted_multi_launch")
    set(HIPKERNELPROVIDER_UNIT_BUILD_DIR
        "${HIPKERNELPROVIDER_TEST_DESCRIPTOR_BUILD_DIR}/${HIPKERNELPROVIDER_TEST_SET_UNIT}")
    set(HIPKERNELPROVIDER_INTEGRATION_BUILD_DIR
        "${HIPKERNELPROVIDER_TEST_DESCRIPTOR_BUILD_DIR}/${HIPKERNELPROVIDER_TEST_SET_INTEGRATION}")

    # Not a test root: the production tree's provenance sidecars install here. It shares
    # the folder with the test sets, so it must not reuse unit, integration,
    # unit_archive_fixture, multi_launch, jitkc_fixtures, slotted, slotted_hsaco, slotted_multi_launch,
    # test_kpack_binary (src/tests/CMakeLists.txt) or the census folder HkpPackaging.cmake
    # installs.
    set(HIPKERNELPROVIDER_TEST_SET_PROVENANCE "provenance")

    set(HIPKERNELPROVIDER_TEST_DESCRIPTOR_SOURCE_ROOT
        "${CMAKE_CURRENT_SOURCE_DIR}/src/engines/kernel_ingestor_engine/test_descriptors")

    # The shipped descriptors, and the default of the overridable
    # HIPKERNELPROVIDER_PRODUCTION_SOURCE_ROOT cache entry descriptor-packaging declares.
    set(HIPKERNELPROVIDER_PRODUCTION_DESCRIPTOR_SOURCE_ROOT
        "${CMAKE_CURRENT_SOURCE_DIR}/src/engines/kernel_ingestor_engine/descriptors")

    # Large rocKE bundle files (KDPs, kernel objects, heuristic models) and FlyDSL's
    # per-target content directories (objects, manifest, KDP) are DVC outputs, each a file
    # with a <file>.dvc pointer or a folder with a <folder>.dvc pointer. For each enabled
    # producer, warn when one is missing or differs from its pointer (file size, or folder
    # file count) so the shipped bundle is not silently left out; tests still configure
    # and run. REQUIRE_DVC_DESCRIPTORS turns the warning into an error for release builds.
    # The root this build packs from is checked, and the integration test root, whose
    # rocKE seed catalog (gfx950_conv_fwd_aot_seed) keeps its KDPs in DVC too.
    #
    # A rocKE bundle with any such output is left out of its root's pack whole
    # (HKP_PRODUCT_EXCLUDED_BUNDLES, HKP_INTEGRATION_EXCLUDED_BUNDLES): its git-tracked
    # descriptors may name one that lives in the missing output (a UED naming a trained UHD
    # under heuristics/), and the packer refuses a dangling reference. The tests of an
    # integration bundle left out are then not registered. FlyDSL's per-target directories
    # are handled by flydsl/CMakeLists.txt, which ships the targets that were pulled.
    set(HKP_PRODUCT_EXCLUDED_BUNDLES "")
    set(HKP_INTEGRATION_EXCLUDED_BUNDLES "")
    if(HIPKERNELPROVIDER_PRODUCTION_SOURCE_ROOT)
        set(_dvc_product_root "${HIPKERNELPROVIDER_PRODUCTION_SOURCE_ROOT}")
    else()
        set(_dvc_product_root "${HIPKERNELPROVIDER_PRODUCTION_DESCRIPTOR_SOURCE_ROOT}")
    endif()
    set(_dvc_producers "")
    if(HIPKERNELPROVIDER_ENABLE_ROCKE)
        list(APPEND _dvc_producers rocKE)
    endif()
    if(HIPKERNELPROVIDER_ENABLE_FLYDSL)
        list(APPEND _dvc_producers FlyDSL)
    endif()
    # <root label>|<producer> pairs: the test root holds no FlyDSL content.
    set(_dvc_checks "")
    foreach(_producer IN LISTS _dvc_producers)
        list(APPEND _dvc_checks "PRODUCT|${_producer}")
    endforeach()
    if(HIPKERNELPROVIDER_ENABLE_ROCKE)
        list(APPEND _dvc_checks "INTEGRATION|rocKE")
    endif()
    foreach(_check IN LISTS _dvc_checks)
        string(REPLACE "|" ";" _check "${_check}")
        list(GET _check 0 _label)
        list(GET _check 1 _producer)
        if(_label STREQUAL "PRODUCT")
            set(_dvc_root "${_dvc_product_root}")
        else()
            set(_dvc_root
                "${HIPKERNELPROVIDER_TEST_DESCRIPTOR_SOURCE_ROOT}/${HIPKERNELPROVIDER_TEST_SET_INTEGRATION}")
        endif()
        file(GLOB_RECURSE _dvc_pointers "${_dvc_root}/${_producer}/*.dvc")
        foreach(_pointer IN LISTS _dvc_pointers)
            string(REGEX REPLACE "\\.dvc$" "" _output "${_pointer}")
            file(STRINGS "${_pointer}" _nfiles_line REGEX "^  nfiles: [0-9]+$")
            file(STRINGS "${_pointer}" _size_line REGEX "^  size: [0-9]+$")
            set(_actual -1)
            if(_nfiles_line)
                string(REGEX REPLACE "[^0-9]" "" _expected "${_nfiles_line}")
                if(IS_DIRECTORY "${_output}")
                    file(GLOB_RECURSE _present "${_output}/*")
                    list(LENGTH _present _actual)
                endif()
            else()
                string(REGEX REPLACE "[^0-9]" "" _expected "${_size_line}")
                if(EXISTS "${_output}")
                    file(SIZE "${_output}" _actual)
                endif()
            endif()
            if(NOT _expected OR NOT _actual EQUAL _expected)
                if(HIPKERNELPROVIDER_REQUIRE_DVC_DESCRIPTORS)
                    set(_level FATAL_ERROR)
                else()
                    set(_level WARNING)
                endif()
                set(_skipped "What it holds will NOT be packed.")
                if(_producer STREQUAL "rocKE")
                    # <producer>/<bundle>: a bundle sits one level under its producer.
                    file(RELATIVE_PATH _rel "${_dvc_root}" "${_output}")
                    string(REGEX MATCH "^[^/]+/[^/]+" _bundle "${_rel}")
                    list(APPEND HKP_${_label}_EXCLUDED_BUNDLES "${_bundle}")
                    set(_skipped "The bundle ${_bundle} will NOT be packed.")
                endif()
                message(${_level}
                    "hip-kernel-provider: ${_producer} DVC output ${_output} is missing or "
                    "incomplete (found ${_actual}, expected ${_expected}; bytes for a "
                    "file, file count for a folder). ${_skipped} "
                    "Run: dvc pull -r ingestor ${_pointer}")
            endif()
        endforeach()
    endforeach()
    list(REMOVE_DUPLICATES HKP_PRODUCT_EXCLUDED_BUNDLES)
    list(REMOVE_DUPLICATES HKP_INTEGRATION_EXCLUDED_BUNDLES)

    # The name of each authored set, which is also the name it stages under. Named here
    # only because the test subdirectories compile these same segments into their binaries
    # as a relative offset; the packing rules in HkpPackaging.cmake join them to the roots
    # above.
    #
    # Every set is a top-level folder under test_descriptors/, and every one is packed
    # WHOLE rather than by the set inside it. Each descriptor therefore lands in a CHILD of
    # its shard root while the archive is written at the shard root itself, so it must
    # climb out of its own folder to reach the archive -- the climb the runtime containment
    # guard checks, which a set packed from its own leaf folder never produces.
    #
    # One archive is written per pack. A folder added under one of these roots joins that
    # root's archive rather than getting its own; a set that has to be able to fail on its
    # own needs a top-level folder here and an OUT_ROOT of its own. That is why
    # archive_fixture/ is authored beside the others rather than inside integration/: the
    # broken-archive test corrupts its archive and asserts the shipped pointwise engine
    # still serves, which needs the two archives to be separate files.
    set(HIPKERNELPROVIDER_TEST_SET_SHARED "shared")
    set(HIPKERNELPROVIDER_TEST_SET_ARCHIVE_FIXTURE "archive_fixture")
    # Packed beside the unit and integration roots rather than into either: the engine it
    # declares is loaded only from a scratch tree the unit binary writes at run time, so no
    # Container may list it.
    set(HIPKERNELPROVIDER_TEST_SET_MULTI_LAUNCH "multi_launch")

    # The unit binary's own packed copy of the archive_fixture set. The integration suite
    # corrupts the integration copy in place, so the two binaries do not share an archive.
    set(HIPKERNELPROVIDER_UNIT_ARCHIVE_FIXTURE_SUBDIR "unit_archive_fixture")
    set(HIPKERNELPROVIDER_UNIT_ARCHIVE_FIXTURE_BUILD_DIR
        "${HIPKERNELPROVIDER_TEST_DESCRIPTOR_BUILD_DIR}/${HIPKERNELPROVIDER_UNIT_ARCHIVE_FIXTURE_SUBDIR}")

    # The same binary-to-plugin-directory offset, extended to the test descriptor trees.
    file(RELATIVE_PATH HIPKERNELPROVIDER_TEST_DESCRIPTOR_RELDIR
         "${_synthetic_root}/${CMAKE_INSTALL_BINDIR}"
         "${_synthetic_root}/${HIPDNN_RELATIVE_INSTALL_PLUGIN_ENGINE_DIR}/${HIPKERNELPROVIDER_TEST_DESCRIPTOR_SUBDIR}")

    # No HIPDNN_DESCRIPTOR_DIR is published for the test suites: the integration binary loads
    # the plugin and resolves the tree from that module, and the unit binary resolves it
    # from its own module in main().
    message(STATUS "Kernel ingestor enabled. Descriptors build into:")
    message(STATUS "  production: ${HIPKERNELPROVIDER_DESCRIPTOR_BUILD_DIR}")
    message(STATUS "  test:       ${HIPKERNELPROVIDER_TEST_DESCRIPTOR_BUILD_DIR}")
endif()

# ============================================================================
# YAML-based CTest categorization detection
# ============================================================================
# Hoisted here (rather than src/CMakeLists.txt) so it is available before
# add_subdirectory(rocke) below: rocke/platform/tests/CMakeLists.txt applies
# ROCKE_ENGINE_CTEST_CATEGORIES_YAML to its own pre-registered CTest tests in
# its own directory scope (CMake's set_property(TEST ...) predates 3.28's
# cross-directory support, so this project's 3.25.2 floor requires it run
# where the tests were add_test()'d).
if(HIPKERNELPROVIDER_ENABLE_TESTS)
    set(HIPKERNELPROVIDER_GTEST_CATEGORIES_YAML "${CMAKE_CURRENT_SOURCE_DIR}/HIP_KERNEL_PROVIDER_test_categories.yaml")
    set(HIPKERNELPROVIDER_CTEST_CATEGORIES_YAML "${CMAKE_CURRENT_SOURCE_DIR}/HIP_KERNEL_PROVIDER_test_categories_external.yaml")
    set(HIPKERNELPROVIDER_ASM_SDPA_INTEGRATION_CATEGORIES_YAML "${CMAKE_CURRENT_SOURCE_DIR}/ASM_SDPA_ENGINE_test_categories_integration.yaml")
    set(HIPKERNELPROVIDER_GFX950_ATTENTION_INTEGRATION_CATEGORIES_YAML "${CMAKE_CURRENT_SOURCE_DIR}/hipkernel_Gfx950Attention_test_categories_integration.yaml")
    set(HIPKERNELPROVIDER_FLYDSL_SDPA_BWD_SPLIT_INTEGRATION_CATEGORIES_YAML "${CMAKE_CURRENT_SOURCE_DIR}/hipkernel_flydsl_sdpa_bwd_split_test_categories_integration.yaml")
    set(HIPKERNELPROVIDER_FLYDSL_SDPA_BWD_MERGED_INTEGRATION_CATEGORIES_YAML "${CMAKE_CURRENT_SOURCE_DIR}/hipkernel_flydsl_sdpa_bwd_merged_test_categories_integration.yaml")
    set(HIPKERNELPROVIDER_GFX942_ATTENTION_UNIFIED_3D_INTEGRATION_CATEGORIES_YAML "${CMAKE_CURRENT_SOURCE_DIR}/hipkernel_Gfx942AttentionUnified3d_test_categories_integration.yaml")
    set(HIPKERNELPROVIDER_GFX942_ATTENTION_UNIFIED_2D_INTEGRATION_CATEGORIES_YAML "${CMAKE_CURRENT_SOURCE_DIR}/hipkernel_Gfx942AttentionUnified2D_test_categories_integration.yaml")
    set(HIPKERNELPROVIDER_GFX942_ATTENTION_DENSE_INTEGRATION_CATEGORIES_YAML "${CMAKE_CURRENT_SOURCE_DIR}/hipkernel_Gfx942AttentionDense_test_categories_integration.yaml")
    set(HIPKERNELPROVIDER_ATTENTION_GENERAL_BWD_INTEGRATION_CATEGORIES_YAML "${CMAKE_CURRENT_SOURCE_DIR}/hipkernel_AttentionGeneralBwd_test_categories_integration.yaml")
    set(HIPKERNELPROVIDER_GFX950_CONV_FWD_AOT_INTEGRATION_CATEGORIES_YAML "${CMAKE_CURRENT_SOURCE_DIR}/hipkernel_Gfx950ConvFwdAot_test_categories_integration.yaml")
    set(HIPKERNELPROVIDER_GRAPH_CAPTURE_INTEGRATION_CATEGORIES_YAML "${CMAKE_CURRENT_SOURCE_DIR}/GRAPH_CAPTURE_test_categories_integration.yaml")
    set(HIPKERNELPROVIDER_GRAPH_CAPTURE_FIRST_EXECUTE_INTEGRATION_CATEGORIES_YAML "${CMAKE_CURRENT_SOURCE_DIR}/GRAPH_CAPTURE_FIRST_EXECUTE_test_categories_integration.yaml")
    set(HIPKERNELPROVIDER_JITKC_RMSNORM_INTEGRATION_CATEGORIES_YAML "${CMAKE_CURRENT_SOURCE_DIR}/jitkc_rmsnorm_test_categories_integration.yaml")
    set(HIPKERNELPROVIDER_JITKC_CONV_FWD_INTEGRATION_CATEGORIES_YAML "${CMAKE_CURRENT_SOURCE_DIR}/jitkc_conv_fwd_test_categories_integration.yaml")
    set(ROCKE_ENGINE_CTEST_CATEGORIES_YAML "${CMAKE_CURRENT_SOURCE_DIR}/ROCKE_ENGINE_test_categories_external.yaml")
    set(HKP_PACK_CTEST_CATEGORIES_YAML "${CMAKE_CURRENT_SOURCE_DIR}/HKP_PACK_test_categories_external.yaml")
    set(HIPKERNELPROVIDER_CTEST_INSTALL_FILE "")
    set(HIPKERNELPROVIDER_YAML_CATEGORIZATION_ENABLED FALSE)
    if(EXISTS "${HIPKERNELPROVIDER_GTEST_CATEGORIES_YAML}"
       AND EXISTS "${HIPKERNELPROVIDER_CTEST_CATEGORIES_YAML}"
       AND EXISTS "${HIPKERNELPROVIDER_ASM_SDPA_INTEGRATION_CATEGORIES_YAML}"
       AND EXISTS "${HIPKERNELPROVIDER_GFX950_ATTENTION_INTEGRATION_CATEGORIES_YAML}"
       AND EXISTS "${HIPKERNELPROVIDER_FLYDSL_SDPA_BWD_SPLIT_INTEGRATION_CATEGORIES_YAML}"
       AND EXISTS "${HIPKERNELPROVIDER_FLYDSL_SDPA_BWD_MERGED_INTEGRATION_CATEGORIES_YAML}"
       AND EXISTS "${HIPKERNELPROVIDER_GFX942_ATTENTION_UNIFIED_3D_INTEGRATION_CATEGORIES_YAML}"
       AND EXISTS "${HIPKERNELPROVIDER_GFX942_ATTENTION_UNIFIED_2D_INTEGRATION_CATEGORIES_YAML}"
       AND EXISTS "${HIPKERNELPROVIDER_GFX942_ATTENTION_DENSE_INTEGRATION_CATEGORIES_YAML}"
       AND EXISTS "${HIPKERNELPROVIDER_GFX950_CONV_FWD_AOT_INTEGRATION_CATEGORIES_YAML}"
       AND EXISTS "${HIPKERNELPROVIDER_GRAPH_CAPTURE_INTEGRATION_CATEGORIES_YAML}"
       AND EXISTS "${HIPKERNELPROVIDER_GRAPH_CAPTURE_FIRST_EXECUTE_INTEGRATION_CATEGORIES_YAML}"
       AND EXISTS "${HIPKERNELPROVIDER_JITKC_RMSNORM_INTEGRATION_CATEGORIES_YAML}"
       AND EXISTS "${HIPKERNELPROVIDER_JITKC_CONV_FWD_INTEGRATION_CATEGORIES_YAML}"
       AND EXISTS "${ROCKE_ENGINE_CTEST_CATEGORIES_YAML}"
       AND EXISTS "${ROCM_LIBRARIES_ROOT}/shared/ctest/TestCategories.cmake")
        include("${ROCM_LIBRARIES_ROOT}/shared/ctest/TestCategories.cmake")
        set(DNN_PROVIDER_CTEST_CATEGORIES_YAML "${HIPKERNELPROVIDER_CTEST_CATEGORIES_YAML}")
        set(DNN_PROVIDER_TEST_CATEGORY_YAMLS
            "${HIPKERNELPROVIDER_GTEST_CATEGORIES_YAML}"
            "${HIPKERNELPROVIDER_ASM_SDPA_INTEGRATION_CATEGORIES_YAML}"
            "${HIPKERNELPROVIDER_GFX950_ATTENTION_INTEGRATION_CATEGORIES_YAML}"
            "${HIPKERNELPROVIDER_FLYDSL_SDPA_BWD_SPLIT_INTEGRATION_CATEGORIES_YAML}"
            "${HIPKERNELPROVIDER_FLYDSL_SDPA_BWD_MERGED_INTEGRATION_CATEGORIES_YAML}"
            "${HIPKERNELPROVIDER_GFX942_ATTENTION_UNIFIED_3D_INTEGRATION_CATEGORIES_YAML}"
            "${HIPKERNELPROVIDER_GFX942_ATTENTION_UNIFIED_2D_INTEGRATION_CATEGORIES_YAML}"
            "${HIPKERNELPROVIDER_GFX942_ATTENTION_DENSE_INTEGRATION_CATEGORIES_YAML}"
            "${HIPKERNELPROVIDER_GFX950_CONV_FWD_AOT_INTEGRATION_CATEGORIES_YAML}"
            "${HIPKERNELPROVIDER_GRAPH_CAPTURE_INTEGRATION_CATEGORIES_YAML}"
            "${HIPKERNELPROVIDER_GRAPH_CAPTURE_FIRST_EXECUTE_INTEGRATION_CATEGORIES_YAML}"
            "${ROCKE_ENGINE_CTEST_CATEGORIES_YAML}"
            "${HIPKERNELPROVIDER_CTEST_CATEGORIES_YAML}"
        )
        set(HIPKERNELPROVIDER_YAML_CATEGORIZATION_ENABLED TRUE)
        message(STATUS "hip-kernel-provider: YAML-based CTest categorization enabled")
    else()
        message(STATUS "hip-kernel-provider: shared/ctest or test category YAML not found, using legacy CTest labels")
    endif()
endif()

# The architectures the FlyDSL SDPA backward engines can ship for: gfx950, gfx90a, gfx942 and every
# gfx11 and gfx12 member the gfx11-generic and gfx12-generic content expand to, as flydsl/ expands them. The backward test
# registrations in src/ and src/integration_tests/ both iterate this list.
include(${CMAKE_CURRENT_LIST_DIR}/flydsl/FlydslArchFamilies.cmake)
_flydsl_target_members(gfx11-generic HKP_FLYDSL_SDPA_BWD_ARCHS _hkp_bwd_gfx11_members)
_flydsl_target_members(gfx12-generic HKP_FLYDSL_SDPA_BWD_ARCHS _hkp_bwd_gfx12_members)
set(HKP_FLYDSL_SDPA_BWD_ARCHS gfx950 gfx90a gfx942 ${_hkp_bwd_gfx11_members} ${_hkp_bwd_gfx12_members})

# hkp_flydsl_arch_toml(<toml> ENGINE <engine> ARCH <arch> GENERATED_BY <file>
#                      [STATIC_TOML <file>] [ARCHS <arch>...] [TRAILER <text>])
#
# Writes <toml>, the integration-test config for <engine> on the <arch> shard: a header naming
# GENERATED_BY and the engine, then STATIC_TOML (an empty [meta] table without one), then, when
# ARCHS holds another architecture, one [[test_skips]] entry naming every other architecture in
# ARCHS (the harness has no "only on" form), then TRAILER. On any runner, only the entries for
# its own architecture run. The file is rewritten only when its content changes.
function(hkp_flydsl_arch_toml toml)
    cmake_parse_arguments(PARSE_ARGV 1 _arg "" "ENGINE;ARCH;GENERATED_BY;STATIC_TOML;TRAILER" "ARCHS")
    if(_arg_STATIC_TOML)
        set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_arg_STATIC_TOML}")
        file(READ "${_arg_STATIC_TOML}" _static_text)
    else()
        set(_static_text "[meta]\nversion = 1\n")
    endif()

    set(_others "${_arg_ARCHS}")
    list(REMOVE_ITEM _others "${_arg_ARCH}")
    list(TRANSFORM _others PREPEND "\"")
    list(TRANSFORM _others APPEND "\"")
    list(JOIN _others ", " _others_toml)

    string(CONCAT _text
        "# Generated by ${_arg_GENERATED_BY} for ${_arg_ENGINE}, ${_arg_ARCH} shard.\n"
        "${_static_text}")
    if(_others_toml)
        string(APPEND _text
            "\n[[test_skips]]\narchs = [${_others_toml}]\nfilters = [\"*\"]\n"
            "reason = \"${_arg_ENGINE}: this entry runs on ${_arg_ARCH} only\"\n")
    endif()
    string(APPEND _text "${_arg_TRAILER}")

    set(_current "")
    if(EXISTS "${toml}")
        file(READ "${toml}" _current)
    endif()
    if(NOT _current STREQUAL _text)
        file(WRITE "${toml}" "${_text}")
    endif()
endfunction()

# hkp_flydsl_sdpa_bwd_arch_toml(<out_var> <engine> <arch>)
#
# Sets <out_var> to the hkp_flydsl_arch_toml() config for hipkernel:flydsl_sdpa_bwd_<engine> on
# the <arch> shard. config/hipkernel_flydsl_sdpa_bwd.toml (shared by both engines) leads it, and it
# skips every other architecture in HKP_FLYDSL_SDPA_BWD_ARCHS. Every registration for the
# (engine, arch) pair shares the file.
function(hkp_flydsl_sdpa_bwd_arch_toml out_var engine arch)
    set(_toml "${PROJECT_BINARY_DIR}/flydsl_integration/hipkernel_flydsl_sdpa_bwd_${engine}_${arch}.toml")
    hkp_flydsl_arch_toml("${_toml}"
        ENGINE "hipkernel:flydsl_sdpa_bwd_${engine}"
        ARCH "${arch}"
        GENERATED_BY "hip-kernel-provider/CMakeLists.txt"
        STATIC_TOML "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/config/hipkernel_flydsl_sdpa_bwd.toml"
        ARCHS ${HKP_FLYDSL_SDPA_BWD_ARCHS})
    set(${out_var} "${_toml}" PARENT_SCOPE)
endfunction()

if(HIPKERNELPROVIDER_ENABLE_ROCKE)
    message(STATUS "rocKE features enabled")

    # rocke/ = platform (engine + build-time Python). The engine's installed
    # CTest entries stage into EXTERNAL_TEST_INSTALL_STAGING_hip_kernel_provider,
    # so add_subdirectory(rocke) must precede src/ below, which emits
    # bin/hip_kernel_provider/CTestTestfile.cmake. It must also precede
    # descriptor-packaging below, whose ingestor-toolchain assertion reads the
    # ROCKE_WHEEL_DIR and ROCKE_WHEEL_VERSION cache variables rocke/ sets. That
    # assertion runs only when rocKE is enabled; with rocKE disabled the
    # ingestor packs with the hip producer alone.
    set(ROCKE_INSTALL_PROVIDER_CTEST_SUBDIR "hip_kernel_provider")
    set(ROCKE_INSTALL_STANDALONE_CTEST OFF)

    # In provider mode everything rocKE installs besides the plugin is test
    # content under bin/hip_kernel_provider/, so every test gate follows
    # HIPKERNELPROVIDER_ENABLE_TESTS: a build with tests OFF stages no rocKE
    # test payload and does not build the rocKE C++ test targets. The pinned
    # TheRock supplies NumPy and ml_dtypes and installs the staged rocKE wheels
    # before invoking CTest, so the platform GPU tests can run.
    set(ROCKE_INSTALL_TESTS ${HIPKERNELPROVIDER_ENABLE_TESTS})
    set(ROCKE_INSTALL_PYTHON_TESTS ${HIPKERNELPROVIDER_ENABLE_TESTS})
    set(ROCKE_INSTALL_PLATFORM_PYTEST ${HIPKERNELPROVIDER_ENABLE_TESTS})
    # In provider mode the rocke package and its wheels install beside the tests.
    set(ROCKE_INSTALL_PYTHON_PACKAGE ${HIPKERNELPROVIDER_ENABLE_TESTS})
    if(NOT HIPKERNELPROVIDER_ENABLE_TESTS)
        set(ROCKE_INSTALL_TEST_GPU_REFERENCES OFF)
    endif()
    # The headers, the ckc CMake package and the static archives belong to no
    # component of the hipkernelprovider artifact and nothing in the provider
    # consumes them, so a provider build does not install them.
    set(ROCKE_INSTALL_DEVELOPMENT OFF)
    # The C++ engine's Python modules (rocke_engine, rocke_library_engine) let
    # the installed pytest entries run the C++ engine and compare it with the
    # Python one; without them those tests skip. They are pybind11 modules and
    # build only when the configure sets ROCKE_BUILD_PYBIND=ON (a cache option,
    # OFF unless set), which a provider build does not: the provider build uses
    # no pybind11, and a pybind11 that happens to be on the build host is not
    # picked up (the binding direction: rocke/platform/dsl_docs/hipdnn_provider/
    # plan.md). Not on Windows:
    # TheRock's test artifact does not capture .pyd modules, and the modules
    # have not been built or run there. When it builds none,
    # ROCKE_ENGINE_MODULES_ABSENT_REASON says why: the installed guard
    # rocke_engine_modules_check reports it as its skip reason.
    if(HIPKERNELPROVIDER_ENABLE_TESTS AND WIN32 AND NOT ROCKE_BUILD_PYBIND)
        set(ROCKE_ENGINE_MODULES_ABSENT_REASON
            "Windows provider builds do not build them (TheRock's test artifact does not capture .pyd modules)")
    endif()

    # The shared engine (librocke) lets the installed pytest entries run the C++
    # engine's family-agnostic lowering through its C ABI
    # (rocke.core.native_engine), with no Python module and so no pybind11. It
    # installs beside the rocke package (test content: it carries no public
    # API of the provider) and builds with the tests unless
    # ROCKE_BUILD_SHARED_ENGINE is set explicitly. Not on Windows: it has not
    # been built or run there. When it is not built,
    # ROCKE_SHARED_ENGINE_ABSENT_REASON says why for rocke_engine_modules_check.
    if(HIPKERNELPROVIDER_ENABLE_TESTS AND NOT DEFINED ROCKE_BUILD_SHARED_ENGINE)
        if(WIN32)
            set(ROCKE_SHARED_ENGINE_ABSENT_REASON
                "Windows provider builds do not build it (it has not been built or run there)")
        else()
            set(ROCKE_BUILD_SHARED_ENGINE ON)
        endif()
    endif()

    # Scope BUILD_TESTING to rocke/ so the rocKE C++ test targets follow the
    # provider's own test switch without changing the rest of this project.
    block()
        set(BUILD_TESTING ${HIPKERNELPROVIDER_ENABLE_TESTS})
        add_subdirectory(rocke)
    endblock()
else()
    message(STATUS "rocKE features disabled")
endif()

# ============================================================================
# Heuristics of engines that bind their L1 models by declared UUID
# ============================================================================
# The ASM SDPA engine binds its L1 models by a UUID declared in provider code
# (RFC 0019 §4.1), so the models have no pack and must be delivered into the production
# tree directly, each engine under its own folder. Declared ahead of descriptor-packaging
# because the production pack wipes that tree and stages these files itself
# (HIPKERNELPROVIDER_PRODUCT_STAGE_FILES); a separate copy would be deleted on repack.
#
# HIPKERNELPROVIDER_DECLARED_MODEL_ENGINES names each such engine's folder; for each,
# HIPKERNELPROVIDER_<folder>_DESCRIPTOR_SOURCE_DIR is its source tree and
# HIPKERNELPROVIDER_<folder>_DESCRIPTOR_FILES the files it ships. One list feeds staging
# and install, so the two cannot disagree about what ships.
set(HIPKERNELPROVIDER_DECLARED_MODEL_ENGINES)
if(ENABLE_ASM_SDPA_ENGINE AND HIPDNN_ENABLE_KERNEL_INGESTOR)
    list(APPEND HIPKERNELPROVIDER_DECLARED_MODEL_ENGINES asm_sdpa)
    set(HIPKERNELPROVIDER_asm_sdpa_DESCRIPTOR_SOURCE_DIR
        "${CMAKE_CURRENT_SOURCE_DIR}/src/engines/asm_sdpa_engine/descriptors")
    set(HIPKERNELPROVIDER_asm_sdpa_DESCRIPTOR_FILES
        predict_engine/gfx942/asm_sdpa_engine_tflops.uhd.json
        predict_engine/gfx942/asm_sdpa_engine_tflops.bin
        predict_engine/gfx950/asm_sdpa_engine_tflops.uhd.json
        predict_engine/gfx950/asm_sdpa_engine_tflops.bin
    )
endif()
set(HIPKERNELPROVIDER_PRODUCT_STAGE_FILES)
foreach(_engine IN LISTS HIPKERNELPROVIDER_DECLARED_MODEL_ENGINES)
    foreach(_descriptor IN LISTS HIPKERNELPROVIDER_${_engine}_DESCRIPTOR_FILES)
        list(APPEND HIPKERNELPROVIDER_PRODUCT_STAGE_FILES
             "${HIPKERNELPROVIDER_${_engine}_DESCRIPTOR_SOURCE_DIR}/${_descriptor}"
             "${_engine}/${_descriptor}")
    endforeach()
endforeach()

# The kpack reader and the descriptor packer both ride the ingestor gate. (The ASM SDPA
# engine is a separate kpack producer on its own gate; it packs but never reads.)
#
# The reader is the rocm_kpack shared library ROCm ships, resolved the way this repo's
# other providers resolve their externals: miopen-provider finds MIOpen, hipblaslt-provider
# finds the SDKs. The guard lets a superbuild that already defines the target -- one
# building rocm-kpack as a sibling component -- win over an installed copy.
#
# descriptor-packaging resolves the packer separately, from the rocm_kpack Python
# package. Both halves come from the platform, so nothing here pins a ref.

# What src/ and src/tests/ gate the FlyDSL engines and their suites on, rather than the
# option above. flydsl/ raises it when the production root holds FlyDSL content at all,
# whatever GPU_TARGETS asks for: the engines are host code, and a multi-arch build
# (TheRock RFC 0008) ships the host half of one architecture's shard to every
# architecture, so it must not depend on which one was picked. What this build packs is
# HIPKERNELPROVIDER_FLYDSL_ARCHS. INTERNAL implies FORCE, so this resets on every
# configure and a stale TRUE cannot survive a flag flip.
set(HIPKERNELPROVIDER_FLYDSL_ACTIVE FALSE CACHE INTERNAL
    "The FlyDSL engines and tests are compiled (the production root has FlyDSL content)")

if(HIPKERNELPROVIDER_ENABLE_JITKC AND NOT HIPDNN_ENABLE_KERNEL_INGESTOR)
    message(FATAL_ERROR "HIPKERNELPROVIDER_ENABLE_JITKC needs HIPDNN_ENABLE_KERNEL_INGESTOR=ON")
endif()

if(HIPDNN_ENABLE_KERNEL_INGESTOR)
    # Not REQUIRED: a build that gets the ingestor by default is told how to do without it.
    if(NOT TARGET rocm::rocm_kpack)
        find_package(rocm-kpack CONFIG)
        if(NOT rocm-kpack_FOUND)
            message(FATAL_ERROR
                    "HIPDNN_ENABLE_KERNEL_INGESTOR is ON (the default) and needs the rocm-kpack "
                    "package (rocm::rocm_kpack), but find_package(rocm-kpack) found none. Add "
                    "the ROCm install that ships it to CMAKE_PREFIX_PATH or set rocm-kpack_DIR, "
                    "or configure with -DHIPDNN_ENABLE_KERNEL_INGESTOR=OFF.")
        endif()
    endif()

    # The descriptor packer rides the ingestor gate, not the rocKE gate: it packs
    # whichever kernel sets this build enables. hkp_add_packaging() wires each
    # root with ENABLE_ROCKE reflecting HIPKERNELPROVIDER_ENABLE_ROCKE, and with
    # it OFF the hip producer packs alone, rocKE descriptors prune, and the rocKE
    # wheel toolchain is never asserted. The rocKE block above must still precede
    # this one, since that assertion reads cache variables rocke/ sets.
    list(APPEND CMAKE_MODULE_PATH
         "${CMAKE_CURRENT_SOURCE_DIR}/descriptor-packaging/cmake")
    include(HkpPackaging)

    # jitkc precedes descriptor-packaging: hkp_add_jitkc_aot() compiles the jitkc engines'
    # AOT catalogs and names them to the product pack (HKP_PRODUCT_EXTRA_ROOTS), which
    # hkp_add_packaging() reads.
    if(HIPKERNELPROVIDER_ENABLE_JITKC)
        set(JITKC_BUILD_TESTS ${HIPKERNELPROVIDER_JITKC_TESTS} CACHE BOOL "" FORCE)
        # jitkc's GPU tests compile for and run on one target: by default the first concrete
        # arch this build targets, when jitkc compiles for it, and otherwise jitkc's own
        # default. The cache entry must exist before jitkc configures its tests, so the
        # target list is read from jitkc's CMake module (which only defines functions and
        # JITKC_TARGETS) rather than from the subproject.
        if(NOT DEFINED CACHE{JITKC_TEST_TARGET})
            include("${CMAKE_CURRENT_SOURCE_DIR}/jitkc/cmake/Jitkc.cmake")
            hkp_selected_arches(_hkp_jitkc_arches _hkp_jitkc_arches_source)
            if(_hkp_jitkc_arches)
                list(GET _hkp_jitkc_arches 0 _hkp_jitkc_test_target)
                if(_hkp_jitkc_test_target IN_LIST JITKC_TARGETS)
                    set(JITKC_TEST_TARGET "${_hkp_jitkc_test_target}" CACHE STRING
                        "GPU target the gpu-labelled tests compile for and run on")
                else()
                    message(STATUS
                        "jitkc: ${_hkp_jitkc_test_target} (first of ${_hkp_jitkc_arches_source}) "
                        "is not a jitkc target; its GPU tests use jitkc's default "
                        "JITKC_TEST_TARGET")
                endif()
            endif()
        endif()
        # SYSTEM, as hipDNN marks its other dependencies' targets: jitkc is a separate
        # component whose own sources carry its clang-tidy checks, so the provider's warnings
        # and clang-tidy checks stop at its headers.
        add_subdirectory(jitkc SYSTEM)
        include(HkpJitkcAot)
        hkp_add_jitkc_aot()
        hkp_add_jitkc_test_fixtures()
        # The jitkc convolution kernel tree's tests (tree layout, budgets, determinism, the
        # kernel tests under src/tests/engines/jitkc/conv/<family>/kernels), with jitkc's own.
        if(HIPKERNELPROVIDER_JITKC_TESTS AND HIPKERNELPROVIDER_ENABLE_JITKC_CONV)
            set(JITKC_TOOLS_DIR "${CMAKE_CURRENT_SOURCE_DIR}/jitkc/tools")
            get_target_property(JITKC_ROOT jitkc_cli BINARY_DIR)
            set(JITKC_ROCM_PATH "${ROCM_PATH}")
            set(HKP_JITKC_CONV_DIR "${CMAKE_CURRENT_SOURCE_DIR}/src/engines/jitkc/conv")
            add_subdirectory(src/tests/engines/jitkc/conv/kernel_trees
                             "${CMAKE_CURRENT_BINARY_DIR}/jitkc_conv_kernel_trees")
        endif()
    endif()

    add_subdirectory(descriptor-packaging)

    # FlyDSL's pre-built objects are a bundle of the production descriptor root,
    # packed by the packer above as `hsaco` UKDs. flydsl/ only decides whether
    # this build ships them, which it reads off the wired product pack -- hence
    # after descriptor-packaging.
    if(HIPKERNELPROVIDER_ENABLE_FLYDSL)
        add_subdirectory(flydsl)
    endif()
elseif(HIPKERNELPROVIDER_ENABLE_FLYDSL)
    message(STATUS
        "flydsl: not built -- HIPDNN_ENABLE_KERNEL_INGESTOR is OFF, and only the "
        "ingestor engine loads the FlyDSL shard")
endif()

add_subdirectory(src)

if(HIPKERNELPROVIDER_ENABLE_JITKC)
    # The plugin is built from $<TARGET_OBJECTS:hip_kernel_provider_impl>, which carries no
    # link dependencies, so the jitkc client is linked onto the plugin itself. The client
    # links no LLVM: every JIT compile runs in jitkc-worker, found next to the plugin (FOUNDATION §4.2).
    target_link_libraries(hip_kernel_provider PRIVATE jitkc_client)
    set(_hkp_staged_jitkc_worker "${HIPDNN_BUILD_PLUGIN_ENGINE_DIR}/jitkc-worker${CMAKE_EXECUTABLE_SUFFIX}")
    add_custom_command(
        OUTPUT "${_hkp_staged_jitkc_worker}"
        COMMAND ${CMAKE_COMMAND} -E make_directory "${HIPDNN_BUILD_PLUGIN_ENGINE_DIR}"
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "$<TARGET_FILE:jitkc-worker>"
                "${_hkp_staged_jitkc_worker}"
        DEPENDS jitkc-worker
        COMMENT "Staging jitkc-worker beside hip_kernel_provider"
    )
    add_custom_target(
        hkp_stage_jitkc_worker ALL
        DEPENDS "${_hkp_staged_jitkc_worker}"
        COMMENT "Stage jitkc-worker beside hip_kernel_provider"
    )
    add_dependencies(hip_kernel_provider hkp_stage_jitkc_worker)
    if(TARGET hip_kernel_provider_tests)
        add_dependencies(hip_kernel_provider_tests hkp_stage_jitkc_worker)
    endif()
    install(TARGETS jitkc-worker RUNTIME DESTINATION ${HIPDNN_RELATIVE_INSTALL_PLUGIN_ENGINE_DIR})
    # The worker finds libLLVM / comgr from the plugin directory too (RUNPATH, $ORIGIN-relative + the SDK's).
    jitkc_set_install_rpath(jitkc-worker "${HIPDNN_RELATIVE_INSTALL_PLUGIN_ENGINE_DIR}")
    # TheRock overrides INSTALL_RPATH on every executable assuming it installs into bin/; set the
    # actual plugin-engine origin so TheRock emits $ORIGIN/../../... paths matching hip_kernel_provider.
    set_target_properties(jitkc-worker PROPERTIES
        THEROCK_INSTALL_RPATH_ORIGIN "${HIPDNN_RELATIVE_INSTALL_PLUGIN_ENGINE_DIR}")
endif()

# ============================================================================
# Code Coverage
# ============================================================================
if(HIPKERNELPROVIDER_ENABLE_COVERAGE)
    findandcheckllvmtools()

    set(CODE_COVERAGE_IGNORE_REGEX ".*_deps.*|.*tests.*|.*integration_tests.*")
    set(CODE_COVERAGE_OBJECTS
        -object ${HIPDNN_BUILD_PLUGIN_ENGINE_DIR}/libhip_kernel_provider.so
        -object ./${CMAKE_INSTALL_BINDIR}/hip_kernel_provider_tests
        -object ./${CMAKE_INSTALL_BINDIR}/hip_kernel_provider_integration_tests
    )

    # Creates a coverage target that merges profraw files and generates reports.
    #
    # @param TARGET_NAME name of the custom target to create
    # @param DEPENDS_TARGET target to depend on (empty string for no dependency)
    function(add_custom_coverage_target TARGET_NAME DEPENDS_TARGET)
        set(DEPENDS_CLAUSE "")
        if(NOT "${DEPENDS_TARGET}" STREQUAL "")
            set(DEPENDS_CLAUSE DEPENDS ${DEPENDS_TARGET})
        endif()

        # cmake-format: off
        add_custom_target(
            ${TARGET_NAME}
            COMMAND find . -name "*.profraw" -print0 | xargs -0 ${LLVM_PROFDATA_BINARY} merge
                    -sparse -o ./coverage-report/hip_kernel_provider.profdata
            COMMAND
                ${LLVM_COV_BINARY} report ${CODE_COVERAGE_OBJECTS}
                -instr-profile=./coverage-report/hip_kernel_provider.profdata
                -ignore-filename-regex=${CODE_COVERAGE_IGNORE_REGEX} >
                ./coverage-report/code_cov_hip_kernel_provider.report
            COMMAND
                ${LLVM_COV_BINARY} show -Xdemangler=${LLVM_CXXFILT_BINARY} ${CODE_COVERAGE_OBJECTS}
                -instr-profile=./coverage-report/hip_kernel_provider.profdata
                -ignore-filename-regex=${CODE_COVERAGE_IGNORE_REGEX} --format=html
                --output-dir=coverage-report
            COMMAND
                ${LLVM_COV_BINARY} export ${CODE_COVERAGE_OBJECTS}
                -instr-profile=./coverage-report/hip_kernel_provider.profdata
                -ignore-filename-regex=${CODE_COVERAGE_IGNORE_REGEX} --format=lcov >
                ./coverage-report/coverage.info
            ${DEPENDS_CLAUSE}
            WORKING_DIRECTORY ${CMAKE_BINARY_DIR}
            COMMENT "Generating code coverage report"
            VERBATIM
            USES_TERMINAL
        )
        # cmake-format: on
    endfunction()

    add_custom_coverage_target(code_coverage check)
    add_custom_coverage_target(unit-coverage unit-check)
    add_custom_coverage_target(integration-coverage integration-check)

    # Alias target
    add_custom_target(coverage DEPENDS code_coverage COMMENT "Alias for code_coverage")

    # Standalone coverage report from existing profdata (does not run tests)
    add_custom_coverage_target(current-coverage "")
endif()

# ============================================================================
# Install
# ============================================================================
install(TARGETS hip_kernel_provider EXPORT hip-kernel-provider
        LIBRARY DESTINATION ${HIPDNN_RELATIVE_INSTALL_PLUGIN_ENGINE_DIR}
        RUNTIME DESTINATION ${HIPDNN_RELATIVE_INSTALL_PLUGIN_ENGINE_DIR}
)
install(FILES "${CMAKE_CURRENT_SOURCE_DIR}/LICENSE" DESTINATION "${CMAKE_INSTALL_DATAROOTDIR}/doc/${PROJECT_NAME}")

# Credits the AITER, AOTriton and FlyDSL teams and LekKit's SHA-256, whose code the provider ships.
install(FILES "${CMAKE_CURRENT_SOURCE_DIR}/ACKNOWLEDGEMENTS.md" DESTINATION "${CMAKE_INSTALL_DATAROOTDIR}/doc/${PROJECT_NAME}")

# The provider library always compiles src/utilities/sha256.*, so its license notice always ships.
install(FILES "${CMAKE_CURRENT_SOURCE_DIR}/THIRD_PARTY_LICENSES.md" DESTINATION "${CMAKE_INSTALL_DATAROOTDIR}/doc/${PROJECT_NAME}")

# .kpack archives are installed by src/engines/asm_sdpa_engine/CMakeLists.txt.

if(HIPDNN_ENABLE_KERNEL_INGESTOR)
    # The two descriptor trees are installed here and nowhere else. Every producer --
    # the packer, or a step added later -- delivers content into one of these two
    # build-tree folders, and these rules ship them wholesale. Each installed descriptor
    # tree is then a copy of its build-tree folder, so a test that passes against one is
    # evidence about the other, and a set cannot be staged for testing yet silently
    # missing from the package. The one carve-out is the production tree's provenance
    # sidecars: the loader opens only .kdp.json and .ukd.json files, so the runtime
    # package omits them and the test package carries them instead. The packer's empty
    # hkp-packed.marker stays in the runtime tree on purpose: it holds no provenance, and
    # it is what tells a reader an installed tree is packed.
    #
    # This holds for these two trees only. Other content under the engine directory
    # installs from the source tree, so it has no build-tree counterpart at the same
    # relative path.
    #
    # No rule here is OPTIONAL: each is emitted only when something was wired to fill its
    # tree, so a directory missing at install time means the build did not run to
    # completion, and saying so beats shipping a package with no descriptors in it.
    #
    # hkp_packaging_product exists exactly when the production packer will write;
    # re-testing the source root here would emit the rule for configurations the packer
    # skips, turning a supported build into an install-time failure.
    # Each pack marks its output root complete with a stamp file inside it, so that
    # emptying the tree invalidates the stamp too. The stamp belongs to the build and not
    # to the package, and every pack writes the same name, so one pattern drops all of
    # them from both trees below and from any pack added later.
    #
    # Asserted rather than defaulted: an empty name here would install a pattern that
    # matches nothing, and the stamp would ship with no diagnostic.
    if(NOT HKP_PACK_STAMP_NAME)
        message(FATAL_ERROR
                "hkp: HKP_PACK_STAMP_NAME is empty, so the descriptor install rules "
                "cannot exclude the pack stamps. descriptor-packaging defines it; this "
                "means it was not added before these rules.")
    endif()

    if(TARGET hkp_packaging_product)
        # cmake-lint: disable=E1122
        install(DIRECTORY "${HIPKERNELPROVIDER_DESCRIPTOR_BUILD_DIR}/"
                DESTINATION "${HIPDNN_RELATIVE_INSTALL_PLUGIN_ENGINE_DIR}/${HIPKERNELPROVIDER_DESCRIPTOR_SUBDIR}"
                PATTERN "${HKP_PACK_STAMP_NAME}" EXCLUDE
                PATTERN "*.provenance.json.gz" EXCLUDE)

        # Same relative layout as the runtime tree, so a reader given this folder as its
        # provenance root finds each descriptor's sidecar at the descriptor's own relative
        # path, and TheRock's arch splitting prunes each sidecar with its <arch> folder.
        # FILES_MATCHING still creates every source directory, so the folders holding no
        # sidecar (each shard's kpack/) install empty; nothing reads them.
        if(HIPKERNELPROVIDER_ENABLE_TESTS)
            install(DIRECTORY "${HIPKERNELPROVIDER_DESCRIPTOR_BUILD_DIR}/"
                    DESTINATION "${HIPDNN_RELATIVE_INSTALL_PLUGIN_ENGINE_DIR}/${HIPKERNELPROVIDER_TEST_DESCRIPTOR_SUBDIR}/${HIPKERNELPROVIDER_TEST_SET_PROVENANCE}"
                    FILES_MATCHING PATTERN "*.provenance.json.gz")
        endif()
    endif()

    # The test packing roots are wired under this gate, each unless it has nothing to pack
    # for this build, in which case it is dormant and writes no output. The install rule
    # ships whatever the wired roots and the fixture archive staged into this tree.
    if(HIPKERNELPROVIDER_ENABLE_TESTS)
        install(DIRECTORY "${HIPKERNELPROVIDER_TEST_DESCRIPTOR_BUILD_DIR}/"
                DESTINATION "${HIPDNN_RELATIVE_INSTALL_PLUGIN_ENGINE_DIR}/${HIPKERNELPROVIDER_TEST_DESCRIPTOR_SUBDIR}"
                PATTERN "${HKP_PACK_STAMP_NAME}" EXCLUDE
                # A census shard also runs in place; the Testing/ directory CTest leaves
                # beside it is a build-machine log, not content.
                REGEX "/census/[^/]+/Testing$" EXCLUDE)
    endif()
endif()

# Production pack dormant: nothing stages or installs arch_content/, so copy the declared-id
# engines' heuristics into the build tree and install them from the source tree.
if(HIPKERNELPROVIDER_DECLARED_MODEL_ENGINES AND NOT TARGET hkp_packaging_product)
    foreach(_engine IN LISTS HIPKERNELPROVIDER_DECLARED_MODEL_ENGINES)
        set(_staged)
        foreach(_descriptor IN LISTS HIPKERNELPROVIDER_${_engine}_DESCRIPTOR_FILES)
            set(_source "${HIPKERNELPROVIDER_${_engine}_DESCRIPTOR_SOURCE_DIR}/${_descriptor}")
            set(_target "${HIPKERNELPROVIDER_DESCRIPTOR_BUILD_DIR}/${_engine}/${_descriptor}")
            add_custom_command(
                OUTPUT "${_target}"
                COMMAND "${CMAKE_COMMAND}" -E copy_if_different "${_source}" "${_target}"
                DEPENDS "${_source}"
                COMMENT "Staging ${_engine} heuristic ${_descriptor}"
                VERBATIM
            )
            list(APPEND _staged "${_target}")

            get_filename_component(_descriptor_subdir "${_descriptor}" DIRECTORY)
            install(
                FILES "${_source}"
                DESTINATION
                    "${HIPDNN_RELATIVE_INSTALL_PLUGIN_ENGINE_DIR}/${HIPKERNELPROVIDER_DESCRIPTOR_SUBDIR}/${_engine}/${_descriptor_subdir}"
            )
        endforeach()
        add_custom_target(${_engine}_engine_descriptors ALL DEPENDS ${_staged}
                          COMMENT "Staging ${_engine} engine heuristics")
    endforeach()
endif()

hipdnn_apply_long_path_manifest()
